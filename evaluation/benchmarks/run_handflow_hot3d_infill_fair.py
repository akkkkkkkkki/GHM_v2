#!/usr/bin/env python3
"""Rerun only HandFlow clips whose frozen infill mask changes its inputs.

The existing all-333 seed-0 cache remains valid when the raw shared-detector
mask equals the frozen observation mask.  For clips where a detector fires on
a target frame, this adapter materializes a controlled detector artifact and
runs the unmodified HandFlow inference implementation on the full clip.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
DEFAULT_MANIFEST = (
    WORKSPACE
    / "outputs/hot3d_fair_infill/protocols/hot3d_test_shared_yolo_offimage_v2.json"
)
DEFAULT_HANDFLOW_ROOT = Path(
    "/inspire/hdd/project/robot-dna/ky26130/HandFlow"
)
DEFAULT_BASE = WORKSPACE / "outputs/handflow_hot3d_all333_shared_ours_yolo"
DEFAULT_OUTPUT = (
    WORKSPACE / "outputs/hot3d_fair_infill/handflow_shared_yolo_allhands_v1/seed_0"
)
AUDIT_SCHEMA = "handflow_hot3d_fair_infill_prediction_audit_v1"
HAND_ORDER = ("left", "right")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--handflow-root", type=Path, default=DEFAULT_HANDFLOW_ROOT)
    parser.add_argument("--base-prediction-root", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fm-ckpt", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--rgb-overlay-root", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def atomic_npz(path: Path, **payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(path)


def mask_from_indices(row: dict[str, Any], key: str) -> np.ndarray:
    mask = np.zeros((int(row["length"]), 2), dtype=bool)
    for side, hand in enumerate(HAND_ORDER):
        mask[np.asarray(row[key][hand], dtype=np.int64), side] = True
    return mask


def detector_path(row: dict[str, Any]) -> Path:
    return Path(row["bbox_overlay"]).resolve().parent / "detections.npz"


def load_raw_detection(row: dict[str, Any]) -> dict[str, np.ndarray]:
    path = detector_path(row)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as payload:
        result = {
            "boxes_xyxy": np.asarray(payload["boxes_xyxy"], dtype=np.float32),
            "scores": np.asarray(payload["scores"], dtype=np.float32),
            "detection_mask": np.asarray(payload["detection_mask"], dtype=bool),
        }
    expected = ((int(row["length"]), 2, 4), (int(row["length"]), 2))
    if result["boxes_xyxy"].shape != expected[0]:
        raise ValueError(f"{path}: bad boxes shape {result['boxes_xyxy'].shape}")
    for key in ("scores", "detection_mask"):
        if result[key].shape != expected[1]:
            raise ValueError(f"{path}: bad {key} shape {result[key].shape}")
    return result


def affected_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    affected = []
    for row in manifest["sequences"]:
        raw = load_raw_detection(row)["detection_mask"]
        observed = mask_from_indices(row, "observed_indices")
        if np.any(raw != observed):
            target = mask_from_indices(row, "target_indices")
            if np.any((raw != observed) & ~target):
                raise RuntimeError(
                    f"seq_{row['seq']}: detector/manifest mismatch outside targets"
                )
            affected.append(row)
    return affected


def controlled_identity(
    row: dict[str, Any], manifest_path: Path, manifest: dict[str, Any], seed: int
) -> dict[str, Any]:
    return {
        "schema": AUDIT_SCHEMA,
        "seq": str(row["seq"]),
        "seed": seed,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "selection_sha256": manifest["selection_sha256"],
        "target_mask_sha256": row["target_mask_sha256"],
        "observed_mask_sha256": row["observed_mask_sha256"],
        "raw_detector_artifact": str(detector_path(row)),
        "raw_detector_artifact_sha256": sha256(detector_path(row)),
    }


def materialize_controlled_detector(
    row: dict[str, Any], root: Path, identity: dict[str, Any]
) -> Path:
    directory = root / f"seq_{row['seq']}"
    artifact = directory / "detections.npz"
    raw_manifest_path = detector_path(row).parent / "manifest.json"
    if not raw_manifest_path.is_file():
        raise FileNotFoundError(raw_manifest_path)
    raw = load_raw_detection(row)
    observed = mask_from_indices(row, "observed_indices")
    boxes = raw["boxes_xyxy"].copy()
    scores = raw["scores"].copy()
    boxes[~observed] = 0.0
    scores[~observed] = 0.0
    atomic_npz(
        artifact,
        boxes_xyxy=boxes,
        scores=scores,
        detection_mask=observed,
    )
    source_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    controlled_manifest = {
        **source_manifest,
        "artifact": str(artifact.resolve()),
        "detected_hand_frames": int(observed.sum()),
        "detected_left_frames": int(observed[:, 0].sum()),
        "detected_right_frames": int(observed[:, 1].sum()),
        "fair_infill_control": identity,
        "controlled_artifact_sha256": sha256(artifact),
    }
    atomic_json(directory / "manifest.json", controlled_manifest)
    return artifact


def import_handflow_runner(root: Path):
    path = root / "scripts/eval_hot3d_common70.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("handflow_hot3d_runner", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load HandFlow runner: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_handflow_environment(root: Path) -> Path:
    """Load the relocatable weight paths generated by HandFlow's downloader."""
    path = root / "weights/env.sh"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing HandFlow environment file: {path}. Run its weight setup first."
        )
    loaded = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or not stripped.startswith("export "):
            continue
        assignment = stripped.removeprefix("export ")
        if "=" not in assignment:
            continue
        key, encoded = assignment.split("=", 1)
        values = shlex.split(encoded)
        if len(values) != 1:
            raise ValueError(f"Unsupported assignment in {path}: {line}")
        os.environ.setdefault(key, values[0])
        loaded.append(key)
    required = (
        "HAMER_CKPT",
        "HAMER_DATA",
        "DETECTOR_CKPT",
        "MANO_ROOT",
        "HANDFLOW_NORMALIZATION_STATS",
    )
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise RuntimeError(f"{path} does not configure required variables: {missing}")
    missing_paths = [key for key in required if not Path(os.environ[key]).exists()]
    if missing_paths:
        raise FileNotFoundError(
            f"HandFlow environment paths do not exist: {missing_paths}"
        )
    return path


def validate_prediction(path: Path, row: dict[str, Any], seed: int) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    target = mask_from_indices(row, "target_indices")
    with np.load(path, allow_pickle=False) as payload:
        joints = np.asarray(payload["joints_cam"])
        detected = np.asarray(payload["detection_valid"], dtype=bool)
        stored_seed = int(payload["seed"].item())
        detector_source = str(payload["detector_source"].item())
    expected_joints = (int(row["length"]), 2, 21, 3)
    if joints.shape != expected_joints or detected.shape != expected_joints[:2]:
        raise ValueError(
            f"{path}: bad shapes joints={joints.shape}, detection={detected.shape}"
        )
    if stored_seed != seed or detector_source != "shared_external":
        raise ValueError(
            f"{path}: seed/source mismatch ({stored_seed}, {detector_source})"
        )
    if np.any(detected & target):
        raise RuntimeError(f"{path}: target detection leaked into HandFlow input")


def main() -> None:
    args = parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError(f"Invalid shard {args.shard_id}/{args.num_shards}")
    if args.seed != 0:
        raise ValueError(
            "This cache-reuse adapter is seed-0 only. Nonzero seeds require a full "
            "target-sequence HandFlow rerun, not reuse of the existing seed-0 cache."
        )
    environment_file = load_handflow_environment(args.handflow_root)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("schema") != "hot3d_test_shared_yolo_fair_infill_manifest_v2":
        raise ValueError(f"Unsupported manifest schema: {manifest.get('schema')}")
    affected = affected_rows(manifest)
    selected = affected[args.shard_id :: args.num_shards]
    missing_base = [
        row["seq"]
        for row in manifest["sequences"]
        if not (args.base_prediction_root / f"seq_{row['seq']}" / "handflow.npz").is_file()
    ]
    summary = {
        "manifest": str(args.manifest),
        "selection_sha256": manifest["selection_sha256"],
        "all_sequences": len(manifest["sequences"]),
        "affected_sequences": len(affected),
        "affected_target_detector_slots": sum(
            int(
                (
                    load_raw_detection(row)["detection_mask"]
                    & mask_from_indices(row, "target_indices")
                ).sum()
            )
            for row in affected
        ),
        "assigned_sequences": len(selected),
        "assigned_ids": [str(row["seq"]) for row in selected],
        "shard": f"{args.shard_id}/{args.num_shards}",
        "seed": args.seed,
        "missing_base_predictions": missing_base,
        "output_root": str(args.output_root),
        "handflow_environment": str(environment_file),
    }
    print(json.dumps(summary, indent=2), flush=True)
    if missing_base:
        raise FileNotFoundError(
            f"Base HandFlow cache is missing {len(missing_base)} clips; first seq_{missing_base[0]}"
        )
    if args.dry_run or not selected:
        return

    controlled_root = args.output_root / "controlled_detector"
    samples = []
    identities: dict[str, dict[str, Any]] = {}
    for row in selected:
        seq = str(row["seq"])
        identity = controlled_identity(row, args.manifest, manifest, args.seed)
        identities[seq] = identity
        prediction = args.output_root / f"seq_{seq}" / "handflow.npz"
        audit = args.output_root / f"seq_{seq}" / "fair_infill_audit.json"
        if prediction.is_file() and audit.is_file() and not args.overwrite:
            if json.loads(audit.read_text(encoding="utf-8")) != identity:
                raise RuntimeError(f"Stale HandFlow fair-infill audit: {audit}")
            validate_prediction(prediction, row, args.seed)
            continue
        if prediction.exists() and not args.overwrite:
            raise RuntimeError(
                f"Unverified output already exists: {prediction}; pass --overwrite"
            )
        materialize_controlled_detector(row, controlled_root, identity)
        samples.append((Path(row["source_h5"]), f"seq_{seq}"))

    if samples:
        handflow = import_handflow_runner(args.handflow_root)
        fm_ckpt = args.fm_ckpt or args.handflow_root / "weights/handflow/handflow_denoiser.pt"
        config = args.config or args.handflow_root / "configs/inference.yaml"
        rgb_overlay = args.rgb_overlay_root or handflow.DEFAULT_RGB_OVERLAY_ROOT
        handflow.run_handflow_phase(
            samples,
            args.output_root,
            "hot3d",
            "test",
            fm_ckpt,
            config,
            handflow.torch.device(args.device),
            args.seed,
            args.overwrite,
            controlled_root,
            rgb_overlay,
        )

    for row in selected:
        seq = str(row["seq"])
        prediction = args.output_root / f"seq_{seq}" / "handflow.npz"
        validate_prediction(prediction, row, args.seed)
        atomic_json(
            args.output_root / f"seq_{seq}" / "fair_infill_audit.json",
            identities[seq],
        )


if __name__ == "__main__":
    main()
