#!/usr/bin/env python3
"""Score HandFlow on the frozen HOT3D all-hand off-image infill protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WORKSPACE = ROOT.parent
DEFAULT_MANIFEST = (
    WORKSPACE
    / "outputs/hot3d_fair_infill/protocols/hot3d_test_shared_yolo_offimage_v2.json"
)
DEFAULT_BASE = WORKSPACE / "outputs/handflow_hot3d_all333_shared_ours_yolo"
DEFAULT_OVERRIDE = (
    WORKSPACE / "outputs/hot3d_fair_infill/handflow_shared_yolo_allhands_v1/seed_0"
)
DEFAULT_OUTPUT = (
    WORKSPACE / "outputs/hot3d_fair_infill/handflow_shared_yolo_allhands_v1/metrics"
)
SCHEMA = "handflow_hot3d_fair_infill_metrics_v1"
AUDIT_SCHEMA = "handflow_hot3d_fair_infill_prediction_audit_v1"
HAND_ORDER = ("left", "right")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--base-prediction-root", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--override-root", type=Path, default=DEFAULT_OVERRIDE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--exclude-seq306-right-126-133",
        action="store_true",
        help="Apply the same seven-frame exclusion as the existing comparison.",
    )
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def mask_from_indices(row: dict[str, Any], key: str) -> np.ndarray:
    mask = np.zeros((int(row["length"]), 2), dtype=bool)
    for side, hand in enumerate(HAND_ORDER):
        mask[np.asarray(row[key][hand], dtype=np.int64), side] = True
    return mask


def detector_path(row: dict[str, Any]) -> Path:
    return Path(row["bbox_overlay"]).resolve().parent / "detections.npz"


def raw_detection_mask(row: dict[str, Any]) -> np.ndarray:
    path = detector_path(row)
    with np.load(path, allow_pickle=False) as payload:
        mask = np.asarray(payload["detection_mask"], dtype=bool)
    expected = (int(row["length"]), 2)
    if mask.shape != expected:
        raise ValueError(f"{path}: expected detection mask {expected}, got {mask.shape}")
    return mask


def exclusion() -> dict[str, Any]:
    return {
        "seq": "306",
        "side": "right",
        "side_index": 1,
        "start": 126,
        "end_exclusive": 133,
        "reason": "user-requested exclusion of catastrophic Dyn-HaMR full gap",
        "applied_to_every_method": True,
    }


def expected_audit(
    row: dict[str, Any], manifest_path: Path, manifest: dict[str, Any], seed: int
) -> dict[str, Any]:
    raw_path = detector_path(row)
    return {
        "schema": AUDIT_SCHEMA,
        "seq": str(row["seq"]),
        "seed": seed,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "selection_sha256": manifest["selection_sha256"],
        "target_mask_sha256": row["target_mask_sha256"],
        "observed_mask_sha256": row["observed_mask_sha256"],
        "raw_detector_artifact": str(raw_path),
        "raw_detector_artifact_sha256": sha256(raw_path),
    }


def prediction_source(
    row: dict[str, Any],
    manifest_path: Path,
    manifest: dict[str, Any],
    base_root: Path,
    override_root: Path,
    seed: int,
) -> tuple[Path, str]:
    observed = mask_from_indices(row, "observed_indices")
    raw = raw_detection_mask(row)
    affected = bool(np.any(raw != observed))
    if affected:
        if np.any((raw != observed) & ~mask_from_indices(row, "target_indices")):
            raise RuntimeError(f"seq_{row['seq']}: observation drift outside targets")
        path = override_root / f"seq_{row['seq']}" / "handflow.npz"
        audit_path = override_root / f"seq_{row['seq']}" / "fair_infill_audit.json"
        if not audit_path.is_file():
            raise FileNotFoundError(
                f"Controlled rerun required for seq_{row['seq']}: {audit_path}"
            )
        actual = read_json(audit_path)
        expected = expected_audit(row, manifest_path, manifest, seed)
        if actual != expected:
            raise RuntimeError(f"Stale controlled rerun audit: {audit_path}")
        return path, "controlled_rerun"
    return base_root / f"seq_{row['seq']}" / "handflow.npz", "verified_base_cache"


def load_prediction_c0(
    row: dict[str, Any],
    path: Path,
    seed: int,
    source: str,
    override_root: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    from script.eval_metrics.c0_rollout_metrics import (
        batch_extrinsics,
        camera_points_to_c0,
    )
    from script.eval_metrics.h5_sample import load_eval_sample

    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as payload:
        joints = torch.from_numpy(np.asarray(payload["joints_cam"], dtype=np.float32))
        detected = torch.from_numpy(
            np.asarray(payload["detection_valid"], dtype=bool)
        )
        stored_seed = int(payload["seed"].item())
        detector_source = str(payload["detector_source"].item())
        detector_artifact = Path(str(payload["shared_detector_artifact"].item())).resolve()
        stored_length = int(payload["length"].item())
        hand_order = tuple(str(value) for value in payload["hand_order"].tolist())
    length = int(row["length"])
    if joints.shape != (length, 2, 21, 3) or detected.shape != (length, 2):
        raise ValueError(
            f"{path}: bad prediction shapes {tuple(joints.shape)}, {tuple(detected.shape)}"
        )
    if stored_length != length or stored_seed != seed:
        raise ValueError(
            f"{path}: length/seed mismatch ({stored_length}, {stored_seed})"
        )
    if detector_source != "shared_external" or hand_order != HAND_ORDER:
        raise ValueError(
            f"{path}: detector/hand-order mismatch ({detector_source}, {hand_order})"
        )
    expected_detector = (
        override_root / "controlled_detector" / f"seq_{row['seq']}" / "detections.npz"
        if source == "controlled_rerun"
        else detector_path(row)
    ).resolve()
    if detector_artifact != expected_detector:
        raise RuntimeError(
            f"{path}: detector artifact {detector_artifact} != {expected_detector}"
        )
    target = torch.from_numpy(mask_from_indices(row, "target_indices"))
    if bool((detected & target).any()):
        raise RuntimeError(f"{path}: target detection leaked into HandFlow input")
    sample = load_eval_sample(Path(row["filled_gt_h5"]))
    c0 = camera_points_to_c0(
        joints[None], batch_extrinsics(sample["T_w2c_raw"], torch.device("cpu"))
    )[0].cpu()
    return c0, detected


def markdown(report: dict[str, Any]) -> str:
    def fmt(value: Any) -> str:
        return "—" if value is None else f"{float(value):.2f}"

    lines = [
        "# HandFlow HOT3D frozen-mask infill evaluation",
        "",
        "HandFlow 使用与主比较相同的 frozen shared-YOLO target/observation manifest；"
        "预测关节由逐帧相机坐标转换到 GT-extrinsic C0 后统一计分。",
        "",
        "| Scope | Valid/Requested | Coverage | C0 MPJPE | Wrist L2 | Root-rel MPJPE | PA-MPJPE | Gap-W | Gap-WA | Boundary vel. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope in ("primary_anchored", "all_targets", "left", "right", "two_sided"):
        row = report["scopes"][scope]
        coverage = row["prediction_coverage"]
        lines.append(
            "| "
            + " | ".join(
                (
                    scope,
                    f"{row['valid_hand_frames']}/{row['requested_hand_frames']}",
                    "—" if coverage is None else f"{100.0 * coverage:.1f}%",
                    fmt(row["mpjpe_abs_mm"]),
                    fmt(row["wrist_l2_mm"]),
                    fmt(row["mpjpe_root_relative_mm"]),
                    fmt(row["pa_mpjpe_mm"]),
                    fmt(row["gap_w_mpjpe_mm"]),
                    fmt(row["gap_wa_mpjpe_mm"]),
                    fmt(row["boundary_velocity_error_mm"]),
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            f"- 复用缓存：{report['cache_audit']['reused_sequences']} 个序列。",
            f"- 受控重跑：{report['cache_audit']['rerun_sequences']} 个序列 / "
            f"{report['cache_audit']['cleared_target_detector_slots']} 个 target 检测槽。",
            f"- Seed：{report['inference']['seed']}。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    from model.mano_endecoder import MANOEnDecoder
    from script.eval_metrics import eval_hot3d_ckpt_infill_fair as fair

    args = parse_args()
    for key in ("manifest", "base_prediction_root", "override_root", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.seed != 0:
        raise ValueError(
            "This scorer currently combines controlled reruns with the verified "
            "seed-0 base cache, so --seed must be 0."
        )
    manifest = read_json(args.manifest)
    if manifest.get("schema") != fair.ALL_HANDS_MANIFEST_SCHEMA:
        raise ValueError(f"Unsupported manifest schema: {manifest.get('schema')}")

    sources = []
    missing = []
    affected_rows = []
    for row in manifest["sequences"]:
        try:
            path, source = prediction_source(
                row,
                args.manifest,
                manifest,
                args.base_prediction_root,
                args.override_root,
                args.seed,
            )
        except FileNotFoundError as error:
            missing.append(str(error))
            continue
        if not path.is_file():
            missing.append(str(path))
        sources.append((row, path, source))
        if source == "controlled_rerun":
            affected_rows.append(row)
    print(
        json.dumps(
            {
                "sequences": len(manifest["sequences"]),
                "reused": sum(source == "verified_base_cache" for _, _, source in sources),
                "controlled_reruns": len(affected_rows),
                "missing": len(missing),
                "seed": args.seed,
            },
            indent=2,
        ),
        flush=True,
    )
    if missing:
        raise FileNotFoundError("Missing/stale HandFlow inputs:\n" + "\n".join(missing[:20]))
    if args.check_only:
        return

    endecoder = MANOEnDecoder(mano_assets_root=fair.MANO_ASSETS).cpu().eval()
    scored = {scope: [] for scope in fair.SCOPES}
    per_sequence = []
    exclusion_spec = exclusion() if args.exclude_seq306_right_126_133 else None
    for row, path, source in sources:
        pred, detected = load_prediction_c0(
            row, path, args.seed, source, args.override_root
        )
        gt = fair.gt_joints_c0(row, endecoder)
        observed = fair.row_observed_mask(row)
        scopes = {}
        for scope in fair.SCOPES:
            requested = fair.scope_mask(row, scope)
            if exclusion_spec is not None and str(row["seq"]) == exclusion_spec["seq"]:
                requested[
                    exclusion_spec["start"] : exclusion_spec["end_exclusive"],
                    exclusion_spec["side_index"],
                ] = False
            value = fair.score_one(pred, gt, requested, observed, row)
            scored[scope].append(value)
            scopes[scope] = value
        per_sequence.append(
            {
                "seq": str(row["seq"]),
                "prediction": str(path),
                "prediction_source": source,
                "input_detected_hand_frames": int(detected.sum()),
                "scopes": scopes,
            }
        )
        print(f"[handflow-score] seq_{row['seq']} ({source})", flush=True)

    selected_frames = int(manifest["selected_frames"])
    selected_segments = int(manifest["selected_segments"])
    if exclusion_spec is not None:
        selected_frames -= exclusion_spec["end_exclusive"] - exclusion_spec["start"]
        selected_segments -= 1
    cleared = sum(
        int(
            (
                raw_detection_mask(row)
                & mask_from_indices(row, "target_indices")
            ).sum()
        )
        for row in affected_rows
    )
    report = {
        "schema": SCHEMA,
        "dataset": "hot3d",
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "selection": {
            "selection_sha256": manifest["selection_sha256"],
            "selected_frames": selected_frames,
            "selected_segments": selected_segments,
            "sequence_count": int(manifest["target_sequence_count"]),
        },
        "target_hands": ["left", "right"],
        "observation_source": "frozen shared-YOLO + target-cleared HandFlow HaMeR frontend",
        "coordinate_frame": "GT-extrinsic C0",
        "exclusion": exclusion_spec,
        "aggregation": {
            "frame_weighted": "Each finite requested target hand-frame has equal weight.",
            "equal_gap_macro": "Every evaluable contiguous requested gap has equal weight.",
        },
        "inference": {
            "method": "HandFlow official checkpoint",
            "seed": args.seed,
            "base_prediction_root": str(args.base_prediction_root),
            "controlled_override_root": str(args.override_root),
        },
        "cache_audit": {
            "reused_sequences": sum(
                source == "verified_base_cache" for _, _, source in sources
            ),
            "rerun_sequences": len(affected_rows),
            "cleared_target_detector_slots": cleared,
        },
        "scopes": {scope: fair.aggregate(scored[scope]) for scope in fair.SCOPES},
        "per_sequence": per_sequence,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output_dir / "metrics.json", report)
    (args.output_dir / "metrics.md").write_text(markdown(report), encoding="utf-8")
    print(args.output_dir / "metrics.md", flush=True)


if __name__ == "__main__":
    main()
