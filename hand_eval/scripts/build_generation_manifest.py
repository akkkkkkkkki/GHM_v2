#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable

import h5py


ARTIFACT_NAMES = {
    "genhand": ("genhand_pt", "predict_output.pt"),
    "latentact": ("latentact_npy", "predicted_motion.npy"),
    "mdm": ("mdm_pt", "mano_prediction_and_gt.pt"),
}
SEQ_PATTERN = re.compile(r"^seq[_-]?(\d+)$", re.IGNORECASE)
ROLLOUT_PATTERN = re.compile(r"^rollout[_-]?(\d+)$", re.IGNORECASE)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def _artifacts(root: Path, filename: str) -> list[Path]:
    root = root.expanduser().resolve()
    if root.is_file():
        if root.name != filename:
            raise ValueError(f"Expected {filename}, got {root}")
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Artifact root does not exist: {root}")
    return sorted(path.resolve() for path in root.rglob(filename))


def _sidecar(method: str, artifact: Path) -> tuple[Path, dict[str, Any]]:
    filename = {
        "genhand": "input_sample.info.json",
        "latentact": "metadata.json",
        "mdm": "metadata.json",
    }[method]
    path = artifact.with_name(filename)
    return path, _read_json(path)


def _mdm_embedded_metadata(artifact: Path) -> dict[str, Any]:
    """Read provenance saved directly in a Hand-MDM prediction payload.

    Older Hand-MDM sampling scripts do not always emit ``metadata.json``, but
    they do retain the source H5 path in ``mano_prediction_and_gt.pt``.
    """

    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            f"{artifact} has no usable metadata sidecar and torch is required "
            "to read its embedded source_path; run the builder in genmo"
        ) from error
    payload = torch.load(artifact, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key in (
        "sample_path",
        "source_path",
        "h5",
        "seed",
        "fps",
        "index",
        "sequence_id",
        "seq_id",
    ):
        value = payload.get(key)
        if isinstance(value, (str, int, float)):
            result[key] = value
    return result


def _artifact_metadata(method: str, artifact: Path) -> tuple[Path, dict[str, Any]]:
    sidecar_path, metadata = _sidecar(method, artifact)
    if method == "mdm" and not any(
        isinstance(metadata.get(key), str) and metadata[key]
        for key in ("sample_path", "source_path", "h5")
    ):
        embedded = _mdm_embedded_metadata(artifact)
        metadata = {**embedded, **metadata}
    return sidecar_path, metadata


def _condition_id(artifact: Path, metadata: dict[str, Any]) -> str:
    for key in ("sample_path", "source_path", "h5"):
        value = metadata.get(key)
        if isinstance(value, str) and value:
            match = SEQ_PATTERN.match(Path(value.split("#", 1)[0]).stem)
            if match:
                return f"seq_{int(match.group(1))}"
    for parent in (artifact.parent, *artifact.parents):
        match = SEQ_PATTERN.match(parent.name)
        if match:
            return f"seq_{int(match.group(1))}"
    meta = metadata.get("meta")
    if isinstance(meta, dict) and meta.get("seq_id") is not None:
        return f"seq_{int(meta['seq_id'])}"
    for key in ("index", "sequence_id", "seq_id"):
        if metadata.get(key) is not None:
            return f"seq_{int(metadata[key])}"
    raise ValueError(f"Cannot infer seq_* condition id for {artifact}")


def _rollout_id(artifact: Path, metadata: dict[str, Any]) -> str:
    if metadata.get("seed") is not None:
        return f"seed_{int(metadata['seed'])}"
    for part in reversed(artifact.parts):
        match = ROLLOUT_PATTERN.match(part)
        if match:
            return f"rollout_{int(match.group(1))}"
    return "rollout_0"


def _h5_path(metadata: dict[str, Any], artifact: Path) -> Path:
    for key in ("sample_path", "source_path", "h5"):
        value = metadata.get(key)
        if isinstance(value, str) and value:
            path = Path(value.split("#", 1)[0]).expanduser().resolve()
            if path.is_file():
                return path
    raise ValueError(
        f"Cannot infer an existing GT H5 for {artifact}; add "
        "sample_path/source_path/h5 to its metadata"
    )


def _entries_for_method(
    method: str,
    roots: Iterable[Path],
    *,
    prediction_fps: float,
    gt_fps: float,
    allow_missing_object_point: bool,
    protocol: str,
) -> list[dict[str, Any]]:
    adapter, filename = ARTIFACT_NAMES[method]
    entries: list[dict[str, Any]] = []
    for root in roots:
        artifacts = _artifacts(root, filename)
        if not artifacts:
            raise FileNotFoundError(f"No {filename} found under {root}")
        for artifact in artifacts:
            sidecar_path, metadata = _artifact_metadata(method, artifact)
            fps = float(metadata.get("fps", prediction_fps))
            h5_path = _h5_path(metadata, artifact)
            resolved_gt_fps = float(gt_fps)
            source_fps: float | None = None
            if protocol == "latentact_30step":
                with h5py.File(h5_path, "r") as handle:
                    resolved_gt_fps = float(handle.attrs.get("fps", gt_fps))
                    source_fps = float(
                        handle.attrs.get("source_fps", resolved_gt_fps)
                    )
                fps = source_fps if method == "latentact" else resolved_gt_fps
            entry: dict[str, Any] = {
                "method": method,
                "condition_id": _condition_id(artifact, metadata),
                "rollout_id": _rollout_id(artifact, metadata),
                "adapter": adapter,
                "prediction_path": str(artifact),
                "fps": fps,
                "gt_h5": str(h5_path),
                "gt_fps": resolved_gt_fps,
                "gt_start_frame": 0,
            }
            options: dict[str, Any] = {}
            if allow_missing_object_point:
                options["allow_missing_object_point"] = True
            if method == "latentact":
                options["metadata_path"] = str(sidecar_path.resolve())
                if protocol == "latentact_30step":
                    options["use_predicted_camera_rotation"] = True
            if protocol == "latentact_30step":
                options.update(
                    {
                        "evaluation_protocol": protocol,
                        "native_window_steps": 30,
                        "holoassist_source_fps": source_fps,
                    }
                )
            if options:
                entry["options"] = options
            entries.append(entry)
    return entries


def build_manifest(
    *,
    output: str | Path,
    genhand_roots: Iterable[str | Path] = (),
    latentact_roots: Iterable[str | Path] = (),
    mdm_roots: Iterable[str | Path] = (),
    genhand_fps: float = 30.0,
    latentact_fps: float = 5.0,
    mdm_fps: float = 30.0,
    gt_fps: float = 30.0,
    allow_missing_object_point: bool = False,
    protocol: str = "full_sequence",
) -> dict[str, Any]:
    if protocol not in {"full_sequence", "latentact_30step"}:
        raise ValueError("protocol must be full_sequence or latentact_30step")
    method_roots = {
        "genhand": [Path(root) for root in genhand_roots],
        "latentact": [Path(root) for root in latentact_roots],
        "mdm": [Path(root) for root in mdm_roots],
    }
    if not any(method_roots.values()):
        raise ValueError("Provide at least one method root")
    prediction_fps = {
        "genhand": float(genhand_fps),
        "latentact": float(latentact_fps),
        "mdm": float(mdm_fps),
    }
    entries: list[dict[str, Any]] = []
    for method, roots in method_roots.items():
        if roots:
            entries.extend(
                _entries_for_method(
                    method,
                    roots,
                    prediction_fps=prediction_fps[method],
                    gt_fps=float(gt_fps),
                    allow_missing_object_point=allow_missing_object_point,
                    protocol=protocol,
                )
            )
    entries.sort(
        key=lambda item: (item["method"], item["condition_id"], item["rollout_id"])
    )
    seen: set[tuple[str, str, str]] = set()
    duplicates: list[tuple[str, str, str]] = []
    for entry in entries:
        key = (entry["method"], entry["condition_id"], entry["rollout_id"])
        if key in seen:
            duplicates.append(key)
        seen.add(key)
    if duplicates:
        raise ValueError(
            "Duplicate method/condition/rollout ids were discovered: "
            f"{sorted(set(duplicates))}. Ensure every stochastic run records a unique "
            "seed in metadata or in a rollout_* parent directory."
        )

    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "geometric_generation_metrics_manifest_v2",
        "protocol": protocol,
        "entries": entries,
    }
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Discover GenHand, LatentAct, and Hand-MDM generation artifacts and "
            "write a geometric-metrics manifest. Roots may be repeated for seed runs."
        )
    )
    parser.add_argument("--genhand-root", type=Path, action="append", default=[])
    parser.add_argument("--latentact-root", type=Path, action="append", default=[])
    parser.add_argument("--mdm-root", type=Path, action="append", default=[])
    parser.add_argument("--genhand-fps", type=float, default=30.0)
    parser.add_argument("--latentact-fps", type=float, default=5.0)
    parser.add_argument("--mdm-fps", type=float, default=30.0)
    parser.add_argument(
        "--protocol",
        choices=("full_sequence", "latentact_30step"),
        default="full_sequence",
        help=(
            "latentact_30step reads per-sample HoloAssist source_fps, evaluates "
            "30 native timestamps, and enables LatentAct predicted camera rotation"
        ),
    )
    parser.add_argument(
        "--gt-fps",
        type=float,
        default=30.0,
        help="ARCTIC GT frame rate; written explicitly for every entry",
    )
    parser.add_argument(
        "--allow-missing-object-point",
        action="store_true",
        help=(
            "Allow datasets without object_coord_ratio. Object-distance and "
            "closest-object orientation metrics will be unavailable."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_manifest(
        output=args.output,
        genhand_roots=args.genhand_root,
        latentact_roots=args.latentact_root,
        mdm_roots=args.mdm_root,
        genhand_fps=args.genhand_fps,
        latentact_fps=args.latentact_fps,
        mdm_fps=args.mdm_fps,
        gt_fps=args.gt_fps,
        allow_missing_object_point=args.allow_missing_object_point,
        protocol=args.protocol,
    )
    entries = payload["entries"]
    output = args.output.expanduser().resolve()
    method_roots = {
        "genhand": args.genhand_root,
        "latentact": args.latentact_root,
        "mdm": args.mdm_root,
    }
    counts = {
        method: sum(entry["method"] == method for entry in entries)
        for method in method_roots
        if method_roots[method]
    }
    print(f"Wrote {len(entries)} entries to {output}")
    print("Counts: " + ", ".join(f"{key}={value}" for key, value in counts.items()))


if __name__ == "__main__":
    main()
