from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from script.eval_metrics.rgb_overlay import sequence_overlay_signature


SCHEMA_VERSION = 1
EVALUATOR_VERSION = "image_baseline_metrics_v1"


def canonical_path(value: str | Path | None) -> str | None:
    if value is None:
        return None
    return str(Path(value).expanduser().resolve())


def file_identity(
    path: Path | None, *, content_hash: bool = False
) -> dict[str, Any] | None:
    """Describe one input without hashing multi-gigabyte model/H5 files."""

    if path is None:
        return None
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    result: dict[str, Any] = {
        "path": str(resolved),
        "size": stat.st_size,
    }
    if content_hash:
        digest = hashlib.sha256()
        with resolved.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result["sha256"] = digest.hexdigest()
    else:
        result["mtime_ns"] = stat.st_mtime_ns
    return result


def detector_manifest_path(bbox_sample_path: Path | None) -> Path | None:
    if bbox_sample_path is None or bbox_sample_path.name != "bbox_overlay.h5":
        return None
    candidate = bbox_sample_path.parent / "manifest.json"
    return candidate if candidate.is_file() else None


def mano_assets_identity(root_value: str | Path) -> dict[str, Any]:
    root = Path(root_value).expanduser().resolve()
    files = {}
    for relative in ("models/MANO_LEFT.pkl", "models/MANO_RIGHT.pkl"):
        path = root / relative
        files[relative] = (
            file_identity(path)
            if path.is_file()
            else {"path": str(path), "missing": True}
        )
    return {"root": str(root), "files": files}


def estimator_identity(args: Any) -> dict[str, Any]:
    if args.baseline == "hawor":
        checkpoint = Path(args.hawor_checkpoint)
        return {
            "root": canonical_path(args.hawor_root),
            "checkpoint": file_identity(checkpoint),
            "min_chunk_len": int(args.min_chunk_len),
        }
    if args.baseline == "wilor":
        checkpoint = Path(args.wilor_checkpoint)
        return {
            "root": canonical_path(args.wilor_root),
            "checkpoint": file_identity(checkpoint),
            "camera_mode": str(args.camera_mode),
            "fast": bool(args.fast),
            "rescale_factor": float(args.rescale_factor),
            "batch_size": int(args.batch_size),
            "manotorch_site_packages": canonical_path(args.manotorch_site_packages),
        }
    raise ValueError(f"Unsupported baseline: {args.baseline}")


def model_runtime_identity(args: Any) -> dict[str, Any]:
    return {
        "estimator": estimator_identity(args),
        "mano_assets": mano_assets_identity(args.mano_assets_root),
        "python_executable": file_identity(Path(sys.executable)),
    }


def sequence_identity(
    args: Any,
    *,
    dataset: str,
    split: str,
    seq: str,
    h5_path: Path,
    bbox_sample_path: Path | None,
    gt_sample_path: Path | None,
    expected_fps: float,
    expected_gt_geometry_schema: str,
) -> dict[str, Any]:
    """Build the complete, run-tag-independent identity of one baseline result."""

    manifest_path = detector_manifest_path(bbox_sample_path)
    bbox_is_detector_overlay = manifest_path is not None
    runtime_identity = model_runtime_identity(args)
    identity = {
        "schema_version": SCHEMA_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "baseline": str(args.baseline),
        "dataset": dataset,
        "split": split,
        "seq": str(seq),
        "protocol": str(getattr(args, "protocol", None) or "unspecified"),
        "hand": str(args.hand),
        "eval_world": bool(getattr(args, "eval_world", False)),
        "eval_fps": float(expected_fps),
        "max_frames": getattr(args, "max_frames", None),
        "gt_geometry_schema": expected_gt_geometry_schema,
        "mano_assets": runtime_identity["mano_assets"],
        "image_root": canonical_path(args.image_root),
        "python_executable": runtime_identity["python_executable"],
        "image_h5": file_identity(h5_path),
        "gt_h5": file_identity(gt_sample_path),
        # Detector overlays are small, so content hashing is cheap and avoids
        # treating a mere timestamp touch as a different crop definition. GT
        # package H5 files can be much larger and use their size/mtime instead.
        "bbox_h5": file_identity(
            bbox_sample_path, content_hash=bbox_is_detector_overlay
        ),
        "detector_manifest": file_identity(manifest_path, content_hash=True),
        "estimator": runtime_identity["estimator"],
    }
    overlay_signature = sequence_overlay_signature(dataset, split, seq)
    if overlay_signature is not None:
        identity["rgb_overlay_signature"] = overlay_signature
    return identity


def identity_digest(identity: dict[str, Any]) -> str:
    encoded = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def cache_path(cache_root: Path, identity: dict[str, Any]) -> Path:
    digest = identity_digest(identity)
    return (
        cache_root.expanduser().resolve()
        / str(identity["baseline"])
        / str(identity["dataset"])
        / str(identity["split"])
        / str(identity["protocol"])
        / f"seq_{identity['seq']}"
        / f"{digest}.json"
    )


def load_current(path: Path, identity: dict[str, Any]) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    metadata = payload.get("sequence_cache")
    if not isinstance(metadata, dict) or metadata.get("identity") != identity:
        return None
    return payload


def save_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def attach_cache_metadata(
    metrics: dict[str, Any], identity: dict[str, Any], path: Path
) -> dict[str, Any]:
    result = dict(metrics)
    result.pop("metrics_json", None)
    result["sequence_cache"] = {
        "identity": identity,
        "path": str(path),
    }
    return result


@contextmanager
def cache_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def detector_read_lock(bbox_sample_path: Path | None) -> Iterator[None]:
    """Pin one v2 detector overlay while an estimator reads its crops."""

    if bbox_sample_path is None or bbox_sample_path.name != "bbox_overlay.h5":
        yield
        return
    out_dir = bbox_sample_path.parent
    lock_path = out_dir.parent / f".{out_dir.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
