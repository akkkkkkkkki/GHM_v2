#!/usr/bin/env python3
"""Reconcile stored HDF5 scene masks with saved first-frame RGB/XYZ content."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np


SUPPORTED_DATASETS = frozenset({"egodex", "show3d"})
SCENE_MASK_PATH = "condition_mask/has_scene_mask"


@dataclass(frozen=True)
class SceneMaskResult:
    path: str
    dataset_id: str
    status: str
    reason: str = ""


def _decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _dataset_id(h5_file: h5py.File) -> str:
    value = h5_file.attrs.get("dataset_id")
    if value is None and "meta" in h5_file:
        value = h5_file["meta"].attrs.get("dataset_id")
    return _decode_text(value or "").strip().lower()


def _grid_probe(dataset: h5py.Dataset, points_per_axis: int = 32) -> np.ndarray:
    height, width = int(dataset.shape[0]), int(dataset.shape[1])
    row_step = max(1, height // points_per_axis)
    col_step = max(1, width // points_per_axis)
    return np.asarray(dataset[::row_step, ::col_step, :])


def scene_content_is_valid(h5_file: h5py.File) -> tuple[bool, str]:
    """Check that a package contains a usable static RGB+XYZ scene pair."""
    for key in ("first_img", "xyzmap"):
        if key not in h5_file:
            return False, f"missing {key}"
        dataset = h5_file[key]
        if dataset.ndim != 3 or dataset.shape[-1] != 3:
            return False, f"invalid {key} shape={tuple(dataset.shape)}"
        if dataset.shape[0] <= 0 or dataset.shape[1] <= 0:
            return False, f"empty {key}"

    rgb_dataset = h5_file["first_img"]
    rgb_probe = _grid_probe(rgb_dataset)
    if np.issubdtype(rgb_probe.dtype, np.floating) and not np.isfinite(rgb_probe).all():
        return False, "first_img probe contains non-finite values"
    if not np.any(rgb_probe != 0):
        rgb_full = np.asarray(rgb_dataset)
        if np.issubdtype(rgb_full.dtype, np.floating) and not np.isfinite(rgb_full).all():
            return False, "first_img contains non-finite values"
        if not np.any(rgb_full != 0):
            return False, "first_img is all zero"

    xyz_dataset = h5_file["xyzmap"]
    xyz_probe = _grid_probe(xyz_dataset).astype(np.float32, copy=False)
    valid_xyz = np.isfinite(xyz_probe).all(axis=-1) & (xyz_probe[..., 2] > 0.0)
    if not np.any(valid_xyz):
        xyz_full = np.asarray(xyz_dataset, dtype=np.float32)
        valid_xyz = np.isfinite(xyz_full).all(axis=-1) & (xyz_full[..., 2] > 0.0)
        if not np.any(valid_xyz):
            return False, "xyzmap has no finite positive-depth point"

    return True, ""


def inspect_scene_mask(path: Path) -> SceneMaskResult:
    try:
        with h5py.File(path, "r") as h5_file:
            dataset_id = _dataset_id(h5_file)
            if dataset_id not in SUPPORTED_DATASETS:
                return SceneMaskResult(
                    str(path), dataset_id, "error", "unsupported or missing dataset_id"
                )
            if SCENE_MASK_PATH not in h5_file:
                return SceneMaskResult(
                    str(path), dataset_id, "error", f"missing {SCENE_MASK_PATH}"
                )
            scene_mask = h5_file[SCENE_MASK_PATH]
            length = int(h5_file.attrs.get("length", scene_mask.shape[0]))
            if tuple(scene_mask.shape) != (length,):
                return SceneMaskResult(
                    str(path),
                    dataset_id,
                    "error",
                    f"scene mask shape={tuple(scene_mask.shape)}, expected={(length,)}",
                )
            stored_mask = np.asarray(scene_mask, dtype=np.bool_)
            content_valid, reason = scene_content_is_valid(h5_file)
            if content_valid:
                status = "already_true" if bool(stored_mask.all()) else "would_enable"
                return SceneMaskResult(str(path), dataset_id, status)
            if bool(stored_mask.any()):
                return SceneMaskResult(
                    str(path), dataset_id, "error", f"enabled mask with invalid content: {reason}"
                )
            return SceneMaskResult(str(path), dataset_id, "invalid_content", reason)
    except Exception as exc:  # noqa: BLE001 - report every bad package in the preflight.
        return SceneMaskResult(str(path), "", "error", f"{type(exc).__name__}: {exc}")


def enable_scene_mask(path: Path) -> SceneMaskResult:
    preflight = inspect_scene_mask(path)
    if preflight.status == "already_true":
        return preflight
    if preflight.status != "would_enable":
        return SceneMaskResult(
            str(path), preflight.dataset_id, "error", f"write refused: {preflight.reason or preflight.status}"
        )

    try:
        with h5py.File(path, "r+") as h5_file:
            h5_file[SCENE_MASK_PATH][...] = True
            h5_file.flush()
            if not np.asarray(h5_file[SCENE_MASK_PATH], dtype=np.bool_).all():
                raise RuntimeError("scene mask verification failed after write")
        return SceneMaskResult(str(path), preflight.dataset_id, "enabled")
    except Exception as exc:  # noqa: BLE001 - preserve per-file diagnostics.
        return SceneMaskResult(
            str(path), preflight.dataset_id, "error", f"{type(exc).__name__}: {exc}"
        )


def _collect_files(roots: list[Path]) -> list[Path]:
    files: set[Path] = set()
    for root in roots:
        root = root.expanduser().resolve()
        if root.is_file():
            if root.suffix != ".h5":
                raise ValueError(f"Expected an H5 file: {root}")
            files.add(root)
            continue
        if not root.is_dir():
            raise FileNotFoundError(root)
        files.update(
            path.resolve()
            for path in root.rglob("*.h5")
            if not path.name.startswith(".")
        )
    return sorted(files)


def _run_parallel(function, paths: list[Path], workers: int) -> list[SceneMaskResult]:
    if workers == 1:
        return [function(path) for path in paths]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(function, paths, chunksize=16))


def _summary(results: list[SceneMaskResult]) -> dict[str, Any]:
    return {
        "files": len(results),
        "status": dict(sorted(Counter(result.status for result in results).items())),
        "datasets": dict(sorted(Counter(result.dataset_id for result in results).items())),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.write and args.limit is not None:
        parser.error("--limit cannot be combined with --write")
    return args


def main() -> int:
    args = parse_args()
    files = _collect_files(args.roots)
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        raise SystemExit("No H5 files found")

    print(f"[preflight] files={len(files)} workers={args.workers}", flush=True)
    results = _run_parallel(inspect_scene_mask, files, args.workers)
    summary = _summary(results)
    print(json.dumps(summary, sort_keys=True), flush=True)

    errors = [result for result in results if result.status == "error"]
    if errors:
        for result in errors[:20]:
            print(f"[error] {result.path}: {result.reason}", flush=True)
        print("[result] preflight failed; no files were modified", flush=True)
        return 1

    if not args.write:
        print("[result] dry run complete; no files were modified", flush=True)
    else:
        pending = [Path(result.path) for result in results if result.status == "would_enable"]
        print(f"[write] pending={len(pending)}", flush=True)
        write_results = _run_parallel(enable_scene_mask, pending, args.workers)
        write_errors = [result for result in write_results if result.status == "error"]
        results = [
            result for result in results if result.status != "would_enable"
        ] + write_results
        summary = _summary(results)
        print(json.dumps(summary, sort_keys=True), flush=True)
        if write_errors:
            for result in write_errors[:20]:
                print(f"[write-error] {result.path}: {result.reason}", flush=True)
            return 1
        print("[result] stored scene masks updated", flush=True)

    if args.report is not None:
        report_path = args.report.expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(
                {
                    "summary": summary,
                    "results": [asdict(result) for result in results],
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"[report] {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
