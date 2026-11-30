#!/usr/bin/env python3
"""Retarget HoloAssist sidecar provenance after moving base H5 from v5 to v6."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from typing import Any

import h5py


DEFAULT_OFFLINE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand"
)
EXPECTED_BY_SPLIT = {"train": 32989, "val": 4890}
SIDECAR_DIRS = ("hamer_gt_h5", "hamer_gtaug_h5", "hamer_yolo_h5")

_OLD_ROOT = Path()
_NEW_ROOT = Path()
_WRITE = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-root", type=Path, default=DEFAULT_OFFLINE_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=5000)
    parser.add_argument("--write", action="store_true")
    return parser.parse_args()


def decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def retarget_path(value: Any, old_root: Path, new_root: Path) -> Path:
    path = Path(decode(value))
    try:
        relative = path.relative_to(old_root)
    except ValueError:
        try:
            path.relative_to(new_root)
        except ValueError as exc:
            raise ValueError(
                f"source path is outside both old/new HoloAssist roots: {path}"
            ) from exc
        return path
    return new_root / relative


def init_worker(old_root: str, new_root: str, write: bool) -> None:
    global _OLD_ROOT, _NEW_ROOT, _WRITE
    _OLD_ROOT = Path(old_root)
    _NEW_ROOT = Path(new_root)
    _WRITE = write


def set_attr(attrs: h5py.AttributeManager, key: str, value: Any) -> bool:
    current = attrs.get(key)
    if current is not None and decode(current) == decode(value):
        return False
    if _WRITE:
        attrs[key] = value
    return True


def retarget_sidecar(path_text: str) -> tuple[str, str, str]:
    path = Path(path_text)
    mode = "r+" if _WRITE else "r"
    try:
        changed = False
        with h5py.File(path, mode) as handle:
            attrs = handle.attrs
            cache_key = decode(attrs.get("cache_key", ""))
            if not cache_key or cache_key != path.stem:
                raise ValueError(
                    f"cache_key={cache_key!r} does not match filename {path.stem!r}"
                )
            if "source_h5" not in attrs:
                raise ValueError("missing source_h5")
            source = retarget_path(attrs["source_h5"], _OLD_ROOT, _NEW_ROOT)
            if not source.is_file():
                raise FileNotFoundError(source)
            stat = source.stat()
            changed |= set_attr(attrs, "source_h5", str(source))
            changed |= set_attr(attrs, "source_size", int(stat.st_size))
            changed |= set_attr(attrs, "source_mtime_ns", int(stat.st_mtime_ns))

            if "gt_bbox_source_h5" in attrs:
                gt_source = retarget_path(
                    attrs["gt_bbox_source_h5"], _OLD_ROOT, _NEW_ROOT
                )
                if not gt_source.is_file():
                    raise FileNotFoundError(gt_source)
                gt_stat = gt_source.stat()
                changed |= set_attr(attrs, "gt_bbox_source_h5", str(gt_source))
                changed |= set_attr(
                    attrs, "gt_bbox_source_size", int(gt_stat.st_size)
                )
                changed |= set_attr(
                    attrs, "gt_bbox_source_mtime_ns", int(gt_stat.st_mtime_ns)
                )
            if _WRITE and changed:
                handle.flush()
        return ("changed" if changed else "unchanged"), path_text, ""
    except Exception as exc:  # noqa: BLE001 - report all bad sidecars together.
        return "error", path_text, f"{type(exc).__name__}: {exc}"


def atomic_write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def retarget_manifests(
    sidecar_roots: list[Path], old_root: Path, new_root: Path, write: bool
) -> tuple[int, int]:
    files = changed_files = 0
    for sidecar_root in sidecar_roots:
        for path in sorted(sidecar_root.glob("*/manifest.shard_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise ValueError(f"{path}: expected a row list")
            changed = False
            for row in payload:
                source = retarget_path(row["source"], old_root, new_root)
                if not source.is_file():
                    raise FileNotFoundError(source)
                source_text = str(source)
                if str(row["source"]) != source_text:
                    row["source"] = source_text
                    changed = True
            if changed and write:
                atomic_write_json(path, payload)
            files += 1
            changed_files += int(changed)
    return files, changed_files


def main() -> int:
    args = parse_args()
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")

    old_root = args.offline_root / "mano_hand_transl_v5/holoassist"
    new_root = args.offline_root / "mano_hand_transl_v6/holoassist"
    if old_root.exists():
        raise SystemExit(f"Old base root still exists: {old_root}")
    if not new_root.is_dir():
        raise SystemExit(f"New base root is missing: {new_root}")

    sidecar_roots = [args.offline_root / name / "holoassist" for name in SIDECAR_DIRS]
    jobs: list[str] = []
    for split, expected in EXPECTED_BY_SPLIT.items():
        base_count = sum(1 for _ in (new_root / split).glob("seq_*.h5"))
        if base_count != expected:
            raise SystemExit(
                f"base/{split}: found {base_count}, expected {expected}"
            )
        for sidecar_root in sidecar_roots:
            paths = sorted((sidecar_root / split).glob("*.h5"))
            if len(paths) != expected:
                raise SystemExit(
                    f"{sidecar_root}/{split}: found {len(paths)}, expected {expected}"
                )
            jobs.extend(str(path) for path in paths)

    selected_jobs = jobs[: args.limit] if args.limit is not None else jobs
    print(
        f"mode={'WRITE' if args.write else 'DRY-RUN'} "
        f"base=37879 sidecars={len(jobs)} selected={len(selected_jobs)}",
        flush=True,
    )
    counts = {"changed": 0, "unchanged": 0, "error": 0}
    errors: list[tuple[str, str]] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(str(old_root), str(new_root), args.write),
    ) as executor:
        results = executor.map(retarget_sidecar, selected_jobs, chunksize=32)
        for index, (status, path, error) in enumerate(results, start=1):
            counts[status] += 1
            if status == "error" and len(errors) < 20:
                errors.append((path, error))
            if args.progress_every > 0 and (
                index % args.progress_every == 0 or index == len(selected_jobs)
            ):
                print(f"Progress {index}/{len(selected_jobs)}: {counts}", flush=True)

    for path, error in errors:
        print(f"ERROR {path}: {error}", file=sys.stderr)
    if counts["error"]:
        return 1

    if args.limit is None:
        manifest_files, changed_manifests = retarget_manifests(
            sidecar_roots, old_root, new_root, args.write
        )
        print(
            f"Manifests: files={manifest_files} changed={changed_manifests}",
            flush=True,
        )
    print(f"Summary: {counts}", flush=True)
    if not args.write:
        print("Dry-run only; pass --write to update provenance.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
