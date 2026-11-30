#!/usr/bin/env python3
"""Zero masked HOT3D v3 visual coordinates with compact, restorable backups.

The HOT3D v3 builder can retain very large projected coordinates for hands
whose projected bbox does not intersect the image.  Those slots are correctly
marked by ``mask/has_bbx_mask=False``, but model preprocessing touches bbox
values before applying that mask.  This utility makes the data contract
explicit: masked visual-coordinate slots contain zeros.

The default invocation is a read-only audit.  ``--apply`` writes a compact H5
backup containing only changed slots, patches each source H5 through a
same-directory temporary copy, and atomically replaces the source file.
``--restore BACKUP.h5`` restores the saved values in the same atomic manner.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Iterable

import h5py
import numpy as np


DEFAULT_ROOT = Path("/inspire/hdd/global_user/ky26130/hot3d_raw")
PATCH_SCHEMA = "hot3d_v3_zero_masked_visual_slots_v1"
BACKUP_SCHEMA = "hot3d_v3_masked_visual_slot_backup_v1"
PATCH_ATTRS = (
    "hot3d_v3_visual_slot_patch",
    "hot3d_v3_visual_slot_patch_time",
    "hot3d_v3_visual_slot_patch_backup",
)


@dataclass(frozen=True)
class TargetSpec:
    name: str
    directory: Path
    fields: tuple[str, ...]


@dataclass(frozen=True)
class PatchCandidate:
    spec_name: str
    path: Path
    fields: tuple[str, ...]
    indices: np.ndarray
    values: dict[str, np.ndarray]
    invalid_slots: int
    extreme_slots: int
    max_abs: float


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def target_specs(root: Path) -> tuple[TargetSpec, ...]:
    return (
        TargetSpec(
            name="main",
            directory=root / "main/train",
            fields=("bbx_xys", "bbx_tight_xys", "kp2d"),
        ),
        TargetSpec(
            name="gt_aug",
            directory=root / "sidecars/gt_aug/hot3d/train",
            fields=("bbx_xys",),
        ),
    )


def _slot_has_payload(array: np.ndarray) -> np.ndarray:
    if array.ndim < 2:
        raise ValueError(f"Expected a hand-slot array, got shape={array.shape}")
    payload = (~np.isfinite(array)) | (array != 0)
    if payload.ndim == 2:
        return payload
    return payload.any(axis=tuple(range(2, payload.ndim)))


def _slot_is_extreme(array: np.ndarray, threshold: float) -> np.ndarray:
    extreme = np.abs(array) > threshold
    if extreme.ndim == 2:
        return extreme
    return extreme.any(axis=tuple(range(2, extreme.ndim)))


def inspect_candidate(
    spec: TargetSpec,
    path: Path,
    *,
    extreme_threshold: float,
) -> PatchCandidate:
    with h5py.File(path, "r") as h5_file:
        if "mask/has_bbx_mask" not in h5_file:
            raise KeyError(f"Missing mask/has_bbx_mask in {path}")
        valid = np.asarray(h5_file["mask/has_bbx_mask"], dtype=np.bool_)
        if valid.ndim != 2 or valid.shape[-1] != 2:
            raise ValueError(
                f"Expected has_bbx_mask shape (L, 2) in {path}, got {valid.shape}"
            )
        invalid = ~valid
        changed = np.zeros_like(invalid)
        extreme = np.zeros_like(invalid)
        max_abs = 0.0
        values: dict[str, np.ndarray] = {}
        arrays: dict[str, np.ndarray] = {}
        for field in spec.fields:
            if field not in h5_file:
                raise KeyError(f"Missing {field} in {path}")
            array = np.asarray(h5_file[field])
            if array.shape[:2] != valid.shape:
                raise ValueError(
                    f"Expected {field} prefix {valid.shape} in {path}, got {array.shape}"
                )
            arrays[field] = array
            changed |= invalid & _slot_has_payload(array)
            extreme |= invalid & _slot_is_extreme(array, extreme_threshold)
            finite = np.isfinite(array)
            if bool(finite.any()):
                max_abs = max(max_abs, float(np.max(np.abs(array[finite]))))

        indices = np.argwhere(changed).astype(np.int32, copy=False)
        for field, array in arrays.items():
            values[field] = array[indices[:, 0], indices[:, 1]].copy()
    return PatchCandidate(
        spec_name=spec.name,
        path=path,
        fields=spec.fields,
        indices=indices,
        values=values,
        invalid_slots=int(invalid.sum()),
        extreme_slots=int(extreme.sum()),
        max_abs=max_abs,
    )


def discover_candidates(
    root: Path,
    *,
    extreme_threshold: float,
) -> tuple[list[PatchCandidate], dict[str, dict[str, int | float]]]:
    candidates: list[PatchCandidate] = []
    summary: dict[str, dict[str, int | float]] = {}
    for spec in target_specs(root):
        paths = sorted(spec.directory.glob("*.h5"))
        if not paths:
            raise RuntimeError(f"No H5 files found in {spec.directory}")
        stats: dict[str, int | float] = {
            "files": len(paths),
            "files_to_patch": 0,
            "invalid_slots": 0,
            "changed_slots": 0,
            "extreme_slots": 0,
            "max_abs": 0.0,
        }
        for file_index, path in enumerate(paths, start=1):
            candidate = inspect_candidate(
                spec,
                path,
                extreme_threshold=extreme_threshold,
            )
            stats["invalid_slots"] += candidate.invalid_slots
            stats["extreme_slots"] += candidate.extreme_slots
            stats["max_abs"] = max(float(stats["max_abs"]), candidate.max_abs)
            if candidate.indices.size:
                candidates.append(candidate)
                stats["files_to_patch"] += 1
                stats["changed_slots"] += int(candidate.indices.shape[0])
            if file_index % 500 == 0:
                print(
                    f"[audit] target={spec.name} files={file_index}/{len(paths)}",
                    flush=True,
                )
        summary[spec.name] = stats
    return candidates, summary


def _fsync_file(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_patch_file(
    candidate: PatchCandidate,
    *,
    backup_path: Path,
    patched_at: str,
) -> None:
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=f".{candidate.path.name}.visual-slot-patch-",
        suffix=".tmp",
        dir=candidate.path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_text)
    try:
        shutil.copy2(candidate.path, temporary)
        with h5py.File(temporary, "r+") as h5_file:
            rows = candidate.indices[:, 0]
            hands = candidate.indices[:, 1]
            for field in candidate.fields:
                array = np.asarray(h5_file[field])
                array[rows, hands] = 0
                h5_file[field][...] = array
            h5_file.attrs[PATCH_ATTRS[0]] = PATCH_SCHEMA
            h5_file.attrs[PATCH_ATTRS[1]] = patched_at
            h5_file.attrs[PATCH_ATTRS[2]] = str(backup_path)
            h5_file.flush()
        _fsync_file(temporary)
        os.replace(temporary, candidate.path)
        _fsync_directory(candidate.path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_backup_group(
    backup: h5py.File,
    candidate: PatchCandidate,
) -> h5py.Group:
    target_group = backup.require_group(candidate.spec_name)
    group = target_group.create_group(candidate.path.name)
    group.attrs["source_path"] = str(candidate.path)
    group.create_dataset("indices", data=candidate.indices, compression="gzip")
    fields_group = group.create_group("fields")
    for field, values in candidate.values.items():
        fields_group.create_dataset(field, data=values, compression="gzip")
    backup.flush()
    return group


def apply_candidates(
    candidates: Iterable[PatchCandidate],
    *,
    root: Path,
    backup_path: Path,
) -> dict[str, int | str]:
    candidates = list(candidates)
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    in_progress = backup_path.with_name(backup_path.name + ".inprogress")
    if backup_path.exists() or in_progress.exists():
        raise FileExistsError(
            f"Refusing to overwrite backup: {backup_path} or {in_progress}"
        )
    patched_at = datetime.now(timezone.utc).isoformat()
    patched_files = 0
    patched_slots = 0
    try:
        with h5py.File(in_progress, "w") as backup:
            backup.attrs["schema"] = BACKUP_SCHEMA
            backup.attrs["patch_schema"] = PATCH_SCHEMA
            backup.attrs["raw_root"] = str(root)
            backup.attrs["started_at"] = patched_at
            backup.attrs["complete"] = False
            for file_index, candidate in enumerate(candidates, start=1):
                group = _write_backup_group(backup, candidate)
                _atomic_patch_file(
                    candidate,
                    backup_path=backup_path,
                    patched_at=patched_at,
                )
                group.attrs["patched"] = True
                backup.flush()
                patched_files += 1
                patched_slots += int(candidate.indices.shape[0])
                if file_index % 100 == 0 or file_index == len(candidates):
                    print(
                        f"[patch] files={file_index}/{len(candidates)} "
                        f"slots={patched_slots}",
                        flush=True,
                    )
            backup.attrs["completed_at"] = datetime.now(timezone.utc).isoformat()
            backup.attrs["complete"] = True
            backup.attrs["patched_files"] = patched_files
            backup.attrs["patched_slots"] = patched_slots
            backup.flush()
        _fsync_file(in_progress)
        os.replace(in_progress, backup_path)
        _fsync_directory(backup_path.parent)
    except Exception:
        print(f"[patch] interrupted backup retained at {in_progress}", flush=True)
        raise
    return {
        "patched_files": patched_files,
        "patched_slots": patched_slots,
        "backup": str(backup_path),
    }


def _atomic_restore_file(group: h5py.Group) -> None:
    source = Path(str(group.attrs["source_path"]))
    indices = np.asarray(group["indices"], dtype=np.int64)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=f".{source.name}.visual-slot-restore-",
        suffix=".tmp",
        dir=source.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_text)
    try:
        shutil.copy2(source, temporary)
        with h5py.File(temporary, "r+") as h5_file:
            rows = indices[:, 0]
            hands = indices[:, 1]
            for field, dataset in group["fields"].items():
                array = np.asarray(h5_file[field])
                array[rows, hands] = np.asarray(dataset)
                h5_file[field][...] = array
            for attr in PATCH_ATTRS:
                if attr in h5_file.attrs:
                    del h5_file.attrs[attr]
            h5_file.flush()
        _fsync_file(temporary)
        os.replace(temporary, source)
        _fsync_directory(source.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def restore_backup(path: Path) -> dict[str, int | str]:
    restored_files = 0
    restored_slots = 0
    with h5py.File(path, "r") as backup:
        if str(backup.attrs.get("schema", "")) != BACKUP_SCHEMA:
            raise ValueError(f"Unexpected backup schema in {path}")
        for target_name in sorted(backup.keys()):
            target_group = backup[target_name]
            for file_name in sorted(target_group.keys()):
                group = target_group[file_name]
                _atomic_restore_file(group)
                restored_files += 1
                restored_slots += int(group["indices"].shape[0])
                if restored_files % 100 == 0:
                    print(
                        f"[restore] files={restored_files} slots={restored_slots}",
                        flush=True,
                    )
    return {
        "restored_files": restored_files,
        "restored_slots": restored_slots,
        "backup": str(path),
    }


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _fsync_file(temporary)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--restore", type=Path, default=None)
    parser.add_argument("--backup", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--extreme-threshold", type=float, default=1.0e5)
    args = parser.parse_args()
    if args.apply and args.restore is not None:
        parser.error("--apply and --restore are mutually exclusive")
    if args.extreme_threshold <= 0:
        parser.error("--extreme-threshold must be positive")
    return args


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    if args.restore is not None:
        result = restore_backup(args.restore.expanduser().resolve())
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return

    candidates, audit = discover_candidates(
        root,
        extreme_threshold=float(args.extreme_threshold),
    )
    result: dict = {
        "schema": PATCH_SCHEMA,
        "root": str(root),
        "mode": "apply" if args.apply else "audit",
        "extreme_threshold": float(args.extreme_threshold),
        "audit": audit,
        "candidate_files": len(candidates),
        "candidate_slots": sum(int(item.indices.shape[0]) for item in candidates),
    }
    if args.apply:
        stamp = utc_timestamp()
        backup = args.backup or (
            root / "manifests/invalid_visual_slot_backups" / f"{PATCH_SCHEMA}_{stamp}.h5"
        )
        result["apply"] = apply_candidates(
            candidates,
            root=root,
            backup_path=backup.expanduser().resolve(),
        )
        report = args.report or (
            root / "manifests" / f"{PATCH_SCHEMA}_{stamp}.json"
        )
        _atomic_write_json(report.expanduser().resolve(), result)
        result["report"] = str(report.expanduser().resolve())
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
