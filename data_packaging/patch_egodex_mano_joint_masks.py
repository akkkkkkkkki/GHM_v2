from __future__ import annotations

import argparse
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_ROOT = Path("/inspire/hdd/global_user/ky26130/120h5/ego/egodex/train")


@dataclass
class PatchResult:
    status: str
    detail: str = ""


def read_scalar_bool(group: h5py.Group, key: str) -> bool | None:
    if key not in group:
        return None
    value = group[key][()]
    return bool(np.asarray(value).item())


def replace_scalar_bool(group: h5py.Group, key: str, value: bool) -> None:
    if key in group:
        del group[key]
    group.create_dataset(key, data=np.bool_(value), dtype=np.bool_)


def patch_file(path: Path, *, apply: bool, require_joint3d: bool) -> PatchResult:
    mode = "r+" if apply else "r"
    with h5py.File(path, mode) as h5_file:
        has_joint_data = "joints_3d_c" in h5_file or "joints_3d_w" in h5_file
        if require_joint3d and not has_joint_data:
            return PatchResult("skip_no_joint3d")

        mask_group = h5_file.get("mask")
        if mask_group is None:
            if not apply:
                return PatchResult("would_create_mask_group")
            mask_group = h5_file.create_group("mask")

        desired = {
            "has_mano": False,
            "has_joint3d": True,
        }
        current: dict[str, bool | None] = {
            key: read_scalar_bool(mask_group, key)
            for key in desired
        }
        if current == desired:
            return PatchResult("already_correct")

        detail = " ".join(
            f"{key}:{current[key]}->{value}"
            for key, value in desired.items()
            if current[key] != value
        )
        if not apply:
            missing = [key for key, value in current.items() if value is None]
            return PatchResult(
                "would_create" if missing else "would_update",
                detail,
            )

        for key, value in desired.items():
            if current[key] != value:
                replace_scalar_bool(mask_group, key, value)
        return PatchResult("patched", detail)


def patch_file_worker(args: tuple[str, bool, bool]) -> tuple[str, str, str]:
    path_text, apply, require_joint3d = args
    path = Path(path_text)
    result = patch_file(path, apply=apply, require_joint3d=require_joint3d)
    return result.status, path.name, result.detail


def iter_h5_files(root: Path) -> list[Path]:
    root = root.expanduser()
    if root.is_file():
        return [root]
    return sorted(root.glob("*.h5"), key=lambda path: path.name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Patch materialized EgoDex HDF5 packages with scalar masks: "
            "mask/has_mano=False and mask/has_joint3d=True."
        )
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--apply", action="store_true", help="write changes")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of parallel worker processes",
    )
    parser.add_argument(
        "--no-require-joint3d",
        action="store_true",
        help="patch files even if joints_3d_c/w are missing",
    )
    args = parser.parse_args()

    files = iter_h5_files(args.root)
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise SystemExit(f"No .h5 files found under {args.root}")

    counts: dict[str, int] = {}
    examples: dict[str, tuple[str, str]] = {}
    worker_args = [
        (str(path), bool(args.apply), not args.no_require_joint3d)
        for path in files
    ]
    if args.workers <= 1:
        iterator = map(patch_file_worker, worker_args)
        for index, (status, name, detail) in enumerate(iterator, 1):
            counts[status] = counts.get(status, 0) + 1
            examples.setdefault(status, (name, detail))
            if index % 100 == 0 or index == len(files):
                print(f"[progress] {index}/{len(files)}", flush=True)
    else:
        with Pool(processes=args.workers) as pool:
            iterator = pool.imap_unordered(patch_file_worker, worker_args, chunksize=16)
            for index, (status, name, detail) in enumerate(iterator, 1):
                counts[status] = counts.get(status, 0) + 1
                examples.setdefault(status, (name, detail))
                if index % 100 == 0 or index == len(files):
                    print(f"[progress] {index}/{len(files)}", flush=True)

    action = "applied" if args.apply else "dry-run"
    print(f"[{action}] root={args.root} files={len(files)} workers={args.workers}")
    for status in sorted(counts):
        name, detail = examples[status]
        suffix = f" ({detail})" if detail else ""
        print(f"{status}: {counts[status]} example={name}{suffix}")


if __name__ == "__main__":
    main()
