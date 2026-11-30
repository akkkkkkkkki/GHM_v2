#!/usr/bin/env python3
"""Normalize HDF5 mask/has_img_mask datasets to frame-level shape (F,)."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def iter_h5_paths(paths: list[Path], max_files: int | None) -> list[Path]:
    h5_paths: list[Path] = []
    for path in paths:
        if path.is_file():
            if path.suffix.lower() == ".h5":
                h5_paths.append(path)
            continue
        if path.is_dir():
            h5_paths.extend(sorted(path.rglob("*.h5")))
    h5_paths = sorted(dict.fromkeys(h5_paths))
    if max_files is not None:
        h5_paths = h5_paths[:max_files]
    return h5_paths


def reduce_has_img_mask(
    value: np.ndarray,
    mode: str,
    allow_nonidentical: bool,
) -> tuple[np.ndarray, bool]:
    mask = np.asarray(value, dtype=np.bool_)
    if mask.ndim == 1:
        return mask, False
    if mask.ndim < 1:
        raise ValueError(f"expected at least 1D has_img_mask, got shape={mask.shape}")

    flat = mask.reshape(mask.shape[0], -1)
    if not allow_nonidentical and flat.shape[1] > 1:
        same = np.all(flat == flat[:, :1], axis=1)
        if not bool(np.all(same)):
            bad = np.flatnonzero(~same)[:10].tolist()
            raise ValueError(
                "non-identical per-hand/per-channel has_img_mask values; "
                f"shape={mask.shape}, first_bad_frames={bad}. "
                "Use --allow-nonidentical with --mode any/all/first if this is intended."
            )

    if mode == "first":
        reduced = flat[:, 0]
    elif mode == "any":
        reduced = flat.any(axis=1)
    elif mode == "all":
        reduced = flat.all(axis=1)
    else:
        raise ValueError(f"unsupported mode: {mode}")
    return reduced.astype(np.bool_, copy=False), True


def normalize_file(
    path: Path,
    write: bool,
    mode: str,
    allow_nonidentical: bool,
) -> str:
    open_mode = "r+" if write else "r"
    with h5py.File(path, open_mode) as h5f:
        if "mask" not in h5f or "has_img_mask" not in h5f["mask"]:
            return "missing"

        group = h5f["mask"]
        dataset = group["has_img_mask"]
        original_shape = tuple(dataset.shape)
        reduced, changed = reduce_has_img_mask(
            dataset[...],
            mode=mode,
            allow_nonidentical=allow_nonidentical,
        )
        if not changed:
            return "ok"

        if write:
            attrs = {key: dataset.attrs[key] for key in dataset.attrs}
            del group["has_img_mask"]
            new_dataset = group.create_dataset("has_img_mask", data=reduced, dtype=np.bool_)
            for key, value in attrs.items():
                new_dataset.attrs[key] = value
        return f"fixed {original_shape}->{tuple(reduced.shape)}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert HDF5 mask/has_img_mask from per-hand/per-channel shapes "
            "like (F, 2) to frame-level shape (F,)."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="HDF5 files or directories to scan recursively.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Modify files in place. Without this flag, only report planned changes.",
    )
    parser.add_argument(
        "--mode",
        choices=("first", "any", "all"),
        default="first",
        help="Reduction mode for non-1D masks. Default requires identical trailing values.",
    )
    parser.add_argument(
        "--allow-nonidentical",
        action="store_true",
        help="Allow reducing masks whose trailing values differ.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional limit for quick checks.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print errors and the final summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = iter_h5_paths(args.paths, args.max_files)
    if not paths:
        raise SystemExit("No .h5 files found.")

    counts: dict[str, int] = {"ok": 0, "missing": 0, "fixed": 0, "error": 0}
    for path in paths:
        try:
            status = normalize_file(
                path,
                write=args.write,
                mode=args.mode,
                allow_nonidentical=args.allow_nonidentical,
            )
        except Exception as exc:  # noqa: BLE001 - keep scanning and report all bad files.
            counts["error"] += 1
            print(f"[error] {path}: {exc}", flush=True)
            continue

        if status.startswith("fixed"):
            counts["fixed"] += 1
            if not args.quiet:
                action = "wrote" if args.write else "would_fix"
                print(f"[{action}] {path}: {status}", flush=True)
        else:
            counts[status] += 1

    mode = "write" if args.write else "dry-run"
    print(
        f"[summary] mode={mode} files={len(paths)} "
        f"fixed={counts['fixed']} ok={counts['ok']} "
        f"missing={counts['missing']} error={counts['error']}",
        flush=True,
    )
    if counts["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
