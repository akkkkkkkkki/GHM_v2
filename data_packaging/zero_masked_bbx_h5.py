#!/usr/bin/env python3
"""Zero bbox payloads wherever mask/has_bbx_mask is false."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def process_file(path: Path, apply: bool) -> tuple[int, int, float]:
    mode = "r+" if apply else "r"
    with h5py.File(path, mode) as handle:
        if "bbx_xys" not in handle or "mask/has_bbx_mask" not in handle:
            return 0, 0, 0.0

        bbox_ds = handle["bbx_xys"]
        mask = np.asarray(handle["mask/has_bbx_mask"], dtype=bool)
        if bbox_ds.shape != (*mask.shape, 3):
            raise ValueError(
                f"{path}: bbx_xys shape {bbox_ds.shape} does not match "
                f"has_bbx_mask shape {mask.shape}"
            )

        bbox = np.asarray(bbox_ds)
        valid_bbox = bbox[mask]
        if valid_bbox.size and not np.isfinite(valid_bbox).all():
            raise ValueError(f"{path}: mask=true bbox contains non-finite values")

        masked_nonzero = (~mask) & np.any(bbox != 0, axis=-1)
        count = int(masked_nonzero.sum())
        max_abs = float(np.max(np.abs(bbox[masked_nonzero]))) if count else 0.0
        if apply and count:
            bbox[~mask] = 0
            bbox_ds[...] = bbox
        return 1, count, max_abs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    paths = sorted({path for root in args.roots for path in root.rglob("*.h5")})
    h5_files = changed_files = masked_hands = 0
    global_max = 0.0
    for path in paths:
        recognized, count, max_abs = process_file(path, apply=args.apply)
        h5_files += recognized
        if count:
            changed_files += 1
            masked_hands += count
            global_max = max(global_max, max_abs)

    action = "applied" if args.apply else "dry-run"
    print(
        f"[{action}] scanned_paths={len(paths)} recognized_h5={h5_files} "
        f"changed_files={changed_files} masked_hands={masked_hands} "
        f"max_abs_before={global_max:.9g}"
    )


if __name__ == "__main__":
    main()
