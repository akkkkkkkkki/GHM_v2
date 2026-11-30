#!/usr/bin/env python3
"""Mask the single invalid projected left-hand frame in the HOT3D refit package."""

from __future__ import annotations

import argparse
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


DEFAULT_PATH = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit/hot3d/train/seq_1052.h5"
)
FRAME_INDEX = 130
HAND_INDEX = 0
ANOMALY_THRESHOLD_PX = 1.0e5
PATCH_SCHEMA = "hot3d_left_refit_invalid_projection_mask_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    return parser.parse_args()


def is_zero(value: np.ndarray) -> bool:
    return bool(np.count_nonzero(value) == 0)


def main() -> None:
    args = parse_args()
    path = args.path.expanduser().resolve()
    backup = path.with_name(path.name + ".before_invalid_projection_mask.bak")
    temporary = path.with_name(f".{path.name}.patch-{os.getpid()}.tmp")

    with h5py.File(path, "r") as h5_file:
        hand_valid = bool(h5_file["mask/hand_valid_mask"][FRAME_INDEX, HAND_INDEX])
        bbox_valid = bool(h5_file["mask/has_bbx_mask"][FRAME_INDEX, HAND_INDEX])
        bbox = np.asarray(h5_file["bbx_xys"][FRAME_INDEX, HAND_INDEX])
        tight_bbox = np.asarray(
            h5_file["bbx_tight_xys"][FRAME_INDEX, HAND_INDEX]
        )
        kp2d = np.asarray(h5_file["kp2d"][FRAME_INDEX, HAND_INDEX])

    already_patched = (
        not hand_valid
        and not bbox_valid
        and is_zero(bbox)
        and is_zero(tight_bbox)
        and is_zero(kp2d)
    )
    if already_patched:
        print(f"Already patched: {path}")
        return

    if not hand_valid or not bbox_valid:
        raise RuntimeError(
            "Refusing to patch an unexpected validity state: "
            f"hand_valid={hand_valid}, bbox_valid={bbox_valid}"
        )
    if not bool(np.isfinite(bbox).all()) or float(np.max(np.abs(bbox))) <= ANOMALY_THRESHOLD_PX:
        raise RuntimeError(
            "Refusing to patch because the expected extreme bbox is absent: "
            f"bbox={bbox.tolist()}"
        )

    if not backup.exists():
        shutil.copy2(path, backup)
    shutil.copy2(path, temporary)
    try:
        with h5py.File(temporary, "r+") as h5_file:
            h5_file["mask/hand_valid_mask"][FRAME_INDEX, HAND_INDEX] = False
            h5_file["mask/has_bbx_mask"][FRAME_INDEX, HAND_INDEX] = False
            h5_file["bbx_xys"][FRAME_INDEX, HAND_INDEX] = 0.0
            h5_file["bbx_tight_xys"][FRAME_INDEX, HAND_INDEX] = 0.0
            h5_file["kp2d"][FRAME_INDEX, HAND_INDEX] = 0.0
            h5_file.attrs["hot3d_left_refit_invalid_projection_patch"] = PATCH_SCHEMA
            h5_file.attrs["hot3d_left_refit_invalid_projection_frame"] = FRAME_INDEX
            h5_file.attrs["hot3d_left_refit_invalid_projection_hand"] = HAND_INDEX
            h5_file.attrs["hot3d_left_refit_invalid_projection_patched_at"] = (
                datetime.now(timezone.utc).isoformat()
            )
            h5_file.flush()
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()

    with h5py.File(path, "r") as h5_file:
        assert not bool(h5_file["mask/hand_valid_mask"][FRAME_INDEX, HAND_INDEX])
        assert not bool(h5_file["mask/has_bbx_mask"][FRAME_INDEX, HAND_INDEX])
        assert is_zero(np.asarray(h5_file["bbx_xys"][FRAME_INDEX, HAND_INDEX]))
        assert is_zero(np.asarray(h5_file["bbx_tight_xys"][FRAME_INDEX, HAND_INDEX]))
        assert is_zero(np.asarray(h5_file["kp2d"][FRAME_INDEX, HAND_INDEX]))

    print(f"Patched: {path}")
    print(f"Backup:  {backup}")


if __name__ == "__main__":
    main()
