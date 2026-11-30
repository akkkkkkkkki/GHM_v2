"""Patch HOT3D HDF5 files with a per-hand HaMeR feature validity mask.

This keeps mask/has_img_mask as a frame-level (F,) image-existence mask and
adds mask/has_f_imgseq_mask as a per-hand (F, 2) feature mask. Invalid
f_imgseq hand slots can also be zeroed to prevent accidental direct use.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_ROOTS = [
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego/hot3d",
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego_img/hot3d",
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v5/hot3d",
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v5/hot3d",
]


def bbox_intersects_image(bbx_xys: np.ndarray, width: float, height: float) -> np.ndarray:
    cx = bbx_xys[..., 0]
    cy = bbx_xys[..., 1]
    size = bbx_xys[..., 2]
    x1 = cx - size / 2.0
    y1 = cy - size / 2.0
    x2 = cx + size / 2.0
    y2 = cy + size / 2.0
    return (x2 > 0.0) & (y2 > 0.0) & (x1 < width) & (y1 < height)


def bbox_inside_ratio(bbx_xys: np.ndarray, width: float, height: float) -> np.ndarray:
    cx = bbx_xys[..., 0]
    cy = bbx_xys[..., 1]
    size = bbx_xys[..., 2]
    x1 = cx - size / 2.0
    y1 = cy - size / 2.0
    x2 = cx + size / 2.0
    y2 = cy + size / 2.0

    ix1 = np.maximum(x1, 0.0)
    iy1 = np.maximum(y1, 0.0)
    ix2 = np.minimum(x2, width)
    iy2 = np.minimum(y2, height)
    inter_w = np.maximum(0.0, ix2 - ix1)
    inter_h = np.maximum(0.0, iy2 - iy1)
    area = np.maximum(size * size, 1e-6)
    return (inter_w * inter_h) / area


def reduce_frame_mask(mask: np.ndarray, length: int) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.shape == (length,):
        return mask
    if mask.shape == (length, 1):
        return mask[:, 0]
    if mask.shape[0] == length:
        return mask.reshape(length, -1).all(axis=1)
    raise ValueError(f"cannot normalize has_img_mask shape {mask.shape} for length={length}")


def infer_image_size(h5_file: h5py.File) -> tuple[float, float]:
    if "first_img" in h5_file and h5_file["first_img"].ndim >= 2:
        shape = h5_file["first_img"].shape
        return float(shape[1]), float(shape[0])
    return 1408.0, 1408.0


def compute_mask(
    h5_file: h5py.File,
    *,
    inside_ratio_threshold: float | None,
) -> np.ndarray:
    bbx_xys = np.asarray(h5_file["bbx_xys"][...], dtype=np.float32)
    length = int(bbx_xys.shape[0])
    if bbx_xys.shape[1:] != (2, 3):
        raise ValueError(f"expected bbx_xys shape (F,2,3), got {bbx_xys.shape}")

    if "mask/hand_valid_mask" in h5_file:
        hand_valid = np.asarray(h5_file["mask/hand_valid_mask"][...], dtype=bool)
    else:
        hand_valid = np.ones((length, 2), dtype=bool)
    if hand_valid.shape != (length, 2):
        raise ValueError(f"expected hand_valid_mask shape {(length, 2)}, got {hand_valid.shape}")

    if "mask/has_img_mask" in h5_file:
        has_img = reduce_frame_mask(np.asarray(h5_file["mask/has_img_mask"][...], dtype=bool), length)
    else:
        has_img = np.ones(length, dtype=bool)

    width, height = infer_image_size(h5_file)
    finite_bbx = np.isfinite(bbx_xys).all(axis=-1)
    positive_scale = bbx_xys[..., 2] > 0.0
    if inside_ratio_threshold is None:
        image_ok = bbox_intersects_image(bbx_xys, width, height)
    else:
        image_ok = bbox_inside_ratio(bbx_xys, width, height) >= inside_ratio_threshold

    return has_img[:, None] & hand_valid & finite_bbx & positive_scale & image_ok


def replace_dataset(group: h5py.Group, key: str, data: np.ndarray) -> None:
    if key in group:
        del group[key]
    group.create_dataset(key, data=data, dtype=np.bool_)


def zero_invalid_f_imgseq(h5_file: h5py.File, valid_mask: np.ndarray) -> int:
    if "f_imgseq" not in h5_file:
        return 0
    f_imgseq = h5_file["f_imgseq"]
    if f_imgseq.shape[:2] != valid_mask.shape:
        raise ValueError(f"f_imgseq shape {f_imgseq.shape} incompatible with mask {valid_mask.shape}")

    invalid = ~valid_mask
    frames = np.where(invalid.any(axis=1))[0]
    zeroed = 0
    for frame_idx in frames:
        hand_idxs = np.where(invalid[frame_idx])[0]
        if hand_idxs.size:
            f_imgseq[frame_idx, hand_idxs, :] = 0
            zeroed += int(hand_idxs.size)
    return zeroed


def patch_file(
    path: Path,
    *,
    dry_run: bool,
    zero_features: bool,
    inside_ratio_threshold: float | None,
) -> dict[str, Any]:
    mode = "r" if dry_run else "r+"
    with h5py.File(path, mode) as h5_file:
        valid_mask = compute_mask(h5_file, inside_ratio_threshold=inside_ratio_threshold)
        invalid_count = int((~valid_mask).sum())

        old_same = False
        old_false = None
        if "mask/has_f_imgseq_mask" in h5_file:
            old = np.asarray(h5_file["mask/has_f_imgseq_mask"][...], dtype=bool)
            old_false = int((~old).sum())
            old_same = old.shape == valid_mask.shape and bool(np.array_equal(old, valid_mask))

        feat_nonzero_invalid = None
        if "f_imgseq" in h5_file:
            f_imgseq = h5_file["f_imgseq"]
            bad_frames = np.where((~valid_mask).any(axis=1))[0]
            count = 0
            for frame_idx in bad_frames:
                hand_idxs = np.where(~valid_mask[frame_idx])[0]
                if hand_idxs.size:
                    values = np.asarray(f_imgseq[frame_idx, hand_idxs, :])
                    count += int((np.abs(values).sum(axis=-1) > 1e-6).sum())
            feat_nonzero_invalid = count

        zeroed = 0
        if not dry_run:
            mask_group = h5_file.require_group("mask")
            replace_dataset(mask_group, "has_f_imgseq_mask", valid_mask)
            if zero_features:
                zeroed = zero_invalid_f_imgseq(h5_file, valid_mask)

        return {
            "path": str(path),
            "frames": int(valid_mask.shape[0]),
            "invalid_slots": invalid_count,
            "old_same": old_same,
            "old_false": old_false,
            "feat_nonzero_invalid": feat_nonzero_invalid,
            "zeroed_slots": zeroed,
        }


def iter_h5_files(roots: list[Path], splits: list[str]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        for split in splits:
            split_dir = root / split
            if split_dir.exists():
                files.extend(sorted(split_dir.glob("*.h5")))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", type=Path, default=[Path(p) for p in DEFAULT_ROOTS])
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--apply", action="store_true", help="Write changes. Default is dry-run.")
    parser.add_argument("--no-zero-features", action="store_true", help="Only write the mask; do not zero f_imgseq.")
    parser.add_argument(
        "--inside-ratio-threshold",
        type=float,
        default=None,
        help="Require this fraction of bbox area inside the image. Default only requires intersection.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N files.")
    parser.add_argument("--verbose", action="store_true", help="Print every processed file.")
    args = parser.parse_args()

    files = iter_h5_files(args.roots, args.splits)
    if args.limit is not None:
        files = files[: args.limit]

    totals = {
        "files": 0,
        "frames": 0,
        "invalid_slots": 0,
        "feat_nonzero_invalid": 0,
        "zeroed_slots": 0,
        "already_same": 0,
    }
    examples: list[str] = []
    for path in files:
        result = patch_file(
            path,
            dry_run=not args.apply,
            zero_features=not args.no_zero_features,
            inside_ratio_threshold=args.inside_ratio_threshold,
        )
        totals["files"] += 1
        totals["frames"] += result["frames"]
        totals["invalid_slots"] += result["invalid_slots"]
        totals["feat_nonzero_invalid"] += int(result["feat_nonzero_invalid"] or 0)
        totals["zeroed_slots"] += result["zeroed_slots"]
        totals["already_same"] += int(result["old_same"])
        line = (
            f"{path} frames={result['frames']} invalid={result['invalid_slots']} "
            f"old_false={result['old_false']} nonzero_invalid={result['feat_nonzero_invalid']} "
            f"zeroed={result['zeroed_slots']}"
        )
        if args.verbose:
            status = "dry-run" if not args.apply else "patched"
            print(f"[{status}] {line}")
        elif len(examples) < 8 and (result["invalid_slots"] or not result["old_same"]):
            examples.append(line)

    if examples:
        print("EXAMPLES")
        for line in examples:
            print(line)

    print(
        "SUMMARY "
        f"mode={'apply' if args.apply else 'dry-run'} files={totals['files']} "
        f"frames={totals['frames']} invalid_slots={totals['invalid_slots']} "
        f"nonzero_invalid={totals['feat_nonzero_invalid']} zeroed_slots={totals['zeroed_slots']} "
        f"already_same={totals['already_same']}"
    )


if __name__ == "__main__":
    main()
