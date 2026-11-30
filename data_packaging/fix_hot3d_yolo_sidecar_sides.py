#!/usr/bin/env python3
"""Build a HOT3D YOLO sidecar with conservative per-frame side repair.

The source sidecar is never modified.  A detection is reassigned only when:

* its current side has no valid primary GT hand;
* the opposite side has a valid primary GT hand; and
* its bbox confidently matches the opposite-side primary GT bbox.

All per-hand payloads are moved together.  When both sidecar slots contain the
same visible hand, the payload that matches primary GT better is retained and
the invalid-side duplicate is cleared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


SCHEMA = "hot3d_yolo_sidecar_gt_side_reassigned_v1"
HAND_NAMES = ("left", "right")
PAYLOAD_KEYS = (
    "bbx_xys",
    "f_imgseq",
    "detector_meta/boxes_xyxy",
    "detector_meta/scores",
    "detector_meta/track_ids",
    "mask/has_bbx_mask",
    "mask/has_f_imgseq_mask",
)


def _bbox_iou_xys(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a[2] <= 0 or b[2] <= 0:
        return 0.0
    a_lurb = np.r_[a[:2] - a[2] / 2.0, a[:2] + a[2] / 2.0]
    b_lurb = np.r_[b[:2] - b[2] / 2.0, b[:2] + b[2] / 2.0]
    wh = np.maximum(0.0, np.minimum(a_lurb[2:], b_lurb[2:]) - np.maximum(a_lurb[:2], b_lurb[:2]))
    intersection = float(np.prod(wh))
    union = float(a[2] ** 2 + b[2] ** 2 - intersection)
    return intersection / max(union, 1e-12)


def _normalized_center_distance(a: np.ndarray, b: np.ndarray) -> float:
    scale = max(float(a[2]), float(b[2]), 1e-12)
    return float(np.linalg.norm(np.asarray(a[:2], dtype=np.float64) - np.asarray(b[:2], dtype=np.float64)) / scale)


def _match_quality(det_bbox: np.ndarray, gt_bbox: np.ndarray) -> tuple[float, float]:
    return _bbox_iou_xys(det_bbox, gt_bbox), _normalized_center_distance(det_bbox, gt_bbox)


def _clear_slot(sidecar: h5py.File, frame: int, hand: int) -> None:
    for key in PAYLOAD_KEYS:
        dataset = sidecar[key]
        if key == "detector_meta/track_ids":
            dataset[frame, hand] = -1
        elif dataset.dtype == np.bool_:
            dataset[frame, hand] = False
        else:
            dataset[frame, hand] = 0


def _copy_slot(sidecar: h5py.File, frame: int, src_hand: int, dst_hand: int) -> None:
    payload = {key: np.array(sidecar[key][frame, src_hand], copy=True) for key in PAYLOAD_KEYS}
    for key, value in payload.items():
        sidecar[key][frame, dst_hand] = value


def _sidecar_slot_present(sidecar: h5py.File, frame: int, hand: int) -> bool:
    return bool(
        sidecar["mask/has_bbx_mask"][frame, hand]
        and sidecar["mask/has_f_imgseq_mask"][frame, hand]
        and sidecar["bbx_xys"][frame, hand, 2] > 0
    )


def _scan_file(
    anchor_path: Path,
    sidecar_path: Path,
    *,
    min_iou: float,
    max_center_distance: float,
    apply: bool,
) -> tuple[list[dict], Counter]:
    records: list[dict] = []
    counts: Counter = Counter()
    side_mode = "r+" if apply else "r"
    with h5py.File(anchor_path, "r") as anchor, h5py.File(sidecar_path, side_mode) as sidecar:
        length = min(
            len(anchor["mask/hand_valid_mask"]),
            len(sidecar["mask/has_bbx_mask"]),
        )
        gt_valid = anchor["mask/hand_valid_mask"][:length].astype(bool)
        gt_bbox = anchor["bbx_xys"][:length]
        det_bbox = sidecar["bbx_xys"][:length]
        det_present = (
            sidecar["mask/has_bbx_mask"][:length].astype(bool)
            & sidecar["mask/has_f_imgseq_mask"][:length].astype(bool)
            & (det_bbox[..., 2] > 0)
        )

        candidates = np.argwhere((~gt_valid) & det_present)
        for frame_np, src_np in candidates:
            frame = int(frame_np)
            src_hand = int(src_np)
            dst_hand = 1 - src_hand
            if not gt_valid[frame, dst_hand]:
                counts["no_opposite_gt"] += 1
                continue

            counts["candidate"] += 1
            src_iou, src_center_distance = _match_quality(
                det_bbox[frame, src_hand],
                gt_bbox[frame, dst_hand],
            )
            confident = src_iou >= min_iou and src_center_distance <= max_center_distance
            record = {
                "frame": frame,
                "from": HAND_NAMES[src_hand],
                "to": HAND_NAMES[dst_hand],
                "iou_to_gt": src_iou,
                "normalized_center_distance_to_gt": src_center_distance,
            }
            if not confident:
                counts["rejected_low_confidence"] += 1
                record["action"] = "rejected_low_confidence"
                records.append(record)
                continue

            dst_present = bool(det_present[frame, dst_hand])
            if dst_present:
                counts["collision"] += 1
                dst_iou, dst_center_distance = _match_quality(
                    det_bbox[frame, dst_hand],
                    gt_bbox[frame, dst_hand],
                )
                record["existing_dst_iou_to_gt"] = dst_iou
                record["existing_dst_normalized_center_distance_to_gt"] = dst_center_distance
                src_quality = (src_iou, -src_center_distance)
                dst_quality = (dst_iou, -dst_center_distance)
                if src_quality > dst_quality:
                    record["action"] = "replace_dst_and_clear_src"
                    counts["replaced_dst"] += 1
                    if apply:
                        _copy_slot(sidecar, frame, src_hand, dst_hand)
                else:
                    record["action"] = "keep_dst_and_clear_src"
                    counts["kept_dst"] += 1
                if apply:
                    _clear_slot(sidecar, frame, src_hand)
            else:
                record["action"] = "move_to_dst"
                counts["moved"] += 1
                if apply:
                    _copy_slot(sidecar, frame, src_hand, dst_hand)
                    _clear_slot(sidecar, frame, src_hand)

            counts["fixed"] += 1
            records.append(record)

        if apply and counts["fixed"]:
            sidecar.attrs["hot3d_yolo_side_fix_schema"] = SCHEMA
            sidecar.attrs["hot3d_yolo_side_fix_anchor_h5"] = str(anchor_path)
            sidecar.attrs["hot3d_yolo_side_fix_count"] = int(counts["fixed"])

    return records, counts


def _sequence_id(anchor_path: Path) -> int:
    return int(anchor_path.stem.removeprefix("seq_"))


def _mapping_hash(records: list[dict]) -> str:
    payload = json.dumps(records, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _collect_mapping(
    anchor_root: Path,
    sidecar_hot3d_root: Path,
    splits: list[str],
    *,
    min_iou: float,
    max_center_distance: float,
    apply: bool,
) -> tuple[list[dict], dict[str, dict]]:
    mapping: list[dict] = []
    split_stats: dict[str, dict] = {}
    for split in splits:
        aggregate: Counter = Counter()
        changed_files = 0
        anchor_paths = sorted((anchor_root / split).glob("seq_*.h5"))
        for index, anchor_path in enumerate(anchor_paths, start=1):
            seq_id = _sequence_id(anchor_path)
            sidecar_path = sidecar_hot3d_root / split / f"hot3dclip_{seq_id}.h5"
            if not sidecar_path.is_file():
                raise FileNotFoundError(f"Missing sidecar for {anchor_path}: {sidecar_path}")
            records, counts = _scan_file(
                anchor_path,
                sidecar_path,
                min_iou=min_iou,
                max_center_distance=max_center_distance,
                apply=apply,
            )
            for record in records:
                mapping.append({"split": split, "seq": seq_id, **record})
            aggregate.update(counts)
            changed_files += int(counts["fixed"] > 0)
            if index % 250 == 0:
                print(f"[{split}] {index}/{len(anchor_paths)}", flush=True)
        split_stats[split] = {
            "files": len(anchor_paths),
            "changed_files": changed_files,
            **{key: int(value) for key, value in sorted(aggregate.items())},
        }
    return mapping, split_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Original sidecar root containing hot3d/<split>.")
    parser.add_argument("--anchor-root", type=Path, required=True, help="Pre-infill HOT3D root containing <split>/seq_N.h5.")
    parser.add_argument("--output-root", type=Path, help="New sidecar root. Required unless --dry-run.")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--min-iou", type=float, default=0.10)
    parser.add_argument("--max-center-distance", type=float, default=0.50)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_hot3d = args.source_root / "hot3d"
    if not source_hot3d.is_dir():
        raise NotADirectoryError(source_hot3d)
    if not args.anchor_root.is_dir():
        raise NotADirectoryError(args.anchor_root)

    if args.dry_run:
        mapping, split_stats = _collect_mapping(
            args.anchor_root,
            source_hot3d,
            args.splits,
            min_iou=args.min_iou,
            max_center_distance=args.max_center_distance,
            apply=False,
        )
        print(json.dumps({"schema": SCHEMA, "stats": split_stats, "mapping_sha256": _mapping_hash(mapping)}, indent=2))
        return

    if args.output_root is None:
        raise ValueError("--output-root is required unless --dry-run")
    if args.output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output_root}")

    staging_root = args.output_root.with_name(f".{args.output_root.name}.building.{os.getpid()}")
    if staging_root.exists():
        raise FileExistsError(staging_root)
    staging_root.mkdir(parents=True)
    try:
        shutil.copytree(source_hot3d, staging_root / "hot3d", copy_function=shutil.copy2)
        mapping, split_stats = _collect_mapping(
            args.anchor_root,
            staging_root / "hot3d",
            args.splits,
            min_iou=args.min_iou,
            max_center_distance=args.max_center_distance,
            apply=True,
        )
        mapping_sha256 = _mapping_hash(mapping)
        manifest = {
            "schema": SCHEMA,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_root": str(args.source_root),
            "anchor_root": str(args.anchor_root),
            "output_root": str(args.output_root),
            "strategy": (
                "Reassign only detections stored on a primary-GT-invalid side when they "
                "confidently match the opposite primary-GT-valid side; move all per-hand "
                "payload fields atomically and deduplicate collisions by bbox match quality."
            ),
            "thresholds": {
                "min_iou": args.min_iou,
                "max_normalized_center_distance": args.max_center_distance,
            },
            "payload_keys": list(PAYLOAD_KEYS),
            "stats": split_stats,
            "mapping_sha256": mapping_sha256,
            "mapping": mapping,
        }
        manifest_path = staging_root / "hot3d_yolo_side_fix_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging_root.rename(args.output_root)
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise

    print(json.dumps({"output_root": str(args.output_root), "stats": split_stats, "mapping_sha256": mapping_sha256}, indent=2))


if __name__ == "__main__":
    main()
