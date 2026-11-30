#!/usr/bin/env python3
"""Rebuild HOT3D YOLO sidecars with GT-based one-to-one hand assignment.

Unlike v1, assignment is recomputed for every detected crop.  It does not
assume the detector side is correct when both amodal GT hands are valid.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


SCHEMA = "hot3d_yolo_sidecar_gt_bipartite_reassigned_v2"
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
    a_lo = a[:2] - a[2] / 2.0
    a_hi = a[:2] + a[2] / 2.0
    b_lo = b[:2] - b[2] / 2.0
    b_hi = b[:2] + b[2] / 2.0
    wh = np.maximum(0.0, np.minimum(a_hi, b_hi) - np.maximum(a_lo, b_lo))
    intersection = float(np.prod(wh))
    union = float(a[2] ** 2 + b[2] ** 2 - intersection)
    return intersection / max(union, 1e-12)


def _normalized_center_distance(a: np.ndarray, b: np.ndarray) -> float:
    scale = max(float(a[2]), float(b[2]), 1e-12)
    return float(np.linalg.norm(np.asarray(a[:2]) - np.asarray(b[:2])) / scale)


def _match_quality(det_bbox: np.ndarray, gt_bbox: np.ndarray) -> tuple[float, float]:
    return _bbox_iou_xys(det_bbox, gt_bbox), _normalized_center_distance(det_bbox, gt_bbox)


def _is_confident(quality: tuple[float, float], min_iou: float, max_center_distance: float) -> bool:
    return quality[0] >= min_iou and quality[1] <= max_center_distance


def _best_assignment(
    source_hands: list[int],
    det_bboxes: np.ndarray,
    gt_bboxes: np.ndarray,
    gt_valid: np.ndarray,
    *,
    min_iou: float,
    max_center_distance: float,
) -> tuple[tuple[int, ...], list[list[tuple[float, float]]]]:
    """Assign each detection to -1/left/right with unique non-negative targets."""
    qualities = [
        [_match_quality(det_bboxes[src], gt_bboxes[dst]) for dst in range(2)]
        for src in source_hands
    ]
    best_targets: tuple[int, ...] | None = None
    best_rank: tuple[float, ...] | None = None
    for targets in itertools.product((-1, 0, 1), repeat=len(source_hands)):
        assigned = [target for target in targets if target >= 0]
        if len(assigned) != len(set(assigned)):
            continue
        valid = True
        for det_idx, target in enumerate(targets):
            if target < 0:
                continue
            if not gt_valid[target] or not _is_confident(
                qualities[det_idx][target], min_iou, max_center_distance
            ):
                valid = False
                break
        if not valid:
            continue

        matched = sum(target >= 0 for target in targets)
        total_iou = sum(qualities[i][target][0] for i, target in enumerate(targets) if target >= 0)
        total_distance = sum(qualities[i][target][1] for i, target in enumerate(targets) if target >= 0)
        unchanged = sum(target == source_hands[i] for i, target in enumerate(targets))
        # Prefer maximum confident coverage, then geometric agreement.  The
        # original detector side is only a final exact-tie fallback.
        rank = (float(matched), total_iou, -total_distance, float(unchanged))
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_targets = targets
    assert best_targets is not None
    return best_targets, qualities


def _slot_present(sidecar: h5py.File, frame: int, hand: int) -> bool:
    return bool(
        sidecar["mask/has_bbx_mask"][frame, hand]
        and sidecar["mask/has_f_imgseq_mask"][frame, hand]
        and sidecar["bbx_xys"][frame, hand, 2] > 0
    )


def _read_payload(sidecar: h5py.File, frame: int, hand: int) -> dict[str, np.ndarray]:
    return {key: np.array(sidecar[key][frame, hand], copy=True) for key in PAYLOAD_KEYS}


def _clear_slot(sidecar: h5py.File, frame: int, hand: int) -> None:
    for key in PAYLOAD_KEYS:
        dataset = sidecar[key]
        if key == "detector_meta/track_ids":
            dataset[frame, hand] = -1
        elif dataset.dtype == np.bool_:
            dataset[frame, hand] = False
        else:
            dataset[frame, hand] = 0


def _write_payload(sidecar: h5py.File, frame: int, hand: int, payload: dict[str, np.ndarray]) -> None:
    for key, value in payload.items():
        sidecar[key][frame, hand] = value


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
    with h5py.File(anchor_path, "r") as anchor, h5py.File(sidecar_path, "r+" if apply else "r") as sidecar:
        length = min(len(anchor["bbx_xys"]), len(sidecar["bbx_xys"]))
        gt_bboxes = anchor["bbx_xys"][:length].astype(np.float64)
        gt_valid = anchor["mask/hand_valid_mask"][:length].astype(bool)
        gt_valid &= np.isfinite(gt_bboxes).all(axis=-1) & (gt_bboxes[..., 2] > 0)

        for frame in range(length):
            source_hands = [hand for hand in range(2) if _slot_present(sidecar, frame, hand)]
            counts["frames"] += 1
            counts["detected_slots"] += len(source_hands)
            if not source_hands:
                continue

            det_bboxes = sidecar["bbx_xys"][frame].astype(np.float64)
            targets, qualities = _best_assignment(
                source_hands,
                det_bboxes,
                gt_bboxes[frame],
                gt_valid[frame],
                min_iou=min_iou,
                max_center_distance=max_center_distance,
            )
            unchanged = all(target == source for source, target in zip(source_hands, targets))
            if unchanged:
                counts["unchanged_frames"] += 1
                continue

            payloads = [_read_payload(sidecar, frame, source) for source in source_hands]
            if apply:
                for hand in range(2):
                    _clear_slot(sidecar, frame, hand)
                for payload, target in zip(payloads, targets):
                    if target >= 0:
                        _write_payload(sidecar, frame, target, payload)

            moved = sum(target >= 0 and target != source for source, target in zip(source_hands, targets))
            cleared = sum(target < 0 for target in targets)
            counts["changed_frames"] += 1
            counts["moved_slots"] += moved
            counts["cleared_unmatched_slots"] += cleared
            if len(source_hands) == 2 and tuple(targets) == (1, 0):
                counts["swapped_frames"] += 1
            if len(source_hands) == 2 and cleared:
                counts["collision_frames"] += 1

            records.append(
                {
                    "frame": frame,
                    "source_hands": [HAND_NAMES[x] for x in source_hands],
                    "target_hands": [HAND_NAMES[x] if x >= 0 else None for x in targets],
                    "qualities": [
                        {
                            HAND_NAMES[dst]: {"iou": q[dst][0], "normalized_center_distance": q[dst][1]}
                            for dst in range(2)
                        }
                        for q in qualities
                    ],
                }
            )

        if apply:
            sidecar.attrs["hot3d_yolo_side_fix_schema"] = SCHEMA
            sidecar.attrs["hot3d_yolo_side_fix_anchor_h5"] = str(anchor_path)
            sidecar.attrs["hot3d_yolo_side_fix_changed_frames"] = int(counts["changed_frames"])
            sidecar.attrs["hot3d_yolo_side_fix_moved_slots"] = int(counts["moved_slots"])
            sidecar.attrs["hot3d_yolo_side_fix_cleared_unmatched_slots"] = int(counts["cleared_unmatched_slots"])
    return records, counts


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
            seq = int(anchor_path.stem.removeprefix("seq_"))
            sidecar_path = sidecar_hot3d_root / split / f"hot3dclip_{seq}.h5"
            if not sidecar_path.is_file():
                raise FileNotFoundError(f"Missing sidecar for {anchor_path}: {sidecar_path}")
            records, counts = _scan_file(
                anchor_path,
                sidecar_path,
                min_iou=min_iou,
                max_center_distance=max_center_distance,
                apply=apply,
            )
            mapping.extend({"split": split, "seq": seq, **record} for record in records)
            aggregate.update(counts)
            changed_files += int(counts["changed_frames"] > 0)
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
    parser.add_argument("--source-root", type=Path, required=True, help="Sidecar root containing hot3d/<split>.")
    parser.add_argument("--anchor-root", type=Path, required=True, help="GT root containing <split>/seq_N.h5.")
    parser.add_argument("--output-root", type=Path, help="New immutable output root; required unless --dry-run.")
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
        mapping, stats = _collect_mapping(
            args.anchor_root,
            source_hot3d,
            args.splits,
            min_iou=args.min_iou,
            max_center_distance=args.max_center_distance,
            apply=False,
        )
        print(json.dumps({"schema": SCHEMA, "stats": stats, "mapping_sha256": _mapping_hash(mapping)}, indent=2))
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
        mapping, stats = _collect_mapping(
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
                "Globally assign every detected crop to at most one GT hand using confident "
                "bbox IoU/center-distance bipartite matching, regardless of detector side or "
                "whether both amodal GT hands are valid; clear unmatched detections."
            ),
            "thresholds": {
                "min_iou": args.min_iou,
                "max_normalized_center_distance": args.max_center_distance,
            },
            "payload_keys": list(PAYLOAD_KEYS),
            "stats": stats,
            "mapping_sha256": mapping_sha256,
            "mapping": mapping,
        }
        (staging_root / "hot3d_yolo_side_fix_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        staging_root.rename(args.output_root)
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise

    print(json.dumps({"output_root": str(args.output_root), "stats": stats, "mapping_sha256": mapping_sha256}, indent=2))


if __name__ == "__main__":
    main()
