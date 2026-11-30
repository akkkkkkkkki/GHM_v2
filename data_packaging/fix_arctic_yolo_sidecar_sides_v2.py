#!/usr/bin/env python3
"""Build ARCTIC YOLO sidecars with GT-guided one-to-one hand assignment.

The input sidecars are never edited.  A new root is copied into a temporary
directory, every detected crop is assigned to at most one visible ARCTIC GT
hand, and the completed directory is atomically renamed into place.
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


SCHEMA = "arctic_yolo_sidecar_gt_bipartite_reassigned_v2"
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


def _decode(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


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
        [_match_quality(det_bboxes[source], gt_bboxes[target]) for target in range(2)]
        for source in source_hands
    ]
    best_targets: tuple[int, ...] | None = None
    best_rank: tuple[float, ...] | None = None
    for targets in itertools.product((-1, 0, 1), repeat=len(source_hands)):
        assigned = [target for target in targets if target >= 0]
        if len(assigned) != len(set(assigned)):
            continue
        if any(
            not gt_valid[target]
            or not _is_confident(qualities[index][target], min_iou, max_center_distance)
            for index, target in enumerate(targets)
            if target >= 0
        ):
            continue

        matched = sum(target >= 0 for target in targets)
        total_iou = sum(
            qualities[index][target][0]
            for index, target in enumerate(targets)
            if target >= 0
        )
        total_distance = sum(
            qualities[index][target][1]
            for index, target in enumerate(targets)
            if target >= 0
        )
        unchanged = sum(
            target == source_hands[index] for index, target in enumerate(targets)
        )
        rank = (float(matched), total_iou, -total_distance, float(unchanged))
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_targets = targets
    assert best_targets is not None
    return best_targets, qualities


def _validate_file_pair(anchor: h5py.File, sidecar: h5py.File, *, seq: int) -> int:
    anchor_required = {
        "bbx_xys": (2, 3),
        "mask/hand_valid_mask": (2,),
        "mask/has_bbx_mask": (2,),
    }
    sidecar_required = {
        "bbx_xys": (2, 3),
        "f_imgseq": (2, 1024),
        "detector_meta/boxes_xyxy": (2, 4),
        "detector_meta/scores": (2,),
        "detector_meta/track_ids": (2,),
        "mask/has_bbx_mask": (2,),
        "mask/has_f_imgseq_mask": (2,),
    }
    for key, trailing_shape in anchor_required.items():
        if key not in anchor or tuple(anchor[key].shape[1:]) != trailing_shape:
            raise ValueError(f"seq_{seq}: invalid anchor dataset {key}")
    for key, trailing_shape in sidecar_required.items():
        if key not in sidecar or tuple(sidecar[key].shape[1:]) != trailing_shape:
            raise ValueError(f"p2_{seq}: invalid sidecar dataset {key}")

    anchor_length = len(anchor["bbx_xys"])
    sidecar_length = len(sidecar["bbx_xys"])
    if anchor_length != sidecar_length:
        raise ValueError(
            f"seq {seq}: anchor length {anchor_length} != sidecar length {sidecar_length}"
        )
    for key in anchor_required:
        if len(anchor[key]) != anchor_length:
            raise ValueError(f"seq_{seq}: anchor length mismatch for {key}")
    for key in sidecar_required:
        if len(sidecar[key]) != sidecar_length:
            raise ValueError(f"p2_{seq}: sidecar length mismatch for {key}")

    if _decode(anchor.attrs.get("join_key", "")) != f"p2_{seq}":
        raise ValueError(f"seq_{seq}: expected join_key=p2_{seq}")
    if _decode(sidecar.attrs.get("cache_key", "")) != f"p2_{seq}":
        raise ValueError(f"p2_{seq}: cache_key mismatch")
    if _decode(sidecar.attrs.get("dataset", "")).lower() != "arctic":
        raise ValueError(f"p2_{seq}: expected dataset=arctic")
    if _decode(sidecar.attrs.get("visual_frontend_mode", "")).lower() != "yolo":
        raise ValueError(f"p2_{seq}: expected visual_frontend_mode=yolo")
    try:
        hand_order = json.loads(_decode(sidecar.attrs.get("hand_order", "")))
    except json.JSONDecodeError as exc:
        raise ValueError(f"p2_{seq}: invalid hand_order") from exc
    if hand_order != list(HAND_NAMES):
        raise ValueError(f"p2_{seq}: expected hand_order={list(HAND_NAMES)}")
    return anchor_length


def _clear_frame_slots(payload: dict[str, np.ndarray], frame: int) -> None:
    for key, values in payload.items():
        if key == "detector_meta/track_ids":
            values[frame] = -1
        elif np.issubdtype(values.dtype, np.bool_):
            values[frame] = False
        else:
            values[frame] = 0


def _scan_file(
    anchor_path: Path,
    sidecar_path: Path,
    *,
    seq: int,
    min_iou: float,
    max_center_distance: float,
    apply: bool,
) -> tuple[list[dict], Counter]:
    records: list[dict] = []
    counts: Counter = Counter()
    mode = "r+" if apply else "r"
    with h5py.File(anchor_path, "r") as anchor, h5py.File(sidecar_path, mode) as sidecar:
        length = _validate_file_pair(anchor, sidecar, seq=seq)
        gt_bboxes = np.asarray(anchor["bbx_xys"], dtype=np.float64)
        gt_valid = np.asarray(anchor["mask/hand_valid_mask"], dtype=bool)
        gt_valid &= np.asarray(anchor["mask/has_bbx_mask"], dtype=bool)
        gt_valid &= np.isfinite(gt_bboxes).all(axis=-1) & (gt_bboxes[..., 2] > 0)

        det_bboxes = np.asarray(sidecar["bbx_xys"], dtype=np.float64)
        det_valid = np.asarray(sidecar["mask/has_bbx_mask"], dtype=bool)
        det_valid &= np.asarray(sidecar["mask/has_f_imgseq_mask"], dtype=bool)
        det_valid &= np.isfinite(det_bboxes).all(axis=-1) & (det_bboxes[..., 2] > 0)

        actions: list[tuple[int, list[int], tuple[int, ...]]] = []
        counts["frames"] = length
        counts["gt_visible_slots"] = int(gt_valid.sum())
        counts["detected_slots"] = int(det_valid.sum())
        for frame in range(length):
            source_hands = np.flatnonzero(det_valid[frame]).tolist()
            if not source_hands:
                counts["no_detection_frames"] += 1
                continue
            targets, qualities = _best_assignment(
                source_hands,
                det_bboxes[frame],
                gt_bboxes[frame],
                gt_valid[frame],
                min_iou=min_iou,
                max_center_distance=max_center_distance,
            )
            matched = sum(target >= 0 for target in targets)
            moved = sum(
                target >= 0 and target != source
                for source, target in zip(source_hands, targets)
            )
            cleared = sum(target < 0 for target in targets)
            counts["confidently_matched_slots"] += matched
            counts["correct_side_slots"] += matched - moved
            counts["wrong_side_slots"] += moved
            if all(target == source for source, target in zip(source_hands, targets)):
                counts["unchanged_frames"] += 1
                continue

            counts["changed_frames"] += 1
            counts["moved_slots"] += moved
            counts["cleared_unmatched_slots"] += cleared
            if source_hands == [0, 1] and targets == (1, 0):
                counts["swapped_frames"] += 1
            if len(source_hands) == 2 and cleared:
                counts["collision_frames"] += 1
            actions.append((frame, source_hands, targets))
            records.append(
                {
                    "frame": frame,
                    "source_hands": [HAND_NAMES[index] for index in source_hands],
                    "target_hands": [
                        HAND_NAMES[target] if target >= 0 else None for target in targets
                    ],
                    "qualities": [
                        {
                            HAND_NAMES[target]: {
                                "iou": quality[target][0],
                                "normalized_center_distance": quality[target][1],
                            }
                            for target in range(2)
                        }
                        for quality in qualities
                    ],
                }
            )

        if apply and actions:
            payload = {key: np.asarray(sidecar[key]) for key in PAYLOAD_KEYS}
            for frame, source_hands, targets in actions:
                source_payloads = [
                    {key: np.array(values[frame, source], copy=True) for key, values in payload.items()}
                    for source in source_hands
                ]
                _clear_frame_slots(payload, frame)
                for source_payload, target in zip(source_payloads, targets):
                    if target < 0:
                        continue
                    for key, value in source_payload.items():
                        payload[key][frame, target] = value
            for key, values in payload.items():
                sidecar[key][...] = values

        if apply:
            file_mapping_hash = _mapping_hash(records)
            sidecar.attrs["arctic_yolo_side_fix_schema"] = SCHEMA
            sidecar.attrs["arctic_yolo_side_fix_anchor_h5"] = str(anchor_path.resolve())
            sidecar.attrs["arctic_yolo_side_fix_changed_frames"] = int(counts["changed_frames"])
            sidecar.attrs["arctic_yolo_side_fix_moved_slots"] = int(counts["moved_slots"])
            sidecar.attrs["arctic_yolo_side_fix_cleared_unmatched_slots"] = int(
                counts["cleared_unmatched_slots"]
            )
            sidecar.attrs["arctic_yolo_side_fix_mapping_sha256"] = file_mapping_hash
            sidecar.flush()
    return records, counts


def _mapping_hash(records: list[dict]) -> str:
    payload = json.dumps(records, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sequence_id(path: Path, prefix: str) -> int:
    suffix = path.stem.removeprefix(prefix)
    if not suffix.isdigit() or path.stem != f"{prefix}{suffix}":
        raise ValueError(f"Unexpected sequence filename: {path}")
    return int(suffix)


def _paired_paths(anchor_root: Path, sidecar_arctic_root: Path, split: str) -> list[tuple[int, Path, Path]]:
    anchor_split = anchor_root / split
    sidecar_split = sidecar_arctic_root / split
    if not anchor_split.is_dir():
        raise NotADirectoryError(anchor_split)
    if not sidecar_split.is_dir():
        raise NotADirectoryError(sidecar_split)
    anchors = {
        _sequence_id(path, "seq_"): path for path in anchor_split.glob("seq_*.h5")
    }
    sidecars = {
        _sequence_id(path, "p2_"): path for path in sidecar_split.glob("p2_*.h5")
    }
    if set(anchors) != set(sidecars):
        missing = sorted(set(anchors) - set(sidecars))
        extra = sorted(set(sidecars) - set(anchors))
        raise ValueError(
            f"{split}: anchor/sidecar inventory mismatch; "
            f"missing_sidecars={missing[:20]}, extra_sidecars={extra[:20]}"
        )
    if not anchors:
        raise ValueError(f"{split}: no ARCTIC sequences found")
    return [(seq, anchors[seq], sidecars[seq]) for seq in sorted(anchors)]


def _collect_mapping(
    anchor_root: Path,
    sidecar_arctic_root: Path,
    splits: list[str],
    *,
    min_iou: float,
    max_center_distance: float,
    apply: bool,
) -> tuple[list[dict], dict[str, dict]]:
    mapping: list[dict] = []
    split_stats: dict[str, dict] = {}
    for split in splits:
        pairs = _paired_paths(anchor_root, sidecar_arctic_root, split)
        aggregate: Counter = Counter()
        changed_files = 0
        for index, (seq, anchor_path, sidecar_path) in enumerate(pairs, start=1):
            records, counts = _scan_file(
                anchor_path,
                sidecar_path,
                seq=seq,
                min_iou=min_iou,
                max_center_distance=max_center_distance,
                apply=apply,
            )
            mapping.extend({"split": split, "seq": seq, **record} for record in records)
            aggregate.update(counts)
            changed_files += int(counts["changed_frames"] > 0)
            if index % 25 == 0 or index == len(pairs):
                print(f"[{split}] {index}/{len(pairs)}", flush=True)
        split_stats[split] = {
            "files": len(pairs),
            "changed_files": changed_files,
            **{key: int(value) for key, value in sorted(aggregate.items())},
        }
    return mapping, split_stats


def _copy_selected_splits(source_arctic: Path, target_arctic: Path, splits: list[str]) -> None:
    target_arctic.mkdir(parents=True)
    for split in splits:
        source_split = source_arctic / split
        if not source_split.is_dir():
            raise NotADirectoryError(source_split)
        shutil.copytree(source_split, target_arctic / split, copy_function=shutil.copy2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="YOLO sidecar root containing arctic/<split>/p2_N.h5.",
    )
    parser.add_argument(
        "--anchor-root",
        type=Path,
        required=True,
        help="ARCTIC GT root containing <split>/seq_N.h5.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="New immutable output root; required unless --dry-run.",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--min-iou", type=float, default=0.10)
    parser.add_argument("--max-center-distance", type=float, default=0.50)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    splits = list(dict.fromkeys(args.splits))
    if not splits or any(split not in {"train", "test"} for split in splits):
        raise ValueError(f"Unsupported splits: {splits}")
    if not 0.0 <= args.min_iou <= 1.0:
        raise ValueError("--min-iou must be in [0, 1]")
    if args.max_center_distance < 0.0:
        raise ValueError("--max-center-distance must be >= 0")

    source_arctic = args.source_root.expanduser().resolve() / "arctic"
    anchor_root = args.anchor_root.expanduser().resolve()
    if not source_arctic.is_dir():
        raise NotADirectoryError(source_arctic)
    if not anchor_root.is_dir():
        raise NotADirectoryError(anchor_root)

    if args.dry_run:
        mapping, stats = _collect_mapping(
            anchor_root,
            source_arctic,
            splits,
            min_iou=args.min_iou,
            max_center_distance=args.max_center_distance,
            apply=False,
        )
        print(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "stats": stats,
                    "mapping_sha256": _mapping_hash(mapping),
                },
                indent=2,
            )
        )
        return

    if args.output_root is None:
        raise ValueError("--output-root is required unless --dry-run")
    output_root = args.output_root.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)

    staging_root = output_root.with_name(f".{output_root.name}.building.{os.getpid()}")
    if staging_root.exists():
        raise FileExistsError(staging_root)
    staging_root.mkdir()
    try:
        _copy_selected_splits(source_arctic, staging_root / "arctic", splits)
        mapping, stats = _collect_mapping(
            anchor_root,
            staging_root / "arctic",
            splits,
            min_iou=args.min_iou,
            max_center_distance=args.max_center_distance,
            apply=True,
        )
        mapping_sha256 = _mapping_hash(mapping)
        manifest = {
            "schema": SCHEMA,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_root": str(args.source_root.expanduser().resolve()),
            "anchor_root": str(anchor_root),
            "output_root": str(output_root),
            "splits": splits,
            "strategy": (
                "Assign every detected crop to at most one visible ARCTIC GT hand using "
                "confident bbox IoU/center-distance bipartite matching, regardless of the "
                "detector side class; clear unmatched detections."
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
        (staging_root / "arctic_yolo_side_fix_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging_root.rename(output_root)
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise

    print(
        json.dumps(
            {
                "output_root": str(output_root),
                "stats": stats,
                "mapping_sha256": mapping_sha256,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
