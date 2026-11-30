from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any


DEFAULT_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed")
DEFAULT_SPLIT_ROOT = Path("assets/hot3d_splits")
DEFAULT_OUTPUT_DIR = Path("reports/hot3d_visible_sequences")
CAMERA_ID = "214-1"


@dataclass
class SequenceStats:
    sequence_id: str
    hot3d_sequence_id: str
    split: str
    dataset_seq_idx: int | None
    manifest_path: str
    frame_count: int
    visible_frame_count: int
    inside95_frame_count: int
    valid_hands_inside95_frame_count: int
    both_visible_frame_count: int
    image_exists_count: int
    missing_hands_json_count: int
    missing_image_count: int
    first_visible_offset: int | None
    all_visible_any_hand: bool
    all_inside95_any_hand: bool
    all_visible_both_hands: bool
    all_valid_hands_inside95_all_frames: bool
    all_visible_after_first_visible: bool
    min_any_visibility: float
    mean_any_visibility: float
    min_any_bbox_inside_ratio: float
    mean_any_bbox_inside_ratio: float
    min_visible_bbox_inside_ratio: float
    first_bad_frame_idx: int | None
    first_bad_reason: str


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_existing_path(raw_path: str | None, manifest_dir: Path, kind: str, frame_idx: int) -> Path | None:
    if kind == "hands":
        fallback = manifest_dir / "processed_hands" / f"{frame_idx:06d}.hands.json"
    elif kind == "image":
        image_name = Path(raw_path).name if raw_path else ""
        fallback = manifest_dir / "undistort_images" / "camera-rgb" / image_name if image_name else None
    else:
        raise ValueError(f"unknown path kind: {kind}")

    if fallback is not None and fallback.exists():
        return fallback
    if raw_path:
        path = Path(raw_path)
        if path.exists():
            return path
    return None


def bbox_inside_ratio(box: Any, width: float, height: float) -> float:
    if not isinstance(box, list) or len(box) != 4:
        return 0.0
    x1, y1, x2, y2 = [float(v) for v in box]
    if x2 <= x1 or y2 <= y1:
        return 0.0

    ix1 = max(0.0, x1)
    iy1 = max(0.0, y1)
    ix2 = min(width, x2)
    iy2 = min(height, y2)
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    return (inter_w * inter_h) / ((x2 - x1) * (y2 - y1))


def hand_metrics(hands: dict[str, Any], width: int, height: int) -> dict[str, dict[str, float | bool]]:
    result: dict[str, dict[str, float | bool]] = {}
    for side in ("left", "right"):
        hand = hands.get(side)
        visibility = 0.0
        ratio = 0.0
        has_box = False
        if isinstance(hand, dict):
            raw_visibility = hand.get("visibilities_modeled", {}).get(CAMERA_ID)
            if raw_visibility is not None:
                visibility = float(raw_visibility)
            box = hand.get("boxes_amodal", {}).get(CAMERA_ID)
            has_box = box is not None
            ratio = bbox_inside_ratio(box, float(width), float(height))

        result[side] = {
            "visibility": visibility,
            "bbox_inside_ratio": ratio,
            "has_box": has_box,
            "hand_valid": visibility > 0.0 and has_box,
            "visible": visibility > 0.0 and has_box and ratio > 0.0,
            "inside95": visibility > 0.0 and has_box and ratio >= 0.95,
        }
    return result


def extract_split_ids(split_root: Path) -> dict[str, str]:
    split_by_sequence: dict[str, str] = {}
    for split_name in ("train", "test"):
        split_path = split_root / f"{split_name}.txt"
        if not split_path.exists():
            continue
        for line in split_path.read_text(encoding="utf-8").splitlines():
            item = line.strip()
            if not item or item.startswith("#"):
                continue
            path = Path(item)
            sequence_id = path.parent.name if path.name == "frame_manifest.json" else path.name
            split_by_sequence[sequence_id] = split_name
    return split_by_sequence


def assign_dataset_seq_indices(stats: list[SequenceStats], first_frame_max_search: int) -> None:
    for split_name in ("train", "test", "unknown"):
        split_stats = sorted(
            [item for item in stats if item.split == split_name],
            key=lambda item: item.sequence_id,
        )
        dataset_idx = 0
        for item in split_stats:
            if item.first_visible_offset is not None and item.first_visible_offset < first_frame_max_search:
                item.dataset_seq_idx = dataset_idx
                dataset_idx += 1


def summarize_manifest(manifest_path: Path) -> SequenceStats:
    manifest = load_json(manifest_path)
    manifest_dir = manifest_path.parent
    sequence_id = str(manifest.get("sequence_id") or manifest_dir.name)
    hot3d_sequence_id = str(manifest.get("hot3d_sequence_id") or sequence_id)

    frame_count = 0
    visible_frame_count = 0
    inside95_frame_count = 0
    valid_hands_inside95_frame_count = 0
    both_visible_frame_count = 0
    image_exists_count = 0
    missing_hands_json_count = 0
    first_visible_offset: int | None = None
    first_bad_frame_idx: int | None = None
    first_bad_reason = ""
    any_visibility_values: list[float] = []
    any_ratio_values: list[float] = []
    visible_ratio_values: list[float] = []
    visible_by_frame: list[bool] = []

    for frame_offset, frame in enumerate(manifest.get("frames", [])):
        frame_count += 1
        frame_idx = int(frame.get("frame_idx", frame_offset))
        width = int(frame.get("image_width", 1408))
        height = int(frame.get("image_height", 1408))

        image_path = resolve_existing_path(frame.get("undistort_image"), manifest_dir, "image", frame_idx)
        if image_path is not None:
            image_exists_count += 1

        hands_path = resolve_existing_path(frame.get("hands_json"), manifest_dir, "hands", frame_idx)
        if hands_path is None:
            missing_hands_json_count += 1
            visible_by_frame.append(False)
            if first_bad_frame_idx is None:
                first_bad_frame_idx = frame_idx
                first_bad_reason = "missing_hands_json"
            continue

        hands = load_json(hands_path)
        metrics = hand_metrics(hands, width, height)
        side_values = list(metrics.values())
        any_visibility = max(float(side["visibility"]) for side in side_values)
        any_ratio = max(float(side["bbox_inside_ratio"]) for side in side_values)
        any_visible = any(bool(side["visible"]) for side in side_values)
        any_inside95 = any(bool(side["inside95"]) for side in side_values)
        valid_sides = [side for side in side_values if bool(side["hand_valid"])]
        all_valid_hands_inside95 = bool(valid_sides) and all(
            float(side["bbox_inside_ratio"]) >= 0.95 for side in valid_sides
        )
        both_visible = all(bool(metrics[side]["visible"]) for side in ("left", "right"))

        any_visibility_values.append(any_visibility)
        any_ratio_values.append(any_ratio)
        visible_by_frame.append(any_visible)
        if any_visible:
            visible_frame_count += 1
            visible_ratio_values.append(any_ratio)
            if first_visible_offset is None:
                first_visible_offset = frame_offset
        elif first_bad_frame_idx is None:
            first_bad_frame_idx = frame_idx
            first_bad_reason = "no_visible_hand"

        if any_inside95:
            inside95_frame_count += 1
        if all_valid_hands_inside95:
            valid_hands_inside95_frame_count += 1
        if both_visible:
            both_visible_frame_count += 1

    all_visible_any_hand = frame_count > 0 and visible_frame_count == frame_count
    all_inside95_any_hand = frame_count > 0 and inside95_frame_count == frame_count
    all_valid_hands_inside95_all_frames = frame_count > 0 and valid_hands_inside95_frame_count == frame_count
    all_visible_both_hands = frame_count > 0 and both_visible_frame_count == frame_count
    all_visible_after_first_visible = (
        first_visible_offset is not None
        and all(visible_by_frame[first_visible_offset:])
    )

    return SequenceStats(
        sequence_id=sequence_id,
        hot3d_sequence_id=hot3d_sequence_id,
        split="unknown",
        dataset_seq_idx=None,
        manifest_path=str(manifest_path),
        frame_count=frame_count,
        visible_frame_count=visible_frame_count,
        inside95_frame_count=inside95_frame_count,
        valid_hands_inside95_frame_count=valid_hands_inside95_frame_count,
        both_visible_frame_count=both_visible_frame_count,
        image_exists_count=image_exists_count,
        missing_hands_json_count=missing_hands_json_count,
        missing_image_count=frame_count - image_exists_count,
        first_visible_offset=first_visible_offset,
        all_visible_any_hand=all_visible_any_hand,
        all_inside95_any_hand=all_inside95_any_hand,
        all_visible_both_hands=all_visible_both_hands,
        all_valid_hands_inside95_all_frames=all_valid_hands_inside95_all_frames,
        all_visible_after_first_visible=all_visible_after_first_visible,
        min_any_visibility=min(any_visibility_values) if any_visibility_values else 0.0,
        mean_any_visibility=mean(any_visibility_values) if any_visibility_values else 0.0,
        min_any_bbox_inside_ratio=min(any_ratio_values) if any_ratio_values else 0.0,
        mean_any_bbox_inside_ratio=mean(any_ratio_values) if any_ratio_values else 0.0,
        min_visible_bbox_inside_ratio=min(visible_ratio_values) if visible_ratio_values else 0.0,
        first_bad_frame_idx=None if all_visible_any_hand else first_bad_frame_idx,
        first_bad_reason="" if all_visible_any_hand else first_bad_reason,
    )


def write_csv(path: Path, rows: list[SequenceStats]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(rows[0]).keys()) if rows else list(SequenceStats.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def write_txt(path: Path, rows: list[SequenceStats]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            dataset_idx = "" if row.dataset_seq_idx is None else f"\t{row.dataset_seq_idx}"
            f.write(f"{row.sequence_id}\t{row.split}{dataset_idx}\t{row.hot3d_sequence_id}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter HOT3D clips whose hands are visible for every frame."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--first-frame-max-search", type=int, default=50)
    args = parser.parse_args()

    manifest_paths = sorted(args.root.glob("*/frame_manifest.json"))
    if not manifest_paths:
        raise FileNotFoundError(f"No frame_manifest.json files found under {args.root}")

    split_by_sequence = extract_split_ids(args.split_root)
    stats = [summarize_manifest(path) for path in manifest_paths]
    for item in stats:
        item.split = split_by_sequence.get(item.sequence_id, "unknown")
    assign_dataset_seq_indices(stats, args.first_frame_max_search)

    stats.sort(key=lambda item: (item.split, item.sequence_id))
    visible_any = [item for item in stats if item.all_visible_any_hand]
    inside95_any = [item for item in stats if item.all_inside95_any_hand]
    inside95_all_valid = [item for item in stats if item.all_valid_hands_inside95_all_frames]
    visible_both = [item for item in stats if item.all_visible_both_hands]
    visible_after_trim = [item for item in stats if item.all_visible_after_first_visible]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_sequence_stats.csv", stats)
    write_csv(args.output_dir / "visible_any_hand_all_frames.csv", visible_any)
    write_txt(args.output_dir / "visible_any_hand_all_frames.txt", visible_any)
    write_csv(args.output_dir / "inside95_any_hand_all_frames.csv", inside95_any)
    write_txt(args.output_dir / "inside95_any_hand_all_frames.txt", inside95_any)
    write_csv(args.output_dir / "inside95_all_valid_hands_all_frames.csv", inside95_all_valid)
    write_txt(args.output_dir / "inside95_all_valid_hands_all_frames.txt", inside95_all_valid)
    write_csv(args.output_dir / "visible_both_hands_all_frames.csv", visible_both)
    write_txt(args.output_dir / "visible_both_hands_all_frames.txt", visible_both)
    write_csv(args.output_dir / "visible_any_hand_after_first_visible.csv", visible_after_trim)
    write_txt(args.output_dir / "visible_any_hand_after_first_visible.txt", visible_after_trim)

    def count_by_split(rows: list[SequenceStats]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows:
            counts[row.split] = counts.get(row.split, 0) + 1
        return dict(sorted(counts.items()))

    summary = {
        "root": str(args.root),
        "split_root": str(args.split_root),
        "camera_id": CAMERA_ID,
        "criteria": {
            "visible_any_hand_all_frames": (
                "Every frame has at least one left/right hand with "
                "visibilities_modeled['214-1'] > 0, boxes_amodal['214-1'] present, "
                "and bbox overlap with the image > 0."
            ),
            "inside95_any_hand_all_frames": (
                "Every frame satisfies visible_any_hand, and at least one visible hand "
                "has >=95% of its amodal bbox inside the image."
            ),
            "visible_both_hands_all_frames": (
                "Every frame has both left and right hands satisfying visible_any_hand."
            ),
            "inside95_all_valid_hands_all_frames": (
                "Every frame has at least one valid hand, and every valid hand in "
                "that frame has >=95% of its amodal bbox inside the image. A valid "
                "hand has visibilities_modeled['214-1'] > 0 and boxes_amodal['214-1'] "
                "present."
            ),
            "visible_any_hand_after_first_visible": (
                "After trimming leading frames before the first visible hand, every "
                "remaining frame satisfies visible_any_hand."
            ),
        },
        "counts": {
            "total_sequences": len(stats),
            "visible_any_hand_all_frames": len(visible_any),
            "inside95_any_hand_all_frames": len(inside95_any),
            "inside95_all_valid_hands_all_frames": len(inside95_all_valid),
            "visible_both_hands_all_frames": len(visible_both),
            "visible_any_hand_after_first_visible": len(visible_after_trim),
        },
        "counts_by_split": {
            "total_sequences": count_by_split(stats),
            "visible_any_hand_all_frames": count_by_split(visible_any),
            "inside95_any_hand_all_frames": count_by_split(inside95_any),
            "inside95_all_valid_hands_all_frames": count_by_split(inside95_all_valid),
            "visible_both_hands_all_frames": count_by_split(visible_both),
            "visible_any_hand_after_first_visible": count_by_split(visible_after_trim),
        },
        "outputs": {
            "per_sequence_stats": str(args.output_dir / "per_sequence_stats.csv"),
            "visible_any_hand_all_frames": str(args.output_dir / "visible_any_hand_all_frames.txt"),
            "inside95_any_hand_all_frames": str(args.output_dir / "inside95_any_hand_all_frames.txt"),
            "inside95_all_valid_hands_all_frames": str(args.output_dir / "inside95_all_valid_hands_all_frames.txt"),
            "visible_both_hands_all_frames": str(args.output_dir / "visible_both_hands_all_frames.txt"),
            "visible_any_hand_after_first_visible": str(args.output_dir / "visible_any_hand_after_first_visible.txt"),
        },
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary["counts"], indent=2))
    print(json.dumps(summary["counts_by_split"], indent=2))
    print(f"Wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
