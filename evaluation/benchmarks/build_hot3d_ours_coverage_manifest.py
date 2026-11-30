from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.build_hot3d_hawor_anchored_manifest import (
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_SOURCE,
    has_mano_annotation,
    load_json,
)


DEFAULT_OUTPUT = ROOT_DIR / "reports/hot3d_ours_missing_coverage_manifest.json"
ANCHOR_TYPES = ("two_sided", "left_only", "right_only", "neither")
LENGTH_BINS = ("length_1_15", "length_16_30", "length_31_plus")


def length_bin(length: int) -> str:
    if length <= 15:
        return "length_1_15"
    if length <= 30:
        return "length_16_30"
    return "length_31_plus"


def anchor_type(left: bool, right: bool) -> str:
    if left and right:
        return "two_sided"
    if left:
        return "left_only"
    if right:
        return "right_only"
    return "neither"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Classify every HOT3D-Clips GT out-of-view missing run by temporal "
            "anchor availability without imposing HaWoR's two-sided/le30 filter."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    source = load_json(args.source)
    rows: list[dict[str, Any]] = []
    anchor_segments: Counter[str] = Counter()
    anchor_frames: Counter[str] = Counter()
    length_segments: Counter[str] = Counter()
    length_frames: Counter[str] = Counter()

    for row in source["sequences"]:
        sequence_id = str(row["sequence_id"])
        sequence_length = int(row["length"])
        segments: list[dict[str, Any]] = []
        for source_segment in row["segments"]:
            segment = dict(source_segment)
            start = int(segment["start"])
            end = int(segment["end_exclusive"])
            side = str(segment["side"])
            segment_length = int(segment["length"])
            has_left = start > 0 and has_mano_annotation(
                args.processed_root, sequence_id, start - 1, side
            )
            has_right = end < sequence_length and has_mano_annotation(
                args.processed_root, sequence_id, end, side
            )
            anchor = anchor_type(has_left, has_right)
            bin_name = length_bin(segment_length)
            segment.update(
                {
                    "anchor_type": anchor,
                    "length_bin": bin_name,
                    "left_anchor": start - 1 if has_left else None,
                    "right_anchor": end if has_right else None,
                }
            )
            segments.append(segment)
            anchor_segments[anchor] += 1
            anchor_frames[anchor] += segment_length
            length_segments[bin_name] += 1
            length_frames[bin_name] += segment_length
        if segments:
            rows.append(
                {
                    "seq": str(row["seq"]),
                    "sequence_id": sequence_id,
                    "hot3d_sequence_id": row.get("hot3d_sequence_id"),
                    "h5_path": row["h5_path"],
                    "length": sequence_length,
                    "segments": segments,
                }
            )

    payload = {
        "protocol": {
            "missing": "GT MANO exists and projected_inside_joints < 2",
            "scope": "all maximal missing runs; no anchor or length restriction",
            "anchor_definition": (
                "same-hand GT MANO exists on the immediately adjacent temporal frame"
            ),
            "anchor_types": list(ANCHOR_TYPES),
            "length_bins": {
                "length_1_15": [1, 15],
                "length_16_30": [16, 30],
                "length_31_plus": [31, None],
            },
        },
        "source": str(args.source),
        "processed_root": str(args.processed_root),
        "sequence_count": len(rows),
        "segment_count": sum(anchor_segments.values()),
        "hand_frames": sum(anchor_frames.values()),
        "by_anchor_type": {
            key: {
                "segments": anchor_segments[key],
                "hand_frames": anchor_frames[key],
            }
            for key in ANCHOR_TYPES
        },
        "by_length": {
            key: {
                "segments": length_segments[key],
                "hand_frames": length_frames[key],
            }
            for key in LENGTH_BINS
        },
        "sequences": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in payload.items() if k != "sequences"}, indent=2))


if __name__ == "__main__":
    main()
