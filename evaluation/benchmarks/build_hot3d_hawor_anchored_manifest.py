from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT_DIR / "reports/hot3d_hawor_missing_manifest.json"
DEFAULT_PROCESSED_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed"
)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return value


def has_mano_annotation(
    processed_root: Path,
    sequence_id: str,
    frame_offset: int,
    side: str,
) -> bool:
    path = (
        processed_root
        / sequence_id
        / "processed_hands"
        / f"{frame_offset:06d}.hands.json"
    )
    hand = load_json(path).get(side)
    if not isinstance(hand, dict):
        return False
    mano_pose = hand.get("mano_pose")
    return (
        isinstance(mano_pose, dict)
        and isinstance(mano_pose.get("wrist_xform"), list)
        and isinstance(mano_pose.get("thetas"), list)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Keep only HaWoR-style missing runs with visible anchors on both "
            "sides, split into 1-15, 16-30, and optionally 31-60 frame bins."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ROOT_DIR / "reports/hot3d_hawor_anchored_le30_manifest.json",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        choices=(30, 60),
        default=30,
        help="Maximum two-sided anchored missing-gap length to retain.",
    )
    args = parser.parse_args()

    source = load_json(args.source)
    output_rows: list[dict[str, Any]] = []
    rejected = {
        "edge_or_full_segments": 0,
        "edge_or_full_frames": 0,
        "missing_anchor_annotation_segments": 0,
        "missing_anchor_annotation_frames": 0,
        "long_segments": 0,
        "long_frames": 0,
    }
    totals = {
        "short_segments": 0,
        "short_frames": 0,
        "medium_segments": 0,
        "medium_frames": 0,
        "long_segments": 0,
        "long_frames": 0,
        "selected_segments": 0,
        "selected_frames": 0,
    }

    for row in source["sequences"]:
        length = int(row["length"])
        sequence_id = str(row["sequence_id"])
        selected_segments: list[dict[str, Any]] = []
        for segment in row["segments"]:
            start = int(segment["start"])
            end = int(segment["end_exclusive"])
            segment_length = int(segment["length"])
            side = str(segment["side"])
            if start == 0 or end == length:
                rejected["edge_or_full_segments"] += 1
                rejected["edge_or_full_frames"] += segment_length
                continue
            if not (
                has_mano_annotation(
                    args.processed_root, sequence_id, start - 1, side
                )
                and has_mano_annotation(
                    args.processed_root, sequence_id, end, side
                )
            ):
                rejected["missing_anchor_annotation_segments"] += 1
                rejected["missing_anchor_annotation_frames"] += segment_length
                continue
            if segment_length > args.max_length:
                rejected["long_segments"] += 1
                rejected["long_frames"] += segment_length
                continue
            if segment_length <= 15:
                bin_name = "short_1_15"
                total_prefix = "short"
            elif segment_length <= 30:
                bin_name = "medium_16_30"
                total_prefix = "medium"
            else:
                bin_name = "long_31_60"
                total_prefix = "long"
            selected = {
                **segment,
                "bin": bin_name,
                "left_anchor": start - 1,
                "right_anchor": end,
            }
            selected_segments.append(selected)
            totals[f"{total_prefix}_segments"] += 1
            totals[f"{total_prefix}_frames"] += segment_length
            totals["selected_segments"] += 1
            totals["selected_frames"] += segment_length
        if selected_segments:
            output_rows.append(
                {
                    "seq": str(row["seq"]),
                    "sequence_id": sequence_id,
                    "hot3d_sequence_id": row["hot3d_sequence_id"],
                    "h5_path": row["h5_path"],
                    "length": length,
                    "segments": selected_segments,
                    "selected_frames": sum(
                        int(segment["length"]) for segment in selected_segments
                    ),
                }
            )

    payload = {
        "protocol": {
            "missing": "GT MANO exists and projected_inside_joints < 2",
            "anchors": (
                "same-hand MANO annotation exists at start-1 and end; because "
                "segments are maximal missing runs, both anchors are visible"
            ),
            "max_length": args.max_length,
            "length_bins": {
                "short_1_15": [1, 15],
                "medium_16_30": [16, 30],
                **({"long_31_60": [31, 60]} if args.max_length == 60 else {}),
            },
            "main_subset": f"anchored_le{args.max_length}",
        },
        "source": str(args.source),
        "processed_root": str(args.processed_root),
        "sequence_count": len(output_rows),
        **totals,
        "rejected": rejected,
        "sequences": output_rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in payload.items() if k != "sequences"}, indent=2))


if __name__ == "__main__":
    main()
