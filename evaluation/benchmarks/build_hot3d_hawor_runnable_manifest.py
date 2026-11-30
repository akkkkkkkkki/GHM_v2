from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT_DIR / "reports/hot3d_ours_missing_coverage_manifest.json"
DEFAULT_RUN = ROOT_DIR / "outputs/hawor_infiller_extended_v7gt/run"
DEFAULT_OUTPUT = ROOT_DIR / "reports/hot3d_hawor_extended_runnable_manifest.json"
ANCHORS = ("two_sided", "left_only", "right_only", "neither")
LENGTHS = ("length_1_15", "length_16_30", "length_31_plus")


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(path)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--prediction-name", default="hawor_infiller_extended")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    source = load_json(args.source)
    rows: list[dict[str, Any]] = []
    anchor_segments: Counter[str] = Counter()
    anchor_frames: Counter[str] = Counter()
    length_segments: Counter[str] = Counter()
    length_frames: Counter[str] = Counter()
    skip_reasons: Counter[str] = Counter()

    for row in source["sequences"]:
        seq = str(row["seq"])
        prediction_path = (
            args.run_root / "hot3d/test" / f"seq_{seq}" / "predictions"
            / args.prediction_name / "predict_output.pt"
        )
        if not prediction_path.is_file():
            skip_reasons["missing_sequence_prediction"] += len(row["segments"])
            continue
        prediction = torch.load(prediction_path, map_location="cpu", weights_only=False)
        joints = torch.as_tensor(prediction["pred_joints_w"])
        skipped_lookup = {
            (int(item["start"]), int(item["end_exclusive"]), int(item["side_index"])):
            str(item.get("reason", "unknown"))
            for item in prediction.get("skipped_segments", [])
        }
        selected: list[dict[str, Any]] = []
        for segment in row["segments"]:
            start = int(segment["start"])
            end = int(segment["end_exclusive"])
            side = int(segment["side_index"])
            finite = bool(torch.isfinite(joints[start:end, side]).all())
            if not finite:
                reason = skipped_lookup.get((start, end, side), "non_finite_output")
                skip_reasons[reason] += 1
                continue
            item = dict(segment)
            selected.append(item)
            anchor = str(item["anchor_type"])
            length_bin = str(item["length_bin"])
            frames = end - start
            anchor_segments[anchor] += 1
            anchor_frames[anchor] += frames
            length_segments[length_bin] += 1
            length_frames[length_bin] += frames
        if selected:
            copied = dict(row)
            copied["segments"] = selected
            rows.append(copied)

    payload = {
        "protocol": {
            "source": str(args.source),
            "selection": "complete finite HaWoR output for the entire missing run",
            "prediction_name": args.prediction_name,
            "window_policy": "maximize_coverage_with_fixed_120_frame_hawor_window",
        },
        "sequence_count": len(rows),
        "segment_count": sum(anchor_segments.values()),
        "hand_frames": sum(anchor_frames.values()),
        "by_anchor_type": {
            key: {"segments": anchor_segments[key], "hand_frames": anchor_frames[key]}
            for key in ANCHORS
        },
        "by_length": {
            key: {"segments": length_segments[key], "hand_frames": length_frames[key]}
            for key in LENGTHS
        },
        "skip_reasons": dict(sorted(skip_reasons.items())),
        "sequences": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "sequences"}, indent=2))


if __name__ == "__main__":
    main()
