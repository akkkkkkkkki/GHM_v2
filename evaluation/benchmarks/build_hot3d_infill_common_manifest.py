from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

SIDE_TO_INDEX = {"left": 0, "right": 1}


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def load_prediction_joints(
    run_root: Path,
    prediction_name: str,
    seq: str,
) -> torch.Tensor | None:
    path = (
        run_root
        / "hot3d"
        / "test"
        / f"seq_{seq}"
        / "predictions"
        / prediction_name
        / "predict_output.pt"
    )
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or "pred_joints_w" not in payload:
        return None
    joints = torch.as_tensor(payload["pred_joints_w"])
    if joints.ndim != 4 or joints.shape[-2:] != (21, 3):
        raise ValueError(f"Unexpected pred_joints_w shape in {path}: {tuple(joints.shape)}")
    return joints


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Filter an anchored HOT3D manifest to complete gaps jointly runnable "
            "by Ours and HaWoR."
        )
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ours-run", type=Path, required=True)
    parser.add_argument("--ours-prediction-name", required=True)
    parser.add_argument("--hawor-run", type=Path, required=True)
    parser.add_argument("--hawor-prediction-name", required=True)
    parser.add_argument(
        "--hand",
        choices=("both", "left", "right"),
        default="both",
        help="Optional hand filter applied before checking prediction coverage.",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    source = load_json(args.source)
    output_rows: list[dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    bin_segments: Counter[str] = Counter()
    bin_frames: Counter[str] = Counter()
    hand_filter_excluded_segments = 0
    hand_filter_excluded_frames = 0
    selected_side_index = (
        None if args.hand == "both" else SIDE_TO_INDEX[args.hand]
    )

    for row in source["sequences"]:
        seq = str(row["seq"])
        ours = load_prediction_joints(
            args.ours_run, args.ours_prediction_name, seq
        )
        hawor = load_prediction_joints(
            args.hawor_run, args.hawor_prediction_name, seq
        )
        selected: list[dict[str, Any]] = []
        for segment in row["segments"]:
            start = int(segment["start"])
            end = int(segment["end_exclusive"])
            side = int(segment["side_index"])
            if selected_side_index is not None and side != selected_side_index:
                hand_filter_excluded_segments += 1
                hand_filter_excluded_frames += end - start
                continue
            if ours is None:
                skip_reasons["missing_ours_sequence_prediction"] += 1
                continue
            if hawor is None:
                skip_reasons["missing_hawor_sequence_prediction"] += 1
                continue
            if end > ours.shape[0] or not bool(
                torch.isfinite(ours[start:end, side]).all()
            ):
                skip_reasons["nonfinite_ours_gap"] += 1
                continue
            if end > hawor.shape[0] or not bool(
                torch.isfinite(hawor[start:end, side]).all()
            ):
                skip_reasons["nonfinite_hawor_gap"] += 1
                continue
            copied = dict(segment)
            selected.append(copied)
            bin_name = str(copied["bin"])
            frames = end - start
            bin_segments[bin_name] += 1
            bin_frames[bin_name] += frames
        if selected:
            copied_row = dict(row)
            copied_row["segments"] = selected
            copied_row["selected_frames"] = sum(
                int(item["end_exclusive"]) - int(item["start"])
                for item in selected
            )
            output_rows.append(copied_row)

    selected_segments = sum(bin_segments.values())
    selected_frames = sum(bin_frames.values())
    payload = {
        "protocol": {
            **source.get("protocol", {}),
            "common_filter": (
                "complete finite pred_joints_w on every selected gap frame for "
                "both Ours and HaWoR"
            ),
            "source_manifest": str(args.source),
            "ours_run": str(args.ours_run),
            "ours_prediction_name": args.ours_prediction_name,
            "hawor_run": str(args.hawor_run),
            "hawor_prediction_name": args.hawor_prediction_name,
            "hand": args.hand,
        },
        "source": str(args.source),
        "sequence_count": len(output_rows),
        "selected_segments": selected_segments,
        "selected_frames": selected_frames,
        "short_segments": bin_segments["short_1_15"],
        "short_frames": bin_frames["short_1_15"],
        "medium_segments": bin_segments["medium_16_30"],
        "medium_frames": bin_frames["medium_16_30"],
        "long_segments": bin_segments["long_31_60"],
        "long_frames": bin_frames["long_31_60"],
        "over_60_segments": bin_segments["over_60"],
        "over_60_frames": bin_frames["over_60"],
        "skip_reasons": dict(sorted(skip_reasons.items())),
        "hand_filter": {
            "hand": args.hand,
            "excluded_segments": hand_filter_excluded_segments,
            "excluded_frames": hand_filter_excluded_frames,
        },
        "sequences": output_rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in payload.items() if key != "sequences"},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
