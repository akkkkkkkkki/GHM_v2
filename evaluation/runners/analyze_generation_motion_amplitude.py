#!/usr/bin/env python3
"""Summarize generated wrist motion amplitude under the 30-step protocol."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from hand_eval.generation.adapters import ManoDecoder, load_entry, load_manifest
from hand_eval.generation.metrics import (
    _latentact_30step_view,
    _resample_sequence_normalized,
    smoothness_metrics,
    trajectory_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mano-assets-root", type=Path, default=Path("assets/mano_v1_2")
    )
    parser.add_argument(
        "--protocol",
        choices=("latentact_30step", "full_sequence"),
        default="latentact_30step",
    )
    parser.add_argument("--resample-frames", type=int, default=120)
    return parser.parse_args()


def _path_length_mm(wrist_m: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(wrist_m, axis=0), axis=-1).sum() * 1000.0)


def _max_excursion_mm(wrist_m: np.ndarray) -> float:
    return float(np.linalg.norm(wrist_m - wrist_m[:1], axis=-1).max() * 1000.0)


def main() -> None:
    args = parse_args()
    entries = load_manifest(args.manifest)
    grouped: dict[str, list] = defaultdict(list)
    for entry in entries:
        grouped[entry.condition_id].append(entry)

    decoder = ManoDecoder(args.mano_assets_root, device="cpu")
    rows: list[dict[str, object]] = []
    for condition_id in sorted(
        grouped, key=lambda value: int(value.split("_")[1])
    ):
        condition_entries = grouped[condition_id]
        reference_prediction, ground_truth = load_entry(
            condition_entries[0], decoder
        )
        del reference_prediction
        if args.protocol == "latentact_30step":
            _, ground_truth_view, _, _ = _latentact_30step_view(
                ground_truth, ground_truth, window_steps=30
            )
        else:
            duration_s = (
                (ground_truth.num_frames - 1) / ground_truth.fps
                if ground_truth.num_frames > 1
                else 0.0
            )
            aligned_fps = (
                (args.resample_frames - 1) / duration_s
                if duration_s > 0 and args.resample_frames > 1
                else ground_truth.fps
            )
            ground_truth_view = _resample_sequence_normalized(
                ground_truth,
                target_frames=args.resample_frames,
                target_fps=aligned_fps,
            )
        gt_wrist = ground_truth_view.wrist_m[:, 1]
        gt_path_mm = _path_length_mm(gt_wrist)
        gt_excursion_mm = _max_excursion_mm(gt_wrist)

        for entry in condition_entries:
            prediction, _ = load_entry(
                entry, decoder, ground_truth_override=ground_truth
            )
            if args.protocol == "latentact_30step":
                prediction_view, _, _, _ = _latentact_30step_view(
                    prediction, ground_truth, window_steps=30
                )
            else:
                prediction_view = _resample_sequence_normalized(
                    prediction,
                    target_frames=args.resample_frames,
                    target_fps=ground_truth_view.fps,
                )
            pred_wrist = prediction_view.wrist_m[:, 1]
            pred_path_mm = _path_length_mm(pred_wrist)
            pred_excursion_mm = _max_excursion_mm(pred_wrist)
            trajectory = trajectory_metrics(
                prediction_view,
                ground_truth_view,
                target_frames=(
                    30
                    if args.protocol == "latentact_30step"
                    else args.resample_frames
                ),
                hand_indices=(1,),
            )["aggregate"]
            acceleration = smoothness_metrics(
                prediction_view, hand_indices=(1,)
            )["acceleration_mps2"]["mean"]
            rows.append(
                {
                    "condition_id": condition_id,
                    "method": entry.method,
                    "gt_path_mm": gt_path_mm,
                    "pred_path_mm": pred_path_mm,
                    "path_ratio": pred_path_mm / gt_path_mm,
                    "gt_max_excursion_mm": gt_excursion_mm,
                    "pred_max_excursion_mm": pred_excursion_mm,
                    "max_excursion_ratio": pred_excursion_mm / gt_excursion_mm,
                    "trajectory_dtw_mm": trajectory["trajectory_dtw_mm"],
                    "trajectory_relative_dtw_mm": trajectory[
                        "trajectory_relative_dtw_mm"
                    ],
                    "acceleration_mps2": acceleration,
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "motion_amplitude_per_condition.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    method_order: list[str] = []
    for row in rows:
        method = str(row["method"])
        if method not in method_order:
            method_order.append(method)
    lines = [
        "# Motion-amplitude diagnostic",
        "",
        f"All values use the {args.protocol} right-hand view. Path ratio and "
        "max-excursion ratio are prediction divided by GT; values near 1 are "
        "desirable, but path length can also increase through jitter.",
        "",
        "| Method | Conditions | Path ratio median | Max-excursion ratio median | "
        "DTW (mm) ↓ | Relative DTW (mm) ↓ | Acceleration (m/s²) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in method_order:
        selected = [row for row in rows if row["method"] == method]
        mean = lambda key: float(np.mean([float(row[key]) for row in selected]))
        median = lambda key: float(np.median([float(row[key]) for row in selected]))
        lines.append(
            f"| {method} | {len(selected)} | {median('path_ratio'):.3f} | "
            f"{median('max_excursion_ratio'):.3f} | "
            f"{mean('trajectory_dtw_mm'):.3f} | "
            f"{mean('trajectory_relative_dtw_mm'):.3f} | "
            f"{mean('acceleration_mps2'):.3f} |"
        )
    summary_path = args.output_dir / "motion_amplitude_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Per-condition motion: {csv_path.resolve()}")
    print(f"Motion summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
