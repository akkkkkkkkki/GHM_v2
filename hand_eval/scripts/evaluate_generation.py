#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from hand_eval.generation.adapters import DEFAULT_MANO_ASSETS_ROOT
from hand_eval.generation.metrics import EvaluationConfig
from hand_eval.generation.pipeline import run_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate stochastic hand-generation rollouts with geometric metrics. "
            "Run this in the genmo environment."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mano-assets-root", type=Path, default=DEFAULT_MANO_ASSETS_ROOT
    )
    parser.add_argument("--mano-device", default="cpu")
    parser.add_argument("--best-of", type=int, default=20)
    parser.add_argument("--closest-frames", type=int, default=20)
    parser.add_argument("--resample-frames", type=int, default=120)
    parser.add_argument(
        "--protocol",
        choices=("full_sequence", "latentact_30step"),
        default="full_sequence",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("trajectory_dtw_mm",),
        default="trajectory_dtw_mm",
        help="Fixed absolute-DTW best-of selection metric.",
    )
    parser.add_argument(
        "--aggregate-hands",
        choices=("right", "left", "both"),
        default="right",
        help=(
            "Hands used for headline aggregates and best-of selection. The default "
            "is right because LatentAct is right-hand-only; per-hand diagnostics are "
            "always retained."
        ),
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--allow-unmatched-conditions",
        action="store_true",
        help=(
            "Allow methods with different condition sets. Intended only for pipeline "
            "smoke tests; the report records that aggregates are not comparable."
        ),
    )
    return parser.parse_args()


def _format(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def main() -> None:
    args = parse_args()
    config = EvaluationConfig(
        best_of=args.best_of,
        closest_frames=args.closest_frames,
        resample_frames=args.resample_frames,
        selection_metric=args.selection_metric,
        aggregate_hands=args.aggregate_hands,
        protocol=args.protocol,
    )
    report = run_manifest(
        args.manifest,
        args.output_dir,
        mano_assets_root=args.mano_assets_root,
        mano_device=args.mano_device,
        config=config,
        plots=not args.no_plots,
        require_matched_conditions=not args.allow_unmatched_conditions,
    )
    columns = (
        "mpjpe_mm",
        "mpjpe_mean_rollouts_mm",
        "mpjpe_ra_mm",
        "pa_mpjpe_frame_mm",
        "pa_mpjpe_global_mm",
        "pa_mpjpe_first_frame_mm",
        "trajectory_dtw_mm",
        "trajectory_dtw_mean_rollouts_mm",
        "trajectory_relative_dtw_mm",
        "trajectory_relative_dtw_mean_rollouts_mm",
        "object_min_distance_error_mm",
        "closest_global_orient_mean_deg",
        "acceleration_mean_mps2",
        "acceleration_error_mps2",
        "acceleration_error_mean_rollouts_mps2",
        "diversity_trajectory_mean_mm",
    )
    print("method\tconditions\t" + "\t".join(columns))
    for method, values in report["by_method"].items():
        print(
            "\t".join(
                [method, str(values["condition_count"])]
                + [_format(values["metrics"][key]["mean"]) for key in columns]
            )
        )
    print(f"Report: {report['artifacts']['report_json']}")
    if report["warnings"]:
        print("Warnings:")
        for warning in report["warnings"]:
            print(f"  - {warning}")


if __name__ == "__main__":
    main()
