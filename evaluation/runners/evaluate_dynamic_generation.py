#!/usr/bin/env python3
"""Evaluate generation without allowing low-motion clips to dominate.

Motion strata and moving frames are defined exclusively from ground truth.
The script also creates an oracle first-frame static baseline in memory, so
every model can be reported as an improvement (or regression) over copying
the first GT hand pose through the action.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hand_eval.generation.adapters import ManoDecoder, load_entry, load_manifest
from hand_eval.generation.metrics import (
    _resample_sequence_normalized,
    acceleration_error_metrics,
    pose_metrics,
    trajectory_metrics,
)
from hand_eval.generation.schema import MotionSequence
from script.wrist_following_baseline import WRIST_BASELINE, frozen_pose_wrist_baseline


STATIC_METHOD = "static_first_gt_frame"
_WORKER_DECODER: ManoDecoder | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resample-frames", type=int, default=120)
    parser.add_argument("--include-wrist-baseline", action="store_true")
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--strata-from", type=Path,
                        help="Reuse GT cutoffs from a full-set dynamic_evaluation.json")
    parser.add_argument(
        "--moving-speed-mm-s",
        type=float,
        default=50.0,
        help="GT wrist-speed threshold defining moving intervals.",
    )
    parser.add_argument(
        "--mano-assets-root", type=Path, default=Path("assets/mano_v1_2")
    )
    parser.add_argument(
        "--existing-motion-csv",
        type=Path,
        help=(
            "Optional trusted per-condition motion CSV from "
            "analyze_generation_motion_amplitude.py. Reuses its DTW values."
        ),
    )
    parser.add_argument(
        "--decode-workers",
        type=int,
        default=1,
        help="Independent CPU workers used to decode MANO sequences.",
    )
    parser.add_argument(
        "--decode-cache-dir",
        type=Path,
        help="Optional persistent cache for decoded per-condition sequences.",
    )
    return parser.parse_args()


def normalized_view(
    sequence: MotionSequence,
    ground_truth: MotionSequence,
    target_frames: int,
) -> MotionSequence:
    duration_s = (
        (ground_truth.num_frames - 1) / ground_truth.fps
        if ground_truth.num_frames > 1
        else 0.0
    )
    target_fps = (
        (target_frames - 1) / duration_s
        if duration_s > 0 and target_frames > 1
        else ground_truth.fps
    )
    return _resample_sequence_normalized(
        sequence, target_frames=target_frames, target_fps=target_fps
    )


def static_first_frame(ground_truth: MotionSequence) -> MotionSequence:
    frames = ground_truth.num_frames
    joints = np.zeros_like(ground_truth.joints_m)
    orient = np.broadcast_to(np.eye(3), ground_truth.global_orient.shape).copy()
    valid = np.zeros_like(ground_truth.hand_valid)
    for hand in range(2):
        valid_indices = np.flatnonzero(ground_truth.hand_valid[:, hand])
        if not len(valid_indices):
            continue
        first = int(valid_indices[0])
        joints[:, hand] = ground_truth.joints_m[first, hand]
        orient[:, hand] = ground_truth.global_orient[first, hand]
        valid[:, hand] = ground_truth.hand_valid[:, hand]
    return MotionSequence(
        condition_id=ground_truth.condition_id,
        method=STATIC_METHOD,
        rollout_id="oracle_gt_frame0",
        fps=ground_truth.fps,
        joints_m=joints,
        global_orient=orient,
        hand_valid=valid,
        object_point_m=ground_truth.object_point_m,
        source_path=None,
        metadata={"baseline": "repeat first valid GT pose"},
    )


def wrist_motion(sequence: MotionSequence) -> tuple[float, float]:
    wrist = sequence.wrist_m[:, 1]
    valid = sequence.hand_valid[:, 1]
    pairs = valid[:-1] & valid[1:]
    path_m = float(np.linalg.norm(np.diff(wrist, axis=0)[pairs], axis=-1).sum())
    valid_indices = np.flatnonzero(valid)
    if not len(valid_indices):
        return math.nan, math.nan
    first = wrist[int(valid_indices[0])]
    excursion_m = float(np.linalg.norm(wrist[valid] - first, axis=-1).max())
    return path_m * 1000.0, excursion_m * 1000.0


def moving_metrics(
    prediction: MotionSequence,
    ground_truth: MotionSequence,
    *,
    speed_threshold_mps: float,
) -> dict[str, float | int]:
    gt_wrist = ground_truth.wrist_m[:, 1]
    pred_wrist = prediction.wrist_m[:, 1]
    pair_valid = (
        ground_truth.hand_valid[:-1, 1]
        & ground_truth.hand_valid[1:, 1]
        & prediction.hand_valid[:-1, 1]
        & prediction.hand_valid[1:, 1]
    )
    gt_velocity = np.diff(gt_wrist, axis=0) * ground_truth.fps
    pred_velocity = np.diff(pred_wrist, axis=0) * prediction.fps
    gt_speed = np.linalg.norm(gt_velocity, axis=-1)
    moving_intervals = pair_valid & (gt_speed >= speed_threshold_mps)
    moving_frames = np.zeros(ground_truth.num_frames, dtype=bool)
    moving_frames[:-1] |= moving_intervals
    moving_frames[1:] |= moving_intervals
    moving_frames &= (
        ground_truth.hand_valid[:, 1] & prediction.hand_valid[:, 1]
    )

    if moving_frames.any():
        joint_error_mm = (
            np.linalg.norm(
                prediction.joints_m[moving_frames, 1]
                - ground_truth.joints_m[moving_frames, 1],
                axis=-1,
            ).mean()
            * 1000.0
        )
    else:
        joint_error_mm = math.nan
    if moving_intervals.any():
        velocity_error_mm_s = (
            np.linalg.norm(
                pred_velocity[moving_intervals] - gt_velocity[moving_intervals],
                axis=-1,
            ).mean()
            * 1000.0
        )
        pred_speed = np.linalg.norm(pred_velocity[moving_intervals], axis=-1)
        denominator = np.maximum(
            pred_speed * gt_speed[moving_intervals], 1e-12
        )
        direction_cosine = float(
            np.mean(
                np.sum(
                    pred_velocity[moving_intervals] * gt_velocity[moving_intervals],
                    axis=-1,
                )
                / denominator
            )
        )
    else:
        velocity_error_mm_s = math.nan
        direction_cosine = math.nan
    return {
        "moving_frame_mpjpe_mm": float(joint_error_mm),
        "moving_velocity_error_mm_s": float(velocity_error_mm_s),
        "moving_direction_cosine": float(direction_cosine),
        "moving_frame_count": int(moving_frames.sum()),
        "moving_interval_count": int(moving_intervals.sum()),
    }


def finite_mean(rows: list[dict[str, Any]], key: str) -> float:
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else math.nan


def fmt(value: float, digits: int = 3) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}"


def init_decode_worker(mano_assets_root: str) -> None:
    global _WORKER_DECODER
    import torch

    torch.set_num_threads(1)
    _WORKER_DECODER = ManoDecoder(Path(mano_assets_root), device="cpu")


def decode_condition(
    payload: tuple[str, list[Any], int, str | None, bool],
) -> tuple[str, dict[str, Any]]:
    condition_id, condition_entries, target_frames, cache_dir, include_wrist = payload
    signature = ["dynamic_decode_v2", target_frames, include_wrist]
    for entry in condition_entries:
        signature.append(repr(entry))
        for path in (entry.prediction_path, entry.gt_h5):
            if path is not None:
                stat = path.stat()
                signature.append((str(path), stat.st_size, stat.st_mtime_ns))
    fingerprint = hashlib.sha256(repr(signature).encode()).hexdigest()[:20]
    cache_path = (
        Path(cache_dir) / f"{condition_id}_{fingerprint}.pkl" if cache_dir is not None else None
    )
    if cache_path is not None and cache_path.exists():
        with cache_path.open("rb") as handle:
            return condition_id, pickle.load(handle)
    if _WORKER_DECODER is None:
        raise RuntimeError("MANO decoder worker was not initialized")
    first_prediction, ground_truth = load_entry(
        condition_entries[0], _WORKER_DECODER
    )
    gt_view = normalized_view(ground_truth, ground_truth, target_frames)
    gt_path_mm, gt_excursion_mm = wrist_motion(gt_view)
    predictions: dict[str, MotionSequence] = {
        STATIC_METHOD: static_first_frame(gt_view),
        condition_entries[0].method: normalized_view(
            first_prediction, ground_truth, target_frames
        ),
    }
    if include_wrist:
        baseline = frozen_pose_wrist_baseline(ground_truth, condition_entries[0].gt_h5)
        predictions[WRIST_BASELINE] = normalized_view(baseline, ground_truth, target_frames)
    for entry in condition_entries[1:]:
        prediction, _ = load_entry(
            entry, _WORKER_DECODER, ground_truth_override=ground_truth
        )
        predictions[entry.method] = normalized_view(
            prediction, ground_truth, target_frames
        )
    decoded = {
        "ground_truth": gt_view,
        "gt_path_mm": gt_path_mm,
        "gt_excursion_mm": gt_excursion_mm,
        "source_video_group": str(
            condition_entries[0].options.get("source_video_group", "")
        ),
        "predictions": predictions,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(f".tmp.{os.getpid()}")
        with temporary_path.open("wb") as handle:
            pickle.dump(decoded, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(cache_path)
    return condition_id, decoded


def main() -> None:
    args = parse_args()
    if args.resample_frames < 2:
        raise ValueError("--resample-frames must be at least 2")
    if args.moving_speed_mm_s <= 0:
        raise ValueError("--moving-speed-mm-s must be positive")
    if args.decode_workers < 1:
        raise ValueError("--decode-workers must be positive")
    entries = load_manifest(args.manifest)
    if args.conditions:
        requested = set(args.conditions)
        missing = requested - {entry.condition_id for entry in entries}
        if missing:
            raise ValueError(f"Unknown conditions: {sorted(missing)}")
        entries = [entry for entry in entries if entry.condition_id in requested]
    grouped: dict[str, list] = defaultdict(list)
    for entry in entries:
        grouped[entry.condition_id].append(entry)
    methods = []
    for entry in entries:
        if entry.method not in methods:
            methods.append(entry.method)
    for condition, group in grouped.items():
        if len(group) != len(methods) or {e.method for e in group} != set(methods):
            raise ValueError(f"Require one rollout per method on a matched set: {condition}")

    cached_trajectory: dict[tuple[str, str], dict[str, float]] = {}
    if args.existing_motion_csv is not None:
        with args.existing_motion_csv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                cached_trajectory[(row["condition_id"], row["method"])] = {
                    "trajectory_dtw_mm": float(row["trajectory_dtw_mm"]),
                    "trajectory_relative_dtw_mm": float(
                        row["trajectory_relative_dtw_mm"]
                    ),
                }

    condition_data: dict[str, dict[str, Any]] = {}
    sorted_conditions = sorted(
        grouped, key=lambda value: int(value.split("_")[1])
    )
    decode_cache_dir = args.decode_cache_dir or (
        args.output_dir / ".decode_cache"
    )
    payloads = [
        (
            condition_id,
            grouped[condition_id],
            args.resample_frames,
            str(decode_cache_dir),
            args.include_wrist_baseline,
        )
        for condition_id in sorted_conditions
    ]
    with ProcessPoolExecutor(
        max_workers=args.decode_workers,
        initializer=init_decode_worker,
        initargs=(str(args.mano_assets_root),),
    ) as executor:
        futures = [executor.submit(decode_condition, payload) for payload in payloads]
        for condition_index, future in enumerate(as_completed(futures), start=1):
            condition_id, decoded = future.result()
            condition_data[condition_id] = decoded
            print(
                f"[decode {condition_index}/{len(sorted_conditions)}] {condition_id}",
                flush=True,
            )
    condition_data = {
        condition_id: condition_data[condition_id]
        for condition_id in sorted_conditions
    }

    excursion_values = np.asarray(
        [value["gt_excursion_mm"] for value in condition_data.values()],
        dtype=np.float64,
    )
    low_cut, high_cut = np.quantile(excursion_values, [1.0 / 3.0, 2.0 / 3.0])
    if args.strata_from:
        reference = json.loads(args.strata_from.read_text())["protocol"]
        low_cut = float(reference["low_max_excursion_mm"])
        high_cut = float(reference["high_min_excursion_mm"])

    rows: list[dict[str, Any]] = []
    method_order = [STATIC_METHOD, *([WRIST_BASELINE] if args.include_wrist_baseline else []), *methods]
    for condition_id, data in condition_data.items():
        gt_excursion_mm = float(data["gt_excursion_mm"])
        stratum = (
            "low"
            if gt_excursion_mm <= low_cut
            else "medium"
            if gt_excursion_mm <= high_cut
            else "high"
        )
        ground_truth = data["ground_truth"]
        condition_rows: list[dict[str, Any]] = []
        for method in method_order:
            prediction = data["predictions"][method]
            pred_path_mm, pred_excursion_mm = wrist_motion(prediction)
            pose = pose_metrics(
                prediction, ground_truth, hand_indices=(1,)
            )["aggregate"]
            acceleration_error = acceleration_error_metrics(
                prediction, ground_truth, hand_indices=(1,)
            )["acceleration_error_mps2"]["mean"]
            cached = cached_trajectory.get((condition_id, method))
            if cached is None:
                trajectory = trajectory_metrics(
                    prediction,
                    ground_truth,
                    target_frames=args.resample_frames,
                    hand_indices=(1,),
                )["aggregate"]
            else:
                trajectory = cached
            current = {
                "condition_id": condition_id,
                "source_video_group": data["source_video_group"],
                "motion_stratum": stratum,
                "method": method,
                "gt_path_mm": float(data["gt_path_mm"]),
                "gt_max_excursion_mm": gt_excursion_mm,
                "pred_path_mm": pred_path_mm,
                "pred_max_excursion_mm": pred_excursion_mm,
                "path_ratio": pred_path_mm / float(data["gt_path_mm"]) if data["gt_path_mm"] > 1e-12 else math.nan,
                "max_excursion_ratio": pred_excursion_mm / gt_excursion_mm if gt_excursion_mm > 1e-12 else math.nan,
                "path_amplitude_abs_error": abs(
                    pred_path_mm / float(data["gt_path_mm"]) - 1.0
                ) if data["gt_path_mm"] > 1e-12 else math.nan,
                "max_excursion_abs_error": abs(
                    pred_excursion_mm / gt_excursion_mm - 1.0
                ) if gt_excursion_mm > 1e-12 else math.nan,
                "trajectory_dtw_mm": float(trajectory["trajectory_dtw_mm"]),
                "trajectory_relative_dtw_mm": float(
                    trajectory["trajectory_relative_dtw_mm"]
                ),
                "mpjpe_mm": float(pose["mpjpe_mm"]),
                "mpjpe_ra_mm": float(pose["mpjpe_ra_mm"]),
                "pa_mpjpe_frame_mm": float(pose["pa_mpjpe_frame_mm"]),
                "pa_mpjpe_global_mm": float(pose["pa_mpjpe_global_mm"]),
                "pa_mpjpe_first_frame_mm": float(
                    pose["pa_mpjpe_first_frame_mm"]
                ),
                "acceleration_error_mps2": float(acceleration_error),
                **moving_metrics(
                    prediction,
                    ground_truth,
                    speed_threshold_mps=args.moving_speed_mm_s / 1000.0,
                ),
            }
            condition_rows.append(current)
        static = next(row for row in condition_rows if row["method"] == STATIC_METHOD)
        for row in condition_rows:
            for metric in (
                "trajectory_dtw_mm",
                "trajectory_relative_dtw_mm",
                "moving_frame_mpjpe_mm",
                "moving_velocity_error_mm_s",
            ):
                baseline = float(static[metric])
                row[f"static_gain_{metric}_pct"] = (
                    100.0 * (baseline - float(row[metric])) / baseline
                    if np.isfinite(baseline) and baseline > 1e-12
                    else math.nan
                )
        rows.extend(condition_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "dynamic_metrics_per_condition.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    strata = ["all", "low", "medium", "high"]
    summary_rows: list[dict[str, Any]] = []
    for stratum in strata:
        selected_static = [
            row
            for row in rows
            if row["method"] == STATIC_METHOD
            and (stratum == "all" or row["motion_stratum"] == stratum)
        ]
        static_by_condition = {
            row["condition_id"]: row for row in selected_static
        }
        for method in method_order:
            selected = [
                row
                for row in rows
                if row["method"] == method
                and (stratum == "all" or row["motion_stratum"] == stratum)
            ]
            mean_moving_mpjpe = finite_mean(selected, "moving_frame_mpjpe_mm")
            mean_relative_dtw = finite_mean(
                selected, "trajectory_relative_dtw_mm"
            )
            static_mean_moving_mpjpe = finite_mean(
                selected_static, "moving_frame_mpjpe_mm"
            )
            static_mean_relative_dtw = finite_mean(
                selected_static, "trajectory_relative_dtw_mm"
            )
            if not selected:
                continue
            summary_rows.append(
                {
                    "stratum": stratum,
                    "method": method,
                    "conditions": len(selected),
                    "gt_max_excursion_mm": finite_mean(
                        selected, "gt_max_excursion_mm"
                    ),
                    "moving_frame_mpjpe_mm": mean_moving_mpjpe,
                    "moving_velocity_error_mm_s": finite_mean(
                        selected, "moving_velocity_error_mm_s"
                    ),
                    "moving_direction_cosine": finite_mean(
                        selected, "moving_direction_cosine"
                    ),
                    "path_ratio": finite_mean(selected, "path_ratio"),
                    "max_excursion_ratio": finite_mean(
                        selected, "max_excursion_ratio"
                    ),
                    "path_amplitude_abs_error": finite_mean(
                        selected, "path_amplitude_abs_error"
                    ),
                    "max_excursion_abs_error": finite_mean(
                        selected, "max_excursion_abs_error"
                    ),
                    "trajectory_dtw_mm": finite_mean(
                        selected, "trajectory_dtw_mm"
                    ),
                    "trajectory_relative_dtw_mm": mean_relative_dtw,
                    "mpjpe_mm": finite_mean(selected, "mpjpe_mm"),
                    "mpjpe_ra_mm": finite_mean(selected, "mpjpe_ra_mm"),
                    "pa_mpjpe_frame_mm": finite_mean(
                        selected, "pa_mpjpe_frame_mm"
                    ),
                    "pa_mpjpe_global_mm": finite_mean(
                        selected, "pa_mpjpe_global_mm"
                    ),
                    "pa_mpjpe_first_frame_mm": finite_mean(
                        selected, "pa_mpjpe_first_frame_mm"
                    ),
                    "acceleration_error_mps2": finite_mean(
                        selected, "acceleration_error_mps2"
                    ),
                    "static_gain_moving_frame_mpjpe_pct": (
                        100.0
                        * (static_mean_moving_mpjpe - mean_moving_mpjpe)
                        / static_mean_moving_mpjpe if static_mean_moving_mpjpe > 1e-12 else math.nan
                    ),
                    "static_gain_relative_dtw_pct": (
                        100.0
                        * (static_mean_relative_dtw - mean_relative_dtw)
                        / static_mean_relative_dtw if static_mean_relative_dtw > 1e-12 else math.nan
                    ),
                    "static_win_rate_moving_frame_mpjpe_pct": 100.0
                    * np.mean(
                        [
                            float(row["moving_frame_mpjpe_mm"])
                            < float(
                                static_by_condition[row["condition_id"]][
                                    "moving_frame_mpjpe_mm"
                                ]
                            )
                            for row in selected
                        ]
                    ),
                    "static_win_rate_relative_dtw_pct": 100.0
                    * np.mean(
                        [
                            float(row["trajectory_relative_dtw_mm"])
                            < float(
                                static_by_condition[row["condition_id"]][
                                    "trajectory_relative_dtw_mm"
                                ]
                            )
                            for row in selected
                        ]
                    ),
                }
            )

    payload = {
        "kind": "gt_motion_stratified_generation_evaluation_v1",
        "manifest": str(args.manifest.resolve()),
        "protocol": {
            "selection_independence": (
                "motion strata and moving-frame masks use ground truth only"
            ),
            "stratification_signal": "GT right-wrist maximum excursion",
            "strata": "tertiles over all matched conditions",
            "low_max_excursion_mm": float(low_cut),
            "high_min_excursion_mm": float(high_cut),
            "moving_speed_threshold_mm_s": float(args.moving_speed_mm_s),
            "resample_frames": int(args.resample_frames),
            "static_baseline": "repeat first valid GT hand pose",
            "static_gain_definition": "100*(static error - method error)/static error",
            "strata_reference": str(args.strata_from) if args.strata_from else None,
            "wrist_baseline": (
                "First GT hand pose frozen in C0; input pixel wrist unprojected at first-frame "
                "camera-z held constant in each current camera, transformed back to C0; "
                "no future GT 3D wrist or hand pose. Oracle-input diagnostic."
                if args.include_wrist_baseline else None
            ),
        },
        "condition_count": len(condition_data),
        "methods": method_order,
        "summary": summary_rows,
    }
    json_path = args.output_dir / "dynamic_evaluation.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# GT-motion-stratified generation evaluation",
        "",
        "Motion strata and moving-frame masks are defined only from GT. No model "
        "prediction is used to select a sequence or frame.",
        "",
        f"- Conditions: {len(condition_data)}",
        f"- Resampled full-action frames: {args.resample_frames}",
        f"- Moving threshold: GT wrist speed ≥ {args.moving_speed_mm_s:g} mm/s",
        f"- Low/medium boundary: {low_cut:.3f} mm GT maximum excursion",
        f"- Medium/high boundary: {high_cut:.3f} mm GT maximum excursion",
        "- Static baseline: repeat the first valid GT pose for the complete action",
        "- Wrist baseline (if enabled): fixed first-frame pose/orientation in C0, input 2D wrist at fixed initial camera depth.",
        "- Velocity is measured on normalized-progress aligned trajectories, using GT action duration; no additional smoothing.",
        "- HoloAssist hand GT is pseudo-GT; finite-difference velocity can include estimator noise.",
        "",
    ]
    for stratum in strata:
        selected_summary = [row for row in summary_rows if row["stratum"] == stratum]
        lines.extend(
            [
                f"## {stratum.capitalize()} motion",
                "",
                "| Method | N | Moving MPJPE ↓ (mm) | Velocity error ↓ (mm/s) | "
                "Direction cosine ↑ | Path/GT | Excursion/GT | Path amp. error ↓ | "
                "Relative DTW ↓ (mm) | Static gain: moving MPJPE ↑ | "
                "Static win rate: moving MPJPE ↑ | Static gain: relative DTW ↑ | "
                "Static win rate: relative DTW ↑ |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in selected_summary:
            lines.append(
                f"| {row['method']} | {row['conditions']} | "
                f"{fmt(row['moving_frame_mpjpe_mm'])} | "
                f"{fmt(row['moving_velocity_error_mm_s'])} | "
                f"{fmt(row['moving_direction_cosine'])} | "
                f"{fmt(row['path_ratio'])} | "
                f"{fmt(row['max_excursion_ratio'])} | "
                f"{fmt(row['path_amplitude_abs_error'])} | "
                f"{fmt(row['trajectory_relative_dtw_mm'])} | "
                f"{fmt(row['static_gain_moving_frame_mpjpe_pct'], 1)}% | "
                f"{fmt(row['static_win_rate_moving_frame_mpjpe_pct'], 1)}% | "
                f"{fmt(row['static_gain_relative_dtw_pct'], 1)}% | "
                f"{fmt(row['static_win_rate_relative_dtw_pct'], 1)}% |"
            )
        lines.extend(
            [
                "",
                "Pose metrics over all valid frames in this stratum:",
                "",
                "| Method | MPJPE ↓ (mm) | RA-MPJPE ↓ (mm) | "
                "Frame PA ↓ (mm) | Global PA ↓ (mm) | "
                "First-frame PA ↓ (mm) | Accel. error ↓ (m/s²) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in selected_summary:
            lines.append(
                f"| {row['method']} | {fmt(row['mpjpe_mm'])} | "
                f"{fmt(row['mpjpe_ra_mm'])} | "
                f"{fmt(row['pa_mpjpe_frame_mm'])} | "
                f"{fmt(row['pa_mpjpe_global_mm'])} | "
                f"{fmt(row['pa_mpjpe_first_frame_mm'])} | "
                f"{fmt(row['acceleration_error_mps2'])} |"
            )
        lines.append("")
    markdown_path = args.output_dir / "dynamic_evaluation.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report: {markdown_path.resolve()}")
    print(f"JSON: {json_path.resolve()}")
    print(f"Per-condition: {csv_path.resolve()}")


if __name__ == "__main__":
    main()
