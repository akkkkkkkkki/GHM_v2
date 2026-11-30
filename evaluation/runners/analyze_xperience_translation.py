#!/usr/bin/env python3
"""Audit absolute MANO translation and within-action motion for Xperience."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Any

import h5py
import numpy as np


DEFAULT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-body/public/qiuyang/xperience"
)
SPACES = ("camera", "world")
HANDS = ("left", "right")
QUANTILES = np.asarray([0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100], dtype=np.float64)
MOVE_THRESHOLDS_M = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def _empty_metrics() -> dict[str, float | int | bool]:
    return {
        "available": False,
        "measurable": False,
        "valid_frames": 0,
        "valid_span_seconds": np.nan,
        "abs_norm_first_m": np.nan,
        "abs_norm_median_m": np.nan,
        "abs_norm_mean_m": np.nan,
        "net_displacement_m": np.nan,
        "max_excursion_from_first_m": np.nan,
        "axis_range_diagonal_m": np.nan,
        "consecutive_path_length_m": np.nan,
        "consecutive_pairs": 0,
        "step_median_m": np.nan,
        "step_p95_m": np.nan,
        "speed_median_mps": np.nan,
        "speed_p95_mps": np.nan,
        "net_speed_mps": np.nan,
        "excursion_to_abs_ratio": np.nan,
    }


def _hand_metrics(
    translation: np.ndarray,
    valid: np.ndarray,
    fps: float,
) -> dict[str, float | int | bool]:
    result = _empty_metrics()
    indices = np.flatnonzero(valid)
    result["valid_frames"] = int(indices.size)
    if indices.size == 0:
        return result
    values = np.asarray(translation[indices], dtype=np.float64)
    if values.shape != (indices.size, 3) or not np.isfinite(values).all():
        raise ValueError("valid translation contains invalid values")
    norms = np.linalg.norm(values, axis=1)
    result.update(
        {
            "available": True,
            "abs_norm_first_m": float(norms[0]),
            "abs_norm_median_m": float(np.median(norms)),
            "abs_norm_mean_m": float(np.mean(norms)),
        }
    )
    if indices.size < 2:
        return result

    relative = values - values[0]
    displacement = np.linalg.norm(relative, axis=1)
    span_seconds = float(indices[-1] - indices[0]) / fps
    net = float(displacement[-1])
    excursion = float(displacement.max())
    axis_range = values.max(axis=0) - values.min(axis=0)
    median_abs = float(result["abs_norm_median_m"])
    adjacent = np.diff(indices) == 1
    steps = np.linalg.norm(np.diff(values, axis=0), axis=1)[adjacent]
    result.update(
        {
            "measurable": True,
            "valid_span_seconds": span_seconds,
            "net_displacement_m": net,
            "max_excursion_from_first_m": excursion,
            "axis_range_diagonal_m": float(np.linalg.norm(axis_range)),
            "net_speed_mps": net / span_seconds if span_seconds > 0 else np.nan,
            "excursion_to_abs_ratio": excursion / median_abs if median_abs > 1e-8 else np.nan,
            "consecutive_pairs": int(steps.size),
        }
    )
    if steps.size:
        result.update(
            {
                "consecutive_path_length_m": float(steps.sum()),
                "step_median_m": float(np.median(steps)),
                "step_p95_m": float(np.percentile(steps, 95)),
                "speed_median_mps": float(np.median(steps) * fps),
                "speed_p95_mps": float(np.percentile(steps, 95) * fps),
            }
        )
    return result


def analyze_one(path_text: str) -> dict[str, Any]:
    path = Path(path_text)
    with h5py.File(path, "r") as h5_file:
        if str(h5_file.attrs.get("status", "")) != "complete":
            raise ValueError(f"incomplete H5: {path}")
        length = int(h5_file.attrs["length"])
        fps = float(h5_file.attrs.get("fps", 20.0))
        valid = np.asarray(h5_file["mask/hand_valid_mask"], dtype=np.bool_)
        if valid.shape != (length, 2):
            raise ValueError(f"invalid hand mask in {path}: {valid.shape}")
        translations = {
            "camera": np.asarray(h5_file["mano_params_c/transl"], dtype=np.float32),
            "world": np.asarray(h5_file["mano_params_w/transl"], dtype=np.float32),
        }
        split = str(h5_file.attrs.get("split", ""))
        join_key = str(h5_file.attrs.get("join_key", path.stem))

    metrics: dict[str, dict[str, Any]] = {}
    for space in SPACES:
        if translations[space].shape != (length, 2, 3):
            raise ValueError(
                f"invalid {space} translation in {path}: {translations[space].shape}"
            )
        metrics[space] = {
            hand: _hand_metrics(translations[space][:, index], valid[:, index], fps)
            for index, hand in enumerate(HANDS)
        }
    return {
        "join_key": join_key,
        "split": split,
        "length": length,
        "fps": fps,
        "metrics": metrics,
    }


def analyze_one_safe(path_text: str) -> dict[str, Any]:
    """Keep a corrupt shard from aborting the complete audit."""
    try:
        return {"record": analyze_one(path_text), "failure": None}
    except Exception as exc:
        return {
            "record": None,
            "failure": {"path": path_text, "error": repr(exc)},
        }


def _finite(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def summarize_values(values: list[float], *, unit_scale: float = 1.0) -> dict[str, Any]:
    array = _finite(values) * unit_scale
    if not array.size:
        return {"count": 0, "quantiles": {}}
    quantiles = np.percentile(array, QUANTILES)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "quantiles": {
            f"p{int(percentile):02d}": float(value)
            for percentile, value in zip(QUANTILES, quantiles, strict=True)
        },
    }


def threshold_curve(values: list[float]) -> dict[str, Any]:
    array = _finite(values)
    return {
        f"ge_{threshold * 100:g}_cm": {
            "count": int((array >= threshold).sum()),
            "fraction": float((array >= threshold).mean()) if array.size else 0.0,
        }
        for threshold in MOVE_THRESHOLDS_M
    }


def aggregate(records: list[dict[str, Any]], failures: list[dict[str, str]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema_version": "xperience_translation_motion_audit_v1",
        "actions": len(records),
        "frames": int(sum(record["length"] for record in records)),
        "failures": failures,
        "definitions": {
            "validity": "mask/hand_valid_mask; invalid MANO frames excluded",
            "net_displacement": "Euclidean distance from first to last valid transl in one action/hand",
            "max_excursion": "Maximum Euclidean distance from the first valid transl",
            "path_length": "Sum of Euclidean steps only across adjacent valid frame pairs",
            "movement_ratio": "Fraction of measurable actions with max excursion at or above threshold",
            "excursion_to_abs_ratio": "max excursion divided by median absolute transl norm",
            "camera_space_note": "Includes wearer/head camera motion",
            "world_space_note": "Uses released SLAM world frame; position differences remove arbitrary world origin",
        },
        "spaces": {},
        "camera_vs_world": {},
        "duration_bins": {},
        "largest_excursions": {},
    }

    metric_units = {
        "abs_norm_first_m": (100.0, "cm"),
        "abs_norm_median_m": (100.0, "cm"),
        "net_displacement_m": (100.0, "cm"),
        "max_excursion_from_first_m": (100.0, "cm"),
        "axis_range_diagonal_m": (100.0, "cm"),
        "consecutive_path_length_m": (100.0, "cm"),
        "step_median_m": (1000.0, "mm/frame"),
        "step_p95_m": (1000.0, "mm/frame"),
        "speed_median_mps": (1.0, "m/s"),
        "speed_p95_mps": (1.0, "m/s"),
        "net_speed_mps": (1.0, "m/s"),
        "valid_span_seconds": (1.0, "s"),
        "excursion_to_abs_ratio": (100.0, "percent"),
    }

    for space in SPACES:
        space_result: dict[str, Any] = {}
        for hand in (*HANDS, "any_hand"):
            if hand == "any_hand":
                hand_metrics = []
                for record in records:
                    candidates = [
                        record["metrics"][space][candidate]
                        for candidate in HANDS
                        if record["metrics"][space][candidate]["measurable"]
                    ]
                    if not candidates:
                        continue
                    hand_metrics.append(
                        {
                            key: max(
                                float(candidate[key])
                                for candidate in candidates
                                if np.isfinite(float(candidate[key]))
                            )
                            if any(
                                np.isfinite(float(candidate[key]))
                                for candidate in candidates
                            )
                            else np.nan
                            for key in metric_units
                        }
                    )
            else:
                hand_metrics = [
                    record["metrics"][space][hand]
                    for record in records
                    if record["metrics"][space][hand]["available"]
                ]
            measurable = [metric for metric in hand_metrics if metric.get("measurable", True)]
            summary: dict[str, Any] = {
                "available_actions": len(hand_metrics),
                "measurable_actions": len(measurable),
            }
            for key, (scale, unit) in metric_units.items():
                stats = summarize_values(
                    [float(metric.get(key, np.nan)) for metric in hand_metrics],
                    unit_scale=scale,
                )
                stats["unit"] = unit
                summary[key.removesuffix("_m").removesuffix("_mps")] = stats
            excursion_values = [
                float(metric.get("max_excursion_from_first_m", np.nan))
                for metric in measurable
            ]
            summary["movement_thresholds"] = threshold_curve(excursion_values)
            space_result[hand] = summary
        result["spaces"][space] = space_result

    # Duration materially changes displacement, so expose action-length-conditioned
    # distributions instead of only the dataset-wide mixture.
    duration_bins = (
        ("lt_3s", 0, 60),
        ("3_to_6s", 61, 120),
        ("6_to_12s", 121, 240),
        ("12_to_24s", 241, 480),
        ("24_to_38s", 481, 760),
        ("gt_38s", 761, None),
    )
    for label, lower, upper in duration_bins:
        selected = [
            record
            for record in records
            if record["length"] >= lower
            and (upper is None or record["length"] <= upper)
        ]
        bin_result: dict[str, Any] = {"actions": len(selected)}
        for space in SPACES:
            values: list[float] = []
            for record in selected:
                candidates = [
                    float(record["metrics"][space][hand]["max_excursion_from_first_m"])
                    for hand in HANDS
                    if record["metrics"][space][hand]["measurable"]
                ]
                if candidates:
                    values.append(max(candidates))
            bin_result[space] = {
                "measurable_actions": len(values),
                "max_excursion_cm": summarize_values(values, unit_scale=100.0),
                "movement_thresholds": threshold_curve(values),
            }
        result["duration_bins"][label] = bin_result

    # Preserve concrete identities for reviewing distribution tails and SLAM jumps.
    for space in SPACES:
        candidates: list[dict[str, Any]] = []
        for record in records:
            per_hand = [
                (
                    hand,
                    float(record["metrics"][space][hand]["max_excursion_from_first_m"]),
                )
                for hand in HANDS
                if record["metrics"][space][hand]["measurable"]
            ]
            if not per_hand:
                continue
            hand, excursion = max(per_hand, key=lambda item: item[1])
            candidates.append(
                {
                    "join_key": record["join_key"],
                    "split": record["split"],
                    "length": record["length"],
                    "hand": hand,
                    "max_excursion_cm": excursion * 100.0,
                }
            )
        result["largest_excursions"][space] = sorted(
            candidates,
            key=lambda item: item["max_excursion_cm"],
            reverse=True,
        )[:20]

    for hand in (*HANDS, "any_hand"):
        camera_values: list[float] = []
        world_values: list[float] = []
        for record in records:
            if hand == "any_hand":
                camera_candidates = [
                    record["metrics"]["camera"][candidate]
                    for candidate in HANDS
                    if record["metrics"]["camera"][candidate]["measurable"]
                ]
                world_candidates = [
                    record["metrics"]["world"][candidate]
                    for candidate in HANDS
                    if record["metrics"]["world"][candidate]["measurable"]
                ]
                if not camera_candidates or not world_candidates:
                    continue
                camera = max(float(value["max_excursion_from_first_m"]) for value in camera_candidates)
                world = max(float(value["max_excursion_from_first_m"]) for value in world_candidates)
            else:
                camera_metric = record["metrics"]["camera"][hand]
                world_metric = record["metrics"]["world"][hand]
                if not camera_metric["measurable"] or not world_metric["measurable"]:
                    continue
                camera = float(camera_metric["max_excursion_from_first_m"])
                world = float(world_metric["max_excursion_from_first_m"])
            camera_values.append(camera)
            world_values.append(world)
        camera_array = np.asarray(camera_values, dtype=np.float64)
        world_array = np.asarray(world_values, dtype=np.float64)
        ratio = np.divide(
            camera_array,
            world_array,
            out=np.full_like(camera_array, np.nan),
            where=world_array > 1e-4,
        )
        result["camera_vs_world"][hand] = {
            "paired_actions": int(camera_array.size),
            "camera_minus_world_excursion_cm": summarize_values(
                (camera_array - world_array).tolist(), unit_scale=100.0
            ),
            "camera_over_world_excursion_ratio": summarize_values(ratio.tolist()),
        }
    return result


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--exact-length", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=5000)
    args = parser.parse_args()
    if args.workers <= 0 or args.progress_every <= 0:
        parser.error("--workers and --progress-every must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.exact_length is not None and args.exact_length <= 0:
        parser.error("--exact-length must be positive")
    args.root = args.root.expanduser().resolve()
    args.output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else args.root / "manifests/xperience_translation_motion_audit.json"
    )
    return args


def main() -> int:
    args = parse_args()
    manifest = args.root / "manifests/xperience_actions.jsonl"
    if args.exact_length is not None and manifest.exists():
        paths = []
        with manifest.open("r", encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if int(item["length"]) == args.exact_length:
                    paths.append(args.root / item["output_relpath"])
    else:
        paths = sorted(
            (args.root / "main").glob("*/*.h5"),
            key=lambda path: int(path.stem.removeprefix("seq_")),
        )
        if args.exact_length is not None:
            selected = []
            for path in paths:
                with h5py.File(path, "r") as h5_file:
                    if int(h5_file.attrs["length"]) == args.exact_length:
                        selected.append(path)
            paths = selected
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise RuntimeError(f"No main H5 files found under {args.root}")
    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, outcome in enumerate(
            executor.map(analyze_one_safe, map(str, paths), chunksize=32),
            start=1,
        ):
            if outcome["record"] is not None:
                records.append(outcome["record"])
            else:
                failures.append(outcome["failure"])
            if index % args.progress_every == 0 or index == len(paths):
                print(
                    f"[translation audit {index}/{len(paths)}] "
                    f"ok={len(records)} failures={len(failures)} "
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    report = aggregate(records, failures)
    report["root"] = str(args.root)
    report["elapsed_seconds"] = time.perf_counter() - started
    atomic_json(args.output, report)
    print(f"Report: {args.output}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
