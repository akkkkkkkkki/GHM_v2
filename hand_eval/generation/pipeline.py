from __future__ import annotations

import csv
import itertools
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .adapters import ManifestEntry, ManoDecoder, load_entry, load_manifest
from .metrics import (
    EvaluationConfig,
    _resample_numeric,
    evaluate_condition,
)
from .schema import HAND_NAMES, MotionSequence, SCHEMA_VERSION


METRIC_VERSION = "geometric_generation_metrics_v7"


def _safe_component(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return result or "item"


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _numeric_summary(values: Iterable[float | None]) -> dict[str, Any]:
    array = np.asarray(
        [value for value in values if value is not None and np.isfinite(value)],
        dtype=np.float64,
    )
    if array.size == 0:
        return {"mean": None, "std": None, "median": None, "count": 0}
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "median": float(np.median(array)),
        "count": int(array.size),
    }


def _scaled_summary(summary: Mapping[str, Any], scale: float) -> dict[str, Any]:
    """Scale numeric summary values while preserving counts."""

    return {
        key: (
            float(value) * scale
            if key in {"mean", "std", "median"} and value is not None
            else value
        )
        for key, value in summary.items()
    }


def _condition_scalar(report: Mapping[str, Any], key: str) -> float | None:
    best = report["best_rollout"]
    if key == "acceleration_mean_mps2":
        return report["rollout_distribution"][key]["mean"]
    if key == "trajectory_dtw_mean_rollouts_mm":
        return report["rollout_distribution"]["trajectory_dtw_mm"]["mean"]
    if key == "trajectory_relative_dtw_mean_rollouts_mm":
        return report["rollout_distribution"]["trajectory_relative_dtw_mm"]["mean"]
    if key == "mpjpe_mean_rollouts_mm":
        return report["rollout_distribution"]["mpjpe_mm"]["mean"]
    pose_mean_keys = {
        "mpjpe_ra_mean_rollouts_mm": "mpjpe_ra_mm",
        "pa_mpjpe_frame_mean_rollouts_mm": "pa_mpjpe_frame_mm",
        "pa_mpjpe_global_mean_rollouts_mm": "pa_mpjpe_global_mm",
        "pa_mpjpe_first_frame_mean_rollouts_mm": "pa_mpjpe_first_frame_mm",
    }
    if key in pose_mean_keys:
        return report["rollout_distribution"][pose_mean_keys[key]]["mean"]
    if key == "acceleration_error_mean_rollouts_mps2":
        return report["rollout_distribution"]["acceleration_error_mps2"]["mean"]
    if key in {
        "mpjpe_mm",
        "mpjpe_ra_mm",
        "pa_mpjpe_frame_mm",
        "pa_mpjpe_global_mm",
        "pa_mpjpe_first_frame_mm",
    }:
        return best["pose"]["aggregate"].get(key)
    if key == "acceleration_error_mps2":
        return best["acceleration_error"]["acceleration_error_mps2"].get("mean")
    if key == "closest_global_orient_mean_deg":
        return best["closest_object_global_orient"]["aggregate"]["mean_deg"]
    if key.startswith("diversity_"):
        metric_key = key.removeprefix("diversity_")
        value = report["diversity"].get(metric_key)
        return value.get("mean") if isinstance(value, Mapping) else None
    return best["trajectory"]["aggregate"].get(key)


METHOD_METRIC_KEYS = (
    "mpjpe_mm",
    "mpjpe_mean_rollouts_mm",
    "mpjpe_ra_mm",
    "mpjpe_ra_mean_rollouts_mm",
    "pa_mpjpe_frame_mm",
    "pa_mpjpe_frame_mean_rollouts_mm",
    "pa_mpjpe_global_mm",
    "pa_mpjpe_global_mean_rollouts_mm",
    "pa_mpjpe_first_frame_mm",
    "pa_mpjpe_first_frame_mean_rollouts_mm",
    "trajectory_dtw_mm",
    "trajectory_dtw_mean_rollouts_mm",
    "trajectory_relative_dtw_mm",
    "trajectory_relative_dtw_mean_rollouts_mm",
    "trajectory_ade_mm",
    "object_distance_curve_mae_mm",
    "object_min_distance_error_mm",
    "object_closest_progress_error",
    "closest_global_orient_mean_deg",
    "acceleration_mean_mps2",
    "acceleration_error_mps2",
    "acceleration_error_mean_rollouts_mps2",
    "diversity_trajectory_mean_mm",
    "diversity_joint_global_mean_mm",
    "diversity_pose_root_relative_mean_mm",
    "diversity_global_orient_mean_deg",
)


def _paired_cluster_bootstrap(
    condition_reports: Sequence[Mapping[str, Any]],
    *,
    iterations: int = 10_000,
    seed: int = 20_260_913,
) -> list[dict[str, Any]]:
    """Paired method differences with source-video cluster bootstrap CIs.

    A source video can contribute more than one action. Resampling videos, then
    retaining every action in each sampled video, avoids treating those actions
    as independent. Differences are method A minus method B; all current
    accuracy/error metrics are lower-is-better, so a negative value favors A.
    """

    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    by_method: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for report in condition_reports:
        by_method[str(report["method"])][str(report["condition_id"])] = report
    outputs: list[dict[str, Any]] = []
    for method_a, method_b in itertools.combinations(sorted(by_method), 2):
        common = sorted(set(by_method[method_a]) & set(by_method[method_b]))
        comparison: dict[str, Any] = {
            "method_a": method_a,
            "method_b": method_b,
            "difference": f"{method_a} minus {method_b}",
            "lower_is_better": True,
            "cluster_key": "source_video_group",
            "bootstrap_iterations": iterations,
            "bootstrap_seed": seed,
            "common_condition_count": len(common),
            "metrics": {},
        }
        for metric_index, key in enumerate(METHOD_METRIC_KEYS):
            grouped_differences: defaultdict[str, list[float]] = defaultdict(list)
            values_a: list[float] = []
            values_b: list[float] = []
            for condition_id in common:
                report_a = by_method[method_a][condition_id]
                report_b = by_method[method_b][condition_id]
                value_a = _condition_scalar(report_a, key)
                value_b = _condition_scalar(report_b, key)
                if (
                    value_a is None
                    or value_b is None
                    or not np.isfinite(value_a)
                    or not np.isfinite(value_b)
                ):
                    continue
                group_a = str(report_a.get("source_video_group", condition_id))
                group_b = str(report_b.get("source_video_group", condition_id))
                if group_a != group_b:
                    raise ValueError(
                        f"Source-video group mismatch for {condition_id}: "
                        f"{group_a!r} vs {group_b!r}"
                    )
                grouped_differences[group_a].append(float(value_a - value_b))
                values_a.append(float(value_a))
                values_b.append(float(value_b))
            groups = sorted(grouped_differences)
            if not groups:
                comparison["metrics"][key] = {
                    "method_a_mean": None,
                    "method_b_mean": None,
                    "mean_difference": None,
                    "ci95_low": None,
                    "ci95_high": None,
                    "method_a_better_probability": None,
                    "paired_condition_count": 0,
                    "cluster_count": 0,
                }
                continue
            observed = np.concatenate(
                [np.asarray(grouped_differences[group], dtype=np.float64) for group in groups]
            )
            rng = np.random.default_rng(seed + metric_index)
            bootstrapped = np.empty(iterations, dtype=np.float64)
            for iteration in range(iterations):
                sampled = rng.integers(0, len(groups), size=len(groups))
                sample_values = np.concatenate(
                    [
                        np.asarray(grouped_differences[groups[index]], dtype=np.float64)
                        for index in sampled
                    ]
                )
                bootstrapped[iteration] = sample_values.mean()
            comparison["metrics"][key] = {
                "method_a_mean": float(np.mean(values_a)),
                "method_b_mean": float(np.mean(values_b)),
                "mean_difference": float(observed.mean()),
                "ci95_low": float(np.percentile(bootstrapped, 2.5)),
                "ci95_high": float(np.percentile(bootstrapped, 97.5)),
                "method_a_better_probability": float(np.mean(bootstrapped < 0.0)),
                "paired_condition_count": int(len(observed)),
                "cluster_count": len(groups),
            }
        outputs.append(comparison)
    return outputs


def _validate_group(entries: Sequence[ManifestEntry]) -> None:
    rollout_ids = [entry.rollout_id for entry in entries]
    duplicates = sorted(
        {value for value in rollout_ids if rollout_ids.count(value) > 1}
    )
    if duplicates:
        raise ValueError(
            f"Duplicate rollout ids for {entries[0].method}/{entries[0].condition_id}: "
            f"{duplicates}"
        )
    gt_protocols = {
        (
            str(entry.gt_h5) if entry.gt_h5 is not None else None,
            entry.gt_fps,
            entry.gt_start_frame,
            entry.gt_stop_frame,
            entry.options.get("gt_source", "h5"),
        )
        for entry in entries
    }
    if len(gt_protocols) > 1:
        raise ValueError(
            f"Rollouts for {entries[0].method}/{entries[0].condition_id} use "
            f"different GT protocols: {sorted(map(str, gt_protocols))}"
        )


def _condition_sets(entries: Sequence[ManifestEntry]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        result[entry.method].add(entry.condition_id)
    return dict(result)


def _validate_method_conditions(
    entries: Sequence[ManifestEntry],
    *,
    require_matched_conditions: bool,
) -> list[str]:
    condition_sets = _condition_sets(entries)
    if len(condition_sets) <= 1:
        return []
    unique_sets = {frozenset(values) for values in condition_sets.values()}
    if len(unique_sets) == 1:
        return []
    details = "; ".join(
        f"{method}={sorted(conditions)}"
        for method, conditions in sorted(condition_sets.items())
    )
    message = f"Methods do not contain the same condition ids: {details}"
    if require_matched_conditions:
        raise ValueError(
            message + ". Add the missing rollouts or pass --allow-unmatched-conditions "
            "for a development-only report."
        )
    return [
        message
        + "; method-level aggregates are not a controlled cross-method comparison"
    ]


def _validate_shared_ground_truth(
    reference: MotionSequence,
    candidate: MotionSequence,
) -> None:
    mismatch: list[str] = []
    if reference.fps != candidate.fps:
        mismatch.append(f"fps {reference.fps} vs {candidate.fps}")
    if reference.joints_m.shape != candidate.joints_m.shape:
        mismatch.append(
            f"joint shapes {reference.joints_m.shape} vs {candidate.joints_m.shape}"
        )
    elif not np.allclose(reference.joints_m, candidate.joints_m, atol=1e-6, rtol=0.0):
        mismatch.append("joint values")
    if reference.global_orient.shape != candidate.global_orient.shape:
        mismatch.append(
            "global-orientation shapes "
            f"{reference.global_orient.shape} vs {candidate.global_orient.shape}"
        )
    elif not np.allclose(
        reference.global_orient,
        candidate.global_orient,
        atol=1e-7,
        rtol=0.0,
    ):
        mismatch.append("global-orientation values")
    if not np.array_equal(reference.hand_valid, candidate.hand_valid):
        mismatch.append("hand-valid masks")
    if (reference.object_point_m is None) != (candidate.object_point_m is None):
        mismatch.append("object point")
    elif (
        reference.object_point_m is not None
        and candidate.object_point_m is not None
        and not np.allclose(
            reference.object_point_m,
            candidate.object_point_m,
            atol=2e-3,
            rtol=0.0,
        )
    ):
        mismatch.append("object point")
    if mismatch:
        raise ValueError(
            f"Condition {reference.condition_id!r} has inconsistent GT across methods "
            f"({', '.join(mismatch)}). Use the same gt_h5, gt_fps, frame range, "
            "and gt_source=h5 for a controlled comparison."
        )


def evaluate_entries(
    entries: Sequence[ManifestEntry],
    *,
    decoder: ManoDecoder,
    config: EvaluationConfig,
    require_matched_conditions: bool = True,
) -> tuple[
    dict[str, Any], dict[tuple[str, str], tuple[list[MotionSequence], MotionSequence]]
]:
    if not entries:
        raise ValueError("At least one manifest entry is required")
    groups: dict[tuple[str, str], list[ManifestEntry]] = defaultdict(list)
    for entry in entries:
        groups[(entry.method, entry.condition_id)].append(entry)

    loaded: dict[tuple[str, str], tuple[list[MotionSequence], MotionSequence]] = {}
    condition_reports: list[dict[str, Any]] = []
    warnings = _validate_method_conditions(
        entries,
        require_matched_conditions=require_matched_conditions,
    )
    ground_truth_by_condition: dict[str, MotionSequence] = {}
    for key in sorted(groups):
        group_entries = groups[key]
        _validate_group(group_entries)
        first_prediction, ground_truth = load_entry(group_entries[0], decoder)
        if group_entries[0].gt_fps is None:
            warnings.append(
                f"{key[0]}/{key[1]}: gt_fps is omitted and inherited from the "
                f"prediction fps ({group_entries[0].fps:g}); set gt_fps explicitly"
            )
        reference_ground_truth = ground_truth_by_condition.get(key[1])
        if reference_ground_truth is None:
            ground_truth_by_condition[key[1]] = ground_truth
        else:
            _validate_shared_ground_truth(reference_ground_truth, ground_truth)
        predictions = [first_prediction]
        for entry in group_entries[1:]:
            prediction, _ = load_entry(
                entry,
                decoder,
                ground_truth_override=ground_truth,
            )
            predictions.append(prediction)
        for prediction in predictions:
            object_mismatch = (
                (prediction.object_point_m is None)
                != (ground_truth.object_point_m is None)
            ) or (
                prediction.object_point_m is not None
                and ground_truth.object_point_m is not None
                and not np.allclose(
                    prediction.object_point_m,
                    ground_truth.object_point_m,
                    atol=2e-3,
                    rtol=0.0,
                )
            )
            if object_mismatch:
                raise ValueError(
                    f"Object point mismatch for {key}/{prediction.rollout_id}: "
                    f"{prediction.object_point_m} vs {ground_truth.object_point_m}"
                )
        report = evaluate_condition(predictions, ground_truth, config)
        condition_reports.append(report)
        warnings.extend(
            f"{key[0]}/{key[1]}: {warning}" for warning in report["warnings"]
        )
        loaded[key] = (predictions, ground_truth)

    by_method: dict[str, Any] = {}
    methods = sorted({report["method"] for report in condition_reports})
    for method in methods:
        method_reports = [
            report for report in condition_reports if report["method"] == method
        ]
        method_metrics = {
            key: _numeric_summary(
                _condition_scalar(report, key) for report in method_reports
            )
            for key in METHOD_METRIC_KEYS
        }
        by_method[method] = {
            "condition_count": len(method_reports),
            "metrics": method_metrics,
            "conditions_with_diversity": sum(
                bool(report["diversity"].get("available")) for report in method_reports
            ),
            "mean_evaluated_rollouts": float(
                np.mean([report["evaluated_rollouts"] for report in method_reports])
            ),
        }
        if config.latentact_paper_common:
            by_method[method]["latentact_table1_pose"] = {
                "m_pe_cm": _scaled_summary(method_metrics["mpjpe_mm"], 0.1),
                "m_pa_cm": _scaled_summary(
                    method_metrics["pa_mpjpe_global_mm"], 0.1
                ),
                "mapping": {
                    "m_pe_cm": "mpjpe_mm / 10",
                    "m_pa_cm": "pa_mpjpe_global_mm / 10",
                },
            }

    object_condition_count = sum(
        ground_truth.object_point_m is not None
        for ground_truth in ground_truth_by_condition.values()
    )
    total_condition_count = len(ground_truth_by_condition)
    object_metric_availability = (
        "all conditions"
        if object_condition_count == total_condition_count
        else (
            "no conditions"
            if object_condition_count == 0
            else f"{object_condition_count}/{total_condition_count} conditions"
        )
    )
    if object_condition_count == 0:
        warnings.append(
            "all conditions lack an object/contact coordinate; object-distance "
            "and closest-object global-orientation metrics were skipped"
        )
    elif object_condition_count < total_condition_count:
        warnings.append(
            "some conditions lack an object/contact coordinate; object-conditioned "
            "metric aggregates include only conditions where it is available"
        )
    report = {
        "metric_version": METRIC_VERSION,
        "canonical_schema_version": SCHEMA_VERSION,
        "protocol": {
            "name": config.protocol,
            "paper_compatible_common_subset": config.latentact_paper_common,
            "benchmark_scope": (
                "matched action-start common subset; not LatentAct's full stride-1 test benchmark"
                if config.latentact_paper_common
                else "configured generation evaluation"
            ),
            "coordinate_frame": "fixed first camera (camera-0)",
            "distance_unit": "millimetres unless the key ends in _m or _mps2",
            "rotation_unit": "degrees (SO(3) geodesic angle)",
            "smoothness": "absolute MANO-joint acceleration magnitude; lower is smoother",
            "acceleration_error": "mean norm of predicted minus GT acceleration vectors",
            "mpjpe": "mean error over valid MANO joints in fixed first-camera coordinates",
            "mpjpe_ra": (
                "root-aligned MPJPE after subtracting each frame's wrist, "
                "matching LatentAct mpjpe_ra"
            ),
            "pa_mpjpe_frame": (
                "one scale/rotation/translation Procrustes transform per frame, "
                "matching LatentAct mpjpe_pa"
            ),
            "pa_mpjpe_global": (
                "one scale/rotation/translation Procrustes transform over all valid "
                "trajectory joints, matching LatentAct mpjpe_pa_g"
            ),
            "pa_mpjpe_first_frame": (
                "fit one similarity transform on frame zero and apply it to the "
                "complete trajectory, matching LatentAct mpjpe_pa_f"
            ),
            "contact_f1": (
                "not computed: LatentAct's official F1 requires per-vertex GT contact "
                "labels, which GenHand/H5 comparison artifacts do not expose"
            ),
            "trajectory": (
                "wrist-joint trajectory against GT on 30 native HoloAssist timestamps"
                if config.protocol == "latentact_30step"
                else "wrist-joint trajectory against GT after normalized-progress resampling"
            ),
            "trajectory_similarity": (
                "mean 3D distance along the minimum-total-cost monotonic DTW path; "
                "preserves order and absolute camera-0 position while allowing timing warp"
            ),
            "trajectory_relative_similarity": (
                "prediction and GT each subtract their own resampled frame-0 wrist "
                "before monotonic DTW; no rotation or scale alignment"
            ),
            "object_distance": (
                "wrist to one fixed 3D object point lifted from frame 0; "
                f"available for {object_metric_availability}"
            ),
            "object_metric_availability": object_metric_availability,
            "best_of": config.best_of,
            "best_selection_metric": config.selection_metric,
            "best_selection_policy": (
                "K=1; no oracle rollout selection"
                if config.latentact_paper_common
                else (
                    "one oracle rollout is selected only by absolute trajectory_dtw_mm, "
                    "then reused for every best-rollout metric"
                )
            ),
            "rollout_reliability": (
                "mean trajectory DTW over every evaluated rollout for each condition"
            ),
            "contact_aligned_global_orientation": (
                "prediction and GT independently center contiguous windows on their "
                "own resampled minimum wrist-object-distance frames, then compare "
                "SO(3) geodesic angle at matched normalized window progress"
            ),
            "closest_frames": config.closest_frames,
            "resample_frames": (
                config.latentact_window_steps
                if config.protocol == "latentact_30step"
                else config.resample_frames
            ),
            "latentact_window_steps": config.latentact_window_steps,
            "diversity": "within-condition mean pairwise rollout distance",
            "missing_hand_policy": "masked; LatentAct right-only output does not create a left-hand zero score",
            "aggregate_hands": config.aggregate_hands,
            "condition_matching": (
                "required across methods"
                if require_matched_conditions
                else "unmatched conditions allowed; not controlled for cross-method comparison"
            ),
            "uncertainty": (
                "paired 10,000-replicate bootstrap confidence intervals clustered "
                "by HoloAssist source video"
            ),
        },
        "entry_count": len(entries),
        "group_count": len(condition_reports),
        "method_count": len(methods),
        "by_method": by_method,
        "paired_comparisons": _paired_cluster_bootstrap(condition_reports),
        "conditions": condition_reports,
        "warnings": warnings,
    }
    return report, loaded


def _write_summary_csv(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "condition_count", "mean_evaluated_rollouts"]
    fields.extend(f"{key}_mean" for key in METHOD_METRIC_KEYS)
    fields.extend(f"{key}_std" for key in METHOD_METRIC_KEYS)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method, values in report["by_method"].items():
            row: dict[str, Any] = {
                "method": method,
                "condition_count": values["condition_count"],
                "mean_evaluated_rollouts": values["mean_evaluated_rollouts"],
            }
            for key in METHOD_METRIC_KEYS:
                row[f"{key}_mean"] = values["metrics"][key]["mean"]
                row[f"{key}_std"] = values["metrics"][key]["std"]
            writer.writerow(row)


def _write_condition_csv(path: Path, report: Mapping[str, Any]) -> None:
    fields = [
        "method",
        "condition_id",
        "available_rollouts",
        "evaluated_rollouts",
        "best_rollout_id",
        *METHOD_METRIC_KEYS,
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for condition in report["conditions"]:
            row: dict[str, Any] = {
                "method": condition["method"],
                "condition_id": condition["condition_id"],
                "available_rollouts": condition["available_rollouts"],
                "evaluated_rollouts": condition["evaluated_rollouts"],
                "best_rollout_id": condition["best_rollout"]["rollout_id"],
            }
            row.update(
                {key: _condition_scalar(condition, key) for key in METHOD_METRIC_KEYS}
            )
            writer.writerow(row)


def _write_paired_bootstrap_csv(path: Path, report: Mapping[str, Any]) -> None:
    fields = [
        "method_a",
        "method_b",
        "metric",
        "method_a_mean",
        "method_b_mean",
        "mean_difference",
        "ci95_low",
        "ci95_high",
        "method_a_better_probability",
        "paired_condition_count",
        "cluster_count",
        "bootstrap_iterations",
        "bootstrap_seed",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for comparison in report.get("paired_comparisons", []):
            for key, values in comparison.get("metrics", {}).items():
                writer.writerow(
                    {
                        "method_a": comparison["method_a"],
                        "method_b": comparison["method_b"],
                        "metric": key,
                        **{field: values.get(field) for field in fields[3:11]},
                        "bootstrap_iterations": comparison["bootstrap_iterations"],
                        "bootstrap_seed": comparison["bootstrap_seed"],
                    }
                )


def _markdown_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_number(value: object, *, decimals: int = 3) -> str:
    if value is None:
        return "—"
    number = float(value)
    if not math.isfinite(number):
        return "—"
    return f"{number:.{decimals}f}"


def _markdown_stat(summary: Mapping[str, Any]) -> str:
    mean = summary.get("mean")
    std = summary.get("std")
    if mean is None:
        return "—"
    return f"{_markdown_number(mean)} ± {_markdown_number(std)}"


def render_summary_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact human-readable companion to report.json."""

    protocol = report.get("protocol", {})
    object_metrics_available = any(
        values.get("metrics", {})
        .get("object_min_distance_error_mm", {})
        .get("count", 0)
        for values in report.get("by_method", {}).values()
    )
    lines = [
        "# Generation Metrics Summary",
        "",
        "## Protocol",
        "",
        f"- Metric version: `{_markdown_cell(report.get('metric_version', 'unknown'))}`",
        f"- Protocol: `{_markdown_cell(protocol.get('name', 'full_sequence'))}`",
        "- Benchmark scope: "
        f"{_markdown_cell(protocol.get('benchmark_scope', 'configured generation evaluation'))}",
        f"- Entries: {int(report.get('entry_count', 0))}",
        f"- Methods: {int(report.get('method_count', 0))}",
        f"- Best-of K: {int(protocol.get('best_of', 0))}",
        "- Best-rollout selection: "
        f"`{_markdown_cell(protocol.get('best_selection_metric', 'unknown'))}`",
        f"- Aggregate hands: `{_markdown_cell(protocol.get('aggregate_hands', 'unknown'))}`",
        f"- Coordinate frame: {_markdown_cell(protocol.get('coordinate_frame', 'unknown'))}",
        f"- Condition matching: {_markdown_cell(protocol.get('condition_matching', 'unknown'))}",
        "- Object-conditioned metrics: "
        f"{_markdown_cell(protocol.get('object_metric_availability', 'unknown'))}",
        "",
        "Values below are mean ± standard deviation over conditions. Lower is better.",
        "",
    ]
    if protocol.get("paper_compatible_common_subset"):
        lines.extend(
            [
                "## LatentAct paper-column mapping (matched common subset)",
                "",
                "These columns use the paper's pose-metric definitions and units, "
                "but the rows are evaluated on the matched action-start common subset, "
                "not on LatentAct's full stride-1 test benchmark.",
                "",
                "| Method | M-PE ↓ (cm) | M-PA ↓ (cm) | Conditions |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for method, values in sorted(report.get("by_method", {}).items()):
            paper_pose = values.get("latentact_table1_pose", {})
            lines.append(
                "| "
                + " | ".join(
                    [
                        _markdown_cell(method),
                        _markdown_stat(paper_pose.get("m_pe_cm", {})),
                        _markdown_stat(paper_pose.get("m_pa_cm", {})),
                        str(values.get("condition_count", 0)),
                    ]
                )
                + " |"
            )
        lines.append("")
    lines.extend(["## Headline metrics", ""])
    headline_labels = [
        "Method",
        "Conditions",
        "Rollouts / condition",
        "Trajectory DTW best ↓ (mm)",
        "Trajectory DTW mean ↓ (mm)",
        "Relative DTW @ best ↓ (mm)",
        "Relative DTW mean ↓ (mm)",
    ]
    accuracy_keys = [
        "trajectory_dtw_mm",
        "trajectory_dtw_mean_rollouts_mm",
        "trajectory_relative_dtw_mm",
        "trajectory_relative_dtw_mean_rollouts_mm",
    ]
    if object_metrics_available:
        headline_labels.extend(
            [
                "Closest object distance error ↓ (mm)",
                "Contact-aligned GO (20f) ↓ (deg)",
            ]
        )
        accuracy_keys.extend(
            ["object_min_distance_error_mm", "closest_global_orient_mean_deg"]
        )
    headline_labels.append("Acceleration ↓ (m/s²)")
    accuracy_keys.append("acceleration_mean_mps2")
    lines.append("| " + " | ".join(headline_labels) + " |")
    lines.append(
        "| "
        + " | ".join(
            "---" if index == 0 else "---:" for index in range(len(headline_labels))
        )
        + " |"
    )
    for method, values in sorted(report.get("by_method", {}).items()):
        metrics = values["metrics"]
        cells = [
            _markdown_cell(method),
            str(values["condition_count"]),
            _markdown_number(values["mean_evaluated_rollouts"], decimals=1),
            *[_markdown_stat(metrics.get(key, {})) for key in accuracy_keys],
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## LatentAct-compatible pose metrics",
            "",
            "MPJPE is measured in the fixed first-camera frame. RA subtracts the "
            "wrist; Frame PA fits each frame independently; Global PA fits the "
            "complete T×21 trajectory; First-frame PA fits frame 0 and reuses that "
            "transform for the complete trajectory.",
            "",
            "| Method | MPJPE best (mm) | RA-MPJPE best (mm) | "
            "Frame PA best (mm) | Global PA best (mm) | First-frame PA best (mm) | "
            "Acceleration error best (m/s²) | Acceleration error mean (m/s²) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    pose_keys = (
        "mpjpe_mm",
        "mpjpe_ra_mm",
        "pa_mpjpe_frame_mm",
        "pa_mpjpe_global_mm",
        "pa_mpjpe_first_frame_mm",
        "acceleration_error_mps2",
        "acceleration_error_mean_rollouts_mps2",
    )
    for method, values in sorted(report.get("by_method", {}).items()):
        metrics = values["metrics"]
        cells = [_markdown_cell(method)] + [
            _markdown_stat(metrics.get(key, {})) for key in pose_keys
        ]
        lines.append("| " + " | ".join(cells) + " |")

    paired = report.get("paired_comparisons", [])
    if paired:
        lines.extend(
            [
                "",
                "## Paired source-video bootstrap",
                "",
                "Differences are method A minus method B. Negative values favor "
                "method A; 95% confidence intervals resample source videos and keep "
                "all actions from each sampled video together.",
                "",
                "| Comparison | Metric | A mean | B mean | A−B | 95% CI | Videos |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        paired_keys = (
            "trajectory_dtw_mm",
            "trajectory_relative_dtw_mm",
            "mpjpe_mm",
            "mpjpe_ra_mm",
            "pa_mpjpe_frame_mm",
            "pa_mpjpe_global_mm",
            "pa_mpjpe_first_frame_mm",
        )
        for comparison in paired:
            label = f"{comparison['method_a']} vs {comparison['method_b']}"
            for key in paired_keys:
                values = comparison.get("metrics", {}).get(key, {})
                if values.get("mean_difference") is None:
                    continue
                ci = (
                    f"[{_markdown_number(values.get('ci95_low'))}, "
                    f"{_markdown_number(values.get('ci95_high'))}]"
                )
                cells = [
                    _markdown_cell(label),
                    _markdown_cell(key),
                    _markdown_number(values.get("method_a_mean")),
                    _markdown_number(values.get("method_b_mean")),
                    _markdown_number(values.get("mean_difference")),
                    ci,
                    str(values.get("cluster_count", 0)),
                ]
                lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Diversity",
            "",
            "Diversity is descriptive rather than an accuracy score; larger is not "
            "automatically better.",
            "",
            "| Method | Wrist trajectory (mm) | Global joints (mm) | "
            "Root-relative pose (mm) | Global orientation (deg) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    diversity_keys = (
        "diversity_trajectory_mean_mm",
        "diversity_joint_global_mean_mm",
        "diversity_pose_root_relative_mean_mm",
        "diversity_global_orient_mean_deg",
    )
    for method, values in sorted(report.get("by_method", {}).items()):
        metrics = values["metrics"]
        cells = [_markdown_cell(method)] + [
            _markdown_stat(metrics.get(key, {})) for key in diversity_keys
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Per-condition best rollout",
            "",
            "The best rollout is selected once by the configured selection metric and "
            "reused for all metrics in its row.",
            "",
        ]
    )
    condition_labels = [
        "Method",
        "Condition",
        "Evaluated rollouts",
        "Best rollout",
        "Trajectory DTW best ↓ (mm)",
        "Trajectory DTW mean ↓ (mm)",
        "Relative DTW @ best ↓ (mm)",
        "Relative DTW mean ↓ (mm)",
    ]
    if object_metrics_available:
        condition_labels.extend(
            ["Closest object distance error ↓ (mm)", "Contact-aligned GO (20f) ↓ (deg)"]
        )
    lines.append("| " + " | ".join(condition_labels) + " |")
    lines.append(
        "| "
        + " | ".join(
            "---" if index in (0, 1, 3) else "---:"
            for index in range(len(condition_labels))
        )
        + " |"
    )
    for condition in sorted(
        report.get("conditions", []),
        key=lambda item: (str(item["method"]), str(item["condition_id"])),
    ):
        best = condition["best_rollout"]
        cells = [
            _markdown_cell(condition["method"]),
            _markdown_cell(condition["condition_id"]),
            str(condition["evaluated_rollouts"]),
            _markdown_cell(best["rollout_id"]),
            _markdown_number(_condition_scalar(condition, "trajectory_dtw_mm")),
            _markdown_number(
                _condition_scalar(condition, "trajectory_dtw_mean_rollouts_mm")
            ),
            _markdown_number(
                _condition_scalar(condition, "trajectory_relative_dtw_mm")
            ),
            _markdown_number(
                _condition_scalar(condition, "trajectory_relative_dtw_mean_rollouts_mm")
            ),
        ]
        if object_metrics_available:
            cells.extend(
                [
                    _markdown_number(
                        _condition_scalar(condition, "object_min_distance_error_mm")
                    ),
                    _markdown_number(
                        _condition_scalar(condition, "closest_global_orient_mean_deg")
                    ),
                ]
            )
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Interpretation notes",
            "",
            "- Smoothness is absolute MANO-joint acceleration; compare it with the "
            "saved GT acceleration plots rather than minimizing it without context.",
            "- Trajectory DTW uses monotonic temporal alignment and mean 3D wrist "
            "distance. It preserves trajectory order and absolute camera-0 position, "
            "but does not require frame-to-frame timing equality.",
            "- Relative trajectory DTW subtracts each trajectory's own frame-0 wrist "
            "position before DTW; it applies no rotation or scale alignment.",
            "- Coverage is the absolute-DTW best-of-K score. Reliability is the mean "
            "absolute DTW over all K evaluated rollouts. Relative best uses the same "
            "absolute-DTW-selected rollout, never a separately selected winner.",
            "- For future-wrist-conditioned models, wrist trajectory metrics primarily "
            "measure condition adherence rather than unconstrained trajectory generation.",
            "- Diversity is computed within each condition across evaluated rollouts.",
            "- LatentAct's official per-vertex contact F1 is not reported here: the "
            "shared GenHand H5 artifacts do not contain the required per-vertex GT "
            "contact labels, so it cannot be computed symmetrically for both methods.",
        ]
    )
    if object_metrics_available:
        lines.extend(
            [
                "- Contact-aligned global orientation independently centers contiguous "
                "prediction and GT windows on their own minimum wrist-object-distance "
                "frames after resampling, then compares matched normalized window progress.",
                "- Closest object distance error is the absolute difference between "
                "the prediction's minimum wrist-object distance and GT's minimum "
                "wrist-object distance.",
            ]
        )
    else:
        lines.append(
            "- Object-distance and closest-object orientation metrics are omitted "
            "because these conditions have no object/contact coordinate."
        )
    warnings = list(report.get("warnings", []))
    lines.extend(["", "## Warnings", ""])
    if warnings:
        lines.extend(f"- {_markdown_cell(warning)}" for warning in warnings)
    else:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def write_summary_markdown(path: str | Path, report: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_summary_markdown(report), encoding="utf-8")


def _mean_curves(
    curves: Sequence[Sequence[float | None]], points: int = 100
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    target_x = np.linspace(0.0, 1.0, points)
    for curve in curves:
        array = np.asarray(
            [np.nan if value is None else value for value in curve], dtype=float
        )
        finite = np.flatnonzero(np.isfinite(array))
        if finite.size == 0:
            continue
        source_x = np.linspace(0.0, 1.0, len(array))
        if finite.size == 1:
            outputs.append(np.full(points, array[finite[0]], dtype=float))
        else:
            outputs.append(np.interp(target_x, source_x[finite], array[finite]))
    return np.mean(outputs, axis=0) if outputs else np.full(points, np.nan)


def _plot_acceleration(report: Mapping[str, Any], output_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: list[str] = []
    for hand_name in HAND_NAMES:
        per_joint: dict[str, list[list[float | None]]] = defaultdict(list)
        temporal: dict[str, list[list[float | None]]] = defaultdict(list)
        seen_gt: set[str] = set()
        for condition in report["conditions"]:
            method = condition["method"]
            for rollout in condition["rollouts"]:
                values = rollout["smoothness"]["acceleration_mps2"]["per_hand"][
                    hand_name
                ]
                if values["count"]:
                    per_joint[method].append(values["per_joint_mean_mps2"])
                    temporal[method].append(values["temporal_mean_mps2"])
            gt_key = condition["condition_id"]
            if gt_key not in seen_gt:
                gt_values = condition["ground_truth"]["smoothness"][
                    "acceleration_mps2"
                ]["per_hand"][hand_name]
                if gt_values["count"]:
                    per_joint["GT"].append(gt_values["per_joint_mean_mps2"])
                    temporal["GT"].append(gt_values["temporal_mean_mps2"])
                seen_gt.add(gt_key)
        if not per_joint:
            continue

        fig, axis = plt.subplots(figsize=(10, 4.8))
        for method in sorted(per_joint, key=lambda value: (value != "GT", value)):
            values = np.asarray(
                [
                    [np.nan if item is None else item for item in row]
                    for row in per_joint[method]
                ],
                dtype=float,
            )
            axis.plot(
                np.arange(values.shape[1]), np.nanmean(values, axis=0), label=method
            )
        axis.set_xlabel("MANO joint index (0 = wrist)")
        axis.set_ylabel("Mean acceleration (m/s²)")
        axis.set_title(f"{hand_name.capitalize()} hand acceleration by joint")
        axis.grid(alpha=0.25)
        axis.legend()
        fig.tight_layout()
        path = output_dir / f"acceleration_by_joint_{hand_name}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(str(path))

        fig, axis = plt.subplots(figsize=(10, 4.8))
        for method in sorted(temporal, key=lambda value: (value != "GT", value)):
            curve = _mean_curves(temporal[method])
            if np.isfinite(curve).any():
                axis.plot(np.linspace(0.0, 1.0, len(curve)), curve, label=method)
        axis.set_xlabel("Normalized motion progress")
        axis.set_ylabel("Mean joint acceleration (m/s²)")
        axis.set_title(f"{hand_name.capitalize()} hand acceleration curve")
        axis.grid(alpha=0.25)
        axis.legend()
        fig.tight_layout()
        path = output_dir / f"acceleration_curve_{hand_name}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(str(path))
    return paths


def _plot_object_distance_curves(
    report: Mapping[str, Any],
    loaded: Mapping[tuple[str, str], tuple[list[MotionSequence], MotionSequence]],
    output_dir: Path,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "object_distance_curves"
    plot_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    by_condition: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for condition_report in report["conditions"]:
        by_condition[condition_report["condition_id"]].append(condition_report)
    for condition_id, condition_reports in sorted(by_condition.items()):
        target_frames = int(condition_reports[0]["protocol"]["resample_frames"])
        first_key = (condition_reports[0]["method"], condition_id)
        _, ground_truth = loaded[first_key]
        if ground_truth.object_point_m is None:
            continue
        for hand_index, hand_name in enumerate(HAND_NAMES):
            gt_wrist, gt_valid = _resample_numeric(
                ground_truth.wrist_m[:, hand_index],
                ground_truth.hand_valid[:, hand_index],
                target_frames,
            )
            if not gt_valid.any():
                continue
            progress = np.linspace(0.0, 1.0, target_frames)
            gt_distance = (
                np.linalg.norm(gt_wrist - ground_truth.object_point_m[None], axis=-1)
                * 1000.0
            )
            gt_distance[~gt_valid] = np.nan
            fig, axis = plt.subplots(figsize=(8.5, 4.5))
            axis.plot(progress, gt_distance, label="GT", color="black", linewidth=2)
            plotted_methods = 0
            for condition in sorted(
                condition_reports, key=lambda item: str(item["method"])
            ):
                key = (condition["method"], condition_id)
                predictions, _ = loaded[key]
                best_id = condition["best_rollout"]["rollout_id"]
                prediction = next(
                    item for item in predictions if item.rollout_id == best_id
                )
                if prediction.object_point_m is None:
                    continue
                pred_wrist, pred_valid = _resample_numeric(
                    prediction.wrist_m[:, hand_index],
                    prediction.hand_valid[:, hand_index],
                    target_frames,
                )
                valid = pred_valid & gt_valid
                if not valid.any():
                    continue
                pred_distance = (
                    np.linalg.norm(
                        pred_wrist - prediction.object_point_m[None], axis=-1
                    )
                    * 1000.0
                )
                pred_distance[~valid] = np.nan
                axis.plot(
                    progress,
                    pred_distance,
                    label=f"{condition['method']} (best {best_id})",
                )
                plotted_methods += 1
            if not plotted_methods:
                plt.close(fig)
                continue
            axis.set_xlabel("Normalized motion progress")
            axis.set_ylabel("Wrist-to-object distance (mm)")
            axis.set_title(f"{condition_id} · {hand_name} · best rollouts")
            axis.grid(alpha=0.25)
            axis.legend()
            fig.tight_layout()
            path = plot_dir / (f"{_safe_component(condition_id)}__{hand_name}.png")
            fig.savefig(path, dpi=180)
            plt.close(fig)
            paths.append(str(path))
    return paths


def write_report(
    output_dir: str | Path,
    report: dict[str, Any],
    loaded: Mapping[tuple[str, str], tuple[list[MotionSequence], MotionSequence]],
    *,
    plots: bool = True,
) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Any] = {
        "report_json": str(output_dir / "report.json"),
        "summary_markdown": str(output_dir / "summary.md"),
        "summary_csv": str(output_dir / "summary.csv"),
        "per_condition_csv": str(output_dir / "per_condition.csv"),
        "paired_bootstrap_csv": str(output_dir / "paired_bootstrap.csv"),
        "plots": [],
    }
    if plots:
        try:
            artifacts["plots"].extend(_plot_acceleration(report, output_dir))
            artifacts["plots"].extend(
                _plot_object_distance_curves(report, loaded, output_dir)
            )
        except ImportError as error:
            report["warnings"].append(
                f"plots skipped because matplotlib is unavailable: {error}"
            )
    report["artifacts"] = artifacts
    safe_report = _json_safe(report)
    Path(artifacts["report_json"]).write_text(
        json.dumps(safe_report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_summary_csv(Path(artifacts["summary_csv"]), safe_report)
    _write_condition_csv(Path(artifacts["per_condition_csv"]), safe_report)
    _write_paired_bootstrap_csv(
        Path(artifacts["paired_bootstrap_csv"]), safe_report
    )
    write_summary_markdown(Path(artifacts["summary_markdown"]), safe_report)
    return safe_report


def run_manifest(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    mano_assets_root: str | Path,
    mano_device: str = "cpu",
    config: EvaluationConfig | None = None,
    plots: bool = True,
    require_matched_conditions: bool = True,
) -> dict[str, Any]:
    entries = load_manifest(manifest_path)
    decoder = ManoDecoder(mano_assets_root, device=mano_device)
    report, loaded = evaluate_entries(
        entries,
        decoder=decoder,
        config=config or EvaluationConfig(),
        require_matched_conditions=require_matched_conditions,
    )
    report["manifest_path"] = str(Path(manifest_path).expanduser().resolve())
    return write_report(output_dir, report, loaded, plots=plots)
