#!/usr/bin/env python3
"""Paired sequence bootstrap for the mixed-vs-regression-only reconstruction claim."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


LOWER_IS_BETTER = {
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "mpvpe_abs_mm",
    "mpvpe_root_relative_mm",
    "pred_transl_l2_mm",
    "cam_rte_percent",
    "cam_accel_error_mps2",
}
HIGHER_IS_BETTER = {"pa_joint_auc_0_50"}
PRIMARY_METRICS = ("mpjpe_abs_mm", "mpvpe_abs_mm")
METRIC_ORDER = (
    "mpjpe_abs_mm",
    "mpvpe_abs_mm",
    "mpjpe_root_relative_mm",
    "mpvpe_root_relative_mm",
    "pa_mpjpe_mm",
    "pred_transl_l2_mm",
    "cam_rte_percent",
    "cam_accel_error_mps2",
    "pa_joint_auc_0_50",
)
METRIC_LABELS = {
    "mpjpe_abs_mm": "MPJPE abs (mm)",
    "mpvpe_abs_mm": "MPVPE abs (mm)",
    "mpjpe_root_relative_mm": "MPJPE root (mm)",
    "mpvpe_root_relative_mm": "MPVPE root (mm)",
    "pa_mpjpe_mm": "PA-MPJPE (mm)",
    "pred_transl_l2_mm": "translation L2 (mm)",
    "cam_rte_percent": "camera RTE (%)",
    "cam_accel_error_mps2": "acceleration error (m/s^2)",
    "pa_joint_auc_0_50": "PA-AUC",
}


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return payload


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("Cannot take a percentile of an empty list")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def weight_key(metric: str) -> str:
    if metric == "cam_accel_error_mps2":
        return "valid_accel_triplets"
    if metric == "cam_rte_percent":
        return "valid_rte_frames"
    return "valid_hand_frames"


def weighted_mean(rows: list[dict[str, Any]], metric: str, indices: list[int]) -> float:
    numerator = 0.0
    denominator = 0.0
    key = weight_key(metric)
    for index in indices:
        row = rows[index]
        value = row.get(metric)
        weight = float(row.get(key, 0) or 0)
        if value is None or weight <= 0:
            continue
        numerator += float(value) * weight
        denominator += weight
    if denominator <= 0:
        raise ValueError(f"No valid values for {metric}")
    return numerator / denominator


def oriented_gain(mixed: float, regression_only: float, metric: str) -> float:
    if metric in LOWER_IS_BETTER:
        return regression_only - mixed
    if metric in HIGHER_IS_BETTER:
        return mixed - regression_only
    raise KeyError(f"Metric direction is not declared: {metric}")


def paired_bootstrap(
    mixed_rows: list[dict[str, Any]],
    regression_rows: list[dict[str, Any]],
    metric: str,
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    mixed_by_seq = {str(row["seq"]): row for row in mixed_rows}
    regression_by_seq = {str(row["seq"]): row for row in regression_rows}
    if set(mixed_by_seq) != set(regression_by_seq):
        raise ValueError(
            f"Sequence mismatch for {metric}: mixed={sorted(mixed_by_seq)} "
            f"regression_only={sorted(regression_by_seq)}"
        )
    seqs = sorted(mixed_by_seq)
    mixed = [mixed_by_seq[seq] for seq in seqs]
    regression = [regression_by_seq[seq] for seq in seqs]
    valid_indices = [
        index
        for index, (mixed_row, regression_row) in enumerate(zip(mixed, regression, strict=True))
        if mixed_row.get(metric) is not None
        and regression_row.get(metric) is not None
        and float(mixed_row.get(weight_key(metric), 0) or 0) > 0
        and float(regression_row.get(weight_key(metric), 0) or 0) > 0
    ]
    if not valid_indices:
        raise ValueError(f"No paired sequences for {metric}")

    mixed_mean = weighted_mean(mixed, metric, valid_indices)
    regression_mean = weighted_mean(regression, metric, valid_indices)
    gain = oriented_gain(mixed_mean, regression_mean, metric)
    rng = random.Random(seed)
    bootstrap_gains = []
    for _ in range(samples):
        draw = [rng.choice(valid_indices) for _ in valid_indices]
        bootstrap_gains.append(
            oriented_gain(
                weighted_mean(mixed, metric, draw),
                weighted_mean(regression, metric, draw),
                metric,
            )
        )
    relative_gain = (
        100.0 * gain / abs(regression_mean)
        if regression_mean != 0.0
        else None
    )
    return {
        "metric": metric,
        "direction": "lower" if metric in LOWER_IS_BETTER else "higher",
        "n_paired_sequences": len(valid_indices),
        "mixed": mixed_mean,
        "regression_only": regression_mean,
        "gain_mixed_over_regression_only": gain,
        "relative_gain_percent": relative_gain,
        "bootstrap_95_ci": [
            percentile(bootstrap_gains, 0.025),
            percentile(bootstrap_gains, 0.975),
        ],
        "bootstrap_probability_mixed_better": (
            sum(value > 0.0 for value in bootstrap_gains) / samples
        ),
    }


def raw_report_for(
    summary: dict[str, Any],
    *,
    label: str,
    dataset: str,
    split: str,
    protocol: str,
) -> dict[str, Any]:
    matches = [
        row
        for row in summary["evaluations"]
        if row["checkpoint_label"] == label
        and row["dataset"] == dataset
        and row["split"] == split
        and row["protocol"] == protocol
        and row["method"] == "regression"
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one regression report for {dataset}/{split} "
            f"{protocol} {label}, found {len(matches)}"
        )
    paths = matches[0].get("raw_reports", [])
    if len(paths) != 1:
        raise ValueError(f"Expected one deterministic raw report, got {paths}")
    return load_json(Path(paths[0]))


def validate_training_modes(
    summary: dict[str, Any], mixed_label: str, regression_label: str
) -> None:
    rows = {row["label"]: row for row in summary["checkpoints"]}
    if mixed_label not in rows or regression_label not in rows:
        raise ValueError(f"Missing checkpoint labels: {mixed_label}, {regression_label}")
    if set(rows[mixed_label].get("train_modes") or []) != {"regression", "diffusion"}:
        raise ValueError(f"{mixed_label} is not a mixed regression+diffusion checkpoint")
    if list(rows[regression_label].get("train_modes") or []) != ["regression"]:
        raise ValueError(f"{regression_label} is not regression-only")
    mixed_step = rows[mixed_label].get("global_step")
    regression_step = rows[regression_label].get("global_step")
    if mixed_step != regression_step:
        raise ValueError(
            f"Checkpoint steps are not matched: {mixed_step} vs {regression_step}"
        )


def claim_verdict(rows: list[dict[str, Any]]) -> str:
    primary = [
        row
        for row in rows
        if row["protocol"] == "detected" and row["metric"] in PRIMARY_METRICS
    ]
    if not primary:
        raise ValueError("No detected-protocol primary metrics were analyzed")
    if all(row["bootstrap_95_ci"][0] > 0.0 for row in primary):
        return "single_seed_supportive"
    if all(row["gain_mixed_over_regression_only"] > 0.0 for row in primary):
        return "directional_but_inconclusive"
    return "not_supported_or_mixed"


def render_markdown(payload: dict[str, Any]) -> str:
    verdict_text = {
        "single_seed_supportive": (
            "The matched-step, paired-sequence result supports the claim within this "
            "training seed. It does not yet establish a seed-robust general claim."
        ),
        "directional_but_inconclusive": (
            "The point estimates favor mixed training, but at least one primary 95% "
            "paired-bootstrap interval crosses zero."
        ),
        "not_supported_or_mixed": (
            "The primary reconstruction metrics do not consistently favor mixed training."
        ),
    }[payload["verdict"]]
    lines = [
        "# Does generation training improve reconstruction?",
        "",
        f"**Verdict:** {payload['verdict']}",
        "",
        verdict_text,
        "",
        (
            "Positive gain means the mixed regression+diffusion checkpoint is better than "
            "the regression-only checkpoint. Checkpoints are matched by optimizer step; "
            "inference is deterministic regression for both."
        ),
        "",
        "| dataset | protocol | metric | mixed | regression-only | gain | relative | 95% CI | P(gain>0) | n |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = sorted(
        payload["comparisons"],
        key=lambda row: (
            row["dataset"],
            row["split"],
            row["protocol"] != "detected",
            METRIC_ORDER.index(row["metric"]),
        ),
    )
    for row in ordered:
        low, high = row["bootstrap_95_ci"]
        relative = row["relative_gain_percent"]
        lines.append(
            f"| {row['dataset']}/{row['split']} | {row['protocol']} | "
            f"{METRIC_LABELS[row['metric']]} | {row['mixed']:.4f} | "
            f"{row['regression_only']:.4f} | {row['gain_mixed_over_regression_only']:.4f} | "
            f"{relative:.2f}% | [{low:.4f}, {high:.4f}] | "
            f"{row['bootstrap_probability_mixed_better']:.3f} | "
            f"{row['n_paired_sequences']} |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            "This is paired evidence from one training seed (seed 42). A paper-level general "
            "claim should repeat both training conditions with at least three matched seeds; "
            "sequence bootstrapping quantifies test-set variation, not training variation.",
            "",
            "The comparison matches optimizer step and training data exposure, not total "
            "training FLOPs: the mixed run computes both regression and diffusion objectives "
            "per step. Phrase a positive result as an auxiliary-objective benefit under a "
            "matched update budget, not as a compute-matched improvement.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--mixed-label", default="mixed")
    parser.add_argument("--regression-only-label", default="regression_only")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260920)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError("--bootstrap-samples must be positive")
    summary = load_json(args.summary.expanduser().resolve())
    validate_training_modes(summary, args.mixed_label, args.regression_only_label)
    dataset_splits = sorted(
        {
            (row["dataset"], row["split"])
            for row in summary["evaluations"]
            if row["method"] == "regression"
        }
    )
    comparisons = []
    for dataset, split in dataset_splits:
        for protocol in ("detected", "all_gt_oraclebbox"):
            mixed = raw_report_for(
                summary,
                label=args.mixed_label,
                dataset=dataset,
                split=split,
                protocol=protocol,
            )
            regression = raw_report_for(
                summary,
                label=args.regression_only_label,
                dataset=dataset,
                split=split,
                protocol=protocol,
            )
            available = set(mixed["metric_keys"]) & set(regression["metric_keys"])
            for metric in METRIC_ORDER:
                if metric not in available:
                    continue
                result = paired_bootstrap(
                    mixed["per_seq"],
                    regression["per_seq"],
                    metric,
                    samples=args.bootstrap_samples,
                    seed=(
                        args.bootstrap_seed
                        + sum(ord(char) for char in f"{dataset}/{split}/{protocol}/{metric}")
                    ),
                )
                result.update(
                    {"dataset": dataset, "split": split, "protocol": protocol}
                )
                comparisons.append(result)
    payload = {
        "schema": "generation_promotes_reconstruction_claim_v1",
        "source_summary": str(args.summary.expanduser().resolve()),
        "mixed_label": args.mixed_label,
        "regression_only_label": args.regression_only_label,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "primary_protocol": "detected",
        "primary_metrics": list(PRIMARY_METRICS),
        "verdict": claim_verdict(comparisons),
        "comparisons": comparisons,
        "claim_scope": "single_training_seed_paired_sequence_evidence",
        "budget_match": "matched_optimizer_step_not_matched_training_flops",
    }
    save_json(args.out_json.expanduser().resolve(), payload)
    markdown_path = args.out_md.expanduser().resolve()
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = markdown_path.with_suffix(markdown_path.suffix + ".tmp")
    temporary.write_text(render_markdown(payload), encoding="utf-8")
    temporary.replace(markdown_path)
    print(markdown_path)


if __name__ == "__main__":
    main()
