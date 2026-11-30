#!/usr/bin/env python3
"""Paired sequence analysis for reconstruction-assisted generation experiments."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean, median
from typing import Any


METRICS = (
    "mpjpe_mm",
    "mpjpe_ra_mm",
    "trajectory_dtw_mm",
    "trajectory_relative_dtw_mm",
    "acceleration_error_mps2",
)
METRIC_LABELS = {
    "mpjpe_mm": "MPJPE (mm)",
    "mpjpe_ra_mm": "root-aligned MPJPE (mm)",
    "trajectory_dtw_mm": "trajectory DTW (mm)",
    "trajectory_relative_dtw_mm": "relative trajectory DTW (mm)",
    "acceleration_error_mps2": "acceleration error (m/s^2)",
}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def paired_comparison(
    reference_rows: dict[str, dict[str, str]],
    candidate_rows: dict[str, dict[str, str]],
    metric: str,
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    if set(reference_rows) != set(candidate_rows):
        raise ValueError(
            f"Condition mismatch for {metric}: reference={len(reference_rows)}, "
            f"candidate={len(candidate_rows)}"
        )
    conditions = sorted(reference_rows)
    pairs = []
    for condition in conditions:
        reference_value = reference_rows[condition].get(metric, "")
        candidate_value = candidate_rows[condition].get(metric, "")
        if reference_value == "" or candidate_value == "":
            continue
        pairs.append((float(reference_value), float(candidate_value)))
    if not pairs:
        raise ValueError(f"No valid paired values for {metric}")

    reference_values = [pair[0] for pair in pairs]
    candidate_values = [pair[1] for pair in pairs]
    gains = [reference - candidate for reference, candidate in pairs]
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(samples):
        draw = [rng.randrange(len(gains)) for _ in gains]
        bootstrap.append(mean(gains[index] for index in draw))
    reference_mean = mean(reference_values)
    candidate_mean = mean(candidate_values)
    gain = reference_mean - candidate_mean
    return {
        "metric": metric,
        "n_paired_sequences": len(pairs),
        "reference_mean": reference_mean,
        "candidate_mean": candidate_mean,
        "gain_candidate_over_diffusion_only": gain,
        "relative_gain_percent": (
            100.0 * gain / abs(reference_mean) if reference_mean != 0.0 else None
        ),
        "median_paired_gain": median(gains),
        "candidate_win_rate": sum(value > 0.0 for value in gains) / len(gains),
        "bootstrap_95_ci": [
            percentile(bootstrap, 0.025),
            percentile(bootstrap, 0.975),
        ],
        "bootstrap_probability_candidate_better": (
            sum(value > 0.0 for value in bootstrap) / samples
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Does reconstruction training improve generation?",
        "",
        (
            "Positive gain means lower error than the diffusion-only reference. All "
            "methods use generation_wrist, seed 0, K=1, and the same DDIM step count."
        ),
        "",
        "| candidate | metric | diffusion-only | candidate | gain | relative | 95% CI | win rate | P(gain>0) | n |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for comparison in payload["comparisons"]:
        low, high = comparison["bootstrap_95_ci"]
        lines.append(
            f"| {comparison['candidate']} | {METRIC_LABELS[comparison['metric']]} | "
            f"{comparison['reference_mean']:.4f} | "
            f"{comparison['candidate_mean']:.4f} | "
            f"{comparison['gain_candidate_over_diffusion_only']:.4f} | "
            f"{comparison['relative_gain_percent']:.2f}% | "
            f"[{low:.4f}, {high:.4f}] | "
            f"{comparison['candidate_win_rate']:.3f} | "
            f"{comparison['bootstrap_probability_candidate_better']:.3f} | "
            f"{comparison['n_paired_sequences']} |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            (
                "The 0910 joint versus 0913 diffusion-only comparison is the closest "
                "existing train-mode ablation, but their recorded training-code "
                "fingerprints differ. The 0913 joint-infill comparison shares the code "
                "fingerprint and optimizer step with diffusion-only, but also changes "
                "masking, GO rollout supervision, and timestep weighting. The 0917 full "
                "model additionally changes architecture, data split, schedule, and "
                "checkpoint step. Therefore these existing runs can support a directional "
                "or triangulated result, not a clean causal claim that reconstruction alone "
                "caused the gain. A paper-level causal claim requires a newly trained "
                "one-field matched ablation and multiple training seeds."
            ),
            "",
            (
                "Sequence bootstrapping measures evaluation-set uncertainty only; it does "
                "not measure variability across training seeds. Motion-amplitude statistics "
                "must be reported alongside geometric errors to rule out static-collapse "
                "improvements."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-condition", type=Path, required=True)
    parser.add_argument("--reference-method", required=True)
    parser.add_argument("--candidate-method", action="append", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260920)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError("--bootstrap-samples must be positive")
    rows = load_rows(args.per_condition)
    by_method: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], {})[row["condition_id"]] = row
    requested = [args.reference_method, *args.candidate_method]
    missing = [method for method in requested if method not in by_method]
    if missing:
        raise ValueError(f"Methods missing from per-condition metrics: {missing}")

    comparisons = []
    for candidate_index, candidate in enumerate(args.candidate_method):
        for metric_index, metric in enumerate(METRICS):
            comparison = paired_comparison(
                by_method[args.reference_method],
                by_method[candidate],
                metric,
                samples=args.bootstrap_samples,
                seed=args.bootstrap_seed + 100 * candidate_index + metric_index,
            )
            comparison["candidate"] = candidate
            comparisons.append(comparison)
    payload = {
        "reference_method": args.reference_method,
        "candidate_methods": args.candidate_method,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "comparisons": comparisons,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(f"Claim analysis: {args.out_md.resolve()}")


if __name__ == "__main__":
    main()
