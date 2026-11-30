#!/usr/bin/env python3
"""Summarize a paired HOT3D all-hands CFG x DDIM-step infill sweep."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from script.eval_metrics.filter_allhands_seq306_gap import filter_ours


DEFAULT_BASELINE = Path(
    "/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill/comparisons/"
    "dynhamr_ours_hawor_allhands_excluding_seq306_right_126_133/"
    "filtered_metrics/ours/metrics.json"
)
DEFAULT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill_cfg_ddim_v1"
)
METRICS = (
    "mpjpe_abs_mm",
    "wrist_l2_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "gap_w_mpjpe_mm",
    "gap_wa_mpjpe_mm",
    "boundary_velocity_error_mm",
    "gap_macro_mpjpe_abs_mm",
    "gap_macro_wrist_l2_mm",
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--baseline",
        type=Path,
        help=(
            "Optional prior filtered report from the same checkpoint. When "
            "omitted, regression is taken from the current sweep."
        ),
    )
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0])
    parser.add_argument("--steps", type=int, nargs="+", default=[2, 5, 10, 20])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234])
    parser.add_argument("--summary-dir", type=Path)
    args = parser.parse_args()
    args.output_root = args.output_root.expanduser().resolve()
    if args.baseline is not None:
        args.baseline = args.baseline.expanduser().resolve()
    args.summary_dir = (
        args.summary_dir.expanduser().resolve()
        if args.summary_dir
        else args.output_root / "summary"
    )
    args.scales = list(dict.fromkeys(float(value) for value in args.scales))
    args.steps = list(dict.fromkeys(int(value) for value in args.steps))
    args.seeds = list(dict.fromkeys(int(value) for value in args.seeds))
    if any(not math.isfinite(value) or value < 0 for value in args.scales):
        parser.error("--scales must be finite and nonnegative")
    if any(value < 2 for value in args.steps):
        parser.error("--steps must be >=2; the ordinary one-step grid starts at t=0")
    if not args.seeds:
        parser.error("--seeds must not be empty")
    return args


def same_protocol(
    baseline: dict[str, Any],
    report: dict[str, Any],
    path: Path,
    *,
    expected_ddim_init: str = "noise",
) -> None:
    checks = (
        ("checkpoint", baseline.get("checkpoint"), report.get("checkpoint")),
        ("manifest_sha256", baseline.get("manifest_sha256"), report.get("manifest_sha256")),
        (
            "selection_sha256",
            baseline.get("selection", {}).get("selection_sha256"),
            report.get("selection", {}).get("selection_sha256"),
        ),
        (
            "subset_sha256",
            baseline.get("selection", {}).get("subset_sha256"),
            report.get("selection", {}).get("subset_sha256"),
        ),
        (
            "observation_source",
            baseline.get("observation_source"),
            report.get("observation_source"),
        ),
    )
    mismatches = [name for name, expected, actual in checks if expected != actual]
    if mismatches:
        raise ValueError(f"Protocol mismatch ({', '.join(mismatches)}): {path}")
    if report.get("ddim_init") != expected_ddim_init:
        raise ValueError(
            f"Expected ddim_init={expected_ddim_init!r}, got "
            f"{report.get('ddim_init')!r}: {path}"
        )


def metric_row(
    name: str,
    method: dict[str, Any],
    *,
    scale: float | None,
    steps: int | None,
    seeds: list[int] | None,
    source: str,
    timesteps: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "guidance_scale": scale,
        "steps": steps,
        "seeds": seeds,
        "source": source,
        "original_timesteps": timesteps,
        **{key: method.get(key) for key in METRICS},
    }


def close(left: Any, right: Any, tolerance: float = 1e-3) -> bool:
    if left is None or right is None:
        return left is right
    return abs(float(left) - float(right)) <= tolerance


def trend(values: list[float]) -> str:
    differences = [right - left for left, right in zip(values, values[1:])]
    if differences and all(value > 0 for value in differences):
        return "strictly_worse_with_more_steps"
    if differences and all(value >= 0 for value in differences):
        return "nondecreasing_error_with_more_steps"
    if differences and all(value < 0 for value in differences):
        return "strictly_better_with_more_steps"
    return "non_monotonic"


def render_markdown(summary: dict[str, Any]) -> str:
    def show(value: Any) -> str:
        return "—" if value is None else f"{float(value):.3f}"

    lines = [
        "# HOT3D all-hands CFG × DDIM infill ablation",
        "",
        "Frozen manifest/checkpoint/scorer; full-noise DDIM, eta=0. "
        "All rows exclude seq_306 right [126,133), exactly as the prior comparison. "
        "Lower is better; deltas are relative to direct regression.",
        "",
        "| Variant | Seeds | C0 MPJPE | ΔC0 | Wrist | ΔWrist | Root-rel | PA | Gap-W | Gap-WA | Boundary | Gap-macro C0 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        seed_count = "—" if row["seeds"] is None else str(len(row["seeds"]))
        lines.append(
            f"| {row['name']} | {seed_count} | {show(row['mpjpe_abs_mm'])} | "
            f"{show(row.get('delta_mpjpe_abs_mm'))} | {show(row['wrist_l2_mm'])} | "
            f"{show(row.get('delta_wrist_l2_mm'))} | "
            f"{show(row['mpjpe_root_relative_mm'])} | {show(row['pa_mpjpe_mm'])} | "
            f"{show(row['gap_w_mpjpe_mm'])} | {show(row['gap_wa_mpjpe_mm'])} | "
            f"{show(row['boundary_velocity_error_mm'])} | "
            f"{show(row['gap_macro_mpjpe_abs_mm'])} |"
        )
    lines.extend(["", "## Step trend", ""])
    for scale, diagnosis in summary["diagnosis"]["by_guidance"].items():
        lines.append(
            f"- CFG={scale}: C0 `{diagnosis['c0_trend']}`; wrist "
            f"`{diagnosis['wrist_trend']}`."
        )
    lines.extend(
        [
            "",
            f"Regression comparison: `{summary['diagnosis']['regression_comparison']}`.",
            "",
            f"CFG/step interaction: `{summary['diagnosis']['cfg_step_interaction']}`.",
            "",
            "Interpretation rule: if CFG=1 removes the worsening trend while CFG=2 retains it, "
            "the evidence supports repeated CFG extrapolation as the cause. If both worsen, "
            "the evidence instead points to iterative DDIM/model calibration rather than CFG alone.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    baseline = None
    if args.baseline is not None:
        if not args.baseline.is_file():
            raise FileNotFoundError(args.baseline)
        baseline = read_json(args.baseline)

    raw_found: dict[tuple[float, int], tuple[Path, dict[str, Any]]] = {}
    for path in sorted((args.output_root / "runs").glob("*/metrics.json")):
        raw = read_json(path)
        if not raw.get("guidance_scale_overridden"):
            continue
        if list(raw.get("seeds", [])) != args.seeds:
            continue
        key = (float(raw["guidance_scale"]), int(raw["diffusion_steps"]))
        if key not in {(scale, step) for scale in args.scales for step in args.steps}:
            continue
        if key in raw_found:
            raise ValueError(
                f"Duplicate completed variant {key}: {raw_found[key][0]} and {path}"
            )
        raw_found[key] = (path, raw)

    expected = {(scale, step) for scale in args.scales for step in args.steps}
    if set(raw_found) != expected:
        missing = sorted(expected - set(raw_found))
        raise FileNotFoundError(f"Incomplete CFG x step sweep; missing {missing}")

    first_key = sorted(raw_found)[0]
    reference_path, reference_raw = raw_found[first_key]
    reference = filter_ours(reference_raw)
    primary_scope = reference["primary_scope"]
    regression = reference["methods"]["regression"][primary_scope]
    rows = [
        metric_row(
            "Regression",
            regression,
            scale=None,
            steps=None,
            seeds=None,
            source=str(reference_path),
        )
    ]
    if baseline is not None:
        same_protocol(reference_raw, baseline, args.baseline)
        if baseline["primary_scope"] != primary_scope:
            raise ValueError("Prior baseline primary scope differs from current sweep")
        rows.append(
            metric_row(
                "Prior CFG=2, DDIM-2",
                baseline["methods"]["ddim"][primary_scope],
                scale=None,
                steps=2,
                seeds=list(baseline["seeds"]),
                source=str(args.baseline),
                timesteps=baseline.get("ddim_sampling", {}).get(
                    "original_timesteps"
                ),
            )
        )

    found: dict[tuple[float, int], tuple[Path, dict[str, Any]]] = {}
    for key in sorted(raw_found):
        path, raw = raw_found[key]
        same_protocol(reference_raw, raw, path)
        filtered = filter_ours(raw)
        for metric in METRICS:
            if not close(
                regression.get(metric),
                filtered["methods"]["regression"][primary_scope].get(metric),
            ):
                raise ValueError(f"Regression drift for {metric}: {path}")
        if baseline is not None and key == (2.0, 2):
            for seed in filtered["seeds"]:
                baseline_seed = baseline.get("ddim_seeds", {}).get(str(seed))
                if baseline_seed is None:
                    continue
                new_seed = filtered["ddim_seeds"][str(seed)]
                for metric in METRICS:
                    if not close(
                        baseline_seed["scopes"][primary_scope].get(metric),
                        new_seed["scopes"][primary_scope].get(metric),
                    ):
                        raise ValueError(
                            f"CFG=2/DDIM-2 no longer reproduces prior seed "
                            f"{seed} for {metric}: {path}"
                        )
        found[key] = (path, filtered)

    filtered_dir = args.summary_dir / "filtered_metrics"
    for scale, step in sorted(found):
        path, report = found[(scale, step)]
        destination = filtered_dir / f"cfg{scale:g}_ddim{step}" / "metrics.json"
        write_json(destination, report)
        method = report["methods"]["ddim"][primary_scope]
        rows.append(
            metric_row(
                f"CFG={scale:g}, DDIM-{step}",
                method,
                scale=scale,
                steps=step,
                seeds=list(report["seeds"]),
                source=str(path),
                timesteps=report.get("ddim_sampling", {}).get("original_timesteps"),
            )
        )

    for row in rows:
        row["delta_mpjpe_abs_mm"] = (
            None
            if row["mpjpe_abs_mm"] is None
            else float(row["mpjpe_abs_mm"]) - float(regression["mpjpe_abs_mm"])
        )
        row["delta_wrist_l2_mm"] = (
            None
            if row["wrist_l2_mm"] is None
            else float(row["wrist_l2_mm"]) - float(regression["wrist_l2_mm"])
        )

    by_guidance: dict[str, Any] = {}
    for scale in args.scales:
        scale_rows = sorted(
            (row for row in rows if row["guidance_scale"] == scale),
            key=lambda row: row["steps"],
        )
        by_guidance[f"{scale:g}"] = {
            "steps": [row["steps"] for row in scale_rows],
            "c0_values": [row["mpjpe_abs_mm"] for row in scale_rows],
            "wrist_values": [row["wrist_l2_mm"] for row in scale_rows],
            "c0_trend": trend([float(row["mpjpe_abs_mm"]) for row in scale_rows]),
            "wrist_trend": trend([float(row["wrist_l2_mm"]) for row in scale_rows]),
        }
    diffusion_rows = [row for row in rows if row["guidance_scale"] is not None]
    wins = [
        row["name"]
        for row in diffusion_rows
        if row["delta_mpjpe_abs_mm"] < 0 and row["delta_wrist_l2_mm"] < 0
    ]
    regression_comparison = (
        "beats_regression_on_both_primary_metrics: " + ", ".join(wins)
        if wins
        else "no_variant_beats_regression_on_both_primary_metrics"
    )
    cfg_step_interaction = "not_testable_without_cfg1_and_cfg2"
    if {1.0, 2.0}.issubset(set(args.scales)):
        cfg1 = by_guidance["1"]
        cfg2 = by_guidance["2"]
        cfg1_worse = cfg1["c0_trend"] in {
            "strictly_worse_with_more_steps",
            "nondecreasing_error_with_more_steps",
        }
        cfg2_worse = cfg2["c0_trend"] in {
            "strictly_worse_with_more_steps",
            "nondecreasing_error_with_more_steps",
        }
        if cfg2_worse and not cfg1_worse:
            cfg_step_interaction = "supports_repeated_cfg_extrapolation"
        elif cfg2_worse and cfg1_worse:
            cfg_step_interaction = "worsening_not_explained_by_cfg_alone"
        else:
            cfg_step_interaction = "no_cfg2_monotonic_worsening_in_this_paired_sweep"

    summary = {
        "schema": "hot3d_allhands_cfg_ddim_infill_ablation_v1",
        "baseline": str(args.baseline) if args.baseline is not None else None,
        "output_root": str(args.output_root),
        "primary_scope": primary_scope,
        "lower_is_better": True,
        "rows": rows,
        "diagnosis": {
            "by_guidance": by_guidance,
            "regression_comparison": regression_comparison,
            "cfg_step_interaction": cfg_step_interaction,
        },
    }
    write_json(args.summary_dir / "summary.json", summary)
    (args.summary_dir / "summary.md").write_text(
        render_markdown(summary), encoding="utf-8"
    )
    print(args.summary_dir / "summary.md")


if __name__ == "__main__":
    main()
