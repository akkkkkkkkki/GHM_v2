#!/usr/bin/env python3
"""Summarize regression-initialized DDIM refinement on HOT3D all-hands gaps."""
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
from script.eval_metrics.summarize_hot3d_cfg_ddim_infill import (
    METRICS,
    close,
    metric_row,
    read_json,
    same_protocol,
    write_json,
)


DEFAULT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/"
    "hot3d_fair_infill_reginit_lowt_transl_step26000"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warm-start-timesteps", type=int, nargs="+", default=[0, 50, 100])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234])
    parser.add_argument("--summary-dir", type=Path)
    args = parser.parse_args()
    args.output_root = args.output_root.expanduser().resolve()
    args.summary_dir = (
        args.summary_dir.expanduser().resolve()
        if args.summary_dir
        else args.output_root / "summary"
    )
    args.warm_start_timesteps = list(
        dict.fromkeys(int(value) for value in args.warm_start_timesteps)
    )
    args.seeds = list(dict.fromkeys(int(value) for value in args.seeds))
    if not math.isfinite(args.guidance_scale) or args.guidance_scale < 0:
        parser.error("--guidance-scale must be finite and nonnegative")
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if any(value < 0 or value > 999 for value in args.warm_start_timesteps):
        parser.error("--warm-start-timesteps must lie in [0,999]")
    if not args.seeds:
        parser.error("--seeds must not be empty")
    return args


def show(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3f}"


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# HOT3D regression-initialized DDIM refinement",
        "",
        "Frozen manifest/checkpoint/scorer; CFG=1 and a fixed DDIM-20 grid. "
        "The full regression prediction is treated as x0, noised at the requested "
        "warm timestep, then refined to t=0. All rows exclude seq_306 right "
        "[126,133). Lower is better.",
        "",
        "| Variant | Actual t | Effective refine steps | Abs MPJPE (C0) mm | ΔMPJPE | Wrist mm | ΔWrist | Root-rel mm | PA mm | Gap-W mm | Gap-WA mm | Boundary mm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        lines.append(
            f"| {row['name']} | {show(row.get('actual_timestep'))} | "
            f"{row.get('effective_refine_steps', '—')} | "
            f"{show(row['mpjpe_abs_mm'])} | {show(row['delta_mpjpe_abs_mm'])} | "
            f"{show(row['wrist_l2_mm'])} | {show(row['delta_wrist_l2_mm'])} | "
            f"{show(row['mpjpe_root_relative_mm'])} | {show(row['pa_mpjpe_mm'])} | "
            f"{show(row['gap_w_mpjpe_mm'])} | {show(row['gap_wa_mpjpe_mm'])} | "
            f"{show(row['boundary_velocity_error_mm'])} |"
        )
    lines.extend(
        [
            "",
            f"Primary verdict: `{summary['diagnosis']['regression_comparison']}`.",
            "",
            f"Best requested warm timestep by absolute MPJPE: "
            f"`{summary['diagnosis']['best_warm_start_timestep']}`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    expected = set(args.warm_start_timesteps)
    raw_found: dict[int, tuple[Path, dict[str, Any]]] = {}
    for path in sorted((args.output_root / "runs").glob("*/metrics.json")):
        raw = read_json(path)
        if raw.get("ddim_init") != "regression":
            continue
        if not raw.get("guidance_scale_overridden"):
            continue
        if float(raw.get("guidance_scale")) != args.guidance_scale:
            continue
        if int(raw.get("diffusion_steps")) != args.steps:
            continue
        if list(raw.get("seeds", [])) != args.seeds:
            continue
        requested = int(raw.get("warm_start_timestep"))
        if requested not in expected:
            continue
        if requested in raw_found:
            raise ValueError(
                f"Duplicate warm-start result t={requested}: "
                f"{raw_found[requested][0]} and {path}"
            )
        raw_found[requested] = (path, raw)
    if set(raw_found) != expected:
        raise FileNotFoundError(
            f"Incomplete regression-init sweep; missing {sorted(expected-set(raw_found))}"
        )

    first_requested = sorted(raw_found)[0]
    reference_path, reference_raw = raw_found[first_requested]
    reference = filter_ours(reference_raw)
    primary_scope = reference["primary_scope"]
    regression = reference["methods"]["regression"][primary_scope]
    rows = [
        {
            **metric_row(
                "Regression",
                regression,
                scale=None,
                steps=None,
                seeds=None,
                source=str(reference_path),
            ),
            "requested_warm_start_timestep": None,
            "actual_timestep": None,
            "effective_refine_steps": 0,
        }
    ]
    filtered_dir = args.summary_dir / "filtered_metrics"
    for requested in sorted(raw_found):
        path, raw = raw_found[requested]
        same_protocol(
            reference_raw, raw, path, expected_ddim_init="regression"
        )
        filtered = filter_ours(raw)
        for metric in METRICS:
            if not close(
                regression.get(metric),
                filtered["methods"]["regression"][primary_scope].get(metric),
            ):
                raise ValueError(f"Regression drift for {metric}: {path}")
        sampling = filtered["ddim_sampling"]
        actual = int(sampling["warm_start_actual_original_timestep"])
        effective = int(sampling["effective_denoise_steps"])
        method = filtered["methods"]["ddim"][primary_scope]
        rows.append(
            {
                **metric_row(
                    f"Regression → DDIM (requested t={requested})",
                    method,
                    scale=args.guidance_scale,
                    steps=args.steps,
                    seeds=list(filtered["seeds"]),
                    source=str(path),
                    timesteps=filtered.get("ddim_sampling", {}).get(
                        "original_timesteps"
                    ),
                ),
                "requested_warm_start_timestep": requested,
                "actual_timestep": actual,
                "effective_refine_steps": effective,
            }
        )
        write_json(
            filtered_dir / f"reginit_t{requested}" / "metrics.json", filtered
        )

    for row in rows:
        row["delta_mpjpe_abs_mm"] = float(row["mpjpe_abs_mm"]) - float(
            regression["mpjpe_abs_mm"]
        )
        row["delta_wrist_l2_mm"] = float(row["wrist_l2_mm"]) - float(
            regression["wrist_l2_mm"]
        )
    refine_rows = rows[1:]
    wins = [
        row["requested_warm_start_timestep"]
        for row in refine_rows
        if row["delta_mpjpe_abs_mm"] < 0 and row["delta_wrist_l2_mm"] < 0
    ]
    diagnosis = {
        "regression_comparison": (
            f"beats_regression_on_both_primary_metrics_at_t={wins}"
            if wins
            else "no_regression_initialized_variant_beats_regression_on_both_primary_metrics"
        ),
        "best_warm_start_timestep": min(
            refine_rows, key=lambda row: float(row["mpjpe_abs_mm"])
        )["requested_warm_start_timestep"],
    }
    summary = {
        "schema": "hot3d_allhands_regression_initialized_ddim_v1",
        "output_root": str(args.output_root),
        "checkpoint": reference["checkpoint"],
        "primary_scope": primary_scope,
        "guidance_scale": args.guidance_scale,
        "ddim_grid_steps": args.steps,
        "seeds": args.seeds,
        "rows": rows,
        "diagnosis": diagnosis,
    }
    write_json(args.summary_dir / "summary.json", summary)
    (args.summary_dir / "summary.md").write_text(
        render_markdown(summary), encoding="utf-8"
    )
    print(args.summary_dir / "summary.md")


if __name__ == "__main__":
    main()
