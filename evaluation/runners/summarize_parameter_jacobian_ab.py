#!/usr/bin/env python3
"""Summarize matched TensorBoard parameter-gradient probe runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


PREFIX = "train/loss_parameter_jacobian/"


def _read_scalars(run_dir: Path) -> tuple[Path, dict[str, float]]:
    event_paths = sorted(run_dir.glob("tb_logs/version_*/events.out.tfevents.*"))
    if len(event_paths) != 1:
        raise ValueError(
            f"Expected exactly one TensorBoard event under {run_dir}, "
            f"found {len(event_paths)}"
        )
    event_path = event_paths[0]
    accumulator = EventAccumulator(str(event_path))
    accumulator.Reload()
    scalars = {}
    for tag in accumulator.Tags().get("scalars", []):
        events = accumulator.Scalars(tag)
        if events:
            scalars[tag] = float(events[-1].value)
    return event_path, scalars


def _norms(scalars: dict[str, float]) -> dict[str, float]:
    return {
        tag.removeprefix(PREFIX): value
        for tag, value in scalars.items()
        if tag.startswith(PREFIX) and "/norm/" in tag
    }


def _selected_summary(
    old_scalars: dict[str, float], new_scalars: dict[str, float]
) -> dict:
    groups = ("last_block", "xstart_head", "camera_embedder")
    summary = {}
    for mode in ("regression", "diffusion"):
        old_translation = "transl_c0"
        new_translation = (
            "transl_c0"
            if mode == "regression"
            else "transl_c0_diffusion_timestep_weighted"
        )
        mode_summary = {}
        for group in groups:
            def value(source, loss):
                return source.get(
                    f"{PREFIX}{mode}/{loss}/norm/{group}"
                )

            old_simple = value(old_scalars, "simple")
            old_transl = value(old_scalars, old_translation)
            new_simple = value(new_scalars, "simple")
            new_transl = value(new_scalars, new_translation)
            mode_summary[group] = {
                "old": {
                    "simple": old_simple,
                    "translation": old_transl,
                    "translation_over_simple": (
                        old_transl / old_simple
                        if old_transl is not None and old_simple
                        else None
                    ),
                },
                "rebalanced": {
                    "simple": new_simple,
                    "translation": new_transl,
                    "translation_over_simple": (
                        new_transl / new_simple
                        if new_transl is not None and new_simple
                        else None
                    ),
                    "adjacent_orientation": value(
                        new_scalars, "delta_global_orient_prev_chordal"
                    ),
                    "rollout_orientation": value(
                        new_scalars, "global_orient_c0_rollout_chordal"
                    ),
                },
            }
        summary[mode] = mode_summary
    summary["diffusion_timestep_weight_mean"] = new_scalars.get(
        "train/diffusion/transl_c0_diffusion_timestep_weight_mean_step"
    )
    summary["total_loss"] = {
        "old": old_scalars.get("train/loss_step"),
        "rebalanced": new_scalars.get("train/loss_step"),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-run", type=Path, required=True)
    parser.add_argument("--rebalanced-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    old_event, old_scalars = _read_scalars(args.old_run)
    new_event, new_scalars = _read_scalars(args.rebalanced_run)
    report = {
        "schema": "loss_parameter_jacobian_matched_ab_v1",
        "old_run": str(args.old_run.resolve()),
        "old_event": str(old_event.resolve()),
        "rebalanced_run": str(args.rebalanced_run.resolve()),
        "rebalanced_event": str(new_event.resolve()),
        "selected_summary": _selected_summary(old_scalars, new_scalars),
        "old_norms": _norms(old_scalars),
        "rebalanced_norms": _norms(new_scalars),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["selected_summary"], indent=2, sort_keys=True))
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
