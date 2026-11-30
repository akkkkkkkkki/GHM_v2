#!/usr/bin/env python3
"""Summarize diffusion gradients across matched one-batch random seeds."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


GROUPS = ("last_block", "xstart_head", "camera_embedder")
BASE = "train/loss_parameter_jacobian/diffusion"


def _parse_entry(value: str) -> tuple[int, Path]:
    seed_text, separator, path_text = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("entry must be SEED=/path/to/event")
    return int(seed_text), Path(path_text)


def _read_event(path: Path) -> dict[str, float]:
    accumulator = EventAccumulator(str(path))
    accumulator.Reload()
    return {
        tag: float(events[-1].value)
        for tag in accumulator.Tags().get("scalars", [])
        if (events := accumulator.Scalars(tag))
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", action="append", type=_parse_entry, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for seed, event_path in sorted(args.entry):
        scalars = _read_event(event_path)
        row = {
            "seed": seed,
            "event": str(event_path.resolve()),
            "diffusion_t": scalars["train/diffusion/t_mean_step"],
            "timestep_weight": scalars[
                "train/diffusion/transl_c0_diffusion_timestep_weight_mean_step"
            ],
            "total_loss": scalars["train/loss_step"],
            "groups": {},
        }
        for group in GROUPS:
            simple = scalars[f"{BASE}/simple/norm/{group}"]
            adjacent = scalars[
                f"{BASE}/delta_global_orient_prev_chordal/norm/{group}"
            ]
            translation = scalars[
                f"{BASE}/transl_c0_diffusion_timestep_weighted/norm/{group}"
            ]
            row["groups"][group] = {
                "simple_norm": simple,
                "adjacent_orientation_norm": adjacent,
                "translation_norm": translation,
                "adjacent_over_simple": adjacent / simple,
                "translation_over_simple": translation / simple,
                "simple_adjacent_cosine": scalars[
                    f"{BASE}/cos/simple__delta_global_orient_prev_chordal/{group}"
                ],
            }
        rows.append(row)

    ranges = {}
    for group in GROUPS:
        ranges[group] = {}
        for metric in (
            "adjacent_over_simple",
            "translation_over_simple",
            "simple_adjacent_cosine",
        ):
            values = [row["groups"][group][metric] for row in rows]
            ranges[group][metric] = {
                "min": min(values),
                "mean": statistics.fmean(values),
                "max": max(values),
            }

    report = {
        "schema": "loss_parameter_jacobian_seed_sweep_v1",
        "rows": rows,
        "ranges": ranges,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(ranges, indent=2, sort_keys=True))
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
