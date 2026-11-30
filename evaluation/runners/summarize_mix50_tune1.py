#!/usr/bin/env python3
"""Summarize the comparable stage-1 mix50 tuning runs from TensorBoard."""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


DEFAULT_RUNS_ROOT = Path("/inspire/hdd/global_user/ky26130/outputs/runs")
RUN_PREFIX = "mix50_direct_mano0_show3d_hot3d_left_refit_tune1_"
DEFAULT_PATTERN = f"{RUN_PREFIX}*"

VAL_TOTAL = "val_loss/total"
VAL_REGRESSION = "val_loss/reconstruction/regression/loss"
VAL_DIFFUSION = "val_loss/generation/diffusion/loss"
TRAIN_TOTAL = "train/loss_epoch"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rank tune1 runs by the mean of their last comparable validation "
            "points and report useful diagnostics."
        )
    )
    parser.add_argument(
        "runs",
        nargs="*",
        type=Path,
        help="Optional explicit run directories. By default, discover tune1 runs.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=DEFAULT_RUNS_ROOT,
        help=f"Run directory root (default: {DEFAULT_RUNS_ROOT}).",
    )
    parser.add_argument(
        "--pattern",
        default=DEFAULT_PATTERN,
        help=f"Discovery glob below --runs-root (default: {DEFAULT_PATTERN}).",
    )
    parser.add_argument(
        "--last-k",
        type=int,
        default=3,
        help="Number of final validation points averaged for ranking (default: 3).",
    )
    parser.add_argument(
        "--min-val-points",
        type=int,
        default=1,
        help="Exclude incomplete runs with fewer validation points (default: 1).",
    )
    return parser.parse_args()


def nested(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def event_directories(run_dir: Path) -> list[Path]:
    candidates = [
        path
        for path in run_dir.glob("tb_logs/version_*")
        if any(path.glob("events.out.tfevents.*"))
    ]
    if not candidates:
        raise FileNotFoundError("no TensorBoard event directory")

    def newest_event_mtime(path: Path) -> float:
        return max(event.stat().st_mtime for event in path.glob("events.out.tfevents.*"))

    return sorted(candidates, key=newest_event_mtime)


def merged_scalar_values(
    run_dir: Path,
    tags: tuple[str, ...],
) -> dict[str, list[Any]]:
    by_tag: dict[str, dict[int, Any]] = {tag: {} for tag in tags}
    for event_dir in event_directories(run_dir):
        accumulator = EventAccumulator(
            str(event_dir), size_guidance={"scalars": 0}
        )
        accumulator.Reload()
        available = set(accumulator.Tags().get("scalars", []))
        for tag in tags:
            if tag not in available:
                continue
            for event in accumulator.Scalars(tag):
                by_tag[tag][int(event.step)] = event
    return {
        tag: [events[step] for step in sorted(events)]
        for tag, events in by_tag.items()
    }


def short_run_name(run_dir: Path) -> str:
    name = re.sub(r"_\d{8}_\d{6}$", "", run_dir.name)
    if name.startswith(RUN_PREFIX):
        return name[len(RUN_PREFIX) :]
    return name


def value_at(events: list[Any], index: int) -> float:
    if 0 <= index < len(events):
        return float(events[index].value)
    return math.nan


def summarize_run(run_dir: Path, last_k: int) -> dict[str, Any]:
    config_path = run_dir / "resolved_config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError("missing resolved_config.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    series = merged_scalar_values(
        run_dir,
        (VAL_TOTAL, VAL_REGRESSION, VAL_DIFFUSION, TRAIN_TOTAL),
    )
    totals = series[VAL_TOTAL]
    if not totals:
        raise ValueError(f"missing {VAL_TOTAL!r} scalar")

    regression = series[VAL_REGRESSION]
    diffusion = series[VAL_DIFFUSION]
    train_total = series[TRAIN_TOTAL]
    train_by_step = {int(event.step): float(event.value) for event in train_total}

    best_index = min(range(len(totals)), key=lambda index: totals[index].value)
    check_every = int(nested(config, "val", "check_val_every_n_epoch", default=1))
    best_epoch = (best_index + 1) * check_every - 1
    last_epoch = len(totals) * check_every - 1
    tail_count = min(last_k, len(totals))
    tail_mean = statistics.fmean(
        float(event.value) for event in totals[-tail_count:]
    )
    best_total = float(totals[best_index].value)
    best_train = train_by_step.get(int(totals[best_index].step), math.nan)

    pipeline_dropout = float(
        nested(config, "model", "pipeline", "dropout", default=math.nan)
    )
    denoiser_dropout = float(
        nested(
            config,
            "model",
            "pipeline",
            "model_cfg",
            "denoiser",
            "dropout",
            default=math.nan,
        )
    )
    args_dropout = float(
        nested(
            config,
            "model",
            "pipeline",
            "args_denoiser",
            "dropout",
            default=math.nan,
        )
    )
    if not (
        math.isclose(pipeline_dropout, denoiser_dropout)
        and math.isclose(pipeline_dropout, args_dropout)
    ):
        raise ValueError(
            "dropout entries disagree: "
            f"pipeline={pipeline_dropout}, denoiser={denoiser_dropout}, "
            f"args_denoiser={args_dropout}"
        )

    devices = int(nested(config, "runtime", "devices", default=0))
    batch_size = int(nested(config, "train", "batch_size", default=0))
    accumulation = int(
        nested(config, "train", "accumulate_grad_batches", default=1)
    )
    effective_batch = devices * batch_size * accumulation

    return {
        "name": short_run_name(run_dir),
        "path": run_dir,
        "lr": float(nested(config, "optimizer", "lr", default=math.nan)),
        "weight_decay": float(
            nested(config, "optimizer", "weight_decay", default=math.nan)
        ),
        "dropout": pipeline_dropout,
        "effective_batch": effective_batch,
        "val_points": len(totals),
        "best_epoch": best_epoch,
        "last_epoch": last_epoch,
        "best": best_total,
        "tail_mean": tail_mean,
        "final": float(totals[-1].value),
        "regression_at_best": value_at(regression, best_index),
        "diffusion_at_best": value_at(diffusion, best_index),
        "train_at_best": best_train,
        "gap_at_best": best_total - best_train,
    }


def fmt(value: float, spec: str = ".2f") -> str:
    if not math.isfinite(value):
        return "n/a"
    return format(value, spec)


def print_markdown(rows: list[dict[str, Any]], last_k: int) -> None:
    headers = [
        "Rank",
        "Trial",
        "LR",
        "WD",
        "Drop",
        "Eff. batch",
        "Val pts",
        f"Last-{last_k} mean ↓",
        "Best ↓",
        "Best epoch",
        "Final ↓",
        "Reg@best",
        "Diff@best",
        "Train@best",
        "Gap",
    ]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for rank, row in enumerate(rows, start=1):
        values = [
            str(rank),
            str(row["name"]),
            fmt(row["lr"], ".2e"),
            fmt(row["weight_decay"], ".3g"),
            fmt(row["dropout"], ".2f"),
            str(row["effective_batch"]),
            str(row["val_points"]),
            fmt(row["tail_mean"]),
            fmt(row["best"]),
            str(row["best_epoch"]),
            fmt(row["final"]),
            fmt(row["regression_at_best"]),
            fmt(row["diffusion_at_best"]),
            fmt(row["train_at_best"]),
            fmt(row["gap_at_best"]),
        ]
        print("| " + " | ".join(values) + " |")


def main() -> int:
    args = parse_args()
    if args.last_k < 1:
        raise SystemExit("--last-k must be at least 1")
    if args.min_val_points < 1:
        raise SystemExit("--min-val-points must be at least 1")

    run_dirs = args.runs or sorted(args.runs_root.glob(args.pattern))
    run_dirs = [path.resolve() for path in run_dirs if path.is_dir()]
    if not run_dirs:
        print("No matching run directories found.", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        try:
            row = summarize_run(run_dir, args.last_k)
        except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
            print(f"[skip] {run_dir}: {error}", file=sys.stderr)
            continue
        if row["val_points"] < args.min_val_points:
            print(
                f"[skip] {run_dir}: only {row['val_points']} validation points",
                file=sys.stderr,
            )
            continue
        if row["effective_batch"] != 64:
            print(
                f"[warning] {run_dir}: effective batch is "
                f"{row['effective_batch']}, expected 64",
                file=sys.stderr,
            )
        rows.append(row)

    if not rows:
        print("No usable runs found.", file=sys.stderr)
        return 1

    rows.sort(key=lambda row: (row["tail_mean"], row["best"]))
    print_markdown(rows, args.last_k)
    print()
    print(
        "Ranking uses the final validation-window mean, not a single lucky "
        "minimum. Loss weights must remain identical across these runs."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
