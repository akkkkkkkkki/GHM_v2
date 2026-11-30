#!/usr/bin/env python3
"""Lightweight tail monitor for the mix50 tune1 training logs."""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path


PROGRESS_RE = re.compile(
    r"Epoch\s+(?P<epoch>\d+):.*?\|\s*(?P<step>\d+)/(?P<total>\d+)\s+\["
)
LOSS_RE = re.compile(r"train/loss_step=(?P<value>[^\]\s,]+)")
EPOCH_START_RE = re.compile(r"\[train\]\s+epoch\s+(?P<epoch>\d+)/(?P<total>\d+)\s+start")
ERROR_PATTERNS = {
    "traceback": re.compile(r"Traceback \(most recent call last\)"),
    "oom": re.compile(r"(?:CUDA out of memory|OutOfMemoryError|\bOOM\b)", re.IGNORECASE),
    "nccl": re.compile(r"NCCL[^\n]*(?:error|failed|timeout|abort)", re.IGNORECASE),
    "nonfinite": re.compile(
        r"(?:loss(?:_step|/total)?\s*[=:]\s*)(?:nan|[+-]?inf)\b",
        re.IGNORECASE,
    ),
    "killed": re.compile(
        r"(?:ChildFailedError|SIG(?:TERM|KILL|ABRT)|Segmentation fault|\bKilled\b)",
        re.IGNORECASE,
    ),
}


def read_tail(path: Path, num_bytes: int) -> str:
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        handle.seek(max(0, size - num_bytes))
        return handle.read().decode("utf-8", errors="replace").replace("\r", "\n")


def parse_float(value: str) -> float | None:
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed


def format_float(value: float | None) -> str:
    if value is None:
        return "-"
    if not math.isfinite(value):
        return str(value)
    return f"{value:.6g}"


def summarize(
    path: Path,
    tail_bytes: int,
    recent_losses: int,
    strip_prefix: str,
) -> str:
    text = read_tail(path, tail_bytes)
    progress_matches = list(PROGRESS_RE.finditer(text))
    epoch_matches = list(EPOCH_START_RE.finditer(text))
    loss_values = [
        parsed
        for match in LOSS_RE.finditer(text)
        if (parsed := parse_float(match.group("value"))) is not None
    ][-recent_losses:]

    if progress_matches:
        latest = progress_matches[-1]
        epoch = int(latest.group("epoch")) + 1
        step = int(latest.group("step"))
        total = int(latest.group("total"))
        progress = f"epoch={epoch} batch={step}/{total} ({100.0 * step / total:.2f}%)"
    elif epoch_matches:
        latest = epoch_matches[-1]
        progress = f"epoch={latest.group('epoch')}/{latest.group('total')} batch=?"
    else:
        progress = "epoch=? batch=?"

    finite = [value for value in loss_values if math.isfinite(value)]
    latest_loss = loss_values[-1] if loss_values else None
    median_loss = statistics.median(finite) if finite else None
    max_loss = max(finite) if finite else None
    spike_ratio = (
        max_loss / median_loss
        if max_loss is not None and median_loss is not None and median_loss > 0
        else None
    )
    loss_summary = (
        f"loss_latest={format_float(latest_loss)} "
        f"recent_median={format_float(median_loss)} "
        f"recent_max={format_float(max_loss)} "
        f"max/median={format_float(spike_ratio)} n={len(loss_values)}"
    )

    errors = [name for name, pattern in ERROR_PATTERNS.items() if pattern.search(text)]
    if any(not math.isfinite(value) for value in loss_values):
        errors.append("nonfinite")
    status = "OK" if not errors else "ALERT:" + ",".join(sorted(set(errors)))

    name = path.stem.removeprefix(strip_prefix)
    return f"{name}\t{progress}\t{loss_summary}\t{status}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--tail-bytes", type=int, default=2 * 1024 * 1024)
    parser.add_argument("--recent-losses", type=int, default=256)
    parser.add_argument(
        "--log-glob",
        default="wave1_*.log",
        help="Filename glob under log_dir (default preserves Wave-1 behavior).",
    )
    parser.add_argument(
        "--strip-prefix",
        default="wave1_",
        help="Prefix removed from each log stem in monitor output.",
    )
    parser.add_argument(
        "--watch-seconds",
        type=float,
        default=0,
        help="Repeat at this interval; zero prints one snapshot.",
    )
    parser.add_argument(
        "--pids",
        type=int,
        nargs="*",
        default=[],
        help="In watch mode, exit after all listed launcher PIDs have stopped.",
    )
    args = parser.parse_args()

    while True:
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        print(f"snapshot_utc={now}", flush=True)
        logs = sorted(args.log_dir.glob(args.log_glob))
        if not logs:
            raise SystemExit(
                f"No logs matching {args.log_glob!r} found under {args.log_dir}"
            )
        for log in logs:
            try:
                line = summarize(
                    log,
                    args.tail_bytes,
                    args.recent_losses,
                    args.strip_prefix,
                )
            except OSError as exc:
                line = f"{log.stem}\tMONITOR_IO_ERROR:{exc}"
            print(line, flush=True)

        try:
            gpu = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=20,
            )
            if gpu.returncode == 0:
                for line in gpu.stdout.splitlines():
                    print(f"gpu={line}", flush=True)
            else:
                print(f"gpu_monitor_error={gpu.stderr.strip()}", flush=True)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"gpu_monitor_error={exc}", flush=True)

        load1, load5, load15 = os.getloadavg()
        print(f"loadavg={load1:.2f},{load5:.2f},{load15:.2f}", flush=True)

        if args.watch_seconds <= 0:
            return
        if args.pids and not any(Path(f"/proc/{pid}").exists() for pid in args.pids):
            print("all_launcher_pids_stopped", flush=True)
            return
        time.sleep(args.watch_seconds)


if __name__ == "__main__":
    main()
