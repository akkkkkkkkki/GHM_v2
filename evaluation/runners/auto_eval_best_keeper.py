#!/usr/bin/env python3
"""Keep the best evaluated rolling checkpoints without touching training.

The training recovery callback keeps only its latest checkpoint.  This daemon
hard-links each stable recovery checkpoint into an owned candidate directory
before Lightning rotates it.  Once auto-eval writes metrics for that step, the
daemon scores the checkpoint and retains only the best K evaluated candidates.

The composite score is a weighted geometric mean of Ours/HandFlow ratios for
detector-mask MPJPE, PA-MPJPE, acceleration, and native-C0 W/WA.  Metric groups
have equal weight; Both receives 50% hand weight and Left/Right receive 25%
each.  Lower is better.  Pending checkpoints are never pruned before metrics
arrive.

Only files below these owned directories may be removed:

* RUN/auto_eval/best_keeper/candidates
* RUN/checkpoints/eval_keep/best3

Recovery, epoch, manual, and RUN/checkpoints/eval_keep/*.ckpt files are never
deleted or modified.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.auto_eval_checkpoints import (  # noqa: E402
    CheckpointStability,
    atomic_write_json,
    checkpoint_step,
    discover_source_checkpoints,
    file_signature,
    snapshot_checkpoint,
)


SCHEMA = "genhand_auto_eval_best_keeper_v1"
HAND_WEIGHTS = {"left": 0.25, "right": 0.25, "both": 0.5}
METRIC_KEYS = ("mpjpe", "pa_mpjpe", "w_mpjpe", "wa_mpjpe", "accel")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def as_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def checkpoint_files(directory: Path) -> dict[int, Path]:
    result: dict[int, Path] = {}
    if not directory.is_dir():
        return result
    for path in directory.iterdir():
        step = checkpoint_step(path)
        if step is None or path.is_symlink() or not path.is_file():
            continue
        result[step] = path
    return result


def metrics_reports(path: Path) -> dict[int, dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}
    reports = payload.get("reports") if isinstance(payload, dict) else None
    if not isinstance(reports, list):
        return {}
    result: dict[int, dict[str, Any]] = {}
    for report in reports:
        if not isinstance(report, dict):
            continue
        step = report.get("step")
        if isinstance(step, int):
            result[step] = report
    return result


def metric_pairs(
    report: dict[str, Any],
    metric_keys: tuple[str, ...] = METRIC_KEYS,
) -> dict[str, dict[str, tuple[float, float]]] | None:
    """Return Ours/HandFlow pairs or None when a report lacks required fields."""

    if (report.get("metric_target") == "hot3d_official_v7_joints"
            and {"w_mpjpe", "wa_mpjpe"}.intersection(metric_keys)
            and report.get("native_world_validated") is not True):
        # Older official-v7 streams mislabeled GT-extrinsic projection scores
        # as native motion. Never use those to rank or prune checkpoints.
        return None
    detected = as_mapping(as_mapping(report.get("metrics")).get("detected_only"))
    scopes = as_mapping(report.get("comparison_scopes"))
    result: dict[str, dict[str, tuple[float, float]]] = {}
    for hand in HAND_WEIGHTS:
        ours = as_mapping(detected.get(hand))
        scope = as_mapping(scopes.get(hand))
        handflow = as_mapping(scope.get("handflow_shared_yolo"))
        world = as_mapping(scope.get("world_grounded_shared_yolo"))
        ours_native = as_mapping(world.get("ours_native_c0"))
        handflow_native = as_mapping(world.get("handflow_native_vipe_world"))
        raw_pairs = {
            "mpjpe": (ours.get("mpjpe_mm"), handflow.get("mpjpe_mm")),
            "pa_mpjpe": (
                ours.get("pa_mpjpe_mm"),
                handflow.get("pa_mpjpe_mm"),
            ),
            "w_mpjpe": (
                ours_native.get("w_mpjpe_mm"),
                handflow_native.get("w_mpjpe_mm"),
            ),
            "wa_mpjpe": (
                ours_native.get("wa_mpjpe_mm"),
                handflow_native.get("wa_mpjpe_mm"),
            ),
            "accel": (
                ours.get("accel_error_mps2"),
                handflow.get("accel_error_mps2"),
            ),
        }
        hand_result: dict[str, tuple[float, float]] = {}
        for key in metric_keys:
            ours_raw, handflow_raw = raw_pairs[key]
            ours_value = finite_number(ours_raw)
            handflow_value = finite_number(handflow_raw)
            if (
                ours_value is None
                or handflow_value is None
                or ours_value < 0
                or handflow_value <= 0
            ):
                return None
            hand_result[key] = (ours_value, handflow_value)
        result[hand] = hand_result
    return result


def composite_score(
    report: dict[str, Any],
    metric_keys: tuple[str, ...] = METRIC_KEYS,
) -> tuple[float, dict[str, Any]] | None:
    pairs = metric_pairs(report, metric_keys=metric_keys)
    if pairs is None:
        return None
    weighted_log_sum = 0.0
    total_weight = 0.0
    ratios: dict[str, dict[str, float]] = {}
    metric_weight = 1.0 / len(metric_keys)
    for hand, hand_weight in HAND_WEIGHTS.items():
        ratios[hand] = {}
        for key in metric_keys:
            ours_value, handflow_value = pairs[hand][key]
            ratio = max(ours_value, 1.0e-12) / handflow_value
            weight = hand_weight * metric_weight
            weighted_log_sum += weight * math.log(ratio)
            total_weight += weight
            ratios[hand][key] = ratio
    score = math.exp(weighted_log_sum / total_weight)
    return score, {
        "metric_keys": list(metric_keys),
        "ratios": ratios,
        "pairs": pairs,
    }


class BestKeeper:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.run_dir = args.run_dir
        self.recovery_dir = args.checkpoint_dir or (
            self.run_dir / "checkpoints/recovery"
        )
        self.work_dir = getattr(args, "work_dir", None) or (
            self.run_dir / "auto_eval/best_keeper"
        )
        self.candidate_dir = self.work_dir / "candidates"
        self.keep_dir = getattr(args, "keep_dir", None) or (
            self.run_dir / "checkpoints/eval_keep/best3"
        )
        self.metrics_path = getattr(args, "metrics_path", None) or (
            self.run_dir / "auto_eval/metrics.json"
        )
        self.metric_keys = tuple(getattr(args, "metric_keys", METRIC_KEYS))
        self.state_path = self.work_dir / "state.json"
        self.lock_path = self.work_dir / "watcher.lock"
        self.stability = CheckpointStability(args.stable_seconds)
        self.stop_requested = False
        self.discarded: dict[str, dict[str, Any]] = {}
        self._lock_handle: Any = None
        self._last_state_write = 0.0

    def acquire_lock(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._lock_handle = self.lock_path.open("a+")
        try:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another best keeper holds the shared lock: {self.lock_path}"
            ) from exc

    def install_signal_handlers(self) -> None:
        def request_stop(signum: int, _frame: Any) -> None:
            print(f"[best-keeper] signal={signum}; stopping after current pass", flush=True)
            self.stop_requested = True

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)

    def selected(self, step: int) -> bool:
        if self.args.min_step is not None and step < self.args.min_step:
            return False
        return (step - self.args.step_offset) % self.args.every_n_steps == 0

    def capture(self) -> bool:
        changed = False
        sources = discover_source_checkpoints([self.recovery_dir])
        candidates = checkpoint_files(self.candidate_dir)
        kept = checkpoint_files(self.keep_dir)
        for step, source in sorted(sources.items()):
            if not self.selected(step) or step in candidates or step in kept:
                continue
            if not self.stability.observe(source):
                continue
            destination = self.candidate_dir / f"step{step:08d}.ckpt"
            try:
                method = snapshot_checkpoint(source, destination)
            except FileNotFoundError:
                continue
            print(
                f"[best-keeper] captured step={step} method={method} "
                f"candidate={destination}",
                flush=True,
            )
            changed = True
        return changed

    def reconcile(self) -> bool:
        changed = False
        reports = metrics_reports(self.metrics_path)
        candidates = checkpoint_files(self.candidate_dir)

        # A keeper may be restarted with a later cutover step after candidates
        # were captured under an older configuration.  Those owned hardlinks
        # can never receive metrics from the new stream, so do not leave them
        # pending forever.  This never touches recovery or manually kept files.
        for step, path in sorted(candidates.items()):
            if self.selected(step):
                continue
            signature = file_signature(path)
            path.unlink()
            self.discarded[str(step)] = {
                "discarded_utc": utc_now(),
                "reason": "outside_selected_step_range",
                "score": None,
                "signature": list(signature),
            }
            print(
                f"[best-keeper] pruned out-of-range candidate step={step}",
                flush=True,
            )
            changed = True
        candidates = checkpoint_files(self.candidate_dir)
        kept = checkpoint_files(self.keep_dir)
        artifacts = {**kept, **candidates}
        scored: list[tuple[float, int, dict[str, Any]]] = []
        pending: list[int] = []
        invalid: list[int] = []
        for step in sorted(artifacts):
            report = reports.get(step)
            if report is None:
                pending.append(step)
                continue
            result = composite_score(report, metric_keys=self.metric_keys)
            if result is None:
                invalid.append(step)
                continue
            score, details = result
            scored.append((score, step, details))

        scored.sort(key=lambda item: (item[0], -item[1]))
        desired = {step for _, step, _ in scored[: self.args.max_kept]}
        score_by_step = {
            step: {"score": score, **details} for score, step, details in scored
        }

        self.keep_dir.mkdir(parents=True, exist_ok=True)
        for step in sorted(desired):
            source = candidates.get(step)
            destination = self.keep_dir / f"step{step:08d}.ckpt"
            if source is None or destination.exists():
                continue
            os.replace(source, destination)
            print(
                f"[best-keeper] promoted step={step} "
                f"score={score_by_step[step]['score']:.6f} keep={destination}",
                flush=True,
            )
            changed = True

        # Only prune files in directories owned by this daemon.
        for step, path in sorted(checkpoint_files(self.candidate_dir).items()):
            if step in pending or step in invalid or step in desired:
                continue
            signature = file_signature(path)
            path.unlink()
            self.discarded[str(step)] = {
                "discarded_utc": utc_now(),
                "reason": "evaluated_outside_best_k",
                "score": score_by_step.get(step, {}).get("score"),
                "signature": list(signature),
            }
            print(f"[best-keeper] pruned candidate step={step}", flush=True)
            changed = True
        for step, path in sorted(checkpoint_files(self.keep_dir).items()):
            if step in desired or step in pending or step in invalid:
                continue
            signature = file_signature(path)
            path.unlink()
            self.discarded[str(step)] = {
                "discarded_utc": utc_now(),
                "reason": "displaced_from_best_k",
                "score": score_by_step.get(step, {}).get("score"),
                "signature": list(signature),
            }
            print(f"[best-keeper] pruned displaced step={step}", flush=True)
            changed = True

        self._write_state(
            status="watching",
            pending=pending,
            invalid=invalid,
            score_by_step=score_by_step,
            force=changed,
        )
        return changed

    def _write_state(
        self,
        *,
        status: str,
        pending: list[int] | None = None,
        invalid: list[int] | None = None,
        score_by_step: dict[int, dict[str, Any]] | None = None,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        if not force and now - self._last_state_write < 60.0:
            return
        candidates = checkpoint_files(self.candidate_dir)
        kept = checkpoint_files(self.keep_dir)
        scores = score_by_step or {}
        state = {
            "schema": SCHEMA,
            "status": status,
            "pid": os.getpid(),
            "updated_utc": utc_now(),
            "run_dir": str(self.run_dir),
            "checkpoint_dir": str(self.recovery_dir),
            "candidate_dir": str(self.candidate_dir),
            "keep_dir": str(self.keep_dir),
            "metrics_path": str(self.metrics_path),
            "max_kept": self.args.max_kept,
            "every_n_steps": self.args.every_n_steps,
            "step_offset": self.args.step_offset,
            "min_step": self.args.min_step,
            "score_definition": {
                "aggregation": "weighted_geometric_mean_ours_over_handflow",
                "metrics": list(self.metric_keys),
                "hand_weights": HAND_WEIGHTS,
                "lower_is_better": True,
            },
            "candidates": {
                str(step): {
                    "path": str(path),
                    "signature": list(file_signature(path)),
                    **({"score": scores[step]["score"]} if step in scores else {}),
                }
                for step, path in sorted(candidates.items())
            },
            "kept": {
                str(step): {
                    "path": str(path),
                    "signature": list(file_signature(path)),
                    **({"score": scores[step]["score"]} if step in scores else {}),
                }
                for step, path in sorted(kept.items())
            },
            "pending_steps": sorted(pending or []),
            "invalid_metric_steps": sorted(invalid or []),
            "discarded": self.discarded,
        }
        atomic_write_json(self.state_path, state)
        self._last_state_write = now

    def run(self) -> int:
        self.acquire_lock()
        self.install_signal_handlers()
        print(
            f"[best-keeper] watching run={self.run_dir} max_kept={self.args.max_kept} "
            f"recovery={self.recovery_dir}",
            flush=True,
        )
        self._write_state(status="watching", force=True)
        try:
            while not self.stop_requested:
                self.capture()
                self.reconcile()
                if self.args.once:
                    break
                deadline = time.monotonic() + self.args.poll_seconds
                while not self.stop_requested and time.monotonic() < deadline:
                    time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
        finally:
            self._write_state(status="stopped", force=True)
            if self._lock_handle is not None:
                self._lock_handle.close()
                self._lock_handle = None
        return 0


def print_status(run_dir: Path, work_dir: Path | None = None) -> int:
    state_path = (work_dir or run_dir / "auto_eval/best_keeper") / "state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"Best keeper has no state yet: {state_path}")
        return 1
    print(
        f"status={state.get('status')} pid={state.get('pid')} "
        f"updated={state.get('updated_utc')} max_kept={state.get('max_kept')}"
    )
    kept = as_mapping(state.get("kept"))
    candidates = as_mapping(state.get("candidates"))
    print("kept:")
    for step, item in sorted(kept.items(), key=lambda value: int(value[0])):
        score = item.get("score")
        suffix = "" if score is None else f" score={float(score):.6f}"
        print(f"  step={int(step):08d}{suffix} path={item.get('path')}")
    if not kept:
        print("  none")
    print("pending candidates:")
    for step, item in sorted(candidates.items(), key=lambda value: int(value[0])):
        print(f"  step={int(step):08d} path={item.get('path')}")
    if not candidates:
        print("  none")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument(
        "--metrics-path",
        type=Path,
        help="Metrics JSON to rank; defaults to RUN/auto_eval/metrics.json.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Owned keeper state/candidate directory; defaults to RUN/auto_eval/best_keeper.",
    )
    parser.add_argument(
        "--keep-dir",
        type=Path,
        help="Owned best-checkpoint directory; defaults to RUN/checkpoints/eval_keep/best3.",
    )
    parser.add_argument("--max-kept", type=int, default=3)
    parser.add_argument(
        "--metric-keys",
        default=",".join(METRIC_KEYS),
        help="Comma-separated subset of mpjpe,pa_mpjpe,w_mpjpe,wa_mpjpe,accel.",
    )
    parser.add_argument("--every-n-steps", type=int, default=10_000)
    parser.add_argument("--step-offset", type=int, default=0)
    parser.add_argument("--min-step", type=int)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--stable-seconds", type=float, default=30.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    args.run_dir = args.run_dir.expanduser().resolve()
    if args.checkpoint_dir is not None:
        args.checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    for name in ("metrics_path", "work_dir", "keep_dir"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    if args.max_kept <= 0:
        parser.error("--max-kept must be positive")
    if args.every_n_steps <= 0:
        parser.error("--every-n-steps must be positive")
    args.metric_keys = tuple(
        key.strip() for key in args.metric_keys.split(",") if key.strip()
    )
    unknown_metric_keys = set(args.metric_keys) - set(METRIC_KEYS)
    if not args.metric_keys or unknown_metric_keys:
        parser.error(
            "--metric-keys must be a non-empty subset of "
            + ",".join(METRIC_KEYS)
        )
    if args.poll_seconds <= 0 or args.stable_seconds < 0:
        parser.error("--poll-seconds must be positive and --stable-seconds non-negative")
    return args


def main() -> int:
    args = parse_args()
    if args.status:
        return print_status(args.run_dir, args.work_dir)
    return BestKeeper(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
