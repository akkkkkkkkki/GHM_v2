#!/usr/bin/env python3
"""Watch rolling training checkpoints and evaluate each selected step.

The watcher captures a hard-link snapshot before Lightning rotates an old
recovery checkpoint out.  Evaluation runs in a separate process, so a failed
evaluation cannot terminate training.  Snapshots are removed after a complete
report is produced unless ``--keep-snapshots`` is requested.
"""

from __future__ import annotations

import argparse
import csv
import errno
import fcntl
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = Path(
    os.environ.get("GENMO_PYTHON", "/root/miniconda3/envs/genmo/bin/python")
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval"
)
DEFAULT_HOT3D_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world"
)
EVAL_SCRIPT = ROOT_DIR / "script/eval_metrics/eval_hot3d_common70.py"
OFFICIAL_V7_SCRIPT = ROOT_DIR / "script/auto_eval_official_v7.py"
STEP_CHECKPOINT_RE = re.compile(r"^step(?P<step>\d+)\.ckpt$")
STATE_SCHEMA = "genhand_auto_eval_v1"
REPORT_VALIDATION_VERSION = 2


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def checkpoint_step(path: Path) -> int | None:
    match = STEP_CHECKPOINT_RE.fullmatch(path.name)
    return int(match.group("step")) if match else None


def sanitize_tag(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return clean or "run"


def parse_step_set(raw: str | None) -> set[int] | None:
    if raw is None:
        return None
    values: set[int] = set()
    for token in re.split(r"[,\s]+", raw.strip()):
        if not token:
            continue
        step = int(token)
        if step < 0:
            raise ValueError(f"Evaluation steps must be non-negative, got {step}")
        values.add(step)
    if not values:
        raise ValueError("--steps did not contain any optimizer steps")
    return values


def step_is_selected(
    step: int,
    *,
    exact_steps: set[int] | None,
    every_n_steps: int,
    step_offset: int,
    min_step: int | None,
    max_step: int | None,
) -> bool:
    if min_step is not None and step < min_step:
        return False
    if max_step is not None and step > max_step:
        return False
    if exact_steps is not None:
        return step in exact_steps
    return every_n_steps > 0 and (step - step_offset) % every_n_steps == 0


def file_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def checkpoint_archive_complete(path: Path) -> bool:
    """Cheaply reject an unfinished modern torch zip archive.

    Opening ZipFile reads the central directory at the end of the archive but
    does not stream tensor payloads.  Legacy non-zip checkpoints fall back to
    the stability check performed by CheckpointStability.
    """

    with path.open("rb") as handle:
        prefix = handle.read(4)
    if prefix[:2] != b"PK":
        return True
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(archive.infolist())
    except (OSError, zipfile.BadZipFile):
        return False


class CheckpointStability:
    def __init__(self, stable_seconds: float) -> None:
        self.stable_seconds = stable_seconds
        self._observations: dict[Path, tuple[tuple[int, int], float]] = {}

    def observe(self, path: Path, *, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        try:
            signature = file_signature(path)
        except FileNotFoundError:
            self._observations.pop(path, None)
            return False
        previous = self._observations.get(path)
        if previous is None or previous[0] != signature:
            self._observations[path] = (signature, now)
            return self.stable_seconds <= 0 and checkpoint_archive_complete(path)
        if now - previous[1] < self.stable_seconds:
            return False
        return checkpoint_archive_complete(path)


def discover_source_checkpoints(checkpoint_dirs: Iterable[Path]) -> dict[int, Path]:
    """Return one regular, non-symlink checkpoint per optimizer step."""

    selected: dict[int, Path] = {}
    for directory in checkpoint_dirs:
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            step = checkpoint_step(path)
            try:
                is_candidate = (
                    step is not None and not path.is_symlink() and path.is_file()
                )
                mtime_ns = path.stat().st_mtime_ns if is_candidate else None
            except FileNotFoundError:
                continue
            if not is_candidate:
                continue
            current = selected.get(step)
            try:
                current_mtime_ns = current.stat().st_mtime_ns if current else None
            except FileNotFoundError:
                current_mtime_ns = None
            if current_mtime_ns is None or mtime_ns > current_mtime_ns:
                selected[step] = path.resolve()
    return selected


def load_complete_report(path: Path) -> dict[str, Any] | None:
    """Return a usable final report, rejecting partial or empty evaluations."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if not isinstance(payload.get("metrics"), dict):
        return None
    if not isinstance(payload.get("comparison"), dict):
        return None
    selection = payload.get("selection") or {}
    expected_clips = selection.get("expected_clips")
    completed_clips = selection.get("completed_clips")
    if (
        not isinstance(expected_clips, int)
        or expected_clips <= 0
        or completed_clips != expected_clips
    ):
        return None
    detected_both = ((payload.get("metrics") or {}).get("detected_only") or {}).get(
        "both"
    ) or {}
    if int(detected_both.get("valid_hand_frames") or 0) <= 0:
        return None
    for metric in ("mpjpe_mm", "mpvpe_mm", "pa_mpjpe_mm"):
        value = detected_both.get(metric)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return None
    return payload


def flatten_metric_values(prefix: str, value: Any, destination: dict[str, Any]) -> None:
    """Flatten metric dictionaries for a spreadsheet-friendly trend table."""

    if isinstance(value, dict):
        for key, child in sorted(value.items()):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flatten_metric_values(child_prefix, child, destination)
    elif value is None or isinstance(value, (int, float, bool)):
        destination[prefix] = value


def report_summary(step: int, report: Path, payload: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "step": step,
        "report": str(report),
        "checkpoint": payload.get("checkpoint"),
        "selection_sha256": (payload.get("selection") or {}).get("sha256"),
    }
    flatten_metric_values("metrics", payload.get("metrics") or {}, row)
    scopes = (payload.get("comparison") or {}).get("scopes") or {}
    flatten_metric_values("comparison.scopes", scopes, row)
    flatten_metric_values("kp2d_ablation", payload.get("kp2d_ablation") or {}, row)
    return row


def render_summary_csv(rows: list[dict[str, Any]]) -> str:
    preferred = ["step", "report", "checkpoint", "selection_sha256"]
    discovered = {key for row in rows for key in row}
    columns = [key for key in preferred if key in discovered]
    columns.extend(sorted(discovered - set(columns)))
    stream = io.StringIO(newline="")
    if not columns:
        return ""
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {key: "" if value is None else value for key, value in row.items()}
        )
    return stream.getvalue()


def snapshot_checkpoint(source: Path, destination: Path) -> str:
    """Atomically capture source, preferring an instant same-filesystem link."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if file_signature(destination) != file_signature(source):
            raise FileExistsError(
                f"Snapshot exists with a different signature: {destination}"
            )
        return "existing"

    before = file_signature(source)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    try:
        try:
            os.link(source, temporary)
            method = "hardlink"
        except OSError as exc:
            if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES}:
                raise
            shutil.copy2(source, temporary)
            method = "copy"
        after = file_signature(source)
        captured = file_signature(temporary)
        if before != after or captured != after:
            raise RuntimeError(
                f"Checkpoint changed while it was being captured: {source}"
            )
        os.replace(temporary, destination)
        return method
    finally:
        temporary.unlink(missing_ok=True)


def query_gpu_state() -> dict[int, dict[str, int]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.check_output(command, text=True)
    result: dict[int, dict[str, int]] = {}
    for line in output.splitlines():
        index, free_mib, utilization = (int(value.strip()) for value in line.split(","))
        result[index] = {
            "memory_free_mib": free_mib,
            "utilization_percent": utilization,
        }
    return result


def requested_gpu_ids(raw: str) -> list[int] | None:
    if raw.strip().lower() == "auto":
        return None
    values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("--gpu-ids must be 'auto' or a comma-separated list")
    return values


def gpu_capacity_available(
    gpu_ids: list[int] | None,
    *,
    min_free_mib: int,
    max_utilization: int | None,
) -> tuple[bool, dict[int, dict[str, int]]]:
    if min_free_mib <= 0 and max_utilization is None:
        return True, {}
    state = query_gpu_state()
    selected = sorted(state) if gpu_ids is None else gpu_ids
    missing = [gpu_id for gpu_id in selected if gpu_id not in state]
    if missing:
        raise RuntimeError(f"nvidia-smi did not report requested GPUs: {missing}")
    available = all(
        state[gpu_id]["memory_free_mib"] >= min_free_mib
        and (
            max_utilization is None
            or state[gpu_id]["utilization_percent"] <= max_utilization
        )
        for gpu_id in selected
    )
    return available, {gpu_id: state[gpu_id] for gpu_id in selected}


@dataclass(frozen=True)
class EvalTask:
    step: int
    snapshot: Path
    run_tag: str
    report: Path


def run_tag_for_step(run_name: str, step: int) -> str:
    return f"{sanitize_tag(run_name)}__step{step:08d}__hot3d_common70"


def report_path_for_step(
    output_root: Path,
    run_name: str,
    step: int,
    *,
    inference_mode: str = "regression",
    diffusion_steps: int | None = None,
) -> Path:
    tag = run_tag_for_step(run_name, step)
    if inference_mode == "diffusion":
        if diffusion_steps is None or diffusion_steps <= 0:
            raise ValueError("Diffusion report paths require positive diffusion_steps")
        tag = sanitize_tag(f"{tag}__diffusion{diffusion_steps}")
    return output_root / "reports" / f"{tag}_ours_vs_handflow.json"


def build_eval_command(args: argparse.Namespace, task: EvalTask) -> list[str]:
    command = [
        str(args.python),
        str(getattr(args, "eval_script", EVAL_SCRIPT)),
        "--ckpt",
        str(task.snapshot),
        "--seed",
        str(args.seed),
        "--hot3d-root",
        str(args.hot3d_root),
        "--hamer-gt-rescale-factor",
        str(args.hamer_gt_rescale_factor),
        "--device",
        args.device,
        "--gpu-ids",
        args.gpu_ids,
        "--output-root",
        str(args.output_root),
        "--run-tag",
        task.run_tag,
        "--ours-inference-mode",
        args.ours_inference_mode,
    ]
    if args.max_gpu_workers is not None:
        command.extend(["--max-gpu-workers", str(args.max_gpu_workers)])
    if args.handflow_aggregate is not None:
        command.extend(["--handflow-aggregate", str(args.handflow_aggregate)])
    if args.diffusion_steps is not None:
        command.extend(["--diffusion-steps", str(args.diffusion_steps)])
    command.extend(args.eval_arg)
    return command


def jsonable_config(args: argparse.Namespace) -> dict[str, Any]:
    keys = (
        "checkpoint_dir",
        "steps",
        "every_n_steps",
        "step_offset",
        "min_step",
        "max_step",
        "gpu_ids",
        "min_free_gpu_mib",
        "max_gpu_utilization",
        "poll_seconds",
        "stable_seconds",
        "retry_delay_seconds",
        "max_retries",
        "output_root",
        "hot3d_root",
        "keep_snapshots",
        "ours_inference_mode",
        "diffusion_steps",
        "camera_noise_rot6d_std",
        "camera_noise_translation_std_m",
        "camera_noise_seed",
        "official_v7_rescore",
        "official_v7_min_step",
        "official_v7_root",
        "official_v7_handflow_report",
        "official_v7_gt_cache_root",
    )
    result: dict[str, Any] = {}
    for key in keys:
        value = getattr(args, key)
        if isinstance(value, Path):
            value = str(value)
        elif isinstance(value, list):
            value = [str(item) if isinstance(item, Path) else item for item in value]
        result[key] = value
    result["eval_script"] = str(getattr(args, "eval_script", EVAL_SCRIPT))
    result["eval_arg"] = list(getattr(args, "eval_arg", []))
    return result


class AutoEvalWorker:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.run_dir = args.run_dir
        self.run_name = args.run_name or self.run_dir.name
        self.work_dir = self.run_dir / "auto_eval"
        self.snapshot_dir = self.work_dir / "snapshots"
        self.log_dir = self.work_dir / "logs"
        self.state_path = self.work_dir / "state.json"
        self.metrics_json_path = self.work_dir / "metrics.json"
        self.metrics_csv_path = self.work_dir / "metrics.csv"
        self.lock_path = self.work_dir / "watcher.lock"
        self.exact_steps = parse_step_set(args.steps)
        self.stability = CheckpointStability(args.stable_seconds)
        self.stop_requested = False
        self.current_child: subprocess.Popen[str] | None = None
        self.tasks: dict[str, dict[str, Any]] = {}
        self.state: dict[str, Any] = {}
        self._lock_handle = None
        self.summary_dirty = True

    def install_signal_handlers(self) -> None:
        def request_stop(signum, _frame) -> None:
            self.stop_requested = True
            self.update_state(status="stopping", signal=signum)
            if self.current_child is not None and self.current_child.poll() is None:
                try:
                    os.killpg(self.current_child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)

    def acquire_lock(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._lock_handle = self.lock_path.open("a", encoding="utf-8")
        try:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another auto-eval watcher already owns {self.lock_path}"
            ) from exc

    def load_state(self) -> None:
        if not self.state_path.is_file():
            self.tasks = {}
            return
        try:
            previous = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
        if previous.get("schema") == STATE_SCHEMA:
            self.tasks = dict(previous.get("tasks") or {})
            for task in self.tasks.values():
                if task.get("status") in {"evaluating", "capturing"}:
                    task["status"] = "queued"
                    task["recovered_after_restart"] = True

    def update_state(self, *, status: str, **extra: Any) -> None:
        self.state = {
            "schema": STATE_SCHEMA,
            "status": status,
            "pid": os.getpid(),
            "updated_utc": utc_now(),
            "run_dir": str(self.run_dir),
            "run_name": self.run_name,
            "config": jsonable_config(self.args),
            "tasks": self.tasks,
            **extra,
        }
        atomic_write_json(self.state_path, self.state)

    def checkpoint_dirs(self) -> list[Path]:
        if self.args.checkpoint_dir:
            return self.args.checkpoint_dir
        return [
            self.run_dir / "checkpoints/recovery",
            self.run_dir / "checkpoints",
        ]

    def selected(self, step: int) -> bool:
        return step_is_selected(
            step,
            exact_steps=self.exact_steps,
            every_n_steps=self.args.every_n_steps,
            step_offset=self.args.step_offset,
            min_step=self.args.min_step,
            max_step=self.args.max_step,
        )

    def eval_task(self, step: int) -> EvalTask:
        run_tag = run_tag_for_step(self.run_name, step)
        return EvalTask(
            step=step,
            snapshot=self.snapshot_dir / f"step{step:08d}.ckpt",
            run_tag=run_tag,
            report=report_path_for_step(
                self.args.output_root,
                self.run_name,
                step,
                inference_mode=self.args.ours_inference_mode,
                diffusion_steps=self.args.diffusion_steps,
            ),
        )

    def official_v7_complete(self, step: int) -> bool:
        path = self.work_dir / "official_v7/metrics.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return False
        if payload.get("schema") != "genhand_auto_eval_official_v7_metrics_v3":
            return False
        for report in payload.get("reports", []):
            if (
                isinstance(report, dict)
                and report.get("step") == step
                and report.get("metric_target") == "hot3d_official_v7_joints"
                and report.get("native_world_validated") is True
                and Path(str(report.get("native_world_report", ""))).is_file()
                and Path(str(report.get("report", ""))).is_file()
            ):
                return True
        return False

    def ensure_official_v7(self, task: EvalTask, record: dict[str, Any]) -> bool:
        if not self.args.official_v7_rescore:
            return True
        if (
            self.args.official_v7_min_step is not None
            and task.step < self.args.official_v7_min_step
        ):
            record["official_v7_status"] = "before_cutover"
            return True
        if self.official_v7_complete(task.step):
            record["official_v7_status"] = "complete"
            return True
        retry_after = float(record.get("official_v7_retry_after_epoch", 0.0) or 0.0)
        if time.time() < retry_after:
            return False

        run_root = (
            self.args.output_root
            / "eval_out/shared_detector_runs"
            / task.run_tag
            / "hot3d/test"
        )
        log_path = self.work_dir / "official_v7/logs" / f"step{task.step:08d}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(self.args.python),
            str(OFFICIAL_V7_SCRIPT),
            "--run-dir", str(self.run_dir),
            "--run-name", self.run_name,
            "--step", str(task.step),
            "--run-root", str(run_root),
            "--source-report", str(task.report),
            "--python", str(self.args.python),
            "--v7-root", str(self.args.official_v7_root),
            "--handflow-report", str(self.args.official_v7_handflow_report),
            "--gt-cache-root", str(self.args.official_v7_gt_cache_root),
        ]
        record["official_v7_status"] = "evaluating"
        record["official_v7_command"] = command
        record["official_v7_log"] = str(log_path)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                f"\n===== official-v7 rescore at {utc_now()} =====\n"
                + "command=" + json.dumps(command) + "\n"
            )
            handle.flush()
            result = subprocess.run(
                command,
                cwd=ROOT_DIR,
                env={
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                },
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if result.returncode == 0 and self.official_v7_complete(task.step):
            record["official_v7_status"] = "complete"
            record["official_v7_completed_utc"] = utc_now()
            record.pop("official_v7_retry_after_epoch", None)
            print(f"[auto-eval] official-v7 complete step={task.step}", flush=True)
            return True
        record["official_v7_status"] = "retry_wait"
        record["official_v7_exit_code"] = result.returncode
        record["official_v7_retry_after_epoch"] = (
            time.time() + self.args.retry_delay_seconds
        )
        print(
            f"[auto-eval] official-v7 failed step={task.step} "
            f"exit={result.returncode}; see {log_path}",
            file=sys.stderr,
            flush=True,
        )
        return False

    def reconcile_report(self, step: int, task: EvalTask) -> bool:
        try:
            report_signature = list(file_signature(task.report))
        except FileNotFoundError:
            return False
        record = self.tasks.setdefault(str(step), {})
        payload = load_complete_report(task.report)
        if payload is None:
            return False
        self.ensure_official_v7(task, record)
        if (
            record.get("status") == "complete"
            and record.get("report") == str(task.report)
            and record.get("report_signature") == report_signature
            and record.get("report_validation_version") == REPORT_VALIDATION_VERSION
        ):
            if not self.args.keep_snapshots and task.snapshot.exists():
                task.snapshot.unlink()
                record["snapshot_removed"] = True
            return True
        record.update(
            {
                "step": step,
                "status": "complete",
                "report": str(task.report),
                "report_signature": report_signature,
                "report_validation_version": REPORT_VALIDATION_VERSION,
                "completed_utc": record.get("completed_utc", utc_now()),
            }
        )
        self.summary_dirty = True
        if not self.args.keep_snapshots and task.snapshot.exists():
            task.snapshot.unlink()
            record["snapshot_removed"] = True
        return True

    def refresh_metrics_summary(self) -> None:
        """Rebuild cross-checkpoint JSON and CSV summaries from final reports."""

        if not self.summary_dirty:
            return
        rows: list[dict[str, Any]] = []
        reports: list[dict[str, Any]] = []
        for step in sorted(int(value) for value in self.tasks):
            task = self.eval_task(step)
            payload = load_complete_report(task.report)
            if payload is None:
                continue
            rows.append(report_summary(step, task.report, payload))
            reports.append(
                {
                    "step": step,
                    "report": str(task.report),
                    "checkpoint": payload.get("checkpoint"),
                    "selection_sha256": (payload.get("selection") or {}).get("sha256"),
                    "metrics": payload.get("metrics"),
                    "comparison_scopes": (payload.get("comparison") or {}).get(
                        "scopes"
                    ),
                }
            )
        summary = {
            "schema": "genhand_auto_eval_metrics_v1",
            "run_dir": str(self.run_dir),
            "run_name": self.run_name,
            "reports": reports,
        }
        json_content = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        csv_content = render_summary_csv(rows)
        if (
            not self.metrics_json_path.is_file()
            or self.metrics_json_path.read_text(encoding="utf-8") != json_content
        ):
            atomic_write_text(self.metrics_json_path, json_content)
        if (
            not self.metrics_csv_path.is_file()
            or self.metrics_csv_path.read_text(encoding="utf-8") != csv_content
        ):
            atomic_write_text(self.metrics_csv_path, csv_content)
        self.summary_dirty = False

    def scan_and_capture(self) -> None:
        sources = discover_source_checkpoints(self.checkpoint_dirs())
        snapshot_steps = (
            {
                step: path
                for path in self.snapshot_dir.glob("step*.ckpt")
                if (step := checkpoint_step(path)) is not None
            }
            if self.snapshot_dir.is_dir()
            else {}
        )
        for step in sorted(set(sources) | set(snapshot_steps)):
            if not self.selected(step):
                continue
            task = self.eval_task(step)
            if self.reconcile_report(step, task):
                continue
            record = self.tasks.setdefault(str(step), {"step": step})
            if task.snapshot.is_file():
                record.update(
                    {
                        "status": (
                            record.get("status")
                            if record.get("status") in {"failed", "retry_wait"}
                            else "queued"
                        ),
                        "snapshot": str(task.snapshot),
                        "snapshot_size_bytes": task.snapshot.stat().st_size,
                    }
                )
                continue
            source = sources.get(step)
            if source is None:
                continue
            record.update({"source": str(source), "status": "waiting_for_stable_file"})
            if not self.stability.observe(source):
                continue
            record["status"] = "capturing"
            self.update_state(status="watching")
            try:
                method = snapshot_checkpoint(source, task.snapshot)
            except FileNotFoundError:
                record["status"] = "source_disappeared_before_capture"
                continue
            except (OSError, RuntimeError) as exc:
                record.update(
                    {
                        "status": "capture_retry_wait",
                        "capture_error": repr(exc),
                        "capture_failed_utc": utc_now(),
                    }
                )
                print(
                    f"[auto-eval] capture failed step={step}: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            record.update(
                {
                    "status": "queued",
                    "snapshot": str(task.snapshot),
                    "snapshot_method": method,
                    "snapshot_size_bytes": task.snapshot.stat().st_size,
                    "captured_utc": utc_now(),
                    "attempts": int(record.get("attempts", 0)),
                }
            )
            print(
                f"[auto-eval] captured step={step} method={method} "
                f"snapshot={task.snapshot}",
                flush=True,
            )

    def next_ready_task(self) -> EvalTask | None:
        now = time.time()
        for step in sorted(int(value) for value in self.tasks):
            task = self.eval_task(step)
            if self.reconcile_report(step, task):
                continue
            record = self.tasks[str(step)]
            if not task.snapshot.is_file():
                continue
            status = record.get("status")
            if status == "failed_permanent":
                continue
            retry_after = float(record.get("retry_after_epoch", 0.0) or 0.0)
            if retry_after > now:
                record["status"] = "retry_wait"
                continue
            if int(record.get("attempts", 0)) >= self.args.max_retries:
                record["status"] = "failed_permanent"
                continue
            return task
        return None

    def run_task(self, task: EvalTask) -> None:
        record = self.tasks[str(task.step)]
        attempts = int(record.get("attempts", 0)) + 1
        record.update(
            {
                "status": "evaluating",
                "attempts": attempts,
                "started_utc": utc_now(),
                "report": str(task.report),
            }
        )
        command = build_eval_command(self.args, task)
        log_path = self.log_dir / f"step{task.step:08d}.log"
        record["log"] = str(log_path)
        record["command"] = command
        self.update_state(status="evaluating", active_step=task.step)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        environment = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "1"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
            "TOKENIZERS_PARALLELISM": "false",
        }
        environment.update(
            {
                "GENHAND_CAMERA_CONDITION_NOISE_ROT6D_STD": str(
                    self.args.camera_noise_rot6d_std
                ),
                "GENHAND_CAMERA_CONDITION_NOISE_TRANSLATION_STD": str(
                    self.args.camera_noise_translation_std_m
                ),
                "GENHAND_CAMERA_CONDITION_NOISE_SEED": str(
                    self.args.camera_noise_seed
                ),
            }
        )
        print(
            f"[auto-eval] evaluating step={task.step} attempt={attempts} "
            f"log={log_path}",
            flush=True,
        )
        exit_code = 127
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                f"\n===== auto-eval attempt {attempts} at {utc_now()} =====\n"
                + "command="
                + json.dumps(command)
                + "\n"
            )
            handle.flush()
            try:
                self.current_child = subprocess.Popen(
                    command,
                    cwd=ROOT_DIR,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                )
                exit_code = self.current_child.wait()
            except OSError as exc:
                record["spawn_error"] = repr(exc)
                handle.write(f"evaluator spawn failed: {exc!r}\n")
            finally:
                self.current_child = None
        if self.stop_requested:
            record["status"] = "queued"
            return
        if exit_code == 0 and load_complete_report(task.report) is not None:
            record.update(
                {
                    "status": "complete",
                    "exit_code": 0,
                    "completed_utc": utc_now(),
                    "report_signature": list(file_signature(task.report)),
                    "report_validation_version": REPORT_VALIDATION_VERSION,
                }
            )
            self.summary_dirty = True
            self.ensure_official_v7(task, record)
            if not self.args.keep_snapshots:
                task.snapshot.unlink(missing_ok=True)
                record["snapshot_removed"] = True
            print(
                f"[auto-eval] complete step={task.step} report={task.report}",
                flush=True,
            )
            return
        record.update(
            {
                "status": (
                    "failed_permanent"
                    if attempts >= self.args.max_retries
                    else "retry_wait"
                ),
                "exit_code": exit_code,
                "failed_utc": utc_now(),
                "retry_after_epoch": time.time() + self.args.retry_delay_seconds,
            }
        )
        print(
            f"[auto-eval] failed step={task.step} exit={exit_code}; " f"see {log_path}",
            file=sys.stderr,
            flush=True,
        )

    def all_requested_steps_complete(self) -> bool:
        if self.exact_steps is not None:
            required = self.exact_steps
        elif self.args.max_step is not None:
            required = {self.args.max_step}
        else:
            return False
        return all(
            load_complete_report(
                report_path_for_step(
                    self.args.output_root,
                    self.run_name,
                    step,
                    inference_mode=self.args.ours_inference_mode,
                    diffusion_steps=self.args.diffusion_steps,
                )
            )
            is not None
            for step in required
        )

    def has_unfinished_observed_work(self) -> bool:
        """Keep --once alive while a currently observed ckpt is still settling."""

        terminal = {"complete", "failed_permanent", "source_disappeared_before_capture"}
        for step_text, record in self.tasks.items():
            step = int(step_text)
            task = self.eval_task(step)
            if load_complete_report(task.report) is not None:
                continue
            if record.get("status") in terminal:
                continue
            source = Path(record["source"]) if record.get("source") else None
            if task.snapshot.is_file() or (source is not None and source.is_file()):
                return True
        return False

    def run(self) -> int:
        self.acquire_lock()
        self.install_signal_handlers()
        self.load_state()
        self.update_state(status="starting")
        print(
            f"[auto-eval] watching run={self.run_dir} "
            f"checkpoint_dirs={self.checkpoint_dirs()}",
            flush=True,
        )
        try:
            first_scan = True
            while not self.stop_requested:
                self.scan_and_capture()
                task = self.next_ready_task()
                if task is not None:
                    capacity_query_ok = True
                    try:
                        available, gpu_state = gpu_capacity_available(
                            requested_gpu_ids(self.args.gpu_ids),
                            min_free_mib=self.args.min_free_gpu_mib,
                            max_utilization=self.args.max_gpu_utilization,
                        )
                    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                        available, gpu_state = False, {}
                        capacity_query_ok = False
                        self.update_state(
                            status="waiting_for_gpu_query",
                            queued_step=task.step,
                            gpu_query_error=repr(exc),
                        )
                        print(
                            f"[auto-eval] GPU capacity query failed: {exc!r}",
                            file=sys.stderr,
                            flush=True,
                        )
                    if available:
                        self.run_task(task)
                    elif capacity_query_ok:
                        self.update_state(
                            status="waiting_for_gpu_capacity",
                            queued_step=task.step,
                            gpu_state=gpu_state,
                        )
                else:
                    self.update_state(status="watching")

                self.refresh_metrics_summary()

                if self.args.exit_when_complete and self.all_requested_steps_complete():
                    self.update_state(status="complete")
                    return 0
                if self.args.once and not first_scan:
                    if not self.has_unfinished_observed_work():
                        self.update_state(status="complete_once")
                        return 0
                first_scan = False
                time.sleep(self.args.poll_seconds)
        finally:
            final_status = (
                "stopped"
                if self.stop_requested
                else self.state.get("status", "stopped")
            )
            self.update_state(status=final_status)
        return 0


def render_status(state_path: Path) -> int:
    if not state_path.is_file():
        print(f"No auto-eval state yet: {state_path}")
        return 1
    state = json.loads(state_path.read_text(encoding="utf-8"))
    print(
        f"status={state.get('status')} pid={state.get('pid')} "
        f"updated={state.get('updated_utc')}"
    )
    tasks = state.get("tasks") or {}
    work_dir = state_path.parent
    if (work_dir / "metrics.csv").is_file():
        print(f"metrics_csv={work_dir / 'metrics.csv'}")
    if (work_dir / "metrics.json").is_file():
        print(f"metrics_json={work_dir / 'metrics.json'}")
    if not tasks:
        print("tasks: none")
        return 0
    for step in sorted(tasks, key=int):
        task = tasks[step]
        suffix = ""
        if task.get("report"):
            suffix += f" report={task['report']}"
        if task.get("log"):
            suffix += f" log={task['log']}"
        print(
            f"step={int(step):08d} status={task.get('status')} "
            f"attempts={task.get('attempts', 0)}{suffix}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Capture selected rolling step checkpoints and evaluate HOT3D common70 "
            "without blocking or modifying the training process."
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        action="append",
        default=[],
        help=(
            "Directory to watch; repeatable. Defaults to RUN/checkpoints/recovery "
            "and RUN/checkpoints."
        ),
    )
    parser.add_argument(
        "--run-name", help="Report-name override; defaults to RUN basename."
    )
    selection = parser.add_argument_group("checkpoint selection")
    selection.add_argument("--steps", help="Exact comma-separated optimizer steps.")
    selection.add_argument("--every-n-steps", type=int, default=10_000)
    selection.add_argument("--step-offset", type=int, default=0)
    selection.add_argument("--min-step", type=int)
    selection.add_argument("--max-step", type=int)

    evaluator = parser.add_argument_group("evaluator")
    evaluator.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    evaluator.add_argument("--eval-script", type=Path, default=EVAL_SCRIPT,
                           help="Evaluator with the common70 CLI/report contract.")
    evaluator.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    evaluator.add_argument("--hot3d-root", type=Path, default=DEFAULT_HOT3D_ROOT)
    evaluator.add_argument("--handflow-aggregate", type=Path)
    evaluator.add_argument("--seed", type=int, default=20260626)
    evaluator.add_argument("--hamer-gt-rescale-factor", type=float, default=4.0 / 3.0)
    evaluator.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    evaluator.add_argument(
        "--gpu-ids",
        default="auto",
        help="Evaluator GPUs; 'auto' uses every GPU visible on the current node.",
    )
    evaluator.add_argument("--max-gpu-workers", type=int)
    evaluator.add_argument(
        "--ours-inference-mode",
        choices=("regression", "diffusion"),
        default="regression",
    )
    evaluator.add_argument("--diffusion-steps", type=int)
    evaluator.add_argument(
        "--eval-arg",
        action="append",
        default=[],
        help="Extra evaluator argument; repeat and use --eval-arg=--flag syntax.",
    )
    evaluator.add_argument(
        "--camera-noise-rot6d-std",
        type=float,
        default=0.0,
        help="Deterministic eval-only Gaussian std for f_cam_angvel.",
    )
    evaluator.add_argument(
        "--camera-noise-translation-std-m",
        type=float,
        default=0.0,
        help="Deterministic eval-only Gaussian std in metres for f_cam_tvel.",
    )
    evaluator.add_argument(
        "--camera-noise-seed",
        type=int,
        default=20260917,
        help="Base seed for deterministic camera-condition evaluation noise.",
    )
    official = parser.add_argument_group("official-v7 keeper metrics")
    official.add_argument(
        "--official-v7-rescore",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After normal inference, re-score cached Ours predictions against "
            "official v7 joints into auto_eval/official_v7/metrics.json."
        ),
    )
    official.add_argument(
        "--official-v7-min-step",
        type=int,
        help="Only publish official-v7 keeper metrics at or after this cutover step.",
    )
    official.add_argument(
        "--official-v7-root",
        type=Path,
        default=Path(
            "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
            "mano_hand_transl_v7/hot3d/test"
        ),
    )
    official.add_argument(
        "--official-v7-handflow-report",
        type=Path,
        default=Path(
            "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/"
            "hot3d333_official_v7/handflow_common70.json"
        ),
    )
    official.add_argument(
        "--official-v7-gt-cache-root",
        type=Path,
        default=Path(
            "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/"
            "hot3d333_official_v7/official_gt_geometry"
        ),
    )

    watcher = parser.add_argument_group("watcher")
    watcher.add_argument("--poll-seconds", type=float, default=10.0)
    watcher.add_argument("--stable-seconds", type=float, default=30.0)
    watcher.add_argument("--min-free-gpu-mib", type=int, default=12_000)
    watcher.add_argument("--max-gpu-utilization", type=int)
    watcher.add_argument("--retry-delay-seconds", type=float, default=300.0)
    watcher.add_argument("--max-retries", type=int, default=3)
    watcher.add_argument("--keep-snapshots", action="store_true")
    watcher.add_argument("--once", action="store_true")
    watcher.add_argument(
        "--exit-when-complete",
        action="store_true",
        help="Exit after every --steps target, or --max-step, has a final report.",
    )
    watcher.add_argument("--status", action="store_true")
    watcher.add_argument("--dry-run", action="store_true")
    return parser


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    args.run_dir = args.run_dir.expanduser().resolve()
    args.checkpoint_dir = [path.expanduser().resolve() for path in args.checkpoint_dir]
    args.python = args.python.expanduser().resolve()
    args.eval_script = args.eval_script.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.hot3d_root = args.hot3d_root.expanduser().resolve()
    args.official_v7_root = args.official_v7_root.expanduser().resolve()
    args.official_v7_handflow_report = (
        args.official_v7_handflow_report.expanduser().resolve()
    )
    args.official_v7_gt_cache_root = (
        args.official_v7_gt_cache_root.expanduser().resolve()
    )
    if args.handflow_aggregate is not None:
        args.handflow_aggregate = args.handflow_aggregate.expanduser().resolve()
    if args.every_n_steps <= 0 and args.steps is None:
        raise ValueError("Use a positive --every-n-steps or provide --steps")
    if args.poll_seconds <= 0 or args.stable_seconds < 0:
        raise ValueError(
            "--poll-seconds must be positive and --stable-seconds non-negative"
        )
    if args.max_retries < 1 or args.retry_delay_seconds < 0:
        raise ValueError("--max-retries must be positive and retry delay non-negative")
    if args.min_free_gpu_mib < 0:
        raise ValueError("--min-free-gpu-mib must be non-negative")
    if args.official_v7_min_step is not None and args.official_v7_min_step < 0:
        raise ValueError("--official-v7-min-step must be non-negative")
    if (
        args.max_gpu_utilization is not None
        and not 0 <= args.max_gpu_utilization <= 100
    ):
        raise ValueError("--max-gpu-utilization must be in [0, 100]")
    if args.ours_inference_mode == "regression" and args.diffusion_steps is not None:
        raise ValueError("--diffusion-steps requires diffusion inference")
    if args.ours_inference_mode == "diffusion" and (
        args.diffusion_steps is None or args.diffusion_steps <= 0
    ):
        raise ValueError("Diffusion inference requires positive --diffusion-steps")
    if (
        args.camera_noise_rot6d_std < 0.0
        or args.camera_noise_translation_std_m < 0.0
    ):
        raise ValueError("Camera evaluation noise standard deviations must be non-negative")
    requested_gpu_ids(args.gpu_ids)
    parse_step_set(args.steps)
    return args


def dry_run(args: argparse.Namespace) -> int:
    run_name = args.run_name or args.run_dir.name
    exact_steps = parse_step_set(args.steps)
    checkpoint_dirs = args.checkpoint_dir or [
        args.run_dir / "checkpoints/recovery",
        args.run_dir / "checkpoints",
    ]
    sources = discover_source_checkpoints(checkpoint_dirs)
    count = 0
    for step, source in sorted(sources.items()):
        if not step_is_selected(
            step,
            exact_steps=exact_steps,
            every_n_steps=args.every_n_steps,
            step_offset=args.step_offset,
            min_step=args.min_step,
            max_step=args.max_step,
        ):
            continue
        task = EvalTask(
            step=step,
            snapshot=source,
            run_tag=run_tag_for_step(run_name, step),
            report=report_path_for_step(
                args.output_root,
                run_name,
                step,
                inference_mode=args.ours_inference_mode,
                diffusion_steps=args.diffusion_steps,
            ),
        )
        print(
            json.dumps(
                {"step": step, "source": str(source), "report": str(task.report)}
            )
        )
        print(json.dumps(build_eval_command(args, task)))
        count += 1
    print(f"[auto-eval] dry-run selected {count} existing checkpoint(s)")
    return 0


def main() -> int:
    args = normalize_args(build_parser().parse_args())
    state_path = args.run_dir / "auto_eval/state.json"
    if args.status:
        return render_status(state_path)
    if not args.run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {args.run_dir}")
    if args.dry_run:
        return dry_run(args)
    if not args.python.is_file():
        raise FileNotFoundError(f"Python interpreter not found: {args.python}")
    if not args.eval_script.is_file():
        raise FileNotFoundError(args.eval_script)
    return AutoEvalWorker(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
