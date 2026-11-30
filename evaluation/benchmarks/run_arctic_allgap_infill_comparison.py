#!/usr/bin/env python3
"""Run ARCTIC all-gap Ours/interpolation/HaWoR/Dyn-HaMR comparison."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.arctic_bidirectional import (  # noqa: E402
    DEFAULT_ARCTIC_ROOT,
    DEFAULT_MANO_ROOT,
    DEFAULT_SIDECAR_ROOT,
    Gpu,
    choose_gpus,
)
from script.eval_metrics.eval_hot3d_ckpt_infill import latest_checkpoint  # noqa: E402
from script.eval_metrics.run_arctic_regression_infill_model import (  # noqa: E402
    PREDICTION_NAME,
)


DEFAULT_OUTPUT_ROOT = ROOT_DIR / "outputs/arctic_regression_infill"
DEFAULT_REPORT_ROOT = ROOT_DIR / "reports/arctic_regression_infill"
DEFAULT_HAWOR_REPO = Path("/inspire/hdd/project/robot-dna/ky26130/HaWoR")
DEFAULT_HAMER_ROOT = ROOT_DIR / "thirdparty/hamer"
DEFAULT_HAMER_CHECKPOINT = (
    DEFAULT_HAMER_ROOT / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
)
DEFAULT_DYNHAMR_REPO = ROOT_DIR.parent / "Dyn-HaMR"
DEFAULT_RGB_OVERLAY = ROOT_DIR.parent / "gen_hand_offline_data/rgb_repairs"
METHOD_CHOICES = {"regression", "interpolation", "hawor", "dynhamr"}


@dataclass(frozen=True)
class Experiment:
    checkpoint: Path
    checkpoint_label: str
    root: Path
    input_root: Path
    manifest: Path
    source_root: Path
    source_run: Path
    report_root: Path
    metrics_json: Path
    metrics_md: Path

    @property
    def baseline_root(self) -> Path:
        return self.root / "external_baselines"

    @property
    def baseline_manifest(self) -> Path:
        return self.baseline_root / "protocol" / "manifest.json"

    @property
    def hawor_root(self) -> Path:
        return self.baseline_root / "hawor"

    @property
    def dynhamr_root(self) -> Path:
        return self.baseline_root / "dynhamr"

    @property
    def comparison_json(self) -> Path:
        return self.report_root / "arctic_allgap_infill_comparison.json"

    @property
    def comparison_md(self) -> Path:
        return self.report_root / "arctic_allgap_infill_comparison.md"


def resolve_checkpoint(args: argparse.Namespace) -> Path:
    checkpoint = args.ckpt if args.ckpt is not None else latest_checkpoint(args.run_dir)
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def experiment_from_args(args: argparse.Namespace) -> Experiment:
    checkpoint = resolve_checkpoint(args)
    label = args.label or checkpoint.stem
    root = (
        args.output_root.expanduser().resolve()
        / args.package_label
        / label
        / "regression"
    )
    input_root = root / "inputs"
    manifest = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else input_root / "test_manifest.json"
    )
    source_root = root / "regression_source"
    report_root = (
        args.report_root.expanduser().resolve()
        / args.package_label
        / label
        / "regression"
    )
    return Experiment(
        checkpoint=checkpoint,
        checkpoint_label=label,
        root=root,
        input_root=input_root,
        manifest=manifest,
        source_root=source_root,
        source_run=source_root / "run",
        report_root=report_root,
        metrics_json=report_root / "arctic_regression_infill_metrics.json",
        metrics_md=report_root / "arctic_regression_infill_metrics.md",
    )


def run_command(command: list[str]) -> None:
    print(f"[run] {shlex.join(command)}", flush=True)
    subprocess.run(command, cwd=ROOT_DIR, check=True)


def command_environment(gpu: Gpu | None = None) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT_DIR) + (
        os.pathsep + environment["PYTHONPATH"]
        if environment.get("PYTHONPATH")
        else ""
    )
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = gpu.selector
    return environment


def run_parallel(
    label: str,
    commands: list[tuple[list[str], Gpu]],
    log_root: Path,
) -> None:
    processes: list[tuple[subprocess.Popen[Any], Any, Path, Gpu]] = []
    try:
        for index, (command, gpu) in enumerate(commands):
            log_path = log_root / f"{label}_worker{index:02d}_gpu{gpu.index}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("w", encoding="utf-8")
            print(
                f"[ARCTIC {label}] worker={index}/{len(commands)} "
                f"gpu={gpu.selector} log={log_path}",
                flush=True,
            )
            process = subprocess.Popen(
                command,
                cwd=ROOT_DIR,
                env=command_environment(gpu),
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            processes.append((process, log_file, log_path, gpu))
        failures = []
        for process, log_file, log_path, gpu in processes:
            return_code = process.wait()
            log_file.close()
            if return_code:
                tail = "\n".join(
                    log_path.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines()[-80:]
                )
                failures.append(
                    f"gpu={gpu.selector} exit={return_code} log={log_path}\n{tail}"
                )
        if failures:
            raise RuntimeError(
                f"ARCTIC {label} workers failed:\n" + "\n".join(failures)
            )
    finally:
        for process, log_file, _, _ in processes:
            if not log_file.closed:
                log_file.close()
            if process.poll() is None:
                process.terminate()


def build_windows(args: argparse.Namespace, experiment: Experiment) -> None:
    if args.manifest is not None:
        if not experiment.manifest.is_file():
            raise FileNotFoundError(experiment.manifest)
        print(f"[ARCTIC inputs] reuse manifest={experiment.manifest}", flush=True)
        return
    command = [
        str(args.python_bin),
        "script/build_arctic_infill_windows.py",
        "--source-root",
        str(args.arctic_root),
        "--sidecar-root",
        str(args.sidecar_root),
        "--output-root",
        str(experiment.input_root),
        "--manifest",
        str(experiment.manifest),
        "--window-size",
        str(args.window_size),
        "--max-windows-per-seq",
        str(args.max_windows_per_seq),
        "--selection",
        args.selection,
    ]
    for seq in args.seq or []:
        command.extend(("--seq", seq))
    if args.include_no_infill:
        command.append("--include-no-infill")
    if args.force:
        command.append("--overwrite")
    if args.dry_run:
        command.append("--dry-run")
    run_command(command)


def load_rows(manifest: Path) -> list[dict[str, Any]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    return list(payload.get("sequences", payload.get("windows", [])))


def worker_command(
    args: argparse.Namespace,
    experiment: Experiment,
    *,
    shard_count: int,
    shard_index: int,
) -> list[str]:
    command = [
        str(args.python_bin),
        "-m",
        "script.eval_metrics.run_arctic_regression_infill_model",
        "--manifest",
        str(experiment.manifest),
        "--ckpt-path",
        str(experiment.checkpoint),
        "--output-root",
        str(experiment.source_root),
        "--prediction-name",
        PREDICTION_NAME,
        "--device",
        "cuda",
        "--seed",
        str(args.seed),
        "--shard-count",
        str(shard_count),
        "--shard-index",
        str(shard_index),
    ]
    if args.force:
        command.append("--force")
    return command


def run_workers(
    args: argparse.Namespace,
    experiment: Experiment,
    gpus: list[Gpu],
) -> None:
    rows = load_rows(experiment.manifest)
    if not rows:
        raise ValueError(f"No eligible ARCTIC windows in {experiment.manifest}")
    gpus = gpus[: len(rows)]
    log_root = experiment.root / "logs"
    processes: list[tuple[subprocess.Popen[Any], Any, Path, Gpu, int]] = []
    try:
        for shard_index, gpu in enumerate(gpus):
            log_path = log_root / (
                f"arctic_regression_shard{shard_index:02d}-of-{len(gpus):02d}_"
                f"gpu{gpu.index}.log"
            )
            command = worker_command(
                args,
                experiment,
                shard_count=len(gpus),
                shard_index=shard_index,
            )
            print(
                f"[ARCTIC regression worker] shard={shard_index}/{len(gpus)} "
                f"gpu={gpu.selector} log={log_path}",
                flush=True,
            )
            if args.dry_run:
                print("  " + shlex.join(command), flush=True)
                continue
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("w", encoding="utf-8")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = gpu.selector
            process = subprocess.Popen(
                command,
                cwd=ROOT_DIR,
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            processes.append((process, log_file, log_path, gpu, shard_index))
        failures = []
        for process, log_file, log_path, gpu, shard_index in processes:
            return_code = process.wait()
            log_file.close()
            if return_code:
                tail = "\n".join(
                    log_path.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines()[-80:]
                )
                failures.append(
                    f"gpu={gpu.selector} shard={shard_index} exit={return_code} "
                    f"log={log_path}\n{tail}"
                )
            else:
                print(
                    f"[ARCTIC regression worker done] "
                    f"shard={shard_index}/{len(gpus)}",
                    flush=True,
                )
        if failures:
            raise RuntimeError(
                "ARCTIC regression workers failed:\n" + "\n".join(failures)
            )
    finally:
        for process, log_file, _, _, _ in processes:
            if not log_file.closed:
                log_file.close()
            if process.poll() is None:
                process.terminate()


def score(args: argparse.Namespace, experiment: Experiment) -> None:
    run_command(
        [
            str(args.python_bin),
            "-m",
            "script.eval_metrics.eval_arctic_regression_infill_metrics",
            "--manifest",
            str(experiment.manifest),
            "--source-run",
            str(experiment.source_run),
            "--prediction-name",
            PREDICTION_NAME,
            "--ckpt",
            str(experiment.checkpoint),
            "--mano-assets-root",
            str(args.mano_assets_root),
            "--out-json",
            str(experiment.metrics_json),
            "--out-md",
            str(experiment.metrics_md),
        ]
    )


def build_baseline_manifest(
    args: argparse.Namespace, experiment: Experiment
) -> None:
    command = [
        str(args.python_bin),
        "-m",
        "script.eval_metrics.build_arctic_baseline_manifest",
        "--source-manifest",
        str(experiment.manifest),
        "--source-run",
        str(experiment.source_run),
        "--output-root",
        str(experiment.baseline_root / "protocol"),
        "--out-manifest",
        str(experiment.baseline_manifest),
        "--mano-assets-root",
        str(args.mano_assets_root),
        "--image-root",
        str(args.image_root),
    ]
    if args.baseline_limit:
        command.extend(("--limit", str(args.baseline_limit)))
    run_command(command)


def baseline_rows(experiment: Experiment) -> list[dict[str, Any]]:
    return list(
        json.loads(experiment.baseline_manifest.read_text(encoding="utf-8"))[
            "sequences"
        ]
    )


def selected_worker_gpus(
    rows: list[dict[str, Any]], gpus: list[Gpu]
) -> list[Gpu]:
    return gpus[: min(len(rows), len(gpus))]


def force_arg(args: argparse.Namespace) -> list[str]:
    return ["--force"] if args.force else []


def decode_hamer_frontends(
    args: argparse.Namespace,
    experiment: Experiment,
    gpus: list[Gpu],
) -> None:
    rows = baseline_rows(experiment)
    workers = selected_worker_gpus(rows, gpus)
    commands = []
    for index, gpu in enumerate(workers):
        command = [
            str(args.handflow_python),
            "-m",
            "script.eval_metrics.decode_arctic_hamer_frontend",
            "--manifest",
            str(experiment.baseline_manifest),
            "--hamer-root",
            str(args.hamer_root),
            "--checkpoint",
            str(args.hamer_checkpoint),
            "--device",
            "cuda:0",
            "--shard-count",
            str(len(workers)),
            "--shard-index",
            str(index),
            *force_arg(args),
        ]
        commands.append((command, gpu))
    run_parallel(
        "hamer_decode",
        commands,
        experiment.baseline_root / "logs",
    )


def hawor_command(
    args: argparse.Namespace,
    experiment: Experiment,
    *,
    phase: str,
    device: str,
    shard_count: int = 1,
    shard_index: int = 0,
) -> list[str]:
    command = [
        str(args.hawor_python),
        "-m",
        "script.eval_metrics.eval_hawor_hot3d_infill_fair",
        "--manifest",
        str(experiment.baseline_manifest),
        "--output-root",
        str(experiment.hawor_root),
        "--hawor-root",
        str(args.hawor_repo),
        "--image-root",
        str(args.image_root),
        "--rgb-overlay-root",
        str(args.rgb_overlay_root),
        "--phase",
        phase,
        "--device",
        device,
        "--shard-count",
        str(shard_count),
        "--shard-index",
        str(shard_index),
    ]
    if args.force and phase in ("frontend", "infill"):
        command.append("--force")
    return command


def run_hawor(
    args: argparse.Namespace,
    experiment: Experiment,
    gpus: list[Gpu],
) -> Path:
    workers = selected_worker_gpus(baseline_rows(experiment), gpus)
    for phase in ("frontend", "infill"):
        commands = [
            (
                hawor_command(
                    args,
                    experiment,
                    phase=phase,
                    device="cuda:0",
                    shard_count=len(workers),
                    shard_index=index,
                ),
                gpu,
            )
            for index, gpu in enumerate(workers)
        ]
        run_parallel(
            f"hawor_{phase}",
            commands,
            experiment.baseline_root / "logs",
        )
    run_command(
        hawor_command(
            args,
            experiment,
            phase="score",
            device="cpu",
        )
    )
    # The scorer uses ``metrics.json`` only when its selected sequence count
    # equals the manifest's target_sequence_count.  Complete-sequence manifests
    # intentionally contain zero-target windows, which the scorer omits; those
    # runs therefore receive a deterministic ``metrics_all_test_<hash>.json``
    # name. Resolve the report by provenance instead of assuming one filename.
    manifest = experiment.baseline_manifest.resolve()
    selected_frames = int(
        json.loads(manifest.read_text(encoding="utf-8"))["selected_frames"]
    )
    candidates: list[Path] = []
    for path in experiment.hawor_root.glob("metrics*.json"):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            report_manifest = Path(str(report["manifest"])).resolve()
            report_frames = int(report["selection"]["selected_frames"])
        except (KeyError, OSError, ValueError, json.JSONDecodeError):
            continue
        if report_manifest == manifest and report_frames == selected_frames:
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(
            f"No HaWoR metrics report under {experiment.hawor_root} for "
            f"manifest={manifest} selected_frames={selected_frames}"
        )
    metrics = max(candidates, key=lambda path: path.stat().st_mtime_ns)
    print(f"[ARCTIC hawor] metrics={metrics}", flush=True)
    return metrics


def two_sided_groups(
    experiment: Experiment, gpus: list[Gpu]
) -> list[tuple[list[str], Gpu]]:
    rows = [
        row
        for row in baseline_rows(experiment)
        if any(
            segment["context"] == "two_sided"
            for segment in row["segments"]
        )
    ]
    workers = selected_worker_gpus(rows, gpus)
    groups = [[] for _ in workers]
    for index, row in enumerate(rows):
        groups[index % len(groups)].append(str(row["seq"]))
    return [
        (seqs, gpu)
        for seqs, gpu in zip(groups, workers)
        if seqs
    ]


def dyn_command(
    python: Path,
    script: str,
    common: list[str],
    seqs: list[str],
    args: argparse.Namespace,
) -> list[str]:
    return [
        str(python),
        script,
        *common,
        "--device",
        "cuda:0",
        "--seq",
        *seqs,
        *force_arg(args),
    ]


def run_dynhamr(
    args: argparse.Namespace,
    experiment: Experiment,
    gpus: list[Gpu],
) -> tuple[Path, Path]:
    groups = two_sided_groups(experiment, gpus)
    if not groups:
        raise ValueError("ARCTIC baseline manifest has no two-sided gaps")
    root = experiment.dynhamr_root
    hmp_inputs = root / "hmp_inputs"
    full_inputs = root / "full_inputs"
    hmp_predictions = root / "hmp_predictions"
    full_predictions = root / "full_predictions"
    full_work = root / "full_work"
    logs = experiment.baseline_root / "logs"

    hmp_prepare = [
        (
            dyn_command(
                args.handflow_python,
                "script/eval_metrics/prepare_dynhamr_hmp_infill.py",
                [
                    "--manifest",
                    str(experiment.baseline_manifest),
                    "--output-dir",
                    str(hmp_inputs),
                    "--hamer-root",
                    str(args.hamer_root),
                    "--hamer-checkpoint",
                    str(args.hamer_checkpoint),
                ],
                seqs,
                args,
            ),
            gpu,
        )
        for seqs, gpu in groups
    ]
    run_parallel("dynhamr_hmp_prepare", hmp_prepare, logs)

    full_prepare = [
        (
            dyn_command(
                args.handflow_python,
                "script/eval_metrics/prepare_dynhamr_full_infill.py",
                [
                    "--manifest",
                    str(experiment.baseline_manifest),
                    "--output-dir",
                    str(full_inputs),
                    "--hamer-root",
                    str(args.hamer_root),
                    "--hamer-checkpoint",
                    str(args.hamer_checkpoint),
                ],
                seqs,
                args,
            ),
            gpu,
        )
        for seqs, gpu in groups
    ]
    run_parallel("dynhamr_full_prepare", full_prepare, logs)

    hmp_infer = [
        (
            dyn_command(
                args.dynhamr_python,
                "script/eval_metrics/run_dynhamr_hmp_infill.py",
                [
                    "--dynhamr-root",
                    str(args.dynhamr_repo),
                    "--manifest",
                    str(experiment.baseline_manifest),
                    "--input-dir",
                    str(hmp_inputs),
                    "--output-dir",
                    str(hmp_predictions),
                    "--iterations",
                    str(args.hmp_iterations),
                ],
                seqs,
                args,
            ),
            gpu,
        )
        for seqs, gpu in groups
    ]
    run_parallel("dynhamr_hmp_infer", hmp_infer, logs)
    hmp_metrics = root / "hmp_metrics" / "metrics.json"
    run_command(
        [
            str(args.python_bin),
            "script/eval_metrics/score_dynhamr_hmp_infill.py",
            "--manifest",
            str(experiment.baseline_manifest),
            "--prediction-dir",
            str(hmp_predictions),
            "--output-dir",
            str(hmp_metrics.parent),
        ]
    )

    full_infer = [
        (
            dyn_command(
                args.dynhamr_python,
                "script/eval_metrics/run_dynhamr_full_infill.py",
                [
                    "--dynhamr-root",
                    str(args.dynhamr_repo),
                    "--manifest",
                    str(experiment.baseline_manifest),
                    "--input-dir",
                    str(full_inputs),
                    "--hmp-dir",
                    str(hmp_predictions),
                    "--output-dir",
                    str(full_predictions),
                    "--work-dir",
                    str(full_work),
                    "--root-iters",
                    str(args.dynhamr_root_iters),
                    "--smooth-iters",
                    str(args.dynhamr_smooth_iters),
                ],
                seqs,
                args,
            ),
            gpu,
        )
        for seqs, gpu in groups
    ]
    run_parallel("dynhamr_full_infer", full_infer, logs)
    full_metrics = root / "full_metrics" / "metrics.json"
    run_command(
        [
            str(args.python_bin),
            "script/eval_metrics/score_dynhamr_full_infill.py",
            "--manifest",
            str(experiment.baseline_manifest),
            "--prediction-dir",
            str(full_predictions),
            "--output-dir",
            str(full_metrics.parent),
            "--hmp-metrics",
            str(hmp_metrics),
        ]
    )
    return hmp_metrics, full_metrics


def compose_comparison(
    args: argparse.Namespace,
    experiment: Experiment,
    hawor_metrics: Path,
    hmp_metrics: Path,
    full_metrics: Path,
) -> None:
    run_command(
        [
            str(args.python_bin),
            "-m",
            "script.eval_metrics.make_arctic_allgap_infill_comparison",
            "--ours",
            str(experiment.metrics_json),
            "--hawor",
            str(hawor_metrics),
            "--hmp",
            str(hmp_metrics),
            "--dynhamr",
            str(full_metrics),
            "--out-json",
            str(experiment.comparison_json),
            "--out-md",
            str(experiment.comparison_md),
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--ckpt", type=Path)
    checkpoint.add_argument("--run-dir", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--arctic-root", type=Path, default=DEFAULT_ARCTIC_ROOT)
    parser.add_argument("--sidecar-root", type=Path, default=DEFAULT_SIDECAR_ROOT)
    parser.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--package-label", default="staging_yolo_sidecar")
    parser.add_argument("--window-size", type=int, default=120)
    parser.add_argument("--max-windows-per-seq", type=int, default=0)
    parser.add_argument(
        "--include-no-infill",
        action="store_true",
        help=(
            "Keep windows without gaps so a complete source sequence can be "
            "predicted and visualized. Benchmark runs should leave this unset."
        ),
    )
    parser.add_argument(
        "--selection",
        choices=("chronological", "most-infill"),
        default="chronological",
    )
    parser.add_argument("--seq", action="append")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--min-free-gpu-gib", type=float, default=12.0)
    parser.add_argument("--max-gpus", type=int, default=0)
    parser.add_argument("--python-bin", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--methods",
        default="regression,interpolation,hawor,dynhamr",
        help=(
            "Comma-separated methods. Default runs the complete comparison: "
            "regression, interpolation, HaWoR, and Dyn-HaMR."
        ),
    )
    parser.add_argument("--hawor-python", type=Path)
    parser.add_argument(
        "--handflow-python",
        type=Path,
        default=Path("/root/miniconda3/envs/handflow/bin/python"),
    )
    parser.add_argument(
        "--dynhamr-python",
        type=Path,
        default=Path("/root/miniconda3/envs/stablehand/bin/python"),
    )
    parser.add_argument("--hawor-repo", type=Path, default=DEFAULT_HAWOR_REPO)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument(
        "--hamer-checkpoint", type=Path, default=DEFAULT_HAMER_CHECKPOINT
    )
    parser.add_argument("--dynhamr-repo", type=Path, default=DEFAULT_DYNHAMR_REPO)
    parser.add_argument("--image-root", type=Path, default=Path("/"))
    parser.add_argument(
        "--rgb-overlay-root", type=Path, default=DEFAULT_RGB_OVERLAY
    )
    parser.add_argument(
        "--baseline-limit",
        type=int,
        default=0,
        help="Restrict external baselines for a smoke run; 0 uses all windows.",
    )
    parser.add_argument("--hmp-iterations", type=int, default=600)
    parser.add_argument("--dynhamr-root-iters", type=int, default=50)
    parser.add_argument("--dynhamr-smooth-iters", type=int, default=300)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Run external baselines on one window with HMP=2 and full "
            "outer iterations=1. Ours still uses/requires its normal cache."
        ),
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.window_size <= 0:
        parser.error("--window-size must be positive")
    if args.max_windows_per_seq < 0:
        parser.error("--max-windows-per-seq cannot be negative")
    if args.min_free_gpu_gib < 0 or args.max_gpus < 0:
        parser.error("GPU memory/count limits cannot be negative")
    if args.baseline_limit < 0:
        parser.error("--baseline-limit cannot be negative")
    if min(
        args.hmp_iterations,
        args.dynhamr_root_iters,
        args.dynhamr_smooth_iters,
    ) <= 0:
        parser.error("Dyn-HaMR iteration counts must be positive")
    methods = {
        value.strip().lower()
        for value in args.methods.replace(" ", ",").split(",")
        if value.strip()
    }
    unknown = methods - METHOD_CHOICES
    if not methods or unknown:
        parser.error(
            f"--methods must contain {sorted(METHOD_CHOICES)}; unknown={sorted(unknown)}"
        )
    args.methods = methods
    if args.smoke:
        args.baseline_limit = 1
        args.hmp_iterations = 2
        args.dynhamr_root_iters = 1
        args.dynhamr_smooth_iters = 1
    for name in (
        "arctic_root",
        "sidecar_root",
        "mano_assets_root",
        "output_root",
        "report_root",
        "python_bin",
        "handflow_python",
        "dynhamr_python",
        "hawor_repo",
        "hamer_root",
        "hamer_checkpoint",
        "dynhamr_repo",
        "image_root",
        "rgb_overlay_root",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.hawor_python = (
        args.hawor_python.expanduser().resolve()
        if args.hawor_python is not None
        else args.python_bin
    )
    for path in (
        args.python_bin,
        args.hawor_python,
        args.handflow_python,
        args.dynhamr_python,
        args.hawor_repo,
        args.hamer_root,
        args.hamer_checkpoint,
        args.dynhamr_repo,
        args.rgb_overlay_root,
    ):
        if not path.exists():
            parser.error(f"Required path does not exist: {path}")
    if args.run_dir is not None:
        args.run_dir = args.run_dir.expanduser().resolve()
    return args


def main() -> None:
    args = parse_args()
    experiment = experiment_from_args(args)
    build_windows(args, experiment)
    gpus = choose_gpus(args)
    if args.dry_run:
        if args.manifest is not None:
            run_workers(args, experiment, gpus)
        else:
            print(
                "[ARCTIC regression dry-run] window build and GPU selection are valid; "
                "inference/scoring skipped because dry-run does not write a manifest.",
                flush=True,
            )
        return
    run_workers(args, experiment, gpus)
    score(args, experiment)
    hawor_metrics = None
    hmp_metrics = None
    full_metrics = None
    external = args.methods & {"hawor", "dynhamr"}
    if external:
        build_baseline_manifest(args, experiment)
    if "dynhamr" in args.methods:
        decode_hamer_frontends(args, experiment, gpus)
    if "hawor" in args.methods:
        hawor_metrics = run_hawor(args, experiment, gpus)
    if "dynhamr" in args.methods:
        hmp_metrics, full_metrics = run_dynhamr(args, experiment, gpus)
    if all(value is not None for value in (hawor_metrics, hmp_metrics, full_metrics)):
        if args.baseline_limit:
            print(
                "[ARCTIC comparison] subset smoke complete; unified report is "
                "written only for full support (--baseline-limit 0).",
                flush=True,
            )
        else:
            compose_comparison(
                args,
                experiment,
                hawor_metrics,
                hmp_metrics,
                full_metrics,
            )
    print(f"metrics_json={experiment.metrics_json}", flush=True)
    print(f"metrics_markdown={experiment.metrics_md}", flush=True)
    if experiment.comparison_json.is_file():
        print(f"comparison_json={experiment.comparison_json}", flush=True)
        print(f"comparison_markdown={experiment.comparison_md}", flush=True)


if __name__ == "__main__":
    main()
