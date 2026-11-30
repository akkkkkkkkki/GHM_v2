#!/usr/bin/env python3
"""Run/reuse both all-gap protocols and write one Ours-vs-HaWoR report."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill"
)
DEFAULT_HAWOR_SHARED = DEFAULT_OUTPUT_ROOT / "hawor_shared_yolo_v1/metrics.json"
DEFAULT_HAWOR_GT = DEFAULT_OUTPUT_ROOT / "hawor_gt_bbox_allgap_v1/metrics.json"


@dataclass(frozen=True)
class Gpu:
    selector: str
    index: str
    uuid: str
    name: str
    free_gib: float
    total_gib: float


@dataclass(frozen=True)
class Worker:
    protocol: str
    shard_index: int
    shard_count: int
    gpu: Gpu | None
    device: str
    command: list[str]
    log_path: Path


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sanitize(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return cleaned[:180] or "allgap_comparison"


def command_environment(overrides: dict[str, str] | None = None) -> dict[str, str]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + environment["PYTHONPATH"]
        if environment.get("PYTHONPATH")
        else ""
    )
    if overrides:
        environment.update(overrides)
    return environment


def run(command: list[str], *, environment: dict[str, str] | None = None) -> None:
    print("[allgap-run] " + " ".join(command), flush=True)
    subprocess.run(
        command,
        cwd=ROOT,
        env=environment or command_environment(),
        check=True,
    )


def query_gpus() -> list[Gpu]:
    """Return GPUs exposed by CUDA_VISIBLE_DEVICES, in its declared order."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        rows = subprocess.check_output(command, text=True).splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Could not query GPUs with nvidia-smi") from error
    physical: list[Gpu] = []
    for line in rows:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            raise RuntimeError(f"Unexpected nvidia-smi row: {line!r}")
        index, uuid, name, free_mib, total_mib = parts
        physical.append(
            Gpu(
                selector=index,
                index=index,
                uuid=uuid,
                name=name,
                free_gib=float(free_mib) / 1024.0,
                total_gib=float(total_mib) / 1024.0,
            )
        )

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return physical
    tokens = [token.strip() for token in visible.split(",") if token.strip()]
    if not tokens or tokens == ["-1"]:
        return []
    exposed: list[Gpu] = []
    for token in tokens:
        matches = [
            gpu
            for gpu in physical
            if gpu.index == token or gpu.uuid == token or gpu.uuid.startswith(token)
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES entry {token!r} did not identify exactly one GPU"
            )
        gpu = matches[0]
        # Preserve the original selector so a UUID-based visibility list remains valid.
        exposed.append(
            Gpu(
                selector=token,
                index=gpu.index,
                uuid=gpu.uuid,
                name=gpu.name,
                free_gib=gpu.free_gib,
                total_gib=gpu.total_gib,
            )
        )
    return exposed


def choose_gpus(args: argparse.Namespace) -> list[Gpu]:
    visible = query_gpus()
    if args.gpus != "auto":
        requested = [value.strip() for value in args.gpus.split(",") if value.strip()]
        if not requested:
            raise ValueError("--gpus must be auto or a comma-separated GPU index/UUID list")
        chosen: list[Gpu] = []
        for token in requested:
            matches = [
                gpu
                for gpu in visible
                if token in (gpu.selector, gpu.index, gpu.uuid)
                or gpu.uuid.startswith(token)
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"Requested GPU {token!r} is not uniquely present in the visible set"
                )
            if matches[0] in chosen:
                raise ValueError(f"GPU {token!r} was selected more than once")
            chosen.append(matches[0])
    else:
        chosen = [gpu for gpu in visible if gpu.free_gib >= args.min_free_gpu_gib]
        # Prefer the emptiest devices while retaining physical-index order on ties.
        chosen.sort(key=lambda gpu: (-gpu.free_gib, int(gpu.index)))
    if args.max_gpus:
        chosen = chosen[: args.max_gpus]
    if not chosen:
        detail = ", ".join(
            f"gpu{gpu.index}={gpu.free_gib:.1f}GiB-free" for gpu in visible
        ) or "no CUDA device is visible"
        raise RuntimeError(
            "No GPU passed selection: "
            f"{detail}. Adjust CUDA_VISIBLE_DEVICES, --gpus, or --min-free-gpu-gib."
        )
    print(
        "[allgap-gpus] "
        + ", ".join(
            f"gpu{gpu.index}({gpu.free_gib:.1f}/{gpu.total_gib:.1f} GiB free)"
            for gpu in chosen
        ),
        flush=True,
    )
    return chosen


def resolve_checkpoint(args: argparse.Namespace) -> Path | None:
    if args.ckpt is not None:
        checkpoint = args.ckpt
    elif args.run_dir is not None:
        from script.eval_metrics.eval_hot3d_ckpt_infill import latest_checkpoint

        checkpoint = latest_checkpoint(args.run_dir)
    else:
        return None
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def last_batch_metric(output_root: Path, checkpoint: Path) -> Path:
    path = output_root / "last_batch.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = read_json(path)
    checkpoint_text = str(checkpoint.resolve())
    matches = [
        row
        for row in payload.get("results", [])
        if str(Path(row.get("checkpoint", "")).resolve()) == checkpoint_text
    ]
    if len(matches) != 1 or not matches[0].get("metrics"):
        raise RuntimeError(f"Could not resolve one metrics output for {checkpoint} in {path}")
    metrics = Path(matches[0]["metrics"]).resolve()
    if not metrics.is_file():
        raise FileNotFoundError(metrics)
    return metrics


def evaluator_command(
    args: argparse.Namespace,
    checkpoint: Path,
    observation_source: str,
    *,
    phase: str,
    device: str,
    shard_count: int = 1,
    shard_index: int = 0,
) -> list[str]:
    command = [
        str(args.python_bin),
        "-m",
        "script.eval_metrics.eval_hot3d_ckpt_infill_fair",
        "--observation-source",
        observation_source,
        "--ckpt",
        str(checkpoint),
        "--output-root",
        str(args.output_root),
        "--device",
        device,
        "--steps",
        str(args.steps),
        "--ddim-init",
        args.ddim_init,
        "--seeds",
        *(str(seed) for seed in args.seeds),
        "--phase",
        phase,
        "--shard-count",
        str(shard_count),
        "--shard-index",
        str(shard_index),
    ]
    if args.warm_start_timestep is not None:
        command.extend(["--warm-start-timestep", str(args.warm_start_timestep)])
    if args.force and phase == "infer":
        command.append("--force")
    return command


def score_ours(
    args: argparse.Namespace,
    checkpoint: Path,
    observation_source: str,
) -> Path:
    run(
        evaluator_command(
            args,
            checkpoint,
            observation_source,
            phase="score",
            device="cpu",
        )
    )
    metrics = last_batch_metric(args.output_root, checkpoint)
    actual = read_json(metrics).get("observation_source", "shared_yolo")
    if actual != observation_source:
        raise RuntimeError(
            f"Evaluator returned observation_source={actual!r}, expected {observation_source!r}"
        )
    return metrics


def allocate_gpus(protocols: list[str], gpus: list[Gpu]) -> dict[str, list[Gpu]]:
    if len(protocols) == 1:
        return {protocols[0]: gpus}
    if len(gpus) == 1:
        # The caller runs these two groups serially so they do not contend for one card.
        return {protocol: gpus for protocol in protocols}
    split = (len(gpus) + 1) // 2
    return {protocols[0]: gpus[:split], protocols[1]: gpus[split:]}


def worker_log_root(args: argparse.Namespace, checkpoint: Path) -> Path:
    run_name = checkpoint.parent.parent.name
    return args.output_root / "logs" / sanitize(f"{run_name}__{checkpoint.stem}")


def make_workers(
    args: argparse.Namespace,
    checkpoint: Path,
    allocations: dict[str, list[Gpu]],
) -> list[Worker]:
    log_root = worker_log_root(args, checkpoint)
    workers: list[Worker] = []
    for protocol, gpus in allocations.items():
        for shard_index, gpu in enumerate(gpus):
            log_path = log_root / (
                f"{protocol}_shard{shard_index:02d}-of-{len(gpus):02d}_gpu{gpu.index}.log"
            )
            workers.append(
                Worker(
                    protocol=protocol,
                    shard_index=shard_index,
                    shard_count=len(gpus),
                    gpu=gpu,
                    device="cuda:0",
                    command=evaluator_command(
                        args,
                        checkpoint,
                        protocol,
                        phase="infer",
                        device="cuda:0",
                        shard_count=len(gpus),
                        shard_index=shard_index,
                    ),
                    log_path=log_path,
                )
            )
    return workers


def make_serial_workers(
    args: argparse.Namespace,
    checkpoint: Path,
    protocols: list[str],
) -> list[list[Worker]]:
    log_root = worker_log_root(args, checkpoint)
    batches: list[list[Worker]] = []
    for protocol in protocols:
        log_path = log_root / f"{protocol}_shard00-of-01_{sanitize(args.device)}.log"
        batches.append(
            [
                Worker(
                    protocol=protocol,
                    shard_index=0,
                    shard_count=1,
                    gpu=None,
                    device=args.device,
                    command=evaluator_command(
                        args,
                        checkpoint,
                        protocol,
                        phase="infer",
                        device=args.device,
                    ),
                    log_path=log_path,
                )
            ]
        )
    return batches


def launch_workers(workers: list[Worker], *, dry_run: bool) -> None:
    if not workers:
        return
    for worker in workers:
        selector = worker.gpu.selector if worker.gpu is not None else "inherited"
        print(
            f"[allgap-worker] protocol={worker.protocol} "
            f"shard={worker.shard_index}/{worker.shard_count} "
            f"gpu={selector} log={worker.log_path}",
            flush=True,
        )
        if dry_run:
            print("  " + " ".join(worker.command), flush=True)
    if dry_run:
        return

    processes: list[tuple[Worker, subprocess.Popen[str]]] = []
    try:
        for worker in workers:
            worker.log_path.parent.mkdir(parents=True, exist_ok=True)
            overrides = (
                {"CUDA_VISIBLE_DEVICES": worker.gpu.selector}
                if worker.gpu is not None
                else None
            )
            with worker.log_path.open("w", encoding="utf-8") as output:
                process = subprocess.Popen(
                    worker.command,
                    cwd=ROOT,
                    env=command_environment(overrides),
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            processes.append((worker, process))
        failures: list[str] = []
        for worker, process in processes:
            returncode = process.wait()
            if returncode:
                tail = "\n".join(
                    worker.log_path.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines()[-80:]
                )
                failures.append(
                    f"{worker.protocol} shard={worker.shard_index} "
                    f"exit={returncode} log={worker.log_path}\n{tail}"
                )
            else:
                print(
                    f"[allgap-worker-done] protocol={worker.protocol} "
                    f"shard={worker.shard_index}/{worker.shard_count}",
                    flush=True,
                )
        if failures:
            raise RuntimeError("One or more evaluation shards failed:\n" + "\n".join(failures))
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()


def evaluate_missing_protocols(
    args: argparse.Namespace,
    checkpoint: Path,
    protocols: list[str],
) -> dict[str, Path]:
    if not protocols:
        return {}
    if args.device is not None:
        batches = make_serial_workers(args, checkpoint, protocols)
    else:
        gpus = choose_gpus(args)
        allocations = allocate_gpus(protocols, gpus)
        # With one GPU, run protocols serially. Otherwise their allocations are disjoint.
        batches = (
            [[worker] for worker in make_workers(args, checkpoint, allocations)]
            if len(gpus) == 1 and len(protocols) > 1
            else [make_workers(args, checkpoint, allocations)]
        )
    for workers in batches:
        launch_workers(workers, dry_run=args.dry_run)
    if args.dry_run:
        return {}
    return {
        protocol: score_ours(args, checkpoint, protocol) for protocol in protocols
    }


def maybe_refresh_hawor(args: argparse.Namespace) -> None:
    if not args.refresh_hawor_scores:
        return
    run(
        [
            str(args.python_bin),
            "-m",
            "script.eval_metrics.eval_hawor_hot3d_infill_fair",
            "--phase",
            "score",
            "--output-root",
            str(args.hawor_shared_metrics.parent),
        ]
    )
    run(
        [
            str(args.python_bin),
            "-m",
            "script.eval_metrics.eval_hawor_hot3d_infill_fair",
            "--phase",
            "score",
            "--manifest",
            str(
                args.output_root
                / "protocols/hot3d_test_right_gt_bbox_offimage_v1.json"
            ),
            "--output-root",
            str(args.hawor_gt_bbox_metrics.parent),
            "--legacy-prediction-root",
            str(args.hawor_gt_prediction_root),
        ]
    )


def report_name(checkpoint: Path | None, ours_shared: Path) -> str:
    if checkpoint is not None:
        run_name = checkpoint.parent.parent.name
        return sanitize(f"{run_name}__{checkpoint.stem}__allgap_dual_input")
    report = read_json(ours_shared)
    source = Path(str(report.get("checkpoint", ours_shared.stem)))
    return sanitize(f"{source.parent.parent.name}__{source.stem}__allgap_dual_input")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--ckpt", type=Path)
    checkpoint.add_argument("--run-dir", type=Path)
    parser.add_argument("--ours-shared-metrics", type=Path)
    parser.add_argument("--ours-gt-bbox-metrics", type=Path)
    parser.add_argument("--hawor-shared-metrics", type=Path, default=DEFAULT_HAWOR_SHARED)
    parser.add_argument("--hawor-gt-bbox-metrics", type=Path, default=DEFAULT_HAWOR_GT)
    parser.add_argument(
        "--hawor-gt-prediction-root",
        type=Path,
        default=ROOT / "outputs/hawor_infiller_extended_v7gt/run",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--report-name")
    parser.add_argument("--python-bin", type=Path, default=Path(sys.executable))
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument(
        "--gpus",
        default="auto",
        help=(
            "GPU physical indices/UUIDs to use, or auto (default). Selection is "
            "restricted by CUDA_VISIBLE_DEVICES."
        ),
    )
    devices.add_argument(
        "--device",
        help="Legacy serial mode on one device, for example cuda:0 or cpu.",
    )
    parser.add_argument(
        "--min-free-gpu-gib",
        type=float,
        default=12.0,
        help="In auto mode, require this much currently free memory (default: 12).",
    )
    parser.add_argument(
        "--max-gpus",
        type=int,
        default=0,
        help="Maximum selected GPUs; 0 uses every eligible visible GPU.",
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234, 2345, 3456])
    parser.add_argument("--ddim-init", choices=("noise", "regression"), default="noise")
    parser.add_argument("--warm-start-timestep", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print GPU allocation and shard commands without running inference.",
    )
    parser.add_argument(
        "--refresh-hawor-scores",
        action="store_true",
        help="Re-run CPU scoring of the fixed HaWoR caches before composing the report.",
    )
    args = parser.parse_args()
    if args.steps <= 0 or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--steps must be positive and --seeds must be unique")
    if args.min_free_gpu_gib < 0:
        parser.error("--min-free-gpu-gib must be non-negative")
    if args.max_gpus < 0:
        parser.error("--max-gpus must be non-negative")
    if args.ddim_init == "regression" and args.warm_start_timestep is None:
        parser.error("--ddim-init regression requires --warm-start-timestep")
    if args.ddim_init == "noise" and args.warm_start_timestep is not None:
        parser.error("--warm-start-timestep requires --ddim-init regression")
    if args.ckpt is None and args.run_dir is None and (
        args.ours_shared_metrics is None or args.ours_gt_bbox_metrics is None
    ):
        parser.error(
            "Provide --ckpt/--run-dir, or provide both existing Ours metrics files"
        )
    for key in (
        "output_root",
        "python_bin",
        "hawor_shared_metrics",
        "hawor_gt_bbox_metrics",
        "hawor_gt_prediction_root",
    ):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    for key in ("ours_shared_metrics", "ours_gt_bbox_metrics", "report_dir"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().resolve())
    return args


def main() -> None:
    args = parse_args()
    checkpoint = resolve_checkpoint(args)
    ours_shared = args.ours_shared_metrics
    ours_gt_bbox = args.ours_gt_bbox_metrics
    missing_protocols = []
    if ours_shared is None:
        missing_protocols.append("shared_yolo")
    if ours_gt_bbox is None:
        missing_protocols.append("gt_bbox")
    if missing_protocols:
        assert checkpoint is not None
        generated = evaluate_missing_protocols(args, checkpoint, missing_protocols)
        if args.dry_run:
            print("[allgap-dry-run] inference plan complete; scoring/report skipped", flush=True)
            return
        ours_shared = ours_shared or generated.get("shared_yolo")
        ours_gt_bbox = ours_gt_bbox or generated.get("gt_bbox")

    assert ours_shared is not None and ours_gt_bbox is not None

    maybe_refresh_hawor(args)
    inputs = (
        ours_shared,
        ours_gt_bbox,
        args.hawor_shared_metrics,
        args.hawor_gt_bbox_metrics,
    )
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)

    name = sanitize(args.report_name) if args.report_name else report_name(checkpoint, ours_shared)
    report_dir = args.report_dir or args.output_root / "comparisons" / name
    out_json = report_dir / "comparison.json"
    out_md = report_dir / "comparison.md"
    matched_json = report_dir / "shared_hawor_matched_support.json"
    run(
        [
            str(args.python_bin),
            "-m",
            "script.eval_metrics.make_hot3d_hawor_matched_support",
            "--ours-metrics",
            str(ours_shared),
            "--hawor-metrics",
            str(args.hawor_shared_metrics),
            "--out-json",
            str(matched_json),
        ]
    )
    run(
        [
            str(args.python_bin),
            "-m",
            "script.eval_metrics.make_hot3d_allgap_infill_comparison",
            "--ours-shared",
            str(ours_shared),
            "--ours-gt-bbox",
            str(ours_gt_bbox),
            "--hawor-shared",
            str(args.hawor_shared_metrics),
            "--hawor-gt-bbox",
            str(args.hawor_gt_bbox_metrics),
            "--shared-hawor-matched",
            str(matched_json),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )


if __name__ == "__main__":
    main()
