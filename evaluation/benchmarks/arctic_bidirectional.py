#!/usr/bin/env python3
"""ARCTIC diffusion infill unified entrypoint: model, metric, vis, status."""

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
GENMO_PYTHON = Path(
    os.environ.get("GENMO_PYTHON", "/root/miniconda3/envs/genmo/bin/python")
)
DEFAULT_CHECKPOINT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/runs/"
    "hot3d_filled_yolo_fixed_imgspan_prev_local_egodex_show3d_8gpu_b16_"
    "resume_epoch189_20260823_140934/checkpoints/"
    "epoch209-val_loss_total476.4788.ckpt"
)
DEFAULT_STAGE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "staging/arctic_abs40_min60_20260807"
)
DEFAULT_ARCTIC_ROOT = DEFAULT_STAGE_ROOT / "ego/arctic"
DEFAULT_SIDECAR_ROOT = DEFAULT_STAGE_ROOT / "hamer_yolo_h5/arctic"
DEFAULT_MANO_ROOT = ROOT_DIR / "assets/mano_v1_2"
DEFAULT_OUTPUT_ROOT = ROOT_DIR / "outputs/arctic_diffusion_inpaint"
DEFAULT_REPORT_ROOT = ROOT_DIR / "reports/arctic_diffusion_inpaint"
SOURCE_PREDICTION = "ours_diffusion_inpaint_all"
NO_POST_PREDICTION = "ours_diffusion_inpaint_c0_no_post"
BIDIRECTIONAL_PREDICTION = "ours_diffusion_inpaint_c0_bidirectional"


@dataclass(frozen=True)
class Gpu:
    selector: str
    index: str
    uuid: str
    name: str
    free_gib: float
    total_gib: float


@dataclass(frozen=True)
class Experiment:
    checkpoint: Path
    checkpoint_label: str
    steps: int
    seed: int
    arctic_root: Path
    sidecar_root: Path
    mano_root: Path
    window_size: int
    max_windows_per_seq: int
    selection: str
    outputs_root: Path
    reports_root: Path
    input_root: Path
    manifest: Path
    source_output_root: Path
    source_run: Path
    no_post_run: Path
    bidirectional_run: Path
    metric_json: Path
    metric_md: Path
    visualization_root: Path


def experiment_from_args(args: argparse.Namespace) -> Experiment:
    checkpoint = resolve_checkpoint(args)
    checkpoint_label = args.label or checkpoint.stem
    arctic_root = args.arctic_root.expanduser().resolve()
    sidecar_root = args.sidecar_root.expanduser().resolve()
    mano_root = args.mano_assets_root.expanduser().resolve()
    method = f"ddim{args.steps}_seed{args.seed}"
    package = args.package_label
    outputs_root = (
        args.output_root.expanduser().resolve() / package / checkpoint_label / method
    )
    reports_root = (
        args.report_root.expanduser().resolve() / package / checkpoint_label / method
    )
    input_root = outputs_root / "inputs"
    source_output_root = outputs_root / "diffusion_inpaint_source"
    return Experiment(
        checkpoint=checkpoint,
        checkpoint_label=checkpoint_label,
        steps=args.steps,
        seed=args.seed,
        arctic_root=arctic_root,
        sidecar_root=sidecar_root,
        mano_root=mano_root,
        window_size=args.window_size,
        max_windows_per_seq=args.max_windows_per_seq,
        selection=args.selection,
        outputs_root=outputs_root,
        reports_root=reports_root,
        input_root=input_root,
        manifest=input_root / "test_manifest.json",
        source_output_root=source_output_root,
        source_run=source_output_root / "run",
        no_post_run=outputs_root / "c0_missing_only/run",
        bidirectional_run=outputs_root / "c0_bidirectional/run",
        metric_json=reports_root / "arctic_direct_infill_hybrid_metrics.json",
        metric_md=reports_root / "arctic_direct_infill_hybrid_metrics.md",
        visualization_root=(
            ROOT_DIR
            / "visualizations/arctic_direct_infill_hybrid"
            / package
            / checkpoint_label
            / method
        ),
    )


def resolve_checkpoint(args: argparse.Namespace) -> Path:
    if args.ckpt is not None:
        checkpoint = args.ckpt
    elif args.run_dir is not None:
        from script.eval_metrics.eval_hot3d_ckpt_infill import latest_checkpoint

        checkpoint = latest_checkpoint(args.run_dir.expanduser().resolve())
    else:
        checkpoint = Path(os.environ.get("OURS_CKPT", DEFAULT_CHECKPOINT))
    return checkpoint.expanduser().resolve()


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
            if token in (gpu.index, gpu.uuid) or gpu.uuid.startswith(token)
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES entry {token!r} did not identify exactly one GPU"
            )
        gpu = matches[0]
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
    if args.gpus == "auto":
        chosen = [gpu for gpu in visible if gpu.free_gib >= args.min_free_gpu_gib]
        chosen.sort(key=lambda gpu: (-gpu.free_gib, int(gpu.index)))
    else:
        requested = [value.strip() for value in args.gpus.split(",") if value.strip()]
        if not requested:
            raise ValueError(
                "--gpus must be auto or a comma-separated GPU index/UUID list"
            )
        chosen = []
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
    if args.max_gpus:
        chosen = chosen[: args.max_gpus]
    if not chosen:
        detail = (
            ", ".join(f"gpu{gpu.index}={gpu.free_gib:.1f}GiB-free" for gpu in visible)
            or "no CUDA device is visible"
        )
        raise RuntimeError(
            "No GPU passed selection: "
            f"{detail}. Adjust CUDA_VISIBLE_DEVICES, --gpus, or --min-free-gpu-gib."
        )
    print(
        "[ARCTIC gpus] "
        + ", ".join(
            f"gpu{gpu.index}({gpu.free_gib:.1f}/{gpu.total_gib:.1f} GiB free)"
            for gpu in chosen
        ),
        flush=True,
    )
    return chosen


def run_command(command: list[str]) -> None:
    print(f"[run] {shlex.join(command)}", flush=True)
    subprocess.run(command, cwd=ROOT_DIR, check=True)


def _load_rows(experiment: Experiment) -> list[dict[str, Any]]:
    if not experiment.manifest.is_file():
        return []
    payload = json.loads(experiment.manifest.read_text(encoding="utf-8"))
    return list(payload.get("sequences", payload.get("windows", [])))


def _case_id(row: dict[str, Any]) -> str:
    return str(row["case_id"])


def _case_directory(case_id: str) -> str:
    return case_id if case_id.startswith("seq_") else f"seq_{case_id}"


def _prediction_dir(
    run: Path,
    case_id: str,
    prediction_name: str,
) -> Path:
    return (
        run / "arctic/test" / _case_directory(case_id) / "predictions" / prediction_name
    )


def _prediction_count(
    rows: list[dict[str, Any]],
    run: Path,
    prediction_name: str,
) -> int:
    return sum(
        (
            _prediction_dir(run, _case_id(row), prediction_name) / "predict_output.pt"
        ).is_file()
        for row in rows
    )


def _build_windows(
    args: argparse.Namespace,
    experiment: Experiment,
) -> None:
    command = [
        str(GENMO_PYTHON),
        "script/build_arctic_infill_windows.py",
        "--source-root",
        str(experiment.arctic_root),
        "--sidecar-root",
        str(experiment.sidecar_root),
        "--output-root",
        str(experiment.input_root),
        "--split",
        "test",
        "--window-size",
        str(experiment.window_size),
        "--max-windows-per-seq",
        str(experiment.max_windows_per_seq),
        "--selection",
        experiment.selection,
        "--manifest",
        str(experiment.manifest),
    ]
    if getattr(args, "seq", None):
        command.extend(("--seq", ",".join(args.seq)))
    if getattr(args, "force", False):
        command.append("--overwrite")
    if getattr(args, "dry_run", False):
        command.append("--dry-run")
    run_command(command)


def _run_source_shards(
    args: argparse.Namespace,
    experiment: Experiment,
) -> None:
    gpus = choose_gpus(args)
    num_cases = len(_load_rows(experiment))
    if num_cases == 0:
        raise ValueError(f"No eligible ARCTIC windows in {experiment.manifest}")
    gpus = gpus[:num_cases]
    log_root = experiment.outputs_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    processes: list[tuple[subprocess.Popen[Any], Any, Path, str]] = []
    for shard_index, gpu in enumerate(gpus):
        log_path = log_root / f"arctic_inpaint_shard{shard_index}_gpu{gpu.index}.log"
        command = [
            str(GENMO_PYTHON),
            "script/eval_metrics/run_arctic_diffusion_inpaint_model.py",
            "--manifest",
            str(experiment.manifest),
            "--ckpt-path",
            str(experiment.checkpoint),
            "--output-root",
            str(experiment.source_output_root),
            "--prediction-name",
            SOURCE_PREDICTION,
            "--diffusion-steps",
            str(experiment.steps),
            "--seed",
            str(experiment.seed),
            "--device",
            "cuda",
            "--shard-count",
            str(len(gpus)),
            "--shard-index",
            str(shard_index),
        ]
        if args.force:
            command.append("--force")
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = gpu.selector
        log_file = log_path.open("w", encoding="utf-8")
        print(
            f"[ARCTIC model] shard={shard_index}/{len(gpus)} "
            f"gpu={gpu.selector} log={log_path}",
            flush=True,
        )
        process = subprocess.Popen(
            command,
            cwd=ROOT_DIR,
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        processes.append((process, log_file, log_path, gpu.selector))

    failures: list[str] = []
    for process, log_file, log_path, gpu in processes:
        return_code = process.wait()
        log_file.close()
        if return_code:
            failures.append(f"gpu={gpu} returncode={return_code} log={log_path}")
    if failures:
        raise RuntimeError("ARCTIC diffusion shards failed: " + "; ".join(failures))


def _build_no_post(
    args: argparse.Namespace,
    experiment: Experiment,
) -> None:
    command = [
        str(GENMO_PYTHON),
        "script/eval_metrics/build_hot3d_c0_infill_no_post.py",
        "--manifest",
        str(experiment.manifest),
        "--dataset",
        "arctic",
        "--split",
        "test",
        "--case-field",
        "case_id",
        "--source-run",
        str(experiment.source_run),
        "--source-prediction-name",
        SOURCE_PREDICTION,
        "--output-run",
        str(experiment.no_post_run),
        "--output-prediction-name",
        NO_POST_PREDICTION,
        "--mano-assets-root",
        str(experiment.mano_root),
    ]
    if args.force:
        command.append("--force")
    run_command(command)


def run_model(args: argparse.Namespace, experiment: Experiment) -> None:
    if not experiment.checkpoint.is_file():
        raise FileNotFoundError(experiment.checkpoint)
    for path in (
        experiment.arctic_root / "test",
        experiment.sidecar_root / "test",
        experiment.mano_root,
    ):
        if not path.is_dir():
            raise FileNotFoundError(path)
    _build_windows(args, experiment)
    if getattr(args, "dry_run", False):
        gpus = choose_gpus(args)
        print(
            "[ARCTIC dry-run] would run model shards on "
            + ",".join(gpu.selector for gpu in gpus)
            + ", then build bidirectional C0 and score direct/infill/hybrid.",
            flush=True,
        )
        return
    _run_source_shards(args, experiment)
    _build_no_post(args, experiment)


def _require_model_cache(experiment: Experiment) -> list[dict[str, Any]]:
    rows = _load_rows(experiment)
    if not rows:
        raise FileNotFoundError(
            f"No ARCTIC manifest at {experiment.manifest}; run model first"
        )
    missing_source = [
        _case_id(row)
        for row in rows
        if not (
            _prediction_dir(experiment.source_run, _case_id(row), SOURCE_PREDICTION)
            / "predict_output.pt"
        ).is_file()
    ]
    missing_no_post = [
        _case_id(row)
        for row in rows
        if not (
            _prediction_dir(experiment.no_post_run, _case_id(row), NO_POST_PREDICTION)
            / "predict_output.pt"
        ).is_file()
    ]
    if missing_source or missing_no_post:
        raise RuntimeError(
            "Incomplete ARCTIC model cache: "
            f"source missing={len(missing_source)}, "
            f"no-post missing={len(missing_no_post)}"
        )
    return rows


def run_metric(args: argparse.Namespace, experiment: Experiment) -> None:
    _require_model_cache(experiment)
    command = [
        str(GENMO_PYTHON),
        "script/eval_metrics/build_hot3d_c0_infill_bidirectional.py",
        "--manifest",
        str(experiment.manifest),
        "--dataset",
        "arctic",
        "--split",
        "test",
        "--case-field",
        "case_id",
        "--source-run",
        str(experiment.source_run),
        "--source-prediction-name",
        SOURCE_PREDICTION,
        "--no-post-run",
        str(experiment.no_post_run),
        "--no-post-prediction-name",
        NO_POST_PREDICTION,
        "--output-run",
        str(experiment.bidirectional_run),
        "--output-prediction-name",
        BIDIRECTIONAL_PREDICTION,
        "--mano-assets-root",
        str(experiment.mano_root),
        "--blend-curve",
        args.blend_curve,
    ]
    if args.force:
        command.append("--force")
    run_command(command)
    run_command(
        [
            str(GENMO_PYTHON),
            "script/eval_metrics/eval_sequence_hybrid_metrics.py",
            "--manifest",
            str(experiment.manifest),
            "--source-run",
            str(experiment.source_run),
            "--source-prediction-name",
            SOURCE_PREDICTION,
            "--infill-run",
            str(experiment.bidirectional_run),
            "--infill-prediction-name",
            BIDIRECTIONAL_PREDICTION,
            "--dataset",
            "arctic",
            "--split",
            "test",
            "--case-field",
            "case_id",
            "--mano-assets-root",
            str(experiment.mano_root),
            "--require-reference-visibility",
            "--out-json",
            str(experiment.metric_json),
            "--out-md",
            str(experiment.metric_md),
        ]
    )


def _selected_rows(
    rows: list[dict[str, Any]],
    values: list[str],
) -> list[dict[str, Any]]:
    requested = set(values)
    selected = [
        row
        for row in rows
        if _case_id(row) in requested
        or str(row.get("seq")) in requested
        or _case_id(row).removeprefix("seq_") in requested
    ]
    if not selected:
        raise KeyError(f"No ARCTIC cases/sequences match {values}")
    return selected


def run_visualization(
    args: argparse.Namespace,
    experiment: Experiment,
) -> None:
    rows = _selected_rows(_require_model_cache(experiment), args.seq)
    missing = [
        _case_id(row)
        for row in rows
        if not (
            _prediction_dir(
                experiment.bidirectional_run,
                _case_id(row),
                BIDIRECTIONAL_PREDICTION,
            )
            / "predict_output.pt"
        ).is_file()
    ]
    if missing:
        raise RuntimeError(
            f"Bidirectional cache missing for {missing}; run metric first"
        )
    for row in rows:
        case_id = _case_id(row)
        source_dir = _prediction_dir(
            experiment.source_run,
            case_id,
            SOURCE_PREDICTION,
        )
        infill_dir = _prediction_dir(
            experiment.bidirectional_run,
            case_id,
            BIDIRECTIONAL_PREDICTION,
        )
        out_dir = experiment.visualization_root / _case_directory(case_id)
        run_command(
            [
                str(GENMO_PYTHON),
                "script/visualize_arctic_infill_world.py",
                "--source-data-dir",
                str(source_dir),
                "--infill-data-dir",
                str(infill_dir),
                "--out-dir",
                str(out_dir),
                "--mano-assets-root",
                str(experiment.mano_root),
                "--fps",
                str(args.fps),
                "--max-frames",
                str(args.max_frames),
                "--filename",
                "arctic_direct_infill_hybrid_world.mp4",
            ]
        )


def show_status(experiment: Experiment) -> None:
    rows = _load_rows(experiment)
    total = len(rows)
    source = _prediction_count(rows, experiment.source_run, SOURCE_PREDICTION)
    no_post = _prediction_count(rows, experiment.no_post_run, NO_POST_PREDICTION)
    bidirectional = _prediction_count(
        rows,
        experiment.bidirectional_run,
        BIDIRECTIONAL_PREDICTION,
    )
    print(f"checkpoint: {experiment.checkpoint}")
    print(f"experiment: {experiment.outputs_root}")
    print(
        f"manifest: {'ready' if experiment.manifest.is_file() else 'missing'} "
        f"({total} windows)"
    )
    print(f"model source cache: {source}/{total}")
    print(f"model no-post cache: {no_post}/{total}")
    print(f"bidirectional cache: {bidirectional}/{total}")
    print(
        f"hybrid metric: {'ready' if experiment.metric_json.is_file() else 'missing'}"
    )
    print(f"hybrid report: {'ready' if experiment.metric_md.is_file() else 'missing'}")
    if not experiment.manifest.is_file() or source < total or no_post < total:
        print("next: model")
    elif bidirectional < total or not experiment.metric_json.is_file():
        print("next: metric")
    else:
        print("next: vis --seq <source-seq-or-case-id>, or inspect the report")


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument(
        "--ckpt",
        type=Path,
    )
    checkpoint.add_argument("--run-dir", type=Path)
    parser.add_argument("--label", default=os.environ.get("CKPT_LABEL"))
    parser.add_argument(
        "--steps",
        type=int,
        default=int(os.environ.get("DIFFUSION_STEPS", "10")),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("DIFFUSION_SEED", "1234")),
    )
    parser.add_argument(
        "--arctic-root",
        type=Path,
        default=Path(os.environ.get("ARCTIC_ROOT", DEFAULT_ARCTIC_ROOT)),
    )
    parser.add_argument(
        "--sidecar-root",
        type=Path,
        default=Path(os.environ.get("VISUAL_SIDECAR_ROOT", DEFAULT_SIDECAR_ROOT)),
        help="ARCTIC dataset sidecar root containing test/, not its parent.",
    )
    parser.add_argument(
        "--mano-assets-root",
        type=Path,
        default=Path(os.environ.get("MANO_ASSETS_ROOT", DEFAULT_MANO_ROOT)),
    )
    parser.add_argument(
        "--package-label",
        default=os.environ.get("ARCTIC_PACKAGE_LABEL", "staging_yolo_sidecar"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("ARCTIC_INFILL_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT)),
    )
    parser.add_argument(
        "--report-root",
        type=Path,
        default=Path(os.environ.get("ARCTIC_INFILL_REPORT_ROOT", DEFAULT_REPORT_ROOT)),
    )
    parser.add_argument("--window-size", type=int, default=120)
    parser.add_argument("--max-windows-per-seq", type=int, default=0)
    parser.add_argument(
        "--selection",
        choices=("chronological", "most-infill"),
        default="chronological",
    )


def add_model_arguments(parser: argparse.ArgumentParser, *, default_gpus: str) -> None:
    parser.add_argument(
        "--gpus",
        default=default_gpus,
        help=(
            "GPU physical indices/UUIDs to use, or auto. Selection is restricted "
            "by CUDA_VISIBLE_DEVICES."
        ),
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
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, preview windows/GPU allocation, and do not write outputs.",
    )


def add_metric_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--blend-curve",
        choices=("linear", "smoothstep"),
        default="smoothstep",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "bash script/run_arctic_allgap_infill_comparison.sh --ckpt /path/to/model.ckpt --gpus auto\n"
            "./script/arctic_infill model --gpus 0,1,2,3,4,5,6,7\n"
            "./script/arctic_infill metric\n"
            "./script/arctic_infill vis --seq 0\n"
            "./script/arctic_infill status"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser("status")
    add_common_arguments(status_parser)

    model_parser = subparsers.add_parser("model")
    add_common_arguments(model_parser)
    add_model_arguments(model_parser, default_gpus="0")

    metric_parser = subparsers.add_parser("metric")
    add_common_arguments(metric_parser)
    add_metric_arguments(metric_parser)
    metric_parser.add_argument("--force", action="store_true")

    all_parser = subparsers.add_parser(
        "all",
        help="Build all eligible windows, run sharded infill, and write metrics.",
    )
    add_common_arguments(all_parser)
    add_model_arguments(all_parser, default_gpus="auto")
    add_metric_arguments(all_parser)

    vis_parser = subparsers.add_parser("vis")
    add_common_arguments(vis_parser)
    vis_parser.add_argument("--seq", nargs="+", required=True)
    vis_parser.add_argument("--fps", type=float, default=30.0)
    vis_parser.add_argument("--max-frames", type=int, default=0)

    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.window_size <= 0:
        parser.error("--window-size must be positive")
    if args.max_windows_per_seq < 0:
        parser.error("--max-windows-per-seq cannot be negative")
    if hasattr(args, "min_free_gpu_gib") and args.min_free_gpu_gib < 0:
        parser.error("--min-free-gpu-gib cannot be negative")
    if hasattr(args, "max_gpus") and args.max_gpus < 0:
        parser.error("--max-gpus cannot be negative")
    if hasattr(args, "fps") and args.fps <= 0:
        parser.error("--fps must be positive")
    if hasattr(args, "max_frames") and args.max_frames < 0:
        parser.error("--max-frames cannot be negative")

    experiment = experiment_from_args(args)
    if args.command == "status":
        show_status(experiment)
    elif args.command == "model":
        run_model(args, experiment)
    elif args.command == "metric":
        run_metric(args, experiment)
    elif args.command == "vis":
        run_visualization(args, experiment)
    elif args.command == "all":
        run_model(args, experiment)
        if not args.dry_run:
            run_metric(args, experiment)
            print(f"metrics_json={experiment.metric_json}", flush=True)
            print(f"metrics_markdown={experiment.metric_md}", flush=True)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
