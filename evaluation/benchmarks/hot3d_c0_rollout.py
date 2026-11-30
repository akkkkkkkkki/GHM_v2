#!/usr/bin/env python3
"""Standalone full-HOT3D C0-rollout inference, metrics, and selected visualization.

The public ``model`` command is intentionally metric-first: it materializes every
selected HOT3D test sequence, runs regression plus the requested DDIM variants on
sharded GPUs, and then writes C0-only JSON/Markdown reports.  Rendering is a
separate ``vis`` command and never runs as part of ``model``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

GENMO_PYTHON = Path(
    os.environ.get("GENMO_PYTHON", "/root/miniconda3/envs/genmo/bin/python")
)
DEFAULT_HOT3D_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/"
    "hot3d"
)
DEFAULT_VISUAL_SIDECAR_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "hamer_yolo_h5_hot3d_gt_bipartite_reassigned_v2"
)
DEFAULT_RGB_ROOT = Path("/inspire/dataset/mano-hand/rgb")
DEFAULT_OUTPUT_BASE = ROOT_DIR.parent / "outputs/hot3d_c0_rollout"
DEFAULT_MODES = "regression,ddim1,ddim2,ddim5"
MATERIALIZATION_VERSION = 1

C0_GEOMETRY_METRICS = (
    ("MPVPE abs (mm)", "mpvpe_abs_mm", False),
    ("MPVPE root (mm)", "mpvpe_root_relative_mm", False),
    ("MPJPE abs (mm)", "mpjpe_abs_mm", False),
    ("MPJPE root (mm)", "mpjpe_root_relative_mm", False),
    ("PA-MPJPE (mm)", "pa_mpjpe_mm", False),
    ("W-MPJPE (mm)", "w_mpjpe_mm", False),
    ("WA-MPJPE (mm)", "wa_mpjpe_mm", False),
    ("Cam RTE (%)", "cam_rte_percent", False),
    ("Accel. (m/s^2)", "cam_accel_error_mps2", False),
    ("PA-AUC", "pa_joint_auc_0_50", True),
)
C0_ROOT_METRICS = (
    ("C0 translation (mm)", "rollout_transl_l2_mm", False),
    (
        "C0 global orientation (deg)",
        "rollout_global_orient_geodesic_deg",
        False,
    ),
)
C0_METRICS = (*C0_GEOMETRY_METRICS, *C0_ROOT_METRICS)


@dataclass(frozen=True)
class Experiment:
    checkpoint: Path
    checkpoint_label: str
    run_label: str
    hot3d_root: Path
    visual_sidecar_root: Path
    output_root: Path
    eval_root: Path
    metrics_root: Path
    logs_root: Path
    manifest: Path


def sanitize_label(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("._")
    return cleaned or "checkpoint"


def checkpoint_run_label(checkpoint: Path) -> str:
    if checkpoint.parent.name == "checkpoints":
        return sanitize_label(checkpoint.parent.parent.name)
    return sanitize_label(checkpoint.parent.name)


def require_checkpoint(args: argparse.Namespace) -> Path:
    if args.ckpt is None:
        raise SystemExit(
            "Checkpoint is missing. First run: export OURS_CKPT=/path/to/model.ckpt"
        )
    return args.ckpt.expanduser().resolve()


def experiment_from_args(args: argparse.Namespace) -> Experiment:
    checkpoint = require_checkpoint(args)
    run_label = checkpoint_run_label(checkpoint)
    checkpoint_label = sanitize_label(args.label or checkpoint.stem)
    output_root = (
        args.out_root.expanduser().resolve()
        if args.out_root is not None
        else (DEFAULT_OUTPUT_BASE / run_label / checkpoint_label).resolve()
    )
    return Experiment(
        checkpoint=checkpoint,
        checkpoint_label=checkpoint_label,
        run_label=run_label,
        hot3d_root=args.hot3d_root.expanduser().resolve(),
        visual_sidecar_root=args.visual_sidecar_root.expanduser().resolve(),
        output_root=output_root,
        eval_root=output_root / "test",
        metrics_root=output_root / "metrics",
        logs_root=output_root / "logs",
        manifest=output_root / "full_test_manifest.json",
    )


def split_values(values: str | Sequence[str] | None) -> list[str]:
    if values is None:
        return []
    raw_values = [values] if isinstance(values, str) else list(values)
    result: list[str] = []
    for raw in raw_values:
        result.extend(part for part in re.split(r"[\s,]+", str(raw).strip()) if part)
    return result


def parse_modes(values: str | Sequence[str]) -> list[str]:
    modes: list[str] = []
    for raw in split_values(values):
        token = raw.lower().replace("-", "")
        if token in {"regression", "reg", "direct"}:
            mode = "regression"
        else:
            match = re.fullmatch(r"ddim([1-9][0-9]*)", token)
            if match is None:
                raise ValueError(
                    f"Invalid mode {raw!r}; use regression or ddim<positive steps>"
                )
            mode = f"ddim{int(match.group(1))}"
        if mode in modes:
            raise ValueError(f"Duplicate mode: {mode}")
        modes.append(mode)
    if not modes:
        raise ValueError("At least one inference mode is required")
    return modes


def mode_cache_name(mode: str) -> str:
    return "regression_direct" if mode == "regression" else mode


def mode_label(mode: str) -> str:
    return "Regression" if mode == "regression" else f"DDIM-{mode[4:]}"


def seq_sort_key(value: str | Path) -> tuple[int, str]:
    name = Path(value).stem.removeprefix("seq_")
    return (int(name), name) if name.isdigit() else (10**12, name)


def normalize_seq(value: str) -> str:
    seq = Path(str(value)).stem.removeprefix("seq_")
    if not seq.isdigit():
        raise ValueError(f"Invalid HOT3D sequence ID: {value!r}")
    return str(int(seq))


def discover_sequences(
    hot3d_root: Path,
    requested: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[str]:
    test_root = hot3d_root / "test"
    if not test_root.is_dir():
        raise FileNotFoundError(test_root)
    if requested:
        seqs = []
        for value in split_values(requested):
            seq = normalize_seq(value)
            if seq not in seqs:
                seqs.append(seq)
        missing = [seq for seq in seqs if not (test_root / f"seq_{seq}.h5").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing HOT3D test H5 sequences: {missing}")
    else:
        seqs = [path.stem.removeprefix("seq_") for path in test_root.glob("seq_*.h5")]
        seqs.sort(key=seq_sort_key)
        if not seqs:
            raise FileNotFoundError(f"No seq_*.h5 files under {test_root}")
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        seqs = seqs[:limit]
    return seqs


def parse_gpus(value: str | Sequence[str]) -> list[str]:
    gpus = split_values(value)
    if not gpus:
        raise ValueError("At least one GPU is required")
    if len(set(gpus)) != len(gpus):
        raise ValueError(f"Duplicate GPU IDs: {gpus}")
    return gpus


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def materialization_current(
    source_dir: Path,
    h5_path: Path,
    sidecar_path: Path,
) -> bool:
    sample_path = source_dir / "sample.pt"
    info_path = source_dir / "input_sample.info.json"
    meta_path = source_dir / "materialization_meta.json"
    if not all(path.is_file() for path in (sample_path, info_path, meta_path)):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return (
        meta.get("materialization_version") == MATERIALIZATION_VERSION
        and meta.get("source_h5") == file_identity(h5_path)
        and meta.get("visual_sidecar") == file_identity(sidecar_path)
    )


def materialize_sequence(
    experiment: Experiment,
    seq: str,
    *,
    seed: int,
    force: bool,
) -> dict[str, str]:
    # Heavy project imports stay inside task functions so --help/status remain fast.
    import torch

    from dataset.hand_dataset import load_data
    from demo.common import save_json, tensor_to_python
    from script.demo import apply_visual_sidecar, resolve_visual_sidecar
    from script.eval_metrics.materialize_reconstruction_samples import materialize_text

    h5_path = experiment.hot3d_root / "test" / f"seq_{seq}.h5"
    seq_dir = experiment.eval_root / f"seq_{seq}"
    source_dir = seq_dir / ".work" / "source"
    source_dir.mkdir(parents=True, exist_ok=True)

    sample = load_data(h5_path)
    sidecar_path = resolve_visual_sidecar(
        experiment.visual_sidecar_root,
        h5_path,
        sample,
    ).resolve()
    if not force and materialization_current(source_dir, h5_path, sidecar_path):
        return {
            "seq": seq,
            "h5_path": str(h5_path.resolve()),
            "sidecar_path": str(sidecar_path),
            "source_dir": str(source_dir.resolve()),
        }

    apply_visual_sidecar(sample, sidecar_path)
    text, text_source, text_option_index = materialize_text(sample, None)
    sample["mode"] = "reconstruction"
    torch.save(sample, source_dir / "sample.pt")
    save_json(
        source_dir / "input_sample.info.json",
        {
            "sample_path": str(h5_path.resolve()),
            "visual_sidecar": str(sidecar_path),
            "visual_condition_source": sample.get("visual_condition_source"),
            "length": int(sample["length"]),
            "mode": "reconstruction",
            "disable_kp2d": False,
            "disable_camera_motion": False,
            "seed": seed,
            "config_name": "config",
            "exp": None,
            "text_source": text_source,
            "text": text or None,
            "text_option_index": (
                text_option_index if text_source == "sample_embed" else None
            ),
            "meta": tensor_to_python(sample.get("meta", {})),
            "keys": sorted(sample.keys()),
        },
    )
    write_json(
        source_dir / "materialization_meta.json",
        {
            "materialization_version": MATERIALIZATION_VERSION,
            "source_h5": file_identity(h5_path),
            "visual_sidecar": file_identity(sidecar_path),
        },
    )
    return {
        "seq": seq,
        "h5_path": str(h5_path.resolve()),
        "sidecar_path": str(sidecar_path),
        "source_dir": str(source_dir.resolve()),
    }


def build_manifest(
    experiment: Experiment,
    rows: Sequence[dict[str, str]],
    modes: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    return {
        "kind": "hot3d-full-c0-rollout-evaluation",
        "schema_version": 1,
        "checkpoint": str(experiment.checkpoint),
        "checkpoint_identity": (
            file_identity(experiment.checkpoint)
            if experiment.checkpoint.is_file()
            else {"path": str(experiment.checkpoint)}
        ),
        "hot3d_root": str(experiment.hot3d_root),
        "visual_sidecar_root": str(experiment.visual_sidecar_root),
        "split": "test",
        "seed": seed,
        "modes": list(modes),
        "num_sequences": len(rows),
        "sequences": list(rows),
    }


def load_manifest(experiment: Experiment) -> dict[str, Any]:
    if not experiment.manifest.is_file():
        raise SystemExit(
            f"Model manifest is missing: {experiment.manifest}. Run model first."
        )
    manifest = json.loads(experiment.manifest.read_text(encoding="utf-8"))
    cached_checkpoint = Path(str(manifest.get("checkpoint", ""))).resolve()
    if cached_checkpoint != experiment.checkpoint:
        raise SystemExit(
            f"Manifest checkpoint mismatch: {cached_checkpoint} != {experiment.checkpoint}"
        )
    return manifest


def command_string(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(value)) for value in command)


def tail_text(path: Path, lines: int = 100) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def run_model_worker(args: argparse.Namespace) -> None:
    import torch

    from demo.common import compose_config, instantiate_model, load_pt
    from script.eval_metrics.diffusion_steps import (
        attach_prediction_render_faces,
        configure_model_diffusion_steps,
        prediction_current as diffusion_prediction_current,
        run_one as run_diffusion_one,
        sync_cache_companion_files,
    )
    from script.eval_metrics.direct_regression import (
        DEFAULT_DINOV2_CKPT_PATH,
        DEFAULT_DINOV2_REPO_PATH,
        DEFAULT_HF_CACHE_DIR,
        DEFAULT_T5_SNAPSHOT_PATH,
        prediction_current as regression_prediction_current,
        run_one as run_regression_one,
    )

    manifest_path = args.manifest.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = [
        row
        for index, row in enumerate(manifest["sequences"])
        if index % args.shard_count == args.shard_index
    ]
    if not rows:
        print(f"[worker {args.shard_index}] no assigned sequences", flush=True)
        return

    checkpoint = Path(manifest["checkpoint"]).resolve()
    requested_modes = parse_modes(manifest["modes"])
    inference_modes = ["regression", *[mode for mode in requested_modes if mode != "regression"]]
    seed = int(manifest["seed"])

    regression_pending: list[tuple[dict[str, Any], Path, Path]] = []
    regression_face_upgrades: list[tuple[Path, Path]] = []
    diffusion_pending: dict[str, list[tuple[dict[str, Any], Path, Path]]] = {}
    for row in rows:
        source_dir = Path(row["source_dir"])
        regression_dir = source_dir.parent / mode_cache_name("regression")
        current = regression_prediction_current(
            source_dir,
            regression_dir,
            checkpoint,
            force=args.force,
        )
        if not current:
            regression_pending.append((row, source_dir, regression_dir))
        else:
            sync_cache_companion_files(source_dir, regression_dir)
            cached_prediction = load_pt(regression_dir / "predict_output.pt")
            if any(
                cached_prediction.get(key) is None
                for key in ("left_faces", "right_faces")
            ):
                regression_face_upgrades.append((source_dir, regression_dir))

        for mode in inference_modes:
            if mode == "regression":
                continue
            step = int(mode[4:])
            out_dir = source_dir.parent / mode_cache_name(mode)
            if not diffusion_prediction_current(
                regression_dir,
                out_dir,
                checkpoint,
                mode="reconstruction",
                steps=step,
                seed=seed,
                force=args.force or not current,
            ):
                diffusion_pending.setdefault(mode, []).append((row, regression_dir, out_dir))

    pending_count = (
        len(regression_pending)
        + len(regression_face_upgrades)
        + sum(len(items) for items in diffusion_pending.values())
    )
    if pending_count == 0:
        print(
            f"[worker {args.shard_index}] reuse all {len(rows)} sequences",
            flush=True,
        )
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_args = argparse.Namespace(
        ckpt_path=checkpoint,
        exp=None,
        config_name="config",
        mode="reconstruction",
        reconstruction_inference_mode="regression",
        disable_kp2d=False,
        scene_local_repo_path=str(DEFAULT_DINOV2_REPO_PATH),
        scene_local_checkpoint_path=str(DEFAULT_DINOV2_CKPT_PATH),
        text_local_pretrained_path=str(DEFAULT_T5_SNAPSHOT_PATH),
        text_cache_dir=str(DEFAULT_HF_CACHE_DIR),
        text_local_files_only=True,
    )
    model, _ = instantiate_model(compose_config(config_args), checkpoint, device)

    for index, (row, source_dir, regression_dir) in enumerate(regression_pending, 1):
        torch.manual_seed(seed)
        run_regression_one(
            model,
            source_dir,
            regression_dir,
            device,
            None,
            checkpoint,
        )
        prediction_path = regression_dir / "predict_output.pt"
        prediction = attach_prediction_render_faces(model, load_pt(prediction_path))
        torch.save(prediction, prediction_path)
        sync_cache_companion_files(source_dir, regression_dir)
        print(
            f"[worker {args.shard_index}][regression {index}/{len(regression_pending)}] "
            f"seq_{row['seq']}",
            flush=True,
        )

    for source_dir, regression_dir in regression_face_upgrades:
        prediction_path = regression_dir / "predict_output.pt"
        prediction = attach_prediction_render_faces(model, load_pt(prediction_path))
        torch.save(prediction, prediction_path)
        sync_cache_companion_files(source_dir, regression_dir)
        print(f"[regression cache upgrade] {prediction_path}", flush=True)

    for mode in inference_modes:
        if mode == "regression":
            continue
        pending = diffusion_pending.get(mode, [])
        if not pending:
            print(f"[worker {args.shard_index}][{mode}] reuse all", flush=True)
            continue
        step = int(mode[4:])
        configure_model_diffusion_steps(model, step)
        for index, (row, regression_dir, out_dir) in enumerate(pending, 1):
            run_diffusion_one(
                model,
                regression_dir,
                out_dir,
                device,
                None,
                "reconstruction",
                step,
                seed,
                checkpoint_path=checkpoint,
            )
            print(
                f"[worker {args.shard_index}][{mode} {index}/{len(pending)}] "
                f"seq_{row['seq']}",
                flush=True,
            )


def run_sharded_model(
    experiment: Experiment,
    gpus: Sequence[str],
    *,
    force: bool,
    num_sequences: int,
) -> None:
    worker_count = min(len(gpus), num_sequences)
    processes: list[tuple[str, subprocess.Popen[Any], Any, Path]] = []
    experiment.logs_root.mkdir(parents=True, exist_ok=True)
    for shard_index, gpu in enumerate(gpus[:worker_count]):
        log_path = experiment.logs_root / f"model_shard{shard_index}_gpu{gpu}.log"
        command = [
            str(GENMO_PYTHON),
            str(Path(__file__).resolve()),
            "_worker",
            "--manifest",
            str(experiment.manifest),
            "--shard-count",
            str(worker_count),
            "--shard-index",
            str(shard_index),
        ]
        if force:
            command.append("--force")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        log_file = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=ROOT_DIR,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        processes.append((gpu, process, log_file, log_path))
        print(
            f"[model] shard={shard_index}/{worker_count} gpu={gpu} "
            f"log={log_path}",
            flush=True,
        )

    failed = []
    for gpu, process, log_file, log_path in processes:
        return_code = process.wait()
        log_file.close()
        if return_code != 0:
            failed.append((gpu, return_code, log_path))
            print(
                f"[model] GPU {gpu} worker failed (exit={return_code})\n"
                f"{tail_text(log_path)}",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(f"[model] GPU {gpu} worker complete", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} GPU worker(s) failed")


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def clean_c0_report(raw: dict[str, Any], mode: str, checkpoint: Path) -> dict[str, Any]:
    aggregate = raw.get("aggregate", {})
    cleaned_rows = []
    for row in raw.get("per_seq", []):
        cleaned_rows.append(
            {
                "seq": str(row["seq"]),
                "valid_hand_frames": int(row.get("valid_hand_frames", 0) or 0),
                "metrics": {key: row.get(key) for _, key, _ in C0_METRICS},
            }
        )
    return {
        "kind": "hot3d-c0-rollout-metrics",
        "schema_version": 1,
        "checkpoint": str(checkpoint),
        "mode": mode,
        "mode_label": mode_label(mode),
        "dataset": raw.get("dataset"),
        "bbox_protocol": raw.get("bbox_protocol"),
        "anchor_source": raw.get("translation_anchor_source"),
        "require_valid_first_frame": raw.get("require_valid_first_frame"),
        "c0_rollout_schema_version": raw.get("c0_rollout_schema_version"),
        "coordinate_frame": raw.get("coordinate_frame"),
        "rollout_coordinate_frame": raw.get("rollout_coordinate_frame"),
        "num_sequences": int(raw.get("num_seqs", len(cleaned_rows))),
        "sequences": [str(seq) for seq in raw.get("seqs", [])],
        "valid_hand_frames": int(aggregate.get("valid_hand_frames", 0) or 0),
        "aggregate": {key: aggregate.get(key) for _, key, _ in C0_METRICS},
        "per_sequence": cleaned_rows,
    }


def format_metric(value: Any, *, winner: bool = False) -> str:
    number = finite(value)
    if number is None:
        return "n/a"
    rendered = f"{number:.3f}"
    return f"**{rendered}**" if winner else rendered


def vertical_metric_table(
    aggregate: dict[str, Any],
    definitions: Sequence[tuple[str, str, bool]],
) -> list[str]:
    lines = ["| Metric | Value |", "|---|---:|"]
    lines.extend(
        f"| {label} | {format_metric(aggregate.get(key))} |"
        for label, key, _ in definitions
    )
    return lines


def c0_mode_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# HOT3D C0 Rollout Metrics — {report['mode_label']}",
        "",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Evaluated sequences: {report['num_sequences']}",
        f"- Evaluated hand-frames: {report['valid_hand_frames']}",
        f"- C0 anchor source: `{report['anchor_source']}`",
        "- Every value below is evaluated from the C0 rollout; no direct-branch metric is included.",
        "",
        "## C0 geometry and camera metrics",
        "",
        *vertical_metric_table(report["aggregate"], C0_GEOMETRY_METRICS),
        "",
        "## C0 root-parameter metrics",
        "",
        *vertical_metric_table(report["aggregate"], C0_ROOT_METRICS),
        "",
        "## Per-sequence C0 metrics",
        "",
        "| Seq | Hand-frames | W (mm) | WA (mm) | PA-MPJPE (mm) | C0 transl. (mm) | C0 rot. (deg) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["per_sequence"]:
        metrics = row["metrics"]
        lines.append(
            f"| {row['seq']} | {row['valid_hand_frames']} | "
            f"{format_metric(metrics.get('w_mpjpe_mm'))} | "
            f"{format_metric(metrics.get('wa_mpjpe_mm'))} | "
            f"{format_metric(metrics.get('pa_mpjpe_mm'))} | "
            f"{format_metric(metrics.get('rollout_transl_l2_mm'))} | "
            f"{format_metric(metrics.get('rollout_global_orient_geodesic_deg'))} |"
        )
    lines.append("")
    return "\n".join(lines)


def comparison_table(
    reports: Sequence[dict[str, Any]],
    definitions: Sequence[tuple[str, str, bool]],
) -> list[str]:
    winners: dict[str, set[str]] = {}
    for _, key, higher_is_better in definitions:
        values = [
            (finite(report["aggregate"].get(key)), report["mode"])
            for report in reports
        ]
        valid = [(value, mode) for value, mode in values if value is not None]
        if not valid:
            winners[key] = set()
            continue
        target = (
            max(value for value, _ in valid)
            if higher_is_better
            else min(value for value, _ in valid)
        )
        winners[key] = {
            mode
            for value, mode in valid
            if math.isclose(value, target, rel_tol=1e-12, abs_tol=1e-12)
        }

    lines = [
        "| Mode | Hand-frames | "
        + " | ".join(label for label, _, _ in definitions)
        + " |",
        "|---|---:|" + "---:|" * len(definitions),
    ]
    for report in reports:
        values = [
            format_metric(
                report["aggregate"].get(key),
                winner=report["mode"] in winners[key],
            )
            for _, key, _ in definitions
        ]
        lines.append(
            f"| {report['mode_label']} | {report['valid_hand_frames']} | "
            + " | ".join(values)
            + " |"
        )
    return lines


def combined_markdown(payload: dict[str, Any]) -> str:
    reports = payload["reports"]
    lines = [
        "# HOT3D Full-Test C0 Rollout Metrics",
        "",
        f"- Checkpoint: `{payload['checkpoint']}`",
        f"- Evaluated sequences: {payload['num_sequences']}",
        "- These tables contain C0 rollout results only; direct-camera regression metrics are intentionally omitted.",
        "- Bold marks the best finite mode value; lower is better except PA-AUC.",
        "- DDIM-1 is one diffusion denoising step, not direct regression.",
        "",
        "## C0 geometry and camera metrics",
        "",
        *comparison_table(reports, C0_GEOMETRY_METRICS),
        "",
        "## C0 root-parameter metrics",
        "",
        *comparison_table(reports, C0_ROOT_METRICS),
        "",
        "## Per-mode reports",
        "",
    ]
    for report in reports:
        lines.append(
            f"- {report['mode_label']}: `{report['json_path']}`; "
            f"`{report['markdown_path']}`"
        )
    lines.append("")
    return "\n".join(lines)


def validate_metric_identity(reports: Sequence[dict[str, Any]]) -> None:
    if not reports:
        raise ValueError("No C0 reports were generated")
    reference = (
        reports[0]["sequences"],
        reports[0]["dataset"],
        reports[0]["bbox_protocol"],
        reports[0]["anchor_source"],
        reports[0]["require_valid_first_frame"],
        reports[0]["c0_rollout_schema_version"],
    )
    for report in reports[1:]:
        identity = (
            report["sequences"],
            report["dataset"],
            report["bbox_protocol"],
            report["anchor_source"],
            report["require_valid_first_frame"],
            report["c0_rollout_schema_version"],
        )
        if identity != reference:
            raise ValueError(
                f"Non-comparable C0 metric identity for {report['mode']}: "
                f"{identity} != {reference}"
            )


def require_mode_caches(
    experiment: Experiment,
    seqs: Sequence[str],
    modes: Sequence[str],
) -> None:
    missing = []
    for seq in seqs:
        for mode in modes:
            cache = experiment.eval_root / f"seq_{seq}" / ".work" / mode_cache_name(mode)
            if not (cache / "sample.pt").is_file() or not (cache / "predict_output.pt").is_file():
                missing.append(f"seq_{seq}/{mode_cache_name(mode)}")
    if missing:
        preview = ", ".join(missing[:12])
        suffix = " ..." if len(missing) > 12 else ""
        raise SystemExit(
            f"Missing {len(missing)} model cache(s): {preview}{suffix}. Run model first."
        )


def run_metrics(
    experiment: Experiment,
    seqs: Sequence[str],
    modes: Sequence[str],
    *,
    device: str,
) -> tuple[Path, Path]:
    require_mode_caches(experiment, seqs, modes)
    experiment.metrics_root.mkdir(parents=True, exist_ok=True)
    reports = []
    with tempfile.TemporaryDirectory(prefix="hot3d_c0_metrics_") as temp_dir:
        temp_root = Path(temp_dir)
        for mode in modes:
            cache_name = mode_cache_name(mode)
            raw_json = temp_root / f"{cache_name}.json"
            command = [
                str(GENMO_PYTHON),
                "script/eval_c0_rollout_metrics.py",
                "--eval-root",
                str(experiment.eval_root),
                "--prediction-name",
                cache_name,
                "--source",
                "prediction",
                "--anchor-source",
                "pred",
                "--dataset",
                "hot3d",
                "--device",
                device,
                "--quiet",
                "--out-json",
                str(raw_json),
            ]
            for seq in seqs:
                command.extend(("--seq", seq))
            print(
                f"[metric][{mode_label(mode)}] {len(seqs)} sequences",
                flush=True,
            )
            run_logged_command(
                command,
                env=os.environ.copy(),
                log_path=experiment.logs_root
                / "metrics"
                / f"{cache_name}_c0_rollout.log",
            )
            raw = json.loads(raw_json.read_text(encoding="utf-8"))
            report = clean_c0_report(raw, mode, experiment.checkpoint)
            json_path = experiment.metrics_root / f"{cache_name}_c0_rollout.json"
            markdown_path = experiment.metrics_root / f"{cache_name}_c0_rollout.md"
            report["json_path"] = str(json_path.resolve())
            report["markdown_path"] = str(markdown_path.resolve())
            write_json(json_path, report)
            markdown_path.write_text(c0_mode_markdown(report), encoding="utf-8")
            reports.append(report)

    validate_metric_identity(reports)
    combined_json = experiment.metrics_root / "c0_rollout_metrics.json"
    combined_md = experiment.metrics_root / "c0_rollout_metrics.md"
    payload = {
        "kind": "hot3d-c0-rollout-mode-comparison",
        "schema_version": 1,
        "checkpoint": str(experiment.checkpoint),
        "num_sequences": len(seqs),
        "sequences": list(seqs),
        "reports": reports,
    }
    write_json(combined_json, payload)
    combined_md.write_text(combined_markdown(payload), encoding="utf-8")
    print(f"[metric] JSON: {combined_json}", flush=True)
    print(f"[metric] Markdown: {combined_md}", flush=True)
    return combined_json, combined_md


def selected_or_manifest_sequences(
    args: argparse.Namespace,
    experiment: Experiment,
) -> list[str]:
    if getattr(args, "seq", None):
        return discover_sequences(experiment.hot3d_root, args.seq)
    manifest = load_manifest(experiment)
    return [str(row["seq"]) for row in manifest["sequences"]]


def run_model(args: argparse.Namespace, experiment: Experiment) -> None:
    if not experiment.checkpoint.is_file():
        raise FileNotFoundError(experiment.checkpoint)
    if not experiment.visual_sidecar_root.is_dir():
        raise FileNotFoundError(experiment.visual_sidecar_root)
    modes = parse_modes(args.modes)
    gpus = parse_gpus(args.gpus)
    seqs = discover_sequences(experiment.hot3d_root, args.seq, args.limit)
    experiment.output_root.mkdir(parents=True, exist_ok=True)
    print(
        f"[model] HOT3D test: {len(seqs)} sequences; GPUs: {','.join(gpus)}; "
        f"modes: {', '.join(mode_label(mode) for mode in modes)}",
        flush=True,
    )
    rows = []
    for index, seq in enumerate(seqs, 1):
        rows.append(
            materialize_sequence(
                experiment,
                seq,
                seed=args.seed,
                force=args.force,
            )
        )
        if index % 25 == 0 or index == len(seqs):
            print(f"[materialize] {index}/{len(seqs)}", flush=True)
    write_json(experiment.manifest, build_manifest(experiment, rows, modes, args.seed))
    run_sharded_model(
        experiment,
        gpus,
        force=args.force,
        num_sequences=len(seqs),
    )
    if not args.skip_metrics:
        run_metrics(
            experiment,
            seqs,
            modes,
            device=args.metric_device,
        )
    print(f"[model] output root: {experiment.output_root}", flush=True)


def run_metric_command(args: argparse.Namespace, experiment: Experiment) -> None:
    modes = parse_modes(args.modes)
    seqs = selected_or_manifest_sequences(args, experiment)
    run_metrics(experiment, seqs, modes, device=args.device)


def run_logged_command(
    command: Sequence[str],
    *,
    env: dict[str, str],
    log_path: Path,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        result = subprocess.run(
            command,
            cwd=ROOT_DIR,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit={result.returncode}): {command_string(command)}\n"
            f"log={log_path}\n{tail_text(log_path)}"
        )


def run_visualization(args: argparse.Namespace, experiment: Experiment) -> None:
    modes = parse_modes(args.modes)
    gpus = parse_gpus(args.gpus)
    seqs = discover_sequences(experiment.hot3d_root, args.seq)
    require_mode_caches(experiment, seqs, modes)
    rgb_root = args.rgb_root.expanduser().resolve()
    if not rgb_root.is_dir():
        raise FileNotFoundError(rgb_root)

    tasks = [(seq, mode) for seq in seqs for mode in modes]
    worker_count = min(len(gpus), len(tasks))

    def render_worker(worker_index: int) -> None:
        gpu = gpus[worker_index]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        for seq, mode in tasks[worker_index::worker_count]:
            seq_dir = experiment.eval_root / f"seq_{seq}"
            data_dir = seq_dir / ".work" / mode_cache_name(mode)
            out_dir = seq_dir / "visualizations" / f"c0_{mode_cache_name(mode)}"
            video = out_dir / "render_overlay.mp4"
            if video.is_file() and not args.force:
                print(f"[vis][GPU {gpu}][seq_{seq}][{mode_label(mode)}] reuse", flush=True)
                continue
            command = [
                str(GENMO_PYTHON),
                "demo/render_only.py",
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(out_dir),
                "--exact-out-dir",
                "--render-all",
                "--overlay",
                "--no-save-rgb",
                "--no-save-joints",
                "--camera-mode",
                "dataset",
                "--geometry-source",
                "world_raw",
                "--c0-anchor-source",
                "pred",
                "--fps",
                str(args.fps),
                "--render-device",
                "cuda",
                "--render-scale",
                str(args.render_scale),
                "--rgb-root",
                str(rgb_root),
                "--show-gt" if args.show_gt else "--no-show-gt",
            ]
            print(f"[vis][GPU {gpu}][seq_{seq}][{mode_label(mode)}]", flush=True)
            run_logged_command(
                command,
                env=env,
                log_path=experiment.logs_root
                / "vis"
                / f"seq_{seq}_{mode_cache_name(mode)}.log",
            )

    failures = []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(render_worker, index) for index in range(worker_count)]
        for future in futures:
            try:
                future.result()
            except Exception as error:  # noqa: BLE001 - preserve every GPU log.
                failures.append(error)
    if failures:
        for error in failures:
            print(f"[vis] {error}", file=sys.stderr, flush=True)
        raise SystemExit(f"{len(failures)} visualization worker(s) failed")

    if len(modes) > 1:
        mode_slug = "_".join(mode_cache_name(mode) for mode in modes)
        for seq in seqs:
            seq_dir = experiment.eval_root / f"seq_{seq}"
            output = seq_dir / "visualizations" / f"c0_rollout_{mode_slug}.mp4"
            command = [str(GENMO_PYTHON), "script/compose_labeled_videos.py"]
            for mode in modes:
                video = (
                    seq_dir
                    / "visualizations"
                    / f"c0_{mode_cache_name(mode)}"
                    / "render_overlay.mp4"
                )
                command.extend(("--input", f"{mode_label(mode)}={video}"))
            command.extend(("--out", str(output), "--panel-height", str(args.panel_height)))
            print(f"[vis][seq_{seq}] compose -> {output}", flush=True)
            subprocess.run(command, cwd=ROOT_DIR, check=True)
    print(f"[vis] output root: {experiment.eval_root}", flush=True)


def show_status(args: argparse.Namespace, experiment: Experiment) -> None:
    modes = parse_modes(args.modes)
    try:
        all_seqs = discover_sequences(experiment.hot3d_root)
    except FileNotFoundError:
        all_seqs = []
    if experiment.manifest.is_file():
        manifest = load_manifest(experiment)
        selected_seqs = [str(row["seq"]) for row in manifest["sequences"]]
    else:
        selected_seqs = []
    print(f"checkpoint: {experiment.checkpoint}")
    print(f"output: {experiment.output_root}")
    print(f"HOT3D full test: {len(all_seqs)} sequences")
    print(f"model manifest: {len(selected_seqs)} sequences")
    for mode in modes:
        ready = sum(
            (
                experiment.eval_root
                / f"seq_{seq}"
                / ".work"
                / mode_cache_name(mode)
                / "predict_output.pt"
            ).is_file()
            for seq in selected_seqs
        )
        print(f"{mode_label(mode)} cache: {ready}/{len(selected_seqs)}")
    combined_json = experiment.metrics_root / "c0_rollout_metrics.json"
    combined_md = experiment.metrics_root / "c0_rollout_metrics.md"
    print(f"C0 metrics JSON: {'ready' if combined_json.is_file() else 'missing'}")
    print(f"C0 metrics Markdown: {'ready' if combined_md.is_file() else 'missing'}")


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    ckpt_env = os.environ.get("OURS_CKPT")
    parser.add_argument("--ckpt", type=Path, default=Path(ckpt_env) if ckpt_env else None)
    parser.add_argument("--label", default=os.environ.get("CKPT_LABEL"))
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument(
        "--hot3d-root",
        type=Path,
        default=Path(os.environ.get("HOT3D_ROOT", DEFAULT_HOT3D_ROOT)),
    )
    parser.add_argument(
        "--visual-sidecar-root",
        type=Path,
        default=Path(
            os.environ.get("VISUAL_SIDECAR_ROOT", DEFAULT_VISUAL_SIDECAR_ROOT)
        ),
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=os.environ.get("C0_ROLLOUT_MODES", DEFAULT_MODES),
        help="Comma/space list; default: regression,ddim1,ddim2,ddim5.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HOT3D 全量 C0 rollout：model、metric、vis、status。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  export OURS_CKPT=/path/to/model.ckpt\n"
            "  ./script/hot3d_c0_rollout model --gpus 0,1,2,3,4,5,6,7\n"
            "  ./script/hot3d_c0_rollout vis --seq 90 115 157 --gpus 0,1,2\n"
            "  ./script/hot3d_c0_rollout status"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    model_parser = subparsers.add_parser(
        "model",
        help="全量多卡 inference，并在结束后自动输出 C0-only metrics。",
    )
    add_common_arguments(model_parser)
    model_parser.add_argument("--gpus", default="0")
    model_parser.add_argument("--seq", nargs="+", help="可选子集；默认发现全部 test H5。")
    model_parser.add_argument("--limit", type=int, help="仅用于 smoke test。")
    model_parser.add_argument("--seed", type=int, default=1234)
    model_parser.add_argument("--metric-device", choices=("cpu", "cuda"), default="cpu")
    model_parser.add_argument("--skip-metrics", action="store_true")
    model_parser.add_argument("--force", action="store_true")

    metric_parser = subparsers.add_parser(
        "metric",
        help="复用 model cache，重新生成 C0-only JSON/Markdown。",
    )
    add_common_arguments(metric_parser)
    metric_parser.add_argument("--seq", nargs="+")
    metric_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    vis_parser = subparsers.add_parser(
        "vis",
        help="仅渲染手写的 seq ID；复用 model cache，只画 C0 rollout。",
    )
    add_common_arguments(vis_parser)
    vis_parser.add_argument("--seq", nargs="+", required=True)
    vis_parser.add_argument("--gpus", default="0")
    vis_parser.add_argument(
        "--rgb-root",
        type=Path,
        default=Path(os.environ.get("RGB_ROOT", DEFAULT_RGB_ROOT)),
    )
    vis_parser.add_argument("--fps", type=float, default=30.0)
    vis_parser.add_argument("--render-scale", type=float, default=0.5)
    vis_parser.add_argument("--panel-height", type=int, default=540)
    vis_parser.add_argument(
        "--show-gt",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    vis_parser.add_argument("--force", action="store_true")

    status_parser = subparsers.add_parser("status", help="只查看 cache/report 状态。")
    add_common_arguments(status_parser)

    worker_parser = subparsers.add_parser("_worker", help=argparse.SUPPRESS)
    worker_parser.add_argument("--manifest", type=Path, required=True)
    worker_parser.add_argument("--shard-count", type=int, required=True)
    worker_parser.add_argument("--shard-index", type=int, required=True)
    worker_parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "_worker":
        if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
            parser.error("--shard-index must be in [0, --shard-count)")
        run_model_worker(args)
        return
    try:
        parse_modes(args.modes)
        if hasattr(args, "gpus"):
            parse_gpus(args.gpus)
    except ValueError as error:
        parser.error(str(error))
    if hasattr(args, "seed") and args.seed < 0:
        parser.error("--seed must be non-negative")
    if hasattr(args, "fps") and args.fps <= 0:
        parser.error("--fps must be positive")
    if hasattr(args, "render_scale") and args.render_scale <= 0:
        parser.error("--render-scale must be positive")
    if hasattr(args, "panel_height") and args.panel_height <= 0:
        parser.error("--panel-height must be positive")

    experiment = experiment_from_args(args)
    if args.command == "model":
        run_model(args, experiment)
    elif args.command == "metric":
        run_metric_command(args, experiment)
    elif args.command == "vis":
        run_visualization(args, experiment)
    elif args.command == "status":
        show_status(args, experiment)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
