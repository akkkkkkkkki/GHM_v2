"""Hydra & experiment configuration resolution (supporting legacy fallback) and CLI parsing."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

from model.online_imgseq import (
    resolve_online_imgseq_config,
    resolve_online_imgseq_feature_dim,
)
from training.fingerprint import training_code_fingerprint


def get_selected_datasets(cfg, split: str) -> list[str]:
    key = "train_datasets" if split == "train" else "val_datasets"
    raw = cfg.data.get(key) or []
    return [str(item) for item in raw]

ROOT_DIR = Path(__file__).resolve().parents[1]
LOCAL_CONFIG_PATH = ROOT_DIR / "conf" / "config.local.yaml"
EXPERIMENT_CONFIG_DIR = ROOT_DIR / "conf" / "experiment"
LEGACY_EXPERIMENT_CONFIG_DIR = EXPERIMENT_CONFIG_DIR / "legacy"
DEFAULT_OUTPUT_ROOT = Path("/inspire/hdd/global_user/ky26130/outputs")


def maybe_merge_local_config(cfg):
    if LOCAL_CONFIG_PATH.is_file():
        return OmegaConf.merge(cfg, OmegaConf.load(LOCAL_CONFIG_PATH))
    return cfg


def maybe_merge_experiment_config(cfg, exp_name: str | None):
    if not exp_name:
        return cfg

    def resolve_path(name: str, relative_to: Path | None = None) -> Path:
        path = Path(str(name))
        if not path.suffix:
            primary = (relative_to or EXPERIMENT_CONFIG_DIR) / f"{path}.yaml"
            if primary.is_file():
                return primary.resolve()
            # Fallback to conf/experiment/ or conf/experiment/legacy/
            for candidate_dir in (EXPERIMENT_CONFIG_DIR, LEGACY_EXPERIMENT_CONFIG_DIR):
                candidate = candidate_dir / f"{path}.yaml"
                if candidate.is_file():
                    return candidate.resolve()
            return primary.resolve()
        if not path.is_absolute():
            path = (relative_to or ROOT_DIR) / path
        return path.resolve()

    def load_experiment(path: Path, stack: tuple[Path, ...] = ()):
        if not path.is_file():
            available = sorted(
                candidate.stem for candidate in EXPERIMENT_CONFIG_DIR.glob("*.yaml")
            )
            raise ValueError(
                f"Experiment config not found: {path}. "
                f"Available canonical experiments: {available}"
            )
        if path in stack:
            chain = " -> ".join(str(item) for item in (*stack, path))
            raise ValueError(f"Cyclic _base_experiment chain: {chain}")

        current = OmegaConf.load(path)
        base_name = current.pop("_base_experiment", None)
        if base_name is None:
            return current
        base_path = resolve_path(str(base_name), relative_to=path.parent)
        base = load_experiment(base_path, (*stack, path))

        append_sources = {}
        remove_sources = {}
        current_data = current.get("data")
        if current_data is not None:
            for split in ("train", "val"):
                append_key = f"_append_{split}_sources"
                appended = current_data.pop(append_key, None)
                if appended is not None:
                    append_sources[split] = OmegaConf.to_container(appended, resolve=False)
                remove_key = f"_remove_{split}_sources"
                removed = current_data.pop(remove_key, None)
                if removed is not None:
                    remove_sources[split] = OmegaConf.to_container(removed, resolve=False)

        merged = OmegaConf.merge(base, current)
        for split, removed in remove_sources.items():
            source_key = f"{split}_sources"
            inherited = merged.data.get(source_key) or []
            inherited = OmegaConf.to_container(inherited, resolve=False)
            if not isinstance(inherited, list) or not isinstance(removed, list):
                raise TypeError(
                    f"data.{source_key} and data._remove_{split}_sources must both be lists"
                )
            remove_names = {str(name) for name in removed}
            source_names = {
                str(source.get("name"))
                for source in inherited
                if isinstance(source, dict) and source.get("name") is not None
            }
            missing = remove_names - source_names
            if missing:
                raise KeyError(
                    f"data._remove_{split}_sources contains unknown source names: {sorted(missing)}"
                )
            merged.data[source_key] = OmegaConf.create(
                [
                    source
                    for source in inherited
                    if not (isinstance(source, dict) and str(source.get("name")) in remove_names)
                ]
            )
        for split, appended in append_sources.items():
            source_key = f"{split}_sources"
            inherited = merged.data.get(source_key) or []
            inherited = OmegaConf.to_container(inherited, resolve=False)
            if not isinstance(inherited, list) or not isinstance(appended, list):
                raise TypeError(
                    f"data.{source_key} and data._append_{split}_sources must both be lists"
                )
            merged.data[source_key] = OmegaConf.create([*inherited, *appended])
        return merged

    exp_path = resolve_path(exp_name)
    exp_cfg = load_experiment(exp_path)
    allow_open_dict = bool(exp_cfg.pop("_open_dict_merge", False))
    if allow_open_dict:
        from omegaconf import open_dict

        was_struct = OmegaConf.is_struct(cfg)
        with open_dict(cfg):
            merged_cfg = OmegaConf.merge(cfg, exp_cfg)
        if was_struct:
            OmegaConf.set_struct(merged_cfg, True)
        return merged_cfg
    return OmegaConf.merge(cfg, exp_cfg)


def validate_required_paths(cfg) -> None:
    pass

def parse_args() -> argparse.Namespace:
    def parse_limit_batches(value: str):
        if value.isdigit():
            return int(value)
        return float(value)

    parser = argparse.ArgumentParser(
        description="Minimal training entry for the current GENHAND model."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch size override. Values >1 require a batching mode with padding collate.",
    )
    parser.add_argument(
        "--accumulate-grad-batches",
        type=int,
        default=None,
        help=(
            "Optional gradient-accumulation override. This can reduce the "
            "per-GPU micro-batch while preserving the effective global batch."
        ),
    )
    parser.add_argument(
        "--batching-mode",
        type=str,
        default="single",
        choices=["single", "length", "dataset_length", "sequence"],
        help=(
            "single: original batch_size=1 path; length: bucket by sequence "
            "length; dataset_length: group by dataset then by length; sequence: "
            "shuffle one virtual set while keeping source sequences distinct "
            "inside each batch."
        ),
    )
    parser.add_argument(
        "--bucket-size",
        type=int,
        default=0,
        help="Optional number of samples per sorting bucket for length-based batching. 0 uses an automatic default.",
    )
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional optimizer-step limit; -1 leaves training epoch-limited.",
    )
    parser.add_argument(
        "--online-imgseq-batch-size",
        "--online-hamer-batch-size",
        dest="online_imgseq_batch_size",
        type=int,
        default=None,
        help="Optional override for the number of hand crops in each frozen image-encoder forward.",
    )
    parser.add_argument(
        "--limit-train-batches",
        type=parse_limit_batches,
        default=1.0,
        help="Lightning limit_train_batches value. Use 0.01 or 10 for smoke runs.",
    )
    parser.add_argument(
        "--limit-val-batches",
        type=parse_limit_batches,
        default=1.0,
        help="Lightning limit_val_batches value when a validation loader is available.",
    )
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pred-cam-parameterization",
        choices=("stats_affine", "direct"),
        default=None,
        help=(
            "Optional pred_cam output override. direct starts a new physical "
            "[s,tx,ty] head and disables pred_cam stats."
        ),
    )
    parser.add_argument(
        "--pred-cam-direct-init-s",
        type=float,
        default=None,
        help="Initial physical s for a fresh direct pred_cam head.",
    )
    parser.add_argument(
        "--load-llm",
        dest="load_llm",
        action="store_true",
        help="Enable the configured T5 text encoder.",
    )
    parser.add_argument(
        "--no-load-llm",
        dest="load_llm",
        action="store_false",
        help="Disable the configured T5 text encoder for this run.",
    )
    parser.set_defaults(load_llm=None)
    parser.add_argument("--ckpt-path", type=str, default=None)
    parser.add_argument(
        "--weights-only-ckpt-path",
        type=str,
        default=None,
        help=(
            "Initialize model weights from a Lightning checkpoint without "
            "restoring optimizer, scheduler, epoch, or global-step state."
        ),
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        help='Optional precision override, for example "32", "16-mixed", or "bf16-mixed".',
    )
    parser.add_argument(
        "--devices",
        type=int,
        default=None,
        help="Optional number of GPUs to use. Use torchrun for multi-GPU DDP launches.",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="auto",
        help='Lightning strategy, for example "auto", "ddp", or "ddp_find_unused_parameters_true".',
    )
    parser.add_argument(
        "--logger",
        type=str,
        default="tensorboard",
        choices=["tensorboard", "csv", "none"],
        help="Training logger backend.",
    )
    parser.add_argument(
        "--disable-checkpointing",
        action="store_true",
        help="Disable checkpoint callbacks for short diagnostics while retaining logging.",
    )
    parser.add_argument(
        "--save-final-checkpoint",
        action="store_true",
        help="Save one final.ckpt after fitting, including when periodic checkpointing is disabled.",
    )
    parser.add_argument(
        "--full-image-dino-socket-pattern",
        type=str,
        default=None,
        help=(
            "Unix socket pattern for remote full-image DINO, for example "
            "'/dev/shm/run/dino_{local_rank}.sock'. Required by the "
            "remote_prefetch backend."
        ),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional short experiment name that will be embedded into the output directory.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Optional root directory under which runs/<run_name> is created (overrides paths.output_dir).",
    )
    parser.add_argument(
        "--note",
        type=str,
        default=None,
        help="Optional one-line experiment note saved alongside the resolved config.",
    )
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        help="Optional experiment config name under conf/experiment, or a yaml path.",
    )
    return parser.parse_args()

def build_cfg(args: argparse.Namespace):
    """
    一些对cfg的override（来自cli
    """
    rebuttal_experiments = {
        "1110_full_seed43_low_lr_from380k_410k",
        "1118_full_seed43_low_lr_from520k_550k",
        "1110_regonly_low_lr_from380k_410k",
        "1109_full_big_low_lr_from380k_410k",
        "1107_hot3d_regression_no_span",
        "1107_hot3d_regression_span",
        "1107_hot3d_dual_span",
        "1106_full_big_mano0_dropout_p50_4gpu_580k",
        "1106_full_big_no_consistency_seed42_4gpu_580k",
        "1106_full_big_no_consistency_seed43_4gpu_580k",
        "1106_full_big_seed43_4gpu_580k",
        "1106_full_big_regression_only_580k",
        "1106_rebuttal_t4_no_semantic_text",
        "1106_rebuttal_t6_no_span_mask",
        "1106_rebuttal_t2_data25",
        "1111_depth_with_depth_from580k_5k",
        "1111_depth_without_depth_from580k_5k",
        "1111_depth_with_depth_from580k_5k_local",
        "1111_depth_without_depth_from580k_5k_local",
        "1112_semantic_with_semantics_from580k_5k",
        "1112_semantic_without_semantics_from580k_5k",
    }
    frozen_rebuttal = args.exp and Path(args.exp).stem in rebuttal_experiments
    if frozen_rebuttal:
        # These recipes contain the entire historical resolved configuration.
        # Merging today's defaults/local overrides would contaminate the control.
        cfg = maybe_merge_experiment_config(OmegaConf.create({}), args.exp)
        OmegaConf.resolve(cfg)
    else:
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT_DIR / "conf")):
            cfg = compose(config_name="config")
        cfg = maybe_merge_local_config(cfg)
        if args.exp in {"1014_low_noise_b_finetune", "1015_low_noise_b_continue_10k", "1015_low_noise_b_geometry_fp32_10k"}:
            # The opt-in experiment carries its own new supervision/evaluation keys.
            # Leave strict merging unchanged for all existing experiments.
            from omegaconf import open_dict
            with open_dict(cfg):
                cfg = maybe_merge_experiment_config(cfg, args.exp)
            OmegaConf.set_struct(cfg, True)
            OmegaConf.resolve(cfg)  # Persist actual launcher values, including smoke settings.
        else:
            cfg = maybe_merge_experiment_config(cfg, args.exp)

    if args.load_llm is not None and "text_encoder" in cfg.model.model_cfg:
        cfg.model.model_cfg.text_encoder.load_llm = args.load_llm

    if args.lr is not None:
        cfg.optimizer.lr = args.lr

    denoiser_cfg = cfg.model.pipeline.model_cfg.denoiser
    if args.pred_cam_parameterization is not None:
        denoiser_cfg.pred_cam_parameterization = args.pred_cam_parameterization
        if args.pred_cam_parameterization == "direct":
            denoiser_cfg.pred_cam_stats_path = None
    if args.pred_cam_direct_init_s is not None:
        if args.pred_cam_direct_init_s <= 0:
            raise ValueError("--pred-cam-direct-init-s must be positive")
        denoiser_cfg.pred_cam_direct_init_s = args.pred_cam_direct_init_s

    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.accumulate_grad_batches is not None:
        if args.accumulate_grad_batches < 1:
            raise ValueError("--accumulate-grad-batches must be >= 1")
        cfg.train.accumulate_grad_batches = args.accumulate_grad_batches
    if args.num_workers is not None:
        cfg.train.num_workers = args.num_workers
    if args.max_epochs is not None:
        cfg.train.num_epochs = args.max_epochs
    if args.max_steps is not None:
        if args.max_steps == 0 or args.max_steps < -1:
            raise ValueError("--max-steps must be -1 or a positive integer")
        cfg.train.max_steps = args.max_steps
    if args.online_imgseq_batch_size is not None:
        if args.online_imgseq_batch_size < 1:
            raise ValueError("--online-imgseq-batch-size must be >= 1")
        _, online_imgseq_cfg = resolve_online_imgseq_config(cfg.model.model_cfg)
        if online_imgseq_cfg is None or not bool(online_imgseq_cfg.get("enabled", False)):
            raise ValueError(
                "--online-imgseq-batch-size requires an enabled online image frontend"
            )
        online_imgseq_cfg.batch_size = args.online_imgseq_batch_size
    if args.precision is not None:
        cfg.runtime.precision = args.precision
    if args.devices is not None:
        cfg.runtime.devices = args.devices
    if args.output_root is not None:
        cfg.paths.output_dir = args.output_root

    if (
        cfg.scheduler.get("interval", "epoch") == "epoch"
        and cfg.scheduler.get("scheduler") is not None
        and "T_max" in cfg.scheduler.scheduler
    ):
        # Epoch schedulers follow --max-epochs; step schedules must retain
        # their independent optimizer-update horizon, including in smoke runs.
        cfg.scheduler.scheduler.T_max = cfg.train.num_epochs

    validate_required_paths(cfg)

    return cfg


def _slugify_run_component(value: str) -> str:
    value = re.sub(r"\s+", "-", value.strip())
    value = re.sub(r"[^A-Za-z0-9._+-]", "-", value)
    value = re.sub(r"-{2,}", "-", value)
    value = value.strip("-")
    return value or "run"


def _experiment_name_from_arg(exp: str | None) -> str | None:
    if not exp:
        return None
    return Path(exp).stem


def build_output_dir(cfg, args: argparse.Namespace) -> Path:
    timestamp = os.environ.get("GENHAND_RUN_TIMESTAMP")
    if not timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = _experiment_name_from_arg(args.exp)
    run_name_parts = []
    if exp_name:
        run_name_parts.append(_slugify_run_component(exp_name))
    elif args.run_name:
        run_name_parts.append(_slugify_run_component(args.run_name))
    else:
        run_name_parts.append("+".join(get_selected_datasets(cfg)))
    run_name_parts.append(timestamp)
    run_name = "_".join(run_name_parts)

    configured_output = cfg.paths.get("output_dir")
    if configured_output:
        return Path(configured_output) / "runs" / run_name

    return DEFAULT_OUTPUT_ROOT / "runs" / run_name


def build_checkpoint_dir(cfg, output_dir: Path) -> Path:
    configured_checkpoint = cfg.paths.get("checkpoint_dir")
    if configured_checkpoint:
        return Path(configured_checkpoint)
    return output_dir / "checkpoints"


def build_logger(args: argparse.Namespace, output_dir: Path):
    logger_name = args.logger or "tensorboard"
    if logger_name == "none":
        return False
    if logger_name == "csv":
        return CSVLogger(save_dir=str(output_dir), name="csv_logs")
    return TensorBoardLogger(save_dir=str(output_dir), name="tb_logs")


def log_experiment_note_to_logger(logger, cfg, args: argparse.Namespace, output_dir: Path) -> None:
    if not logger:
        return
    experiment = getattr(logger, "experiment", None)
    if experiment is None or not hasattr(experiment, "add_text"):
        return

    lines = [
        f"run_name: {args.run_name or ''}",
        f"exp_name: {Path(args.exp).stem if args.exp else ''}",
        f"note: {args.note or ''}",
        f"output_dir: {output_dir}",
        f"mode: {cfg.model.model_cfg.test_mode}",
        f"precision: {cfg.runtime.precision}",
        f"devices: {cfg.runtime.devices}",
        f"batch_size: {cfg.train.batch_size}",
        f"batching_mode: {args.batching_mode}",
    ]
    experiment.add_text("experiment/note", "  \n".join(lines), global_step=0)
    if hasattr(experiment, "flush"):
        experiment.flush()


def save_experiment_metadata(
    output_dir: Path,
    cfg,
    args: argparse.Namespace,
    train_sources: list[DatasetSource],
    val_sources: list[DatasetSource],
) -> None:
    resolved_config_path = output_dir / "resolved_config.yaml"
    OmegaConf.save(cfg, resolved_config_path)
    resolved_config_content = resolved_config_path.read_bytes()
    code_fingerprint = training_code_fingerprint()
    provenance = {
        "schema": "gen_hand_training_provenance_v1",
        "entrypoint": "script/train_minimal.py",
        "training_code_fingerprint": code_fingerprint,
        "resolved_config": {
            "path": resolved_config_path.name,
            "sha256": hashlib.sha256(resolved_config_content).hexdigest(),
            "size_bytes": len(resolved_config_content),
        },
    }
    (output_dir / "training_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    note_lines = [
        f"run_name: {args.run_name or ''}",
        f"exp_name: {Path(args.exp).stem if args.exp else ''}",
        f"note: {args.note or ''}",
        f"mode: {cfg.model.model_cfg.test_mode}",
        f"precision: {cfg.runtime.precision}",
        f"devices: {cfg.runtime.devices}",
        f"batch_size: {cfg.train.batch_size}",
        f"batching_mode: {args.batching_mode}",
        f"train_sources: {[source.__dict__ for source in train_sources]}",
        f"val_sources: {[source.__dict__ for source in val_sources]}",
        f"force_no_text: {cfg.data.get('force_no_text')}",
        f"text_stripped_prob_by_train_source: {getattr(args, 'text_stripped_prob_by_train_source', {})}",
        f"training_code_fingerprint: {code_fingerprint['digest']}",
        f"resolved_config_sha256: {provenance['resolved_config']['sha256']}",
    ]
    (output_dir / "experiment_note.txt").write_text(
        "\n".join(note_lines) + "\n",
        encoding="utf-8",
    )
