from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytorch_lightning as pl
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from model.pred_cam_checkpoint import validate_pred_cam_checkpoint
from script.config_utils import maybe_merge_local_config, validate_required_paths

from script.train_minimal import (
    build_hand_dataset,
    build_logger,
    build_val_loader,
    maybe_concat_datasets,
    resolve_trainer_strategy,
    resolve_val_sources,
)

LEGACY_OUTPUT_ROOT = Path("/mnt/archive/users/qiuyang/gen_hand/outputs")
DEFAULT_TB_VERSION = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate GENHAND from an existing checkpoint."
    )
    parser.add_argument("--ckpt-path", type=str, default=None)
    parser.add_argument(
        "--tb-version",
        type=int,
        default=DEFAULT_TB_VERSION,
        help="Resolve checkpoint candidates from the legacy outputs/tb_logs/version_<N> by timestamp.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch size override. Values >1 require a padding collate mode.",
    )
    parser.add_argument(
        "--batching-mode",
        type=str,
        default="single",
        choices=["single", "length", "dataset_length"],
    )
    parser.add_argument("--bucket-size", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit-val-batches",
        type=float,
        default=1.0,
        help="Lightning limit_val_batches value.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="reconstruction",
        choices=["reconstruction", "generation", "trajectory"],
        help="Batch mode injected into the model.",
    )
    parser.add_argument(
        "--disable-kp2d",
        action="store_true",
        help="Disable the kp2d condition during reconstruction inference.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        help='Optional precision override, for example "32", "16-mixed", or "bf16-mixed".',
    )
    parser.add_argument("--devices", type=int, default=None)
    parser.add_argument("--strategy", type=str, default="auto")
    parser.add_argument(
        "--logger",
        type=str,
        default="none",
        choices=["tensorboard", "csv", "none"],
        help="Validation logger backend. Default is none to avoid creating new runs.",
    )
    return parser.parse_args()


def build_validate_cfg(args: argparse.Namespace):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT_DIR / "conf")):
        cfg = compose(config_name="config")
    cfg = maybe_merge_local_config(cfg)

    cfg.model.model_cfg.test_mode = args.mode
    cfg.model.model_cfg.disable_kp2d_in_reconstruction = args.disable_kp2d

    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.train.num_workers = args.num_workers
    if args.precision is not None:
        cfg.runtime.precision = args.precision
    if args.devices is not None:
        cfg.runtime.devices = args.devices

    validate_required_paths(cfg)

    return cfg


def _version_dir_name(version: int) -> str:
    return f"version_{version}"


def _get_version_dir(tb_root: Path, version: int) -> Path:
    version_dir = tb_root / _version_dir_name(version)
    if not version_dir.is_dir():
        raise FileNotFoundError(f"TensorBoard version dir not found: {version_dir}")
    return version_dir


def _get_version_start_time(version_dir: Path) -> float:
    hparams_path = version_dir / "hparams.yaml"
    if hparams_path.is_file():
        return hparams_path.stat().st_mtime
    return version_dir.stat().st_mtime


def _iter_version_dirs(tb_root: Path) -> list[tuple[int, Path]]:
    version_dirs: list[tuple[int, Path]] = []
    for path in tb_root.glob("version_*"):
        if not path.is_dir():
            continue
        suffix = path.name.removeprefix("version_")
        if not suffix.isdigit():
            continue
        version_dirs.append((int(suffix), path))
    return sorted(version_dirs, key=lambda item: item[0])


def _get_next_version_start_time(tb_root: Path, version: int) -> float | None:
    for current_version, version_dir in _iter_version_dirs(tb_root):
        if current_version > version:
            return _get_version_start_time(version_dir)
    return None


def _format_timestamp(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def find_matching_checkpoints(output_dir: Path, checkpoint_dir: Path, tb_version: int) -> list[Path]:
    tb_root = output_dir / "tb_logs"
    version_dir = _get_version_dir(tb_root, tb_version)
    start_time = _get_version_start_time(version_dir)
    next_start_time = _get_next_version_start_time(tb_root, tb_version)

    candidates: list[Path] = []
    for ckpt_path in sorted(checkpoint_dir.glob("*.ckpt")):
        ckpt_mtime = ckpt_path.stat().st_mtime
        if ckpt_mtime < start_time:
            continue
        if next_start_time is not None and ckpt_mtime >= next_start_time:
            continue
        candidates.append(ckpt_path)
    return sorted(candidates, key=lambda path: path.stat().st_mtime)


def resolve_checkpoint(args: argparse.Namespace, output_dir: Path, checkpoint_dir: Path) -> Path:
    if args.ckpt_path:
        ckpt_path = Path(args.ckpt_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        print(f"[validate] using explicit checkpoint: {ckpt_path}", flush=True)
        return ckpt_path

    candidates = find_matching_checkpoints(output_dir, checkpoint_dir, args.tb_version)
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoints matched TensorBoard version {args.tb_version} under {checkpoint_dir}."
        )

    tb_root = output_dir / "tb_logs"
    version_dir = _get_version_dir(tb_root, args.tb_version)
    start_time = _get_version_start_time(version_dir)
    next_start_time = _get_next_version_start_time(tb_root, args.tb_version)
    print(
        (
            f"[validate] tb_version={args.tb_version} "
            f"start={_format_timestamp(start_time)} "
            f"end={_format_timestamp(next_start_time) if next_start_time is not None else 'latest'}"
        ),
        flush=True,
    )
    print("[validate] matching checkpoints:", flush=True)
    for ckpt_path in candidates:
        print(
            f"  {_format_timestamp(ckpt_path.stat().st_mtime)}  {ckpt_path.name}",
            flush=True,
        )

    chosen = candidates[-1]
    print(f"[validate] selected latest matching checkpoint: {chosen}", flush=True)
    return chosen


def load_checkpoint_non_strict(model, ckpt_path: Path) -> None:
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    validate_pred_cam_checkpoint(model, checkpoint, checkpoint_path=ckpt_path)
    state_dict = checkpoint["state_dict"]
    incompatible = model.load_state_dict(state_dict, strict=False)

    print(f"[validate] loaded checkpoint non-strict: {ckpt_path}", flush=True)
    if incompatible.missing_keys:
        print("[validate] missing keys:", flush=True)
        for key in incompatible.missing_keys:
            print(f"  {key}", flush=True)
    if incompatible.unexpected_keys:
        print("[validate] unexpected keys:", flush=True)
        for key in incompatible.unexpected_keys:
            print(f"  {key}", flush=True)


def main() -> None:
    args = parse_args()
    cfg = build_validate_cfg(args)

    effective_batch_size = cfg.train.batch_size
    effective_num_workers = cfg.train.num_workers
    effective_precision = cfg.runtime.precision
    effective_devices = cfg.runtime.devices
    effective_logger = args.logger or "none"

    args.batch_size = effective_batch_size
    args.num_workers = effective_num_workers
    args.precision = effective_precision
    args.devices = effective_devices
    args.logger = effective_logger

    if args.devices < 1:
        raise ValueError("--devices must be >= 1.")
    if args.batching_mode == "single" and args.batch_size != 1:
        raise ValueError(
            "batch_size > 1 requires --batching-mode length or --batching-mode dataset_length."
        )

    val_sources = resolve_val_sources(cfg)
    if not val_sources:
        raise ValueError("No validation data configured. Set data.val_data_dirs or data.val_datasets.")

    output_dir = LEGACY_OUTPUT_ROOT
    checkpoint_dir = output_dir / "checkpoints"
    ckpt_path = resolve_checkpoint(args, output_dir, checkpoint_dir)

    pl.seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")

    val_datasets = [
        build_hand_dataset(data_dir=data_dir, dataset_name=dataset_name, cfg=cfg)
        for dataset_name, data_dir in val_sources
    ]
    val_dataset = maybe_concat_datasets(val_datasets)
    val_loader = build_val_loader(val_dataset, args)

    model = instantiate(
        cfg.model,
        optimizer=cfg.optimizer,
        scheduler=cfg.scheduler,
        _recursive_=False,
    )
    load_checkpoint_non_strict(model, ckpt_path)

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=args.devices,
        strategy=resolve_trainer_strategy(args),
        default_root_dir=str(output_dir),
        limit_val_batches=args.limit_val_batches,
        logger=build_logger(args, output_dir),
        enable_checkpointing=False,
        num_sanity_val_steps=0,
        precision=args.precision,
        use_distributed_sampler=args.batching_mode == "single",
    )

    results = trainer.validate(
        model,
        dataloaders=val_loader,
        ckpt_path=None,
        verbose=True,
    )
    print(f"[validate] results={results}", flush=True)


if __name__ == "__main__":
    main()
