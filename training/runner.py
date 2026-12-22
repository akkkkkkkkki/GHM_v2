"""Main PyTorch Lightning training entrypoint."""
from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path
import time

from hydra.utils import instantiate
from omegaconf import OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, TQDMProgressBar
import torch

from training.callbacks import (
    EpochProgressPrinter,
    GradientNormLoggingCallback,
    GroupedGradientClippingCallback,
    MemoryCleanupCallback,
    TimingCallback,
)
from training.config_loader import (
    build_cfg,
    build_checkpoint_dir,
    build_logger,
    build_output_dir,
    log_experiment_note_to_logger,
    parse_args,
    save_experiment_metadata,
    validate_required_paths,
)
from model.online_imgseq import resolve_online_imgseq_config
from training.data_builder import (
    build_hand_dataset,
    build_train_loader,
    build_val_loader,
    maybe_concat_datasets,
    maybe_wrap_full_image_prefetch,
    resolve_text_stripped_prob,
    resolve_train_sources,
    resolve_val_sources,
)

def get_distributed_context() -> tuple[int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size < 1:
        raise ValueError(f"WORLD_SIZE must be >= 1, got {world_size}")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"RANK must be in [0, {world_size}), got {rank}")
    return world_size, rank


def resolve_trainer_strategy(args: argparse.Namespace) -> str:
    if args.devices <= 1:
        return "auto"
    if args.strategy in {"auto", "ddp"}:
        # This model has conditional branches where some parameters may be unused
        # for a given batch/mode, so plain DDP is too strict.
        return "ddp_find_unused_parameters_true"
    return args.strategy

def main() -> None:
    args = parse_args()
    cfg = build_cfg(args)

    full_image_cfg = cfg.model.model_cfg.get("full_image_condition") or {}
    if str(full_image_cfg.get("feature_backend", "inline")).lower() == "remote_prefetch":
        # DataLoader workers inherit this key when their iterator is created;
        # the independent DINO process uses the same key for torch shared-memory
        # tensor handles returned over the control socket.
        from multiprocessing import current_process
        from model.full_image_feature_prefetch import DEFAULT_AUTHKEY

        current_process().authkey = DEFAULT_AUTHKEY

    effective_train_batch_size = cfg.train.batch_size
    effective_val_batch_size = cfg.val.batch_size
    effective_num_workers = cfg.train.num_workers
    effective_max_epochs = cfg.train.num_epochs
    effective_max_steps = int(cfg.train.get("max_steps", -1))
    effective_precision = cfg.runtime.precision
    effective_devices = cfg.runtime.devices
    effective_logger = args.logger or cfg.logging.get("logger", "tensorboard")
    effective_checkpoint_every_n_epochs = int(
        cfg.logging.get("checkpoint_every_n_epochs", 20)
    )
    effective_recovery_checkpoint_interval_minutes = float(
        cfg.logging.get("recovery_checkpoint_interval_minutes", 0)
    )
    effective_recovery_checkpoint_every_n_train_steps = int(
        cfg.logging.get("recovery_checkpoint_every_n_train_steps", 0)
    )

    args.train_batch_size = effective_train_batch_size
    args.train_batch_count_multiple = (
        int(cfg.train.accumulate_grad_batches)
        if cfg.train.get("align_accumulation_batches", False) else 1
    )
    args.train_allow_sub_sequence_epoch_sample_rate = bool(
        cfg.data.get("train_allow_sub_sequence_epoch_sample_rate", False)
    )
    args.val_batch_size = effective_val_batch_size
    args.num_workers = effective_num_workers
    args.max_epochs = effective_max_epochs
    args.max_steps = effective_max_steps
    args.precision = effective_precision
    args.devices = effective_devices
    args.logger = effective_logger
    args.checkpoint_every_n_epochs = effective_checkpoint_every_n_epochs
    args.recovery_checkpoint_interval_minutes = (
        effective_recovery_checkpoint_interval_minutes
    )
    args.recovery_checkpoint_every_n_train_steps = (
        effective_recovery_checkpoint_every_n_train_steps
    )
    args.scene_resize_short_side = OmegaConf.select(
        cfg,
        "model.pipeline.scene_encoder.resize_short_side",
    )
    args.scene_patch_size = OmegaConf.select(
        cfg,
        "model.pipeline.scene_encoder.patch_size",
        default=14,
    )
    args.scene_xyz_valid_downsample = bool(
        OmegaConf.select(
            cfg,
            "model.pipeline.scene_encoder.xyz_valid_downsample",
            default=False,
        )
    )
    args.scene_track_valid_hw = bool(
        args.scene_xyz_valid_downsample
        or OmegaConf.select(
            cfg,
            "model.pipeline.scene_encoder.xyz_anchor_enabled",
            default=False,
        )
        or OmegaConf.select(
            cfg,
            "model.pipeline.scene_encoder.spatial_2d_pe_enabled",
            default=False,
        )
        or OmegaConf.select(
            cfg,
            "model.pipeline.model_cfg.denoiser.coord_token_mode",
            default="none",
        )
        == "append_text_xyz"
    )
    args.keep_original_image_keys = False
    args.keep_original_xyzmap = bool(
        float(OmegaConf.select(cfg, "model.pipeline.args.weights.touch", default=0.0)) > 0.0
    )
    if args.devices < 1:
        raise ValueError("--devices must be >= 1.")
    if args.checkpoint_every_n_epochs < 1:
        raise ValueError("logging.checkpoint_every_n_epochs must be >= 1.")
    if args.recovery_checkpoint_interval_minutes < 0:
        raise ValueError(
            "logging.recovery_checkpoint_interval_minutes must be >= 0."
        )
    if args.recovery_checkpoint_every_n_train_steps < 0:
        raise ValueError(
            "logging.recovery_checkpoint_every_n_train_steps must be >= 0."
        )
    if (
        args.recovery_checkpoint_interval_minutes > 0
        and args.recovery_checkpoint_every_n_train_steps > 0
    ):
        raise ValueError(
            "Configure only one recovery checkpoint interval: minutes or "
            "train steps."
        )
    if args.batching_mode == "single" and (
        args.train_batch_size != 1 or args.val_batch_size != 1
    ):
        raise ValueError(
            "single batching mode requires both train.batch_size and val.batch_size to be 1."
        )
    train_sources = resolve_train_sources(cfg)
    val_sources = resolve_val_sources(cfg)
    raw_train_dataset_weights = cfg.data.get("train_dataset_weights")
    if raw_train_dataset_weights is None:
        source_weights = {
            str(source.name): float(source.weight)
            for source in train_sources
            if source.name is not None
            and source.weight is not None
            and float(source.weight) != 1.0
        }
        args.train_dataset_weights = source_weights or None
    else:
        args.train_dataset_weights = {
            str(dataset_name): float(weight)
            for dataset_name, weight in raw_train_dataset_weights.items()
        }
    if args.train_dataset_weights is not None and args.batching_mode != "dataset_length":
        raise ValueError(
            "data.train_dataset_weights is only supported with --batching-mode dataset_length."
        )
    reduced_epoch_sources = [
        source.name
        for source in train_sources
        if float(source.epoch_sample_rate) < 1.0
    ]
    if reduced_epoch_sources and args.batching_mode != "sequence":
        raise ValueError(
            "epoch_sample_rate requires --batching-mode sequence; configured "
            f"sources={reduced_epoch_sources}"
        )

    train_text_stripped_probs = {
        str(source.data_dir): (
            source.text_stripped_prob
            if source.text_stripped_prob is not None
            else resolve_text_stripped_prob(cfg, source.name, source.data_dir)
        )
        for source in train_sources
    }
    args.text_stripped_prob_by_train_source = train_text_stripped_probs
    output_dir = build_output_dir(cfg, args)
    checkpoint_dir = build_checkpoint_dir(cfg, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"[output] run_dir={output_dir}", flush=True)
    print(f"[output] checkpoint_dir={checkpoint_dir}", flush=True)

    # Include global rank and worker id in torch/random/numpy worker seeds so
    # stochastic per-sample visual-condition choices are independent in DDP.
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    if int(os.environ.get("RANK", "0")) == 0:
        save_experiment_metadata(
            output_dir=output_dir,
            cfg=cfg,
            args=args,
            train_sources=train_sources,
            val_sources=val_sources,
        )

    train_datasets = [
        build_hand_dataset(
            data_dir=source.data_dir,
            dataset_name=source.name,
            cfg=cfg,
            max_frames=source.max_frames,
            min_frames=source.min_frames,
            sequence_length_manifest=source.sequence_length_manifest,
            random_tail_before_downsample=(
                source.random_tail_before_downsample
            ),
            random_tail_epoch_sampling=source.random_tail_epoch_sampling,
            text_stripped_prob=train_text_stripped_probs[str(source.data_dir)],
            force_no_text=source.force_no_text,
            mask_scene_for_nonzero_window_start=(
                source.mask_scene_for_nonzero_window_start
            ),
            drop_last_materialized_window=(
                source.drop_last_materialized_window
            ),
            epoch_sample_rate=source.epoch_sample_rate,
            sliding_window=source.sliding_window,
            external_imgseq_root=source.external_imgseq_root,
            external_imgseq_mode=source.external_imgseq_mode,
            external_imgseq_required=source.external_imgseq_required,
            external_scene_root=source.external_scene_root,
            external_scene_required=source.external_scene_required,
            visual_condition=source.visual_condition,
            coordinate_sidecar_root=source.coordinate_sidecar_root,
            coordinate_sidecar_missing_policy=source.coordinate_sidecar_missing_policy,
            coordinate_text_mode=source.coordinate_text_mode,
            coordinate_text_sidecar_root=source.coordinate_text_sidecar_root,
            coordinate_text_sidecar_missing_policy=(
                source.coordinate_text_sidecar_missing_policy
            ),
        )
        for source in train_sources
    ]
    dataset = maybe_concat_datasets(train_datasets)
    train_loader = build_train_loader(dataset, args)

    val_loader = None
    if val_sources:
        _, val_online_imgseq_cfg = resolve_online_imgseq_config(
            cfg.model.model_cfg
        )
        val_online_da3_cfg = cfg.model.model_cfg.get("online_da3") or {}
        val_full_image_cfg = (
            cfg.model.model_cfg.get("full_image_condition") or {}
        )
        attach_online_eval_paths = bool(
            (
                val_online_imgseq_cfg is not None
                and val_online_imgseq_cfg.get("run_during_eval", False)
            )
            or val_online_da3_cfg.get("run_during_eval", False)
            or (
                val_full_image_cfg.get("enabled", False)
                and val_full_image_cfg.get("run_during_eval", True)
            )
        )
        val_datasets = [
            build_hand_dataset(
                data_dir=source.data_dir,
                dataset_name=source.name,
                cfg=cfg,
                max_frames=source.max_frames,
                min_frames=source.min_frames,
                sequence_length_manifest=source.sequence_length_manifest,
                random_tail_before_downsample=(
                    source.random_tail_before_downsample
                ),
                random_tail_epoch_sampling=source.random_tail_epoch_sampling,
                text_stripped_prob=None,
                force_no_text=source.force_no_text,
                mask_scene_for_nonzero_window_start=(
                    source.mask_scene_for_nonzero_window_start
                ),
                drop_last_materialized_window=(
                    source.drop_last_materialized_window
                ),
                epoch_sample_rate=source.epoch_sample_rate,
                sliding_window=source.sliding_window,
                external_imgseq_root=source.external_imgseq_root,
                external_imgseq_mode=source.external_imgseq_mode,
                external_imgseq_required=source.external_imgseq_required,
                external_scene_root=source.external_scene_root,
                external_scene_required=source.external_scene_required,
                visual_condition=source.visual_condition,
                coordinate_sidecar_root=source.coordinate_sidecar_root,
                coordinate_sidecar_missing_policy=source.coordinate_sidecar_missing_policy,
                coordinate_text_mode=source.coordinate_text_mode,
                coordinate_text_sidecar_root=source.coordinate_text_sidecar_root,
                coordinate_text_sidecar_missing_policy=(
                    source.coordinate_text_sidecar_missing_policy
                ),
                attach_online_hamer_paths=attach_online_eval_paths,
                is_training_source=False,
            )
            for source in val_sources
        ]
        val_dataset = maybe_concat_datasets(val_datasets)
        val_loader = build_val_loader(val_dataset, args)

    train_loader = maybe_wrap_full_image_prefetch(train_loader, cfg, args)
    val_loader = maybe_wrap_full_image_prefetch(val_loader, cfg, args)

    full_cfg = cfg.model.model_cfg.get("full_image_condition") or {}
    full_backend = str(full_cfg.get("feature_backend", "inline")).lower()
    if full_backend == "remote_prefetch":
        if bool(cfg.model.pipeline.scene_encoder.get("load_dinov2", True)):
            raise ValueError(
                "Remote DINO consumers must set "
                "model.pipeline.scene_encoder.load_dinov2=false"
            )
    elif full_backend == "sidecar":
        if not bool(cfg.model.pipeline.scene_encoder.get("load_dinov2", True)):
            raise ValueError(
                "Sidecar training keeps DINO enabled for the separate first-frame "
                "RGB+XYZ scene branch; set scene_encoder.load_dinov2=true"
            )

    model = instantiate(
        cfg.model,
        optimizer=cfg.optimizer,
        scheduler=cfg.scheduler,
        _recursive_=False,
    )
    if args.ckpt_path is not None and args.weights_only_ckpt_path is not None:
        raise ValueError("Use only one of --ckpt-path and --weights-only-ckpt-path")
    if args.weights_only_ckpt_path is not None:
        weights_path = Path(args.weights_only_ckpt_path).expanduser()
        if not weights_path.is_file():
            raise FileNotFoundError(f"Weights-only checkpoint not found: {weights_path}")
        try:
            checkpoint = torch.load(
                weights_path,
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
        except TypeError:
            checkpoint = torch.load(
                weights_path,
                map_location="cpu",
                weights_only=False,
            )
        model._pred_cam_checkpoint_path = str(weights_path)
        model.on_load_checkpoint(checkpoint)
        state_dict = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=True)
        del state_dict, checkpoint
        print(f"[checkpoint] loaded weights only from {weights_path}", flush=True)
    if args.ckpt_path is not None:
        # Lightning's on_load_checkpoint hook does not receive the source path.
        # Keep it only for validating legacy pred_cam stats against the run's
        # resolved config; it is not serialized as model state.
        model._pred_cam_checkpoint_path = str(args.ckpt_path)

    reconstruction_eval_cfg = cfg.val.get("reconstruction_eval", {})
    reconstruction_eval_enabled = bool(reconstruction_eval_cfg.get("enabled", False))
    checkpoint_monitor = "val_recon/ddim2/root_mm" if reconstruction_eval_enabled else "val_loss/total"
    checkpoint_filename = "step{step:06d}-ddim2_root{val_recon/ddim2/root_mm:.4f}" if reconstruction_eval_enabled else "epoch{epoch:02d}-val_loss_total{val_loss/total:.4f}"
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename=checkpoint_filename,
        monitor=checkpoint_monitor,
        mode="min",
        save_top_k=int(cfg.logging.get("save_top_k", 3)),
        # Avoid writing a second physical ~6 GiB archive for the same state.
        save_last="link",
        every_n_epochs=1 if reconstruction_eval_enabled else args.checkpoint_every_n_epochs,
        save_on_train_epoch_end=False if reconstruction_eval_enabled else None,
        auto_insert_metric_name=False,
    )
    from model.utils.recovery_checkpoint import build_recovery_checkpoint
    recovery_checkpoint_cb = build_recovery_checkpoint(checkpoint_dir, cfg.logging)

    logger = build_logger(args, output_dir)
    log_experiment_note_to_logger(logger, cfg, args, output_dir)

    progress_cb = TQDMProgressBar(
        refresh_rate=max(int(cfg.logging.get("progress_refresh_rate", 1)), 1)
    )
    epoch_progress_cb = EpochProgressPrinter()
    callbacks = [progress_cb, epoch_progress_cb]
    memory_cleanup_interval = int(cfg.runtime.get("memory_cleanup_interval", 0) or 0)
    if memory_cleanup_interval > 0:
        callbacks.append(MemoryCleanupCallback(cleanup_interval=memory_cleanup_interval))
    timing_cb = TimingCallback()
    callbacks.append(timing_cb)
    if reconstruction_eval_enabled:
        if val_loader is None:
            raise ValueError("Reconstruction checkpoint selection requires a validation loader")
        from script.low_noise_b_eval import LowNoiseReconstructionEvaluation
        callbacks.append(LowNoiseReconstructionEvaluation(reconstruction_eval_cfg, output_dir))
    if logger and cfg.scheduler.get("interval", "epoch") == "step":
        callbacks.append(LearningRateMonitor(logging_interval="step"))
    if not args.disable_checkpointing:
        callbacks.insert(0, checkpoint_cb)
        if recovery_checkpoint_cb is not None:
            callbacks.insert(1, recovery_checkpoint_cb)
    gradient_norm_cfg = cfg.logging.get("gradient_norm") or {}
    if bool(gradient_norm_cfg.get("enabled", False)):
        callbacks.append(
            GradientNormLoggingCallback(
                every_n_steps=int(gradient_norm_cfg.get("every_n_steps", 1)),
                log_module_norms=bool(gradient_norm_cfg.get("log_module_norms", True)),
            )
        )
    grouped_clip_cfg = cfg.train.get("grouped_gradient_clip") or {}
    if bool(grouped_clip_cfg.get("enabled", False)):
        if float(cfg.train.gradient_clip) != 0.0:
            raise ValueError(
                "train.gradient_clip must be 0 when grouped_gradient_clip is enabled"
            )
        callbacks.append(
            GroupedGradientClippingCallback(
                pred_cam_head_max_norm=float(
                    grouped_clip_cfg.get("pred_cam_head_max_norm", 0.5)
                ),
                other_max_norm=float(
                    grouped_clip_cfg.get("other_max_norm", 1.0)
                ),
                every_n_steps=int(grouped_clip_cfg.get("every_n_steps", 1)),
            )
        )

    trainer_kwargs = dict(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=args.devices,
        strategy=resolve_trainer_strategy(args),
        default_root_dir=str(output_dir),
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
        limit_train_batches=args.limit_train_batches,
        log_every_n_steps=cfg.logging.log_every_n_steps,
        accumulate_grad_batches=cfg.train.accumulate_grad_batches,
        gradient_clip_val=cfg.train.gradient_clip,
        callbacks=callbacks,
        logger=logger,
        enable_checkpointing=not args.disable_checkpointing,
        num_sanity_val_steps=-1 if reconstruction_eval_enabled else 0,
        precision=args.precision,
        use_distributed_sampler=args.batching_mode == "single",
    )

    if val_loader is not None:
        trainer_kwargs["limit_val_batches"] = args.limit_val_batches
        trainer_kwargs["check_val_every_n_epoch"] = cfg.val.check_val_every_n_epoch
        if reconstruction_eval_enabled:
            interval = int(reconstruction_eval_cfg.get("every_n_optimizer_steps", 250))
            if interval < 1:
                raise ValueError("Reconstruction evaluation interval must be positive")
            trainer_kwargs["check_val_every_n_epoch"] = None
            trainer_kwargs["val_check_interval"] = interval * int(cfg.train.accumulate_grad_batches)

    trainer = pl.Trainer(**trainer_kwargs)

    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=args.ckpt_path,
    )
    if args.save_final_checkpoint:
        final_checkpoint_path = checkpoint_dir / "final.ckpt"
        trainer.save_checkpoint(str(final_checkpoint_path))
        if trainer.is_global_zero:
            print("[checkpoint] saved final=" + str(final_checkpoint_path), flush=True)


if __name__ == "__main__":
    main()
