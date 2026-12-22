"""
Hand Diffusion Pipeline

Based on GENMO's genmo_diffusion.py but adapted for hand generation.

Supports two training modes:
1. Regression mode: Direct prediction from noise/zero input (warm-up)
2. Diffusion mode: Iterative denoising (main training)

Supports two inference modes:
1. Generation mode: Text-only condition (mask out visual conditions)
2. Reconstruction mode: All conditions (text + visual)

TODO/Modification points:
- Adjust diffusion hyperparameters in config (timesteps, noise schedule, etc.)
- Tune guidance scale for classifier-free guidance
- Add custom sampling strategies if needed
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from hydra.utils import instantiate

from model.diffusion_utils.model_util import create_gaussian_diffusion
from model.diffusion_utils.resample import create_named_schedule_sampler
from model.utils.net_utils import length_to_mask
from model.network.cfg_sampler import ClassifierFreeSampleModel


REGRESSION_XSTART_DATASETS = frozenset({"egodex", "show3d"})


def _resolve_training_noise_curriculum(cfg, num_timesteps):
    """Validate the optional low-noise curriculum without changing legacy runs."""
    curriculum = cfg.get("training_noise_curriculum", {})
    if curriculum is None:
        curriculum = {}
    if not hasattr(curriculum, "get"):
        raise TypeError("training_noise_curriculum must be a mapping")

    enabled = bool(curriculum.get("enabled", False))
    warmup_steps = int(curriculum.get("warmup_steps", 0))
    max_timestep = int(curriculum.get("max_timestep", num_timesteps - 1))
    if warmup_steps < 0:
        raise ValueError("training_noise_curriculum.warmup_steps must be non-negative")
    if enabled and warmup_steps == 0:
        raise ValueError(
            "training_noise_curriculum.warmup_steps must be positive when enabled"
        )
    if max_timestep < 0 or max_timestep >= num_timesteps:
        raise ValueError(
            "training_noise_curriculum.max_timestep must be in "
            f"[0, {num_timesteps - 1}], got {max_timestep}"
        )
    return {
        "enabled": enabled,
        "warmup_steps": warmup_steps,
        "max_timestep": max_timestep,
    }


def _resolve_go_consistency_teacher_config(args):
    """Resolve the diffusion GO teacher without changing the legacy default."""
    config = (
        args.get("go_consistency_diffusion_teacher")
        if hasattr(args, "get")
        else None
    )
    if config is None:
        config = {}
    if isinstance(config, str):
        config = {"mode": config}
    if not hasattr(config, "get"):
        raise TypeError("go_consistency_diffusion_teacher must be a mapping or string")

    mode = str(config.get("mode", "moving")).strip().lower()
    if mode not in {"moving", "ema"}:
        raise ValueError(
            "go_consistency_diffusion_teacher.mode must be 'moving' or 'ema', "
            f"got {mode!r}"
        )
    decay = float(config.get("ema_decay", 0.99))
    if not 0.0 <= decay < 1.0:
        raise ValueError(
            "go_consistency_diffusion_teacher.ema_decay must be in [0, 1)"
        )
    return {
        "mode": mode,
        "ema_decay": decay,
        "match_student_rng": bool(config.get("match_student_rng", True)),
    }


@torch.no_grad()
def _ema_update_module_(ema_module, source_module, decay):
    """In-place parameter EMA with exact-name checks and copied buffers."""
    decay = float(decay)
    if not 0.0 <= decay < 1.0:
        raise ValueError("EMA decay must be in [0, 1)")

    ema_parameters = dict(ema_module.named_parameters())
    source_parameters = dict(source_module.named_parameters())
    if ema_parameters.keys() != source_parameters.keys():
        raise ValueError("EMA/source parameter structures differ")
    for name, ema_parameter in ema_parameters.items():
        source_parameter = source_parameters[name].detach().to(ema_parameter)
        ema_parameter.mul_(decay).add_(source_parameter, alpha=1.0 - decay)

    ema_buffers = dict(ema_module.named_buffers())
    source_buffers = dict(source_module.named_buffers())
    if ema_buffers.keys() != source_buffers.keys():
        raise ValueError("EMA/source buffer structures differ")
    for name, ema_buffer in ema_buffers.items():
        ema_buffer.copy_(source_buffers[name].detach().to(ema_buffer))


class HandDiffusion(nn.Module):
    """
    Diffusion pipeline for hand motion generation

    Training:
        - Regression mode: t=T_max, input=zero/noise -> predict x_0
        - Diffusion mode: random t, input=noisy x_t -> predict x_0

    Inference:
        - Generation: text only (mask visual conditions)
        - Reconstruction: text + visual conditions
    """

    def __init__(
        self,
        model_cfg,           # Config for denoiser and diffusion
        max_len=120,         # Max sequence length
        latent_dim=512,      # Latent dimension
        dropout=0.1,
        args=None,           # Additional arguments
        **kwargs,
    ):
        super().__init__()

        self.model_cfg = model_cfg
        self.args = args if args is not None else {}
        self.max_len = max_len
        self.latent_dim = latent_dim

        # Regression input type: "zero" or "normal" noise
        self.regression_input_type = self.args.get("regression_input_type", "zero")

        # Initialize denoiser
        # Check if already instantiated (when parent uses _recursive_=False)
        if hasattr(self.model_cfg.denoiser, '_target_'):
            self.denoiser = instantiate(self.model_cfg.denoiser)
        else:
            # Already instantiated by Hydra
            self.denoiser = self.model_cfg.denoiser

        go_teacher_cfg = _resolve_go_consistency_teacher_config(self.args)
        self.go_consistency_teacher_mode = go_teacher_cfg["mode"]
        self.go_consistency_teacher_ema_decay = go_teacher_cfg["ema_decay"]
        self.go_consistency_teacher_match_student_rng = go_teacher_cfg[
            "match_student_rng"
        ]
        if self.go_consistency_teacher_mode == "ema":
            self.go_consistency_ema_denoiser = deepcopy(self.denoiser)
            self.go_consistency_ema_denoiser.requires_grad_(False)
            self.register_buffer(
                "go_consistency_ema_updates",
                torch.zeros((), dtype=torch.long),
            )
        else:
            self.go_consistency_ema_denoiser = None

        # Initialize diffusion process
        self.init_diffusion()

    @torch.no_grad()
    def update_go_consistency_ema(self):
        """Update the EMA target once, immediately after an optimizer step."""
        if self.go_consistency_ema_denoiser is None:
            return
        _ema_update_module_(
            self.go_consistency_ema_denoiser,
            self.denoiser,
            self.go_consistency_teacher_ema_decay,
        )
        self.go_consistency_ema_updates.add_(1)

    def init_diffusion(self):
        """Initialize Gaussian diffusion for training and testing"""
        # Training diffusion
        self.train_diffusion = create_gaussian_diffusion(
            self.model_cfg.diffusion, training=True
        )

        # Test diffusion (for reconstruction)
        self.test_diffusion = create_gaussian_diffusion(
            self.model_cfg.diffusion, training=False
        )

        # Generation-only diffusion (potentially different timestep respacing)
        gen_only_diffusion = deepcopy(self.model_cfg.diffusion)
        gen_only_diffusion.test_timestep_respacing = self.model_cfg.diffusion.get(
            "gen_only_test_timestep_respacing", "50"
        )
        self.test_gen_only_diffusion = create_gaussian_diffusion(
            gen_only_diffusion, training=False
        )

        # Schedule sampler for training
        self.schedule_sampler = create_named_schedule_sampler(
            self.model_cfg.diffusion.schedule_sampler_type, self.train_diffusion
        )
        self.training_noise_curriculum = _resolve_training_noise_curriculum(
            self.model_cfg.diffusion,
            self.train_diffusion.num_timesteps,
        )

    def _sample_training_timesteps(self, batch_size, device, inputs):
        """Use low-noise timesteps initially, then restore the configured sampler."""
        override = inputs.get("_low_noise_b_timesteps")
        if override is not None:
            from model.utils.low_noise_supervision import settings
            cfg = settings(self.args, self.train_diffusion.num_timesteps)
            if cfg is None or not torch.is_tensor(override):
                raise ValueError("Low-noise timestep override requires the B experiment")
            if override.shape != (batch_size,) or override.dtype != torch.long:
                raise ValueError("Low-noise timesteps must be a LongTensor of shape (B,)")
            if bool(((override < 0) | (override > cfg[0])).any()):
                raise ValueError("Low-noise timestep override outside configured range")
            return override.to(device), torch.ones(batch_size, device=device), False
        curriculum = self.training_noise_curriculum
        global_step = int(inputs.get("_global_step", 0))
        active = curriculum["enabled"] and global_step < curriculum["warmup_steps"]
        if not active:
            t, t_weights = self.schedule_sampler.sample(batch_size, device)
            return t, t_weights, False

        # Diffusion timesteps are zero-indexed: smaller t means less noise.
        t = torch.randint(
            low=0,
            high=curriculum["max_timestep"] + 1,
            size=(batch_size,),
            device=device,
        )
        t_weights = torch.ones(batch_size, device=device)
        return t, t_weights, True

    def _build_denoiser_kwargs(self, inputs, B, L):
        length = inputs["length"]
        f_cond = inputs["f_cond"]
        vis_mask = length_to_mask(length, L)  # (B, L)

        return {
            "y": {
                "text": inputs.get("caption", [""] * B),
                "f_cond": f_cond,
                "camera_projection": inputs.get("camera_projection"),
                "camera_projection_inv": inputs.get("camera_projection_inv"),
                "camera_valid": inputs.get("camera_valid"),
                "encoded_text": inputs.get("encoded_text"),
                "text_frame_mask": inputs.get("text_frame_mask"),
                "scene_tokens": inputs.get("scene_tokens"),
                "scene_xyz_resized": inputs.get("scene_xyz_resized"),
                "scene_spatial_size": inputs.get("scene_spatial_size"),
                "scene_valid_hw": inputs.get("scene_valid_hw"),
                "has_text_sample": inputs.get("has_text_sample"),
                "has_scene_sample": inputs.get("has_scene_sample"),
                "coord_ratio": inputs.get("coord_ratio"),
                "coord_mask": inputs.get("coord_mask"),
                "coord_xyz": inputs.get("coord_xyz"),
                "coord_xyz_mask": inputs.get("coord_xyz_mask"),
                "has_coord_sample": inputs.get("has_coord_sample"),
                "target_token_span_mask": inputs.get("target_token_span_mask"),
                "target_bbox": inputs.get("target_bbox"),
                "target_bbox_mask": inputs.get("target_bbox_mask"),
                "mano0_tokens": inputs.get("mano0_tokens"),
                "mask": vis_mask,
                "length": length,
            },
            "inputs": inputs,
        }

    def _deterministic_noise_like(self, ref_tensor, seed):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        noise = torch.randn(
            ref_tensor.shape,
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        return noise.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

    def _current_mix_prob(self, cfg, inputs):
        prob = float(cfg.get("prob", 0.0))
        warmup_steps = int(cfg.get("warmup_steps", 0))
        if warmup_steps <= 0:
            return prob

        global_step = int(inputs.get("_global_step", 0))
        warmup_ratio = min(max(global_step / float(warmup_steps), 0.0), 1.0)
        return prob * warmup_ratio

    def _sample_level_2d_only_mask(self, inputs, B, device):
        mask_dict = inputs.get("mask", {})
        if not isinstance(mask_dict, dict) or "2d_only" not in mask_dict:
            return torch.zeros(B, dtype=torch.bool, device=device)

        mask = mask_dict["2d_only"].to(device=device, dtype=torch.bool)
        if mask.dim() == 0:
            return mask.expand(B)
        if mask.shape[0] != B:
            return torch.zeros(B, dtype=torch.bool, device=device)
        if mask.dim() == 1:
            return mask
        return mask.reshape(B, -1).any(dim=1)

    @staticmethod
    def _sample_level_bool_mask(mask_dict, key, B, device, default):
        value = mask_dict.get(key)
        if value is None:
            return torch.full((B,), default, dtype=torch.bool, device=device)
        value = torch.as_tensor(value, dtype=torch.bool, device=device)
        if value.ndim == 0:
            return value.expand(B)
        if value.shape[0] != B:
            raise ValueError(
                f"Expected mask['{key}'] first dimension {B}, got {tuple(value.shape)}"
            )
        if value.ndim == 1:
            return value
        return value.reshape(B, -1).all(dim=1)

    @staticmethod
    def _sample_level_dataset_mask_values(inputs, B, dataset_ids):
        metadata = inputs.get("meta")
        if not isinstance(metadata, (list, tuple)) or len(metadata) != B:
            return None

        normalized_ids = {str(dataset_id).strip().lower() for dataset_id in dataset_ids}
        matches = []
        for sample_meta in metadata:
            dataset_id = sample_meta.get("dataset_id", "") if isinstance(sample_meta, dict) else ""
            if isinstance(dataset_id, bytes):
                dataset_id = dataset_id.decode("utf-8")
            matches.append(str(dataset_id).strip().lower() in normalized_ids)
        return matches

    @classmethod
    def _sample_level_dataset_mask(cls, inputs, B, device, dataset_ids):
        matches = cls._sample_level_dataset_mask_values(inputs, B, dataset_ids)
        if matches is None:
            return torch.zeros(B, dtype=torch.bool, device=device)
        return torch.tensor(matches, dtype=torch.bool, device=device)

    def _forced_regression_xstart_mask_with_any(self, inputs, B, device):
        """Select joint-only EgoDex/SHOW3D samples and report whether any exist without GPU sync."""
        mask_dict = inputs.get("mask", {})
        if not isinstance(mask_dict, dict):
            return torch.zeros(B, dtype=torch.bool, device=device), False
        matches = self._sample_level_dataset_mask_values(
            inputs,
            B,
            REGRESSION_XSTART_DATASETS,
        )
        if not matches or not any(matches):
            return torch.zeros(B, dtype=torch.bool, device=device), False
        dataset_mask = torch.tensor(matches, dtype=torch.bool, device=device)
        has_joint3d = self._sample_level_bool_mask(
            mask_dict, "has_joint3d", B, device, False
        )
        has_mano = self._sample_level_bool_mask(
            mask_dict, "has_mano", B, device, True
        )
        forced_mask = dataset_mask & has_joint3d & ~has_mano
        return forced_mask, bool(forced_mask.any().item())

    def _forced_regression_xstart_mask(self, inputs, B, device):
        """Select joint-only EgoDex/SHOW3D samples whose noisy input uses regression x0."""
        forced_mask, _ = self._forced_regression_xstart_mask_with_any(inputs, B, device)
        return forced_mask

    def _build_xstart_anchor(self, inputs, motion, t, deterministic):
        cfg = self.args.get("diffusion_xstart_mix", {})
        B = motion.shape[0]
        device = motion.device
        gt_anchor = motion
        if "_low_noise_b_timesteps" in inputs:
            has_mano = self._sample_level_bool_mask(inputs.get("mask", {}), "has_mano", B, device, True)
            only_2d = self._sample_level_2d_only_mask(inputs, B, device)
            if not bool(has_mano.all()) or bool(only_2d.any()):
                raise ValueError("B requires genuine MANO ground truth")
            return motion, torch.zeros(B, dtype=torch.bool, device=device)
        forced_mask, has_any_forced = self._forced_regression_xstart_mask_with_any(
            inputs, B, device
        )
        source_mask = forced_mask.clone()

        regression_outputs = inputs.get("regression_outputs")
        model_output = regression_outputs.get("model_output", {}) if regression_outputs else {}
        reg_anchor = model_output.get("pred_x_start")
        valid_reg_anchor = reg_anchor is not None and reg_anchor.shape == motion.shape

        if has_any_forced and not valid_reg_anchor:
            forced_datasets = sorted(
                {
                    str(sample_meta.get("dataset_id", "")).strip().lower()
                    for sample_meta, forced in zip(inputs.get("meta", []), forced_mask.tolist())
                    if forced and isinstance(sample_meta, dict)
                }
            )
            raise RuntimeError(
                "Diffusion for joint-only EgoDex/SHOW3D samples requires a matching "
                "regression pred_x_start before noising; missing for "
                f"datasets={forced_datasets or ['unknown']}."
            )

        # This only changes the forward-diffusion input.  `motion`, `target_x`,
        # and `target_x_mask` remain untouched and continue to define losses.
        anchor = gt_anchor
        if has_any_forced:
            anchor = torch.where(
                forced_mask[:, None, None],
                reg_anchor.detach(),
                anchor,
            )

        if deterministic or not cfg.get("enabled", False):
            return anchor, source_mask

        if not valid_reg_anchor:
            return anchor, source_mask

        prob = self._current_mix_prob(cfg, inputs)
        if prob <= 0.0:
            return anchor, source_mask

        t_denom = max(self.train_diffusion.num_timesteps - 1, 1)
        min_t_ratio = float(cfg.get("min_t_ratio", 0.0))
        high_noise_mask = (t.float() / float(t_denom)) >= min_t_ratio
        random_mask = torch.rand(B, device=device) < prob
        sampled_mix_mask = random_mask & high_noise_mask & ~forced_mask

        if cfg.get("exclude_2d_only", True):
            sampled_mix_mask = sampled_mix_mask & ~self._sample_level_2d_only_mask(
                inputs, B, device
            )

        if cfg.get("detach", True):
            reg_anchor = reg_anchor.detach()

        anchor = torch.where(sampled_mix_mask[:, None, None], reg_anchor, anchor)
        source_mask = source_mask | sampled_mix_mask
        return anchor, source_mask

    def _loss_timestep_weights(self, diffusion, t, deterministic):
        cfg = self.args.get("diffusion_t_loss_weight", {})
        if deterministic or not cfg.get("enabled", False):
            return torch.ones(t.shape[0], device=t.device, dtype=torch.float32)

        weight_type = cfg.get("type", "p2")
        t_denom = float(max(diffusion.num_timesteps - 1, 1))

        def compute_weights(t_values):
            t_ratio = t_values.float() / t_denom
            if weight_type == "p2":
                alphas_cumprod = torch.as_tensor(
                    diffusion.alphas_cumprod,
                    device=t_values.device,
                    dtype=torch.float32,
                )
                alpha = alphas_cumprod.index_select(0, t_values).clamp(
                    min=1e-8,
                    max=1.0 - 1e-8,
                )
                snr = alpha / (1.0 - alpha)
                gamma = float(cfg.get("gamma", 1.0))
                k = float(cfg.get("k", 1.0))
                return torch.pow(k + snr, -gamma)
            if weight_type == "late":
                power = float(cfg.get("late_power", 1.0))
                return torch.pow(t_ratio.clamp(min=0.0), power)
            if weight_type == "early":
                power = float(cfg.get("early_power", 1.0))
                return torch.pow((1.0 - t_ratio).clamp(min=0.0), power)
            if weight_type == "piecewise":
                weights = torch.ones_like(t_ratio)
                assigned = torch.zeros_like(t_ratio, dtype=torch.bool)
                bins = cfg.get("bins", [])
                for bin_cfg in bins:
                    max_t_ratio = float(bin_cfg.get("max_t_ratio", 1.0))
                    bin_weight = float(bin_cfg.get("weight", 1.0))
                    bin_mask = (t_ratio <= max_t_ratio) & ~assigned
                    weights = torch.where(
                        bin_mask,
                        weights.new_tensor(bin_weight),
                        weights,
                    )
                    assigned = assigned | bin_mask
                return weights
            raise ValueError(f"Unknown diffusion_t_loss_weight type: {weight_type}")

        def clamp_weights(weights):
            return weights.clamp(
                min=float(cfg.get("min_weight", 0.0)),
                max=float(cfg.get("max_weight", 10.0)),
            )

        weights = clamp_weights(compute_weights(t))

        if cfg.get("normalize_mean", True):
            all_t = torch.arange(diffusion.num_timesteps, device=t.device)
            norm = clamp_weights(compute_weights(all_t)).mean().clamp_min(1e-8)
            weights = weights / norm

        return weights

    def _forward_loss(self, inputs, mode, deterministic):
        diffusion = self.train_diffusion
        length = inputs["length"]
        motion = inputs["motion"]  # (B, L, D) - encoded MANO params
        B, L, D = motion.shape

        denoiser_kwargs = self._build_denoiser_kwargs(inputs, B, L)
        noise_curriculum_active = False

        # Mode-specific processing
        if mode == "regression":
            # Regression: predict from noise/zero at t=T_max
            t = (
                (torch.ones(B) * (diffusion.original_num_steps - 1))
                .long()
                .to(motion.device)
            )
            t_weights = torch.ones(B).to(motion.device)
            x_start = motion
            xstart_anchor = x_start
            xstart_reg_mask = torch.zeros(B, dtype=torch.bool, device=motion.device)
            loss_t_weights = torch.ones(B, device=motion.device)

            if self.regression_input_type == "zero":
                x_t = torch.zeros_like(motion)
            elif self.regression_input_type == "normal":
                if deterministic:
                    x_t = self._deterministic_noise_like(motion, seed=17)
                else:
                    x_t = torch.randn_like(motion)
            else:
                raise ValueError(f"Unknown regression_input_type: {self.regression_input_type}")

        elif mode == "diffusion":
            x_start = motion.clone()
            if deterministic:
                t = torch.full(
                    (B,),
                    diffusion.original_num_steps // 2,
                    device=motion.device,
                    dtype=torch.long,
                )
                t_weights = torch.ones(B, device=motion.device)
                noise = self._deterministic_noise_like(x_start, seed=17)
            else:
                # Diffusion: denoise from random timestep
                t, t_weights, noise_curriculum_active = (
                    self._sample_training_timesteps(B, motion.device, inputs)
                )
                noise = torch.randn_like(x_start)
            xstart_anchor, xstart_reg_mask = self._build_xstart_anchor(
                inputs,
                x_start,
                t,
                deterministic=deterministic,
            )
            loss_t_weights = self._loss_timestep_weights(
                diffusion,
                t,
                deterministic=deterministic,
            )
            x_t = self.train_diffusion.q_sample(xstart_anchor, t, noise=noise)

        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Denoise.  For the EMA ablation, replay the exact student RNG state in
        # the frozen teacher forward, then restore the post-student RNG state.
        # This keeps dropout masks identical and prevents the extra forward from
        # perturbing subsequent training randomness.
        use_ema_teacher = (
            mode == "diffusion" and self.go_consistency_ema_denoiser is not None
        )
        pre_student_cpu_rng = None
        pre_student_cuda_rng = None
        if use_ema_teacher and self.go_consistency_teacher_match_student_rng:
            pre_student_cpu_rng = torch.get_rng_state()
            if x_t.is_cuda:
                pre_student_cuda_rng = torch.cuda.get_rng_state(x_t.device)

        denoise_out = self.denoiser(
            x_t,
            diffusion._scale_timesteps(t),
            return_aux=False,
            **denoiser_kwargs
        )

        go_teacher_pred_x_start = None
        if use_ema_teacher:
            teacher = self.go_consistency_ema_denoiser
            teacher.train(self.denoiser.training)
            rng_devices = [x_t.device] if x_t.is_cuda else []
            with torch.random.fork_rng(devices=rng_devices, enabled=True):
                if self.go_consistency_teacher_match_student_rng:
                    torch.set_rng_state(pre_student_cpu_rng)
                    if pre_student_cuda_rng is not None:
                        torch.cuda.set_rng_state(
                            pre_student_cuda_rng,
                            device=x_t.device,
                        )
                with torch.no_grad():
                    teacher_out = teacher(
                        x_t,
                        diffusion._scale_timesteps(t),
                        return_aux=False,
                        **denoiser_kwargs,
                    )
            go_teacher_pred_x_start = teacher_out["pred_x_start"].detach()

        unit_sample_weights = bool(
            mode != "diffusion"
            or (
                (
                    deterministic
                    or noise_curriculum_active
                    or "_low_noise_b_timesteps" in inputs
                    or getattr(self.model_cfg.diffusion, "schedule_sampler_type", "") == "uniform"
                )
                and (
                    deterministic
                    or not self.args.get("diffusion_t_loss_weight", {}).get("enabled", False)
                )
            )
        )
        # Prepare output
        output = {
            "target_x_start": x_start,
            "xstart_anchor": xstart_anchor,
            "xstart_reg_mask": xstart_reg_mask,
            "xstart_reg_ratio": xstart_reg_mask.float().mean(),
            "t": t,
            # Keep the unscaled training-noise level available to auxiliary
            # losses. t=0 is clean and t_ratio=1 is the noisiest endpoint.
            "t_ratio": t.float() / float(max(diffusion.num_timesteps - 1, 1)),
            "t_weights": t_weights,
            "_unit_sample_weights": unit_sample_weights,
            "loss_t_weights": loss_t_weights,
            "loss_t_weight_mean": loss_t_weights.mean(),
            "t_mean": t.float().mean(),
            "noise_curriculum_active": t.new_tensor(
                float(noise_curriculum_active), dtype=torch.float32
            ),
        }
        output.update(denoise_out)
        if mode == "diffusion" and not deterministic and self.training:
            cf = self._counterfactual_text_contrast(
                inputs, denoiser_kwargs, x_t, t, x_start,
                denoise_out.get("pred_x_start"), xstart_reg_mask, diffusion,
            )
            if cf is not None:
                output.update(cf)
        if go_teacher_pred_x_start is not None:
            output[
                "go_consistency_teacher_pred_x_start"
            ] = go_teacher_pred_x_start
            output["go_consistency_teacher_ema_updates"] = (
                self.go_consistency_ema_updates.detach().float()
            )

        return output

    _CF_SWAP_KEYS = (
        "encoded_text", "text_frame_mask", "coord_ratio", "coord_mask", "coord_xyz",
        "coord_xyz_mask", "has_coord_sample", "target_token_span_mask", "target_bbox", "target_bbox_mask",
    )

    def _counterfactual_text_contrast(self, inputs, denoiser_kwargs, x_t, t, x_start, pred_pos, reg_mask, diffusion):
        """Counterfactual text contrast (opt-in, default off).

        Re-runs the denoiser on the SAME noisy motion / scene / mano0 but with the text (+<TGT> coords) of another
        text sample in the batch. Hinge on the log error ratio asks the correct prompt to explain the GT at least
        (1+margin)x better than a wrong prompt, penalising "same trajectory whatever the text" scene shortcuts.
        Bounded: zero loss once the ratio is satisfied, so wrong-text outputs are not pushed arbitrarily far.
        """
        cfg = self.args.get("cf_text_contrast", None) or {}
        if not bool(cfg.get("enabled", False)) or pred_pos is None:
            return None
        # Rank-consistent gating (every k-th diffusion forward) so logged keys match across DDP ranks.
        every_k = max(int(cfg.get("every_k_steps", 2)), 1)
        self._cf_calls = int(getattr(self, "_cf_calls", 0)) + 1
        if (self._cf_calls - 1) % every_k != 0:
            return None
        zero = 0.0 * pred_pos.float().sum()
        empty = {"cf_contrast_loss": zero, "cf_neg_pos_ratio": zero.detach() + 1.0, "cf_active_frac": zero.detach()}
        y = denoiser_kwargs["y"]
        has_txt = y.get("has_text_sample")
        if not torch.is_tensor(has_txt) or not torch.is_tensor(y.get("encoded_text")):
            return empty
        B = x_t.shape[0]
        dev = x_t.device
        elig = has_txt.to(device=dev, dtype=torch.bool).clone()
        has_scn = y.get("has_scene_sample")
        if torch.is_tensor(has_scn):
            elig &= has_scn.to(device=dev, dtype=torch.bool)
        t_ratio = t.float() / float(max(diffusion.num_timesteps - 1, 1))
        elig &= t_ratio >= float(cfg.get("t_ratio_min", 0.2))
        elig &= ~reg_mask.to(device=dev, dtype=torch.bool)
        idx = elig.nonzero(as_tuple=False).flatten()
        if idx.numel() < 2:
            return empty
        src = idx.roll(1)  # derangement within eligible rows
        y_neg = dict(y)
        for k in self._CF_SWAP_KEYS:
            v = y.get(k)
            if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == B:
                nv = v.clone()
                nv[idx] = v[src]
                y_neg[k] = nv
        txt = y.get("text")
        if isinstance(txt, (list, tuple)) and len(txt) == B:
            txt = list(txt)
            orig = list(txt)
            for i, s in zip(idx.tolist(), src.tolist()):
                txt[i] = orig[s]
            y_neg["text"] = txt
        kw_neg = dict(denoiser_kwargs)
        kw_neg["y"] = y_neg
        out_neg = self.denoiser(x_t, diffusion._scale_timesteps(t), return_aux=False, **kw_neg)
        pred_neg = out_neg["pred_x_start"]

        m = inputs.get("target_x_mask")
        m = torch.ones_like(x_start, dtype=torch.bool) if not torch.is_tensor(m) else m.to(dev).bool()
        m = m & length_to_mask(inputs["length"], x_start.shape[1]).to(dev)[..., None]
        mf = m.float()
        denom = mf.sum(dim=(1, 2)).clamp_min(1.0)
        tgt = x_start.float()
        e_pos = ((pred_pos.float() - tgt).pow(2) * mf).sum(dim=(1, 2)) / denom
        e_neg = ((pred_neg.float() - tgt).pow(2) * mf).sum(dim=(1, 2)) / denom
        eps = 1e-6
        margin = float(cfg.get("margin", 0.5))
        hinge = F.relu(torch.log(e_pos + eps) - torch.log(e_neg + eps) + math.log1p(margin))
        sel = torch.zeros(B, dtype=torch.bool, device=dev)
        sel[idx] = True
        loss = (hinge * sel.float()).sum() / sel.float().sum()
        with torch.no_grad():
            ratio = (e_neg[sel] / (e_pos[sel] + eps)).mean()
            active = (hinge[sel] > 0).float().mean()
        return {"cf_contrast_loss": loss, "cf_neg_pos_ratio": ratio, "cf_active_frac": active}

    def forward_train(self, inputs, mode):
        """
        Training forward pass

        Args:
            inputs: dict with:
                - motion: (B, L, D) - target motion (encoded MANO params)
                - f_cond: (B, L, latent_dim) - frame conditions
                - encoded_text: (B, max_text_len, text_dim) - text features
                - scene_tokens: (B, L, N_scene, scene_dim) - scene features
                - mask: dict with validity masks
                - length: (B,) - sequence lengths
            mode: "regression" or "diffusion"

        Returns:
            dict with:
                - pred_x_start: (B, L, D) - predicted clean motion
                - target_x_start: (B, L, D) - target clean motion
                - loss: scalar - training loss
        """
        assert self.training or not torch.is_grad_enabled(), (
            "forward_train should only be called during training "
            "or during no-grad evaluation for loss computation"
        )
        return self._forward_loss(inputs, mode=mode, deterministic=False)

    def forward_val_loss(self, inputs, mode):
        """Deterministic validation-loss forward used for stable checkpoint selection."""
        return self._forward_loss(inputs, mode=mode, deterministic=True)

    def forward_regression_test(self, inputs):
        """Run deterministic single-pass regression inference."""
        assert not self.training, "forward_regression_test should only be called during inference"
        return self._forward_loss(inputs, mode="regression", deterministic=True)

    def forward_test(self, inputs, progress=False):
        """
        Test/inference forward pass

        Args:
            inputs: dict with conditions
            progress: whether to show progress bar

        Returns:
            dict with:
                - pred_x_start: (B, L, D) - predicted motion
                - sample: (B, L, D) - final sample
        """
        assert not self.training, "forward_test should only be called during inference"

        # Choose diffusion based on mode
        test_mode = inputs.get("mode", "default")
        if test_mode in ("generation", "generation_cliffcam", "generation_wrist"):
            diffusion = self.test_gen_only_diffusion
        else:
            diffusion = self.test_diffusion

        length = inputs["length"]
        B, L = inputs["B"], inputs["L"]
        motion = inputs["motion"]  # Initial motion (usually zeros)
        f_cond = inputs["f_cond"]
        f_uncond = inputs.get("f_uncond", f_cond)  # For classifier-free guidance

        vis_mask = length_to_mask(length, L)

        # Prepare denoiser kwargs
        denoiser_kwargs = {
            "y": {
                "text": inputs.get("caption", [""] * B),
                "f_cond": f_cond,
                "f_uncond": f_uncond,
                "camera_projection": inputs.get("camera_projection"),
                "camera_projection_inv": inputs.get("camera_projection_inv"),
                "camera_valid": inputs.get("camera_valid"),
                "camera_valid_uncond": inputs.get("camera_valid_uncond"),
                "encoded_text": inputs.get("encoded_text"),
                "text_frame_mask": inputs.get("text_frame_mask"),
                "scene_tokens": inputs.get("scene_tokens"),
                "scene_xyz_resized": inputs.get("scene_xyz_resized"),
                "scene_spatial_size": inputs.get("scene_spatial_size"),
                "scene_valid_hw": inputs.get("scene_valid_hw"),
                "has_text_sample": inputs.get("has_text_sample"),
                "has_scene_sample": inputs.get("has_scene_sample"),
                "coord_ratio": inputs.get("coord_ratio"),
                "coord_mask": inputs.get("coord_mask"),
                "coord_xyz": inputs.get("coord_xyz"),
                "coord_xyz_mask": inputs.get("coord_xyz_mask"),
                "has_coord_sample": inputs.get("has_coord_sample"),
                "target_token_span_mask": inputs.get("target_token_span_mask"),
                "target_bbox": inputs.get("target_bbox"),
                "target_bbox_mask": inputs.get("target_bbox_mask"),
                "mano0_tokens": inputs.get("mano0_tokens"),
                "mask": vis_mask,
                "length": length,
            },
            "inputs": inputs,
        }

        # Classifier-free guidance
        if self.args.get("use_cfg_sampler_for_gen", False):
            denoiser = ClassifierFreeSampleModel(
                self.denoiser,
                strict_text_uncond=bool(
                    self.args.get("cfg_strict_text_uncond", False)
                ),
            ) # 加上cfg之后的denoiser
            denoiser_kwargs["y"]["scale"] = self.model_cfg.diffusion.guidance_param
        else:
            denoiser = self.denoiser

        # Sampling method
        diff_sampler = self.model_cfg.diffusion.get("sampler", "ddim")
        if diff_sampler == "ddim":
            sample_fn = diffusion.ddim_sample_loop_with_aux
            kwargs = {"eta": self.model_cfg.diffusion.ddim_eta}
        else:
            raise NotImplementedError(f"Sampler {diff_sampler} not implemented")

        # Initial noise
        if self.args.get("force_zero_noise", False):
            noise = torch.zeros_like(motion)
        else:
            noise = torch.randn_like(motion)

        # Sample
        denoise_out = sample_fn(
            denoiser,
            motion.shape,
            clip_denoised=False,
            model_kwargs=denoiser_kwargs,
            skip_timesteps=0,
            init_image=None,
            progress=progress,
            dump_steps=None,
            noise=noise,
            const_noise=False,
            **kwargs,
        )

        output = {
            "pred_x_start": denoise_out["pred_xstart"],
            "pred_cam": denoise_out.get("pred_cam"),
        }
        return output

    def forward(
        self,
        inputs,
        train=False,
        mode=None,
        **kwargs
    ):
        """
        Main forward pass

        Args:
            inputs: input dict
            train: training or inference
            mode: "regression" or "diffusion" (for training)

        Returns:
            output dict
        """
        if train:
            return self.forward_train(inputs, mode=mode)
        else:
            return self.forward_test(inputs, **kwargs)


# TODO: Modification points
"""
1. Diffusion Hyperparameters (in config file):
   - num_diffusion_timesteps: 1000 (default)
   - noise_schedule: "linear" or "cosine"
   - test_timestep_respacing: "50" or "100" (fewer steps = faster)
   - Location: conf/model/diffusion.yaml

2. Classifier-Free Guidance Scale (line ~200):
   - Current: guidance_param in config
   - Tune: Try 1.0 (no guidance), 2.0, 5.0, 7.5
   - Higher = stronger text conditioning
   - Location: self.model_cfg.diffusion.guidance_param

3. Regression Input Type (line ~90):
   - Current: "zero" (start from zeros)
   - Alternative: "normal" (start from Gaussian noise)
   - Location: self.regression_input_type

4. Schedule Sampler (line ~70):
   - Current: from config (usually "uniform")
   - Alternative: "loss-second-moment" (adaptive)
   - Location: self.model_cfg.diffusion.schedule_sampler_type

5. Generation vs Reconstruction Modes (line ~170):
   - Add custom logic to mask conditions based on mode
   - Location: forward_test, before denoiser_kwargs
"""
