"""Hand Pipeline - Main pipeline for dual-hand MANO motion generation, infilling, and reconstruction."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.utils import instantiate

from model.hand_diffusion import HandDiffusion
from model.losses import common as _losses_common
from model.losses import consistency as _losses_consistency
from model.losses import anatomy_touch as _losses_anatomy_touch
from model.losses.anatomy_touch import compute_extra_anatomy_loss
from model.losses.common import (
    _exclude_simple_motion_fields,
    _expand_valid_hand_mask_to_motion,
    _gate_go_c_motion_mask_by_f_imgseq,
    _get_mano_sample_mask,
    _get_safe_bbx_xys,
    _get_safe_pred_cam,
    _get_valid_hand_mask,
    _mask_hot3d_left_beta_simple_target,
    _mask_previous_delta_motion_targets,
    _masked_mean,
    _masked_mean_per_sample,
    masked_mean_grouping,
)
from model.losses.consistency import _maybe_attach_global_orient_c0
from model.losses.global_world import compute_extra_global_loss
from model.losses.incam import compute_extra_incam_loss

# Re-export loss helpers for backward compatibility with unit tests & evaluation tools
for _loss_mod in (_losses_common, _losses_consistency, _losses_anatomy_touch):
    for _attr in dir(_loss_mod):
        if not _attr.startswith("__"):
            globals()[_attr] = getattr(_loss_mod, _attr)
del _loss_mod, _attr

class HandPipeline(nn.Module):
    """
    Pipeline wrapper for hand motion generation

    Handles:
    - Forward pass through diffusion model
    - Loss computation (simple + extra losses)
    - Training/inference logic
    """

    def __init__(
        self,
        endecoder,
        scene_encoder,
        model_cfg,
        args=None,
        args_denoiser=None,
        max_len=120,
        latent_dim=512,
        dropout=0.1,
        **kwargs
    ):
        super().__init__()
        self.args = args if args is not None else {}
        self.args_denoiser = args_denoiser if args_denoiser is not None else {}
        self.weights = self.args.get('weights', {})  # loss weights
        self.model_cfg = model_cfg
        self.max_len = max_len
        self.latent_dim = latent_dim

        # Endecoder (MANO encoder/decoder)
        from omegaconf import DictConfig
        if isinstance(endecoder, DictConfig):
            self.endecoder = instantiate(endecoder)
        else:
            self.endecoder = endecoder

        # Scene encoder (depth+RGB)
        if isinstance(scene_encoder, DictConfig):
            self.scene_encoder = instantiate(scene_encoder)
        else:
            self.scene_encoder = scene_encoder

        # Diffusion network
        self.diffusion = HandDiffusion(
            model_cfg=model_cfg,
            max_len=max_len,
            latent_dim=latent_dim,
            dropout=dropout,
            args=self.args,
        )

        # Share endecoder with diffusion if needed
        if hasattr(self.diffusion, 'denoiser'):
            self.diffusion.denoiser.endecoder = self.endecoder
            ema_denoiser = getattr(
                self.diffusion,
                "go_consistency_ema_denoiser",
                None,
            )
            if ema_denoiser is not None:
                # The denoiser receives this child after HandDiffusion.__init__.
                # Share the same frozen decoder so EMA/source state structures
                # remain aligned without duplicating MANO/stat buffers.
                ema_denoiser.endecoder = self.endecoder

    def _decode_and_compute_losses(self, inputs, model_output, mode, compute_loss):
        # The historical Full-big run inherited Lightning's AMP context here.
        # Its ablations opt out of the later unconditional FP32 boundary.
        if not bool(getattr(self, "args", {}).get("geometry_loss_fp32", True)):
            return self._decode_and_compute_losses_impl(
                inputs, model_output, mode, compute_loss
            )
        # Keep the denoiser in mixed precision, but protect the complete
        # geometry chain (including operations after MANO decode returns).
        # Promote predictions without detaching: geometry losses still train
        # the BF16 network. Copy the mapping to preserve the caller's outputs.
        reference = model_output['pred_x_start']
        with torch.autocast(device_type=reference.device.type, enabled=False):
            float_output = {
                key: value.float()
                if torch.is_tensor(value) and value.is_floating_point()
                else value
                for key, value in model_output.items()
            }
            return self._decode_and_compute_losses_impl(
                inputs, float_output, mode, compute_loss
            )

    def _decode_and_compute_losses_impl(self, inputs, model_output, mode, compute_loss):
        outputs = {}

        # Decode predictions
        if 'pred_x_start' in model_output:
            decode_dict = self.endecoder.decode(model_output['pred_x_start'])
            decode_dict = _maybe_attach_global_orient_c0(inputs, decode_dict)
            outputs['decode_dict'] = decode_dict
            if (
                model_output.get('pred_cam') is not None
                and 'bbx_xys' in inputs
                and 'K_fullimg' in inputs
            ):
                safe_bbx_xys = _get_safe_bbx_xys(inputs)
                outputs['pred_mano_params_c'] = self.endecoder.get_mano_params_incam(
                    decode_dict,
                    _get_safe_pred_cam(model_output['pred_cam']),
                    safe_bbx_xys,
                    inputs['K_fullimg'],
                )

            go_teacher_pred_x_start = model_output.get(
                "go_consistency_teacher_pred_x_start"
            )
            if go_teacher_pred_x_start is not None:
                if go_teacher_pred_x_start.shape != model_output['pred_x_start'].shape:
                    raise ValueError(
                        "EMA GO teacher/student pred_x_start shapes differ: "
                        f"{tuple(go_teacher_pred_x_start.shape)} vs "
                        f"{tuple(model_output['pred_x_start'].shape)}"
                    )
                with torch.no_grad():
                    go_teacher_decode = self.endecoder.decode(
                        go_teacher_pred_x_start.detach()
                    )
                outputs["go_consistency_teacher_global_orient_c"] = (
                    go_teacher_decode["global_orient_c"].detach()
                )

        outputs['model_output'] = model_output
        for key in (
            "xstart_reg_ratio",
            "loss_t_weight_mean",
            "t_mean",
            "go_consistency_teacher_ema_updates",
        ):
            value = model_output.get(key)
            if torch.is_tensor(value) and value.ndim == 0:
                outputs[key] = value

        if not compute_loss:
            return outputs

        # ========== Compute Loss ========== #
        total_loss = 0

        # 1. Simple loss: MSE on latent motion
        if self.weights.get('simple', 1.0) > 0.0:
            pred_x = model_output['pred_x_start']  # (B, L, D)
            target_x = inputs['target_x']  # (B, L, D)
            target_x_mask = inputs['target_x_mask']  # (B, L, D)
            hand_valid_mask = _get_valid_hand_mask(inputs)
            motion_valid_mask = _expand_valid_hand_mask_to_motion(
                hand_valid_mask,
                self.endecoder.motion_dim_per_hand,
            )
            target_x_mask = target_x_mask & motion_valid_mask
            target_x_mask = _mask_previous_delta_motion_targets(
                target_x_mask,
                hand_valid_mask,
                self.endecoder,
            )
            target_x_mask = _mask_hot3d_left_beta_simple_target(
                target_x_mask,
                inputs,
                self.endecoder,
                self.args,
            )
            target_x_mask = _exclude_simple_motion_fields(
                target_x_mask,
                self.endecoder,
                self.args.get("simple_exclude_fields", ()),
            )
            if self.args.get("simple_gate_go_c_by_f_imgseq", False):
                target_x_mask = _gate_go_c_motion_mask_by_f_imgseq(
                    target_x_mask,
                    inputs,
                    self.endecoder.motion_dim_per_hand,
                )

            simple_loss_raw = F.mse_loss(pred_x, target_x, reduction='none')
            unit_weights = bool(
                mode != "diffusion"
                or model_output.get("_unit_sample_weights", False)
                or (
                    model_output.get("t_weights") is None
                    and model_output.get("loss_t_weights") is None
                )
            )
            if not unit_weights:
                sample_weights = pred_x.new_ones(pred_x.shape[0])
                t_weights = model_output.get("t_weights")
                if t_weights is not None:
                    sample_weights = sample_weights * t_weights.to(
                        device=sample_weights.device,
                        dtype=sample_weights.dtype,
                    )
                loss_t_weights = model_output.get("loss_t_weights")
                if loss_t_weights is not None:
                    sample_weights = sample_weights * loss_t_weights.to(
                        device=sample_weights.device,
                        dtype=sample_weights.dtype,
                    )
                unit_weights = bool(torch.all(sample_weights == 1))

            if unit_weights:
                simple_loss = _masked_mean(simple_loss_raw, target_x_mask)
                sample_weight_mean = simple_loss.new_ones(())
            else:
                per_sample_loss, valid_sample_mask = _masked_mean_per_sample(
                    simple_loss_raw,
                    target_x_mask,
                )
                valid_mask_f = valid_sample_mask.to(sample_weights.dtype)
                valid_weights = sample_weights * valid_mask_f
                simple_loss = (
                    per_sample_loss * valid_weights
                ).sum() / valid_weights.sum().clamp_min(1.0)
                valid_count = valid_mask_f.sum()
                sample_weight_mean = torch.where(
                    valid_count > 0,
                    valid_weights.sum() / valid_count.clamp_min(1.0),
                    valid_weights.mean(),
                )

            total_loss += simple_loss * self.weights.get('simple', 1.0)
            outputs['simple_loss'] = simple_loss
            outputs['simple_loss_sample_weight_mean'] = sample_weight_mean

        extra_funcs = [
            compute_extra_incam_loss,
            compute_extra_global_loss,
            compute_extra_anatomy_loss,
        ]
        for extra_func in extra_funcs:
            extra_loss, extra_loss_dict = extra_func(inputs, outputs, self, mode)
            total_loss += extra_loss
            outputs.update(extra_loss_dict)


        outputs['loss'] = total_loss
        return outputs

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
            inputs: dict with batch data
            train: training or inference
            mode: "regression" or "diffusion" (for training)

        Returns:
            outputs: dict with predictions and losses
        """
        model_output = self.diffusion(
            inputs,
            train=train,
            mode=mode,
            **kwargs
        )
        return self._decode_and_compute_losses(
            inputs,
            model_output,
            mode=mode,
            compute_loss=train,
        )

    def forward_val_loss(self, inputs, mode):
        """Run deterministic validation loss under a fixed task/mask configuration."""
        model_output = self.diffusion.forward_val_loss(inputs, mode=mode)
        return self._decode_and_compute_losses(
            inputs,
            model_output,
            mode=mode,
            compute_loss=True,
        )

    def forward_regression_inference(self, inputs):
        """Run reconstruction inference through the single-pass regression branch."""
        model_output = self.diffusion.forward_regression_test(inputs)
        return self._decode_and_compute_losses(
            inputs,
            model_output,
            mode="regression",
            compute_loss=False,
        )



# Helper function to create pipeline (for compatibility)
def create_hand_pipeline(args, args_denoiser, **kwargs):
    """Create hand pipeline instance"""
    return HandPipeline(args, args_denoiser, **kwargs)
