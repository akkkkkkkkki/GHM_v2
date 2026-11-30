"""Training-time augmentation for full-image hand bounding boxes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch


def _validate_augmentation_args(
    probability: float,
    scale_min: float,
    scale_max: float,
    center_shift_factor: float,
) -> None:
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {probability}")
    if scale_min <= 0.0 or scale_max <= 0.0:
        raise ValueError(
            f"bbox scales must be positive, got scale_min={scale_min}, scale_max={scale_max}"
        )
    if scale_min > scale_max:
        raise ValueError(
            f"scale_min must not exceed scale_max, got {scale_min} > {scale_max}"
        )
    if center_shift_factor < 0.0:
        raise ValueError(
            f"center_shift_factor must be non-negative, got {center_shift_factor}"
        )


def _expand_valid_mask(valid_mask: torch.Tensor, bbx_xys: torch.Tensor) -> torch.Tensor:
    """Normalize bbox validity to ``(B, L, H)``."""
    valid_mask = valid_mask.to(device=bbx_xys.device, dtype=torch.bool)
    target_shape = bbx_xys.shape[:-1]
    if valid_mask.shape == target_shape[:2]:
        valid_mask = valid_mask.unsqueeze(-1)
    if valid_mask.shape == (*target_shape[:2], 1):
        valid_mask = valid_mask.expand(target_shape)
    if valid_mask.shape != target_shape:
        raise ValueError(
            f"Expected bbox valid mask shape {target_shape[:2]} or {target_shape}, "
            f"got {tuple(valid_mask.shape)}"
        )
    return valid_mask


def augment_bbx_xys(
    bbx_xys: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    probability: float = 0.7,
    scale_min: float = 0.7,
    scale_max: float = 1.4,
    center_shift_factor: float = 0.15,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Randomly perturb square bboxes while preserving temporal coherence.

    A scale and an x/y center offset are sampled once per batch item and hand,
    then broadcast over all frames. This models a detector's clip-level bbox
    bias without injecting independent frame jitter into the hand trajectory.

    Args:
        bbx_xys: ``(B, L, H, 3)`` tensor containing center x/y and square size.
        valid_mask: Optional ``(B, L)`` or ``(B, L, H)`` availability mask.
        probability: Per-sequence, per-hand probability of applying augmentation.
        scale_min: Minimum multiplicative bbox-size factor.
        scale_max: Maximum multiplicative bbox-size factor.
        center_shift_factor: Maximum absolute center shift as a fraction of the
            original bbox size, independently for x and y.
        generator: Optional random generator, primarily for deterministic tests.

    Returns:
        The augmented bboxes and sampled per-sequence/per-hand parameters.
    """
    probability = float(probability)
    scale_min = float(scale_min)
    scale_max = float(scale_max)
    center_shift_factor = float(center_shift_factor)
    _validate_augmentation_args(
        probability,
        scale_min,
        scale_max,
        center_shift_factor,
    )

    if not torch.is_tensor(bbx_xys):
        raise TypeError(f"bbx_xys must be a torch.Tensor, got {type(bbx_xys)!r}")
    if bbx_xys.ndim != 4 or bbx_xys.shape[-1] != 3:
        raise ValueError(f"Expected bbx_xys shape (B, L, H, 3), got {tuple(bbx_xys.shape)}")
    if not bbx_xys.is_floating_point():
        raise TypeError(f"bbx_xys must have a floating dtype, got {bbx_xys.dtype}")

    finite_positive = torch.isfinite(bbx_xys).all(dim=-1) & (bbx_xys[..., 2] > 0)
    if valid_mask is not None:
        finite_positive = finite_positive & _expand_valid_mask(valid_mask, bbx_xys)

    batch_size, _, num_hands = bbx_xys.shape[:3]
    parameter_shape = (batch_size, 1, num_hands)
    random_dtype = torch.float32
    device = bbx_xys.device

    apply_per_hand = torch.rand(
        parameter_shape,
        device=device,
        dtype=random_dtype,
        generator=generator,
    ) < probability

    if scale_min == scale_max:
        scale = torch.full(
            parameter_shape,
            scale_min,
            device=device,
            dtype=random_dtype,
        )
    else:
        log_scale = torch.rand(
            parameter_shape,
            device=device,
            dtype=random_dtype,
            generator=generator,
        )
        log_scale = log_scale * (math.log(scale_max) - math.log(scale_min)) + math.log(
            scale_min
        )
        scale = log_scale.exp()

    center_shift = (
        torch.rand(
            (*parameter_shape, 2),
            device=device,
            dtype=random_dtype,
            generator=generator,
        )
        * 2.0
        - 1.0
    ) * center_shift_factor

    apply_per_frame = apply_per_hand & finite_positive
    scale = scale.to(dtype=bbx_xys.dtype)
    center_shift = center_shift.to(dtype=bbx_xys.dtype)
    candidate = bbx_xys.clone()
    candidate[..., :2] = bbx_xys[..., :2] + center_shift * bbx_xys[..., 2:3]
    candidate[..., 2] = bbx_xys[..., 2] * scale
    augmented = torch.where(apply_per_frame[..., None], candidate, bbx_xys)

    effective_scale = torch.where(
        apply_per_hand,
        scale,
        torch.ones_like(scale),
    ).squeeze(1)
    effective_shift = torch.where(
        apply_per_hand[..., None],
        center_shift,
        torch.zeros_like(center_shift),
    ).squeeze(1)
    params = {
        "applied": apply_per_hand.squeeze(1),
        "scale": effective_scale,
        "center_shift": effective_shift,
    }
    return augmented, params


def maybe_augment_bbx_batch(
    batch: dict[str, Any],
    config: Mapping[str, Any] | Any | None,
    *,
    training: bool,
) -> bool:
    """Apply bbox augmentation to a mutable model batch at most once."""
    if not training or config is None or not bool(config.get("enabled", False)):
        return False
    if bool(batch.get("_bbx_augmentation_applied", False)):
        return False
    if "bbx_xys" not in batch:
        return False

    bbx_xys = batch["bbx_xys"]
    valid_mask = batch.get("mask", {}).get("has_bbx_mask")
    augmented, params = augment_bbx_xys(
        bbx_xys,
        valid_mask=valid_mask,
        probability=float(config.get("probability", 0.7)),
        scale_min=float(config.get("scale_min", 0.7)),
        scale_max=float(config.get("scale_max", 1.4)),
        center_shift_factor=float(config.get("center_shift_factor", 0.15)),
    )

    # Keep the raw bbox for debugging only. Every model/loss branch consumes
    # batch["bbx_xys"], so replacing it here keeps camera conditioning, camera
    # targets, inverse conversion, and reprojection geometrically consistent.
    batch["_bbx_xys_before_augmentation"] = bbx_xys.clone()
    batch["bbx_xys"] = augmented
    batch["_bbx_augmentation_params"] = params
    batch["_bbx_augmentation_applied"] = True
    return True
