"""Shared masked reductions, dataset masks, and HOT3D geometry supervision helpers."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.mano_endecoder import (
    rollout_delta_global_orient_prev_rotmat,
    rollout_transl_delta_prev_local,
)
from model.utils.net_utils import gaussian_smooth
from model.utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    rotation_6d_to_matrix,
)

NO_J2D_SUPERVISION_DATASETS = frozenset({"egodex", "show3d"})
HOT3D_DATASET_IDS = frozenset({"hot3d", "hot3dclip"})
EGODEX_DATASET_IDS = frozenset({"egodex"})
EGODEX_KNUCKLE_JOINTS = (1, 5, 9, 13, 17)
EGODEX_PALM_JOINTS = (0, 1, 5, 9, 13, 17)
EGODEX_PIP_ANCHOR_JOINTS = (6, 10, 14, 18)
VALID_EGODEX_CR_J3D_MODES = frozenset(
    {"mask_knuckles_5", "mask_palm_6_pip_center", "all_21"}
)
# Pure distal finger phalanx bone pairs (parent -> child) and thumb-to-fingertip
# pinch pairs. None of the 6 non-isomorphic palm/knuckle joints (0,1,5,9,13,17)
# appear here, making them safe for ARKit/EgoDex joint-only supervision.
FINGER_DISTAL_BONE_PAIRS = (
    (2, 3),
    (3, 4),
    (6, 7),
    (7, 8),
    (10, 11),
    (11, 12),
    (14, 15),
    (15, 16),
    (18, 19),
    (19, 20),
)
FINGER_PINCH_TIP_PAIRS = (
    (4, 8),
    (4, 12),
    (4, 16),
    (4, 20),
)


_MASKED_MEAN_GROUP_SIZE = ContextVar("masked_mean_group_size", default=0)


@contextmanager
def masked_mean_grouping(group_size):
    """Temporarily average masked means over fixed-size batch groups."""
    group_size = int(group_size or 0)
    if group_size < 0:
        raise ValueError(f"masked mean group size must be >= 0, got {group_size}")
    token = _MASKED_MEAN_GROUP_SIZE.set(group_size)
    try:
        yield
    finally:
        _MASKED_MEAN_GROUP_SIZE.reset(token)


def _weight_value(weights, key, default=0.0):
    if hasattr(weights, "get"):
        return weights.get(key, default)
    return getattr(weights, key, default)


def _consistency_enabled_for_mode(
    args,
    mode,
    option_name="consistency_modes",
    fallback_to_consistency_modes=True,
):
    """Gate one consistency family while preserving the legacy shared option."""
    modes = args.get(option_name) if hasattr(args, "get") else None
    if (
        modes is None
        and option_name != "consistency_modes"
        and fallback_to_consistency_modes
    ):
        modes = (
            args.get("consistency_modes", ("regression", "diffusion"))
            if hasattr(args, "get")
            else None
        )
    if modes is None:
        modes = ("regression", "diffusion")
    if isinstance(modes, str):
        modes = (modes,)
    modes = tuple(str(value) for value in modes)
    unknown = set(modes) - {"regression", "diffusion"}
    if unknown:
        raise ValueError(f"Unknown {option_name}: {sorted(unknown)}")
    return mode in modes


def _consistency_timestep_sample_mask(
    outputs,
    mode,
    args,
    batch_size,
    device,
    option_name="go_consistency_diffusion_max_t",
):
    """Optionally restrict a diffusion consistency loss to low-noise samples."""
    max_t = args.get(option_name) if hasattr(args, "get") else None
    if mode != "diffusion" or max_t is None:
        return torch.ones(batch_size, dtype=torch.bool, device=device)

    try:
        max_t_value = int(max_t)
        max_t_float = float(max_t)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{option_name} must be a non-negative integer") from exc
    if max_t_value < 0 or max_t_float != float(max_t_value):
        raise ValueError(f"{option_name} must be a non-negative integer")

    model_output = outputs.get("model_output", {})
    timesteps = model_output.get("t") if isinstance(model_output, dict) else None
    if not torch.is_tensor(timesteps) or timesteps.ndim != 1:
        raise ValueError(
            f"{option_name} requires model_output['t'] with shape ({batch_size},)"
        )
    if timesteps.shape[0] != batch_size:
        raise ValueError(
            f"{option_name} expected {batch_size} timesteps, got {timesteps.shape[0]}"
        )
    return timesteps.to(device=device) <= max_t_value


def _hot3d_left_shape_supervision_config(args):
    if args is None:
        return None
    config = args.get("hot3d_left_shape_supervision") if hasattr(args, "get") else None
    if config is None:
        return None
    mode = config.get("mode", "disabled") if hasattr(config, "get") else "disabled"
    return config if mode == "corrected_geometry" else None


def _dataset_sample_mask_values(inputs, dataset_ids, B):
    metadata = inputs.get("meta")
    if not isinstance(metadata, (list, tuple)) or len(metadata) != B:
        raise ValueError(
            "Dataset-specific supervision requires inputs['meta'] to be a list "
            f"with one entry per sample; got {type(metadata).__name__}"
        )
    normalized_ids = {str(value).lower() for value in dataset_ids}
    values = []
    for meta in metadata:
        dataset_id = meta.get("dataset_id") if isinstance(meta, dict) else None
        values.append(str(dataset_id).lower() in normalized_ids)
    return values


def _dataset_sample_mask(inputs, dataset_ids, B, device):
    values = _dataset_sample_mask_values(inputs, dataset_ids, B)
    return torch.tensor(values, device=device, dtype=torch.bool)


def _hot3d_sample_mask(inputs, B, device, config):
    dataset_ids = config.get("dataset_ids", HOT3D_DATASET_IDS)
    return _dataset_sample_mask(inputs, dataset_ids, B, device)


def _mask_hot3d_left_beta_simple_target(
    target_x_mask,
    inputs,
    endecoder,
    args,
):
    config = _hot3d_left_shape_supervision_config(args)
    if config is None:
        return target_x_mask
    dataset_ids = config.get("dataset_ids", HOT3D_DATASET_IDS)
    values = _dataset_sample_mask_values(inputs, dataset_ids, target_x_mask.shape[0])
    if not any(values):
        return target_x_mask
    hot3d = torch.tensor(values, device=target_x_mask.device, dtype=torch.bool)
    output = target_x_mask.clone()
    beta_indices = endecoder.indices_per_hand["betas"].to(device=output.device)
    output[:, :, beta_indices] &= ~hot3d[:, None, None]
    return output


def _override_hot3d_corrected_left_gt_geometry(
    inputs,
    gt_geom,
    endecoder,
    args,
):
    config = _hot3d_left_shape_supervision_config(args)
    if config is None or gt_geom is None:
        return gt_geom
    joints = gt_geom["joints"]
    B = joints.shape[0]
    dataset_ids = config.get("dataset_ids", HOT3D_DATASET_IDS)
    values = _dataset_sample_mask_values(inputs, dataset_ids, B)
    if not any(values):
        return gt_geom
    hot3d = torch.tensor(values, device=joints.device, dtype=torch.bool)

    params = inputs["mano_params_c"]
    with torch.no_grad():
        corrected = endecoder.mano_forward_corrected_left_gt(
            hand_pose=params["pose"][hot3d, :, 0].to(joints),
            betas=params["shape"][hot3d, :, 0].to(joints),
            global_orient=params["global_orient"][hot3d, :, 0].to(joints),
            transl=params["transl"][hot3d, :, 0].to(joints),
        )

    output = dict(gt_geom)
    output["joints"] = gt_geom["joints"].clone()
    output["verts"] = gt_geom["verts"].clone()
    output["joints"][hot3d, :, 0] = corrected["joints"].to(output["joints"])
    output["verts"][hot3d, :, 0] = corrected["verts"].to(output["verts"])
    return output


def _masked_mean(loss, mask):
    mask = mask.to(loss.dtype)
    expanded_mask = torch.broadcast_to(mask, loss.shape)
    loss = torch.where(expanded_mask > 0, loss, torch.zeros_like(loss))
    group_size = _MASKED_MEAN_GROUP_SIZE.get()
    if group_size > 0 and loss.ndim > 0 and loss.shape[0] > group_size:
        group_means = []
        for start in range(0, loss.shape[0], group_size):
            group_loss = loss[start : start + group_size]
            group_mask = expanded_mask[start : start + group_size]
            group_denom = group_mask.sum().clamp_min(1.0)
            group_means.append((group_loss * group_mask).sum() / group_denom)
        return torch.stack(group_means).mean()
    denom = expanded_mask.sum().clamp_min(1.0)
    return (loss * expanded_mask).sum() / denom


def _masked_sum_and_count(loss, mask):
    mask = mask.to(loss.dtype)
    expanded_mask = torch.broadcast_to(mask, loss.shape)
    loss = torch.where(expanded_mask > 0, loss, torch.zeros_like(loss))
    return (loss * expanded_mask).sum(), expanded_mask.sum()


def _mano_pred_cam_target_valid_mask(
    mano_transl_c,
    bbx_xys,
    gt_pred_cam,
    min_depth_m=0.05,
):
    """Keep pred-cam targets only when the MANO hand is in front of the camera."""
    return (
        (bbx_xys[..., 2] > 0)
        & torch.isfinite(mano_transl_c).all(dim=-1)
        & (mano_transl_c[..., 2] > min_depth_m)
        & torch.isfinite(gt_pred_cam).all(dim=-1)
    )


def _metric_depth_loss_terms(pred_transl_c, target_transl_c):
    """Return squared metric-depth error and detached absolute error in mm."""
    if pred_transl_c.shape != target_transl_c.shape:
        raise ValueError(
            "Expected matching camera-translation shapes, got "
            f"{tuple(pred_transl_c.shape)} and {tuple(target_transl_c.shape)}"
        )
    if pred_transl_c.shape[-1] != 3:
        raise ValueError(
            "Expected camera translations ending in xyz, got "
            f"{tuple(pred_transl_c.shape)}"
        )

    depth_error_m = pred_transl_c[..., 2].float() - target_transl_c[..., 2].float()
    finite = torch.isfinite(depth_error_m)
    safe_depth_error_m = torch.where(
        finite,
        depth_error_m,
        torch.zeros_like(depth_error_m),
    )
    return safe_depth_error_m.square(), safe_depth_error_m.detach().abs() * 1000.0


def _masked_mean_per_sample(loss, mask):
    mask = mask.to(loss.dtype)
    expanded_mask = torch.broadcast_to(mask, loss.shape)
    loss = torch.where(expanded_mask > 0, loss, torch.zeros_like(loss))
    loss_flat = (loss * expanded_mask).reshape(loss.shape[0], -1)
    mask_flat = expanded_mask.reshape(loss.shape[0], -1)
    denom = mask_flat.sum(dim=1)
    per_sample_loss = loss_flat.sum(dim=1) / denom.clamp_min(1.0)
    return per_sample_loss, denom > 0


def _masked_timestep_weighted_mean(loss, mask, sample_weights):
    """Apply one scalar weight per sample while keeping the legacy denominator."""
    if sample_weights.shape != (loss.shape[0],):
        raise ValueError(
            f"Expected sample weights shape {(loss.shape[0],)}, got "
            f"{tuple(sample_weights.shape)}"
        )
    sample_weights = sample_weights.to(device=loss.device, dtype=loss.dtype)
    weight_shape = (loss.shape[0],) + (1,) * (loss.ndim - 1)
    broadcast_weights = sample_weights.reshape(weight_shape)
    weighted_sum, valid_count = _masked_sum_and_count(
        loss * broadcast_weights,
        mask,
    )
    weight_sum, _ = _masked_sum_and_count(
        torch.ones_like(loss) * broadcast_weights,
        mask,
    )
    denominator = valid_count.clamp_min(1.0)
    return weighted_sum / denominator, weight_sum / denominator


def _transl_c0_diffusion_low_noise_selection(outputs, ppl, mode, batch_size, device):
    """Return selected diffusion samples and their additional c0 loss settings."""
    cfg = getattr(ppl, "args", {}).get("transl_c0_diffusion_low_noise", {})
    if not cfg or not bool(cfg.get("enabled", False)):
        return None, 0.0, False

    extra_weight = float(cfg.get("extra_weight", 0.0))
    max_t_ratio = float(cfg.get("max_t_ratio", 0.3))
    detach_rollout_orientation = bool(
        cfg.get("detach_rollout_orientation", False)
    )
    if extra_weight < 0.0:
        raise ValueError(
            "transl_c0_diffusion_low_noise.extra_weight must be non-negative"
        )
    if not 0.0 <= max_t_ratio <= 1.0:
        raise ValueError(
            "transl_c0_diffusion_low_noise.max_t_ratio must be in [0, 1]"
        )
    if mode != "diffusion" or extra_weight == 0.0:
        return None, extra_weight, detach_rollout_orientation

    model_output = outputs.get("model_output", {})
    t_ratio = model_output.get("t_ratio")
    if t_ratio is None:
        raise KeyError(
            "Low-noise transl_c0 supervision requires model_output['t_ratio']"
        )
    if t_ratio.shape != (batch_size,):
        raise ValueError(
            "Expected model_output['t_ratio'] shape "
            f"{(batch_size,)}, got {tuple(t_ratio.shape)}"
        )
    t_ratio = t_ratio.to(device=device, dtype=torch.float32)
    selected = torch.isfinite(t_ratio) & (t_ratio <= max_t_ratio)
    return selected, extra_weight, detach_rollout_orientation


def _transl_c0_diffusion_timestep_weights(outputs, ppl, mode, batch_size, device):
    """Return per-sample weights for the base absolute-c0 translation loss.

    This intentionally scales only the decoded auxiliary ``transl_c0`` L1.
    The normalized-latent simple diffusion objective is left unchanged.
    Disabled and regression paths return ``None`` so the legacy reduction is
    preserved exactly.
    """
    cfg = getattr(ppl, "args", {}).get(
        "transl_c0_diffusion_timestep_weight",
        {},
    )
    if not cfg or not bool(cfg.get("enabled", False)) or mode != "diffusion":
        return None

    min_weight = float(cfg.get("min_weight", 0.1))
    power = float(cfg.get("power", 2.0))
    if not 0.0 <= min_weight <= 1.0:
        raise ValueError(
            "transl_c0_diffusion_timestep_weight.min_weight must be in [0, 1]"
        )
    if power <= 0.0:
        raise ValueError(
            "transl_c0_diffusion_timestep_weight.power must be positive"
        )

    model_output = outputs.get("model_output", {})
    t_ratio = model_output.get("t_ratio")
    if t_ratio is None:
        raise KeyError(
            "Timestep-weighted transl_c0 supervision requires "
            "model_output['t_ratio']"
        )
    if t_ratio.shape != (batch_size,):
        raise ValueError(
            "Expected model_output['t_ratio'] shape "
            f"{(batch_size,)}, got {tuple(t_ratio.shape)}"
        )
    t_ratio = t_ratio.to(device=device, dtype=torch.float32)
    if not torch.isfinite(t_ratio).all():
        raise ValueError("model_output['t_ratio'] must be finite")

    low_noise_fraction = 1.0 - t_ratio.clamp(0.0, 1.0)
    return min_weight + (1.0 - min_weight) * low_noise_fraction.pow(power)


def _rotation_cosine_from_matrices(pred_rot, gt_rot):
    rel_rot = pred_rot @ gt_rot.transpose(-1, -2)
    return ((rel_rot.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(-1.0, 1.0)


def _rotation_cosine_from_axis_angle(pred_aa, gt_aa):
    pred_rot = axis_angle_to_matrix(pred_aa.float())
    gt_rot = axis_angle_to_matrix(gt_aa.float())
    return _rotation_cosine_from_matrices(pred_rot, gt_rot)


def _canonicalize_root_centered_joints(joints, global_orient):
    """Remove MANO translation and root orientation from 3D joints.

    MANO emits row-vector joints as ``j_local @ R.T + transl``. Root
    centering followed by right multiplication with ``R`` maps the joints
    back to the hand-local frame. Keeping this operation differentiable makes
    a loss on the result insensitive to the predicted global orientation
    while retaining gradients for the articulated pose.
    """
    if joints.shape[:-2] != global_orient.shape[:-1] or joints.shape[-1] != 3:
        raise ValueError(
            "Expected joints (...,J,3) and global_orient (...,3), got "
            f"{tuple(joints.shape)} and {tuple(global_orient.shape)}"
        )
    root_centered = joints.float() - joints[..., :1, :].float()
    root_rotation = axis_angle_to_matrix(global_orient.float())
    return torch.matmul(root_centered, root_rotation)

def _broadcast_sequence_mask(mask_value, B, L, device):
    """Broadcast a sequence-level bool / (B,) mask to (B, L, 1)."""
    if isinstance(mask_value, bool):
        mask_tensor = torch.full((B, L), mask_value, dtype=torch.bool, device=device)
    else:
        mask_tensor = mask_value.to(device=device, dtype=torch.bool)
        if mask_tensor.ndim == 0:
            mask_tensor = mask_tensor.expand(B, L)
        elif mask_tensor.ndim == 1:
            assert mask_tensor.shape[0] == B, f"Expected (B,) mask, got {tuple(mask_tensor.shape)}"
            mask_tensor = mask_tensor[:, None].expand(B, L)
        else:
            raise ValueError(f"Sequence-level mask must be bool or (B,), got ndim={mask_tensor.ndim}")

    return mask_tensor[..., None]


def _get_valid_hand_mask(inputs, allow_2d_only=True, allow_spv_incam_only=True):
    mask_dict = inputs.get("mask", {})
    hand_valid_mask = mask_dict["hand_valid_mask"].to(dtype=torch.bool)
    B, L = hand_valid_mask.shape[:2]
    device = hand_valid_mask.device

    full_mask = hand_valid_mask

    if not allow_2d_only and "2d_only" in mask_dict:
        full_mask = full_mask & ~_broadcast_sequence_mask(mask_dict["2d_only"], B, L, device)

    if not allow_spv_incam_only and "spv_incam_only" in mask_dict:
        full_mask = full_mask & ~_broadcast_sequence_mask(mask_dict["spv_incam_only"], B, L, device)

    return full_mask


def _get_image_hand_mask(inputs, hand_mask):
    """Return a (B, L, 2) mask for frames/hands with image-derived supervision."""
    mask_dict = inputs.get("mask", {})
    B, L = hand_mask.shape[:2]
    has_img_mask = mask_dict["has_img_mask"].to(device=hand_mask.device, dtype=torch.bool)
    if has_img_mask.shape != (B, L):
        raise ValueError(f"Expected has_img_mask shape (B,L), got {tuple(has_img_mask.shape)}")
    return has_img_mask[:, :, None].expand_as(hand_mask)


def _expand_valid_hand_mask_to_motion(hand_valid_mask, dim_per_hand):
    left_mask = hand_valid_mask[:, :, [0]].expand(-1, -1, dim_per_hand)
    right_mask = hand_valid_mask[:, :, [1]].expand(-1, -1, dim_per_hand)
    return torch.cat([left_mask, right_mask], dim=-1)


def _exclude_simple_motion_fields(target_x_mask, endecoder, field_names):
    """Disable simple-loss supervision for named latent fields on both hands."""
    if not field_names:
        return target_x_mask

    unknown_fields = [
        str(field_name)
        for field_name in field_names
        if str(field_name) not in endecoder.indices_per_hand
    ]
    if unknown_fields:
        raise ValueError(
            "Unknown simple_exclude_fields entries "
            f"{unknown_fields}; available fields are "
            f"{sorted(endecoder.indices_per_hand)}"
        )

    output = target_x_mask.clone()
    per_hand_dim = endecoder.motion_dim_per_hand
    for hand_idx in range(2):
        hand_offset = hand_idx * per_hand_dim
        for field_name in field_names:
            field_indices = endecoder.indices_per_hand[str(field_name)].to(
                device=output.device
            )
            output[:, :, field_indices + hand_offset] = False
    return output


def _mask_previous_delta_motion_targets(
    target_x_mask,
    hand_valid_mask,
    endecoder,
):
    """Require both endpoints for adjacent previous-frame motion targets."""
    encode_type = getattr(endecoder, "encode_type", None)
    if encode_type == "cam0_prev_local_delta":
        delta_feature_names = (
            "delta_global_orient_prev_r6d",
            "transl_delta_prev_local",
        )
    elif encode_type == "cam0_prev_go_abs_transl":
        delta_feature_names = ("delta_global_orient_prev_r6d",)
    else:
        return target_x_mask

    delta_valid = hand_valid_mask.to(device=target_x_mask.device, dtype=torch.bool).clone()
    delta_valid[:, 1:] &= hand_valid_mask.to(
        device=target_x_mask.device,
        dtype=torch.bool,
    )[:, :-1]
    output = target_x_mask.clone()
    per_hand_dim = endecoder.motion_dim_per_hand
    for hand_idx in range(2):
        hand_offset = hand_idx * per_hand_dim
        for feature_name in delta_feature_names:
            feature_indices = endecoder.indices_per_hand[feature_name].to(
                device=output.device
            )
            feature_indices = feature_indices + hand_offset
            output[:, :, feature_indices] &= delta_valid[:, :, [hand_idx]]
    return output


def _gate_go_c_motion_mask_by_f_imgseq(target_x_mask, inputs, dim_per_hand):
    condition_mask = inputs.get("condition_mask", {})
    f_imgseq_input_mask = condition_mask.get(
        "has_f_imgseq_supervision_mask",
        condition_mask.get("has_f_imgseq_input_mask"),
    )
    if f_imgseq_input_mask is None:
        return target_x_mask

    if dim_per_hand < 106:
        raise ValueError(f"Expected at least 106 dims per hand for go_c gate, got {dim_per_hand}")

    hand_valid_mask = inputs["mask"]["hand_valid_mask"].to(dtype=torch.bool)
    f_imgseq_input_mask = f_imgseq_input_mask.to(
        device=target_x_mask.device,
        dtype=torch.bool,
    )
    if f_imgseq_input_mask.ndim == 2:
        f_imgseq_input_mask = f_imgseq_input_mask[:, :, None].expand_as(hand_valid_mask)
    if f_imgseq_input_mask.shape != hand_valid_mask.shape:
        raise ValueError(
            f"Expected has_f_imgseq_input_mask shape {tuple(hand_valid_mask.shape)}, "
            f"got {tuple(f_imgseq_input_mask.shape)}"
        )

    target_x_mask = target_x_mask.clone()
    left_go_c = slice(100, 106)
    right_go_c = slice(dim_per_hand + 100, dim_per_hand + 106)
    target_x_mask[:, :, left_go_c] &= f_imgseq_input_mask[:, :, [0]]
    target_x_mask[:, :, right_go_c] &= f_imgseq_input_mask[:, :, [1]]
    return target_x_mask


def _get_safe_bbx_xys(inputs):
    """Replace invalid-hand bbox size with a safe value to avoid divide-by-zero."""
    bbx_xys = inputs["bbx_xys"]
    hand_valid_mask = inputs["mask"]["hand_valid_mask"]
    bbx_mask_raw = inputs["mask"].get("has_bbx_mask")
    cache_sig = (
        bbx_xys.data_ptr(),
        tuple(bbx_xys.shape),
        hand_valid_mask.data_ptr(),
        bbx_mask_raw.data_ptr() if torch.is_tensor(bbx_mask_raw) else None,
        bbx_xys.device,
    )
    cached = inputs.get("_cached_safe_bbx_xys")
    if cached is not None and cached[0] == cache_sig:
        return cached[1]
    safe_bbx_xys = bbx_xys.clone()
    hand_valid_mask = hand_valid_mask.to(dtype=torch.bool)
    bbx_mask = (
        bbx_mask_raw.to(dtype=torch.bool)
        if bbx_mask_raw is not None
        else torch.ones_like(hand_valid_mask)
    )
    valid_bbx_mask = hand_valid_mask & bbx_mask
    safe_bbx_xys[..., 2].masked_fill_(~valid_bbx_mask, 1.0)
    inputs["_cached_safe_bbx_xys"] = (cache_sig, safe_bbx_xys)
    return safe_bbx_xys


def _get_safe_pred_cam(pred_cam, min_s=0.5):
    """Clamp only the geometry copy; keep the supervised physical output raw."""
    pred_cam_safe = pred_cam.clone()
    pred_cam_safe[..., 0].clamp_(min=float(min_s))
    return pred_cam_safe


def _get_sample_bool_mask(inputs, key, B, device, default=False):
    value = inputs.get("mask", {}).get(key)
    if value is None:
        return torch.full((B,), bool(default), dtype=torch.bool, device=device)
    if torch.is_tensor(value):
        value = value.to(device=device, dtype=torch.bool)
    else:
        value = torch.tensor(value, dtype=torch.bool, device=device)
    if value.ndim == 0:
        value = value.expand(B)
    if value.shape != (B,):
        raise ValueError(f"Expected mask['{key}'] shape (B,), got {tuple(value.shape)}")
    return value


def _get_mano_sample_mask(inputs, B, device):
    return _get_sample_bool_mask(inputs, "has_mano", B, device, default=True)


def _get_jointgt_sample_mask_with_any(inputs, B, device):
    if "joints_3d_c" not in inputs:
        return torch.zeros(B, dtype=torch.bool, device=device), False
    mask_dict = inputs.get("mask", {})
    raw_has_joint3d = mask_dict.get("has_joint3d")
    if raw_has_joint3d is None:
        return torch.zeros(B, dtype=torch.bool, device=device), False
    raw_has_mano = mask_dict.get("has_mano")
    cache_sig = (
        B,
        device,
        raw_has_joint3d.data_ptr() if torch.is_tensor(raw_has_joint3d) else id(raw_has_joint3d),
        raw_has_mano.data_ptr() if torch.is_tensor(raw_has_mano) else id(raw_has_mano),
    )
    cached = inputs.get("_cached_jointgt_sample_mask")
    if cached is not None and cached[0] == cache_sig:
        return cached[1], cached[2]
    has_joint3d = _get_sample_bool_mask(inputs, "has_joint3d", B, device, default=False)
    has_mano = _get_mano_sample_mask(inputs, B, device)
    jointgt_mask = has_joint3d & ~has_mano
    has_any = bool(jointgt_mask.any().item())
    inputs["_cached_jointgt_sample_mask"] = (cache_sig, jointgt_mask, has_any)
    return jointgt_mask, has_any


def _get_jointgt_sample_mask(inputs, B, device):
    mask, _ = _get_jointgt_sample_mask_with_any(inputs, B, device)
    return mask


def _get_dataset_sample_mask(inputs, dataset_ids, B, device):
    metadata = inputs.get("meta")
    if not isinstance(metadata, (list, tuple)) or len(metadata) != B:
        return torch.zeros(B, dtype=torch.bool, device=device)

    normalized_ids = {str(dataset_id).strip().lower() for dataset_id in dataset_ids}
    matches = []
    for sample_meta in metadata:
        dataset_id = sample_meta.get("dataset_id", "") if isinstance(sample_meta, dict) else ""
        if isinstance(dataset_id, bytes):
            dataset_id = dataset_id.decode("utf-8")
        matches.append(str(dataset_id).strip().lower() in normalized_ids)
    return torch.tensor(matches, dtype=torch.bool, device=device)


def _get_j2d_supervision_sample_mask(inputs, B, device):
    return ~_get_dataset_sample_mask(
        inputs,
        NO_J2D_SUPERVISION_DATASETS,
        B,
        device,
    )


def _resolve_egodex_cr_j3d_mode(args):
    mode = None
    if hasattr(args, "get"):
        mode = args.get("egodex_cr_j3d_mode")
    elif args is not None:
        mode = getattr(args, "egodex_cr_j3d_mode", None)
    if mode is None:
        return "mask_palm_6_pip_center"
    normalized = str(mode).strip().lower()
    if normalized not in VALID_EGODEX_CR_J3D_MODES:
        raise ValueError(
            f"Unknown egodex_cr_j3d_mode: {mode!r}; expected one of "
            f"{sorted(VALID_EGODEX_CR_J3D_MODES)}"
        )
    return normalized


def _get_jointgt_valid_mask(inputs, hand_mask, confidence_threshold=0.2):
    B, L = hand_mask.shape[:2]
    device = hand_mask.device
    valid = hand_mask[:, :, :, None].expand(B, L, 2, 21).clone()

    joint_valid_mask = inputs.get("mask", {}).get("joint_valid_mask")
    if joint_valid_mask is not None:
        joint_valid_mask = joint_valid_mask.to(device=device, dtype=torch.bool)
        if joint_valid_mask.shape != valid.shape:
            raise ValueError(
                f"Expected joint_valid_mask shape {tuple(valid.shape)}, "
                f"got {tuple(joint_valid_mask.shape)}"
            )
        valid = valid & joint_valid_mask

    joint_confidence = inputs.get("joint_confidence")
    if joint_confidence is not None:
        joint_confidence = joint_confidence.to(device=device)
        if joint_confidence.shape != valid.shape:
            raise ValueError(
                f"Expected joint_confidence shape {tuple(valid.shape)}, "
                f"got {tuple(joint_confidence.shape)}"
            )
        valid = valid & (joint_confidence >= confidence_threshold)

    return valid


def _as_identity_rotation(R):
    is_identity = matrix_to_axis_angle(R).norm(dim=-1) < 1e-5
    if is_identity.any():
        eye = torch.eye(3, dtype=R.dtype, device=R.device)
        R = R.clone()
        R[is_identity] = eye
    return R


def _rollout_local_transl_vel_zero(local_vel, global_orient):
    R = axis_angle_to_matrix(global_orient)
    vel_global = torch.einsum("...lij,...lj->...li", R, local_vel)
    increments = vel_global.clone()
    increments[..., 0, :] = 0
    return increments.cumsum(dim=-2)
