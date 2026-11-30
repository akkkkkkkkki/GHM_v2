"""Anatomical joint constraints and hand-hand / contact touch loss terms."""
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
from model.losses.common import (
    _get_jointgt_sample_mask,
    _get_jointgt_valid_mask,
    _get_mano_sample_mask,
    _get_valid_hand_mask,
    _masked_mean,
    _weight_value,
)
from model.losses.consistency import (
    _anchor_count_stats,
    _get_gt_mano_params_in_first_raw_camera,
    _get_pred_mano_params_in_first_raw_camera,
    _raw_extrinsic_valid,
)

def _compute_touch_loss_from_verts(inputs, verts, hand_mask_global, args):
    device = verts.device
    zero = verts.new_zeros(())
    if "xyzmap" not in inputs or "coord_ratio" not in inputs:
        return zero, zero, zero, zero, zero
    if "T_w2c_raw" not in inputs:
        return zero, zero, zero, zero, zero

    coord_ratio = inputs["coord_ratio"].to(device=device, dtype=torch.float32)
    if coord_ratio.ndim != 3 or coord_ratio.shape[-1] != 2 or coord_ratio.shape[1] == 0:
        return zero, zero, zero, zero, zero
    coord_mask = inputs.get("coord_mask")
    if coord_mask is None:
        coord_mask = torch.ones(coord_ratio.shape[:2], dtype=torch.bool, device=device)
    else:
        coord_mask = coord_mask.to(device=device, dtype=torch.bool)
    has_coord_sample = inputs.get("has_coord_sample")
    has_text_sample = inputs.get("has_text_sample")
    has_scene_sample = inputs.get("has_scene_sample")
    if has_coord_sample is not None or (has_text_sample is not None and has_scene_sample is not None):
        touch_visible = torch.zeros(coord_ratio.shape[0], dtype=torch.bool, device=device)
        if has_coord_sample is not None:
            touch_visible = touch_visible | has_coord_sample.to(device=device, dtype=torch.bool)
        if has_text_sample is not None and has_scene_sample is not None:
            touch_visible = touch_visible | (
                has_text_sample.to(device=device, dtype=torch.bool)
                & has_scene_sample.to(device=device, dtype=torch.bool)
            )
        coord_mask = coord_mask & touch_visible[:, None]

    touch_args = args.touch_args
    fingertip_indices = touch_args.fingertip_indices
    vert_count = verts.shape[-2]
    fingertip_indices = [int(idx) for idx in fingertip_indices if 0 <= int(idx) < vert_count]
    if not fingertip_indices:
        return zero, zero, zero, zero, zero
    fingertip_idx = torch.as_tensor(fingertip_indices, dtype=torch.long, device=device)
    hand_points = verts.index_select(-2, fingertip_idx)

    xyzmap = inputs["xyzmap"].to(device=device, dtype=hand_points.dtype)
    if xyzmap.ndim != 4 or xyzmap.shape[-1] != 3:
        return zero, zero, zero, zero, zero
    B, H_pad, W_pad = xyzmap.shape[:3]
    xyzmap_hw = inputs.get("xyzmap_hw")
    if xyzmap_hw is not None:
        xyzmap_hw = xyzmap_hw.to(device=device, dtype=torch.long)
    radius = max(int(touch_args.patch_radius), 0)
    threshold = float(touch_args.threshold)
    tau = float(touch_args.tau)
    min_z = float(touch_args.min_z)

    raw_valid = _raw_extrinsic_valid(inputs["T_w2c_raw"].to(device=device))
    coord_losses = []
    anchor_valid_counts = []
    for b in range(B):
        if not bool(raw_valid[b].item()):
            continue
        for coord_idx in range(coord_ratio.shape[1]):
            if not bool(coord_mask[b, coord_idx].item()):
                continue
            xy = coord_ratio[b, coord_idx]
            if not torch.isfinite(xy).all():
                continue
            if xyzmap_hw is not None:
                H = int(xyzmap_hw[b, 0].clamp(1, H_pad).item())
                W = int(xyzmap_hw[b, 1].clamp(1, W_pad).item())
            else:
                H, W = H_pad, W_pad
            u = int(torch.round(xy[0].clamp(0.0, 1.0) * (W - 1)).item())
            v = int(torch.round(xy[1].clamp(0.0, 1.0) * (H - 1)).item())
            x0, x1 = max(0, u - radius), min(W, u + radius + 1)
            y0, y1 = max(0, v - radius), min(H, v + radius + 1)
            anchor = xyzmap[b, y0:y1, x0:x1].reshape(-1, 3)
            anchor_valid = (
                torch.isfinite(anchor).all(dim=-1)
                & (anchor.norm(dim=-1) > 1e-8)
                & (anchor[:, 2] > min_z)
            )
            anchor_valid_counts.append(int(anchor_valid.sum().item()))
            anchor = anchor[anchor_valid]
            if anchor.numel() == 0:
                continue

            hand_distances = []
            for hand_idx in range(hand_points.shape[2]):
                valid_frames = hand_mask_global[b, :, hand_idx].to(device=device, dtype=torch.bool)
                if not bool(valid_frames.any().item()):
                    continue
                points = hand_points[b, :, hand_idx]
                dist_sq = (points[:, :, None, :] - anchor[None, None, :, :]).square().sum(dim=-1)
                frame_dist = torch.sqrt(dist_sq.amin(dim=(1, 2)).clamp_min(0.0) + 1e-12)
                frame_dist = frame_dist[valid_frames]
                if tau > 0.0:
                    hand_dist = -tau * torch.logsumexp(-frame_dist / tau, dim=0)
                else:
                    hand_dist = frame_dist.min()
                hand_distances.append(hand_dist)

            if not hand_distances:
                continue
            coord_dist = torch.stack(hand_distances).min()
            coord_losses.append(F.relu(coord_dist - threshold))

    if not coord_losses:
        anchor_count_mean, anchor_count_min, anchor_count_max = _anchor_count_stats(
            anchor_valid_counts,
            zero,
        )
        return zero, zero, anchor_count_mean, anchor_count_min, anchor_count_max

    loss = torch.stack(coord_losses).mean()
    valid_count = loss.new_tensor(float(len(coord_losses)))
    anchor_count_mean, anchor_count_min, anchor_count_max = _anchor_count_stats(
        anchor_valid_counts,
        loss,
    )
    return loss, valid_count, anchor_count_mean, anchor_count_min, anchor_count_max


def _compute_touch_loss(inputs, decode_dict, endecoder, hand_mask_global, args):
    zero = decode_dict["hand_pose"].new_zeros(())
    pred_mano_params_c0 = _get_pred_mano_params_in_first_raw_camera(
        inputs,
        decode_dict,
        detach_orientation=True,
    )
    if pred_mano_params_c0 is None:
        return zero, zero, zero, zero, zero

    pred_geom_c0 = endecoder.mano_forward(**pred_mano_params_c0)
    return _compute_touch_loss_from_verts(
        inputs,
        pred_geom_c0["verts"],
        hand_mask_global,
        args,
    )


def _compute_gt_touch_loss(inputs, endecoder, hand_mask_global, args, ref_tensor):
    zero = ref_tensor.new_zeros(())
    gt_mano_params_c0 = _get_gt_mano_params_in_first_raw_camera(inputs, ref_tensor)
    if gt_mano_params_c0 is None:
        return zero, zero, zero, zero, zero

    with torch.no_grad():
        gt_geom_c0 = endecoder.mano_forward(**gt_mano_params_c0)
        return _compute_touch_loss_from_verts(
            inputs,
            gt_geom_c0["verts"],
            hand_mask_global,
            args,
        )

def compute_extra_anatomy_loss(inputs, outputs, ppl, mode):
    del mode
    weights = ppl.weights
    anatomy_weight = float(_weight_value(weights, "anatomy", 0.0))
    decode_dict = outputs.get("decode_dict")
    if anatomy_weight <= 0.0 or decode_dict is None:
        zero_ref = decode_dict["hand_pose"] if decode_dict is not None else outputs["model_output"]["pred_x_start"]
        return zero_ref.new_zeros(()), {}

    endecoder = ppl.endecoder
    hand_pose = decode_dict["hand_pose"]
    betas = decode_dict["betas"]
    global_orient = decode_dict["global_orient"]
    B, L = hand_pose.shape[:2]

    hand_mask = inputs.get("mask", {}).get("hand_valid_mask")
    if hand_mask is None:
        return hand_pose.new_zeros(()), {"anatomy_loss": hand_pose.new_zeros(())}
    hand_mask = hand_mask.to(device=hand_pose.device, dtype=torch.bool)
    if hand_mask.shape != (B, L, 2):
        raise ValueError(f"Expected hand_valid_mask shape {(B, L, 2)}, got {tuple(hand_mask.shape)}")

    axis_layers = getattr(endecoder, "anatomy_axis_layers", None)
    anatomy_loss_ee = getattr(endecoder, "anatomy_loss_ee", None)
    if axis_layers is None or anatomy_loss_ee is None:
        raise RuntimeError("MANOEnDecoder is missing anatomy loss modules.")

    mano_layers = [endecoder.mano_layer_left, endecoder.mano_layer_right]
    loss_per_hand = []
    with torch.cuda.amp.autocast(enabled=False):
        hand_pose_f = hand_pose.float()
        betas_f = betas.float()
        global_orient_f = global_orient.float()
        for hand_idx, (mano_layer, axis_layer) in enumerate(zip(mano_layers, axis_layers)):
            pose_coeffs = torch.cat(
                [global_orient_f[:, :, hand_idx], hand_pose_f[:, :, hand_idx]],
                dim=-1,
            ).reshape(B * L, 48)
            betas_hand = betas_f[:, :, hand_idx].reshape(B * L, 10)

            mano_output = mano_layer(pose_coeffs, betas_hand)
            _, _, euler_angles = axis_layer(mano_output.transforms_abs)
            hand_loss = anatomy_loss_ee(euler_angles).reshape(B, L, 15)
            loss_per_hand.append(hand_loss)

        anatomy_loss_raw = torch.stack(loss_per_hand, dim=2)
        anatomy_loss = _masked_mean(anatomy_loss_raw, hand_mask[..., None])

    return anatomy_loss * anatomy_weight, {"anatomy_loss": anatomy_loss}
