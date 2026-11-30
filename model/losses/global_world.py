"""World-space and first-camera-frame (C0 / GV0) trajectory losses."""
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
from model.losses.common import _broadcast_sequence_mask
from model.losses.common import _consistency_enabled_for_mode
from model.losses.common import _consistency_timestep_sample_mask
from model.losses.common import _get_jointgt_sample_mask
from model.losses.common import _get_jointgt_valid_mask
from model.losses.common import _get_mano_sample_mask
from model.losses.common import _get_sample_bool_mask
from model.losses.common import _get_valid_hand_mask
from model.losses.common import _masked_mean
from model.losses.common import _masked_mean_per_sample
from model.losses.common import _masked_sum_and_count
from model.losses.common import _masked_timestep_weighted_mean
from model.losses.common import _override_hot3d_corrected_left_gt_geometry
from model.losses.common import _rollout_local_transl_vel_zero
from model.losses.common import _rotation_cosine_from_axis_angle
from model.losses.common import _rotation_cosine_from_matrices
from model.losses.common import _transl_c0_diffusion_low_noise_selection
from model.losses.common import _transl_c0_diffusion_timestep_weights
from model.losses.common import _weight_value
from model.losses.consistency import _adjacent_pair_mask
from model.losses.consistency import _anchor_count_stats
from model.losses.consistency import _camera_to_world_transform
from model.losses.consistency import _compute_gv0_root_params_from_pred
from model.losses.consistency import _delta_global_orient_c0_chordal_terms
from model.losses.consistency import _delta_global_orient_prev_chordal_terms
from model.losses.consistency import _get_first_camera_global_orient_anchor
from model.losses.consistency import _get_gt_mano_params_in_first_raw_camera
from model.losses.consistency import _get_offset_aware_gt_mano_params_in_first_raw_camera
from model.losses.consistency import _get_pred_mano_params_in_first_raw_camera
from model.losses.consistency import _global_orient_c0_chordal_terms
from model.losses.consistency import _global_orient_c0_rollout_chordal_terms
from model.losses.consistency import _go_prev_pair_consistency_terms
from model.losses.consistency import _maybe_attach_global_orient_c0
from model.losses.consistency import _raw_extrinsic_frame_valid
from model.losses.consistency import _raw_extrinsic_valid
from model.losses.consistency import _transl_prev_local_pair_consistency_terms
from model.losses.anatomy_touch import _compute_touch_loss

def compute_extra_global_loss(inputs, outputs, ppl, mode):
    weights = ppl.weights
    decode_dict = outputs["decode_dict"]
    endecoder = ppl.endecoder
    extra_loss = 0
    extra_loss_dict = {}

    hand_mask_global = _get_valid_hand_mask(inputs, allow_2d_only=False, allow_spv_incam_only=False)
    mano_sample_mask = _get_mano_sample_mask(
        inputs,
        hand_mask_global.shape[0],
        hand_mask_global.device,
    )
    hand_mask_global = hand_mask_global & mano_sample_mask[:, None, None]

    def get_c0_valid_mask():
        valid_mask = hand_mask_global
        if "T_w2c_raw" in inputs:
            raw_valid = _raw_extrinsic_valid(inputs["T_w2c_raw"].to(device=decode_dict["hand_pose"].device))
            valid_mask = valid_mask & raw_valid[:, None, None]
        return valid_mask

    with torch.no_grad():
        pred_mano_params_c0 = _get_pred_mano_params_in_first_raw_camera(
            inputs,
            decode_dict,
            detach_orientation=False,
        )
        if "transl_c0" in decode_dict:
            gt_mano_params_c0 = (
                _get_offset_aware_gt_mano_params_in_first_raw_camera(
                    inputs,
                    decode_dict["hand_pose"],
                    endecoder,
                )
            )
        else:
            gt_mano_params_c0 = _get_gt_mano_params_in_first_raw_camera(
                inputs,
                decode_dict["hand_pose"],
            )
        if pred_mano_params_c0 is not None and gt_mano_params_c0 is not None:
            transl_c0_error = F.l1_loss(
                pred_mano_params_c0["transl"],
                gt_mano_params_c0["transl"],
                reduction="none",
            )
            transl_c0_error = _masked_mean(transl_c0_error, get_c0_valid_mask()[..., None])
            extra_loss_dict["transl_c0_error_loss"] = transl_c0_error
            extra_loss_dict["pred_gv_go_transl_c0_error_loss"] = transl_c0_error

    delta_c0_chordal_weight = float(
        _weight_value(weights, "delta_global_orient_c0_chordal", 0.0)
    )
    if delta_c0_chordal_weight > 0.0:
        if "delta_global_orient_c0" not in decode_dict:
            raise KeyError(
                "delta_global_orient_c0_chordal requires the cam0_rel_c0_vel "
                "encoding and decode_dict['delta_global_orient_c0']."
            )
        if gt_mano_params_c0 is None:
            raise KeyError(
                "delta_global_orient_c0_chordal requires mano_params_w and T_w2c_raw."
            )

        pred_delta_c0 = decode_dict["delta_global_orient_c0"]
        gt_global_orient_c0 = gt_mano_params_c0["global_orient"].to(pred_delta_c0)
        finite_mask = (
            torch.isfinite(pred_delta_c0).all(dim=-1)
            & torch.isfinite(gt_global_orient_c0).all(dim=-1)
        )
        delta_c0_mask = get_c0_valid_mask() & finite_mask
        safe_pred_delta_c0 = torch.where(
            delta_c0_mask[..., None],
            pred_delta_c0,
            torch.zeros_like(pred_delta_c0),
        )
        safe_gt_global_orient_c0 = torch.where(
            delta_c0_mask[..., None],
            gt_global_orient_c0,
            torch.zeros_like(gt_global_orient_c0),
        )
        chordal_per_rotation, geodesic_deg_per_rotation = (
            _delta_global_orient_c0_chordal_terms(
                safe_pred_delta_c0,
                safe_gt_global_orient_c0,
            )
        )
        delta_c0_chordal_loss = _masked_mean(
            chordal_per_rotation,
            delta_c0_mask,
        )
        extra_loss += delta_c0_chordal_loss * delta_c0_chordal_weight
        extra_loss_dict[
            "delta_global_orient_c0_chordal_loss"
        ] = delta_c0_chordal_loss
        with torch.no_grad():
            extra_loss_dict["delta_global_orient_c0_error_deg"] = _masked_mean(
                geodesic_deg_per_rotation,
                delta_c0_mask,
            )

    delta_prev_chordal_weight = float(
        _weight_value(weights, "delta_global_orient_prev_chordal", 0.0)
    )
    if delta_prev_chordal_weight > 0.0:
        if "delta_global_orient_prev" not in decode_dict:
            raise KeyError(
                "delta_global_orient_prev_chordal requires cam0_prev_local_delta"
            )
        if gt_mano_params_c0 is None:
            raise KeyError(
                "delta_global_orient_prev_chordal requires mano_params_w and T_w2c_raw"
            )

        pred_delta_prev = decode_dict["delta_global_orient_prev"]
        gt_global_orient_c0 = gt_mano_params_c0["global_orient"].to(pred_delta_prev)
        finite_mask = (
            torch.isfinite(pred_delta_prev).all(dim=-1)
            & torch.isfinite(gt_global_orient_c0).all(dim=-1)
        )
        base_valid = get_c0_valid_mask()
        delta_prev_mask = base_valid & finite_mask
        delta_prev_mask = delta_prev_mask.clone()
        delta_prev_mask[:, 1:] &= base_valid[:, :-1]
        delta_prev_mask[:, 0] = False
        safe_pred_delta_prev = torch.where(
            delta_prev_mask[..., None],
            pred_delta_prev,
            torch.zeros_like(pred_delta_prev),
        )
        safe_gt_global_orient_c0 = torch.where(
            delta_prev_mask[..., None],
            gt_global_orient_c0,
            torch.zeros_like(gt_global_orient_c0),
        )
        chordal_per_rotation, geodesic_deg_per_rotation = (
            _delta_global_orient_prev_chordal_terms(
                safe_pred_delta_prev,
                safe_gt_global_orient_c0,
            )
        )
        delta_prev_chordal_loss = _masked_mean(
            chordal_per_rotation,
            delta_prev_mask,
        )
        extra_loss += delta_prev_chordal_loss * delta_prev_chordal_weight
        extra_loss_dict[
            "delta_global_orient_prev_chordal_loss"
        ] = delta_prev_chordal_loss
        with torch.no_grad():
            extra_loss_dict["delta_global_orient_prev_error_deg"] = _masked_mean(
                geodesic_deg_per_rotation,
                delta_prev_mask,
            )

    absolute_c0_chordal_weight = float(
        _weight_value(weights, "global_orient_c0_chordal", 0.0)
    )
    if not _consistency_enabled_for_mode(
        getattr(ppl, "args", {}),
        mode,
        option_name="go_c0_chordal_modes",
        fallback_to_consistency_modes=False,
    ):
        absolute_c0_chordal_weight = 0.0
    if absolute_c0_chordal_weight > 0.0:
        if "global_orient_c0" not in decode_dict:
            raise KeyError(
                "global_orient_c0_chordal requires an absolute camera-0 "
                "orientation representation"
            )
        if gt_mano_params_c0 is None:
            raise KeyError(
                "global_orient_c0_chordal requires mano_params_w and T_w2c_raw"
            )

        pred_global_orient_c0 = decode_dict["global_orient_c0"]
        gt_global_orient_c0 = gt_mano_params_c0["global_orient"].to(
            pred_global_orient_c0
        )
        absolute_c0_mask = (
            get_c0_valid_mask()
            & torch.isfinite(pred_global_orient_c0).all(dim=-1)
            & torch.isfinite(gt_global_orient_c0).all(dim=-1)
        )
        safe_pred_global_orient_c0 = torch.where(
            absolute_c0_mask[..., None],
            pred_global_orient_c0,
            torch.zeros_like(pred_global_orient_c0),
        )
        safe_gt_global_orient_c0 = torch.where(
            absolute_c0_mask[..., None],
            gt_global_orient_c0,
            torch.zeros_like(gt_global_orient_c0),
        )
        chordal_per_rotation, geodesic_deg_per_rotation = (
            _global_orient_c0_chordal_terms(
                safe_pred_global_orient_c0,
                safe_gt_global_orient_c0,
            )
        )
        absolute_c0_chordal_loss = _masked_mean(
            chordal_per_rotation,
            absolute_c0_mask,
        )
        extra_loss += absolute_c0_chordal_loss * absolute_c0_chordal_weight
        extra_loss_dict[
            "global_orient_c0_chordal_loss"
        ] = absolute_c0_chordal_loss
        with torch.no_grad():
            extra_loss_dict["global_orient_c0_error_deg"] = _masked_mean(
                geodesic_deg_per_rotation,
                absolute_c0_mask,
            )

    go_c0_rollout_chordal_weight = float(
        _weight_value(weights, "global_orient_c0_rollout_chordal", 0.0)
    )
    if not _consistency_enabled_for_mode(
        getattr(ppl, "args", {}),
        mode,
        option_name="go_c0_rollout_modes",
        fallback_to_consistency_modes=False,
    ):
        go_c0_rollout_chordal_weight = 0.0
    if go_c0_rollout_chordal_weight > 0.0:
        if "delta_global_orient_prev" not in decode_dict:
            raise KeyError(
                "global_orient_c0_rollout_chordal requires cam0_prev_local_delta"
            )
        if gt_mano_params_c0 is None:
            raise KeyError(
                "global_orient_c0_rollout_chordal requires mano_params_w and T_w2c_raw"
            )

        pred_delta_prev = decode_dict["delta_global_orient_prev"]
        gt_global_orient_c0 = gt_mano_params_c0["global_orient"].to(pred_delta_prev)
        pred_delta_finite = torch.isfinite(pred_delta_prev).all(dim=-1)
        gt_frame_finite = torch.isfinite(gt_global_orient_c0).all(dim=-1)
        frame_valid = get_c0_valid_mask() & gt_frame_finite

        rollout_anchor_source = str(
            getattr(ppl, "args", {}).get(
                "go_c0_rollout_anchor_source",
                "gt",
            )
        )
        if rollout_anchor_source == "gt":
            rollout_anchor = gt_global_orient_c0[:, 0]
        elif rollout_anchor_source == "pred":
            if "global_orient_c" not in decode_dict:
                raise KeyError(
                    "pred go_c0 rollout anchor requires "
                    "decode_dict['global_orient_c']"
                )
            rollout_anchor = decode_dict["global_orient_c"][:, 0].to(
                pred_delta_prev
            )
        else:
            raise ValueError(
                "go_c0_rollout_anchor_source must be 'gt' or 'pred', got "
                f"{rollout_anchor_source!r}"
            )
        anchor_finite = torch.isfinite(rollout_anchor).all(dim=-1)
        frame_valid = frame_valid & anchor_finite[:, None]

        # A frame-0 rollout is only defined while every preceding adjacent
        # rotation and both endpoint frames are valid. Frame 0 is the GT anchor,
        # so it is excluded from the supervised mean.
        link_valid = frame_valid & pred_delta_finite
        link_valid = link_valid.clone()
        link_valid[:, 0] = frame_valid[:, 0]
        link_valid[:, 1:] &= frame_valid[:, :-1]
        rollout_mask = link_valid.to(torch.int64).cumprod(dim=1).bool()
        rollout_mask[:, 0] = False

        safe_pred_delta_prev = torch.where(
            pred_delta_finite[..., None],
            pred_delta_prev,
            torch.zeros_like(pred_delta_prev),
        )
        safe_gt_global_orient_c0 = torch.where(
            frame_valid[..., None],
            gt_global_orient_c0,
            torch.zeros_like(gt_global_orient_c0),
        )
        safe_rollout_anchor = torch.where(
            anchor_finite[..., None],
            rollout_anchor,
            torch.zeros_like(rollout_anchor),
        )
        rollout_chordal, rollout_geodesic_deg = (
            _global_orient_c0_rollout_chordal_terms(
                safe_pred_delta_prev,
                safe_gt_global_orient_c0,
                safe_rollout_anchor,
            )
        )
        go_c0_rollout_chordal_loss = _masked_mean(
            rollout_chordal,
            rollout_mask,
        )
        extra_loss += (
            go_c0_rollout_chordal_loss * go_c0_rollout_chordal_weight
        )
        extra_loss_dict[
            "global_orient_c0_rollout_chordal_loss"
        ] = go_c0_rollout_chordal_loss
        with torch.no_grad():
            extra_loss_dict["global_orient_c0_rollout_error_deg"] = _masked_mean(
                rollout_geodesic_deg,
                rollout_mask,
            )

    transl_c0_weight = float(_weight_value(weights, "transl_c0", 0.0))
    if transl_c0_weight <= 0.0:
        pred_gv_weight = float(_weight_value(weights, "pred_gv_go_transl_c0", 0.0))
        transl_c0_weight = pred_gv_weight if pred_gv_weight > 0.0 else float(_weight_value(weights, "transl_w", 0.0))

    (
        low_noise_selection,
        low_noise_extra_weight,
        low_noise_detach_rollout_orientation,
    ) = (
        _transl_c0_diffusion_low_noise_selection(
            outputs,
            ppl,
            mode,
            batch_size=hand_mask_global.shape[0],
            device=hand_mask_global.device,
        )
    )
    timestep_weights = _transl_c0_diffusion_timestep_weights(
        outputs,
        ppl,
        mode,
        batch_size=hand_mask_global.shape[0],
        device=hand_mask_global.device,
    )

    if (
        transl_c0_weight > 0.0
        or low_noise_selection is not None
        or timestep_weights is not None
    ):
        pred_mano_params_c0 = _get_pred_mano_params_in_first_raw_camera(
            inputs,
            decode_dict,
            detach_orientation=False,
        )
        if "transl_c0" in decode_dict:
            gt_mano_params_c0 = (
                _get_offset_aware_gt_mano_params_in_first_raw_camera(
                    inputs,
                    decode_dict["hand_pose"],
                    endecoder,
                )
            )
        else:
            gt_mano_params_c0 = _get_gt_mano_params_in_first_raw_camera(
                inputs,
                decode_dict["hand_pose"],
            )
        if pred_mano_params_c0 is not None and gt_mano_params_c0 is not None:
            transl_c0_loss_raw = F.l1_loss(
                pred_mano_params_c0["transl"],
                gt_mano_params_c0["transl"],
                reduction="none",
            )
            c0_valid_mask = get_c0_valid_mask()[..., None]
            transl_c0_loss = _masked_mean(transl_c0_loss_raw, c0_valid_mask)
            extra_loss_dict["transl_c0_loss"] = transl_c0_loss
            weighted_transl_c0_loss = transl_c0_loss
            if timestep_weights is not None:
                (
                    weighted_transl_c0_loss,
                    effective_weight_mean,
                ) = _masked_timestep_weighted_mean(
                    transl_c0_loss_raw,
                    c0_valid_mask,
                    timestep_weights,
                )
                extra_loss_dict[
                    "transl_c0_diffusion_timestep_weighted_loss"
                ] = weighted_transl_c0_loss
                extra_loss_dict[
                    "transl_c0_diffusion_timestep_weight_mean"
                ] = effective_weight_mean
            extra_loss += weighted_transl_c0_loss * transl_c0_weight

            if low_noise_selection is not None:
                low_noise_loss_raw = transl_c0_loss_raw
                if low_noise_detach_rollout_orientation:
                    low_noise_pred_mano_params_c0 = (
                        _get_pred_mano_params_in_first_raw_camera(
                            inputs,
                            decode_dict,
                            detach_orientation=True,
                        )
                    )
                    if low_noise_pred_mano_params_c0 is None:
                        raise RuntimeError(
                            "Could not reconstruct detached-orientation c0 "
                            "translation for low-noise supervision"
                        )
                    low_noise_loss_raw = F.l1_loss(
                        low_noise_pred_mano_params_c0["transl"],
                        gt_mano_params_c0["transl"],
                        reduction="none",
                    )
                selected_mask = (
                    c0_valid_mask
                    & low_noise_selection[:, None, None, None]
                )
                selected_sum, _ = _masked_sum_and_count(
                    low_noise_loss_raw,
                    selected_mask,
                )
                _, total_count = _masked_sum_and_count(
                    low_noise_loss_raw,
                    c0_valid_mask,
                )
                # Divide by the full valid batch count so this implements
                # mean_i[(base + extra * selected_i) * loss_i].
                low_noise_extra_loss = selected_sum / total_count.clamp_min(1.0)
                extra_loss += low_noise_extra_loss * low_noise_extra_weight
                selected_ratio = low_noise_selection.float().mean()
                extra_loss_dict[
                    "transl_c0_diffusion_low_noise_extra_loss"
                ] = low_noise_extra_loss
                extra_loss_dict[
                    "transl_c0_diffusion_low_noise_selected_ratio"
                ] = selected_ratio
                extra_loss_dict[
                    "transl_c0_diffusion_low_noise_effective_weight"
                ] = selected_ratio * low_noise_extra_weight

    touch_weight = float(_weight_value(weights, "touch", 0.0))
    if touch_weight > 0.0:
        (
            touch_loss,
            should_visit_count,
            anchor_count_mean,
            anchor_count_min,
            anchor_count_max,
        ) = _compute_touch_loss(
            inputs,
            decode_dict,
            endecoder,
            hand_mask_global,
            getattr(ppl, "args", {}),
        )
        extra_loss += touch_loss * touch_weight # 暂时注释掉看曲线
        extra_loss_dict["touch_loss"] = touch_loss
        extra_loss_dict["should_visit_count"] = should_visit_count
        extra_loss_dict["touch_anchor_valid_count_mean"] = anchor_count_mean
        extra_loss_dict["touch_anchor_valid_count_min"] = anchor_count_min
        extra_loss_dict["touch_anchor_valid_count_max"] = anchor_count_max

    return extra_loss, extra_loss_dict
