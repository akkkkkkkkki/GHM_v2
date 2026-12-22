"""Camera-space 3D/2D geometry, metric depth, and camera-consistency losses."""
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
from model.losses.common import EGODEX_DATASET_IDS
from model.losses.common import EGODEX_KNUCKLE_JOINTS
from model.losses.common import EGODEX_PALM_JOINTS
from model.losses.common import EGODEX_PIP_ANCHOR_JOINTS
from model.losses.common import HOT3D_DATASET_IDS
from model.losses.common import NO_J2D_SUPERVISION_DATASETS
from model.losses.common import _broadcast_sequence_mask
from model.losses.common import _canonicalize_root_centered_joints
from model.losses.common import _consistency_enabled_for_mode
from model.losses.common import _consistency_timestep_sample_mask
from model.losses.common import _dataset_sample_mask
from model.losses.common import _exclude_simple_motion_fields
from model.losses.common import _expand_valid_hand_mask_to_motion
from model.losses.common import _gate_go_c_motion_mask_by_f_imgseq
from model.losses.common import _get_dataset_sample_mask
from model.losses.common import _get_image_hand_mask
from model.losses.common import _get_j2d_supervision_sample_mask
from model.losses.common import _get_jointgt_sample_mask
from model.losses.common import _get_jointgt_sample_mask_with_any
from model.losses.common import _get_jointgt_valid_mask
from model.losses.common import _get_mano_sample_mask
from model.losses.common import _get_safe_bbx_xys
from model.losses.common import _get_safe_pred_cam
from model.losses.common import _get_sample_bool_mask
from model.losses.common import _get_valid_hand_mask
from model.losses.common import _mano_pred_cam_target_valid_mask
from model.losses.common import _mask_hot3d_left_beta_simple_target
from model.losses.common import _mask_previous_delta_motion_targets
from model.losses.common import _masked_mean
from model.losses.common import _masked_mean_per_sample
from model.losses.common import _masked_sum_and_count
from model.losses.common import _masked_timestep_weighted_mean
from model.losses.common import _metric_depth_loss_terms
from model.losses.common import _override_hot3d_corrected_left_gt_geometry
from model.losses.common import _resolve_egodex_cr_j3d_mode
from model.losses.common import FINGER_DISTAL_BONE_PAIRS
from model.losses.common import FINGER_PINCH_TIP_PAIRS
from model.losses.common import _rotation_cosine_from_axis_angle
from model.losses.common import _rotation_cosine_from_matrices
from model.losses.common import _transl_c0_diffusion_low_noise_selection
from model.losses.common import _transl_c0_diffusion_timestep_weights
from model.losses.common import _weight_value
from model.losses.consistency import _absolute_go_c0_to_ci_consistency_terms
from model.losses.consistency import _absolute_transl_c0_to_ci_wrist_consistency_terms
from model.losses.consistency import _adjacent_pair_mask
from model.losses.consistency import _anchor_count_stats
from model.losses.consistency import _camera_c0_to_ci_transform
from model.losses.consistency import _camera_to_world_transform
from model.losses.consistency import _cached_raw_extrinsic_frame_valid
from model.losses.consistency import _compute_gv0_root_params_from_pred
from model.losses.consistency import _delta_global_orient_c0_chordal_terms
from model.losses.consistency import _delta_global_orient_prev_chordal_terms
from model.losses.consistency import _get_first_camera_global_orient_anchor
from model.losses.consistency import _get_gt_mano_params_in_first_raw_camera
from model.losses.consistency import _get_offset_aware_gt_mano_params_in_first_raw_camera
from model.losses.consistency import _get_pred_mano_params_in_first_raw_camera
from model.losses.consistency import _global_orient_c0_chordal_terms
from model.losses.consistency import _global_orient_c0_rollout_chordal_terms
from model.losses.consistency import _go_c0_to_ci_consistency_terms
from model.losses.consistency import _go_prev_pair_consistency_terms
from model.losses.consistency import _maybe_attach_global_orient_c0
from model.losses.consistency import _raw_extrinsic_frame_valid
from model.losses.consistency import _raw_extrinsic_valid
from model.losses.consistency import _recover_global_orient_c0_from_delta
from model.losses.consistency import _recover_global_orient_c0_from_prev
from model.losses.consistency import _recover_student_go_c0_from_teacher_frame0
from model.losses.consistency import _resolve_global_orient_c0
from model.losses.consistency import _rollout_transl_vel_c0_from_teacher_frame0
from model.losses.consistency import _transl_prev_local_pair_consistency_terms
from model.losses.consistency import _wrist_c0_to_ci_consistency_terms
from model.losses.anatomy_touch import _compute_gt_touch_loss, _compute_touch_loss, _compute_touch_loss_from_verts

def compute_extra_incam_loss(inputs, outputs, ppl, mode):
    weights = ppl.weights
    endecoder = ppl.endecoder
    model_output = outputs["model_output"]
    decode_dict = outputs["decode_dict"]
    extra_loss = 0
    extra_loss_dict = {}

    hand_mask = inputs["mask"]["hand_valid_mask"].to(dtype=torch.bool)
    bbx_mask = inputs["mask"].get("has_bbx_mask", torch.ones_like(hand_mask)).to(dtype=torch.bool)
    image_hand_mask = _get_image_hand_mask(inputs, hand_mask)
    condition_mask = inputs["condition_mask"]
    actual_f_imgseq_input_mask = condition_mask["has_f_imgseq_input_mask"].to(
        device=hand_mask.device,
        dtype=torch.bool,
    )
    if actual_f_imgseq_input_mask.shape != hand_mask.shape:
        raise ValueError(
            f"Expected actual f_imgseq input mask shape {tuple(hand_mask.shape)}, "
            f"got {tuple(actual_f_imgseq_input_mask.shape)}"
        )
    f_imgseq_input_mask = condition_mask.get(
        "has_f_imgseq_supervision_mask",
        condition_mask["has_f_imgseq_input_mask"],
    ).to(
        device=hand_mask.device,
        dtype=torch.bool,
    )
    if f_imgseq_input_mask.shape != hand_mask.shape:
        raise ValueError(
            f"Expected has_f_imgseq_input_mask shape {tuple(hand_mask.shape)}, "
            f"got {tuple(f_imgseq_input_mask.shape)}"
        )
    hand_mask_3d = _get_valid_hand_mask(inputs, allow_2d_only=False, allow_spv_incam_only=True)
    hand_mask_reproj = _get_valid_hand_mask(inputs, allow_2d_only=True, allow_spv_incam_only=False)
    # false的意思是如果incam only的话就不计算reproj这个loss
    safe_bbx_xys = _get_safe_bbx_xys(inputs)

    pred_cam = model_output.get("pred_cam")
    pred_cam_safe = None
    if pred_cam is not None:
        pred_cam_safe = _get_safe_pred_cam(pred_cam)

        existing_pred_mano = outputs.get("pred_mano_params_c")
        if (
            isinstance(existing_pred_mano, dict)
            and existing_pred_mano.get("hand_pose") is decode_dict["hand_pose"]
        ):
            pred_mano_params_c = existing_pred_mano
        else:
            pred_mano_params_c = endecoder.get_mano_params_incam(
                decode_dict,
                pred_cam_safe,
                safe_bbx_xys,
                inputs["K_fullimg"],
            )
            outputs["pred_mano_params_c"] = pred_mano_params_c
    else:
        pred_mano_params_c = {
            "hand_pose": decode_dict["hand_pose"],
            "betas": decode_dict["betas"],
            "global_orient": decode_dict["global_orient"],
            "transl": torch.zeros_like(inputs["mano_params_c"]["transl"]),
        }

    pred_geom_c = endecoder.mano_forward(**pred_mano_params_c)

    pred_c_j3d = pred_geom_c["joints"]
    pred_c_verts = pred_geom_c["verts"]
    B = pred_c_j3d.shape[0]
    device = pred_c_j3d.device
    mano_sample_mask = _get_mano_sample_mask(inputs, B, device)
    jointgt_sample_mask, has_any_jointgt = _get_jointgt_sample_mask_with_any(inputs, B, device)
    mano_sample_blh = mano_sample_mask[:, None, None]
    jointgt_sample_blh = jointgt_sample_mask[:, None, None]

    go_c0_to_ci_weight = float(
        _weight_value(weights, "go_c0_to_ci_consistency", 0.0)
    )
    transl_c0_to_ci_weight = float(
        _weight_value(weights, "transl_c0_to_ci_consistency", 0.0)
    )
    if not _consistency_enabled_for_mode(
        getattr(ppl, "args", {}),
        mode,
        option_name="go_consistency_modes",
    ):
        go_c0_to_ci_weight = 0.0
    if not _consistency_enabled_for_mode(
        getattr(ppl, "args", {}),
        mode,
        option_name="transl_consistency_modes",
    ):
        transl_c0_to_ci_weight = 0.0

    uses_prev_local_delta = "delta_global_orient_prev" in decode_dict
    uses_absolute_c0_orientation = "global_orient_c0" in decode_dict
    uses_abs_c0_translation = "transl_c0" in decode_dict
    if go_c0_to_ci_weight > 0.0 or transl_c0_to_ci_weight > 0.0:
        if "T_w2c_raw" not in inputs:
            raise KeyError("c0-to-ci consistency losses require inputs['T_w2c_raw']")
        if (
            not uses_prev_local_delta
            and "delta_global_orient_c0" not in decode_dict
            and not uses_absolute_c0_orientation
        ):
            raise KeyError(
                "c0-to-ci consistency requires global_orient_c0, "
                "delta_global_orient_prev, or legacy delta_global_orient_c0"
            )

    # Do not gate this by has_mano: joints-only samples can use calibrated
    # extrinsics for prediction-to-prediction consistency without MANO GT.
    # Prev-local turns this into an adjacent-pair mask; legacy c0 rollout still
    # applies the historical window-frame-0 anchor in its branch below.
    teacher_base_mask = (
        hand_mask
        & image_hand_mask
        & actual_f_imgseq_input_mask
        & bbx_mask
    )

    cached_extrinsic_frame_valid = None
    if (go_c0_to_ci_weight > 0.0 or transl_c0_to_ci_weight > 0.0) and "T_w2c_raw" in inputs:
        cached_extrinsic_frame_valid = _cached_raw_extrinsic_frame_valid(
            inputs,
            inputs["T_w2c_raw"],
            device,
        )

    if go_c0_to_ci_weight > 0.0:
        go_timestep_sample_mask = _consistency_timestep_sample_mask(
            outputs,
            mode,
            getattr(ppl, "args", {}),
            hand_mask.shape[0],
            hand_mask.device,
        )
        moving_teacher_go_ci = decode_dict["global_orient_c"]
        teacher_go_ci = outputs.get(
            "go_consistency_teacher_global_orient_c",
            moving_teacher_go_ci,
        )
        if teacher_go_ci.shape != moving_teacher_go_ci.shape:
            raise ValueError(
                "GO consistency teacher shape mismatch: "
                f"{tuple(teacher_go_ci.shape)} vs "
                f"{tuple(moving_teacher_go_ci.shape)}"
            )
        if teacher_go_ci is not moving_teacher_go_ci:
            teacher_lag_cosine = _rotation_cosine_from_axis_angle(
                moving_teacher_go_ci.detach().float(),
                teacher_go_ci.detach().float(),
            )
            teacher_lag_mask = (
                teacher_base_mask
                & torch.isfinite(moving_teacher_go_ci).all(dim=-1)
                & torch.isfinite(teacher_go_ci).all(dim=-1)
            )
            extra_loss_dict[
                "go_consistency_teacher_lag_error_deg"
            ] = _masked_mean(
                torch.rad2deg(torch.acos(teacher_lag_cosine.detach())),
                teacher_lag_mask,
            )
        if uses_prev_local_delta:
            pred_delta_go = decode_dict["delta_global_orient_prev"]
            (
                go_consistency_raw,
                go_consistency_deg,
                go_extrinsic_valid,
                teacher_delta_go,
            ) = _go_prev_pair_consistency_terms(
                pred_delta_go,
                teacher_go_ci,
                inputs["T_w2c_raw"],
                extrinsic_frame_valid=cached_extrinsic_frame_valid,
            )
            go_consistency_mask = (
                _adjacent_pair_mask(teacher_base_mask)
                & go_extrinsic_valid[:, :, None]
                & torch.isfinite(pred_delta_go).all(dim=-1)
                & _adjacent_pair_mask(
                    torch.isfinite(teacher_go_ci).all(dim=-1)
                )
                & torch.isfinite(teacher_delta_go).all(dim=(-1, -2))
            )
        elif "delta_global_orient_c0" in decode_dict:
            pred_delta_go = decode_dict["delta_global_orient_c0"]
            (
                go_consistency_raw,
                go_consistency_deg,
                go_extrinsic_valid,
                _,
            ) = _go_c0_to_ci_consistency_terms(
                pred_delta_go,
                teacher_go_ci,
                inputs["T_w2c_raw"],
            )
            go_consistency_mask = (
                teacher_base_mask
                & teacher_base_mask[:, :1]
                & go_extrinsic_valid[:, :, None]
                & torch.isfinite(pred_delta_go).all(dim=-1)
                & torch.isfinite(teacher_go_ci).all(dim=-1)
                & torch.isfinite(teacher_go_ci[:, :1]).all(dim=-1)
            )
        else:
            pred_absolute_go = decode_dict["global_orient_c0"]
            (
                go_consistency_raw,
                go_consistency_deg,
                go_extrinsic_valid,
                _,
            ) = _absolute_go_c0_to_ci_consistency_terms(
                pred_absolute_go,
                teacher_go_ci,
                inputs["T_w2c_raw"],
            )
            go_consistency_mask = (
                teacher_base_mask
                & go_extrinsic_valid[:, :, None]
                & torch.isfinite(pred_absolute_go).all(dim=-1)
                & torch.isfinite(teacher_go_ci).all(dim=-1)
            )

        go_consistency_mask = (
            go_consistency_mask & go_timestep_sample_mask[:, None, None]
        )

        go_consistency_loss = _masked_mean(
            go_consistency_raw,
            go_consistency_mask,
        )
        extra_loss += go_consistency_loss * go_c0_to_ci_weight
        extra_loss_dict["go_c0_to_ci_consistency_loss"] = go_consistency_loss
        extra_loss_dict["go_c0_to_ci_consistency_error_deg"] = _masked_mean(
            go_consistency_deg,
            go_consistency_mask,
        )
        extra_loss_dict[
            "go_c0_to_ci_consistency_t_eligible_ratio"
        ] = go_timestep_sample_mask.float().mean()

    if transl_c0_to_ci_weight > 0.0:
        if pred_cam is None:
            raise KeyError("transl_c0_to_ci_consistency requires model_output['pred_cam']")

        teacher_go_ci = decode_dict["global_orient_c"]
        teacher_transl_ci = pred_mano_params_c["transl"]
        teacher_wrist_ci = pred_c_j3d[..., 0, :]
        if uses_abs_c0_translation:
            student_translation_feature = decode_dict["transl_c0"]
            (
                transl_consistency_raw,
                transl_consistency_cm,
                transl_extrinsic_valid,
                student_translation_ci,
            ) = _absolute_transl_c0_to_ci_wrist_consistency_terms(
                student_translation_feature,
                teacher_go_ci,
                teacher_wrist_ci,
                decode_dict["hand_pose"],
                decode_dict["betas"],
                inputs["T_w2c_raw"],
                endecoder,
                extrinsic_frame_valid=cached_extrinsic_frame_valid,
            )
            extra_teacher_finite = torch.isfinite(
                teacher_wrist_ci.detach()
            ).all(dim=-1)
        elif uses_prev_local_delta:
            if "transl_delta_prev_local" not in decode_dict:
                raise KeyError(
                    "cam0_prev_local_delta consistency requires "
                    "decode_dict['transl_delta_prev_local']"
                )
            student_translation_feature = decode_dict["transl_delta_prev_local"]
            (
                transl_consistency_raw,
                transl_consistency_cm,
                transl_extrinsic_valid,
                teacher_delta_transl,
            ) = _transl_prev_local_pair_consistency_terms(
                student_translation_feature,
                teacher_go_ci,
                teacher_wrist_ci,
                decode_dict["hand_pose"],
                decode_dict["betas"],
                inputs["T_w2c_raw"],
                endecoder,
            )
        else:
            if "transl_vel_c0" not in decode_dict:
                raise KeyError(
                    "legacy c0 consistency requires decode_dict['transl_vel_c0']"
                )
            pred_delta_c0 = decode_dict["delta_global_orient_c0"]
            with torch.no_grad():
                student_go_c0_rot = _recover_student_go_c0_from_teacher_frame0(
                    pred_delta_c0,
                    teacher_go_ci,
                )
                student_go_c0 = matrix_to_axis_angle(student_go_c0_rot)
                zero_transl = torch.zeros_like(pred_mano_params_c["transl"])
                student_root_offset_c0 = endecoder.mano_forward(
                    hand_pose=decode_dict["hand_pose"].detach(),
                    betas=decode_dict["betas"].detach(),
                    global_orient=student_go_c0.detach(),
                    transl=zero_transl,
                )["joints"][..., 0, :]

            student_translation_feature = decode_dict["transl_vel_c0"]
            (
                transl_consistency_raw,
                transl_consistency_cm,
                transl_extrinsic_valid,
                student_translation_ci,
            ) = _wrist_c0_to_ci_consistency_terms(
                student_translation_feature,
                teacher_transl_ci,
                student_root_offset_c0,
                teacher_wrist_ci,
                inputs["T_w2c_raw"],
            )
            extra_teacher_finite = torch.isfinite(teacher_wrist_ci.detach()).all(dim=-1)

        teacher_depth_valid = teacher_transl_ci[..., 2].detach() > 0.05
        if uses_abs_c0_translation:
            teacher_geometry_finite = (
                torch.isfinite(teacher_wrist_ci.detach()).all(dim=-1)
                & torch.isfinite(decode_dict["hand_pose"].detach()).all(dim=-1)
                & torch.isfinite(decode_dict["betas"].detach()).all(dim=-1)
            )
            transl_consistency_mask = (
                teacher_base_mask
                & transl_extrinsic_valid[:, :, None]
                & teacher_depth_valid
                & torch.isfinite(teacher_go_ci).all(dim=-1)
                & torch.isfinite(teacher_transl_ci.detach()).all(dim=-1)
                & teacher_geometry_finite
                & torch.isfinite(student_translation_feature).all(dim=-1)
                & extra_teacher_finite
                & torch.isfinite(student_translation_ci).all(dim=-1)
            )
        elif uses_prev_local_delta:
            teacher_geometry_finite = (
                torch.isfinite(teacher_wrist_ci.detach()).all(dim=-1)
                & torch.isfinite(decode_dict["hand_pose"].detach()).all(dim=-1)
                & torch.isfinite(decode_dict["betas"].detach()).all(dim=-1)
            )
            transl_consistency_mask = (
                _adjacent_pair_mask(teacher_base_mask)
                & transl_extrinsic_valid[:, :, None]
                & _adjacent_pair_mask(teacher_depth_valid)
                & _adjacent_pair_mask(
                    torch.isfinite(teacher_go_ci).all(dim=-1)
                )
                & _adjacent_pair_mask(
                    torch.isfinite(teacher_transl_ci).all(dim=-1)
                )
                & _adjacent_pair_mask(teacher_geometry_finite)
                & torch.isfinite(student_translation_feature).all(dim=-1)
                & torch.isfinite(teacher_delta_transl).all(dim=-1)
            )
        else:
            transl_consistency_mask = (
                teacher_base_mask
                & teacher_base_mask[:, :1]
                & transl_extrinsic_valid[:, :, None]
                & teacher_depth_valid
                & (teacher_transl_ci[:, :1, :, 2].detach() > 0.05)
                & torch.isfinite(student_translation_feature).all(dim=-1)
                & torch.isfinite(teacher_transl_ci.detach()).all(dim=-1)
                & torch.isfinite(teacher_transl_ci[:, :1].detach()).all(dim=-1)
                & extra_teacher_finite
                & torch.isfinite(student_translation_ci).all(dim=-1)
            )
            transl_consistency_mask = transl_consistency_mask.clone()
            transl_consistency_mask[:, 0] = False
        transl_consistency_loss = _masked_mean(
            transl_consistency_raw,
            transl_consistency_mask[..., None],
        )
        extra_loss += transl_consistency_loss * transl_c0_to_ci_weight
        extra_loss_dict[
            "transl_c0_to_ci_consistency_loss"
        ] = transl_consistency_loss
        extra_loss_dict[
            "transl_c0_to_ci_consistency_error_cm"
        ] = _masked_mean(
            transl_consistency_cm,
            transl_consistency_mask,
        )

    if "mano_params_c" in inputs:
        mano_c = inputs["mano_params_c"]
        gt_geom_sig = (
            mano_c["pose"].data_ptr(),
            tuple(mano_c["pose"].shape),
            mano_c["pose"].device,
            torch.is_autocast_enabled(),
        )
        cached_gt_geom = inputs.get("_cached_gt_geom_c")
        if cached_gt_geom is not None and cached_gt_geom[0] == gt_geom_sig:
            gt_geom_c = cached_gt_geom[1]
        else:
            with torch.no_grad():
                gt_geom_c = endecoder.mano_forward(**mano_c)
                gt_geom_c = _override_hot3d_corrected_left_gt_geometry(
                    inputs,
                    gt_geom_c,
                    endecoder,
                    ppl.args,
                )
            inputs["_cached_gt_geom_c"] = (gt_geom_sig, gt_geom_c)
    else:
        gt_geom_c = None
    gt_c_j3d = torch.zeros_like(pred_c_j3d)
    gt_c_verts = None
    if gt_geom_c is not None:
        gt_mano_j3d = gt_geom_c["joints"].to(pred_c_j3d)
        gt_c_j3d = torch.where(
            mano_sample_mask[:, None, None, None, None],
            gt_mano_j3d,
            gt_c_j3d,
        )
        gt_c_verts = gt_geom_c["verts"].to(pred_c_verts)

    if has_any_jointgt:
        jointgt_c_j3d = inputs["joints_3d_c"].to(device=device, dtype=pred_c_j3d.dtype)
        if jointgt_c_j3d.shape != pred_c_j3d.shape:
            raise ValueError(
                f"Expected joints_3d_c shape {tuple(pred_c_j3d.shape)}, "
                f"got {tuple(jointgt_c_j3d.shape)}"
            )
        gt_c_j3d = torch.where(
            jointgt_sample_mask[:, None, None, None, None],
            jointgt_c_j3d,
            gt_c_j3d,
        )

    mano_cr_mask = hand_mask_3d & image_hand_mask & f_imgseq_input_mask & mano_sample_blh
    jointgt_valid_mask = _get_jointgt_valid_mask(inputs, hand_mask)
    egodex_cr_mode = _resolve_egodex_cr_j3d_mode(getattr(ppl, "args", {}))
    egodex_jointgt_mask = None
    has_egodex_jointgt = False
    if has_any_jointgt and egodex_cr_mode != "all_21":
        egodex_jointgt_mask = jointgt_sample_mask & _get_dataset_sample_mask(
            inputs,
            EGODEX_DATASET_IDS,
            B,
            device,
        )
        has_egodex_jointgt = bool(egodex_jointgt_mask.any().item())

    jointgt_anchor_valid_mask = jointgt_valid_mask[..., [0]]
    gt_cr_anchor = gt_c_j3d[..., :1, :]
    if has_egodex_jointgt and egodex_cr_mode == "mask_palm_6_pip_center":
        pip_indices = list(EGODEX_PIP_ANCHOR_JOINTS)
        pip_valid_mask = jointgt_valid_mask[..., pip_indices].all(
            dim=-1,
            keepdim=True,
        )
        jointgt_anchor_valid_mask = torch.where(
            egodex_jointgt_mask[:, None, None, None],
            pip_valid_mask,
            jointgt_anchor_valid_mask,
        )
        gt_pip_anchor = gt_c_j3d[..., pip_indices, :].mean(dim=-2, keepdim=True)
        gt_cr_anchor = torch.where(
            egodex_jointgt_mask[:, None, None, None, None],
            gt_pip_anchor,
            gt_cr_anchor,
        )

    jointgt_cr_mask = (
        hand_mask_3d[:, :, :, None]
        & jointgt_valid_mask
        & jointgt_anchor_valid_mask
        & jointgt_sample_blh[:, :, :, None]
    )
    if has_egodex_jointgt:
        masked_joints = (
            EGODEX_PALM_JOINTS
            if egodex_cr_mode == "mask_palm_6_pip_center"
            else EGODEX_KNUCKLE_JOINTS
        )
        egodex_joint_keep = torch.ones(
            jointgt_valid_mask.shape[-1],
            dtype=torch.bool,
            device=device,
        )
        egodex_joint_keep[list(masked_joints)] = False
        jointgt_cr_mask = jointgt_cr_mask & (
            ~egodex_jointgt_mask[:, None, None, None]
            | egodex_joint_keep[None, None, None, :]
        )
    joint_cr_mask = mano_cr_mask[:, :, :, None].expand_as(jointgt_valid_mask) | jointgt_cr_mask
    joint_cr_mask = (
        joint_cr_mask
        & torch.isfinite(gt_c_j3d).all(dim=-1)
        & torch.isfinite(gt_cr_anchor).all(dim=-1)
    )

    global_orient_c_weight = float(_weight_value(weights, "global_orient_c", 0.0))
    if global_orient_c_weight > 0.0 and "mano_params_c" in inputs:
        pred_go_c = decode_dict["global_orient"]
        gt_go_c = inputs["mano_params_c"]["global_orient"].to(device=pred_go_c.device, dtype=pred_go_c.dtype)
        go_c_mask = (
            hand_mask_3d
            & image_hand_mask
            & f_imgseq_input_mask
            & bbx_mask
            & mano_sample_blh
            & torch.isfinite(pred_go_c).all(dim=-1)
            & torch.isfinite(gt_go_c).all(dim=-1)
        )
        go_c_cos = _rotation_cosine_from_axis_angle(pred_go_c, gt_go_c)
        global_orient_c_loss = _masked_mean((1.0 - go_c_cos).clamp_min(0.0), go_c_mask)
        extra_loss += global_orient_c_loss * global_orient_c_weight
        extra_loss_dict["global_orient_c_loss"] = global_orient_c_loss
        with torch.no_grad():
            global_orient_c_error_deg = _masked_mean(
                torch.rad2deg(torch.acos(go_c_cos)),
                go_c_mask,
            )
        extra_loss_dict["global_orient_c_error_deg"] = global_orient_c_error_deg

    if _weight_value(weights, "cr_j3d", 0.0) > 0.0: # camera relative
        pred_cr_anchor = pred_c_j3d[..., :1, :]
        if has_egodex_jointgt and egodex_cr_mode == "mask_palm_6_pip_center":
            pred_pip_anchor = pred_c_j3d[
                ..., list(EGODEX_PIP_ANCHOR_JOINTS), :
            ].mean(dim=-2, keepdim=True)
            pred_cr_anchor = torch.where(
                egodex_jointgt_mask[:, None, None, None, None],
                pred_pip_anchor,
                pred_cr_anchor,
            )
        pred_cr_j3d = pred_c_j3d - pred_cr_anchor
        gt_cr_j3d = torch.nan_to_num(
            gt_c_j3d - gt_cr_anchor,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        cr_j3d_loss = F.mse_loss(pred_cr_j3d, gt_cr_j3d, reduction="none")
        cr_j3d_loss = _masked_mean(cr_j3d_loss, joint_cr_mask[..., None])
        extra_loss += cr_j3d_loss * _weight_value(weights, "cr_j3d", 0.0)
        extra_loss_dict["cr_j3d_loss"] = cr_j3d_loss

    finger_bone_j3d_weight = float(_weight_value(weights, "finger_bone_j3d", 0.0))
    finger_bone_dir_weight = float(_weight_value(weights, "finger_bone_dir", 0.0))
    if finger_bone_j3d_weight > 0.0 or finger_bone_dir_weight > 0.0:
        all_bone_pairs = FINGER_DISTAL_BONE_PAIRS + FINGER_PINCH_TIP_PAIRS
        num_phalanx = len(FINGER_DISTAL_BONE_PAIRS)
        parent_idx = [p for p, _ in all_bone_pairs]
        child_idx = [c for _, c in all_bone_pairs]

        pred_vecs = pred_c_j3d[..., child_idx, :] - pred_c_j3d[..., parent_idx, :]
        gt_vecs_raw = gt_c_j3d[..., child_idx, :] - gt_c_j3d[..., parent_idx, :]
        gt_vecs_finite = torch.isfinite(gt_vecs_raw).all(dim=-1)
        gt_vecs = torch.nan_to_num(gt_vecs_raw, nan=0.0, posinf=0.0, neginf=0.0)

        jointgt_pair_valid = (
            hand_mask_3d[:, :, :, None]
            & jointgt_sample_blh[:, :, :, None]
            & jointgt_valid_mask[..., parent_idx]
            & jointgt_valid_mask[..., child_idx]
        )
        pair_mask = (
            mano_cr_mask[:, :, :, None].expand_as(jointgt_pair_valid)
            | jointgt_pair_valid
        ) & gt_vecs_finite

        if finger_bone_j3d_weight > 0.0:
            bone_mse = F.mse_loss(pred_vecs, gt_vecs, reduction="none")
            finger_bone_j3d_loss = _masked_mean(bone_mse, pair_mask[..., None])
            extra_loss += finger_bone_j3d_loss * finger_bone_j3d_weight
            extra_loss_dict["finger_bone_j3d_loss"] = finger_bone_j3d_loss

        if finger_bone_dir_weight > 0.0:
            pred_phalanx = pred_vecs[..., :num_phalanx, :]
            gt_phalanx = gt_vecs[..., :num_phalanx, :]
            phalanx_len_ok = gt_phalanx.norm(dim=-1) > 1e-4
            phalanx_mask = pair_mask[..., :num_phalanx] & phalanx_len_ok
            cos_sim = F.cosine_similarity(
                pred_phalanx,
                gt_phalanx,
                dim=-1,
                eps=1e-6,
            ).clamp(-1.0, 1.0)
            finger_bone_dir_loss = _masked_mean(
                (1.0 - cos_sim).clamp_min(0.0),
                phalanx_mask,
            )
            extra_loss += finger_bone_dir_loss * finger_bone_dir_weight
            extra_loss_dict["finger_bone_dir_loss"] = finger_bone_dir_loss
            with torch.no_grad():
                safe_cos = cos_sim.detach().clamp(-1.0 + 1e-6, 1.0 - 1e-6)
                extra_loss_dict["finger_bone_angle_deg"] = _masked_mean(
                    torch.rad2deg(torch.acos(safe_cos)),
                    phalanx_mask,
                )

    betas_prior_weight = float(_weight_value(weights, "betas_prior", 0.0))
    if betas_prior_weight > 0.0 and "betas" in decode_dict:
        pred_betas = decode_dict["betas"].float()
        non_mano_only = bool(
            getattr(ppl, "args", {}).get("betas_prior_non_mano_only", True)
        )
        betas_hand_mask = (
            hand_mask & (~mano_sample_blh) if non_mano_only else hand_mask
        )
        betas_hand_mask = betas_hand_mask & torch.isfinite(pred_betas).all(dim=-1)
        betas_prior_loss = _masked_mean(
            pred_betas.pow(2),
            betas_hand_mask[..., None],
        )
        extra_loss += betas_prior_loss * betas_prior_weight
        extra_loss_dict["betas_prior_loss"] = betas_prior_loss
        with torch.no_grad():
            extra_loss_dict["pred_betas_norm"] = _masked_mean(
                torch.linalg.norm(pred_betas.detach(), dim=-1),
                betas_hand_mask,
            )

    canonical_j3d_weight = float(
        _weight_value(weights, "canonical_j3d", 0.0)
    )
    if (
        canonical_j3d_weight > 0.0
        and mode == "regression"
        and gt_geom_c is not None
        and "mano_params_c" in inputs
    ):
        pred_local_j3d = _canonicalize_root_centered_joints(
            pred_c_j3d,
            decode_dict["global_orient"],
        )
        gt_local_j3d = _canonicalize_root_centered_joints(
            gt_c_j3d,
            inputs["mano_params_c"]["global_orient"].to(
                device=pred_c_j3d.device,
                dtype=pred_c_j3d.dtype,
            ),
        )
        canonical_mask = (
            mano_cr_mask[..., None]
            & torch.isfinite(pred_local_j3d).all(dim=-1)
            & torch.isfinite(gt_local_j3d).all(dim=-1)
        )
        canonical_j3d_loss = F.mse_loss(
            pred_local_j3d,
            gt_local_j3d,
            reduction="none",
        )
        canonical_j3d_loss = _masked_mean(
            canonical_j3d_loss,
            canonical_mask[..., None],
        )
        extra_loss += canonical_j3d_loss * canonical_j3d_weight
        extra_loss_dict["canonical_j3d_loss"] = canonical_j3d_loss

    if _weight_value(weights, "cr_verts3d", 0.0) > 0.0:
        if gt_c_verts is not None:
            pred_cr_verts = pred_c_verts - pred_c_j3d[..., :1, :]
            gt_cr_verts = gt_c_verts - gt_c_j3d[..., :1, :]
            cr_verts3d_loss = F.mse_loss(pred_cr_verts, gt_cr_verts, reduction="none")
            cr_verts3d_loss = _masked_mean(
                cr_verts3d_loss,
                mano_cr_mask[..., None, None],
            )
        else:
            cr_verts3d_loss = pred_c_verts.new_zeros(())
        extra_loss += cr_verts3d_loss * _weight_value(weights, "cr_verts3d", 0.0)
        extra_loss_dict["cr_verts3d_loss"] = cr_verts3d_loss

    if _weight_value(weights, "transl_c", 0.0) > 0.0 and pred_cam is not None:
        transl_c_sum = pred_cam.new_zeros(())
        transl_c_count = pred_cam.new_zeros(())
        if gt_geom_c is not None:
            gt_mano_transl_c = inputs["mano_params_c"]["transl"]
            gt_pred_cam_raw = endecoder.get_a_pred_cam(
                gt_mano_transl_c,
                safe_bbx_xys,
                inputs["K_fullimg"],
            )
            valid_mask = _mano_pred_cam_target_valid_mask(
                gt_mano_transl_c,
                inputs["bbx_xys"],
                gt_pred_cam_raw,
            )
            gt_pred_cam = torch.nan_to_num(
                gt_pred_cam_raw,
                nan=-1.0,
                posinf=-1.0,
                neginf=-1.0,
            )
            mano_transl_loss = F.mse_loss(pred_cam, gt_pred_cam, reduction="none") # 这个loss是直接监督pred cam的啊
            mano_transl_mask = (
                hand_mask_3d
                & image_hand_mask
                & f_imgseq_input_mask
                & bbx_mask
                & valid_mask
                & mano_sample_blh
            )
            loss_sum, loss_count = _masked_sum_and_count(mano_transl_loss, mano_transl_mask[..., None])
            transl_c_sum = transl_c_sum + loss_sum
            transl_c_count = transl_c_count + loss_count

        if has_any_jointgt:
            pred_transl_c = endecoder.compute_transl_full_cam(
                pred_cam_safe,
                safe_bbx_xys,
                inputs["K_fullimg"],
            )
            pred_root_offset_c = (
                pred_c_j3d[..., 0, :] - pred_mano_params_c["transl"]
            ).detach().to(device=device, dtype=pred_transl_c.dtype)
            pred_root_c = pred_transl_c + pred_root_offset_c
            gt_root_c = inputs["joints_3d_c"][..., 0, :].to(device=device, dtype=pred_transl_c.dtype)
            root_valid_mask = jointgt_valid_mask[..., 0]
            valid_mask = (
                (inputs["bbx_xys"][..., 2] > 0)
                & torch.isfinite(pred_root_c).all(dim=-1)
                & torch.isfinite(gt_root_c).all(dim=-1)
                & (gt_root_c[..., 2] > 0.05)
                & root_valid_mask
            )
            jointgt_transl_loss = F.mse_loss(pred_root_c, gt_root_c, reduction="none")
            jointgt_transl_mask = (
                hand_mask_3d
                & image_hand_mask
                & f_imgseq_input_mask
                & bbx_mask
                & valid_mask
                & jointgt_sample_blh
            )
            loss_sum, loss_count = _masked_sum_and_count(jointgt_transl_loss, jointgt_transl_mask[..., None])
            transl_c_sum = transl_c_sum + loss_sum
            transl_c_count = transl_c_count + loss_count

        transl_c_loss = transl_c_sum / transl_c_count.clamp_min(1.0)
        extra_loss += transl_c_loss * _weight_value(weights, "transl_c", 0.0)
        extra_loss_dict["transl_c_loss"] = transl_c_loss

    direct_depth_c_weight = float(_weight_value(weights, "direct_depth_c", 0.0))
    if direct_depth_c_weight > 0.0 and mode == "regression":
        if pred_cam is None:
            raise KeyError("direct_depth_c requires model_output['pred_cam']")

        pred_transl_c = pred_mano_params_c["transl"]
        target_transl_c = torch.zeros_like(pred_transl_c)
        depth_supervision_mask = torch.zeros_like(hand_mask, dtype=torch.bool)
        common_depth_mask = (
            hand_mask_3d
            & image_hand_mask
            & f_imgseq_input_mask
            & bbx_mask
            & (inputs["bbx_xys"][..., 2] > 0)
        )

        if "mano_params_c" in inputs:
            mano_target_transl_c = inputs["mano_params_c"]["transl"].to(
                device=pred_transl_c.device,
                dtype=pred_transl_c.dtype,
            )
            target_transl_c = torch.where(
                mano_sample_blh[..., None],
                mano_target_transl_c,
                target_transl_c,
            )
            depth_supervision_mask |= (
                common_depth_mask
                & mano_sample_blh
                & torch.isfinite(mano_target_transl_c).all(dim=-1)
                & (mano_target_transl_c[..., 2] > 0.05)
            )

        if has_any_jointgt:
            jointgt_wrist_c = inputs["joints_3d_c"][..., 0, :].to(
                device=pred_transl_c.device,
                dtype=pred_transl_c.dtype,
            )
            pred_root_offset_c = (
                pred_c_j3d[..., 0, :] - pred_transl_c
            ).detach().to(
                device=pred_transl_c.device,
                dtype=pred_transl_c.dtype,
            )
            jointgt_target_transl_c = jointgt_wrist_c - pred_root_offset_c
            target_transl_c = torch.where(
                jointgt_sample_blh[..., None],
                jointgt_target_transl_c,
                target_transl_c,
            )
            depth_supervision_mask |= (
                common_depth_mask
                & jointgt_sample_blh
                & jointgt_valid_mask[..., 0]
                & torch.isfinite(jointgt_wrist_c).all(dim=-1)
                & torch.isfinite(pred_root_offset_c).all(dim=-1)
                & (jointgt_wrist_c[..., 2] > 0.05)
            )

        depth_supervision_mask &= torch.isfinite(pred_transl_c).all(dim=-1)
        depth_squared_error_m2, depth_absolute_error_mm = _metric_depth_loss_terms(
            pred_transl_c,
            target_transl_c,
        )
        direct_depth_c_loss = _masked_mean(
            depth_squared_error_m2,
            depth_supervision_mask,
        )
        extra_loss += direct_depth_c_loss * direct_depth_c_weight
        extra_loss_dict["direct_depth_c_loss"] = direct_depth_c_loss
        with torch.no_grad():
            extra_loss_dict["direct_depth_c_error_mm"] = _masked_mean(
                depth_absolute_error_mm,
                depth_supervision_mask,
            )

    if _weight_value(weights, "j2d", 0.0) > 0.0:
        reproj_z_thr = 0.05
        pred_c_j3d_safe = pred_c_j3d.clone()
        pred_c_j3d_safe[..., 2].clamp_(min=reproj_z_thr)

        pred_j2d_01 = endecoder.project_to_bi01(pred_c_j3d_safe, safe_bbx_xys, inputs["K_fullimg"])
        gt_kp2d = inputs.get("raw_kp2d", inputs["kp2d"])
        gt_j2d_01 = endecoder.normalize_kp2d_to_bi01(gt_kp2d[..., :2], safe_bbx_xys)
        valid_mask = (
            (gt_j2d_01[..., 0] > 0.0)
            & (gt_j2d_01[..., 0] < 1.0)
            & (gt_j2d_01[..., 1] > 0.0)
            & (gt_j2d_01[..., 1] < 1.0)
            & (inputs["bbx_xys"][..., 2, None] > 0)
        )
        j2d_sample_mask = _get_j2d_supervision_sample_mask(inputs, B, device)
        joint_mask = (
            hand_mask_reproj
            & image_hand_mask
            & f_imgseq_input_mask
            & bbx_mask
            & j2d_sample_mask[:, None, None]
        )[..., None] & valid_mask
        if has_any_jointgt:
            joint_mask = joint_mask & (~jointgt_sample_mask[:, None, None, None] | jointgt_valid_mask)

        j2d_loss = F.smooth_l1_loss(pred_j2d_01, gt_j2d_01, reduction="none", beta=0.05)
        j2d_loss = _masked_mean(j2d_loss, joint_mask[..., None])
        extra_loss += j2d_loss * _weight_value(weights, "j2d", 0.0)
        extra_loss_dict["j2d_loss"] = j2d_loss

    if _weight_value(weights, "verts2d", 0.0) > 0.0 and pred_cam is not None:
        if gt_c_verts is not None:
            reproj_z_thr = 0.05
            pred_c_verts_safe = pred_c_verts.clone()
            gt_c_verts_safe = gt_c_verts.clone()
            pred_c_verts_safe[..., 2].clamp_(min=reproj_z_thr)
            gt_c_verts_safe[..., 2].clamp_(min=reproj_z_thr)

            pred_verts2d_01 = endecoder.project_to_bi01(pred_c_verts_safe, safe_bbx_xys, inputs["K_fullimg"])
            gt_verts2d_01 = endecoder.project_to_bi01(gt_c_verts_safe, safe_bbx_xys, inputs["K_fullimg"])
            valid_mask = (
                (gt_verts2d_01[..., 0] > 0.0)
                & (gt_verts2d_01[..., 0] < 1.0)
                & (gt_verts2d_01[..., 1] > 0.0)
                & (gt_verts2d_01[..., 1] < 1.0)
                & (inputs["bbx_xys"][..., 2, None] > 0)
            )
            verts2d_mask = (
                hand_mask_reproj
                & image_hand_mask
                & f_imgseq_input_mask
                & bbx_mask
                & mano_sample_blh
            )[..., None] & valid_mask

            verts2d_loss = F.smooth_l1_loss(pred_verts2d_01, gt_verts2d_01, reduction="none", beta=0.05)
            verts2d_loss = _masked_mean(verts2d_loss, verts2d_mask[..., None])
        else:
            verts2d_loss = pred_c_verts.new_zeros(())
        extra_loss += verts2d_loss * _weight_value(weights, "verts2d", 0.0)
        extra_loss_dict["verts2d_loss"] = verts2d_loss

    return extra_loss, extra_loss_dict
