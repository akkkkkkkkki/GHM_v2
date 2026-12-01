"""Camera-to-world, C0-to-Ci, prev-pair, and rollout consistency loss terms."""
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
    _as_identity_rotation,
    _consistency_enabled_for_mode,
    _consistency_timestep_sample_mask,
    _get_valid_hand_mask,
    _masked_mean,
    _rollout_local_transl_vel_zero,
    _rotation_cosine_from_axis_angle,
    _rotation_cosine_from_matrices,
)

def _delta_global_orient_c0_chordal_terms(pred_delta_aa, gt_global_orient_c0):
    """Return scaled squared chordal loss and geodesic error per c0-relative rotation.

    The encoded c0 field is not an adjacent-frame increment.  Each frame stores
    ``R_c0(0)^T @ R_c0(t)``, so it can be supervised directly on SO(3).
    The returned chordal term is ``||R_pred - R_gt||_F^2 / 4 = 1 - cos(theta)``.
    """
    pred_delta_rot = axis_angle_to_matrix(pred_delta_aa.float())
    gt_c0_rot = axis_angle_to_matrix(gt_global_orient_c0.float())
    gt_delta_rot = gt_c0_rot[:, :1].transpose(-1, -2) @ gt_c0_rot
    cosine = _rotation_cosine_from_matrices(pred_delta_rot, gt_delta_rot)
    chordal = (1.0 - cosine).clamp_min(0.0)
    geodesic_deg = torch.rad2deg(torch.acos(cosine.detach()))
    return chordal, geodesic_deg


def _delta_global_orient_prev_chordal_terms(pred_delta_aa, gt_global_orient_c0):
    """Return SO(3) loss terms for adjacent previous-root rotations."""
    pred_delta_rot = axis_angle_to_matrix(pred_delta_aa.float())
    gt_c0_rot = axis_angle_to_matrix(gt_global_orient_c0.float())
    identity = torch.eye(3, device=gt_c0_rot.device, dtype=gt_c0_rot.dtype)
    identity = identity.reshape(1, 1, 1, 3, 3).expand(
        gt_c0_rot.shape[0], 1, gt_c0_rot.shape[2], -1, -1
    )
    gt_adjacent_rot = gt_c0_rot[:, :-1].transpose(-1, -2) @ gt_c0_rot[:, 1:]
    gt_delta_rot = torch.cat([identity, gt_adjacent_rot], dim=1)
    cosine = _rotation_cosine_from_matrices(pred_delta_rot, gt_delta_rot)
    chordal = (1.0 - cosine).clamp_min(0.0)
    geodesic_deg = torch.rad2deg(torch.acos(cosine.detach()))
    return chordal, geodesic_deg


def _global_orient_c0_chordal_terms(pred_global_orient_c0, gt_global_orient_c0):
    """Return SO(3) loss terms for an absolute camera-0 root orientation."""
    pred_c0_rot = axis_angle_to_matrix(pred_global_orient_c0.float())
    gt_c0_rot = axis_angle_to_matrix(gt_global_orient_c0.float())
    cosine = _rotation_cosine_from_matrices(pred_c0_rot, gt_c0_rot)
    chordal = (1.0 - cosine).clamp_min(0.0)
    geodesic_deg = torch.rad2deg(torch.acos(cosine.detach()))
    return chordal, geodesic_deg


def _global_orient_c0_rollout_chordal_terms(
    pred_delta_prev_aa,
    gt_global_orient_c0,
    anchor_global_orient_c0=None,
):
    """Return SO(3) rollout terms from a GT or explicitly supplied anchor."""
    if anchor_global_orient_c0 is None:
        anchor_global_orient_c0 = gt_global_orient_c0[:, 0]
    pred_c0_rot = rollout_delta_global_orient_prev_rotmat(
        pred_delta_prev_aa,
        anchor_global_orient_c0,
    )
    gt_c0_rot = axis_angle_to_matrix(gt_global_orient_c0.float())
    cosine = _rotation_cosine_from_matrices(pred_c0_rot, gt_c0_rot)
    chordal = (1.0 - cosine).clamp_min(0.0)
    geodesic_deg = torch.rad2deg(torch.acos(cosine.detach()))
    return chordal, geodesic_deg


def _camera_c0_to_ci_transform(T_w2c_raw, ref_tensor, *, extrinsic_frame_valid=None):
    """Return the rigid transform from the first raw camera to each camera."""
    if T_w2c_raw.ndim != 4 or T_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(
            f"Expected T_w2c_raw shape (B,L,4,4), got {tuple(T_w2c_raw.shape)}"
        )

    T = T_w2c_raw.to(device=ref_tensor.device, dtype=torch.float32)
    R_w2ci = T[:, :, :3, :3]
    t_w2ci = T[:, :, :3, 3]
    R_w2c0 = R_w2ci[:, :1]
    t_w2c0 = t_w2ci[:, :1]
    R_ci_from_c0 = R_w2ci @ R_w2c0.transpose(-1, -2)
    t_ci_from_c0 = t_w2ci - torch.einsum(
        "blij,blj->bli",
        R_ci_from_c0,
        t_w2c0.expand(-1, T.shape[1], -1),
    )
    valid = (
        extrinsic_frame_valid
        if extrinsic_frame_valid is not None
        else _raw_extrinsic_frame_valid(T)
    )
    valid = valid & valid[:, :1]
    return R_ci_from_c0, t_ci_from_c0, valid


def _recover_student_go_c0_from_teacher_frame0(
    delta_global_orient_c0,
    teacher_global_orient_ci,
):
    """Anchor predicted c0-relative orientation with detached frame-0 go_ci."""
    if delta_global_orient_c0.shape != teacher_global_orient_ci.shape:
        raise ValueError(
            "Expected matching delta-c0/go-ci shapes, got "
            f"{tuple(delta_global_orient_c0.shape)} and "
            f"{tuple(teacher_global_orient_ci.shape)}"
        )
    if delta_global_orient_c0.ndim != 4 or delta_global_orient_c0.shape[-2:] != (2, 3):
        raise ValueError(
            "Expected orientation tensors with shape (B,L,2,3), got "
            f"{tuple(delta_global_orient_c0.shape)}"
        )

    delta_rot = axis_angle_to_matrix(delta_global_orient_c0.float())
    teacher_rot0 = axis_angle_to_matrix(
        teacher_global_orient_ci[:, :1].detach().float()
    )
    return teacher_rot0 @ delta_rot

# 下面两个函数是给go和transl自监督用的
def _go_c0_to_ci_consistency_terms(
    delta_global_orient_c0,
    teacher_global_orient_ci,
    T_w2c_raw,
):
    """Return one-way go_c0-to-go_ci teacher consistency terms."""
    student_go_c0_rot = _recover_student_go_c0_from_teacher_frame0(
        delta_global_orient_c0,
        teacher_global_orient_ci,
    )
    R_ci_from_c0, _, extrinsic_valid = _camera_c0_to_ci_transform(
        T_w2c_raw,
        delta_global_orient_c0,
    )
    student_go_ci_rot = R_ci_from_c0[:, :, None] @ student_go_c0_rot
    teacher_go_ci_rot = axis_angle_to_matrix(
        teacher_global_orient_ci.detach().float()
    )
    cosine = _rotation_cosine_from_matrices(student_go_ci_rot, teacher_go_ci_rot)
    chordal = (1.0 - cosine).clamp_min(0.0)
    geodesic_deg = torch.rad2deg(torch.acos(cosine.detach()))
    return chordal, geodesic_deg, extrinsic_valid, student_go_c0_rot


def _absolute_go_c0_to_ci_consistency_terms(
    global_orient_c0,
    teacher_global_orient_ci,
    T_w2c_raw,
):
    """Compare absolute camera-0 GO with the detached moving-camera teacher."""
    if global_orient_c0.shape != teacher_global_orient_ci.shape:
        raise ValueError(
            "Expected matching absolute-c0/go-ci shapes, got "
            f"{tuple(global_orient_c0.shape)} and "
            f"{tuple(teacher_global_orient_ci.shape)}"
        )
    if global_orient_c0.ndim != 4 or global_orient_c0.shape[-2:] != (2, 3):
        raise ValueError(
            "Expected orientation tensors with shape (B,L,2,3), got "
            f"{tuple(global_orient_c0.shape)}"
        )

    student_go_c0_rot = axis_angle_to_matrix(global_orient_c0.float())
    R_ci_from_c0, _, extrinsic_valid = _camera_c0_to_ci_transform(
        T_w2c_raw,
        global_orient_c0,
    )
    student_go_ci_rot = R_ci_from_c0[:, :, None] @ student_go_c0_rot
    teacher_go_ci_rot = axis_angle_to_matrix(
        teacher_global_orient_ci.detach().float()
    )
    cosine = _rotation_cosine_from_matrices(student_go_ci_rot, teacher_go_ci_rot)
    chordal = (1.0 - cosine).clamp_min(0.0)
    geodesic_deg = torch.rad2deg(torch.acos(cosine.detach()))
    return chordal, geodesic_deg, extrinsic_valid, student_go_c0_rot


def _rollout_transl_vel_c0_from_teacher_frame0(
    transl_vel_c0,
    teacher_transl_ci,
):
    """Roll out additive MANO translation in c0 from detached pred-cam frame 0."""
    if transl_vel_c0.shape != teacher_transl_ci.shape:
        raise ValueError(
            "Expected matching velocity/teacher translation shapes, got "
            f"{tuple(transl_vel_c0.shape)} and {tuple(teacher_transl_ci.shape)}"
        )
    increments = transl_vel_c0.clone()
    increments[:, 0] = 0
    return teacher_transl_ci[:, :1].detach() + increments.cumsum(dim=1)


def _wrist_c0_to_ci_consistency_terms(
    transl_vel_c0,
    teacher_transl_ci,
    student_wrist_offset_c0,
    teacher_wrist_ci,
    T_w2c_raw,
):
    """Return one-way rollout-to-pred-cam wrist consistency terms."""
    transl_c0 = _rollout_transl_vel_c0_from_teacher_frame0(
        transl_vel_c0,
        teacher_transl_ci,
    )
    wrist_c0 = student_wrist_offset_c0.detach().to(transl_c0) + transl_c0
    R_ci_from_c0, t_ci_from_c0, extrinsic_valid = _camera_c0_to_ci_transform(
        T_w2c_raw,
        transl_vel_c0,
    )
    student_wrist_ci = (
        torch.einsum("blij,blhj->blhi", R_ci_from_c0, wrist_c0.float())
        + t_ci_from_c0[:, :, None]
    )
    teacher_wrist_ci = teacher_wrist_ci.detach().float()
    l1 = (student_wrist_ci - teacher_wrist_ci).abs()
    distance_cm = (student_wrist_ci - teacher_wrist_ci).norm(dim=-1).detach() * 100.0
    return l1, distance_cm, extrinsic_valid, student_wrist_ci


def _absolute_transl_c0_to_ci_wrist_consistency_terms(
    transl_c0,
    teacher_global_orient_ci,
    teacher_wrist_ci,
    teacher_hand_pose,
    teacher_betas,
    T_w2c_raw,
    endecoder,
    *,
    extrinsic_frame_valid=None,
):
    """Compare absolute c0 MANO translations through physical wrist points."""
    expected_shape = teacher_wrist_ci.shape
    for name, value in (
        ("transl_c0", transl_c0),
        ("teacher_global_orient_ci", teacher_global_orient_ci),
    ):
        if value.shape != expected_shape:
            raise ValueError(
                f"Expected {name} shape {tuple(expected_shape)}, got {tuple(value.shape)}"
            )
    if transl_c0.ndim != 4 or transl_c0.shape[-2:] != (2, 3):
        raise ValueError(
            "Expected absolute c0 translation shape (B,L,2,3), got "
            f"{tuple(transl_c0.shape)}"
        )

    R_ci_from_c0, t_ci_from_c0, extrinsic_valid = _camera_c0_to_ci_transform(
        T_w2c_raw,
        transl_c0,
        extrinsic_frame_valid=extrinsic_frame_valid,
    )
    with torch.no_grad():
        safe_teacher_go_ci = torch.nan_to_num(
            teacher_global_orient_ci.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        teacher_go_c0_rot = (
            R_ci_from_c0[:, :, None].transpose(-1, -2)
            @ axis_angle_to_matrix(safe_teacher_go_ci)
        )
        teacher_go_c0 = matrix_to_axis_angle(teacher_go_c0_rot)
        zero_transl = torch.zeros_like(transl_c0)
        teacher_root_offset_c0 = endecoder.mano_forward(
            hand_pose=torch.nan_to_num(teacher_hand_pose.detach().float()),
            betas=torch.nan_to_num(teacher_betas.detach().float()),
            global_orient=teacher_go_c0,
            transl=zero_transl,
        )["joints"][..., 0, :]

    wrist_c0 = transl_c0.float() + teacher_root_offset_c0.to(transl_c0)
    student_wrist_ci = (
        torch.einsum("blij,blhj->blhi", R_ci_from_c0, wrist_c0)
        + t_ci_from_c0[:, :, None]
    )
    teacher_wrist_ci = teacher_wrist_ci.detach().float()
    l1 = (student_wrist_ci - teacher_wrist_ci).abs()
    distance_cm = (
        (student_wrist_ci - teacher_wrist_ci).norm(dim=-1).detach() * 100.0
    )
    return l1, distance_cm, extrinsic_valid, student_wrist_ci


def _adjacent_pair_mask(frame_mask):
    """Require both endpoints of each adjacent pair; frame 0 has no pair."""
    if frame_mask.ndim < 2:
        raise ValueError(
            f"Expected a mask with batch/time dimensions, got {tuple(frame_mask.shape)}"
        )
    frame_mask = frame_mask.to(dtype=torch.bool)
    pair_mask = torch.zeros_like(frame_mask)
    if frame_mask.shape[1] > 1:
        pair_mask[:, 1:] = frame_mask[:, 1:] & frame_mask[:, :-1]
    return pair_mask


def _camera_to_world_transform(T_w2c_raw, ref_tensor, *, extrinsic_frame_valid=None):
    """Return per-frame camera-to-world transforms and extrinsic validity."""
    if T_w2c_raw.ndim != 4 or T_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(
            f"Expected T_w2c_raw shape (B,L,4,4), got {tuple(T_w2c_raw.shape)}"
        )
    T = T_w2c_raw.to(device=ref_tensor.device, dtype=torch.float32)
    if extrinsic_frame_valid is None:
        extrinsic_frame_valid = _raw_extrinsic_frame_valid(T)
    T = torch.nan_to_num(T, nan=0.0, posinf=0.0, neginf=0.0)
    R_w2ci = T[:, :, :3, :3]
    t_w2ci = T[:, :, :3, 3]
    R_world_from_ci = R_w2ci.transpose(-1, -2)
    t_world_from_ci = -torch.einsum(
        "blij,blj->bli",
        R_world_from_ci,
        t_w2ci,
    )
    return R_world_from_ci, t_world_from_ci, extrinsic_frame_valid


def _go_prev_pair_consistency_terms(
    delta_global_orient_prev,
    teacher_global_orient_ci,
    T_w2c_raw,
    *,
    extrinsic_frame_valid=None,
):
    """Compare each predicted adjacent rotation with a detached direct teacher."""
    if delta_global_orient_prev.shape != teacher_global_orient_ci.shape:
        raise ValueError(
            "Expected matching previous-delta/go-ci shapes, got "
            f"{tuple(delta_global_orient_prev.shape)} and "
            f"{tuple(teacher_global_orient_ci.shape)}"
        )
    if delta_global_orient_prev.ndim != 4 or delta_global_orient_prev.shape[-2:] != (2, 3):
        raise ValueError(
            "Expected orientation tensors with shape (B,L,2,3), got "
            f"{tuple(delta_global_orient_prev.shape)}"
        )

    R_world_from_ci, _, extrinsic_frame_valid = _camera_to_world_transform(
        T_w2c_raw,
        delta_global_orient_prev,
        extrinsic_frame_valid=extrinsic_frame_valid,
    )
    teacher_go_world_rot = R_world_from_ci[:, :, None] @ axis_angle_to_matrix(
        torch.nan_to_num(
            teacher_global_orient_ci.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    )
    identity = torch.eye(
        3,
        device=teacher_go_world_rot.device,
        dtype=teacher_go_world_rot.dtype,
    ).reshape(1, 1, 1, 3, 3).expand(
        teacher_go_world_rot.shape[0], 1, teacher_go_world_rot.shape[2], -1, -1
    )
    teacher_adjacent_rot = (
        teacher_go_world_rot[:, :-1].transpose(-1, -2)
        @ teacher_go_world_rot[:, 1:]
    )
    teacher_delta_rot = torch.cat([identity, teacher_adjacent_rot], dim=1)
    student_delta_rot = axis_angle_to_matrix(delta_global_orient_prev.float())
    cosine = _rotation_cosine_from_matrices(student_delta_rot, teacher_delta_rot)
    chordal = (1.0 - cosine).clamp_min(0.0)
    geodesic_deg = torch.rad2deg(torch.acos(cosine.detach()))
    return (
        chordal,
        geodesic_deg,
        _adjacent_pair_mask(extrinsic_frame_valid),
        teacher_delta_rot,
    )


def _transl_prev_local_pair_consistency_terms(
    transl_delta_prev_local,
    teacher_global_orient_ci,
    teacher_wrist_ci,
    teacher_hand_pose,
    teacher_betas,
    T_w2c_raw,
    endecoder,
):
    """Compare each local step with an offset-aware detached direct teacher."""
    if transl_delta_prev_local.shape != teacher_wrist_ci.shape:
        raise ValueError(
            "Expected matching previous-delta/teacher wrist shapes, got "
            f"{tuple(transl_delta_prev_local.shape)} and "
            f"{tuple(teacher_wrist_ci.shape)}"
        )
    if teacher_global_orient_ci.shape != teacher_wrist_ci.shape:
        raise ValueError(
            "Expected matching go-ci/wrist shapes, got "
            f"{tuple(teacher_global_orient_ci.shape)} and "
            f"{tuple(teacher_wrist_ci.shape)}"
        )
    if teacher_hand_pose.shape[:3] != teacher_wrist_ci.shape[:3]:
        raise ValueError(
            "Expected teacher hand pose to share (B,L,H) with the wrist, got "
            f"{tuple(teacher_hand_pose.shape)} and {tuple(teacher_wrist_ci.shape)}"
        )
    if teacher_betas.shape[:3] != teacher_wrist_ci.shape[:3]:
        raise ValueError(
            "Expected teacher betas to share (B,L,H) with the wrist, got "
            f"{tuple(teacher_betas.shape)} and {tuple(teacher_wrist_ci.shape)}"
        )
    if transl_delta_prev_local.ndim != 4 or transl_delta_prev_local.shape[-2:] != (2, 3):
        raise ValueError(
            "Expected translation tensors with shape (B,L,2,3), got "
            f"{tuple(transl_delta_prev_local.shape)}"
        )

    (
        R_world_from_ci,
        t_world_from_ci,
        extrinsic_frame_valid,
    ) = _camera_to_world_transform(
        T_w2c_raw,
        transl_delta_prev_local,
    )
    with torch.no_grad():
        safe_teacher_go_ci = torch.nan_to_num(
            teacher_global_orient_ci.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        teacher_go_world_rot = (
            R_world_from_ci[:, :, None]
            @ axis_angle_to_matrix(safe_teacher_go_ci)
        )
        teacher_go_world = matrix_to_axis_angle(teacher_go_world_rot)
        safe_teacher_hand_pose = torch.nan_to_num(
            teacher_hand_pose.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        safe_teacher_betas = torch.nan_to_num(
            teacher_betas.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        safe_teacher_wrist_ci = torch.nan_to_num(
            teacher_wrist_ci.detach().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        zero_transl = torch.zeros_like(safe_teacher_wrist_ci)
        teacher_root_offset_world = endecoder.mano_forward(
            hand_pose=safe_teacher_hand_pose,
            betas=safe_teacher_betas,
            global_orient=teacher_go_world,
            transl=zero_transl,
        )["joints"][..., 0, :]
        teacher_wrist_world = (
            torch.einsum(
                "blij,blhj->blhi",
                R_world_from_ci,
                safe_teacher_wrist_ci,
            )
            + t_world_from_ci[:, :, None]
        )
        # MANO transl is a root parameter, not a point. Recover it from the
        # physical wrist before constructing the teacher representation target.
        teacher_transl_world = teacher_wrist_world - teacher_root_offset_world
        teacher_world_steps = (
            teacher_transl_world[:, 1:] - teacher_transl_world[:, :-1]
        )
        teacher_local_steps = torch.einsum(
            "blhij,blhj->blhi",
            teacher_go_world_rot[:, :-1].transpose(-1, -2),
            teacher_world_steps,
        )
        zero_step = torch.zeros_like(
            transl_delta_prev_local[:, :1],
            dtype=torch.float32,
        )
        teacher_delta_prev_local = torch.cat(
            [zero_step, teacher_local_steps],
            dim=1,
        )
    student_delta_prev_local = transl_delta_prev_local.float()
    l1 = (student_delta_prev_local - teacher_delta_prev_local).abs()
    distance_cm = (
        (student_delta_prev_local - teacher_delta_prev_local).norm(dim=-1).detach()
        * 100.0
    )
    return (
        l1,
        distance_cm,
        _adjacent_pair_mask(extrinsic_frame_valid),
        teacher_delta_prev_local,
    )

def _compute_gv0_root_params_from_pred(
    global_orient_gv,
    local_vel,
    global_orient_c,
    cam_angvel,
    detach_orientation=False,
):
    if detach_orientation:
        global_orient_gv = global_orient_gv.detach()
        global_orient_c = global_orient_c.detach()
        cam_angvel = cam_angvel.detach()

    B, frames, hands, _ = global_orient_gv.shape
    flat = B * hands
    global_orient_gv_flat = global_orient_gv.permute(0, 2, 1, 3).reshape(flat, frames, 3)
    global_orient_c_flat = global_orient_c.permute(0, 2, 1, 3).reshape(flat, frames, 3)
    local_vel_flat = local_vel.permute(0, 2, 1, 3).reshape(flat, frames, 3)

    cam_R_t_to_tp1 = rotation_6d_to_matrix(cam_angvel.to(global_orient_gv))
    cam_R_t_to_tp1 = _as_identity_rotation(cam_R_t_to_tp1)
    cam_R_t_to_tp1 = (
        cam_R_t_to_tp1[:, None]
        .expand(B, hands, frames, 3, 3)
        .reshape(flat, frames, 3, 3)
    )

    R_gv = axis_angle_to_matrix(global_orient_gv_flat)
    R_c = axis_angle_to_matrix(global_orient_c_flat)
    R_c2gv = R_gv @ R_c.mT

    view_axis_gv = R_c2gv[..., 2]
    R_cnext2gv = R_c2gv @ cam_R_t_to_tp1.mT
    view_axis_gv_next = R_cnext2gv[..., 2]

    vec1 = view_axis_gv.clone()
    vec1[..., 1] = 0
    vec1 = F.normalize(vec1, dim=-1)
    vec2 = view_axis_gv_next.clone()
    vec2[..., 1] = 0
    vec2 = F.normalize(vec2, dim=-1)

    aa_tp1_to_t = vec2.cross(vec1, dim=-1)
    aa_angle = torch.acos(torch.clamp((vec1 * vec2).sum(dim=-1, keepdim=True), -1.0, 1.0))
    aa_tp1_to_t = F.normalize(aa_tp1_to_t, dim=-1) * aa_angle
    aa_tp1_to_t = gaussian_smooth(aa_tp1_to_t, dim=-2)
    R_tp1_to_t = axis_angle_to_matrix(aa_tp1_to_t).mT

    R_t_to_0 = [torch.eye(3, dtype=R_gv.dtype, device=R_gv.device)[None].expand(flat, -1, -1)]
    for frame_idx in range(1, frames):
        R_t_to_0.append(R_t_to_0[-1] @ R_tp1_to_t[:, frame_idx])
    R_t_to_0 = _as_identity_rotation(torch.stack(R_t_to_0, dim=1))

    global_orient_gv0_flat = matrix_to_axis_angle(R_t_to_0 @ R_gv)
    transl_gv0_flat = _rollout_local_transl_vel_zero(local_vel_flat, global_orient_gv0_flat)

    global_orient_gv0 = global_orient_gv0_flat.reshape(B, hands, frames, 3).permute(0, 2, 1, 3)
    transl_gv0 = transl_gv0_flat.reshape(B, hands, frames, 3).permute(0, 2, 1, 3)
    return global_orient_gv0, transl_gv0


def _get_first_camera_global_orient_anchor(inputs, ref_tensor, strict):
    mano_params_c = inputs.get("mano_params_c")
    if not isinstance(mano_params_c, dict) or "global_orient" not in mano_params_c:
        if strict:
            raise KeyError(
                "Recovering delta_global_orient_c0 requires inputs['mano_params_c']['global_orient']."
            )
        return None

    anchor = mano_params_c["global_orient"].to(ref_tensor)
    if anchor.ndim != 4 or anchor.shape[1] < 1 or anchor.shape[-2:] != (2, 3):
        raise ValueError(
            "Expected inputs['mano_params_c']['global_orient'] shape (B,L,2,3), "
            f"got {tuple(anchor.shape)}"
        )
    return anchor[:, 0]


def _recover_global_orient_c0_from_delta(inputs, delta_global_orient_c0, strict=True):
    anchor = _get_first_camera_global_orient_anchor(
        inputs,
        delta_global_orient_c0,
        strict=strict,
    )
    if anchor is None:
        return None
    if delta_global_orient_c0.ndim != 4 or delta_global_orient_c0.shape[-2:] != (2, 3):
        raise ValueError(
            "Expected delta_global_orient_c0 shape (B,L,2,3), "
            f"got {tuple(delta_global_orient_c0.shape)}"
        )

    R_anchor = axis_angle_to_matrix(anchor)
    R_delta = axis_angle_to_matrix(delta_global_orient_c0)
    R_c0 = torch.einsum("bhij,blhjk->blhik", R_anchor, R_delta)
    return matrix_to_axis_angle(R_c0)


def _recover_global_orient_c0_from_prev(inputs, delta_global_orient_prev, strict=True):
    anchor = _get_first_camera_global_orient_anchor(
        inputs,
        delta_global_orient_prev,
        strict=strict,
    )
    if anchor is None:
        return None
    R_c0 = rollout_delta_global_orient_prev_rotmat(
        delta_global_orient_prev,
        anchor,
    )
    return matrix_to_axis_angle(R_c0).to(delta_global_orient_prev)


def _resolve_global_orient_c0(inputs, decode_dict, strict=True):
    if "global_orient_c0" in decode_dict:
        return decode_dict["global_orient_c0"]
    if "delta_global_orient_c0" in decode_dict:
        return _recover_global_orient_c0_from_delta(
            inputs,
            decode_dict["delta_global_orient_c0"],
            strict=strict,
        )
    if "delta_global_orient_prev" in decode_dict:
        return _recover_global_orient_c0_from_prev(
            inputs,
            decode_dict["delta_global_orient_prev"],
            strict=strict,
        )
    return None


def _maybe_attach_global_orient_c0(inputs, decode_dict):
    has_relative_orientation = (
        "delta_global_orient_c0" in decode_dict
        or "delta_global_orient_prev" in decode_dict
    )
    if "global_orient_c0" in decode_dict or not has_relative_orientation:
        return decode_dict
    global_orient_c0 = _resolve_global_orient_c0(inputs, decode_dict, strict=False)
    if global_orient_c0 is not None:
        decode_dict["global_orient_c0"] = global_orient_c0
    return decode_dict


def _get_pred_mano_params_in_first_raw_camera(
    inputs,
    decode_dict,
    detach_orientation=False,
):
    required = ("T_w2c_raw", "mano_params_w")
    if any(key not in inputs for key in required):
        return None

    T_w2c_raw = inputs["T_w2c_raw"]
    if T_w2c_raw.ndim != 4 or T_w2c_raw.shape[-2:] != (4, 4):
        return None

    global_orient_c0 = _resolve_global_orient_c0(inputs, decode_dict, strict=True)
    if global_orient_c0 is not None and "transl_c0" in decode_dict:
        transl_c0 = decode_dict["transl_c0"]
        if transl_c0.shape != global_orient_c0.shape:
            raise ValueError(
                "Expected matching absolute c0 root fields, got "
                f"{tuple(global_orient_c0.shape)} and {tuple(transl_c0.shape)}"
            )
        return {
            "hand_pose": decode_dict["hand_pose"].detach() if detach_orientation else decode_dict["hand_pose"],
            "betas": decode_dict["betas"].detach() if detach_orientation else decode_dict["betas"],
            "global_orient": global_orient_c0.detach() if detach_orientation else global_orient_c0,
            "transl": transl_c0,
        }

    if global_orient_c0 is not None and "transl_delta_prev_local" in decode_dict:
        transl_delta_prev_local = decode_dict["transl_delta_prev_local"]
        R_w2c0 = T_w2c_raw[:, 0, :3, :3].to(transl_delta_prev_local)
        t_w2c0 = T_w2c_raw[:, 0, :3, 3].to(transl_delta_prev_local)
        init_transl_w0 = inputs["mano_params_w"]["transl"][:, 0].to(transl_delta_prev_local)
        init_transl_c0 = (
            torch.einsum("bij,bhj->bhi", R_w2c0, init_transl_w0)
            + t_w2c0[:, None]
        )
        rollout_orient_c0 = (
            global_orient_c0.detach() if detach_orientation else global_orient_c0
        )
        transl_c0 = rollout_transl_delta_prev_local(
            transl_delta_prev_local,
            axis_angle_to_matrix(rollout_orient_c0.float()),
            init_transl_c0,
        ).to(transl_delta_prev_local)

        return {
            "hand_pose": decode_dict["hand_pose"].detach() if detach_orientation else decode_dict["hand_pose"],
            "betas": decode_dict["betas"].detach() if detach_orientation else decode_dict["betas"],
            "global_orient": global_orient_c0.detach() if detach_orientation else global_orient_c0,
            "transl": transl_c0,
        }

    if global_orient_c0 is not None and "transl_vel_c0" in decode_dict:
        transl_vel_c0 = decode_dict["transl_vel_c0"]
        R_w2c0 = T_w2c_raw[:, 0, :3, :3].to(transl_vel_c0)
        t_w2c0 = T_w2c_raw[:, 0, :3, 3].to(transl_vel_c0)
        init_transl_w0 = inputs["mano_params_w"]["transl"][:, 0].to(transl_vel_c0)
        init_transl_c0 = torch.einsum("bij,bhj->bhi", R_w2c0, init_transl_w0) + t_w2c0[:, None]
        increments = transl_vel_c0.clone()
        increments[:, 0] = 0
        transl_c0 = init_transl_c0[:, None] + increments.cumsum(dim=1)

        return {
            "hand_pose": decode_dict["hand_pose"].detach() if detach_orientation else decode_dict["hand_pose"],
            "betas": decode_dict["betas"].detach() if detach_orientation else decode_dict["betas"],
            "global_orient": global_orient_c0.detach() if detach_orientation else global_orient_c0,
            "transl": transl_c0,
        }

    legacy_required = ("cam_angvel", "R_c2gv")
    if any(key not in inputs for key in legacy_required):
        return None

    global_orient_gv0, transl_gv0 = _compute_gv0_root_params_from_pred(
        decode_dict["global_orient_gv"],
        decode_dict["local_transl_vel"],
        decode_dict["global_orient"],
        inputs["cam_angvel"],
        detach_orientation=detach_orientation,
    )

    R_gv2c0 = inputs["R_c2gv"][:, 0].transpose(-1, -2).to(global_orient_gv0)
    R_w2c0 = T_w2c_raw[:, 0, :3, :3].to(global_orient_gv0)
    t_w2c0 = T_w2c_raw[:, 0, :3, 3].to(global_orient_gv0)
    init_transl_w0 = inputs["mano_params_w"]["transl"][:, 0].to(global_orient_gv0)
    init_transl_c0 = torch.einsum("bij,bhj->bhi", R_w2c0, init_transl_w0) + t_w2c0[:, None]

    R_gv0 = axis_angle_to_matrix(global_orient_gv0)
    R_c0 = torch.einsum("bij,blhjk->blhik", R_gv2c0, R_gv0)
    global_orient_c0 = matrix_to_axis_angle(R_c0)
    transl_c0 = init_transl_c0[:, None] + torch.einsum("bij,blhj->blhi", R_gv2c0, transl_gv0)

    return { # detach一手
        "hand_pose": decode_dict["hand_pose"].detach() if detach_orientation else decode_dict["hand_pose"],
        "betas": decode_dict["betas"].detach() if detach_orientation else decode_dict["betas"],
        "global_orient": global_orient_c0.detach() if detach_orientation else global_orient_c0,
        "transl": transl_c0,
    }


def _get_gt_mano_params_in_first_raw_camera(inputs, ref_tensor):
    if "T_w2c_raw" not in inputs or "mano_params_w" not in inputs:
        return None

    T_w2c_raw = inputs["T_w2c_raw"]
    if T_w2c_raw.ndim != 4 or T_w2c_raw.shape[-2:] != (4, 4):
        return None

    mano_params_w = inputs["mano_params_w"]
    cache_sig = (
        mano_params_w["transl"].data_ptr(),
        T_w2c_raw.data_ptr(),
        tuple(mano_params_w["transl"].shape),
        ref_tensor.device,
        ref_tensor.dtype,
    )
    cached = inputs.get("_cached_gt_c0_affine")
    if cached is not None and cached[0] == cache_sig:
        global_orient_c0, transl_c0 = cached[1], cached[2]
    else:
        global_orient_w = mano_params_w["global_orient"].to(ref_tensor)
        transl_w = mano_params_w["transl"].to(ref_tensor)
        R_w2c0 = T_w2c_raw[:, 0, :3, :3].to(ref_tensor)
        t_w2c0 = T_w2c_raw[:, 0, :3, 3].to(ref_tensor)

        R_w = axis_angle_to_matrix(global_orient_w)
        R_c0 = torch.einsum("bij,blhjk->blhik", R_w2c0, R_w)
        global_orient_c0 = matrix_to_axis_angle(R_c0)
        transl_c0 = torch.einsum("bij,blhj->blhi", R_w2c0, transl_w) + t_w2c0[:, None, None]
        inputs["_cached_gt_c0_affine"] = (
            cache_sig,
            global_orient_c0.detach(),
            transl_c0.detach(),
        )

    return {
        "hand_pose": mano_params_w["pose"].to(ref_tensor),
        "betas": mano_params_w["shape"].to(ref_tensor),
        "global_orient": global_orient_c0,
        "transl": transl_c0,
    }


def _get_offset_aware_gt_mano_params_in_first_raw_camera(
    inputs,
    ref_tensor,
    endecoder,
):
    if "T_w2c_raw" not in inputs or "mano_params_w" not in inputs:
        return None
    T_w2c_raw = inputs["T_w2c_raw"]
    if T_w2c_raw.ndim != 4 or T_w2c_raw.shape[-2:] != (4, 4):
        return None
    mano_params_w = inputs["mano_params_w"]
    cache_sig = (
        mano_params_w["transl"].data_ptr(),
        T_w2c_raw.data_ptr(),
        tuple(mano_params_w["transl"].shape),
        ref_tensor.device,
        ref_tensor.dtype,
    )
    cached = inputs.get("_cached_gt_c0_offset_aware")
    if cached is not None and cached[0] == cache_sig:
        global_orient_c0, transl_c0 = cached[1], cached[2]
    else:
        global_orient_c0, transl_c0 = endecoder.get_offset_aware_mano_params_c0(
            mano_params_w,
            T_w2c_raw,
            ref_tensor=ref_tensor,
        )
        inputs["_cached_gt_c0_offset_aware"] = (
            cache_sig,
            global_orient_c0.detach(),
            transl_c0.detach(),
        )
    return {
        "hand_pose": mano_params_w["pose"].to(ref_tensor),
        "betas": mano_params_w["shape"].to(ref_tensor),
        "global_orient": global_orient_c0,
        "transl": transl_c0,
    }


def _raw_extrinsic_frame_valid(T_w2c_raw, *, det=None):
    """Return per-frame validity for raw world-to-camera extrinsics."""
    R = T_w2c_raw[..., :3, :3]
    t = T_w2c_raw[..., :3, 3]
    finite = torch.isfinite(R).all(dim=(-1, -2)) & torch.isfinite(t).all(dim=-1)
    nonzero = R.abs().sum(dim=(-1, -2)) > 1e-4
    if det is None:
        det = torch.linalg.det(R.float())
    det_abs = det.abs().to(R)
    return finite & nonzero & (det_abs > 0.1)


def _cached_raw_extrinsic_frame_valid(inputs, T_w2c_raw, device):
    """Cache per-frame raw extrinsic validity on inputs to avoid repeated linalg.det."""
    sig = (T_w2c_raw.data_ptr(), tuple(T_w2c_raw.shape), device)
    cached = inputs.get("_cached_raw_extrinsic_frame_valid")
    if cached is not None and cached[0] == sig:
        return cached[1]
    T_dev = T_w2c_raw.to(device=device, dtype=torch.float32)
    det_cached = inputs.get("_cached_T_w2c_raw_det")
    det = det_cached[1] if (det_cached is not None and det_cached[0] == sig) else None
    valid = _raw_extrinsic_frame_valid(T_dev, det=det)
    inputs["_cached_raw_extrinsic_frame_valid"] = (sig, valid)
    return valid


def _raw_extrinsic_valid(T_w2c_raw):
    return _raw_extrinsic_frame_valid(T_w2c_raw)[:, 0]


def _anchor_count_stats(anchor_valid_counts, ref_tensor):
    if not anchor_valid_counts:
        zero = ref_tensor.new_zeros(())
        return zero, zero, zero
    count_tensor = torch.as_tensor(
        anchor_valid_counts,
        dtype=ref_tensor.dtype,
        device=ref_tensor.device,
    )
    return count_tensor.mean(), count_tensor.min(), count_tensor.max()
