from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch


# Keep dataset timing in one deliberately small table.  Packaged neighbouring
# evaluation steps are treated as consecutive frames until dataset-specific
# values are confirmed.
DEFAULT_EVAL_FPS = 30.0
DEFAULT_DATASET_FPS: dict[str, float] = {
    "hot3d": 30.0,
    "h2o": 30.0,
    "oakink2clip": 30.0,
    "taco": 30.0,
    "arctic": 30.0,
    "egodex": 30.0,
}

CAM_METRIC_SCHEMA_VERSION = 3
CAM_METRIC_KEYS = (
    "cam_rte_percent",
    "cam_accel_error_mps2",
    "pa_joint_auc_0_50",
)
CAM_HIGHER_IS_BETTER = frozenset({"pa_joint_auc_0_50"})

# MANO21 order is wrist followed by thumb/index/middle/ring/little chains.  The
# five tips are reconstructed from the common SMPL-X/MANO topology so metrics do
# not depend on manotorch/HaMeR/WiLoR's slightly different tip regressors.
MANO21_TIP_JOINT_IDS = (4, 8, 12, 16, 20)
MANO21_TIP_VERTEX_IDS = (744, 320, 443, 554, 671)
MANO_NUM_JOINTS = 21
MANO_NUM_VERTS = 778
MANO21_JOINT_DEFINITION = "mano21_smplx_tip_vertices_v1"


def normalize_dataset_name(dataset: str | None) -> str | None:
    if dataset is None:
        return None
    value = str(dataset).strip().lower()
    if not value or value == "auto":
        return None
    value = value.replace("\\", "/").split("/")[0]
    aliases = {
        "oakink2": "oakink2clip",
        "oakink2_clip": "oakink2clip",
        "hot3dclip": "hot3d",
    }
    return aliases.get(value, value)


def infer_dataset_name(context: str | Path | None) -> str | None:
    if context is None:
        return None
    value = str(context).lower().replace("\\", "/")
    aliases = (
        ("oakink2clip", "oakink2clip"),
        ("oakink2", "oakink2clip"),
        ("hot3d", "hot3d"),
        ("egodex", "egodex"),
        ("arctic", "arctic"),
        ("taco", "taco"),
        ("h2o", "h2o"),
    )
    for token, dataset in aliases:
        if token in value:
            return dataset
    return None


def resolve_eval_fps(
    dataset: str | None = None,
    fps: float | None = None,
    context: str | Path | None = None,
) -> tuple[str | None, float, str]:
    """Resolve editable evaluation FPS and record where it came from."""
    resolved_dataset = normalize_dataset_name(dataset) or infer_dataset_name(context)
    if fps is not None:
        resolved_fps = float(fps)
        source = "cli_override"
    elif resolved_dataset in DEFAULT_DATASET_FPS:
        resolved_fps = float(DEFAULT_DATASET_FPS[resolved_dataset])
        source = "dataset_default"
    else:
        resolved_fps = DEFAULT_EVAL_FPS
        source = "global_default"
    if not math.isfinite(resolved_fps) or resolved_fps <= 0:
        raise ValueError(f"FPS must be finite and positive, got {resolved_fps}")
    return resolved_dataset, resolved_fps, source


def cam_metric_metadata(dataset: str | None, fps: float, fps_source: str) -> dict[str, Any]:
    return {
        "cam_metric_schema_version": CAM_METRIC_SCHEMA_VERSION,
        "eval_dataset": dataset,
        "eval_fps": float(fps),
        "eval_fps_source": fps_source,
        "joint_definition": MANO21_JOINT_DEFINITION,
        "mano21_tip_joint_ids": list(MANO21_TIP_JOINT_IDS),
        "mano21_tip_vertex_ids": list(MANO21_TIP_VERTEX_IDS),
    }


def has_current_cam_metric_schema(
    metrics: dict[str, Any],
    expected_fps: float | None = None,
) -> bool:
    if metrics.get("cam_metric_schema_version") != CAM_METRIC_SCHEMA_VERSION:
        return False
    if metrics.get("joint_definition") != MANO21_JOINT_DEFINITION:
        return False
    if any(key not in metrics for key in CAM_METRIC_KEYS):
        return False
    if "valid_accel_triplets" not in metrics or "valid_rte_frames" not in metrics:
        return False
    if expected_fps is not None:
        cached_fps = metrics.get("eval_fps")
        try:
            if not math.isclose(float(cached_fps), float(expected_fps), rel_tol=0.0, abs_tol=1e-9):
                return False
        except (TypeError, ValueError):
            return False
    return True


def canonicalize_mano21_joints(joints: torch.Tensor, verts: torch.Tensor) -> torch.Tensor:
    """Return MANO21 joints with tips taken from shared topology vertices."""
    joints = joints.detach().float()
    verts = verts.detach().float()
    if joints.shape[-2:] != (MANO_NUM_JOINTS, 3):
        raise ValueError(f"Expected MANO21 joints (...,21,3), got {tuple(joints.shape)}")
    if verts.shape[-2:] != (MANO_NUM_VERTS, 3):
        raise ValueError(f"Expected MANO vertices (...,778,3), got {tuple(verts.shape)}")
    if joints.shape[:-2] != verts.shape[:-2]:
        raise ValueError(
            f"Joint/vertex leading dimensions differ: {tuple(joints.shape)} vs {tuple(verts.shape)}"
        )
    canonical = joints.clone()
    canonical[..., list(MANO21_TIP_JOINT_IDS), :] = verts[..., list(MANO21_TIP_VERTEX_IDS), :]
    return canonical


def _validate_mask(hand_mask: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    mask = hand_mask.detach().cpu().bool()
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError(f"Expected points shape (F,H,N,3), got {tuple(points.shape)}")
    if mask.ndim != 2 or tuple(mask.shape) != tuple(points.shape[:2]):
        raise ValueError(f"Expected hand mask {tuple(points.shape[:2])}, got {tuple(mask.shape)}")
    return mask


def _finite_frame_hand(points: torch.Tensor) -> torch.Tensor:
    """PyTorch 1.13-compatible finite reduction over point and xyz axes."""
    return torch.isfinite(points).reshape(*points.shape[:2], -1).all(dim=-1)


def _batch_similarity_transform(pred: torch.Tensor, gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Align (B,N,3) pred to gt and return aligned rows plus valid fits."""
    pred_rows = pred.double()
    gt_rows = gt.double()
    pred_cols = pred_rows.transpose(1, 2)
    gt_cols = gt_rows.transpose(1, 2)
    mu_pred = pred_cols.mean(dim=2, keepdim=True)
    mu_gt = gt_cols.mean(dim=2, keepdim=True)
    pred_centered = pred_cols - mu_pred
    gt_centered = gt_cols - mu_gt
    pred_var = (pred_centered**2).sum(dim=(1, 2))
    valid = torch.isfinite(pred_var) & (pred_var > 1e-12)
    aligned = torch.full_like(pred_rows, float("nan"))
    if not valid.any():
        return aligned.float(), valid

    covariance = pred_centered[valid] @ gt_centered[valid].transpose(1, 2)
    u, singular_values, vh = torch.linalg.svd(covariance)
    v = vh.transpose(1, 2)
    z = torch.eye(3, dtype=pred_rows.dtype, device=pred_rows.device)[None].repeat(
        covariance.shape[0], 1, 1
    )
    reflected = torch.linalg.det(v @ u.transpose(1, 2)) < 0
    z[reflected, -1, -1] = -1.0
    rotation = v @ z @ u.transpose(1, 2)
    scale = (
        (singular_values * torch.diagonal(z, dim1=1, dim2=2)).sum(dim=1) / pred_var[valid]
    )[:, None, None]
    translation = mu_gt[valid] - scale * (rotation @ mu_pred[valid])
    aligned_cols = scale * (rotation @ pred_cols[valid]) + translation
    aligned[valid] = aligned_cols.transpose(1, 2)
    return aligned.float(), valid


def masked_pa_joint_auc(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    hand_mask: torch.Tensor,
    max_threshold_mm: float = 50.0,
) -> float | None:
    """Normalized continuous AUC of the PA-joint PCK curve over [0, threshold]."""
    pred = pred_joints.detach().cpu().float()
    gt = gt_joints.detach().cpu().float()
    length = min(pred.shape[0], gt.shape[0], hand_mask.shape[0])
    pred = pred[:length]
    gt = gt[:length]
    mask = _validate_mask(hand_mask[:length], pred)
    finite = _finite_frame_hand(pred) & _finite_frame_hand(gt)
    selected = mask & finite
    if not selected.any():
        return None
    aligned, transform_valid = _batch_similarity_transform(pred[selected], gt[selected])
    if not transform_valid.any():
        return None
    errors_mm = torch.linalg.norm(aligned[transform_valid] - gt[selected][transform_valid], dim=-1) * 1000.0
    finite_errors = errors_mm[torch.isfinite(errors_mm)]
    if finite_errors.numel() == 0:
        return None
    # Integral_0^T 1[e <= t] dt / T = clamp(1 - e/T, 0, 1).
    auc = torch.clamp(1.0 - finite_errors / float(max_threshold_mm), min=0.0, max=1.0).mean()
    return float(auc.item())


def masked_cam_rte_percent(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    hand_mask: torch.Tensor,
) -> tuple[float | None, int]:
    """HandFlow RTE formula on each camera-space wrist trajectory.

    Each hand trajectory is aligned with one fixed-scale rigid transform.  The
    per-frame wrist error is normalized by the full GT wrist-trajectory length.
    """
    pred = pred_joints.detach().cpu().double()
    gt = gt_joints.detach().cpu().double()
    length = min(pred.shape[0], gt.shape[0], hand_mask.shape[0])
    pred = pred[:length]
    gt = gt[:length]
    mask = _validate_mask(hand_mask[:length], pred)
    pred_roots = pred[..., 0, :]
    gt_roots = gt[..., 0, :]
    finite = torch.isfinite(pred_roots).all(dim=-1) & torch.isfinite(gt_roots).all(dim=-1)

    all_errors: list[torch.Tensor] = []
    for hand_idx in range(pred.shape[1]):
        valid = mask[:, hand_idx] & finite[:, hand_idx]
        if int(valid.sum().item()) < 2:
            continue
        pred_traj = pred_roots[valid, hand_idx]
        gt_traj = gt_roots[valid, hand_idx]
        trajectory_length = torch.linalg.norm(gt_traj[1:] - gt_traj[:-1], dim=-1).sum()
        if not torch.isfinite(trajectory_length) or trajectory_length < 1e-8:
            continue

        pred_mean = pred_traj.mean(dim=0)
        gt_mean = gt_traj.mean(dim=0)
        covariance = (pred_traj - pred_mean).transpose(0, 1) @ (gt_traj - gt_mean)
        u, _, vh = torch.linalg.svd(covariance)
        correction = torch.eye(3, dtype=pred.dtype)
        if torch.linalg.det(vh.transpose(0, 1) @ u.transpose(0, 1)) < 0:
            correction[-1, -1] = -1.0
        rotation = vh.transpose(0, 1) @ correction @ u.transpose(0, 1)
        translation = gt_mean - rotation @ pred_mean
        aligned = (rotation @ pred_traj.transpose(0, 1)).transpose(0, 1) + translation
        errors = torch.linalg.norm(gt_traj - aligned, dim=-1) / trajectory_length * 100.0
        all_errors.append(errors[torch.isfinite(errors)])

    if not all_errors:
        return None, 0
    errors = torch.cat(all_errors)
    if errors.numel() == 0:
        return None, 0
    return float(errors.mean().item()), int(errors.numel())


def masked_acceleration_error_mps2(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    hand_mask: torch.Tensor,
    fps: float,
) -> tuple[float | None, int]:
    pred = pred_joints.detach().cpu().float()
    gt = gt_joints.detach().cpu().float()
    length = min(pred.shape[0], gt.shape[0], hand_mask.shape[0])
    pred = pred[:length]
    gt = gt[:length]
    mask = _validate_mask(hand_mask[:length], pred)
    if length < 5:
        return None, 0
    finite = _finite_frame_hand(pred) & _finite_frame_hand(gt)
    valid_triplets = (
        mask[:-2]
        & mask[1:-1]
        & mask[2:]
        & finite[:-2]
        & finite[1:-1]
        & finite[2:]
    )[1:-1]
    count = int(valid_triplets.sum().item())
    if count == 0:
        return None, 0
    scale = float(fps) ** 2
    pred_accel = (pred[:-2] - 2.0 * pred[1:-1] + pred[2:]) * scale
    gt_accel = (gt[:-2] - 2.0 * gt[1:-1] + gt[2:]) * scale
    # Match HaWoR evaluation: discard the first and last second-difference samples.
    error = torch.linalg.norm(pred_accel - gt_accel, dim=-1)[1:-1]
    selected = error[valid_triplets[:, :, None].expand_as(error)]
    selected = selected[torch.isfinite(selected)]
    return (float(selected.mean().item()) if selected.numel() else None), count


def compute_cam_joint_metrics(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    hand_mask: torch.Tensor,
    fps: float,
) -> dict[str, float | int | None]:
    """Compute the shared camera-coordinate metric bundle on canonical MANO21."""
    accel_error, valid_accel_triplets = masked_acceleration_error_mps2(
        pred_joints, gt_joints, hand_mask, fps
    )
    cam_rte, valid_rte_frames = masked_cam_rte_percent(pred_joints, gt_joints, hand_mask)
    return {
        "cam_rte_percent": cam_rte,
        "valid_rte_frames": valid_rte_frames,
        "cam_accel_error_mps2": accel_error,
        "valid_accel_triplets": valid_accel_triplets,
        "pa_joint_auc_0_50": masked_pa_joint_auc(pred_joints, gt_joints, hand_mask, 50.0),
    }


def compute_cam_metrics(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    pred_verts: torch.Tensor,
    gt_verts: torch.Tensor,
    hand_mask: torch.Tensor,
    fps: float,
) -> dict[str, float | int | None]:
    """Compatibility wrapper for evaluators that also carry MANO meshes."""
    del pred_verts, gt_verts
    return compute_cam_joint_metrics(pred_joints, gt_joints, hand_mask, fps)
