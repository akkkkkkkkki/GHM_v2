from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder
from script.eval_metrics.cam_metrics import (
    cam_metric_metadata,
    canonicalize_mano21_joints,
    compute_cam_joint_metrics,
    masked_cam_rte_percent,
    normalize_dataset_name,
    resolve_eval_fps,
)

_MANO_ENDECODER_CACHE: dict[tuple[str, str], MANOEnDecoder] = {}
HOT3D_LEFT_GT_CONVENTION = "original_beta_corrected_left_shapedirs"
HOT3D_LEFT_BETA_REFIT_SCHEMA = "hot3d_left_beta_corrected_to_legacy_v1"
DEFAULT_MANO_GT_GEOMETRY_SCHEMA = "mano_default_shapedirs_v1"
HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA = (
    "hot3d_original_beta_corrected_left_shapedirs_v1"
)
HOT3D_REFIT_LEFT_GT_GEOMETRY_SCHEMA = (
    "hot3d_left_beta_corrected_to_legacy_default_shapedirs_v1"
)
JOINT_GT_GEOMETRY_SCHEMA = "joints_3d_c_v1"
PSEUDO_WORLD_ALIGNMENT_SCHEMA = "per_hand_first_two_valid_w_wa_sim3_c0_v2"
PSEUDO_WORLD_COORDINATE_FRAME = "first_raw_camera_c0_fixed"
PSEUDO_WORLD_METRIC_KEYS = ("w_mpjpe_mm", "wa_mpjpe_mm")


def _get_mano_endecoder(
    mano_assets_root: str | Path,
    device: torch.device,
) -> MANOEnDecoder:
    cache_key = (str(mano_assets_root), str(device))
    endecoder = _MANO_ENDECODER_CACHE.get(cache_key)
    if endecoder is None:
        endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root).to(device)
        endecoder.eval()
        _MANO_ENDECODER_CACHE[cache_key] = endecoder
    return endecoder


def load_pt(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Expected {path} to contain a dict, got {type(payload)!r}")
    return payload


def to_tensor(value: Any, *, dtype=torch.float32) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


def maybe_squeeze_batch(tensor: torch.Tensor, expected_ndim: int) -> torch.Tensor:
    if tensor.ndim == expected_ndim + 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != expected_ndim:
        raise ValueError(f"Expected tensor ndim {expected_ndim}, got shape {tuple(tensor.shape)}")
    return tensor


def batch_sequence_tensor(value: Any, expected_unbatched_ndim: int, device: torch.device) -> torch.Tensor:
    tensor = to_tensor(value).to(device)
    if tensor.ndim == expected_unbatched_ndim:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != expected_unbatched_ndim + 1:
        raise ValueError(
            f"Expected ndim {expected_unbatched_ndim} or {expected_unbatched_ndim + 1}, "
            f"got shape {tuple(tensor.shape)}"
        )
    return tensor


def batch_intrinsics(value: Any, length: int, device: torch.device) -> torch.Tensor:
    tensor = to_tensor(value).to(device)
    if tensor.ndim == 2:
        return tensor.unsqueeze(0)
    if tensor.ndim == 3:
        if tensor.shape[0] == length:
            return tensor.unsqueeze(0)
        return tensor
    if tensor.ndim == 4:
        return tensor
    raise ValueError(f"Unexpected K_fullimg shape {tuple(tensor.shape)}")


def sequence_extrinsics(value: Any, length: int, device: torch.device) -> torch.Tensor:
    tensor = to_tensor(value).to(device)
    if tensor.ndim == 2:
        if tensor.shape != (4, 4):
            raise ValueError(f"Unexpected extrinsics shape {tuple(tensor.shape)}")
        return tensor.unsqueeze(0).expand(length, -1, -1)
    if tensor.ndim == 3:
        if tensor.shape[-2:] != (4, 4):
            raise ValueError(f"Unexpected extrinsics shape {tuple(tensor.shape)}")
        if tensor.shape[0] == 1:
            return tensor.expand(length, -1, -1)
        return tensor[:length]
    if tensor.ndim == 4 and tensor.shape[0] == 1:
        return sequence_extrinsics(tensor[0], length, device)
    raise ValueError(f"Unexpected extrinsics shape {tuple(tensor.shape)}")


def load_mano_params(params: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "hand_pose": batch_sequence_tensor(params.get("hand_pose", params.get("pose")), 3, device),
        "betas": batch_sequence_tensor(params.get("betas", params.get("shape")), 3, device),
        "global_orient": batch_sequence_tensor(params["global_orient"], 3, device),
        "transl": batch_sequence_tensor(params["transl"], 3, device),
    }


def uses_hot3d_corrected_left_gt(
    sample: dict[str, Any],
    dataset: str | None,
) -> bool:
    """Whether this sample declares the v7 HOT3D left-GT convention."""

    dataset_name = normalize_dataset_name(dataset)
    if dataset_name is None:
        meta = sample.get("meta")
        metadata_dataset = meta.get("dataset_id") if isinstance(meta, dict) else None
        dataset_name = normalize_dataset_name(metadata_dataset or sample.get("dataset_id"))
    return (
        dataset_name == "hot3d"
        and str(sample.get("hot3d_left_gt_convention", ""))
        == HOT3D_LEFT_GT_CONVENTION
    )


def uses_hot3d_refit_left_gt(
    sample: dict[str, Any],
    dataset: str | None,
) -> bool:
    """Whether this is a completed HOT3D beta-refit reference package."""

    dataset_name = normalize_dataset_name(dataset)
    if dataset_name is None:
        meta = sample.get("meta")
        metadata_dataset = meta.get("dataset_id") if isinstance(meta, dict) else None
        dataset_name = normalize_dataset_name(metadata_dataset or sample.get("dataset_id"))
    return (
        dataset_name == "hot3d"
        and str(sample.get("hot3d_left_beta_refit_schema", ""))
        == HOT3D_LEFT_BETA_REFIT_SCHEMA
        and bool(sample.get("hot3d_left_beta_refit_complete", False))
    )


def gt_geometry_schema(sample: dict[str, Any], dataset: str | None) -> str:
    if not sample_has_mano_gt(sample):
        return JOINT_GT_GEOMETRY_SCHEMA
    if uses_hot3d_corrected_left_gt(sample, dataset):
        return HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA
    if uses_hot3d_refit_left_gt(sample, dataset):
        # The refit package has already converted the left beta so the normal
        # MANO left shapedirs reconstruct the intended geometry.  Keep this
        # distinct from both an ordinary package and v7's decode-time fix.
        return HOT3D_REFIT_LEFT_GT_GEOMETRY_SCHEMA
    return DEFAULT_MANO_GT_GEOMETRY_SCHEMA


def geom_from_params(
    endecoder: MANOEnDecoder,
    params: dict[str, torch.Tensor],
    *,
    corrected_left: bool = False,
) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        geom = endecoder.mano_forward(**params)
        if corrected_left:
            corrected = endecoder.mano_forward_corrected_left_gt(
                hand_pose=params["hand_pose"][:, :, 0],
                betas=params["betas"][:, :, 0],
                global_orient=params["global_orient"][:, :, 0],
                transl=params["transl"][:, :, 0],
            )
            geom = {key: value.clone() for key, value in geom.items()}
            for key in ("joints", "verts"):
                if key not in geom or key not in corrected:
                    continue
                if geom[key].ndim < 3 or geom[key].shape[2] != 2:
                    raise ValueError(
                        f"Expected dual-hand {key} with hand dimension 2, "
                        f"got {tuple(geom[key].shape)}"
                    )
                geom[key][:, :, 0] = corrected[key]
    return {key: value[0].detach().cpu() for key, value in geom.items()}


def valid_hand_mask(sample: dict[str, Any], bbx_xys: torch.Tensor, length: int) -> torch.Tensor:
    mask_value = None
    joint_mask_value = None
    if isinstance(sample.get("mask"), dict):
        mask_value = sample["mask"].get("hand_valid_mask")
        joint_mask_value = sample["mask"].get("joint_valid_mask")
    if mask_value is None:
        mask = bbx_xys[..., 2] > 0
    else:
        mask = to_tensor(mask_value, dtype=torch.bool)
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]
        if mask.ndim != 2:
            raise ValueError(f"Expected hand_valid_mask shape (L,2), got {tuple(mask.shape)}")
        mask = mask & (bbx_xys[..., 2] > 0)
    if joint_mask_value is not None:
        joint_mask = to_tensor(joint_mask_value, dtype=torch.bool)
        if joint_mask.ndim == 4 and joint_mask.shape[0] == 1:
            joint_mask = joint_mask[0]
        if joint_mask.ndim != 3 or joint_mask.shape[-1] != 21:
            raise ValueError(f"Expected joint_valid_mask shape (L,2,21), got {tuple(joint_mask.shape)}")
        mask = mask & joint_mask.all(dim=-1)
    return mask[:length].cpu()


def sample_has_mano_gt(sample: dict[str, Any]) -> bool:
    mask = sample.get("mask")
    value = mask.get("has_mano") if isinstance(mask, dict) else None
    if value is not None:
        tensor = to_tensor(value, dtype=torch.bool)
        return bool(tensor.all().item())
    return isinstance(sample.get("mano_params_c"), dict) and "joints_3d_c" not in sample


def direct_gt_joints(sample: dict[str, Any]) -> torch.Tensor:
    if "joints_3d_c" not in sample:
        raise KeyError("Joint-only sample is missing joints_3d_c")
    joints = maybe_squeeze_batch(to_tensor(sample["joints_3d_c"]), 4)
    if joints.shape[-2:] != (21, 3):
        raise ValueError(f"Expected joint-only GT shape (F,H,21,3), got {tuple(joints.shape)}")
    return joints


def scalar(value: torch.Tensor | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        value = float(value.detach().cpu().item())
    if not torch.isfinite(torch.tensor(value)):
        return None
    return float(value)


def masked_mean_l2_mm(pred: torch.Tensor, gt: torch.Tensor, hand_mask: torch.Tensor) -> float | None:
    pred = pred.cpu().float()
    gt = gt.cpu().float()
    length = min(pred.shape[0], gt.shape[0], hand_mask.shape[0])
    pred = pred[:length]
    gt = gt[:length]
    hand_mask = hand_mask[:length]
    error = torch.linalg.norm(pred - gt, dim=-1) * 1000.0
    if error.ndim == 3:
        mask = hand_mask[:, :, None]
    elif error.ndim == 2:
        mask = hand_mask
    else:
        raise ValueError(f"Unsupported error shape {tuple(error.shape)}")
    finite = torch.isfinite(error)
    selected = error[mask.expand_as(error) & finite]
    return scalar(selected.mean() if selected.numel() else None)


def root_relative(joints: torch.Tensor) -> torch.Tensor:
    return joints - joints[:, :, :1, :]


def root_relative_points(points: torch.Tensor, roots: torch.Tensor) -> torch.Tensor:
    return points - roots[:, :, None, :]


def joint_metric_bundle(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    hand_mask: torch.Tensor,
    fps: float,
) -> dict[str, float | int | None]:
    return {
        **compute_cam_joint_metrics(pred_joints, gt_joints, hand_mask, fps),
        "mpjpe_abs_mm": masked_mean_l2_mm(pred_joints, gt_joints, hand_mask),
        "mpjpe_root_relative_mm": masked_mean_l2_mm(
            root_relative(pred_joints),
            root_relative(gt_joints),
            hand_mask,
        ),
        "pa_mpjpe_mm": masked_pa_mpjpe_mm(pred_joints, gt_joints, hand_mask),
    }


def camera_points_to_world(points_c: torch.Tensor, t_w2c: torch.Tensor) -> torch.Tensor:
    points_c = points_c.to(t_w2c.device).float()
    t_w2c = t_w2c.float()
    length = min(points_c.shape[0], t_w2c.shape[0])
    points_c = points_c[:length]
    t_w2c = t_w2c[:length]
    rotation = t_w2c[:, :3, :3]
    translation = t_w2c[:, :3, 3]
    centered = points_c - translation[:, None, None, :]
    return torch.einsum("fji,fhkj->fhki", rotation, centered).detach().cpu()


def camera_points_to_first_camera(
    points_c: torch.Tensor,
    t_w2c: torch.Tensor,
) -> torch.Tensor:
    """Transform moving-camera points into the fixed raw frame-0 camera."""
    points_c = points_c.to(t_w2c.device).float()
    t_w2c = t_w2c.float()
    length = min(points_c.shape[0], t_w2c.shape[0])
    points_c = points_c[:length]
    t_w2c = t_w2c[:length]
    if points_c.ndim != 4 or points_c.shape[-1] != 3:
        raise ValueError(f"Expected points shape (F,H,N,3), got {tuple(points_c.shape)}")
    t_c0_from_ct = t_w2c[:1] @ torch.linalg.inv(t_w2c)
    rotation = t_c0_from_ct[:, :3, :3].to(points_c)
    translation = t_c0_from_ct[:, :3, 3].to(points_c)
    return (
        torch.einsum("fij,fhkj->fhki", rotation, points_c)
        + translation[:, None, None, :]
    ).detach().cpu()


def batch_similarity_transform(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Align pred to gt with a per-sample similarity transform."""
    scale, rotation, translation, valid = batch_similarity_transform_parameters(pred, gt)
    aligned = torch.full_like(pred, float("nan"), dtype=torch.float32)
    if valid.any():
        pred_valid = pred[valid].double()
        aligned_valid = (
            scale[valid] * torch.einsum("bij,bnj->bni", rotation[valid], pred_valid)
            + translation[valid][:, None, :]
        )
        aligned[valid] = aligned_valid.float()
    return aligned


def batch_similarity_transform_parameters(
    pred: torch.Tensor,
    gt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit a per-sample Sim(3) that maps pred points to gt points."""
    pred_rows = pred.double()
    gt_rows = gt.double()
    pred = pred_rows.transpose(1, 2)
    gt = gt_rows.transpose(1, 2)

    mu_pred = pred.mean(dim=2, keepdim=True)
    mu_gt = gt.mean(dim=2, keepdim=True)
    pred_centered = pred - mu_pred
    gt_centered = gt - mu_gt
    pred_var = (pred_centered**2).sum(dim=(1, 2))
    valid = pred_var > 1e-12

    batch_size = pred_rows.shape[0]
    scale = torch.full((batch_size, 1, 1), float("nan"), dtype=pred.dtype, device=pred.device)
    rotation = torch.full((batch_size, 3, 3), float("nan"), dtype=pred.dtype, device=pred.device)
    translation = torch.full((batch_size, 3), float("nan"), dtype=pred.dtype, device=pred.device)
    if not valid.any():
        return scale, rotation, translation, valid

    covariance = pred_centered[valid] @ gt_centered[valid].transpose(1, 2)
    u, singular_values, vh = torch.linalg.svd(covariance)
    v = vh.transpose(1, 2)
    z = torch.eye(3, dtype=pred.dtype, device=pred.device).unsqueeze(0).repeat(covariance.shape[0], 1, 1)
    reflected = torch.linalg.det(v @ u.transpose(1, 2)) < 0
    if reflected.any():
        z[reflected, -1, -1] = -1.0

    valid_rotation = v @ z @ u.transpose(1, 2)
    valid_scale = (
        (singular_values * torch.diagonal(z, dim1=1, dim2=2)).sum(dim=1) / pred_var[valid]
    )[:, None, None]
    valid_translation = mu_gt[valid] - valid_scale * (valid_rotation @ mu_pred[valid])
    scale[valid] = valid_scale
    rotation[valid] = valid_rotation
    translation[valid] = valid_translation.squeeze(-1)
    return scale, rotation, translation, valid


def batch_rigid_transform_parameters(
    pred: torch.Tensor,
    gt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit a per-sample scale-fixed SE(3) transform from pred to gt."""
    pred_rows = pred.double()
    gt_rows = gt.double()
    pred_columns = pred_rows.transpose(1, 2)
    gt_columns = gt_rows.transpose(1, 2)

    mu_pred = pred_columns.mean(dim=2, keepdim=True)
    mu_gt = gt_columns.mean(dim=2, keepdim=True)
    pred_centered = pred_columns - mu_pred
    gt_centered = gt_columns - mu_gt
    pred_var = (pred_centered**2).sum(dim=(1, 2))
    valid = pred_var > 1e-12

    batch_size = pred_rows.shape[0]
    rotation = torch.full(
        (batch_size, 3, 3), float("nan"), dtype=pred_rows.dtype, device=pred_rows.device
    )
    translation = torch.full(
        (batch_size, 3), float("nan"), dtype=pred_rows.dtype, device=pred_rows.device
    )
    if not valid.any():
        return rotation, translation, valid

    covariance = pred_centered[valid] @ gt_centered[valid].transpose(1, 2)
    u, _, vh = torch.linalg.svd(covariance)
    v = vh.transpose(1, 2)
    z = torch.eye(3, dtype=pred_rows.dtype, device=pred_rows.device).unsqueeze(0).repeat(
        covariance.shape[0], 1, 1
    )
    reflected = torch.linalg.det(v @ u.transpose(1, 2)) < 0
    if reflected.any():
        z[reflected, -1, -1] = -1.0

    valid_rotation = v @ z @ u.transpose(1, 2)
    valid_translation = mu_gt[valid] - valid_rotation @ mu_pred[valid]
    rotation[valid] = valid_rotation
    translation[valid] = valid_translation.squeeze(-1)
    return rotation, translation, valid


def masked_pa_mpjpe_mm(pred: torch.Tensor, gt: torch.Tensor, hand_mask: torch.Tensor) -> float | None:
    pred = pred.cpu().float()
    gt = gt.cpu().float()
    length = min(pred.shape[0], gt.shape[0], hand_mask.shape[0])
    pred = pred[:length]
    gt = gt[:length]
    hand_mask = hand_mask[:length]

    finite = torch.isfinite(pred).flatten(-2).all(dim=-1) & torch.isfinite(gt).flatten(-2).all(dim=-1)
    selected = hand_mask & finite
    if not selected.any():
        return None

    aligned = batch_similarity_transform(pred[selected], gt[selected])
    error = torch.linalg.norm(aligned - gt[selected], dim=-1) * 1000.0
    error = error[torch.isfinite(error)]
    return scalar(error.mean() if error.numel() else None)


def masked_global_similarity_mpjpe_mm(pred: torch.Tensor, gt: torch.Tensor, hand_mask: torch.Tensor) -> float | None:
    return masked_reference_similarity_mpjpe_mm(pred, gt, hand_mask)


def masked_global_rigid_mpjpe_mm(
    pred: torch.Tensor,
    gt: torch.Tensor,
    hand_mask: torch.Tensor,
) -> float | None:
    """Fit one SE(3), without scale, on all selected joints and score MPJPE."""
    return masked_reference_rigid_mpjpe_mm(pred, gt, hand_mask)


def masked_reference_rigid_mpjpe_mm(
    pred: torch.Tensor,
    gt: torch.Tensor,
    hand_mask: torch.Tensor,
    reference_frames: int | None = None,
) -> float | None:
    """Fit scale-fixed SE(3) on reference frames and score all selected joints."""
    pred = pred.cpu().float()
    gt = gt.cpu().float()
    length = min(pred.shape[0], gt.shape[0], hand_mask.shape[0])
    pred = pred[:length]
    gt = gt[:length]
    hand_mask = hand_mask[:length]

    finite = torch.isfinite(pred).all(dim=-1) & torch.isfinite(gt).all(dim=-1)
    selected = hand_mask[:, :, None].expand_as(finite) & finite
    if not selected.any():
        return None

    reference_selected = selected
    reference_pred = pred
    reference_gt = gt
    if reference_frames is not None:
        if reference_frames <= 0:
            raise ValueError(f"reference_frames must be positive, got {reference_frames}")
        if length < reference_frames:
            return None
        reference_selected = selected[:reference_frames]
        reference_pred = pred[:reference_frames]
        reference_gt = gt[:reference_frames]
        frame_has_reference = reference_selected.flatten(1).any(dim=1)
        if not frame_has_reference.all():
            return None

    pred_reference_flat = reference_pred[reference_selected]
    gt_reference_flat = reference_gt[reference_selected]
    rotation, translation, transform_valid = batch_rigid_transform_parameters(
        pred_reference_flat.unsqueeze(0),
        gt_reference_flat.unsqueeze(0),
    )
    if not transform_valid[0]:
        return None

    pred_flat = pred[selected]
    gt_flat = gt[selected]
    aligned = (
        torch.einsum("ij,nj->ni", rotation[0], pred_flat.double()) + translation[0]
    ).float()
    error = torch.linalg.norm(aligned - gt_flat, dim=-1) * 1000.0
    error = error[torch.isfinite(error)]
    return scalar(error.mean() if error.numel() else None)


def masked_first_two_frames_similarity_mpjpe_mm(
    pred: torch.Tensor,
    gt: torch.Tensor,
    hand_mask: torch.Tensor,
) -> float | None:
    """Fit Sim(3) on temporal frames 0 and 1, then evaluate the full motion."""
    return masked_reference_similarity_mpjpe_mm(
        pred,
        gt,
        hand_mask,
        reference_frames=2,
    )


def masked_reference_similarity_mpjpe_mm(
    pred: torch.Tensor,
    gt: torch.Tensor,
    hand_mask: torch.Tensor,
    reference_frames: int | None = None,
) -> float | None:
    pred = pred.cpu().float()
    gt = gt.cpu().float()
    length = min(pred.shape[0], gt.shape[0], hand_mask.shape[0])
    pred = pred[:length]
    gt = gt[:length]
    hand_mask = hand_mask[:length]

    finite = torch.isfinite(pred).all(dim=-1) & torch.isfinite(gt).all(dim=-1)
    selected = hand_mask[:, :, None].expand_as(finite) & finite
    if not selected.any():
        return None

    reference_selected = selected
    reference_pred = pred
    reference_gt = gt
    if reference_frames is not None:
        if reference_frames <= 0:
            raise ValueError(f"reference_frames must be positive, got {reference_frames}")
        if length < reference_frames:
            return None
        reference_selected = selected[:reference_frames]
        reference_pred = pred[:reference_frames]
        reference_gt = gt[:reference_frames]
        frame_has_reference = reference_selected.flatten(1).any(dim=1)
        if not frame_has_reference.all():
            return None

    pred_reference_flat = reference_pred[reference_selected]
    gt_reference_flat = reference_gt[reference_selected]
    scale, rotation, translation, transform_valid = batch_similarity_transform_parameters(
        pred_reference_flat.unsqueeze(0),
        gt_reference_flat.unsqueeze(0),
    )
    if not transform_valid[0]:
        return None

    pred_flat = pred[selected]
    gt_flat = gt[selected]
    aligned = (
        scale[0] * torch.einsum("ij,nj->ni", rotation[0], pred_flat.double())
        + translation[0]
    ).float()
    error = torch.linalg.norm(aligned - gt_flat, dim=-1) * 1000.0
    error = error[torch.isfinite(error)]
    return scalar(error.mean() if error.numel() else None)


def _contiguous_true_ranges(mask: torch.Tensor) -> list[tuple[int, int]]:
    """Return half-open ranges for a one-dimensional boolean mask."""
    if mask.ndim != 1:
        raise ValueError(f"Expected a 1D mask, got {tuple(mask.shape)}")
    ranges: list[tuple[int, int]] = []
    start: int | None = None
    values = mask.detach().cpu().bool().tolist()
    for index, selected in enumerate(values):
        if selected and start is None:
            start = index
        if start is not None and (not selected or index == len(values) - 1):
            end = index + 1 if selected and index == len(values) - 1 else index
            ranges.append((start, end))
            start = None
    return ranges


def masked_segment_motion_metrics(
    pred: torch.Tensor,
    gt: torch.Tensor,
    hand_mask: torch.Tensor,
) -> dict[str, float | int | None]:
    """Compute HaWoR-style W/WA/RTE independently on each selected segment.

    W/WA-MPJPE use Sim(3): W fits the first two frames (or the only frame for a
    one-frame segment), while WA fits all segment frames. W/WA-SE3-MPJPE use
    the same reference scopes but fix scale to one. RTE fits one fixed-scale
    rigid transform to the wrist trajectory and normalizes errors by GT path length.

    Disjoint mask components and hands never share an alignment transform.
    MPJPE values are hand-frame weighted; RTE is valid-trajectory-frame weighted.
    """
    pred = pred.detach().cpu().float()
    gt = gt.detach().cpu().float()
    length = min(pred.shape[0], gt.shape[0], hand_mask.shape[0])
    pred = pred[:length]
    gt = gt[:length]
    mask = hand_mask[:length].detach().cpu().bool()
    if pred.ndim != 4 or pred.shape[-2:] != (21, 3):
        raise ValueError(f"Expected pred shape (F,H,21,3), got {tuple(pred.shape)}")
    if gt.shape != pred.shape:
        raise ValueError(
            f"Expected matching pred/gt shapes, got {tuple(pred.shape)} and {tuple(gt.shape)}"
        )
    if tuple(mask.shape) != tuple(pred.shape[:2]):
        raise ValueError(
            f"Expected mask shape {tuple(pred.shape[:2])}, got {tuple(mask.shape)}"
        )

    finite = (
        torch.isfinite(pred).reshape(length, pred.shape[1], -1).all(dim=-1)
        & torch.isfinite(gt).reshape(length, gt.shape[1], -1).all(dim=-1)
    )
    selected = mask & finite
    w_pairs: list[tuple[float, int]] = []
    wa_pairs: list[tuple[float, int]] = []
    w_se3_pairs: list[tuple[float, int]] = []
    wa_se3_pairs: list[tuple[float, int]] = []
    rte_pairs: list[tuple[float, int]] = []
    aligned_segments = 0
    rte_segments = 0

    for hand_index in range(pred.shape[1]):
        for start, end in _contiguous_true_ranges(selected[:, hand_index]):
            segment_pred = pred[start:end, hand_index : hand_index + 1]
            segment_gt = gt[start:end, hand_index : hand_index + 1]
            segment_length = end - start
            segment_mask = torch.ones(segment_length, 1, dtype=torch.bool)
            reference_frames = min(2, segment_length)
            w_value = masked_reference_similarity_mpjpe_mm(
                segment_pred,
                segment_gt,
                segment_mask,
                reference_frames=reference_frames,
            )
            wa_value = masked_global_similarity_mpjpe_mm(
                segment_pred,
                segment_gt,
                segment_mask,
            )
            w_se3_value = masked_reference_rigid_mpjpe_mm(
                segment_pred,
                segment_gt,
                segment_mask,
                reference_frames=reference_frames,
            )
            wa_se3_value = masked_global_rigid_mpjpe_mm(
                segment_pred,
                segment_gt,
                segment_mask,
            )
            if (
                w_value is not None
                and wa_value is not None
                and w_se3_value is not None
                and wa_se3_value is not None
            ):
                w_pairs.append((float(w_value), segment_length))
                wa_pairs.append((float(wa_value), segment_length))
                w_se3_pairs.append((float(w_se3_value), segment_length))
                wa_se3_pairs.append((float(wa_se3_value), segment_length))
                aligned_segments += 1

            rte_value, rte_frames = masked_cam_rte_percent(
                segment_pred,
                segment_gt,
                segment_mask,
            )
            if rte_value is not None and rte_frames > 0:
                rte_pairs.append((float(rte_value), int(rte_frames)))
                rte_segments += 1

    def weighted(pairs: list[tuple[float, int]]) -> tuple[float | None, int]:
        denominator = sum(weight for _, weight in pairs)
        if denominator == 0:
            return None, 0
        return (
            sum(value * weight for value, weight in pairs) / denominator,
            denominator,
        )

    w_value, w_frames = weighted(w_pairs)
    wa_value, wa_frames = weighted(wa_pairs)
    w_se3_value, w_se3_frames = weighted(w_se3_pairs)
    wa_se3_value, wa_se3_frames = weighted(wa_se3_pairs)
    rte_value, rte_frames = weighted(rte_pairs)
    return {
        "w_mpjpe_mm": w_value,
        "wa_mpjpe_mm": wa_value,
        "w_se3_mpjpe_mm": w_se3_value,
        "wa_se3_mpjpe_mm": wa_se3_value,
        "rte_percent": rte_value,
        "aligned_evaluable_hand_frames": min(
            w_frames, wa_frames, w_se3_frames, wa_se3_frames
        ),
        "rte_evaluable_hand_frames": rte_frames,
        "aligned_segments": aligned_segments,
        "rte_segments": rte_segments,
    }


def masked_world_mpjpe_metrics_mm(
    pred: torch.Tensor,
    gt: torch.Tensor,
    hand_mask: torch.Tensor,
) -> dict[str, float | int | None]:
    """Compute per-hand W/WA-MPJPE and hand-frame-weight the result.

    Each hand gets an independent sequence-wide Sim(3). W fits that hand's first
    two valid temporal frames and applies the transform to all of its valid
    frames. WA fits all valid frames for that hand. A hand with fewer than two
    valid frames does not contribute to W, but can still contribute to WA.
    """
    pred = pred.detach().cpu().float()
    gt = gt.detach().cpu().float()
    length = min(pred.shape[0], gt.shape[0], hand_mask.shape[0])
    pred = pred[:length]
    gt = gt[:length]
    hand_mask = hand_mask[:length].detach().cpu().bool()
    if pred.ndim != 4 or pred.shape[-2:] != (21, 3):
        raise ValueError(f"Expected pred shape (F,H,21,3), got {tuple(pred.shape)}")
    if gt.shape != pred.shape:
        raise ValueError(
            f"Expected matching pred/gt shapes, got {tuple(pred.shape)} and {tuple(gt.shape)}"
        )
    if tuple(hand_mask.shape) != tuple(pred.shape[:2]):
        raise ValueError(
            f"Expected mask shape {tuple(pred.shape[:2])}, got {tuple(hand_mask.shape)}"
        )

    finite_hand = (
        torch.isfinite(pred).reshape(length, pred.shape[1], -1).all(dim=-1)
        & torch.isfinite(gt).reshape(length, gt.shape[1], -1).all(dim=-1)
    )
    selected = hand_mask & finite_hand
    w_pairs: list[tuple[float, int]] = []
    wa_pairs: list[tuple[float, int]] = []

    for hand_index in range(pred.shape[1]):
        valid_indices = torch.nonzero(selected[:, hand_index], as_tuple=False).flatten()
        valid_frames = int(valid_indices.numel())
        if valid_frames == 0:
            continue

        hand_pred = pred[valid_indices, hand_index : hand_index + 1]
        hand_gt = gt[valid_indices, hand_index : hand_index + 1]
        compact_mask = torch.ones(valid_frames, 1, dtype=torch.bool)

        if valid_frames >= 2:
            w_value = masked_reference_similarity_mpjpe_mm(
                hand_pred,
                hand_gt,
                compact_mask,
                reference_frames=2,
            )
            if w_value is not None:
                w_pairs.append((float(w_value), valid_frames))

        wa_value = masked_global_similarity_mpjpe_mm(
            hand_pred,
            hand_gt,
            compact_mask,
        )
        if wa_value is not None:
            wa_pairs.append((float(wa_value), valid_frames))

    def weighted(pairs: list[tuple[float, int]]) -> tuple[float | None, int]:
        denominator = sum(weight for _, weight in pairs)
        if denominator == 0:
            return None, 0
        return (
            sum(value * weight for value, weight in pairs) / denominator,
            denominator,
        )

    w_mpjpe, w_frames = weighted(w_pairs)
    wa_mpjpe, wa_frames = weighted(wa_pairs)
    return {
        "w_mpjpe_mm": w_mpjpe,
        "wa_mpjpe_mm": wa_mpjpe,
        "w_valid_hand_frames": w_frames,
        "wa_valid_hand_frames": wa_frames,
    }


def coordinate_joint_metric_bundle(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    hand_mask: torch.Tensor,
    fps: float,
) -> dict[str, float | int | None]:
    """Return framewise and sequence-level joint metrics in one coordinate frame.

    The caller is responsible for placing every frame in the intended coordinate
    system before calling this function.  This makes the same implementation usable
    for both the moving per-frame camera coordinates and the fixed c0 coordinates.
    """

    return {
        **joint_metric_bundle(pred_joints, gt_joints, hand_mask, fps),
        **masked_world_mpjpe_metrics_mm(pred_joints, gt_joints, hand_mask),
    }


def prefixed_coordinate_joint_metrics(
    metrics: dict[str, float | int | None],
    prefix: str,
) -> dict[str, float | int | None]:
    """Namespace a coordinate metric bundle without leaking camera-specific names."""

    source_to_output = {
        "mpjpe_abs_mm": "mpjpe_abs_mm",
        "mpjpe_root_relative_mm": "mpjpe_root_relative_mm",
        "pa_mpjpe_mm": "pa_mpjpe_mm",
        "w_mpjpe_mm": "w_mpjpe_mm",
        "wa_mpjpe_mm": "wa_mpjpe_mm",
        "cam_accel_error_mps2": "accel_error_mps2",
        "cam_rte_percent": "rte_percent",
        "pa_joint_auc_0_50": "pa_joint_auc_0_50",
        "valid_accel_triplets": "valid_accel_triplets",
        "valid_rte_frames": "valid_rte_frames",
        "w_valid_hand_frames": "w_valid_hand_frames",
        "wa_valid_hand_frames": "wa_valid_hand_frames",
    }
    return {
        f"{prefix}_{output_key}": metrics.get(source_key)
        for source_key, output_key in source_to_output.items()
    }


def pseudo_world_metric_metadata(extrinsics_key: str | None) -> dict[str, Any]:
    return {
        "world_alignment_schema": PSEUDO_WORLD_ALIGNMENT_SCHEMA,
        "world_metric_coordinate_frame": PSEUDO_WORLD_COORDINATE_FRAME,
        "world_metric_coordinate_construction": (
            "evaluator_transforms_prediction_and_gt_from_each_Ct_to_fixed_C0_"
            "using_time_varying_gt_camera_extrinsics"
        ),
        "world_alignment_transform": "Sim(3)",
        "w_alignment_reference": "first_two_valid_frames_independently_per_hand",
        "wa_alignment_reference": "all_valid_frames_independently_per_hand",
        "world_extrinsics_key": extrinsics_key,
    }


def has_current_global_metric_schema(metrics: dict[str, Any]) -> bool:
    """Return whether cached W/WA values use the current per-hand schema."""
    has_world_metrics = any(key in metrics for key in PSEUDO_WORLD_METRIC_KEYS)
    if not has_world_metrics:
        return True
    return (
        all(key in metrics for key in PSEUDO_WORLD_METRIC_KEYS)
        and metrics.get("world_alignment_schema") == PSEUDO_WORLD_ALIGNMENT_SCHEMA
        and metrics.get("world_alignment_transform") == "Sim(3)"
        and all(
            key in metrics
            for key in ("w_valid_hand_frames", "wa_valid_hand_frames")
        )
    )


def component_errors(pred: torch.Tensor, gt: torch.Tensor, hand_mask: torch.Tensor) -> dict[str, Any]:
    names = ("s", "tx", "ty")
    pred = pred.cpu().float()
    gt = gt.cpu().float()
    length = min(pred.shape[0], gt.shape[0], hand_mask.shape[0])
    diff = pred[:length] - gt[:length]
    mask = hand_mask[:length]
    flat = diff[mask]
    if flat.numel() == 0:
        return {"rmse": None, "mae": None, "bias": None}
    return {
        "rmse": {name: scalar(torch.sqrt((flat[:, i] ** 2).mean())) for i, name in enumerate(names)},
        "mae": {name: scalar(flat[:, i].abs().mean()) for i, name in enumerate(names)},
        "bias": {name: scalar(flat[:, i].mean()) for i, name in enumerate(names)},
    }


def tensor_stats(value: torch.Tensor, hand_mask: torch.Tensor | None = None) -> dict[str, float | None]:
    value = value.cpu().float()
    if hand_mask is not None:
        length = min(value.shape[0], hand_mask.shape[0])
        value = value[:length][hand_mask[:length]]
    value = value[torch.isfinite(value)]
    if value.numel() == 0:
        return {"min": None, "mean": None, "max": None}
    return {
        "min": scalar(value.min()),
        "mean": scalar(value.mean()),
        "max": scalar(value.max()),
    }


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.data_dir is not None:
        sample = args.data_dir / "sample.pt"
        prediction = args.data_dir / "predict_output.pt"
    else:
        sample = args.sample
        prediction = args.prediction
    if sample is None or prediction is None:
        raise ValueError("Pass --data-dir or both --sample and --prediction.")
    if not sample.is_file():
        raise FileNotFoundError(sample)
    if not prediction.is_file():
        raise FileNotFoundError(prediction)
    return sample, prediction


def diagnose(args: argparse.Namespace) -> dict[str, Any]:
    sample_path, prediction_path = resolve_paths(args)
    sample = load_pt(sample_path)
    prediction = load_pt(prediction_path)
    device = torch.device(args.device)
    eval_dataset, eval_fps, eval_fps_source = resolve_eval_fps(
        getattr(args, "dataset", None),
        getattr(args, "fps", None),
        sample_path,
    )
    corrected_left_gt = uses_hot3d_corrected_left_gt(sample, eval_dataset)

    def require_endecoder() -> MANOEnDecoder:
        return _get_mano_endecoder(args.mano_assets_root, device)

    has_mano_gt = sample_has_mano_gt(sample)
    gt_params = None
    gt_verts = None
    if has_mano_gt:
        gt_params = load_mano_params(sample["mano_params_c"], device)
        gt_geom = geom_from_params(
            require_endecoder(),
            gt_params,
            corrected_left=corrected_left_gt,
        )
        gt_joints = gt_geom["joints"]
        gt_verts = gt_geom.get("verts")
    else:
        gt_joints = direct_gt_joints(sample)

    pred_geom = prediction.get("pred_geom_c")
    pred_params_value = prediction.get("pred_mano_params_c")
    pred_verts = None
    if isinstance(pred_geom, dict) and "joints" in pred_geom:
        pred_joints = maybe_squeeze_batch(to_tensor(pred_geom["joints"]), 4)
        if "verts" in pred_geom:
            pred_verts = maybe_squeeze_batch(to_tensor(pred_geom["verts"]), 4)
        elif isinstance(pred_params_value, dict):
            pred_params = load_mano_params(pred_params_value, device)
            pred_verts = geom_from_params(require_endecoder(), pred_params).get("verts")
    elif isinstance(pred_params_value, dict):
        pred_params = load_mano_params(pred_params_value, device)
        pred_geom_from_params = geom_from_params(require_endecoder(), pred_params)
        pred_joints = pred_geom_from_params["joints"]
        pred_verts = pred_geom_from_params.get("verts")
    else:
        raise KeyError("Prediction must contain pred_geom_c.joints or pred_mano_params_c.")

    length = min(gt_joints.shape[0], pred_joints.shape[0], int(sample.get("length", gt_joints.shape[0])))
    if pred_verts is None:
        raise KeyError("Prediction needs a 778-vertex MANO mesh to canonicalize fingertip joints.")
    pred_joints_eval = canonicalize_mano21_joints(pred_joints[:length], pred_verts[:length])
    gt_joints_eval = (
        canonicalize_mano21_joints(gt_joints[:length], gt_verts[:length])
        if gt_verts is not None
        else gt_joints[:length].detach().cpu().float()
    )
    bbx = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)[:length]
    hand_mask = valid_hand_mask(sample, bbx, length)
    camera_coordinate_metrics = coordinate_joint_metric_bundle(
        pred_joints_eval,
        gt_joints_eval,
        hand_mask,
        eval_fps,
    )
    metrics: dict[str, Any] = {
        "sample": str(sample_path),
        "prediction": str(prediction_path),
        "frames": int(length),
        "valid_hand_frames": int(hand_mask.sum().item()),
        "gt_supervision": "mano" if has_mano_gt else "joints_3d_c",
        "gt_geometry_schema": gt_geometry_schema(sample, eval_dataset),
        "bbox_source": sample.get("meta", {}).get("bbox_source"),
        **cam_metric_metadata(eval_dataset, eval_fps, eval_fps_source),
        **joint_metric_bundle(pred_joints_eval, gt_joints_eval, hand_mask, eval_fps),
        **prefixed_coordinate_joint_metrics(
            camera_coordinate_metrics,
            "camera",
        ),
    }
    if gt_verts is not None:
        metrics["mpvpe_abs_mm"] = masked_mean_l2_mm(pred_verts[:length], gt_verts[:length], hand_mask)
        metrics["mpvpe_root_relative_mm"] = masked_mean_l2_mm(
            root_relative_points(pred_verts[:length], pred_joints_eval[:, :, 0]),
            root_relative_points(gt_verts[:length], gt_joints_eval[:, :, 0]),
            hand_mask,
        )
    else:
        metrics.update(
            {
                "mpvpe_abs_mm": None,
                "mpvpe_root_relative_mm": None,
                "gt_pred_cam_roundtrip_transl_l2_mm": None,
                "pred_transl_l2_mm": None,
            }
        )

    hand_indices = (("left", 0), ("right", 1))
    metrics["per_hand"] = {}
    for hand_name, hand_idx in hand_indices:
        one_hand_mask = torch.zeros_like(hand_mask)
        one_hand_mask[:, hand_idx] = hand_mask[:, hand_idx]
        hand_camera_coordinate_metrics = coordinate_joint_metric_bundle(
            pred_joints_eval,
            gt_joints_eval,
            one_hand_mask,
            eval_fps,
        )
        hand_metrics = {
            "valid_hand_frames": int(one_hand_mask.sum().item()),
            **joint_metric_bundle(pred_joints_eval, gt_joints_eval, one_hand_mask, eval_fps),
            **prefixed_coordinate_joint_metrics(
                hand_camera_coordinate_metrics,
                "camera",
            ),
            **cam_metric_metadata(eval_dataset, eval_fps, eval_fps_source),
        }
        hand_metrics["mpvpe_abs_mm"] = (
            masked_mean_l2_mm(pred_verts[:length], gt_verts[:length], one_hand_mask)
            if gt_verts is not None
            else None
        )
        hand_metrics["mpvpe_root_relative_mm"] = (
            masked_mean_l2_mm(
                root_relative_points(pred_verts[:length], pred_joints_eval[:, :, 0]),
                root_relative_points(gt_verts[:length], gt_joints_eval[:, :, 0]),
                one_hand_mask,
            )
            if gt_verts is not None
            else None
        )
        metrics["per_hand"][hand_name] = hand_metrics

    if has_mano_gt:
        endecoder = require_endecoder()
        K = batch_intrinsics(sample["K_fullimg"], length, device)
        bbx_b = bbx.unsqueeze(0).to(device)
        gt_transl = gt_params["transl"][:, :length]
        gt_pred_cam = endecoder.get_a_pred_cam(gt_transl, bbx_b, K).detach().cpu()[0]
        roundtrip_transl = endecoder.compute_transl_full_cam(
            gt_pred_cam.unsqueeze(0).to(device),
            bbx_b,
            K,
        ).detach().cpu()[0]
        metrics["gt_pred_cam_roundtrip_transl_l2_mm"] = masked_mean_l2_mm(
            roundtrip_transl,
            gt_params["transl"][0, :length].detach().cpu(),
            hand_mask,
        )
        metrics["gt_pred_cam_s_stats"] = tensor_stats(gt_pred_cam[..., 0], hand_mask)

    extrinsics_key = "T_w2c_raw" if "T_w2c_raw" in sample else "T_w2c" if "T_w2c" in sample else None
    if getattr(args, "eval_world", False):
        metrics.update(pseudo_world_metric_metadata(extrinsics_key))
        metrics["pseudo_world_available"] = extrinsics_key is not None
        if extrinsics_key is None:
            unavailable_c0 = prefixed_coordinate_joint_metrics({}, "c0")
            metrics.update(
                {
                    **unavailable_c0,
                    "w_mpjpe_mm": None,
                    "wa_mpjpe_mm": None,
                    "w_valid_hand_frames": 0,
                    "wa_valid_hand_frames": 0,
                }
            )
            for hand_name, _ in hand_indices:
                metrics["per_hand"][hand_name].update(
                    prefixed_coordinate_joint_metrics({}, "c0")
                )
        else:
            t_w2c = sequence_extrinsics(sample[extrinsics_key], length, device)
            pred_joints_c0 = camera_points_to_first_camera(
                pred_joints_eval[:length].to(device),
                t_w2c,
            )
            gt_joints_c0 = camera_points_to_first_camera(
                gt_joints_eval[:length].to(device),
                t_w2c,
            )
            c0_metrics = coordinate_joint_metric_bundle(
                pred_joints_c0,
                gt_joints_c0,
                hand_mask,
                eval_fps,
            )
            metrics.update(prefixed_coordinate_joint_metrics(c0_metrics, "c0"))
            # Preserve the historical unprefixed W/WA fields as c0 aliases.
            for key in (
                "w_mpjpe_mm",
                "wa_mpjpe_mm",
                "w_valid_hand_frames",
                "wa_valid_hand_frames",
            ):
                metrics[key] = c0_metrics.get(key)
            for hand_name, hand_idx in hand_indices:
                one_hand_mask = torch.zeros_like(hand_mask)
                one_hand_mask[:, hand_idx] = hand_mask[:, hand_idx]
                hand_c0_metrics = coordinate_joint_metric_bundle(
                    pred_joints_c0,
                    gt_joints_c0,
                    one_hand_mask,
                    eval_fps,
                )
                metrics["per_hand"][hand_name].update(
                    prefixed_coordinate_joint_metrics(hand_c0_metrics, "c0")
                )
                for key in (
                    "w_mpjpe_mm",
                    "wa_mpjpe_mm",
                    "w_valid_hand_frames",
                    "wa_valid_hand_frames",
                ):
                    metrics["per_hand"][hand_name][key] = hand_c0_metrics.get(key)

    pred_cam_value = prediction.get("pred_cam")
    if pred_cam_value is not None and has_mano_gt:
        pred_cam = maybe_squeeze_batch(to_tensor(pred_cam_value), 3)[:length]
        metrics["pred_cam_s_stats"] = tensor_stats(pred_cam[..., 0], hand_mask)
        metrics["pred_cam_vs_gt"] = component_errors(pred_cam, gt_pred_cam[:length], hand_mask)

        if isinstance(prediction.get("pred_mano_params_c"), dict):
            pred_params_c = load_mano_params(prediction["pred_mano_params_c"], device)
            pred_transl_c = pred_params_c["transl"][0, :length].detach().cpu()
            gt_transl_c = gt_params["transl"][0, :length].detach().cpu()
            metrics["pred_transl_l2_mm"] = masked_mean_l2_mm(
                pred_transl_c,
                gt_transl_c,
                hand_mask,
            )
            for hand_name, hand_idx in hand_indices:
                one_hand_mask = torch.zeros_like(hand_mask)
                one_hand_mask[:, hand_idx] = hand_mask[:, hand_idx]
                metrics["per_hand"][hand_name]["pred_transl_l2_mm"] = masked_mean_l2_mm(
                    pred_transl_c,
                    gt_transl_c,
                    one_hand_mask,
                )

        decode_dict = prediction.get("decode_dict")
        if isinstance(decode_dict, dict):
            decoded_params = {
                "hand_pose": batch_sequence_tensor(decode_dict["hand_pose"], 3, device)[:, :length],
                "betas": batch_sequence_tensor(decode_dict["betas"], 3, device)[:, :length],
                "global_orient": batch_sequence_tensor(decode_dict["global_orient"], 3, device)[:, :length],
            }
            gt_cam_params = endecoder.get_mano_params_incam(
                decoded_params,
                gt_pred_cam[:length].unsqueeze(0).to(device),
                bbx_b,
                K,
            )
            gt_cam_joints = geom_from_params(endecoder, gt_cam_params)["joints"]
            metrics["oracle_gt_pred_cam_mpjpe_abs_mm"] = masked_mean_l2_mm(
                gt_cam_joints,
                gt_joints[:length],
                hand_mask,
            )
            metrics["oracle_gt_pred_cam_mpjpe_root_relative_mm"] = masked_mean_l2_mm(
                root_relative(gt_cam_joints),
                root_relative(gt_joints[:length]),
                hand_mask,
            )

        pred_cam_transl = endecoder.compute_transl_full_cam(
            pred_cam.unsqueeze(0).to(device),
            bbx_b,
            K,
        )
        gt_pose_pred_cam_params = {
            "hand_pose": gt_params["hand_pose"][:, :length],
            "betas": gt_params["betas"][:, :length],
            "global_orient": gt_params["global_orient"][:, :length],
            "transl": pred_cam_transl,
        }
        gt_pose_pred_cam_joints = geom_from_params(
            endecoder,
            gt_pose_pred_cam_params,
            corrected_left=corrected_left_gt,
        )["joints"]
        metrics["oracle_pred_cam_gt_pose_mpjpe_abs_mm"] = masked_mean_l2_mm(
            gt_pose_pred_cam_joints,
            gt_joints[:length],
            hand_mask,
        )

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split reconstruction MPJPE into pred_cam and pose components.",
    )
    parser.add_argument("--data-dir", type=Path, help="Directory containing sample.pt and predict_output.pt.")
    parser.add_argument("--sample", type=Path, help="Path to sample.pt.")
    parser.add_argument("--prediction", type=Path, help="Path to predict_output.pt.")
    parser.add_argument("--out-json", type=Path, help="Optional output JSON path.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda. Default: cpu.")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--dataset", help="Dataset FPS key. Defaults to inference from the sample path.")
    parser.add_argument("--fps", type=float, help="Override the dataset FPS used by acceleration error.")
    parser.add_argument(
        "--eval-world",
        action="store_true",
        help=(
            "Also compute HaWoR-style W/WA-MPJPE in the fixed first raw-camera "
            "(pseudo-world) frame using independent per-hand sequence Sim(3) alignment."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = diagnose(args)
    text = json.dumps(metrics, indent=2, sort_keys=True)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
