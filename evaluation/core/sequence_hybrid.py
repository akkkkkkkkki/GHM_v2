"""Dataset-independent direct + infill -> hybrid sequence geometry."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from manotorch.manolayer import ManoLayer

from demo.render_only import _compute_gt_cam_geom
from script.eval_metrics.reconstruction_infill import (
    _geometry_dict,
    _hand_mask,
    _unbatched_tensor,
    _window_metadata,
    evaluation_masks,
    finite_hand_mask,
    geometry_camera_to_world,
    load_pt,
    plausible_hand_mask,
    resolve_image_paths,
)


def prediction_directory(
    run: Path,
    dataset: str,
    split: str,
    case_id: str,
    prediction_name: str,
) -> Path:
    directory = case_id if str(case_id).startswith("seq_") else f"seq_{case_id}"
    return run / dataset / split / directory / "predictions" / prediction_name

@lru_cache(maxsize=4)
def _mano_faces_from_assets(mano_assets_root: str, side: str) -> torch.Tensor:
    layer = ManoLayer(
        mano_assets_root=mano_assets_root,
        side=side,
        use_pca=False,
        flat_hand_mean=True,
    )
    return torch.as_tensor(layer.get_mano_closed_faces()).detach().cpu().long()


def resolve_prediction_faces(
    source_prediction: dict[str, Any],
    mano_assets_root: str | Path,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Use cached topology when present, otherwise recover fixed MANO faces."""
    resolved_root = str(Path(mano_assets_root).expanduser().resolve())
    faces: dict[str, torch.Tensor] = {}
    sources: dict[str, str] = {}
    for side, key in (("left", "left_faces"), ("right", "right_faces")):
        value = source_prediction.get(key)
        if value is None:
            value = _mano_faces_from_assets(resolved_root, side)
            sources[side] = f"mano_assets:{resolved_root}"
        else:
            sources[side] = f"source_prediction:{key}"
        face_tensor = torch.as_tensor(value).detach().cpu().long()
        if (
            face_tensor.ndim != 2
            or face_tensor.shape[1] != 3
            or not face_tensor.numel()
        ):
            raise ValueError(
                f"Expected {side} MANO faces with shape (N,3), "
                f"got {tuple(face_tensor.shape)}"
            )
        faces[side] = face_tensor.clone()
    return faces, sources


def world_points_to_camera(
    points_w: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> torch.Tensor:
    length = min(points_w.shape[0], t_w2c_raw.shape[0])
    points_w = points_w[:length].float()
    transform = t_w2c_raw[:length].float()
    return (
        torch.einsum("fij,fhkj->fhki", transform[:, :3, :3], points_w)
        + transform[:, None, None, :3, 3]
    )


def geometry_world_to_camera(
    geometry_w: dict[str, torch.Tensor],
    t_w2c_raw: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return {
        key: world_points_to_camera(value, t_w2c_raw)
        for key, value in geometry_w.items()
        if key in {"joints", "verts"}
    }


def conditioning_available_mask(
    sample: dict[str, Any],
    *,
    length: int,
) -> torch.Tensor:
    mask = sample.get("mask")
    if not isinstance(mask, dict):
        raise KeyError("sample.mask is required for sidecar routing")
    bbox_value = mask.get("has_bbx_mask")
    if bbox_value is None:
        raise KeyError("sample.mask.has_bbx_mask is required for direct routing")
    bbox = _hand_mask(
        bbox_value,
        length=length,
        name="mask.has_bbx_mask",
    )
    feature_value = mask.get("has_f_imgseq_mask")
    feature = (
        bbox
        if feature_value is None
        else _hand_mask(
            feature_value,
            length=length,
            name="mask.has_f_imgseq_mask",
        )
    )
    condition = bbox & feature
    return condition


def _infill_geometry(value: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {
        "joints": _unbatched_tensor(
            value["pred_joints_w"],
            ndim=4,
            name="infill.pred_joints_w",
        ),
        "verts": _unbatched_tensor(
            value["pred_verts_w"],
            ndim=4,
            name="infill.pred_verts_w",
        ),
    }


def _slice_geometry(
    geometry: dict[str, torch.Tensor],
    length: int,
) -> dict[str, torch.Tensor]:
    return {key: value[:length] for key, value in geometry.items()}


def route_hybrid_geometry(
    direct: dict[str, torch.Tensor],
    infill: dict[str, torch.Tensor],
    condition_available: torch.Tensor,
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    selector = condition_available[..., None, None]
    for key in ("joints", "verts"):
        if direct[key].shape != infill[key].shape:
            raise ValueError(
                f"Direct/infill {key} shape mismatch: "
                f"{tuple(direct[key].shape)} vs {tuple(infill[key].shape)}"
            )
        result[key] = torch.where(selector, direct[key], infill[key])
    return result


def load_sequence_hybrid(
    source_dir: Path,
    infill_dir: Path,
    *,
    mano_assets_root: str | Path = "assets/mano_v1_2",
    require_reference_visibility: bool = False,
) -> dict[str, Any]:
    source_sample_path = source_dir / "sample.pt"
    source_prediction_path = source_dir / "predict_output.pt"
    infill_prediction_path = infill_dir / "predict_output.pt"
    for path in (
        source_sample_path,
        source_prediction_path,
        infill_prediction_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    sample = load_pt(source_sample_path)
    source_prediction = load_pt(source_prediction_path)
    infill_prediction = load_pt(infill_prediction_path)

    gt_c_raw = _compute_gt_cam_geom(sample, str(mano_assets_root))
    if gt_c_raw is None:
        raise KeyError(f"Sample has no camera MANO GT: {source_sample_path}")
    gt_c = _geometry_dict(gt_c_raw, name="gt")
    direct_c = _geometry_dict(
        source_prediction.get("pred_geom_c"),
        name="direct",
    )
    infill_w = _infill_geometry(infill_prediction)
    t_w2c_raw = _unbatched_tensor(
        sample["T_w2c_raw"],
        ndim=3,
        name="T_w2c_raw",
    )

    length = min(
        int(sample["length"]),
        t_w2c_raw.shape[0],
        *(
            geometry[key].shape[0]
            for geometry in (gt_c, direct_c, infill_w)
            for key in ("joints", "verts")
        ),
    )
    t_w2c_raw = t_w2c_raw[:length]
    gt_c = _slice_geometry(gt_c, length)
    direct_c = _slice_geometry(direct_c, length)
    infill_w = _slice_geometry(infill_w, length)
    gt_w = geometry_camera_to_world(gt_c, t_w2c_raw)
    direct_w = geometry_camera_to_world(direct_c, t_w2c_raw)
    infill_c = geometry_world_to_camera(infill_w, t_w2c_raw)

    condition = conditioning_available_mask(sample, length=length)
    hybrid_c = route_hybrid_geometry(direct_c, infill_c, condition)
    hybrid_w = route_hybrid_geometry(direct_w, infill_w, condition)

    gt_finite = finite_hand_mask(gt_c)
    direct_plausible = plausible_hand_mask(direct_c) & condition
    infill_plausible = plausible_hand_mask(infill_c)
    emitted_value = infill_prediction.get("prediction_valid_mask")
    if emitted_value is not None:
        emitted = _hand_mask(
            emitted_value,
            length=length,
            name="infill.prediction_valid_mask",
        )
        infill_plausible &= emitted
    else:
        emitted = infill_plausible.clone()
    infill_plausible &= ~condition
    hybrid_plausible = torch.where(
        condition,
        direct_plausible,
        infill_plausible,
    )

    masks, mask_sources = evaluation_masks(
        sample,
        length=length,
        gt_finite=gt_finite,
        require_reference_visibility=require_reference_visibility,
    )
    masks.update(
        {
            "direct": masks["all"] & condition,
            "routed_infill": masks["all"] & ~condition,
            "true_offimage": masks["infill"],
        }
    )
    mask_sources.update(
        {
            "direct": (
                "valid & active sidecar condition after protocol strict-clear"
            ),
            "routed_infill": (
                "valid & ~active sidecar condition after protocol strict-clear"
            ),
            "true_offimage": "valid & ~reference_visibility",
            "hybrid": "direct on active condition; infill otherwise",
        }
    )

    faces, face_sources = resolve_prediction_faces(
        source_prediction,
        mano_assets_root,
    )
    anchor_indices = torch.full((2,), -1, dtype=torch.long)
    for side_index in range(2):
        candidates = torch.nonzero(
            condition[:, side_index] & direct_plausible[:, side_index],
            as_tuple=False,
        ).flatten()
        if candidates.numel():
            anchor_indices[side_index] = candidates[0]

    try:
        image_paths = resolve_image_paths(sample, length)
    except (KeyError, RuntimeError, ValueError):
        image_paths = []

    return {
        "source_dir": source_dir,
        "infill_dir": infill_dir,
        "sample_path": source_sample_path,
        "prediction_path": source_prediction_path,
        "infill_prediction_path": infill_prediction_path,
        "sample": sample,
        "source_prediction": source_prediction,
        "infill_prediction": infill_prediction,
        "length": length,
        "window": _window_metadata(sample),
        "image_paths": image_paths,
        "camera_centers_w": torch.linalg.inv(t_w2c_raw)[:, :3, 3],
        "anchor_frame_indices": anchor_indices,
        "T_w2c_raw": t_w2c_raw,
        "gt_c": gt_c,
        "gt_w": gt_w,
        "direct_c": direct_c,
        "direct_w": direct_w,
        "infill_c": infill_c,
        "infill_w": infill_w,
        "hybrid_c": hybrid_c,
        "hybrid_w": hybrid_w,
        "condition_available_mask": condition,
        "gt_finite_mask": gt_finite,
        "direct_plausible_mask": direct_plausible,
        "infill_plausible_mask": infill_plausible,
        "hybrid_plausible_mask": hybrid_plausible,
        "infill_emitted_mask": emitted,
        "masks": masks,
        "mask_sources": mask_sources,
        "segments": list(infill_prediction.get("segments", [])),
        "faces": faces,
        "face_sources": face_sources,
    }


def hybrid_boundary_metrics(
    data: dict[str, Any],
    *,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, float | int | None]:
    condition = data["condition_available_mask"].bool()
    valid = (
        data["masks"]["all"]
        if valid_mask is None
        else valid_mask.bool() & data["masks"]["all"]
    )
    plausible = data["hybrid_plausible_mask"].bool()
    boundary = condition[1:] != condition[:-1]
    pair_valid = (
        boundary
        & valid[1:]
        & valid[:-1]
        & plausible[1:]
        & plausible[:-1]
    )
    count = int(pair_valid.sum().item())
    if count == 0:
        return {
            "boundary_pairs": 0,
            "wrist_step_mm": None,
            "wrist_velocity_error_mm": None,
        }

    pred_root = data["hybrid_w"]["joints"][..., 0, :]
    gt_root = data["gt_w"]["joints"][..., 0, :]
    pred_step = pred_root[1:] - pred_root[:-1]
    gt_step = gt_root[1:] - gt_root[:-1]
    return {
        "boundary_pairs": count,
        "wrist_step_mm": float(
            torch.linalg.norm(pred_step, dim=-1)[pair_valid].mean().item() * 1000.0
        ),
        "wrist_velocity_error_mm": float(
            torch.linalg.norm(pred_step - gt_step, dim=-1)[pair_valid].mean().item()
            * 1000.0
        ),
    }
