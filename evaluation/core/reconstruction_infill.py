"""Shared geometry and masks for reconstruction infill evaluation/visualization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from demo.render_only import (
    _compute_gt_cam_geom,
    _compute_pred_world_raw_cam_geom,
    _nearest_valid_pred_anchor_frame_indices,
)
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.c0_rollout_metrics import metric_bundle
from script.eval_metrics.model_metrics import masked_segment_motion_metrics


MASK_NAMES = (
    "all",
    "observed",
    "visible",
    "infill",
    "detector_missing",
    "condition_missing",
)


def load_pt(path: Path) -> dict[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, dict):
        raise TypeError(f"Expected dict payload in {path}, got {type(value)!r}")
    return value


def _unbatched_tensor(value: Any, *, ndim: int, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().cpu().float()
    if tensor.ndim == ndim + 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != ndim:
        raise ValueError(f"Expected {name} ndim={ndim}, got {tuple(tensor.shape)}")
    return tensor


def _geometry_dict(value: Any, *, name: str) -> dict[str, torch.Tensor]:
    if not isinstance(value, dict):
        raise TypeError(f"Expected {name} geometry dict, got {type(value)!r}")
    result: dict[str, torch.Tensor] = {}
    for key in ("joints", "verts"):
        if key not in value:
            raise KeyError(f"{name} geometry lacks {key}")
        result[key] = _unbatched_tensor(
            value[key],
            ndim=4,
            name=f"{name}.{key}",
        )
        if result[key].shape[1] != 2 or result[key].shape[-1] != 3:
            raise ValueError(
                f"Expected {name}.{key} shape (F,2,N,3), got {result[key].shape}"
            )
    return result


def finite_hand_mask(geometry: dict[str, torch.Tensor]) -> torch.Tensor:
    masks = []
    for key in ("joints", "verts"):
        value = geometry[key]
        masks.append(torch.isfinite(value).reshape(value.shape[0], value.shape[1], -1).all(-1))
    return masks[0] & masks[1]


def plausible_hand_mask(
    geometry: dict[str, torch.Tensor],
    *,
    max_abs_coordinate_m: float = 10.0,
) -> torch.Tensor:
    """Reject finite sentinel geometry produced from zero-width missing boxes."""
    finite = finite_hand_mask(geometry)
    bounded = torch.ones_like(finite)
    for key in ("joints", "verts"):
        value = geometry[key].abs().reshape(
            geometry[key].shape[0], geometry[key].shape[1], -1
        )
        bounded &= value.max(dim=-1).values < float(max_abs_coordinate_m)
    return finite & bounded


def camera_points_to_world(
    points_c: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> torch.Tensor:
    """Transform camera geometry into the raw ARCTIC world frame."""
    length = min(points_c.shape[0], t_w2c_raw.shape[0])
    points_c = points_c[:length].float()
    t_c2w = torch.linalg.inv(t_w2c_raw[:length].float())
    return (
        torch.einsum("fij,fhkj->fhki", t_c2w[:, :3, :3], points_c)
        + t_c2w[:, None, None, :3, 3]
    )


def geometry_camera_to_world(
    geometry_c: dict[str, torch.Tensor],
    t_w2c_raw: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return {
        key: camera_points_to_world(value, t_w2c_raw)
        for key, value in geometry_c.items()
        if key in {"joints", "verts"}
    }


def _hand_mask(
    value: Any,
    *,
    length: int,
    name: str,
) -> torch.Tensor:
    mask = torch.as_tensor(value).detach().cpu().bool()
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim == 1:
        mask = mask[:, None].expand(-1, 2)
    if mask.ndim != 2 or mask.shape[1] != 2 or mask.shape[0] < length:
        raise ValueError(
            f"Expected {name} shape (F,2) with F>={length}, got {tuple(mask.shape)}"
        )
    return mask[:length]


def evaluation_masks(
    sample: dict[str, Any],
    *,
    length: int,
    gt_finite: torch.Tensor,
    require_reference_visibility: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    mask_payload = sample.get("mask")
    if not isinstance(mask_payload, dict):
        raise KeyError("sample.mask is required for infill evaluation")

    hand_valid_value = mask_payload.get("hand_valid_mask")
    hand_valid = (
        torch.ones((length, 2), dtype=torch.bool)
        if hand_valid_value is None
        else _hand_mask(
            hand_valid_value,
            length=length,
            name="mask.hand_valid_mask",
        )
    )
    valid = hand_valid & gt_finite[:length]

    strict_missing_value = sample.get("strict_missing_mask")
    if strict_missing_value is not None:
        strict_missing = _hand_mask(
            strict_missing_value,
            length=length,
            name="strict_missing_mask",
        )
        reference_visible = ~strict_missing
        reference_value = reference_visible
        reference_source = "not sample.strict_missing_mask (protocol/HaWoR visible)"
    else:
        reference_key = "reference_has_bbx_mask"
        reference_value = mask_payload.get(reference_key)
        if reference_value is None:
            if require_reference_visibility:
                raise KeyError(
                    "sample.mask.reference_has_bbx_mask is missing. Re-run inference "
                    "with the current script/demo.py so GT out-of-frame slots are not "
                    "conflated with detector misses."
                )
            reference_key = "has_bbx_mask"
            reference_value = mask_payload.get(reference_key)
        if reference_value is None:
            raise KeyError("No reference or active has_bbx_mask in sample.mask")
        reference_visible = _hand_mask(
            reference_value,
            length=length,
            name=f"mask.{reference_key}",
        )
        reference_source = f"mask.{reference_key}"

    active_bbox_value = mask_payload.get("has_bbx_mask", reference_value)
    active_bbox = _hand_mask(
        active_bbox_value,
        length=length,
        name="mask.has_bbx_mask",
    )
    feature_value = mask_payload.get("has_f_imgseq_mask")
    feature_visible = (
        active_bbox
        if feature_value is None
        else _hand_mask(
            feature_value,
            length=length,
            name="mask.has_f_imgseq_mask",
        )
    )
    condition_visible = active_bbox & feature_visible

    masks = {
        "all": valid,
        "observed": valid & condition_visible,
        "visible": valid & reference_visible,
        "infill": valid & ~reference_visible,
        "detector_missing": valid & reference_visible & ~condition_visible,
        "condition_missing": valid & ~condition_visible,
    }
    sources = {
        "validity": "mask.hand_valid_mask & finite GT geometry",
        "reference_visibility": reference_source,
        "conditioning_visibility": "mask.has_bbx_mask & mask.has_f_imgseq_mask",
        "observed": "valid & conditioning_visibility",
        "infill": "valid & protocol/reference missing",
        "detector_missing": (
            "valid & reference-visible & ~conditioning_visibility"
        ),
    }
    return masks, sources


def _window_metadata(sample: dict[str, Any]) -> dict[str, int | None]:
    meta = sample.get("meta", {})

    def lookup(name: str) -> int | None:
        value = sample.get(name)
        if value is None and isinstance(meta, dict):
            value = meta.get(name)
        return int(value) if value is not None else None

    return {
        "source_length": lookup("source_length"),
        "window_start": lookup("window_start"),
        "window_end": lookup("window_end"),
        "window_index": lookup("window_index"),
    }


def resolve_image_paths(sample: dict[str, Any], length: int) -> list[str]:
    value = sample.get("image_paths")
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, tuple)):
        raise KeyError("sample.image_paths is required for ARCTIC RGB visualization")
    paths = [str(path) for path in value]
    if len(paths) == length:
        return paths

    window = _window_metadata(sample)
    start = window["window_start"]
    end = window["window_end"]
    source_length = window["source_length"]
    if (
        start is None
        or end is None
        or source_length != len(paths)
        or end - start != length
        or not 0 <= start < end <= len(paths)
    ):
        raise ValueError(
            "image_paths do not match the materialized window: "
            f"paths={len(paths)}, length={length}, metadata={window}"
        )
    return paths[start:end]


def load_reconstruction_infill(
    data_dir: Path,
    *,
    mano_assets_root: str | Path = "assets/mano_v1_2",
    require_reference_visibility: bool = True,
) -> dict[str, Any]:
    sample_path = data_dir / "sample.pt"
    prediction_path = data_dir / "predict_output.pt"
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)
    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)
    sample = load_pt(sample_path)
    prediction = load_pt(prediction_path)

    gt_c_raw = _compute_gt_cam_geom(sample, str(mano_assets_root))
    if gt_c_raw is None:
        raise KeyError(f"Sample has no camera MANO GT: {sample_path}")
    gt_c = _geometry_dict(gt_c_raw, name="gt")
    direct_c = _geometry_dict(prediction.get("pred_geom_c"), name="direct")
    anchor_indices = _nearest_valid_pred_anchor_frame_indices(sample, prediction)
    rollout_c_raw = _compute_pred_world_raw_cam_geom(
        prediction,
        sample,
        str(mano_assets_root),
        "pred_global_orient_gv",
        "sample_w",
        "pred",
        0,
        pred_anchor_frame_indices=anchor_indices,
    )
    rollout_c = _geometry_dict(rollout_c_raw, name="c0_rollout")
    t_w2c_raw = _unbatched_tensor(
        sample["T_w2c_raw"],
        ndim=3,
        name="T_w2c_raw",
    )
    length = min(
        int(sample["length"]),
        t_w2c_raw.shape[0],
        *(value[key].shape[0] for value in (gt_c, direct_c, rollout_c) for key in ("joints", "verts")),
    )
    t_w2c_raw = t_w2c_raw[:length]
    for geometry in (gt_c, direct_c, rollout_c):
        for key in geometry:
            geometry[key] = geometry[key][:length]

    gt_w = geometry_camera_to_world(gt_c, t_w2c_raw)
    direct_w = geometry_camera_to_world(direct_c, t_w2c_raw)
    rollout_w = geometry_camera_to_world(rollout_c, t_w2c_raw)
    gt_finite = finite_hand_mask(gt_c)
    direct_finite = finite_hand_mask(direct_c)
    rollout_finite = finite_hand_mask(rollout_c)
    direct_plausible = plausible_hand_mask(direct_c)
    rollout_plausible = plausible_hand_mask(rollout_c)
    masks, mask_sources = evaluation_masks(
        sample,
        length=length,
        gt_finite=gt_finite,
        require_reference_visibility=require_reference_visibility,
    )

    faces: dict[str, torch.Tensor] = {}
    for side, key in (("left", "left_faces"), ("right", "right_faces")):
        if key not in prediction:
            raise KeyError(f"Prediction lacks {key}")
        faces[side] = torch.as_tensor(prediction[key]).detach().cpu().long()

    return {
        "sample_path": sample_path,
        "prediction_path": prediction_path,
        "sample": sample,
        "prediction": prediction,
        "length": length,
        "window": _window_metadata(sample),
        "image_paths": resolve_image_paths(sample, length),
        "T_w2c_raw": t_w2c_raw,
        "camera_centers_w": torch.linalg.inv(t_w2c_raw)[:, :3, 3],
        "gt_c": gt_c,
        "direct_c": direct_c,
        "rollout_c": rollout_c,
        "gt_w": gt_w,
        "direct_w": direct_w,
        "rollout_w": rollout_w,
        "gt_finite_mask": gt_finite,
        "direct_finite_mask": direct_finite,
        "rollout_finite_mask": rollout_finite,
        "direct_plausible_mask": direct_plausible,
        "rollout_plausible_mask": rollout_plausible,
        "masks": masks,
        "mask_sources": mask_sources,
        "anchor_frame_indices": anchor_indices[0].detach().cpu().long(),
        "faces": faces,
    }


def canonical_geometry(
    geometry: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        "verts": geometry["verts"],
        "joints": canonicalize_mano21_joints(
            geometry["joints"],
            geometry["verts"],
        ),
    }


def geometry_metrics(
    *,
    pred_c: dict[str, torch.Tensor],
    gt_c: dict[str, torch.Tensor],
    pred_w: dict[str, torch.Tensor],
    gt_w: dict[str, torch.Tensor],
    hand_mask: torch.Tensor,
    fps: float,
) -> dict[str, Any]:
    pred_c = canonical_geometry(pred_c)
    gt_c = canonical_geometry(gt_c)
    pred_w = canonical_geometry(pred_w)
    gt_w = canonical_geometry(gt_w)
    result = {
        "valid_hand_frames": int(hand_mask.sum().item()),
        **metric_bundle(
            pred_c["joints"],
            gt_c["joints"],
            pred_c["verts"],
            gt_c["verts"],
            hand_mask,
            fps,
        ),
        **masked_segment_motion_metrics(
            pred_w["joints"],
            gt_w["joints"],
            hand_mask,
        ),
    }
    return result
