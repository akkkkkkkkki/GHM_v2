from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    camera_points_to_first_camera,
    direct_gt_joints,
    geom_from_params,
    gt_geometry_schema,
    joint_metric_bundle,
    load_mano_params,
    masked_mean_l2_mm,
    masked_world_mpjpe_metrics_mm,
    maybe_squeeze_batch,
    pseudo_world_metric_metadata,
    sample_has_mano_gt,
    sequence_extrinsics,
    to_tensor,
    uses_hot3d_corrected_left_gt,
)
from script.eval_metrics.h5_sample import (  # noqa: E402
    load_eval_sample,
    override_bbox_from_sample,
    override_gt_from_sample,
    prepare_image_paths,
)
from script.eval_metrics.cam_metrics import (  # noqa: E402
    cam_metric_metadata,
    canonicalize_mano21_joints,
    resolve_eval_fps,
)


DEFAULT_WILOR_ROOT = ROOT_DIR / "thirdparty/WiLoR"
DEFAULT_HOT3D_IMAGE_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed")
HAND_TO_INDEX = {"left": 0, "right": 1}


def add_wilor_to_path(wilor_root: Path) -> None:
    root = str(wilor_root)
    if root not in sys.path:
        sys.path.insert(0, root)


def recursive_to(value: Any, device: torch.device) -> Any:
    if isinstance(value, dict):
        return {key: recursive_to(item, device) for key, item in value.items()}
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [recursive_to(item, device) for item in value]
    return value


def load_wilor_model(
    checkpoint: Path,
    wilor_root: Path,
    device: torch.device,
    *,
    fast: bool = False,
) -> tuple[torch.nn.Module, Any]:
    add_wilor_to_path(wilor_root)
    from wilor.configs import get_config
    from wilor.models import WiLoR

    config_path = checkpoint.parent / "model_config.yaml"
    cfg = get_config(str(config_path), update_cachedir=False)
    cfg.defrost()
    cfg.MANO.DATA_DIR = str(wilor_root / "mano_data")
    cfg.MANO.MODEL_PATH = str(wilor_root / "mano_data")
    cfg.MANO.MEAN_PARAMS = str(wilor_root / "mano_data" / "mano_mean_params.npz")
    if cfg.MODEL.BACKBONE.TYPE == "vit" and "BBOX_SHAPE" not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    if "PRETRAINED_WEIGHTS" in cfg.MODEL.BACKBONE:
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
    cfg.freeze()

    model = WiLoR.load_from_checkpoint(str(checkpoint), strict=False, cfg=cfg, init_renderer=False)
    if fast:
        torch.set_float32_matmul_precision("high")
        model = model.half()
        model.backbone.skip_blocks = True
    model = model.to(device)
    model.eval()
    return model, cfg


def append_extra_site_packages(extra_site_packages: str | None) -> None:
    if extra_site_packages and extra_site_packages not in sys.path:
        sys.path.append(extra_site_packages)


def ensure_manotorch(extra_site_packages: str | None) -> None:
    append_extra_site_packages(extra_site_packages)
    try:
        import manotorch  # noqa: F401

        return
    except ImportError:
        pass
    raise ImportError(
        "MANOEnDecoder requires manotorch. Install it in this env or pass "
        "--manotorch-site-packages /path/to/env/lib/pythonX.Y/site-packages."
    )


def image_path_for_frame(sample: dict[str, Any], image_root: Path, frame_idx: int) -> Path:
    meta = sample.get("meta", {})
    img_paths = meta.get("img_paths") if isinstance(meta, dict) else None
    if img_paths is not None:
        image_path = Path(str(img_paths[frame_idx]))
        if image_path.is_absolute():
            return image_path
        return image_root / image_path

    sequence_id = meta.get("sequence_id")
    if not sequence_id:
        raise KeyError("sample meta does not contain img_paths or sequence_id")
    timestamps = meta.get("raw_timestamp_ns")
    if timestamps is None:
        raise KeyError("sample meta does not contain raw_timestamp_ns")
    timestamp = int(to_tensor(timestamps, dtype=torch.long)[frame_idx].item())
    return image_root / str(sequence_id) / "undistort_images" / "camera-rgb" / f"{timestamp}.png"


def xyxy_from_center_size(center_size: torch.Tensor) -> np.ndarray:
    cx, cy, size = [float(x) for x in center_size.tolist()]
    half = 0.5 * size
    return np.asarray([cx - half, cy - half, cx + half, cy + half], dtype=np.float32)


def sample_hand_valid_mask(sample: dict[str, Any], bbx_xys: torch.Tensor, length: int) -> torch.Tensor:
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
    if joint_mask_value is not None:
        joint_mask = to_tensor(joint_mask_value, dtype=torch.bool)
        if joint_mask.ndim == 4 and joint_mask.shape[0] == 1:
            joint_mask = joint_mask[0]
        if joint_mask.ndim != 3 or joint_mask.shape[-1] != 21:
            raise ValueError(f"Expected joint_valid_mask shape (L,2,21), got {tuple(joint_mask.shape)}")
        mask = mask & joint_mask.all(dim=-1)
    return mask[:length].cpu()


def k_fullimg_sequence(sample: dict[str, Any], length: int) -> torch.Tensor:
    K_fullimg = to_tensor(sample["K_fullimg"])
    if K_fullimg.ndim == 2:
        return K_fullimg.unsqueeze(0).expand(length, -1, -1)
    if K_fullimg.ndim == 3:
        return K_fullimg[:length]
    raise ValueError(f"Unexpected K_fullimg shape {tuple(K_fullimg.shape)}")


def cam_crop_to_full_k(
    cam_bbox: torch.Tensor,
    box_center: torch.Tensor,
    box_size: torch.Tensor,
    K_fullimg: torch.Tensor,
) -> torch.Tensor:
    focal_length = K_fullimg[:, 0, 0]
    icx = K_fullimg[:, 0, 2]
    icy = K_fullimg[:, 1, 2]
    cx, cy, b = box_center[:, 0], box_center[:, 1], box_size
    bs = b * cam_bbox[:, 0] + 1e-9
    tz = 2.0 * focal_length / bs
    tx = (2.0 * (cx - icx) / bs) + cam_bbox[:, 1]
    ty = (2.0 * (cy - icy) / bs) + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


def cam_crop_to_full_wilor_demo(
    cam_bbox: torch.Tensor,
    box_center: torch.Tensor,
    box_size: torch.Tensor,
    img_size: torch.Tensor,
    focal_length: torch.Tensor,
) -> torch.Tensor:
    img_w, img_h = img_size[:, 0], img_size[:, 1]
    cx, cy, b = box_center[:, 0], box_center[:, 1], box_size
    w_2, h_2 = img_w / 2.0, img_h / 2.0
    bs = b * cam_bbox[:, 0] + 1e-9
    tz = 2.0 * focal_length / bs
    tx = (2.0 * (cx - w_2) / bs) + cam_bbox[:, 1]
    ty = (2.0 * (cy - h_2) / bs) + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


def root_relative_points(points: torch.Tensor, roots: torch.Tensor) -> torch.Tensor:
    return points - roots[..., None, :]


def component_mean(values: torch.Tensor, mask: torch.Tensor) -> list[float] | None:
    selected = values[mask].float()
    if selected.numel() == 0:
        return None
    return [float(x) for x in selected.mean(dim=0)]


def fit_point_count(points: torch.Tensor, target_count: int) -> torch.Tensor:
    if points.shape[-2] == target_count:
        return points
    if points.shape[-2] > target_count:
        return points[..., :target_count, :]
    pad_shape = (*points.shape[:-2], target_count - points.shape[-2], points.shape[-1])
    padding = torch.full(pad_shape, float("nan"), dtype=points.dtype, device=points.device)
    return torch.cat([points, padding], dim=-2)


def flush_wilor_batch(
    *,
    model,
    model_cfg,
    batch_items: list[dict[str, Any]],
    batch_frame_indices: list[int],
    batch_k_fullimg: list[torch.Tensor],
    device: torch.device,
    camera_mode: str,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    if not batch_items:
        return {}, {}, {}, {}

    batch = recursive_to(default_collate(batch_items), device)
    K_batch = torch.stack(batch_k_fullimg).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        out = model(batch)

    right = batch["right"].float()
    multiplier = 2.0 * right - 1.0
    pred_cam = out["pred_cam"].detach().float().clone()
    pred_cam[:, 1] = multiplier * pred_cam[:, 1]

    box_center = batch["box_center"].float()
    box_size = batch["box_size"].float()
    if camera_mode == "true-k":
        cam_full = cam_crop_to_full_k(pred_cam, box_center, box_size, K_batch)
    elif camera_mode == "wilor-demo":
        img_size = batch["img_size"].float()
        scaled_focal_length = (
            float(model_cfg.EXTRA.FOCAL_LENGTH)
            / float(model_cfg.MODEL.IMAGE_SIZE)
            * img_size.amax(dim=1)
        )
        cam_full = cam_crop_to_full_wilor_demo(pred_cam, box_center, box_size, img_size, scaled_focal_length)
    else:
        raise ValueError(f"Unsupported camera_mode: {camera_mode}")

    verts = out["pred_vertices"].detach().float().clone()
    joints = out["pred_keypoints_3d"].detach().float().clone()
    verts[:, :, 0] = multiplier[:, None] * verts[:, :, 0]
    joints[:, :, 0] = multiplier[:, None] * joints[:, :, 0]
    verts = (verts + cam_full[:, None, :]).detach().cpu()
    joints = (joints + cam_full[:, None, :]).detach().cpu()
    cam_full = cam_full.detach().cpu()
    pred_cam = pred_cam.detach().cpu()

    pred_verts_by_frame: dict[int, torch.Tensor] = {}
    pred_joints_by_frame: dict[int, torch.Tensor] = {}
    pred_trans_by_frame: dict[int, torch.Tensor] = {}
    pred_cam_by_frame: dict[int, torch.Tensor] = {}
    for local_idx, frame_idx in enumerate(batch_frame_indices):
        pred_verts_by_frame[frame_idx] = verts[local_idx]
        pred_joints_by_frame[frame_idx] = joints[local_idx]
        pred_trans_by_frame[frame_idx] = cam_full[local_idx]
        pred_cam_by_frame[frame_idx] = pred_cam[local_idx]
    return pred_joints_by_frame, pred_verts_by_frame, pred_trans_by_frame, pred_cam_by_frame


def run_hand_batches(
    *,
    model,
    model_cfg,
    sample: dict[str, Any],
    image_root: Path,
    bbx_xys: torch.Tensor,
    hand_valid: torch.Tensor,
    K_fullimg: torch.Tensor,
    hand: str,
    hand_idx: int,
    device: torch.device,
    batch_size: int,
    rescale_factor: float,
    camera_mode: str,
    fp16: bool,
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[str, Any]]:
    from wilor.datasets.vitdet_dataset import ViTDetDataset

    pred_joints_by_frame: dict[int, torch.Tensor] = {}
    pred_verts_by_frame: dict[int, torch.Tensor] = {}
    pred_trans_by_frame: dict[int, torch.Tensor] = {}
    pred_cam_by_frame: dict[int, torch.Tensor] = {}

    valid_candidate_frames = 0
    missing_images = 0
    unreadable_images = 0
    num_batches = 0
    batch_items: list[dict[str, Any]] = []
    batch_frame_indices: list[int] = []
    batch_k_fullimg: list[torch.Tensor] = []
    right_value = np.asarray([1.0 if hand == "right" else 0.0], dtype=np.float32)

    def flush_pending() -> None:
        nonlocal batch_items, batch_frame_indices, batch_k_fullimg, num_batches
        if not batch_items:
            return
        joints, verts, trans, cam = flush_wilor_batch(
            model=model,
            model_cfg=model_cfg,
            batch_items=batch_items,
            batch_frame_indices=batch_frame_indices,
            batch_k_fullimg=batch_k_fullimg,
            device=device,
            camera_mode=camera_mode,
        )
        pred_joints_by_frame.update(joints)
        pred_verts_by_frame.update(verts)
        pred_trans_by_frame.update(trans)
        pred_cam_by_frame.update(cam)
        num_batches += 1
        batch_items = []
        batch_frame_indices = []
        batch_k_fullimg = []

    for frame_idx in range(hand_valid.shape[0]):
        if not bool(hand_valid[frame_idx, hand_idx]):
            continue
        if float(bbx_xys[frame_idx, hand_idx, 2]) <= 1.0:
            continue
        image_path = image_path_for_frame(sample, image_root, frame_idx)
        if not image_path.is_file():
            missing_images += 1
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            unreadable_images += 1
            continue

        valid_candidate_frames += 1
        box = xyxy_from_center_size(bbx_xys[frame_idx, hand_idx])[None, :]
        dataset = ViTDetDataset(
            model_cfg,
            image,
            box,
            right_value,
            rescale_factor=rescale_factor,
            fp16=fp16,
        )
        batch_items.append(dataset[0])
        batch_frame_indices.append(frame_idx)
        batch_k_fullimg.append(K_fullimg[frame_idx].float().cpu())
        if len(batch_items) >= batch_size:
            flush_pending()

    flush_pending()
    return {
        "joints": pred_joints_by_frame,
        "verts": pred_verts_by_frame,
        "transl": pred_trans_by_frame,
        "pred_cam": pred_cam_by_frame,
    }, {
        "valid_candidate_frames": valid_candidate_frames,
        "missing_images": missing_images,
        "unreadable_images": unreadable_images,
        "num_batches": num_batches,
        "num_inferred_frames": len(pred_joints_by_frame),
    }


def fill_prediction_tensors(
    *,
    gt_geom: dict[str, torch.Tensor],
    length: int,
    hands: list[str],
    per_hand_predictions: dict[str, dict[str, dict[int, torch.Tensor]]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    pred_joints = torch.full_like(gt_geom["joints"][:length], float("nan"))
    pred_verts = torch.full((length, 2, 778, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_transl = torch.full((length, 2, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_cam = torch.full((length, 2, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_mask = torch.zeros(length, 2, dtype=torch.bool)

    joint_count = pred_joints.shape[-2]
    vert_count = pred_verts.shape[-2]
    for hand in hands:
        hand_idx = HAND_TO_INDEX[hand]
        values = per_hand_predictions.get(hand, {})
        for frame_idx, value in values.get("joints", {}).items():
            pred_joints[frame_idx, hand_idx] = fit_point_count(value, joint_count)
            pred_mask[frame_idx, hand_idx] = True
        for frame_idx, value in values.get("verts", {}).items():
            pred_verts[frame_idx, hand_idx] = fit_point_count(value, vert_count)
        for frame_idx, value in values.get("transl", {}).items():
            pred_transl[frame_idx, hand_idx] = value
        for frame_idx, value in values.get("pred_cam", {}).items():
            pred_cam[frame_idx, hand_idx] = value

    return {
        "joints": pred_joints,
        "verts": pred_verts,
        "transl": pred_transl,
        "pred_cam": pred_cam,
    }, pred_mask


def add_per_hand_metrics(
    *,
    metrics: dict[str, Any],
    hands: list[str],
    valid: torch.Tensor,
    hand_valid: torch.Tensor,
    pred: dict[str, torch.Tensor],
    gt_geom: dict[str, torch.Tensor],
    pred_joints_eval: torch.Tensor,
    gt_joints_eval: torch.Tensor,
    pred_root: torch.Tensor,
    gt_root: torch.Tensor,
    eval_dataset: str | None,
    eval_fps: float,
    eval_fps_source: str,
    has_mano_gt: bool,
    pred_joints_c0: torch.Tensor | None = None,
    gt_joints_c0: torch.Tensor | None = None,
) -> None:
    for hand in hands:
        hand_idx = HAND_TO_INDEX[hand]
        single_valid = torch.zeros_like(valid)
        single_valid[:, hand_idx] = valid[:, hand_idx]
        gt_count = int(hand_valid[:, hand_idx].sum().item())
        hand_metrics = metrics["per_hand"].setdefault(hand, {})
        hand_metrics.update(
            {
                "gt_valid_hand_frames": gt_count,
                "valid_hand_frames": int(single_valid.sum().item()),
                "coverage": float(single_valid.sum().item() / max(gt_count, 1)),
                **cam_metric_metadata(eval_dataset, eval_fps, eval_fps_source),
                **joint_metric_bundle(pred_joints_eval, gt_joints_eval, single_valid, eval_fps),
                "mpvpe_abs_mm": (
                    masked_mean_l2_mm(pred["verts"], gt_geom["verts"], single_valid)
                    if has_mano_gt
                    else None
                ),
                "mpvpe_root_relative_mm": (
                    masked_mean_l2_mm(
                        root_relative_points(pred["verts"], pred_root),
                        root_relative_points(gt_geom["verts"], gt_root),
                        single_valid,
                    )
                    if has_mano_gt
                    else None
                ),
                "root_transl_l2_mm": (
                    masked_mean_l2_mm(pred_root, gt_root, single_valid) if has_mano_gt else None
                ),
                "fullcam_t_vs_gt_root_l2_mm": (
                    masked_mean_l2_mm(pred["transl"], gt_root, single_valid) if has_mano_gt else None
                ),
            }
        )
        if pred_joints_c0 is not None and gt_joints_c0 is not None:
            hand_metrics.update(
                masked_world_mpjpe_metrics_mm(
                    pred_joints_c0,
                    gt_joints_c0,
                    single_valid,
                )
            )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    wilor_root = args.wilor_root.resolve()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")

    append_extra_site_packages(args.manotorch_site_packages)
    sample = load_eval_sample(args.sample_path)
    gt_sample_path = getattr(args, "gt_sample_path", None)
    if gt_sample_path is not None:
        sample = override_gt_from_sample(sample, Path(gt_sample_path))
    bbox_sample_path = getattr(args, "bbox_sample_path", None)
    if bbox_sample_path is not None:
        sample = override_bbox_from_sample(sample, Path(bbox_sample_path))
    eval_dataset, eval_fps, eval_fps_source = resolve_eval_fps(
        getattr(args, "dataset", None),
        getattr(args, "fps", None),
        args.sample_path,
    )
    corrected_left_gt = uses_hot3d_corrected_left_gt(sample, eval_dataset)
    bbx_all = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)
    full_length = min(int(sample.get("length", bbx_all.shape[0])), bbx_all.shape[0])
    hand_valid_all = sample_hand_valid_mask(sample, bbx_all, full_length)
    length = full_length if args.max_frames is None else min(full_length, int(args.max_frames))
    prepare_image_paths(
        sample,
        args.image_root,
        getattr(args, "frame_cache_dir", None),
        length=length,
    )
    bbx_xys = bbx_all[:length]
    hand_valid = hand_valid_all[:length]
    K_fullimg = k_fullimg_sequence(sample, full_length)[:length]

    ensure_manotorch(args.manotorch_site_packages)
    endecoder = getattr(args, "preloaded_endecoder", None)
    if endecoder is None:
        endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device)
        endecoder.eval()
    has_mano_gt = sample_has_mano_gt(sample)
    if has_mano_gt:
        gt_params = load_mano_params(sample["mano_params_c"], device)
        gt_geom = {
            key: value[:length]
            for key, value in geom_from_params(
                endecoder,
                gt_params,
                corrected_left=corrected_left_gt,
            ).items()
        }
    else:
        gt_geom = {"joints": direct_gt_joints(sample)[:length].detach().cpu()}

    model = getattr(args, "preloaded_model", None)
    model_cfg = getattr(args, "preloaded_model_cfg", None)
    if model is None or model_cfg is None:
        model, model_cfg = load_wilor_model(args.checkpoint.resolve(), wilor_root, device, fast=args.fast)
    hands = ["left", "right"] if args.hand == "both" else [args.hand]
    per_hand_predictions: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
    per_hand_stats: dict[str, Any] = {}
    for hand in hands:
        prediction, stats = run_hand_batches(
            model=model,
            model_cfg=model_cfg,
            sample=sample,
            image_root=args.image_root,
            bbx_xys=bbx_xys,
            hand_valid=hand_valid,
            K_fullimg=K_fullimg,
            hand=hand,
            hand_idx=HAND_TO_INDEX[hand],
            device=device,
            batch_size=args.batch_size,
            rescale_factor=args.rescale_factor,
            camera_mode=args.camera_mode,
            fp16=args.fast,
        )
        per_hand_predictions[hand] = prediction
        per_hand_stats[hand] = stats

    pred, pred_mask = fill_prediction_tensors(
        gt_geom=gt_geom,
        length=length,
        hands=hands,
        per_hand_predictions=per_hand_predictions,
    )
    selected_hand_valid = torch.zeros_like(hand_valid)
    for hand in hands:
        selected_hand_valid[:, HAND_TO_INDEX[hand]] = hand_valid[:, HAND_TO_INDEX[hand]]
    valid = selected_hand_valid & pred_mask
    protocol_valid = selected_hand_valid & torch.isfinite(bbx_xys).all(dim=-1) & (bbx_xys[..., 2] > 1.0)
    pred_joints_eval = canonicalize_mano21_joints(pred["joints"], pred["verts"])
    gt_joints_eval = (
        canonicalize_mano21_joints(gt_geom["joints"], gt_geom["verts"])
        if has_mano_gt
        else gt_geom["joints"]
    )
    gt_root = gt_joints_eval[..., 0, :]
    pred_root = pred_joints_eval[..., 0, :]
    transl_delta = pred["transl"] - gt_root
    metrics: dict[str, Any] = {
        "sample_path": str(args.sample_path),
        "bbox_sample_path": str(bbox_sample_path) if bbox_sample_path is not None else None,
        "gt_sample_path": str(gt_sample_path) if gt_sample_path is not None else None,
        "checkpoint": str(args.checkpoint),
        "wilor_root": str(wilor_root),
        "image_root": str(args.image_root),
        "device": str(device),
        "hand": args.hand,
        "gt_supervision": "mano" if has_mano_gt else "joints_3d_c",
        "gt_geometry_schema": gt_geometry_schema(sample, eval_dataset),
        "bbox_source": sample.get("meta", {}).get("bbox_source"),
        "frames": int(length),
        "camera_mode": args.camera_mode,
        "rescale_factor": float(args.rescale_factor),
        "batch_size": int(args.batch_size),
        "fast": bool(args.fast),
        "gt_valid_hand_frames": int(selected_hand_valid.sum().item()),
        "protocol_valid_hand_frames": int(protocol_valid.sum().item()),
        "valid_hand_frames": int(valid.sum().item()),
        "coverage": float((valid.sum() / selected_hand_valid.sum().clamp_min(1)).item()),
        "detector_coverage": float((protocol_valid.sum() / selected_hand_valid.sum().clamp_min(1)).item()),
        "prediction_coverage": float((valid.sum() / protocol_valid.sum().clamp_min(1)).item()),
        "per_hand": per_hand_stats,
        **cam_metric_metadata(eval_dataset, eval_fps, eval_fps_source),
        **joint_metric_bundle(pred_joints_eval, gt_joints_eval, valid, eval_fps),
        "mpvpe_abs_mm": masked_mean_l2_mm(pred["verts"], gt_geom["verts"], valid) if has_mano_gt else None,
        "mpvpe_root_relative_mm": (
            masked_mean_l2_mm(
                root_relative_points(pred["verts"], pred_root),
                root_relative_points(gt_geom["verts"], gt_root),
                valid,
            )
            if has_mano_gt
            else None
        ),
        "root_transl_l2_mm": masked_mean_l2_mm(pred_root, gt_root, valid) if has_mano_gt else None,
        "fullcam_t_vs_gt_root_l2_mm": (
            masked_mean_l2_mm(pred["transl"], gt_root, valid) if has_mano_gt else None
        ),
        "fullcam_t_minus_gt_root_mean_m": component_mean(transl_delta, valid) if has_mano_gt else None,
        "note": (
            "Uses sample/H5 GT bbx_xys crops and raw image paths. "
            "WiLoR left-hand output follows the official demo mirror path. "
            "camera_mode=true-k converts crop camera with sample['K_fullimg']; "
            "camera_mode=wilor-demo matches the official demo focal/image-center conversion. "
            "GT decoding follows package metadata; HOT3D v7 uses original betas with corrected left shapedirs. "
            "All joint metrics use MANO21 with the five shared SMPL-X/MANO fingertip vertices."
        ),
    }

    extrinsics_key = "T_w2c_raw" if "T_w2c_raw" in sample else "T_w2c" if "T_w2c" in sample else None
    pred_joints_c0 = None
    gt_joints_c0 = None
    if getattr(args, "eval_world", False):
        metrics.update(pseudo_world_metric_metadata(extrinsics_key))
        metrics["pseudo_world_available"] = extrinsics_key is not None
        if extrinsics_key is None:
            metrics.update(
                {
                    "w_mpjpe_mm": None,
                    "wa_mpjpe_mm": None,
                    "w_valid_hand_frames": 0,
                    "wa_valid_hand_frames": 0,
                }
            )
        else:
            t_w2c = sequence_extrinsics(sample[extrinsics_key], length, device)
            pred_joints_c0 = camera_points_to_first_camera(
                pred_joints_eval.to(device),
                t_w2c,
            )
            gt_joints_c0 = camera_points_to_first_camera(
                gt_joints_eval.to(device),
                t_w2c,
            )
            metrics.update(
                masked_world_mpjpe_metrics_mm(
                    pred_joints_c0,
                    gt_joints_c0,
                    valid,
                )
            )

    add_per_hand_metrics(
        metrics=metrics,
        hands=hands,
        valid=valid,
        hand_valid=hand_valid,
        pred=pred,
        gt_geom=gt_geom,
        pred_joints_eval=pred_joints_eval,
        gt_joints_eval=gt_joints_eval,
        pred_root=pred_root,
        gt_root=gt_root,
        eval_dataset=eval_dataset,
        eval_fps=eval_fps,
        eval_fps_source=eval_fps_source,
        has_mano_gt=has_mano_gt,
        pred_joints_c0=pred_joints_c0,
        gt_joints_c0=gt_joints_c0,
    )

    if args.out_prediction is not None:
        payload = {
            "pred_geom_c": {"joints": pred["joints"], "verts": pred["verts"]},
            "pred_transl_c": pred["transl"],
            "pred_cam": pred["pred_cam"],
            "valid": pred_mask,
            "source": "wilor_hot3d_sample",
            "hand": args.hand,
            "camera_mode": args.camera_mode,
        }
        args.out_prediction.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, args.out_prediction)
        metrics["prediction_path"] = str(args.out_prediction)

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate WiLoR on one HOT3D sample.pt using packaged GT boxes.")
    parser.add_argument("--sample-path", type=Path, required=True)
    parser.add_argument(
        "--bbox-sample-path",
        type=Path,
        help="Optional H5/PT whose bbx_xys overrides the sample bbox while retaining image metadata.",
    )
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-prediction", type=Path)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_HOT3D_IMAGE_ROOT)
    parser.add_argument("--frame-cache-dir", type=Path)
    parser.add_argument("--wilor-root", type=Path, default=DEFAULT_WILOR_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WILOR_ROOT / "pretrained_models" / "wilor_final.ckpt")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--manotorch-site-packages", default=os.environ.get("MANOTORCH_SITE_PACKAGES"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hand", choices=["right", "left", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rescale-factor", type=float, default=2.0)
    parser.add_argument("--camera-mode", choices=["true-k", "wilor-demo"], default="true-k")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--dataset", help="Dataset FPS key. Defaults to inference from the sample path.")
    parser.add_argument("--fps", type=float, help="Override the dataset FPS used by acceleration error.")
    parser.add_argument(
        "--eval-world",
        action="store_true",
        help="Also compute c0 pseudo-world HaWoR W/WA-MPJPE with Sim(3).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate(args)
    text = json.dumps(metrics, indent=2, sort_keys=True)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
