from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import cv2

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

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
from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from model.utils.rotation_conversions import matrix_to_axis_angle  # noqa: E402


DEFAULT_HAWOR_ROOT = ROOT_DIR / "thirdparty/HaWoR"
DEFAULT_HOT3D_IMAGE_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed")
HAND_TO_INDEX = {"left": 0, "right": 1}
HAWOR_PREDICTION_GEOMETRY_SCHEMA = "hawor_native_left_corrected_shapedirs_v1"


def corrected_hawor_left_mano_layer(endecoder: MANOEnDecoder):
    """Return a cached left MANO layer matching HaWoR's official decoder."""
    mano_layer = getattr(endecoder, "_hawor_corrected_left_mano_layer", None)
    if mano_layer is None:
        mano_layer = copy.deepcopy(endecoder.mano_layer_left)
        with torch.no_grad():
            mano_layer.th_shapedirs[:, 0, :] *= -1
        mano_layer.eval()
        endecoder._hawor_corrected_left_mano_layer = mano_layer
    return mano_layer


def add_hawor_to_path(hawor_root: Path) -> None:
    root = str(hawor_root)
    if root not in sys.path:
        sys.path.insert(0, root)


def load_hawor_model(checkpoint: Path, hawor_root: Path, device: torch.device):
    add_hawor_to_path(hawor_root)
    from hawor.configs import get_config
    from lib.models.hawor import HAWOR

    config_path = checkpoint.parent.parent / "model_config.yaml"
    cfg = get_config(str(config_path), update_cachedir=False)
    cfg.defrost()
    cfg.MANO.MODEL_PATH = str(hawor_root / "_DATA" / "data" / "mano")
    cfg.MANO.MEAN_PARAMS = str(hawor_root / "_DATA" / "data" / "mano_mean_params.npz")
    if cfg.MODEL.BACKBONE.TYPE == "vit" and "BBOX_SHAPE" not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.freeze()

    # PyTorch 2.6 changed torch.load's default to weights_only=True.  This
    # released, local HaWoR Lightning checkpoint also stores its OmegaConf
    # hyperparameters, so Lightning must deserialize the full trusted file.
    model = HAWOR.load_from_checkpoint(
        str(checkpoint), strict=False, cfg=cfg, weights_only=False
    )
    model = model.to(device)
    model.eval()
    return model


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


def xyxy_conf_from_center_size(center_size: torch.Tensor) -> np.ndarray:
    cx, cy, size = [float(x) for x in center_size.tolist()]
    half = 0.5 * size
    return np.asarray([cx - half, cy - half, cx + half, cy + half, 1.0], dtype=np.float32)


def split_consecutive(indices: list[int], min_len: int) -> list[list[int]]:
    if not indices:
        return []
    chunks: list[list[int]] = []
    current = [indices[0]]
    for index in indices[1:]:
        if index == current[-1] + 1:
            current.append(index)
        else:
            if len(current) >= min_len:
                chunks.append(current)
            current = [index]
    if len(current) >= min_len:
        chunks.append(current)
    return chunks


def root_relative_points(points: torch.Tensor, roots: torch.Tensor) -> torch.Tensor:
    return points - roots[..., None, :]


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


def run_hand_chunks(
    *,
    model,
    endecoder: MANOEnDecoder,
    sample: dict[str, Any],
    image_root: Path,
    bbx_xys: torch.Tensor,
    hand_valid: torch.Tensor,
    hand: str,
    hand_idx: int,
    device: torch.device,
    min_chunk_len: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    valid_frames = []
    missing_images = 0
    unreadable_images = 0
    for frame_idx in range(hand_valid.shape[0]):
        if not bool(hand_valid[frame_idx, hand_idx]):
            continue
        if float(bbx_xys[frame_idx, hand_idx, 2]) <= 1.0:
            continue
        image_path = image_path_for_frame(sample, image_root, frame_idx)
        if not image_path.is_file():
            missing_images += 1
            continue
        # TrackDatasetEval dereferences cv2.imread(...) directly.  HOT3D can
        # contain a path that exists but whose image is truncated/unreadable;
        # filter it here so one bad PNG does not abort the entire GPU shard.
        probe = cv2.imread(str(image_path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if probe is None:
            unreadable_images += 1
            continue
        valid_frames.append(frame_idx)

    chunks = split_consecutive(valid_frames, min_chunk_len)
    if not chunks:
        return {}, {
            "valid_candidate_frames": len(valid_frames),
            "missing_images": missing_images,
            "unreadable_images": unreadable_images,
            "num_chunks": 0,
            "num_inferred_frames": 0,
        }

    K = to_tensor(sample["K_fullimg"]).float()
    if K.ndim == 3:
        K0 = K[0]
    elif K.ndim == 2:
        K0 = K
    else:
        raise ValueError(f"Unexpected K_fullimg shape {tuple(K.shape)}")
    focal = float(K0[0, 0].item())
    image_center = [float(K0[0, 2].item()), float(K0[1, 2].item())]
    pred_joints_by_frame: dict[int, torch.Tensor] = {}
    pred_verts_by_frame: dict[int, torch.Tensor] = {}
    pred_trans_by_frame: dict[int, torch.Tensor] = {}
    pred_cam_by_frame: dict[int, torch.Tensor] = {}
    pred_root_by_frame: dict[int, torch.Tensor] = {}
    pred_pose_by_frame: dict[int, torch.Tensor] = {}
    pred_shape_by_frame: dict[int, torch.Tensor] = {}
    do_flip = hand == "left"

    for chunk in chunks:
        imgfiles = [str(image_path_for_frame(sample, image_root, frame_idx)) for frame_idx in chunk]
        boxes = np.stack([xyxy_conf_from_center_size(bbx_xys[frame_idx, hand_idx]) for frame_idx in chunk], axis=0)
        with torch.no_grad():
            results = model.inference(
                imgfiles,
                boxes,
                img_focal=focal,
                img_center=image_center,
                device=str(device),
                do_flip=do_flip,
            )
            joints, verts = hawor_results_to_geometry(
                results=results,
                hand=hand,
                endecoder=endecoder,
                device=device,
            )
            root, hand_pose, shape, _ = hawor_results_to_mano(
                results=results,
                hand=hand,
                device=device,
            )

        for local_idx, frame_idx in enumerate(chunk):
            pred_joints_by_frame[frame_idx] = joints[local_idx]
            pred_verts_by_frame[frame_idx] = verts[local_idx]
            pred_trans_by_frame[frame_idx] = results["pred_trans"][local_idx, 0].detach().cpu()
            pred_cam_by_frame[frame_idx] = results["pred_cam"][local_idx].detach().cpu()
            pred_root_by_frame[frame_idx] = root[local_idx].detach().cpu()
            pred_pose_by_frame[frame_idx] = hand_pose[local_idx].detach().cpu()
            pred_shape_by_frame[frame_idx] = shape[local_idx].detach().cpu()

    return {
        "joints": pred_joints_by_frame,
        "verts": pred_verts_by_frame,
        "transl": pred_trans_by_frame,
        "pred_cam": pred_cam_by_frame,
        "global_orient": pred_root_by_frame,
        "hand_pose": pred_pose_by_frame,
        "betas": pred_shape_by_frame,
    }, {
        "valid_candidate_frames": len(valid_frames),
        "missing_images": missing_images,
        "unreadable_images": unreadable_images,
        "num_chunks": len(chunks),
        "num_inferred_frames": sum(len(chunk) for chunk in chunks),
    }


def hawor_results_to_geometry(
    *,
    results: dict[str, torch.Tensor],
    hand: str,
    endecoder: MANOEnDecoder,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    hand_idx = HAND_TO_INDEX[hand]
    root, hand_pose, pred_shape, pred_trans = hawor_results_to_mano(
        results=results,
        hand=hand,
        device=device,
    )
    rotmat = results["pred_rotmat"].to(device)
    length = rotmat.shape[0]

    global_orient = torch.zeros(1, length, 2, 3, device=device, dtype=rotmat.dtype)
    pose = torch.zeros(1, length, 2, 45, device=device, dtype=rotmat.dtype)
    shape = torch.zeros(1, length, 2, 10, device=device, dtype=rotmat.dtype)
    transl = torch.zeros(1, length, 2, 3, device=device, dtype=rotmat.dtype)

    global_orient[0, :, hand_idx] = root
    pose[0, :, hand_idx] = hand_pose
    shape[0, :, hand_idx] = pred_shape
    transl[0, :, hand_idx] = pred_trans

    if hand == "left":
        # HaWoR predicts left hands by horizontally flipping the crop and then
        # decodes the mirrored pose/betas with a left MANO layer whose first
        # shape direction is corrected.  This is HaWoR's native prediction
        # convention; the evaluation GT convention is resolved independently
        # from the selected HOT3D package metadata.
        mano_layer = corrected_hawor_left_mano_layer(endecoder)
        pose_coeffs = torch.cat([root, hand_pose], dim=-1)
        mano_output = mano_layer(pose_coeffs, pred_shape)
        joints = mano_output.joints + pred_trans[:, None, :]
        verts = mano_output.verts + pred_trans[:, None, :]
        return joints.detach().cpu(), verts.detach().cpu()

    geom = endecoder.mano_forward(
        hand_pose=pose,
        betas=shape,
        global_orient=global_orient,
        transl=transl,
    )
    return (
        geom["joints"][0, :, hand_idx].detach().cpu(),
        geom["verts"][0, :, hand_idx].detach().cpu(),
    )


def hawor_results_to_mano(
    *,
    results: dict[str, torch.Tensor],
    hand: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rotmat = results["pred_rotmat"].to(device)
    root = matrix_to_axis_angle(rotmat[:, 0])
    hand_pose = matrix_to_axis_angle(
        rotmat[:, 1:].reshape(-1, 3, 3)
    ).reshape(rotmat.shape[0], 15, 3)
    if hand == "left":
        root[..., 1] *= -1
        root[..., 2] *= -1
        hand_pose[..., 1] *= -1
        hand_pose[..., 2] *= -1
    return (
        root,
        hand_pose.reshape(rotmat.shape[0], 45),
        results["pred_shape"].to(device),
        results["pred_trans"].to(device)[:, 0],
    )


def fill_prediction_tensors(
    *,
    gt_geom: dict[str, torch.Tensor],
    length: int,
    hands: list[str],
    per_hand_predictions: dict[str, dict[str, torch.Tensor]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    pred_joints = torch.full_like(gt_geom["joints"][:length], float("nan"))
    pred_verts = torch.full((length, 2, 778, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_transl = torch.full((length, 2, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_cam = torch.full((length, 2, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_global_orient = torch.full((length, 2, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_hand_pose = torch.full((length, 2, 45), dtype=torch.float32, fill_value=float("nan"))
    pred_betas = torch.full((length, 2, 10), dtype=torch.float32, fill_value=float("nan"))
    pred_mask = torch.zeros(length, 2, dtype=torch.bool)

    for hand in hands:
        hand_idx = HAND_TO_INDEX[hand]
        values = per_hand_predictions.get(hand, {})
        for frame_idx, value in values.get("joints", {}).items():
            pred_joints[frame_idx, hand_idx] = value
            pred_mask[frame_idx, hand_idx] = True
        for frame_idx, value in values.get("verts", {}).items():
            pred_verts[frame_idx, hand_idx] = value
        for frame_idx, value in values.get("transl", {}).items():
            pred_transl[frame_idx, hand_idx] = value
        for frame_idx, value in values.get("pred_cam", {}).items():
            pred_cam[frame_idx, hand_idx] = value
        for frame_idx, value in values.get("global_orient", {}).items():
            pred_global_orient[frame_idx, hand_idx] = value
        for frame_idx, value in values.get("hand_pose", {}).items():
            pred_hand_pose[frame_idx, hand_idx] = value
        for frame_idx, value in values.get("betas", {}).items():
            pred_betas[frame_idx, hand_idx] = value

    return {
        "joints": pred_joints,
        "verts": pred_verts,
        "transl": pred_transl,
        "pred_cam": pred_cam,
        "global_orient": pred_global_orient,
        "hand_pose": pred_hand_pose,
        "betas": pred_betas,
    }, pred_mask


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")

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
    length = full_length
    if args.max_frames is not None:
        length = min(length, int(args.max_frames))
    prepare_image_paths(
        sample,
        args.image_root,
        getattr(args, "frame_cache_dir", None),
        length=length,
    )
    bbx_xys = bbx_all[:length]
    hand_valid = hand_valid_all[:length]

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
    if model is None:
        model = load_hawor_model(args.checkpoint.resolve(), args.hawor_root.resolve(), device)
    hands = ["left", "right"] if args.hand == "both" else [args.hand]
    per_hand_predictions: dict[str, dict[str, torch.Tensor]] = {}
    per_hand_stats: dict[str, Any] = {}
    for hand in hands:
        prediction, stats = run_hand_chunks(
            model=model,
            endecoder=endecoder,
            sample=sample,
            image_root=args.image_root,
            bbx_xys=bbx_xys,
            hand_valid=hand_valid,
            hand=hand,
            hand_idx=HAND_TO_INDEX[hand],
            device=device,
            min_chunk_len=args.min_chunk_len,
        )
        per_hand_predictions[hand] = prediction
        per_hand_stats[hand] = stats

    pred, pred_mask = fill_prediction_tensors(
        gt_geom=gt_geom,
        length=length,
        hands=hands,
        per_hand_predictions=per_hand_predictions,
    )
    valid = hand_valid & pred_mask
    protocol_valid = hand_valid & torch.isfinite(bbx_xys).all(dim=-1) & (bbx_xys[..., 2] > 1.0)
    pred_joints_eval = canonicalize_mano21_joints(pred["joints"], pred["verts"])
    gt_joints_eval = (
        canonicalize_mano21_joints(gt_geom["joints"], gt_geom["verts"])
        if has_mano_gt
        else gt_geom["joints"]
    )
    gt_root = gt_joints_eval[..., 0, :]
    pred_root = pred_joints_eval[..., 0, :]
    metrics: dict[str, Any] = {
        "sample_path": str(args.sample_path),
        "bbox_sample_path": str(bbox_sample_path) if bbox_sample_path is not None else None,
        "gt_sample_path": str(gt_sample_path) if gt_sample_path is not None else None,
        "checkpoint": str(args.checkpoint),
        "hawor_root": str(args.hawor_root),
        "image_root": str(args.image_root),
        "device": str(device),
        "hand": args.hand,
        "prediction_geometry_schema": HAWOR_PREDICTION_GEOMETRY_SCHEMA,
        "gt_supervision": "mano" if has_mano_gt else "joints_3d_c",
        "gt_geometry_schema": gt_geometry_schema(sample, eval_dataset),
        "bbox_source": sample.get("meta", {}).get("bbox_source"),
        "frames": int(length),
        "gt_valid_hand_frames": int(hand_valid[:, [HAND_TO_INDEX[h] for h in hands]].sum().item()),
        "protocol_valid_hand_frames": int(protocol_valid[:, [HAND_TO_INDEX[h] for h in hands]].sum().item()),
        "valid_hand_frames": int(valid.sum().item()),
        "coverage": float((valid.sum() / hand_valid[:, [HAND_TO_INDEX[h] for h in hands]].sum().clamp_min(1)).item()),
        "detector_coverage": float((protocol_valid.sum() / hand_valid.sum().clamp_min(1)).item()),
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
        "note": (
            "Uses bbx_xys, K_fullimg, and raw image paths from our packaged sample.pt/H5. "
            "Metric selection uses the raw sample['mask']['hand_valid_mask']; bbox validity only controls whether inference can run. "
            "HaWoR official HOT3D eval is right-hand-only; left/both here use the same mirrored crop "
            "and axis-angle unflip path that HaWoR uses before corrected-left MANO rendering. "
            "GT decoding follows package metadata; HOT3D v7 uses original betas with corrected left shapedirs. "
            "All joint metrics use MANO21 with the five shared SMPL-X/MANO fingertip vertices."
        ),
    }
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

    extrinsics_key = "T_w2c_raw" if "T_w2c_raw" in sample else "T_w2c" if "T_w2c" in sample else None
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
            for hand in hands:
                hand_idx = HAND_TO_INDEX[hand]
                single_valid = torch.zeros_like(valid)
                single_valid[:, hand_idx] = valid[:, hand_idx]
                metrics["per_hand"][hand].update(
                    masked_world_mpjpe_metrics_mm(
                        pred_joints_c0,
                        gt_joints_c0,
                        single_valid,
                    )
                )

    if args.out_prediction is not None:
        payload = {
            "pred_geom_c": {"joints": pred["joints"], "verts": pred["verts"]},
            "pred_transl_c": pred["transl"],
            "pred_mano_params_c": {
                "global_orient": pred["global_orient"],
                "hand_pose": pred["hand_pose"],
                "betas": pred["betas"],
                "transl": pred["transl"],
            },
            "pred_cam": pred["pred_cam"],
            "valid": pred_mask,
            "source": "hawor_hot3d_sample",
            "hand": args.hand,
        }
        args.out_prediction.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, args.out_prediction)
        metrics["prediction_path"] = str(args.out_prediction)

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate HaWoR on one HOT3D sample.pt using packaged crops.")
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
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HAWOR_ROOT / "weights" / "hawor" / "checkpoints" / "hawor.ckpt")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hand", choices=["right", "left", "both"], default="right")
    parser.add_argument("--min-chunk-len", type=int, default=16)
    parser.add_argument("--max-frames", type=int)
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
