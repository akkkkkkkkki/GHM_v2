from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import load_pt  # noqa: E402
from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.hamer_cached_crops import (  # noqa: E402
    DEFAULT_HAMER_CKPT,
    DEFAULT_HAMER_ROOT,
    add_hamer_to_path,
    cam_crop_to_full,
    masked_component_mean,
    masked_mean_l2_mm,
    root_relative_points,
)


DEFAULT_HOT3D_IMAGE_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed")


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


def normalize_hand_mask(sample: dict[str, Any], bbx_xys: torch.Tensor, length: int) -> torch.Tensor:
    mask_value = None
    if isinstance(sample.get("mask"), dict):
        mask_value = sample["mask"].get("hand_valid_mask")
    if mask_value is None:
        mask = bbx_xys[..., 2] > 0
    else:
        mask = to_tensor(mask_value, dtype=torch.bool)
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]
        if mask.ndim != 2:
            raise ValueError(f"Expected hand_valid_mask shape (L,2), got {tuple(mask.shape)}")
        mask = mask & (bbx_xys[..., 2] > 0)
    return mask[:length].cpu()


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


def load_gt_geom(sample: dict[str, Any], mano_assets_root: str, device: torch.device) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    params_raw = sample["mano_params_c"]
    params = {
        "hand_pose": batch_sequence_tensor(params_raw.get("hand_pose", params_raw.get("pose")), 3, device),
        "betas": batch_sequence_tensor(params_raw.get("betas", params_raw.get("shape")), 3, device),
        "global_orient": batch_sequence_tensor(params_raw["global_orient"], 3, device),
        "transl": batch_sequence_tensor(params_raw["transl"], 3, device),
    }
    bbx_xys = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)
    length = min(int(sample.get("length", bbx_xys.shape[0])), bbx_xys.shape[0])
    hand_valid = normalize_hand_mask(sample, bbx_xys, length)

    endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root).to(device)
    endecoder.eval()
    with torch.no_grad():
        geom = endecoder.mano_forward(**params)
    return {key: value[0, :length].detach().cpu() for key, value in geom.items()}, hand_valid


def image_path_for_frame(sample: dict[str, Any], image_root: Path, frame_idx: int) -> Path:
    meta = sample.get("meta", {})
    sequence_id = meta.get("sequence_id")
    if not sequence_id:
        raise KeyError("sample meta does not contain sequence_id")
    timestamps = meta.get("raw_timestamp_ns")
    if timestamps is None:
        raise KeyError("sample meta does not contain raw_timestamp_ns")
    timestamp = int(to_tensor(timestamps, dtype=torch.long)[frame_idx].item())
    return image_root / str(sequence_id) / "undistort_images" / "camera-rgb" / f"{timestamp}.png"


def xyxy_from_center_size(center_size: torch.Tensor) -> np.ndarray:
    cx, cy, size = [float(x) for x in center_size.tolist()]
    half = 0.5 * size
    return np.asarray([cx - half, cy - half, cx + half, cy + half], dtype=np.float32)


def recursive_to(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: recursive_to(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [recursive_to(v, device) for v in value]
    return value


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    hamer_root = args.hamer_root.resolve()
    add_hamer_to_path(hamer_root)

    import hamer.configs as hamer_configs

    hamer_configs.CACHE_DIR_HAMER = str(hamer_root / "_DATA")
    datasets_pkg = types.ModuleType("hamer.datasets")
    datasets_pkg.__path__ = [str(hamer_root / "hamer" / "datasets")]
    sys.modules.setdefault("hamer.datasets", datasets_pkg)
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.models import load_hamer

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, model_cfg = load_hamer(str(args.checkpoint))
    model = model.to(device)
    model.eval()

    sample = load_pt(args.sample_path)
    gt_geom, hand_valid = load_gt_geom(sample, args.mano_assets_root, device)
    F, H = hand_valid.shape
    bbx_xys = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)[:F]
    K_fullimg = to_tensor(sample["K_fullimg"])
    if K_fullimg.ndim == 2:
        K_fullimg = K_fullimg.unsqueeze(0).expand(F, -1, -1)
    elif K_fullimg.ndim == 3:
        K_fullimg = K_fullimg[:F]
    else:
        raise ValueError(f"Unexpected K_fullimg shape {tuple(K_fullimg.shape)}")

    pred_verts = torch.full_like(gt_geom["verts"], float("nan"))
    pred_joints = torch.full_like(gt_geom["joints"], float("nan"))
    pred_transl = torch.full((F, H, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_mask = torch.zeros(F, H, dtype=torch.bool)
    image_missing = 0
    num_crops = 0

    for frame_idx in range(F):
        img_path = image_path_for_frame(sample, args.image_root, frame_idx)
        img_cv2 = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_cv2 is None:
            image_missing += 1
            continue

        boxes = []
        right = []
        hand_indices = []
        for hand_idx in range(H):
            if not bool(hand_valid[frame_idx, hand_idx]):
                continue
            if float(bbx_xys[frame_idx, hand_idx, 2]) <= 1.0:
                continue
            boxes.append(xyxy_from_center_size(bbx_xys[frame_idx, hand_idx]))
            right.append(1.0 if hand_idx == 1 else 0.0)
            hand_indices.append(hand_idx)
        if not boxes:
            continue

        dataset = ViTDetDataset(
            model_cfg,
            img_cv2,
            np.stack(boxes, axis=0),
            np.asarray(right, dtype=np.float32),
            rescale_factor=args.rescale_factor,
        )
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        batch_offset = 0
        for batch in dataloader:
            batch_size = int(batch["img"].shape[0])
            batch = recursive_to(batch, device)
            with torch.no_grad():
                out = model(batch)

            pred_cam = out["pred_cam"].clone()
            multiplier = 2.0 * batch["right"] - 1.0
            pred_cam[:, 1] = multiplier * pred_cam[:, 1]
            K_batch = K_fullimg[frame_idx].unsqueeze(0).expand(batch_size, -1, -1).to(device)
            pred_cam_t_full = cam_crop_to_full(
                pred_cam,
                batch["box_center"].float(),
                batch["box_size"].float(),
                K_batch.float(),
            ).detach().cpu()

            verts = out["pred_vertices"].detach().cpu()
            joints = out["pred_keypoints_3d"].detach().cpu()
            side_multiplier = multiplier.detach().cpu()
            verts[:, :, 0] = side_multiplier[:, None] * verts[:, :, 0]
            joints[:, :, 0] = side_multiplier[:, None] * joints[:, :, 0]
            verts = verts + pred_cam_t_full[:, None, :]
            joints = joints + pred_cam_t_full[:, None, :]

            for local_idx in range(batch_size):
                hand_idx = hand_indices[batch_offset + local_idx]
                pred_verts[frame_idx, hand_idx] = verts[local_idx]
                pred_joints[frame_idx, hand_idx] = joints[local_idx]
                pred_transl[frame_idx, hand_idx] = pred_cam_t_full[local_idx]
                pred_mask[frame_idx, hand_idx] = True
                num_crops += 1
            batch_offset += batch_size

    valid = hand_valid & pred_mask
    gt_root = gt_geom["joints"][..., 0, :]
    pred_root = pred_joints[..., 0, :]
    transl_delta = pred_transl - gt_root
    return {
        "sample_path": str(args.sample_path),
        "checkpoint": str(args.checkpoint),
        "image_root": str(args.image_root),
        "device": str(device),
        "rescale_factor": float(args.rescale_factor),
        "num_crops": int(num_crops),
        "image_missing": int(image_missing),
        "valid_hand_frames": int(valid.sum().item()),
        "gt_valid_hand_frames": int(hand_valid.sum().item()),
        "coverage": float((valid.sum() / hand_valid.sum().clamp_min(1)).item()),
        "mpvpe_abs_mm": masked_mean_l2_mm(pred_verts, gt_geom["verts"], valid),
        "mpvpe_root_relative_mm": masked_mean_l2_mm(
            root_relative_points(pred_verts, pred_root),
            root_relative_points(gt_geom["verts"], gt_root),
            valid,
        ),
        "mpjpe_abs_mm": masked_mean_l2_mm(pred_joints, gt_geom["joints"], valid),
        "mpjpe_root_relative_mm": masked_mean_l2_mm(
            root_relative_points(pred_joints, pred_root),
            root_relative_points(gt_geom["joints"], gt_root),
            valid,
        ),
        "root_transl_l2_mm": masked_mean_l2_mm(pred_root, gt_root, valid),
        "fullcam_t_vs_gt_root_l2_mm": masked_mean_l2_mm(pred_transl, gt_root, valid),
        "fullcam_t_minus_gt_root_mean_m": masked_component_mean(transl_delta, valid),
        "note": "Uses HOT3D GT bbx_xys crops and true K_fullimg; MPVPE is safer than cross-implementation MPJPE.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate HaMeR on HOT3D processed images using sample GT boxes.")
    parser.add_argument("--sample-path", type=Path, required=True)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_HOT3D_IMAGE_ROOT)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HAMER_CKPT)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rescale-factor", type=float, default=2.0)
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
