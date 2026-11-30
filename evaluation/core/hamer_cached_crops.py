from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder
from script.eval_metrics.model_metrics import masked_pa_mpjpe_mm


DEFAULT_HAMER_ROOT = ROOT_DIR / "thirdparty/hamer"
DEFAULT_HAMER_CKPT = DEFAULT_HAMER_ROOT / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
DEFAULT_RESCALE_BY_DATASET = {
    "hoi4d": 0.9,
    "taco": 0.6,
    "oakink1": 2.0,
    "oakink2": 2.0,
    "oakink2clip": 2.0,
    "hot3dclip": 2.0,
    "h2o": 2.0,
    "egodex": 2.0,
    "dexycb": 2.0,
}


def add_hamer_to_path(hamer_root: Path) -> None:
    root = str(hamer_root)
    if root not in sys.path:
        sys.path.insert(0, root)


def load_h5_array(group: h5py.Group, key: str) -> torch.Tensor:
    return torch.from_numpy(group[key][...]).float()


def normalize_dataset_name(dataset_name: str) -> str:
    return {
        "oi1": "oakink1",
        "oi2": "oakink2",
        "oi2clip": "oakink2clip",
        "hot3d": "hot3dclip",
    }.get(dataset_name, dataset_name)


def infer_dataset_name(h5_path: Path) -> str | None:
    known_names = set(DEFAULT_RESCALE_BY_DATASET)
    known_names.update({"oi1", "oi2", "oi2clip", "hot3d"})
    for part in reversed(h5_path.parts):
        normalized = normalize_dataset_name(part.lower())
        if normalized in known_names:
            return normalized
    return None


def get_rescale_factor(h5_path: Path, dataset: str, override: float | None) -> tuple[float, str]:
    if override is not None:
        return override, dataset

    resolved_dataset = infer_dataset_name(h5_path) if dataset == "auto" else normalize_dataset_name(dataset)
    if resolved_dataset is None:
        raise ValueError("Could not infer dataset name from path; pass --dataset or --rescale-factor.")
    if resolved_dataset not in DEFAULT_RESCALE_BY_DATASET:
        raise ValueError(f"No default rescale factor configured for dataset: {resolved_dataset}")
    return DEFAULT_RESCALE_BY_DATASET[resolved_dataset], resolved_dataset


def load_gt_geom(h5_path: Path, mano_assets_root: str, device: torch.device) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    with h5py.File(h5_path, "r") as f:
        mano_c = f["mano_params_c"]
        params = {
            "hand_pose": load_h5_array(mano_c, "pose").unsqueeze(0).to(device),
            "betas": load_h5_array(mano_c, "shape").unsqueeze(0).to(device),
            "global_orient": load_h5_array(mano_c, "global_orient").unsqueeze(0).to(device),
            "transl": load_h5_array(mano_c, "transl").unsqueeze(0).to(device),
        }
        if "mask/hand_valid_mask" in f:
            hand_valid = torch.from_numpy(f["mask/hand_valid_mask"][...]).bool()
        else:
            hand_valid = torch.ones(params["hand_pose"].shape[1:3], dtype=torch.bool)

    endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root).to(device)
    endecoder.eval()
    with torch.no_grad():
        geom = endecoder.mano_forward(**params)
    return {key: value[0].detach().cpu() for key, value in geom.items()}, hand_valid.cpu()


def iter_cached_hamer_items(h5_path: Path):
    with h5py.File(h5_path, "r") as f:
        if "hamer_meta" not in f:
            raise KeyError(f"{h5_path} has no hamer_meta group")
        hamer_meta = f["hamer_meta"]
        bbx_xys = f["bbx_xys"][...] if "bbx_xys" in f else None
        K_fullimg = f["K_fullimg"][...] if "K_fullimg" in f else None
        for frame_key in sorted(hamer_meta.keys(), key=lambda x: int(x)):
            frame_group = hamer_meta[frame_key]
            frame_idx = int(frame_key)
            for hand_key in sorted(frame_group.keys(), key=lambda x: int(x)):
                hand_group = frame_group[hand_key]
                if "img" not in hand_group:
                    continue
                hand_idx = int(hand_key)
                raw_box_size = None
                if (
                    bbx_xys is not None
                    and frame_idx < bbx_xys.shape[0]
                    and hand_idx < bbx_xys.shape[1]
                    and float(bbx_xys[frame_idx, hand_idx, 2]) > 0.0
                ):
                    raw_box_size = torch.tensor(float(bbx_xys[frame_idx, hand_idx, 2]), dtype=torch.float32)
                if K_fullimg is None:
                    K_item = torch.tensor(
                        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        dtype=torch.float32,
                    )
                elif K_fullimg.ndim == 2:
                    K_item = torch.from_numpy(K_fullimg).float()
                else:
                    K_item = torch.from_numpy(K_fullimg[frame_idx]).float()
                yield {
                    "frame_idx": frame_idx,
                    "hand_idx": hand_idx,
                    "img": torch.from_numpy(hand_group["img"][...]).float(),
                    "box_center": torch.from_numpy(hand_group["box_center"][...]).float(),
                    "box_size": torch.tensor(float(hand_group["box_size"][()])) if "box_size" in hand_group else None,
                    "raw_box_size": raw_box_size,
                    "K_fullimg": K_item,
                    "img_size": torch.from_numpy(hand_group["img_size"][...]).float(),
                    "right": torch.tensor(1.0 if hand_idx == 1 else 0.0, dtype=torch.float32),
                }


def expand_square_box_to_hamer_aspect(raw_size: torch.Tensor, rescale_factor: float, bbox_shape: Any) -> torch.Tensor:
    width = raw_size.float() * float(rescale_factor)
    height = raw_size.float() * float(rescale_factor)
    if bbox_shape is not None:
        width_target, height_target = [float(x) for x in bbox_shape]
        if float(height / width) < height_target / width_target:
            height = torch.maximum(width * (height_target / width_target), height)
        else:
            width = torch.maximum(height * (width_target / height_target), width)
    return torch.maximum(width, height)


def infer_box_size(item: dict[str, Any], rescale_factor: float, bbox_shape: Any) -> torch.Tensor:
    if item["box_size"] is not None:
        return item["box_size"].float()
    if item["raw_box_size"] is None:
        raise KeyError("hamer_meta item has no box_size and H5 has no valid matching bbx_xys entry.")
    return expand_square_box_to_hamer_aspect(item["raw_box_size"], rescale_factor, bbox_shape)


def stack_batch(
    items: list[dict[str, Any]],
    device: torch.device,
    rescale_factor: float,
    bbox_shape: Any,
) -> dict[str, torch.Tensor]:
    return {
        "img": torch.stack([item["img"] for item in items]).to(device),
        "box_center": torch.stack([item["box_center"] for item in items]).to(device),
        "box_size": torch.stack([infer_box_size(item, rescale_factor, bbox_shape) for item in items]).to(device),
        "K_fullimg": torch.stack([item["K_fullimg"] for item in items]).to(device),
        "img_size": torch.stack([item["img_size"] for item in items]).to(device),
        "right": torch.stack([item["right"] for item in items]).to(device),
    }


def masked_mean_l2_mm(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> float | None:
    err = torch.linalg.norm(pred.float() - gt.float(), dim=-1) * 1000.0
    while mask.ndim < err.ndim:
        mask = mask.unsqueeze(-1)
    selected = err[mask.expand_as(err) & torch.isfinite(err)]
    if selected.numel() == 0:
        return None
    return float(selected.mean().item())


def root_relative_points(points: torch.Tensor, roots: torch.Tensor) -> torch.Tensor:
    while roots.ndim < points.ndim:
        roots = roots.unsqueeze(-2)
    return points - roots


def masked_component_mean(values: torch.Tensor, mask: torch.Tensor) -> list[float] | None:
    while mask.ndim < values.ndim - 1:
        mask = mask.unsqueeze(-1)
    selected = values[mask].float()
    if selected.numel() == 0:
        return None
    return [float(x) for x in selected.mean(dim=0)]


def cam_crop_to_full(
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
    tz = 2 * focal_length / bs
    tx = (2 * (cx - icx) / bs) + cam_bbox[:, 1]
    ty = (2 * (cy - icy) / bs) + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    hamer_root = args.hamer_root.resolve()
    add_hamer_to_path(hamer_root)

    import hamer.configs as hamer_configs

    hamer_configs.CACHE_DIR_HAMER = str(hamer_root / "_DATA")
    from hamer.models import load_hamer

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, model_cfg = load_hamer(str(args.checkpoint))
    model = model.to(device)
    model.eval()
    rescale_factor, dataset_name = get_rescale_factor(args.h5_path, args.dataset, args.rescale_factor)
    bbox_shape = model_cfg.MODEL.get("BBOX_SHAPE", None)

    gt_geom, hand_valid = load_gt_geom(args.h5_path, args.mano_assets_root, device)
    F, H = hand_valid.shape
    pred_verts = torch.full_like(gt_geom["verts"], float("nan"))
    pred_joints = torch.full_like(gt_geom["joints"], float("nan"))
    pred_transl = torch.full((F, H, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_mask = torch.zeros(F, H, dtype=torch.bool)

    items = list(iter_cached_hamer_items(args.h5_path))
    if not items:
        raise RuntimeError(f"No cached hamer crops found in {args.h5_path}")

    for start in range(0, len(items), args.batch_size):
        batch_items = items[start : start + args.batch_size]
        batch = stack_batch(batch_items, device, rescale_factor, bbox_shape)
        with torch.no_grad():
            out = model({"img": batch["img"]})

        pred_cam = out["pred_cam"].clone()
        multiplier = 2.0 * batch["right"] - 1.0
        pred_cam[:, 1] = multiplier * pred_cam[:, 1]
        pred_cam_t_full = cam_crop_to_full(
            pred_cam,
            batch["box_center"].float(),
            batch["box_size"].float(),
            batch["K_fullimg"].float(),
        ).detach().cpu()

        verts = out["pred_vertices"].detach().cpu()
        joints = out["pred_keypoints_3d"].detach().cpu()
        side_multiplier = multiplier.detach().cpu()
        verts[:, :, 0] = side_multiplier[:, None] * verts[:, :, 0]
        joints[:, :, 0] = side_multiplier[:, None] * joints[:, :, 0]
        verts = verts + pred_cam_t_full[:, None, :]
        joints = joints + pred_cam_t_full[:, None, :]

        for local_idx, item in enumerate(batch_items):
            frame_idx = int(item["frame_idx"])
            hand_idx = int(item["hand_idx"])
            if frame_idx >= F or hand_idx >= H:
                continue
            pred_verts[frame_idx, hand_idx] = verts[local_idx]
            pred_joints[frame_idx, hand_idx] = joints[local_idx]
            pred_transl[frame_idx, hand_idx] = pred_cam_t_full[local_idx]
            pred_mask[frame_idx, hand_idx] = True

    valid = hand_valid & pred_mask
    gt_root = gt_geom["joints"][..., 0, :]
    pred_root = pred_joints[..., 0, :]
    transl_delta = pred_transl - gt_root
    metrics = {
        "h5_path": str(args.h5_path),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "dataset": dataset_name,
        "rescale_factor": float(rescale_factor),
        "bbox_shape": list(bbox_shape) if bbox_shape is not None else None,
        "num_cached_crops": len(items),
        "valid_hand_frames": int(valid.sum().item()),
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
        "pa_mpjpe_mm": masked_pa_mpjpe_mm(pred_joints, gt_geom["joints"], valid),
        "root_transl_l2_mm": masked_mean_l2_mm(pred_root, gt_root, valid),
        "fullcam_t_vs_gt_root_l2_mm": masked_mean_l2_mm(pred_transl, gt_root, valid),
        "fullcam_t_minus_gt_root_mean_m": masked_component_mean(transl_delta, valid),
        "note": "MPJPE assumes HaMeR and local MANO joint ordering match; MPVPE is the safer cross-implementation metric.",
    }
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate HaMeR on cached HDF5 hamer_meta crops.")
    parser.add_argument("--h5-path", type=Path, required=True)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HAMER_CKPT)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dataset", default="auto")
    parser.add_argument("--rescale-factor", type=float)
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
