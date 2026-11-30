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

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.hamer_cached_crops import (  # noqa: E402
    DEFAULT_HAMER_CKPT,
    DEFAULT_HAMER_ROOT,
    add_hamer_to_path,
    cam_crop_to_full,
    expand_square_box_to_hamer_aspect,
    masked_component_mean,
    masked_mean_l2_mm,
    root_relative_points,
)
from script.eval_metrics.model_metrics import (  # noqa: E402
    camera_points_to_first_camera,
    direct_gt_joints,
    geom_from_params,
    joint_metric_bundle,
    load_mano_params,
    masked_world_mpjpe_metrics_mm,
    pseudo_world_metric_metadata,
    sample_has_mano_gt,
    sequence_extrinsics,
)
from script.eval_metrics.cam_metrics import (  # noqa: E402
    cam_metric_metadata,
    canonicalize_mano21_joints,
    resolve_eval_fps,
)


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


def normalize_hand_mask(sample: dict[str, Any], bbx_xys: torch.Tensor, length: int) -> torch.Tensor:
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


def load_gt_geom(
    sample: dict[str, Any],
    mano_assets_root: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, bool]:
    bbx_xys = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)
    length = min(int(sample.get("length", bbx_xys.shape[0])), bbx_xys.shape[0])
    hand_valid = normalize_hand_mask(sample, bbx_xys, length)

    has_mano_gt = sample_has_mano_gt(sample)
    if not has_mano_gt:
        return {"joints": direct_gt_joints(sample)[:length]}, hand_valid, False

    params_raw = sample["mano_params_c"]
    params = {
        "hand_pose": batch_sequence_tensor(params_raw.get("hand_pose", params_raw.get("pose")), 3, device),
        "betas": batch_sequence_tensor(params_raw.get("betas", params_raw.get("shape")), 3, device),
        "global_orient": batch_sequence_tensor(params_raw["global_orient"], 3, device),
        "transl": batch_sequence_tensor(params_raw["transl"], 3, device),
    }

    endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root).to(device)
    endecoder.eval()
    with torch.no_grad():
        geom = endecoder.mano_forward(**params)
    return {key: value[0, :length].detach().cpu() for key, value in geom.items()}, hand_valid, True


def decode_token_out(model: Any, token_out: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, int]:
    from hamer.utils.geometry import aa_to_rotmat, rot6d_to_rotmat

    mano_head = model.mano_head
    batch_size = token_out.shape[0]
    init_hand_pose = mano_head.init_hand_pose.expand(batch_size, -1)
    init_betas = mano_head.init_betas.expand(batch_size, -1)
    init_cam = mano_head.init_cam.expand(batch_size, -1)

    ief_iters = int(mano_head.cfg.MODEL.MANO_HEAD.get("IEF_ITERS", 1))
    if ief_iters != 1:
        raise RuntimeError(
            "Cached f_imgseq is one token_out tensor. Exact HaMeR decode is only valid for IEF_ITERS=1; "
            f"checkpoint has IEF_ITERS={ief_iters}."
        )
    if mano_head.joint_rep_type == "aa":
        joint_conversion_fn = lambda x: aa_to_rotmat(x.view(-1, 3).contiguous())
    else:
        joint_conversion_fn = rot6d_to_rotmat

    pred_hand_pose = mano_head.decpose(token_out) + init_hand_pose
    pred_betas = mano_head.decshape(token_out) + init_betas
    pred_cam = mano_head.deccam(token_out) + init_cam
    pred_hand_pose = joint_conversion_fn(pred_hand_pose).view(
        batch_size,
        mano_head.cfg.MANO.NUM_HAND_JOINTS + 1,
        3,
        3,
    )
    pred_mano_params = {
        "global_orient": pred_hand_pose[:, [0]],
        "hand_pose": pred_hand_pose[:, 1:],
        "betas": pred_betas,
    }
    return pred_mano_params, pred_cam, ief_iters


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    # `demo.common` imports the HaMeR demo renderer.  Keep it out of the
    # parameter-decoding import path used on headless compute nodes.
    from demo.common import load_pt

    hamer_root = args.hamer_root.resolve()
    add_hamer_to_path(hamer_root)

    import hamer.configs as hamer_configs

    hamer_configs.CACHE_DIR_HAMER = str(hamer_root / "_DATA")
    from hamer.models import load_hamer

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, model_cfg = load_hamer(str(args.checkpoint))
    model = model.to(device)
    model.eval()
    bbox_shape = model_cfg.MODEL.get("BBOX_SHAPE", None)

    sample = load_pt(args.sample_path)
    if "f_imgseq" not in sample:
        raise KeyError(f"{args.sample_path} has no f_imgseq")
    f_imgseq = maybe_squeeze_batch(to_tensor(sample["f_imgseq"]), 3)
    gt_geom, hand_valid, has_mano_gt = load_gt_geom(sample, args.mano_assets_root, device)
    F, H = hand_valid.shape
    f_imgseq = f_imgseq[:F]
    bbx_xys = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)[:F]
    K_fullimg = to_tensor(sample["K_fullimg"])
    if K_fullimg.ndim == 2:
        K_fullimg = K_fullimg.unsqueeze(0).expand(F, -1, -1)
    elif K_fullimg.ndim == 3:
        K_fullimg = K_fullimg[:F]
    else:
        raise ValueError(f"Unexpected K_fullimg shape {tuple(K_fullimg.shape)}")

    feat_valid = f_imgseq.abs().sum(dim=-1) > 0
    valid_inputs = hand_valid & (bbx_xys[..., 2] > 0) & feat_valid.cpu()
    flat_indices = valid_inputs.nonzero(as_tuple=False)

    pred_verts = torch.full((F, H, 778, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_joints = torch.full_like(gt_geom["joints"], float("nan"))
    pred_transl = torch.full((F, H, 3), dtype=torch.float32, fill_value=float("nan"))
    pred_mask = torch.zeros(F, H, dtype=torch.bool)
    ief_iters = None

    for start in range(0, flat_indices.shape[0], args.batch_size):
        batch_indices = flat_indices[start : start + args.batch_size]
        frame_idx = batch_indices[:, 0]
        hand_idx = batch_indices[:, 1]
        token_out = f_imgseq[frame_idx, hand_idx].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            pred_mano_params, pred_cam, ief_iters = decode_token_out(model, token_out)
            mano_output = model.mano(**{k: v.float() for k, v in pred_mano_params.items()}, pose2rot=False)

        pred_cam = pred_cam.clone()
        side_multiplier = (2.0 * hand_idx.to(device=device, dtype=torch.float32)) - 1.0
        pred_cam[:, 1] = side_multiplier * pred_cam[:, 1]
        box_center = bbx_xys[frame_idx, hand_idx, :2].to(device)
        raw_size = bbx_xys[frame_idx, hand_idx, 2].to(device)
        box_size = torch.stack(
            [
                expand_square_box_to_hamer_aspect(size, args.rescale_factor, bbox_shape)
                for size in raw_size
            ]
        ).to(device)
        K_batch = K_fullimg[frame_idx].to(device)
        pred_cam_t_full = cam_crop_to_full(
            pred_cam,
            box_center.float(),
            box_size.float(),
            K_batch.float(),
        ).detach().cpu()

        verts = mano_output.vertices.detach().cpu()
        joints = mano_output.joints.detach().cpu()
        side_multiplier_cpu = side_multiplier.detach().cpu()
        verts[:, :, 0] = side_multiplier_cpu[:, None] * verts[:, :, 0]
        joints[:, :, 0] = side_multiplier_cpu[:, None] * joints[:, :, 0]
        verts = verts + pred_cam_t_full[:, None, :]
        joints = joints + pred_cam_t_full[:, None, :]

        for local_idx in range(batch_indices.shape[0]):
            f = int(frame_idx[local_idx].item())
            h = int(hand_idx[local_idx].item())
            pred_verts[f, h] = verts[local_idx]
            pred_joints[f, h] = joints[local_idx]
            pred_transl[f, h] = pred_cam_t_full[local_idx]
            pred_mask[f, h] = True

    valid = hand_valid & pred_mask
    pred_joints_eval = canonicalize_mano21_joints(pred_joints, pred_verts)
    gt_joints_eval = (
        canonicalize_mano21_joints(gt_geom["joints"], gt_geom["verts"])
        if has_mano_gt
        else gt_geom["joints"].float()
    )
    gt_root = gt_joints_eval[..., 0, :]
    pred_root = pred_joints_eval[..., 0, :]
    transl_delta = pred_transl - gt_root
    eval_dataset, eval_fps, eval_fps_source = resolve_eval_fps(
        getattr(args, "dataset", None),
        getattr(args, "fps", None),
        args.sample_path,
    )

    world_metrics: dict[str, Any] = {}
    pred_joints_c0 = None
    gt_joints_c0 = None
    extrinsics_key = "T_w2c_raw" if "T_w2c_raw" in sample else "T_w2c" if "T_w2c" in sample else None
    if getattr(args, "eval_world", False):
        world_metrics = {
            **pseudo_world_metric_metadata(extrinsics_key),
            "pseudo_world_available": extrinsics_key is not None,
        }
        if extrinsics_key is None:
            world_metrics.update(
                {
                    "w_mpjpe_mm": None,
                    "wa_mpjpe_mm": None,
                    "w_valid_hand_frames": 0,
                    "wa_valid_hand_frames": 0,
                }
            )
        else:
            t_w2c = sequence_extrinsics(sample[extrinsics_key], F, device)
            pred_joints_c0 = camera_points_to_first_camera(
                pred_joints_eval[:F].to(device),
                t_w2c,
            )
            gt_joints_c0 = camera_points_to_first_camera(
                gt_joints_eval[:F].to(device),
                t_w2c,
            )
            world_metrics.update(
                masked_world_mpjpe_metrics_mm(
                    pred_joints_c0,
                    gt_joints_c0,
                    valid,
                )
            )

    metrics: dict[str, Any] = {
        "sample_path": str(args.sample_path),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "rescale_factor": float(args.rescale_factor),
        "bbox_shape": list(bbox_shape) if bbox_shape is not None else None,
        "ief_iters": int(ief_iters or 0),
        "num_tokenout": int(flat_indices.shape[0]),
        "valid_hand_frames": int(valid.sum().item()),
        "gt_valid_hand_frames": int(hand_valid.sum().item()),
        "coverage": float((valid.sum() / hand_valid.sum().clamp_min(1)).item()),
        "gt_supervision": "mano" if has_mano_gt else "joints_3d_c",
        "bbox_source": sample.get("meta", {}).get("bbox_source"),
        **cam_metric_metadata(eval_dataset, eval_fps, eval_fps_source),
        **joint_metric_bundle(pred_joints_eval, gt_joints_eval, valid, eval_fps),
        "mpvpe_abs_mm": masked_mean_l2_mm(pred_verts, gt_geom["verts"], valid) if has_mano_gt else None,
        "mpvpe_root_relative_mm": (
            masked_mean_l2_mm(
                root_relative_points(pred_verts, pred_root),
                root_relative_points(gt_geom["verts"], gt_root),
                valid,
            )
            if has_mano_gt
            else None
        ),
        "root_transl_l2_mm": masked_mean_l2_mm(pred_root, gt_root, valid) if has_mano_gt else None,
        "fullcam_t_vs_gt_root_l2_mm": masked_mean_l2_mm(pred_transl, gt_root, valid) if has_mano_gt else None,
        "fullcam_t_minus_gt_root_mean_m": masked_component_mean(transl_delta, valid) if has_mano_gt else None,
        "note": "Decodes cached f_imgseq as HaMeR mano_head token_out via decpose/decshape/deccam.",
        **world_metrics,
    }
    metrics["per_hand"] = {}
    for hand_name, hand_idx in (("left", 0), ("right", 1)):
        single_valid = torch.zeros_like(valid)
        single_valid[:, hand_idx] = valid[:, hand_idx]
        metrics["per_hand"][hand_name] = {
            "valid_hand_frames": int(single_valid.sum().item()),
            **cam_metric_metadata(eval_dataset, eval_fps, eval_fps_source),
            **joint_metric_bundle(pred_joints_eval, gt_joints_eval, single_valid, eval_fps),
            "mpvpe_abs_mm": (
                masked_mean_l2_mm(pred_verts, gt_geom["verts"], single_valid)
                if has_mano_gt
                else None
            ),
            "mpvpe_root_relative_mm": (
                masked_mean_l2_mm(
                    root_relative_points(pred_verts, pred_root),
                    root_relative_points(gt_geom["verts"], gt_root),
                    single_valid,
                )
                if has_mano_gt
                else None
            ),
            "root_transl_l2_mm": (
                masked_mean_l2_mm(pred_root, gt_root, single_valid) if has_mano_gt else None
            ),
        }
        if pred_joints_c0 is not None and gt_joints_c0 is not None:
            metrics["per_hand"][hand_name].update(
                masked_world_mpjpe_metrics_mm(
                    pred_joints_c0,
                    gt_joints_c0,
                    single_valid,
                )
            )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate cached HaMeR token_out f_imgseq by applying HaMeR readout heads.")
    parser.add_argument("--sample-path", type=Path, required=True)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HAMER_CKPT)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--rescale-factor", type=float, default=2.0)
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
