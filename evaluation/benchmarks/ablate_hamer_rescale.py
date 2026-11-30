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
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.h5_sample import load_eval_sample, override_bbox_from_sample  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    geom_from_params,
    load_mano_params,
    masked_mean_l2_mm,
    root_relative,
    to_tensor,
    valid_hand_mask,
)
from script.eval_metrics.shared_hamer_frontend import (  # noqa: E402
    DEFAULT_HAMER_CKPT,
    DEFAULT_HAMER_ROOT,
    load_model,
    run_stream,
)


DEFAULT_SOURCE_H5 = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego_img/hot3d/test/seq_46.h5"
)
DEFAULT_BBOX_OVERLAY = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/shared_detector_eval/"
    "eval_out/shared_detector_frontend/shared_hawor_yolo_v1/hot3d/test/seq_46/bbox_overlay.h5"
)
DEFAULT_OUTPUT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/"
    "hamer_rescale_ablation/hot3d/test/seq_46/metrics.json"
)
HAND_NAMES = ("left", "right")


def prediction_metrics(
    payload: dict[str, Any],
    sample: dict[str, Any],
    gt_geom: dict[str, torch.Tensor],
) -> dict[str, Any]:
    prediction = payload["prediction"]
    pred_geom = prediction["pred_geom_c"]
    pred_joints = to_tensor(pred_geom["joints"]).detach().cpu().float()
    pred_verts = to_tensor(pred_geom["verts"]).detach().cpu().float()
    pred_transl = to_tensor(prediction["pred_transl"]).detach().cpu().float()
    gt_joints = gt_geom["joints"].detach().cpu().float()
    gt_verts = gt_geom["verts"].detach().cpu().float()

    length = min(pred_joints.shape[0], gt_joints.shape[0])
    bbox = to_tensor(sample["bbx_xys"]).float()[:length]
    gt_valid = valid_hand_mask(sample, bbox, length)
    bbox_mask_value = sample.get("mask", {}).get("has_bbx_mask")
    bbox_valid = (
        to_tensor(bbox_mask_value, dtype=torch.bool)[:length]
        if bbox_mask_value is not None
        else torch.isfinite(bbox).all(dim=-1) & (bbox[..., 2] > 1.0)
    )
    pred_finite = (
        torch.isfinite(pred_joints[:length]).flatten(-2).all(dim=-1)
        & torch.isfinite(pred_verts[:length]).flatten(-2).all(dim=-1)
        & torch.isfinite(pred_transl[:length]).all(dim=-1)
    )
    valid = gt_valid & bbox_valid.cpu() & pred_finite.cpu()

    pred_joints_eval = canonicalize_mano21_joints(pred_joints[:length], pred_verts[:length])
    gt_joints_eval = canonicalize_mano21_joints(gt_joints[:length], gt_verts[:length])
    pred_root = pred_joints_eval[..., 0, :]
    gt_root = gt_joints_eval[..., 0, :]

    def metrics_for(mask: torch.Tensor) -> dict[str, Any]:
        return {
            "valid_hand_frames": int(mask.sum().item()),
            "mpjpe_abs_mm": masked_mean_l2_mm(pred_joints_eval, gt_joints_eval, mask),
            "mpjpe_root_relative_mm": masked_mean_l2_mm(
                root_relative(pred_joints_eval),
                root_relative(gt_joints_eval),
                mask,
            ),
            "mpvpe_abs_mm": masked_mean_l2_mm(pred_verts[:length], gt_verts[:length], mask),
            "root_transl_l2_mm": masked_mean_l2_mm(pred_root, gt_root, mask),
            "fullcam_t_vs_gt_root_l2_mm": masked_mean_l2_mm(
                pred_transl[:length],
                gt_root,
                mask,
            ),
        }

    result = metrics_for(valid)
    result.update(
        {
            "frames": int(length),
            "gt_valid_hand_frames": int(gt_valid.sum().item()),
            "detector_valid_hand_frames": int((gt_valid & bbox_valid.cpu()).sum().item()),
            "per_hand": {},
        }
    )
    for hand_idx, hand_name in enumerate(HAND_NAMES):
        hand_mask = torch.zeros_like(valid)
        hand_mask[:, hand_idx] = valid[:, hand_idx]
        result["per_hand"][hand_name] = metrics_for(hand_mask)
    return result


def print_table(rows: list[dict[str, Any]]) -> None:
    columns = (
        ("rescale", "rescale_factor"),
        ("valid", "valid_hand_frames"),
        ("MPJPE abs (mm)", "mpjpe_abs_mm"),
        ("MPJPE root-rel (mm)", "mpjpe_root_relative_mm"),
        ("root L2 (mm)", "root_transl_l2_mm"),
        ("fullcam->GT root (mm)", "fullcam_t_vs_gt_root_l2_mm"),
    )
    widths = [max(len(title), 10) for title, _ in columns]
    print("  ".join(title.ljust(width) for (title, _), width in zip(columns, widths)), flush=True)
    print("  ".join("-" * width for width in widths), flush=True)
    for row in rows:
        values = []
        for (_, key), width in zip(columns, widths):
            value = row.get(key)
            if isinstance(value, float):
                text = f"{value:.3f}"
            else:
                text = str(value)
            values.append(text.ljust(width))
        print("  ".join(values), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one HaMeR model over one shared-detector sequence at several crop rescale factors."
    )
    parser.add_argument("--source-h5", type=Path, default=DEFAULT_SOURCE_H5)
    parser.add_argument("--bbox-overlay", type=Path, default=DEFAULT_BBOX_OVERLAY)
    parser.add_argument("--scales", type=float, nargs="+", default=(1.25, 1.5, 2.0))
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HAMER_CKPT)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source_h5.is_file():
        raise FileNotFoundError(args.source_h5)
    if not args.bbox_overlay.is_file():
        raise FileNotFoundError(args.bbox_overlay)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.scales or any(scale <= 0 for scale in args.scales):
        raise ValueError(f"All rescale factors must be positive, got {args.scales}")

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")

    sample = override_bbox_from_sample(
        load_eval_sample(args.source_h5.resolve()),
        args.bbox_overlay.resolve(),
    )
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device).eval()
    gt_geom = geom_from_params(endecoder, load_mano_params(sample["mano_params_c"], device))

    model_args = argparse.Namespace(
        hamer_root=args.hamer_root.resolve(),
        checkpoint=args.checkpoint.resolve(),
    )
    model, model_cfg = load_model(model_args, device)
    rows = []
    for scale in args.scales:
        print(f"[rescale-ablation] running rescale_factor={scale:g}", flush=True)
        payload = run_stream(
            model,
            model_cfg,
            sample,
            Path("/"),
            device,
            args.batch_size,
            float(scale),
        )
        row = prediction_metrics(payload, sample, gt_geom)
        row["rescale_factor"] = float(scale)
        rows.append(row)
        del payload
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result = {
        "source_h5": str(args.source_h5.resolve()),
        "bbox_overlay": str(args.bbox_overlay.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "device": str(device),
        "batch_size": int(args.batch_size),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print_table(rows)
    print(f"metrics: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
