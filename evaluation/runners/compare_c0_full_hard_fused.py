#!/usr/bin/env python3
"""Compare full rollout, hard-stitched windows, and smoothly fused windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-data-dir", type=Path, required=True)
    parser.add_argument("--hard-data-dir", type=Path, required=True)
    parser.add_argument("--fused-data-dir", type=Path, required=True)
    parser.add_argument("--window-manifest", type=Path, required=True)
    parser.add_argument(
        "--mano-assets-root",
        type=Path,
        default=ROOT / "assets" / "mano_v1_2",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load_pt(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def percentile(values: torch.Tensor, q: float) -> float | None:
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return None
    return float(torch.quantile(values.float(), q).item())


def summary(values: torch.Tensor) -> dict[str, float | int | None]:
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "count": int(values.numel()),
        "mean": float(values.mean().item()),
        "median": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": float(values.max().item()),
    }


def masked(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.shape != mask.shape:
        raise ValueError(f"Mask mismatch: values={values.shape}, mask={mask.shape}")
    return values[mask]


def geometry_metrics(
    pred: dict[str, torch.Tensor],
    gt: dict[str, torch.Tensor],
    valid: torch.Tensor,
    observed: torch.Tensor,
    seam_frames: list[int],
) -> dict[str, Any]:
    pred_joints = pred["joints"].float()
    pred_verts = pred["verts"].float()
    gt_joints = gt["joints"].float()
    gt_verts = gt["verts"].float()
    if pred_joints.shape != gt_joints.shape or pred_verts.shape != gt_verts.shape:
        raise ValueError(
            f"Geometry shape mismatch: pred joints/verts={pred_joints.shape}/{pred_verts.shape}, "
            f"GT={gt_joints.shape}/{gt_verts.shape}"
        )

    joint_error = torch.linalg.norm(pred_joints - gt_joints, dim=-1).mean(dim=-1) * 1000.0
    vertex_error = torch.linalg.norm(pred_verts - gt_verts, dim=-1).mean(dim=-1) * 1000.0
    wrist_error = torch.linalg.norm(
        pred_joints[..., 0, :] - gt_joints[..., 0, :], dim=-1
    ) * 1000.0
    pred_joints_root = pred_joints - pred_joints[..., :1, :]
    gt_joints_root = gt_joints - gt_joints[..., :1, :]
    root_relative_joint_error = torch.linalg.norm(
        pred_joints_root - gt_joints_root, dim=-1
    ).mean(dim=-1) * 1000.0

    pred_delta = pred_verts[1:] - pred_verts[:-1]
    gt_delta = gt_verts[1:] - gt_verts[:-1]
    pair_valid = valid[1:] & valid[:-1]
    pair_observed = observed[1:] & observed[:-1]
    displacement = torch.linalg.norm(pred_delta, dim=-1).mean(dim=-1) * 1000.0
    velocity_error = torch.linalg.norm(pred_delta - gt_delta, dim=-1).mean(dim=-1) * 1000.0

    pred_accel = pred_delta[1:] - pred_delta[:-1]
    gt_accel = gt_delta[1:] - gt_delta[:-1]
    triple_valid = valid[2:] & valid[1:-1] & valid[:-2]
    acceleration = torch.linalg.norm(pred_accel, dim=-1).mean(dim=-1) * 1000.0
    acceleration_error = (
        torch.linalg.norm(pred_accel - gt_accel, dim=-1).mean(dim=-1) * 1000.0
    )

    seam_indices = torch.tensor([frame - 1 for frame in seam_frames], dtype=torch.long)
    seam_indices = seam_indices[(seam_indices >= 0) & (seam_indices < displacement.shape[0])]
    seam_mask = torch.zeros_like(pair_valid)
    if seam_indices.numel() > 0:
        seam_mask[seam_indices] = True

    return {
        "accuracy_mm": {
            "all_valid_mpjpe": summary(masked(joint_error, valid)),
            "all_valid_mpvpe": summary(masked(vertex_error, valid)),
            "all_valid_wrist_error": summary(masked(wrist_error, valid)),
            "all_valid_root_relative_mpjpe": summary(
                masked(root_relative_joint_error, valid)
            ),
            "observed_mpjpe": summary(masked(joint_error, observed)),
            "observed_mpvpe": summary(masked(vertex_error, observed)),
            "observed_wrist_error": summary(masked(wrist_error, observed)),
            "observed_root_relative_mpjpe": summary(
                masked(root_relative_joint_error, observed)
            ),
        },
        "temporal_mm_per_frame": {
            "vertex_displacement": summary(masked(displacement, pair_valid)),
            "velocity_error_vs_gt": summary(masked(velocity_error, pair_valid)),
            "acceleration": summary(masked(acceleration, triple_valid)),
            "acceleration_error_vs_gt": summary(masked(acceleration_error, triple_valid)),
            "observed_velocity_error_vs_gt": summary(masked(velocity_error, pair_observed)),
        },
        "seams_mm_per_frame": {
            "transition_frames": seam_frames,
            "vertex_displacement": summary(masked(displacement, pair_valid & seam_mask)),
            "velocity_error_vs_gt": summary(masked(velocity_error, pair_valid & seam_mask)),
            "nonseam_velocity_error_vs_gt": summary(
                masked(velocity_error, pair_valid & ~seam_mask)
            ),
        },
    }


def main() -> None:
    args = parse_args()
    sample = load_pt(args.full_data_dir / "sample.pt")
    full_prediction = load_pt(args.full_data_dir / "predict_output.pt")
    hard_prediction = load_pt(args.hard_data_dir / "predict_output.pt")
    fused_prediction = load_pt(args.fused_data_dir / "predict_output.pt")
    manifest = json.loads(args.window_manifest.read_text(encoding="utf-8"))
    seam_frames = [int(row["start"]) for row in manifest["windows"] if int(row["start"]) > 0]

    from model.mano_endecoder import MANOEnDecoder

    params = sample["mano_params_c"]
    endecoder = MANOEnDecoder(mano_assets_root=str(args.mano_assets_root)).eval()
    with torch.no_grad():
        gt_batched = endecoder.mano_forward(
            hand_pose=params["pose"].float().unsqueeze(0),
            betas=params["shape"].float().unsqueeze(0),
            global_orient=params["global_orient"].float().unsqueeze(0),
            transl=params["transl"].float().unsqueeze(0),
        )
    gt = {key: value[0].cpu() for key, value in gt_batched.items() if torch.is_tensor(value)}

    valid = sample["mask"]["hand_valid_mask"].bool()
    observed = valid & sample["mask"]["has_bbx_mask"].bool()
    predictions = {
        "full_rollout": full_prediction["pred_geom_c"],
        "window30_hard_stitch": hard_prediction["pred_geom_c"],
        "window30_smooth_fusion": fused_prediction["pred_geom_c"],
    }
    result = {
        "units": "millimeters; temporal values are per frame at the source FPS",
        "source_length": int(sample["length"]),
        "window_size": int(manifest["window_size"]),
        "stride": int(manifest["stride"]),
        "overlap": int(manifest["overlap"]),
        "seam_frames": seam_frames,
        "valid_hand_frames": int(valid.sum().item()),
        "observed_hand_frames": int(observed.sum().item()),
        "methods": {
            name: geometry_metrics(pred, gt, valid, observed, seam_frames)
            for name, pred in predictions.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved comparison: {args.out}")


if __name__ == "__main__":
    main()
