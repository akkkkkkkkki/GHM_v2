#!/usr/bin/env python3
"""Compare one C0 rollout with camera motion enabled versus fully masked."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.compare_c0_full_hard_fused import geometry_metrics, load_pt  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-camera-data-dir", type=Path, required=True)
    parser.add_argument("--masked-camera-data-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=22)
    parser.add_argument(
        "--mano-assets-root",
        type=Path,
        default=ROOT / "assets" / "mano_v1_2",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def wrist_error_by_chunk(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    observed: torch.Tensor,
    chunk_size: int,
) -> list[dict[str, float | int | None]]:
    error = torch.linalg.norm(
        pred_joints[..., 0, :].float() - gt_joints[..., 0, :].float(), dim=-1
    ) * 1000.0
    rows = []
    for start in range(0, error.shape[0], chunk_size):
        end = min(start + chunk_size, error.shape[0])
        mask = observed[start:end]
        values = error[start:end][mask]
        rows.append(
            {
                "start": start,
                "end": end,
                "observed_hand_frames": int(mask.sum().item()),
                "mean_wrist_error_mm": (
                    float(values.mean().item()) if values.numel() else None
                ),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")

    sample = load_pt(args.with_camera_data_dir / "sample.pt")
    predictions = {
        "camera_motion_enabled": load_pt(
            args.with_camera_data_dir / "predict_output.pt"
        )["pred_geom_c"],
        "camera_motion_masked": load_pt(
            args.masked_camera_data_dir / "predict_output.pt"
        )["pred_geom_c"],
    }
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

    methods = {}
    for name, pred in predictions.items():
        methods[name] = geometry_metrics(pred, gt, valid, observed, seam_frames=[])
        methods[name]["observed_wrist_error_by_chunk"] = wrist_error_by_chunk(
            pred["joints"], gt["joints"], observed, args.chunk_size
        )

    result = {
        "source_length": int(sample["length"]),
        "ablation": "f_cam_angvel and f_cam_tvel condition masks are both false",
        "valid_hand_frames": int(valid.sum().item()),
        "observed_hand_frames": int(observed.sum().item()),
        "methods": methods,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved comparison: {args.out}")


if __name__ == "__main__":
    main()
