#!/usr/bin/env python3
"""Score exact ReViV/Ours 16-RGB-to-60-frame HOT3D window-0 predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from model.mano_endecoder import MANOEnDecoder
from script.eval_metrics.c0_rollout_metrics import batch_extrinsics, camera_points_to_c0
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.h5_sample import load_eval_sample
from script.eval_metrics.model_metrics import (
    load_mano_params,
    masked_mean_l2_mm,
    masked_pa_mpjpe_mm,
    root_relative,
)


FRAMES = 60
RIGHT = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ours-root", type=Path, required=True)
    parser.add_argument("--reviv-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument(
        "--ours-branch",
        choices=("regression", "diffusion"),
        default="regression",
    )
    parser.add_argument(
        "--mano-assets",
        type=Path,
        default=Path("assets/mano_v1_2"),
    )
    return parser.parse_args()


def geometry(endecoder: MANOEnDecoder, params: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.inference_mode():
        result = endecoder.mano_forward(**params)
    return canonicalize_mano21_joints(result["joints"][0], result["verts"][0]).cpu()


def metric_bundle(pred: torch.Tensor, gt: torch.Tensor) -> dict[str, float | int | None]:
    """Score the right hand across all frames; tensors are (F,21,3)."""
    pred = pred[:, None]
    gt = gt[:, None]
    mask = torch.isfinite(pred).flatten(-2).all(-1) & torch.isfinite(gt).flatten(-2).all(-1)
    return {
        "valid_frames": int(mask.sum()),
        "mpjpe_abs": masked_mean_l2_mm(pred, gt, mask),
        "wrist_l2": masked_mean_l2_mm(pred[..., :1, :], gt[..., :1, :], mask),
        "mpjpe_root_relative": masked_mean_l2_mm(root_relative(pred), root_relative(gt), mask),
        "pa_mpjpe": masked_pa_mpjpe_mm(pred, gt, mask),
    }


def weighted_aggregate(per_sequence: dict[str, dict[str, Any]], route: str) -> dict[str, Any]:
    keys = ("mpjpe_abs", "wrist_l2", "mpjpe_root_relative", "pa_mpjpe")
    total = sum(int(row[route]["valid_frames"]) for row in per_sequence.values())
    result: dict[str, Any] = {"valid_frames": total}
    for key in keys:
        pairs = [
            (row[route].get(key), int(row[route]["valid_frames"]))
            for row in per_sequence.values()
        ]
        pairs = [(value, count) for value, count in pairs if value is not None and count]
        result[key] = (
            sum(float(value) * count for value, count in pairs) / sum(count for _, count in pairs)
            if pairs
            else None
        )
    return result


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = {str(row["seq"]): row for row in manifest["sequences"]}
    endecoder = MANOEnDecoder(stats_path=None, mano_assets_root=str(args.mano_assets)).cpu().eval()
    per_sequence: dict[str, dict[str, Any]] = {}

    for seq in args.sequences:
        row = rows[str(seq)]
        sample = load_eval_sample(Path(row["filled_gt_h5"]))
        gt_params = load_mano_params(sample["mano_params_c"], torch.device("cpu"))
        gt_params = {key: value[:, :FRAMES] for key, value in gt_params.items()}
        gt_cam_all = geometry(endecoder, gt_params)
        extrinsics = batch_extrinsics(sample["T_w2c_raw"], torch.device("cpu"))[:, :FRAMES]
        gt_cam = gt_cam_all[:, RIGHT]
        gt_c0 = camera_points_to_c0(gt_cam_all[None], extrinsics)[0, :, RIGHT]

        ours_path = args.ours_root / f"seq_{seq}" / "predict_output.pt"
        ours = torch.load(ours_path, map_location="cpu", weights_only=False)
        decoded = ours[f"{args.ours_branch}_decode_dict"]
        ours_cam_params = {
            "hand_pose": torch.as_tensor(decoded["hand_pose"]).float()[None, :FRAMES],
            "betas": torch.as_tensor(decoded["betas"]).float()[None, :FRAMES],
            "global_orient": torch.as_tensor(decoded["global_orient_c"]).float()[None, :FRAMES],
            # Translation cancels from both primary metrics.  Use zero here so
            # missing detector boxes cannot inject undefined bbox-camera depth.
            "transl": torch.zeros(1, FRAMES, 2, 3),
        }
        ours_cam = geometry(endecoder, ours_cam_params)[:, RIGHT]

        ours_c0_params = {
            "hand_pose": torch.as_tensor(decoded["hand_pose"]).float()[None, :FRAMES],
            "betas": torch.as_tensor(decoded["betas"]).float()[None, :FRAMES],
            "global_orient": torch.as_tensor(decoded["global_orient_c0"]).float()[None, :FRAMES],
            "transl": torch.as_tensor(decoded["transl_c0"]).float()[None, :FRAMES],
        }
        ours_c0 = geometry(endecoder, ours_c0_params)[:, RIGHT]

        reviv_path = args.reviv_root / f"seq_{seq}_w0000.npz"
        with np.load(reviv_path) as prediction:
            reviv_cam = torch.from_numpy(prediction["joints_cam"]).float()
            reviv_c0 = torch.from_numpy(prediction["joints_c0"]).float()

        audit = ours.get("audit", {}).get("windows", [{}])[0]
        per_sequence[str(seq)] = {
            "frames": FRAMES,
            "ours_right_detector_features_of_16": int(audit.get("right_detector_features", -1)),
            "reviv_ci_via_gt_extrinsics_to_c0": metric_bundle(reviv_c0, gt_c0),
            "reviv_ci_shape_metrics": metric_bundle(reviv_cam, gt_cam),
            "ours_ci_shape_metrics": metric_bundle(ours_cam, gt_cam),
            "ours_native_c0_diagnostic": metric_bundle(ours_c0, gt_c0),
        }
        print(f"scored seq_{seq}", flush=True)

    routes = (
        "reviv_ci_via_gt_extrinsics_to_c0",
        "reviv_ci_shape_metrics",
        "ours_ci_shape_metrics",
        "ours_native_c0_diagnostic",
    )
    payload = {
        "schema": "reviv_ours_rgb16_to_hand60_multiseq_window0_v1",
        "sequences": [str(seq) for seq in args.sequences],
        "sequence_count": len(args.sequences),
        "frames_per_sequence": FRAMES,
        "total_frames": len(args.sequences) * FRAMES,
        "rgb_offsets": [0, 4, 8, 11, 15, 19, 22, 26, 30, 34, 38, 41, 45, 49, 52, 56],
        "reviv_seed": 1234,
        "ours_inference": args.ours_branch,
        "comparison_policy": {
            "primary": ["mpjpe_root_relative", "pa_mpjpe"],
            "primary_route": "per-frame moving-camera geometry; rigid camera transforms leave both metrics unchanged",
            "absolute_metrics": "diagnostic_only_due_to_different_native_output_routes",
            "w_wa": "excluded",
        },
        "aggregate_mm": {route: weighted_aggregate(per_sequence, route) for route in routes},
        "per_sequence_mm": per_sequence,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
