#!/usr/bin/env python3
"""Materialize Ours' per-frame pred-cam regression geometry in HOT3D world space."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.common import (  # noqa: E402
    instantiate_model,
    load_pt,
    move_to_device,
    normalize_sample_inplace,
    prepare_demo_sample,
)
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (  # noqa: E402
    check_checkpoint_keys,
    checkpoint_config,
    read_json,
)
from script.eval_metrics.visualize_hot3d_fair_infill_world import (  # noqa: E402
    camera_points_to_world,
    finite_geometry,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--seq", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    args.metrics = args.metrics.expanduser().resolve()
    metrics = read_json(args.metrics)
    run_root = args.metrics.parent
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else run_root / "visualizations/pred_cam_context"
    )
    checkpoint = Path(metrics["checkpoint"]).expanduser().resolve()
    config, _config_info = checkpoint_config(checkpoint)
    device = torch.device(args.device)
    model, incompatible = instantiate_model(config, checkpoint, device)
    check_checkpoint_keys(model, incompatible)
    model.eval()

    seed = int(metrics["seeds"][0])
    for raw_seq in args.seq:
        seq = str(raw_seq).removeprefix("seq_")
        sample_path = run_root / "inputs" / f"seq_{seq}" / "sample.pt"
        prediction_path = (
            run_root / "predictions" / f"seed_{seed}" / f"seq_{seq}" / "predict_output.pt"
        )
        raw = load_pt(sample_path)
        t_w2c_raw = torch.as_tensor(raw["T_w2c_raw"]).float().cpu()
        normalize_sample_inplace(raw)
        batch = move_to_device(
            prepare_demo_sample(raw, text="", mode="reconstruction"), device
        )
        with torch.inference_mode():
            model.prepare_batch(batch, mode=None)
            batch = model.create_condition_mask(
                batch,
                cond_mask_cfg=model.model_cfg.get("condition_mask", {}),
                mode=None,
                train=False,
            )
            outputs = model.pipeline.forward_regression_inference(batch)
            if "pred_mano_params_c" not in outputs:
                raise RuntimeError("Regression inference did not return pred_mano_params_c")
            params_c = outputs["pred_mano_params_c"]
            geometry = model.endecoder.mano_forward(**params_c)
        verts_c = geometry["verts"][0].detach().cpu()
        joints_c = canonicalize_mano21_joints(
            geometry["joints"][0].detach().cpu(), verts_c
        )
        verts_w = camera_points_to_world(verts_c, t_w2c_raw)
        joints_w = camera_points_to_world(joints_c, t_w2c_raw)
        valid = finite_geometry(verts_w, joints_w)
        scored = torch.load(prediction_path, map_location="cpu", weights_only=False)
        observed = torch.as_tensor(scored["observed_hand_mask"]).bool()
        destination = output_root / f"seq_{seq}" / "pred_cam_context_world.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema": "hot3d_pred_cam_context_world_v1",
                "checkpoint": str(checkpoint),
                "sample": str(sample_path),
                "prediction": str(prediction_path),
                "verts_w": verts_w,
                "joints_w": joints_w,
                "valid": valid,
                "observed": observed,
                "coordinate_conversion": "per-frame camera to world via inverse T_w2c_raw",
            },
            destination,
        )
        print(
            f"[pred-cam-context] seq_{seq} saved {destination} "
            f"finite={int(valid.sum())} observed={int(observed.sum())}",
            flush=True,
        )


if __name__ == "__main__":
    main()
