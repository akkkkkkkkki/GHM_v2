#!/usr/bin/env python3
"""Rerun Ours and HaWoR with one shared detector-identity repair mask."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
from script.eval_metrics.eval_hawor_hot3d_infill_fair import (  # noqa: E402
    DEFAULT_HAWOR_ROOT,
    DEFAULT_OUTPUT as DEFAULT_HAWOR_OUTPUT,
)
from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (  # noqa: E402
    PREDICTION_SCHEMA,
    atomic_json,
    atomic_torch_save,
    check_checkpoint_keys,
    checkpoint_config,
    read_json,
    squeeze_cpu,
)
from script.eval_metrics.run_hot3d_diffusion_inpaint_model import (  # noqa: E402
    build_observed_hand_mask,
)
from script.eval_metrics.visualize_hot3d_fair_infill_world import (  # noqa: E402
    MANO_ASSETS,
    camera_points_to_world,
    finite_geometry,
    materialize_hawor_geometry,
)


def detector_error_mask(boxes: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Conservatively quarantine bbox jumps and left/right slot switches."""
    boxes = torch.as_tensor(boxes).float()
    observed = torch.as_tensor(observed).bool()
    rejected = torch.zeros_like(observed)
    length = int(observed.shape[0])
    for frame in range(1, length):
        for side in range(2):
            if not bool(observed[frame, side]):
                continue
            current = boxes[frame, side]
            if bool(observed[frame - 1, side]):
                previous = boxes[frame - 1, side]
                scale = float(((current[2] + previous[2]) / 2).clamp_min(1))
                step = float(torch.linalg.vector_norm(current[:2] - previous[:2]))
                ratio = float(
                    torch.maximum(
                        current[2].clamp_min(1) / previous[2].clamp_min(1),
                        previous[2].clamp_min(1) / current[2].clamp_min(1),
                    )
                )
                if step / scale > 1.5 or ratio > 2.0:
                    rejected[frame, side] = True
            other = 1 - side
            if not bool(observed[frame - 1, side]) and bool(observed[frame - 1, other]):
                previous_other = boxes[frame - 1, other]
                scale = float(((current[2] + previous_other[2]) / 2).clamp_min(1))
                cross_step = float(
                    torch.linalg.vector_norm(current[:2] - previous_other[:2])
                )
                if cross_step / scale < 0.5:
                    recovery = next(
                        (
                            future
                            for future in range(frame + 1, length)
                            if bool(observed[future].all())
                        ),
                        length,
                    )
                    rejected[frame:recovery, side] = observed[frame:recovery, side]
    return rejected


def mask_controlled_sample(raw: dict, repair: torch.Tensor) -> None:
    for key in ("bbx_xys", "bbx_tight_xys"):
        if key in raw:
            value = torch.as_tensor(raw[key]).clone()
            value[repair] = 0
            raw[key] = value
    if "f_imgseq" in raw:
        value = torch.as_tensor(raw["f_imgseq"]).clone()
        value[repair] = 0
        raw["f_imgseq"] = value
    mask = raw.setdefault("mask", {})
    for key in ("has_bbx_mask", "has_f_imgseq_mask"):
        value = torch.as_tensor(mask[key]).bool().clone()
        value[repair] = False
        mask[key] = value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--seq", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--hawor-output-root", type=Path, default=DEFAULT_HAWOR_OUTPUT)
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument(
        "--hawor-weight",
        type=Path,
        default=DEFAULT_HAWOR_ROOT / "weights/hawor/checkpoints/infiller.pt",
    )
    args = parser.parse_args()
    args.metrics = args.metrics.expanduser().resolve()
    metrics = read_json(args.metrics)
    manifest = read_json(Path(metrics["manifest"]))
    rows = {str(row["seq"]): row for row in manifest["sequences"]}
    run_root = args.metrics.parent
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else run_root / "visualizations/detector_repaired"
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
        row = rows[seq]
        sample_path = run_root / "inputs" / f"seq_{seq}" / "sample.pt"
        source_prediction_path = (
            run_root / "predictions" / f"seed_{seed}" / f"seq_{seq}" / "predict_output.pt"
        )
        raw = load_pt(sample_path)
        source_prediction = load_pt(source_prediction_path)
        native_observed = torch.as_tensor(
            source_prediction["observed_hand_mask"]
        ).bool()
        repair = detector_error_mask(raw["bbx_xys"], native_observed)
        if not bool(repair.any()):
            print(f"[detector-repair] seq_{seq}: no detector errors; skipped", flush=True)
            continue
        mask_controlled_sample(raw, repair)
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
            observed = build_observed_hand_mask(batch)
            regression_output = model.pipeline.diffusion.forward_regression_test(batch)
            regression_decode = model.endecoder.decode(
                regression_output["pred_x_start"]
            )
            camera_output = model.pipeline.forward_regression_inference(batch)
            params_c = camera_output["pred_mano_params_c"]
            geometry = model.endecoder.mano_forward(**params_c)

        seq_root = output_root / f"seq_{seq}"
        prediction_path = seq_root / "predict_output.pt"
        prediction_payload = {
            "schema": PREDICTION_SCHEMA,
            "encode_type": str(model.endecoder.encode_type),
            "regression_decode_dict": squeeze_cpu(regression_decode),
            # This artifact is regression-only; duplication keeps the standard
            # visualizer schema while preventing accidental DDIM claims.
            "diffusion_decode_dict": squeeze_cpu(regression_decode),
            "observed_hand_mask": squeeze_cpu(observed),
            "known_motion_mask": None,
            "audit": {
                "detector_repaired": True,
                "source_prediction": str(source_prediction_path),
            },
        }
        atomic_torch_save(prediction_path, prediction_payload)

        verts_c = geometry["verts"][0].detach().cpu()
        joints_c = canonicalize_mano21_joints(
            geometry["joints"][0].detach().cpu(), verts_c
        )
        verts_w = camera_points_to_world(verts_c, t_w2c_raw)
        joints_w = camera_points_to_world(joints_c, t_w2c_raw)
        pred_cam_path = seq_root / "pred_cam_context_world.pt"
        atomic_torch_save(
            pred_cam_path,
            {
                "schema": "hot3d_pred_cam_context_world_v1",
                "checkpoint": str(checkpoint),
                "sample": str(sample_path),
                "prediction": str(prediction_path),
                "verts_w": verts_w,
                "joints_w": joints_w,
                "valid": finite_geometry(verts_w, joints_w),
                "observed": observed[0].detach().cpu(),
                "coordinate_conversion": "per-frame camera to world via inverse T_w2c_raw",
                "detector_repaired": True,
            },
        )

        hawor_args = SimpleNamespace(
            hawor_output_root=args.hawor_output_root.expanduser().resolve(),
            hawor_root=args.hawor_root.expanduser().resolve(),
            hawor_weight=args.hawor_weight.expanduser().resolve(),
            mano_assets_root=MANO_ASSETS,
            device=args.device,
            force_hawor_geometry=True,
        )
        hawor_base_path = (
            hawor_args.hawor_output_root
            / "frontend"
            / f"seq_{seq}"
            / "hawor_base_prediction.pt"
        )
        hawor_base = load_pt(hawor_base_path)
        hawor_native_observed = torch.as_tensor(
            hawor_base["observed_mask"]
        ).bool()
        if bool((native_observed & ~hawor_native_observed).any()):
            raise RuntimeError(
                f"seq_{seq}: Ours shared support contains observations absent from HaWoR"
            )
        # Harmonize the pre-existing one-frame debounce difference as well as
        # the newly detected identity errors.  The resulting masks must match
        # exactly before a qualitative comparison is considered valid.
        hawor_repair = repair | (hawor_native_observed & ~native_observed)
        hawor_path = seq_root / "hawor_geometry_world.pt"
        materialize_hawor_geometry(
            hawor_args,
            row,
            hawor_path,
            repair_mask=hawor_repair,
        )
        repair_indices = {
            side: torch.nonzero(repair[:, index], as_tuple=False).flatten().tolist()
            for index, side in enumerate(("left", "right"))
        }
        shared_observed = native_observed & ~repair
        hawor_final_observed = hawor_native_observed & ~hawor_repair
        if not torch.equal(shared_observed, hawor_final_observed):
            raise RuntimeError(f"seq_{seq}: repaired Ours/HaWoR masks still differ")
        atomic_json(
            seq_root / "audit.json",
            {
                "schema": "hot3d_shared_detector_repair_v1",
                "seq": seq,
                "source_sample": str(sample_path),
                "source_prediction": str(source_prediction_path),
                "repair_indices": repair_indices,
                "shared_observed_hand_frames": int(shared_observed.sum()),
                "hawor_support_harmonization_indices": {
                    side: torch.nonzero(
                        (hawor_native_observed & ~native_observed)[:, index],
                        as_tuple=False,
                    ).flatten().tolist()
                    for index, side in enumerate(("left", "right"))
                },
                "ours_prediction": str(prediction_path),
                "ours_pred_cam": str(pred_cam_path),
                "hawor_geometry": str(hawor_path),
            },
        )
        print(
            f"[detector-repair] seq_{seq}: shared repair={repair_indices} saved {seq_root}",
            flush=True,
        )


if __name__ == "__main__":
    main()
