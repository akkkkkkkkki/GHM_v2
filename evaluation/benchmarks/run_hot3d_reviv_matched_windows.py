#!/usr/bin/env python3
"""Run Ours on ReViV's native 16-RGB-to-60-frame window protocol.

This is deliberately a reconstruction comparison, not the fair-v3 off-image
infill protocol.  For each 60-frame HOT3D window, it retains the same 16
temporal positions used by ReViV (8 fps from a 30 fps source) in Ours's
detector/HaMeR visual stream.  A missing detector crop remains missing: this
tool never substitutes GT boxes or GT hand geometry.  Window predictions are
rebased from their local C0 to sequence C0 and stitched by nearest centre,
the rule used by ``reviv4d/eval_hot3d_infill.py``.

The checkpoint still receives its native non-visual context (camera and
scene); this script matches visual timestamps, not every modality.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import torch

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from demo.common import (
    instantiate_model,
    load_pt,
    move_to_device,
    normalize_sample_inplace,
    prepare_demo_sample,
)
from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle
from script.eval_metrics.diffusion_steps import configure_model_diffusion_steps
from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (
    check_checkpoint_keys,
    checkpoint_config,
)
from script.eval_metrics.run_hot3d_diffusion_inpaint_model import (
    build_observed_hand_mask,
    build_representation_fair_known_motion_mask,
    sample_regression_clamped_diffusion,
)


WINDOW = 60
OFFSETS = torch.round(torch.arange(16) * 30 / 8).long()


def regression_seed17_noise_like(reference: torch.Tensor) -> torch.Tensor:
    """Reproduce HandDiffusion._deterministic_noise_like(..., seed=17)."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(17)
    noise = torch.randn(
        reference.shape,
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    return noise.to(device=reference.device, dtype=reference.dtype)


def window_starts(length: int) -> list[int]:
    if length <= WINDOW:
        return [0]
    last = length - WINDOW
    starts = list(range(0, last + 1, 30))
    if starts[-1] != last:
        starts.append(last)
    return starts


def slice_time(value: Any, start: int, end: int, length: int) -> Any:
    """Recursively time-slice dataset values while preserving static fields."""
    if isinstance(value, torch.Tensor):
        return value[start:end].clone() if value.ndim and value.shape[0] == length else value.clone()
    if isinstance(value, dict):
        return {key: slice_time(item, start, end, length) for key, item in value.items()}
    if isinstance(value, list):
        return value[start:end] if len(value) == length else copy.deepcopy(value)
    return copy.deepcopy(value)


def local_c0_to_sequence_c0(
    decoded: dict[str, torch.Tensor],
    full_t_w2c: torch.Tensor,
    start: int,
) -> dict[str, torch.Tensor]:
    """Rebase absolute local-C0 MANO roots/orientations to sequence C0."""
    result = {}
    for key, value in decoded.items():
        tensor = torch.as_tensor(value).detach().cpu()
        # MANOEnDecoder returns batched tensors during inference; stitching is
        # sequence-level, so remove the singleton batch dimension here.
        if tensor.ndim >= 1 and tensor.shape[0] == 1:
            tensor = tensor[0]
        result[key] = tensor.clone()
    t_c0_from_local = full_t_w2c[0].float() @ torch.linalg.inv(full_t_w2c[start].float())
    rotation = t_c0_from_local[:3, :3]
    translation = t_c0_from_local[:3, 3]
    result["transl_c0"] = torch.einsum("ij,thj->thi", rotation, result["transl_c0"].float()) + translation
    local_go = result["global_orient_c"]
    result["global_orient_c0"] = matrix_to_axis_angle(
        torch.einsum("ij,thjk->thik", rotation, axis_angle_to_matrix(local_go.float()))
    ).to(local_go)
    return result


def set_reviv_visual_support(sample: dict[str, Any]) -> tuple[dict[str, Any], torch.Tensor]:
    """Keep only ReViV's 16 raw-image timestamps in local detector features."""
    length = int(sample["length"])
    keep_t = torch.zeros(length, dtype=torch.bool)
    keep_t[OFFSETS[OFFSETS < length]] = True
    mask = sample.setdefault("mask", {})
    crop_mask = torch.as_tensor(mask["has_f_imgseq_mask"]).bool()
    bbox_mask = torch.as_tensor(mask["has_bbx_mask"]).bool()
    keep = keep_t[:, None] & crop_mask & bbox_mask
    sample["f_imgseq"] = torch.where(keep[..., None], torch.as_tensor(sample["f_imgseq"]), torch.zeros_like(torch.as_tensor(sample["f_imgseq"])))
    sample["bbx_xys"] = torch.where(keep[..., None], torch.as_tensor(sample["bbx_xys"]), torch.zeros_like(torch.as_tensor(sample["bbx_xys"])))
    mask["has_f_imgseq_mask"] = keep
    mask["has_bbx_mask"] = keep
    # kp2d/wrist are already removed by the fair input source.  Do not touch
    # native camera/scene masks: this is a visual-timestamp matched ablation.
    return sample, keep


def stitch_windows(
    windows: list[tuple[int, dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]],
    length: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    """Choose the decoded frame from the window whose centre is nearest."""
    keys = windows[0][1].keys()
    reg = {key: torch.full((length, *windows[0][1][key].shape[1:]), float("nan")) for key in keys}
    ddim = {key: torch.full((length, *windows[0][2][key].shape[1:]), float("nan")) for key in keys}
    observed = torch.zeros(length, 2, dtype=torch.bool)
    distance = torch.full((length,), float("inf"))
    for start, reg_window, ddim_window, observed_window in windows:
        centre = start + (WINDOW - 1) / 2
        for local in range(WINDOW):
            frame = start + local
            if frame >= length:
                continue
            candidate = abs(frame - centre)
            if candidate >= float(distance[frame]):
                continue
            for key in keys:
                reg[key][frame] = reg_window[key][local]
                ddim[key][frame] = ddim_window[key][local]
            observed[frame] = observed_window[local].cpu()
            distance[frame] = candidate
    return reg, ddim, observed


def run(args: argparse.Namespace) -> Path:
    source = load_pt(args.input_sample)
    normalize_sample_inplace(source)
    length = int(source["length"])
    if length < WINDOW:
        raise ValueError(f"Expected at least {WINDOW} frames, got {length}")
    # Fair-v3 inputs intentionally zero every target crop.  Restore only the
    # frozen *detector* stream here, before applying the ReViV timestamp mask;
    # GT MANO/kp2d/wrist values in the fair source remain zeroed.
    if args.frontend is not None or args.bbox_overlay is not None:
        if args.frontend is None or args.bbox_overlay is None:
            raise ValueError("--frontend and --bbox-overlay must be supplied together")
        from script.eval_metrics.shared_detector_protocol import load_overlay

        frontend = torch.load(args.frontend, map_location="cpu", weights_only=False)
        bbox, bbox_mask = load_overlay(args.bbox_overlay)
        source["f_imgseq"] = torch.as_tensor(frontend["f_imgseq"]).float()[:length].clone()
        source["bbx_xys"] = torch.as_tensor(bbox).float()[:length].clone()
        source.setdefault("mask", {})["has_f_imgseq_mask"] = torch.as_tensor(
            frontend["has_f_imgseq_mask"]
        ).bool()[:length].clone()
        source["mask"]["has_bbx_mask"] = torch.as_tensor(bbox_mask).bool()[:length].clone()
    config, _config_info = checkpoint_config(args.ckpt)
    device = torch.device(args.device)
    model, incompatible = instantiate_model(config, args.ckpt, device)
    check_checkpoint_keys(model, incompatible)
    configure_model_diffusion_steps(model, args.steps)
    if args.disable_diffusion_cfg:
        model.pipeline.diffusion.args["use_cfg_sampler_for_gen"] = False
    full_t_w2c = torch.as_tensor(source["T_w2c_raw"]).cpu()
    windows = []
    camera_regression_windows: dict[int, dict[str, torch.Tensor]] = {}
    diffusion_trace_windows: dict[int, list[dict[str, torch.Tensor]]] = {}
    diffusion_trace_timesteps: list[int] | None = None
    audit = []
    starts = window_starts(length)
    if args.window_start:
        requested = set(args.window_start)
        unknown = requested - set(starts)
        if unknown:
            raise ValueError(f"Unsupported window starts: {sorted(unknown)}; expected {starts}")
        starts = [start for start in starts if start in requested]
    with torch.no_grad():
        for start in starts:
            raw = slice_time(source, start, start + WINDOW, length)
            raw["length"] = WINDOW
            raw.setdefault("meta", {})["length"] = WINDOW
            raw, requested_support = set_reviv_visual_support(raw)
            batch = move_to_device(prepare_demo_sample(raw, text="", mode="reconstruction"), device)
            model.prepare_batch(batch, mode=None)
            batch = model.create_condition_mask(
                batch,
                cond_mask_cfg=model.model_cfg.get("condition_mask", {}),
                mode=None,
                train=False,
            )
            observed = build_observed_hand_mask(batch)
            regression_model_output = model.pipeline.diffusion.forward_regression_test(batch)
            regression_x0 = regression_model_output["pred_x_start"]
            regression_outputs = model.pipeline._decode_and_compute_losses(
                batch,
                regression_model_output,
                mode="regression",
                compute_loss=False,
            )
            regression = regression_outputs["decode_dict"]
            camera_regression = regression_outputs.get("pred_mano_params_c")
            if camera_regression is not None:
                camera_regression_windows[start] = {
                    key: (
                        torch.as_tensor(value).detach().cpu()[0]
                        if torch.as_tensor(value).ndim >= 1
                        and torch.as_tensor(value).shape[0] == 1
                        else torch.as_tensor(value).detach().cpu()
                    )
                    for key, value in camera_regression.items()
                }
            if args.protocol == "regression_clamped":
                known_motion = build_representation_fair_known_motion_mask(
                    observed, model.endecoder, str(model.endecoder.encode_type)
                )
                diffusion, diffusion_audit = sample_regression_clamped_diffusion(
                    model,
                    batch,
                    regression_x0,
                    observed,
                    known_motion_mask=known_motion,
                    init_mode="noise",
                    warm_start_timestep=None,
                )
                decoded = model.endecoder.decode(diffusion["pred_x_start"])
            elif args.protocol == "pure_diffusion_trace":
                diffusion_process = model.pipeline.diffusion.test_diffusion
                original_loop = diffusion_process.ddim_sample_loop_with_aux
                captured: list[dict[str, torch.Tensor]] = []

                def traced_loop(*loop_args, **loop_kwargs):
                    if args.diffusion_noise_source == "regression_seed17":
                        reference = loop_kwargs.get("noise")
                        if reference is None:
                            raise RuntimeError("DDIM trace did not receive explicit initial noise")
                        loop_kwargs["noise"] = regression_seed17_noise_like(reference)
                    loop_kwargs["return_mid"] = True
                    result = original_loop(*loop_args, **loop_kwargs)
                    captured.extend(result["intermediates"])
                    return result

                diffusion_process.ddim_sample_loop_with_aux = traced_loop
                try:
                    diffusion = model.pipeline.diffusion.forward_test(batch)
                finally:
                    diffusion_process.ddim_sample_loop_with_aux = original_loop
                diffusion_audit = {
                    "protocol": "pure_diffusion_trace",
                    "trace_steps": len(captured),
                    "diffusion_noise_source": args.diffusion_noise_source,
                    "classifier_free_guidance": not args.disable_diffusion_cfg,
                    "first_pred_xstart_vs_regression_max_abs": (
                        float(
                            (
                                captured[0]["pred_xstart"] - regression_x0
                            ).abs().max().item()
                        )
                        if captured
                        else None
                    ),
                }
                decoded = model.endecoder.decode(diffusion["pred_x_start"])
                diffusion_trace_windows[start] = []
                for intermediate in captured:
                    step_decoded = model.endecoder.decode(intermediate["pred_xstart"])
                    diffusion_trace_windows[start].append(
                        {
                            key: (
                                torch.as_tensor(value).detach().cpu()[0]
                                if torch.as_tensor(value).ndim >= 1
                                and torch.as_tensor(value).shape[0] == 1
                                else torch.as_tensor(value).detach().cpu()
                            )
                            for key, value in step_decoded.items()
                        }
                    )
                diffusion_trace_timesteps = list(reversed(diffusion_process.timestep_map))
            elif args.protocol == "pure_diffusion":
                diffusion_process = model.pipeline.diffusion.test_diffusion
                original_loop = diffusion_process.ddim_sample_loop_with_aux

                def noise_controlled_loop(*loop_args, **loop_kwargs):
                    if args.diffusion_noise_source == "regression_seed17":
                        reference = loop_kwargs.get("noise")
                        if reference is None:
                            raise RuntimeError("DDIM sampling did not receive explicit initial noise")
                        loop_kwargs["noise"] = regression_seed17_noise_like(reference)
                    return original_loop(*loop_args, **loop_kwargs)

                diffusion_process.ddim_sample_loop_with_aux = noise_controlled_loop
                try:
                    diffusion = model.pipeline.diffusion.forward_test(batch)
                finally:
                    diffusion_process.ddim_sample_loop_with_aux = original_loop
                diffusion_audit = {
                    "protocol": "pure_diffusion",
                    "diffusion_noise_source": args.diffusion_noise_source,
                    "classifier_free_guidance": not args.disable_diffusion_cfg,
                }
                decoded = model.endecoder.decode(diffusion["pred_x_start"])
            else:
                decoded = regression
                diffusion_audit = {"protocol": "regression"}
            reg_c0 = local_c0_to_sequence_c0(regression, full_t_w2c, start)
            ddim_c0 = local_c0_to_sequence_c0(decoded, full_t_w2c, start)
            windows.append((start, reg_c0, ddim_c0, observed[0].detach().cpu()))
            audit.append({
                "start": start,
                "reviv_offsets": OFFSETS.tolist(),
                "right_detector_features": int(observed[0, :, 1].sum().item()),
                "left_detector_features": int(observed[0, :, 0].sum().item()),
                "requested_right_frames": int(requested_support[:, 1].sum().item()),
                "sampling": diffusion_audit,
            })
            print(f"[window {start:03d}] right={audit[-1]['right_detector_features']}/16 left={audit[-1]['left_detector_features']}/16", flush=True)
    reg, ddim, observed = stitch_windows(windows, length)
    # Mark this as absolute C0 so the standard scorer uses the window-rebased
    # direct orientation instead of the fair-infill anchor rollout.  Observed
    # states are not overwritten by regression in this reconstruction score.
    payload = {
        "schema": "ours_reviv_16rgb_window_reconstruction_v1",
        "encode_type": "cam0_abs_go_abs_transl",
        "regression_decode_dict": reg,
        "diffusion_decode_dict": ddim,
        "observed_hand_mask": torch.zeros_like(observed),
        "condition_observed_hand_mask": observed,
        "window_pred_mano_params_c_regression": camera_regression_windows,
        "window_diffusion_trace_decode_dicts": diffusion_trace_windows,
        "diffusion_trace_original_timesteps": diffusion_trace_timesteps,
        "audit": {"windows": audit, "protocol": args.protocol, "seed": args.seed},
    }
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    (output.with_suffix(".json")).write_text(json.dumps(payload["audit"], indent=2) + "\n")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-sample", type=Path, required=True)
    parser.add_argument("--frontend", type=Path)
    parser.add_argument("--bbox-overlay", type=Path)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--diffusion-noise-source",
        choices=("native", "regression_seed17"),
        default="native",
    )
    parser.add_argument("--disable-diffusion-cfg", action="store_true")
    parser.add_argument("--window-start", type=int, nargs="+")
    parser.add_argument(
        "--protocol",
        choices=(
            "regression",
            "pure_diffusion",
            "pure_diffusion_trace",
            "regression_clamped",
        ),
        default="pure_diffusion",
    )
    return parser.parse_args()


if __name__ == "__main__":
    options = parse_args()
    torch.manual_seed(options.seed)
    result = run(options)
    print(f"saved {result}", flush=True)
