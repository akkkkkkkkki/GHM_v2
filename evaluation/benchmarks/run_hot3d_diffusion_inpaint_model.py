from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import (  # noqa: E402
    compose_config,
    detach_to_cpu,
    instantiate_model,
    load_pt,
    move_to_device,
    normalize_sample_inplace,
    prepare_demo_sample,
    save_json,
    tensor_to_python,
)
from demo.run_demo import squeeze_prediction  # noqa: E402
from model.network.cfg_sampler import ClassifierFreeSampleModel  # noqa: E402
from model.utils.net_utils import length_to_mask  # noqa: E402
from script.eval_metrics.diffusion_steps import (  # noqa: E402
    configure_model_diffusion_steps,
)
from script.eval_metrics.direct_regression import (  # noqa: E402
    build_prediction_payload,
    infer_text,
    resolve_device,
)
from script.eval_metrics.inference_cache import (  # noqa: E402
    cache_fingerprint_matches,
    inference_code_fingerprint,
)
from script.eval_metrics.materialize_reconstruction_samples import (  # noqa: E402
    DEFAULT_EGODEX_RAW_ROOT,
    materialize_one,
)
from script.eval_metrics.run_hot3d_hawor_missing_model import (  # noqa: E402
    attach_visual_sidecar,
    resolve_hot3d_visual_sidecar,
    strict_clear_missing_conditions,
)


PROTOCOL_VERSION = 1
DIFFUSION_INPAINT_RUNNER_PATH = (
    "script/eval_metrics/run_hot3d_diffusion_inpaint_model.py"
)
REGRESSION_CLAMPED = "regression_clamped"
PURE_DIFFUSION = "pure_diffusion"
INFERENCE_PROTOCOLS = (REGRESSION_CLAMPED, PURE_DIFFUSION)
DDIM_INIT_NOISE = "noise"
DDIM_INIT_REGRESSION = "regression"
DDIM_INIT_MODES = (DDIM_INIT_NOISE, DDIM_INIT_REGRESSION)
DEFAULT_CHECKPOINT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/runs/"
    "mix50_direct_mano0_show3d_hot3d_left_camera_from_world_arctic_original_"
    "no_h2o_2gpu_b128_c0ci_selfcons_go100_transl1000_20260815_142918/"
    "checkpoints/epoch259-val_loss_total576.4554.ckpt"
)
DEFAULT_PACKAGES_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled"
)


@lru_cache(maxsize=1)
def diffusion_inpaint_inference_code_fingerprint() -> dict[str, object]:
    return inference_code_fingerprint(
        DIFFUSION_INPAINT_RUNNER_PATH,
        extra_relative_paths=(
            "script/eval_metrics/direct_regression.py",
            "script/eval_metrics/diffusion_steps.py",
        ),
    )


def _as_blh(mask: Any, *, B: int, L: int, name: str) -> torch.Tensor:
    value = torch.as_tensor(mask, dtype=torch.bool)
    if value.ndim == 2 and tuple(value.shape) == (B, L):
        value = value[:, :, None].expand(B, L, 2)
    if value.ndim == 2 and B == 1 and tuple(value.shape) == (L, 2):
        value = value[None]
    if tuple(value.shape) != (B, L, 2):
        raise ValueError(f"Expected {name} shape {(B, L, 2)}, got {tuple(value.shape)}")
    return value


def build_known_hand_mask(inputs: dict[str, Any]) -> torch.Tensor:
    """Return the per-hand frames whose regression motion is clamped."""
    B, L = int(inputs["B"]), int(inputs["L"])
    device = inputs["motion"].device
    condition_mask = inputs.get("condition_mask", {})
    input_mask = _as_blh(
        condition_mask["has_f_imgseq_input_mask"],
        B=B,
        L=L,
        name="condition_mask.has_f_imgseq_input_mask",
    ).to(device)
    bbox_mask = _as_blh(
        inputs.get("mask", {}).get(
            "has_bbx_mask",
            torch.ones(B, L, 2, dtype=torch.bool, device=device),
        ),
        B=B,
        L=L,
        name="mask.has_bbx_mask",
    ).to(device)
    hand_valid = _as_blh(
        inputs.get("mask", {}).get(
            "hand_valid_mask",
            torch.ones(B, L, 2, dtype=torch.bool, device=device),
        ),
        B=B,
        L=L,
        name="mask.hand_valid_mask",
    ).to(device)
    sequence_valid = length_to_mask(inputs["length"], L).to(device=device)
    return input_mask & bbox_mask & hand_valid & sequence_valid[:, :, None]


def build_observed_hand_mask(inputs: dict[str, Any]) -> torch.Tensor:
    """Return observation availability without consulting GT hand validity.

    This is intentionally separate from :func:`build_known_hand_mask`.  The
    historical evaluator treated ``hand_valid_mask`` as part of visibility,
    but that mask comes from the evaluation annotation package.  A detector
    input protocol may only use the bbox/crop masks and sequence length.
    """
    B, L = int(inputs["B"]), int(inputs["L"])
    device = inputs["motion"].device
    condition_mask = inputs.get("condition_mask", {})
    crop = _as_blh(
        condition_mask["has_f_imgseq_input_mask"],
        B=B,
        L=L,
        name="condition_mask.has_f_imgseq_input_mask",
    ).to(device)
    bbox = _as_blh(
        inputs.get("mask", {}).get(
            "has_bbx_mask",
            torch.ones(B, L, 2, dtype=torch.bool, device=device),
        ),
        B=B,
        L=L,
        name="mask.has_bbx_mask",
    ).to(device)
    sequence_valid = length_to_mask(inputs["length"], L).to(device=device)
    return crop & bbox & sequence_valid[:, :, None]


def build_representation_fair_known_motion_mask(
    observed_hand_mask: torch.Tensor,
    endecoder: Any,
    encode_type: str,
) -> torch.Tensor:
    """Build a feature-level clamp mask from detector observations only.

    Absolute per-frame fields are clamped whenever that hand/frame is
    observed.  An adjacent delta at time ``t`` is clamped only when both
    ``t-1`` and ``t`` are observed, because otherwise the delta contains an
    unobserved endpoint.  This keeps absolute-GO and previous-delta-GO models
    from receiving different amounts of information.
    """
    motion_mask = expand_hand_mask_to_motion(
        observed_hand_mask,
        int(endecoder.motion_dim_per_hand),
    )
    if encode_type != "cam0_prev_go_abs_transl":
        return motion_mask

    key = "delta_global_orient_prev_r6d"
    indices = getattr(endecoder, "indices_per_hand", {}).get(key)
    if indices is None:
        raise KeyError(f"{encode_type} endecoder has no {key} indices")
    pair_observed = torch.zeros_like(observed_hand_mask)
    pair_observed[:, 1:] = (
        observed_hand_mask[:, 1:] & observed_hand_mask[:, :-1]
    )
    result = motion_mask.clone()
    per_hand = int(endecoder.motion_dim_per_hand)
    indices = torch.as_tensor(indices, device=result.device, dtype=torch.long)
    for side in range(2):
        result[:, :, indices + side * per_hand] &= pair_observed[:, :, [side]]
    return result


def expand_hand_mask_to_motion(
    known_hand_mask: torch.Tensor,
    motion_dim_per_hand: int,
) -> torch.Tensor:
    """Expand (B,L,2) visibility to the left/right contiguous latent blocks."""
    if known_hand_mask.ndim != 3 or known_hand_mask.shape[-1] != 2:
        raise ValueError(
            f"Expected known hand mask (B,L,2), got {tuple(known_hand_mask.shape)}"
        )
    if motion_dim_per_hand <= 0:
        raise ValueError("motion_dim_per_hand must be positive")
    left = known_hand_mask[:, :, 0:1].expand(
        *known_hand_mask.shape[:2], motion_dim_per_hand
    )
    right = known_hand_mask[:, :, 1:2].expand(
        *known_hand_mask.shape[:2], motion_dim_per_hand
    )
    return torch.cat((left, right), dim=-1)


def clamp_clean_prediction(
    pred_xstart: torch.Tensor,
    known_xstart: torch.Tensor,
    known_motion_mask: torch.Tensor,
) -> torch.Tensor:
    if pred_xstart.shape != known_xstart.shape:
        raise ValueError(
            "pred_xstart and known_xstart shape mismatch: "
            f"{tuple(pred_xstart.shape)} vs {tuple(known_xstart.shape)}"
        )
    if known_motion_mask.shape != pred_xstart.shape:
        raise ValueError(
            "known_motion_mask shape mismatch: "
            f"{tuple(known_motion_mask.shape)} vs {tuple(pred_xstart.shape)}"
        )
    return torch.where(known_motion_mask, known_xstart, pred_xstart)


def resolve_ddim_start(
    diffusion: Any,
    *,
    init_mode: str,
    warm_start_timestep: int | None,
) -> dict[str, int | str | None]:
    """Resolve a requested original timestep onto the active DDIM grid."""
    if init_mode not in DDIM_INIT_MODES:
        raise ValueError(
            f"Unsupported DDIM init mode {init_mode!r}; expected one of {DDIM_INIT_MODES}"
        )

    timestep_map = [
        int(value)
        for value in getattr(
            diffusion,
            "timestep_map",
            range(int(diffusion.num_timesteps)),
        )
    ]
    if len(timestep_map) != int(diffusion.num_timesteps) or not timestep_map:
        raise ValueError(
            "Diffusion timestep_map must contain one entry per active timestep"
        )

    if init_mode == DDIM_INIT_NOISE:
        if warm_start_timestep is not None:
            raise ValueError(
                "warm_start_timestep is only valid with init_mode='regression'"
            )
        start_index = len(timestep_map) - 1
        requested = None
    else:
        if warm_start_timestep is None:
            raise ValueError(
                "init_mode='regression' requires warm_start_timestep"
            )
        requested = int(warm_start_timestep)
        original_num_steps = int(
            getattr(diffusion, "original_num_steps", max(timestep_map) + 1)
        )
        if not 0 <= requested < original_num_steps:
            raise ValueError(
                "warm_start_timestep must be in "
                f"[0, {original_num_steps - 1}], got {requested}"
            )
        # Prefer the lower-noise timestep on an exact-distance tie.
        start_index = min(
            range(len(timestep_map)),
            key=lambda index: (
                abs(timestep_map[index] - requested),
                timestep_map[index],
            ),
        )

    return {
        "init_mode": init_mode,
        "requested_original_timestep": requested,
        "actual_original_timestep": timestep_map[start_index],
        "active_start_index": start_index,
        "skip_timesteps": len(timestep_map) - 1 - start_index,
        "effective_denoise_steps": start_index + 1,
    }


def sample_regression_clamped_diffusion(
    model: Any,
    inputs: dict[str, Any],
    regression_xstart: torch.Tensor,
    known_hand_mask: torch.Tensor,
    *,
    known_motion_mask: torch.Tensor | None = None,
    init_mode: str = DDIM_INIT_NOISE,
    warm_start_timestep: int | None = None,
    progress: bool = False,
) -> tuple[dict[str, torch.Tensor | None], dict[str, Any]]:
    """Sample one full sequence while keeping visible regression x0 fixed.

    ``noise`` preserves the historical behavior: missing motion starts from
    pure noise at the final active diffusion timestep. ``regression`` performs
    a low-noise warm start by drawing q(x_reg, t_start) for the whole motion
    and running only the suffix of the active DDIM grid from t_start to zero.
    """
    diffusion_module = model.pipeline.diffusion
    diffusion = diffusion_module.test_diffusion
    motion = inputs["motion"]
    B, L, D = motion.shape
    if regression_xstart.shape != motion.shape:
        raise ValueError(
            f"Regression x0 shape {tuple(regression_xstart.shape)} != motion {tuple(motion.shape)}"
        )

    if known_motion_mask is None:
        known_motion_mask = expand_hand_mask_to_motion(
            known_hand_mask,
            model.endecoder.motion_dim_per_hand,
        )
    else:
        known_motion_mask = known_motion_mask.to(
            device=motion.device,
            dtype=torch.bool,
        )
    if known_motion_mask.shape != motion.shape:
        raise ValueError(
            f"Expanded known mask {tuple(known_motion_mask.shape)} != motion {tuple(motion.shape)}"
        )

    regression_xstart = regression_xstart.detach()
    f_cond = inputs["f_cond"]
    f_uncond = inputs.get("f_uncond", f_cond)
    vis_mask = length_to_mask(inputs["length"], L)
    denoiser_kwargs = {
        "y": {
            "text": inputs.get("caption", [""] * B),
            "f_cond": f_cond,
            "f_uncond": f_uncond,
            "encoded_text": inputs.get("encoded_text"),
            "scene_tokens": inputs.get("scene_tokens"),
            "has_text_sample": inputs.get("has_text_sample"),
            "has_scene_sample": inputs.get("has_scene_sample"),
            "coord_ratio": inputs.get("coord_ratio"),
            "coord_mask": inputs.get("coord_mask"),
            "has_coord_sample": inputs.get("has_coord_sample"),
            "mano0_tokens": inputs.get("mano0_tokens"),
            "known_motion_mask": known_hand_mask,
            "mask": vis_mask,
            "length": inputs["length"],
        },
        "inputs": inputs,
    }

    if diffusion_module.args.get("use_cfg_sampler_for_gen", False):
        denoiser = ClassifierFreeSampleModel(
            diffusion_module.denoiser,
            strict_text_uncond=bool(
                diffusion_module.args.get("cfg_strict_text_uncond", False)
            ),
        )
        denoiser_kwargs["y"]["scale"] = (
            diffusion_module.model_cfg.diffusion.guidance_param
        )
    else:
        denoiser = diffusion_module.denoiser

    sampler = diffusion_module.model_cfg.diffusion.get("sampler", "ddim")
    if sampler != "ddim":
        raise NotImplementedError(
            f"Regression-clamped infill currently requires DDIM, got {sampler!r}"
        )

    start = resolve_ddim_start(
        diffusion,
        init_mode=init_mode,
        warm_start_timestep=warm_start_timestep,
    )

    force_zero_noise = bool(diffusion_module.args.get("force_zero_noise", False))
    if force_zero_noise:
        unknown_noise = torch.zeros_like(motion)
        known_noise = torch.zeros_like(motion)
    else:
        unknown_noise = torch.randn_like(motion)
        known_noise = torch.randn_like(motion)

    if init_mode == DDIM_INIT_NOISE:
        start_t = torch.full(
            (B,),
            int(start["active_start_index"]),
            dtype=torch.long,
            device=motion.device,
        )
        known_x_t = diffusion.q_sample(
            regression_xstart,
            start_t,
            noise=known_noise,
        )
        initial_noise = torch.where(known_motion_mask, known_x_t, unknown_noise)
        init_image = None
    else:
        # ddim_sample_loop_progressive uses ``initial_noise`` as the epsilon in
        # q_sample(init_image, t_start, epsilon). This initializes every latent
        # from the regression estimate at the requested low-noise level.
        initial_noise = unknown_noise
        init_image = regression_xstart

    def denoised_fn(pred_xstart: torch.Tensor, _t: torch.Tensor) -> torch.Tensor:
        return clamp_clean_prediction(
            pred_xstart,
            regression_xstart,
            known_motion_mask,
        )

    denoise_out = diffusion.ddim_sample_loop_with_aux(
        denoiser,
        motion.shape,
        clip_denoised=False,
        denoised_fn=denoised_fn,
        model_kwargs=denoiser_kwargs,
        skip_timesteps=int(start["skip_timesteps"]),
        init_image=init_image,
        progress=progress,
        dump_steps=None,
        noise=initial_noise,
        const_noise=False,
        eta=diffusion_module.model_cfg.diffusion.ddim_eta,
    )
    pred_xstart = clamp_clean_prediction(
        denoise_out["pred_xstart"],
        regression_xstart,
        known_motion_mask,
    )
    if known_motion_mask.any():
        known_max_error = float(
            (pred_xstart - regression_xstart)[known_motion_mask]
            .abs()
            .max()
            .item()
        )
    else:
        known_max_error = 0.0
    output = {
        "pred_x_start": pred_xstart,
        "pred_cam": denoise_out.get("pred_cam"),
    }
    audit = {
        "batch_size": B,
        "sequence_length": L,
        "motion_dim": D,
        "known_hand_frames": int(known_hand_mask.sum().item()),
        "total_valid_hand_frames": int(
            (length_to_mask(inputs["length"], L)[:, :, None]).expand(B, L, 2).sum().item()
        ),
        "known_latent_values": int(known_motion_mask.sum().item()),
        "known_x0_max_abs_error": known_max_error,
        "diffusion_steps": int(diffusion.num_timesteps),
        "ddim_init_mode": start["init_mode"],
        "warm_start_requested_original_timestep": start[
            "requested_original_timestep"
        ],
        "warm_start_actual_original_timestep": start["actual_original_timestep"],
        "warm_start_active_index": start["active_start_index"],
        "skipped_active_timesteps": start["skip_timesteps"],
        "effective_denoise_steps": start["effective_denoise_steps"],
        "ddim_eta": float(diffusion_module.model_cfg.diffusion.ddim_eta),
    }
    return output, audit


def prediction_current(
    prediction_dir: Path,
    checkpoint_path: Path,
    *,
    inference_protocol: str = REGRESSION_CLAMPED,
    diffusion_steps: int,
    seed: int,
    force: bool,
    ddim_init: str = DDIM_INIT_NOISE,
    warm_start_timestep: int | None = None,
    expected_code_fingerprint: dict[str, object] | None = None,
) -> bool:
    prediction_path = prediction_dir / "predict_output.pt"
    metadata_path = prediction_dir / "diffusion_inpaint_meta.json"
    if force or not prediction_path.is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        cached_checkpoint = Path(str(metadata["checkpoint_path"])).resolve()
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False
    expected_code_fingerprint = (
        diffusion_inpaint_inference_code_fingerprint()
        if expected_code_fingerprint is None
        else expected_code_fingerprint
    )
    if not cache_fingerprint_matches(metadata, expected_code_fingerprint):
        return False
    return (
        cached_checkpoint == checkpoint_path.resolve()
        and int(metadata.get("protocol_version", -1)) == PROTOCOL_VERSION
        and metadata.get("inference_protocol", REGRESSION_CLAMPED)
        == inference_protocol
        and int(metadata.get("diffusion_steps", -1)) == diffusion_steps
        and int(metadata.get("seed", -1)) == seed
        and metadata.get("ddim_init", DDIM_INIT_NOISE) == ddim_init
        and metadata.get("warm_start_timestep") == warm_start_timestep
    )


def run_one(
    model: Any,
    data_dir: Path,
    prediction_dir: Path,
    device: torch.device,
    checkpoint_path: Path,
    *,
    inference_protocol: str = REGRESSION_CLAMPED,
    diffusion_steps: int,
    seed: int,
    ddim_init: str = DDIM_INIT_NOISE,
    warm_start_timestep: int | None = None,
) -> Path:
    sample_path = data_dir / "sample.pt"
    raw_sample = load_pt(sample_path)
    normalize_sample_inplace(raw_sample)
    case_text = infer_text(raw_sample, None)
    batch = prepare_demo_sample(raw_sample, text=case_text, mode="reconstruction")
    batch = move_to_device(batch, device)

    with torch.no_grad():
        model.prepare_batch(batch, mode=None)
        cond_mask_cfg = model.model_cfg.get("condition_mask", {})
        batch = model.create_condition_mask(
            batch,
            cond_mask_cfg=cond_mask_cfg,
            mode=None,
            train=False,
        )
        known_hand_mask = build_known_hand_mask(batch)
        if inference_protocol == REGRESSION_CLAMPED:
            regression_model_output = (
                model.pipeline.diffusion.forward_regression_test(batch)
            )
            regression_outputs = model.pipeline._decode_and_compute_losses(
                batch,
                regression_model_output,
                mode="regression",
                compute_loss=False,
            )
            diffusion_model_output, audit = sample_regression_clamped_diffusion(
                model,
                batch,
                regression_model_output["pred_x_start"],
                known_hand_mask,
                init_mode=ddim_init,
                warm_start_timestep=warm_start_timestep,
            )
        elif inference_protocol == PURE_DIFFUSION:
            # This is the checkpoint's native diffusion inference: the whole
            # motion sequence starts from noise, with no preliminary regression
            # x0 and no visible-motion clamp during DDIM sampling.
            diffusion_model_output = model.pipeline.diffusion.forward_test(batch)
            regression_outputs = None
            audit = {
                "batch_size": int(batch["B"]),
                "sequence_length": int(batch["L"]),
                "motion_dim": int(batch["motion"].shape[-1]),
                "known_hand_frames": int(known_hand_mask.sum().item()),
                "total_valid_hand_frames": int(
                    length_to_mask(batch["length"], int(batch["L"]))[:, :, None]
                    .expand(int(batch["B"]), int(batch["L"]), 2)
                    .sum()
                    .item()
                ),
                "known_latent_values": 0,
                "known_x0_max_abs_error": None,
                "diffusion_steps": diffusion_steps,
                "ddim_eta": float(
                    model.pipeline.diffusion.model_cfg.diffusion.ddim_eta
                ),
            }
        else:
            raise ValueError(f"Unsupported inference protocol: {inference_protocol!r}")
        diffusion_outputs = model.pipeline._decode_and_compute_losses(
            batch,
            diffusion_model_output,
            mode="diffusion",
            compute_loss=False,
        )

    payload_outputs = (
        regression_outputs
        if inference_protocol == REGRESSION_CLAMPED
        else diffusion_outputs
    )
    prediction = build_prediction_payload(
        model,
        batch,
        payload_outputs,
        sample_path,
        case_text,
    )
    prediction["decode_dict"] = diffusion_outputs["decode_dict"]
    prediction["pred_x_start"] = diffusion_model_output["pred_x_start"]
    prediction["mode"] = (
        "reconstruction_diffusion_inpaint_regression_visible"
        if inference_protocol == REGRESSION_CLAMPED
        else "reconstruction_pure_diffusion_masked_conditions"
    )
    prediction["diffusion_inpaint"] = {
        "protocol_version": PROTOCOL_VERSION,
        "inference_protocol": inference_protocol,
        "diffusion_steps": diffusion_steps,
        "seed": seed,
        "ddim_init": ddim_init,
        "warm_start_timestep": warm_start_timestep,
        "known_hand_mask": known_hand_mask,
        "audit": audit,
    }
    squeezed_prediction = squeeze_prediction(detach_to_cpu(prediction))

    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = prediction_dir / "predict_output.pt"
    torch.save(squeezed_prediction, prediction_path)
    torch.save(raw_sample, prediction_dir / "sample.pt")
    save_json(
        prediction_dir / "diffusion_inpaint_meta.json",
        {
            "protocol": (
                "regression_x0_clamped_ddim_inpaint"
                if inference_protocol == REGRESSION_CLAMPED
                else "pure_ddim_masked_condition_reconstruction"
            ),
            "protocol_version": PROTOCOL_VERSION,
            "inference_protocol": inference_protocol,
            "source_data_dir": str(data_dir),
            "source_sample_path": str(sample_path),
            "prediction_path": str(prediction_path),
            "checkpoint_path": str(checkpoint_path),
            "inference_code_fingerprint": (
                diffusion_inpaint_inference_code_fingerprint()
            ),
            "diffusion_steps": diffusion_steps,
            "seed": seed,
            "ddim_init": ddim_init,
            "warm_start_timestep": warm_start_timestep,
            "device": str(device),
            "sample_meta": tensor_to_python(raw_sample.get("meta", {})),
            "audit": audit,
        },
    )
    print(
        f"[diffusion-inpaint:{inference_protocol}] saved {prediction_path} "
        f"known={audit['known_hand_frames']} "
        f"clamp_error={audit['known_x0_max_abs_error']}",
        flush=True,
    )
    return prediction_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run HOT3D reconstruction as regression-visible DDIM inpainting: "
            "known frames are clamped to q(x_reg,t), while missing frames are "
            "sampled jointly in one diffusion pass."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ckpt-path", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--packages-root", type=Path, default=DEFAULT_PACKAGES_ROOT)
    parser.add_argument("--visual-sidecar-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-name", default="hot3d_diffusion_inpaint")
    parser.add_argument("--prediction-name", default="ours_diffusion_inpaint_all")
    parser.add_argument(
        "--inference-protocol",
        choices=INFERENCE_PROTOCOLS,
        default=REGRESSION_CLAMPED,
        help=(
            "regression_clamped first predicts regression x0 and clamps visible "
            "motion during DDIM; pure_diffusion samples the full sequence from "
            "noise without running regression"
        ),
    )
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument(
        "--ddim-init",
        choices=DDIM_INIT_MODES,
        default=DDIM_INIT_NOISE,
        help="Initialize DDIM from full noise or from a noised regression prediction",
    )
    parser.add_argument(
        "--warm-start-timestep",
        type=int,
        help="Original training timestep (0..999) used by regression initialization",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    if args.diffusion_steps <= 0:
        raise ValueError("diffusion-steps must be positive")
    if args.ddim_init == DDIM_INIT_REGRESSION:
        if args.inference_protocol != REGRESSION_CLAMPED:
            raise ValueError(
                "--ddim-init regression requires --inference-protocol regression_clamped"
            )
        if args.warm_start_timestep is None:
            raise ValueError(
                "--ddim-init regression requires --warm-start-timestep"
            )
    elif args.warm_start_timestep is not None:
        raise ValueError("--warm-start-timestep requires --ddim-init regression")
    if (
        args.warm_start_timestep is not None
        and not 0 <= args.warm_start_timestep <= 999
    ):
        raise ValueError("warm-start-timestep must be in [0, 999]")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_by_seq = {str(row["seq"]): row for row in manifest["sequences"]}
    seqs = list(manifest_by_seq)
    if args.seq:
        requested = {str(value).removeprefix("seq_") for value in args.seq}
        unknown = sorted(requested - set(seqs))
        if unknown:
            raise KeyError(f"Sequences are absent from manifest: {unknown}")
        seqs = [seq for seq in seqs if seq in requested]
    if args.limit is not None:
        seqs = seqs[: args.limit]
    seqs = [
        seq
        for index, seq in enumerate(seqs)
        if index % args.shard_count == args.shard_index
    ]
    if not seqs:
        raise ValueError(f"No target sequences in {args.manifest}")

    args.ckpt_path = args.ckpt_path.expanduser().resolve()
    args.packages_root = args.packages_root.expanduser().resolve()
    args.visual_sidecar_root = args.visual_sidecar_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.egodex_raw_root = DEFAULT_EGODEX_RAW_ROOT
    args.out_root = args.output_root / "eval_out"
    args.text = None
    args.config_name = "config"
    args.exp = ""

    pending: list[tuple[str, Path, Path, int]] = []
    strict_totals = {
        "missing": 0,
        "f_imgseq_nonzero_after": 0,
        "has_f_imgseq_after": 0,
        "has_bbx_after": 0,
        "kp2d_conf_after": 0,
    }
    for index, seq in enumerate(seqs, start=1):
        sequence_seed = args.seed + int(seq)
        data_dir = materialize_one(args, "hot3d", "test", seq, args.run_name)
        sidecar_path = resolve_hot3d_visual_sidecar(
            args.visual_sidecar_root,
            "test",
            seq,
        )
        attach_visual_sidecar(data_dir / "sample.pt", sidecar_path)
        strict_stats = strict_clear_missing_conditions(
            data_dir / "sample.pt",
            manifest_by_seq[seq]["frames"],
        )
        for key, value in strict_stats.items():
            strict_totals[key] += value

        prediction_dir = (
            args.output_root
            / "run"
            / "hot3d"
            / "test"
            / f"seq_{seq}"
            / "predictions"
            / args.prediction_name
        )
        if not prediction_current(
            prediction_dir,
            args.ckpt_path,
            inference_protocol=args.inference_protocol,
            diffusion_steps=args.diffusion_steps,
            seed=sequence_seed,
            force=args.force,
            ddim_init=args.ddim_init,
            warm_start_timestep=args.warm_start_timestep,
        ):
            pending.append((seq, data_dir, prediction_dir, sequence_seed))
        if index % 25 == 0 or index == len(seqs):
            print(
                f"[prepare {index}/{len(seqs)}] pending_predictions={len(pending)}",
                flush=True,
            )

    print(f"[strict-clear audit] {strict_totals}", flush=True)
    if any(
        strict_totals[key]
        for key in (
            "f_imgseq_nonzero_after",
            "has_f_imgseq_after",
            "has_bbx_after",
            "kp2d_conf_after",
        )
    ):
        raise RuntimeError(f"Strict missing condition audit failed: {strict_totals}")
    if not pending:
        print("All requested diffusion-inpaint predictions already exist.", flush=True)
        return

    device = resolve_device(args.device)
    config_args = argparse.Namespace(
        exp=None,
        ckpt_path=args.ckpt_path,
        scene_local_repo_path=str(ROOT_DIR / "checkpoint/dinov2"),
        scene_local_checkpoint_path=str(
            ROOT_DIR / "checkpoint/dinov2_vitl14_pretrain.pth"
        ),
        text_local_pretrained_path=str(
            ROOT_DIR
            / "checkpoint/models--t5-3b/snapshots/"
            "bed96aab9ee46012a5046386105ee5fd0ac572f0"
        ),
        text_cache_dir=str(ROOT_DIR / "checkpoint"),
        text_local_files_only=True,
    )
    model, _ = instantiate_model(
        compose_config(config_args),
        args.ckpt_path,
        device,
    )
    configure_model_diffusion_steps(model, args.diffusion_steps)
    for index, (seq, data_dir, prediction_dir, sequence_seed) in enumerate(
        pending,
        start=1,
    ):
        torch.manual_seed(sequence_seed)
        run_one(
            model,
            data_dir,
            prediction_dir,
            device,
            args.ckpt_path,
            inference_protocol=args.inference_protocol,
            diffusion_steps=args.diffusion_steps,
            seed=sequence_seed,
            ddim_init=args.ddim_init,
            warm_start_timestep=args.warm_start_timestep,
        )
        print(f"[predict {index}/{len(pending)}] seq_{seq}", flush=True)

    print(f"run_root={args.output_root / 'run'}", flush=True)


if __name__ == "__main__":
    main()
