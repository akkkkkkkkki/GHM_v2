"""Demo inference script for generating predictions from HDF5 samples.

This script runs inference on HDF5 data and outputs prediction results
for rendering on another machine that has RGB images and HaMeR cache.

Usage:
    python script/demo.py \
        --h5-path /path/to/sample.h5 \
        --ckpt-path /path/to/checkpoint.ckpt \
        --text "reach out to get a toy" \
        --out-dir ./demo_output
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path so demo module can be imported
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from typing import Any

import torch

from dataset.hand_dataset import (
    build_external_imgseq_index,
    external_sidecar_window_bounds,
    external_imgseq_key_candidates,
    load_data,
    load_external_visual_sidecar,
    package_join_key,
    preserve_reference_visual_condition,
    slice_external_visual_sidecar,
)
from demo.common import (
    compose_config,
    instantiate_model,
    normalize_sample_inplace,
    move_to_device,
    add_sequence_batch_dim,
    detach_to_cpu,
    tensor_to_python,
    save_json,
    sample_caption_text,
)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def squeeze_prediction(prediction: dict[str, Any]) -> dict[str, Any]:
    """Remove batch dimension from prediction tensors."""
    squeezed: dict[str, Any] = {}
    for key, value in prediction.items():
        if isinstance(value, dict):
            squeezed[key] = squeeze_prediction(value)
        elif isinstance(value, torch.Tensor) and value.shape[:1] == (1,):
            squeezed[key] = value[0]
        else:
            squeezed[key] = value
    return squeezed


def apply_visual_sidecar(
    sample: dict[str, Any],
    sidecar_path: Path,
) -> None:
    """Atomically replace the bbox-bound visual conditioning bundle."""
    sidecar = load_external_visual_sidecar(sidecar_path)
    length = int(sample["length"])

    f_imgseq = sidecar.get("f_imgseq")
    if torch.is_tensor(f_imgseq) and f_imgseq.ndim > 0:
        external_length = int(f_imgseq.shape[0])
        start, end = external_sidecar_window_bounds(
            sample,
            external_length=external_length,
            sample_length=length,
            key=sidecar_path.stem,
            path=sidecar_path,
        )
        if start != 0 or end != external_length:
            sidecar = slice_external_visual_sidecar(
                sidecar,
                start,
                end,
                external_length,
            )
            f_imgseq = sidecar.get("f_imgseq")
    bbx_xys = sidecar.get("bbx_xys")
    sidecar_mask = sidecar.get("mask")
    if not isinstance(sidecar_mask, dict):
        raise RuntimeError(f"Visual sidecar has no mask group: {sidecar_path}")
    if not torch.is_tensor(f_imgseq) or tuple(f_imgseq.shape) != (length, 2, 1024):
        raise RuntimeError(
            f"Unexpected sidecar f_imgseq shape in {sidecar_path}: "
            f"{getattr(f_imgseq, 'shape', None)}, expected {(length, 2, 1024)}"
        )
    if not torch.is_tensor(bbx_xys) or tuple(bbx_xys.shape) != (length, 2, 3):
        raise RuntimeError(
            f"Unexpected sidecar bbx_xys shape in {sidecar_path}: "
            f"{getattr(bbx_xys, 'shape', None)}, expected {(length, 2, 3)}"
        )

    has_bbx = sidecar_mask.get("has_bbx_mask")
    has_f_imgseq = sidecar_mask.get("has_f_imgseq_mask")
    expected_mask_shape = (length, 2)
    if not torch.is_tensor(has_bbx) or tuple(has_bbx.shape) != expected_mask_shape:
        raise RuntimeError(
            f"Unexpected sidecar has_bbx_mask shape in {sidecar_path}: "
            f"{getattr(has_bbx, 'shape', None)}, expected {expected_mask_shape}"
        )
    if not torch.is_tensor(has_f_imgseq) or tuple(has_f_imgseq.shape) != expected_mask_shape:
        raise RuntimeError(
            f"Unexpected sidecar has_f_imgseq_mask shape in {sidecar_path}: "
            f"{getattr(has_f_imgseq, 'shape', None)}, expected {expected_mask_shape}"
        )

    f_imgseq = f_imgseq.detach().cpu().float()
    bbx_xys = bbx_xys.detach().cpu().float()
    if not bool(torch.isfinite(f_imgseq).all()):
        raise RuntimeError(f"Visual sidecar f_imgseq contains non-finite values: {sidecar_path}")
    if not bool(torch.isfinite(bbx_xys).all()):
        raise RuntimeError(f"Visual sidecar bbx_xys contains non-finite values: {sidecar_path}")

    bbox_mask = has_bbx.detach().cpu().bool() & (bbx_xys[..., 2] > 0)
    feature_mask = (
        has_f_imgseq.detach().cpu().bool()
        & bbox_mask
        & (f_imgseq.abs().sum(dim=-1) > 0)
    )
    preserve_reference_visual_condition(sample)
    mask = sample.setdefault("mask", {})
    hand_valid_mask = mask.get("hand_valid_mask")
    if torch.is_tensor(hand_valid_mask) and tuple(hand_valid_mask.shape) == expected_mask_shape:
        feature_mask &= hand_valid_mask.detach().cpu().bool()

    sample["f_imgseq"] = f_imgseq
    sample["bbx_xys"] = bbx_xys
    mask["has_bbx_mask"] = bbox_mask
    mask["has_f_imgseq_mask"] = feature_mask
    sample["external_imgseq_path"] = str(sidecar_path)
    sample["visual_condition_source"] = sidecar_path.stem


def resolve_visual_sidecar(
    root: Path,
    sample_path: Path,
    sample: dict[str, Any],
) -> Path:
    """Resolve a sidecar root/dataset/split package using the sample join key."""
    meta = sample.get("meta")
    if not isinstance(meta, dict) or not meta.get("dataset_id"):
        raise RuntimeError(
            f"Cannot resolve --visual-sidecar-root without sample.meta.dataset_id: {sample_path}"
        )
    dataset_id = str(meta["dataset_id"])
    split = sample_path.parent.name
    if split not in {"train", "val", "test"}:
        raise RuntimeError(
            f"Cannot infer train/val/test split from sample path: {sample_path}"
        )
    package_dataset = sample_path.parent.parent.name
    dataset_aliases = list(dict.fromkeys((package_dataset, dataset_id)))
    join_keys = [sample_path.stem]
    try:
        join_keys.append(package_join_key(sample))
    except (KeyError, TypeError, ValueError):
        pass
    meta = sample.get("meta", {})
    if isinstance(meta, dict):
        for field in ("seq_idx", "seq_id"):
            if field in meta and not isinstance(meta[field], (dict, list, tuple)):
                join_keys.append(str(meta[field]))
        if dataset_id == "arctic" and "setup" in meta and "seq_id" in meta:
            join_keys.append(f"{meta['setup']}_{meta['seq_id']}")
        if dataset_id == "hoi4d" and "extrinsics_sidecar_meta_json" in meta:
            try:
                sidecar_meta = json.loads(str(meta["extrinsics_sidecar_meta_json"]))
                clip_id = sidecar_meta.get("clip_id")
                if clip_id:
                    join_keys.extend((str(clip_id), str(clip_id).replace("/", "_")))
            except (json.JSONDecodeError, TypeError):
                pass
    join_keys = list(dict.fromkeys(str(key) for key in join_keys))
    candidates = tuple(
        directory / filename
        for dataset_alias in dataset_aliases
        for directory in (root / dataset_alias / split,)
        for join_key in join_keys
        for filename in (f"{join_key}.h5", f"{dataset_id}_{join_key}.h5")
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    # Sidecars use several incompatible filename conventions. Their source_h5
    # metadata is indexed as seq_N, giving an exact fallback for every dataset.
    for dataset_alias in dataset_aliases:
        external_index = build_external_imgseq_index(dataset_alias, root, split)
        for join_key in join_keys:
            for key in external_imgseq_key_candidates(sample, join_key):
                candidate = external_index.get(key)
                if candidate is not None:
                    return candidate
    details = "\n  ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"No visual sidecar found for {sample_path}. Tried direct candidates:\n  "
        f"{details}\nand indexed aliases: {join_keys}"
    )


def build_prediction_payload(
    model: Any,
    batch: dict[str, Any],
    outputs: dict[str, Any],
    sample_path: Path,
    text: str,
    mode: str,
) -> dict[str, Any]:
    """Build prediction payload matching run_demo.py structure."""
    decode_dict = outputs.get("decode_dict")
    if decode_dict is None:
        raise RuntimeError("Model output is missing decode_dict.")

    model_output = outputs.get("model_output", {})
    pred_cam = model_output.get("pred_cam")

    pred_mano_params_c = None
    camera_translation_missing = pred_cam is None
    if pred_cam is not None:
        pred_cam = pred_cam.clone()
        pred_cam[..., 0].clamp_(min=0.5)
        pred_mano_params_c = model.endecoder.get_mano_params_incam(
            decode_dict=decode_dict,
            pred_cam=pred_cam,
            bbx_xys=batch["bbx_xys"],
            K_fullimg=batch["K_fullimg"],
        )
    else:
        pred_mano_params_c = {
            "hand_pose": decode_dict["hand_pose"],
            "betas": decode_dict["betas"],
            "global_orient": decode_dict["global_orient"],
            "transl": torch.zeros_like(batch["mano_params_c"]["transl"]),
        }

    with torch.no_grad():
        pred_geom_c = model.endecoder.mano_forward(**pred_mano_params_c)

    # Get MANO faces for rendering (fixed topology, not model weights)
    left_faces = model.endecoder.mano_layer_left.get_mano_closed_faces()
    right_faces = model.endecoder.mano_layer_right.get_mano_closed_faces()
    if isinstance(left_faces, torch.Tensor):
        left_faces = left_faces.detach().cpu()
    if isinstance(right_faces, torch.Tensor):
        right_faces = right_faces.detach().cpu()

    payload = {
        "decode_dict": decode_dict,
        "pred_mano_params_c": pred_mano_params_c,
        "pred_geom_c": pred_geom_c,
        "pred_cam": pred_cam,
        "camera_translation_missing": camera_translation_missing,
        "text": text,
        "mode": mode,
        "sample_path": str(sample_path),
        "sample_meta": batch.get("meta", {}),
        "left_faces": left_faces,
        "right_faces": right_faces,
    }
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GENHAND inference on HDF5 sample and output predictions for rendering.",
    )
    parser.add_argument("--h5-path", type=Path, required=True, help="Input HDF5 file")
    parser.add_argument(
        "--visual-sidecar",
        type=Path,
        default=None,
        help=(
            "Optional HDF5 sidecar providing a bound f_imgseq + bbx_xys + mask "
            "bundle. The bundle atomically replaces the base sample conditioning."
        ),
    )
    parser.add_argument(
        "--visual-sidecar-root",
        type=Path,
        default=None,
        help=(
            "Optional sidecar root laid out as root/dataset/split/<join_key>.h5. "
            "Mutually exclusive with --visual-sidecar."
        ),
    )
    parser.add_argument("--ckpt-path", type=Path, required=True, help="Model checkpoint")
    parser.add_argument("--text", type=str, default=None, help="Text prompt (optional if sample has text_embed)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./demo_out"),
        help="Output directory for prediction results",
    )
    parser.add_argument(
        "--exact-out-dir",
        action="store_true",
        default=False,
        help="Write outputs directly into --out-dir instead of adding an auto-named subdirectory.",
    )
    parser.add_argument(
        "--mode",
        choices=[
            "generation",
            "generation_cliffcam",
            "generation_wrist",
            "reconstruction",
            "trajectory",
        ],
        default="generation",
        help="Inference mode",
    )
    parser.add_argument(
        "--disable-kp2d",
        action="store_true",
        help="Disable the kp2d condition during reconstruction inference.",
    )
    parser.add_argument(
        "--disable-camera-motion",
        action="store_true",
        help=(
            "Mask both f_cam_angvel and f_cam_tvel during inference. This marks "
            "camera motion as unavailable rather than pretending it is zero."
        ),
    )
    parser.add_argument(
        "--reconstruction-inference-mode",
        choices=["regression", "diffusion"],
        default=None,
        help="Override how reconstruction inference is run.",
    )
    parser.add_argument("--seed", type=int, default=1234, help="Torch random seed for inference sampling.")
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help=(
            "Override model.pipeline.model_cfg.diffusion.guidance_param for "
            "this inference run without changing the saved run config."
        ),
    )
    parser.add_argument(
        "--generation-diffusion-steps",
        type=int,
        default=None,
        help=(
            "Override the number of DDIM steps used by generation modes "
            "without changing the saved run config."
        ),
    )
    parser.add_argument(
        "--cfg-strict-text-uncond",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override model.pipeline.args.cfg_strict_text_uncond for this "
            "inference run."
        ),
    )
    parser.add_argument(
        "--force-zero-noise",
        action="store_true",
        default=os.environ.get("EVAL_FORCE_ZERO_NOISE", "0").lower()
        in {"1", "true", "yes", "on"},
        help=(
            "Replace the initial generation diffusion noise with zeros. "
            "Can also be enabled with EVAL_FORCE_ZERO_NOISE=1."
        ),
    )
    parser.add_argument("--device", default="cuda", help="Device to run inference on")
    parser.add_argument(
        "--config-name",
        type=str,
        default="config",
        help="Hydra config name under conf/ without the .yaml suffix.",
    )
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        help=(
            "Optional experiment config name under conf/experiment, or a yaml path. "
            "When omitted, infer resolved_config.yaml from --ckpt-path."
        ),
    )
    parser.add_argument("--scene-local-repo-path", type=str, default=None)
    parser.add_argument("--scene-local-checkpoint-path", type=str, default=None)
    parser.add_argument("--text-local-pretrained-path", type=str, default=None)
    parser.add_argument("--text-cache-dir", type=str, default=None)
    parser.add_argument("--text-local-files-only", action="store_true", default=False)
    return parser.parse_args()


# Dataset name to pred_cam_stats_key mapping
DATASET_TO_PRED_CAM_STATS_KEY = {
    "taco": "taco",
    "oakink1": "oakink1",
    "oakink2": "oakink2",
    "oakink2clip": "oakink2clip",
    "hoi4d": "hoi4d",
}


def infer_dataset_from_h5_path(h5_path: Path) -> str | None:
    """Infer dataset name from H5 file path."""
    parts = h5_path.parts
    split_names = {"train", "val", "test"}
    for i, part in enumerate(parts):
        if part in split_names and i > 0:
            return parts[i - 1]
    return None


def main() -> None:
    args = parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load HDF5 data first to know if sample has text_embed
    print(f"Loading data from: {args.h5_path}")
    sample = load_data(args.h5_path)
    if args.visual_sidecar is not None and args.visual_sidecar_root is not None:
        raise ValueError("Pass only one of --visual-sidecar and --visual-sidecar-root")
    if args.visual_sidecar_root is not None:
        args.visual_sidecar = resolve_visual_sidecar(
            args.visual_sidecar_root,
            args.h5_path,
            sample,
        )
    if args.visual_sidecar is not None:
        print(f"Applying visual sidecar: {args.visual_sidecar}")
        apply_visual_sidecar(sample, args.visual_sidecar)

    # Determine text source and suffix
    text_source = None
    if args.text is not None:
        text_source = "text"
        # Sanitize text for use in directory name (take first 30 chars, replace invalid chars)
        import re
        safe_text = re.sub(r"[^0-9A-Za-z_.-]", "_", args.text[:30]).strip("._")
        text_suffix = f"__text_{safe_text}"
    elif sample.get("text_embed") is not None or sample.get("text_embeds") is not None:
        text_source = "embed"
        text_suffix = "__embed"
    else:
        text_source = None
        text_suffix = "__notext"

    # Create output directory with subdir based on dataset, h5 filename, mode, and text source
    sample_name = args.h5_path.stem
    # Infer dataset name from h5 path (e.g., /path/to/dataset/split/file.h5 -> dataset)
    parts = args.h5_path.parts
    if len(parts) >= 2:
        # Check if parent is a split directory (train/val/test)
        split_names = {"train", "val", "test"}
        parent_name = args.h5_path.parent.name
        if parent_name in split_names and len(parts) >= 3:
            dataset_name = parts[-3]
        else:
            dataset_name = parts[-2]
    else:
        dataset_name = "unknown"
    if not args.exact_out_dir:
        kp2d_suffix = "__no_kp2d" if args.disable_kp2d else ""
        args.out_dir = args.out_dir / f"{dataset_name}__{sample_name}__{args.mode}{kp2d_suffix}{text_suffix}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Process text_embeds -> text_embed (simple: pick first option).  If the
    # caller provides --text, do not keep precomputed embeddings from the h5:
    # GENHAND.prepare_batch() prioritizes text_embed over caption, so keeping
    # it would silently ignore the supplied prompt.
    text_option_index = 0  # Default to first option
    text_caption = None  # Caption text for the selected option
    if args.text is not None:
        sample.pop("text_embed", None)
        sample.pop("text_embeds", None)
        sample.pop("text_options", None)
    elif "text_embeds" in sample:
        text_embeds = sample["text_embeds"]
        text_options = sample.get("text_options", [])
        # Handle case where text_options might be stored as a string (Python repr format)
        if isinstance(text_options, str):
            import ast
            try:
                text_options = ast.literal_eval(text_options)
            except (ValueError, SyntaxError):
                text_options = [text_options]
        if torch.is_tensor(text_embeds) and text_embeds.ndim == 3:
            sample["text_embed"] = text_embeds[0]  # Use first option
            text_option_index = 0
            # Get corresponding caption text
            if text_option_index < len(text_options):
                text_caption = str(text_options[text_option_index])
        else:
            sample["text_embed"] = torch.zeros(77, 1024, dtype=torch.float32)
            text_option_index = -1
        sample.pop("text_embeds", None)

    # Ensure caption is a list
    if isinstance(sample.get("caption"), str):
        sample["caption"] = [sample["caption"]]

    # Prepare sample for inference
    normalize_sample_inplace(sample)

    # Determine text to use
    text_source = None  # Track where the text came from
    if args.text is not None:
        # Use provided text, override sample caption
        sample["caption"] = [args.text]
        sample["has_text"] = torch.tensor(bool(args.text.strip()), dtype=torch.bool)
        text_for_payload = args.text
        text_source = "provided"  # User provided text
    else:
        # Use existing text embedding from sample if available
        if sample.get("text_embed") is not None:
            print("Using existing text_embed from sample")
            text_source = "sample_embed"  # Using sample's pre-computed embedding
            text_for_payload = text_caption or sample_caption_text(sample)
        else:
            text_for_payload = sample_caption_text(sample)

    # Ensure has_text is a torch tensor (could be numpy from HDF5 load)
    if not isinstance(sample.get("has_text"), torch.Tensor):
        sample["has_text"] = torch.tensor(sample.get("has_text", False), dtype=torch.bool)

    has_text_value = bool(sample["has_text"].detach().cpu().item())
    needs_text_encoding = (
        sample.get("text_embed") is None
        and has_text_value
        and bool(text_for_payload)
    )
    if sample.get("text_embed") is None and not needs_text_encoding:
        # Generation still prepares the text branch.  For no-text samples, pass
        # an explicit zero embedding so checkpoints saved with load_llm=false do
        # not try to call an unloaded T5 encoder.
        sample["caption"] = [""]
        sample["has_text"] = torch.tensor(False, dtype=torch.bool)
        sample.setdefault("mask", {})["has_text"] = False
        sample["text_embed"] = torch.zeros(77, 1024, dtype=torch.float32)
        text_for_payload = ""
        text_source = "none"

    sample["mode"] = args.mode

    # Add batch dimension
    batch = add_sequence_batch_dim(sample)

    batch = move_to_device(batch, device)

    if args.disable_camera_motion:
        camera_reference = batch.get("cam_tvel")
        if camera_reference is None:
            camera_reference = batch.get("cam_angvel")
        if not torch.is_tensor(camera_reference) or camera_reference.ndim < 2:
            raise RuntimeError(
                "--disable-camera-motion requires batched cam_tvel or cam_angvel"
            )
        batch.setdefault("condition_mask", {})["has_cam_mask"] = torch.zeros(
            camera_reference.shape[:2],
            dtype=torch.bool,
            device=camera_reference.device,
        )

    # Load model
    print(f"Loading model from: {args.ckpt_path}")
    cfg = compose_config(args)
    if args.generation_diffusion_steps is not None:
        if args.generation_diffusion_steps <= 0:
            raise ValueError("--generation-diffusion-steps must be positive")
        cfg.model.pipeline.model_cfg.diffusion.gen_only_test_timestep_respacing = str(
            args.generation_diffusion_steps
        )
        print(
            "Generation DDIM steps override: "
            f"{args.generation_diffusion_steps}"
        )
    if args.guidance_scale is not None:
        cfg.model.pipeline.model_cfg.diffusion.guidance_param = float(
            args.guidance_scale
        )
        print(f"CFG guidance scale override: {args.guidance_scale}")
    if args.cfg_strict_text_uncond is not None:
        cfg.model.pipeline.args.cfg_strict_text_uncond = bool(
            args.cfg_strict_text_uncond
        )
        print(
            "CFG strict text unconditional override: "
            f"{args.cfg_strict_text_uncond}"
        )
    if args.force_zero_noise:
        cfg.model.pipeline.args.force_zero_noise = True
        print("Generation initial noise override: all zeros")
    if needs_text_encoding:
        text_cfg = cfg.model.model_cfg.get("text_encoder")
        if text_cfg is None:
            raise RuntimeError(
                "Text encoding was requested, but model_cfg.text_encoder is missing."
            )
        text_cfg.load_llm = True

    model, _ = instantiate_model(cfg, args.ckpt_path, device)

    if needs_text_encoding:
        print("Encoding text prompt in demo.py...")
        with torch.no_grad():
            batch["text_embed"] = model.encode_text(
                batch.get("caption"),
                batch.get("has_text"),
            )
        sample["text_embed"] = batch["text_embed"][0].detach().cpu()
        print(sample["text_embed"].shape)

    # Convert HDF5 sample to PT for transfer to render machine.  Save this
    # after optional text encoding so sample.pt reflects the actual prompt
    # embedding used for inference.
    sample_pt_path = args.out_dir / "sample.pt"
    torch.save(sample, sample_pt_path)
    print(f"Saved sample.pt for transfer to render machine")

    # Run inference
    print("Running inference...")
    set_seed(args.seed)
    with torch.no_grad():
        outputs = model.predict(batch)

    # Build prediction payload
    prediction = build_prediction_payload(
        model, batch, outputs, args.h5_path, text_for_payload, args.mode
    )

    # Convert to CPU and squeeze batch dimension
    prediction_cpu = detach_to_cpu(prediction)
    squeezed_prediction = squeeze_prediction(prediction_cpu)

    # Save prediction output
    predict_output_path = args.out_dir / "predict_output.pt"
    torch.save(squeezed_prediction, predict_output_path)
    print(f"Saved prediction to: {predict_output_path}")

    # Save sample info JSON
    sample_info = {
        "sample_path": str(args.h5_path),
        "visual_sidecar": (
            str(args.visual_sidecar) if args.visual_sidecar is not None else None
        ),
        "visual_condition_source": sample.get("visual_condition_source"),
        "length": int(sample["length"]),
        "mode": args.mode,
        "disable_kp2d": args.disable_kp2d,
        "disable_camera_motion": args.disable_camera_motion,
        "reconstruction_inference_mode": cfg.model.model_cfg.get(
            "reconstruction_inference_mode", None
        ),
        "seed": args.seed,
        "guidance_scale": float(
            cfg.model.pipeline.model_cfg.diffusion.guidance_param
        ),
        "cfg_strict_text_uncond": bool(
            cfg.model.pipeline.args.get("cfg_strict_text_uncond", False)
        ),
        "force_zero_noise": bool(args.force_zero_noise),
        "config_name": args.config_name,
        "exp": args.exp,
        "resolved_config_path": getattr(args, "resolved_config_path", None),
        "in_attr": list(cfg.model.pipeline.args.in_attr),
        "text_source": text_source,
        "text": text_for_payload if text_for_payload else None,
        "text_option_index": text_option_index if text_source == "sample_embed" else None,
        "meta": tensor_to_python(sample.get("meta", {})),
        "keys": sorted(sample.keys()),
    }
    sample_info_path = args.out_dir / "input_sample.info.json"
    save_json(sample_info_path, sample_info)
    print(f"Saved sample info to: {sample_info_path}")

    print(f"\nOutput directory: {args.out_dir}")
    print("Transfer to render machine:")
    print(f"  - {predict_output_path}")
    print(f"  - {sample_pt_path}")
    print(f"  - {sample_info_path}")


if __name__ == "__main__":
    main()
