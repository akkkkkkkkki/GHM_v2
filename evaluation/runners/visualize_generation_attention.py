"""Visualize generation-time scene-patch and text-token cross-attention.

The script captures only the final (t=0) conditional denoiser call. Attention
is averaged over heads inside RoPEAttention before it is moved to CPU.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import load_data  # noqa: E402
from demo.common import (  # noqa: E402
    compose_config,
    instantiate_model,
    move_to_device,
    normalize_sample_inplace,
    prepare_demo_sample,
    save_json,
)
from model.network.attention_capture import AttentionRecorder  # noqa: E402


GENERATION_MODES = ("generation", "generation_cliffcam", "generation_wrist")
ATTENTION_KEY_MARKERS = (
    ".context_ca_layers.",
    ".text_ca_layers.",
    ".scene_ca_layers.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run GENHAND generation and visualize final conditional "
            "motion-to-scene/text cross-attention."
        )
    )
    parser.add_argument("--h5-path", type=Path, required=True)
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    parser.add_argument("--mode", choices=GENERATION_MODES, default="generation")
    parser.add_argument(
        "--frame-idx",
        type=int,
        default=None,
        help="Also save a scene-attention overlay for one generated motion frame.",
    )
    parser.add_argument("--overlay-alpha", type=float, default=0.45)
    parser.add_argument("--config-name", type=str, default="config")
    parser.add_argument("--exp", type=str, default=None)
    parser.add_argument("--scene-local-repo-path", type=str, default=None)
    parser.add_argument("--scene-local-checkpoint-path", type=str, default=None)
    parser.add_argument("--text-local-pretrained-path", type=str, default=None)
    parser.add_argument("--text-cache-dir", type=str, default=None)
    parser.add_argument(
        "--text-local-files-only",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Use --device cpu or auto.")
    return torch.device(name)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_raw_sample(raw_sample: dict[str, Any], text: str) -> dict[str, Any]:
    if not text.strip():
        raise ValueError("--text must be non-empty for text-attention visualization.")
    if "first_img" not in raw_sample:
        raise KeyError("Sample is missing first_img.")
    if "xyzmap" not in raw_sample:
        raise KeyError("Sample is missing xyzmap; first_img does not enter SceneEncoder without it.")

    sample = dict(raw_sample)
    for key in (
        "text_embed",
        "text_embeds",
        "text_options",
        "text_row",
        "text_option_coord_state",
        "text_option_group_id",
        "coord_ratio",
        "coord_mask",
        "has_coord",
        "scene_first_img",
        "scene_xyzmap",
    ):
        sample.pop(key, None)
    normalize_sample_inplace(sample)
    return sample


def validate_attention_checkpoint_load(incompatible: dict[str, list[str]]) -> None:
    relevant_missing = [
        key
        for key in incompatible.get("missing_keys", [])
        if any(marker in key for marker in ATTENTION_KEY_MARKERS)
    ]
    relevant_unexpected = [
        key
        for key in incompatible.get("unexpected_keys", [])
        if any(marker in key for marker in ATTENTION_KEY_MARKERS)
    ]
    if relevant_missing or relevant_unexpected:
        raise RuntimeError(
            "Checkpoint/config cross-attention architecture mismatch. "
            f"missing={relevant_missing[:8]}, unexpected={relevant_unexpected[:8]}. "
            "Use the checkpoint's resolved_config.yaml or the matching --exp."
        )


def _layer_index(name: str) -> int:
    return int(name.rsplit("_", 1)[-1])


def stack_records(
    recorder: AttentionRecorder,
    prefix: str,
) -> tuple[torch.Tensor, list[str]]:
    names = sorted(
        (name for name in recorder.records if name.startswith(f"{prefix}.layer_")),
        key=_layer_index,
    )
    if not names:
        raise RuntimeError(f"No captured {prefix} cross-attention records.")
    tensors = [recorder.records[name]["attention"] for name in names]
    if any(tensor.shape[0] != 1 for tensor in tensors):
        raise ValueError("Visualization requires batch size 1.")
    shapes = {tuple(tensor.shape) for tensor in tensors}
    if len(shapes) != 1:
        raise ValueError(f"{prefix} attention layers have inconsistent shapes: {sorted(shapes)}")
    return torch.stack([tensor[0] for tensor in tensors], dim=0), names


def coordinate_context(
    denoiser: Any,
    batch: dict[str, Any],
) -> tuple[int, list[str], list[list[float] | None], list[bool]]:
    if getattr(denoiser, "coord_token_mode", "none") != "append_text":
        return 0, [], [], []

    coord_ratio = batch.get("coord_ratio")
    coord_mask = batch.get("coord_mask")
    has_coord_sample = batch.get("has_coord_sample")
    count = int(coord_ratio.shape[1]) if torch.is_tensor(coord_ratio) else 0
    slot_count = max(count, 1)
    sample_has_coord = (
        bool(has_coord_sample[0].detach().cpu().item())
        if torch.is_tensor(has_coord_sample)
        else False
    )

    labels = []
    values: list[list[float] | None] = []
    valid_values = []
    for index in range(slot_count):
        has_value = count > index
        value = (
            [float(v) for v in coord_ratio[0, index].detach().cpu().tolist()]
            if has_value
            else None
        )
        mask_valid = (
            bool(coord_mask[0, index].detach().cpu().item())
            if has_value and torch.is_tensor(coord_mask)
            else False
        )
        is_valid = sample_has_coord and mask_valid
        if is_valid and value is not None:
            label = f"[coord_{index}=<{value[0]:.3f},{value[1]:.3f}>]"
        elif index == 0:
            label = "[coord_null]"
        else:
            label = f"[coord_{index}_masked]"
        labels.append(label)
        values.append(value)
        valid_values.append(is_valid)

    return slot_count, labels, values, valid_values


def split_captured_attention(
    denoiser: Any,
    recorder: AttentionRecorder,
    *,
    text_context_count: int,
    scene_context_count: int,
) -> tuple[torch.Tensor, list[str], torch.Tensor, list[str], dict[str, Any]]:
    strategy = str(getattr(denoiser, "context_ca_strategy", "split"))
    diagnostics: dict[str, Any] = {"context_ca_strategy": strategy}

    if strategy == "split":
        text_attention, text_layers = stack_records(recorder, "text")
        scene_attention, scene_layers = stack_records(recorder, "scene")
        if text_attention.shape[-1] != text_context_count:
            raise ValueError(
                f"Expected {text_context_count} text context tokens, "
                f"captured {text_attention.shape[-1]}"
            )
        if scene_attention.shape[-1] != scene_context_count:
            raise ValueError(
                f"Expected {scene_context_count} scene context tokens, "
                f"captured {scene_attention.shape[-1]}"
            )
        diagnostics["text_full_row_sum"] = row_sum_stats(text_attention)
        diagnostics["scene_full_row_sum"] = row_sum_stats(scene_attention)
        return text_attention, text_layers, scene_attention, scene_layers, diagnostics

    if strategy == "joint":
        context_attention, context_layers = stack_records(recorder, "context")
        expected = text_context_count + scene_context_count
        if context_attention.shape[-1] != expected:
            raise ValueError(
                f"Expected {expected} joint context tokens "
                f"({text_context_count} text + {scene_context_count} scene), "
                f"captured {context_attention.shape[-1]}"
            )
        text_attention = context_attention[..., :text_context_count]
        scene_attention = context_attention[
            ...,
            text_context_count : text_context_count + scene_context_count,
        ]
        diagnostics["joint_full_row_sum"] = row_sum_stats(context_attention)
        return (
            text_attention,
            context_layers,
            scene_attention,
            context_layers,
            diagnostics,
        )

    raise ValueError(f"Unsupported context_ca_strategy={strategy!r}")


def row_sum_stats(attention: torch.Tensor) -> dict[str, float]:
    row_sum = attention.sum(dim=-1)
    return {
        "min": float(row_sum.min().item()),
        "mean": float(row_sum.mean().item()),
        "max": float(row_sum.max().item()),
    }


def image_to_rgb_uint8(image: Any) -> np.ndarray:
    if torch.is_tensor(image):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"Expected HWC RGB image, got {tuple(image.shape)}")
    image = image[..., :3]
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if image.size and float(np.nanmax(image)) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(image)


def normalize_heatmap(heatmap: torch.Tensor | np.ndarray) -> np.ndarray:
    if torch.is_tensor(heatmap):
        heatmap = heatmap.detach().float().cpu().numpy()
    heatmap = np.asarray(heatmap, dtype=np.float32)
    finite = heatmap[np.isfinite(heatmap)]
    if finite.size == 0:
        return np.zeros_like(heatmap, dtype=np.float32)
    low, high = np.quantile(finite, [0.02, 0.98])
    if not math.isfinite(float(high - low)) or high - low < 1e-12:
        return np.zeros_like(heatmap, dtype=np.float32)
    return np.clip((heatmap - low) / (high - low), 0.0, 1.0)


def save_overlay(
    path: Path,
    image_rgb: np.ndarray,
    patch_heatmap: torch.Tensor,
    *,
    alpha: float,
) -> None:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    heatmap = normalize_heatmap(patch_heatmap)
    height, width = image_rgb.shape[:2]
    heatmap = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_CUBIC)
    color_bgr = cv2.applyColorMap(
        np.clip(heatmap * 255.0, 0.0, 255.0).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    overlay = np.clip(
        image_rgb.astype(np.float32) * (1.0 - alpha)
        + color_rgb.astype(np.float32) * alpha,
        0.0,
        255.0,
    ).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def save_scene_grid(path: Path, patch_heatmap: torch.Tensor, title: str) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    image = axis.imshow(patch_heatmap.detach().cpu().numpy(), cmap="turbo")
    axis.set_title(title)
    axis.set_xlabel("scene patch x")
    axis.set_ylabel("scene patch y")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_text_heatmap(
    path: Path,
    attention: torch.Tensor,
    labels: list[str],
    title: str,
) -> None:
    array = attention.detach().float().cpu().numpy()
    height = max(6.0, min(22.0, 3.0 + array.shape[0] * 0.10))
    width = max(10.0, min(26.0, 4.0 + array.shape[1] * 0.42))
    figure, axis = plt.subplots(figsize=(width, height))
    image = axis.imshow(array, aspect="auto", interpolation="nearest", cmap="magma")
    axis.set_title(title)
    axis.set_xlabel("text / coordinate token")
    axis.set_ylabel("generated motion frame")
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=90, fontsize=8)
    max_y_ticks = 20
    y_step = max(1, math.ceil(array.shape[0] / max_y_ticks))
    y_ticks = np.arange(0, array.shape[0], y_step)
    axis.set_yticks(y_ticks)
    axis.set_yticklabels([str(int(index)) for index in y_ticks])
    figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_token_bar(
    path: Path,
    importance: torch.Tensor,
    labels: list[str],
) -> None:
    values = importance.detach().float().cpu().numpy()
    width = max(10.0, min(26.0, 4.0 + len(labels) * 0.42))
    figure, axis = plt.subplots(figsize=(width, 6))
    axis.bar(np.arange(len(labels)), values)
    axis.set_title("Text-token attention averaged over layers and motion frames")
    axis.set_ylabel("mean attention")
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=90, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def tokenizer_labels(
    model: Any,
    text: str,
    max_text_len: int,
) -> tuple[list[int], list[str], list[int]]:
    if model.tokenizer is None:
        raise RuntimeError("Text tokenizer is unavailable; enable/load the checkpoint's T5 tokenizer.")
    encoded = model.tokenizer.batch_encode_plus(
        [text],
        return_tensors="pt",
        padding="max_length",
        max_length=max_text_len,
        truncation=True,
    )
    input_ids = encoded.input_ids[0].tolist()
    attention_mask = encoded.attention_mask[0].bool()
    valid_indices = attention_mask.nonzero(as_tuple=False).flatten().tolist()
    tokens = model.tokenizer.convert_ids_to_tokens(input_ids)
    return input_ids, [str(tokens[index]) for index in valid_indices], valid_indices


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw_sample = prepare_raw_sample(load_data(args.h5_path), args.text)
    first_img_rgb = image_to_rgb_uint8(raw_sample["first_img"])
    cv2.imwrite(
        str(args.out_dir / "first_img.png"),
        cv2.cvtColor(first_img_rgb, cv2.COLOR_RGB2BGR),
    )
    batch = prepare_demo_sample(raw_sample, text=args.text, mode=args.mode)
    batch = move_to_device(batch, device)

    cfg = compose_config(args)
    text_cfg = cfg.model.model_cfg.get("text_encoder")
    if text_cfg is None:
        raise RuntimeError("model_cfg.text_encoder is required for text visualization.")
    text_cfg.load_llm = True

    model, incompatible = instantiate_model(cfg, args.ckpt_path, device)
    validate_attention_checkpoint_load(incompatible)
    denoiser = model.pipeline.diffusion.denoiser
    recorder = AttentionRecorder(
        target_branch="conditional",
        target_timestep=0.0,
    )
    denoiser.set_attention_recorder(recorder)

    set_seed(args.seed)
    try:
        with torch.no_grad():
            model.predict(batch)
    finally:
        denoiser.set_attention_recorder(None)

    if not recorder.records:
        raise RuntimeError(
            "No attention was captured at conditional t=0. "
            "Confirm this checkpoint uses DDIM generation and RoPE cross-attention."
        )
    if batch.get("scene_tokens") is None:
        raise RuntimeError("Generation produced no scene tokens.")
    if not bool(batch["has_scene_sample"][0].detach().cpu().item()):
        raise RuntimeError("Scene condition is masked for this sample.")
    if not bool(batch["has_text_sample"][0].detach().cpu().item()):
        raise RuntimeError("Text condition is masked for this sample.")

    base_text_count = int(batch["encoded_text"].shape[1])
    coord_count, coord_labels, coord_values, coord_valid = coordinate_context(
        denoiser,
        batch,
    )
    text_context_count = base_text_count + coord_count
    scene_patch_count = int(batch["scene_tokens"].shape[2])
    mano_tokens = batch.get("mano0_tokens")
    mano_count = int(mano_tokens.shape[1]) if torch.is_tensor(mano_tokens) else 0
    scene_context_count = scene_patch_count + mano_count

    (
        text_attention,
        text_layer_names,
        scene_attention,
        scene_layer_names,
        diagnostics,
    ) = split_captured_attention(
        denoiser,
        recorder,
        text_context_count=text_context_count,
        scene_context_count=scene_context_count,
    )

    valid_frames = min(
        int(batch["length"][0].detach().cpu().item()),
        int(scene_attention.shape[1]),
        int(text_attention.shape[1]),
    )
    if valid_frames <= 0:
        raise ValueError("Sample has no valid motion frames.")

    scene_h, scene_w = (int(value) for value in batch["scene_spatial_size"])
    patch_size = int(model.scene_encoder.patch_size)
    grid_h, grid_w = scene_h // patch_size, scene_w // patch_size
    if grid_h * grid_w != scene_patch_count:
        raise ValueError(
            "Scene tokens no longer have a direct spatial layout: "
            f"grid={grid_h}x{grid_w}, patch_tokens={scene_patch_count}. "
            "Use num_output_tokens=null for patch visualization."
        )

    scene_patch_attention = scene_attention[:, :valid_frames, :scene_patch_count]
    scene_mean = scene_patch_attention.mean(dim=(0, 1)).reshape(grid_h, grid_w)
    scene_last = scene_patch_attention[-1].mean(dim=0).reshape(grid_h, grid_w)
    save_overlay(
        args.out_dir / "scene_attention_overlay.png",
        first_img_rgb,
        scene_mean,
        alpha=args.overlay_alpha,
    )
    save_scene_grid(
        args.out_dir / "scene_attention_grid.png",
        scene_mean,
        "Scene patch attention: final conditional t=0, layers+frames mean",
    )
    save_overlay(
        args.out_dir / "scene_attention_last_layer.png",
        first_img_rgb,
        scene_last,
        alpha=args.overlay_alpha,
    )

    if args.frame_idx is not None:
        if not 0 <= args.frame_idx < valid_frames:
            raise ValueError(
                f"--frame-idx must be in [0, {valid_frames - 1}], got {args.frame_idx}"
            )
        frame_heatmap = scene_patch_attention[:, args.frame_idx].mean(dim=0)
        frame_heatmap = frame_heatmap.reshape(grid_h, grid_w)
        save_overlay(
            args.out_dir / f"scene_attention_frame_{args.frame_idx:04d}.png",
            first_img_rgb,
            frame_heatmap,
            alpha=args.overlay_alpha,
        )

    input_ids, base_labels, valid_text_indices = tokenizer_labels(
        model,
        args.text,
        base_text_count,
    )
    selected_text_indices = valid_text_indices + list(
        range(base_text_count, text_context_count)
    )
    text_labels = base_labels + coord_labels
    text_selected = text_attention[
        :,
        :valid_frames,
        selected_text_indices,
    ]
    text_frame_token = text_selected.mean(dim=0)
    text_last_layer = text_selected[-1]
    text_importance = text_selected.mean(dim=(0, 1))
    save_text_heatmap(
        args.out_dir / "text_frame_token_heatmap.png",
        text_frame_token,
        text_labels,
        "Text attention: final conditional t=0, layers mean",
    )
    save_text_heatmap(
        args.out_dir / "text_attention_last_layer.png",
        text_last_layer,
        text_labels,
        "Text attention: final conditional t=0, last layer",
    )
    save_token_bar(
        args.out_dir / "text_token_importance.png",
        text_importance,
        text_labels,
    )

    torch.save(
        {
            "attention": scene_attention,
            "patch_attention": scene_patch_attention,
            "layer_names": scene_layer_names,
            "scene_spatial_size": (scene_h, scene_w),
            "patch_size": patch_size,
            "grid_size": (grid_h, grid_w),
            "scene_patch_count": scene_patch_count,
            "mano_token_count": mano_count,
            "valid_frames": valid_frames,
        },
        args.out_dir / "scene_attention_raw.pt",
    )
    torch.save(
        {
            "attention": text_attention,
            "selected_attention": text_selected,
            "layer_names": text_layer_names,
            "input_ids": input_ids,
            "selected_context_indices": selected_text_indices,
            "labels": text_labels,
            "base_text_count": base_text_count,
            "coord_token_count": coord_count,
            "valid_frames": valid_frames,
        },
        args.out_dir / "text_attention_raw.pt",
    )

    scene_patch_mass = scene_attention[..., :scene_patch_count].sum(dim=-1)
    mano_mass = (
        scene_attention[..., scene_patch_count:].sum(dim=-1)
        if mano_count
        else torch.zeros_like(scene_patch_mass)
    )
    metadata = {
        "checkpoint": str(args.ckpt_path),
        "resolved_config_path": getattr(args, "resolved_config_path", None),
        "sample": str(args.h5_path),
        "mode": args.mode,
        "text": args.text,
        "seed": args.seed,
        "device": str(device),
        "capture": {
            "branch": "conditional",
            "timestep": 0.0,
            "heads": "mean",
            "scene_layers": scene_layer_names,
            "text_layers": text_layer_names,
        },
        "scene": {
            "original_image_size": list(first_img_rgb.shape[:2]),
            "encoder_image_size": [scene_h, scene_w],
            "patch_size": patch_size,
            "grid_size": [grid_h, grid_w],
            "patch_token_count": scene_patch_count,
            "mano_token_count": mano_count,
            "patch_attention_mass_mean": float(scene_patch_mass.mean().item()),
            "mano_attention_mass_mean": float(mano_mass.mean().item()),
        },
        "text_tokens": {
            "input_ids": input_ids,
            "valid_base_indices": valid_text_indices,
            "labels": text_labels,
            "coord_values": coord_values,
            "coord_valid": coord_valid,
        },
        "valid_motion_frames": valid_frames,
        "diagnostics": diagnostics,
        "checkpoint_load": {
            "missing_key_count": len(incompatible.get("missing_keys", [])),
            "unexpected_key_count": len(incompatible.get("unexpected_keys", [])),
        },
        "outputs": {
            "first_img": "first_img.png",
            "scene_overlay": "scene_attention_overlay.png",
            "scene_grid": "scene_attention_grid.png",
            "scene_last_layer": "scene_attention_last_layer.png",
            "text_heatmap": "text_frame_token_heatmap.png",
            "text_last_layer": "text_attention_last_layer.png",
            "text_bar": "text_token_importance.png",
            "scene_raw": "scene_attention_raw.pt",
            "text_raw": "text_attention_raw.pt",
        },
    }
    save_json(args.out_dir / "attention_metadata.json", metadata)
    print(f"Saved generation attention visualization to: {args.out_dir}")


if __name__ == "__main__":
    main()
