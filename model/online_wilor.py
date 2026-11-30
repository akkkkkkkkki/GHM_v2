from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import torch

from model.online_imgseq import ONLINE_IMGSEQ_FEATURE_DIMS
from model.utils import numpy_compat  # noqa: F401


WILOR_FEATURE_DIM = ONLINE_IMGSEQ_FEATURE_DIMS["wilor"]


def _install_headless_pyrender_stub() -> None:
    """Let WiLoR load without renderer-only dependencies in the training env."""
    if "pyrender" in sys.modules or importlib.util.find_spec("pyrender") is not None:
        return
    module = types.ModuleType("pyrender")
    module.Node = type("Node", (), {})
    sys.modules["pyrender"] = module


def _add_wilor_to_path(wilor_root: Path) -> None:
    root = str(wilor_root)
    if root not in sys.path:
        sys.path.insert(0, root)


def _model_dtype(name: str) -> torch.dtype:
    normalized = str(name).strip().lower()
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise ValueError(
            "online_imgseq.model_dtype must be fp32, fp16, or bf16, "
            f"got {name!r}"
        )
    return mapping[normalized]


def build_wilor_runtime(
    *,
    checkpoint: str | Path,
    wilor_root: str | Path,
    device: torch.device | str,
    model_dtype: str = "fp16",
    skip_blocks: bool = False,
) -> dict[str, Any]:
    """Load a frozen, renderer-free WiLoR model for online feature extraction."""
    wilor_root = Path(wilor_root).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not wilor_root.is_dir():
        raise FileNotFoundError(f"WiLoR root not found: {wilor_root}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"WiLoR checkpoint not found: {checkpoint}")

    _install_headless_pyrender_stub()
    _add_wilor_to_path(wilor_root)
    from wilor.configs import get_config
    from wilor.models import WiLoR

    config_path = checkpoint.parent / "model_config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"WiLoR model config not found: {config_path}")
    cfg = get_config(str(config_path), update_cachedir=False)
    cfg.defrost()
    cfg.MANO.DATA_DIR = str(wilor_root / "mano_data")
    cfg.MANO.MODEL_PATH = str(wilor_root / "mano_data")
    cfg.MANO.MEAN_PARAMS = str(wilor_root / "mano_data" / "mano_mean_params.npz")
    if cfg.MODEL.BACKBONE.TYPE == "vit" and "BBOX_SHAPE" not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    if "PRETRAINED_WEIGHTS" in cfg.MODEL.BACKBONE:
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
    cfg.freeze()

    dtype = _model_dtype(model_dtype)
    resolved_device = torch.device(device)
    model = WiLoR.load_from_checkpoint(
        str(checkpoint),
        strict=False,
        cfg=cfg,
        init_renderer=False,
    )
    model.requires_grad_(False)
    model.eval()
    model.backbone.skip_blocks = bool(skip_blocks)
    model = model.to(device=resolved_device, dtype=dtype)
    return {
        "device": resolved_device,
        "dtype": dtype,
        "model": model,
        "model_cfg": cfg,
        "feature_dim": WILOR_FEATURE_DIM,
        "checkpoint": str(checkpoint),
        "wilor_root": str(wilor_root),
    }


def _forward_wilor_refinement_features(
    runtime: dict[str, Any],
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Capture the shared 1120-d feature entering WiLoR's final readout heads."""
    model = runtime["model"]
    device = torch.device(runtime["device"])
    dtype = runtime["dtype"]
    image = batch["img"].to(device=device, dtype=dtype)
    captured: list[torch.Tensor] = []

    def capture(_module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            raise TypeError("WiLoR dec_pose pre-hook did not receive a tensor")
        captured.append(inputs[0])

    handle = model.refine_net.dec_pose.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode():
            model({"img": image})
    finally:
        handle.remove()

    if len(captured) != 1:
        raise RuntimeError(
            f"Expected one WiLoR refinement feature, captured {len(captured)}"
        )
    features = captured[0]
    if features.ndim != 2 or features.shape[-1] != WILOR_FEATURE_DIM:
        raise ValueError(
            f"Expected WiLoR features (N,{WILOR_FEATURE_DIM}), "
            f"got {tuple(features.shape)}"
        )
    return features.detach().float()


def encode_batch_from_bbx_paths(
    image_paths,
    bbx_xys: torch.Tensor,
    encode_mask: torch.Tensor,
    rescale_factors,
    *,
    runtime: dict[str, Any],
    batch_size: int = 16,
    preprocess_backend: str = "skimage",
    gaussian_mode: str = "reference",
    temporal_stride: int = 1,
    amp_dtype: str = "inherit",
    video_workers: int | None = None,
    video_prefetch_buffer: int | None = None,
):
    """Reuse the proven online crop/stream path and swap only the encoder."""
    from hamer.encode_imgseq import encode_batch_from_bbx_paths as encode_crops

    del amp_dtype  # WiLoR parameters explicitly use runtime["dtype"].
    return encode_crops(
        image_paths,
        bbx_xys,
        encode_mask,
        rescale_factors,
        runtime=runtime,
        batch_size=batch_size,
        preprocess_backend=preprocess_backend,
        gaussian_mode=gaussian_mode,
        temporal_stride=temporal_stride,
        amp_dtype="none",
        video_workers=video_workers,
        video_prefetch_buffer=video_prefetch_buffer,
        feature_dim=WILOR_FEATURE_DIM,
        encode_batch_fn=_forward_wilor_refinement_features,
    )
