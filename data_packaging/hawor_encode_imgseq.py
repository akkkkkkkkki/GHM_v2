from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Any

import cv2
import einops
import numpy as np
import torch
from torch.utils.data import default_collate


DEFAULT_HAWOR_ROOT = Path("/inspire/hdd/project/robot-dna/ky26130/HaWoR")
DEFAULT_HAWOR_CHECKPOINT = DEFAULT_HAWOR_ROOT / "weights" / "hawor" / "checkpoints" / "hawor.ckpt"
HAND_NAMES = ("left", "right")


def add_hawor_to_path(hawor_root: Path) -> None:
    root_resolved = hawor_root.resolve()
    cache_root = Path(os.environ.get("HAWOR_CACHE_DIR", "/tmp/hawor_cache"))
    bad_cache_root = str(root_resolved / ".cache")
    cache_defaults = {
        "MPLCONFIGDIR": str(cache_root / "matplotlib"),
        "HF_HOME": str(cache_root / "huggingface"),
        "TRANSFORMERS_CACHE": str(cache_root / "huggingface"),
    }
    for env_name, default_value in cache_defaults.items():
        current_value = os.environ.get(env_name)
        if not current_value or current_value.startswith(bad_cache_root):
            os.environ[env_name] = default_value
    for env_name in ("MPLCONFIGDIR", "HF_HOME", "TRANSFORMERS_CACHE"):
        Path(os.environ[env_name]).mkdir(parents=True, exist_ok=True)

    root = str(root_resolved)
    cleaned_paths: list[str] = []
    for path in sys.path:
        if path == root:
            continue
        try:
            path_resolved = Path(path or ".").resolve()
        except OSError:
            cleaned_paths.append(path)
            continue
        if path_resolved != root_resolved and (path_resolved / "lib" / "__init__.py").is_file():
            continue
        cleaned_paths.append(path)
    sys.path[:] = cleaned_paths
    sys.path.insert(0, root)

    for name, module in list(sys.modules.items()):
        if name != "lib" and not name.startswith("lib."):
            continue
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            del sys.modules[name]
            continue
        try:
            Path(module_file).resolve().relative_to(root_resolved)
        except ValueError:
            del sys.modules[name]


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return resolved


def load_hawor_model(
    checkpoint: Path = DEFAULT_HAWOR_CHECKPOINT,
    hawor_root: Path = DEFAULT_HAWOR_ROOT,
    device: str | torch.device = "auto",
):
    add_hawor_to_path(hawor_root)
    from hawor.configs import get_config
    from lib.models.hawor import HAWOR

    checkpoint = checkpoint.resolve()
    hawor_root = hawor_root.resolve()
    model_cfg_path = checkpoint.parent.parent / "model_config.yaml"
    cfg = get_config(str(model_cfg_path), update_cachedir=False)
    cfg.defrost()
    cfg.MANO.DATA_DIR = str(hawor_root / "_DATA" / "data")
    cfg.MANO.MODEL_PATH = str(hawor_root / "_DATA" / "data" / "mano")
    cfg.MANO.MEAN_PARAMS = str(hawor_root / "_DATA" / "data" / "mano_mean_params.npz")
    if cfg.MODEL.BACKBONE.TYPE == "vit" and "BBOX_SHAPE" not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.freeze()

    resolved_device = resolve_device(device)
    model = HAWOR.load_from_checkpoint(str(checkpoint), strict=False, cfg=cfg)
    model = model.to(resolved_device)
    model.eval()
    return model, cfg, resolved_device


def build_hawor_runtime(
    checkpoint: Path = DEFAULT_HAWOR_CHECKPOINT,
    hawor_root: Path = DEFAULT_HAWOR_ROOT,
    device: str | torch.device = "auto",
) -> dict[str, Any]:
    model, cfg, resolved_device = load_hawor_model(
        checkpoint=checkpoint,
        hawor_root=hawor_root,
        device=device,
    )
    return {
        "model": model,
        "cfg": cfg,
        "device": resolved_device,
        "checkpoint": str(Path(checkpoint).resolve()),
        "hawor_root": str(Path(hawor_root).resolve()),
    }


def _xyxy_conf_from_center_size(center_size: torch.Tensor | np.ndarray) -> np.ndarray:
    cx, cy, size = [float(v) for v in np.asarray(center_size, dtype=np.float32).reshape(3)]
    half = 0.5 * size
    return np.asarray([cx - half, cy - half, cx + half, cy + half, 1.0], dtype=np.float32)


def _image_read_status(image_path: str) -> tuple[bool, str]:
    path = Path(image_path)
    if not path.is_file():
        return False, "missing"
    if cv2.imread(str(path), cv2.IMREAD_COLOR) is None:
        return False, "unreadable"
    return True, "ok"


def _split_consecutive(indices: list[int], min_len: int = 1) -> list[list[int]]:
    if not indices:
        return []
    chunks: list[list[int]] = []
    current = [indices[0]]
    for index in indices[1:]:
        if index == current[-1] + 1:
            current.append(index)
        else:
            if len(current) >= min_len:
                chunks.append(current)
            current = [index]
    if len(current) >= min_len:
        chunks.append(current)
    return chunks


def _forward_hawor_token_out(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    image = batch["img"].flatten(0, 1)
    center = batch["center"].flatten(0, 1)
    scale = batch["scale"].flatten(0, 1)
    img_focal = batch["img_focal"].flatten(0, 1)
    img_center = batch["img_center"].flatten(0, 1)

    bbox_info = model.bbox_est(center, scale, img_focal, img_center)
    feature = model.backbone(image[:, :, :, 32:-32]).float()

    if model.st_module is not None:
        bb = einops.repeat(bbox_info, "b c -> b c h w", h=16, w=12)
        feature = torch.cat([feature, bb], dim=1)
        feature = einops.rearrange(feature, "(b t) c h w -> (b h w) t c", t=16)
        feature = model.st_module(feature)
        feature = einops.rearrange(feature, "(b h w) t c -> (b t) c h w", h=16, w=12)

    mano_head = model.mano_head
    x = einops.rearrange(feature, "b c h w -> b (h w) c")
    token = torch.zeros(x.shape[0], 1, 1, device=x.device, dtype=x.dtype)
    token_out = mano_head.transformer(token, context=x).squeeze(1)
    return token_out.float()


def _collate_items(items: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    batch = default_collate(items)
    return {
        key: value.to(device).unsqueeze(0)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }


def _encode_hand_chunk(
    *,
    model,
    imgfiles: list[str],
    boxes: np.ndarray,
    img_focal: float,
    img_center: list[float] | tuple[float, float],
    device: torch.device,
    do_flip: bool,
    dilate: float,
) -> torch.Tensor:
    from lib.datasets.track_dataset import TrackDatasetEval

    db = TrackDatasetEval(
        imgfiles,
        boxes,
        img_focal=img_focal,
        img_center=img_center,
        normalization=True,
        dilate=dilate,
        do_flip=do_flip,
    )
    tokens: list[torch.Tensor] = []
    items: list[dict[str, Any]] = []

    def flush(valid_count: int) -> None:
        batch = _collate_items(items, device)
        with torch.no_grad():
            chunk_tokens = _forward_hawor_token_out(model, batch)
        tokens.append(chunk_tokens[:valid_count].detach().cpu())

    for index in range(len(db)):
        item = db[index]
        items.append(item)
        if len(items) == 16:
            flush(valid_count=16)
            items = []

    if items:
        valid_count = len(items)
        last_item = items[-1]
        while len(items) < 16:
            items.append(last_item)
        flush(valid_count=valid_count)

    if not tokens:
        return torch.empty(0, 1024, dtype=torch.float32)
    return torch.cat(tokens, dim=0)


def encode_seq_from_bbx_paths(
    *,
    image_paths: list[str] | list[Path],
    bbx_xys: torch.Tensor,
    img_focal: float,
    img_center: list[float] | tuple[float, float],
    runtime: dict[str, Any] | None = None,
    checkpoint: Path = DEFAULT_HAWOR_CHECKPOINT,
    hawor_root: Path = DEFAULT_HAWOR_ROOT,
    device: str | torch.device = "auto",
    min_chunk_len: int = 1,
    dilate: float = 1.2,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if bbx_xys.ndim != 3 or tuple(bbx_xys.shape[1:]) != (2, 3):
        raise ValueError(f"Expected bbx_xys shape (F, 2, 3), got {tuple(bbx_xys.shape)}")
    if len(image_paths) != bbx_xys.shape[0]:
        raise ValueError(
            f"image_paths length ({len(image_paths)}) does not match bbx_xys frames ({bbx_xys.shape[0]})"
        )

    runtime = runtime or build_hawor_runtime(
        checkpoint=checkpoint,
        hawor_root=hawor_root,
        device=device,
    )
    model = runtime["model"]
    resolved_device = runtime["device"]
    num_frames = int(bbx_xys.shape[0])
    feats_seq = torch.zeros(num_frames, 2, 1024, dtype=torch.float32)
    bbx_cpu = bbx_xys.detach().cpu()
    image_path_strs = [str(path) for path in image_paths]
    image_statuses = [_image_read_status(image_path) for image_path in image_path_strs]
    per_hand: dict[str, Any] = {}

    for hand_idx, hand_name in enumerate(HAND_NAMES):
        valid_indices: list[int] = []
        missing_images = 0
        unreadable_images = 0
        bad_image_examples: list[str] = []
        invalid_bbox = 0
        for frame_idx, image_path in enumerate(image_path_strs):
            size = float(bbx_cpu[frame_idx, hand_idx, 2].item())
            if size <= 1.0:
                invalid_bbox += 1
                continue
            image_ok, image_status = image_statuses[frame_idx]
            if not image_ok:
                if image_status == "missing":
                    missing_images += 1
                else:
                    unreadable_images += 1
                if len(bad_image_examples) < 5:
                    bad_image_examples.append(image_path)
                continue
            valid_indices.append(frame_idx)

        chunks = _split_consecutive(valid_indices, min_len=max(1, min_chunk_len))
        inferred_frames = 0
        for chunk in chunks:
            imgfiles = [image_path_strs[frame_idx] for frame_idx in chunk]
            boxes = np.stack(
                [_xyxy_conf_from_center_size(bbx_cpu[frame_idx, hand_idx]) for frame_idx in chunk],
                axis=0,
            )
            hand_tokens = _encode_hand_chunk(
                model=model,
                imgfiles=imgfiles,
                boxes=boxes,
                img_focal=float(img_focal),
                img_center=[float(img_center[0]), float(img_center[1])],
                device=resolved_device,
                do_flip=(hand_name == "left"),
                dilate=dilate,
            )
            if hand_tokens.shape[0] != len(chunk):
                raise RuntimeError(
                    f"HaWoR returned {hand_tokens.shape[0]} tokens for {len(chunk)} {hand_name} frames"
                )
            for local_idx, frame_idx in enumerate(chunk):
                feats_seq[frame_idx, hand_idx] = hand_tokens[local_idx]
            inferred_frames += len(chunk)

        per_hand[hand_name] = {
            "valid_candidate_frames": len(valid_indices),
            "invalid_bbox_frames": invalid_bbox,
            "missing_images": missing_images,
            "unreadable_images": unreadable_images,
            "bad_image_examples": bad_image_examples,
            "num_chunks": len(chunks),
            "num_inferred_frames": inferred_frames,
        }

    meta = {
        "source": "hawor_token_out",
        "checkpoint": runtime["checkpoint"],
        "hawor_root": runtime["hawor_root"],
        "img_focal": float(img_focal),
        "img_center": [float(img_center[0]), float(img_center[1])],
        "min_chunk_len": int(min_chunk_len),
        "dilate": float(dilate),
        "per_hand": per_hand,
    }
    return feats_seq, meta
