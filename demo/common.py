from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from model.pred_cam_checkpoint import validate_pred_cam_checkpoint


ROOT_DIR = Path(__file__).resolve().parents[1]
CONF_DIR = ROOT_DIR / "conf"


def load_pt(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _normalized_video_frames(frames_rgb: list[Any]) -> list[np.ndarray]:
    normalized_frames = []
    for frame in frames_rgb:
        if isinstance(frame, torch.Tensor):
            frame = frame.detach().cpu().numpy()
        frame = np.asarray(frame)
        if frame.ndim == 2:
            frame = np.repeat(frame[..., None], 3, axis=2)
        if frame.shape[-1] == 4:
            frame = frame[..., :3]
        frame = frame.astype(np.uint8, copy=False)
        normalized_frames.append(np.ascontiguousarray(frame))
    return normalized_frames


def _padded_video_frame(frame_rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    if frame_rgb.shape[:2] == (height, width):
        return frame_rgb
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[: frame_rgb.shape[0], : frame_rgb.shape[1]] = frame_rgb
    return canvas


def _find_ffmpeg_exe() -> str | None:
    candidates = []
    env_binary = os.environ.get("FFMPEG_BINARY")
    if env_binary:
        candidates.append(env_binary)
    candidates.append(str(Path(sys.executable).resolve().with_name("ffmpeg")))
    which_ffmpeg = shutil.which("ffmpeg")
    if which_ffmpeg:
        candidates.append(which_ffmpeg)
    try:
        import imageio_ffmpeg

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def _write_rgb_video_ffmpeg(
    path: Path,
    frames_rgb: list[np.ndarray],
    fps: float,
    height: int,
    width: int,
) -> None:
    ffmpeg_exe = _find_ffmpeg_exe()
    if ffmpeg_exe is None:
        raise RuntimeError("ffmpeg executable was not found.")

    fps_arg = f"{float(fps):.8f}".rstrip("0").rstrip(".")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        fps_arg,
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        for frame_rgb in frames_rgb:
            frame_rgb = _padded_video_frame(frame_rgb, height, width)
            proc.stdin.write(frame_rgb.tobytes())
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError(stderr or f"ffmpeg failed with exit code {return_code}")


def _write_rgb_video_cv2_h264(
    path: Path,
    frames_rgb: list[np.ndarray],
    fps: float,
    height: int,
    width: int,
) -> None:
    import cv2

    for fourcc_name in ("avc1", "H264", "X264"):
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*fourcc_name),
            float(fps),
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            continue
        try:
            for frame_rgb in frames_rgb:
                frame_rgb = _padded_video_frame(frame_rgb, height, width)
                writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
            return
        finally:
            writer.release()
    raise RuntimeError("OpenCV could not open an H.264 video writer.")


def write_browser_compatible_rgb_video(
    path: Path, frames_rgb: list[Any], fps: float
) -> None:
    if not frames_rgb:
        return

    normalized_frames = _normalized_video_frames(frames_rgb)
    height = max(frame.shape[0] for frame in normalized_frames)
    width = max(frame.shape[1] for frame in normalized_frames)
    height += height % 2
    width += width % 2
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        _write_rgb_video_ffmpeg(path, normalized_frames, fps, height, width)
        return
    except Exception as exc:
        if path.exists():
            path.unlink()
        print(f"[video] ffmpeg/libx264 failed for {path}: {exc}", flush=True)

    try:
        _write_rgb_video_cv2_h264(path, normalized_frames, fps, height, width)
        return
    except Exception as exc:
        if path.exists():
            path.unlink()
        raise RuntimeError(
            f"Failed to write VSCode-compatible H.264 mp4: {path}. "
            "Install/activate an environment with imageio-ffmpeg or OpenCV H.264 support."
        ) from exc


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return as_text(value.detach().cpu().item())
        return ""
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return as_text(value.item())
        return ""
    if isinstance(value, (list, tuple)):
        if not value:
            return ""
        return as_text(value[0])
    return str(value)


def sample_caption_text(sample: dict[str, Any]) -> str:
    return as_text(sample.get("caption")).strip()


def add_batch_dim(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: add_batch_dim(v) for k, v in value.items()}
    if isinstance(value, list):
        return [add_batch_dim(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.unsqueeze(0)
    return value


def add_sequence_batch_dim(sample: dict[str, Any]) -> dict[str, Any]:
    """Batch one sequence, including non-tensor fields with sequence semantics."""
    # Some packaged H5/PT samples preserve image_paths as a JSON string.
    # Decode it before batching so image-based evaluation sees the same list
    # that the dataset readers use for ordinary list-valued samples.
    image_paths = sample.get("image_paths")
    if isinstance(image_paths, (str, bytes)):
        try:
            decoded = json.loads(
                image_paths.decode("utf-8")
                if isinstance(image_paths, bytes)
                else image_paths
            )
        except (TypeError, ValueError, json.JSONDecodeError):
            decoded = None
        if isinstance(decoded, list) and all(isinstance(path, str) for path in decoded):
            sample = dict(sample)
            sample["image_paths"] = decoded
    batched = add_batch_dim(sample)
    if isinstance(sample.get("image_paths"), (list, tuple)):
        batched["image_paths"] = [list(sample["image_paths"])]
    if "length" in batched:
        length = batched["length"]
        if isinstance(length, int):
            batched["length"] = torch.tensor([length], dtype=torch.long)
        elif isinstance(length, torch.Tensor) and length.ndim == 0:
            batched["length"] = length.unsqueeze(0)
    return batched


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move_to_device(v, device) for v in value]
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return value


def detach_to_cpu(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: detach_to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [detach_to_cpu(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return value


def tensor_to_python(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: tensor_to_python(v) for k, v in value.items()}
    if isinstance(value, list):
        return [tensor_to_python(v) for v in value]
    if isinstance(value, tuple):
        return [tensor_to_python(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.item()
        return value.detach().cpu().tolist()
    return value


def normalize_length(sample: dict[str, Any]) -> None:
    length = sample.get("length")
    if isinstance(length, torch.Tensor):
        if length.ndim == 0:
            sample["length"] = int(length.item())
        elif length.ndim == 1 and length.numel() == 1:
            sample["length"] = int(length[0].item())
    elif length is not None:
        sample["length"] = int(length)


def _normalize_sequence_mask(mask: Any, length: int) -> torch.Tensor:
    mask_t = torch.as_tensor(mask, dtype=torch.bool)
    if mask_t.ndim == 0:
        return mask_t.repeat(length)
    if mask_t.shape[0] != length:
        raise ValueError(f"Expected mask first dim {length}, got {tuple(mask_t.shape)}")
    if mask_t.ndim == 1:
        return mask_t
    return mask_t.reshape(length, -1).any(dim=-1)


def _normalize_hand_valid_mask(mask: Any, length: int) -> torch.Tensor:
    mask_t = torch.as_tensor(mask, dtype=torch.bool)
    if mask_t.shape[0] != length:
        raise ValueError(
            f"Expected hand_valid_mask first dim {length}, got {tuple(mask_t.shape)}"
        )
    if mask_t.ndim == 1:
        return torch.stack([mask_t, mask_t], dim=-1)
    if mask_t.ndim == 2 and mask_t.shape[1] == 2:
        return mask_t
    if mask_t.ndim >= 2:
        flat = mask_t.reshape(length, -1)
        if flat.shape[1] == 1:
            return flat.expand(-1, 2)
        return flat[:, :2]
    raise ValueError(f"Unexpected hand_valid_mask shape: {tuple(mask_t.shape)}")


def normalize_sample_inplace(sample: dict[str, Any]) -> None:
    normalize_length(sample)
    length = int(sample["length"])

    mask = sample.setdefault("mask", {})
    if "hand_valid_mask" in mask:
        mask["hand_valid_mask"] = _normalize_hand_valid_mask(
            mask["hand_valid_mask"], length
        )
    elif "bbx_xys" in sample:
        bbx = torch.as_tensor(sample["bbx_xys"])
        mask["hand_valid_mask"] = bbx[..., 2] > 0
    else:
        mask["hand_valid_mask"] = torch.ones(length, 2, dtype=torch.bool)

    if "has_img_mask" in mask:
        mask["has_img_mask"] = _normalize_sequence_mask(mask["has_img_mask"], length)
    else:
        mask["has_img_mask"] = torch.ones(length, dtype=torch.bool)

    condition_mask = sample.get("condition_mask")
    if isinstance(condition_mask, dict):
        for key in ("has_2d_mask", "has_cam_mask", "has_scene_mask"):
            if key in condition_mask:
                condition_mask[key] = _normalize_sequence_mask(
                    condition_mask[key], length
                )


def prepare_demo_sample(
    raw_sample: dict[str, Any], text: str, mode: str
) -> dict[str, Any]:
    sample = raw_sample.copy()
    normalize_sample_inplace(sample)
    sample["caption"] = [text]
    sample["has_text"] = torch.tensor(bool(text.strip()), dtype=torch.bool)
    sample["mode"] = mode

    batched = add_sequence_batch_dim(sample)
    if isinstance(raw_sample.get("meta"), dict):
        batched["meta"] = [raw_sample["meta"]]
    return batched


def load_checkpoint_non_strict(
    model: torch.nn.Module, ckpt_path: Path
) -> dict[str, list[str]]:
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    validate_pred_cam_checkpoint(model, checkpoint, checkpoint_path=ckpt_path)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    incompatible = model.load_state_dict(state_dict, strict=False)
    return {
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }


def find_resolved_config_for_checkpoint(ckpt_path: Path | str | None) -> Path | None:
    if ckpt_path is None:
        return None

    path = Path(ckpt_path).expanduser()
    if path.is_file():
        search_start = path.parent
    else:
        search_start = path

    try:
        search_start = search_start.resolve()
    except OSError:
        search_start = search_start.absolute()

    for candidate_dir in (search_start, *search_start.parents):
        resolved_config = candidate_dir / "resolved_config.yaml"
        if resolved_config.is_file():
            return resolved_config
    return None


def compose_config(args) -> Any:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from script.config_utils import (
        maybe_merge_experiment_config,
        maybe_merge_local_config,
        validate_required_paths,
    )

    exp = getattr(args, "exp", None)
    resolved_config_path = None
    if not exp:
        resolved_config_path = find_resolved_config_for_checkpoint(
            getattr(args, "ckpt_path", None)
        )

    if resolved_config_path is not None:
        cfg = OmegaConf.load(resolved_config_path)
        setattr(args, "resolved_config_path", str(resolved_config_path))
        print(
            f"Using resolved config from checkpoint run: {resolved_config_path}",
            flush=True,
        )
    else:
        config_name = getattr(args, "config_name", "config")
        with initialize_config_dir(version_base="1.3", config_dir=str(CONF_DIR)):
            cfg = compose(config_name=config_name)
        cfg = maybe_merge_local_config(cfg)
        cfg = maybe_merge_experiment_config(cfg, exp)
        setattr(args, "resolved_config_path", None)

    if getattr(args, "mode", None) is not None:
        cfg.model.model_cfg.test_mode = args.mode
    if getattr(args, "disable_kp2d", False):
        cfg.model.model_cfg.disable_kp2d_in_reconstruction = True
    reconstruction_inference_mode = getattr(args, "reconstruction_inference_mode", None)
    if reconstruction_inference_mode is not None:
        cfg.model.model_cfg.reconstruction_inference_mode = (
            reconstruction_inference_mode
        )

    scene_cfg = cfg.model.pipeline.scene_encoder
    scene_local_repo_path = getattr(args, "scene_local_repo_path", None)
    scene_local_checkpoint_path = getattr(args, "scene_local_checkpoint_path", None)
    if scene_local_repo_path is not None:
        scene_cfg.local_repo_path = scene_local_repo_path
    if scene_local_checkpoint_path is not None:
        scene_cfg.local_checkpoint_path = scene_local_checkpoint_path

    text_cfg = cfg.model.model_cfg.get("text_encoder")
    if text_cfg is not None:
        text_local_pretrained_path = getattr(args, "text_local_pretrained_path", None)
        text_cache_dir = getattr(args, "text_cache_dir", None)
        if text_local_pretrained_path is not None:
            text_cfg.local_pretrained_path = text_local_pretrained_path
        if text_cache_dir is not None:
            text_cfg.cache_dir = text_cache_dir
        if getattr(args, "text_local_files_only", False):
            text_cfg.local_files_only = True

    validate_required_paths(cfg)

    return cfg


def instantiate_model(
    cfg: Any, ckpt_path: Path, device: torch.device
) -> tuple[torch.nn.Module, dict[str, list[str]]]:
    from hydra.utils import instantiate

    model = instantiate(
        cfg.model,
        optimizer=cfg.optimizer,
        scheduler=cfg.scheduler,
        _recursive_=False,
    )
    incompatible = load_checkpoint_non_strict(model, ckpt_path)
    model = model.to(device)
    model.eval()
    return model, incompatible
