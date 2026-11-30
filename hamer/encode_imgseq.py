import argparse
import os
import pickle
from contextlib import nullcontext
from pathlib import Path
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Full, Queue
from threading import Event

import cv2
import numpy as np
import torch
from torch.nn import functional as torch_f

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo 根
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "thirdparty" / "hamer"))

from thirdparty.hamer.hamer.configs import get_config
from thirdparty.hamer.hamer.models import DEFAULT_CHECKPOINT
from thirdparty.hamer.hamer.models.backbones import create_backbone
from thirdparty.hamer.hamer.models.heads import build_mano_head
from thirdparty.hamer.hamer.utils import recursive_to
from thirdparty.hamer.hamer.datasets.vitdet_dataset import ViTDetDataset
from thirdparty.hamer.hamer.datasets.utils import expand_to_aspect_ratio


def _infer_hamer_cache_dir(checkpoint: str | Path) -> Path | None:
    """Infer the directory that contains ``_DATA`` from an official checkpoint path."""
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    for parent in checkpoint_path.parents:
        if parent.name == "_DATA":
            return parent.parent
    return None


def _configure_hamer_cache_dir(
    checkpoint: str | Path,
    cache_dir: str | Path | None,
) -> Path | None:
    """Point HaMeR's relative MANO paths at the matching checkpoint assets."""
    resolved_cache = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else _infer_hamer_cache_dir(checkpoint)
    )
    if resolved_cache is not None:
        from thirdparty.hamer.hamer import configs as hamer_configs

        hamer_configs.CACHE_DIR_HAMER = str(resolved_cache)
    return resolved_cache


def build_hamer_runtime(
    checkpoint: str = DEFAULT_CHECKPOINT,
    body_detector: str = "vitdet",
    with_detector: bool = False,
    cache_dir: str | Path | None = None,
    device: torch.device | str | None = None,
) -> dict:
    """
    构建可复用的 HaMeR runtime，避免批量处理时重复加载模型。
    """
    device = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    resolved_cache_dir = _configure_hamer_cache_dir(checkpoint, cache_dir)
    backbone, mano_head, model_cfg = build_encoder_from_ckpt(
        checkpoint,
        cache_dir=resolved_cache_dir,
    )
    backbone = backbone.to(device)
    mano_head = mano_head.to(device)

    runtime = {
        "device": device,
        "backbone": backbone,
        "mano_head": mano_head,
        "model_cfg": model_cfg,
        "checkpoint": checkpoint,
        "cache_dir": str(resolved_cache_dir) if resolved_cache_dir is not None else None,
        "body_detector": body_detector,
    }

    if with_detector:
        from thirdparty.hamer.hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
        from hamer.vitpose_model import ViTPoseModel
        from detectron2.config import LazyConfig
        import thirdparty.hamer.hamer as hamer

        if body_detector != "vitdet":
            raise NotImplementedError("Only vitdet path is mirrored here for simplicity.")

        cfg_path = Path(hamer.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"
        detectron2_cfg = LazyConfig.load(str(cfg_path))
        detectron2_cfg.train.init_checkpoint = (
            "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/"
            "f328730692/model_final_f05665.pkl"
        )
        for i in range(3):
            detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25

        runtime["detector"] = DefaultPredictor_Lazy(detectron2_cfg)
        runtime["cpm"] = ViTPoseModel(device)

    return runtime


def build_encoder_from_ckpt(
    checkpoint: str = DEFAULT_CHECKPOINT,
    cache_dir: str | Path | None = None,
):
    """
    从 HaMeR ckpt 里拿出带权重的 backbone 和 mano_head (含 TransformerDecoder)
    """
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    _configure_hamer_cache_dir(checkpoint_path, cache_dir)
    model_config_path = checkpoint_path.parent.parent / "model_config.yaml"
    if not model_config_path.is_file():
        raise FileNotFoundError(f"HaMeR model config not found: {model_config_path}")

    model_cfg = get_config(str(model_config_path), update_cachedir=True)
    if model_cfg.MODEL.BACKBONE.TYPE == "vit" and "BBOX_SHAPE" not in model_cfg.MODEL:
        model_cfg.defrost()
        if int(model_cfg.MODEL.IMAGE_SIZE) != 256:
            raise ValueError(
                f"Expected HaMeR IMAGE_SIZE=256, got {model_cfg.MODEL.IMAGE_SIZE}"
            )
        model_cfg.MODEL.BBOX_SHAPE = [192, 256]
        model_cfg.freeze()
    if "PRETRAINED_WEIGHTS" in model_cfg.MODEL.BACKBONE:
        model_cfg.defrost()
        model_cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
        model_cfg.freeze()

    # Build only the two modules needed for token_out.  This avoids constructing
    # MANO, discriminators, Lightning state, and pyrender/EGL resources.
    backbone = create_backbone(model_cfg)
    mano_head = build_mano_head(model_cfg)

    load_kwargs = {"map_location": "cpu", "weights_only": True}
    try:
        try:
            checkpoint_data = torch.load(
                checkpoint_path,
                mmap=True,
                **load_kwargs,
            )
        except TypeError:
            # PyTorch versions before mmap support still accept weights_only.
            checkpoint_data = torch.load(checkpoint_path, **load_kwargs)
    except pickle.UnpicklingError:
        # The official HaMeR Lightning checkpoint contains a legacy pickle
        # protocol that older weights-only loaders cannot decode.  This path is
        # only used for the explicitly configured local checkpoint; the strict
        # component state_dict loads below still validate its contents.
        try:
            checkpoint_data = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            checkpoint_data = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint_data.get("state_dict", checkpoint_data)
    if not isinstance(state_dict, dict):
        raise TypeError(
            f"Unexpected HaMeR checkpoint payload in {checkpoint_path}: {type(state_dict)!r}"
        )

    def component_state(prefix: str) -> dict[str, torch.Tensor]:
        return {
            key[len(prefix):]: value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }

    backbone_state = component_state("backbone.")
    mano_head_state = component_state("mano_head.")
    if not backbone_state or not mano_head_state:
        raise KeyError(
            f"Checkpoint {checkpoint_path} has no backbone/mano_head weights"
        )
    backbone.load_state_dict(backbone_state, strict=True)
    mano_head.load_state_dict(mano_head_state, strict=True)
    backbone.eval()
    mano_head.eval()
    for parameter in list(backbone.parameters()) + list(mano_head.parameters()):
        parameter.requires_grad_(False)
    return backbone, mano_head, model_cfg


def _encode_batch_with_backbone(backbone: torch.nn.Module, batch: dict, device: torch.device) -> torch.Tensor:
    """
    仅使用 backbone 编码，返回 (B, 1280, 16, 12) 的特征
    [保留以保持兼容性]
    """
    batch = recursive_to(batch, device)
    with torch.no_grad():
        # 和 HAMER.forward_step 一样先裁掉左右 32 像素
        x = batch["img"][:, :, :, 32:-32]
        feats = backbone(x)
    return feats


def _encode_batch_with_transformer(
    backbone: torch.nn.Module,
    mano_head: torch.nn.Module,
    batch: dict,
    device: torch.device
) -> torch.Tensor:
    """
    使用 backbone + mano_head 的 TransformerDecoder 编码，
    返回 (B, 1024) 的聚合特征 (token_out)。

    这与 HMR2/GENMO 的做法一致：
    1. backbone 输出 (B, 1280, 16, 12) 共 192 个 patch tokens
    2. TransformerDecoder 通过 cross-attention 将 192 个 tokens 聚合成 1 个 1024 维特征
    """
    import einops

    batch = recursive_to(batch, device)
    with torch.no_grad():
        # 和 HAMER.forward_step 一样先裁掉左右 32 像素
        x = batch["img"][:, :, :, 32:-32]
        conditioning_feats = backbone(x)  # (B, 1280, 16, 12)

        batch_size = conditioning_feats.shape[0]

        # 重排为 (B, 192, 1280) - 与 mano_head.forward 一致
        x = einops.rearrange(conditioning_feats, 'b c h w -> b (h w) c')

        # 创建零 token 作为 query (如果 input_is_mean_shape=False)
        if mano_head.input_is_mean_shape:
            init_hand_pose = mano_head.init_hand_pose.expand(batch_size, -1)
            init_betas = mano_head.init_betas.expand(batch_size, -1)
            init_cam = mano_head.init_cam.expand(batch_size, -1)
            token = torch.cat([init_hand_pose, init_betas, init_cam], dim=1)[:, None, :]
        else:
            token = torch.zeros(batch_size, 1, 1).to(x.device)

        # 通过 TransformerDecoder 得到聚合特征
        token_out = mano_head.transformer(token, context=x)  # (B, 1, 1024)
        token_out = token_out.squeeze(1)  # (B, 1024)

    return token_out


def _hamer_autocast_context(device: torch.device, amp_dtype: str):
    """Select an explicit HaMeR inference dtype or inherit the caller context."""
    amp_dtype = str(amp_dtype).strip().lower()
    if amp_dtype == "inherit":
        return nullcontext()
    if amp_dtype not in {"none", "fp16", "bf16"}:
        raise ValueError(
            "amp_dtype must be 'inherit', 'none', 'fp16', or 'bf16', "
            f"got {amp_dtype!r}"
        )
    if device.type != "cuda":
        if amp_dtype == "none":
            return nullcontext()
        raise ValueError(f"HaMeR {amp_dtype} autocast requires CUDA, got {device}")
    dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(
        device_type="cuda",
        dtype=dtype,
        enabled=amp_dtype != "none",
    )


def _frame_tensor_to_rgb_numpy(frame: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert a single RGB frame to HxWx3 uint8 numpy."""
    if isinstance(frame, torch.Tensor):
        frame_np = frame.detach().cpu().numpy()
    else:
        frame_np = np.asarray(frame)

    if frame_np.dtype != np.uint8:
        frame_np = frame_np.astype(np.uint8)
    return frame_np


def _parse_video_frame_uri(image_path: str | Path) -> tuple[str, int] | None:
    text = str(image_path)
    marker = "#frame="
    if marker not in text:
        return None

    video_path, frame_text = text.rsplit(marker, 1)
    try:
        frame_idx = int(frame_text)
    except ValueError:
        return None
    if frame_idx < 0:
        return None
    return video_path, frame_idx


def _is_hot3d_vrs_frame_uri(image_path: str | Path) -> bool:
    # Keep the heavy Project Aria dependency lazy.  Most datasets never use
    # this path and should not need the HOT3D runtime installed.
    return str(image_path).startswith("hot3d-vrs://")


class _FramePathReader:
    """Read image files, video-frame URIs, and lazy HOT3D VRS frame URIs."""

    def __init__(self) -> None:
        self._captures: dict[str, cv2.VideoCapture] = {}
        self._next_frame: dict[str, int] = {}

    def close(self) -> None:
        for cap in self._captures.values():
            cap.release()
        self._captures.clear()
        self._next_frame.clear()

    def _get_capture(self, video_path: str) -> cv2.VideoCapture | None:
        cap = self._captures.get(video_path)
        if cap is not None and cap.isOpened():
            return cap

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            return None
        self._captures[video_path] = cap
        self._next_frame[video_path] = 0
        return cap

    def _recover_video_frame_from_start(
        self,
        video_path: str,
        frame_idx: int,
    ) -> np.ndarray | None:
        """Recover from inaccurate OpenCV seeks by decoding from frame zero."""
        stale_cap = self._captures.pop(video_path, None)
        if stale_cap is not None:
            stale_cap.release()
        self._next_frame.pop(video_path, None)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            return None
        for _ in range(frame_idx):
            if not cap.grab():
                cap.release()
                return None
        ok, img_bgr = cap.read()
        if not ok or img_bgr is None:
            cap.release()
            return None

        self._captures[video_path] = cap
        self._next_frame[video_path] = frame_idx + 1
        return img_bgr

    def try_load(self, image_path: str | Path) -> np.ndarray | None:
        if _is_hot3d_vrs_frame_uri(image_path):
            try:
                from dataset.hot3d_v3_io import load_hot3d_vrs_rgb

                return load_hot3d_vrs_rgb(image_path)
            except (FileNotFoundError, ImportError, RuntimeError, ValueError):
                return None

        video_frame = _parse_video_frame_uri(image_path)
        if video_frame is not None:
            video_path, frame_idx = video_frame
            cap = self._get_capture(video_path)
            if cap is None:
                return None
            next_frame = self._next_frame.get(video_path, 0)
            if next_frame != frame_idx:
                forward_gap = frame_idx - next_frame
                if 0 < forward_gap <= 8:
                    for _ in range(forward_gap):
                        if not cap.grab():
                            img_bgr = self._recover_video_frame_from_start(
                                video_path,
                                frame_idx,
                            )
                            if img_bgr is None:
                                return None
                            return img_bgr[:, :, ::-1].copy()
                    self._next_frame[video_path] = frame_idx
                else:
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx):
                        img_bgr = self._recover_video_frame_from_start(
                            video_path,
                            frame_idx,
                        )
                        if img_bgr is None:
                            return None
                        return img_bgr[:, :, ::-1].copy()
            ok, img_bgr = cap.read()
            if not ok or img_bgr is None:
                img_bgr = self._recover_video_frame_from_start(
                    video_path,
                    frame_idx,
                )
                if img_bgr is None:
                    return None
            else:
                self._next_frame[video_path] = frame_idx + 1
            return img_bgr[:, :, ::-1].copy()

        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            return None
        return img_bgr[:, :, ::-1].copy()

    def load(self, image_path: str | Path) -> np.ndarray:
        img_rgb = self.try_load(image_path)
        if img_rgb is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")
        return img_rgb


def _load_rgb_frame_from_path(image_path: str | Path) -> np.ndarray:
    """Load one RGB frame from disk."""
    reader = _FramePathReader()
    try:
        return reader.load(image_path)
    finally:
        reader.close()


def _try_load_rgb_frame_from_path(image_path: str | Path) -> np.ndarray | None:
    """Load one RGB frame from disk, returning None instead of raising on failure."""
    reader = _FramePathReader()
    try:
        return reader.try_load(image_path)
    finally:
        reader.close()


def _resolve_prefetch_settings(num_frames: int) -> tuple[int, int]:
    """Choose conservative read prefetch settings; callers can override via env vars."""
    if num_frames <= 1:
        return 1, 1

    cpu_count = os.cpu_count() or 1
    default_workers = min(4, cpu_count, num_frames)
    workers = int(os.environ.get("HAMER_PREFETCH_WORKERS", default_workers))
    workers = max(1, min(workers, num_frames))

    default_buffer = max(workers * 2, 4)
    buffer_size = int(os.environ.get("HAMER_PREFETCH_BUFFER", default_buffer))
    buffer_size = max(1, min(buffer_size, num_frames))
    return workers, buffer_size


def _resolve_video_batch_prefetch_settings(
    num_sequences: int,
    num_frames: int,
    *,
    workers: int | None = None,
    buffer_size: int | None = None,
) -> tuple[int, int]:
    """Resolve bounded cross-video decoding parallelism for one model batch."""
    if num_sequences <= 1 or num_frames <= 1:
        return 1, 1

    cpu_count = os.cpu_count() or 1
    if workers is None:
        workers = int(
            os.environ.get(
                "HAMER_VIDEO_WORKERS",
                min(4, cpu_count, num_sequences),
            )
        )
    workers = max(1, min(int(workers), num_sequences))

    if buffer_size is None:
        buffer_size = int(
            os.environ.get(
                "HAMER_VIDEO_PREFETCH_BUFFER",
                max(workers * 2, 4),
            )
        )
    buffer_size = max(1, min(int(buffer_size), num_frames))
    return workers, buffer_size


def _iter_optional_rgb_frames_from_batch(
    jobs: list[tuple[int, list[int], list[str] | list[Path]]],
    *,
    workers: int | None = None,
    buffer_size: int | None = None,
):
    """Yield decoded frames from several sequences using bounded prefetch.

    Every producer owns its ``VideoCapture`` handles.  Frames may arrive in a
    different sequence order, which is safe because the caller scatters HaMeR
    outputs back to their explicit batch/frame slots.
    """
    if not jobs:
        return

    total_frames = sum(len(frame_indices) for _, frame_indices, _ in jobs)
    workers, buffer_size = _resolve_video_batch_prefetch_settings(
        len(jobs),
        total_frames,
        workers=workers,
        buffer_size=buffer_size,
    )
    if workers <= 1:
        for batch_idx, frame_indices, paths in jobs:
            for frame_idx, frame in zip(
                frame_indices,
                _iter_optional_rgb_frames_from_paths(paths),
                strict=True,
            ):
                yield batch_idx, frame_idx, frame
        return

    output_queue: Queue[tuple[str, int, int | None, object]] = Queue(
        maxsize=buffer_size
    )
    stop_event = Event()

    def put_output(item: tuple[str, int, int | None, object]) -> bool:
        while not stop_event.is_set():
            try:
                output_queue.put(item, timeout=0.1)
                return True
            except Full:
                continue
        return False

    def produce(
        batch_idx: int,
        frame_indices: list[int],
        paths: list[str] | list[Path],
    ) -> None:
        try:
            for frame_idx, frame in zip(
                frame_indices,
                _iter_optional_rgb_frames_from_paths(paths),
                strict=True,
            ):
                if not put_output(("frame", batch_idx, frame_idx, frame)):
                    return
        except BaseException as error:
            put_output(("error", batch_idx, None, error))
        finally:
            put_output(("done", batch_idx, None, None))

    executor = ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="hamer-video",
    )
    futures = [executor.submit(produce, *job) for job in jobs]
    remaining_sequences = len(jobs)
    try:
        while remaining_sequences:
            kind, batch_idx, frame_idx, payload = output_queue.get()
            if kind == "frame":
                assert frame_idx is not None
                yield batch_idx, frame_idx, payload
            elif kind == "error":
                assert isinstance(payload, BaseException)
                raise payload
            elif kind == "done":
                remaining_sequences -= 1
            else:
                raise RuntimeError(f"Unexpected HaMeR decoder message: {kind!r}")
    finally:
        stop_event.set()
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


def _iter_loaded_rgb_frames_from_paths_with_fallback(
    image_paths: list[str] | list[Path],
):
    """Yield RGB frames in order while prefetching future reads in a small thread pool."""
    num_frames = len(image_paths)
    if num_frames == 0:
        return

    workers, buffer_size = _resolve_prefetch_settings(num_frames)
    has_stateful_frame_uris = any(
        _parse_video_frame_uri(path) is not None
        or _is_hot3d_vrs_frame_uri(path)
        for path in image_paths
    )
    if has_stateful_frame_uris:
        workers = 1
    missing_count = 0
    pending_missing_indices: list[int] = []
    prev_valid_idx: int | None = None
    prev_valid_frame: np.ndarray | None = None
    ready_frames: dict[int, np.ndarray] = {}
    next_yield_idx = 0

    def resolve_pending_with(frame_idx: int | None, frame: np.ndarray) -> None:
        nonlocal missing_count
        for missing_idx in pending_missing_indices:
            if prev_valid_idx is None or frame_idx is None:
                replacement = frame
            else:
                prev_dist = missing_idx - prev_valid_idx
                next_dist = frame_idx - missing_idx
                replacement = prev_valid_frame if prev_dist <= next_dist else frame
            ready_frames[missing_idx] = replacement.copy()
        missing_count += len(pending_missing_indices)
        pending_missing_indices.clear()

    def drain_ready_frames():
        nonlocal next_yield_idx
        while next_yield_idx in ready_frames:
            frame = ready_frames.pop(next_yield_idx)
            next_yield_idx += 1
            yield frame

    if workers == 1:
        reader = _FramePathReader()
        try:
            for frame_idx, image_path in enumerate(image_paths):
                frame = reader.try_load(image_path)
                if frame is None:
                    print(f"  Warning: failed to read image, will use a placeholder frame: {image_path}")
                    pending_missing_indices.append(frame_idx)
                else:
                    if pending_missing_indices:
                        resolve_pending_with(frame_idx, frame)
                    ready_frames[frame_idx] = frame
                    prev_valid_idx = frame_idx
                    prev_valid_frame = frame

                yield from drain_ready_frames()
        finally:
            reader.close()
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hamer-read") as executor:
            pending_futures: dict[int, Future[np.ndarray | None]] = {}
            next_submit_idx = 0

            while next_submit_idx < min(buffer_size, num_frames):
                pending_futures[next_submit_idx] = executor.submit(
                    _try_load_rgb_frame_from_path, image_paths[next_submit_idx]
                )
                next_submit_idx += 1

            for frame_idx, image_path in enumerate(image_paths):
                future = pending_futures.pop(frame_idx)
                frame = future.result()
                while next_submit_idx < num_frames and len(pending_futures) < buffer_size:
                    pending_futures[next_submit_idx] = executor.submit(
                        _try_load_rgb_frame_from_path, image_paths[next_submit_idx]
                    )
                    next_submit_idx += 1

                if frame is None:
                    print(f"  Warning: failed to read image, will use a placeholder frame: {image_path}")
                    pending_missing_indices.append(frame_idx)
                else:
                    if pending_missing_indices:
                        resolve_pending_with(frame_idx, frame)
                    ready_frames[frame_idx] = frame
                    prev_valid_idx = frame_idx
                    prev_valid_frame = frame

                yield from drain_ready_frames()

    if pending_missing_indices:
        if prev_valid_frame is None:
            raise FileNotFoundError(
                f"Failed to read every image in this sequence. First path: {image_paths[0]}"
            )
        resolve_pending_with(None, prev_valid_frame)

    if missing_count > 0:
        print(
            f"  Warning: replaced {missing_count} missing frame(s) with the nearest valid frame."
        )

    yield from drain_ready_frames()


def _load_rgb_frames_from_paths_with_fallback(
    image_paths: list[str] | list[Path],
) -> list[np.ndarray]:
    """Load RGB frames from disk and replace unreadable frames with the nearest valid frame."""
    return list(_iter_loaded_rgb_frames_from_paths_with_fallback(image_paths))


def _iter_optional_rgb_frames_from_paths(
    image_paths: list[str] | list[Path],
):
    """Yield frames in order without substituting unreadable images."""
    if not image_paths:
        return

    has_stateful_frame_uris = any(
        _parse_video_frame_uri(path) is not None
        or _is_hot3d_vrs_frame_uri(path)
        for path in image_paths
    )
    if has_stateful_frame_uris:
        reader = _FramePathReader()
        try:
            for image_path in image_paths:
                yield reader.try_load(image_path)
        finally:
            reader.close()
        return

    workers, _ = _resolve_prefetch_settings(len(image_paths))
    if workers <= 1:
        reader = _FramePathReader()
        try:
            for image_path in image_paths:
                yield reader.try_load(image_path)
        finally:
            reader.close()
        return

    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="hamer-read",
    ) as executor:
        yield from executor.map(_try_load_rgb_frame_from_path, image_paths)


def _encode_auto_detect_single_frame(
    img_rgb: np.ndarray,
    runtime: dict,
    rescale_factor: float,
):
    """Run auto-detect HaMeR encoding for one RGB frame."""
    detector = runtime.get("detector")
    cpm = runtime.get("cpm")
    backbone = runtime["backbone"]
    mano_head = runtime["mano_head"]
    model_cfg = runtime["model_cfg"]
    device = runtime["device"]

    if detector is None or cpm is None:
        raise ValueError("runtime missing detector/cpm; build it with with_detector=True")

    img_cv2 = img_rgb[:, :, ::-1].copy()  # RGB -> BGR

    det_out = detector(img_cv2)

    det_instances = det_out["instances"]
    valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
    pred_bboxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
    pred_scores = det_instances.scores[valid_idx].cpu().numpy()

    if len(pred_bboxes) == 0:
        return [], []

    vitposes_out = cpm.predict_pose(
        img_rgb,
        [np.concatenate([pred_bboxes, pred_scores[:, None]], axis=1)],
    )

    bboxes = []
    is_right_list = []
    for vitposes in vitposes_out:
        left_hand_keyp = vitposes["keypoints"][-42:-21]
        right_hand_keyp = vitposes["keypoints"][-21:]

        keyp = left_hand_keyp
        valid = keyp[:, 2] > 0.5
        if sum(valid) > 3:
            bbox = [
                keyp[valid, 0].min(),
                keyp[valid, 1].min(),
                keyp[valid, 0].max(),
                keyp[valid, 1].max(),
            ]
            bboxes.append(bbox)
            is_right_list.append(0.0)

        keyp = right_hand_keyp
        valid = keyp[:, 2] > 0.5
        if sum(valid) > 3:
            bbox = [
                keyp[valid, 0].min(),
                keyp[valid, 1].min(),
                keyp[valid, 0].max(),
                keyp[valid, 1].max(),
            ]
            bboxes.append(bbox)
            is_right_list.append(1.0)

    if len(bboxes) == 0:
        return [], []

    boxes = np.stack(bboxes).astype(np.float32)
    right = np.stack(is_right_list).astype(np.float32)

    dataset = ViTDetDataset(
        model_cfg,
        img_cv2,
        boxes=boxes,
        right=right,
        rescale_factor=rescale_factor,
        train=False,
    )

    frame_feats = []
    frame_meta = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        img_tensor = torch.from_numpy(item["img"])  # (3, H, W)
        batch = {"img": img_tensor.unsqueeze(0)}
        feats = _encode_batch_with_transformer(backbone, mano_head, batch, device)
        frame_feats.append(feats)
        frame_meta.append(item)

    return frame_feats, frame_meta


def _encode_bbx_single_frame(
    img_rgb: np.ndarray,
    bbx_frame: np.ndarray,
    runtime: dict,
    rescale_factor: float,
    return_meta: bool = True,
) -> tuple[torch.Tensor, list[dict]]:
    """Run bbox-based HaMeR encoding for one RGB frame."""
    backbone = runtime["backbone"]
    mano_head = runtime["mano_head"]
    model_cfg = runtime["model_cfg"]
    device = runtime["device"]

    img_cv2 = img_rgb[:, :, ::-1].copy()  # RGB -> BGR
    frame_feats = torch.zeros(2, 1024, dtype=torch.float32, device=device)
    frame_meta: list[dict] = []

    for side_idx, side_name in enumerate(["left", "right"]):
        cx, cy, s = bbx_frame[side_idx].tolist()

        if s <= 0:
            if return_meta:
                frame_meta.append({"side": side_name, "exists": False})
            continue

        w = h = s
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0

        boxes_arr = np.array([[x1, y1, x2, y2]], dtype=np.float32)
        right_arr = np.array([1.0 if side_name == "right" else 0.0], dtype=np.float32)

        dataset = ViTDetDataset(
            model_cfg,
            img_cv2,
            boxes=boxes_arr,
            right=right_arr,
            rescale_factor=rescale_factor,
            train=False,
        )

        item = dataset[0]
        img_tensor = torch.from_numpy(item["img"])  # (3, H, W)
        batch = {"img": img_tensor.unsqueeze(0)}
        feats = _encode_batch_with_transformer(backbone, mano_head, batch, device)

        frame_feats[side_idx, :] = feats.squeeze(0)
        if return_meta:
            item["side"] = side_name
            item["exists"] = True
            frame_meta.append(item)

    return frame_feats, frame_meta


def encode_auto_detect(
    img_path: Path,
    checkpoint: str = DEFAULT_CHECKPOINT,
    body_detector: str = "vitdet",
    rescale_factor: float = 2.0,
):
    """
    路径一：完全沿用原生 HaMeR 的前处理（Detectron2 + ViTPose + ViTDetDataset），
    只提供整张图片，返回每只手的 encoder 特征。
    """
    img_cv2 = cv2.imread(str(img_path))
    assert img_cv2 is not None, f"Failed to read image: {img_path}"

    all_feats, all_meta = encode_auto_detect_from_rgb_array(
        img_cv2[:, :, ::-1],  # BGR -> RGB
        checkpoint=checkpoint,
        body_detector=body_detector,
        rescale_factor=rescale_factor,
    )
    return all_feats, all_meta


def encode_auto_detect_from_rgb_array(
    img_rgb: np.ndarray,
    checkpoint: str = DEFAULT_CHECKPOINT,
    body_detector: str = "vitdet",
    rescale_factor: float = 2.0,
):
    """
    和 encode_auto_detect 完全一样的流程，但输入是一帧 RGB 图像（np.ndarray, HxWx3）。
    方便后续对 tensor 序列做整段编码。
    """
    from thirdparty.hamer.hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
    from hamer.vitpose_model import ViTPoseModel
    from detectron2.config import LazyConfig
    import thirdparty.hamer.hamer as hamer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, mano_head, model_cfg = build_encoder_from_ckpt(checkpoint)
    backbone = backbone.to(device)
    mano_head = mano_head.to(device)

    # 1) 人体检测（和 demo.py 一样）
    if body_detector == "vitdet":
        cfg_path = Path(hamer.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"
        detectron2_cfg = LazyConfig.load(str(cfg_path))
        detectron2_cfg.train.init_checkpoint = (
            "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/"
            "f328730692/model_final_f05665.pkl"
        )
        for i in range(3):
            detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
        detector = DefaultPredictor_Lazy(detectron2_cfg)
    else:
        raise NotImplementedError("Only vitdet path is mirrored here for simplicity.")

    runtime = {
        "device": device,
        "backbone": backbone,
        "mano_head": mano_head,
        "model_cfg": model_cfg,
        "detector": detector,
        "cpm": ViTPoseModel(device),
    }
    return _encode_auto_detect_single_frame(
        img_rgb=img_rgb,
        runtime=runtime,
        rescale_factor=rescale_factor,
    )


def encode_seq_auto_detect_from_imgseq(
    imgseq: torch.Tensor,
    checkpoint: str = DEFAULT_CHECKPOINT,
    body_detector: str = "vitdet",
    rescale_factor: float = 2.0,
    runtime: dict | None = None,
):
    """
    针对一个 RGB 图像序列做整段编码。

    Args:
        imgseq: 形状 (F, H, W, 3)，RGB，通常来自 HOI4D 的 dummy_data["imgseq"]。

    Returns:
        feats_seq: 长度为 F 的列表，每个元素是该帧所有手的特征列表（与 encode_auto_detect 返回一致）。
        meta_seq:  长度为 F 的列表，每个元素是该帧所有手的 meta 列表。
    """
    assert imgseq.ndim == 4 and imgseq.shape[-1] == 3, "imgseq 应为 (F, H, W, 3) 的 RGB tensor"

    runtime = runtime or build_hamer_runtime(
        checkpoint=checkpoint,
        body_detector=body_detector,
        with_detector=True,
    )
    device = runtime["device"]
    backbone = runtime["backbone"]
    mano_head = runtime["mano_head"]
    model_cfg = runtime["model_cfg"]
    detector = runtime.get("detector")
    cpm = runtime.get("cpm")

    if detector is None or cpm is None:
        raise ValueError("runtime missing detector/cpm; build it with with_detector=True")

    feats_seq = []
    meta_seq = []

    F = imgseq.shape[0]
    for t in range(F):
        frame_feats, frame_meta = _encode_auto_detect_single_frame(
            img_rgb=_frame_tensor_to_rgb_numpy(imgseq[t]),
            runtime=runtime,
            rescale_factor=rescale_factor,
        )
        feats_seq.append(frame_feats)
        meta_seq.append(frame_meta)

    return feats_seq, meta_seq


def encode_seq_from_bbx(
    imgseq: torch.Tensor,
    bbx_xys: torch.Tensor,
    checkpoint: str = DEFAULT_CHECKPOINT,
    rescale_factor: float = 2.0,
    runtime: dict | None = None,
    return_meta: bool = True,
):
    """
    针对一个 RGB 图像序列做整段编码，**不再自动检测手的 bbox**，
    而是使用 ``bbx_xys``）。

    Args:
        imgseq: 形状 (F, H, W, 3)，RGB，通常来自 dummy_data["imgseq"]。
        bbx_xys: 形状 (F, 2, 3)，每帧左右手的 [cx, cy, s]：
            - cx, cy: 像素坐标（full image 上）
            - s: 手的方形 bbox 边长（通常是手关键点水平/垂直跨度的 max，外加一点 padding）

    Returns:
        feats_seq: 形状 (F, 2, 1024) 的 tensor，
                   [:, 0, :] 是左手特征，[:, 1, :] 是右手特征
                   不存在的手用全 0 填充
        meta_seq:  长度为 F 的列表，每个元素是该帧所有手的 meta 列表（来自 ViTDetDataset）。
    """
    assert imgseq.ndim == 4 and imgseq.shape[-1] == 3, "imgseq 应为 (F, H, W, 3) 的 RGB tensor"
    assert bbx_xys.ndim == 3 and bbx_xys.shape[1:] == (2, 3), "bbx_xys 应为 (F, 2, 3)"

    runtime = runtime or build_hamer_runtime(
        checkpoint=checkpoint,
        with_detector=False,
    )
    device = runtime["device"]
    backbone = runtime["backbone"]
    mano_head = runtime["mano_head"]
    model_cfg = runtime["model_cfg"]

    F = imgseq.shape[0]

    # 初始化固定形状的特征张量 (F, 2, 1024)，用 0 填充
    feats_seq = torch.zeros(F, 2, 1024, dtype=torch.float32, device=device)
    meta_seq: list[list[dict]] = []

    for t in range(F):
        frame_feats, frame_meta = _encode_bbx_single_frame(
            img_rgb=_frame_tensor_to_rgb_numpy(imgseq[t]),
            bbx_frame=bbx_xys[t].detach().cpu().numpy(),
            runtime=runtime,
            rescale_factor=rescale_factor,
            return_meta=return_meta,
        )
        feats_seq[t, :, :] = frame_feats
        if return_meta:
            meta_seq.append(frame_meta)

    return feats_seq, meta_seq


def encode_seq_auto_detect_from_paths(
    image_paths: list[str] | list[Path],
    checkpoint: str = DEFAULT_CHECKPOINT,
    body_detector: str = "vitdet",
    rescale_factor: float = 2.0,
    runtime: dict | None = None,
):
    """Stream auto-detect HaMeR encoding from image paths without stacking full imgseq."""
    runtime = runtime or build_hamer_runtime(
        checkpoint=checkpoint,
        body_detector=body_detector,
        with_detector=True,
    )

    feats_seq = []
    meta_seq = []
    frames = _load_rgb_frames_from_paths_with_fallback(image_paths)
    for img_rgb in frames:
        frame_feats, frame_meta = _encode_auto_detect_single_frame(
            img_rgb=img_rgb,
            runtime=runtime,
            rescale_factor=rescale_factor,
        )
        feats_seq.append(frame_feats)
        meta_seq.append(frame_meta)

    return feats_seq, meta_seq


def encode_seq_from_bbx_paths(
    image_paths: list[str] | list[Path],
    bbx_xys: torch.Tensor,
    checkpoint: str = DEFAULT_CHECKPOINT,
    rescale_factor: float = 2.0,
    runtime: dict | None = None,
    return_meta: bool = True,
    batch_size: int = 16,
):
    """Stream crops from paths and batch HaMeR token extraction across frames/hands."""
    assert bbx_xys.ndim == 3 and bbx_xys.shape[1:] == (2, 3), "bbx_xys 应为 (F, 2, 3)"
    if len(image_paths) != bbx_xys.shape[0]:
        raise ValueError(
            f"image_paths length ({len(image_paths)}) does not match bbx_xys frames ({bbx_xys.shape[0]})"
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    runtime = runtime or build_hamer_runtime(
        checkpoint=checkpoint,
        with_detector=False,
    )
    device = runtime["device"]
    backbone = runtime["backbone"]
    mano_head = runtime["mano_head"]
    model_cfg = runtime["model_cfg"]

    F = len(image_paths)
    feats_seq = torch.zeros(F, 2, 1024, dtype=torch.float32, device=device)
    meta_seq: list[list[dict]] = [[] for _ in range(F)] if return_meta else []
    pending_images: list[torch.Tensor] = []
    pending_slots: list[tuple[int, int]] = []

    def flush_pending() -> None:
        if not pending_images:
            return
        batch = {"img": torch.stack(pending_images, dim=0)}
        batch_feats = _encode_batch_with_transformer(backbone, mano_head, batch, device)
        for feature, (frame_idx, side_idx) in zip(batch_feats, pending_slots):
            feats_seq[frame_idx, side_idx] = feature
        pending_images.clear()
        pending_slots.clear()

    frames = _iter_loaded_rgb_frames_from_paths_with_fallback(image_paths)
    for frame_idx, img_rgb in enumerate(frames):
        img_cv2 = img_rgb[:, :, ::-1].copy()
        bbx_frame = bbx_xys[frame_idx].detach().cpu().numpy()
        for side_idx, side_name in enumerate(["left", "right"]):
            cx, cy, size = bbx_frame[side_idx].tolist()
            if size <= 0:
                if return_meta:
                    meta_seq[frame_idx].append({"side": side_name, "exists": False})
                continue
            half = size / 2.0
            boxes_arr = np.asarray(
                [[cx - half, cy - half, cx + half, cy + half]],
                dtype=np.float32,
            )
            right_arr = np.asarray([float(side_idx == 1)], dtype=np.float32)
            dataset = ViTDetDataset(
                model_cfg,
                img_cv2,
                boxes=boxes_arr,
                right=right_arr,
                rescale_factor=rescale_factor,
                train=False,
            )
            item = dataset[0]
            pending_images.append(torch.from_numpy(item["img"]))
            pending_slots.append((frame_idx, side_idx))
            if return_meta:
                item["side"] = side_name
                item["exists"] = True
                meta_seq[frame_idx].append(item)
            if len(pending_images) >= batch_size:
                flush_pending()
    flush_pending()

    return feats_seq, meta_seq


def encode_seq_from_bbx_frames(
    rgb_frames: list[np.ndarray],
    bbx_xys: torch.Tensor,
    checkpoint: str = DEFAULT_CHECKPOINT,
    rescale_factor: float = 2.0,
    runtime: dict | None = None,
    return_meta: bool = True,
    batch_size: int = 16,
):
    """Batch HaMeR crops from already-decoded RGB frames.

    This is the in-memory counterpart of :func:`encode_seq_from_bbx_paths`.
    It intentionally uses the same ``ViTDetDataset`` reference preprocessing,
    allowing a detector pass to reuse its decoded frames without changing the
    resulting crop or feature contract.
    """
    assert bbx_xys.ndim == 3 and bbx_xys.shape[1:] == (2, 3), (
        "bbx_xys must have shape (F,2,3)"
    )
    if len(rgb_frames) != bbx_xys.shape[0]:
        raise ValueError(
            f"rgb_frames length ({len(rgb_frames)}) does not match "
            f"bbx_xys frames ({bbx_xys.shape[0]})"
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    runtime = runtime or build_hamer_runtime(
        checkpoint=checkpoint,
        with_detector=False,
    )
    device = runtime["device"]
    backbone = runtime["backbone"]
    mano_head = runtime["mano_head"]
    model_cfg = runtime["model_cfg"]

    frame_count = len(rgb_frames)
    feats_seq = torch.zeros(
        frame_count,
        2,
        1024,
        dtype=torch.float32,
        device=device,
    )
    meta_seq: list[list[dict]] = (
        [[] for _ in range(frame_count)] if return_meta else []
    )
    pending_images: list[torch.Tensor] = []
    pending_slots: list[tuple[int, int]] = []

    def flush_pending() -> None:
        if not pending_images:
            return
        batch = {"img": torch.stack(pending_images, dim=0)}
        batch_feats = _encode_batch_with_transformer(
            backbone,
            mano_head,
            batch,
            device,
        )
        for feature, (frame_idx, side_idx) in zip(
            batch_feats,
            pending_slots,
            strict=True,
        ):
            feats_seq[frame_idx, side_idx] = feature
        pending_images.clear()
        pending_slots.clear()

    for frame_idx, img_rgb in enumerate(rgb_frames):
        image_array = np.asarray(img_rgb)
        if image_array.ndim != 3 or image_array.shape[2] != 3:
            raise ValueError(
                f"Expected RGB frame {frame_idx} to have shape HxWx3, "
                f"got {image_array.shape}"
            )
        img_cv2 = image_array[:, :, ::-1].copy()
        bbx_frame = bbx_xys[frame_idx].detach().cpu().numpy()
        for side_idx, side_name in enumerate(["left", "right"]):
            cx, cy, size = bbx_frame[side_idx].tolist()
            if size <= 0:
                if return_meta:
                    meta_seq[frame_idx].append(
                        {"side": side_name, "exists": False}
                    )
                continue
            half = size / 2.0
            boxes_arr = np.asarray(
                [[cx - half, cy - half, cx + half, cy + half]],
                dtype=np.float32,
            )
            right_arr = np.asarray(
                [float(side_idx == 1)],
                dtype=np.float32,
            )
            dataset = ViTDetDataset(
                model_cfg,
                img_cv2,
                boxes=boxes_arr,
                right=right_arr,
                rescale_factor=rescale_factor,
                train=False,
            )
            item = dataset[0]
            pending_images.append(torch.from_numpy(item["img"]))
            pending_slots.append((frame_idx, side_idx))
            if return_meta:
                item["side"] = side_name
                item["exists"] = True
                meta_seq[frame_idx].append(item)
            if len(pending_images) >= batch_size:
                flush_pending()
    flush_pending()
    return feats_seq, meta_seq


def _torch_gaussian_blur_batch(
    image: torch.Tensor,
    sigmas: list[float | None],
) -> torch.Tensor:
    """Apply one fixed Gaussian per output image with depthwise ``conv2d``.

    ``image`` is a single float32 RGB frame shaped ``(1, 3, H, W)``.  The
    frame is shared by all requested hands; each hand may use a different
    sigma.  A ``None`` sigma selects an identity kernel, matching HaMeR's
    conditional antialiasing path.
    """
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError(f"Expected one NCHW frame, got {tuple(image.shape)}")
    if not sigmas:
        return image[:0]

    radii = [
        0 if sigma is None else int(4.0 * float(sigma) + 0.5)
        for sigma in sigmas
    ]
    max_radius = max(radii)
    output_count = len(sigmas)
    if max_radius == 0:
        return image.expand(output_count, -1, -1, -1)

    coordinates = torch.arange(
        -max_radius,
        max_radius + 1,
        device=image.device,
        dtype=image.dtype,
    )
    kernels = []
    for sigma, radius in zip(sigmas, radii, strict=True):
        if sigma is None or radius == 0:
            kernel_1d = torch.zeros_like(coordinates)
            kernel_1d[max_radius] = 1.0
        else:
            in_support = coordinates.abs() <= radius
            kernel_1d = torch.exp(-0.5 * (coordinates / float(sigma)).square())
            kernel_1d = torch.where(in_support, kernel_1d, 0.0)
            kernel_1d = kernel_1d / kernel_1d.sum()
        kernels.append(torch.outer(kernel_1d, kernel_1d))

    channels = int(image.shape[1])
    weights = torch.stack(kernels, dim=0)
    weights = weights.repeat_interleave(channels, dim=0).unsqueeze(1)
    grouped_input = image.expand(output_count, -1, -1, -1).contiguous()
    grouped_input = grouped_input.reshape(
        1,
        output_count * channels,
        image.shape[2],
        image.shape[3],
    )
    grouped_input = torch_f.pad(
        grouped_input,
        (max_radius, max_radius, max_radius, max_radius),
        mode="replicate",
    )
    blurred = torch_f.conv2d(
        grouped_input,
        weights,
        groups=output_count * channels,
    )
    return blurred.reshape(
        output_count,
        channels,
        image.shape[2],
        image.shape[3],
    )


def _preprocess_hamer_crops_torch(
    img_rgb: np.ndarray,
    boxes: np.ndarray,
    right: np.ndarray,
    *,
    model_cfg,
    rescale_factor: float,
    device: torch.device,
    gaussian_mode: str = "reference",
) -> list[torch.Tensor]:
    """Create normalized HaMeR crops without returning the frame to the CPU.

    The decoded uint8 frame is uploaded once, converted to float32 once, and
    shared by the left/right hand operations.  Gaussian antialiasing, flip,
    affine crop, and normalization all stay on ``device``.
    """
    image_array = np.asarray(img_rgb)
    if image_array.ndim != 3 or image_array.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got {image_array.shape}")
    boxes = np.asarray(boxes, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32).reshape(-1)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"Expected boxes (N,4), got {boxes.shape}")
    if len(boxes) != len(right):
        raise ValueError(f"boxes/right length mismatch: {len(boxes)} != {len(right)}")
    if not len(boxes):
        return []
    gaussian_mode = str(gaussian_mode).strip().lower()
    if gaussian_mode not in {"reference", "off"}:
        raise ValueError(
            "gaussian_mode must be 'reference' or 'off', "
            f"got {gaussian_mode!r}"
        )

    image_size = int(model_cfg.MODEL.IMAGE_SIZE)
    bbox_shape = model_cfg.MODEL.get("BBOX_SHAPE", None)
    centers = (boxes[:, 2:4] + boxes[:, 0:2]) * 0.5
    scaled_shapes = rescale_factor * (boxes[:, 2:4] - boxes[:, 0:2])
    bbox_sizes = np.asarray(
        [
            float(
                expand_to_aspect_ratio(
                    shape,
                    target_aspect_ratio=bbox_shape,
                ).max()
            )
            for shape in scaled_shapes
        ],
        dtype=np.float32,
    )

    sigmas: list[float | None] = []
    for bbox_size in bbox_sizes.tolist():
        downsampling_factor = bbox_size / image_size / 2.0
        sigmas.append(
            (downsampling_factor - 1.0) / 2.0
            if downsampling_factor > 1.1
            else None
        )

    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        enabled=False,
    ):
        image_cpu = torch.from_numpy(np.ascontiguousarray(image_array))
        # Transfer uint8 rather than float32 so the host-to-device payload is 4x
        # smaller.  The only dtype conversion then happens on the target device.
        image_device = image_cpu.to(device=device)
        image_float = (
            image_device.permute(2, 0, 1)
            .unsqueeze(0)
            .to(dtype=torch.float32)
        )
        if gaussian_mode == "reference":
            blurred = _torch_gaussian_blur_batch(image_float, sigmas)
        else:
            # Diagnostic fast path: bilinear grid sampling remains enabled, but
            # the reference pre-downsampling Gaussian is omitted.  This keeps
            # random bbox geometry intact and must be feature-validated before
            # an experiment opts into it.
            blurred = None

        centers_tensor = torch.as_tensor(
            centers,
            device=device,
            dtype=torch.float32,
        )
        bbox_sizes_tensor = torch.as_tensor(
            bbox_sizes,
            device=device,
            dtype=torch.float32,
        )
        right_tensor = torch.as_tensor(right, device=device, dtype=torch.float32)
        coordinates = (
            torch.arange(image_size, device=device, dtype=torch.float32)
            - image_size * 0.5
        )
        sample_scale = bbox_sizes_tensor / image_size
        x_direction = torch.where(right_tensor > 0, 1.0, -1.0)
        source_x = (
            centers_tensor[:, 0, None, None]
            + x_direction[:, None, None]
            * sample_scale[:, None, None]
            * coordinates[None, None, :]
        ).expand(-1, image_size, -1)
        source_y = (
            centers_tensor[:, 1, None, None]
            + sample_scale[:, None, None]
            * coordinates[None, :, None]
        ).expand(-1, -1, image_size)

        image_height, image_width = image_array.shape[:2]
        if image_width > 1:
            grid_x = source_x * (2.0 / (image_width - 1)) - 1.0
        else:
            grid_x = torch.zeros_like(source_x)
        if image_height > 1:
            grid_y = source_y * (2.0 / (image_height - 1)) - 1.0
        else:
            grid_y = torch.zeros_like(source_y)
        sampling_grid = torch.stack((grid_x, grid_y), dim=-1)
        if blurred is None:
            # Stack all hand grids vertically and sample the shared frame once.
            # ``grid_sample`` does not broadcast a batch-1 input to N grids;
            # this layout avoids copying the full-resolution frame per hand.
            combined_grid = sampling_grid.reshape(
                1,
                len(sigmas) * image_size,
                image_size,
                2,
            )
            combined_crops = torch_f.grid_sample(
                image_float,
                combined_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            crops = combined_crops[0].reshape(
                3,
                len(sigmas),
                image_size,
                image_size,
            ).permute(1, 0, 2, 3)
        else:
            crops = torch_f.grid_sample(
                blurred,
                sampling_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )

        mean = 255.0 * torch.as_tensor(
            model_cfg.MODEL.IMAGE_MEAN,
            device=device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1)
        std = 255.0 * torch.as_tensor(
            model_cfg.MODEL.IMAGE_STD,
            device=device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1)
        crops = (crops - mean) / std
    return list(crops.unbind(dim=0))


def _contiguous_true_runs(mask: torch.Tensor) -> list[list[int]]:
    """Return contiguous true-index runs from a one-dimensional CPU mask."""
    indices = torch.nonzero(mask, as_tuple=False).flatten().tolist()
    if not indices:
        return []
    runs: list[list[int]] = []
    run_start = 0
    for position in range(1, len(indices)):
        if indices[position] != indices[position - 1] + 1:
            runs.append(indices[run_start:position])
            run_start = position
    runs.append(indices[run_start:])
    return runs


def _build_temporal_anchor_mask(
    target_mask: torch.Tensor,
    temporal_stride: int,
) -> torch.Tensor:
    """Select first/last and strided anchors in each valid hand segment."""
    if target_mask.ndim != 3:
        raise ValueError(f"Expected temporal mask (B,L,H), got {tuple(target_mask.shape)}")
    if temporal_stride < 1:
        raise ValueError(f"temporal_stride must be >= 1, got {temporal_stride}")
    target_mask = target_mask.to(device="cpu", dtype=torch.bool)
    if temporal_stride == 1:
        return target_mask.clone()

    anchor_mask = torch.zeros_like(target_mask)
    batch_count, _, hand_count = target_mask.shape
    for batch_idx in range(batch_count):
        for hand_idx in range(hand_count):
            for run in _contiguous_true_runs(target_mask[batch_idx, :, hand_idx]):
                anchors = run[::temporal_stride]
                if anchors[-1] != run[-1]:
                    anchors.append(run[-1])
                anchor_mask[batch_idx, anchors, hand_idx] = True
    return anchor_mask


def _interpolate_temporal_hamer_features(
    features: torch.Tensor,
    encoded_mask: torch.Tensor,
    target_mask: torch.Tensor,
    anchor_mask: torch.Tensor,
) -> int:
    """Linearly fill valid temporal slots between successfully encoded anchors."""
    expected_mask_shape = tuple(features.shape[:-1])
    for name, value in (
        ("encoded_mask", encoded_mask),
        ("target_mask", target_mask),
        ("anchor_mask", anchor_mask),
    ):
        if tuple(value.shape) != expected_mask_shape:
            raise ValueError(
                f"Expected {name} shape {expected_mask_shape}, got {tuple(value.shape)}"
            )

    target_cpu = target_mask.to(device="cpu", dtype=torch.bool)
    anchor_cpu = anchor_mask.to(device="cpu", dtype=torch.bool)
    encoded_cpu = encoded_mask.detach().to(device="cpu", dtype=torch.bool)
    device = features.device
    filled_count = 0

    with torch.inference_mode():
        batch_count, _, hand_count = target_cpu.shape
        for batch_idx in range(batch_count):
            for hand_idx in range(hand_count):
                for run in _contiguous_true_runs(target_cpu[batch_idx, :, hand_idx]):
                    anchors = [
                        frame_idx
                        for frame_idx in run
                        if bool(anchor_cpu[batch_idx, frame_idx, hand_idx])
                    ]
                    # Do not conceal a failed anchor decode. Leaving this run
                    # incomplete lets the caller's missing-image policy fail.
                    if not anchors or not all(
                        bool(encoded_cpu[batch_idx, frame_idx, hand_idx])
                        for frame_idx in anchors
                    ):
                        continue

                    source_indices = torch.as_tensor(
                        anchors,
                        device=device,
                        dtype=torch.long,
                    )
                    target_indices = torch.as_tensor(
                        run,
                        device=device,
                        dtype=torch.long,
                    )
                    right_positions = torch.searchsorted(source_indices, target_indices)
                    right_positions = right_positions.clamp(max=len(anchors) - 1)
                    left_positions = (right_positions - 1).clamp(min=0)
                    left_indices = source_indices[left_positions]
                    right_indices = source_indices[right_positions]
                    denominator = (right_indices - left_indices).clamp(min=1)
                    alpha = (
                        (target_indices - left_indices).to(dtype=features.dtype)
                        / denominator.to(dtype=features.dtype)
                    ).unsqueeze(-1)
                    left_features = features[
                        batch_idx,
                        left_indices,
                        hand_idx,
                    ]
                    right_features = features[
                        batch_idx,
                        right_indices,
                        hand_idx,
                    ]
                    features[batch_idx, target_indices, hand_idx] = torch.lerp(
                        left_features,
                        right_features,
                        alpha,
                    )
                    encoded_mask[batch_idx, target_indices, hand_idx] = True
                    filled_count += len(run) - len(anchors)
    return filled_count


def encode_batch_from_bbx_paths(
    image_paths: list[list[str] | tuple[str, ...]],
    bbx_xys: torch.Tensor,
    encode_mask: torch.Tensor,
    rescale_factors: torch.Tensor | list[float] | tuple[float, ...],
    *,
    runtime: dict,
    batch_size: int = 16,
    preprocess_backend: str = "skimage",
    gaussian_mode: str = "reference",
    temporal_stride: int = 1,
    amp_dtype: str = "inherit",
    video_workers: int | None = None,
    video_prefetch_buffer: int | None = None,
    feature_dim: int = 1024,
    encode_batch_fn=None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Encode selected hands from a padded GENHAND batch.

    Images and normalized 256x256 crops are streamed, so memory is bounded by
    ``batch_size`` rather than ``B * L * 2``.  ``temporal_stride > 1`` encodes
    first/last strided anchors in each valid segment and linearly interpolates
    the frozen tokens. Missing anchor frames stay incomplete so the v6 caller's
    missing-image policy can fail instead of concealing an I/O error.
    """
    if bbx_xys.ndim != 4 or tuple(bbx_xys.shape[2:]) != (2, 3):
        raise ValueError(
            f"Expected bbx_xys (B,L,2,3), got {tuple(bbx_xys.shape)}"
        )
    if tuple(encode_mask.shape) != tuple(bbx_xys.shape[:-1]):
        raise ValueError(
            f"Expected encode_mask {tuple(bbx_xys.shape[:-1])}, "
            f"got {tuple(encode_mask.shape)}"
        )
    if len(image_paths) != int(bbx_xys.shape[0]):
        raise ValueError(
            f"image_paths batch={len(image_paths)} does not match B={bbx_xys.shape[0]}"
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    feature_dim = int(feature_dim)
    if feature_dim < 1:
        raise ValueError(f"feature_dim must be >= 1, got {feature_dim}")
    preprocess_backend = str(preprocess_backend).strip().lower()
    if preprocess_backend not in {"skimage", "torch"}:
        raise ValueError(
            "preprocess_backend must be 'skimage' or 'torch', "
            f"got {preprocess_backend!r}"
        )
    gaussian_mode = str(gaussian_mode).strip().lower()
    if gaussian_mode not in {"reference", "off"}:
        raise ValueError(
            "gaussian_mode must be 'reference' or 'off', "
            f"got {gaussian_mode!r}"
        )
    temporal_stride = int(temporal_stride)
    if temporal_stride < 1:
        raise ValueError(f"temporal_stride must be >= 1, got {temporal_stride}")
    amp_dtype = str(amp_dtype).strip().lower()
    if amp_dtype not in {"inherit", "none", "fp16", "bf16"}:
        raise ValueError(
            "amp_dtype must be 'inherit', 'none', 'fp16', or 'bf16', "
            f"got {amp_dtype!r}"
        )
    if video_workers is not None and int(video_workers) < 1:
        raise ValueError(f"video_workers must be >= 1, got {video_workers}")
    if video_prefetch_buffer is not None and int(video_prefetch_buffer) < 1:
        raise ValueError(
            "video_prefetch_buffer must be >= 1, "
            f"got {video_prefetch_buffer}"
        )

    device = torch.device(runtime["device"])
    backbone = runtime.get("backbone")
    mano_head = runtime.get("mano_head")
    model_cfg = runtime["model_cfg"]
    batch_count, max_length = bbx_xys.shape[:2]
    factors = torch.as_tensor(rescale_factors, dtype=torch.float32).reshape(-1)
    if factors.numel() != batch_count:
        raise ValueError(
            f"Expected one rescale factor per sample ({batch_count}), got {factors.numel()}"
        )
    if not bool(torch.isfinite(factors).all()) or bool((factors <= 0).any()):
        raise ValueError(f"Invalid HaMeR rescale factors: {factors.tolist()}")

    bbx_cpu = bbx_xys.detach().to(device="cpu", dtype=torch.float32)
    target_mask_cpu = encode_mask.detach().to(device="cpu", dtype=torch.bool)
    anchor_mask_cpu = _build_temporal_anchor_mask(
        target_mask_cpu,
        temporal_stride,
    )
    features = torch.zeros(
        batch_count,
        max_length,
        2,
        feature_dim,
        device=device,
        dtype=torch.float32,
    )
    encoded_mask = torch.zeros(
        batch_count,
        max_length,
        2,
        device=device,
        dtype=torch.bool,
    )
    pending_images: list[torch.Tensor] = []
    pending_slots: list[tuple[int, int, int]] = []
    stats = {
        "requested_hands": int(target_mask_cpu.sum().item()),
        "sampled_hands": int(anchor_mask_cpu.sum().item()),
        "temporal_stride": temporal_stride,
        "encoded_hands": 0,
        "interpolated_hands": 0,
        "missing_frames": 0,
        "read_frames": 0,
    }

    def flush_pending() -> None:
        if not pending_images:
            return
        hamer_batch = {"img": torch.stack(pending_images, dim=0)}
        if encode_batch_fn is None:
            if backbone is None or mano_head is None:
                raise KeyError("HaMeR runtime requires backbone and mano_head")
            with _hamer_autocast_context(device, amp_dtype):
                batch_features = _encode_batch_with_transformer(
                    backbone,
                    mano_head,
                    hamer_batch,
                    device,
                )
        else:
            batch_features = encode_batch_fn(runtime, hamer_batch)
        if batch_features.ndim != 2 or batch_features.shape != (
            len(pending_slots),
            feature_dim,
        ):
            raise ValueError(
                "Online image encoder returned "
                f"{tuple(batch_features.shape)}, expected "
                f"{(len(pending_slots), feature_dim)}"
            )
        slot_indices = torch.as_tensor(
            pending_slots,
            device=device,
            dtype=torch.long,
        )
        features[
            slot_indices[:, 0],
            slot_indices[:, 1],
            slot_indices[:, 2],
        ] = batch_features.detach().float()
        encoded_mask[
            slot_indices[:, 0],
            slot_indices[:, 1],
            slot_indices[:, 2],
        ] = True
        stats["encoded_hands"] += len(pending_slots)
        pending_images.clear()
        pending_slots.clear()

    decode_jobs: list[tuple[int, list[int], list[str] | list[Path]]] = []
    for batch_idx, paths in enumerate(image_paths):
        if paths is None:
            raise ValueError(f"image_paths[{batch_idx}] is missing")
        paths = list(paths)
        if len(paths) > max_length:
            raise ValueError(
                f"image_paths[{batch_idx}] has {len(paths)} frames, padded L={max_length}"
            )
        requested_by_frame = anchor_mask_cpu[batch_idx, : len(paths)].any(dim=-1)
        requested_frame_indices = torch.nonzero(
            requested_by_frame,
            as_tuple=False,
        ).flatten().tolist()
        if not requested_frame_indices:
            continue

        # Do not read frames whose hands are fully masked (for example TACO's
        # explicitly missing tail frames).  This also saves I/O for one-hand
        # or sparsely supervised sequences.
        requested_paths = [paths[frame_idx] for frame_idx in requested_frame_indices]
        decode_jobs.append((batch_idx, requested_frame_indices, requested_paths))

    decoder_workers, decoder_buffer = _resolve_video_batch_prefetch_settings(
        len(decode_jobs),
        sum(len(job[1]) for job in decode_jobs),
        workers=video_workers,
        buffer_size=video_prefetch_buffer,
    )
    stats["decoder_workers"] = decoder_workers
    stats["decoder_buffer"] = decoder_buffer

    for batch_idx, frame_idx, img_rgb in _iter_optional_rgb_frames_from_batch(
        decode_jobs,
        workers=decoder_workers,
        buffer_size=decoder_buffer,
    ):
        hand_indices = torch.nonzero(
            anchor_mask_cpu[batch_idx, frame_idx],
            as_tuple=False,
        ).flatten().tolist()
        if not hand_indices:
            continue
        if img_rgb is None:
            stats["missing_frames"] += 1
            continue
        stats["read_frames"] += 1

        boxes = []
        retained_hands = []
        for hand_idx in hand_indices:
            cx, cy, size = bbx_cpu[batch_idx, frame_idx, hand_idx].tolist()
            if not np.isfinite([cx, cy, size]).all() or size <= 0:
                continue
            half = size * 0.5
            boxes.append([cx - half, cy - half, cx + half, cy + half])
            retained_hands.append(int(hand_idx))
        if not retained_hands:
            continue

        right_flags = np.asarray(
            [float(hand_idx == 1) for hand_idx in retained_hands],
            dtype=np.float32,
        )
        boxes_array = np.asarray(boxes, dtype=np.float32)
        if preprocess_backend == "skimage":
            dataset = ViTDetDataset(
                model_cfg,
                img_rgb[:, :, ::-1].copy(),
                boxes=boxes_array,
                right=right_flags,
                rescale_factor=float(factors[batch_idx]),
                train=False,
            )
            crops = [
                torch.from_numpy(dataset[local_idx]["img"])
                for local_idx in range(len(retained_hands))
            ]
        else:
            crops = _preprocess_hamer_crops_torch(
                img_rgb,
                boxes_array,
                right_flags,
                model_cfg=model_cfg,
                rescale_factor=float(factors[batch_idx]),
                device=device,
                gaussian_mode=gaussian_mode,
            )
        for crop, hand_idx in zip(crops, retained_hands, strict=True):
            pending_images.append(crop)
            pending_slots.append((batch_idx, frame_idx, hand_idx))
            if len(pending_images) >= batch_size:
                flush_pending()

    flush_pending()
    if temporal_stride > 1:
        stats["interpolated_hands"] = _interpolate_temporal_hamer_features(
            features,
            encoded_mask,
            target_mask_cpu,
            anchor_mask_cpu,
        )
    return features, encoded_mask, stats


def encode_single_bbox_image(
    img_path: Path,
    bbox: np.ndarray,
    is_right: bool = True,
    checkpoint: str = DEFAULT_CHECKPOINT,
    rescale_factor: float = 2.0,
):
    """
    路径二：你提供「整图 + 手的 bbox」，这里用 ViTDetDataset 做裁剪与归一化，
    然后跑 encoder。

    is_right:
        - True: 视为右手，不做翻转；
        - False: 视为左手，会在 ViTDetDataset 里水平翻转成右手方向；
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone, mano_head, model_cfg = build_encoder_from_ckpt(checkpoint)
    backbone = backbone.to(device)
    mano_head = mano_head.to(device)

    img_cv2 = cv2.imread(str(img_path))
    assert img_cv2 is not None, f"Failed to read image: {img_path}"

    bbox = np.asarray(bbox, dtype=np.float32).reshape(-1, 4)
    right = np.array([1.0 if is_right else 0.0], dtype=np.float32)

    dataset = ViTDetDataset(
        model_cfg,
        img_cv2,
        boxes=bbox,
        right=right,
        rescale_factor=rescale_factor,
        train=False,
    )

    item = dataset[0]
    img_tensor = torch.from_numpy(item["img"])
    batch = {"img": img_tensor.unsqueeze(0)}
    feats = _encode_batch_with_transformer(backbone, mano_head, batch, device)

    return feats, item


def main():
    parser = argparse.ArgumentParser(description="HaMeR encoder demo (ckpt + dataset preproc)")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--image", type=str, default="example_data/example_image.png")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "bbox"],
        default="auto",
        help="'auto' 使用 Detectron2+ViTPose 自动找手；'bbox' 使用你提供的 bbox",
    )
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("x1", "y1", "x2", "y2"),
        help="Hand bounding box on the original image (used in bbox mode)",
    )
    parser.add_argument(
        "--right",
        action="store_true",
        help="Set if the bbox is a right hand (used in bbox mode)",
    )
    args = parser.parse_args()

    img_path = Path(args.image)

    if args.mode == "auto":
        feats_list, meta_list = encode_auto_detect(
            img_path=img_path,
            checkpoint=args.checkpoint,
        )
        print("num hands detected:", len(feats_list))
        for i, feats in enumerate(feats_list):
            print(f"hand {i} encoder feature shape:", feats.shape)
    else:
        if args.bbox is None:
            # 只是示例，不打算真的跑时可以忽略
            args.bbox = [50.0, 50.0, 200.0, 200.0]
        feats, item = encode_single_bbox_image(
            img_path=img_path,
            bbox=np.array(args.bbox, dtype=np.float32),
            is_right=args.right,
            checkpoint=args.checkpoint,
        )
        print("encoder feature shape:", feats.shape)


if __name__ == "__main__":
    # 只有直接运行本文件时，才会去初始化 HOI4D 等重依赖；
    # 被其它代码 import 时不会触发，从而避免环境冲突。
    from dataset.hoi4d import HOI4D
    from dataset.config_helpers import build_hoi4d_cfg

    data_cfg = build_hoi4d_cfg(
        split="train",
        data_mode="3d+pose",
        data_root="data",
        load_obj_on_init=True,
    )
    dataset = HOI4D(data_cfg)
    dummy_data = dataset[0]

    main()
