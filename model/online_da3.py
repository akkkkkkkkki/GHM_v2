from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import types
from types import MethodType
from typing import Any, Sequence

import numpy as np
import torch


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _get_field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value[name]
    return getattr(value, name)


def _get_optional_field(value: Any, name: str) -> Any | None:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _set_field(value: Any, name: str, field_value: Any) -> None:
    if isinstance(value, dict):
        value[name] = field_value
    else:
        setattr(value, name, field_value)


def _sample_for_quantile(value: torch.Tensor, max_samples: int = 100_000) -> torch.Tensor:
    value = value.reshape(-1)
    if value.numel() <= max_samples:
        return value
    indices = torch.randperm(value.numel(), device=value.device)[:max_samples]
    return value[indices]


def _process_mono_sky_independent(output: Any, threshold: float = 0.3) -> Any:
    """Apply DA3's mono-sky clamp independently along the batch dimension."""
    sky = _get_optional_field(output, "sky")
    if sky is None:
        return output

    depth = _get_field(output, "depth").clone()
    for batch_index in range(int(depth.shape[0])):
        non_sky = sky[batch_index] < threshold
        non_sky_count = int(non_sky.sum().item())
        sky_count = int((~non_sky).sum().item())
        if non_sky_count <= 10 or sky_count <= 10:
            continue
        sampled = _sample_for_quantile(depth[batch_index][non_sky])
        max_depth = torch.quantile(sampled, 0.99)
        depth[batch_index][~non_sky] = max_depth
    _set_field(output, "depth", depth)
    return output


def _least_squares_scale(metric_depth: torch.Tensor, relative_depth: torch.Tensor) -> torch.Tensor:
    metric_flat = metric_depth.reshape(-1)
    relative_flat = relative_depth.reshape(-1)
    numerator = torch.dot(metric_flat, relative_flat)
    denominator = torch.dot(relative_flat, relative_flat).clamp_min(1e-12)
    return numerator / denominator


def _apply_depth_alignment_independent(
    output: Any,
    metric_output: Any,
) -> Any:
    """Retain nested-DA3 metric alignment without coupling unrelated samples."""
    depth = _get_field(output, "depth").clone()
    confidence = _get_field(output, "depth_conf")
    metric_depth = _get_field(metric_output, "depth")
    metric_sky = _get_field(metric_output, "sky")
    extrinsics = _get_field(output, "extrinsics").clone()
    scale_factors: list[torch.Tensor] = []

    for batch_index in range(int(depth.shape[0])):
        non_sky = metric_sky[batch_index] < 0.3
        if int(non_sky.sum().item()) <= 10:
            raise RuntimeError(
                "DA3 metric alignment has insufficient non-sky pixels for "
                f"batch item {batch_index}"
            )
        confidence_values = _sample_for_quantile(
            confidence[batch_index][non_sky]
        )
        median_confidence = torch.quantile(confidence_values, 0.5)
        align_mask = (
            (confidence[batch_index] >= median_confidence)
            & non_sky
            & (metric_depth[batch_index] > 1e-2)
            & (depth[batch_index] > 1e-3)
        )
        if not bool(align_mask.any()):
            raise RuntimeError(
                f"DA3 metric alignment has no valid pixels for batch item {batch_index}"
            )
        scale = _least_squares_scale(
            metric_depth[batch_index][align_mask],
            depth[batch_index][align_mask],
        )
        depth[batch_index] *= scale
        extrinsics[batch_index, ..., :3, 3] *= scale
        scale_factors.append(scale)

    _set_field(output, "depth", depth)
    _set_field(output, "extrinsics", extrinsics)
    _set_field(output, "is_metric", 1)
    _set_field(output, "scale_factor", torch.stack(scale_factors))
    return output


def _handle_sky_independent(
    output: Any,
    metric_output: Any,
    sky_depth_default: float = 200.0,
) -> Any:
    """Apply nested-DA3's final sky rule independently per batch item."""
    metric_sky = _get_field(metric_output, "sky")
    depth = _get_field(output, "depth").clone()
    confidence = _get_optional_field(output, "depth_conf")
    confidence = confidence.clone() if confidence is not None else None

    for batch_index in range(int(depth.shape[0])):
        non_sky = metric_sky[batch_index] < 0.3
        if not bool(non_sky.any()):
            raise RuntimeError(
                f"DA3 sky handling has no non-sky pixels for batch item {batch_index}"
            )
        sampled = _sample_for_quantile(depth[batch_index][non_sky])
        max_depth = torch.minimum(
            torch.quantile(sampled, 0.99),
            depth.new_tensor(float(sky_depth_default)),
        )
        depth[batch_index][~non_sky] = max_depth
        if confidence is not None:
            confidence[batch_index][~non_sky] = 1.0

    _set_field(output, "depth", depth)
    if confidence is not None:
        _set_field(output, "depth_conf", confidence)
    return output


def _mono_sky_method(_self: Any, output: Any) -> Any:
    return _process_mono_sky_independent(output)


def _depth_alignment_method(_self: Any, output: Any, metric_output: Any) -> Any:
    return _apply_depth_alignment_independent(output, metric_output)


def _sky_method(
    _self: Any,
    output: Any,
    metric_output: Any,
    sky_depth_def: float = 200.0,
) -> Any:
    return _handle_sky_independent(output, metric_output, sky_depth_def)


def patch_da3_independent_batch_postprocess(api_model: Any) -> None:
    """Patch one nested DA3 instance so B independent N=1 scenes stay independent."""
    nested = getattr(api_model, "model", None)
    if nested is None or not hasattr(nested, "da3") or not hasattr(nested, "da3_metric"):
        raise TypeError(
            "Online DA3 requires a nested checkpoint exposing model.da3 and "
            "model.da3_metric"
        )
    if bool(getattr(nested, "_genhand_independent_batch_postprocess", False)):
        return

    nested.da3._process_mono_sky_estimation = MethodType(
        _mono_sky_method,
        nested.da3,
    )
    nested.da3_metric._process_mono_sky_estimation = MethodType(
        _mono_sky_method,
        nested.da3_metric,
    )
    nested._apply_depth_alignment = MethodType(
        _depth_alignment_method,
        nested,
    )
    nested._handle_sky_regions = MethodType(_sky_method, nested)
    nested._genhand_independent_batch_postprocess = True


def _install_depth_only_import_guards() -> None:
    if "depth_anything_3.utils.export" not in sys.modules:
        export_module = types.ModuleType("depth_anything_3.utils.export")

        def disabled_export(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("DA3 export is disabled in the online scene runtime")

        export_module.export = disabled_export
        sys.modules["depth_anything_3.utils.export"] = export_module

    if "depth_anything_3.utils.pose_align" not in sys.modules:
        pose_module = types.ModuleType("depth_anything_3.utils.pose_align")

        def disabled_pose_alignment(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError(
                "DA3 pose alignment is disabled in the online scene runtime"
            )

        pose_module.align_poses_umeyama = disabled_pose_alignment
        pose_module.batch_align_poses_umeyama = disabled_pose_alignment
        sys.modules["depth_anything_3.utils.pose_align"] = pose_module


def import_depth_anything3(da3_root: str | Path) -> Any:
    da3_root = Path(da3_root).expanduser().resolve()
    src_root = da3_root / "src"
    if not src_root.is_dir():
        raise FileNotFoundError(f"Missing DA3 source directory: {src_root}")
    src_text = str(src_root)
    if src_text not in sys.path:
        sys.path.insert(0, src_text)
    _install_depth_only_import_guards()
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3


def build_da3_runtime(
    *,
    da3_root: str | Path,
    checkpoint: str | Path,
    device: torch.device | str,
) -> dict[str, Any]:
    """Load one frozen nested DA3 runtime for a single DDP rank."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"DA3 checkpoint not found: {checkpoint}")
    DepthAnything3 = import_depth_anything3(da3_root)
    resolved_device = torch.device(device)
    api_model = DepthAnything3.from_pretrained(
        str(checkpoint),
        local_files_only=True,
    )
    api_model.requires_grad_(False)
    api_model.eval()
    api_model = api_model.to(resolved_device)
    patch_da3_independent_batch_postprocess(api_model)
    return {
        "api_model": api_model,
        "device": resolved_device,
        "checkpoint": str(checkpoint),
        "da3_root": str(Path(da3_root).expanduser().resolve()),
    }


def _parse_video_frame_uri(locator: str) -> tuple[str, int] | None:
    marker = "#frame="
    if marker not in locator:
        return None
    video_path, frame_text = locator.rsplit(marker, 1)
    try:
        frame_index = int(frame_text)
    except ValueError:
        return None
    if frame_index < 0:
        return None
    return video_path, frame_index


def load_rgb_video_frames(
    video_path: str,
    frame_indices,
    *,
    video_decoder_threads: int = 1,
    video_open_retries: int = 3,
    video_retry_delay_seconds: float = 0.25,
) -> dict[int, np.ndarray]:
    """Decode several frames while opening and seeking a video only once.

    Full-image conditioning commonly requests a contiguous 120-frame clip.
    Opening an FFmpeg decoder independently for every frame is substantially
    slower than DINO itself, so keep one capture open and read consecutive
    frame indices in order.
    """
    import cv2

    requested = sorted({int(frame_index) for frame_index in frame_indices})
    if not requested:
        return {}
    if requested[0] < 0:
        raise ValueError("Video frame indices must be non-negative")

    decoder_threads = max(1, int(video_decoder_threads))
    retry_count = max(0, int(video_open_retries))
    retry_delay = max(0.0, float(video_retry_delay_seconds))
    attempts = retry_count + 1
    last_error = "unknown decoder failure"

    for attempt_index in range(attempts):
        capture = None
        failed_frame = requested[0]
        try:
            capture = cv2.VideoCapture(
                str(video_path),
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_N_THREADS, decoder_threads],
            )
            if not capture.isOpened():
                last_error = "FFmpeg VideoCapture did not open"
            else:
                decoded: dict[int, np.ndarray] = {}
                next_frame_index = None
                for frame_index in requested:
                    failed_frame = frame_index
                    if next_frame_index != frame_index:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, image_bgr = capture.read()
                    if not ok or image_bgr is None:
                        last_error = f"VideoCapture could not read frame {frame_index}"
                        break
                    decoded[frame_index] = image_bgr[:, :, ::-1].copy()
                    next_frame_index = frame_index + 1
                if len(decoded) == len(requested):
                    return decoded
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        finally:
            if capture is not None:
                capture.release()

        if attempt_index + 1 < attempts and retry_delay > 0:
            time.sleep(retry_delay)

    video_file = Path(str(video_path))
    try:
        file_size = video_file.stat().st_size
        file_status = f"exists=True, size={file_size}"
    except OSError as exc:
        file_status = f"exists={video_file.exists()}, stat_error={exc}"
    error_message = (
        f"Failed to decode video frame after {attempts} attempt(s): "
        f"path={video_path}, frame={failed_frame}, {file_status}, "
        f"decoder_threads={decoder_threads}, last_error={last_error}"
    )
    if not video_file.exists():
        raise FileNotFoundError(error_message)
    raise RuntimeError(error_message)


def load_rgb_locator(
    locator: str,
    *,
    video_decoder_threads: int = 1,
    video_open_retries: int = 3,
    video_retry_delay_seconds: float = 0.25,
) -> np.ndarray:
    """Read an image path or ``video#frame=N`` locator as uint8 RGB."""
    import cv2

    if isinstance(locator, bytes):
        locator = locator.decode("utf-8")
    locator = str(locator).strip()
    if not locator:
        raise ValueError("Online DA3 received an empty image locator")

    if locator.startswith("hot3d-vrs://"):
        from dataset.hot3d_v3_io import load_hot3d_vrs_rgb

        image_rgb = load_hot3d_vrs_rgb(locator)
        if image_rgb is None:
            raise RuntimeError(f"HOT3D VRS frame is unavailable: {locator}")
        image_rgb = np.asarray(image_rgb)
        if (
            image_rgb.ndim != 3
            or image_rgb.shape[2] != 3
            or image_rgb.dtype != np.uint8
        ):
            raise RuntimeError(
                "HOT3D VRS decoder returned an invalid RGB frame: "
                f"shape={image_rgb.shape}, dtype={image_rgb.dtype}"
            )
        return np.ascontiguousarray(image_rgb)

    video_frame = _parse_video_frame_uri(locator)
    if video_frame is not None:
        video_path, frame_index = video_frame
        return load_rgb_video_frames(
            video_path,
            [frame_index],
            video_decoder_threads=video_decoder_threads,
            video_open_retries=video_open_retries,
            video_retry_delay_seconds=video_retry_delay_seconds,
        )[frame_index]
    else:
        image_bgr = cv2.imread(str(locator), cv2.IMREAD_COLOR)
        if image_bgr is None:
            image_file = Path(str(locator))
            try:
                file_size = image_file.stat().st_size
                file_status = f"exists=True, size={file_size}"
            except OSError as exc:
                file_status = f"exists={image_file.exists()}, stat_error={exc}"
            error_message = f"Failed to read image: {locator}, {file_status}"
            if not image_file.exists():
                raise FileNotFoundError(error_message)
            raise RuntimeError(error_message)
    return image_bgr[:, :, ::-1].copy()


def first_available_image_locators(
    image_paths: Sequence[Sequence[str]],
) -> list[str | None]:
    """Return the first usable locator per sequence, or ``None`` if absent."""
    locators: list[str | None] = []
    for batch_index, sequence_paths in enumerate(image_paths):
        if isinstance(sequence_paths, (str, bytes)):
            raise ValueError(
                "Online DA3 expects a per-frame image-path sequence, not a "
                f"single string, for batch item {batch_index}"
            )
        locator = None
        for raw_locator in sequence_paths:
            if raw_locator is None:
                continue
            if isinstance(raw_locator, bytes):
                candidate = raw_locator.decode("utf-8").strip()
            else:
                candidate = str(raw_locator).strip()
            if candidate:
                locator = candidate
                break
        locators.append(locator)
    return locators


def first_image_locators(image_paths: Sequence[Sequence[str]]) -> list[str]:
    locators = first_available_image_locators(image_paths)
    missing_indices = [
        batch_index
        for batch_index, locator in enumerate(locators)
        if locator is None
    ]
    if missing_indices:
        raise ValueError(
            "Online DA3 found no non-empty image locator for batch item(s) "
            f"{missing_indices}"
        )
    return [locator for locator in locators if locator is not None]


def _load_rgb_batch(
    locators: Sequence[str],
    workers: int,
    *,
    video_decoder_threads: int = 1,
    video_open_retries: int = 3,
    video_retry_delay_seconds: float = 0.25,
) -> list[np.ndarray]:
    workers = max(1, min(int(workers), len(locators)))

    def load(locator: str) -> np.ndarray:
        return load_rgb_locator(
            locator,
            video_decoder_threads=video_decoder_threads,
            video_open_retries=video_open_retries,
            video_retry_delay_seconds=video_retry_delay_seconds,
        )

    if workers == 1:
        return [load(locator) for locator in locators]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="da3-rgb") as executor:
        return list(executor.map(load, locators))


def _denormalize_processed_rgb(images: torch.Tensor) -> torch.Tensor:
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    rgb = (images * std + mean).clamp(0.0, 1.0)
    return (
        (rgb * 255.0)
        .round()
        .to(dtype=torch.uint8)
        .permute(0, 2, 3, 1)
        .contiguous()
    )


def _preprocess_frames_independently(
    api_model: Any,
    frames: Sequence[np.ndarray],
    intrinsics: np.ndarray,
    *,
    process_res: int,
    process_res_method: str,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Preserve each sample's field of view before shape-grouped DA3 forward."""
    if len(frames) != len(intrinsics):
        raise ValueError(
            f"Frame/intrinsics count mismatch: {len(frames)} vs {len(intrinsics)}"
        )
    processed_images: list[torch.Tensor] = []
    processed_intrinsics: list[torch.Tensor] = []
    for batch_index, (frame, K) in enumerate(zip(frames, intrinsics)):
        images, _, adjusted_K = api_model.input_processor(
            [frame],
            intrinsics=K[None],
            process_res=int(process_res),
            process_res_method=str(process_res_method),
            num_workers=1,
            sequential=True,
            print_progress=False,
        )
        if tuple(images.shape[:2]) != (1, 3):
            raise RuntimeError(
                "DA3 input processor returned an invalid image shape for "
                f"batch item {batch_index}: {tuple(images.shape)}"
            )
        if adjusted_K is None or tuple(adjusted_K.shape) != (1, 3, 3):
            shape = None if adjusted_K is None else tuple(adjusted_K.shape)
            raise RuntimeError(
                "DA3 input processor returned invalid adjusted intrinsics for "
                f"batch item {batch_index}: {shape}"
            )
        processed_images.append(images[0].contiguous())
        processed_intrinsics.append(adjusted_K[0].contiguous())
    return processed_images, processed_intrinsics


def _pad_spatial_tensors(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    if not tensors:
        raise ValueError("Cannot spatially pad an empty tensor sequence")
    trailing_shape = tuple(tensors[0].shape[2:])
    max_height = max(int(tensor.shape[0]) for tensor in tensors)
    max_width = max(int(tensor.shape[1]) for tensor in tensors)
    padded = tensors[0].new_zeros(
        (len(tensors), max_height, max_width, *trailing_shape)
    )
    for batch_index, tensor in enumerate(tensors):
        if tensor.ndim < 2 or tuple(tensor.shape[2:]) != trailing_shape:
            raise ValueError(
                "Spatial tensors must share trailing dimensions, got "
                f"{tuple(tensor.shape)} and trailing={trailing_shape}"
            )
        height, width = tensor.shape[:2]
        padded[batch_index, :height, :width] = tensor
    return padded.contiguous()


def _extract_single_view_depth(raw_output: Any, batch_size: int) -> torch.Tensor:
    depth = _get_field(raw_output, "depth")
    if depth.ndim == 5 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    elif depth.ndim == 5 and depth.shape[2] == 1:
        depth = depth.squeeze(2)
    if depth.ndim != 4 or tuple(depth.shape[:2]) != (batch_size, 1):
        raise ValueError(
            "Expected batched DA3 depth shape (B,1,H,W), got "
            f"{tuple(depth.shape)}"
        )
    # DA3.forward is wrapped in inference_mode.  Clone outside that context so
    # the trainable scene encoder can safely save this tensor for backward.
    return depth[:, 0].float().clone().contiguous()


def depth_to_xyz_batch(depth: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Project positive finite depth to camera-space XYZ without joint alignment."""
    if depth.ndim != 3:
        raise ValueError(f"Expected depth shape (B,H,W), got {tuple(depth.shape)}")
    if tuple(intrinsics.shape) != (depth.shape[0], 3, 3):
        raise ValueError(
            f"Expected intrinsics shape {(depth.shape[0], 3, 3)}, "
            f"got {tuple(intrinsics.shape)}"
        )
    if not bool(torch.isfinite(intrinsics).all()):
        raise ValueError("DA3 scene intrinsics contain non-finite values")
    fx = intrinsics[:, 0, 0]
    fy = intrinsics[:, 1, 1]
    if bool((fx <= 0).any()) or bool((fy <= 0).any()):
        raise ValueError("DA3 scene intrinsics must have positive focal lengths")

    batch_size, height, width = depth.shape
    ys, xs = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype),
        torch.arange(width, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    xs = xs.unsqueeze(0).expand(batch_size, -1, -1)
    ys = ys.unsqueeze(0).expand(batch_size, -1, -1)
    z = depth
    cx = intrinsics[:, 0, 2][:, None, None]
    cy = intrinsics[:, 1, 2][:, None, None]
    x = (xs - cx) * z / fx[:, None, None]
    y = (ys - cy) * z / fy[:, None, None]
    xyz = torch.stack((x, y, z), dim=-1)
    valid = torch.isfinite(z) & (z > 0)
    xyz = torch.where(valid[..., None], xyz, torch.zeros_like(xyz))
    return xyz.contiguous()


def infer_scene_from_paths(
    image_paths: Sequence[Sequence[str]],
    K_fullimg: torch.Tensor,
    *,
    runtime: dict[str, Any],
    process_res: int = 504,
    process_res_method: str = "upper_bound_resize",
    decode_workers: int = 8,
    video_decoder_threads: int = 1,
    video_open_retries: int = 3,
    video_retry_delay_seconds: float = 0.25,
    inference_batch_size: int | None = None,
) -> dict[str, torch.Tensor | list[str]]:
    """Decode each sampled frame 0 and infer a Bx1 raw-DA3 scene batch."""
    if K_fullimg.ndim != 3 or tuple(K_fullimg.shape[-2:]) != (3, 3):
        raise ValueError(
            f"Expected K_fullimg shape (B,3,3), got {tuple(K_fullimg.shape)}"
        )
    batch_size = int(K_fullimg.shape[0])
    if batch_size <= 0:
        raise ValueError("Online DA3 received an empty batch")
    if len(image_paths) != batch_size:
        raise ValueError(
            f"image_paths batch size {len(image_paths)} does not match K batch {batch_size}"
        )
    if process_res <= 0:
        raise ValueError(f"process_res must be positive, got {process_res}")
    if inference_batch_size is not None and int(inference_batch_size) <= 0:
        raise ValueError(
            "inference_batch_size must be positive or null, got "
            f"{inference_batch_size}"
        )

    locators = first_image_locators(image_paths)
    frames = _load_rgb_batch(
        locators,
        decode_workers,
        video_decoder_threads=video_decoder_threads,
        video_open_retries=video_open_retries,
        video_retry_delay_seconds=video_retry_delay_seconds,
    )
    api_model = runtime["api_model"]
    device = torch.device(runtime["device"])
    intrinsics_np = K_fullimg.detach().cpu().float().numpy()
    processed_images, processed_intrinsics = _preprocess_frames_independently(
        api_model,
        frames,
        intrinsics_np,
        process_res=process_res,
        process_res_method=process_res_method,
    )
    shape_groups: dict[tuple[int, int], list[int]] = {}
    for batch_index, image in enumerate(processed_images):
        shape_groups.setdefault(tuple(image.shape[-2:]), []).append(batch_index)

    K_depth_items = [
        K.to(device=device, non_blocking=True).float()
        for K in processed_intrinsics
    ]
    depth_items: list[torch.Tensor | None] = [None] * batch_size
    rgb_items: list[torch.Tensor | None] = [None] * batch_size
    xyz_items: list[torch.Tensor | None] = [None] * batch_size
    configured_chunk_size = (
        int(inference_batch_size)
        if inference_batch_size is not None
        else batch_size
    )

    for group_indices in shape_groups.values():
        group_images = torch.stack(
            [processed_images[index] for index in group_indices]
        ).to(device=device, non_blocking=True).float()
        group_K = torch.stack([K_depth_items[index] for index in group_indices])
        chunk_size = min(len(group_indices), configured_chunk_size)
        group_depth_chunks = []
        for start in range(0, len(group_indices), chunk_size):
            stop = min(start + chunk_size, len(group_indices))
            raw_output = api_model(
                group_images[start:stop, None],
                intrinsics=group_K[start:stop, None],
                # DA3's public API currently defaults this to None, while the
                # bundled DINOv2 backbone expects an iterable. We do not
                # consume exported intermediate features for scene depth.
                export_feat_layers=[],
                infer_gs=False,
                use_ray_pose=False,
            )
            group_depth_chunks.append(
                _extract_single_view_depth(raw_output, stop - start)
            )
        group_depth = torch.cat(group_depth_chunks, dim=0)
        if tuple(group_depth.shape[-2:]) != tuple(group_images.shape[-2:]):
            raise RuntimeError(
                "DA3 depth/image spatial shape mismatch: "
                f"{tuple(group_depth.shape[-2:])} vs "
                f"{tuple(group_images.shape[-2:])}"
            )
        has_positive_depth = (group_depth > 0).flatten(1).any(dim=1)
        if not bool(torch.isfinite(group_depth).all()) or not bool(
            has_positive_depth.all()
        ):
            raise RuntimeError("DA3 returned invalid or empty depth for an online scene")
        group_rgb = _denormalize_processed_rgb(group_images)
        group_xyz = depth_to_xyz_batch(group_depth, group_K)
        for group_offset, batch_index in enumerate(group_indices):
            depth_items[batch_index] = group_depth[group_offset]
            rgb_items[batch_index] = group_rgb[group_offset]
            xyz_items[batch_index] = group_xyz[group_offset]

    if any(item is None for item in (*depth_items, *rgb_items, *xyz_items)):
        raise RuntimeError("Online DA3 failed to populate every batch item")
    depth = _pad_spatial_tensors(depth_items)  # type: ignore[arg-type]
    scene_rgb = _pad_spatial_tensors(rgb_items)  # type: ignore[arg-type]
    scene_xyz = _pad_spatial_tensors(xyz_items)  # type: ignore[arg-type]
    K_depth = torch.stack(K_depth_items)
    return {
        "scene_first_img": scene_rgb,
        "scene_xyzmap": scene_xyz,
        "scene_K_depth": K_depth,
        "scene_depth": depth,
        "scene_image_locators": locators,
    }
