"""Online full-image patch extraction for the PRoPE condition branch."""

from __future__ import annotations

from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import torch
import torch.nn.functional as F

from model.online_da3 import (
    _parse_video_frame_uri,
    load_rgb_locator,
    load_rgb_video_frames,
)


_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _autocast_context(device: torch.device, amp_dtype: str):
    amp_dtype = str(amp_dtype).lower()
    if device.type != "cuda" or amp_dtype == "inherit":
        return nullcontext()
    dtype_by_name = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": None,
        "float32": None,
    }
    if amp_dtype not in dtype_by_name:
        raise ValueError(
            "full_image_condition.amp_dtype must be inherit/fp16/bf16/fp32, "
            f"got {amp_dtype!r}"
        )
    dtype = dtype_by_name[amp_dtype]
    if dtype is None:
        return torch.autocast(device_type="cuda", enabled=False)
    return torch.autocast(device_type="cuda", dtype=dtype)


def _preprocess_rgb(
    image_rgb,
    input_size: tuple[int, int],
) -> torch.Tensor:
    # Resize uint8 pixels before converting to float. Converting a 1080p frame
    # to float32 first creates and scans ~24 MiB even though DINO consumes only
    # 224x224; OpenCV's linear resize has the same half-pixel convention as
    # align_corners=False and leaves only the small result to tensorize.
    if tuple(image_rgb.shape[:2]) != tuple(input_size):
        import cv2

        image_rgb = cv2.resize(
            image_rgb,
            (int(input_size[1]), int(input_size[0])),
            interpolation=cv2.INTER_LINEAR,
        )
    image = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    return image


def _pool_patch_grid(
    patch_tokens: torch.Tensor,
    source_grid: tuple[int, int],
    output_grid: tuple[int, int],
) -> torch.Tensor:
    batch_size, num_patches, feature_dim = patch_tokens.shape
    source_height, source_width = source_grid
    if num_patches != source_height * source_width:
        raise ValueError(
            f"DINO returned {num_patches} patches, expected "
            f"{source_height}x{source_width}"
        )
    features = patch_tokens.transpose(1, 2).reshape(
        batch_size, feature_dim, source_height, source_width
    )
    features = F.adaptive_avg_pool2d(features, output_grid)
    return features.flatten(2).transpose(1, 2)


def encode_full_image_paths(
    image_paths: Sequence[Sequence[str]],
    requested_mask: torch.Tensor,
    *,
    rgb_encoder,
    feature_dim: int,
    input_size: tuple[int, int],
    output_grid: tuple[int, int],
    encoder_batch_size: int,
    amp_dtype: str = "inherit",
    missing_image_policy: str = "error",
    video_decoder_threads: int = 1,
    video_open_retries: int = 3,
    video_retry_delay_seconds: float = 0.25,
    decode_workers: int = 1,
    video_decode_group_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode and encode requested frames into a small DINO patch grid."""
    if requested_mask.ndim != 2:
        raise ValueError(
            f"Expected requested_mask shape (B,L), got {tuple(requested_mask.shape)}"
        )
    batch_size, seq_len = requested_mask.shape
    if len(image_paths) != batch_size:
        raise ValueError(
            f"image_paths batch size {len(image_paths)} does not match B={batch_size}"
        )
    if encoder_batch_size <= 0:
        raise ValueError("encoder_batch_size must be positive")
    if decode_workers <= 0:
        raise ValueError("decode_workers must be positive")
    if video_decode_group_size <= 0:
        raise ValueError("video_decode_group_size must be positive")
    if missing_image_policy not in {"error", "zero"}:
        raise ValueError(
            "missing_image_policy must be 'error' or 'zero', "
            f"got {missing_image_policy!r}"
        )

    device = requested_mask.device
    grid_height, grid_width = output_grid
    output = torch.zeros(
        batch_size,
        seq_len,
        grid_height * grid_width,
        feature_dim,
        dtype=torch.float32,
        device=device,
    )
    encoded_mask = torch.zeros_like(requested_mask, dtype=torch.bool)
    image_sizes = torch.zeros(
        batch_size, seq_len, 2, dtype=torch.float32, device=device
    )

    pending_images: list[torch.Tensor] = []
    pending_indices: list[tuple[int, int]] = []
    pending_image_sizes: list[tuple[int, int]] = []
    flat_output = output.view(batch_size * seq_len, *output.shape[2:])
    flat_encoded_mask = encoded_mask.view(batch_size * seq_len)
    flat_image_sizes = image_sizes.view(batch_size * seq_len, 2)

    def flush_pending() -> None:
        if not pending_images:
            return
        images = torch.stack(pending_images).to(device=device, non_blocking=True)
        mean = _IMAGENET_MEAN.to(device=device, dtype=images.dtype)
        std = _IMAGENET_STD.to(device=device, dtype=images.dtype)
        images = (images - mean) / std
        with torch.no_grad(), _autocast_context(device, amp_dtype):
            encoder_output = rgb_encoder.forward_features(images)
            patch_tokens = encoder_output["x_norm_patchtokens"]
        patch_size = getattr(rgb_encoder, "patch_size", 14)
        if isinstance(patch_size, (tuple, list)):
            patch_height, patch_width = (int(value) for value in patch_size)
        else:
            patch_height = patch_width = int(patch_size)
        source_grid = (
            input_size[0] // patch_height,
            input_size[1] // patch_width,
        )
        pooled = _pool_patch_grid(
            patch_tokens.float(),
            source_grid=source_grid,
            output_grid=output_grid,
        )
        flat_indices = torch.tensor(
            [batch_index * seq_len + frame_index for batch_index, frame_index in pending_indices],
            device=device,
            dtype=torch.long,
        )
        flat_output.index_copy_(0, flat_indices, pooled.float())
        flat_encoded_mask.index_fill_(0, flat_indices, True)
        flat_image_sizes.index_copy_(
            0,
            flat_indices,
            torch.tensor(pending_image_sizes, device=device, dtype=torch.float32),
        )
        pending_images.clear()
        pending_indices.clear()
        pending_image_sizes.clear()

    jobs: list[tuple[int, int, str]] = []
    for batch_index, sequence_paths in enumerate(image_paths):
        if isinstance(sequence_paths, (str, bytes)):
            raise TypeError(
                "Expected one image locator per frame, not a single string, "
                f"for batch item {batch_index}"
            )
        for frame_index in range(seq_len):
            if not bool(requested_mask[batch_index, frame_index]):
                continue
            raw_locator = (
                sequence_paths[frame_index]
                if frame_index < len(sequence_paths)
                else None
            )
            locator = "" if raw_locator is None else str(raw_locator).strip()
            if not locator:
                if missing_image_policy == "error":
                    raise FileNotFoundError(
                        f"Missing full-image locator at batch={batch_index}, "
                        f"frame={frame_index}"
                    )
                continue
            jobs.append((batch_index, frame_index, locator))

    def decode_job(job: tuple[int, int, str]):
        batch_index, frame_index, locator = job
        try:
            image_rgb = load_rgb_locator(
                locator,
                video_decoder_threads=video_decoder_threads,
                video_open_retries=video_open_retries,
                video_retry_delay_seconds=video_retry_delay_seconds,
            )
        except (FileNotFoundError, RuntimeError, ValueError):
            if missing_image_policy == "error":
                raise
            return batch_index, frame_index, None, None
        height, width = image_rgb.shape[:2]
        return (
            batch_index,
            frame_index,
            _preprocess_rgb(image_rgb, input_size),
            (height, width),
        )

    def decode_video_jobs(video_jobs: list[tuple[int, int, str]]):
        parsed = [_parse_video_frame_uri(locator) for _, _, locator in video_jobs]
        if not parsed or parsed[0] is None:
            raise ValueError("decode_video_jobs requires video-frame locators")
        video_path = parsed[0][0]
        frame_indices = [value[1] for value in parsed if value is not None]
        try:
            decoded_frames = load_rgb_video_frames(
                video_path,
                frame_indices,
                video_decoder_threads=video_decoder_threads,
                video_open_retries=video_open_retries,
                video_retry_delay_seconds=video_retry_delay_seconds,
            )
        except (FileNotFoundError, RuntimeError, ValueError):
            if missing_image_policy == "error":
                raise
            return [
                (batch_index, frame_index, None, None)
                for batch_index, frame_index, _ in video_jobs
            ]

        decoded = []
        for job, parsed_locator in zip(video_jobs, parsed):
            batch_index, frame_index, _ = job
            assert parsed_locator is not None
            image_rgb = decoded_frames[parsed_locator[1]]
            height, width = image_rgb.shape[:2]
            decoded.append(
                (
                    batch_index,
                    frame_index,
                    _preprocess_rgb(image_rgb, input_size),
                    (height, width),
                )
            )
        return decoded

    def submit_decode_chunk(executor, chunk):
        video_groups: dict[str, list[tuple[int, int, str]]] = {}
        tasks = []
        for job in chunk:
            parsed = _parse_video_frame_uri(job[2])
            if parsed is None:
                tasks.append((False, executor.submit(decode_job, job)))
            else:
                video_groups.setdefault(parsed[0], []).append(job)
        for video_jobs in video_groups.values():
            for group_start in range(0, len(video_jobs), video_decode_group_size):
                group = video_jobs[
                    group_start : group_start + video_decode_group_size
                ]
                tasks.append((True, executor.submit(decode_video_jobs, group)))
        return tasks

    def resolve_decode_chunk(tasks):
        decoded_by_position = {}
        for returns_many, future in tasks:
            result = future.result()
            results = result if returns_many else [result]
            for decoded in results:
                decoded_by_position[(decoded[0], decoded[1])] = decoded
        return decoded_by_position

    def consume_decoded(decoded):
        for batch_index, frame_index, image, image_size in decoded:
            if image is None:
                continue
            pending_images.append(image)
            pending_indices.append((batch_index, frame_index))
            pending_image_sizes.append(image_size)
        flush_pending()

    # Decode only one encoder-sized chunk ahead. This bounds host memory for a
    # full B=32, L=120 batch while still parallelizing distributed-filesystem
    # reads and PNG/video decoding.
    worker_count = min(int(decode_workers), max(len(jobs), 1))
    executor_context = (
        ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="dino-rgb")
        if worker_count > 1
        else nullcontext()
    )
    chunks = [
        jobs[chunk_start : chunk_start + encoder_batch_size]
        for chunk_start in range(0, len(jobs), encoder_batch_size)
    ]
    with executor_context as executor:
        if executor is None:
            for chunk in chunks:
                decoded = []
                video_groups: dict[str, list[tuple[int, int, str]]] = {}
                for job in chunk:
                    parsed = _parse_video_frame_uri(job[2])
                    if parsed is None:
                        decoded.append(decode_job(job))
                    else:
                        video_groups.setdefault(parsed[0], []).append(job)
                for video_jobs in video_groups.values():
                    for group_start in range(
                        0, len(video_jobs), video_decode_group_size
                    ):
                        decoded.extend(
                            decode_video_jobs(
                                video_jobs[
                                    group_start : group_start
                                    + video_decode_group_size
                                ]
                            )
                        )
                decoded_by_position = {
                    (item[0], item[1]): item for item in decoded
                }
                consume_decoded(
                    [decoded_by_position[(job[0], job[1])] for job in chunk]
                )
        elif chunks:
            # Submit chunk N+1 before encoding chunk N. This keeps CPU image
            # reads and video decode busy during the DINO CUDA forward while
            # bounding decoded host memory to roughly two encoder chunks.
            pending_tasks = submit_decode_chunk(executor, chunks[0])
            for chunk_index, chunk in enumerate(chunks):
                decoded_by_position = resolve_decode_chunk(pending_tasks)
                if chunk_index + 1 < len(chunks):
                    pending_tasks = submit_decode_chunk(
                        executor, chunks[chunk_index + 1]
                    )
                consume_decoded(
                    [decoded_by_position[(job[0], job[1])] for job in chunk]
                )
    flush_pending()
    return output, encoded_mask, image_sizes
