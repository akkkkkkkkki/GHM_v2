#!/usr/bin/env python3
"""Profile the individual stages of GENHAND's online HaMeR frontend.

This script intentionally reads one compact GENHAND HDF5 sample instead of
constructing the full mixed training dataset.  It mirrors the current online
path closely enough to answer where time is spent:

    HDF5 metadata -> image decode -> per-hand HaMeR crop -> stack/H2D
    -> ViT backbone -> transformer decoder -> output scatter

Examples:

    # Works without a GPU and profiles the current CPU image path.
    python script/profile_online_hamer_stages.py \
        --source-h5 /path/to/seq_0.h5 --mode preprocess --frames 120

    # Run the complete frozen HaMeR path on a GPU node.
    python script/profile_online_hamer_stages.py \
        --source-h5 /path/to/seq_0.h5 --mode full --frames 120 \
        --checkpoint /path/to/hamer.ckpt --microbatch-size 256

    # Profile the production GPU preprocessor and compare final HaMeR tokens.
    python script/profile_online_hamer_stages.py \
        --mode full --device cuda:0 --preprocess-backend torch \
        --compare-skimage --frames 120 --microbatch-size 64
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
import cv2
import h5py
import numpy as np
import torch
from skimage.filters import gaussian
from yacs.config import CfgNode


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from thirdparty.hamer.hamer.datasets.utils import (  # noqa: E402
    convert_cvimg_to_tensor,
    expand_to_aspect_ratio,
    generate_image_patch_cv2,
)
from thirdparty.hamer.hamer.datasets.vitdet_dataset import (  # noqa: E402
    ViTDetDataset,
)


DEFAULT_SOURCE_H5 = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6/hot3d/train/seq_0.h5"
)
DEFAULT_CHECKPOINT = Path(
    "/inspire/hdd/project/robot-dna/ky26130/HandFlow/weights/"
    "hamer_official/_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
)


@dataclass(frozen=True)
class ProfileSample:
    image_paths: list[str]
    bbx_xys: np.ndarray
    encode_mask: np.ndarray
    start_frame: int

    @property
    def frame_count(self) -> int:
        return len(self.image_paths)

    @property
    def requested_crops(self) -> int:
        return int(self.encode_mask.sum())


@dataclass
class StageTotals:
    h5_metadata: float = 0.0
    image_read: float = 0.0
    rgb_to_bgr: float = 0.0
    crop_annotation: float = 0.0
    crop_full_image_copy: float = 0.0
    crop_gaussian: float = 0.0
    crop_warp: float = 0.0
    crop_tensor_normalize: float = 0.0
    torch_preprocess: float = 0.0
    crop_stack: float = 0.0
    h2d: float = 0.0
    backbone: float = 0.0
    transformer: float = 0.0
    output_scatter: float = 0.0
    warmup: float = 0.0
    model_load: float = 0.0

    def crop_total(self) -> float:
        return (
            self.rgb_to_bgr
            + self.crop_annotation
            + self.crop_full_image_copy
            + self.crop_gaussian
            + self.crop_warp
            + self.crop_tensor_normalize
            + self.torch_preprocess
            + self.crop_stack
        )

    def measured_pipeline_total(self, *, include_model: bool) -> float:
        total = self.image_read + self.crop_total()
        if include_model:
            total += (
                self.h2d
                + self.backbone
                + self.transformer
                + self.output_scatter
            )
        return total


def _decode_h5_strings(values: np.ndarray) -> list[str]:
    result: list[str] = []
    for value in values.tolist():
        if isinstance(value, bytes):
            result.append(value.decode("utf-8"))
        else:
            result.append(str(value))
    return result


def _expand_hand_mask(value: np.ndarray, frame_count: int, name: str) -> np.ndarray:
    value = np.asarray(value, dtype=np.bool_)
    if value.shape == (frame_count,):
        value = np.repeat(value[:, None], 2, axis=1)
    elif value.shape == (frame_count, 1):
        value = np.repeat(value, 2, axis=1)
    if value.shape != (frame_count, 2):
        raise ValueError(
            f"Expected {name} shape ({frame_count},), ({frame_count},1), or "
            f"({frame_count},2), got {value.shape}"
        )
    return value


def load_profile_sample(
    source_h5: Path,
    *,
    start_frame: int,
    frames: int | None,
) -> tuple[ProfileSample, float]:
    started = time.perf_counter()
    with h5py.File(source_h5, "r") as handle:
        if "image_paths" not in handle or "bbx_xys" not in handle:
            raise KeyError(
                f"{source_h5} must contain image_paths and bbx_xys datasets"
            )
        total_frames = min(len(handle["image_paths"]), len(handle["bbx_xys"]))
        if start_frame < 0 or start_frame >= total_frames:
            raise ValueError(
                f"start_frame must be in [0,{total_frames}), got {start_frame}"
            )
        stop_frame = (
            total_frames
            if frames is None
            else min(total_frames, start_frame + frames)
        )
        frame_slice = slice(start_frame, stop_frame)
        image_paths = _decode_h5_strings(handle["image_paths"][frame_slice])
        bbx_xys = np.asarray(handle["bbx_xys"][frame_slice], dtype=np.float32)
        if bbx_xys.ndim != 3 or bbx_xys.shape[1:] != (2, 3):
            raise ValueError(f"Expected bbx_xys (F,2,3), got {bbx_xys.shape}")

        frame_count = len(image_paths)
        encode_mask = np.isfinite(bbx_xys).all(axis=-1) & (bbx_xys[..., 2] > 0)
        for mask_name in ("has_img_mask", "has_bbx_mask", "hand_valid_mask"):
            mask_path = f"mask/{mask_name}"
            if mask_path not in handle:
                continue
            mask_value = np.asarray(handle[mask_path][frame_slice])
            encode_mask &= _expand_hand_mask(mask_value, frame_count, mask_path)

    sample = ProfileSample(
        image_paths=image_paths,
        bbx_xys=bbx_xys,
        encode_mask=encode_mask,
        start_frame=start_frame,
    )
    return sample, time.perf_counter() - started


def _parse_video_frame_uri(image_path: str) -> tuple[str, int] | None:
    marker = "#frame="
    if marker not in image_path:
        return None
    video_path, frame_text = image_path.rsplit(marker, 1)
    try:
        frame_idx = int(frame_text)
    except ValueError:
        return None
    if frame_idx < 0:
        return None
    return video_path, frame_idx


class _FrameReader:
    def __init__(self) -> None:
        self._captures: dict[str, cv2.VideoCapture] = {}
        self._next_frames: dict[str, int] = {}

    def close(self) -> None:
        for capture in self._captures.values():
            capture.release()
        self._captures.clear()
        self._next_frames.clear()

    def _capture(self, path: str) -> cv2.VideoCapture | None:
        capture = self._captures.get(path)
        if capture is not None and capture.isOpened():
            return capture
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            capture.release()
            return None
        self._captures[path] = capture
        self._next_frames[path] = 0
        return capture

    def read(self, image_path: str) -> np.ndarray | None:
        video_frame = _parse_video_frame_uri(image_path)
        if video_frame is None:
            image_bgr = cv2.imread(image_path)
            if image_bgr is None:
                return None
            return image_bgr[:, :, ::-1].copy()

        video_path, frame_idx = video_frame
        capture = self._capture(video_path)
        if capture is None:
            return None
        next_frame = self._next_frames.get(video_path, 0)
        if next_frame != frame_idx:
            forward_gap = frame_idx - next_frame
            if 0 < forward_gap <= 8:
                for _ in range(forward_gap):
                    if not capture.grab():
                        return None
            else:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, image_bgr = capture.read()
        self._next_frames[video_path] = frame_idx + 1
        if not ok or image_bgr is None:
            return None
        return image_bgr[:, :, ::-1].copy()


def _read_one_filesystem_image(image_path: str) -> np.ndarray | None:
    reader = _FrameReader()
    try:
        return reader.read(image_path)
    finally:
        reader.close()


def load_images(
    image_paths: list[str],
    *,
    workers: int,
) -> tuple[list[np.ndarray | None], float]:
    started = time.perf_counter()
    has_video_frames = any(_parse_video_frame_uri(path) for path in image_paths)
    if workers <= 1 or has_video_frames:
        reader = _FrameReader()
        try:
            images = [reader.read(path) for path in image_paths]
        finally:
            reader.close()
    else:
        with ThreadPoolExecutor(
            max_workers=min(workers, len(image_paths)),
            thread_name_prefix="hamer-profile-read",
        ) as executor:
            images = list(executor.map(_read_one_filesystem_image, image_paths))
    return images, time.perf_counter() - started


def make_preprocess_cfg() -> CfgNode:
    return CfgNode(
        {
            "MODEL": {
                "IMAGE_SIZE": 256,
                "IMAGE_MEAN": [0.485, 0.456, 0.406],
                "IMAGE_STD": [0.229, 0.224, 0.225],
                "BBOX_SHAPE": [192, 256],
            }
        }
    )


def _profile_dataset_item(
    dataset: ViTDetDataset,
    item_idx: int,
    totals: StageTotals,
) -> tuple[torch.Tensor, float, bool]:
    started = time.perf_counter()
    center = dataset.center[item_idx].copy()
    center_x, center_y = center.tolist()
    scale = dataset.scale[item_idx]
    bbox_shape = dataset.cfg.MODEL.get("BBOX_SHAPE", None)
    bbox_size = float(
        expand_to_aspect_ratio(
            scale * 200,
            target_aspect_ratio=bbox_shape,
        ).max()
    )
    right = dataset.right[item_idx].copy()
    flip = bool(right == 0)
    totals.crop_annotation += time.perf_counter() - started

    started = time.perf_counter()
    image = dataset.img_cv2.copy()
    totals.crop_full_image_copy += time.perf_counter() - started

    patch_size = int(dataset.img_size)
    downsampling_factor = bbox_size / patch_size / 2.0
    used_gaussian = downsampling_factor > 1.1
    if used_gaussian:
        started = time.perf_counter()
        image = gaussian(
            image,
            sigma=(downsampling_factor - 1.0) / 2.0,
            channel_axis=2,
            preserve_range=True,
        )
        totals.crop_gaussian += time.perf_counter() - started

    started = time.perf_counter()
    image_patch, _ = generate_image_patch_cv2(
        image,
        center_x,
        center_y,
        bbox_size,
        bbox_size,
        patch_size,
        patch_size,
        flip,
        1.0,
        0,
        border_mode=cv2.BORDER_CONSTANT,
    )
    totals.crop_warp += time.perf_counter() - started

    started = time.perf_counter()
    image_patch = image_patch[:, :, ::-1]
    image_tensor = convert_cvimg_to_tensor(image_patch)
    for channel in range(min(dataset.img_cv2.shape[2], 3)):
        image_tensor[channel] = (
            image_tensor[channel] - dataset.mean[channel]
        ) / dataset.std[channel]
    result = torch.from_numpy(image_tensor)
    totals.crop_tensor_normalize += time.perf_counter() - started
    return result, bbox_size, used_gaussian


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast_context(device: torch.device, amp_dtype: str):
    if device.type != "cuda" or amp_dtype == "none":
        return nullcontext()
    dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _run_model_batch(
    batch_cpu: torch.Tensor,
    *,
    runtime: dict,
    amp_dtype: str,
    output_features: torch.Tensor,
    output_valid: torch.Tensor,
    output_offset: int,
    totals: StageTotals | None,
) -> int:
    import einops

    device = torch.device(runtime["device"])
    backbone = runtime["backbone"]
    mano_head = runtime["mano_head"]

    _synchronize(device)
    started = time.perf_counter()
    batch_gpu = batch_cpu.to(device=device)
    _synchronize(device)
    if totals is not None:
        totals.h2d += time.perf_counter() - started

    with torch.inference_mode():
        _synchronize(device)
        started = time.perf_counter()
        with _autocast_context(device, amp_dtype):
            conditioning = backbone(batch_gpu[:, :, :, 32:-32])
        _synchronize(device)
        if totals is not None:
            totals.backbone += time.perf_counter() - started

        started = time.perf_counter()
        context = einops.rearrange(conditioning, "b c h w -> b (h w) c")
        batch_size = context.shape[0]
        if mano_head.input_is_mean_shape:
            token = torch.cat(
                [
                    mano_head.init_hand_pose.expand(batch_size, -1),
                    mano_head.init_betas.expand(batch_size, -1),
                    mano_head.init_cam.expand(batch_size, -1),
                ],
                dim=1,
            )[:, None, :]
        else:
            token = torch.zeros(batch_size, 1, 1, device=device)
        with _autocast_context(device, amp_dtype):
            token_out = mano_head.transformer(token, context=context).squeeze(1)
        _synchronize(device)
        if totals is not None:
            totals.transformer += time.perf_counter() - started

    started = time.perf_counter()
    output_stop = output_offset + token_out.shape[0]
    output_features[output_offset:output_stop] = token_out.detach().float()
    output_valid[output_offset:output_stop] = True
    _synchronize(device)
    if totals is not None:
        totals.output_scatter += time.perf_counter() - started
    return int(token_out.shape[0])


def _build_runtime(
    checkpoint: Path,
    device: torch.device,
) -> tuple[dict, float]:
    # Older W&B versions imported transitively by timm still reference the
    # NumPy 1.x alias.  Keep this compatibility local to the diagnostic script.
    if not hasattr(np, "float_"):
        np.float_ = np.float64  # type: ignore[attr-defined]
    if not hasattr(np, "complex_"):
        np.complex_ = np.complex128  # type: ignore[attr-defined]
    from hamer.encode_imgseq import build_hamer_runtime

    started = time.perf_counter()
    runtime = build_hamer_runtime(
        checkpoint=str(checkpoint),
        with_detector=False,
        device=device,
    )
    _synchronize(device)
    return runtime, time.perf_counter() - started


def profile_sample(
    sample: ProfileSample,
    images: list[np.ndarray | None],
    *,
    rescale_factor: float,
    microbatch_size: int,
    runtime: dict | None,
    preprocess_backend: str,
    gaussian_mode: str,
    amp_dtype: str,
    warmup_batches: int,
) -> tuple[StageTotals, dict[str, object], torch.Tensor]:
    if len(images) != sample.frame_count:
        raise ValueError(
            f"images length {len(images)} != sample frames {sample.frame_count}"
        )
    if preprocess_backend == "torch" and runtime is None:
        raise ValueError("The torch preprocessing profile requires --mode full")
    totals = StageTotals()
    cfg = runtime["model_cfg"] if runtime is not None else make_preprocess_cfg()
    device = (
        torch.device(runtime["device"])
        if runtime is not None
        else torch.device("cpu")
    )
    requested_crops = sample.requested_crops
    output_features = torch.zeros(
        requested_crops,
        1024,
        dtype=torch.float32,
        device=device,
    )
    output_valid = torch.zeros(
        requested_crops,
        dtype=torch.bool,
        device=device,
    )
    pending: list[torch.Tensor] = []
    output_offset = 0
    model_batches = 0
    warmups_remaining = warmup_batches
    missing_frames = 0
    gaussian_crops = 0
    left_crops = 0
    right_crops = 0
    bbox_sizes: list[float] = []

    def flush() -> None:
        nonlocal model_batches, output_offset, warmups_remaining
        if not pending:
            return
        _synchronize(device)
        started = time.perf_counter()
        batch_cpu = torch.stack(pending, dim=0)
        _synchronize(device)
        totals.crop_stack += time.perf_counter() - started
        if runtime is not None:
            while warmups_remaining > 0:
                started = time.perf_counter()
                scratch_features = torch.empty(
                    len(pending), 1024, dtype=torch.float32, device=device
                )
                scratch_valid = torch.zeros(
                    len(pending), dtype=torch.bool, device=device
                )
                _run_model_batch(
                    batch_cpu,
                    runtime=runtime,
                    amp_dtype=amp_dtype,
                    output_features=scratch_features,
                    output_valid=scratch_valid,
                    output_offset=0,
                    totals=None,
                )
                totals.warmup += time.perf_counter() - started
                warmups_remaining -= 1
            output_offset += _run_model_batch(
                batch_cpu,
                runtime=runtime,
                amp_dtype=amp_dtype,
                output_features=output_features,
                output_valid=output_valid,
                output_offset=output_offset,
                totals=totals,
            )
            model_batches += 1
        else:
            output_offset += len(pending)
        pending.clear()

    for local_frame_idx, image_rgb in enumerate(images):
        hand_indices = np.flatnonzero(sample.encode_mask[local_frame_idx]).tolist()
        if not hand_indices:
            continue
        if image_rgb is None:
            missing_frames += 1
            continue

        boxes: list[list[float]] = []
        retained_hands: list[int] = []
        for hand_idx in hand_indices:
            center_x, center_y, size = sample.bbx_xys[
                local_frame_idx, hand_idx
            ].tolist()
            if not np.isfinite([center_x, center_y, size]).all() or size <= 0:
                continue
            half = size * 0.5
            boxes.append(
                [
                    center_x - half,
                    center_y - half,
                    center_x + half,
                    center_y + half,
                ]
            )
            retained_hands.append(int(hand_idx))
        if not retained_hands:
            continue

        boxes_array = np.asarray(boxes, dtype=np.float32)
        right_flags = np.asarray(
            [float(hand_idx == 1) for hand_idx in retained_hands],
            dtype=np.float32,
        )
        left_crops += sum(hand_idx == 0 for hand_idx in retained_hands)
        right_crops += sum(hand_idx == 1 for hand_idx in retained_hands)

        if preprocess_backend == "torch":
            from hamer.encode_imgseq import _preprocess_hamer_crops_torch

            bbox_shape = cfg.MODEL.get("BBOX_SHAPE", None)
            for box in boxes_array:
                scaled_shape = rescale_factor * (box[2:4] - box[0:2])
                bbox_size = float(
                    expand_to_aspect_ratio(
                        scaled_shape,
                        target_aspect_ratio=bbox_shape,
                    ).max()
                )
                bbox_sizes.append(bbox_size)
                gaussian_crops += int(bbox_size / int(cfg.MODEL.IMAGE_SIZE) / 2.0 > 1.1)

            _synchronize(device)
            started = time.perf_counter()
            crops = _preprocess_hamer_crops_torch(
                image_rgb,
                boxes_array,
                right_flags,
                model_cfg=cfg,
                rescale_factor=rescale_factor,
                device=device,
                gaussian_mode=gaussian_mode,
            )
            _synchronize(device)
            totals.torch_preprocess += time.perf_counter() - started
            for crop in crops:
                pending.append(crop)
                if len(pending) >= microbatch_size:
                    flush()
            continue

        started = time.perf_counter()
        image_bgr = image_rgb[:, :, ::-1].copy()
        totals.rgb_to_bgr += time.perf_counter() - started

        started = time.perf_counter()
        dataset = ViTDetDataset(
            cfg,
            image_bgr,
            boxes=boxes_array,
            right=right_flags,
            rescale_factor=rescale_factor,
            train=False,
        )
        totals.crop_annotation += time.perf_counter() - started

        for item_idx, hand_idx in enumerate(retained_hands):
            crop, bbox_size, used_gaussian = _profile_dataset_item(
                dataset,
                item_idx,
                totals,
            )
            pending.append(crop)
            bbox_sizes.append(bbox_size)
            gaussian_crops += int(used_gaussian)
            if len(pending) >= microbatch_size:
                flush()
    flush()

    encoded_crops = output_offset
    if runtime is not None and encoded_crops != int(output_valid.sum().item()):
        raise RuntimeError(
            f"Scattered {int(output_valid.sum().item())}/{encoded_crops} model outputs"
        )
    summary: dict[str, object] = {
        "requested_crops": requested_crops,
        "encoded_crops": encoded_crops,
        "missing_frames": missing_frames,
        "gaussian_crops": gaussian_crops,
        "left_crops": left_crops,
        "right_crops": right_crops,
        "model_microbatches": model_batches,
        "gaussian_mode": gaussian_mode if preprocess_backend == "torch" else "reference",
        "bbox_size_min": min(bbox_sizes) if bbox_sizes else None,
        "bbox_size_mean": float(np.mean(bbox_sizes)) if bbox_sizes else None,
        "bbox_size_max": max(bbox_sizes) if bbox_sizes else None,
    }
    return totals, summary, output_features[:encoded_crops].detach().clone()


def _stage_mapping(totals: StageTotals, *, include_model: bool) -> dict[str, float]:
    stages = {
        "image_read": totals.image_read,
        "rgb_to_bgr": totals.rgb_to_bgr,
        "crop_annotation": totals.crop_annotation,
        "crop_full_image_copy": totals.crop_full_image_copy,
        "crop_gaussian": totals.crop_gaussian,
        "crop_warp": totals.crop_warp,
        "crop_tensor_normalize": totals.crop_tensor_normalize,
        "torch_preprocess": totals.torch_preprocess,
        "crop_stack": totals.crop_stack,
    }
    if include_model:
        stages.update(
            {
                "h2d": totals.h2d,
                "backbone": totals.backbone,
                "transformer": totals.transformer,
                "output_scatter": totals.output_scatter,
            }
        )
    return stages


def build_report(
    *,
    source_h5: Path,
    mode: str,
    preprocess_backend: str,
    device: torch.device,
    sample: ProfileSample,
    totals: StageTotals,
    summary: dict[str, object],
    wall_seconds: float,
    estimate_crops: int | None,
    feature_comparison: dict[str, float] | None,
    float32_matmul_precision: str,
) -> dict[str, object]:
    include_model = mode == "full"
    stages = _stage_mapping(totals, include_model=include_model)
    measured_total = sum(stages.values())
    crops = int(summary["encoded_crops"])
    stage_rows = []
    for name, seconds in sorted(stages.items(), key=lambda item: item[1], reverse=True):
        stage_rows.append(
            {
                "name": name,
                "seconds": seconds,
                "percent": 100.0 * seconds / measured_total if measured_total else 0.0,
                "ms_per_crop": 1000.0 * seconds / crops if crops else None,
            }
        )

    crop_seconds = totals.crop_total()
    report: dict[str, object] = {
        "source_h5": str(source_h5),
        "mode": mode,
        "preprocess_backend": preprocess_backend,
        "device": str(device),
        "float32_matmul_precision": float32_matmul_precision,
        "frames": sample.frame_count,
        **summary,
        "wall_seconds_excluding_model_load": wall_seconds,
        "model_load_seconds": totals.model_load,
        "warmup_seconds": totals.warmup,
        "measured_pipeline_seconds": measured_total,
        "crop_total_seconds": crop_seconds,
        "crops_per_second": crops / measured_total if measured_total else None,
        "stages": stage_rows,
    }
    if feature_comparison is not None:
        report["feature_comparison_to_skimage"] = feature_comparison
    if estimate_crops is not None and crops:
        report["estimated_crop_seconds_at_requested_scale"] = (
            crop_seconds / crops * estimate_crops
        )
        report["estimated_non_io_seconds_at_requested_scale"] = (
            (measured_total - totals.image_read) / crops * estimate_crops
        )
    return report


def print_report(report: dict[str, object]) -> None:
    print("\n[profile] stage breakdown", flush=True)
    print(
        f"  frames={report['frames']} requested_crops={report['requested_crops']} "
        f"encoded_crops={report['encoded_crops']} gaussian_crops={report['gaussian_crops']}",
        flush=True,
    )
    print(
        f"  measured_pipeline={float(report['measured_pipeline_seconds']):.3f}s "
        f"crop_total={float(report['crop_total_seconds']):.3f}s",
        flush=True,
    )
    for row in report["stages"]:
        ms_per_crop = row["ms_per_crop"]
        ms_text = "n/a" if ms_per_crop is None else f"{float(ms_per_crop):.3f}ms/crop"
        print(
            f"  {row['name']:>24s}: {float(row['seconds']):9.3f}s "
            f"{float(row['percent']):6.2f}%  {ms_text}",
            flush=True,
        )
    if "estimated_crop_seconds_at_requested_scale" in report:
        seconds = float(report["estimated_crop_seconds_at_requested_scale"])
        print(
            f"  estimated crop time at requested scale: {seconds:.1f}s "
            f"({seconds / 60.0:.1f}min)",
            flush=True,
        )
    if "estimated_non_io_seconds_at_requested_scale" in report:
        seconds = float(report["estimated_non_io_seconds_at_requested_scale"])
        print(
            f"  estimated non-I/O time at requested scale: {seconds:.1f}s "
            f"({seconds / 60.0:.1f}min)",
            flush=True,
        )
    if float(report["model_load_seconds"]) > 0:
        print(
            f"  model_load={float(report['model_load_seconds']):.3f}s "
            f"warmup={float(report['warmup_seconds']):.3f}s",
            flush=True,
        )
    comparison = report.get("feature_comparison_to_skimage")
    if comparison is not None:
        print(
            "  feature comparison to skimage: "
            f"cos_mean={float(comparison['cosine_mean']):.8f} "
            f"cos_min={float(comparison['cosine_min']):.8f} "
            f"MAE={float(comparison['mae']):.8f} "
            f"max={float(comparison['max_abs_error']):.8f}",
            flush=True,
        )
    print("[profile-json] " + json.dumps(report, sort_keys=True), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile image I/O, crop preprocessing, and frozen HaMeR inference separately."
    )
    parser.add_argument("--source-h5", type=Path, default=DEFAULT_SOURCE_H5)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--mode", choices=("preprocess", "full"), default="preprocess")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--read-workers", type=int, default=4)
    parser.add_argument("--microbatch-size", type=int, default=64)
    parser.add_argument("--rescale-factor", type=float, default=4.0 / 3.0)
    parser.add_argument(
        "--preprocess-backend",
        choices=("skimage", "torch"),
        default="skimage",
        help="Reference CPU preprocessing or the production GPU torch backend.",
    )
    parser.add_argument(
        "--gaussian-mode",
        choices=("reference", "off"),
        default="reference",
        help="Keep reference antialiasing or diagnose the faster no-Gaussian path.",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("fp16", "bf16", "none"),
        default="none",
        help="Model autocast mode. The default mirrors the current online HaMeR path.",
    )
    parser.add_argument(
        "--float32-matmul-precision",
        choices=("highest", "high", "medium"),
        default="high",
        help="PyTorch FP32 GEMM policy; training uses 'high' (TF32 where supported).",
    )
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument(
        "--compare-skimage",
        action="store_true",
        help="After a torch/full profile, run the reference path and compare HaMeR tokens.",
    )
    parser.add_argument(
        "--estimate-crops",
        type=int,
        default=None,
        help="Optionally extrapolate measured preprocessing time to this crop count.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main() -> None:
    args = parse_args()
    if args.frames is not None and args.frames < 1:
        raise ValueError("--frames must be >= 1")
    if args.read_workers < 1:
        raise ValueError("--read-workers must be >= 1")
    if args.microbatch_size < 1:
        raise ValueError("--microbatch-size must be >= 1")
    if not math.isfinite(args.rescale_factor) or args.rescale_factor <= 0:
        raise ValueError("--rescale-factor must be finite and positive")
    if args.estimate_crops is not None and args.estimate_crops < 1:
        raise ValueError("--estimate-crops must be >= 1")
    if not args.source_h5.is_file():
        raise FileNotFoundError(args.source_h5)

    device = resolve_device(args.device)
    torch.set_float32_matmul_precision(args.float32_matmul_precision)
    if args.preprocess_backend == "torch" and args.mode != "full":
        raise ValueError("--preprocess-backend torch requires --mode full")
    if args.compare_skimage and not (
        args.mode == "full" and args.preprocess_backend == "torch"
    ):
        raise ValueError("--compare-skimage requires --mode full --preprocess-backend torch")
    if args.mode == "full":
        if device.type != "cuda":
            raise RuntimeError(
                "Full HaMeR profiling is intentionally GPU-only; use --mode preprocess "
                "on this node or run with --device cuda on a GPU node."
            )
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but unavailable: {device}")
        if not args.checkpoint.is_file():
            raise FileNotFoundError(args.checkpoint)

    sample, h5_seconds = load_profile_sample(
        args.source_h5,
        start_frame=args.start_frame,
        frames=args.frames,
    )
    print(
        f"[profile] source={args.source_h5} frames={sample.frame_count} "
        f"requested_crops={sample.requested_crops} mode={args.mode} "
        f"backend={args.preprocess_backend} device={device}",
        flush=True,
    )
    images, image_read_seconds = load_images(
        sample.image_paths,
        workers=args.read_workers,
    )
    readable = sum(image is not None for image in images)
    print(
        f"[profile] image_read={image_read_seconds:.3f}s readable={readable}/{len(images)}",
        flush=True,
    )

    runtime = None
    model_load_seconds = 0.0
    if args.mode == "full":
        runtime, model_load_seconds = _build_runtime(args.checkpoint, device)
        print(f"[profile] model_load={model_load_seconds:.3f}s", flush=True)

    wall_started = time.perf_counter()
    totals, summary, features = profile_sample(
        sample,
        images,
        rescale_factor=args.rescale_factor,
        microbatch_size=args.microbatch_size,
        runtime=runtime,
        preprocess_backend=args.preprocess_backend,
        gaussian_mode=args.gaussian_mode,
        amp_dtype=args.amp_dtype,
        warmup_batches=args.warmup_batches if runtime is not None else 0,
    )
    wall_seconds = time.perf_counter() - wall_started
    feature_comparison = None
    if args.compare_skimage:
        print("[profile] running skimage reference for feature comparison", flush=True)
        _, reference_summary, reference_features = profile_sample(
            sample,
            images,
            rescale_factor=args.rescale_factor,
            microbatch_size=args.microbatch_size,
            runtime=runtime,
            preprocess_backend="skimage",
            gaussian_mode="reference",
            amp_dtype=args.amp_dtype,
            warmup_batches=0,
        )
        if reference_summary["encoded_crops"] != summary["encoded_crops"]:
            raise RuntimeError(
                "Torch/skimage encoded crop mismatch: "
                f"{summary['encoded_crops']} != {reference_summary['encoded_crops']}"
            )
        feature_difference = (features - reference_features).abs()
        feature_cosine = torch.nn.functional.cosine_similarity(
            features,
            reference_features,
            dim=1,
        )
        feature_comparison = {
            "cosine_mean": float(feature_cosine.mean().item()),
            "cosine_min": float(feature_cosine.min().item()),
            "mae": float(feature_difference.mean().item()),
            "max_abs_error": float(feature_difference.max().item()),
        }
    totals.h5_metadata = h5_seconds
    totals.image_read = image_read_seconds
    totals.model_load = model_load_seconds
    report = build_report(
        source_h5=args.source_h5,
        mode=args.mode,
        preprocess_backend=args.preprocess_backend,
        device=device,
        sample=sample,
        totals=totals,
        summary=summary,
        wall_seconds=wall_seconds,
        estimate_crops=args.estimate_crops,
        feature_comparison=feature_comparison,
        float32_matmul_precision=args.float32_matmul_precision,
    )
    print_report(report)


if __name__ == "__main__":
    main()
