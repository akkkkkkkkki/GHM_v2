from __future__ import annotations

import json
import os
import random
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, ConcatDataset

from dataset.hand_dataset import HandDataset, SlidingWindowHandDataset, read_sample_length
from dataset.camera_geometry import camera_image_hw


SEQUENCE_KEYS = {
    "R_c2gv",
    "T_w2c",
    "T_w2c_raw",
    "bbx_xys",
    "bbx_tight_xys",
    "reference_bbx_xys",
    "cam_angvel",
    "cam_tvel",
    "joint_confidence",
    "joints_3d_c",
    "joints_3d_w",
    "kp2d",
    "cond_kp2d",
    "f_imgseq",
    "text_frame_mask",
    "fullimg_source_image_sizes",
    "wrist",
} # 在时间上padding

# Key batching policy:
# - coord_ratio: variable number of coordinates, pad to (B, max_N, 2) and emit coord_mask.
# - scene_first_img/scene_xyzmap: resize each sample for scene encoder, then spatial-pad.
IMAGE_KEYS = {"first_img", "xyzmap"} # spatial的padding再stack
STACK_KEYS = {"K_fullimg", "K_depth", "gravity_vec"} # 能直接torch stack
LIST_KEYS = {
    "caption",
    "meta",
    "hamer_meta",
    "text_row",
    "join_key",
    "source_file",
    "image_paths",
    "online_hamer_dataset",
    "online_hamer_ego_h5",
    "external_scene_h5",
    "visual_condition_source",
    "bbx_xys_v6_1p5x_normalized",
    "sidecar_bbx_applied_scale",
    "text_option_coord_state",
    "text_option_group_id",
    "coordinate_instance_ids",
    "coordinate_kinds",
    "coordinate_sidecar_status",
    "coordinate_sidecar",
    "coordinate_text_sidecar_status",
    "coordinate_text_sidecar",
} # 不stack
NON_COLLATE_KEYS = {"imgseq"}
SCALAR_BOOL_MASK_KEYS = {
    "valid",
    "bbx_xys",
    "spv_incam_only",
    "has_text",
    "has_mano",
    "has_joint3d",
    "has_2d",
    "has_cam",
}
SEQUENCE_MASK_KEYS = {
    "has_img_mask",
    "has_f_imgseq_mask",
    "has_bbx_mask",
    "hand_valid_mask",
    "joint_valid_mask",
    "reference_has_bbx_mask",
} # 两种mask keys，bool的stack和time padding的stack
SEQUENCE_CONDITION_MASK_KEYS = {
    "has_2d_mask",
    "has_cam_mask",
    "has_scene_mask",
}
MANO_PARAM_KEYS = {"pose", "shape", "global_orient", "transl"}
REPO_ROOT = Path(__file__).resolve().parents[1]
SEQUENCE_LENGTH_CACHE_DIR = Path(
    os.environ.get("GENHAND_SEQUENCE_LENGTH_CACHE_DIR", REPO_ROOT / ".cache" / "sequence_lengths")
).expanduser()
_DEBUG_TIMING = os.environ.get("DEBUG_TIMING", "0").upper() in {"1", "TRUE", "YES", "ON"}
_DEBUG_TIMING_COLLATE_SLOW_MS = float(os.environ.get("DEBUG_TIMING_COLLATE_SLOW_MS", "100"))

def _process_rss_gb() -> float | None:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            fields = f.read().split()
        rss_pages = int(fields[1])
        page_size = os.sysconf("SC_PAGE_SIZE")
        return rss_pages * page_size / 1024**3
    except (OSError, ValueError, IndexError):
        return None


def _pad_sequence_tensors(tensors: list[torch.Tensor], padding_value: float | bool = 0) -> torch.Tensor:
    return pad_sequence(tensors, batch_first=True, padding_value=padding_value)


def _pad_spatial_tensor_list(tensors: list[torch.Tensor]) -> torch.Tensor:
    max_h = max(int(t.shape[0]) for t in tensors)
    max_w = max(int(t.shape[1]) for t in tensors)
    padded = []
    for tensor in tensors:
        pad_h = max_h - int(tensor.shape[0])
        pad_w = max_w - int(tensor.shape[1])
        if tensor.ndim == 3:
            tensor_chw = tensor.permute(2, 0, 1)
            tensor_chw = F.pad(tensor_chw, (0, pad_w, 0, pad_h))
            padded.append(tensor_chw.permute(1, 2, 0))
        else:
            padded.append(F.pad(tensor, (0, pad_w, 0, pad_h)))
    return torch.stack(padded, dim=0)


def _scene_resize_size(
    height: int,
    width: int,
    resize_short_side: int,
    patch_size: int,
) -> tuple[int, int]:
    if height < width:
        new_h = resize_short_side
        new_w = int(resize_short_side * width / height)
    else:
        new_h = int(resize_short_side * height / width)
        new_w = resize_short_side

    new_h = max(patch_size, (new_h // patch_size) * patch_size)
    new_w = max(patch_size, (new_w // patch_size) * patch_size)
    return new_h, new_w


def _resize_hwc_tensor(
    tensor: torch.Tensor,
    size: tuple[int, int],
    mode: str,
) -> torch.Tensor:
    if tensor.ndim != 3:
        raise ValueError(f"Expected HWC tensor, got shape {tuple(tensor.shape)}")

    original_dtype = tensor.dtype
    chw = tensor.permute(2, 0, 1).unsqueeze(0).float()
    interpolate_kwargs = {"size": size, "mode": mode}
    if mode in {"linear", "bilinear", "bicubic", "trilinear"}:
        interpolate_kwargs["align_corners"] = False
    resized = F.interpolate(chw, **interpolate_kwargs).squeeze(0).permute(1, 2, 0)

    if original_dtype == torch.uint8:
        resized = resized.round().clamp(0, 255).to(dtype=original_dtype)
    else:
        resized = resized.to(dtype=original_dtype)
    return resized.contiguous()


def _resize_xyzmap_valid_hwc(
    xyz_hwc: torch.Tensor,
    size: tuple[int, int],
    min_valid_z: float = 1e-4,
) -> torch.Tensor:
    if xyz_hwc.ndim != 3 or xyz_hwc.shape[-1] != 3:
        raise ValueError(f"Expected HWC xyzmap with 3 channels, got {tuple(xyz_hwc.shape)}")
    orig_dtype = xyz_hwc.dtype
    chw = xyz_hwc.permute(2, 0, 1).unsqueeze(0).float()
    valid = (
        (chw[:, 2:3] > float(min_valid_z))
        & torch.isfinite(chw).all(dim=1, keepdim=True)
    ).float()
    chw_clean = torch.where(valid > 0.5, chw, torch.zeros_like(chw))
    xyz_area = F.interpolate(chw_clean, size=size, mode="area")
    valid_area = F.interpolate(valid, size=size, mode="area")
    out = torch.where(
        valid_area > 1e-6,
        xyz_area / valid_area.clamp(min=1e-6),
        torch.zeros_like(xyz_area),
    )
    return out.squeeze(0).permute(1, 2, 0).to(dtype=orig_dtype).contiguous()


def _build_scene_image_tensors(
    batch: list[dict[str, Any]],
    resize_short_side: int | None,
    patch_size: int,
    xyz_valid_downsample: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if resize_short_side is None or resize_short_side <= 0:
        return None
    if not all(
        "first_img" in sample
        and "xyzmap" in sample
        and torch.is_tensor(sample["first_img"])
        and torch.is_tensor(sample["xyzmap"])
        for sample in batch
    ):
        return None

    scene_imgs = []
    scene_xyzmaps = []
    valid_hws = []
    for sample in batch:
        first_img = sample["first_img"]
        xyzmap = sample["xyzmap"]
        if first_img.ndim != 3 or xyzmap.ndim != 3:
            raise ValueError(
                "Expected first_img and xyzmap to be HWC tensors, "
                f"got {tuple(first_img.shape)} and {tuple(xyzmap.shape)}"
            )
        resize_size = _scene_resize_size(
            int(first_img.shape[0]),
            int(first_img.shape[1]),
            int(resize_short_side),
            int(patch_size),
        )
        scene_imgs.append(_resize_hwc_tensor(first_img, resize_size, mode="bilinear"))
        if xyz_valid_downsample:
            scene_xyzmaps.append(_resize_xyzmap_valid_hwc(xyzmap, resize_size))
        else:
            scene_xyzmaps.append(_resize_hwc_tensor(xyzmap, resize_size, mode="nearest"))
        valid_hws.append([int(resize_size[0]), int(resize_size[1])])

    return (
        _pad_spatial_tensor_list(scene_imgs),
        _pad_spatial_tensor_list(scene_xyzmaps),
        torch.tensor(valid_hws, dtype=torch.long),
    )


def _sequence_template_from_batch(batch: list[dict[str, Any]], key: str) -> torch.Tensor | None:
    for sample in batch:
        value = sample.get(key)
        if torch.is_tensor(value):
            return value
    return None


def _mask_template_from_batch(batch: list[dict[str, Any]], key: str) -> torch.Tensor | None:
    for sample in batch:
        value = sample.get("mask", {}).get(key)
        if torch.is_tensor(value):
            return value
    return None


def _condition_mask_template_from_batch(
    batch: list[dict[str, Any]], key: str
) -> torch.Tensor | None:
    for sample in batch:
        value = sample.get("condition_mask", {}).get(key)
        if torch.is_tensor(value):
            return value
    return None


def _build_missing_sequence(sample_len: int, template: torch.Tensor) -> torch.Tensor:
    shape = (sample_len, *template.shape[1:])
    return torch.zeros(shape, dtype=template.dtype)


def _build_missing_mask(sample_len: int, template: torch.Tensor) -> torch.Tensor:
    shape = (sample_len, *template.shape[1:])
    return torch.zeros(shape, dtype=torch.bool)


def _default_scalar_mask(sample: dict[str, Any], key: str) -> bool:
    mask = sample.get("mask", {})
    if key in mask:
        return bool(mask[key])
    if key == "has_mano":
        return "mano_params_c" in sample and "mano_params_w" in sample
    if key == "has_joint3d":
        return "joints_3d_c" in sample or "joints_3d_w" in sample
    if key == "has_2d":
        return "kp2d" in sample
    if key == "has_cam":
        return "K_fullimg" in sample and ("T_w2c" in sample or "T_w2c_raw" in sample)
    return False


def _normalize_coord_ratio_tensor(value: torch.Tensor) -> torch.Tensor:
    value = value.float()
    if value.ndim == 1:
        return value.view(1, -1)
    return value


def _collate_mano0_availability(batch: list[dict[str, Any]]) -> torch.Tensor | None:
    """Preserve explicit initial-hand input masks, including mixed-source batches.

    Keep the historical model-side inference when no sample specifies a mask.
    For mixed batches, infer availability for only the unspecified samples.
    """
    names = ("has_mano0_mask", "mano0_valid_mask")
    if not any(any(name in sample.get("mask", {}) for name in names) for sample in batch):
        return None
    values = []
    for sample in batch:
        mask = sample.get("mask", {})
        explicit = next((mask[name] for name in names if name in mask), None)
        if explicit is not None:
            value = torch.as_tensor(explicit, dtype=torch.bool)
            if value.shape != (2,):
                raise ValueError(f"Expected initial MANO mask shape (2,), got {tuple(value.shape)}")
        else:
            params = sample.get("mano_params_c", sample.get("mano_params_w", {}))
            tensors = [params.get(key) for key in ("pose", "shape", "global_orient", "transl")]
            if not all(torch.is_tensor(tensor) and tensor.ndim == 3 and tensor.shape[1] == 2 for tensor in tensors):
                value = torch.zeros(2, dtype=torch.bool)
            else:
                finite = torch.stack([torch.isfinite(tensor[0]).all(-1) for tensor in tensors]).all(0)
                valid = mask.get("hand_valid_mask")
                if valid is None:
                    valid0 = torch.stack([tensor[0].abs().sum(-1) > 1e-6 for tensor in tensors]).any(0)
                else:
                    valid0 = torch.as_tensor(valid[0], dtype=torch.bool)
                value = finite & valid0 & _default_scalar_mask(sample, "has_mano")
        values.append(value)
    return torch.stack(values)


def collate_padded_sequences(
    batch: list[dict[str, Any]],
    scene_resize_short_side: int | None = None,
    scene_patch_size: int = 14,
    keep_original_image_keys: bool = True,
    keep_original_xyzmap: bool = False,
    scene_xyz_valid_downsample: bool = False,
    scene_track_valid_hw: bool = False,
) -> dict[str, Any]:
    timing_start = time.perf_counter() if _DEBUG_TIMING else 0.0
    lengths = torch.tensor([int(sample["length"]) for sample in batch], dtype=torch.long)
    collated: dict[str, Any] = {
        "length": lengths,
        "mode": batch[0]["mode"],
        "caption": [sample.get("caption", "") for sample in batch],
        "has_text": torch.tensor(
            [bool(sample.get("has_text", False)) for sample in batch],
            dtype=torch.bool,
        ),
        "meta": [sample.get("meta", {}) for sample in batch],
        "camera_image_hw": torch.stack([camera_image_hw(sample) for sample in batch]),
    }

    for key in STACK_KEYS:
        if all(key in sample and torch.is_tensor(sample[key]) for sample in batch):
            collated[key] = torch.stack([sample[key] for sample in batch], dim=0)

    if all("coord_ratio" in sample and torch.is_tensor(sample["coord_ratio"]) for sample in batch):
        coord_tensors = [
            _normalize_coord_ratio_tensor(sample["coord_ratio"])
            for sample in batch
        ]
        collated["coord_ratio"] = _pad_sequence_tensors(coord_tensors, padding_value=0)
        coord_masks = []
        for sample, coord_tensor in zip(batch, coord_tensors):
            coord_mask = sample.get("coord_mask")
            if torch.is_tensor(coord_mask):
                coord_mask = coord_mask.to(dtype=torch.bool)
            else:
                coord_mask = torch.ones(coord_tensor.shape[0], dtype=torch.bool)
            coord_masks.append(coord_mask)
        collated["coord_mask"] = _pad_sequence_tensors(coord_masks, padding_value=False)

    if any("coord_xyz" in sample and torch.is_tensor(sample["coord_xyz"]) for sample in batch):
        xyz_tensors = []
        xyz_masks = []
        for sample in batch:
            raw_xyz = sample.get("coord_xyz")
            if torch.is_tensor(raw_xyz):
                t_xyz = raw_xyz.float()
                if t_xyz.ndim == 1:
                    t_xyz = t_xyz.view(1, 3)
            else:
                t_xyz = torch.zeros((0, 3), dtype=torch.float32)
            xyz_tensors.append(t_xyz)
            raw_m = sample.get("coord_xyz_mask")
            if torch.is_tensor(raw_m):
                xyz_masks.append(raw_m.to(dtype=torch.bool).reshape(-1))
            else:
                xyz_masks.append(torch.ones(t_xyz.shape[0], dtype=torch.bool))
        collated["coord_xyz"] = _pad_sequence_tensors(xyz_tensors, padding_value=0)
        collated["coord_xyz_mask"] = _pad_sequence_tensors(xyz_masks, padding_value=False)

    if any(
        "target_token_span_mask" in sample
        and torch.is_tensor(sample["target_token_span_mask"])
        for sample in batch
    ):
        span_masks = []
        max_span_len = max(
            (
                int(sample["target_token_span_mask"].shape[-1])
                for sample in batch
                if torch.is_tensor(sample.get("target_token_span_mask"))
                and sample["target_token_span_mask"].ndim == 2
            ),
            default=77,
        )
        for idx_s, sample in enumerate(batch):
            sm = sample.get("target_token_span_mask")
            if "coord_ratio" in collated:
                n_slots = int(coord_tensors[idx_s].shape[0])
            elif "coord_xyz" in collated:
                n_slots = int(xyz_tensors[idx_s].shape[0])
            elif torch.is_tensor(sm) and sm.ndim == 2:
                n_slots = int(sm.shape[0])
            else:
                n_slots = 0
            if torch.is_tensor(sm) and sm.ndim == 2 and sm.shape[0] == n_slots:
                sm = sm.to(dtype=torch.bool)
                if sm.shape[1] < max_span_len:
                    sm = F.pad(sm, (0, max_span_len - sm.shape[1]), value=False)
                elif sm.shape[1] > max_span_len:
                    sm = sm[:, :max_span_len]
            else:
                sm = torch.zeros((n_slots, max_span_len), dtype=torch.bool)
            span_masks.append(sm)
        collated["target_token_span_mask"] = _pad_sequence_tensors(
            span_masks, padding_value=False
        )

    scene_tensors = _build_scene_image_tensors(
        batch,
        resize_short_side=scene_resize_short_side,
        patch_size=scene_patch_size,
        xyz_valid_downsample=scene_xyz_valid_downsample,
    )
    if scene_tensors is not None:
        collated["scene_first_img"], collated["scene_xyzmap"], scene_valid_hw = scene_tensors
        if scene_track_valid_hw or scene_xyz_valid_downsample:
            collated["scene_valid_hw"] = scene_valid_hw

    if keep_original_image_keys or scene_tensors is None or keep_original_xyzmap:
        image_keys = IMAGE_KEYS
        if not keep_original_image_keys and scene_tensors is not None:
            image_keys = {"xyzmap"}
        for key in image_keys:
            if all(key in sample and torch.is_tensor(sample[key]) for sample in batch):
                if key == "xyzmap":
                    collated["xyzmap_hw"] = torch.tensor(
                        [
                            [int(sample[key].shape[0]), int(sample[key].shape[1])]
                            for sample in batch
                        ],
                        dtype=torch.long,
                    )
                collated[key] = _pad_spatial_tensor_list([sample[key] for sample in batch])

    for key in SEQUENCE_KEYS:
        template = _sequence_template_from_batch(batch, key)
        if template is None:
            continue
        tensors = []
        for sample, seq_len in zip(batch, lengths.tolist()):
            value = sample.get(key)
            if value is None:
                value = _build_missing_sequence(seq_len, template)
            tensors.append(value)
        collated[key] = _pad_sequence_tensors(tensors, padding_value=0)

    for key in LIST_KEYS - {"meta", "caption"}:
        values = [sample.get(key) for sample in batch]
        if any(value is not None for value in values):
            collated[key] = values

    for key, value in batch[0].items():
        if key in collated or key in SEQUENCE_KEYS or key in IMAGE_KEYS or key in STACK_KEYS or key in NON_COLLATE_KEYS:
            continue
        if key in {
            "mask",
            "condition_mask",
            "mano_params_c",
            "mano_params_w",
            "length",
            "mode",
            "has_text",
            "target_token_span_mask",
            "coord_xyz",
            "coord_xyz_mask",
        }:
            continue
        if torch.is_tensor(value) and all(key in sample and torch.is_tensor(sample[key]) for sample in batch):
            collated[key] = torch.stack([sample[key] for sample in batch], dim=0)
        elif isinstance(value, (bool, int, float)) and all(
            key in sample
            and isinstance(sample[key], (bool, int, float))
            for sample in batch
        ):
            collated[key] = torch.as_tensor([sample[key] for sample in batch])

    collated["mask"] = {}
    for key in SCALAR_BOOL_MASK_KEYS:
        values = [_default_scalar_mask(sample, key) for sample in batch]
        collated["mask"][key] = torch.tensor(values, dtype=torch.bool)

    for key in SEQUENCE_MASK_KEYS:
        template = _mask_template_from_batch(batch, key)
        if template is None:
            continue
        tensors = []
        for sample, seq_len in zip(batch, lengths.tolist()):
            value = sample.get("mask", {}).get(key)
            if value is None:
                value = _build_missing_mask(seq_len, template)
            tensors.append(value)
        collated["mask"][key] = _pad_sequence_tensors(tensors, padding_value=False)

    mano0_availability = _collate_mano0_availability(batch)
    if mano0_availability is not None:
        collated["mask"]["has_mano0_mask"] = mano0_availability

    condition_masks: dict[str, torch.Tensor] = {}
    for key in SEQUENCE_CONDITION_MASK_KEYS:
        template = _condition_mask_template_from_batch(batch, key)
        if template is None:
            continue
        tensors = []
        for sample, seq_len in zip(batch, lengths.tolist()):
            value = sample.get("condition_mask", {}).get(key)
            if value is None:
                value = torch.ones(
                    (seq_len, *template.shape[1:]),
                    dtype=torch.bool,
                )
            else:
                value = value.to(dtype=torch.bool)
                if value.ndim == 0 or int(value.shape[0]) != seq_len:
                    raise ValueError(
                        f"Expected condition_mask['{key}'] first dimension "
                        f"{seq_len}, got {tuple(value.shape)}"
                    )
            tensors.append(value)
        condition_masks[key] = _pad_sequence_tensors(tensors, padding_value=False)
    if condition_masks:
        collated["condition_mask"] = condition_masks

    for mano_key in ("mano_params_c", "mano_params_w"):
        if not any(mano_key in sample for sample in batch):
            continue
        collated[mano_key] = {}
        for param_key in MANO_PARAM_KEYS:
            tensors = [sample[mano_key][param_key] for sample in batch]
            collated[mano_key][param_key] = _pad_sequence_tensors(tensors, padding_value=0)

    if _DEBUG_TIMING:
        total_ms = (time.perf_counter() - timing_start) * 1000.0
        if total_ms >= _DEBUG_TIMING_COLLATE_SLOW_MS:
            rss_gb = _process_rss_gb()
            rss_text = f" rss_gb={rss_gb:.2f}" if rss_gb is not None else ""
            print(
                (
                    f"[timing][collate] total={total_ms / 1000.0:.3f}s "
                    f"batch={len(batch)} max_len={int(lengths.max().item())} "
                    f"min_len={int(lengths.min().item())}"
                    f"{rss_text}"
                ),
                flush=True,
            )

    return collated


def collate_by_length(
    batch: list[dict[str, Any]],
    scene_resize_short_side: int | None = None,
    scene_patch_size: int = 14,
    keep_original_image_keys: bool = True,
    keep_original_xyzmap: bool = False,
    scene_xyz_valid_downsample: bool = False,
    scene_track_valid_hw: bool = False,
) -> dict[str, Any]:
    return collate_padded_sequences(
        batch,
        scene_resize_short_side=scene_resize_short_side,
        scene_patch_size=scene_patch_size,
        keep_original_image_keys=keep_original_image_keys,
        keep_original_xyzmap=keep_original_xyzmap,
        scene_xyz_valid_downsample=scene_xyz_valid_downsample,
        scene_track_valid_hw=scene_track_valid_hw,
    )


def collate_by_dataset_and_length(
    batch: list[dict[str, Any]],
    scene_resize_short_side: int | None = None,
    scene_patch_size: int = 14,
    keep_original_image_keys: bool = True,
    keep_original_xyzmap: bool = False,
    scene_xyz_valid_downsample: bool = False,
    scene_track_valid_hw: bool = False,
) -> dict[str, Any]:
    return collate_padded_sequences(
        batch,
        scene_resize_short_side=scene_resize_short_side,
        scene_patch_size=scene_patch_size,
        keep_original_image_keys=keep_original_image_keys,
        keep_original_xyzmap=keep_original_xyzmap,
        scene_xyz_valid_downsample=scene_xyz_valid_downsample,
        scene_track_valid_hw=scene_track_valid_hw,
    )


def _sequence_length_cache_path(dataset: HandDataset) -> Path:
    split_or_mode = dataset.package_split or dataset.mode
    filename = f"{dataset.dataset_name}_{split_or_mode}.jsonl"
    return SEQUENCE_LENGTH_CACHE_DIR / filename


def _read_sequence_length_cache(cache_path: Path, dataset: HandDataset) -> list[int] | None:
    if not cache_path.is_file():
        return None

    lengths: list[int] = []
    expected_files = [path.name for path in dataset.files]

    try:
        with cache_path.open("r", encoding="utf-8") as f:
            for expected_idx, expected_name in enumerate(expected_files):
                line = f.readline()
                if not line:
                    return None
                row = json.loads(line)
                if int(row["idx"]) != expected_idx:
                    return None
                if row["rel_file"] != expected_name:
                    return None
                lengths.append(int(row["length"]))

            if f.readline():
                return None
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None

    return lengths


def _write_sequence_length_cache(
    cache_path: Path,
    dataset: HandDataset,
    lengths: list[int],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(f".jsonl.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as f:
        for idx, (path, length) in enumerate(zip(dataset.files, lengths, strict=True)):
            row = {
                "idx": idx,
                "rel_file": path.name,
                "length": int(length),
            }
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    os.replace(temporary, cache_path)


def load_lengths_for_hand_dataset(dataset: HandDataset) -> list[int]:
    cached = getattr(dataset, "_cached_sequence_lengths", None)
    if cached is not None:
        return cached

    cache_path = _sequence_length_cache_path(dataset)
    cached_lengths = _read_sequence_length_cache(cache_path, dataset)
    if cached_lengths is not None:
        dataset._cached_sequence_lengths = cached_lengths
        return cached_lengths

    # Only one external-torchrun rank scans package metadata on a cold cache.
    # Other ranks wait briefly, then consume the completed atomic file.
    import fcntl

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_path.with_suffix(cache_path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        cached_lengths = _read_sequence_length_cache(cache_path, dataset)
        if cached_lengths is None:
            cached_lengths = [
                read_sample_length(Path(path)) for path in dataset.files
            ]
            _write_sequence_length_cache(cache_path, dataset, cached_lengths)
        lengths = cached_lengths
    dataset._cached_sequence_lengths = lengths
    return lengths


def _collect_sample_infos(dataset) -> list[tuple[int, int, int]]:
    if isinstance(dataset, ConcatDataset):
        infos: list[tuple[int, int, int]] = []
        global_idx = 0
        for dataset_id, subdataset in enumerate(dataset.datasets):
            if isinstance(subdataset, SlidingWindowHandDataset):
                lengths = subdataset._cached_sequence_lengths
            else:
                lengths = load_lengths_for_hand_dataset(subdataset)
            for length in lengths:
                infos.append((global_idx, dataset_id, length))
                global_idx += 1
        return infos

    if isinstance(dataset, SlidingWindowHandDataset):
        return [
            (idx, 0, length)
            for idx, length in enumerate(dataset._cached_sequence_lengths)
        ]

    lengths = load_lengths_for_hand_dataset(dataset)
    return [(idx, 0, length) for idx, length in enumerate(lengths)]


@dataclass(frozen=True)
class SequenceSampleInfo:
    index: int
    dataset_id: int
    length: int
    sequence_id: str
    epoch_sample_rate: float


def _sequence_file_index(dataset, local_index: int) -> int:
    if isinstance(dataset, SlidingWindowHandDataset):
        return int(dataset.windows[int(local_index)].file_index)

    epoch_slots = getattr(dataset, "random_tail_epoch_slots", None)
    if epoch_slots is not None:
        return int(epoch_slots[int(local_index)].file_index)
    return int(local_index)


def _sequence_id(
    dataset,
    local_index: int,
    dataset_id: int,
    file_sequence_ids: list[str] | None = None,
) -> str:
    file_index = _sequence_file_index(dataset, local_index)
    if file_sequence_ids is not None and 0 <= file_index < len(file_sequence_ids):
        return file_sequence_ids[file_index]
    return f"dataset={dataset_id}:sample={file_index}"


def _file_sequence_ids(dataset) -> list[str] | None:
    files = getattr(dataset, "files", None)
    if files is None:
        return None
    # Dataset package paths are already absolute in normal training. abspath
    # also normalizes synthetic/relative paths without issuing one filesystem
    # resolve call for every virtual window.
    return [
        os.path.abspath(os.path.expanduser(str(path)))
        for path in files
    ]


def _validate_epoch_sample_rate(dataset) -> float:
    rate = float(getattr(dataset, "epoch_sample_rate", 1.0))
    if not 0.0 < rate <= 1.0:
        name = getattr(dataset, "dataset_name", None)
        raise ValueError(
            "epoch_sample_rate must be in (0, 1], "
            f"got {rate} for dataset={name!r}"
        )
    return rate


def _collect_sequence_sample_infos(dataset) -> list[SequenceSampleInfo]:
    if isinstance(dataset, ConcatDataset):
        infos: list[SequenceSampleInfo] = []
        global_index = 0
        for dataset_id, subdataset in enumerate(dataset.datasets):
            if isinstance(subdataset, SlidingWindowHandDataset):
                lengths = subdataset._cached_sequence_lengths
            else:
                lengths = load_lengths_for_hand_dataset(subdataset)
            rate = _validate_epoch_sample_rate(subdataset)
            file_sequence_ids = _file_sequence_ids(subdataset)
            for local_index, length in enumerate(lengths):
                infos.append(
                    SequenceSampleInfo(
                        index=global_index,
                        dataset_id=dataset_id,
                        length=int(length),
                        sequence_id=_sequence_id(
                            subdataset,
                            local_index,
                            dataset_id,
                            file_sequence_ids,
                        ),
                        epoch_sample_rate=rate,
                    )
                )
                global_index += 1
        return infos

    if isinstance(dataset, SlidingWindowHandDataset):
        lengths = dataset._cached_sequence_lengths
    else:
        lengths = load_lengths_for_hand_dataset(dataset)
    rate = _validate_epoch_sample_rate(dataset)
    file_sequence_ids = _file_sequence_ids(dataset)
    return [
        SequenceSampleInfo(
            index=index,
            dataset_id=0,
            length=int(length),
            sequence_id=_sequence_id(dataset, index, 0, file_sequence_ids),
            epoch_sample_rate=rate,
        )
        for index, length in enumerate(lengths)
    ]


def _sample_sequence_infos_for_epoch(
    infos: list[SequenceSampleInfo],
    rng: random.Random,
    *,
    allow_sub_sequence_sample_rate: bool = False,
) -> list[SequenceSampleInfo]:
    """Sample each source sequence fairly while rotating windows by epoch."""
    if not allow_sub_sequence_sample_rate:
        by_dataset_and_sequence: dict[
            tuple[int, str], list[SequenceSampleInfo]
        ] = defaultdict(list)
        for info in infos:
            by_dataset_and_sequence[(info.dataset_id, info.sequence_id)].append(info)

        selected: list[SequenceSampleInfo] = []
        for sequence_infos in by_dataset_and_sequence.values():
            rate = sequence_infos[0].epoch_sample_rate
            if rate >= 1.0:
                selected.extend(sequence_infos)
                continue

            sequence_infos = list(sequence_infos)
            rng.shuffle(sequence_infos)
            # Every original sequence remains represented. For EgoDex's usual 19
            # stride-10 windows, rate=0.37 selects seven windows per epoch.
            target_count = max(1, int(round(len(sequence_infos) * rate)))
            selected.extend(sequence_infos[:target_count])
        return selected

    by_dataset: dict[int, dict[str, list[SequenceSampleInfo]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for info in infos:
        by_dataset[info.dataset_id][info.sequence_id].append(info)

    selected = []
    for seq_map in by_dataset.values():
        first_seq = next(iter(seq_map.values()))
        rate = first_seq[0].epoch_sample_rate
        if rate >= 1.0:
            for sequence_infos in seq_map.values():
                selected.extend(sequence_infos)
            continue

        total_windows = sum(len(v) for v in seq_map.values())
        target_total = max(1, int(round(total_windows * rate)))

        # Allocate floor(len * rate) windows per sequence first, then distribute
        # the exact remainder across epoch-shuffled sequences so even single-window
        # pre-chunked sources (e.g. 120h5 recon120_ego_arctic) respect rate < 0.5.
        seq_entries: list[tuple[float, float, list[SequenceSampleInfo], int]] = []
        allocated = 0
        for sequence_infos in seq_map.values():
            shuffled = list(sequence_infos)
            rng.shuffle(shuffled)
            exact = len(shuffled) * rate
            base_q = min(len(shuffled), int(math.floor(exact)))
            frac = exact - base_q
            allocated += base_q
            seq_entries.append((frac, rng.random(), shuffled, base_q))

        remainder = max(0, target_total - allocated)
        seq_entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for idx, (_, _, shuffled, base_q) in enumerate(seq_entries):
            take = base_q + (1 if idx < remainder and base_q < len(shuffled) else 0)
            if take > 0:
                selected.extend(shuffled[:take])
    return selected


def _sequence_diverse_batches(
    infos: list[SequenceSampleInfo],
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    rng: random.Random,
) -> list[list[int]]:
    """Build length-homogeneous batches with unique source sequences."""
    by_length: dict[int, dict[str, list[SequenceSampleInfo]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for info in infos:
        by_length[info.length][info.sequence_id].append(info)

    batches: list[list[int]] = []
    for sequence_queues in by_length.values():
        for queue in sequence_queues.values():
            if shuffle:
                rng.shuffle(queue)

        active_sequence_ids = list(sequence_queues)
        while active_sequence_ids:
            if shuffle:
                rng.shuffle(active_sequence_ids)
            next_active_sequence_ids = []
            for batch_start in range(0, len(active_sequence_ids), batch_size):
                selected_ids = active_sequence_ids[
                    batch_start : batch_start + batch_size
                ]
                batch = []
                for sequence_id in selected_ids:
                    batch.append(sequence_queues[sequence_id].pop().index)
                    if sequence_queues[sequence_id]:
                        next_active_sequence_ids.append(sequence_id)
                if len(batch) == batch_size or not drop_last:
                    batches.append(batch)
            active_sequence_ids = next_active_sequence_ids

    if shuffle:
        rng.shuffle(batches)
    return batches


def _bucketed_batches(
    infos: list[tuple[int, int, int]],
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    bucket_size: int,
    rng: random.Random,
) -> list[list[int]]:
    if not infos:
        return []

    infos = sorted(infos, key=lambda item: item[2])
    batches: list[list[int]] = []
    for bucket_start in range(0, len(infos), bucket_size):
        bucket = infos[bucket_start : bucket_start + bucket_size]
        if shuffle:
            rng.shuffle(bucket)
        indices = [idx for idx, _, _ in bucket]
        for batch_start in range(0, len(indices), batch_size):
            batch = indices[batch_start : batch_start + batch_size]
            if len(batch) < batch_size and drop_last:
                continue
            batches.append(batch)
    if shuffle:
        rng.shuffle(batches)
    return batches


def _resolve_distributed_params(
    num_replicas: int | None,
    rank: int | None,
) -> tuple[int, int]:
    if num_replicas is None:
        if dist.is_available() and dist.is_initialized():
            num_replicas = dist.get_world_size()
        else:
            num_replicas = int(os.environ.get("WORLD_SIZE", "1"))

    if rank is None:
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
        else:
            rank = int(os.environ.get("RANK", "0"))

    if num_replicas < 1:
        raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
    if rank < 0 or rank >= num_replicas:
        raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")

    return num_replicas, rank


def _shard_batches(
    batches: list[list[int]],
    num_replicas: int,
    rank: int,
    pad_to_divisible: bool = False,
) -> list[list[int]]:
    if num_replicas == 1 or not batches:
        return batches

    if pad_to_divisible:
        total_size = math.ceil(len(batches) / num_replicas) * num_replicas
        if total_size > len(batches):
            batches = batches + batches[: total_size - len(batches)]
    else:
        total_size = len(batches) - (len(batches) % num_replicas)
        if total_size <= 0:
            return []

    return batches[:total_size][rank:total_size:num_replicas]


def _resolve_dataset_weight_map(
    dataset,
    dataset_weights: dict[str, float] | None,
) -> dict[int, float] | None:
    if not dataset_weights:
        return None

    if isinstance(dataset, ConcatDataset):
        dataset_names: dict[int, str] = {}
        for dataset_id, subdataset in enumerate(dataset.datasets):
            dataset_name = getattr(subdataset, "dataset_name", None)
            if dataset_name is None:
                raise ValueError(
                    f"Subdataset at index {dataset_id} does not expose dataset_name; "
                    "cannot apply train_dataset_weights."
                )
            dataset_names[dataset_id] = str(dataset_name)
    else:
        dataset_name = getattr(dataset, "dataset_name", None)
        if dataset_name is None:
            raise ValueError(
                "Dataset does not expose dataset_name; cannot apply train_dataset_weights."
            )
        dataset_names = {0: str(dataset_name)}

    known_names = set(dataset_names.values())
    unknown_names = sorted(set(dataset_weights.keys()) - known_names)
    if unknown_names:
        raise ValueError(
            f"Unknown dataset names in train_dataset_weights: {unknown_names}. "
            f"Known datasets: {sorted(known_names)}"
        )

    resolved: dict[int, float] = {}
    for dataset_id, dataset_name in dataset_names.items():
        weight = float(dataset_weights.get(dataset_name, 1.0))
        if weight < 0:
            raise ValueError(
                f"Dataset weight must be >= 0, got {weight} for dataset={dataset_name}"
            )
        resolved[dataset_id] = weight
    return resolved


def _target_batch_counts_by_weight(
    batches_by_dataset: dict[int, list[list[int]]],
    dataset_weight_map: dict[int, float],
) -> dict[int, int]:
    total_batches = sum(len(batches) for batches in batches_by_dataset.values())
    active_ids = [
        dataset_id
        for dataset_id, batches in batches_by_dataset.items()
        if batches and dataset_weight_map.get(dataset_id, 1.0) > 0
    ]
    if not active_ids:
        raise ValueError("train_dataset_weights resulted in zero active datasets.")

    weight_sum = sum(dataset_weight_map[dataset_id] for dataset_id in active_ids)
    raw_counts = {
        dataset_id: total_batches * dataset_weight_map[dataset_id] / weight_sum
        for dataset_id in active_ids
    }
    counts = {
        dataset_id: int(math.floor(raw_counts[dataset_id]))
        for dataset_id in active_ids
    }

    remainder = total_batches - sum(counts.values())
    ranking = sorted(
        active_ids,
        key=lambda dataset_id: (raw_counts[dataset_id] - counts[dataset_id], dataset_id),
        reverse=True,
    )
    for dataset_id in ranking[:remainder]:
        counts[dataset_id] += 1
    return counts


def _weighted_dataset_batches(
    batches_by_dataset: dict[int, list[list[int]]],
    dataset_weight_map: dict[int, float],
    shuffle: bool,
    rng: random.Random,
) -> list[list[int]]:
    target_counts = _target_batch_counts_by_weight(
        batches_by_dataset=batches_by_dataset,
        dataset_weight_map=dataset_weight_map,
    )

    weighted_batches: list[list[int]] = []
    for dataset_id, target_count in target_counts.items():
        source_batches = list(batches_by_dataset[dataset_id])
        if shuffle:
            rng.shuffle(source_batches)

        cursor = 0
        for _ in range(target_count):
            if cursor >= len(source_batches):
                cursor = 0
                if shuffle:
                    rng.shuffle(source_batches)
            weighted_batches.append(source_batches[cursor])
            cursor += 1

    if shuffle:
        rng.shuffle(weighted_batches)
    return weighted_batches


def _local_batch_count(global_batch_count: int, num_replicas: int) -> int:
    if num_replicas == 1:
        return global_batch_count
    return global_batch_count // num_replicas


class LengthBucketBatchSampler(BatchSampler):
    def __init__(
        self,
        dataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        bucket_size: int | None = None,
        seed: int = 42,
        num_replicas: int | None = None,
        rank: int | None = None,
        pad_to_divisible: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.bucket_size = bucket_size or max(batch_size * 20, batch_size)
        self.seed = seed
        self.num_replicas, self.rank = _resolve_distributed_params(num_replicas, rank)
        self.pad_to_divisible = pad_to_divisible
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self):
        infos = _collect_sample_infos(self.dataset)
        rng = random.Random(self.seed + self._epoch)
        batches = _bucketed_batches(
            infos=infos,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            drop_last=self.drop_last,
            bucket_size=self.bucket_size,
            rng=rng,
        )
        batches = _shard_batches(
            batches=batches,
            num_replicas=self.num_replicas,
            rank=self.rank,
            pad_to_divisible=self.pad_to_divisible,
        )
        self._epoch += 1
        yield from batches

    def __len__(self) -> int:
        n = len(_collect_sample_infos(self.dataset))
        if self.drop_last:
            global_batches = n // self.batch_size
        else:
            global_batches = (n + self.batch_size - 1) // self.batch_size
        if self.pad_to_divisible and self.num_replicas > 1:
            return math.ceil(global_batches / self.num_replicas)
        return _local_batch_count(global_batches, self.num_replicas)


class SequenceDiverseBatchSampler(BatchSampler):
    """Shuffle virtual windows while keeping source sequences distinct per batch."""

    def __init__(
        self,
        dataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
        num_replicas: int | None = None,
        rank: int | None = None,
        pad_to_divisible: bool = False,
        batch_count_multiple: int = 1,
        allow_sub_sequence_sample_rate: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.num_replicas, self.rank = _resolve_distributed_params(
            num_replicas,
            rank,
        )
        self.pad_to_divisible = bool(pad_to_divisible)
        self.batch_count_multiple = int(batch_count_multiple)
        self.allow_sub_sequence_sample_rate = bool(allow_sub_sequence_sample_rate)
        if self.batch_count_multiple < 1:
            raise ValueError("batch_count_multiple must be positive")
        self._epoch = 0
        self._batch_cache: tuple[int, list[list[int]]] | None = None

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        self._batch_cache = None

    def _batches_for_epoch(self, epoch: int) -> list[list[int]]:
        if self._batch_cache is not None and self._batch_cache[0] == int(epoch):
            return self._batch_cache[1]
        rng = random.Random(self.seed + int(epoch))
        infos = _collect_sequence_sample_infos(self.dataset)
        infos = _sample_sequence_infos_for_epoch(
            infos,
            rng,
            allow_sub_sequence_sample_rate=self.allow_sub_sequence_sample_rate,
        )
        batches = _sequence_diverse_batches(
            infos=infos,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            drop_last=self.drop_last,
            rng=rng,
        )
        batches = _shard_batches(
            batches=batches,
            num_replicas=self.num_replicas,
            rank=self.rank,
            pad_to_divisible=self.pad_to_divisible,
        )
        # Opt-in for short-epoch, accumulated training: never end an epoch
        # with a partial optimizer update. Legacy recipes keep the default 1.
        remainder = len(batches) % self.batch_count_multiple
        if remainder:
            batches = batches[:-remainder]
        if not batches and self.batch_count_multiple > 1:
            raise ValueError("No complete optimizer update remains in this epoch")
        self._batch_cache = (int(epoch), batches)
        return batches

    def __iter__(self):
        batches = self._batches_for_epoch(self._epoch)
        self._epoch += 1
        self._batch_cache = None
        yield from batches

    def __len__(self) -> int:
        return len(self._batches_for_epoch(self._epoch))


class DatasetLengthBucketBatchSampler(BatchSampler):
    def __init__(
        self,
        dataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        bucket_size: int | None = None,
        seed: int = 42,
        num_replicas: int | None = None,
        rank: int | None = None,
        dataset_weights: dict[str, float] | None = None,
        pad_to_divisible: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.bucket_size = bucket_size or max(batch_size * 50, batch_size)
        self.seed = seed
        self.num_replicas, self.rank = _resolve_distributed_params(num_replicas, rank)
        self.dataset_weight_map = _resolve_dataset_weight_map(dataset, dataset_weights)
        self.pad_to_divisible = pad_to_divisible
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self):
        infos = _collect_sample_infos(self.dataset)
        grouped: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        for info in infos:
            grouped[info[1]].append(info)

        rng = random.Random(self.seed + self._epoch)
        batches_by_dataset: dict[int, list[list[int]]] = {}
        for dataset_id, group_infos in grouped.items():
            batches_by_dataset[dataset_id] = _bucketed_batches(
                infos=group_infos,
                batch_size=self.batch_size,
                shuffle=self.shuffle,
                drop_last=self.drop_last,
                bucket_size=self.bucket_size,
                rng=rng,
            )

        if self.dataset_weight_map is None:
            batches: list[list[int]] = []
            for group_batches in batches_by_dataset.values():
                batches.extend(group_batches)
            if self.shuffle:
                rng.shuffle(batches)
        else:
            batches = _weighted_dataset_batches(
                batches_by_dataset=batches_by_dataset,
                dataset_weight_map=self.dataset_weight_map,
                shuffle=self.shuffle,
                rng=rng,
            )
        batches = _shard_batches(
            batches=batches,
            num_replicas=self.num_replicas,
            rank=self.rank,
            pad_to_divisible=self.pad_to_divisible,
        )
        self._epoch += 1
        yield from batches

    def __len__(self) -> int:
        infos = _collect_sample_infos(self.dataset)
        if self.drop_last:
            global_batches = len(infos) // self.batch_size
        else:
            global_batches = (len(infos) + self.batch_size - 1) // self.batch_size
        if self.pad_to_divisible and self.num_replicas > 1:
            return math.ceil(global_batches / self.num_replicas)
        return _local_batch_count(global_batches, self.num_replicas)
