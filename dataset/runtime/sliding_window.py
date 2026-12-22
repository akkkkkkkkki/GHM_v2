from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from dataset.runtime.ego_image_paths import (
    DEFAULT_EGODEX_TEST_VIDEO_ROOT,
    DEFAULT_EGODEX_TRAIN_VIDEO_ROOT,
    DEFAULT_EGO_IMG_ROOT,
)
from dataset.runtime.hand_dataset import HandDataset
from dataset.runtime.horizontal_flip import RandomHorizontalFlipHandSample
from dataset.runtime.registry import (
    DEFAULT_HAMER_ROOT,
    DEFAULT_TEXT_ROOT,
    MANO_PARAM_KEYS,
    SEQUENCE_CONDITION_MASK_KEYS,
    SEQUENCE_MASK_KEYS,
    SEQUENCE_SAMPLE_KEYS,
    SLIDING_STATIC_TENSOR_KEYS,
)
from dataset.runtime.utils import compute_cam_angvel, compute_cam_tvel

@dataclass(frozen=True)
class SlidingWindow:
    file_index: int
    start: int
    end: int
    source_length: int


class SlidingWindowHandDataset(Dataset):
    """Online fixed-window view over full-sequence HandDataset samples."""

    def __init__(
        self,
        data_dir: Path,
        mode: str,
        dataset_name: str | None = None,
        min_frames: int | None = None,
        sequence_length_manifest: Path | str | None = None,
        window_size: int = 120,
        stride: int = 1,
        include_short: bool = False,
        text_stripped_prob: float | None = None,
        consistent_text_per_source: bool = True,
        epoch_sample_rate: float = 1.0,
        force_no_text: bool = False,
        mask_scene_for_nonzero_window_start: bool = False,
        drop_last_materialized_window: bool = False,
        external_imgseq_root: Path | str | None = None,
        external_imgseq_mode: str = "override",
        external_imgseq_required: bool = True,
        external_scene_root: Path | str | None = None,
        external_scene_required: bool = True,
        visual_condition: dict[str, Any] | None = None,
        ego_img_root: Path | str | None = None,
        direct_rgb_root: Path | str | None = None,
        egodex_train_video_root: Path | str = DEFAULT_EGODEX_TRAIN_VIDEO_ROOT,
        egodex_test_video_root: Path | str = DEFAULT_EGODEX_TEST_VIDEO_ROOT,
        online_image_paths_required: bool = True,
        online_hamer_enabled: bool = False,
        online_da3_enabled: bool = False,
        online_full_image_enabled: bool = False,
        online_imgseq_dim: int = 1024,
        prefer_ego_img_paths_for: Any = None,
        full_image_cache_source_root: Path | str | None = None,
        full_image_cache_root: Path | str | None = None,
        full_image_cache_required: bool = False,
        mark_missing_image_paths_in_mask: bool = False,
        frame_scene: dict[str, Any] | None = None,
        coordinate_sidecar_root: Path | str | None = None,
        coordinate_sidecar_missing_policy: str = "disable_coord",
        coordinate_text_mode: str = "off",
        coordinate_text_sidecar_root: Path | str | None = None,
        coordinate_text_sidecar_missing_policy: str = "disable_coord",
        horizontal_flip_augmentation: dict[str, Any] | None = None,
        normalize_sidecar_bbx_to_v6_1p5x: bool = False,
    ) -> None:
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")
        if stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")

        static_scene = bool(frame_scene and frame_scene["backend"] == "existing_static")
        dynamic_scene = bool(frame_scene and not static_scene)
        if frame_scene:
            if window_size != 120 or stride != 10 or not include_short:
                raise ValueError("Delivered frame scenes require window_size=120, stride=10, include_short=true")
            if online_da3_enabled:
                raise ValueError("Configured frame scenes cannot be overridden by online DA3")
            if dynamic_scene and mask_scene_for_nonzero_window_start:
                raise ValueError("Window-first cache scenes cannot be masked by start")
        if dynamic_scene:
            # Do not read or validate obsolete static scene sidecars at all.
            external_scene_root = None

        self.base_dataset = HandDataset(
            data_dir=data_dir,
            mode=mode,
            dataset_name=dataset_name,
            max_frames=None,
            min_frames=min_frames,
            sequence_length_manifest=sequence_length_manifest,
            text_stripped_prob=text_stripped_prob,
            consistent_text_per_source=consistent_text_per_source,
            epoch_sample_rate=epoch_sample_rate,
            force_no_text=force_no_text,
            mask_scene_for_nonzero_window_start=(
                mask_scene_for_nonzero_window_start
            ),
            drop_last_materialized_window=drop_last_materialized_window,
            external_imgseq_root=external_imgseq_root,
            external_imgseq_mode=external_imgseq_mode,
            external_imgseq_required=external_imgseq_required,
            external_scene_root=external_scene_root,
            external_scene_required=external_scene_required,
            visual_condition=visual_condition,
            ego_img_root=ego_img_root,
            direct_rgb_root=direct_rgb_root,
            egodex_train_video_root=egodex_train_video_root,
            egodex_test_video_root=egodex_test_video_root,
            online_image_paths_required=online_image_paths_required,
            online_hamer_enabled=online_hamer_enabled,
            online_da3_enabled=online_da3_enabled,
            online_full_image_enabled=online_full_image_enabled,
            online_imgseq_dim=online_imgseq_dim,
            prefer_ego_img_paths_for=prefer_ego_img_paths_for,
            full_image_cache_source_root=full_image_cache_source_root,
            full_image_cache_root=full_image_cache_root,
            full_image_cache_required=full_image_cache_required,
            mark_missing_image_paths_in_mask=mark_missing_image_paths_in_mask,
            skip_static_scene=dynamic_scene,
            coordinate_sidecar_root=coordinate_sidecar_root,
            coordinate_sidecar_missing_policy=coordinate_sidecar_missing_policy,
            coordinate_text_mode=coordinate_text_mode,
            coordinate_text_sidecar_root=coordinate_text_sidecar_root,
            coordinate_text_sidecar_missing_policy=(
                coordinate_text_sidecar_missing_policy
            ),
            defer_coordinate_window_attach=True,
            horizontal_flip_augmentation=None,
            normalize_sidecar_bbx_to_v6_1p5x=normalize_sidecar_bbx_to_v6_1p5x,
        )
        self.horizontal_flip_augmentation = RandomHorizontalFlipHandSample(
            horizontal_flip_augmentation
        )
        self.data_dir = self.base_dataset.data_dir
        self.mode = self.base_dataset.mode
        self.dataset_name = self.base_dataset.dataset_name
        self.package_split = self.base_dataset.package_split
        self.files = self.base_dataset.files
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.include_short = bool(include_short)
        self.epoch_sample_rate = float(epoch_sample_rate)
        self.coordinate_sidecar_root = getattr(
            self.base_dataset, "coordinate_sidecar_root", None
        )
        self.coordinate_store = getattr(self.base_dataset, "coordinate_store", None)
        self.coordinate_text_mode = getattr(
            self.base_dataset, "coordinate_text_mode", "off"
        )
        self.coordinate_text_store = getattr(
            self.base_dataset, "coordinate_text_store", None
        )

        # Reuse the same validated, persistent cache as the length-bucket
        # sampler. Opening every source H5 here made each DDP restart spend
        # tens of minutes rebuilding identical sliding-window metadata.
        from dataset.batching import load_lengths_for_hand_dataset

        self.source_lengths = load_lengths_for_hand_dataset(self.base_dataset)
        self.windows = self._build_windows(self.source_lengths)
        self.frame_scene_store = None
        if (
            static_scene
            and not mask_scene_for_nonzero_window_start
            and any(window.start != 0 for window in self.windows)
        ):
            raise ValueError("Existing static scene is only valid for start-zero HOT3D raw packages")
        if dynamic_scene:
            from dataset.sliding_scene import SlidingSceneStore

            self.frame_scene_store = SlidingSceneStore(frame_scene, self.files)
            self.windows = self.frame_scene_store.filter_windows(self.windows, self.dataset_name)
        if not self.windows:
            raise RuntimeError(
                "SlidingWindowHandDataset produced no windows for "
                f"{self.data_dir} with window_size={self.window_size}, "
                f"stride={self.stride}, include_short={self.include_short}."
            )
        self._cached_sequence_lengths = [
            window.end - window.start for window in self.windows
        ]

    def __len__(self) -> int:
        return len(self.windows)

    def image_paths_for_index(self, index: int) -> list[str]:
        window = self.windows[int(index)]
        paths = self.base_dataset.image_paths_for_index(window.file_index)
        if len(paths) != window.source_length:
            raise ValueError(
                "Sliding-window image path source length mismatch: "
                f"expected={window.source_length}, got={len(paths)}"
            )
        return list(paths[window.start : window.end])

    def _build_windows(self, lengths: list[int]) -> list[SlidingWindow]:
        windows: list[SlidingWindow] = []
        for file_index, source_length in enumerate(lengths):
            if source_length <= 0:
                continue
            if source_length < self.window_size:
                if self.include_short:
                    windows.append(
                        SlidingWindow(
                            file_index=file_index,
                            start=0,
                            end=source_length,
                            source_length=source_length,
                        )
                    )
                continue

            starts = list(range(0, source_length - self.window_size + 1, self.stride))
            tail_start = source_length - self.window_size
            if not starts or starts[-1] != tail_start:
                starts.append(tail_start)

            for start in sorted(set(int(item) for item in starts)):
                windows.append(
                    SlidingWindow(
                        file_index=file_index,
                        start=start,
                        end=start + self.window_size,
                        source_length=source_length,
                    )
                )
        return windows

    @staticmethod
    def _slice_time_major(
        value: Any,
        start: int,
        end: int,
        source_length: int,
        key: str | None = None,
    ) -> Any:
        if torch.is_tensor(value):
            if key in SLIDING_STATIC_TENSOR_KEYS:
                return value
            if value.ndim > 0 and int(value.shape[0]) == source_length:
                return value[start:end].contiguous()
            return value
        if isinstance(value, dict):
            return {
                key: SlidingWindowHandDataset._slice_time_major(
                    child,
                    start,
                    end,
                    source_length,
                    key,
                )
                for key, child in value.items()
            }
        return value

    def __getitem__(self, index: int) -> dict[str, Any]:
        window = self.windows[index]
        sample, was_window_sliced = self.base_dataset._load_window_item(
            window.file_index,
            window.start,
            window.end,
            window.source_length,
        )
        if not was_window_sliced:
            actual_length = int(sample["length"])
            if actual_length != window.source_length:
                raise RuntimeError(
                    "Sliding window source length changed after base loading: "
                    f"file={self.files[window.file_index]}, "
                    f"expected={window.source_length}, got={actual_length}"
                )

            sample = self._slice_time_major(
                sample,
                window.start,
                window.end,
                window.source_length,
            )
            image_paths = sample.get("image_paths")
            if image_paths is not None:
                if not isinstance(image_paths, (list, tuple)) or len(image_paths) != window.source_length:
                    path_count = (
                        len(image_paths)
                        if isinstance(image_paths, (list, tuple))
                        else repr(type(image_paths))
                    )
                    raise ValueError(
                        "Sliding-window image paths are not aligned with the base sequence: "
                        f"expected={window.source_length}, got={path_count}"
                    )
                sample["image_paths"] = list(image_paths[window.start:window.end])
            sample["length"] = int(window.end - window.start)
        HandDataset._recompute_camera_motion(sample)

        coordinate_store = getattr(self, "coordinate_store", None)
        if coordinate_store is not None and not getattr(
            self.base_dataset, "force_no_text", False
        ):
            coordinate_store.attach_window(
                sample,
                self.files[window.file_index],
                window_start=int(window.start),
                window_end=int(window.end),
                source_length=int(window.source_length),
            )
        coordinate_text_store = getattr(self, "coordinate_text_store", None)
        if (
            coordinate_text_store is not None
            and self.coordinate_text_mode in {"aligned_coord_text", "interleaved_3state"}
            and not getattr(self.base_dataset, "force_no_text", False)
        ):
            # Geometry and language must describe the same window-start
            # frame.  The text store also gates the coordinate token off when
            # the selected prompt is the baseline's without-coordinate option
            # or when this geometry row is invalid.
            coordinate_text_store.attach_window(
                sample,
                self.files[window.file_index],
                window_start=int(window.start),
            )
            sample.pop("text_embeds", None)
            sample.pop("_coordinate_text_all_states", None)
            sample.pop("_coordinate_text_all_groups", None)

        scene_store = getattr(self, "frame_scene_store", None)
        if scene_store is not None:
            # Original package window_start still exists here. attach validates
            # it against the materialized filename before meta.update replaces it.
            scene_store.attach(sample, window.file_index, window.start)

        meta = sample.get("meta")
        if not isinstance(meta, dict):
            meta = {"source_meta": meta}
            sample["meta"] = meta
        meta.update(
            {
                "source_file_idx": int(window.file_index),
                "source_length": int(window.source_length),
                "window_index": int(index),
                "window_start": int(window.start),
                "window_end": int(window.end),
                "window_size": int(self.window_size),
                "window_stride": int(self.stride),
            }
        )
        if scene_store is None:
            self.base_dataset._apply_nonzero_window_scene_mask(
                sample,
                window_start=window.start,
            )
        if getattr(self, "oak_text_bank", None) is not None:
            self.oak_text_bank.attach(sample, index)
        if getattr(self, "xperience_semantic_v6_bank", None) is not None:
            self.xperience_semantic_v6_bank.attach(sample, index)
        return self.horizontal_flip_augmentation(sample)
