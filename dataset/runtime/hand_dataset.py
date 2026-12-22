from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import Dataset, get_worker_info

from dataset.runtime.camera_geometry import camera_image_hw
from dataset.runtime.ego_image_paths import (
    DEFAULT_EGODEX_TEST_VIDEO_ROOT,
    DEFAULT_EGODEX_TRAIN_VIDEO_ROOT,
    DEFAULT_EGO_IMG_ROOT,
    resolve_sample_image_paths,
)
from dataset.runtime.h5_io import (
    _DEBUG_TIMING,
    _DEBUG_TIMING_DATASET_SLOW_MS,
    _decode_h5_text_value,
    _package_files_cached,
    _process_rss_gb,
    build_hamer_index,
    build_text_index,
    infer_package_split,
    load_data,
    load_external_scene_sidecar,
    load_external_visual_sidecar,
    load_image_path_metadata,
    load_pt,
    normalize_text_option_coord_states,
    normalize_text_options,
    parse_caption_coord_ratio,
    read_manifest_lengths,
    read_sample_length,
    resolve_caption,
)
from dataset.runtime.horizontal_flip import RandomHorizontalFlipHandSample
from dataset.runtime.registry import (
    DEFAULT_HAMER_ROOT,
    DEFAULT_PACKAGES_ROOT,
    DEFAULT_TEXT_ROOT,
    JOINT_CONFIDENCE_THRESHOLD,
    MANO_PARAM_KEYS,
    MATERIALIZED_WINDOW_FILENAME_PATTERN,
    MATERIALIZED_WINDOW_KEY_PATTERN,
    PACKAGE_SPLIT_NAMES,
    SEQUENCE_CONDITION_MASK_KEYS,
    SEQUENCE_MASK_KEYS,
    SEQUENCE_SAMPLE_KEYS,
    SLIDING_STATIC_TENSOR_KEYS,
    TARGET_XY_PATTERN,
    TEXT_FILENAME_BY_DATASET,
    UNKNOWN_COORD,
    WITHOUT_COORD,
    WITH_COORD,
    package_join_key,
)
from dataset.runtime.sidecars import (
    SlidingCoordinateStore,
    SlidingCoordinateTextStore,
    SlidingInterleavedPromptStore,
    VisualConditionChoice,
    build_external_imgseq_index,
    build_external_scene_index,
    external_imgseq_key_candidates,
    external_sidecar_window_bounds,
    preserve_reference_visual_condition,
    resolve_sidecar_bbx_scale_to_v6_1p5x,
    scale_valid_bbx_xys_size,
    slice_external_visual_sidecar,
)
from dataset.runtime.utils import compute_cam_angvel, compute_cam_tvel

@dataclass(frozen=True)
class RandomTailEpochSlot:
    """One virtual per-epoch sample covering part of the legal start range."""

    file_index: int
    source_length: int
    start_min: int
    start_max: int
    slot_index: int
    num_slots: int



class HandDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        mode: str,
        dataset_name: str | None = None,
        max_frames: int | None = None,
        min_frames: int | None = None,
        sequence_length_manifest: Path | str | None = None,
        random_tail_before_downsample: bool = False,
        text_stripped_prob: float | None = None,
        consistent_text_per_source: bool = False,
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
        skip_static_scene: bool = False,
        coordinate_sidecar_root: Path | str | None = None,
        coordinate_sidecar_missing_policy: str = "disable_coord",
        coordinate_text_mode: str = "off",
        coordinate_text_sidecar_root: Path | str | None = None,
        coordinate_text_sidecar_missing_policy: str = "disable_coord",
        defer_coordinate_window_attach: bool = False,
        horizontal_flip_augmentation: dict[str, Any] | None = None,
        normalize_sidecar_bbx_to_v6_1p5x: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.normalize_sidecar_bbx_to_v6_1p5x = bool(normalize_sidecar_bbx_to_v6_1p5x)
        self.skip_static_scene = bool(skip_static_scene)
        self.mode = mode
        inferred_dataset_name = self.data_dir.parent.name if self.data_dir.name in PACKAGE_SPLIT_NAMES else self.data_dir.name
        self.dataset_name = dataset_name or inferred_dataset_name
        self.package_split = infer_package_split(self.data_dir)
        self.max_frames = int(max_frames) if max_frames is not None else None
        self.min_frames = int(min_frames) if min_frames is not None else None
        if self.min_frames is not None and self.min_frames <= 0:
            raise ValueError(f"min_frames must be positive, got {self.min_frames}")
        self.sequence_length_manifest = (
            Path(sequence_length_manifest).expanduser()
            if sequence_length_manifest is not None
            else None
        )
        self.random_tail_before_downsample = bool(
            random_tail_before_downsample
        )
        self.random_tail_epoch_slots: tuple[RandomTailEpochSlot, ...] | None = None
        self.external_imgseq_root = Path(external_imgseq_root).expanduser() if external_imgseq_root is not None else None
        self.external_imgseq_mode = str(external_imgseq_mode)
        if self.external_imgseq_mode not in {"override", "fill_missing"}:
            raise ValueError(
                "external_imgseq_mode must be 'override' or 'fill_missing', "
                f"got {self.external_imgseq_mode!r}"
            )
        self.external_imgseq_required = bool(external_imgseq_required)
        self.external_scene_root = (
            Path(external_scene_root).expanduser()
            if external_scene_root is not None
            else None
        )
        self.external_scene_required = bool(external_scene_required)
        self.ego_img_root = (
            Path(ego_img_root).expanduser()
            if ego_img_root is not None
            else None
        )
        self.direct_rgb_root = (
            Path(direct_rgb_root).expanduser()
            if direct_rgb_root is not None
            else None
        )
        self.egodex_train_video_root = Path(egodex_train_video_root).expanduser()
        self.egodex_test_video_root = Path(egodex_test_video_root).expanduser()
        self.online_image_paths_required = bool(online_image_paths_required)
        self.online_hamer_enabled = bool(online_hamer_enabled)
        self.online_da3_enabled = bool(online_da3_enabled)
        self.online_full_image_enabled = bool(online_full_image_enabled)
        self.online_image_paths_enabled = bool(
            self.online_hamer_enabled
            or self.online_da3_enabled
            or self.online_full_image_enabled
        )
        self.online_imgseq_dim = int(online_imgseq_dim)
        self.full_image_cache_source_root = (
            Path(full_image_cache_source_root).expanduser()
            if full_image_cache_source_root is not None
            else None
        )
        self.full_image_cache_root = (
            Path(full_image_cache_root).expanduser()
            if full_image_cache_root is not None
            else None
        )
        self.full_image_cache_required = bool(full_image_cache_required)
        self.mark_missing_image_paths_in_mask = bool(
            mark_missing_image_paths_in_mask
        )
        if (self.full_image_cache_source_root is None) != (
            self.full_image_cache_root is None
        ):
            raise ValueError(
                "full_image_cache_source_root and full_image_cache_root must "
                "be configured together"
            )
        if prefer_ego_img_paths_for is None:
            preferred_datasets = ()
        elif isinstance(prefer_ego_img_paths_for, (str, bytes)):
            raise TypeError(
                "prefer_ego_img_paths_for must be a sequence of dataset names, "
                f"got {type(prefer_ego_img_paths_for)!r}"
            )
        else:
            preferred_datasets = tuple(prefer_ego_img_paths_for)
        self.prefer_ego_img_paths_for = frozenset(
            str(name).strip().lower()
            for name in preferred_datasets
            if str(name).strip()
        )
        if self.online_imgseq_dim < 1:
            raise ValueError(
                f"online_imgseq_dim must be positive, got {self.online_imgseq_dim}"
            )
        if text_stripped_prob is not None:
            text_stripped_prob = float(text_stripped_prob)
            if text_stripped_prob < 0.0 or text_stripped_prob > 1.0:
                raise ValueError(
                    f"text_stripped_prob must be in [0, 1], got {text_stripped_prob}"
                )
        self.text_stripped_prob = text_stripped_prob
        self.consistent_text_per_source = bool(consistent_text_per_source)
        self.epoch_sample_rate = float(epoch_sample_rate)
        if not 0.0 < self.epoch_sample_rate <= 1.0:
            raise ValueError(
                "epoch_sample_rate must be in (0, 1], "
                f"got {self.epoch_sample_rate}"
            )
        self.force_no_text = bool(force_no_text)
        self.mask_scene_for_nonzero_window_start = bool(
            mask_scene_for_nonzero_window_start
        )
        self.drop_last_materialized_window = bool(
            drop_last_materialized_window
        )
        self.coordinate_text_mode = str(coordinate_text_mode)
        if self.coordinate_text_mode not in {
            "off",
            "semantic_plus_coord_token",
            "aligned_coord_text",
            "interleaved_3state",
        }:
            raise ValueError(
                "coordinate_text_mode must be 'off', 'semantic_plus_coord_token', "
                "'aligned_coord_text', or 'interleaved_3state', "
                f"got {self.coordinate_text_mode!r}"
            )
        self.coordinate_sidecar_root = (
            Path(coordinate_sidecar_root).expanduser()
            if coordinate_sidecar_root is not None
            else None
        )
        self.coordinate_sidecar_missing_policy = str(
            coordinate_sidecar_missing_policy
        )
        self.coordinate_store = None
        if self.coordinate_sidecar_root is not None:
            self.coordinate_store = SlidingCoordinateStore(
                self.coordinate_sidecar_root,
                self.dataset_name,
                self.package_split,
                missing_policy=self.coordinate_sidecar_missing_policy,
            )
        self.coordinate_text_sidecar_root = (
            Path(coordinate_text_sidecar_root).expanduser()
            if coordinate_text_sidecar_root is not None
            else None
        )
        self.coordinate_text_sidecar_missing_policy = str(
            coordinate_text_sidecar_missing_policy
        )
        self.coordinate_text_store = None
        if self.coordinate_text_sidecar_root is not None:
            if self.coordinate_text_mode == "interleaved_3state":
                self.coordinate_text_store = SlidingInterleavedPromptStore(
                    self.coordinate_text_sidecar_root,
                    self.dataset_name,
                    self.package_split,
                    missing_policy=self.coordinate_text_sidecar_missing_policy,
                )
            else:
                self.coordinate_text_store = SlidingCoordinateTextStore(
                    self.coordinate_text_sidecar_root,
                    self.dataset_name,
                    self.package_split,
                    missing_policy=self.coordinate_text_sidecar_missing_policy,
                )
        if self.coordinate_text_mode in {"aligned_coord_text", "interleaved_3state"} and (
            self.coordinate_store is None or self.coordinate_text_store is None
        ):
            raise ValueError(
                f"{self.coordinate_text_mode} requires both coordinate_sidecar_root and "
                "coordinate_text_sidecar_root"
            )
        self.defer_coordinate_window_attach = bool(defer_coordinate_window_attach)
        self.horizontal_flip_augmentation = RandomHorizontalFlipHandSample(
            horizontal_flip_augmentation
        )

        self.files = list(_package_files_cached(str(self.data_dir)))
        if self.drop_last_materialized_window:
            self.files = self._without_last_materialized_windows(self.files)
        source_lengths = None
        if self.sequence_length_manifest is not None:
            source_lengths = read_manifest_lengths(
                self.sequence_length_manifest,
                self.files,
            )
        elif self.min_frames is not None:
            source_lengths = [read_sample_length(path) for path in self.files]
        if source_lengths is not None and self.min_frames is not None:
            original_count = len(self.files)
            kept = [
                (path, length)
                for path, length in zip(self.files, source_lengths, strict=True)
                if length >= self.min_frames
            ]
            self.files = [path for path, _ in kept]
            source_lengths = [length for _, length in kept]
            if os.environ.get("RANK", "0") == "0":
                print(
                    f"[dataset-filter] dataset={self.dataset_name} "
                    f"min_frames={self.min_frames} kept={len(self.files)} "
                    f"dropped={original_count - len(self.files)}",
                    flush=True,
                )
        if source_lengths is not None:
            self._cached_sequence_lengths = source_lengths
        if not self.files:
            threshold = (
                ""
                if self.min_frames is None
                else f" after applying min_frames={self.min_frames}"
            )
            raise RuntimeError(
                f"No .h5 or .pt files found in {self.data_dir}{threshold}"
            )

        # Pre-assembled data already contains f_imgseq and text_embeds
        # No external indices needed
        self.hamer_index = {}
        self.text_index = {}
        self.external_imgseq_index = (
            build_external_imgseq_index(
                self.dataset_name,
                self.external_imgseq_root,
                self.package_split,
            )
            if self.external_imgseq_root is not None
            else {}
        )
        self.external_scene_index = (
            build_external_scene_index(
                self.dataset_name,
                self.external_scene_root,
                self.package_split,
            )
            if self.external_scene_root is not None
            else {}
        )
        self.visual_condition_choices = self._build_visual_condition_choices(
            visual_condition
        )

    @staticmethod
    def _without_last_materialized_windows(files: list[Path]) -> list[Path]:
        """Drop the highest-index window per sequence, preserving singletons."""
        grouped: dict[str, list[tuple[int, int, int, Path]]] = {}
        for path in files:
            match = MATERIALIZED_WINDOW_FILENAME_PATTERN.match(path.stem)
            if match is None:
                continue
            grouped.setdefault(match.group("base"), []).append(
                (
                    int(match.group("window")),
                    int(match.group("start")),
                    int(match.group("end")),
                    path,
                )
            )

        excluded: set[Path] = set()
        for windows in grouped.values():
            if len(windows) > 1:
                excluded.add(max(windows, key=lambda item: item[:3])[3])
        return [path for path in files if path not in excluded]

    def _build_visual_condition_choices(
        self,
        config: dict[str, Any] | None,
    ) -> tuple[VisualConditionChoice, ...]:
        if config is None:
            return ()
        if not isinstance(config, dict):
            raise TypeError(
                f"visual_condition must be a mapping, got {type(config)!r}"
            )
        sampling = str(config.get("sampling", "per_sample"))
        if sampling != "per_sample":
            raise ValueError(
                "Only visual_condition.sampling=per_sample is supported, "
                f"got {sampling!r}"
            )
        raw_choices = config.get("choices")
        if not isinstance(raw_choices, list) or not raw_choices:
            raise ValueError(
                "visual_condition.choices must be a non-empty list"
            )

        choices: list[VisualConditionChoice] = []
        seen_names: set[str] = set()
        total_probability = 0.0
        for raw_choice in raw_choices:
            if not isinstance(raw_choice, dict):
                raise TypeError(
                    "Each visual_condition choice must be a mapping, "
                    f"got {type(raw_choice)!r}"
                )
            name = str(raw_choice.get("name", "")).strip()
            if not name:
                raise ValueError("Each visual_condition choice needs a name")
            if name in seen_names:
                raise ValueError(f"Duplicate visual_condition choice name={name!r}")
            seen_names.add(name)

            source_type = str(
                raw_choice.get("type", raw_choice.get("source_type", ""))
            ).strip()
            if source_type not in {"primary", "sidecar"}:
                raise ValueError(
                    f"visual_condition choice {name!r} type must be "
                    f"'primary' or 'sidecar', got {source_type!r}"
                )
            probability = float(raw_choice.get("probability", -1.0))
            if not 0.0 < probability <= 1.0:
                raise ValueError(
                    f"visual_condition choice {name!r} probability must be "
                    f"in (0, 1], got {probability}"
                )
            total_probability += probability

            external_root = None
            external_required = bool(
                raw_choice.get("required", self.external_imgseq_required)
            )
            external_index = None
            kp2d_root = None
            kp2d_index = None
            if source_type == "sidecar":
                root_value = raw_choice.get("root", self.external_imgseq_root)
                if root_value is None:
                    raise ValueError(
                        f"visual_condition sidecar choice {name!r} needs root, "
                        "or the source must configure external_imgseq_root"
                    )
                external_root = Path(root_value).expanduser()
                if (
                    self.external_imgseq_root is not None
                    and external_root.resolve()
                    == self.external_imgseq_root.resolve()
                ):
                    external_index = self.external_imgseq_index
                else:
                    external_index = build_external_imgseq_index(
                        self.dataset_name,
                        external_root,
                        self.package_split,
                    )
                if raw_choice.get("kp2d_root") is not None:
                    kp2d_root = Path(raw_choice["kp2d_root"]).expanduser()
                    kp2d_index = build_external_imgseq_index(
                        self.dataset_name, kp2d_root, self.package_split,
                    )
            elif raw_choice.get("kp2d_root") is not None:
                raise ValueError("kp2d_root requires a sidecar visual condition")

            raw_bbx_scale = raw_choice.get("bbx_scale_factor")
            bbx_scale_factor = None
            if raw_bbx_scale is not None:
                bbx_scale_factor = float(raw_bbx_scale)
                if not (bbx_scale_factor > 0.0 and torch.isfinite(torch.tensor(bbx_scale_factor))):
                    raise ValueError(
                        f"visual_condition choice {name!r} bbx_scale_factor must be positive finite, "
                        f"got {raw_bbx_scale!r}"
                    )

            choices.append(
                VisualConditionChoice(
                    name=name,
                    source_type=source_type,
                    probability=probability,
                    external_root=external_root,
                    external_required=external_required,
                    external_index=external_index,
                    kp2d_root=kp2d_root,
                    kp2d_index=kp2d_index,
                    bbx_scale_factor=bbx_scale_factor,
                )
            )

        if abs(total_probability - 1.0) > 1e-6:
            raise ValueError(
                "visual_condition choice probabilities must sum to 1.0, "
                f"got {total_probability}"
            )
        return tuple(choices)

    def _select_visual_condition_choice(self) -> VisualConditionChoice:
        if not self.visual_condition_choices:
            raise RuntimeError("No visual_condition choices are configured")
        if len(self.visual_condition_choices) == 1:
            return self.visual_condition_choices[0]

        draw = float(torch.rand(()).item())
        cumulative = 0.0
        for choice in self.visual_condition_choices:
            cumulative += choice.probability
            if draw < cumulative:
                return choice
        return self.visual_condition_choices[-1]

    def _attach_online_image_paths(
        self,
        sample: dict[str, Any],
        sample_path: Path,
        *,
        window_bounds: tuple[int, int, int] | None = None,
    ) -> bool:
        # Offline datasets consume their cached f_imgseq and do not need image
        # paths.  Some legacy HDF5 packages store image_paths as a JSON string
        # attribute; drop that online-only field so later downsampling/windowing
        # cannot reject an otherwise valid cached-feature sample.
        online_image_paths_enabled = bool(
            getattr(
                self,
                "online_image_paths_enabled",
                getattr(self, "online_hamer_enabled", False)
                or getattr(self, "online_da3_enabled", False)
                or getattr(self, "online_full_image_enabled", False),
            )
        )
        if not online_image_paths_enabled:
            sample.pop("image_paths", None)
            return False

        expected_full_len = int(window_bounds[2]) if window_bounds is not None else int(sample["length"])
        w_start = int(window_bounds[0]) if window_bounds is not None else None
        w_end = int(window_bounds[1]) if window_bounds is not None else None

        meta = sample.get("meta", {})
        dataset_dir = str(
            sample.get(
                "dataset_id",
                meta.get("dataset_id", self.dataset_name)
                if isinstance(meta, dict)
                else self.dataset_name,
            )
        ).lower()
        prefer_ego_img_paths = dataset_dir in getattr(
            self,
            "prefer_ego_img_paths_for",
            (),
        )

        cache_source_root = getattr(
            self, "full_image_cache_source_root", None
        )
        cache_root = getattr(self, "full_image_cache_root", None)
        cache_manifest = None
        if cache_source_root is not None and cache_root is not None:
            try:
                source_relative_dir = self.data_dir.relative_to(
                    cache_source_root
                )
            except ValueError:
                source_relative_dir = None
            if source_relative_dir is not None:
                cache_manifest = (
                    cache_root
                    / "manifests"
                    / source_relative_dir
                    / sample_path.name
                )
                if cache_manifest.is_file():
                    import h5py
                    import numpy as np

                    with h5py.File(cache_manifest, "r") as h5_file:
                        status = _decode_h5_text_value(
                            h5_file.attrs.get("status", "")
                        )
                        if status != "complete":
                            raise RuntimeError(
                                f"Incomplete full-image cache manifest: {cache_manifest}"
                            )
                        if "image_paths" not in h5_file:
                            raise KeyError(
                                f"Full-image cache manifest has no image_paths: "
                                f"{cache_manifest}"
                            )
                        raw_paths_ds = h5_file["image_paths"]
                        raw_sizes_ds = h5_file["source_image_sizes"]
                        if (
                            int(raw_paths_ds.shape[0]) != expected_full_len
                            or tuple(raw_sizes_ds.shape) != (expected_full_len, 2)
                        ):
                            raise ValueError(
                                "Full-image cache length mismatch for "
                                f"{sample_path}: paths={int(raw_paths_ds.shape[0])}, "
                                f"sizes={tuple(raw_sizes_ds.shape)}, length={expected_full_len}"
                            )
                        if w_start is not None and w_end is not None:
                            cached_paths = [
                                str(_decode_h5_text_value(value))
                                for value in raw_paths_ds[w_start:w_end]
                            ]
                            source_sizes = np.asarray(
                                raw_sizes_ds[w_start:w_end], dtype=np.float32
                            )
                        else:
                            cached_paths = [
                                str(_decode_h5_text_value(value))
                                for value in raw_paths_ds[...]
                            ]
                            source_sizes = np.asarray(
                                raw_sizes_ds[...], dtype=np.float32
                            )
                    sample["image_paths"] = cached_paths
                    sample["fullimg_source_image_sizes"] = torch.from_numpy(
                        source_sizes
                    )
                    sample["full_image_cache_manifest"] = str(cache_manifest)
                    sample["online_hamer_dataset"] = dataset_dir
                    sample["online_hamer_ego_h5"] = str(sample_path)
                    return True
                if getattr(self, "full_image_cache_required", False):
                    raise FileNotFoundError(
                        f"Missing required full-image cache manifest for "
                        f"{sample_path}: expected {cache_manifest}"
                    )

        # V6 normally embeds the aligned path list directly. Some packages were
        # built against raw-image mounts that are no longer available, while
        # their ego_img indices point at complete relocatable RGB caches. Allow
        # selected datasets to prefer that index without changing other sources.
        embedded_paths = sample.get("image_paths")
        if embedded_paths is None and isinstance(meta, dict):
            embedded_paths = meta.get("img_paths")
        if embedded_paths is not None and not prefer_ego_img_paths:
            embedded_paths = _decode_h5_text_value(embedded_paths)
            if isinstance(embedded_paths, str):
                try:
                    embedded_paths = json.loads(embedded_paths)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "Embedded image_paths string must contain a JSON list "
                        f"in {sample_path}"
                    ) from exc
            if not isinstance(embedded_paths, (list, tuple)):
                raise TypeError(
                    f"Embedded image_paths must be a list, got {type(embedded_paths)!r} "
                    f"in {sample_path}"
                )
            image_paths = [str(_decode_h5_text_value(path)) for path in embedded_paths]
            seq_len = expected_full_len
            if len(image_paths) != seq_len:
                def metadata_int(name: str) -> int | None:
                    value = sample.get(name)
                    if value is None and isinstance(meta, dict):
                        value = meta.get(name)
                    return int(value) if value is not None else None

                source_length = metadata_int("source_length")
                window_start = metadata_int("window_start")
                window_end = metadata_int("window_end")
                can_slice_materialized_window = (
                    source_length == len(image_paths)
                    and window_start is not None
                    and window_end is not None
                    and 0 <= window_start < window_end <= len(image_paths)
                    and window_end - window_start == seq_len
                )
                if not can_slice_materialized_window:
                    raise ValueError(
                        f"Embedded image_paths length={len(image_paths)} does not match "
                        f"sequence length={seq_len} in {sample_path}; "
                        f"source_length={source_length}, "
                        f"window=[{window_start}, {window_end})"
                    )
                image_paths = image_paths[window_start:window_end]
            if w_start is not None and w_end is not None:
                image_paths = list(image_paths[w_start:w_end])
            sample["image_paths"] = image_paths
            sample["online_hamer_dataset"] = dataset_dir
            sample["online_hamer_ego_h5"] = str(
                sample.get("v6_source_h5", sample_path)
            )
            return True

        if self.ego_img_root is None and self.direct_rgb_root is None:
            return False
        saved_length = sample.get("length")
        if window_bounds is not None:
            sample["length"] = expected_full_len
        try:
            image_paths, dataset_dir, ego_h5_path = resolve_sample_image_paths(
                sample_path=sample_path,
                sample=sample,
                data_dir=self.data_dir,
                ego_img_root=self.ego_img_root,
                direct_rgb_root=self.direct_rgb_root,
                egodex_train_video_root=self.egodex_train_video_root,
                egodex_test_video_root=self.egodex_test_video_root,
            )
        except (FileNotFoundError, KeyError, ValueError, IndexError, RuntimeError) as exc:
            if window_bounds is not None:
                sample["length"] = saved_length
            if self.mark_missing_image_paths_in_mask:
                seq_len = int(sample["length"])
                sample["image_paths"] = [""] * seq_len
                sample.setdefault("mask", {})["has_img_mask"] = torch.zeros(
                    seq_len,
                    dtype=torch.bool,
                )
                sample["online_image_paths_missing_reason"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                sample["online_hamer_dataset"] = dataset_dir
                sample["online_hamer_ego_h5"] = ""
                return True
            if self.online_image_paths_required:
                raise
            return False
        if window_bounds is not None:
            sample["length"] = saved_length
            if len(image_paths) != expected_full_len:
                raise ValueError(
                    "Sliding-window image paths are not aligned with the base sequence: "
                    f"expected={expected_full_len}, got={len(image_paths)}"
                )
            image_paths = list(image_paths[w_start:w_end])

        sample["image_paths"] = image_paths
        sample["online_hamer_dataset"] = dataset_dir
        sample["online_hamer_ego_h5"] = str(ego_h5_path)
        return True

    def _initialize_online_hamer_placeholder(self, sample: dict[str, Any]) -> None:
        """Create the transient visual tensor expected by the model pipeline."""
        seq_len = int(sample["length"])
        sample["f_imgseq"] = torch.zeros(
            seq_len,
            2,
            self.online_imgseq_dim,
            dtype=torch.float32,
        )
        sample.setdefault("mask", {})["has_f_imgseq_mask"] = torch.zeros(
            seq_len,
            2,
            dtype=torch.bool,
        )

    def configure_random_tail_epoch_sampling(
        self,
        source_lengths: list[int],
        *,
        stride_frames: int,
        max_samples_per_sequence: int | None = None,
    ) -> None:
        """Expand files into balanced virtual start-range slots for each epoch."""
        if not self.random_tail_before_downsample:
            raise ValueError(
                "Random-tail epoch sampling requires "
                "random_tail_before_downsample=True"
            )
        if self.max_frames is None:
            raise ValueError(
                "Random-tail epoch sampling requires a finite max_frames"
            )
        stride_frames = int(stride_frames)
        if stride_frames < 1:
            raise ValueError(
                f"stride_frames must be >= 1, got {stride_frames}"
            )
        if max_samples_per_sequence is not None:
            max_samples_per_sequence = int(max_samples_per_sequence)
            if max_samples_per_sequence < 1:
                raise ValueError(
                    "max_samples_per_sequence must be >= 1 when set, "
                    f"got {max_samples_per_sequence}"
                )
        if len(source_lengths) != len(self.files):
            raise ValueError(
                "source_lengths must align with source files: "
                f"files={len(self.files)}, lengths={len(source_lengths)}"
            )

        slots: list[RandomTailEpochSlot] = []
        effective_lengths: list[int] = []
        for file_index, raw_length in enumerate(source_lengths):
            source_length = int(raw_length)
            if source_length < 1:
                raise ValueError(
                    f"Sequence length must be positive, got {source_length} "
                    f"for {self.files[file_index]}"
                )

            max_start = max(0, source_length - self.max_frames)
            num_slots = (max_start + stride_frames - 1) // stride_frames + 1
            if max_samples_per_sequence is not None:
                num_slots = min(num_slots, max_samples_per_sequence)

            # Partition every legal integer start in [0, max_start] into
            # contiguous, non-overlapping bins. Each virtual sample draws from
            # one bin, so all start regions are represented once per epoch.
            num_start_positions = max_start + 1
            for slot_index in range(num_slots):
                start_min = slot_index * num_start_positions // num_slots
                start_max = (
                    (slot_index + 1) * num_start_positions // num_slots - 1
                )
                slots.append(
                    RandomTailEpochSlot(
                        file_index=file_index,
                        source_length=source_length,
                        start_min=start_min,
                        start_max=start_max,
                        slot_index=slot_index,
                        num_slots=num_slots,
                    )
                )
                effective_lengths.append(
                    min(source_length, self.max_frames)
                )

        self.random_tail_epoch_slots = tuple(slots)
        self.random_tail_source_lengths = tuple(int(x) for x in source_lengths)
        # Length-bucket samplers consume this list and therefore see the same
        # virtual index space as __len__/__getitem__.
        self._cached_sequence_lengths = effective_lengths

    def __len__(self) -> int:
        slots = getattr(self, "random_tail_epoch_slots", None)
        if slots is not None:
            return len(slots)
        return len(self.files)

    def _attach_hamer_features(self, sample: dict[str, Any], key: str) -> None:
        hamer_path = self.hamer_index.get(key)
        if hamer_path is None:
            raise KeyError(f"Missing HaMeR feature for key={key} in dataset={self.dataset_name}")
            return

        hamer_data = load_pt(hamer_path)
        f_imgseq = hamer_data["f_imgseq"]
        if not torch.is_tensor(f_imgseq) or f_imgseq.ndim != 3:
            raise RuntimeError(f"Unexpected f_imgseq shape in {hamer_path}: {type(f_imgseq)}")

        seq_len = int(sample["length"])
        if f_imgseq.shape[0] != seq_len:
            raise RuntimeError(
                f"Length mismatch for key={key}: package={seq_len}, hamer={f_imgseq.shape[0]}"
            )

        sample["f_imgseq"] = f_imgseq
        sample["hamer_meta"] = hamer_data.get("hamer_meta", hamer_data.get("meta", {}))

    def _attach_external_imgseq_features(
        self,
        sample: dict[str, Any],
        key: str,
        *,
        external_index: dict[str, Path] | None = None,
        external_root: Path | None = None,
        external_required: bool | None = None,
        require_bbox: bool = False,
        window_bounds: tuple[int, int, int] | None = None,
        bbx_scale_factor: float | None = None,
    ) -> bool:
        index = (
            self.external_imgseq_index
            if external_index is None
            else external_index
        )
        root = (
            self.external_imgseq_root
            if external_root is None
            else external_root
        )
        required = (
            self.external_imgseq_required
            if external_required is None
            else bool(external_required)
        )
        if not index:
            return False

        key_candidates = external_imgseq_key_candidates(sample, key)

        imgseq_path = None
        for candidate_key in key_candidates:
            imgseq_path = index.get(candidate_key)
            if imgseq_path is not None:
                break
        if imgseq_path is None:
            if required:
                raise KeyError(
                    f"Missing external f_imgseq for keys={key_candidates} in dataset={self.dataset_name} "
                    f"under {root}"
                )
            return False

        seq_len = int(sample["length"])

        def _resolve_sidecar_bounds(ext_len: int) -> tuple[int, int]:
            if window_bounds is not None:
                w_start, w_end, w_source_len = window_bounds
                if ext_len == w_source_len:
                    return w_start, w_end
                base_start, _ = external_sidecar_window_bounds(
                    sample,
                    external_length=ext_len,
                    sample_length=w_source_len,
                    key=key,
                    path=imgseq_path,
                )
                return base_start + w_start, base_start + w_end
            return external_sidecar_window_bounds(
                sample,
                external_length=ext_len,
                sample_length=seq_len,
                key=key,
                path=imgseq_path,
            )

        imgseq_data = load_external_visual_sidecar(
            imgseq_path,
            slice_bounds_fn=_resolve_sidecar_bounds,
        )
        f_imgseq = imgseq_data.get("f_imgseq")
        if not torch.is_tensor(f_imgseq) or f_imgseq.ndim != 3 or tuple(f_imgseq.shape[1:]) != (2, 1024):
            raise RuntimeError(
                f"Unexpected external f_imgseq shape in {imgseq_path}: "
                f"{type(f_imgseq)} {getattr(f_imgseq, 'shape', None)}"
            )

        external_length = int(f_imgseq.shape[0])
        if external_length != seq_len:
            start, end = _resolve_sidecar_bounds(external_length)
            if start != 0 or end != external_length:
                imgseq_data = slice_external_visual_sidecar(
                    imgseq_data,
                    start,
                    end,
                    external_length,
                )
                f_imgseq = imgseq_data["f_imgseq"]

        f_imgseq = f_imgseq.detach().cpu().to(dtype=torch.float32)
        sample["f_imgseq"] = f_imgseq
        sample["hawor_meta"] = imgseq_data.get("hawor_meta", {})
        sample["external_imgseq_path"] = str(imgseq_path)

        feature_mask = torch.isfinite(f_imgseq).all(dim=-1) & (f_imgseq.abs().sum(dim=-1) > 0)
        mask = sample.setdefault("mask", {})
        external_mask = imgseq_data.get("mask", {})
        if not isinstance(external_mask, dict):
            external_mask = {}

        def external_hand_mask(name: str) -> torch.Tensor | None:
            value = external_mask.get(name, imgseq_data.get(name))
            if value is None:
                return None
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            value = value.detach().cpu().to(dtype=torch.bool)
            if tuple(value.shape) != (seq_len, 2):
                raise RuntimeError(
                    f"Unexpected external {name} shape in {imgseq_path}: "
                    f"{tuple(value.shape)}, expected {(seq_len, 2)}"
                )
            return value

        external_bbx = imgseq_data.get("bbx_xys")
        bbox_mask = None
        if require_bbox and external_bbx is None:
            raise RuntimeError(
                "Atomic visual-condition sidecar is missing bbx_xys: "
                f"{imgseq_path}"
            )
        if external_bbx is not None:
            preserve_reference_visual_condition(sample)
            if not torch.is_tensor(external_bbx):
                external_bbx = torch.as_tensor(external_bbx)
            if external_bbx.ndim != 3 or tuple(external_bbx.shape) != (seq_len, 2, 3):
                raise RuntimeError(
                    f"Unexpected external bbx_xys shape in {imgseq_path}: "
                    f"{tuple(external_bbx.shape)}, expected {(seq_len, 2, 3)}"
                )
            external_bbx = external_bbx.detach().cpu().to(dtype=torch.float32)
            if not bool(torch.isfinite(external_bbx).all()):
                raise RuntimeError(f"External bbx_xys contains non-finite values: {imgseq_path}")
            normalize_v6_1p5x = bool(
                getattr(self, "normalize_sidecar_bbx_to_v6_1p5x", False)
            )
            applied_bbx_scale = resolve_sidecar_bbx_scale_to_v6_1p5x(
                imgseq_data,
                explicit_scale_factor=bbx_scale_factor,
                normalize_to_v6_1p5x=normalize_v6_1p5x,
                path=imgseq_path,
            )
            if abs(applied_bbx_scale - 1.0) > 1e-6:
                external_bbx = scale_valid_bbx_xys_size(external_bbx, applied_bbx_scale)
            if normalize_v6_1p5x or bbx_scale_factor is not None:
                sample["bbx_xys_v6_1p5x_normalized"] = True
                sample["sidecar_bbx_applied_scale"] = float(applied_bbx_scale)
            bbox_mask = external_bbx[..., 2] > 0
            provided_bbox_mask = external_hand_mask("has_bbx_mask")
            if require_bbox and provided_bbox_mask is None:
                raise RuntimeError(
                    "Atomic visual-condition sidecar is missing "
                    f"mask/has_bbx_mask: {imgseq_path}"
                )
            if provided_bbox_mask is not None:
                bbox_mask = bbox_mask & provided_bbox_mask
            sample["bbx_xys"] = external_bbx
            mask["has_bbx_mask"] = bbox_mask.to(dtype=torch.bool)

        provided_feature_mask = external_hand_mask("has_f_imgseq_mask")
        if require_bbox and provided_feature_mask is None:
            raise RuntimeError(
                "Atomic visual-condition sidecar is missing "
                f"mask/has_f_imgseq_mask: {imgseq_path}"
            )
        if provided_feature_mask is not None:
            feature_mask = feature_mask & provided_feature_mask
        else:
            # Backward compatibility for older feature-only sidecars.
            existing_mask = mask.get("has_f_imgseq_mask")
            if torch.is_tensor(existing_mask) and tuple(existing_mask.shape) == tuple(feature_mask.shape):
                feature_mask = feature_mask & existing_mask.to(dtype=torch.bool)
        if bbox_mask is not None:
            feature_mask = feature_mask & bbox_mask
        hand_valid_mask = mask.get("hand_valid_mask")
        if torch.is_tensor(hand_valid_mask) and tuple(hand_valid_mask.shape) == tuple(feature_mask.shape):
            feature_mask = feature_mask & hand_valid_mask.to(dtype=torch.bool)
        mask["has_f_imgseq_mask"] = feature_mask.to(dtype=torch.bool)
        return True

    def _attach_external_scene(
        self,
        sample: dict[str, Any],
        key: str,
        *,
        window_bounds: tuple[int, int, int] | None = None,
    ) -> bool:
        key_candidates = external_imgseq_key_candidates(sample, key)
        scene_path = next(
            (
                self.external_scene_index[candidate]
                for candidate in key_candidates
                if candidate in self.external_scene_index
            ),
            None,
        )
        seq_len = int(sample["length"])
        expected_full_len = int(window_bounds[2]) if window_bounds is not None else seq_len
        if scene_path is None:
            if self.external_scene_required:
                raise KeyError(
                    f"Missing external scene for keys={key_candidates} in "
                    f"dataset={self.dataset_name} under {self.external_scene_root}"
                )
            sample.setdefault("condition_mask", {})["has_scene_mask"] = (
                torch.zeros(seq_len, dtype=torch.bool)
            )
            return False

        scene = load_external_scene_sidecar(scene_path)
        external_length = int(scene.get("length", -1))
        if external_length != expected_full_len:
            raise RuntimeError(
                f"External scene length mismatch for key={key}: "
                f"package={expected_full_len}, sidecar={external_length}, path={scene_path}"
            )
        scene_mask = scene.get("has_scene_mask")
        if not torch.is_tensor(scene_mask):
            scene_mask = torch.ones(expected_full_len, dtype=torch.bool)
        if tuple(scene_mask.shape) != (expected_full_len,):
            raise RuntimeError(
                f"Invalid external has_scene_mask shape in {scene_path}: "
                f"{tuple(scene_mask.shape)}"
            )
        if window_bounds is not None:
            scene_mask = scene_mask[window_bounds[0] : window_bounds[1]].contiguous()
        sample["first_img"] = scene["first_img"]
        sample["xyzmap"] = scene["xyzmap"]
        sample["K_depth"] = scene["K_depth"]
        sample.setdefault("condition_mask", {})["has_scene_mask"] = (
            scene_mask.to(dtype=torch.bool)
        )
        sample["external_scene_h5"] = str(scene_path)
        return True

    def _apply_visual_condition_choice(
        self,
        sample: dict[str, Any],
        key: str,
        *,
        window_bounds: tuple[int, int, int] | None = None,
    ) -> VisualConditionChoice:
        choice = self._select_visual_condition_choice()
        if choice.source_type == "sidecar":
            attached = self._attach_external_imgseq_features(
                sample,
                key,
                external_index=choice.external_index,
                external_root=choice.external_root,
                external_required=choice.external_required,
                require_bbox=True,
                window_bounds=window_bounds,
                bbx_scale_factor=choice.bbx_scale_factor,
            )
            if not attached:
                raise RuntimeError(
                    f"visual_condition sidecar choice {choice.name!r} could not "
                    f"be attached for key={key}"
                )
            if choice.kp2d_index is not None:
                candidates = external_imgseq_key_candidates(sample, key)
                kp2d_path = next(
                    (choice.kp2d_index[candidate] for candidate in candidates
                     if candidate in choice.kp2d_index),
                    None,
                )
                if kp2d_path is None:
                    raise KeyError(
                        f"Missing HaMeR kp2d for keys={candidates} under {choice.kp2d_root}"
                    )
                import h5py
                with h5py.File(kp2d_path, "r") as h5_file:
                    if str(h5_file.attrs.get("status", "")) != "complete":
                        raise RuntimeError(f"Incomplete HaMeR kp2d sidecar: {kp2d_path}")
                    if str(h5_file.attrs.get("kp2d_source", "")) != "hamer_pred_keypoints_2d":
                        raise RuntimeError(
                            f"Expected native HaMeR pred_keypoints_2d sidecar: {kp2d_path}"
                        )
                    visual_path = Path(str(h5_file.attrs["source_visual_h5"])).resolve()
                    if visual_path != Path(sample["external_imgseq_path"]).resolve():
                        raise RuntimeError(
                            f"HaMeR kp2d/visual sidecar mismatch: {kp2d_path} / "
                            f"{sample['external_imgseq_path']}"
                        )
                    external_length = int(h5_file["kp2d"].shape[0])
                    if window_bounds is not None:
                        w_start, w_end, w_source_len = window_bounds
                        if external_length == w_source_len:
                            start, end = w_start, w_end
                        else:
                            base_start, _ = external_sidecar_window_bounds(
                                sample,
                                external_length=external_length,
                                sample_length=w_source_len,
                                key=key,
                                path=kp2d_path,
                            )
                            start, end = base_start + w_start, base_start + w_end
                    else:
                        start, end = external_sidecar_window_bounds(
                            sample,
                            external_length=external_length,
                            sample_length=int(sample["length"]),
                            key=key,
                            path=kp2d_path,
                        )
                    kp2d = torch.from_numpy(h5_file["kp2d"][start:end])
                if tuple(kp2d.shape) != (int(sample["length"]), 2, 21, 3):
                    raise ValueError(f"Unexpected HaMeR kp2d shape in {kp2d_path}: {tuple(kp2d.shape)}")
                sample["cond_kp2d"] = kp2d.float()
        sample["visual_condition_source"] = choice.name
        return choice

    def _attach_text(self, sample: dict[str, Any], key: str) -> None:
        text_row = self.text_index.get(key)
        if text_row is not None:
            sample["text_row"] = text_row

        caption, has_text = resolve_caption(text_row)
        mask = sample.setdefault("mask", {})
        sample["caption"] = caption
        sample["has_text"] = has_text
        mask["has_text"] = has_text

    @staticmethod
    def _ensure_text_fields(sample: dict[str, Any]) -> None:
        mask = sample.setdefault("mask", {})
        if "has_text" not in sample:
            caption = sample.get("caption")
            text_embed = sample.get("text_embed")
            sample["has_text"] = bool(
                (isinstance(caption, str) and caption.strip())
                or torch.is_tensor(text_embed)
            )
        if "caption" not in sample:
            sample["caption"] = ""
        mask["has_text"] = bool(sample["has_text"])

    @staticmethod
    def _ensure_coordinate_fields(sample: dict[str, Any]) -> None:
        state = str(sample.get("text_option_coord_state", UNKNOWN_COORD)).strip()
        caption_coord_ratio = parse_caption_coord_ratio(sample.get("caption"))
        has_coord = caption_coord_ratio.shape[0] > 0 and state != WITHOUT_COORD

        coord_candidates = []
        text_options = normalize_text_options(sample.get("text_options"))
        for text in text_options:
            parsed = parse_caption_coord_ratio(text)
            if parsed.numel() > 0:
                coord_candidates.append(parsed)
        if coord_candidates:
            coord_ratio = torch.cat(coord_candidates, dim=0)
            # Multiple text options often carry the same object coordinates.
            coord_ratio = torch.unique(coord_ratio, dim=0)
        else:
            coord_ratio = caption_coord_ratio

        sample["coord_ratio"] = coord_ratio
        sample["coord_mask"] = torch.ones(coord_ratio.shape[0], dtype=torch.bool)
        sample["has_coord"] = bool(has_coord)

    @staticmethod
    def _force_no_text_fields(sample: dict[str, Any]) -> None:
        mask = sample.setdefault("mask", {})
        sample["caption"] = ""
        sample["has_text"] = False
        mask["has_text"] = False
        text_embed = sample.get("text_embed")
        if torch.is_tensor(text_embed):
            sample["text_embed"] = torch.zeros_like(text_embed)

    @staticmethod
    def _ensure_joint_valid_mask(sample: dict[str, Any]) -> None:
        joint_confidence = sample.get("joint_confidence")
        if not torch.is_tensor(joint_confidence):
            return

        mask = sample.setdefault("mask", {})
        joint_valid_mask = joint_confidence >= JOINT_CONFIDENCE_THRESHOLD
        existing_joint_mask = mask.get("joint_valid_mask")
        if torch.is_tensor(existing_joint_mask) and existing_joint_mask.shape == joint_valid_mask.shape:
            joint_valid_mask = joint_valid_mask & existing_joint_mask.to(dtype=torch.bool)

        hand_valid_mask = mask.get("hand_valid_mask")
        if (
            torch.is_tensor(hand_valid_mask)
            and hand_valid_mask.ndim == 2
            and hand_valid_mask.shape == joint_valid_mask.shape[:2]
        ):
            joint_valid_mask = joint_valid_mask & hand_valid_mask.to(dtype=torch.bool)[..., None]

        mask["joint_valid_mask"] = joint_valid_mask.to(dtype=torch.bool)

    @staticmethod
    def _normalize_bbx_mask(sample: dict[str, Any]) -> None:
        bbx_xys = sample.get("bbx_xys")
        if (
            not torch.is_tensor(bbx_xys)
            or bbx_xys.ndim != 3
            or tuple(bbx_xys.shape[1:]) != (2, 3)
        ):
            return
        seq_len = int(sample["length"])
        if int(bbx_xys.shape[0]) != seq_len:
            return

        bbox_mask = (
            torch.isfinite(bbx_xys).all(dim=-1)
            & (bbx_xys[..., 2] > 0)
        )
        mask = sample.setdefault("mask", {})
        existing_mask = mask.get("has_bbx_mask")
        if torch.is_tensor(existing_mask):
            existing_mask = existing_mask.to(dtype=torch.bool)
            if existing_mask.shape == (seq_len,):
                existing_mask = existing_mask[:, None].expand(seq_len, 2)
            elif existing_mask.shape == (seq_len, 1):
                existing_mask = existing_mask.expand(seq_len, 2)
            elif existing_mask.shape == (2, seq_len):
                existing_mask = existing_mask.transpose(0, 1)
            if existing_mask.shape == bbox_mask.shape:
                bbox_mask = bbox_mask & existing_mask

        hand_valid_mask = mask.get("hand_valid_mask")
        if torch.is_tensor(hand_valid_mask):
            hand_valid_mask = hand_valid_mask.to(dtype=torch.bool)
            if hand_valid_mask.shape == (2, seq_len):
                hand_valid_mask = hand_valid_mask.transpose(0, 1)
            if hand_valid_mask.shape == bbox_mask.shape:
                bbox_mask = bbox_mask & hand_valid_mask

        mask["has_bbx_mask"] = bbox_mask.to(dtype=torch.bool)

    @staticmethod
    def _normalize_f_imgseq_mask(sample: dict[str, Any]) -> None:
        f_imgseq = sample.get("f_imgseq")
        if not torch.is_tensor(f_imgseq) or f_imgseq.ndim != 3:
            return
        if f_imgseq.shape[1] != 2:
            return

        seq_len = int(sample["length"])
        if int(f_imgseq.shape[0]) != seq_len:
            return

        feature_mask = torch.isfinite(f_imgseq).all(dim=-1) & (f_imgseq.abs().sum(dim=-1) > 0)
        mask = sample.setdefault("mask", {})
        existing_mask = mask.get("has_f_imgseq_mask")
        if torch.is_tensor(existing_mask):
            existing_mask = existing_mask.to(dtype=torch.bool)
            if existing_mask.shape == (seq_len,):
                existing_mask = existing_mask[:, None].expand(seq_len, 2)
            elif existing_mask.shape == (seq_len, 1):
                existing_mask = existing_mask.expand(seq_len, 2)
            elif existing_mask.shape == (2, seq_len):
                existing_mask = existing_mask.transpose(0, 1)
            if existing_mask.shape == feature_mask.shape:
                feature_mask = feature_mask & existing_mask

        hand_valid_mask = mask.get("hand_valid_mask")
        if torch.is_tensor(hand_valid_mask):
            hand_valid_mask = hand_valid_mask.to(dtype=torch.bool)
            if hand_valid_mask.shape == (2, seq_len):
                hand_valid_mask = hand_valid_mask.transpose(0, 1)
            if hand_valid_mask.shape == feature_mask.shape:
                feature_mask = feature_mask & hand_valid_mask

        mask["has_f_imgseq_mask"] = feature_mask.to(dtype=torch.bool)

    def _select_assembled_text(self, sample: dict[str, Any]) -> None:
        text_embeds = sample.get("text_embeds")
        mask = sample.setdefault("mask", {})
        text_options = normalize_text_options(sample.get("text_options"))

        # Default fallback values
        sample["caption"] = ""
        sample["has_text"] = False
        sample["text_option_index"] = -1
        mask["has_text"] = False

        if not torch.is_tensor(text_embeds) or text_embeds.ndim != 3:
            # text_embeds invalid or missing - use zeros (77, 1024) = (max_text_len, text_dim)
            sample["text_embed"] = torch.zeros(77, 1024, dtype=torch.float32)
            return

        num_options = int(text_embeds.shape[0])
        if num_options <= 0:
            sample["caption"] = ""
            sample["has_text"] = False
            sample["text_embed"] = text_embeds.new_zeros(text_embeds.shape[1:])
            sample.pop("text_embeds", None)
            mask["has_text"] = False
            sample["text_option_index"] = -1
            return

        coordinate_text_mode = getattr(self, "coordinate_text_mode", "off")
        all_coord_states = normalize_text_option_coord_states(
            sample.get("text_option_coord_state"),
            expected_len=num_options,
        )
        if coordinate_text_mode in {"aligned_coord_text", "interleaved_3state"}:
            sample["_coordinate_text_all_states"] = list(all_coord_states)
            group_values = sample.get("text_option_group_id")
            if torch.is_tensor(group_values):
                group_values = group_values.detach().cpu().reshape(-1).tolist()
            elif group_values is not None:
                try:
                    group_values = list(group_values)
                except TypeError:
                    group_values = None
            sample["_coordinate_text_all_groups"] = group_values

        if self.package_split == "train" and num_options > 1:
            option_idx = self._sample_text_option_index(
                sample,
                num_options,
            )
        else:
            option_idx = 0

        # Coordinate sidecars carry the moving numeric condition separately.
        # Select the matching semantic (without_coord) caption/embedding so a
        # nonzero sliding window cannot retain the source-frame numbers in its
        # T5 conditioning.  Preserve the original caption group whenever the
        # package provides group IDs (Oak/TACO commonly have two variants per
        # group).
        if coordinate_text_mode == "semantic_plus_coord_token":
            coord_states = all_coord_states
            without_indices = [
                idx for idx, state in enumerate(coord_states)
                if state == WITHOUT_COORD
            ]
            if without_indices:
                group_values = sample.get("text_option_group_id")
                if torch.is_tensor(group_values):
                    group_values = group_values.detach().cpu().reshape(-1).tolist()
                elif group_values is not None:
                    try:
                        group_values = list(group_values)
                    except TypeError:
                        group_values = None
                if isinstance(group_values, list) and len(group_values) == num_options:
                    group = group_values[option_idx]
                    same_group = [
                        idx for idx in without_indices
                        if group_values[idx] == group
                    ]
                    if same_group:
                        without_indices = same_group
                option_idx = int(without_indices[0])

        sample["text_embed"] = text_embeds[option_idx]
        sample["caption"] = (
            str(text_options[option_idx])
            if option_idx < len(text_options)
            else ""
        )
        sample["has_text"] = True
        sample["text_option_index"] = option_idx
        coord_states = all_coord_states
        sample["text_option_coord_state"] = (
            coord_states[option_idx]
            if option_idx < len(coord_states)
            else UNKNOWN_COORD
        )
        if coordinate_text_mode not in {"aligned_coord_text", "interleaved_3state"}:
            sample.pop("text_embeds", None)
        mask["has_text"] = True

    def _sample_text_option_index(self, sample: dict[str, Any], num_options: int) -> int:
        generator = None
        if self.consistent_text_per_source:
            source_identity = sample.get("source_file") or sample.get("join_key")
            if source_identity is None:
                raise ValueError(
                    "consistent_text_per_source requires source_file or join_key"
                )
            digest = hashlib.sha256(str(source_identity).encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
            generator = torch.Generator()
            generator.manual_seed(seed)

        def random_index(size: int) -> int:
            return int(torch.randint(size, (), generator=generator).item())

        coord_states = normalize_text_option_coord_states(
            sample.get("text_option_coord_state"),
            expected_len=num_options,
        )
        if self.text_stripped_prob is None or not coord_states:
            return random_index(num_options)

        with_coord_indices = [
            idx for idx, state in enumerate(coord_states) if state == WITH_COORD
        ]
        without_coord_indices = [
            idx for idx, state in enumerate(coord_states) if state == WITHOUT_COORD
        ]
        if not with_coord_indices and not without_coord_indices:
            return random_index(num_options)

        use_stripped = bool(
            torch.rand((), generator=generator) < self.text_stripped_prob
        )
        candidates = without_coord_indices if use_stripped else with_coord_indices
        if not candidates:
            candidates = with_coord_indices if use_stripped else without_coord_indices
        if not candidates:
            return random_index(num_options)
        candidate_idx = random_index(len(candidates))
        return int(candidates[candidate_idx])

    @staticmethod
    def _uniform_indices_keep_first(length: int, max_frames: int) -> torch.Tensor:
        if length <= max_frames:
            return torch.arange(length, dtype=torch.long)
        if max_frames <= 1:
            return torch.zeros(1, dtype=torch.long)

        tail = torch.linspace(
            1,
            length - 1,
            steps=max_frames - 1,
            dtype=torch.float32,
        ).to(dtype=torch.long)
        return torch.cat([torch.zeros(1, dtype=torch.long), tail], dim=0)

    @classmethod
    def _random_tail_indices(
        cls,
        length: int,
        max_frames: int,
        start_bounds: tuple[int, int] | None = None,
    ) -> tuple[int, torch.Tensor]:
        """Pick a tail start, then uniformly sample that tail to max_frames."""
        if length <= max_frames:
            return 0, torch.arange(length, dtype=torch.long)

        # Keep at least max_frames real frames after the sampled start. The
        # upper bound is inclusive, so the latest choice is an exact window.
        max_start = length - max_frames
        if start_bounds is None:
            start_min, start_max = 0, max_start
        else:
            start_min, start_max = (int(x) for x in start_bounds)
            if not 0 <= start_min <= start_max <= max_start:
                raise ValueError(
                    "Random-tail start bounds must satisfy "
                    f"0 <= min <= max <= {max_start}, got "
                    f"({start_min}, {start_max})"
                )
        start = start_min + int(
            torch.randint(start_max - start_min + 1, ()).item()
        )
        relative_indices = cls._uniform_indices_keep_first(
            length - start,
            max_frames,
        )
        return start, relative_indices + start

    @staticmethod
    def _index_sequence_tensor(value, frame_indices: torch.Tensor, original_length: int):
        if not torch.is_tensor(value) or value.ndim == 0:
            return value
        if int(value.shape[0]) != original_length:
            return value
        return value.index_select(0, frame_indices)

    @staticmethod
    def _recompute_camera_motion(sample: dict[str, Any]) -> None:
        T_w2c = sample.get("T_w2c")
        if not torch.is_tensor(T_w2c):
            return

        seq_len = int(T_w2c.shape[0])
        if seq_len <= 1:
            sample["cam_angvel"] = T_w2c.new_tensor(
                [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]],
                dtype=torch.float32,
            )
            sample["cam_tvel"] = torch.zeros(1, 3, dtype=torch.float32)
            return

        sample["cam_angvel"] = compute_cam_angvel(T_w2c[:, :3, :3])
        sample["cam_tvel"] = compute_cam_tvel(T_w2c[:, :3, 3])

    def _maybe_downsample_sequence(
        self,
        sample: dict[str, Any],
        *,
        random_tail_start_bounds: tuple[int, int] | None = None,
    ) -> None:
        if self.max_frames is None:
            return

        original_length = int(sample["length"])
        if original_length <= self.max_frames:
            return

        random_tail_start = 0
        if getattr(self, "random_tail_before_downsample", False):
            random_tail_start, frame_indices = self._random_tail_indices(
                original_length,
                self.max_frames,
                start_bounds=random_tail_start_bounds,
            )
            sample["random_tail_start"] = random_tail_start
            sample["random_tail_source_length"] = original_length
        else:
            if random_tail_start_bounds is not None:
                raise RuntimeError(
                    "Random-tail start bounds were provided while random-tail "
                    "downsampling is disabled"
                )
            frame_indices = self._uniform_indices_keep_first(
                original_length,
                self.max_frames,
            )

        image_paths = sample.get("image_paths")
        if image_paths is not None:
            if not isinstance(image_paths, (list, tuple)) or len(image_paths) != original_length:
                raise ValueError(
                    "image_paths must be a per-frame list aligned before downsampling: "
                    f"length={original_length}, got={type(image_paths)!r}/"
                    f"{len(image_paths) if isinstance(image_paths, (list, tuple)) else 'n/a'}"
                )
            sample["image_paths"] = [
                image_paths[int(frame_idx)]
                for frame_idx in frame_indices.tolist()
            ]

        for key in SEQUENCE_SAMPLE_KEYS:
            value = sample.get(key)
            if value is not None:
                sample[key] = self._index_sequence_tensor(
                    value,
                    frame_indices,
                    original_length,
                )

        for mano_key in ("mano_params_c", "mano_params_w"):
            mano_dict = sample.get(mano_key)
            if not isinstance(mano_dict, dict):
                continue
            for param_key in MANO_PARAM_KEYS:
                value = mano_dict.get(param_key)
                if value is not None:
                    mano_dict[param_key] = self._index_sequence_tensor(
                        value,
                        frame_indices,
                        original_length,
                    )

        mask = sample.get("mask", {})
        for key in SEQUENCE_MASK_KEYS:
            value = mask.get(key)
            if value is not None:
                mask[key] = self._index_sequence_tensor(
                    value,
                    frame_indices,
                    original_length,
                )

        condition_mask = sample.get("condition_mask", {})
        for key in SEQUENCE_CONDITION_MASK_KEYS:
            value = condition_mask.get(key)
            if value is not None:
                condition_mask[key] = self._index_sequence_tensor(
                    value,
                    frame_indices,
                    original_length,
                )

        # first_img/xyzmap describe source frame 0 and cannot be re-used for a
        # random nonzero start. Online DA3 will build scene_* from the newly
        # selected image_paths[0] and restore this mask inside the model.
        if random_tail_start > 0:
            condition_mask = sample.setdefault("condition_mask", {})
            condition_mask["has_scene_mask"] = torch.zeros(
                int(frame_indices.numel()),
                dtype=torch.bool,
            )

        sample["length"] = int(frame_indices.numel())
        self._recompute_camera_motion(sample)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample, _ = self._load_item_impl(index, window_bounds=None)
        return sample

    def _load_window_item(
        self,
        file_index: int,
        start: int,
        end: int,
        source_length: int,
    ) -> tuple[dict[str, Any], bool]:
        return self._load_item_impl(
            file_index,
            window_bounds=(int(start), int(end), int(source_length)),
        )

    def _load_item_impl(
        self,
        index: int,
        *,
        window_bounds: tuple[int, int, int] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        timing_enabled = _DEBUG_TIMING
        t0 = time.perf_counter() if timing_enabled else 0.0
        epoch_slots = getattr(self, "random_tail_epoch_slots", None)
        epoch_slot = None if epoch_slots is None else epoch_slots[int(index)]
        file_index = int(index) if epoch_slot is None else epoch_slot.file_index
        sample_path = self.files[file_index]
        sample = load_data(
            sample_path,
            skip_scene=bool(getattr(self, "skip_static_scene", False)),
            window_slice=window_bounds,
        )
        was_window_sliced = bool(sample.pop("_h5_window_sliced", False))
        active_window_bounds = window_bounds if was_window_sliced else None
        t_load = time.perf_counter() if timing_enabled else 0.0
        mask = sample.setdefault("mask", {})
        sample["source_file"] = str(sample_path)

        if epoch_slot is not None:
            sample["random_tail_slot_index"] = epoch_slot.slot_index
            sample["random_tail_num_slots"] = epoch_slot.num_slots
            sample["random_tail_start_min"] = epoch_slot.start_min
            sample["random_tail_start_max"] = epoch_slot.start_max

        self._attach_online_image_paths(
            sample,
            sample_path,
            window_bounds=active_window_bounds,
        )

        if (not getattr(self, "skip_static_scene", False)
                and "first_img" not in sample and "imgseq" in sample):
            sample["first_img"] = sample["imgseq"][0]

        t_attach = time.perf_counter() if timing_enabled else 0.0
        key = sample.get("join_key")
        needs_join_key = (
            self.external_imgseq_root is not None
            or self.external_scene_root is not None
            or bool(self.visual_condition_choices)
            or "f_imgseq" not in sample
        )
        if key is None and needs_join_key:
            key = package_join_key(sample)
            sample["join_key"] = key
        elif key is not None:
            sample["join_key"] = str(key)
            key = str(key)

        if self.visual_condition_choices:
            if key is None:
                key = package_join_key(sample)
                sample["join_key"] = key
            self._apply_visual_condition_choice(
                sample,
                str(sample["join_key"]),
                window_bounds=active_window_bounds,
            )
        elif self.external_imgseq_root is not None and (
            self.external_imgseq_mode == "override" or "f_imgseq" not in sample
        ):
            if key is None:
                key = package_join_key(sample)
                sample["join_key"] = key
            self._attach_external_imgseq_features(
                sample,
                str(sample["join_key"]),
                window_bounds=active_window_bounds,
            )

        if self.external_scene_root is not None:
            if key is None:
                key = package_join_key(sample)
                sample["join_key"] = key
            self._attach_external_scene(
                sample,
                str(key),
                window_bounds=active_window_bounds,
            )

        if "f_imgseq" not in sample:
            if self.online_hamer_enabled:
                if "image_paths" not in sample and self.online_image_paths_required:
                    raise KeyError(
                        f"Online image encoding requires image_paths, but none were resolved for "
                        f"{sample_path}"
                    )
                self._initialize_online_hamer_placeholder(sample)
            else:
                if key is None:
                    key = package_join_key(sample)
                    sample["join_key"] = key
                self._attach_hamer_features(sample, key)
        if 'text_embedding' not in sample.keys():
            self._attach_text(sample, key)
        t_attach_done = time.perf_counter() if timing_enabled else 0.0

        t_text = time.perf_counter() if timing_enabled else 0.0
        self._select_assembled_text(sample)
        self._ensure_text_fields(sample)
        if self.force_no_text:
            self._force_no_text_fields(sample)
        # Keep the dataset/task identity separate from the resulting text
        # fields. ``has_text=False`` can also come from an empty caption or
        # later CFG dropout, neither of which makes a text-generation sample a
        # reconstruction sample.
        sample["is_reconstruction_source"] = self.force_no_text
        self._ensure_coordinate_fields(sample)
        coordinate_store = getattr(self, "coordinate_store", None)
        if (
            coordinate_store is not None
            and not self.force_no_text
            and not self.defer_coordinate_window_attach
        ):
            coordinate_store.attach_window(
                sample,
                sample_path,
                window_start=0,
                window_end=int(sample["length"]),
                source_length=int(sample["length"]),
            )
        coordinate_text_store = getattr(self, "coordinate_text_store", None)
        if (
            coordinate_text_store is not None
            and self.coordinate_text_mode in {"aligned_coord_text", "interleaved_3state"}
            and not self.force_no_text
            and not self.defer_coordinate_window_attach
        ):
            coordinate_text_store.attach_window(
                sample,
                sample_path,
                window_start=0,
            )
            sample.pop("text_embeds", None)
            sample.pop("_coordinate_text_all_states", None)
            sample.pop("_coordinate_text_all_groups", None)
        t_text_done = time.perf_counter() if timing_enabled else 0.0

        t_downsample = time.perf_counter() if timing_enabled else 0.0
        self._maybe_downsample_sequence(
            sample,
            random_tail_start_bounds=(
                (epoch_slot.start_min, epoch_slot.start_max)
                if epoch_slot is not None
                else None
            ),
        )
        t_downsample_done = time.perf_counter() if timing_enabled else 0.0

        self._apply_nonzero_window_scene_mask(sample)

        self._ensure_joint_valid_mask(sample)
        self._normalize_bbx_mask(sample)
        self._normalize_f_imgseq_mask(sample)

        if "has_img_mask" not in mask and "f_imgseq" in sample:
            seq_len = int(sample["length"])
            mask["has_img_mask"] = torch.ones(seq_len, dtype=torch.bool)
        if "has_f_imgseq_mask" not in mask and "f_imgseq" in sample:
            seq_len = int(sample["length"])
            mask["has_f_imgseq_mask"] = torch.ones(seq_len, dtype=torch.bool)

        sample["mode"] = self.mode
        sample = self.horizontal_flip_augmentation(sample)
        if timing_enabled:
            total_ms = (time.perf_counter() - t0) * 1000.0
            if total_ms >= _DEBUG_TIMING_DATASET_SLOW_MS:
                worker = get_worker_info()
                worker_id = worker.id if worker is not None else "main"
                rss_gb = _process_rss_gb()
                rss_text = f" rss_gb={rss_gb:.2f}" if rss_gb is not None else ""
                print(
                    (
                        f"[timing][dataset][worker={worker_id}] "
                        f"total={total_ms / 1000.0:.3f}s "
                        f"load={(t_load - t0):.3f}s "
                        f"attach={(t_attach_done - t_attach):.3f}s "
                        f"text={(t_text_done - t_text):.3f}s "
                        f"downsample={(t_downsample_done - t_downsample):.3f}s "
                        f"len={int(sample.get('length', -1))} "
                        f"file={sample_path.name}"
                        f"{rss_text}"
                    ),
                    flush=True,
                )
        return sample, was_window_sliced

    def image_paths_for_index(self, index: int) -> list[str]:
        """Resolve only the frame locators needed by offline DINO caching.

        This deliberately skips visual-condition and scene sidecars. Those can
        be hundreds of MiB per loader batch but cannot change the RGB locator.
        """
        epoch_slots = getattr(self, "random_tail_epoch_slots", None)
        epoch_slot = None if epoch_slots is None else epoch_slots[int(index)]
        file_index = int(index) if epoch_slot is None else epoch_slot.file_index
        sample_path = self.files[file_index]
        sample = load_image_path_metadata(sample_path)
        self._attach_online_image_paths(sample, sample_path)
        image_paths = sample.get("image_paths")
        if not isinstance(image_paths, (list, tuple)):
            if self.online_image_paths_required:
                raise KeyError(f"No image_paths resolved for {sample_path}")
            return []
        paths = [str(path) for path in image_paths]
        original_length = int(sample["length"])
        if len(paths) != original_length:
            raise ValueError(
                f"image_paths length mismatch for {sample_path}: "
                f"paths={len(paths)}, length={original_length}"
            )
        if self.max_frames is None or original_length <= self.max_frames:
            return paths
        if self.random_tail_before_downsample or epoch_slot is not None:
            raise RuntimeError(
                "Offline DINO locator manifests require deterministic frame "
                f"selection, but random-tail sampling is enabled for {sample_path}"
            )
        frame_indices = self._uniform_indices_keep_first(
            original_length,
            self.max_frames,
        )
        return [paths[int(frame_index)] for frame_index in frame_indices.tolist()]

    def _apply_nonzero_window_scene_mask(
        self,
        sample: dict[str, Any],
        *,
        window_start: int | None = None,
    ) -> None:
        if not self.mask_scene_for_nonzero_window_start:
            return
        if window_start is None:
            window_start = sample.get("window_start")
        if window_start is None:
            meta = sample.get("meta")
            if isinstance(meta, dict):
                window_start = meta.get("window_start")
        if window_start is None or int(window_start) <= 0:
            return

        seq_len = int(sample["length"])
        condition_mask = sample.setdefault("condition_mask", {})
        condition_mask["has_scene_mask"] = torch.zeros(
            seq_len,
            dtype=torch.bool,
        )

