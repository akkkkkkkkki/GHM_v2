"""Training & validation DatasetSource resolution, dataset instantiation, and DataLoaders."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
import torch
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data._utils.collate import default_collate

from dataset.batching import (
    DatasetLengthBucketBatchSampler,
    LengthBucketBatchSampler,
    SequenceDiverseBatchSampler,
    collate_by_dataset_and_length,
    collate_by_length,
    load_lengths_for_hand_dataset,
)
from dataset.hand_dataset import HandDataset, SlidingWindowHandDataset
from model.online_imgseq import (
    resolve_online_imgseq_config,
    resolve_online_imgseq_feature_dim,
)


def get_distributed_context() -> tuple[int, int]:
    world_size = max(int(os.environ.get("WORLD_SIZE", "1")), 1)
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    if rank < 0 or rank >= world_size:
        rank = 0
    return world_size, rank

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ASSEMBLED_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble")
DEFAULT_ASSEMBLED_DIRS = {
    name: DEFAULT_ASSEMBLED_ROOT / name
    for name in ["oakink1", "oakink2clip", "taco"]
}
DATASET_CONFIG_DIR = ROOT_DIR / "conf" / "dataset"
PACKAGE_SPLIT_NAMES = {"train", "val", "test"}
VAL_SPLIT_BY_DATASET = {
    "oakink1": "test",
    "hoi4d": "test",
    "taco": "test",
    "oakink2clip": "val",
}

@dataclass(frozen=True)
class DatasetSource:
    name: str | None
    data_dir: Path
    max_frames: int | None = None
    min_frames: int | None = None
    sequence_length_manifest: Path | None = None
    random_tail_before_downsample: bool = False
    random_tail_epoch_sampling: dict[str, Any] | None = None
    text_stripped_prob: float | None = None
    force_no_text: bool = False
    mask_scene_for_nonzero_window_start: bool = False
    drop_last_materialized_window: bool = False
    weight: float | None = None
    epoch_sample_rate: float = 1.0
    sliding_window: dict[str, Any] | None = None
    external_imgseq_root: Path | None = None
    external_imgseq_mode: str = "override"
    external_imgseq_required: bool = True
    external_scene_root: Path | None = None
    external_scene_required: bool = True
    visual_condition: dict[str, Any] | None = None
    coordinate_sidecar_root: Path | None = None
    coordinate_sidecar_missing_policy: str = "disable_coord"
    coordinate_text_mode: str = "off"
    coordinate_text_sidecar_root: Path | None = None
    coordinate_text_sidecar_missing_policy: str = "disable_coord"


def collate_single_sequence(batch: list[dict]) -> dict:
    samples = [dict(sample) for sample in batch]
    list_fields = {}
    for key in ("image_paths", "online_hamer_dataset", "online_hamer_ego_h5"):
        if any(key in sample for sample in samples):
            list_fields[key] = [sample.pop(key, None) for sample in samples]
    collated = default_collate(samples)
    collated["mode"] = batch[0]["mode"]
    collated["caption"] = [batch[0]["caption"]]
    collated["has_text"] = torch.tensor([batch[0]["has_text"]], dtype=torch.bool)
    collated.update(list_fields)
    return collated


def build_scene_collate_fn(collate_fn, args: argparse.Namespace):
    kwargs = dict(
        scene_resize_short_side=getattr(args, "scene_resize_short_side", None),
        scene_patch_size=getattr(args, "scene_patch_size", 14),
        keep_original_image_keys=getattr(args, "keep_original_image_keys", True),
        keep_original_xyzmap=getattr(args, "keep_original_xyzmap", False),
    )
    if bool(getattr(args, "scene_xyz_valid_downsample", False)):
        kwargs["scene_xyz_valid_downsample"] = True
    if bool(getattr(args, "scene_track_valid_hw", False)):
        kwargs["scene_track_valid_hw"] = True
    return partial(collate_fn, **kwargs)


def resolve_assembled_split_dir(dataset_name: str, split: str) -> Path:
    dataset_root = DEFAULT_ASSEMBLED_DIRS[dataset_name]
    split_dir = dataset_root / split
    if split_dir.is_dir():
        return split_dir
    return dataset_root


def has_pt_files(data_dir: Path) -> bool:
    return data_dir.is_dir() and any(data_dir.glob("*.pt"))


def resolve_val_split_dir(dataset_name: str, preferred_split: str) -> Path | None:
    dataset_root = DEFAULT_ASSEMBLED_DIRS[dataset_name]
    candidate_splits = [preferred_split]
    if preferred_split != "test":
        candidate_splits.append("test")
    for split_name in candidate_splits:
        candidate = dataset_root / split_name
        if has_pt_files(candidate):
            return candidate
    return None


def get_selected_datasets(cfg) -> list[str]:
    source_names = _source_config_names(cfg, "train_sources")
    if source_names:
        return source_names
    config_train_datasets = _config_name_list(cfg, "train_datasets")
    return config_train_datasets or ["custom"]


def _source_config_names(cfg, key: str) -> list[str]:
    values = cfg.data.get(key)
    if values is None:
        return []
    names: list[str] = []
    for idx, value in enumerate(values):
        if isinstance(value, str):
            names.append(value)
            continue
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
        if isinstance(value, dict):
            name = value.get("name") or value.get("config") or value.get("dataset")
            names.append(str(name) if name is not None else f"source{idx}")
        else:
            names.append(f"source{idx}")
    return names


def _config_path_list(cfg, key: str) -> list[Path]:
    values = cfg.data.get(key)
    if values is None:
        return []
    if isinstance(values, str):
        return [Path(values)]
    return [Path(path) for path in values]


def _config_name_list(cfg, key: str) -> list[str]:
    values = cfg.data.get(key)
    if values is None:
        return []
    if isinstance(values, str):
        return [values]
    return [str(value) for value in values]


def _as_plain_dict(value) -> dict:
    if value is None:
        return {}
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, dict):
        raise TypeError(f"Expected mapping, got {type(value)!r}")
    return dict(value)


def _load_dataset_source_config(config_name: str) -> dict:
    config_path = Path(config_name)
    if not config_path.suffix:
        config_path = DATASET_CONFIG_DIR / f"{config_name}.yaml"
    elif not config_path.is_absolute():
        config_path = ROOT_DIR / config_path

    if not config_path.is_file():
        available = sorted(path.stem for path in DATASET_CONFIG_DIR.glob("*.yaml"))
        raise ValueError(
            f"Dataset source config not found: {config_path}. "
            f"Available dataset configs: {available}"
        )
    return _as_plain_dict(OmegaConf.load(config_path))


def _optional_bool(value, default=False) -> bool:
    if value is None:
        return bool(default)
    return bool(value)


def resolve_force_no_text(cfg, source_cfg: dict | None = None) -> bool:
    global_force_no_text = cfg.data.get("force_no_text")
    if global_force_no_text is not None:
        return _optional_bool(global_force_no_text)
    if source_cfg is None:
        return False
    return _optional_bool(source_cfg.get("force_no_text"), False)


def resolve_random_tail_before_downsample(
    cfg,
    source_cfg: dict | None,
    *,
    split: str,
    force_no_text: bool,
) -> bool:
    """Enable random-tail sampling only for text-generation training data."""
    if split != "train" or force_no_text:
        return False
    if source_cfg is not None and source_cfg.get(
        "random_tail_before_downsample"
    ) is not None:
        return _optional_bool(
            source_cfg.get("random_tail_before_downsample"),
            False,
        )
    return _optional_bool(
        cfg.data.get("train_random_tail_before_downsample_for_text"),
        False,
    )


def resolve_random_tail_epoch_sampling(
    cfg,
    source_cfg: dict | None,
    *,
    split: str,
    force_no_text: bool,
    random_tail_enabled: bool,
    max_frames: int | None,
) -> dict[str, Any] | None:
    """Resolve length-proportional virtual samples for text training data."""
    if split != "train" or force_no_text:
        return None

    raw_cfg = None
    if source_cfg is not None:
        raw_cfg = source_cfg.get("random_tail_epoch_sampling")
    if raw_cfg is None:
        raw_cfg = cfg.data.get(
            "train_random_tail_epoch_sampling_for_text"
        )
    if raw_cfg is None or raw_cfg is False:
        return None
    if raw_cfg is True:
        raw_cfg = {}
    elif OmegaConf.is_config(raw_cfg):
        raw_cfg = OmegaConf.to_container(raw_cfg, resolve=True)
    if not isinstance(raw_cfg, dict):
        raise ValueError(
            "random_tail_epoch_sampling must be a bool or mapping"
        )
    if not _optional_bool(raw_cfg.get("enabled"), True):
        return None
    if not random_tail_enabled:
        raise ValueError(
            "random-tail epoch sampling requires "
            "random_tail_before_downsample=true"
        )
    if max_frames is None:
        raise ValueError(
            "random-tail epoch sampling requires max_frames"
        )

    stride_frames = int(raw_cfg.get("stride_frames") or max_frames)
    if stride_frames < 1:
        raise ValueError(
            f"random-tail epoch stride_frames must be >= 1, got {stride_frames}"
        )
    max_samples = raw_cfg.get("max_samples_per_sequence")
    if max_samples is not None:
        max_samples = int(max_samples)
        if max_samples < 1:
            raise ValueError(
                "random-tail epoch max_samples_per_sequence must be >= 1"
            )
    return {
        "stride_frames": stride_frames,
        "max_samples_per_sequence": max_samples,
    }


def resolve_mask_scene_for_nonzero_window_start(
    cfg,
    source_cfg: dict | None = None,
) -> bool:
    if source_cfg is not None and source_cfg.get(
        "mask_scene_for_nonzero_window_start"
    ) is not None:
        return _optional_bool(
            source_cfg.get("mask_scene_for_nonzero_window_start"),
            False,
        )
    return _optional_bool(
        cfg.data.get("mask_scene_for_nonzero_window_start"),
        False,
    )


def resolve_sliding_window_config(
    source_cfg: dict,
    split: str,
    default_window_size: int | None,
    cfg=None,
) -> dict[str, Any] | None:
    # A split-level override is intentionally authoritative. It lets a new
    # experiment switch an inherited source list to one common window policy
    # without copying the entire list merely to replace an older per-source
    # stride.
    raw_cfg = None
    if cfg is not None:
        raw_cfg = cfg.data.get(f"{split}_sliding_window_override")
    if raw_cfg is None:
        raw_cfg = source_cfg.get(f"{split}_sliding_window")
        if raw_cfg is None:
            raw_cfg = source_cfg.get("sliding_window")
    if raw_cfg is None:
        return None
    if OmegaConf.is_config(raw_cfg):
        raw_cfg = OmegaConf.to_container(raw_cfg, resolve=True)

    if isinstance(raw_cfg, bool):
        if not raw_cfg:
            return None
        raw_cfg = {}
    elif isinstance(raw_cfg, dict):
        raw_cfg = dict(raw_cfg)
        if not _optional_bool(raw_cfg.get("enabled"), True):
            return None
    else:
        raise TypeError(
            "sliding_window must be a mapping or bool, "
            f"got {type(raw_cfg)!r}"
        )

    window_size_value = raw_cfg.get("window_size", default_window_size or 120)
    stride_value = raw_cfg.get("stride", 1)
    include_short = _optional_bool(raw_cfg.get("include_short"), False)
    consistent_text = _optional_bool(raw_cfg.get("consistent_text"), True)
    window_size = int(window_size_value)
    stride = int(stride_value)
    if window_size <= 0:
        raise ValueError(f"sliding_window.window_size must be positive, got {window_size}")
    if stride <= 0:
        raise ValueError(f"sliding_window.stride must be positive, got {stride}")

    return {
        "window_size": window_size,
        "stride": stride,
        "include_short": include_short,
        "consistent_text": consistent_text,
    }


def resolve_epoch_sample_rate(
    cfg,
    source_cfg: dict,
    *,
    split: str,
    source_name: str | None,
) -> float:
    value = source_cfg.get(f"{split}_epoch_sample_rate")
    if value is None:
        value = source_cfg.get("epoch_sample_rate")
    if value is None:
        rates = cfg.data.get(f"{split}_epoch_sample_rate_by_source") or {}
        if OmegaConf.is_config(rates):
            rates = OmegaConf.to_container(rates, resolve=True)
        if not isinstance(rates, dict):
            raise TypeError(
                f"data.{split}_epoch_sample_rate_by_source must be a mapping"
            )
        if source_name is not None:
            value = rates.get(str(source_name))
    rate = 1.0 if value is None else float(value)
    if not 0.0 < rate <= 1.0:
        raise ValueError(
            "epoch_sample_rate must be in (0, 1], "
            f"got {rate} for source={source_name!r}"
        )
    return rate


def _source_root_for_split(source_cfg: dict, split: str, cfg) -> Path | None:
    root_value = source_cfg.get(f"{split}_root")
    if root_value is None and split == "val":
        root_value = source_cfg.get("test_root")
    if root_value is None:
        root_value = source_cfg.get("root")
    if root_value is None:
        root_value = cfg.data.get(f"{split}_source_root")
    if root_value is None:
        root_value = cfg.data.get("source_root")
    if root_value is None:
        return None
    return Path(root_value).expanduser()


def _split_name_for_source(source_cfg: dict, split: str) -> str | None:
    split_value = source_cfg.get(f"{split}_split")
    if split_value is None and split == "val":
        split_value = source_cfg.get("test_split")
    if split_value is None and split == "train":
        split_value = source_cfg.get("split", "train")
    return str(split_value) if split_value is not None else None


def _data_dir_from_source_cfg(
    source_cfg: dict,
    split: str,
    cfg,
    *,
    required: bool,
) -> Path | None:
    name = source_cfg.get("name")
    data_dir_key = f"{split}_data_dir"
    data_dir_value = source_cfg.get(data_dir_key)
    if data_dir_value is None and split == "val":
        data_dir_value = source_cfg.get("test_data_dir")
    if data_dir_value is None:
        data_dir_value = source_cfg.get("data_dir")
    if data_dir_value is not None:
        return Path(data_dir_value).expanduser()

    split_name = _split_name_for_source(source_cfg, split)
    if split_name is None:
        if required:
            raise ValueError(f"Dataset source {name!r} has no {data_dir_key}/data_dir or {split}_split")
        return None

    root = _source_root_for_split(source_cfg, split, cfg)
    if root is None:
        if required:
            raise ValueError(
                f"Dataset source {name!r} has no {data_dir_key}/data_dir and no data.source_root"
            )
        return None
    if name is None:
        raise ValueError(f"Dataset source with split {split_name!r} needs a name when using data.source_root")
    return root / str(name) / split_name


def _resolve_visual_condition_config(
    source_cfg: dict,
    split: str,
    cfg,
) -> dict[str, Any] | None:
    value = source_cfg.get(f"{split}_visual_condition")
    if value is None:
        value = source_cfg.get("visual_condition")
    if value is None:
        value = cfg.data.get(f"{split}_visual_condition")
    if value is None:
        value = cfg.data.get("visual_condition")
    if value is None:
        return None
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, dict):
        raise ValueError(
            f"visual_condition for source={source_cfg.get('name')!r}, "
            f"split={split!r} must be a mapping"
        )
    value = dict(value)
    choices = value.get("choices")
    if (
        split != "train"
        and isinstance(choices, list)
        and len(choices) != 1
    ):
        raise ValueError(
            "Validation visual_condition must contain exactly one fixed "
            f"choice for source={source_cfg.get('name')!r}; got {len(choices)}"
        )
    return value


def _source_from_mapping(
    source_cfg: dict,
    split: str,
    global_max_frames: int | None,
    cfg,
    *,
    required: bool,
) -> DatasetSource | None:
    name = source_cfg.get("name")
    data_dir = _data_dir_from_source_cfg(source_cfg, split, cfg, required=required)
    if data_dir is None:
        return None

    max_frames_value = source_cfg.get(f"{split}_max_frames")
    if max_frames_value is None:
        max_frames_value = source_cfg.get("max_frames", global_max_frames)
    min_frames_value = source_cfg.get(f"{split}_min_frames")
    if min_frames_value is None:
        min_frames_value = source_cfg.get("min_frames")
    sequence_length_manifest_value = source_cfg.get(
        f"{split}_sequence_length_manifest"
    )
    if sequence_length_manifest_value is None:
        sequence_length_manifest_value = source_cfg.get(
            "sequence_length_manifest"
        )
    text_stripped_prob = source_cfg.get("text_stripped_prob")
    if split != "train":
        text_stripped_prob = None
    max_frames = int(max_frames_value) if max_frames_value is not None else None
    min_frames = int(min_frames_value) if min_frames_value is not None else None
    if min_frames is not None and min_frames <= 0:
        raise ValueError(
            f"data.{split}_sources[{name}].min_frames must be positive"
        )
    sequence_length_manifest = (
        Path(sequence_length_manifest_value).expanduser()
        if sequence_length_manifest_value is not None
        else None
    )
    sliding_window = resolve_sliding_window_config(
        source_cfg,
        split,
        default_window_size=max_frames,
        cfg=cfg,
    )
    external_imgseq_root_value = source_cfg.get("external_imgseq_root")
    if external_imgseq_root_value is None:
        external_imgseq_root_value = cfg.data.get("external_imgseq_root")
    external_imgseq_root = (
        Path(external_imgseq_root_value).expanduser()
        if external_imgseq_root_value is not None
        else None
    )
    external_imgseq_mode = str(source_cfg.get("external_imgseq_mode", "override"))
    external_imgseq_required = _optional_bool(source_cfg.get("external_imgseq_required"), True)
    external_scene_root_value = source_cfg.get("external_scene_root")
    if external_scene_root_value is None:
        external_scene_root_value = cfg.data.get("external_scene_root")
    external_scene_root = (
        Path(external_scene_root_value).expanduser()
        if external_scene_root_value is not None
        else None
    )
    external_scene_required_value = source_cfg.get("external_scene_required")
    if external_scene_required_value is None:
        external_scene_required_value = cfg.data.get("external_scene_required")
    external_scene_required = _optional_bool(external_scene_required_value, True)
    visual_condition = _resolve_visual_condition_config(
        source_cfg,
        split,
        cfg,
    )
    coordinate_root_value = source_cfg.get(f"{split}_coordinate_sidecar_root")
    if coordinate_root_value is None:
        coordinate_root_value = source_cfg.get("coordinate_sidecar_root")
    if coordinate_root_value is None:
        coordinate_root_value = cfg.data.get(f"{split}_coordinate_sidecar_root")
    if coordinate_root_value is None:
        coordinate_root_value = cfg.data.get("coordinate_sidecar_root")
    coordinate_sidecar_root = (
        Path(coordinate_root_value).expanduser()
        if coordinate_root_value is not None
        else None
    )
    coordinate_sidecar_missing_policy_value = source_cfg.get(
        f"{split}_coordinate_sidecar_missing_policy"
    )
    if coordinate_sidecar_missing_policy_value is None:
        coordinate_sidecar_missing_policy_value = source_cfg.get(
            "coordinate_sidecar_missing_policy"
        )
    if coordinate_sidecar_missing_policy_value is None:
        coordinate_sidecar_missing_policy_value = cfg.data.get(
            f"{split}_coordinate_sidecar_missing_policy"
        )
    if coordinate_sidecar_missing_policy_value is None:
        coordinate_sidecar_missing_policy_value = cfg.data.get(
            "coordinate_sidecar_missing_policy", "disable_coord"
        )
    coordinate_sidecar_missing_policy = str(coordinate_sidecar_missing_policy_value)

    coordinate_text_mode_value = source_cfg.get(f"{split}_coordinate_text_mode")
    if coordinate_text_mode_value is None:
        coordinate_text_mode_value = source_cfg.get("coordinate_text_mode")
    if coordinate_text_mode_value is None:
        coordinate_text_mode_value = cfg.data.get(f"{split}_coordinate_text_mode")
    if coordinate_text_mode_value is None:
        coordinate_text_mode_value = cfg.data.get("coordinate_text_mode", "off")
    if coordinate_text_mode_value is False:
        # YAML 1.1/OmegaConf parses the unquoted token ``off`` as boolean
        # false.  Normalize it before passing the value to HandDataset.
        coordinate_text_mode_value = "off"
    coordinate_text_mode = str(coordinate_text_mode_value)
    coordinate_text_root_value = source_cfg.get(
        f"{split}_coordinate_text_sidecar_root"
    )
    if coordinate_text_root_value is None:
        coordinate_text_root_value = source_cfg.get("coordinate_text_sidecar_root")
    if coordinate_text_root_value is None:
        coordinate_text_root_value = cfg.data.get(
            f"{split}_coordinate_text_sidecar_root"
        )
    if coordinate_text_root_value is None:
        coordinate_text_root_value = cfg.data.get("coordinate_text_sidecar_root")
    coordinate_text_sidecar_root = (
        Path(coordinate_text_root_value).expanduser()
        if coordinate_text_root_value is not None
        else None
    )
    coordinate_text_sidecar_missing_policy_value = source_cfg.get(
        f"{split}_coordinate_text_sidecar_missing_policy"
    )
    if coordinate_text_sidecar_missing_policy_value is None:
        coordinate_text_sidecar_missing_policy_value = source_cfg.get(
            "coordinate_text_sidecar_missing_policy"
        )
    if coordinate_text_sidecar_missing_policy_value is None:
        coordinate_text_sidecar_missing_policy_value = cfg.data.get(
            f"{split}_coordinate_text_sidecar_missing_policy"
        )
    if coordinate_text_sidecar_missing_policy_value is None:
        coordinate_text_sidecar_missing_policy_value = cfg.data.get(
            "coordinate_text_sidecar_missing_policy", "disable_coord"
        )
    coordinate_text_sidecar_missing_policy = str(
        coordinate_text_sidecar_missing_policy_value
    )
    force_no_text = resolve_force_no_text(cfg, source_cfg)
    if force_no_text:
        # Reconstruction sources must remain text-free even when a global
        # coordinate root is configured for the generation sources.
        coordinate_sidecar_root = None
        coordinate_text_mode = "off"
        coordinate_text_sidecar_root = None
    random_tail_before_downsample = resolve_random_tail_before_downsample(
        cfg,
        source_cfg,
        split=split,
        force_no_text=force_no_text,
    )
    random_tail_epoch_sampling = resolve_random_tail_epoch_sampling(
        cfg,
        source_cfg,
        split=split,
        force_no_text=force_no_text,
        random_tail_enabled=random_tail_before_downsample,
        max_frames=max_frames,
    )
    if random_tail_epoch_sampling is not None and sliding_window is not None:
        raise ValueError(
            "random_tail_epoch_sampling and sliding_window cannot be enabled "
            f"together for source={name!r}"
        )

    drop_last_sources = cfg.data.get(
        "drop_last_materialized_window_sources", []
    )
    if OmegaConf.is_config(drop_last_sources):
        drop_last_sources = OmegaConf.to_container(drop_last_sources, resolve=True)
    if drop_last_sources is None:
        drop_last_sources = []
    if isinstance(drop_last_sources, str):
        drop_last_sources = [drop_last_sources]
    drop_last_materialized_window = source_cfg.get(
        "drop_last_materialized_window"
    )
    if drop_last_materialized_window is None:
        drop_last_materialized_window = str(name) in {
            str(value) for value in drop_last_sources
        }

    return DatasetSource(
        name=str(name) if name is not None else None,
        data_dir=data_dir,
        max_frames=max_frames,
        min_frames=min_frames,
        sequence_length_manifest=sequence_length_manifest,
        random_tail_before_downsample=random_tail_before_downsample,
        random_tail_epoch_sampling=random_tail_epoch_sampling,
        text_stripped_prob=_validate_probability(
            _optional_float(text_stripped_prob),
            label=f"data.{split}_sources[{name}].text_stripped_prob",
        ),
        force_no_text=force_no_text,
        mask_scene_for_nonzero_window_start=(
            resolve_mask_scene_for_nonzero_window_start(cfg, source_cfg)
        ),
        drop_last_materialized_window=bool(drop_last_materialized_window),
        weight=(
            float(source_cfg["weight"])
            if source_cfg.get("weight") is not None
            else None
        ),
        epoch_sample_rate=resolve_epoch_sample_rate(
            cfg,
            source_cfg,
            split=split,
            source_name=(str(name) if name is not None else None),
        ),
        sliding_window=sliding_window,
        external_imgseq_root=external_imgseq_root,
        external_imgseq_mode=external_imgseq_mode,
        external_imgseq_required=bool(external_imgseq_required),
        external_scene_root=external_scene_root,
        external_scene_required=bool(external_scene_required),
        visual_condition=visual_condition,
        coordinate_sidecar_root=coordinate_sidecar_root,
        coordinate_sidecar_missing_policy=coordinate_sidecar_missing_policy,
        coordinate_text_mode=coordinate_text_mode,
        coordinate_text_sidecar_root=coordinate_text_sidecar_root,
        coordinate_text_sidecar_missing_policy=(
            coordinate_text_sidecar_missing_policy
        ),
    )


def _source_from_entry(entry, split: str, cfg, *, required: bool) -> DatasetSource | None:
    global_max_frames = cfg.data.get(f"{split}_max_frames")
    if isinstance(entry, str):
        source_cfg = _load_dataset_source_config(entry)
        source_cfg.setdefault("name", entry)
        return _source_from_mapping(source_cfg, split, global_max_frames, cfg, required=required)

    entry_cfg = _as_plain_dict(entry)
    config_name = entry_cfg.pop("config", entry_cfg.pop("dataset", None))
    if config_name is not None:
        source_cfg = _load_dataset_source_config(str(config_name))
        source_cfg.setdefault("name", str(config_name))
        source_cfg.update(entry_cfg)
    else:
        source_cfg = entry_cfg
    return _source_from_mapping(source_cfg, split, global_max_frames, cfg, required=required)


def _source_list_from_cfg(cfg, key: str, split: str, *, required: bool) -> list[DatasetSource]:
    values = cfg.data.get(key)
    if values is None:
        return []
    if OmegaConf.is_config(values):
        values = OmegaConf.to_container(values, resolve=True)
    if isinstance(values, (str, dict)):
        values = [values]

    sources: list[DatasetSource] = []
    for entry in values:
        source = _source_from_entry(entry, split, cfg, required=required)
        if source is not None:
            sources.append(source)
    return sources


def resolve_train_sources(cfg) -> list[DatasetSource]:
    """Resolve train sources from explicit dirs, per-dataset YAMLs, or legacy assembled dirs."""
    configured_sources = _source_list_from_cfg(cfg, "train_sources", "train", required=True)
    if configured_sources:
        return configured_sources

    config_train_dirs = _config_path_list(cfg, "train_data_dirs")
    if config_train_dirs:
        return [
            DatasetSource(
                name=None,
                data_dir=path,
                max_frames=cfg.data.get("train_max_frames"),
                force_no_text=resolve_force_no_text(cfg),
            )
            for path in config_train_dirs
        ]
    config_train_datasets = _config_name_list(cfg, "train_datasets")
    if config_train_datasets:
        return [
            DatasetSource(
                name=dataset_name,
                data_dir=resolve_assembled_split_dir(dataset_name, "train"),
                max_frames=cfg.data.get("train_max_frames"),
                force_no_text=resolve_force_no_text(cfg),
            )
            for dataset_name in config_train_datasets
        ]
    raise ValueError("No train data configured. Set data.train_sources, data.train_data_dirs, or data.train_datasets.")


def resolve_val_sources(
    cfg,
) -> list[DatasetSource]:
    configured_sources = _source_list_from_cfg(cfg, "val_sources", "val", required=False)
    if configured_sources:
        return configured_sources

    config_val_dirs = _config_path_list(cfg, "val_data_dirs")
    if config_val_dirs:
        return [
            DatasetSource(
                name=None,
                data_dir=path,
                max_frames=cfg.data.get("val_max_frames"),
                force_no_text=resolve_force_no_text(cfg),
            )
            for path in config_val_dirs
        ]
    config_val_datasets = _config_name_list(cfg, "val_datasets")
    val_sources: list[DatasetSource] = []
    for dataset_name in config_val_datasets:
        preferred_split = VAL_SPLIT_BY_DATASET.get(dataset_name, "val")
        data_dir = resolve_val_split_dir(dataset_name, preferred_split)
        if data_dir is not None:
            val_sources.append(
                DatasetSource(
                    name=dataset_name,
                    data_dir=data_dir,
                    max_frames=cfg.data.get("val_max_frames"),
                    force_no_text=resolve_force_no_text(cfg),
                )
            )
    return val_sources

def _optional_float(value) -> float | None:
    if value is None:
        return None
    return float(value)


def _validate_probability(value: float | None, *, label: str) -> float | None:
    if value is None:
        return None
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{label} must be in [0, 1], got {value}")
    return value


def resolve_text_stripped_prob(
    cfg,
    dataset_name: str | None,
    data_dir: Path,
) -> float | None:
    default_prob = _validate_probability(
        _optional_float(cfg.data.get("text_stripped_prob")),
        label="data.text_stripped_prob",
    )
    raw_by_source = cfg.data.get("text_stripped_prob_by_source")
    if raw_by_source is None:
        by_source = {}
    elif OmegaConf.is_config(raw_by_source):
        by_source = OmegaConf.to_container(raw_by_source, resolve=True)
    else:
        by_source = raw_by_source
    if not isinstance(by_source, dict):
        raise ValueError("data.text_stripped_prob_by_source must be a mapping")

    source_keys = [
        str(data_dir),
        str(data_dir.expanduser()),
        str(data_dir.expanduser().resolve()) if data_dir.exists() else str(data_dir.expanduser()),
    ]
    if dataset_name is not None:
        source_keys.append(str(dataset_name))

    for key in source_keys:
        if key in by_source:
            return _validate_probability(
                _optional_float(by_source[key]),
                label=f"data.text_stripped_prob_by_source[{key}]",
            )
    return default_prob


def build_hand_dataset(
    data_dir: Path,
    dataset_name: str | None,
    cfg,
    max_frames: int | None = None,
    min_frames: int | None = None,
    sequence_length_manifest: Path | None = None,
    random_tail_before_downsample: bool = False,
    random_tail_epoch_sampling: dict[str, Any] | None = None,
    text_stripped_prob: float | None = None,
    force_no_text: bool = False,
    mask_scene_for_nonzero_window_start: bool = False,
    drop_last_materialized_window: bool = False,
    epoch_sample_rate: float = 1.0,
    sliding_window: dict[str, Any] | None = None,
    external_imgseq_root: Path | None = None,
    external_imgseq_mode: str = "override",
    external_imgseq_required: bool = True,
    external_scene_root: Path | None = None,
    external_scene_required: bool = True,
    visual_condition: dict[str, Any] | None = None,
    coordinate_sidecar_root: Path | None = None,
    coordinate_sidecar_missing_policy: str = "disable_coord",
    coordinate_text_mode: str = "off",
    coordinate_text_sidecar_root: Path | None = None,
    coordinate_text_sidecar_missing_policy: str = "disable_coord",
    attach_online_hamer_paths: bool = True,
    is_training_source: bool = True,
    normalize_sidecar_bbx_to_v6_1p5x: bool | None = None,
) -> HandDataset | SlidingWindowHandDataset:
    data_cfg = cfg.get("data")
    if normalize_sidecar_bbx_to_v6_1p5x is None:
        normalize_sidecar_bbx_to_v6_1p5x = bool(
            _optional_bool(
                data_cfg.get("normalize_sidecar_bbx_to_v6_1p5x")
                if data_cfg is not None
                else None,
                False,
            )
        )
    else:
        normalize_sidecar_bbx_to_v6_1p5x = bool(normalize_sidecar_bbx_to_v6_1p5x)
    horizontal_flip_augmentation = None
    if is_training_source and data_cfg is not None:
        horizontal_flip_augmentation = data_cfg.get(
            "horizontal_flip_augmentation"
        )
    from dataset.sliding_scene import resolve_frame_scene_config

    frame_scene = resolve_frame_scene_config(
        data_cfg.get("sliding_scene") if data_cfg is not None else None,
        dataset_name,
        training=is_training_source,
    )
    if frame_scene is not None and sliding_window is None:
        raise ValueError("sliding_scene requires the deterministic sliding-window dataset")
    if external_scene_root is None and data_cfg is not None:
        external_scene_root_value = data_cfg.get("external_scene_root")
        if external_scene_root_value is not None:
            external_scene_root = Path(external_scene_root_value).expanduser()
            external_scene_required = bool(
                _optional_bool(data_cfg.get("external_scene_required"), True)
            )
    online_encoder, online_hamer_cfg = resolve_online_imgseq_config(
        cfg.model.model_cfg
    )
    online_hamer_enabled = bool(
        attach_online_hamer_paths
        and online_hamer_cfg is not None
        and online_hamer_cfg.get("enabled", False)
    )
    online_da3_cfg = cfg.model.model_cfg.get("online_da3") or {}
    online_da3_enabled = bool(
        attach_online_hamer_paths
        and online_da3_cfg.get("enabled", False)
    )
    full_image_cfg = cfg.model.model_cfg.get("full_image_condition") or {}
    online_full_image_enabled = bool(
        attach_online_hamer_paths
        and full_image_cfg.get("enabled", False)
    )
    online_imgseq_dim = resolve_online_imgseq_feature_dim(
        online_encoder,
        online_hamer_cfg,
    )
    online_path_cfgs = []
    if online_da3_enabled:
        online_path_cfgs.append(online_da3_cfg)
    if online_hamer_enabled:
        online_path_cfgs.append(online_hamer_cfg)
    if online_full_image_enabled:
        online_path_cfgs.append(full_image_cfg)

    def first_online_path_value(name: str, default=None):
        for path_cfg in online_path_cfgs:
            value = path_cfg.get(name)
            if value is not None:
                return value
        return default

    ego_img_root = first_online_path_value("ego_img_root")
    direct_rgb_root = first_online_path_value("direct_rgb_root")
    egodex_train_video_root = first_online_path_value(
        "egodex_train_video_root",
        "/inspire/hdd/global_user/ky26130/egodex/egodex-clips",
    )
    egodex_test_video_root = first_online_path_value(
        "egodex_test_video_root",
        "/inspire/hdd/global_user/ky26130/egodex/test",
    )
    online_image_paths_required = bool(
        any(path_cfg.get("image_paths_required", True) for path_cfg in online_path_cfgs)
        if online_path_cfgs
        else True
    )
    prefer_ego_img_paths_for = []
    for path_cfg in online_path_cfgs:
        preferred = path_cfg.get("prefer_ego_img_paths_for", [])
        if isinstance(preferred, (str, bytes)):
            raise TypeError(
                "prefer_ego_img_paths_for must be a sequence of dataset names"
            )
        for dataset_id in preferred:
            dataset_id = str(dataset_id)
            if dataset_id not in prefer_ego_img_paths_for:
                prefer_ego_img_paths_for.append(dataset_id)
    full_image_cache_source_root = full_image_cfg.get(
        "image_cache_source_root"
    )
    full_image_cache_root = full_image_cfg.get("image_cache_root")
    full_image_cache_required = bool(
        full_image_cfg.get("image_cache_required", False)
    )
    mark_missing_image_paths_in_mask = bool(
        any(
            path_cfg.get("mark_missing_image_paths_in_mask", False)
            for path_cfg in online_path_cfgs
        )
    )
    if sliding_window is not None:
        dataset = SlidingWindowHandDataset(
            data_dir=data_dir,
            mode=cfg.model.model_cfg.test_mode,
            dataset_name=dataset_name,
            min_frames=min_frames,
            sequence_length_manifest=sequence_length_manifest,
            window_size=int(sliding_window["window_size"]),
            stride=int(sliding_window["stride"]),
            include_short=bool(sliding_window["include_short"]),
            text_stripped_prob=text_stripped_prob,
            consistent_text_per_source=bool(
                sliding_window.get("consistent_text", True)
            ),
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
            frame_scene=frame_scene,
            coordinate_sidecar_root=coordinate_sidecar_root,
            coordinate_sidecar_missing_policy=coordinate_sidecar_missing_policy,
            coordinate_text_mode=coordinate_text_mode,
            coordinate_text_sidecar_root=coordinate_text_sidecar_root,
            coordinate_text_sidecar_missing_policy=(
                coordinate_text_sidecar_missing_policy
            ),
            horizontal_flip_augmentation=horizontal_flip_augmentation,
            normalize_sidecar_bbx_to_v6_1p5x=normalize_sidecar_bbx_to_v6_1p5x,
        )
        if is_training_source and data_cfg is not None:
            allowlist = (data_cfg.get("train_window_allowlists") or {}).get(dataset_name)
            if allowlist:
                from training.window_allowlist import filter_training_windows
                filter_training_windows(dataset, dataset_name, Path(allowlist))
            oak_text = data_cfg.get("oak_window_text")
            if oak_text and dataset_name == "text120_ego_oakink2clip":
                from dataset.runtime.oak_text_bank import OakTextBank
                dataset.oak_text_bank = OakTextBank(
                    oak_text["directory"],
                    oak_text["variant"],
                    dataset,
                    preserve_coord_and_strip=bool(oak_text.get("preserve_coord_and_strip", False)),
                )
            xp_v6 = data_cfg.get("xperience_semantic_v6")
            if xp_v6 and dataset_name == "text120_ego_xperience":
                from dataset.runtime.xperience_semantic_v6_bank import XperienceSemanticV6Bank
                dataset.xperience_semantic_v6_bank = XperienceSemanticV6Bank(
                    xp_v6["directory"],
                    dataset,
                    max_leadin_frames=int(xp_v6.get("max_leadin_frames", 10)),
                    min_window_frames=int(xp_v6.get("min_window_frames", 16)),
                )
            arctic_v6 = data_cfg.get("arctic_semantic_v6")
            if arctic_v6 and dataset_name == "text120_ego_arctic":
                from dataset.runtime.xperience_semantic_v6_bank import XperienceSemanticV6Bank
                dataset.xperience_semantic_v6_bank = XperienceSemanticV6Bank(
                    arctic_v6["directory"],
                    dataset,
                    max_leadin_frames=int(arctic_v6.get("max_leadin_frames", 10)),
                    min_window_frames=int(arctic_v6.get("min_window_frames", 16)),
                )
        return dataset

    dataset = HandDataset(
        data_dir=data_dir,
        mode=cfg.model.model_cfg.test_mode,
        dataset_name=dataset_name,
        max_frames=max_frames,
        min_frames=min_frames,
        sequence_length_manifest=sequence_length_manifest,
        random_tail_before_downsample=random_tail_before_downsample,
        text_stripped_prob=text_stripped_prob,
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
        coordinate_sidecar_root=coordinate_sidecar_root,
        coordinate_sidecar_missing_policy=coordinate_sidecar_missing_policy,
        coordinate_text_mode=coordinate_text_mode,
        coordinate_text_sidecar_root=coordinate_text_sidecar_root,
        coordinate_text_sidecar_missing_policy=(
            coordinate_text_sidecar_missing_policy
        ),
        horizontal_flip_augmentation=horizontal_flip_augmentation,
        normalize_sidecar_bbx_to_v6_1p5x=normalize_sidecar_bbx_to_v6_1p5x,
    )
    if random_tail_epoch_sampling is not None:
        source_lengths = load_lengths_for_hand_dataset(dataset)
        dataset.configure_random_tail_epoch_sampling(
            source_lengths,
            stride_frames=int(
                random_tail_epoch_sampling["stride_frames"]
            ),
            max_samples_per_sequence=(
                random_tail_epoch_sampling.get("max_samples_per_sequence")
            ),
        )
    return dataset


def maybe_concat_datasets(datasets: list[HandDataset]):
    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)


def build_train_loader(dataset, args: argparse.Namespace) -> DataLoader:
    world_size, rank = get_distributed_context() # 分布式用的
    num_workers = args.num_workers
    worker_kwargs = (
        {"persistent_workers": True, "prefetch_factor": 1}
        if num_workers > 0
        else {"persistent_workers": False}
    )
    if args.batching_mode == "single":
        return DataLoader(
            dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            **worker_kwargs,
            collate_fn=collate_single_sequence,
        )

    bucket_size = args.bucket_size or None
    if args.batching_mode == "length":
        batch_sampler = LengthBucketBatchSampler(
            dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            drop_last=False,
            bucket_size=bucket_size,
            seed=args.seed,
            num_replicas=world_size,
            rank=rank,
        )
        collate_fn = build_scene_collate_fn(collate_by_length, args)
    elif args.batching_mode == "sequence":
        batch_sampler = SequenceDiverseBatchSampler(
            dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            # Fixed per-rank micro-batches keep DDP gradient weighting exact.
            # At most batch_size-1 items per length/round are omitted.
            drop_last=True,
            seed=args.seed,
            num_replicas=world_size,
            rank=rank,
            batch_count_multiple=getattr(args, "train_batch_count_multiple", 1),
            allow_sub_sequence_sample_rate=bool(
                getattr(args, "train_allow_sub_sequence_epoch_sample_rate", False)
            ),
        )
        collate_fn = build_scene_collate_fn(collate_by_length, args)
    else:
        batch_sampler = DatasetLengthBucketBatchSampler(
            dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            drop_last=False,
            bucket_size=bucket_size,
            seed=args.seed,
            num_replicas=world_size,
            rank=rank,
            dataset_weights=getattr(args, "train_dataset_weights", None),
        )
        collate_fn = build_scene_collate_fn(collate_by_dataset_and_length, args)

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        **worker_kwargs,
        collate_fn=collate_fn,
    )


def build_val_loader(dataset, args: argparse.Namespace) -> DataLoader:
    world_size, rank = get_distributed_context()
    num_workers = args.num_workers
    worker_kwargs = (
        {"persistent_workers": True, "prefetch_factor": 1}
        if num_workers > 0
        else {"persistent_workers": False}
    )
    if args.batching_mode == "single":
        return DataLoader(
            dataset,
            batch_size=args.val_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            **worker_kwargs,
            collate_fn=collate_single_sequence,
        )

    bucket_size = args.bucket_size or None
    if args.batching_mode == "length":
        batch_sampler = LengthBucketBatchSampler(
            dataset,
            batch_size=args.val_batch_size,
            shuffle=False,
            drop_last=False,
            bucket_size=bucket_size,
            seed=args.seed,
            num_replicas=world_size,
            rank=rank,
            pad_to_divisible=True,
        )
        collate_fn = build_scene_collate_fn(collate_by_length, args)
    elif args.batching_mode == "sequence":
        batch_sampler = SequenceDiverseBatchSampler(
            dataset,
            batch_size=args.val_batch_size,
            shuffle=False,
            drop_last=False,
            seed=args.seed,
            num_replicas=world_size,
            rank=rank,
            pad_to_divisible=True,
        )
        collate_fn = build_scene_collate_fn(collate_by_length, args)
    else:
        batch_sampler = DatasetLengthBucketBatchSampler(
            dataset,
            batch_size=args.val_batch_size,
            shuffle=False,
            drop_last=False,
            bucket_size=bucket_size,
            seed=args.seed,
            num_replicas=world_size,
            rank=rank,
            pad_to_divisible=True,
        )
        collate_fn = build_scene_collate_fn(collate_by_dataset_and_length, args)

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        **worker_kwargs,
        collate_fn=collate_fn,
    )


def maybe_wrap_full_image_prefetch(loader, cfg, args):
    if loader is None:
        return None
    full_cfg = cfg.model.model_cfg.get("full_image_condition") or {}
    backend = str(full_cfg.get("feature_backend", "inline")).strip().lower()
    if backend == "inline":
        return loader
    if backend not in {"remote_prefetch", "sidecar"}:
        raise ValueError(
            "full_image_condition.feature_backend must be inline, "
            f"remote_prefetch, or sidecar; got {backend!r}"
        )
    from model.full_image_feature_prefetch import (
        FullImagePrefetchLoader,
        RemoteFullImageEncoder,
        SidecarFullImageEncoder,
        socket_path_for_local_rank,
    )

    encoder = getattr(args, "_full_image_batch_encoder", None)
    if encoder is None:
        if backend == "remote_prefetch":
            pattern = args.full_image_dino_socket_pattern or os.environ.get(
                "GENHAND_FULL_IMAGE_DINO_SOCKET_PATTERN"
            )
            if not pattern:
                raise ValueError(
                    "remote_prefetch requires --full-image-dino-socket-pattern"
                )
            socket_path = socket_path_for_local_rank(pattern)
            encoder = RemoteFullImageEncoder(socket_path, full_cfg)
            location = f"socket={socket_path}"
        else:
            sidecar_path = full_cfg.get("sidecar_path")
            if not sidecar_path:
                raise ValueError(
                    "sidecar backend requires full_image_condition.sidecar_path"
                )
            encoder = SidecarFullImageEncoder(
                sidecar_path,
                full_cfg,
                cfg.model.pipeline.scene_encoder,
            )
            location = f"sidecar={Path(str(sidecar_path)).expanduser().resolve()}"
        args._full_image_batch_encoder = encoder
        print(
            f"[full-image-prefetch] backend={backend} "
            f"rank={os.environ.get('LOCAL_RANK', '0')} {location}",
            flush=True,
        )
    return FullImagePrefetchLoader(
        loader,
        encoder,
    )
