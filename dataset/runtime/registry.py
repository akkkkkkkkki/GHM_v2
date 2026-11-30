"""Dataset-specific metadata rules, aliases, and shared schema constants."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable


@dataclass(frozen=True)
class DatasetSpec:
    """Declarative dataset metadata and join-key specification."""

    dataset_id: str
    join_key_fn: Callable[[dict[str, Any]], str]
    text_filename: str | None = None


def _normalize_meta_id(value: Any) -> str:
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return str(value[1])
    return str(value)


def _seq_idx_key(meta: dict[str, Any]) -> str:
    return str(meta["seq_idx"])


def _seq_id_key(meta: dict[str, Any]) -> str:
    return str(meta["seq_id"])


def _hoi4d_key(meta: dict[str, Any]) -> str:
    return _normalize_meta_id(meta["clip_id"])


def _show3d_key(meta: dict[str, Any]) -> str:
    return f"show3d_{meta['seq_idx']}"


def _holoassist_key(meta: dict[str, Any]) -> str:
    sequence_id = meta.get("sequence_id")
    if sequence_id is not None:
        return str(sequence_id)
    return f"holoassist_{meta['split']}_{meta['seq_idx']}"


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "hot3d": DatasetSpec("hot3d", _seq_idx_key),
    "hot3dclip": DatasetSpec("hot3dclip", _seq_idx_key),
    "hoi4d": DatasetSpec("hoi4d", _hoi4d_key, text_filename="hoi4d_text_filled.jsonl"),
    "oakink1": DatasetSpec("oakink1", _seq_idx_key, text_filename="oakink1_text_filled.jsonl"),
    "oakink2": DatasetSpec("oakink2", _seq_idx_key, text_filename="oakink2_low_text_filled.jsonl"),
    "oakink2clip": DatasetSpec("oakink2clip", _seq_idx_key, text_filename="oakink2clip_text_filled.jsonl"),
    "taco": DatasetSpec("taco", _seq_id_key, text_filename="taco_text_filled.jsonl"),
    "egodex": DatasetSpec("egodex", _seq_idx_key),
    "h2o": DatasetSpec("h2o", _seq_idx_key),
    "show3d": DatasetSpec("show3d", _show3d_key),
    "holoassist": DatasetSpec("holoassist", _holoassist_key),
    "xperience": DatasetSpec("xperience", _seq_idx_key),
}

DEFAULT_PACKAGES_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/packages")
DEFAULT_HAMER_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/hamer")
DEFAULT_TEXT_ROOT = Path(
    "/inspire/hdd/project/robot-body/yanglixin-p-yanglixin/qiuyang/gen_hand/annot_frames_info/filled_text"
)

TEXT_FILENAME_BY_DATASET: dict[str, str] = {
    spec.dataset_id: spec.text_filename
    for spec in DATASET_REGISTRY.values()
    if spec.text_filename is not None
}

PACKAGE_SPLIT_NAMES = {"train", "val", "test"}
SEQUENCE_SAMPLE_KEYS = {
    "R_c2gv",
    "T_w2c",
    "T_w2c_raw",
    "bbx_xys",
    "bbx_tight_xys",
    "reference_bbx_xys",
    "cam_angvel",
    "cam_tvel",
    "f_imgseq",
    "fullimg_source_image_sizes",
    "imgseq",
    "joint_confidence",
    "joints_3d_c",
    "joints_3d_w",
    "kp2d",
    "cond_kp2d",
    "wrist",
}
SEQUENCE_MASK_KEYS = {
    "has_img_mask",
    "has_f_imgseq_mask",
    "has_bbx_mask",
    "hand_valid_mask",
    "joint_valid_mask",
    "reference_has_bbx_mask",
}
SEQUENCE_CONDITION_MASK_KEYS = {
    "has_2d_mask",
    "has_cam_mask",
    "has_scene_mask",
}
MANO_PARAM_KEYS = {"pose", "shape", "global_orient", "transl"}
SLIDING_STATIC_TENSOR_KEYS = {
    "camera_image_hw",
    "first_img",
    "xyzmap",
    "K_fullimg",
    "K_depth",
    "gravity_vec",
    "text_embed",
    "text_embeds",
}
JOINT_CONFIDENCE_THRESHOLD = 0.2
WITH_COORD = "with_coord"
WITHOUT_COORD = "without_coord"
UNKNOWN_COORD = "unknown"
TARGET_XY_PATTERN = re.compile(
    r"<\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*>"
)
MATERIALIZED_WINDOW_KEY_PATTERN = re.compile(
    r"^(?P<base>.+)__w\d+_s(?P<start>\d+)_e(?P<end>\d+)$"
)
MATERIALIZED_WINDOW_FILENAME_PATTERN = re.compile(
    r"^(?P<base>.+)_w(?P<window>\d+)_s(?P<start>\d+)_e(?P<end>\d+)$"
)


def package_join_key(sample: dict[str, Any]) -> str:
    meta = sample.get("meta", {})
    dataset_id = meta.get("dataset_id")
    spec = DATASET_REGISTRY.get(str(dataset_id) if dataset_id is not None else "")
    if spec is not None:
        return spec.join_key_fn(meta)
    raise KeyError(f"Unsupported dataset_id for join key: {dataset_id}")


def _coordinate_dataset_aliases(dataset_name: str | None) -> list[str]:
    """Resolve recipe-prefixed source names to coordinate sidecar identities."""
    value = str(dataset_name or "")
    aliases = [value]
    lowered_name = value.lower()
    for canonical_name in (
        "oakink2clip",
        "taco",
        "hoi4d",
        "arctic",
        "hot3dclip",
        "hot3d",
    ):
        if canonical_name in lowered_name:
            aliases.append(canonical_name)
    if value == "hot3dclip":
        aliases.append("hot3d")
    if value == "hot3d":
        aliases.append("hot3dclip")
    return list(dict.fromkeys(name for name in aliases if name))


def _dataset_imgseq_aliases(dataset_name: str | None) -> list[str]:
    if dataset_name is None:
        return []
    dataset_name = str(dataset_name)
    aliases = [dataset_name]
    padded_name = f"_{dataset_name.lower()}_"
    for canonical_name in (
        "oakink2clip",
        "hot3d",
        "arctic",
        "h2o",
        "hoi4d",
        "taco",
        "egodex",
        "show3d",
        "holoassist",
        "xperience",
    ):
        if f"_{canonical_name}_" in padded_name:
            aliases.append(canonical_name)
    if dataset_name == "hot3d" or "hot3d" in aliases:
        aliases.append("hot3dclip")
    elif dataset_name == "hot3dclip":
        aliases.append("hot3d")
    return list(dict.fromkeys(aliases))


def _hoi4d_cache_key_from_stem(stem: str) -> str:
    parts = stem.split("_")
    if len(parts) < 8:
        raise ValueError(f"Unexpected HOI4D HaMeR filename: {stem}")
    prefix = "/".join(parts[:6])
    suffix = "_".join(parts[6:])
    return f"{prefix}/{suffix}"
