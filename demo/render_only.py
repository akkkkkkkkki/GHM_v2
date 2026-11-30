"""Lightweight rendering script using pre-computed predictions.

Loads predict_output.pt and sample.pt, renders hand meshes without model.
Used when inference was done on another machine.

Usage:
    python demo/render_only.py \
        --data-dir /path/to/demo_output \
        --render-all \
        --overlay
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import (
    load_pt,
    sample_caption_text,
    save_json,
    tensor_to_python,
    write_browser_compatible_rgb_video,
)
from dataset.utils import get_c_rootparam
from model.mano_endecoder import (
    MANOEnDecoder,
    rollout_delta_global_orient_prev_rotmat,
    rollout_transl_delta_prev_local,
)
from model.utils.net_utils import gaussian_smooth
from model.utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    rotation_6d_to_matrix,
)

PACKAGE_SPLIT_NAMES = {"train", "val", "test"}
DEFAULT_HAMER_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/hamer")
DEFAULT_HAMER_INPUT_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/hamer_input")
DEFAULT_EGODEX_FIRST_FRAME_ROOT = Path("/inspire/hdd/global_user/ky26130")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render hand meshes from pre-computed predictions.",
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="render input directory")
    # parser.add_argument("--prediction", type=Path, required=True, help="predict_output.pt")
    # parser.add_argument("--sample", type=Path, required=True, help="sample.pt (with meta)")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "render_out")
    parser.add_argument(
        "--exact-out-dir",
        action="store_true",
        default=False,
        help="Write renders directly into --out-dir instead of adding an auto-named subdirectory.",
    )
    parser.add_argument("--frame-idx", type=int, default=0)
    parser.add_argument("--render-all", action="store_true", default=False)
    parser.add_argument("--overlay", action="store_true", default=True)
    parser.add_argument(
        "--save-rgb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save standalone rendered mesh RGB outputs.",
    )
    parser.add_argument(
        "--save-joints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save 2D projected joint overlay outputs when a background is available.",
    )
    parser.add_argument(
        "--show-gt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Overlay GT hand mesh when available. Default: reconstruction for incam, "
            "enabled for world_raw debugging."
        ),
    )
    parser.add_argument(
        "--gt-only",
        action="store_true",
        default=False,
        help="Render only the GT hand meshes, without drawing prediction meshes.",
    )
    parser.add_argument("--camera-mode", choices=["dataset", "fixed"], default="dataset")
    parser.add_argument("--fixed-width", type=int, default=512)
    parser.add_argument("--fixed-height", type=int, default=512)
    parser.add_argument("--fixed-focal", type=float, default=500.0)
    parser.add_argument(
        "--render-scale",
        type=float,
        default=1.0,
        help="Scale output resolution and intrinsics together. Useful for CPU rendering.",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--render-device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--geometry-source",
        choices=["incam", "world_raw"],
        default="incam",
        help=(
            "incam renders prediction['pred_geom_c'] as before. world_raw renders "
            "decoded root motion using sample['T_w2c_raw']; c0 representations use "
            "their decoded rotation/translation fields and a frame-0 anchor, while "
            "legacy checkpoints use decode_dict.local_transl_vel."
        ),
    )
    parser.add_argument(
        "--orientation-source",
        choices=["sample_w", "pred_global_orient_gv"],
        default="pred_global_orient_gv",
        help="World-raw mesh orientation source.",
    )
    parser.add_argument(
        "--translation-rollout-source",
        choices=["sample_w", "pred_global_orient_gv"],
        default="sample_w",
        help=(
            "World-raw translation rollout orientation source. sample_w keeps the "
            "legacy GT-orientation rollout; pred_global_orient_gv uses a GENMO-style "
            "predicted-orientation rollout anchored at the GT first-frame translation."
        ),
    )
    parser.add_argument(
        "--c0-anchor-source",
        choices=["gt", "pred"],
        default="gt",
        help=(
            "Absolute anchor source for cam0_vel/world_raw rendering. pred selects "
            "the nearest valid direct-camera frame independently per hand and "
            "rebases the c0 motion there; gt preserves the frame-0 debug render."
        ),
    )
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--mano-assets-root", type=str, default="assets/mano_v1_2")
    parser.add_argument(
        "--hamer-input-root",
        type=Path,
        default=DEFAULT_HAMER_INPUT_ROOT,
        help="Prepared HaMeR input root containing dataset/split/<seq>.pt files with image_paths.",
    )
    parser.add_argument(
        "--egodex-first-frame-root",
        type=Path,
        default=DEFAULT_EGODEX_FIRST_FRAME_ROOT,
        help="Root containing EgoDex first-frame PNGs laid out as part/action/video_id.png.",
    )
    parser.add_argument(
        "--rgb-root",
        type=Path,
        default=None,
        help=(
            "Optional materialized RGB root laid out as "
            "<dataset>/<split>/<seq_name>/<frame_idx>.png. When provided, this "
            "source takes precedence over image paths embedded in H5/HaMeR caches."
        ),
    )
    parser.add_argument("--hamer-cache-mode", choices=["any", "bbx", "auto"], default="bbx")
    parser.add_argument(
        "--use-first-image-background",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reuse sample.first_img as the background for every rendered frame.",
    )
    parser.add_argument(
        "--draw-bbx-comparison",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Draw input condition bbox and predicted mesh projection bbox.",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def sanitize_name(value: str, max_len: int = 48) -> str:
    import re
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("._")
    if not cleaned:
        cleaned = "run"
    return cleaned[:max_len]


def build_output_dir(base_dir: Path, prediction_path: Path, sample_path: Path) -> Path:
    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pred_part = sanitize_name(prediction_path.stem, max_len=32)
    sample_part = sanitize_name(sample_path.stem, max_len=24)
    dir_name = f"render__{pred_part}__{sample_part}__{stamp}"
    return base_dir / dir_name


def _normalize_meta_id(value) -> str:
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return str(value[1])
    return str(value)


def _as_meta_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, (list, tuple)) and value:
        first = value[0]
        if isinstance(first, dict):
            return first
    return {}


def _load_input_sample_info(data_dir: Path) -> dict[str, Any]:
    sample_info_path = data_dir / "input_sample.info.json"
    if not sample_info_path.exists():
        return {}
    with open(sample_info_path, "r") as f:
        return json.load(f)


def _resolve_render_text(sample_info: dict[str, Any], raw_sample: dict[str, Any]) -> str | None:
    info_text = sample_info.get("text")
    if isinstance(info_text, str) and info_text.strip():
        return info_text
    caption = sample_caption_text(raw_sample)
    return caption or None


def _infer_split_from_path(path_value: str | None) -> str | None:
    if not path_value:
        return None
    path = Path(path_value)
    if path.parent.name in PACKAGE_SPLIT_NAMES:
        return path.parent.name
    for part in reversed(path.parts):
        if part in PACKAGE_SPLIT_NAMES:
            return part
    return None


def _infer_split_from_sample_info(sample_info: dict[str, Any] | None) -> str | None:
    if not sample_info:
        return None
    for value in (
        sample_info.get("split"),
        sample_info.get("data_split"),
        _as_meta_dict(sample_info.get("meta")).get("split"),
        _as_meta_dict(sample_info.get("meta")).get("data_split"),
    ):
        if value in PACKAGE_SPLIT_NAMES:
            return str(value)
    for path_key in ("sample_path", "scene_path", "h5_path"):
        split = _infer_split_from_path(sample_info.get(path_key))
        if split is not None:
            return split
    return None


def _infer_package_split(sample_path: Path, sample_info: dict[str, Any] | None = None) -> str | None:
    info_split = _infer_split_from_sample_info(sample_info)
    if info_split is not None:
        return info_split
    split = sample_path.parent.name
    return split if split in PACKAGE_SPLIT_NAMES else None


def _infer_dataset_from_path(path_value: str | None) -> str | None:
    if not path_value:
        return None
    path = Path(path_value)
    for idx, part in enumerate(path.parts):
        if part in PACKAGE_SPLIT_NAMES and idx > 0:
            return path.parts[idx - 1]
    return None


def _infer_dataset_id(
    sample_path: Path,
    raw_sample: dict,
    sample_info: dict[str, Any] | None = None,
) -> str:
    dataset_id = _as_meta_dict(raw_sample.get("meta")).get("dataset_id")
    if dataset_id:
        return str(dataset_id)
    if sample_info:
        dataset_id = _as_meta_dict(sample_info.get("meta")).get("dataset_id")
        if dataset_id:
            return str(dataset_id)
        for path_key in ("sample_path", "scene_path", "h5_path"):
            dataset_id = _infer_dataset_from_path(sample_info.get(path_key))
            if dataset_id:
                return dataset_id
    split = _infer_package_split(sample_path, sample_info)
    if split is not None and sample_path.parent.parent.name:
        return sample_path.parent.parent.name
    return sample_path.parent.name


def _infer_hamer_key(
    sample_path: Path,
    raw_sample: dict,
    sample_info: dict[str, Any] | None = None,
) -> str:
    meta = dict(_as_meta_dict(sample_info.get("meta")) if sample_info else {})
    meta.update(_as_meta_dict(raw_sample.get("meta")))
    dataset_id = meta.get("dataset_id")

    if dataset_id == "hoi4d" and "clip_id" in meta:
        return _normalize_meta_id(meta["clip_id"])
    if dataset_id in {"oakink1", "oakink2", "oakink2clip"} and "seq_idx" in meta:
        return str(meta["seq_idx"])
    if dataset_id == "dexycb":
        if "hamer_seq_idx" in meta:
            return str(_to_int(meta["hamer_seq_idx"]))
        if "seq_idx" in meta:
            return str(_to_int(meta["seq_idx"]))
    if dataset_id == "taco" and "seq_id" in meta:
        return str(meta["seq_id"])

    if sample_info:
        info_sample_path = sample_info.get("sample_path")
        if info_sample_path:
            stem = Path(info_sample_path).stem
            if stem.startswith("seq_"):
                return stem[len("seq_") :]

    stem = sample_path.stem
    if stem.startswith("seq_"):
        return stem[len("seq_") :]
    return stem


def _to_int(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.detach().cpu().item())
    if isinstance(value, np.ndarray):
        return int(value.item())
    return int(value)


def _get_sequence_length(raw_sample: dict) -> int:
    return _to_int(raw_sample["length"])


def _coerce_image_paths(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, list):
                value = decoded
            else:
                value = [value]
        else:
            value = [value]
    elif isinstance(value, Path):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return None

    paths = []
    for item in value:
        if isinstance(item, bytes):
            paths.append(item.decode("utf-8"))
        else:
            paths.append(str(item))
    return paths


def _image_paths_from_sample(
    raw_sample: dict,
    sample_info: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]] | None:
    for source_name, value in (
        ("sample.image_paths", raw_sample.get("image_paths")),
        ("sample.img_paths", raw_sample.get("img_paths")),
        ("sample.meta.image_paths", _as_meta_dict(raw_sample.get("meta")).get("image_paths")),
        ("sample.meta.img_paths", _as_meta_dict(raw_sample.get("meta")).get("img_paths")),
        ("input_sample_info.image_paths", sample_info.get("image_paths") if sample_info else None),
        ("input_sample_info.img_paths", sample_info.get("img_paths") if sample_info else None),
        ("input_sample_info.meta.image_paths", _as_meta_dict(sample_info.get("meta")).get("image_paths") if sample_info else None),
        ("input_sample_info.meta.img_paths", _as_meta_dict(sample_info.get("meta")).get("img_paths") if sample_info else None),
    ):
        image_paths = _coerce_image_paths(value)
        if image_paths:
            return image_paths, {"type": source_name}
    return None


def _sample_metadata_value(
    raw_sample: dict,
    sample_info: dict[str, Any] | None,
    name: str,
) -> Any:
    sample_meta = _as_meta_dict(raw_sample.get("meta"))
    info_meta = _as_meta_dict(sample_info.get("meta")) if sample_info else {}
    for payload in (raw_sample, sample_meta, sample_info or {}, info_meta):
        value = payload.get(name)
        if value is not None:
            return value
    return None


def _materialized_window_bounds(
    raw_sample: dict,
    sample_info: dict[str, Any] | None = None,
) -> tuple[int, int, int] | None:
    source_length_value = _sample_metadata_value(
        raw_sample, sample_info, "source_length"
    )
    window_start_value = _sample_metadata_value(
        raw_sample, sample_info, "window_start"
    )
    window_end_value = _sample_metadata_value(
        raw_sample, sample_info, "window_end"
    )
    if window_start_value is None and window_end_value is None:
        return None

    source_length = (
        _to_int(source_length_value) if source_length_value is not None else None
    )
    window_start = (
        _to_int(window_start_value) if window_start_value is not None else None
    )
    window_end = _to_int(window_end_value) if window_end_value is not None else None
    if source_length is None or window_start is None or window_end is None:
        raise RuntimeError(
            "Incomplete materialized-window metadata for background image paths: "
            f"source_length={source_length}, window_start={window_start}, "
            f"window_end={window_end}"
        )

    seq_len = _get_sequence_length(raw_sample)
    if not 0 <= window_start < window_end <= source_length:
        raise RuntimeError(
            "Invalid materialized-window metadata for background image paths: "
            f"source_length={source_length}, window=[{window_start},{window_end})"
        )
    if window_end - window_start != seq_len:
        raise RuntimeError(
            "Materialized-window length does not match the render package: "
            f"window={window_end - window_start}, package={seq_len}"
        )
    return source_length, window_start, window_end


def _load_rgb_root_image_paths(
    sample_path: Path,
    raw_sample: dict,
    rgb_root: Path,
    sample_info: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Resolve a materialized per-sequence RGB cache by package identity."""
    split = _infer_package_split(sample_path, sample_info)
    if split is None:
        raise RuntimeError("Unable to infer package split for --rgb-root")

    package_h5 = None
    if sample_info:
        package_h5 = sample_info.get("sample_path") or sample_info.get("h5_path")
    original_source_h5 = _sample_metadata_value(raw_sample, sample_info, "source_file")
    identity_h5 = original_source_h5 or package_h5
    seq_name = Path(str(identity_h5)).stem if identity_h5 else sample_path.stem
    if not seq_name.startswith("seq_"):
        seq_name = f"seq_{seq_name}"

    dataset_candidates: list[str] = []
    for dataset_id in (
        _infer_dataset_from_path(str(identity_h5)) if identity_h5 else None,
        _infer_dataset_id(sample_path, raw_sample, sample_info),
        _infer_dataset_from_path(str(package_h5)) if package_h5 else None,
    ):
        if dataset_id and dataset_id not in dataset_candidates:
            dataset_candidates.append(dataset_id)

    seq_len = _get_sequence_length(raw_sample)
    window_bounds = _materialized_window_bounds(raw_sample, sample_info)
    frame_offset = window_bounds[1] if window_bounds is not None else 0
    checked: list[str] = []
    extensions = (".png", ".jpg", ".jpeg", ".webp")
    for dataset_id in dataset_candidates:
        seq_dir = Path(rgb_root) / dataset_id / split / seq_name
        if not seq_dir.is_dir():
            checked.append(f"{seq_dir} (missing)")
            continue

        image_paths: list[str] = []
        missing: list[int] = []
        for frame_idx in range(frame_offset, frame_offset + seq_len):
            frame_path = next(
                (
                    seq_dir / f"{frame_idx:06d}{extension}"
                    for extension in extensions
                    if (seq_dir / f"{frame_idx:06d}{extension}").is_file()
                ),
                None,
            )
            if frame_path is None:
                missing.append(frame_idx)
            else:
                image_paths.append(str(frame_path))

        if not missing:
            return image_paths, {
                "type": "rgb_root",
                "root": str(Path(rgb_root)),
                "sequence_dir": str(seq_dir),
                "offset": frame_offset,
            }
        preview = ",".join(str(index) for index in missing[:8])
        checked.append(f"{seq_dir} (missing frame indices: {preview})")

    details = "\n  ".join(checked)
    raise FileNotFoundError(f"Unable to resolve --rgb-root frames:\n  {details}")


def _background_h5_candidates(
    sample_info: dict[str, Any] | None,
) -> list[Path]:
    if not sample_info or not sample_info.get("sample_path"):
        return []

    source_path = Path(str(sample_info["sample_path"]))
    candidates = [source_path]
    for parent in source_path.parents:
        if parent.name not in {"mano_hand_transl_v5", "ego"}:
            continue
        try:
            relative_path = source_path.relative_to(parent)
        except ValueError:
            continue
        candidates.append(parent.parent / "ego_img" / relative_path)

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate not in seen:
            unique_candidates.append(candidate)
            seen.add(candidate)
    return unique_candidates


def _load_background_h5_image_paths(
    sample_path: Path,
    raw_sample: dict,
    sample_info: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    import h5py

    dataset_id = _infer_dataset_id(sample_path, raw_sample, sample_info)
    candidates = _background_h5_candidates(sample_info)
    checked = []
    for candidate in candidates:
        if not candidate.is_file():
            checked.append(f"{candidate} (missing)")
            continue
        try:
            with h5py.File(candidate, "r") as h5_file:
                for key in ("image_paths", "img_paths", "meta/image_paths", "meta/img_paths"):
                    if key not in h5_file:
                        continue
                    image_paths = _coerce_image_paths(h5_file[key][()])
                    if not image_paths:
                        continue
                    image_paths, offset = _slice_image_paths_for_sample(
                        image_paths,
                        raw_sample,
                        dataset_id,
                        sample_info,
                    )
                    return image_paths, {
                        "type": "background_h5",
                        "path": str(candidate),
                        "key": key,
                        "offset": offset,
                    }
            checked.append(f"{candidate} (no image path dataset)")
        except (OSError, RuntimeError, ValueError) as exc:
            checked.append(f"{candidate} ({exc})")

    details = "\n  ".join(checked) if checked else "no source H5 path in input_sample.info.json"
    raise FileNotFoundError(f"Unable to locate per-frame RGB paths in a background H5:\n  {details}")


def _egodex_first_frame_paths(
    raw_sample: dict,
    first_frame_root: Path,
    sample_info: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]] | None:
    first_frame_root = Path(first_frame_root)
    meta = dict(_as_meta_dict(sample_info.get("meta")) if sample_info else {})
    meta.update(_as_meta_dict(raw_sample.get("meta")))
    if meta.get("dataset_id") != "egodex":
        return None

    sequence_id = meta.get("sequence_id")
    if sequence_id:
        rel_path = Path(str(sequence_id)).with_suffix(".png")
        candidate = first_frame_root / rel_path
        if candidate.is_file():
            seq_len = _get_sequence_length(raw_sample)
            return [str(candidate)] * seq_len, {
                "type": "egodex_first_frame",
                "path": str(candidate),
                "reused_for_all_frames": True,
            }

    seq_idx = meta.get("seq_idx")
    if seq_idx is not None:
        matches = sorted(first_frame_root.rglob(f"{_to_int(seq_idx)}.png"))
        if len(matches) == 1:
            seq_len = _get_sequence_length(raw_sample)
            return [str(matches[0])] * seq_len, {
                "type": "egodex_first_frame",
                "path": str(matches[0]),
                "reused_for_all_frames": True,
            }

    return None


def _infer_first_frame_offset(raw_sample: dict, sample_info: dict[str, Any] | None = None) -> int | None:
    sample_meta = _as_meta_dict(raw_sample.get("meta"))
    info_meta = _as_meta_dict(sample_info.get("meta")) if sample_info else {}
    for meta in (sample_meta, info_meta):
        for key in ("first_frame_offset", "raw_frame_offset", "raw_frame_start", "hamer_first_frame_offset"):
            if key in meta:
                return _to_int(meta[key])
        for key in ("raw_frame_ids", "frame_ids"):
            image_frame_ids = meta.get(key)
            if image_frame_ids is not None:
                frame_ids = torch.as_tensor(image_frame_ids)
                if frame_ids.numel() > 0:
                    return int(frame_ids.reshape(-1)[0].item())
    return None


def _materialized_window_image_path_offset(
    image_path_count: int,
    raw_sample: dict,
    sample_info: dict[str, Any] | None = None,
) -> int | None:
    """Resolve a temporal window inside a full-source image-path list."""
    window_bounds = _materialized_window_bounds(raw_sample, sample_info)
    if window_bounds is None:
        return None
    source_length, window_start, _ = window_bounds

    # A source-length list is already package-relative, regardless of any
    # first_frame_offset inherited from the unsliced source package.
    if image_path_count == source_length:
        return window_start

    source_offset = _infer_first_frame_offset(raw_sample, sample_info)
    if source_offset is None:
        raise RuntimeError(
            "Full image-path list is longer than source_length but has no "
            "first-frame offset"
        )
    if source_offset < 0 or source_offset + source_length > image_path_count:
        raise RuntimeError(
            "Source package does not fit inside the full image-path list: "
            f"offset={source_offset}, source_length={source_length}, "
            f"image_paths={image_path_count}"
        )
    return source_offset + window_start


def _slice_image_paths_for_sample(
    image_paths: list[str],
    raw_sample: dict,
    dataset_id: str,
    sample_info: dict[str, Any] | None = None,
) -> tuple[list[str], int]:
    seq_len = _get_sequence_length(raw_sample)
    if len(image_paths) == seq_len:
        return image_paths, 0
    if len(image_paths) < seq_len:
        raise RuntimeError(
            f"Background image path length mismatch: package={seq_len}, image_paths={len(image_paths)}"
        )

    offset = _materialized_window_image_path_offset(
        len(image_paths),
        raw_sample,
        sample_info,
    )
    if offset is None:
        offset = _infer_first_frame_offset(raw_sample, sample_info)
    if offset is None:
        if dataset_id != "dexycb":
            raise RuntimeError(
                f"Background image path length mismatch: package={seq_len}, image_paths={len(image_paths)}"
            )
        offset = len(image_paths) - seq_len

    if offset < 0 or offset + seq_len > len(image_paths):
        raise RuntimeError(
            f"Invalid background image path slice: offset={offset}, package={seq_len}, image_paths={len(image_paths)}"
        )
    return image_paths[offset : offset + seq_len], offset


def _find_hamer_file(
    sample_path: Path,
    raw_sample: dict,
    hamer_root: Path,
    hamer_cache_mode: str,
    sample_info: dict[str, Any] | None = None,
) -> Path:
    dataset_id = _infer_dataset_id(sample_path, raw_sample, sample_info)
    split = _infer_package_split(sample_path, sample_info)
    key = _infer_hamer_key(sample_path, raw_sample, sample_info)
    dataset_root = hamer_root / dataset_id

    mode_names = ("bbx", "auto") if hamer_cache_mode == "any" else (hamer_cache_mode,)
    candidates: list[Path] = []
    if split is not None:
        candidates.extend(dataset_root / split / mode / f"{key}.pt" for mode in mode_names)
    for mode in mode_names:
        candidates.extend(dataset_root.rglob(f"{mode}/{key}.pt"))
    candidates.extend(dataset_root.rglob(f"{key}.pt"))

    existing_candidates: list[Path] = []
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            existing_candidates.append(candidate)

    if split is not None:
        split_candidates = []
        for candidate in existing_candidates:
            try:
                candidate_split = candidate.relative_to(dataset_root).parts[0]
            except ValueError:
                candidate_split = None
            if candidate_split == split:
                split_candidates.append(candidate)
        existing_candidates = split_candidates

    if len(existing_candidates) == 1:
        return existing_candidates[0]

    if existing_candidates:
        expected_len = _get_sequence_length(raw_sample)
        sample_meta = _as_meta_dict(raw_sample.get("meta"))
        matched: list[Path] = []
        for candidate in existing_candidates:
            try:
                candidate_data = load_pt(candidate)
            except Exception as exc:
                print(f"Warning: failed to inspect HaMeR candidate {candidate}: {exc}")
                continue

            image_paths = candidate_data.get("image_paths") or []
            try:
                candidate_len = _to_int(candidate_data.get("length", len(image_paths)))
            except Exception:
                candidate_len = len(image_paths)
            if candidate_len < expected_len or len(image_paths) < expected_len:
                continue
            try:
                _slice_image_paths_for_sample(
                    [str(path) for path in image_paths],
                    raw_sample,
                    dataset_id,
                    sample_info,
                )
            except RuntimeError:
                continue

            candidate_meta = candidate_data.get("meta", {})
            if candidate_meta.get("dataset_id") != dataset_id:
                continue

            sample_is_ego = sample_meta.get("is_ego")
            candidate_cam = candidate_meta.get("camID")
            if sample_is_ego is not None and bool(sample_is_ego) != (candidate_cam == "ego"):
                continue

            matched.append(candidate)

        if len(matched) == 1:
            return matched[0]

        candidate_list = "\n  ".join(str(path) for path in existing_candidates)
        if not matched:
            raise RuntimeError(
                "Found HaMeR candidates, but none match the sample metadata: "
                f"dataset={dataset_id}, key={key}, length={expected_len}, candidates=\n  {candidate_list}"
            )
        matched_list = "\n  ".join(str(path) for path in matched)
        raise RuntimeError(
            "Multiple HaMeR candidates match the sample metadata; pass a sample from a split directory "
            f"or disambiguate the cache. dataset={dataset_id}, key={key}, matches=\n  {matched_list}"
        )

    raise FileNotFoundError(
        f"Unable to locate HaMeR file: dataset={dataset_id}, split={split}, key={key}, hamer_root={hamer_root}"
    )


def _load_hamer_image_paths(
    sample_path: Path,
    raw_sample: dict,
    hamer_root: Path,
    hamer_cache_mode: str,
    sample_info: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    dataset_id = _infer_dataset_id(sample_path, raw_sample, sample_info)
    hamer_path = _find_hamer_file(
        sample_path,
        raw_sample,
        hamer_root=hamer_root,
        hamer_cache_mode=hamer_cache_mode,
        sample_info=sample_info,
    )
    hamer_data = load_pt(hamer_path)
    image_paths = hamer_data.get("image_paths")
    if not image_paths:
        raise KeyError(f"HaMeR file does not contain image_paths: {hamer_path}")

    image_paths, offset = _slice_image_paths_for_sample(
        [str(path) for path in image_paths],
        raw_sample,
        dataset_id,
        sample_info,
    )
    return image_paths, {"type": "hamer_cache", "path": str(hamer_path), "offset": offset}


def _find_hamer_input_file(
    sample_path: Path,
    raw_sample: dict,
    hamer_input_root: Path,
    sample_info: dict[str, Any] | None = None,
) -> Path:
    dataset_id = _infer_dataset_id(sample_path, raw_sample, sample_info)
    split = _infer_package_split(sample_path, sample_info)
    key = _infer_hamer_key(sample_path, raw_sample, sample_info)
    dataset_root = hamer_input_root / dataset_id

    candidates: list[Path] = []
    if split is not None:
        candidates.append(dataset_root / split / f"{key}.pt")
    candidates.extend(dataset_root.rglob(f"{key}.pt"))

    existing_candidates: list[Path] = []
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            existing_candidates.append(candidate)

    if split is not None:
        filtered_candidates = []
        for candidate in existing_candidates:
            try:
                candidate_split = candidate.relative_to(dataset_root).parts[0]
            except ValueError:
                candidate_split = None
            if candidate_split == split:
                filtered_candidates.append(candidate)
        existing_candidates = filtered_candidates

    if len(existing_candidates) == 1:
        return existing_candidates[0]
    if existing_candidates:
        candidate_list = "\n  ".join(str(path) for path in existing_candidates)
        raise RuntimeError(
            "Multiple HaMeR input candidates match the sample metadata; "
            f"dataset={dataset_id}, split={split}, key={key}, matches=\n  {candidate_list}"
        )

    raise FileNotFoundError(
        f"Unable to locate HaMeR input file: dataset={dataset_id}, split={split}, "
        f"key={key}, hamer_input_root={hamer_input_root}"
    )


def _load_hamer_input_image_paths(
    sample_path: Path,
    raw_sample: dict,
    hamer_input_root: Path,
    sample_info: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    dataset_id = _infer_dataset_id(sample_path, raw_sample, sample_info)
    hamer_input_path = _find_hamer_input_file(
        sample_path,
        raw_sample,
        hamer_input_root=hamer_input_root,
        sample_info=sample_info,
    )
    hamer_input_data = load_pt(hamer_input_path)
    image_paths = _coerce_image_paths(hamer_input_data.get("image_paths"))
    if not image_paths:
        raise KeyError(f"HaMeR input file does not contain image_paths: {hamer_input_path}")

    image_paths, offset = _slice_image_paths_for_sample(
        image_paths,
        raw_sample,
        dataset_id,
        sample_info,
    )
    return image_paths, {"type": "hamer_input", "path": str(hamer_input_path), "offset": offset}


def _load_background_image_paths(
    sample_path: Path,
    raw_sample: dict,
    hamer_root: Path,
    hamer_input_root: Path,
    hamer_cache_mode: str,
    egodex_first_frame_root: Path,
    rgb_root: Path | None = None,
    sample_info: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    dataset_id = _infer_dataset_id(sample_path, raw_sample, sample_info)

    if rgb_root is not None:
        return _load_rgb_root_image_paths(
            sample_path,
            raw_sample,
            rgb_root,
            sample_info=sample_info,
        )

    sample_paths = _image_paths_from_sample(raw_sample, sample_info)
    if sample_paths is not None:
        image_paths, source = sample_paths
        image_paths, offset = _slice_image_paths_for_sample(image_paths, raw_sample, dataset_id, sample_info)
        source["offset"] = offset
        return image_paths, source

    errors = []
    try:
        return _load_background_h5_image_paths(
            sample_path,
            raw_sample,
            sample_info=sample_info,
        )
    except (FileNotFoundError, KeyError, RuntimeError) as exc:
        errors.append(f"background_h5: {exc}")

    egodex_paths = _egodex_first_frame_paths(raw_sample, egodex_first_frame_root, sample_info)
    if egodex_paths is not None:
        return egodex_paths

    try:
        return _load_hamer_image_paths(
            sample_path,
            raw_sample,
            hamer_root,
            hamer_cache_mode,
            sample_info=sample_info,
        )
    except (FileNotFoundError, KeyError, RuntimeError) as exc:
        errors.append(f"hamer_cache: {exc}")

    try:
        return _load_hamer_input_image_paths(
            sample_path,
            raw_sample,
            hamer_input_root,
            sample_info=sample_info,
        )
    except (FileNotFoundError, KeyError, RuntimeError) as exc:
        errors.append(f"hamer_input: {exc}")

    raise RuntimeError("Unable to resolve background image paths:\n  " + "\n  ".join(errors))


def _load_rgb_image(path: str | Path) -> np.ndarray:
    import cv2
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _select_camera_intrinsics(raw_sample: dict, frame_idx: int) -> np.ndarray:
    if "K_fullimg" not in raw_sample:
        raise KeyError("Sample does not contain K_fullimg")
    K = torch.as_tensor(raw_sample["K_fullimg"], dtype=torch.float32).cpu().numpy()
    if K.ndim == 2:
        return K
    if K.ndim == 3:
        return K[frame_idx]
    raise ValueError(f"Unexpected K_fullimg shape: {tuple(K.shape)}")


def _select_background_frame(
    raw_sample: dict,
    frame_idx: int,
    background_image_paths: list[str] | None = None,
    background_frame_idx: int = 0,
    use_first_image_background: bool = False,
) -> np.ndarray | None:
    if use_first_image_background:
        if "first_img" not in raw_sample:
            raise KeyError("--use-first-image-background requires sample.first_img")
        return torch.as_tensor(raw_sample["first_img"], dtype=torch.uint8).cpu().numpy()
    if "imgseq" in raw_sample:
        imgseq = torch.as_tensor(raw_sample["imgseq"], dtype=torch.uint8).cpu().numpy()
        return imgseq[background_frame_idx]
    if background_image_paths is not None:
        return _load_rgb_image(background_image_paths[background_frame_idx])
    if background_frame_idx == 0 and "first_img" in raw_sample:
        return torch.as_tensor(raw_sample["first_img"], dtype=torch.uint8).cpu().numpy()
    return None


def _resolve_render_mode(sample_info: dict[str, Any], raw_sample: dict[str, Any]) -> str | None:
    mode = sample_info.get("mode", raw_sample.get("mode"))
    if isinstance(mode, bytes):
        mode = mode.decode("utf-8")
    if mode is None:
        return None
    return str(mode)


def _background_frame_index(render_mode: str | None, frame_idx: int, use_per_frame_background: bool) -> int:
    if use_per_frame_background or render_mode == "reconstruction":
        return frame_idx
    return 0


def _hand_valid_for_frame(raw_sample: dict[str, Any], frame_idx: int) -> np.ndarray:
    mask = raw_sample.get("mask", {})
    hand_valid_mask = mask.get("hand_valid_mask")
    if hand_valid_mask is None:
        bbx_xys = torch.as_tensor(raw_sample["bbx_xys"])
        hand_valid = bbx_xys[frame_idx, :, 2] > 0
    else:
        hand_valid = torch.as_tensor(hand_valid_mask[frame_idx])
    return hand_valid.detach().cpu().numpy().astype(bool)


def _first_valid_frame_idx(raw_sample: dict[str, Any], frame_indices: list[int]) -> int | None:
    for frame_idx in frame_indices:
        if bool(np.any(_hand_valid_for_frame(raw_sample, frame_idx))):
            return frame_idx
    return None


def _project_points(points_xyz: np.ndarray, K: np.ndarray) -> np.ndarray:
    points_xyz = np.asarray(points_xyz, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)
    z = points_xyz[..., 2:3]
    z_safe = np.clip(z, 1e-6, None)
    u = points_xyz[..., 0:1] / z_safe * K[0, 0] + K[0, 2]
    v = points_xyz[..., 1:2] / z_safe * K[1, 1] + K[1, 2]
    return np.concatenate([u, v], axis=-1)


def _draw_joints_overlay(
    background_rgb: np.ndarray,
    joints_frame: np.ndarray,
    hand_valid: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    import cv2
    canvas = np.ascontiguousarray(np.asarray(background_rgb, dtype=np.uint8).copy())
    hand_colors = {0: (0, 220, 0), 1: (255, 80, 0)}

    for hand_idx in range(min(len(hand_valid), joints_frame.shape[0])):
        if not bool(hand_valid[hand_idx]):
            continue
        joints_xyz = np.asarray(joints_frame[hand_idx], dtype=np.float32)
        joints_uv = _project_points(joints_xyz, K)
        z = joints_xyz[:, 2]
        color = hand_colors.get(hand_idx, (255, 255, 255))
        for joint_idx, (uv, depth) in enumerate(zip(joints_uv, z)):
            if not np.isfinite(uv).all() or float(depth) <= 0.0:
                continue
            pt = tuple(np.round(uv).astype(np.int32))
            cv2.circle(canvas, pt, 3, color, -1)
            cv2.putText(canvas, str(joint_idx), (pt[0] + 3, pt[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)
    return canvas


def _extract_text_coords(text: str | None) -> list[tuple[float, float]]:
    if not text:
        return []
    coords: list[tuple[float, float]] = []
    for match in re.finditer(r"<\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*>", text):
        coords.append((float(match.group(1)), float(match.group(2))))
    return coords


def _draw_text_coords(image_rgb: np.ndarray, coords: list[tuple[float, float]]) -> np.ndarray:
    if not coords:
        return image_rgb

    import cv2

    canvas = np.ascontiguousarray(np.asarray(image_rgb, dtype=np.uint8).copy())
    height, width = canvas.shape[:2]
    for coord_idx, (x_norm, y_norm) in enumerate(coords):
        x = int(round(float(np.clip(x_norm, 0.0, 1.0)) * (width - 1)))
        y = int(round(float(np.clip(y_norm, 0.0, 1.0)) * (height - 1)))
        pt = (x, y)
        cv2.circle(canvas, pt, 8, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(canvas, pt, 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.drawMarker(canvas, pt, (0, 0, 0), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2, line_type=cv2.LINE_AA)
        cv2.drawMarker(canvas, pt, (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=1, line_type=cv2.LINE_AA)
        if len(coords) > 1:
            cv2.putText(
                canvas,
                str(coord_idx + 1),
                (min(x + 9, width - 1), max(y - 9, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                str(coord_idx + 1),
                (min(x + 9, width - 1), max(y - 9, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return canvas


def _projected_mesh_bbx(verts_xyz: np.ndarray, K: np.ndarray) -> np.ndarray | None:
    verts_xyz = np.asarray(verts_xyz, dtype=np.float32)
    valid = np.isfinite(verts_xyz).all(axis=-1) & (verts_xyz[:, 2] > 1e-6)
    if not np.any(valid):
        return None
    uv = _project_points(verts_xyz[valid], K)
    finite = np.isfinite(uv).all(axis=-1)
    if not np.any(finite):
        return None
    uv = uv[finite]
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])


def _draw_bbx_comparison(
    image_rgb: np.ndarray,
    target_bbx_xys: np.ndarray,
    verts_frame: np.ndarray,
    valid_hands: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    import cv2

    image = np.ascontiguousarray(image_rgb.copy())
    target_colors = ((45, 220, 255), (255, 190, 45))
    for hand_idx in range(2):
        if not bool(valid_hands[hand_idx]):
            continue
        cx, cy, size = np.asarray(target_bbx_xys[hand_idx], dtype=np.float32)
        if size > 0:
            half = size * 0.5
            cv2.rectangle(
                image,
                (int(round(cx - half)), int(round(cy - half))),
                (int(round(cx + half)), int(round(cy + half))),
                target_colors[hand_idx],
                3,
                cv2.LINE_AA,
            )
    return image


def _bbx_follow_metrics(
    target_bbx_xys: np.ndarray,
    verts_frame: np.ndarray,
    valid_hands: np.ndarray,
    K: np.ndarray,
) -> list[dict[str, Any]]:
    metrics = []
    for hand_idx, hand_name in enumerate(("left", "right")):
        if not bool(valid_hands[hand_idx]):
            continue
        cx, cy, size = np.asarray(target_bbx_xys[hand_idx], dtype=np.float32)
        pred = _projected_mesh_bbx(verts_frame[hand_idx], K)
        if size <= 0 or pred is None:
            continue
        target = np.array(
            [cx - size * 0.5, cy - size * 0.5, cx + size * 0.5, cy + size * 0.5],
            dtype=np.float32,
        )
        inter_lt = np.maximum(target[:2], pred[:2])
        inter_rb = np.minimum(target[2:], pred[2:])
        inter_wh = np.maximum(inter_rb - inter_lt, 0.0)
        inter = float(inter_wh[0] * inter_wh[1])
        target_area = float(max(target[2] - target[0], 0.0) * max(target[3] - target[1], 0.0))
        pred_area = float(max(pred[2] - pred[0], 0.0) * max(pred[3] - pred[1], 0.0))
        union = target_area + pred_area - inter
        pred_center = (pred[:2] + pred[2:]) * 0.5
        pred_size = float(max(pred[2] - pred[0], pred[3] - pred[1]))
        metrics.append(
            {
                "hand": hand_name,
                "iou": inter / union if union > 0 else 0.0,
                "center_error_px": float(np.linalg.norm(pred_center - np.array([cx, cy]))),
                "center_error_over_target_size": (
                    float(np.linalg.norm(pred_center - np.array([cx, cy]))) / float(size)
                ),
                "pred_size_over_target_size": pred_size / float(size),
                "target_xyxy": target.tolist(),
                "pred_xyxy": pred.tolist(),
            }
        )
    return metrics


def save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    import cv2
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    image_rgb = np.ascontiguousarray(image_rgb)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def save_rgb_video(path: Path, frames_rgb: list[np.ndarray], fps: float) -> None:
    write_browser_compatible_rgb_video(path, frames_rgb, fps)


LEFT_COLOR = np.array([0.55, 0.4, 0.9])
RIGHT_COLOR = np.array([0.9, 0.4, 0.55])
GT_LEFT_COLOR = np.array([0.20, 0.85, 0.45])
GT_RIGHT_COLOR = np.array([0.95, 0.78, 0.22])
GT_OVERLAY_ALPHA = 0.45


def _to_tensor(value: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().cpu().to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


def _ensure_batched(value: torch.Tensor, batched_ndim: int) -> torch.Tensor:
    if value.ndim == batched_ndim - 1:
        return value.unsqueeze(0)
    return value


def _batched_raw_extrinsics(
    raw_sample: dict[str, Any],
    reference: torch.Tensor,
    batch: int,
    frames: int,
) -> torch.Tensor:
    if "T_w2c_raw" not in raw_sample:
        raise KeyError("Sample does not contain T_w2c_raw required for c0 anchoring.")
    extrinsics = _to_tensor(raw_sample["T_w2c_raw"]).to(reference)
    if extrinsics.ndim == 3:
        extrinsics = extrinsics.unsqueeze(0)
    if extrinsics.ndim != 4 or extrinsics.shape[-2:] != (4, 4):
        raise ValueError(
            "Expected T_w2c_raw shape (F,4,4) or (B,F,4,4), got "
            f"{tuple(extrinsics.shape)}"
        )
    if extrinsics.shape[0] == 1 and batch > 1:
        extrinsics = extrinsics.expand(batch, -1, -1, -1)
    if extrinsics.shape[:2] != (batch, frames):
        raise ValueError(
            f"T_w2c_raw shape {tuple(extrinsics.shape)} does not match "
            f"batch/frames={(batch, frames)}"
        )
    return extrinsics


def _camera_global_orientations_to_first_raw_camera(
    global_orient_c: torch.Tensor,
    raw_sample: dict[str, Any],
) -> torch.Tensor:
    """Rotate per-frame camera orientations into the fixed raw camera-0 frame."""
    if global_orient_c.ndim != 4 or global_orient_c.shape[-1] != 3:
        raise ValueError(
            "Expected camera orientations with shape (B,F,H,3), got "
            f"{tuple(global_orient_c.shape)}"
        )
    batch, frames = global_orient_c.shape[:2]
    extrinsics = _batched_raw_extrinsics(
        raw_sample,
        global_orient_c,
        batch,
        frames,
    )
    transform_c0_from_ct = extrinsics[:, :1] @ torch.linalg.inv(extrinsics)
    rotation_c0_from_ct = transform_c0_from_ct[:, :, :3, :3]
    rotation_c0 = torch.einsum(
        "bfij,bfhjk->bfhik",
        rotation_c0_from_ct.to(global_orient_c),
        axis_angle_to_matrix(global_orient_c),
    )
    return matrix_to_axis_angle(rotation_c0).to(global_orient_c)


def _as_batched_hand_mask(
    value: Any,
    *,
    batch: int,
    frames: int,
    hands: int,
    name: str,
    device: torch.device,
) -> torch.Tensor:
    mask = torch.as_tensor(value, device=device, dtype=torch.bool)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.shape[0] == 1 and batch > 1:
        mask = mask.expand(batch, -1, -1)
    if tuple(mask.shape) != (batch, frames, hands):
        raise ValueError(
            f"Expected {name} shape {(batch, frames, hands)}, got {tuple(mask.shape)}"
        )
    return mask


def _nearest_valid_pred_anchor_frame_indices(
    raw_sample: dict[str, Any],
    prediction: dict[str, Any],
    preferred_frame_idx: int = 0,
) -> torch.Tensor:
    """Choose the closest usable direct-camera anchor independently for each hand."""
    pred_params_c = prediction.get("pred_mano_params_c")
    if not isinstance(pred_params_c, dict) or "transl" not in pred_params_c:
        raise KeyError(
            "--c0-anchor-source pred requires prediction.pred_mano_params_c.transl"
        )
    pred_transl_c = _ensure_batched(_to_tensor(pred_params_c["transl"]), 4)
    if pred_transl_c.ndim != 4 or pred_transl_c.shape[-1] != 3:
        raise ValueError(
            "Expected predicted camera translation shape (B,F,H,3), got "
            f"{tuple(pred_transl_c.shape)}"
        )
    batch, frames, hands, _ = pred_transl_c.shape
    if not 0 <= preferred_frame_idx < frames:
        raise IndexError(
            f"preferred_frame_idx={preferred_frame_idx} out of range for frames={frames}"
        )

    valid = torch.isfinite(pred_transl_c).all(dim=-1) & (pred_transl_c[..., 2] > 0)
    mask_payload = raw_sample.get("mask", {})
    if isinstance(mask_payload, dict):
        for key in ("hand_valid_mask", "has_bbx_mask", "has_f_imgseq_mask"):
            value = mask_payload.get(key)
            if value is not None:
                valid &= _as_batched_hand_mask(
                    value,
                    batch=batch,
                    frames=frames,
                    hands=hands,
                    name=f"mask.{key}",
                    device=pred_transl_c.device,
                )

    bbx_xys = raw_sample.get("bbx_xys")
    if bbx_xys is not None:
        boxes = _ensure_batched(_to_tensor(bbx_xys), 4).to(pred_transl_c)
        if tuple(boxes.shape) != (batch, frames, hands, 3):
            raise ValueError(
                f"Expected bbx_xys shape {(batch, frames, hands, 3)}, "
                f"got {tuple(boxes.shape)}"
            )
        valid &= torch.isfinite(boxes).all(dim=-1) & (boxes[..., 2] > 0)

    indices = torch.empty((batch, hands), dtype=torch.long, device=pred_transl_c.device)
    active = torch.ones_like(valid)
    if isinstance(mask_payload, dict) and mask_payload.get("hand_valid_mask") is not None:
        active = _as_batched_hand_mask(
            mask_payload["hand_valid_mask"],
            batch=batch,
            frames=frames,
            hands=hands,
            name="mask.hand_valid_mask",
            device=pred_transl_c.device,
        )
    for batch_idx in range(batch):
        for hand_idx in range(hands):
            candidates = torch.nonzero(
                valid[batch_idx, :, hand_idx],
                as_tuple=False,
            ).flatten()
            if candidates.numel() == 0:
                if not bool(active[batch_idx, :, hand_idx].any()):
                    indices[batch_idx, hand_idx] = preferred_frame_idx
                    continue
                raise RuntimeError(
                    "No valid predicted camera anchor for "
                    f"batch={batch_idx}, hand={hand_idx}; check bbox/feature masks."
                )
            distance = (candidates - preferred_frame_idx).abs()
            indices[batch_idx, hand_idx] = candidates[distance.argmin()]
    return indices


def _gather_per_hand_frame(
    sequence: torch.Tensor,
    frame_indices: torch.Tensor,
) -> torch.Tensor:
    if sequence.ndim < 3:
        raise ValueError(f"Expected sequence shape (B,F,H,...), got {tuple(sequence.shape)}")
    batch, _, hands = sequence.shape[:3]
    frame_indices = frame_indices.to(device=sequence.device, dtype=torch.long)
    if tuple(frame_indices.shape) != (batch, hands):
        raise ValueError(
            f"Expected per-hand frame indices {(batch, hands)}, got "
            f"{tuple(frame_indices.shape)}"
        )
    batch_indices = torch.arange(batch, device=sequence.device)[:, None].expand(-1, hands)
    hand_indices = torch.arange(hands, device=sequence.device)[None].expand(batch, -1)
    return sequence[batch_indices, frame_indices, hand_indices]


def _pred_camera_global_orientations_in_first_raw_camera(
    prediction: dict[str, Any],
    raw_sample: dict[str, Any],
    reference: torch.Tensor,
) -> torch.Tensor:
    decode_dict = prediction.get("decode_dict")
    pred_params_c = prediction.get("pred_mano_params_c")
    if isinstance(decode_dict, dict) and "global_orient_c" in decode_dict:
        global_orient_value = decode_dict["global_orient_c"]
    elif isinstance(pred_params_c, dict) and "global_orient" in pred_params_c:
        global_orient_value = pred_params_c["global_orient"]
    else:
        raise KeyError(
            "--c0-anchor-source pred requires decode_dict.global_orient_c or "
            "prediction.pred_mano_params_c.global_orient"
        )

    global_orient_c = _ensure_batched(_to_tensor(global_orient_value), 4).to(reference)
    return _camera_global_orientations_to_first_raw_camera(
        global_orient_c,
        raw_sample,
    )


def _pred_camera_translations_in_affine_c0(
    prediction: dict[str, Any],
    raw_sample: dict[str, Any],
    reference: torch.Tensor,
    endecoder: MANOEnDecoder,
    hand_pose: torch.Tensor,
    betas: torch.Tensor,
) -> torch.Tensor:
    """Convert direct-camera MANO roots to the endecoder's affine c0 code."""
    decode_dict = prediction.get("decode_dict")
    pred_params_c = prediction.get("pred_mano_params_c")
    if isinstance(decode_dict, dict) and "global_orient_c" in decode_dict:
        global_orient_value = decode_dict["global_orient_c"]
    elif isinstance(pred_params_c, dict) and "global_orient" in pred_params_c:
        global_orient_value = pred_params_c["global_orient"]
    else:
        raise KeyError(
            "--c0-anchor-source pred requires decode_dict.global_orient_c or "
            "prediction.pred_mano_params_c.global_orient"
        )
    if not isinstance(pred_params_c, dict) or "transl" not in pred_params_c:
        raise KeyError(
            "--c0-anchor-source pred requires prediction.pred_mano_params_c.transl"
        )

    global_orient_c = _ensure_batched(_to_tensor(global_orient_value), 4).to(reference)
    transl_c = _ensure_batched(_to_tensor(pred_params_c["transl"]), 4).to(reference)
    _, transl_w = _camera_mano_root_params_to_world(
        global_orient_c,
        transl_c,
        hand_pose.to(reference),
        betas.to(reference),
        raw_sample,
        endecoder,
    )
    return _world_mano_translations_to_affine_c0(transl_w, raw_sample)


def _merge_hands(
    verts_frame: np.ndarray,
    valid_hands: np.ndarray,
    left_faces: np.ndarray,
    right_faces: np.ndarray,
    left_color: np.ndarray = LEFT_COLOR,
    right_color: np.ndarray = RIGHT_COLOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Merge left and right hand meshes for rendering."""
    merged_verts: list[np.ndarray] = []
    merged_faces: list[np.ndarray] = []
    merged_colors: list[np.ndarray] = []
    rendered_hands: list[str] = []
    vert_offset = 0

    hand_specs = [
        ("left", 0, left_faces, left_color),
        ("right", 1, right_faces, right_color),
    ]
    for name, hand_idx, faces, color in hand_specs:
        if not bool(valid_hands[hand_idx]):
            continue
        verts = np.asarray(verts_frame[hand_idx], dtype=np.float32)
        faces_arr = np.asarray(faces, dtype=np.int32) + vert_offset
        colors = np.broadcast_to(color[None, :], (verts.shape[0], 3)).copy()
        merged_verts.append(verts)
        merged_faces.append(faces_arr)
        merged_colors.append(colors)
        rendered_hands.append(name)
        vert_offset += verts.shape[0]

    if not merged_verts:
        raise RuntimeError("No valid hands to render")

    return (
        np.concatenate(merged_verts, axis=0),
        np.concatenate(merged_faces, axis=0),
        np.concatenate(merged_colors, axis=0),
        rendered_hands,
    )


def _make_colored_mesh_tensors(
    verts: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Create mesh tensors for nvdiffrast rendering."""
    import trimesh
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    vertex_normals = np.array(mesh.vertex_normals, dtype=np.float32, copy=True)
    return {
        "pos": torch.as_tensor(verts, device=device, dtype=torch.float32),
        "faces": torch.as_tensor(faces, device=device, dtype=torch.int32),
        "vnormals": torch.as_tensor(vertex_normals, device=device, dtype=torch.float32),
        "vertex_color": torch.as_tensor(colors, device=device, dtype=torch.float32),
    }


def _compute_gt_cam_geom(raw_sample: dict[str, Any], mano_assets_root: str) -> dict[str, torch.Tensor] | None:
    mano_c = raw_sample.get("mano_params_c")
    if not isinstance(mano_c, dict):
        return None

    endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root)
    hand_pose = _ensure_batched(_to_tensor(mano_c["pose"]), 4)
    betas = _ensure_batched(_to_tensor(mano_c["shape"]), 4)
    global_orient = _ensure_batched(_to_tensor(mano_c["global_orient"]), 4)
    transl = _ensure_batched(_to_tensor(mano_c["transl"]), 4)

    with torch.no_grad():
        geom_c = endecoder.mano_forward(
            hand_pose=hand_pose,
            betas=betas,
            global_orient=global_orient,
            transl=transl,
        )
    return {key: value[0].detach().cpu() if torch.is_tensor(value) else value for key, value in geom_c.items()}


def _camera_mano_root_params_to_world(
    global_orient_c: torch.Tensor,
    transl_c: torch.Tensor,
    hand_pose: torch.Tensor,
    betas: torch.Tensor,
    raw_sample: dict[str, Any],
    endecoder: MANOEnDecoder,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover world MANO root parameters via the physical wrist point."""
    if global_orient_c.shape != transl_c.shape or global_orient_c.ndim != 4:
        raise ValueError(
            "Expected matching camera root parameters with shape (B,F,H,3), got "
            f"{tuple(global_orient_c.shape)} and {tuple(transl_c.shape)}"
        )
    if hand_pose.shape[:3] != transl_c.shape[:3] or betas.shape[:3] != transl_c.shape[:3]:
        raise ValueError(
            "Camera root parameters, hand pose, and betas must share (B,F,H), got "
            f"{tuple(transl_c.shape)}, {tuple(hand_pose.shape)}, and {tuple(betas.shape)}"
        )

    batch, frames = transl_c.shape[:2]
    extrinsics = _batched_raw_extrinsics(
        raw_sample,
        transl_c,
        batch,
        frames,
    )
    R_w2c = extrinsics[:, :, :3, :3]
    t_w2c = extrinsics[:, :, :3, 3]
    R_c2w = R_w2c.transpose(-1, -2)

    R_c = axis_angle_to_matrix(global_orient_c.float())
    R_w = R_c2w[:, :, None].float() @ R_c
    global_orient_w = matrix_to_axis_angle(R_w).to(global_orient_c)
    zero_transl = torch.zeros_like(transl_c)

    root_c = endecoder.mano_forward(
        hand_pose=hand_pose,
        betas=betas,
        global_orient=global_orient_c,
        transl=zero_transl,
    )["joints"][..., 0, :]
    wrist_c = root_c + transl_c
    wrist_w = torch.einsum(
        "bfij,bfhj->bfhi",
        R_c2w.to(wrist_c),
        wrist_c - t_w2c.to(wrist_c)[:, :, None],
    )
    root_w = endecoder.mano_forward(
        hand_pose=hand_pose,
        betas=betas,
        global_orient=global_orient_w,
        transl=zero_transl,
    )["joints"][..., 0, :]
    transl_w = wrist_w - root_w
    return global_orient_w, transl_w.to(transl_c)


def _world_mano_translations_to_affine_c0(
    transl_w: torch.Tensor,
    raw_sample: dict[str, Any],
) -> torch.Tensor:
    """Encode world MANO translation parameters in the endecoder's affine c0 code."""
    if transl_w.ndim != 4 or transl_w.shape[-1] != 3:
        raise ValueError(f"Expected transl_w shape (B,F,H,3), got {tuple(transl_w.shape)}")
    batch, frames = transl_w.shape[:2]
    extrinsics = _batched_raw_extrinsics(raw_sample, transl_w, batch, frames)
    R_w2c0 = extrinsics[:, 0, :3, :3]
    t_w2c0 = extrinsics[:, 0, :3, 3]
    return (
        torch.einsum("bij,bfhj->bfhi", R_w2c0.to(transl_w), transl_w)
        + t_w2c0.to(transl_w)[:, None, None]
    )


def _affine_c0_root_params_to_world(
    global_orient_c0: torch.Tensor,
    transl_c0: torch.Tensor,
    raw_sample: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert the endecoder's affine c0 root code back to world MANO parameters."""
    if global_orient_c0.shape != transl_c0.shape or global_orient_c0.ndim != 4:
        raise ValueError(
            "Expected matching affine c0 root fields with shape (B,F,H,3), got "
            f"{tuple(global_orient_c0.shape)} and {tuple(transl_c0.shape)}"
        )
    batch, frames = transl_c0.shape[:2]
    extrinsics = _batched_raw_extrinsics(raw_sample, transl_c0, batch, frames)
    R_w2c0 = extrinsics[:, 0, :3, :3]
    t_w2c0 = extrinsics[:, 0, :3, 3]
    R_c02w = R_w2c0.transpose(-1, -2)

    R_c0 = axis_angle_to_matrix(global_orient_c0.float())
    R_w = R_c02w[:, None, None].float() @ R_c0
    global_orient_w = matrix_to_axis_angle(R_w).to(global_orient_c0)
    transl_w = torch.einsum(
        "bij,bfhj->bfhi",
        R_c02w.to(transl_c0),
        transl_c0 - t_w2c0.to(transl_c0)[:, None, None],
    )
    return global_orient_w, transl_w


def _offset_aware_c0_root_params_to_world(
    global_orient_c0: torch.Tensor,
    transl_c0: torch.Tensor,
    hand_pose: torch.Tensor,
    betas: torch.Tensor,
    raw_sample: dict[str, Any],
    endecoder: MANOEnDecoder,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert absolute c0 MANO roots through the physical wrist point."""
    if global_orient_c0.shape != transl_c0.shape or global_orient_c0.ndim != 4:
        raise ValueError(
            "Expected matching c0 root fields with shape (B,F,H,3), got "
            f"{tuple(global_orient_c0.shape)} and {tuple(transl_c0.shape)}"
        )
    batch, frames = transl_c0.shape[:2]
    extrinsics = _batched_raw_extrinsics(
        raw_sample, transl_c0, batch, frames
    )
    R_w2c0 = extrinsics[:, 0, :3, :3]
    t_w2c0 = extrinsics[:, 0, :3, 3]
    R_c02w = R_w2c0.transpose(-1, -2)
    R_c0 = axis_angle_to_matrix(global_orient_c0.float())
    R_w = R_c02w[:, None, None].float() @ R_c0
    global_orient_w = matrix_to_axis_angle(R_w).to(global_orient_c0)
    zero_transl = torch.zeros_like(transl_c0)
    with torch.no_grad():
        root_c0 = endecoder.mano_forward(
            hand_pose=hand_pose,
            betas=betas,
            global_orient=global_orient_c0,
            transl=zero_transl,
        )["joints"][..., 0, :]
        root_w = endecoder.mano_forward(
            hand_pose=hand_pose,
            betas=betas,
            global_orient=global_orient_w,
            transl=zero_transl,
        )["joints"][..., 0, :]
    wrist_c0 = transl_c0 + root_c0.to(transl_c0)
    wrist_w = torch.einsum(
        "bij,bfhj->bfhi",
        R_c02w.to(wrist_c0),
        wrist_c0 - t_w2c0.to(wrist_c0)[:, None, None],
    )
    return global_orient_w, (wrist_w - root_w.to(wrist_w)).to(transl_c0)


def _transform_world_geom_to_raw_camera(
    geom_w: dict[str, torch.Tensor],
    raw_sample: dict[str, Any],
    *,
    use_first_raw_camera: bool = False,
) -> dict[str, torch.Tensor]:
    if "T_w2c_raw" not in raw_sample:
        raise KeyError(
            "Sample does not contain T_w2c_raw. Run script/patch_dexycb_t_w2c_raw.py first."
        )
    T_w2c_raw = _to_tensor(raw_sample["T_w2c_raw"])
    if T_w2c_raw.ndim != 3 or T_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(f"Expected T_w2c_raw shape (F, 4, 4), got {tuple(T_w2c_raw.shape)}")

    R = T_w2c_raw[:, :3, :3]
    t = T_w2c_raw[:, :3, 3]
    if use_first_raw_camera:
        R = R[:1].expand(T_w2c_raw.shape[0], -1, -1)
        t = t[:1].expand(T_w2c_raw.shape[0], -1)
    out: dict[str, torch.Tensor] = {}
    for key in ("verts", "joints"):
        value = geom_w[key]
        out[key] = torch.einsum("fij,fhpj->fhpi", R, value) + t[:, None, None, :]
    return out


def _world_root_params_to_raw_camera(
    global_orient_w: torch.Tensor,
    transl_w: torch.Tensor,
    raw_sample: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    if "T_w2c_raw" not in raw_sample:
        raise KeyError(
            "Sample does not contain T_w2c_raw. Run script/patch_dexycb_t_w2c_raw.py first."
        )
    T_w2c_raw = _to_tensor(raw_sample["T_w2c_raw"])
    if T_w2c_raw.ndim != 3 or T_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(f"Expected T_w2c_raw shape (F, 4, 4), got {tuple(T_w2c_raw.shape)}")

    if global_orient_w.ndim != 4 or transl_w.ndim != 4:
        raise ValueError(
            "Expected global_orient_w and transl_w shape (B, F, S, 3), "
            f"got {tuple(global_orient_w.shape)} and {tuple(transl_w.shape)}"
        )
    batch, frames, hands, _ = global_orient_w.shape
    if batch != 1:
        raise ValueError(f"world_raw render expects batch size 1, got {batch}")
    if T_w2c_raw.shape[0] != frames:
        raise ValueError(f"T_w2c_raw length {T_w2c_raw.shape[0]} != sequence length {frames}")

    T_flat = T_w2c_raw[:, None].expand(frames, hands, 4, 4).reshape(frames * hands, 4, 4)
    go_c, transl_c = get_c_rootparam(
        global_orient_w[0].reshape(frames * hands, 3),
        transl_w[0].reshape(frames * hands, 3),
        T_flat,
        torch.zeros(3, dtype=transl_w.dtype, device=transl_w.device),
    )
    return (
        go_c.reshape(1, frames, hands, 3).to(global_orient_w),
        transl_c.reshape(1, frames, hands, 3).to(transl_w),
    )


def _world_root_params_to_first_raw_camera(
    global_orient_w: torch.Tensor,
    transl_w: torch.Tensor,
    raw_sample: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    if "T_w2c_raw" not in raw_sample:
        raise KeyError(
            "Sample does not contain T_w2c_raw. Run script/patch_dexycb_t_w2c_raw.py first."
        )
    T_w2c_raw = _to_tensor(raw_sample["T_w2c_raw"])
    if T_w2c_raw.ndim != 3 or T_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(f"Expected T_w2c_raw shape (F, 4, 4), got {tuple(T_w2c_raw.shape)}")

    if global_orient_w.ndim != 4 or transl_w.ndim != 4:
        raise ValueError(
            "Expected global_orient_w and transl_w shape (B, F, S, 3), "
            f"got {tuple(global_orient_w.shape)} and {tuple(transl_w.shape)}"
        )
    batch, frames, hands, _ = global_orient_w.shape
    if batch != 1:
        raise ValueError(f"world_raw render expects batch size 1, got {batch}")
    if T_w2c_raw.shape[0] != frames:
        raise ValueError(f"T_w2c_raw length {T_w2c_raw.shape[0]} != sequence length {frames}")

    T0_flat = (
        T_w2c_raw[0]
        .to(transl_w)
        .expand(frames * hands, 4, 4)
    )
    go_c, transl_c = get_c_rootparam(
        global_orient_w[0].reshape(frames * hands, 3),
        transl_w[0].reshape(frames * hands, 3),
        T0_flat,
        torch.zeros(3, dtype=transl_w.dtype, device=transl_w.device),
    )
    return (
        go_c.reshape(1, frames, hands, 3).to(global_orient_w),
        transl_c.reshape(1, frames, hands, 3).to(transl_w),
    )


def _rollout_transl_vel_c0_from_first_frame_anchor(
    transl_vel_c0: torch.Tensor,
    sample_transl_w: torch.Tensor,
    raw_sample: dict[str, Any],
    prediction: dict[str, Any],
    anchor_source: str,
    anchor_frame_indices: torch.Tensor | None = None,
    pred_transl_c0: torch.Tensor | None = None,
) -> torch.Tensor:
    if "T_w2c_raw" not in raw_sample:
        raise KeyError("Sample does not contain T_w2c_raw required for cam0_vel rollout.")
    T_w2c_raw = _to_tensor(raw_sample["T_w2c_raw"]).to(transl_vel_c0)
    if T_w2c_raw.ndim != 3 or T_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(f"Expected T_w2c_raw shape (F, 4, 4), got {tuple(T_w2c_raw.shape)}")
    if transl_vel_c0.shape != sample_transl_w.shape:
        raise ValueError(
            f"transl_vel_c0 shape {tuple(transl_vel_c0.shape)} != "
            f"sample_transl_w shape {tuple(sample_transl_w.shape)}"
        )

    batch, frames, hands, _ = transl_vel_c0.shape
    if batch != 1:
        raise ValueError(f"cam0_vel world_raw render expects batch size 1, got {batch}")
    if T_w2c_raw.shape[0] != frames:
        raise ValueError(f"T_w2c_raw length {T_w2c_raw.shape[0]} != sequence length {frames}")
    increments = transl_vel_c0.clone()
    increments[:, 0] = 0
    relative_transl_c0 = increments.cumsum(dim=1)
    if anchor_source == "pred":
        if anchor_frame_indices is None:
            anchor_frame_indices = _nearest_valid_pred_anchor_frame_indices(
                raw_sample,
                prediction,
            )
        if pred_transl_c0 is None:
            raise ValueError(
                "Predicted c0 anchoring requires offset-aware pred_transl_c0"
            )
        pred_transl_c0 = pred_transl_c0.to(transl_vel_c0)
        anchor_transl_c0 = _gather_per_hand_frame(
            pred_transl_c0,
            anchor_frame_indices,
        )
        relative_at_anchor = _gather_per_hand_frame(
            relative_transl_c0,
            anchor_frame_indices,
        )
        return (
            relative_transl_c0
            + (anchor_transl_c0 - relative_at_anchor)[:, None]
        )
    else:
        R_w2c0 = T_w2c_raw[0, :3, :3]
        t_w2c0 = T_w2c_raw[0, :3, 3]
        init_transl_w0 = sample_transl_w[:, 0].to(transl_vel_c0)
        init_transl_c0 = (
            torch.einsum("ij,bhj->bhi", R_w2c0, init_transl_w0)
            + t_w2c0[None, None, :]
        )

    return init_transl_c0[:, None] + relative_transl_c0


def _recover_global_orient_c0_from_delta(
    delta_global_orient_c0: torch.Tensor,
    raw_sample: dict[str, Any],
    prediction: dict[str, Any],
    anchor_source: str,
    anchor_frame_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    R_delta = axis_angle_to_matrix(delta_global_orient_c0)
    if anchor_source == "pred":
        if anchor_frame_indices is None:
            anchor_frame_indices = _nearest_valid_pred_anchor_frame_indices(
                raw_sample,
                prediction,
            )
        pred_global_orient_c0 = _pred_camera_global_orientations_in_first_raw_camera(
            prediction,
            raw_sample,
            delta_global_orient_c0,
        )
        R_direct_anchor = _gather_per_hand_frame(
            axis_angle_to_matrix(pred_global_orient_c0),
            anchor_frame_indices,
        )
        R_delta_anchor = _gather_per_hand_frame(R_delta, anchor_frame_indices)
        R_base = R_direct_anchor @ R_delta_anchor.transpose(-1, -2)
    else:
        mano_c = raw_sample.get("mano_params_c")
        if not isinstance(mano_c, dict) or "global_orient" not in mano_c:
            raise KeyError(
                "Sample does not contain mano_params_c.global_orient required for "
                "delta_global_orient_c0 recovery."
            )
        anchor = _ensure_batched(
            _to_tensor(mano_c["global_orient"]),
            4,
        ).to(delta_global_orient_c0)
        if anchor.ndim != 4 or anchor.shape[1] < 1 or anchor.shape[-2:] != (2, 3):
            raise ValueError(
                "Expected c0 orientation anchor shape (B,F,2,3), "
                f"got {tuple(anchor.shape)}"
            )
        if anchor.shape[0] != delta_global_orient_c0.shape[0]:
            if anchor.shape[0] == 1:
                anchor = anchor.expand(delta_global_orient_c0.shape[0], -1, -1, -1)
            else:
                raise ValueError(
                    f"Anchor batch {anchor.shape[0]} != "
                    f"delta batch {delta_global_orient_c0.shape[0]}"
                )
        R_base = axis_angle_to_matrix(anchor[:, 0])

    R_c0 = torch.einsum("bhij,bfhjk->bfhik", R_base, R_delta)
    return matrix_to_axis_angle(R_c0).to(delta_global_orient_c0)


def _recover_global_orient_c0_from_prev(
    delta_global_orient_prev: torch.Tensor,
    raw_sample: dict[str, Any],
    prediction: dict[str, Any],
    anchor_source: str,
    anchor_frame_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    if anchor_source == "pred":
        if anchor_frame_indices is None:
            anchor_frame_indices = _nearest_valid_pred_anchor_frame_indices(
                raw_sample,
                prediction,
            )
        identity_anchor = torch.zeros(
            delta_global_orient_prev.shape[0],
            delta_global_orient_prev.shape[2],
            3,
            dtype=delta_global_orient_prev.dtype,
            device=delta_global_orient_prev.device,
        )
        R_relative = rollout_delta_global_orient_prev_rotmat(
            delta_global_orient_prev,
            identity_anchor,
        )
        pred_global_orient_c0 = _pred_camera_global_orientations_in_first_raw_camera(
            prediction,
            raw_sample,
            delta_global_orient_prev,
        )
        R_direct_anchor = _gather_per_hand_frame(
            axis_angle_to_matrix(pred_global_orient_c0),
            anchor_frame_indices,
        )
        R_relative_anchor = _gather_per_hand_frame(
            R_relative,
            anchor_frame_indices,
        )
        R_base = R_direct_anchor @ R_relative_anchor.transpose(-1, -2)
        R_c0 = torch.einsum("bhij,bfhjk->bfhik", R_base, R_relative)
        return matrix_to_axis_angle(R_c0).to(delta_global_orient_prev)
    else:
        mano_c = raw_sample.get("mano_params_c")
        if not isinstance(mano_c, dict) or "global_orient" not in mano_c:
            raise KeyError(
                "Sample does not contain mano_params_c.global_orient required for "
                "delta_global_orient_prev recovery"
            )
        anchor_value = mano_c["global_orient"]

    anchor = _ensure_batched(_to_tensor(anchor_value), 4).to(delta_global_orient_prev)
    if anchor.shape[0] != delta_global_orient_prev.shape[0]:
        if anchor.shape[0] == 1:
            anchor = anchor.expand(delta_global_orient_prev.shape[0], -1, -1, -1)
        else:
            raise ValueError(
                f"Anchor batch {anchor.shape[0]} != delta batch "
                f"{delta_global_orient_prev.shape[0]}"
            )
    R_c0 = rollout_delta_global_orient_prev_rotmat(
        delta_global_orient_prev,
        anchor[:, 0],
    )
    return matrix_to_axis_angle(R_c0).to(delta_global_orient_prev)


def _rollout_transl_delta_prev_local_from_first_frame_anchor(
    transl_delta_prev_local: torch.Tensor,
    global_orient_c0: torch.Tensor,
    sample_transl_w: torch.Tensor,
    raw_sample: dict[str, Any],
    prediction: dict[str, Any],
    anchor_source: str,
    anchor_frame_indices: torch.Tensor | None = None,
    pred_transl_c0: torch.Tensor | None = None,
) -> torch.Tensor:
    if anchor_source == "pred":
        if anchor_frame_indices is None:
            anchor_frame_indices = _nearest_valid_pred_anchor_frame_indices(
                raw_sample,
                prediction,
            )
        relative_transl_c0 = rollout_transl_delta_prev_local(
            transl_delta_prev_local,
            axis_angle_to_matrix(global_orient_c0.float()),
            torch.zeros(
                transl_delta_prev_local.shape[0],
                transl_delta_prev_local.shape[2],
                3,
                dtype=transl_delta_prev_local.dtype,
                device=transl_delta_prev_local.device,
            ),
        ).to(transl_delta_prev_local)
        if pred_transl_c0 is None:
            raise ValueError(
                "Predicted c0 anchoring requires offset-aware pred_transl_c0"
            )
        pred_transl_c0 = pred_transl_c0.to(transl_delta_prev_local)
        anchor_transl_c0 = _gather_per_hand_frame(
            pred_transl_c0,
            anchor_frame_indices,
        )
        relative_at_anchor = _gather_per_hand_frame(
            relative_transl_c0,
            anchor_frame_indices,
        )
        return (
            relative_transl_c0
            + (anchor_transl_c0 - relative_at_anchor)[:, None]
        )

    anchor_sequence = _rollout_transl_vel_c0_from_first_frame_anchor(
        torch.zeros_like(transl_delta_prev_local),
        sample_transl_w,
        raw_sample,
        prediction,
        anchor_source,
    )
    return rollout_transl_delta_prev_local(
        transl_delta_prev_local,
        axis_angle_to_matrix(global_orient_c0.float()),
        anchor_sequence[:, 0],
    ).to(transl_delta_prev_local)


def _camera_consistent_world_transl(
    transl_w: torch.Tensor,
    raw_sample: dict[str, Any],
) -> torch.Tensor:
    """Correct a world-origin offset using the stored camera-space parameters."""
    mano_c = raw_sample.get("mano_params_c")
    if not isinstance(mano_c, dict) or "transl" not in mano_c or "T_w2c_raw" not in raw_sample:
        return transl_w

    transl_c = _ensure_batched(_to_tensor(mano_c["transl"]), 4).to(transl_w)
    T_w2c_raw = _to_tensor(raw_sample["T_w2c_raw"]).to(transl_w)
    if transl_c.shape != transl_w.shape or T_w2c_raw.shape[0] != transl_w.shape[1]:
        return transl_w

    R_w2c = T_w2c_raw[:, :3, :3]
    t_w2c = T_w2c_raw[:, :3, 3]
    projected_c = (
        torch.einsum("fij,bfhj->bfhi", R_w2c, transl_w)
        + t_w2c[None, :, None, :]
    )
    correction_c = transl_c - projected_c
    correction_w = torch.einsum("fji,bfhj->bfhi", R_w2c, correction_c)
    return transl_w + correction_w


def _global_orient_gv_to_raw_camera(
    global_orient_gv: torch.Tensor,
    raw_sample: dict[str, Any],
) -> torch.Tensor:
    if "R_c2gv" not in raw_sample:
        raise KeyError("Sample does not contain R_c2gv required to convert global_orient_gv to camera.")
    R_c2gv = _to_tensor(raw_sample["R_c2gv"])
    if R_c2gv.ndim != 3 or R_c2gv.shape[-2:] != (3, 3):
        raise ValueError(f"Expected R_c2gv shape (F, 3, 3), got {tuple(R_c2gv.shape)}")

    if global_orient_gv.ndim != 4:
        raise ValueError(f"Expected global_orient_gv shape (B, F, S, 3), got {tuple(global_orient_gv.shape)}")
    batch, frames, hands, _ = global_orient_gv.shape
    if batch != 1:
        raise ValueError(f"world_raw render expects batch size 1, got {batch}")
    if R_c2gv.shape[0] != frames:
        raise ValueError(f"R_c2gv length {R_c2gv.shape[0]} != sequence length {frames}")

    R_gv = axis_angle_to_matrix(global_orient_gv[0].reshape(frames * hands, 3))
    R_gv2c = R_c2gv.transpose(-1, -2)[:, None].expand(frames, hands, 3, 3).reshape(frames * hands, 3, 3)
    R_c = torch.matmul(R_gv2c, R_gv)
    return matrix_to_axis_angle(R_c).reshape(1, frames, hands, 3).to(global_orient_gv)


def _global_orient_gv_to_first_raw_camera(
    global_orient_gv: torch.Tensor,
    raw_sample: dict[str, Any],
) -> torch.Tensor:
    if "R_c2gv" not in raw_sample:
        raise KeyError("Sample does not contain R_c2gv required to convert global_orient_gv to camera.")
    R_c2gv = _to_tensor(raw_sample["R_c2gv"])
    if R_c2gv.ndim != 3 or R_c2gv.shape[-2:] != (3, 3):
        raise ValueError(f"Expected R_c2gv shape (F, 3, 3), got {tuple(R_c2gv.shape)}")

    if global_orient_gv.ndim != 4:
        raise ValueError(f"Expected global_orient_gv shape (B, F, S, 3), got {tuple(global_orient_gv.shape)}")
    batch, frames, hands, _ = global_orient_gv.shape
    if batch != 1:
        raise ValueError(f"world_raw render expects batch size 1, got {batch}")
    if R_c2gv.shape[0] != frames:
        raise ValueError(f"R_c2gv length {R_c2gv.shape[0]} != sequence length {frames}")

    R_gv = axis_angle_to_matrix(global_orient_gv[0].reshape(frames * hands, 3))
    R_gv2c0 = R_c2gv[0].transpose(-1, -2).expand(frames * hands, 3, 3)
    R_c0 = torch.matmul(R_gv2c0, R_gv)
    return matrix_to_axis_angle(R_c0).reshape(1, frames, hands, 3).to(global_orient_gv)


def _as_identity_rotation(R: torch.Tensor) -> torch.Tensor:
    is_identity = matrix_to_axis_angle(R).norm(dim=-1) < 1e-5
    if is_identity.any():
        R = R.clone()
        eye = torch.eye(3, dtype=R.dtype, device=R.device)
        R[is_identity] = eye[None].expand(is_identity.sum(), -1, -1)
    return R


def _rollout_local_transl_vel_zero(
    local_vel: torch.Tensor,
    global_orient: torch.Tensor,
) -> torch.Tensor:
    return _rollout_local_transl_vel_anchor(local_vel, global_orient, anchor_frame_idx=0)


def _rollout_local_transl_vel_anchor(
    local_vel: torch.Tensor,
    global_orient: torch.Tensor,
    anchor_frame_idx: int,
    init_transl: torch.Tensor | None = None,
) -> torch.Tensor:
    if local_vel.shape != global_orient.shape:
        raise ValueError(
            f"local_vel shape {tuple(local_vel.shape)} != global_orient shape {tuple(global_orient.shape)}"
        )
    if local_vel.ndim < 3 or local_vel.shape[-1] != 3:
        raise ValueError(f"Expected local_vel shape (B, F, ..., 3), got {tuple(local_vel.shape)}")
    frames = local_vel.shape[1]
    if anchor_frame_idx < 0 or anchor_frame_idx >= frames:
        raise IndexError(f"anchor_frame_idx={anchor_frame_idx} out of range for frames={frames}")

    R = axis_angle_to_matrix(global_orient)
    vel_global = torch.einsum("...ij,...j->...i", R, local_vel)
    increments = vel_global.clone()
    increments[:, 0] = 0
    rel_transl = increments.cumsum(dim=1)
    transl = rel_transl - rel_transl[:, [anchor_frame_idx]]
    if init_transl is not None:
        anchor_transl = init_transl.to(transl)
        if anchor_transl.ndim == transl[:, anchor_frame_idx].ndim + 1 and anchor_transl.shape[1] == 1:
            anchor_transl = anchor_transl[:, 0]
        transl = transl + anchor_transl[:, None]
    return transl


def _compute_gv0_root_params_from_pred(
    global_orient_gv: torch.Tensor,
    local_vel: torch.Tensor,
    global_orient_c: torch.Tensor,
    cam_angvel: torch.Tensor,
    anchor_frame_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if global_orient_gv.ndim != 4 or local_vel.ndim != 4 or global_orient_c.ndim != 4:
        raise ValueError(
            "Expected global_orient_gv/local_vel/global_orient_c shape (B, F, S, 3), "
            f"got {tuple(global_orient_gv.shape)}, {tuple(local_vel.shape)}, "
            f"{tuple(global_orient_c.shape)}"
        )
    B, frames, hands, _ = global_orient_gv.shape
    if cam_angvel.shape[:2] != (B, frames):
        raise ValueError(
            f"cam_angvel shape {tuple(cam_angvel.shape)} does not match {(B, frames)}"
        )

    flat = B * hands
    global_orient_gv_flat = global_orient_gv.permute(0, 2, 1, 3).reshape(flat, frames, 3)
    global_orient_c_flat = global_orient_c.permute(0, 2, 1, 3).reshape(flat, frames, 3)
    local_vel_flat = local_vel.permute(0, 2, 1, 3).reshape(flat, frames, 3)
    cam_R_t_to_tp1 = rotation_6d_to_matrix(cam_angvel.to(global_orient_gv))
    cam_R_t_to_tp1 = _as_identity_rotation(cam_R_t_to_tp1)
    cam_R_t_to_tp1 = (
        cam_R_t_to_tp1[:, None]
        .expand(B, hands, frames, 3, 3)
        .reshape(flat, frames, 3, 3)
    )

    R_gv = axis_angle_to_matrix(global_orient_gv_flat)
    R_c = axis_angle_to_matrix(global_orient_c_flat)
    R_c2gv = R_gv @ R_c.mT

    view_axis_gv = R_c2gv[..., 2]
    R_cnext2gv = R_c2gv @ cam_R_t_to_tp1.mT
    view_axis_gv_next = R_cnext2gv[..., 2]

    vec1 = view_axis_gv.clone()
    vec1[..., 1] = 0
    vec1 = F.normalize(vec1, dim=-1)
    vec2 = view_axis_gv_next.clone()
    vec2[..., 1] = 0
    vec2 = F.normalize(vec2, dim=-1)

    aa_tp1_to_t = vec2.cross(vec1, dim=-1)
    aa_angle = torch.acos(torch.clamp((vec1 * vec2).sum(dim=-1, keepdim=True), -1.0, 1.0))
    aa_tp1_to_t = F.normalize(aa_tp1_to_t, dim=-1) * aa_angle
    aa_tp1_to_t = gaussian_smooth(aa_tp1_to_t, dim=-2)
    R_tp1_to_t = axis_angle_to_matrix(aa_tp1_to_t).mT

    R_t_to_0 = [torch.eye(3, dtype=R_gv.dtype, device=R_gv.device)[None].expand(flat, -1, -1)]
    for frame_idx in range(1, frames):
        R_t_to_0.append(R_t_to_0[-1] @ R_tp1_to_t[:, frame_idx])
    R_t_to_0 = _as_identity_rotation(torch.stack(R_t_to_0, dim=1))
    if anchor_frame_idx < 0 or anchor_frame_idx >= frames:
        raise IndexError(f"anchor_frame_idx={anchor_frame_idx} out of range for frames={frames}")
    R_anchor_to_0 = R_t_to_0[:, anchor_frame_idx]
    R_t_to_anchor = _as_identity_rotation(R_anchor_to_0.mT[:, None] @ R_t_to_0)

    global_orient_gv0_flat = matrix_to_axis_angle(R_t_to_anchor @ R_gv)
    transl_gv0_flat = _rollout_local_transl_vel_anchor(
        local_vel_flat,
        global_orient_gv0_flat,
        anchor_frame_idx=anchor_frame_idx,
    )

    global_orient_gv0 = global_orient_gv0_flat.reshape(B, hands, frames, 3).permute(0, 2, 1, 3)
    transl_gv0 = transl_gv0_flat.reshape(B, hands, frames, 3).permute(0, 2, 1, 3)
    return global_orient_gv0, transl_gv0


def _gv0_root_params_to_raw_world(
    global_orient_gv0: torch.Tensor,
    transl_gv0: torch.Tensor,
    init_transl_w: torch.Tensor,
    raw_sample: dict[str, Any],
    anchor_frame_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if global_orient_gv0.shape != transl_gv0.shape:
        raise ValueError(
            f"global_orient_gv0 shape {tuple(global_orient_gv0.shape)} != "
            f"transl_gv0 shape {tuple(transl_gv0.shape)}"
        )
    B, frames, hands, _ = transl_gv0.shape
    if B != 1:
        raise ValueError(f"world_raw pred rollout expects batch size 1, got {B}")
    if "T_w2c_raw" not in raw_sample or "R_c2gv" not in raw_sample:
        raise KeyError("Pred rollout requires sample['T_w2c_raw'] and sample['R_c2gv'].")

    T_w2c_raw = _to_tensor(raw_sample["T_w2c_raw"]).to(transl_gv0)
    R_c2gv = _to_tensor(raw_sample["R_c2gv"]).to(transl_gv0)
    if T_w2c_raw.shape[0] != frames or R_c2gv.shape[0] != frames:
        raise ValueError(
            f"T_w2c_raw/R_c2gv length mismatch: {T_w2c_raw.shape[0]}, "
            f"{R_c2gv.shape[0]} vs frames={frames}"
        )
    if anchor_frame_idx < 0 or anchor_frame_idx >= frames:
        raise IndexError(f"anchor_frame_idx={anchor_frame_idx} out of range for frames={frames}")

    R_c2w0 = T_w2c_raw[anchor_frame_idx, :3, :3].mT
    R_gv2c0 = R_c2gv[anchor_frame_idx].mT
    R_gv02w = R_c2w0 @ R_gv2c0

    R_gv0 = axis_angle_to_matrix(global_orient_gv0[0].reshape(frames * hands, 3))
    R_w = R_gv02w[None] @ R_gv0
    global_orient_w = matrix_to_axis_angle(R_w).reshape(1, frames, hands, 3).to(global_orient_gv0)
    transl_delta_w = torch.einsum("ij,bfhj->bfhi", R_gv02w, transl_gv0)
    transl_w = init_transl_w.to(transl_gv0) + transl_delta_w
    return global_orient_w, transl_w


def _compute_pred_world_raw_cam_geom(
    prediction: dict[str, Any],
    raw_sample: dict[str, Any],
    mano_assets_root: str,
    orientation_source: str,
    translation_rollout_source: str,
    c0_anchor_source: str,
    anchor_frame_idx: int,
    use_cam0_render: bool = False,
    pred_anchor_frame_indices: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    decode_dict = prediction.get("decode_dict")
    if not isinstance(decode_dict, dict):
        raise KeyError("Prediction does not contain decode_dict required for --geometry-source world_raw.")
    mano_w = raw_sample.get("mano_params_w")
    if not isinstance(mano_w, dict):
        raise KeyError("Sample does not contain mano_params_w required for --geometry-source world_raw.")

    endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root)
    hand_pose = _ensure_batched(_to_tensor(decode_dict["hand_pose"]), 4)
    betas = _ensure_batched(_to_tensor(decode_dict["betas"]), 4)
    sample_global_orient_w = _ensure_batched(_to_tensor(mano_w["global_orient"]), 4)
    sample_transl_w_raw = _ensure_batched(_to_tensor(mano_w["transl"]), 4)
    sample_transl_w = _camera_consistent_world_transl(sample_transl_w_raw, raw_sample)

    init_transl = sample_transl_w[:, [anchor_frame_idx]]
    has_prev_local_delta = (
        "delta_global_orient_prev" in decode_dict
        and "transl_delta_prev_local" in decode_dict
    )
    has_prev_go_abs_transl = (
        "delta_global_orient_prev" in decode_dict
        and "transl_c0" in decode_dict
    )
    has_abs_go_abs_transl = (
        "global_orient_c0" in decode_dict
        and "transl_c0" in decode_dict
        and "delta_global_orient_prev" not in decode_dict
        and "delta_global_orient_c0" not in decode_dict
    )
    has_cam0_vel = (
        ("global_orient_c0" in decode_dict or "delta_global_orient_c0" in decode_dict)
        and "transl_vel_c0" in decode_dict
    )
    if (
        c0_anchor_source == "pred"
        and (has_prev_local_delta or has_prev_go_abs_transl or has_cam0_vel)
        and pred_anchor_frame_indices is None
    ):
        pred_anchor_frame_indices = _nearest_valid_pred_anchor_frame_indices(
            raw_sample,
            prediction,
        )

    pred_transl_c0_anchor = None
    if c0_anchor_source == "pred" and (has_prev_local_delta or has_cam0_vel):
        with torch.no_grad():
            pred_transl_c0_anchor = _pred_camera_translations_in_affine_c0(
                prediction,
                raw_sample,
                sample_transl_w_raw,
                endecoder,
                hand_pose,
                betas,
            )

    affine_c0_root_params = None
    offset_aware_c0_root_params = False
    if has_abs_go_abs_transl:
        global_orient_c0 = _ensure_batched(
            _to_tensor(decode_dict["global_orient_c0"]),
            4,
        )
        transl_c0 = _ensure_batched(
            _to_tensor(decode_dict["transl_c0"]),
            4,
        )
        affine_c0_root_params = (global_orient_c0, transl_c0)
        offset_aware_c0_root_params = True
    elif has_prev_go_abs_transl:
        delta_global_orient_prev = _ensure_batched(
            _to_tensor(decode_dict["delta_global_orient_prev"]),
            4,
        )
        global_orient_c0 = _recover_global_orient_c0_from_prev(
            delta_global_orient_prev,
            raw_sample,
            prediction,
            c0_anchor_source,
            pred_anchor_frame_indices,
        )
        transl_c0 = _ensure_batched(
            _to_tensor(decode_dict["transl_c0"]),
            4,
        )
        affine_c0_root_params = (global_orient_c0, transl_c0)
        offset_aware_c0_root_params = True
    elif has_prev_local_delta:
        delta_global_orient_prev = _ensure_batched(
            _to_tensor(decode_dict["delta_global_orient_prev"]),
            4,
        )
        global_orient_c0 = _recover_global_orient_c0_from_prev(
            delta_global_orient_prev,
            raw_sample,
            prediction,
            c0_anchor_source,
            pred_anchor_frame_indices,
        )
        transl_delta_prev_local = _ensure_batched(
            _to_tensor(decode_dict["transl_delta_prev_local"]),
            4,
        )
        transl_c0 = _rollout_transl_delta_prev_local_from_first_frame_anchor(
            transl_delta_prev_local,
            global_orient_c0,
            sample_transl_w_raw,
            raw_sample,
            prediction,
            c0_anchor_source,
            pred_anchor_frame_indices,
            pred_transl_c0_anchor,
        )
        affine_c0_root_params = (global_orient_c0, transl_c0)
    elif has_cam0_vel:
        use_relative_pred_anchor = (
            c0_anchor_source == "pred"
            and "delta_global_orient_c0" in decode_dict
        )
        if "global_orient_c0" in decode_dict and not use_relative_pred_anchor:
            global_orient_c0 = _ensure_batched(_to_tensor(decode_dict["global_orient_c0"]), 4)
        else:
            delta_global_orient_c0 = _ensure_batched(
                _to_tensor(decode_dict["delta_global_orient_c0"]),
                4,
            )
            global_orient_c0 = _recover_global_orient_c0_from_delta(
                delta_global_orient_c0,
                raw_sample,
                prediction,
                c0_anchor_source,
                pred_anchor_frame_indices,
            )
        transl_vel_c0 = _ensure_batched(_to_tensor(decode_dict["transl_vel_c0"]), 4)
        transl_c0 = _rollout_transl_vel_c0_from_first_frame_anchor(
            transl_vel_c0,
            sample_transl_w_raw,
            raw_sample,
            prediction,
            c0_anchor_source,
            pred_anchor_frame_indices,
            pred_transl_c0_anchor,
        )
        affine_c0_root_params = (global_orient_c0, transl_c0)
    elif "relative_transl_gv0" in decode_dict:
        relative_gv0 = _ensure_batched(
            _to_tensor(decode_dict["relative_transl_gv0"]),
            4,
        )
        relative_w = endecoder.relative_transl_gv0_to_world_from_extrinsics(
            relative_gv0,
            _ensure_batched(_to_tensor(raw_sample["R_c2gv"]), 4)[
                :, anchor_frame_idx
            ],
            _ensure_batched(_to_tensor(raw_sample["T_w2c_raw"]), 4)[
                :, anchor_frame_idx
            ],
        )
        pred_transl_w = init_transl + relative_w
        if use_cam0_render:
            global_orient_c, transl_c = _world_root_params_to_first_raw_camera(
                sample_global_orient_w,
                pred_transl_w,
                raw_sample,
            )
        else:
            global_orient_c, transl_c = _world_root_params_to_raw_camera(
                sample_global_orient_w,
                pred_transl_w,
                raw_sample,
            )
    else:
        local_vel = _ensure_batched(
            _to_tensor(decode_dict["local_transl_vel"]),
            4,
        )
        if translation_rollout_source == "pred_global_orient_gv":
            pred_global_orient_gv0, pred_transl_gv0 = _compute_gv0_root_params_from_pred(
                _ensure_batched(_to_tensor(decode_dict["global_orient_gv"]), 4),
                local_vel,
                _ensure_batched(_to_tensor(decode_dict["global_orient"]), 4),
                _ensure_batched(_to_tensor(raw_sample["cam_angvel"]), 3),
                anchor_frame_idx=anchor_frame_idx,
            )
            pred_global_orient_w, pred_transl_w = _gv0_root_params_to_raw_world(
                pred_global_orient_gv0,
                pred_transl_gv0,
                init_transl,
                raw_sample,
                anchor_frame_idx=anchor_frame_idx,
            )
            if use_cam0_render:
                global_orient_c, transl_c = _world_root_params_to_first_raw_camera(
                    pred_global_orient_w,
                    pred_transl_w,
                    raw_sample,
                )
            else:
                global_orient_c, transl_c = _world_root_params_to_raw_camera(
                    pred_global_orient_w,
                    pred_transl_w,
                    raw_sample,
                )
        elif orientation_source == "pred_global_orient_gv":
            pred_transl_w = _rollout_local_transl_vel_anchor(
                local_vel,
                sample_global_orient_w,
                anchor_frame_idx=anchor_frame_idx,
                init_transl=init_transl,
            )
            global_orient_gv = _ensure_batched(
                _to_tensor(decode_dict["global_orient_gv"]),
                4,
            )
            if use_cam0_render:
                global_orient_c = _global_orient_gv_to_first_raw_camera(
                    global_orient_gv,
                    raw_sample,
                )
                _, transl_c = _world_root_params_to_first_raw_camera(
                    sample_global_orient_w,
                    pred_transl_w,
                    raw_sample,
                )
            else:
                global_orient_c = _global_orient_gv_to_raw_camera(
                    global_orient_gv,
                    raw_sample,
                )
                _, transl_c = _world_root_params_to_raw_camera(
                    sample_global_orient_w,
                    pred_transl_w,
                    raw_sample,
                )
        else:
            pred_transl_w = _rollout_local_transl_vel_anchor(
                local_vel,
                sample_global_orient_w,
                anchor_frame_idx=anchor_frame_idx,
                init_transl=init_transl,
            )
            if use_cam0_render:
                global_orient_c, transl_c = _world_root_params_to_first_raw_camera(
                    sample_global_orient_w,
                    pred_transl_w,
                    raw_sample,
                )
            else:
                global_orient_c, transl_c = _world_root_params_to_raw_camera(
                    sample_global_orient_w,
                    pred_transl_w,
                    raw_sample,
                )

    if affine_c0_root_params is not None:
        if offset_aware_c0_root_params:
            global_orient_w, transl_w = _offset_aware_c0_root_params_to_world(
                *affine_c0_root_params,
                hand_pose,
                betas,
                raw_sample,
                endecoder,
            )
        else:
            global_orient_w, transl_w = _affine_c0_root_params_to_world(
                *affine_c0_root_params,
                raw_sample,
            )
        with torch.no_grad():
            geom_w_batched = endecoder.mano_forward(
                hand_pose=hand_pose,
                betas=betas,
                global_orient=global_orient_w,
                transl=transl_w,
            )
        geom_w = {
            key: value[0]
            for key, value in geom_w_batched.items()
            if key in ("verts", "joints")
        }
        geom_c = _transform_world_geom_to_raw_camera(
            geom_w,
            raw_sample,
            use_first_raw_camera=use_cam0_render,
        )
        return {key: value.detach().cpu() for key, value in geom_c.items()}

    with torch.no_grad():
        geom_c = endecoder.mano_forward(
            hand_pose=hand_pose,
            betas=betas,
            global_orient=global_orient_c,
            transl=transl_c,
        )
    return {key: value[0].detach().cpu() if torch.is_tensor(value) else value for key, value in geom_c.items()}


def _compute_gt_world_raw_cam_geom(
    raw_sample: dict[str, Any],
    mano_assets_root: str,
    use_cam0_render: bool = False,
) -> dict[str, torch.Tensor] | None:
    mano_w = raw_sample.get("mano_params_w")
    if not isinstance(mano_w, dict):
        return None

    endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root)
    hand_pose = _ensure_batched(_to_tensor(mano_w["pose"]), 4)
    betas = _ensure_batched(_to_tensor(mano_w["shape"]), 4)
    global_orient = _ensure_batched(_to_tensor(mano_w["global_orient"]), 4)
    transl = _ensure_batched(_to_tensor(mano_w["transl"]), 4)
    transl = _camera_consistent_world_transl(transl, raw_sample)
    if use_cam0_render:
        global_orient_c, transl_c = _world_root_params_to_first_raw_camera(
            global_orient,
            transl,
            raw_sample,
        )
    else:
        global_orient_c, transl_c = _world_root_params_to_raw_camera(global_orient, transl, raw_sample)

    with torch.no_grad():
        geom_c = endecoder.mano_forward(
            hand_pose=hand_pose,
            betas=betas,
            global_orient=global_orient_c,
            transl=transl_c,
        )
    return {key: value[0].detach().cpu() if torch.is_tensor(value) else value for key, value in geom_c.items()}


def _render_mesh_rgb(
    *,
    verts_frame: np.ndarray,
    valid_hands: np.ndarray,
    left_faces: np.ndarray,
    right_faces: np.ndarray,
    left_color: np.ndarray,
    right_color: np.ndarray,
    K: np.ndarray,
    height: int,
    width: int,
    render_device: torch.device,
    glctx: Any,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    from dataset.render_utils import nvdiffrast_render

    verts, faces, colors, rendered_hands = _merge_hands(
        verts_frame,
        valid_hands,
        left_faces,
        right_faces,
        left_color=left_color,
        right_color=right_color,
    )
    mesh_tensors = _make_colored_mesh_tensors(verts, faces, colors, render_device)

    K_t = torch.as_tensor(K, device=render_device, dtype=torch.float32)
    ob_in_cams = torch.eye(4, device=render_device, dtype=torch.float32)[None]

    color, depth = nvdiffrast_render(
        K=K_t,
        H=height,
        W=width,
        ob_in_cams=ob_in_cams,
        glctx=glctx,
        mesh_tensors=mesh_tensors,
        bbox2d=None,
        output_size=(height, width),
        use_light=True,
        is_rgb=True,
        w_ambient=0.65,
        w_diffuse=0.35,
    )

    rgb = np.clip(color[0].detach().cpu().numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
    depth_np = depth[0].detach().cpu().numpy()
    return rgb, depth_np, rendered_hands


def _render_mesh_rgb_cpu(
    *,
    verts_frame: np.ndarray,
    valid_hands: np.ndarray,
    left_faces: np.ndarray,
    right_faces: np.ndarray,
    left_color: np.ndarray,
    right_color: np.ndarray,
    K: np.ndarray,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Software-render a mesh with PyTorch3D when nvdiffrast/CUDA is unavailable."""
    from pytorch3d.renderer import (
        AmbientLights,
        HardPhongShader,
        MeshRasterizer,
        RasterizationSettings,
        TexturesVertex,
    )
    from pytorch3d.structures import Meshes
    from pytorch3d.utils import cameras_from_opencv_projection

    verts, faces, colors, rendered_hands = _merge_hands(
        verts_frame,
        valid_hands,
        left_faces,
        right_faces,
        left_color=left_color,
        right_color=right_color,
    )
    mesh = Meshes(
        verts=[torch.from_numpy(verts).float()],
        faces=[torch.from_numpy(faces).long()],
        textures=TexturesVertex(verts_features=[torch.from_numpy(colors).float()]),
    )
    cameras = cameras_from_opencv_projection(
        R=torch.eye(3, dtype=torch.float32)[None],
        tvec=torch.zeros(1, 3, dtype=torch.float32),
        camera_matrix=torch.as_tensor(K, dtype=torch.float32)[None],
        image_size=torch.tensor([[height, width]], dtype=torch.float32),
    )
    rasterizer = MeshRasterizer(
        cameras=cameras,
        raster_settings=RasterizationSettings(
            image_size=(height, width),
            blur_radius=0.0,
            faces_per_pixel=1,
        ),
    )
    fragments = rasterizer(mesh)
    shader = HardPhongShader(
        cameras=cameras,
        lights=AmbientLights(ambient_color=((1.0, 1.0, 1.0),)),
    )
    rgba = shader(fragments, mesh)[0].detach().cpu().numpy()
    depth_np = fragments.zbuf[0, ..., 0].detach().cpu().numpy()
    depth_np = np.where(depth_np >= 0.0, depth_np, 0.0)
    rgb = np.clip(rgba[..., :3] * 255.0, 0.0, 255.0).astype(np.uint8)
    return rgb, depth_np, rendered_hands


def render_frame(
    verts_frame: np.ndarray,
    valid_hands: np.ndarray,
    left_faces: np.ndarray,
    right_faces: np.ndarray,
    K: np.ndarray,
    height: int,
    width: int,
    render_device: torch.device,
    background_rgb: np.ndarray | None = None,
    gt_verts_frame: np.ndarray | None = None,
    primary_is_gt: bool = False,
    glctx: Any | None = None,
) -> "RenderOutput":
    """Render hand meshes to RGB image."""
    render_mesh = _render_mesh_rgb
    render_kwargs: dict[str, Any] = {
        "verts_frame": verts_frame,
        "valid_hands": valid_hands,
        "left_faces": left_faces,
        "right_faces": right_faces,
        "left_color": GT_LEFT_COLOR if primary_is_gt else LEFT_COLOR,
        "right_color": GT_RIGHT_COLOR if primary_is_gt else RIGHT_COLOR,
        "K": K,
        "height": height,
        "width": width,
    }
    if render_device.type == "cuda":
        import nvdiffrast.torch as dr

        if glctx is None:
            glctx = dr.RasterizeCudaContext()
        render_kwargs.update(render_device=render_device, glctx=glctx)
    else:
        render_mesh = _render_mesh_rgb_cpu

    rgb, depth_np, rendered_hands = render_mesh(**render_kwargs)
    mask = depth_np > 0
    gt_mask = None
    gt_rgb = None
    gt_rendered_hands: list[str] = []

    if gt_verts_frame is not None:
        gt_rgb, gt_depth_np, gt_rendered_hands = render_mesh(
            verts_frame=gt_verts_frame,
            valid_hands=valid_hands,
            left_faces=left_faces,
            right_faces=right_faces,
            left_color=GT_LEFT_COLOR,
            right_color=GT_RIGHT_COLOR,
            K=K,
            height=height,
            width=width,
            **(
                {"render_device": render_device, "glctx": glctx}
                if render_device.type == "cuda"
                else {}
            ),
        )
        gt_mask = gt_depth_np > 0

    overlay = None
    if background_rgb is not None:
        bg = np.asarray(background_rgb, dtype=np.uint8)
        if bg.shape[:2] != (height, width):
            raise ValueError(f"Background shape {bg.shape[:2]} does not match height,width={height},{width}")
        bg = np.ascontiguousarray(bg)
        overlay = bg.copy()
        if gt_rgb is not None and gt_mask is not None:
            overlay_float = overlay.astype(np.float32)
            overlay_float[gt_mask] = (
                (1.0 - GT_OVERLAY_ALPHA) * overlay_float[gt_mask]
                + GT_OVERLAY_ALPHA * gt_rgb[gt_mask].astype(np.float32)
            )
            overlay = np.clip(overlay_float, 0.0, 255.0).astype(np.uint8)
        overlay[mask] = rgb[mask]

    class RenderOutput:
        pass
    result = RenderOutput()
    result.rgb = rgb
    result.depth = depth_np
    result.mask = mask
    result.overlay = overlay
    result.rendered_hands = [] if primary_is_gt else rendered_hands
    result.gt_rendered_hands = rendered_hands if primary_is_gt else gt_rendered_hands
    return result


def main() -> None:
    args = parse_args()

    sample_path = args.data_dir / "sample.pt"
    prediction_path = args.data_dir / "predict_output.pt"

    # Load prediction and sample
    print(f"Loading prediction from: {prediction_path}")
    prediction = load_pt(prediction_path)

    print(f"Loading sample from: {sample_path}")
    raw_sample = load_pt(sample_path)
    sample_info = _load_input_sample_info(args.data_dir)
    render_text = _resolve_render_text(sample_info, raw_sample)
    text_coords = _extract_text_coords(render_text)

    out_dir = args.out_dir if args.exact_out_dir else build_output_dir(args.out_dir, prediction_path, sample_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")

    render_device = resolve_device(args.render_device)
    if args.render_scale <= 0:
        raise ValueError(f"--render-scale must be > 0, got {args.render_scale}")

    # Get faces from prediction
    left_faces = prediction.get("left_faces")
    right_faces = prediction.get("right_faces")
    if left_faces is None or right_faces is None:
        raise KeyError("Prediction does not contain left_faces and right_faces. Did you use the latest inference script?")

    if isinstance(left_faces, torch.Tensor):
        left_faces = left_faces.detach().cpu().numpy()
    if isinstance(right_faces, torch.Tensor):
        right_faces = right_faces.detach().cpu().numpy()

    # Determine frames to render
    render_length = int(raw_sample["length"]) if args.render_all else 1
    frame_indices = list(range(render_length)) if args.render_all else [args.frame_idx]
    first_valid_frame_idx = _first_valid_frame_idx(raw_sample, frame_indices)
    if first_valid_frame_idx is None:
        raise RuntimeError("No frames with valid hands to render")
    render_mode = _resolve_render_mode(sample_info, raw_sample)
    use_cam0_render = (
        args.geometry_source == "world_raw"
        and args.use_first_image_background
        and render_mode in {"generation", "generation_wrist"}
    )
    decode_dict_for_meta = prediction.get("decode_dict")
    has_c0_rollout_prediction = (
        isinstance(decode_dict_for_meta, dict)
        and (
            (
                (
                    "global_orient_c0" in decode_dict_for_meta
                    or "delta_global_orient_c0" in decode_dict_for_meta
                )
                and "transl_vel_c0" in decode_dict_for_meta
            )
            or (
                "delta_global_orient_prev" in decode_dict_for_meta
                and "transl_delta_prev_local" in decode_dict_for_meta
            )
            or (
                "delta_global_orient_prev" in decode_dict_for_meta
                and "transl_c0" in decode_dict_for_meta
            )
            or (
                "global_orient_c0" in decode_dict_for_meta
                and "transl_c0" in decode_dict_for_meta
            )
        )
    )
    has_c0_anchor_dependent_prediction = (
        isinstance(decode_dict_for_meta, dict)
        and (
            "transl_vel_c0" in decode_dict_for_meta
            or "transl_delta_prev_local" in decode_dict_for_meta
            or "delta_global_orient_prev" in decode_dict_for_meta
        )
    )
    pred_c0_anchor_frame_indices = None
    if (
        args.geometry_source == "world_raw"
        and has_c0_anchor_dependent_prediction
        and args.c0_anchor_source == "pred"
        and not args.gt_only
    ):
        pred_c0_anchor_frame_indices = _nearest_valid_pred_anchor_frame_indices(
            raw_sample,
            prediction,
        )
        anchor_values = pred_c0_anchor_frame_indices[0].detach().cpu().tolist()
        print(
            "C0 predicted anchor frames: "
            + ", ".join(
                f"{hand}={frame_idx}"
                for hand, frame_idx in zip(("left", "right"), anchor_values)
            )
        )
    use_per_frame_background = (
        not args.use_first_image_background
        and (render_mode == "reconstruction" or args.geometry_source == "world_raw")
    )
    show_gt = True if args.gt_only else args.show_gt
    if show_gt is None:
        show_gt = render_mode == "reconstruction" or args.geometry_source == "world_raw"
    use_camera_gt_for_c0_comparison = (
        bool(show_gt)
        and render_mode == "reconstruction"
        and args.geometry_source == "world_raw"
        and has_c0_rollout_prediction
        and args.c0_anchor_source == "pred"
        and not use_cam0_render
    )
    if args.geometry_source == "world_raw":
        gt_geom_render = (
            _compute_gt_cam_geom(raw_sample, args.mano_assets_root)
            if use_camera_gt_for_c0_comparison
            else _compute_gt_world_raw_cam_geom(
                raw_sample,
                args.mano_assets_root,
                use_cam0_render=use_cam0_render,
            )
            if show_gt
            else None
        )
        pred_geom_render = None
        if not args.gt_only:
            pred_geom_render = _compute_pred_world_raw_cam_geom(
                prediction,
                raw_sample,
                args.mano_assets_root,
                args.orientation_source,
                args.translation_rollout_source,
                args.c0_anchor_source,
                first_valid_frame_idx,
                use_cam0_render=use_cam0_render,
                pred_anchor_frame_indices=pred_c0_anchor_frame_indices,
            )
    else:
        gt_geom_render = _compute_gt_cam_geom(raw_sample, args.mano_assets_root) if show_gt else None
        pred_geom_render = None if args.gt_only else prediction["pred_geom_c"]
    if args.gt_only and gt_geom_render is None:
        raise RuntimeError("--gt-only requires GT MANO parameters in sample.pt")

    # Get background image paths if needed
    background_image_paths = None
    background_source = None
    if args.use_first_image_background:
        if "first_img" not in raw_sample:
            raise KeyError("--use-first-image-background requires sample.first_img")
        background_source = {"type": "sample.first_img", "reused_for_all_frames": True}
    elif "imgseq" in raw_sample:
        background_source = {"type": "sample.imgseq"}
    elif args.overlay and "first_img" in raw_sample and not use_per_frame_background:
        background_source = {"type": "sample.first_img"}

    needs_background_paths = (
        args.overlay
        and args.camera_mode == "dataset"
        and not args.use_first_image_background
        and "imgseq" not in raw_sample
        and (use_per_frame_background or "first_img" not in raw_sample)
    )
    if needs_background_paths:
        try:
            background_image_paths, background_source = _load_background_image_paths(
                sample_path,
                raw_sample,
                args.hamer_root,
                args.hamer_input_root,
                args.hamer_cache_mode,
                args.egodex_first_frame_root,
                rgb_root=args.rgb_root,
                sample_info=sample_info,
            )
        except (FileNotFoundError, KeyError, RuntimeError) as exc:
            if args.rgb_root is not None:
                raise RuntimeError(
                    f"Explicit --rgb-root could not provide the overlay frames: {exc}"
                ) from exc
            print(f"Warning: unable to resolve background image paths; rendering without background: {exc}")
            background_source = {"type": "none", "reason": str(exc)}

    # Prepare fixed intrinsics if needed
    fixed_K = None
    if args.camera_mode == "fixed":
        from demo.render import make_fixed_intrinsics
        fixed_K = make_fixed_intrinsics(width=args.fixed_width, height=args.fixed_height, focal=args.fixed_focal)

    glctx = None
    if render_device.type == "cuda":
        import nvdiffrast.torch as dr

        glctx = dr.RasterizeCudaContext()

    rgb_frames: list[np.ndarray] = []
    overlay_frames: list[np.ndarray] = []
    joints_overlay_frames: list[np.ndarray] = []
    frame_metas: list[dict] = []
    skipped_frame_metas: list[dict] = []

    for frame_idx in frame_indices:
        # Get verts and valid hands for this frame
        primary_geom_render = gt_geom_render if args.gt_only else pred_geom_render
        verts_frame = primary_geom_render["verts"][frame_idx].detach().cpu().numpy()

        hand_valid = _hand_valid_for_frame(raw_sample, frame_idx)
        if not bool(np.any(hand_valid)):
            skipped_frame_metas.append({
                "frame_idx": frame_idx,
                "valid_hands": hand_valid.tolist(),
                "reason": "no_valid_hands",
            })
            print(f"Skipping frame {frame_idx}: no valid hands")
            continue
        comparison_valid = hand_valid.copy()
        condition_hand_indices = raw_sample.get("bbx_condition_hand_indices")
        if condition_hand_indices is not None:
            selected = np.zeros(2, dtype=bool)
            selected[np.asarray(condition_hand_indices, dtype=np.int64)] = True
            comparison_valid &= selected

        # Get joints for overlay
        joints_frame = primary_geom_render["joints"][frame_idx].detach().cpu().numpy()
        gt_verts_frame = None
        if gt_geom_render is not None and not args.gt_only:
            gt_verts_frame = gt_geom_render["verts"][frame_idx].detach().cpu().numpy()

        # Get camera and background
        camera_frame_idx = None
        background_frame_idx = None
        if args.camera_mode == "dataset":
            camera_frame_idx = 0 if use_cam0_render else frame_idx
            K = _select_camera_intrinsics(raw_sample, camera_frame_idx)
            background_frame_idx = (
                0
                if args.use_first_image_background
                else _background_frame_index(render_mode, frame_idx, use_per_frame_background)
            )
            background = _select_background_frame(
                raw_sample,
                frame_idx,
                background_image_paths,
                background_frame_idx=background_frame_idx,
                use_first_image_background=args.use_first_image_background,
            )
            if background is not None:
                height, width = background.shape[:2]
            else:
                height = int(round(float(K[1, 2]) * 2.0))
                width = int(round(float(K[0, 2]) * 2.0))
        else:
            K = fixed_K
            height = args.fixed_height
            width = args.fixed_width
            background = None
        if args.render_scale != 1.0:
            import cv2

            scaled_width = max(1, int(round(width * args.render_scale)))
            scaled_height = max(1, int(round(height * args.render_scale)))
            K = np.asarray(K, dtype=np.float32).copy()
            K[0, :] *= scaled_width / width
            K[1, :] *= scaled_height / height
            if background is not None:
                background = cv2.resize(background, (scaled_width, scaled_height))
            width = scaled_width
            height = scaled_height

        # Render
        render_result = render_frame(
            verts_frame=verts_frame,
            valid_hands=hand_valid,
            left_faces=left_faces,
            right_faces=right_faces,
            K=K,
            height=height,
            width=width,
            render_device=render_device,
            background_rgb=background if args.overlay else None,
            gt_verts_frame=gt_verts_frame if args.overlay else None,
            primary_is_gt=args.gt_only,
            glctx=glctx,
        )
        rgb_frames.append(_draw_text_coords(render_result.rgb, text_coords))

        if args.overlay:
            overlay_frame = render_result.overlay if render_result.overlay is not None else render_result.rgb
            if args.draw_bbx_comparison:
                bbx_frame_idx = 0 if use_cam0_render else frame_idx
                overlay_frame = _draw_bbx_comparison(
                    overlay_frame,
                    torch.as_tensor(raw_sample["bbx_xys"])[bbx_frame_idx].cpu().numpy(),
                    verts_frame,
                    comparison_valid,
                    K,
                )
            overlay_frames.append(_draw_text_coords(overlay_frame, text_coords))

        if args.save_joints and background is not None:
            joints_overlay_frames.append(
                _draw_text_coords(_draw_joints_overlay(background, joints_frame, hand_valid, K), text_coords)
            )

        frame_metas.append({
            "frame_idx": frame_idx,
            "height": height,
            "width": width,
            "valid_hands": hand_valid.tolist(),
            "rendered_hands": render_result.rendered_hands,
            "gt_rendered_hands": render_result.gt_rendered_hands,
            "intrinsics": K.tolist() if isinstance(K, np.ndarray) else K,
            "camera_frame_idx": camera_frame_idx,
            "background_frame_idx": background_frame_idx,
            "bbx_follow": (
                _bbx_follow_metrics(
                    torch.as_tensor(raw_sample["bbx_xys"])[
                        0 if use_cam0_render else frame_idx
                    ].cpu().numpy(),
                    verts_frame,
                    comparison_valid,
                    K,
                )
                if args.draw_bbx_comparison
                else []
            ),
        })

    if not rgb_frames:
        raise RuntimeError("No frames with valid hands to render")

    # Save outputs
    if args.render_all:
        if args.save_rgb:
            save_rgb_video(out_dir / "render_rgb.mp4", rgb_frames, fps=args.fps)
        if overlay_frames:
            save_rgb_video(out_dir / "render_overlay.mp4", overlay_frames, fps=args.fps)
            save_rgb(out_dir / "render_overlay_frame0.png", overlay_frames[0])
        if joints_overlay_frames:
            save_rgb_video(out_dir / "joints_overlay.mp4", joints_overlay_frames, fps=args.fps)
    else:
        if args.save_rgb:
            save_rgb(out_dir / "render_rgb.png", rgb_frames[0])
        if overlay_frames:
            save_rgb(out_dir / "render_overlay.png", overlay_frames[0])
        if joints_overlay_frames:
            save_rgb(out_dir / "joints_overlay.png", joints_overlay_frames[0])

    bbx_follow_records = [
        item
        for frame_meta in frame_metas
        for item in frame_meta.get("bbx_follow", [])
    ]
    bbx_follow_summary = None
    if bbx_follow_records:
        bbx_follow_summary = {
            "num_hand_frames": len(bbx_follow_records),
            "mean_iou": float(np.mean([item["iou"] for item in bbx_follow_records])),
            "mean_center_error_px": float(
                np.mean([item["center_error_px"] for item in bbx_follow_records])
            ),
            "mean_center_error_over_target_size": float(
                np.mean(
                    [item["center_error_over_target_size"] for item in bbx_follow_records]
                )
            ),
            "mean_pred_size_over_target_size": float(
                np.mean([item["pred_size_over_target_size"] for item in bbx_follow_records])
            ),
        }

    # Save metadata
    render_meta = {
        "prediction_path": str(prediction_path),
        "sample_path": str(sample_path),
        "mode": render_mode,
        "text": render_text,
        "text_coords": [{"x": x, "y": y} for x, y in text_coords],
        "text_source": sample_info.get("text_source"),
        "text_option_index": sample_info.get("text_option_index"),
        "render_all": args.render_all,
        "fps": args.fps,
        "camera_mode": args.camera_mode,
        "render_camera_mode": (
            "cam0_fixed"
            if use_cam0_render
            else "per_frame_raw" if args.geometry_source == "world_raw" else args.camera_mode
        ),
        "geometry_source": args.geometry_source,
        "orientation_source": args.orientation_source if args.geometry_source == "world_raw" else None,
        "translation_rollout_source": (
            args.translation_rollout_source if args.geometry_source == "world_raw" else None
        ),
        "c0_anchor_source": (
            args.c0_anchor_source
            if args.geometry_source == "world_raw" and has_c0_rollout_prediction
            else None
        ),
        "extrinsic_key": (
            "T_w2c_raw[0]"
            if use_cam0_render
            else "T_w2c_raw" if args.geometry_source == "world_raw" else None
        ),
        "rollout_anchor_frame_idx": (
            {
                hand: int(frame_idx)
                for hand, frame_idx in zip(
                    ("left", "right"),
                    pred_c0_anchor_frame_indices[0].detach().cpu().tolist(),
                )
            }
            if (
                args.geometry_source == "world_raw"
                and has_c0_rollout_prediction
                and pred_c0_anchor_frame_indices is not None
            )
            else 0
            if args.geometry_source == "world_raw" and has_c0_rollout_prediction
            else first_valid_frame_idx if args.geometry_source == "world_raw" else None
        ),
        "rollout_anchor_policy": (
            "nearest_valid_per_hand"
            if pred_c0_anchor_frame_indices is not None
            else "frame_zero"
            if args.geometry_source == "world_raw" and has_c0_rollout_prediction
            else None
        ),
        "uses_bbx_decode": args.geometry_source == "incam" and not args.gt_only,
        "overlay": args.overlay,
        "save_rgb": args.save_rgb,
        "save_joints": args.save_joints,
        "gt_only": args.gt_only,
        "show_gt": bool(show_gt),
        "overlay_gt": bool(args.overlay and gt_geom_render is not None and not args.gt_only),
        "gt_source": (
            "sample.mano_params_c (camera-anchored c0 comparison)"
            if use_camera_gt_for_c0_comparison and gt_geom_render is not None
            else "sample.mano_params_w root-param converted with T_w2c_raw[0]"
            if use_cam0_render and gt_geom_render is not None
            else "sample.mano_params_w root-param converted with T_w2c_raw"
            if args.geometry_source == "world_raw" and gt_geom_render is not None
            else "sample.mano_params_c" if gt_geom_render is not None else None
        ),
        "render_device": str(render_device),
        "render_scale": args.render_scale,
        "background_source": background_source,
        "draw_bbx_comparison": args.draw_bbx_comparison,
        "bbx_follow_summary": bbx_follow_summary,
        "background_frame_policy": (
            "first_image_reused"
            if args.use_first_image_background
            else "per_frame" if use_per_frame_background else "first_frame"
        ),
        "num_requested_frames": len(frame_indices),
        "num_rendered_frames": len(frame_metas),
        "num_skipped_frames": len(skipped_frame_metas),
        "skipped_frames": skipped_frame_metas,
        "frames": frame_metas,
    }
    save_json(out_dir / "render_meta.json", render_meta)

    print(f"Saved renders to: {out_dir}")


if __name__ == "__main__":
    main()
