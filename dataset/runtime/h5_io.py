from __future__ import annotations

import ast
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from dataset.runtime.camera_geometry import camera_image_hw
from dataset.runtime.registry import (
    PACKAGE_SPLIT_NAMES,
    SEQUENCE_SAMPLE_KEYS,
    SLIDING_STATIC_TENSOR_KEYS,
    TARGET_XY_PATTERN,
    TEXT_FILENAME_BY_DATASET,
    UNKNOWN_COORD,
    WITHOUT_COORD,
    WITH_COORD,
    _hoi4d_cache_key_from_stem,
)

_SLIDING_NON_TIME_H5_KEYS = SLIDING_STATIC_TENSOR_KEYS | {"text_option_group_id"}

_DEBUG_TIMING = os.environ.get("DEBUG_TIMING", "0").upper() in {"1", "TRUE", "YES", "ON"}
_DEBUG_TIMING_DATASET_SLOW_MS = float(os.environ.get("DEBUG_TIMING_DATASET_SLOW_MS", "200"))
_LOAD_HAMER_META = os.environ.get("GENHAND_LOAD_HAMER_META", "0").upper() in {"1", "TRUE", "YES", "ON"}
_LOAD_IMGSEQ = os.environ.get("GENHAND_LOAD_IMGSEQ", "0").upper() in {"1", "TRUE", "YES", "ON"}
_SKIP_H5_TOP_LEVEL_KEYS = set()
if not _LOAD_HAMER_META:
    _SKIP_H5_TOP_LEVEL_KEYS.add("hamer_meta")
if not _LOAD_IMGSEQ:
    _SKIP_H5_TOP_LEVEL_KEYS.add("imgseq")


def _process_rss_gb() -> float | None:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            fields = f.read().split()
        rss_pages = int(fields[1])
        page_size = os.sysconf("SC_PAGE_SIZE")
        return rss_pages * page_size / 1024**3
    except (OSError, ValueError, IndexError):
        return None


def load_pt(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _decode_h5_text_value(value: Any) -> Any:
    if isinstance(value, bytes):
        # Re-enter the string branch because legacy files may contain bytes
        # whose decoded payload is itself a serialized bytes literal.
        return _decode_h5_text_value(value.decode("utf-8"))
    if isinstance(value, str):
        # Some legacy materialized 120-frame HDF5 files converted byte strings
        # with ``str(item)`` before writing them.  That persisted paths such as
        # ``b'/path/to/video.mp4#frame=000123'`` as literal text.  Decode only
        # exact Python byte literals so ordinary strings that merely start with
        # "b" remain untouched.
        if len(value) >= 3 and value[0] in {"b", "B"} and value[1] in {"'", '"'}:
            try:
                literal_value = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                literal_value = None
            if isinstance(literal_value, bytes):
                return _decode_h5_text_value(literal_value.decode("utf-8"))
        return value
    if isinstance(value, (list, tuple)):
        return [_decode_h5_text_value(item) for item in value]
    if hasattr(value, "tolist"):
        return _decode_h5_text_value(value.tolist())
    return value


def _numeric_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def normalize_text_options(value: Any) -> list[str]:
    value = _decode_h5_text_value(value)
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return [stripped]
            return normalize_text_options(parsed)
        return [stripped]
    if isinstance(value, dict):
        option_keys = [key for key in value.keys() if not str(key).startswith("_")]
        return [
            str(_decode_h5_text_value(value[key])).strip()
            for key in sorted(option_keys, key=lambda item: _numeric_key(str(item)))
            if str(_decode_h5_text_value(value[key])).strip()
        ]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def normalize_text_option_coord_states(value: Any, expected_len: int | None = None) -> list[str]:
    states = [
        str(item).strip()
        for item in normalize_text_options(value)
        if str(item).strip()
    ]
    normalized = [
        state if state in {WITH_COORD, WITHOUT_COORD, UNKNOWN_COORD} else UNKNOWN_COORD
        for state in states
    ]
    if expected_len is not None and len(normalized) != expected_len:
        return []
    return normalized


def parse_caption_coord_ratio(text: Any) -> torch.Tensor:
    if not isinstance(text, str):
        return torch.zeros(0, 2, dtype=torch.float32)
    matches = TARGET_XY_PATTERN.findall(text)
    if not matches:
        return torch.zeros(0, 2, dtype=torch.float32)
    return torch.tensor(
        [[float(x), float(y)] for x, y in matches],
        dtype=torch.float32,
    )


def load_h5(
    path: Path,
    *,
    skip_scene: bool = False,
    window_slice: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    import h5py

    result = {}

    with h5py.File(path, "r") as f:
        active_slice: tuple[int, int, int] | None = None
        if window_slice is not None:
            slice_start, slice_end, expected_source_length = (
                int(window_slice[0]),
                int(window_slice[1]),
                int(window_slice[2]),
            )
            actual_length: int | None = None
            if "length" in f.attrs:
                actual_length = int(f.attrs["length"])
            elif "length" in f:
                actual_length = int(f["length"][()])
            else:
                for seq_key in SEQUENCE_SAMPLE_KEYS:
                    if seq_key in f and getattr(f[seq_key], "shape", None):
                        actual_length = int(f[seq_key].shape[0])
                        break
            if actual_length == expected_source_length:
                active_slice = (slice_start, slice_end, expected_source_length)

        skip_recomputed_cam_vel = bool(active_slice is not None and "T_w2c" in f)

        def convert_value(v, key_name: str | None = None):
            if isinstance(v, h5py.Dataset):
                if h5py.check_string_dtype(v.dtype) is not None:
                    return _decode_h5_text_value(v[()])
                if (
                    active_slice is not None
                    and v.dtype != object
                    and v.ndim > 0
                    and key_name not in _SLIDING_NON_TIME_H5_KEYS
                    and int(v.shape[0]) == active_slice[2]
                ):
                    arr = v[active_slice[0] : active_slice[1]]
                    return torch.from_numpy(arr)
                # Convert dataset to numpy, then to torch tensor if applicable
                arr = v[()]
                if arr.dtype == object or arr.ndim == 0:
                    return _decode_h5_text_value(arr)
                return torch.from_numpy(arr)
            elif isinstance(v, h5py.Group):
                # Recursively convert group to dict
                return convert_group(v)
            elif isinstance(v, (int, float, str, bool)):
                return v
            else:
                return v

        def convert_group(grp: h5py.Group) -> dict[str, Any]:
            out = {}
            # Copy attributes
            for k, v in grp.attrs.items():
                out[k] = _decode_h5_text_value(v)
            # Copy datasets/groups
            for k, v in grp.items():
                out[k] = convert_value(v, key_name=k)
            return out

        if (
            active_slice is not None
            and not skip_scene
            and "first_img" not in f
            and "imgseq" in f
            and "imgseq" not in _SKIP_H5_TOP_LEVEL_KEYS
        ):
            result["first_img"] = torch.from_numpy(f["imgseq"][0])

        for key in f.keys():
            if key in _SKIP_H5_TOP_LEVEL_KEYS:
                continue
            if skip_scene and key in {"first_img", "xyzmap", "K_depth"}:
                continue
            if skip_recomputed_cam_vel and key in {"cam_angvel", "cam_tvel"}:
                continue
            result[key] = convert_value(f[key], key_name=key)
        # Copy top-level attributes
        for key in f.attrs.keys():
            result[key] = _decode_h5_text_value(f.attrs[key])

        if active_slice is not None:
            result["length"] = int(active_slice[1] - active_slice[0])
            result["_h5_window_sliced"] = True

        # Preserve K's image dimensions even when static RGB is skipped or
        # replaced by a resized sliding-scene sidecar. Reads shape only.
        image_shape = f["first_img"].shape[:2] if "first_img" in f else None
        geometry = result
        if "K_depth" in f and "K_depth" not in result:
            geometry = {**result, "K_depth": torch.from_numpy(f["K_depth"][()])}
        depth_shape = f["xyzmap"].shape[:2] if "xyzmap" in f else None
        result["camera_image_hw"] = camera_image_hw(geometry, image_shape, depth_shape)

    return result


def load_data(
    path: Path,
    *,
    skip_scene: bool = False,
    window_slice: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Load data from .pt or .h5 file."""
    if path.suffix == ".h5":
        return load_h5(path, skip_scene=skip_scene, window_slice=window_slice)
    sample = load_pt(path)
    sample["camera_image_hw"] = camera_image_hw(sample)
    if skip_scene:
        for key in ("first_img", "xyzmap", "K_depth"):
            sample.pop(key, None)
    return sample


def load_image_path_metadata(path: Path) -> dict[str, Any]:
    """Load only fields needed to resolve RGB locators from one package.

    Full training packages commonly contain several MiB of MANO, scene, and
    visual-condition tensors. Reading those tensors while building an offline
    DINO manifest turns a metadata scan into a large storage scan, even though
    none of them can affect the RGB locator. PT packages have no selective
    reader, so they retain the safe full-load fallback.
    """
    if path.suffix != ".h5":
        return load_pt(path)

    import h5py

    result: dict[str, Any] = {}
    with h5py.File(path, "r") as h5_file:
        for key, value in h5_file.attrs.items():
            result[key] = _decode_h5_text_value(value)

        if "image_paths" in h5_file:
            result["image_paths"] = _decode_h5_text_value(
                h5_file["image_paths"][...]
            )

        meta_group = h5_file.get("meta")
        if isinstance(meta_group, h5py.Group):
            meta: dict[str, Any] = {
                key: _decode_h5_text_value(value)
                for key, value in meta_group.attrs.items()
            }
            if "img_paths" in meta_group:
                meta["img_paths"] = _decode_h5_text_value(
                    meta_group["img_paths"][...]
                )
            result["meta"] = meta

        if "length" not in result:
            meta = result.get("meta", {})
            if isinstance(meta, dict) and "length" in meta:
                result["length"] = int(meta["length"])
            else:
                for key in ("T_w2c_raw", "K_fullimg", "kp2d"):
                    if key in h5_file and h5_file[key].ndim > 0:
                        result["length"] = int(h5_file[key].shape[0])
                        break
    if "length" not in result:
        raise ValueError(f"Cannot infer sequence length from {path}")
    return result


def load_external_visual_sidecar(
    path: Path,
    *,
    include_f_imgseq: bool = True,
    slice_bounds_fn=None,
) -> dict[str, Any]:
    """Load only conditioning tensors from a compact HDF5 sidecar."""
    if path.suffix != ".h5":
        return load_pt(path)

    import h5py

    result: dict[str, Any] = {}
    with h5py.File(path, "r") as h5_file:
        slice_start: int | None = None
        slice_end: int | None = None
        external_length: int | None = None
        if slice_bounds_fn is not None:
            ref_key = "f_imgseq" if (include_f_imgseq and "f_imgseq" in h5_file) else (
                "bbx_xys" if "bbx_xys" in h5_file else None
            )
            if ref_key is not None:
                ref_ds = h5_file[ref_key]
                valid_ref = (
                    (ref_key == "f_imgseq" and ref_ds.ndim == 3 and tuple(ref_ds.shape[1:]) == (2, 1024))
                    or (ref_key == "bbx_xys" and ref_ds.ndim == 3 and tuple(ref_ds.shape[1:]) == (2, 3))
                )
                if valid_ref:
                    external_length = int(ref_ds.shape[0])
                    slice_start, slice_end = slice_bounds_fn(external_length)

        def read_ds(ds) -> torch.Tensor:
            if (
                slice_start is not None
                and slice_end is not None
                and external_length is not None
                and ds.ndim > 0
                and int(ds.shape[0]) == external_length
                and (slice_start != 0 or slice_end != external_length)
            ):
                return torch.from_numpy(ds[slice_start:slice_end])
            return torch.from_numpy(ds[...])

        tensor_keys = ("f_imgseq", "bbx_xys") if include_f_imgseq else ("bbx_xys",)
        for key in tensor_keys:
            if key in h5_file:
                result[key] = read_ds(h5_file[key])
        sidecar_mask: dict[str, torch.Tensor] = {}
        for name in ("has_bbx_mask", "has_f_imgseq_mask"):
            key = f"mask/{name}"
            if key in h5_file:
                sidecar_mask[name] = read_ds(h5_file[key])
        result["mask"] = sidecar_mask
        if slice_start is not None and slice_end is not None:
            result["length"] = int(slice_end - slice_start)
        elif "length" in h5_file.attrs:
            result["length"] = int(h5_file.attrs["length"])
        for key in ("cache_key", "join_key", "visual_bbox_source"):
            if key in h5_file.attrs:
                result[key] = _decode_h5_text_value(h5_file.attrs[key])
        for float_attr in (
            "hamer_rescale_factor",
            "detector_bbox_scale",
            "gt_bbox_source_bbox_model_expansion",
        ):
            if float_attr in h5_file.attrs:
                result[float_attr] = float(h5_file.attrs[float_attr])
    return result


def load_external_scene_sidecar(path: Path) -> dict[str, Any]:
    """Load one compact static-scene HDF5 sidecar."""
    if path.suffix != ".h5":
        raise ValueError(f"External scene sidecar must be HDF5: {path}")

    import h5py
    import numpy as np

    with h5py.File(path, "r") as h5_file:
        if str(h5_file.attrs.get("status", "")) != "complete":
            raise RuntimeError(f"External scene sidecar is incomplete: {path}")
        for key in ("first_img", "xyzmap", "K_depth"):
            if key not in h5_file:
                raise KeyError(f"External scene sidecar is missing {key}: {path}")
        first_img = np.asarray(h5_file["first_img"], dtype=np.uint8)
        xyzmap = np.asarray(h5_file["xyzmap"], dtype=np.float32)
        K_depth = np.asarray(h5_file["K_depth"], dtype=np.float32)
        if first_img.ndim != 3 or first_img.shape[-1] != 3:
            raise RuntimeError(f"Invalid scene first_img shape in {path}: {first_img.shape}")
        if xyzmap.shape != first_img.shape or not np.isfinite(xyzmap).all():
            raise RuntimeError(f"Invalid scene xyzmap in {path}: {xyzmap.shape}")
        if K_depth.shape != (3, 3) or not np.isfinite(K_depth).all():
            raise RuntimeError(f"Invalid scene K_depth in {path}: {K_depth.shape}")
        if not bool((xyzmap[..., 2] > 0).any()):
            raise RuntimeError(f"External scene has no positive depth: {path}")
        result = {
            "first_img": torch.from_numpy(first_img),
            "xyzmap": torch.from_numpy(xyzmap),
            "K_depth": torch.from_numpy(K_depth),
            "length": int(h5_file.attrs.get("source_length", -1)),
        }
        if "condition_mask/has_scene_mask" in h5_file:
            result["has_scene_mask"] = torch.from_numpy(
                np.asarray(
                    h5_file["condition_mask/has_scene_mask"],
                    dtype=np.bool_,
                )
            )
        for key in ("cache_key", "join_key", "source_h5"):
            if key in h5_file.attrs:
                result[key] = _decode_h5_text_value(h5_file.attrs[key])
    return result


def read_sample_length(path: Path) -> int:
    """Read a package length without materializing the whole h5 when possible."""
    path = Path(path)
    if path.suffix == ".h5":
        import h5py

        with h5py.File(path, "r") as f:
            if "length" in f.attrs:
                return int(f.attrs["length"])
            if "length" in f:
                return int(f["length"][()])
            for key in SEQUENCE_SAMPLE_KEYS:
                if key in f and getattr(f[key], "shape", None):
                    return int(f[key].shape[0])
        raise KeyError(f"HDF5 sample has no readable length: {path}")

    sample = load_pt(path)
    return int(sample["length"])


def read_manifest_lengths(
    manifest_path: Path | str,
    files: list[Path],
) -> list[int]:
    """Resolve package lengths from a JSONL manifest without opening each H5."""
    manifest_path = Path(manifest_path).expanduser()
    if not manifest_path.is_file():
        raise RuntimeError(f"Sequence-length manifest does not exist: {manifest_path}")

    length_by_name: dict[str, int] = {}
    with manifest_path.open("r", encoding="utf-8") as manifest_file:
        for line_number, raw_line in enumerate(manifest_file, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                row = json.loads(raw_line)
                raw_path = (
                    row.get("output_relpath")
                    or row.get("rel_file")
                    or row.get("path")
                )
                length = int(row["length"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid sequence-length manifest row {line_number} in "
                    f"{manifest_path}"
                ) from exc
            if raw_path is None or length <= 0:
                raise ValueError(
                    f"Invalid path/length at row {line_number} in {manifest_path}"
                )
            name = Path(str(raw_path)).name
            previous = length_by_name.get(name)
            if previous is not None and previous != length:
                raise ValueError(
                    f"Conflicting lengths for {name!r} in {manifest_path}: "
                    f"{previous} and {length}"
                )
            length_by_name[name] = length

    missing = [path.name for path in files if path.name not in length_by_name]
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(
            f"Sequence-length manifest {manifest_path} is missing "
            f"{len(missing)} package files (first: {preview})"
        )
    return [length_by_name[path.name] for path in files]


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def infer_package_split(data_dir: Path) -> str | None:
    if data_dir.name in PACKAGE_SPLIT_NAMES:
        return data_dir.name
    return None


def build_hamer_index(
    dataset_name: str,
    hamer_root: Path,
    split: str | None = None,
) -> dict[str, Path]:
    dataset_dir = hamer_root / dataset_name
    if not dataset_dir.is_dir():
        raise RuntimeError(f"HaMeR directory does not exist: {dataset_dir}")

    if split is not None:
        search_root = dataset_dir / split
        if not search_root.is_dir():
            raise RuntimeError(
                f"HaMeR split directory does not exist for dataset={dataset_name}, split={split}: {search_root}"
            )
    else:
        search_root = dataset_dir

    index: dict[str, Path] = {}
    for path in sorted(search_root.rglob("*.pt")):
        if dataset_name == "hoi4d":
            key = _hoi4d_cache_key_from_stem(path.stem)
        else:
            key = path.stem
        existing = index.get(key)
        if existing is not None and existing != path:
            raise RuntimeError(
                f"Duplicate HaMeR key={key} for dataset={dataset_name} "
                f"under {search_root}: {existing} and {path}"
            )
        index[key] = path
    return index


def build_text_index(
    dataset_name: str,
    text_root: Path,
    split: str | None = None,
) -> dict[str, dict[str, Any]]:
    filename = TEXT_FILENAME_BY_DATASET.get(dataset_name)
    if filename is None:
        return {}

    if split is None:
        raise RuntimeError(
            f"Text annotations require a package split for dataset={dataset_name}, "
            f"but data_dir is not under a split directory: {text_root}"
        )

    path = text_root / split / filename
    if not path.exists():
        raise RuntimeError(
            f"Missing text annotation file for dataset={dataset_name}, split={split}: {path}"
        )

    index: dict[str, dict[str, Any]] = {}
    for row in _iter_jsonl(path):
        key = str(row["id"])
        index[key] = row
    return index


def resolve_caption(text_row: dict[str, Any] | None) -> tuple[str, bool]:
    if text_row is None:
        return "", False

    for item in text_row.get("text_annotations", []):
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip(), True
    return "", False


def _excluded_package_names(data_dir: Path) -> frozenset[str]:
    """Read reversible, exact-filename exclusions without moving source data."""
    path = data_dir / ".excluded_packages.json"
    if not path.exists():
        return frozenset()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read package exclusions: {path}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != "genhand-package-exclusions-v1":
        raise ValueError(f"Invalid package exclusion schema: {path}")
    names = payload.get("files")
    if not isinstance(names, list) or any(
        not isinstance(name, str)
        or Path(name).name != name
        or "\\" in name
        or Path(name).suffix not in {".h5", ".pt"}
        for name in names
    ):
        raise ValueError(f"Exclusions must be exact package basenames: {path}")
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate package exclusions: {path}")
    return frozenset(names)


@lru_cache(maxsize=None)
def _package_files_cached(data_dir_text: str) -> tuple[Path, ...]:
    """Return a directory's package list with an optional persistent cache."""
    data_dir = Path(data_dir_text).expanduser().resolve()
    excluded_names = _excluded_package_names(data_dir)
    cache_root_value = os.environ.get("GENHAND_DATASET_INDEX_CACHE_DIR")
    if not cache_root_value:
        files = sorted(data_dir.glob("*.h5"))
        if not files:
            files = sorted(data_dir.glob("*.pt"))
        return tuple(path for path in files if path.name not in excluded_names)

    stat = data_dir.stat()
    directory_state = {
        "path": str(data_dir),
        "mtime_ns": stat.st_mtime_ns,
        "inode": stat.st_ino,
    }
    if excluded_names:
        # Content participates in the fingerprint even if the manifest was
        # edited in place and the directory mtime did not change. Existing
        # running datasets keep their already-instantiated file lists.
        directory_state["excluded_packages"] = sorted(excluded_names)
    digest = hashlib.sha256(str(data_dir).encode("utf-8")).hexdigest()
    cache_root = Path(cache_root_value).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"packages-{digest}.json"
    lock_path = cache_root / f"packages-{digest}.lock"

    def load_cached() -> tuple[Path, ...] | None:
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("schema") != "genhand-package-files-v1":
            return None
        if payload.get("directory_state") != directory_state:
            return None
        names = payload.get("names")
        if not isinstance(names, list) or not names:
            return None
        return tuple(data_dir / str(name) for name in names if str(name) not in excluded_names)

    import fcntl

    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        cached = load_cached()
        if cached is not None:
            return cached
        files = sorted(data_dir.glob("*.h5"))
        if not files:
            files = sorted(data_dir.glob("*.pt"))
        files = [path for path in files if path.name not in excluded_names]
        if not files:
            return ()
        payload = {
            "schema": "genhand-package-files-v1",
            "directory_state": directory_state,
            "names": [path.name for path in files],
        }
        temporary = cache_path.with_suffix(f".json.tmp.{os.getpid()}")
        temporary.write_text(
            json.dumps(payload, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, cache_path)
        return tuple(files)

