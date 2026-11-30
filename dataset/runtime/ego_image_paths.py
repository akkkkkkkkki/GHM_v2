"""Resolve per-frame RGB paths from the packed ``ego_img`` indices.

The training HDF5 files intentionally omit full image sequences.  Their sibling
``ego_img`` tree keeps a lightweight ``meta/img_paths`` index for every base
sequence.  Materialized fixed-length windows are mapped back to that base
sequence and sliced here.  EgoDex stores video metadata instead of PNG paths, so
it is exposed through the same ``mp4#frame=N`` URI convention used by HaMeR.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any


DEFAULT_EGO_IMG_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego_img"
)
DEFAULT_DIRECT_RGB_ROOT = Path("/inspire/dataset/mano-hand/rgb")
DEFAULT_EGODEX_TRAIN_VIDEO_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/egodex/egodex-clips"
)
DEFAULT_EGODEX_TEST_VIDEO_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/egodex/test"
)

SUPPORTED_DATASET_DIRS = {
    "arctic",
    "egodex",
    "h2o",
    "hoi4d",
    "hot3d",
    "oakink2clip",
    "oakink2clip_validall",
    "taco",
}

_BASE_SEQUENCE_PATTERN = re.compile(r"^(seq_[0-9]+)(?:_|$)")

_DIRECT_RGB_DATASET_ALIASES = {
    "arctic": "arctic",
    "h2o": "h2o",
    "hoi4d": "hoi4d",
    "hot3d": "hot3d",
    "oakink2clip": "oakink2clip",
    # The valid-all packages are another annotation view over the same RGB
    # sequences, so both package trees share one image cache.
    "oakink2clip_validall": "oakink2clip",
    "taco": "taco",
}


def _decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def infer_ego_img_dataset_dir(data_dir: Path | str) -> str:
    """Infer the ``ego_img/<dataset>`` directory from a configured data root."""
    data_dir = Path(data_dir)
    dataset_dir = data_dir.parent.name if data_dir.name in {"train", "val", "test"} else data_dir.name
    if dataset_dir == "hot3dclip":
        dataset_dir = "hot3d"
    if dataset_dir not in SUPPORTED_DATASET_DIRS:
        raise KeyError(
            f"Cannot map data directory {data_dir} to ego_img; inferred {dataset_dir!r}, "
            f"supported={sorted(SUPPORTED_DATASET_DIRS)}"
        )
    return dataset_dir


def infer_base_sequence_filename(
    sample_path: Path | str,
    sample: dict[str, Any] | None = None,
) -> str:
    """Map ``seq_N`` or ``seq_N_w...`` packages to ``seq_N.h5``."""
    sample_path = Path(sample_path)
    match = _BASE_SEQUENCE_PATTERN.match(sample_path.stem)
    if match is not None:
        return f"{match.group(1)}.h5"

    meta = (sample or {}).get("meta", {})
    if isinstance(meta, dict):
        for key in ("seq_idx", "seq_id"):
            value = meta.get(key)
            if isinstance(value, (int, str)) and str(value).isdigit():
                return f"seq_{int(value)}.h5"
    raise KeyError(f"Cannot infer base ego_img sequence from {sample_path}")


def _egodex_video_root(split: str, train_root: str, test_root: str) -> Path:
    return Path(train_root if split == "train" else test_root).expanduser().resolve()


def _egodex_video_paths(
    h5_file: Any,
    ego_h5_path: Path,
    split: str,
    length: int,
    train_video_root: str,
    test_video_root: str,
) -> tuple[str, ...]:
    meta = h5_file.get("meta")
    if meta is None:
        raise KeyError(f"{ego_h5_path} has no meta group")
    dataset_id = _decode_text(meta.attrs.get("dataset_id", "")).lower()
    if dataset_id != "egodex":
        raise KeyError(f"{ego_h5_path} has no meta/img_paths and is not EgoDex")

    sequence_id = _decode_text(meta.attrs.get("sequence_id", "")).strip()
    if not sequence_id:
        raise KeyError(f"{ego_h5_path} has no meta.sequence_id")
    relative_sequence = Path(sequence_id)
    if relative_sequence.is_absolute() or ".." in relative_sequence.parts:
        raise ValueError(f"Unsafe EgoDex sequence_id={sequence_id!r} in {ego_h5_path}")

    first_frame_offset = int(meta.attrs.get("first_frame_offset", 0))
    if first_frame_offset < 0:
        raise ValueError(
            f"Invalid EgoDex first_frame_offset={first_frame_offset} in {ego_h5_path}"
        )

    video_root = _egodex_video_root(
        split,
        train_video_root,
        test_video_root,
    )
    relative_video = relative_sequence.with_suffix(".mp4")
    candidates = [video_root / relative_video]
    if relative_video.parts and re.fullmatch(
        r"part[0-9]+",
        relative_video.parts[0],
        re.IGNORECASE,
    ):
        candidates.append(video_root.joinpath(*relative_video.parts[1:]))
    video_path = next((path for path in candidates if path.is_file()), None)
    if video_path is None:
        raise FileNotFoundError(
            f"EgoDex video for {ego_h5_path.name} was not found; tried "
            + ", ".join(str(path) for path in candidates)
        )

    return tuple(
        f"{video_path}#frame={first_frame_offset + frame_idx:06d}"
        for frame_idx in range(length)
    )


def _egodex_video_paths_from_sample(
    sample: dict[str, Any],
    sample_path: Path,
    split: str,
    train_video_root: str,
    test_video_root: str,
) -> tuple[str, ...]:
    """Resolve EgoDex directly when its legacy ego_img index is absent."""
    meta = sample.get("meta")
    if not isinstance(meta, dict):
        raise KeyError(f"{sample_path} has no metadata for direct EgoDex lookup")
    dataset_id = _decode_text(
        sample.get("dataset_id", meta.get("dataset_id", ""))
    ).lower()
    if dataset_id != "egodex":
        raise KeyError(f"{sample_path} is not an EgoDex sample")

    sequence_id = _decode_text(
        sample.get("sequence_id", meta.get("sequence_id", ""))
    ).strip()
    if not sequence_id:
        raise KeyError(f"{sample_path} has no meta.sequence_id")
    relative_sequence = Path(sequence_id)
    if relative_sequence.is_absolute() or ".." in relative_sequence.parts:
        raise ValueError(f"Unsafe EgoDex sequence_id={sequence_id!r} in {sample_path}")

    first_frame_offset = int(
        sample.get("first_frame_offset", meta.get("first_frame_offset", 0))
    )
    window_start = int(sample.get("window_start", meta.get("window_start", 0)))
    length = int(sample["length"])
    if first_frame_offset < 0 or window_start < 0 or length <= 0:
        raise ValueError(
            "Invalid direct EgoDex frame range for "
            f"{sample_path}: first_frame_offset={first_frame_offset}, "
            f"window_start={window_start}, length={length}"
        )

    video_root = _egodex_video_root(split, train_video_root, test_video_root)
    relative_video = relative_sequence.with_suffix(".mp4")
    candidates = [video_root / relative_video]
    if relative_video.parts and re.fullmatch(
        r"part[0-9]+", relative_video.parts[0], re.IGNORECASE
    ):
        candidates.append(video_root.joinpath(*relative_video.parts[1:]))
    video_path = next((path for path in candidates if path.is_file()), None)
    if video_path is None:
        raise FileNotFoundError(
            f"EgoDex video for {sample_path.name} was not found; tried "
            + ", ".join(str(path) for path in candidates)
        )

    frame_start = first_frame_offset + window_start
    return tuple(
        f"{video_path}#frame={frame_start + frame_idx:06d}"
        for frame_idx in range(length)
    )


def _direct_rgb_paths_from_sample(
    *,
    sample: dict[str, Any],
    sample_path: Path,
    dataset_dir: str,
    split: str,
    base_filename: str,
    direct_rgb_root: Path | str,
) -> tuple[tuple[str, ...], Path]:
    """Resolve the relocatable ``mano-hand/rgb`` PNG cache directly.

    The cache stores complete base sequences with zero-based six-digit frame
    names. Materialized ``_w..._s..._e...`` packages therefore use their
    source window offset rather than restarting at frame zero.
    """
    rgb_dataset_dir = _DIRECT_RGB_DATASET_ALIASES.get(dataset_dir)
    if rgb_dataset_dir is None:
        raise FileNotFoundError(
            f"No direct RGB-cache mapping is defined for dataset {dataset_dir!r}"
        )

    sequence_dir = (
        Path(direct_rgb_root).expanduser()
        / rgb_dataset_dir
        / split
        / Path(base_filename).stem
    )
    if not sequence_dir.is_dir():
        raise FileNotFoundError(
            f"Missing direct RGB sequence for {sample_path}: expected {sequence_dir}"
        )

    sample_length = int(sample["length"])
    window_start = int(sample.get("window_start", 0))
    window_end = int(sample.get("window_end", window_start + sample_length))
    if sample_length <= 0 or window_start < 0 or window_end - window_start != sample_length:
        raise ValueError(
            f"Window metadata mismatch in {sample_path}: "
            f"start={window_start}, end={window_end}, length={sample_length}"
        )

    return (
        tuple(
            str(sequence_dir / f"{frame_idx:06d}.png")
            for frame_idx in range(window_start, window_end)
        ),
        sequence_dir,
    )


@lru_cache(maxsize=256)
def _load_base_image_paths(
    ego_h5_path_text: str,
    split: str,
    egodex_train_video_root_text: str,
    egodex_test_video_root_text: str,
) -> tuple[str, ...]:
    import h5py

    ego_h5_path = Path(ego_h5_path_text)
    with h5py.File(ego_h5_path, "r") as h5_file:
        meta = h5_file.get("meta")
        fallback_length = int(meta.attrs.get("length", 0)) if meta is not None else 0
        length = int(h5_file.attrs.get("length", fallback_length))
        if length <= 0:
            raise ValueError(f"Cannot infer sequence length from {ego_h5_path}")

        if "meta/img_paths" in h5_file:
            paths = tuple(_decode_text(value) for value in h5_file["meta/img_paths"][...])
        else:
            paths = _egodex_video_paths(
                h5_file,
                ego_h5_path,
                split,
                length,
                egodex_train_video_root_text,
                egodex_test_video_root_text,
            )

    if len(paths) != length:
        raise ValueError(
            f"Image-path length mismatch in {ego_h5_path}: paths={len(paths)}, length={length}"
        )
    return paths


def resolve_sample_image_paths(
    *,
    sample_path: Path | str,
    sample: dict[str, Any],
    data_dir: Path | str,
    ego_img_root: Path | str | None = DEFAULT_EGO_IMG_ROOT,
    direct_rgb_root: Path | str | None = DEFAULT_DIRECT_RGB_ROOT,
    egodex_train_video_root: Path | str = DEFAULT_EGODEX_TRAIN_VIDEO_ROOT,
    egodex_test_video_root: Path | str = DEFAULT_EGODEX_TEST_VIDEO_ROOT,
) -> tuple[list[str], str, Path]:
    """Resolve paths aligned to a loaded package before max-frame sampling.

    Returns the aligned paths, the canonical dataset directory, and the source
    index, video metadata package, or direct RGB directory used for lookup.
    """
    sample_path = Path(sample_path)
    data_dir = Path(data_dir)
    split = data_dir.name if data_dir.name in {"train", "val", "test"} else "train"
    dataset_dir = infer_ego_img_dataset_dir(data_dir)
    base_filename = infer_base_sequence_filename(sample_path, sample)

    # Prefer the relocatable image cache. Compute nodes do not consistently
    # mount the legacy qb-ilm2 ego_img tree, while this cache is available on
    # both the local and H-card workers and already has the exact frame layout.
    direct_rgb_error: FileNotFoundError | None = None
    if direct_rgb_root is not None and dataset_dir != "egodex":
        try:
            direct_paths, sequence_dir = _direct_rgb_paths_from_sample(
                sample=sample,
                sample_path=sample_path,
                dataset_dir=dataset_dir,
                split=split,
                base_filename=base_filename,
                direct_rgb_root=direct_rgb_root,
            )
            return list(direct_paths), dataset_dir, sequence_dir
        except FileNotFoundError as exc:
            direct_rgb_error = exc

    ego_h5_path = (
        Path(ego_img_root).expanduser() / dataset_dir / split / base_filename
        if ego_img_root is not None
        else None
    )
    if ego_h5_path is None or not ego_h5_path.is_file():
        if dataset_dir == "egodex":
            paths = list(
                _egodex_video_paths_from_sample(
                    sample,
                    sample_path,
                    split,
                    str(Path(egodex_train_video_root).expanduser()),
                    str(Path(egodex_test_video_root).expanduser()),
                )
            )
            return paths, dataset_dir, sample_path
        details = (
            f"expected {ego_h5_path}"
            if ego_h5_path is not None
            else "ego_img lookup is disabled"
        )
        if direct_rgb_error is not None:
            details += f"; direct RGB fallback also failed: {direct_rgb_error}"
        raise FileNotFoundError(
            f"Missing ego_img index for {sample_path}: {details}"
        )

    base_paths = _load_base_image_paths(
        str(ego_h5_path.resolve()),
        split,
        str(Path(egodex_train_video_root).expanduser()),
        str(Path(egodex_test_video_root).expanduser()),
    )

    sample_length = int(sample["length"])
    window_start = int(sample.get("window_start", 0))
    window_end = int(sample.get("window_end", window_start + sample_length))
    if window_end - window_start != sample_length:
        raise ValueError(
            f"Window metadata mismatch in {sample_path}: "
            f"start={window_start}, end={window_end}, length={sample_length}"
        )
    if window_start < 0 or window_end > len(base_paths):
        raise IndexError(
            f"Window [{window_start}, {window_end}) exceeds ego_img length "
            f"{len(base_paths)} for {sample_path}"
        )

    paths = list(base_paths[window_start:window_end])
    if len(paths) != sample_length:
        raise RuntimeError(
            f"Resolved {len(paths)} paths for length-{sample_length} sample {sample_path}"
        )
    return paths, dataset_dir, ego_h5_path
