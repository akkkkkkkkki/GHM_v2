#!/usr/bin/env python3
"""Cache HOT3D-v3 pinhole RGB frames as lossless 224x224 PNGs.

The reconstructed HOT3D HDF5 files store VRS locators. This cache first reuses
legacy pinhole PNGs by timestamp, then falls back to the official VRS decoder.
Images are deduplicated by recording/timestamp, while one compact HDF5 manifest
per training sample stores the aligned PNG paths and original image sizes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json
import os
from pathlib import Path
import struct
import time
from typing import Iterable

# This is a many-process offline exporter.  Letting NumPy/OpenCV/Torch create a
# full CPU pool in every shard causes severe oversubscription (for example,
# 32 shards x 64 threads).  Keep one compute thread per shard by default while
# still allowing an explicit override for benchmarking.
_CACHE_CPU_THREADS = os.environ.get("HOT3D_CACHE_CPU_THREADS", "1")
for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_env] = _CACHE_CPU_THREADS

import h5py
import numpy as np

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from dataset.hot3d_v3_io import parse_hot3d_vrs_uri
from model.online_da3 import load_rgb_locator


DEFAULT_SPLIT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/hot3d_raw/splits/current_no_overlap_v1"
)
DEFAULT_REFERENCE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/"
    "hot3d"
)
DEFAULT_CACHE_ROOT = (
    DEFAULT_SPLIT_ROOT / "sidecars/prope_rgb_png"
)
LEGACY_INDEX_SCHEMA = "hot3d_legacy_recording_timestamp_index_v3"
LegacyImageKey = tuple[str, int]
LegacyImageIndex = dict[LegacyImageKey, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument(
        "--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT
    )
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument(
        "--legacy-index-cache",
        type=Path,
        default=None,
        help="Persistent legacy timestamp index (default: CACHE_ROOT/legacy_timestamp_index.h5).",
    )
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "test"), default=("train", "test")
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--png-compression", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--sample",
        action="append",
        default=[],
        help="Only process this raw sample filename (repeatable).",
    )
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--vrs-prefix-rewrite",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="Rewrite a missing VRS path prefix before decoding.",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Cache all reusable frames but do not fail when a VRS source is unavailable.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument(
        "--audit-workers",
        type=int,
        default=64,
        help="Parallel workers for PNG-header validation during --audit.",
    )
    parser.add_argument(
        "--build-legacy-index-only",
        action="store_true",
        help="Build or validate the shared legacy timestamp index, then exit.",
    )
    parser.add_argument(
        "--preflight-vrs",
        action="store_true",
        help="Require every recording's rewritten VRS source to exist, then exit.",
    )
    return parser.parse_args()


def decode_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def parse_rewrites(values: Iterable[str]) -> tuple[tuple[str, str], ...]:
    result = []
    for value in values:
        if "=" not in value:
            raise ValueError(
                f"--vrs-prefix-rewrite expects OLD=NEW, got {value!r}"
            )
        old, new = value.split("=", 1)
        old, new = old.rstrip("/"), new.rstrip("/")
        if not old or not new:
            raise ValueError(f"Invalid VRS prefix rewrite: {value!r}")
        result.append((old, new))
    return tuple(result)


def rewrite_locator(locator: str, rewrites: tuple[tuple[str, str], ...]) -> str:
    for old, new in rewrites:
        if old in locator:
            return locator.replace(old, new, 1)
    return locator


def read_legacy_timestamp_index_cache(
    cache_path: Path,
    reference_root: Path,
) -> LegacyImageIndex | None:
    if not cache_path.is_file():
        return None
    with h5py.File(cache_path, "r") as h5_file:
        status = decode_text(h5_file.attrs.get("status", ""))
        schema = decode_text(h5_file.attrs.get("schema_version", ""))
        cached_reference_root = decode_text(
            h5_file.attrs.get("reference_root", "")
        )
        if status != "complete":
            raise ValueError(f"Invalid legacy timestamp index cache: {cache_path}")
        if schema != LEGACY_INDEX_SCHEMA:
            print(
                f"[legacy-index-cache] stale schema={schema!r}; rebuilding "
                f"as {LEGACY_INDEX_SCHEMA}",
                flush=True,
            )
            return None
        if Path(cached_reference_root).resolve() != reference_root.resolve():
            raise ValueError(
                "Legacy timestamp index reference root mismatch: "
                f"cache={cached_reference_root}, requested={reference_root}"
            )
        recordings = h5_file["recordings"][...]
        timestamps = np.asarray(h5_file["timestamps"], dtype=np.int64)
        locators = h5_file["locators"][...]
        collisions = int(h5_file.attrs.get("collisions", 0))
        skipped_sources = int(h5_file.attrs.get("skipped_sources", 0))
    if not (len(recordings) == len(timestamps) == len(locators)):
        raise ValueError(f"Corrupt legacy timestamp index cache: {cache_path}")
    index = {
        (decode_text(recording), int(timestamp)): decode_text(locator)
        for recording, timestamp, locator in zip(
            recordings,
            timestamps,
            locators,
        )
    }
    print(
        f"[legacy-index-cache] loaded recording_timestamps={len(index)} "
        f"collisions={collisions} skipped_sources={skipped_sources} "
        f"path={cache_path}",
        flush=True,
    )
    return index


def write_legacy_timestamp_index_cache(
    cache_path: Path,
    reference_root: Path,
    index: LegacyImageIndex,
    collisions: int,
    skipped_sources: int,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(f".{cache_path.name}.tmp-{os.getpid()}")
    keys = sorted(index)
    recordings = np.asarray([key[0] for key in keys], dtype=object)
    timestamps = np.asarray([key[1] for key in keys], dtype=np.int64)
    locators = np.asarray(
        [index[key] for key in keys],
        dtype=object,
    )
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(temporary, "w") as h5_file:
        h5_file.attrs["status"] = "complete"
        h5_file.attrs["schema_version"] = LEGACY_INDEX_SCHEMA
        h5_file.attrs["reference_root"] = str(reference_root.resolve())
        h5_file.attrs["collisions"] = int(collisions)
        h5_file.attrs["skipped_sources"] = int(skipped_sources)
        h5_file.create_dataset(
            "recordings",
            data=recordings,
            dtype=string_dtype,
        )
        h5_file.create_dataset("timestamps", data=timestamps)
        h5_file.create_dataset("locators", data=locators, dtype=string_dtype)
        h5_file.flush()
    os.replace(temporary, cache_path)
    print(f"[legacy-index-cache] wrote {cache_path}", flush=True)


def load_legacy_timestamp_index(
    reference_root: Path,
    cache_path: Path | None = None,
) -> LegacyImageIndex:
    reference_root = reference_root.expanduser().resolve()
    if cache_path is not None:
        cached = read_legacy_timestamp_index_cache(cache_path, reference_root)
        if cached is not None:
            return cached
    index: LegacyImageIndex = {}
    collisions = 0
    skipped_sources = 0
    files = []
    for split in ("train", "test"):
        files.extend(sorted((reference_root / split).glob("seq_*.h5")))
    if not files:
        raise RuntimeError(f"No legacy HOT3D HDF5 files under {reference_root}")
    for file_index, path in enumerate(files, 1):
        with h5py.File(path, "r") as h5_file:
            recording = decode_text(
                h5_file["meta"].attrs.get("hot3d_sequence_id", "")
            )
            if not recording:
                raise ValueError(
                    f"Legacy HOT3D sample has no meta/hot3d_sequence_id: {path}"
                )
            timestamps = np.asarray(
                h5_file["meta/raw_timestamp_ns"], dtype=np.int64
            ).reshape(-1)
            locators = h5_file["image_paths"][...]
        if len(timestamps) != len(locators):
            raise ValueError(f"Timestamp/path mismatch in {path}")
        for timestamp, locator in zip(timestamps, locators):
            timestamp = int(timestamp)
            locator = decode_text(locator)
            try:
                source_size = Path(locator).stat().st_size
            except OSError:
                source_size = 0
            if source_size <= 0:
                skipped_sources += 1
                continue
            key = (recording, timestamp)
            existing = index.get(key)
            if existing is not None and existing != locator:
                collisions += 1
                continue
            index[key] = locator
        if file_index % 250 == 0:
            print(
                f"[legacy-index] {file_index}/{len(files)} files, "
                f"recording_timestamps={len(index)}",
                flush=True,
            )
    print(
        f"[legacy-index] complete files={len(files)} "
        f"recording_timestamps={len(index)} "
        f"collisions={collisions} skipped_sources={skipped_sources}",
        flush=True,
    )
    if cache_path is not None:
        write_legacy_timestamp_index_cache(
            cache_path,
            reference_root,
            index,
            collisions,
            skipped_sources,
        )
    return index


def sample_recording_map(split_root: Path) -> dict[tuple[str, str], str]:
    metadata_path = split_root / "sequence_split.jsonl"
    result: dict[tuple[str, str], str] = {}
    if not metadata_path.is_file():
        return result
    with metadata_path.open("r", encoding="utf-8") as input_file:
        for line_index, line in enumerate(input_file, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            key = (str(record["split"]), Path(record["main_h5"]).name)
            recording = str(record["recording"])
            existing = result.get(key)
            if existing is not None and existing != recording:
                raise ValueError(
                    f"Conflicting recording metadata at {metadata_path}:"
                    f"{line_index}: {key} -> {existing!r}/{recording!r}"
                )
            result[key] = recording
    return result


def sample_files(
    split_root: Path,
    splits: Iterable[str],
) -> list[tuple[str, Path, str]]:
    recording_map = sample_recording_map(split_root)
    result: list[tuple[str, Path, str]] = []
    for split in splits:
        root = split_root / "main" / split
        files = sorted(root.glob("seq_*.h5"))
        if not files:
            raise RuntimeError(f"No HOT3D raw samples under {root}")
        for path in files:
            recording = recording_map.get((split, path.name))
            if recording is None:
                with h5py.File(path, "r") as h5_file:
                    recording = decode_text(
                        h5_file["meta"].attrs.get("recording_name", "")
                    )
            if not recording:
                raise ValueError(f"Missing recording metadata for {path}")
            result.append((split, path, recording))
    return result


def shard_sample_files(
    files: list[tuple[str, Path, str]],
    num_shards: int,
    shard_index: int,
) -> list[tuple[str, Path, str]]:
    """Keep every recording on one worker while balancing sample counts."""
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid shard index/count")
    by_recording: dict[str, list[tuple[str, Path, str]]] = defaultdict(list)
    for item in files:
        by_recording[item[2]].append(item)
    shard_loads = [0] * num_shards
    shard_recordings: list[list[str]] = [[] for _ in range(num_shards)]
    for recording, recording_files in sorted(
        by_recording.items(),
        key=lambda item: (-len(item[1]), item[0]),
    ):
        destination = min(
            range(num_shards),
            key=lambda index: (shard_loads[index], index),
        )
        shard_recordings[destination].append(recording)
        shard_loads[destination] += len(recording_files)
    selected: list[tuple[str, Path, str]] = []
    for recording in sorted(shard_recordings[shard_index]):
        selected.extend(
            sorted(
                by_recording[recording],
                key=lambda item: (item[0], item[1].name),
            )
        )
    return selected


def preflight_vrs_sources(
    split_root: Path,
    splits: Iterable[str],
    rewrites: tuple[tuple[str, str], ...],
) -> int:
    files = sample_files(split_root, splits)
    sources: dict[str, Path] = {}
    for _split, source_h5, recording in files:
        if recording in sources:
            continue
        with h5py.File(source_h5, "r") as h5_file:
            source_vrs = decode_text(
                h5_file["meta"].attrs.get("source_vrs", "")
            )
            if not source_vrs:
                first_locator = decode_text(h5_file["image_paths"][0])
                spec = parse_hot3d_vrs_uri(first_locator)
                if spec is None:
                    raise ValueError(
                        f"Cannot find a VRS source in {source_h5}"
                    )
                source_vrs = str(spec.vrs_path)
        sources[recording] = Path(rewrite_locator(source_vrs, rewrites))
    missing = [
        (recording, path)
        for recording, path in sorted(sources.items())
        if not path.is_file()
    ]
    print(
        f"[vrs-preflight] recordings_present={len(sources)-len(missing)}/"
        f"{len(sources)}",
        flush=True,
    )
    for recording, path in missing[:20]:
        print(
            f"[vrs-preflight-missing] recording={recording} path={path}",
            flush=True,
        )
    return 1 if missing else 0


def read_sample(path: Path):
    with h5py.File(path, "r") as h5_file:
        status = decode_text(h5_file.attrs.get("status", ""))
        if status != "complete":
            raise RuntimeError(f"Incomplete HOT3D package: {path}")
        locators = [decode_text(value) for value in h5_file["image_paths"][...]]
        timestamps = np.asarray(
            h5_file["meta/raw_timestamp_ns"], dtype=np.int64
        ).reshape(-1)
        recording = decode_text(
            h5_file["meta"].attrs.get("recording_name", "")
        )
        source_height = int(h5_file.attrs["image_height"])
        source_width = int(h5_file.attrs["image_width"])
        expected_length = int(h5_file.attrs["length"])
    if (
        not recording
        or len(locators) != expected_length
        or len(timestamps) != expected_length
    ):
        raise ValueError(
            f"Invalid HOT3D image metadata in {path}: recording={recording!r}, "
            f"locators={len(locators)}, timestamps={len(timestamps)}, "
            f"length={expected_length}"
        )
    return locators, timestamps, recording, source_height, source_width


def atomic_write_png(path: Path, image_rgb: np.ndarray, compression: int) -> None:
    import cv2

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(
        ".png", image_bgr, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)]
    )
    if not ok:
        raise RuntimeError(f"OpenCV failed to encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("wb") as output_file:
        output_file.write(encoded.tobytes())
        output_file.flush()
        os.fsync(output_file.fileno())
    os.replace(temporary, path)


def atomic_write_manifest(
    path: Path,
    image_paths: list[str],
    source_height: int,
    source_width: int,
    source_h5: Path,
    image_size: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(temporary, "w") as h5_file:
        h5_file.attrs["status"] = "complete"
        h5_file.attrs["schema_version"] = "hot3d_prope_rgb_png_v1"
        h5_file.attrs["source_h5"] = str(source_h5)
        h5_file.attrs["cached_height"] = int(image_size)
        h5_file.attrs["cached_width"] = int(image_size)
        h5_file.create_dataset(
            "image_paths", data=np.asarray(image_paths, dtype=object), dtype=string_dtype
        )
        source_sizes = np.tile(
            np.asarray([[source_height, source_width]], dtype=np.float32),
            (len(image_paths), 1),
        )
        h5_file.create_dataset("source_image_sizes", data=source_sizes)
        h5_file.flush()
    os.replace(temporary, path)


def read_png_header(path: Path) -> tuple[int, int]:
    png_signature = b"\x89PNG\r\n\x1a\n"
    with path.open("rb") as input_file:
        header = input_file.read(24)
        file_size = os.fstat(input_file.fileno()).st_size
    if (
        len(header) != 24
        or header[:8] != png_signature
        or header[12:16] != b"IHDR"
        or file_size <= 24
    ):
        raise ValueError(f"Invalid or truncated PNG header: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return int(height), int(width)


def validate_raw_image_geometry(
    source_h5: Path,
    locators: list[str],
    timestamps: np.ndarray,
    recording: str,
    source_height: int,
    source_width: int,
) -> None:
    with h5py.File(source_h5, "r") as h5_file:
        intrinsics = np.asarray(h5_file["K_fullimg"], dtype=np.float64)
        viewmats = np.asarray(h5_file["T_w2c_raw"], dtype=np.float64)
        declared_source_vrs = decode_text(
            h5_file["meta"].attrs.get("source_vrs", "")
        )
    if intrinsics.shape == (3, 3):
        intrinsics = np.broadcast_to(
            intrinsics[None],
            (len(timestamps), 3, 3),
        )
    if intrinsics.shape != (len(timestamps), 3, 3):
        raise ValueError(f"K_fullimg shape={intrinsics.shape}")
    if viewmats.shape != (len(timestamps), 4, 4):
        raise ValueError(f"T_w2c_raw shape={viewmats.shape}")
    if not np.isfinite(intrinsics).all() or not np.isfinite(viewmats).all():
        raise ValueError("Non-finite K_fullimg or T_w2c_raw")
    expected_cx = (float(source_width) - 1.0) / 2.0
    expected_cy = (float(source_height) - 1.0) / 2.0
    for frame_index, (locator, timestamp_value) in enumerate(
        zip(locators, timestamps)
    ):
        spec = parse_hot3d_vrs_uri(locator)
        if spec is None:
            raise ValueError(f"Frame {frame_index} is not a HOT3D VRS URI")
        timestamp = int(timestamp_value)
        if spec.timestamp_ns != timestamp:
            raise ValueError(
                f"Frame {frame_index} timestamp URI/H5 mismatch: "
                f"{spec.timestamp_ns}/{timestamp}"
            )
        if spec.vrs_path.parent.name != recording:
            raise ValueError(
                f"Frame {frame_index} recording URI/H5 mismatch: "
                f"{spec.vrs_path.parent.name!r}/{recording!r}"
            )
        if declared_source_vrs and spec.vrs_path != Path(declared_source_vrs):
            raise ValueError(
                f"Frame {frame_index} source_vrs mismatch: "
                f"{spec.vrs_path}/{declared_source_vrs}"
            )
        if (
            spec.stream_id != "214-1"
            or spec.calibration != "online"
            or not spec.rotate_cw
            or spec.focal is None
        ):
            raise ValueError(
                f"Frame {frame_index} unexpected VRS geometry fields: {spec}"
            )
        intrinsic = intrinsics[frame_index]
        expected_intrinsic = np.asarray(
            [
                [spec.focal, 0.0, expected_cx],
                [0.0, spec.focal, expected_cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        if not np.allclose(
            intrinsic,
            expected_intrinsic,
            rtol=0.0,
            atol=1e-4,
        ):
            raise ValueError(
                f"Frame {frame_index} K_fullimg/URI mismatch: "
                f"max_abs={float(np.max(np.abs(intrinsic-expected_intrinsic)))}"
            )


def audit_cache(
    split_root: Path,
    cache_root: Path,
    splits: Iterable[str],
    audit_workers: int,
) -> int:
    if audit_workers <= 0:
        raise ValueError("--audit-workers must be positive")
    failed = False
    all_referenced_paths: set[Path] = set()
    manifest_errors: list[str] = []
    total_expected = 0
    total_complete = 0
    for split in splits:
        source_paths = sorted((split_root / "main" / split).glob("seq_*.h5"))
        expected = len(source_paths)
        if not source_paths:
            raise RuntimeError(
                f"No HOT3D raw samples under {split_root / 'main' / split}"
            )
        complete = 0
        for source_index, source_h5 in enumerate(source_paths, 1):
            manifest = cache_root / "manifests" / split / source_h5.name
            if not manifest.is_file():
                continue
            try:
                (
                    _locators,
                    timestamps,
                    recording,
                    source_height,
                    source_width,
                ) = read_sample(source_h5)
                validate_raw_image_geometry(
                    source_h5,
                    _locators,
                    timestamps,
                    recording,
                    source_height,
                    source_width,
                )
                expected_paths = [
                    str(
                        cache_root
                        / "images"
                        / recording
                        / f"{int(timestamp)}.png"
                    )
                    for timestamp in timestamps
                ]
                with h5py.File(manifest, "r") as h5_file:
                    status = decode_text(h5_file.attrs.get("status", ""))
                    schema = decode_text(
                        h5_file.attrs.get("schema_version", "")
                    )
                    declared_source = decode_text(
                        h5_file.attrs.get("source_h5", "")
                    )
                    image_paths = [
                        decode_text(value)
                        for value in h5_file["image_paths"][...]
                    ]
                    source_sizes = np.asarray(
                        h5_file["source_image_sizes"],
                        dtype=np.float32,
                    )
                expected_sizes = np.tile(
                    np.asarray(
                        [[source_height, source_width]],
                        dtype=np.float32,
                    ),
                    (len(expected_paths), 1),
                )
                if status != "complete":
                    raise ValueError(f"status={status!r}")
                if schema != "hot3d_prope_rgb_png_v1":
                    raise ValueError(f"schema_version={schema!r}")
                if Path(declared_source).resolve() != source_h5.resolve():
                    raise ValueError(
                        f"source_h5={declared_source!r}, expected={source_h5}"
                    )
                if image_paths != expected_paths:
                    mismatch_count = sum(
                        actual != expected_path
                        for actual, expected_path in zip(
                            image_paths,
                            expected_paths,
                        )
                    ) + abs(len(image_paths) - len(expected_paths))
                    raise ValueError(
                        f"image_paths mismatch count={mismatch_count}"
                    )
                if not np.array_equal(source_sizes, expected_sizes):
                    raise ValueError(
                        "source_image_sizes mismatch: "
                        f"actual={source_sizes.shape}, "
                        f"expected={expected_sizes.shape}"
                    )
                all_referenced_paths.update(Path(value) for value in image_paths)
                complete += 1
            except Exception as exc:
                manifest_errors.append(
                    f"{manifest}: {type(exc).__name__}: {exc}"
                )
            if source_index % 500 == 0:
                print(
                    f"[audit] split={split} checked={source_index}/{expected}",
                    flush=True,
                )
        print(
            f"[audit] split={split} complete_manifests={complete}/{expected}",
            flush=True,
        )
        total_expected += expected
        total_complete += complete
        failed |= complete != expected
    if manifest_errors:
        failed = True
        print(
            f"[audit] invalid_manifests={len(manifest_errors)}",
            flush=True,
        )
        for error in manifest_errors[:20]:
            print(f"[audit-manifest-error] {error}", flush=True)

    image_paths = sorted((cache_root / "images").glob("*/*.png"))
    png_errors: list[str] = []

    def check_png(path: Path) -> str | None:
        try:
            image_shape = read_png_header(path)
            if image_shape != (224, 224):
                raise ValueError(
                    f"Cached PNG shape={image_shape}, expected=(224, 224)"
                )
            return None
        except Exception as exc:
            return f"{path}: {type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=audit_workers) as executor:
        for image_index, error in enumerate(
            executor.map(check_png, image_paths),
            1,
        ):
            if error is not None:
                png_errors.append(error)
            if image_index % 25000 == 0:
                print(
                    f"[audit] png_headers={image_index}/{len(image_paths)}",
                    flush=True,
                )
    if png_errors:
        failed = True
        for error in png_errors[:20]:
            print(f"[audit-png-error] {error}", flush=True)
    print(
        f"[audit] unique_cached_png={len(image_paths)} "
        f"png_header_errors={len(png_errors)} "
        f"referenced_png={len(all_referenced_paths)}",
        flush=True,
    )
    if total_complete == total_expected:
        unreferenced = set(image_paths) - all_referenced_paths
        if unreferenced:
            failed = True
            print(
                f"[audit] unreferenced_png={len(unreferenced)}",
                flush=True,
            )
            for path in sorted(unreferenced)[:20]:
                print(f"[audit-unreferenced-png] {path}", flush=True)
    return 1 if failed else 0


def main() -> int:
    args = parse_args()
    if args.image_size <= 0:
        raise ValueError("--image-size must be positive")
    if not 0 <= args.png_compression <= 9:
        raise ValueError("--png-compression must be in [0,9]")
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index/count")
    split_root = args.split_root.expanduser().resolve()
    cache_root = args.cache_root.expanduser().resolve()
    legacy_index_cache = (
        args.legacy_index_cache.expanduser().resolve()
        if args.legacy_index_cache is not None
        else cache_root / "legacy_timestamp_index.h5"
    )
    if args.audit:
        return audit_cache(
            split_root,
            cache_root,
            args.splits,
            args.audit_workers,
        )

    if args.build_legacy_index_only:
        load_legacy_timestamp_index(
            args.reference_root.expanduser(),
            legacy_index_cache,
        )
        return 0

    rewrites = parse_rewrites(args.vrs_prefix_rewrite)
    if args.preflight_vrs:
        return preflight_vrs_sources(split_root, args.splits, rewrites)
    files = sample_files(split_root, args.splits)
    if args.sample:
        requested_samples = {Path(value).name for value in args.sample}
        files = [item for item in files if item[1].name in requested_samples]
        found_samples = {item[1].name for item in files}
        missing_samples = requested_samples - found_samples
        if missing_samples:
            raise FileNotFoundError(
                f"Requested samples were not found: {sorted(missing_samples)}"
            )
    files = shard_sample_files(files, args.num_shards, args.shard_index)
    if args.limit is not None:
        files = files[: args.limit]
    print(
        f"[cache] shard={args.shard_index}/{args.num_shards} "
        f"recordings={len({item[2] for item in files})} samples={len(files)} "
        f"size={args.image_size} cache_root={cache_root}",
        flush=True,
    )
    if args.dry_run:
        return 0

    legacy_index = load_legacy_timestamp_index(
        args.reference_root.expanduser(),
        legacy_index_cache,
    )
    import cv2

    cv2.setNumThreads(max(int(_CACHE_CPU_THREADS), 1))
    cv2.ocl.setUseOpenCL(False)

    start = time.time()
    complete_samples = 0
    incomplete_samples = 0
    reused_frames = 0
    decoded_vrs_frames = 0
    existing_frames = 0
    failed_frames = 0
    for sample_index, (split, source_h5, expected_recording) in enumerate(files, 1):
        locators, timestamps, recording, source_height, source_width = read_sample(
            source_h5
        )
        if recording != expected_recording:
            raise ValueError(
                f"Recording metadata mismatch for {source_h5}: "
                f"sequence_split={expected_recording!r}, h5={recording!r}"
            )
        manifest = cache_root / "manifests" / split / source_h5.name
        if manifest.is_file() and not args.overwrite:
            complete_samples += 1
            continue
        cached_paths: list[str] = []
        sample_failed = False
        for locator, timestamp_value in zip(locators, timestamps):
            timestamp = int(timestamp_value)
            target = cache_root / "images" / recording / f"{timestamp}.png"
            cached_paths.append(str(target))
            if target.is_file() and not args.overwrite:
                existing_frames += 1
                continue
            source_locator = legacy_index.get((recording, timestamp))
            is_legacy = source_locator is not None
            if source_locator is None:
                source_locator = rewrite_locator(locator, rewrites)
                spec = parse_hot3d_vrs_uri(source_locator)
                if spec is not None and not spec.vrs_path.is_file():
                    sample_failed = True
                    failed_frames += 1
                    continue
            try:
                image_rgb = load_rgb_locator(
                    source_locator,
                    video_decoder_threads=1,
                    video_open_retries=1,
                    video_retry_delay_seconds=0.0,
                )
                if image_rgb.shape[:2] != (source_height, source_width):
                    raise ValueError(
                        f"Source image size {image_rgb.shape[:2]} does not match "
                        f"H5 {(source_height, source_width)} for {source_h5}"
                    )
                resized = cv2.resize(
                    image_rgb,
                    (args.image_size, args.image_size),
                    interpolation=cv2.INTER_LINEAR,
                )
                atomic_write_png(target, resized, args.png_compression)
                if is_legacy:
                    reused_frames += 1
                else:
                    decoded_vrs_frames += 1
            except Exception as exc:
                sample_failed = True
                failed_frames += 1
                if failed_frames <= 20:
                    print(
                        f"[frame-failed] sample={source_h5.name} "
                        f"timestamp={timestamp}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )
        if sample_failed:
            incomplete_samples += 1
        else:
            atomic_write_manifest(
                manifest,
                cached_paths,
                source_height,
                source_width,
                source_h5,
                args.image_size,
            )
            complete_samples += 1
        if sample_index % max(args.progress_every, 1) == 0:
            print(
                f"[{sample_index}/{len(files)}] complete={complete_samples} "
                f"incomplete={incomplete_samples} reused={reused_frames} "
                f"vrs={decoded_vrs_frames} existing={existing_frames} "
                f"failed={failed_frames} elapsed={time.time()-start:.1f}s",
                flush=True,
            )
    print(
        f"[done] complete={complete_samples} incomplete={incomplete_samples} "
        f"reused={reused_frames} vrs={decoded_vrs_frames} "
        f"existing={existing_frames} failed={failed_frames}",
        flush=True,
    )
    if incomplete_samples and not args.allow_incomplete:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
