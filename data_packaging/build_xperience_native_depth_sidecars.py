#!/usr/bin/env python3
"""Build Xperience first-frame scene sidecars from released stereo depth.

The source ``annotation.hdf5`` stores rectified stereo-left depth in metres at
256x256.  This script pairs the action's first RGB frame with that native depth,
scales ``cam01/K`` to the depth raster, and writes a camera-space xyz map.  No
learned monocular depth model is used.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace
from typing import Any

import cv2
import h5py
import numpy as np


SCHEMA_VERSION = "xperience_native_stereo_depth_scene_v1"
DEFAULT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-body/public/qiuyang/xperience"
)
VIDEO_FRAME_PATTERN = re.compile(r"^(?P<video>.+)#frame=(?P<frame>\d+)$")


@dataclass(frozen=True)
class SourceSpec:
    source_h5: Path
    output_h5: Path
    join_key: str
    split: str
    length: int
    first_locator: str
    video_path: Path
    annotation_path: Path
    source_frame: int
    K_fullimg: np.ndarray


@dataclass(frozen=True)
class FailureRecord:
    join_key: str
    source_h5: str
    error: str


def _decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _source_sort_key(path: Path) -> tuple[int, int | str]:
    suffix = path.stem.removeprefix("seq_")
    return (0, int(suffix)) if suffix.isdigit() else (1, path.name)


def shard_items(
    items: list[Path],
    num_shards: int,
    shard_id: int,
    strategy: str,
) -> list[Path]:
    if num_shards < 1 or not 0 <= shard_id < num_shards:
        raise ValueError(
            f"Expected 0 <= shard_id < num_shards, got {shard_id}/{num_shards}"
        )
    if strategy == "round_robin":
        return items[shard_id::num_shards]
    if strategy == "contiguous":
        start = len(items) * shard_id // num_shards
        stop = len(items) * (shard_id + 1) // num_shards
        return items[start:stop]
    raise ValueError(f"Unsupported shard strategy: {strategy}")


def _native_output_dir_from_legacy_da3(output_dir: Path) -> Path:
    """Redirect the old pipeline's DA3 slot to an explicitly native path."""
    parts = list(output_dir.expanduser().resolve().parts)
    for index in range(len(parts) - 1):
        if parts[index] == "sidecars" and parts[index + 1] == "da3":
            parts[index + 1] = "native_depth"
            return Path(*parts)
    return output_dir.expanduser().resolve()


def read_source_spec(
    source_h5: Path,
    output_dir: Path,
    *,
    expected_split: str,
) -> SourceSpec:
    with h5py.File(source_h5, "r") as h5_file:
        expected_attrs = {
            "status": "complete",
            "dataset_id": "xperience",
            "split": expected_split,
        }
        for key, expected in expected_attrs.items():
            actual = _decode_text(h5_file.attrs.get(key, ""))
            if actual != str(expected):
                raise ValueError(
                    f"{source_h5}: attr {key}={actual!r}, expected {expected!r}"
                )
        length = int(h5_file.attrs.get("length", -1))
        if length <= 0:
            raise ValueError(f"{source_h5}: invalid length {length}")
        join_key = _decode_text(h5_file.attrs.get("join_key", "")).strip()
        if not join_key:
            raise ValueError(f"{source_h5}: missing join_key")
        if "image_paths" not in h5_file or h5_file["image_paths"].shape != (length,):
            raise ValueError(f"{source_h5}: invalid image_paths")
        first_locator = _decode_text(h5_file["image_paths"][0]).strip()
        match = VIDEO_FRAME_PATTERN.match(first_locator)
        if match is None:
            raise ValueError(f"{source_h5}: invalid first locator {first_locator!r}")
        video_path = Path(match.group("video")).expanduser().resolve()
        source_frame = int(match.group("frame"))
        if video_path.name != "stereo_left.mp4" or not video_path.is_file():
            raise FileNotFoundError(f"{source_h5}: missing stereo-left video {video_path}")
        annotation_path = video_path.with_name("annotation.hdf5")
        if not annotation_path.is_file():
            raise FileNotFoundError(f"{source_h5}: missing annotation {annotation_path}")
        if "K_fullimg" not in h5_file:
            raise KeyError(f"{source_h5}: missing K_fullimg")
        K_fullimg = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
        if (
            K_fullimg.shape != (3, 3)
            or not np.isfinite(K_fullimg).all()
            or K_fullimg[0, 0] <= 0
            or K_fullimg[1, 1] <= 0
        ):
            raise ValueError(f"{source_h5}: invalid K_fullimg")
    return SourceSpec(
        source_h5=source_h5.resolve(),
        output_h5=output_dir / f"{join_key}.h5",
        join_key=join_key,
        split=expected_split,
        length=length,
        first_locator=first_locator,
        video_path=video_path,
        annotation_path=annotation_path,
        source_frame=source_frame,
        K_fullimg=K_fullimg,
    )


def expected_metadata(spec: SourceSpec) -> dict[str, Any]:
    source_stat = spec.source_h5.stat()
    annotation_stat = spec.annotation_path.stat()
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": "xperience",
        "split": spec.split,
        "cache_key": spec.join_key,
        "source_h5": str(spec.source_h5),
        "source_size": int(source_stat.st_size),
        "source_mtime_ns": int(source_stat.st_mtime_ns),
        "source_length": int(spec.length),
        "source_first_locator_sha256": _text_sha256(spec.first_locator),
        "source_K_fullimg_sha256": _array_sha256(spec.K_fullimg),
        "source_annotation_hdf5": str(spec.annotation_path),
        "source_annotation_size": int(annotation_stat.st_size),
        "source_annotation_mtime_ns": int(annotation_stat.st_mtime_ns),
        "source_depth_frame": int(spec.source_frame),
        "scene_source": "xperience_native_rectified_stereo_depth",
        "depth_backend": "released_native_stereo",
        "depth_unit": "meter",
        "depth_alignment": "rectified_stereo_left",
        "coordinate_space": "camera",
    }


def scaled_intrinsics(
    K_fullimg: np.ndarray,
    *,
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> np.ndarray:
    source_h, source_w = source_hw
    target_h, target_w = target_hw
    if min(source_h, source_w, target_h, target_w) <= 0:
        raise ValueError("Image/depth dimensions must be positive")
    scale = np.asarray(
        [[target_w / source_w, 0.0, 0.0], [0.0, target_h / source_h, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return np.ascontiguousarray(scale @ np.asarray(K_fullimg, dtype=np.float32))


def depth_to_xyz(depth_m: np.ndarray, K_depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(depth_m, dtype=np.float32)
    K = np.asarray(K_depth, dtype=np.float32)
    if depth.ndim != 2 or K.shape != (3, 3):
        raise ValueError(f"Invalid depth/K shapes: {depth.shape}/{K.shape}")
    if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Invalid depth intrinsics")
    valid = np.isfinite(depth) & (depth > 0.0)
    z = np.where(valid, depth, 0.0).astype(np.float32)
    y, x = np.indices(depth.shape, dtype=np.float32)
    xyz = np.zeros((*depth.shape, 3), dtype=np.float32)
    xyz[..., 0] = (x - K[0, 2]) * z / K[0, 0]
    xyz[..., 1] = (y - K[1, 2]) * z / K[1, 1]
    xyz[..., 2] = z
    xyz[~valid] = 0.0
    return np.ascontiguousarray(xyz), np.ascontiguousarray(valid)


class NativeEpisodeReader:
    """Reuse one episode HDF5/video and decode requested RGB frames in order."""

    def __init__(self) -> None:
        self.annotation_path: Path | None = None
        self.annotation: h5py.File | None = None
        self.video_path: Path | None = None
        self.capture: cv2.VideoCapture | None = None
        self.next_frame = 0

    def close(self) -> None:
        if self.annotation is not None:
            self.annotation.close()
        if self.capture is not None:
            self.capture.release()
        self.annotation = None
        self.capture = None
        self.annotation_path = None
        self.video_path = None
        self.next_frame = 0

    def _open_annotation(self, path: Path) -> h5py.File:
        if self.annotation_path != path or self.annotation is None:
            if self.annotation is not None:
                self.annotation.close()
            self.annotation = h5py.File(path, "r")
            self.annotation_path = path
        return self.annotation

    def _open_video(self, path: Path) -> cv2.VideoCapture:
        if self.video_path != path or self.capture is None or not self.capture.isOpened():
            if self.capture is not None:
                self.capture.release()
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                capture.release()
                raise FileNotFoundError(f"Failed to open source video: {path}")
            self.capture = capture
            self.video_path = path
            self.next_frame = 0
        return self.capture

    def _restart_video(self, path: Path) -> cv2.VideoCapture:
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.video_path = None
        return self._open_video(path)

    def read_rgb(self, path: Path, frame_idx: int) -> np.ndarray:
        capture = self._open_video(path)
        if frame_idx < self.next_frame:
            capture = self._restart_video(path)
        for _ in range(frame_idx - self.next_frame):
            if not capture.grab():
                raise RuntimeError(f"Failed to decode {path} before frame {frame_idx}")
        ok, bgr = capture.read()
        if not ok or bgr is None:
            capture = self._restart_video(path)
            for _ in range(frame_idx):
                if not capture.grab():
                    raise RuntimeError(f"Failed to recover {path} frame {frame_idx}")
            ok, bgr = capture.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to decode {path} frame {frame_idx}")
        self.next_frame = frame_idx + 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def read_native(
        self,
        spec: SourceSpec,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        handle = self._open_annotation(spec.annotation_path)
        required = (
            "depth/depth",
            "depth/confidence",
            "depth/scale",
            "calibration/cam01/K",
        )
        missing = [key for key in required if key not in handle]
        if missing:
            raise KeyError(f"{spec.annotation_path}: missing {missing}")
        depth_dataset = handle["depth/depth"]
        confidence_dataset = handle["depth/confidence"]
        if depth_dataset.ndim != 3 or confidence_dataset.shape != depth_dataset.shape:
            raise ValueError(f"{spec.annotation_path}: invalid depth/confidence shapes")
        if not 0 <= spec.source_frame < depth_dataset.shape[0]:
            raise IndexError(
                f"{spec.annotation_path}: frame {spec.source_frame} outside depth timeline"
            )
        depth = np.asarray(depth_dataset[spec.source_frame], dtype=np.float32)
        confidence = np.asarray(
            confidence_dataset[spec.source_frame],
            dtype=np.uint8,
        )
        depth_scale = float(np.asarray(handle["depth/scale"]).reshape(-1)[0])
        if not np.isfinite(depth_scale) or depth_scale <= 0.0:
            raise ValueError(f"{spec.annotation_path}: invalid depth scale {depth_scale}")
        K_flat = np.asarray(handle["calibration/cam01/K"], dtype=np.float32).reshape(-1)
        if K_flat.shape != (4,):
            raise ValueError(f"{spec.annotation_path}: invalid cam01/K")
        K_source = np.asarray(
            [[K_flat[0], 0.0, K_flat[2]], [0.0, K_flat[1], K_flat[3]], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        if not np.allclose(K_source, spec.K_fullimg, rtol=0.0, atol=1e-4):
            raise ValueError(f"{spec.annotation_path}: main/source intrinsics mismatch")
        rgb = self.read_rgb(spec.video_path, spec.source_frame)
        scale_y = depth.shape[0] / rgb.shape[0]
        scale_x = depth.shape[1] / rgb.shape[1]
        if not (
            np.isclose(scale_x, depth_scale, rtol=0.0, atol=1e-6)
            and np.isclose(scale_y, depth_scale, rtol=0.0, atol=1e-6)
        ):
            raise ValueError(
                f"{spec.annotation_path}: depth scale={depth_scale} but raster scale="
                f"({scale_x},{scale_y})"
            )
        K_depth = scaled_intrinsics(
            spec.K_fullimg,
            source_hw=rgb.shape[:2],
            target_hw=depth.shape,
        )
        first_img = cv2.resize(
            rgb,
            (depth.shape[1], depth.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        return first_img, depth, confidence, K_depth, depth_scale


def sidecar_is_complete(
    path: Path,
    metadata: dict[str, Any],
    *,
    full_audit: bool = False,
) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    try:
        with h5py.File(path, "r") as h5_file:
            if str(h5_file.attrs.get("status", "")) != "complete":
                return False, "status is not complete"
            for key, expected in metadata.items():
                actual = h5_file.attrs.get(key)
                if isinstance(actual, bytes):
                    actual = actual.decode("utf-8")
                if str(actual) != str(expected):
                    return False, f"metadata mismatch {key}"
            required = (
                "first_img",
                "xyzmap",
                "K_depth",
                "native_depth_m",
                "native_depth_confidence",
                "native_depth_valid_mask",
                "condition_mask/has_scene_mask",
            )
            for key in required:
                if key not in h5_file:
                    return False, f"missing {key}"
            first = h5_file["first_img"]
            xyzmap = h5_file["xyzmap"]
            depth = h5_file["native_depth_m"]
            if first.ndim != 3 or first.shape[-1] != 3 or first.dtype != np.uint8:
                return False, "invalid first_img"
            if xyzmap.shape != first.shape or xyzmap.dtype != np.float32:
                return False, "invalid xyzmap"
            if depth.shape != first.shape[:2] or depth.dtype != np.float32:
                return False, "invalid native depth"
            if h5_file["K_depth"].shape != (3, 3):
                return False, "invalid K_depth"
            if h5_file["condition_mask/has_scene_mask"].shape != (
                int(metadata["source_length"]),
            ):
                return False, "invalid scene mask"
            if not bool(h5_file.attrs.get("xyzmap_all_finite", False)):
                return False, "finite audit missing"
            if full_audit:
                xyz = np.asarray(xyzmap, dtype=np.float32)
                native_depth = np.asarray(depth, dtype=np.float32)
                valid = np.asarray(h5_file["native_depth_valid_mask"], dtype=np.bool_)
                scene_mask = np.asarray(
                    h5_file["condition_mask/has_scene_mask"], dtype=np.bool_
                )
                if not np.isfinite(xyz).all():
                    return False, "invalid xyz content"
                if not np.array_equal(valid, np.isfinite(native_depth) & (native_depth > 0)):
                    return False, "native depth mask mismatch"
                if not np.allclose(xyz[..., 2], np.where(valid, native_depth, 0.0)):
                    return False, "xyz depth mismatch"
                if not bool(valid.any()):
                    return False, "native depth is all invalid"
                if not bool(scene_mask.all()):
                    return False, "native depth scene mask is not fully available"
    except Exception as exc:
        return False, f"unreadable: {exc}"
    return True, "complete"


def write_sidecar_atomic(
    spec: SourceSpec,
    *,
    metadata: dict[str, Any],
    first_img: np.ndarray,
    native_depth: np.ndarray,
    confidence: np.ndarray,
    K_depth: np.ndarray,
    depth_scale: float,
) -> None:
    first_img = np.ascontiguousarray(first_img, dtype=np.uint8)
    native_depth = np.ascontiguousarray(native_depth, dtype=np.float32)
    confidence = np.ascontiguousarray(confidence, dtype=np.uint8)
    K_depth = np.ascontiguousarray(K_depth, dtype=np.float32)
    xyzmap, valid = depth_to_xyz(native_depth, K_depth)
    if first_img.shape != xyzmap.shape or confidence.shape != native_depth.shape:
        raise ValueError("Native RGB/depth/confidence shapes are inconsistent")
    if not bool(valid.any()):
        raise ValueError("Native first-frame depth has no positive pixels")
    valid_depth = native_depth[valid]

    spec.output_h5.parent.mkdir(parents=True, exist_ok=True)
    temporary = spec.output_h5.with_name(
        f".{spec.output_h5.name}.tmp-{os.getpid()}"
    )
    try:
        with h5py.File(temporary, "w") as h5_file:
            for key, value in metadata.items():
                h5_file.attrs[key] = value
            h5_file.attrs["join_key"] = spec.join_key
            h5_file.attrs["status"] = "writing"
            h5_file.attrs["contains_first_img"] = True
            h5_file.attrs["contains_xyzmap"] = True
            h5_file.attrs["contains_native_depth"] = True
            h5_file.attrs["xyzmap_all_finite"] = True
            h5_file.attrs["scene_height"] = int(first_img.shape[0])
            h5_file.attrs["scene_width"] = int(first_img.shape[1])
            h5_file.attrs["native_depth_scale"] = float(depth_scale)
            h5_file.attrs["native_depth_valid_fraction"] = float(valid.mean())
            h5_file.attrs["depth_min"] = float(valid_depth.min())
            h5_file.attrs["depth_max"] = float(valid_depth.max())
            h5_file.create_dataset(
                "first_img", data=first_img, compression="gzip", compression_opts=1, shuffle=True
            )
            h5_file.create_dataset(
                "xyzmap", data=xyzmap, compression="gzip", compression_opts=1, shuffle=True
            )
            h5_file.create_dataset("K_depth", data=K_depth, dtype=np.float32)
            h5_file.create_dataset(
                "native_depth_m",
                data=native_depth,
                compression="gzip",
                compression_opts=1,
                shuffle=True,
            )
            h5_file.create_dataset(
                "native_depth_confidence",
                data=confidence,
                compression="gzip",
                compression_opts=1,
                shuffle=True,
            )
            h5_file.create_dataset(
                "native_depth_valid_mask",
                data=valid,
                compression="gzip",
                compression_opts=1,
                shuffle=True,
            )
            condition = h5_file.create_group("condition_mask")
            condition.create_dataset(
                "has_scene_mask",
                data=np.ones(spec.length, dtype=np.bool_),
                compression="gzip",
                compression_opts=1,
            )
            h5_file.attrs["status"] = "complete"
            h5_file.flush()
        os.replace(temporary, spec.output_h5)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run(args: argparse.Namespace | SimpleNamespace) -> int:
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    source_files = sorted(input_dir.glob("seq_*.h5"), key=_source_sort_key)
    source_files = shard_items(
        source_files,
        int(args.num_shards),
        int(args.shard_id),
        str(args.shard_strategy),
    )
    if getattr(args, "limit", None) is not None:
        source_files = source_files[: int(args.limit)]
    if not source_files:
        raise RuntimeError("No Xperience main H5 files selected")
    specs = [
        read_source_spec(path, output_dir, expected_split=str(args.split))
        for path in source_files
    ]
    pending: list[tuple[SourceSpec, dict[str, Any]]] = []
    resumed = 0
    for spec in specs:
        metadata = expected_metadata(spec)
        complete, reason = sidecar_is_complete(
            spec.output_h5,
            metadata,
            full_audit=bool(getattr(args, "full_audit", False)),
        )
        if complete and not bool(getattr(args, "overwrite", False)):
            resumed += 1
        else:
            if spec.output_h5.exists() and not bool(getattr(args, "overwrite", False)):
                print(f"[resume] rebuild {spec.output_h5.name}: {reason}", flush=True)
            pending.append((spec, metadata))
    print(
        f"native_depth selected={len(specs)} pending={len(pending)} resumed={resumed} "
        f"shard={args.shard_id}/{args.num_shards} output={output_dir}",
        flush=True,
    )
    if bool(getattr(args, "dry_run", False)):
        return 0
    if not pending:
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    usage = os.statvfs(output_dir)
    free_gib = usage.f_bavail * usage.f_frsize / 1024**3
    min_free_gib = float(getattr(args, "min_free_gib", 20.0))
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Only {free_gib:.2f} GiB free under {output_dir}; minimum={min_free_gib:.2f}"
        )

    started = time.perf_counter()
    written = 0
    failures: list[FailureRecord] = []
    progress_every = int(getattr(args, "progress_every", 100))
    progress_path = output_dir / (
        f"progress.shard_{int(args.shard_id):03d}_of_{int(args.num_shards):03d}.jsonl"
    )
    reader = NativeEpisodeReader()
    try:
        for index, (spec, metadata) in enumerate(pending, start=1):
            try:
                first_img, depth, confidence, K_depth, depth_scale = reader.read_native(spec)
                write_sidecar_atomic(
                    spec,
                    metadata=metadata,
                    first_img=first_img,
                    native_depth=depth,
                    confidence=confidence,
                    K_depth=K_depth,
                    depth_scale=depth_scale,
                )
            except Exception as exc:
                if bool(getattr(args, "fail_fast", False)):
                    raise
                failures.append(
                    FailureRecord(spec.join_key, str(spec.source_h5), repr(exc))
                )
                print(f"[failed] {spec.join_key}: {exc!r}", flush=True)
                continue
            written += 1
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {
                            "join_key": spec.join_key,
                            "source_h5": str(spec.source_h5),
                            "output_h5": str(spec.output_h5),
                            "status": "written",
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
            if index % progress_every == 0 or index == len(pending):
                print(
                    f"[native depth {index}/{len(pending)}] written={written} "
                    f"failures={len(failures)} elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    finally:
        reader.close()

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "xperience",
        "split": str(args.split),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "num_shards": int(args.num_shards),
        "shard_id": int(args.shard_id),
        "selected": len(specs),
        "resumed": resumed,
        "written": written,
        "failures": [asdict(record) for record in failures],
        "elapsed_seconds": time.perf_counter() - started,
    }
    _atomic_json(
        output_dir
        / f"manifest.shard_{int(args.shard_id):03d}_of_{int(args.num_shards):03d}.json",
        manifest,
    )
    return 1 if failures else 0


def run_from_legacy_da3_args(args: argparse.Namespace) -> int:
    native_args = SimpleNamespace(**vars(args))
    native_args.output_dir = _native_output_dir_from_legacy_da3(Path(args.output_dir))
    native_args.progress_every = 100
    return run(native_args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument(
        "--shard-strategy",
        choices=("contiguous", "round_robin"),
        default="contiguous",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--min-free-gib", type=float, default=20.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--full-audit", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        parser.error("--shard-id must be in [0,--num-shards)")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.progress_every <= 0 or args.min_free_gib < 0:
        parser.error("--progress-every must be positive and --min-free-gib non-negative")
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
