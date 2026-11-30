"""Audit Xperience-10M episodes and action-aligned GENHAND candidates.

This script intentionally reads source metadata and hand annotations only. It
does not decode videos or read dense depth arrays. A packable action must have
every source field consumed by the Xperience HandInfra adapter, parseable action
timestamps, valid camera intrinsics and per-frame extrinsics, and valid MANO on
at least 50% of its frames. Hand visibility inside the image is not required.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter, defaultdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import time
from typing import Any, Iterable, Mapping, Sequence

import h5py
import numpy as np


DEFAULT_ROOT = Path("/inspire/dataset/xperience-10m/hf")
EPISODE_PATTERN = re.compile(r"^ep(?P<index>\d+)$")
VIDEO_FILES = (
    "fisheye_cam0.mp4",
    "fisheye_cam1.mp4",
    "fisheye_cam2.mp4",
    "fisheye_cam3.mp4",
    "stereo_left.mp4",
    "stereo_right.mp4",
)
EXPECTED_FILES = ("annotation.hdf5", *VIDEO_FILES)

# The source README describes these as the released annotation schema. Full
# schema completeness is reported separately from GENHAND packability because
# full-body mocap and raw IMU are not required to package hand sequences.
EXPECTED_HDF_KEYS = (
    "caption",
    "calibration/cam0/D",
    "calibration/cam0/K",
    "calibration/cam0/T_c_b",
    "calibration/cam0/camera_model",
    "calibration/cam0/distortion_model",
    "calibration/cam01/K",
    "calibration/cam01/T_c0_b",
    "calibration/cam01/baseline",
    "calibration/cam1/D",
    "calibration/cam1/K",
    "calibration/cam1/T_cn_cnm1",
    "calibration/cam1/camera_model",
    "calibration/cam1/distortion_model",
    "calibration/cam2/D",
    "calibration/cam2/K",
    "calibration/cam2/T_cn_cnm1",
    "calibration/cam2/camera_model",
    "calibration/cam2/distortion_model",
    "calibration/cam3/D",
    "calibration/cam3/K",
    "calibration/cam3/T_cn_cnm1",
    "calibration/cam3/camera_model",
    "calibration/cam3/distortion_model",
    "depth/confidence",
    "depth/depth",
    "depth/depth_max",
    "depth/depth_min",
    "depth/scale",
    "full_body_mocap/Ts_world_cpf",
    "full_body_mocap/Ts_world_root",
    "full_body_mocap/betas",
    "full_body_mocap/body_quats",
    "full_body_mocap/contacts",
    "full_body_mocap/frame_nums",
    "full_body_mocap/keypoints",
    "full_body_mocap/left_hand_quats",
    "full_body_mocap/right_hand_quats",
    "hand_mocap/left_joints_3d",
    "hand_mocap/left_mano_hand_betas",
    "hand_mocap/left_mano_hand_global_orient",
    "hand_mocap/left_mano_hand_pose",
    "hand_mocap/left_translation",
    "hand_mocap/right_joints_3d",
    "hand_mocap/right_mano_hand_betas",
    "hand_mocap/right_mano_hand_global_orient",
    "hand_mocap/right_mano_hand_pose",
    "hand_mocap/right_translation",
    "imu/accel_xyz",
    "imu/device_timestamp_ns",
    "imu/gyro_xyz",
    "imu/keyframe_indices",
    "metadata/body_height",
    "metadata/device_id",
    "metadata/device_version",
    "metadata/health_report",
    "metadata/other",
    "metadata/time_created",
    "slam/frame_names",
    "slam/point_cloud",
    "slam/quat_wxyz",
    "slam/trans_xyz",
    "video/device_timestamp",
    "video/frame_number",
    "video/length_sec",
)

HAND_KEYS = tuple(
    f"hand_mocap/{side}_{suffix}"
    for side in ("left", "right")
    for suffix in (
        "joints_3d",
        "mano_hand_betas",
        "mano_hand_global_orient",
        "mano_hand_pose",
        "translation",
    )
)
RGBD_HAND_CORE_KEYS = (
    "video/frame_number",
    "video/device_timestamp",
    "calibration/cam01/K",
    "calibration/cam01/T_c0_b",
    *HAND_KEYS,
    "depth/depth",
    "depth/scale",
)
MOTION_CORE_KEYS = (
    *RGBD_HAND_CORE_KEYS,
    "slam/quat_wxyz",
    "slam/trans_xyz",
    "slam/frame_names",
)
PACKAGING_REQUIRED_HDF_KEYS = (
    "caption",
    *MOTION_CORE_KEYS,
)
PACKAGING_REQUIRED_FILES = (
    "annotation.hdf5",
    "stereo_left.mp4",
)

TIME_SHAPES: dict[str, tuple[int, ...]] = {
    "video/frame_number": (),
    "video/device_timestamp": (),
    "depth/depth": (256, 256),
    "depth/confidence": (256, 256),
    "slam/frame_names": (),
    "slam/quat_wxyz": (4,),
    "slam/trans_xyz": (3,),
    "imu/keyframe_indices": (),
    "full_body_mocap/Ts_world_cpf": (7,),
    "full_body_mocap/Ts_world_root": (7,),
    "full_body_mocap/betas": (16,),
    "full_body_mocap/body_quats": (21, 4),
    "full_body_mocap/contacts": (21,),
    "full_body_mocap/frame_nums": (),
    "full_body_mocap/keypoints": (52, 3),
    "full_body_mocap/left_hand_quats": (15, 4),
    "full_body_mocap/right_hand_quats": (15, 4),
    "hand_mocap/left_joints_3d": (21, 3),
    "hand_mocap/left_mano_hand_betas": (10,),
    "hand_mocap/left_mano_hand_global_orient": (9,),
    "hand_mocap/left_mano_hand_pose": (135,),
    "hand_mocap/left_translation": (3,),
    "hand_mocap/right_joints_3d": (21, 3),
    "hand_mocap/right_mano_hand_betas": (10,),
    "hand_mocap/right_mano_hand_global_orient": (9,),
    "hand_mocap/right_mano_hand_pose": (135,),
    "hand_mocap/right_translation": (3,),
}
STATIC_SHAPES: dict[str, tuple[int, ...]] = {
    "calibration/cam0/D": (4,),
    "calibration/cam0/K": (4,),
    "calibration/cam0/T_c_b": (4, 4),
    "calibration/cam01/K": (4,),
    "calibration/cam01/T_c0_b": (4, 4),
    "calibration/cam1/D": (4,),
    "calibration/cam1/K": (4,),
    "calibration/cam1/T_cn_cnm1": (4, 4),
    "calibration/cam2/D": (4,),
    "calibration/cam2/K": (4,),
    "calibration/cam2/T_cn_cnm1": (4, 4),
    "calibration/cam3/D": (4,),
    "calibration/cam3/K": (4,),
    "calibration/cam3/T_cn_cnm1": (4, 4),
}

EPISODE_FIELDS = (
    "episode_id",
    "uuid",
    "episode",
    "episode_index",
    "annotation_bytes",
    "num_frames",
    "fps",
    "duration_sec",
    "hdf_open_ok",
    "caption_parse_ok",
    "caption_main_task",
    "caption_declared_frames",
    "caption_frame_count_matches",
    "caption_frame_count_delta",
    "caption_segments",
    "caption_actions",
    "mapped_actions",
    "unmapped_actions",
    "sum_mapped_action_frames",
    "union_action_frames",
    "action_covered_fraction",
    "overlapping_action_frames",
    "full_schema_complete",
    "rgbd_hand_core_complete",
    "motion_core_complete",
    "scene_core_complete",
    "camera_intrinsics_complete",
    "camera_extrinsics_complete",
    "packaging_fields_complete",
    "left_valid_frames",
    "right_valid_frames",
    "any_hand_valid_frames",
    "any_hand_valid_fraction",
    "missing_files",
    "missing_hdf_keys",
    "shape_error_keys",
    "caption_errors",
    "error",
)

ACTION_FIELDS = (
    "action_id",
    "episode_id",
    "uuid",
    "episode",
    "segment_id",
    "action_index",
    "main_task",
    "sub_task",
    "label",
    "description",
    "source_start",
    "source_end",
    "start_frame",
    "end_frame_inclusive",
    "num_frames",
    "duration_sec",
    "mapping_mode",
    "start_mapping_error_ns",
    "end_mapping_error_ns",
    "mapped",
    "rgbd_hand_core_complete",
    "motion_core_complete",
    "scene_core_complete",
    "camera_intrinsics_complete",
    "camera_extrinsics_complete",
    "packaging_fields_complete",
    "left_valid_frames",
    "right_valid_frames",
    "any_hand_valid_frames",
    "any_hand_valid_fraction",
    "packable_mano_ge_0_50",
    "mapping_error",
)


@dataclass(frozen=True)
class AuditOptions:
    root: str
    numeric_mode: str = "joints"


def _decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return _decode_text(value.item())
    return str(value)


def _parse_integer(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        value = Path(value).stem
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _nearest_timestamp_index(timestamps: np.ndarray, target: int) -> tuple[int, int]:
    if timestamps.size == 0:
        raise ValueError("empty timestamp array")
    if timestamps.size == 1:
        return 0, abs(int(timestamps[0]) - target)
    if bool(np.all(timestamps[1:] >= timestamps[:-1])):
        insertion = int(np.searchsorted(timestamps, target, side="left"))
        candidates = []
        if insertion < timestamps.size:
            candidates.append(insertion)
        if insertion > 0:
            candidates.append(insertion - 1)
        index = min(candidates, key=lambda i: (abs(int(timestamps[i]) - target), i))
    else:
        index = int(np.argmin(np.abs(timestamps.astype(np.float64) - float(target))))
    return index, abs(int(timestamps[index]) - target)


def resolve_frame_reference(
    value: Any,
    timestamps: np.ndarray,
    num_frames: int,
) -> tuple[int | None, int | None, str]:
    parsed = _parse_integer(value)
    if parsed is None:
        return None, None, "missing"
    if 0 <= parsed < num_frames and parsed < 10**10:
        return parsed, 0, "frame_index"
    index, error = _nearest_timestamp_index(timestamps, parsed)
    return index, error, "timestamp_nearest"


def _read_timestamps(h5_file: h5py.File, num_frames: int) -> np.ndarray:
    raw = np.asarray(h5_file["video/device_timestamp"])
    if raw.shape != (num_frames,):
        raise ValueError(
            f"video/device_timestamp shape={raw.shape}, expected {(num_frames,)}"
        )
    try:
        return raw.astype(np.int64)
    except (TypeError, ValueError):
        values = [_parse_integer(value) for value in raw]
        if any(value is None for value in values):
            raise ValueError("video/device_timestamp contains non-integer values")
        return np.asarray(values, dtype=np.int64)


def _infer_fps(timestamps: np.ndarray) -> float | None:
    if timestamps.size < 2:
        return None
    deltas = np.diff(timestamps.astype(np.float64))
    positive = deltas[np.isfinite(deltas) & (deltas > 0)]
    if not positive.size:
        return None
    median_delta = float(np.median(positive))
    return 1e9 / median_delta if median_delta > 1e6 else 1.0 / median_delta


def _present_shape(h5_file: h5py.File, key: str) -> tuple[int, ...] | None:
    if key not in h5_file:
        return None
    return tuple(int(value) for value in h5_file[key].shape)


def _shape_errors(h5_file: h5py.File, num_frames: int) -> dict[str, str]:
    errors: dict[str, str] = {}
    for key, tail in TIME_SHAPES.items():
        shape = _present_shape(h5_file, key)
        if shape is None:
            continue
        expected = (num_frames, *tail)
        if shape != expected:
            errors[key] = f"{shape} != {expected}"
    for key, expected in STATIC_SHAPES.items():
        shape = _present_shape(h5_file, key)
        if shape is not None and shape != expected:
            errors[key] = f"{shape} != {expected}"
    for key in ("imu/accel_xyz", "imu/gyro_xyz"):
        shape = _present_shape(h5_file, key)
        if shape is not None and (len(shape) != 2 or shape[1] != 3):
            errors[key] = f"unexpected shape {shape}"
    imu_lengths = [
        shape[0]
        for key in ("imu/accel_xyz", "imu/gyro_xyz", "imu/device_timestamp_ns")
        if (shape := _present_shape(h5_file, key)) is not None and shape
    ]
    if imu_lengths and len(set(imu_lengths)) != 1:
        errors["imu/*"] = f"unaligned lengths {imu_lengths}"
    point_shape = _present_shape(h5_file, "slam/point_cloud")
    if point_shape is not None and (len(point_shape) != 2 or point_shape[1] != 3):
        errors["slam/point_cloud"] = f"unexpected shape {point_shape}"
    depth_shape = _present_shape(h5_file, "depth/depth")
    confidence_shape = _present_shape(h5_file, "depth/confidence")
    if depth_shape is not None and confidence_shape is not None and depth_shape != confidence_shape:
        errors["depth/*"] = f"depth={depth_shape}, confidence={confidence_shape}"
    return errors


def _keys_complete(
    required: Sequence[str],
    missing: set[str],
    bad_shapes: set[str],
) -> bool:
    for key in required:
        if key in missing or key in bad_shapes:
            return False
    return True


def _mano_numeric_valid(h5_file: h5py.File, side: str, base: np.ndarray) -> np.ndarray:
    valid = base.copy()
    for suffix in (
        "mano_hand_betas",
        "mano_hand_global_orient",
        "mano_hand_pose",
        "translation",
    ):
        value = np.asarray(h5_file[f"hand_mocap/{side}_{suffix}"])
        finite = np.isfinite(value).reshape(value.shape[0], -1).all(axis=1)
        valid &= finite
        if suffix == "mano_hand_global_orient":
            valid &= _rotation_matrix_valid(value.reshape(-1, 3, 3))
        elif suffix == "mano_hand_pose":
            valid &= _rotation_matrix_valid(value.reshape(-1, 15, 3, 3)).all(axis=1)
    return valid


def _rotation_matrix_valid(matrix: np.ndarray, tolerance: float = 2e-3) -> np.ndarray:
    """Match the HandInfra adapter's finite/proper-rotation validity check."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"rotation matrix must end in (3,3), got {matrix.shape}")
    finite = np.isfinite(matrix).all(axis=(-2, -1))
    safe = np.where(finite[..., None, None], matrix, np.eye(3, dtype=np.float64))
    gram = safe @ np.swapaxes(safe, -1, -2)
    orth_error = np.max(
        np.abs(gram - np.eye(3, dtype=np.float64)), axis=(-2, -1)
    )
    determinant = np.linalg.det(safe)
    return finite & (orth_error <= tolerance) & (
        np.abs(determinant - 1.0) <= tolerance
    )


def _camera_intrinsics_valid(h5_file: h5py.File) -> bool:
    if "calibration/cam01/K" not in h5_file:
        return False
    K = np.asarray(h5_file["calibration/cam01/K"], dtype=np.float64).reshape(-1)
    return bool(
        K.shape == (4,)
        and np.isfinite(K).all()
        and K[0] > 0.0
        and K[1] > 0.0
    )


def _camera_extrinsics_valid(h5_file: h5py.File, num_frames: int) -> bool:
    required = (
        "calibration/cam01/T_c0_b",
        "slam/quat_wxyz",
        "slam/trans_xyz",
        "slam/frame_names",
    )
    if any(key not in h5_file for key in required):
        return False
    rig = np.asarray(h5_file["calibration/cam01/T_c0_b"], dtype=np.float64)
    quaternion = np.asarray(h5_file["slam/quat_wxyz"], dtype=np.float64)
    translation = np.asarray(h5_file["slam/trans_xyz"], dtype=np.float64)
    frame_names = h5_file["slam/frame_names"]
    if (
        rig.shape != (4, 4)
        or quaternion.shape != (num_frames, 4)
        or translation.shape != (num_frames, 3)
        or frame_names.shape != (num_frames,)
    ):
        return False
    if not (
        np.isfinite(rig).all()
        and np.isfinite(quaternion).all()
        and np.isfinite(translation).all()
    ):
        return False
    if not np.allclose(rig[3], [0.0, 0.0, 0.0, 1.0], atol=2e-3):
        return False
    if not bool(_rotation_matrix_valid(rig[:3, :3]).item()):
        return False
    return bool((np.linalg.norm(quaternion, axis=1) > 1e-8).all())


def _hand_masks(
    h5_file: h5py.File,
    num_frames: int,
    numeric_mode: str,
) -> np.ndarray | None:
    if numeric_mode == "metadata":
        return None
    if any(key not in h5_file for key in HAND_KEYS):
        return None
    if any(
        tuple(h5_file[key].shape) != (num_frames, *TIME_SHAPES[key])
        for key in HAND_KEYS
    ):
        return None
    valid_by_side = []
    for side in ("left", "right"):
        joints = np.asarray(
            h5_file[f"hand_mocap/{side}_joints_3d"], dtype=np.float32
        )
        translation = np.asarray(
            h5_file[f"hand_mocap/{side}_translation"], dtype=np.float32
        )
        finite = np.isfinite(joints).all(axis=(1, 2))
        nonzero = np.linalg.norm(np.nan_to_num(joints), axis=(1, 2)) > 1e-8
        translation_valid = (
            np.isfinite(translation).all(axis=1) & (translation[:, 2] > 1e-4)
        )
        enough_positive_joints = (joints[..., 2] > 1e-4).sum(axis=1) >= 11
        valid = finite & nonzero & translation_valid & enough_positive_joints
        if numeric_mode == "mano":
            valid = _mano_numeric_valid(h5_file, side, valid)
        valid_by_side.append(valid)
    return np.stack(valid_by_side, axis=1)


def _action_records(
    episode_id: str,
    uuid: str,
    episode: str,
    caption: Mapping[str, Any],
    timestamps: np.ndarray,
    fps: float | None,
    rgbd_hand_core_complete: bool,
    motion_core_complete: bool,
    scene_core_complete: bool,
    camera_intrinsics_complete: bool,
    camera_extrinsics_complete: bool,
    packaging_fields_complete: bool,
    hand_valid: np.ndarray | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    records: list[dict[str, Any]] = []
    config = caption.get("config", {})
    main_task = str(config.get("Main Task", "")).strip()
    segments = caption.get("segments", [])
    if not isinstance(segments, list):
        return [], ["caption.segments is not a list"]
    num_frames = int(timestamps.size)
    for segment_position, segment in enumerate(segments):
        if not isinstance(segment, Mapping):
            errors.append(f"segment[{segment_position}] is not an object")
            continue
        segment_id = segment.get("segment_id", segment_position)
        sub_task = str(segment.get("Sub Task", "")).strip()
        actions = segment.get("Current Action", [])
        if not isinstance(actions, list):
            errors.append(f"segment[{segment_position}].Current Action is not a list")
            continue
        for action_index, action in enumerate(actions):
            record: dict[str, Any] = {
                "action_id": f"{episode_id}/seg{segment_id}/action{action_index}",
                "episode_id": episode_id,
                "uuid": uuid,
                "episode": episode,
                "segment_id": segment_id,
                "action_index": action_index,
                "main_task": main_task,
                "sub_task": sub_task,
                "label": "",
                "description": "",
                "source_start": "",
                "source_end": "",
                "start_frame": None,
                "end_frame_inclusive": None,
                "num_frames": None,
                "duration_sec": None,
                "mapping_mode": "",
                "start_mapping_error_ns": None,
                "end_mapping_error_ns": None,
                "mapped": False,
                "rgbd_hand_core_complete": rgbd_hand_core_complete,
                "motion_core_complete": motion_core_complete,
                "scene_core_complete": scene_core_complete,
                "camera_intrinsics_complete": camera_intrinsics_complete,
                "camera_extrinsics_complete": camera_extrinsics_complete,
                "packaging_fields_complete": packaging_fields_complete,
                "left_valid_frames": None,
                "right_valid_frames": None,
                "any_hand_valid_frames": None,
                "any_hand_valid_fraction": None,
                "packable_mano_ge_0_50": None,
                "mapping_error": "",
            }
            if not isinstance(action, Mapping):
                record["mapping_error"] = "action is not an object"
                records.append(record)
                continue
            record["label"] = str(action.get("label", "")).strip()
            record["description"] = str(action.get("description", "")).strip()
            source_start = action.get("start_frame_name", action.get("start_frame"))
            source_end = action.get("end_frame_name", action.get("end_frame"))
            record["source_start"] = "" if source_start is None else str(source_start)
            record["source_end"] = "" if source_end is None else str(source_end)
            try:
                start, start_error, start_mode = resolve_frame_reference(
                    source_start, timestamps, num_frames
                )
                end, end_error, end_mode = resolve_frame_reference(
                    source_end, timestamps, num_frames
                )
            except Exception as exc:
                record["mapping_error"] = f"{type(exc).__name__}: {exc}"
                records.append(record)
                continue
            if start is None or end is None:
                record["mapping_error"] = "missing start/end frame reference"
                records.append(record)
                continue
            if end < start:
                record["mapping_error"] = f"end frame {end} precedes start frame {start}"
                records.append(record)
                continue
            length = int(end - start + 1)
            record.update(
                {
                    "start_frame": int(start),
                    "end_frame_inclusive": int(end),
                    "num_frames": length,
                    "duration_sec": float(length / fps) if fps else None,
                    "mapping_mode": (
                        start_mode if start_mode == end_mode else f"{start_mode}+{end_mode}"
                    ),
                    "start_mapping_error_ns": start_error,
                    "end_mapping_error_ns": end_error,
                    "mapped": True,
                }
            )
            if hand_valid is not None:
                clip_valid = hand_valid[start : end + 1]
                any_valid = clip_valid.any(axis=1)
                record["left_valid_frames"] = int(clip_valid[:, 0].sum())
                record["right_valid_frames"] = int(clip_valid[:, 1].sum())
                record["any_hand_valid_frames"] = int(any_valid.sum())
                record["any_hand_valid_fraction"] = float(any_valid.mean())
                record["packable_mano_ge_0_50"] = bool(
                    packaging_fields_complete
                    and float(record["any_hand_valid_fraction"]) >= 0.50
                )
            records.append(record)
    return records, errors


def audit_episode(task: tuple[str, AuditOptions]) -> dict[str, Any]:
    episode_path_string, options = task
    episode_path = Path(episode_path_string)
    root = Path(options.root)
    relative = episode_path.relative_to(root)
    uuid, episode = relative.parts
    match = EPISODE_PATTERN.match(episode)
    episode_index = int(match.group("index")) if match else -1
    missing_files = [
        name
        for name in EXPECTED_FILES
        if not (episode_path / name).is_file()
        or (episode_path / name).stat().st_size <= 0
    ]
    annotation_path = episode_path / "annotation.hdf5"
    episode_record: dict[str, Any] = {
        "episode_id": relative.as_posix(),
        "uuid": uuid,
        "episode": episode,
        "episode_index": episode_index,
        "annotation_bytes": annotation_path.stat().st_size if annotation_path.is_file() else 0,
        "num_frames": None,
        "fps": None,
        "duration_sec": None,
        "hdf_open_ok": False,
        "caption_parse_ok": False,
        "caption_main_task": "",
        "caption_declared_frames": None,
        "caption_frame_count_matches": None,
        "caption_frame_count_delta": None,
        "caption_segments": 0,
        "caption_actions": 0,
        "mapped_actions": 0,
        "unmapped_actions": 0,
        "sum_mapped_action_frames": 0,
        "union_action_frames": 0,
        "action_covered_fraction": None,
        "overlapping_action_frames": 0,
        "full_schema_complete": False,
        "rgbd_hand_core_complete": False,
        "motion_core_complete": False,
        "scene_core_complete": False,
        "camera_intrinsics_complete": False,
        "camera_extrinsics_complete": False,
        "packaging_fields_complete": False,
        "left_valid_frames": None,
        "right_valid_frames": None,
        "any_hand_valid_frames": None,
        "any_hand_valid_fraction": None,
        "missing_files": missing_files,
        "missing_hdf_keys": list(EXPECTED_HDF_KEYS),
        "shape_error_keys": [],
        "caption_errors": [],
        "error": "",
    }
    if not annotation_path.is_file():
        episode_record["error"] = "missing annotation.hdf5"
        return {"episode": episode_record, "actions": []}

    try:
        with h5py.File(annotation_path, "r") as h5_file:
            episode_record["hdf_open_ok"] = True
            missing_hdf = {key for key in EXPECTED_HDF_KEYS if key not in h5_file}
            episode_record["missing_hdf_keys"] = sorted(missing_hdf)
            if "video/frame_number" not in h5_file:
                raise KeyError("missing video/frame_number")
            frame_shape = tuple(h5_file["video/frame_number"].shape)
            if len(frame_shape) != 1:
                raise ValueError(f"video/frame_number has invalid shape {frame_shape}")
            num_frames = int(frame_shape[0])
            episode_record["num_frames"] = num_frames
            shape_errors = _shape_errors(h5_file, num_frames)
            bad_shapes = set(shape_errors)
            episode_record["shape_error_keys"] = [
                f"{key}: {value}" for key, value in sorted(shape_errors.items())
            ]
            annotation_ok = "annotation.hdf5" not in missing_files
            stereo_ok = "stereo_left.mp4" not in missing_files
            rgbd_hand_complete = (
                annotation_ok
                and stereo_ok
                and _keys_complete(RGBD_HAND_CORE_KEYS, missing_hdf, bad_shapes)
            )
            motion_complete = rgbd_hand_complete and _keys_complete(
                MOTION_CORE_KEYS, missing_hdf, bad_shapes
            )
            camera_intrinsics_complete = _camera_intrinsics_valid(h5_file)
            camera_extrinsics_complete = _camera_extrinsics_valid(
                h5_file, num_frames
            )
            packaging_files_complete = all(
                name not in missing_files for name in PACKAGING_REQUIRED_FILES
            )
            packaging_fields_complete = (
                packaging_files_complete
                and _keys_complete(
                    PACKAGING_REQUIRED_HDF_KEYS, missing_hdf, bad_shapes
                )
                and camera_intrinsics_complete
                and camera_extrinsics_complete
            )
            scene_complete = rgbd_hand_complete
            episode_record["rgbd_hand_core_complete"] = rgbd_hand_complete
            episode_record["motion_core_complete"] = motion_complete
            episode_record["scene_core_complete"] = scene_complete
            episode_record["camera_intrinsics_complete"] = (
                camera_intrinsics_complete
            )
            episode_record["camera_extrinsics_complete"] = (
                camera_extrinsics_complete
            )
            episode_record["packaging_fields_complete"] = (
                packaging_fields_complete
            )
            episode_record["full_schema_complete"] = (
                not missing_files and not missing_hdf and not shape_errors
            )

            timestamps = _read_timestamps(h5_file, num_frames)
            fps = _infer_fps(timestamps)
            episode_record["fps"] = fps
            episode_record["duration_sec"] = float(num_frames / fps) if fps else None
            hand_valid = _hand_masks(
                h5_file,
                num_frames,
                options.numeric_mode,
            )
            if hand_valid is not None:
                any_valid = hand_valid.any(axis=1)
                episode_record["left_valid_frames"] = int(hand_valid[:, 0].sum())
                episode_record["right_valid_frames"] = int(hand_valid[:, 1].sum())
                episode_record["any_hand_valid_frames"] = int(any_valid.sum())
                episode_record["any_hand_valid_fraction"] = float(any_valid.mean())

            caption: Mapping[str, Any] | None = None
            if "caption" in h5_file:
                try:
                    parsed = json.loads(_decode_text(h5_file["caption"][()]))
                    if not isinstance(parsed, Mapping):
                        raise TypeError("caption JSON root is not an object")
                    caption = parsed
                    episode_record["caption_parse_ok"] = True
                    config = caption.get("config", {})
                    if isinstance(config, Mapping):
                        episode_record["caption_main_task"] = str(
                            config.get("Main Task", "")
                        ).strip()
                        declared_frames = _parse_integer(
                            config.get("total_frames")
                        )
                        episode_record["caption_declared_frames"] = declared_frames
                        if declared_frames is not None:
                            episode_record["caption_frame_count_matches"] = (
                                declared_frames == num_frames
                            )
                            episode_record["caption_frame_count_delta"] = (
                                declared_frames - num_frames
                            )
                    segments = caption.get("segments", [])
                    episode_record["caption_segments"] = (
                        len(segments) if isinstance(segments, list) else 0
                    )
                except Exception as exc:
                    episode_record["caption_errors"] = [
                        f"{type(exc).__name__}: {exc}"
                    ]

            actions: list[dict[str, Any]] = []
            if caption is not None:
                actions, action_errors = _action_records(
                    episode_record["episode_id"],
                    uuid,
                    episode,
                    caption,
                    timestamps,
                    fps,
                    rgbd_hand_complete,
                    motion_complete,
                    scene_complete,
                    camera_intrinsics_complete,
                    camera_extrinsics_complete,
                    packaging_fields_complete,
                    hand_valid,
                )
                episode_record["caption_errors"].extend(action_errors)
            episode_record["caption_actions"] = len(actions)
            mapped = [action for action in actions if action["mapped"]]
            episode_record["mapped_actions"] = len(mapped)
            episode_record["unmapped_actions"] = len(actions) - len(mapped)
            episode_record["sum_mapped_action_frames"] = int(
                sum(int(action["num_frames"]) for action in mapped)
            )
            if num_frames > 0 and mapped:
                differences = np.zeros(num_frames + 1, dtype=np.int32)
                for action in mapped:
                    start = int(action["start_frame"])
                    end = int(action["end_frame_inclusive"])
                    differences[start] += 1
                    differences[end + 1] -= 1
                coverage = np.cumsum(differences[:-1])
                union_frames = int((coverage > 0).sum())
                episode_record["union_action_frames"] = union_frames
                episode_record["action_covered_fraction"] = float(
                    union_frames / num_frames
                )
                episode_record["overlapping_action_frames"] = int(
                    episode_record["sum_mapped_action_frames"] - union_frames
                )
            return {"episode": episode_record, "actions": actions}
    except Exception as exc:
        episode_record["error"] = f"{type(exc).__name__}: {exc}"
        return {"episode": episode_record, "actions": []}


def discover_episodes(root: Path) -> list[Path]:
    episodes: list[Path] = []
    for uuid_dir in sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")):
        candidates = [
            path
            for path in uuid_dir.iterdir()
            if path.is_dir() and EPISODE_PATTERN.match(path.name)
        ]
        episodes.extend(
            sorted(candidates, key=lambda path: int(EPISODE_PATTERN.match(path.name).group("index")))
        )
    return episodes


def _quantiles(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {
            "count": 0,
            "total": 0,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }
    return {
        "count": int(array.size),
        "total": float(array.sum()),
        "min": float(array.min()),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def _candidate_counts(
    actions: Sequence[Mapping[str, Any]],
    thresholds: Sequence[int],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for minimum in thresholds:
        eligible = [
            action
            for action in actions
            if action["mapped"]
            and action["num_frames"] is not None
            and int(action["num_frames"]) >= minimum
        ]
        package_ready = [
            action for action in eligible if action["packaging_fields_complete"]
        ]

        def hand_count(coverage: float) -> int | None:
            known = [
                action
                for action in package_ready
                if action["any_hand_valid_fraction"] is not None
            ]
            if not known:
                return None
            return sum(
                float(action["any_hand_valid_fraction"]) >= coverage
                for action in known
            )

        known_hand = [
            action
            for action in package_ready
            if action["any_hand_valid_frames"] is not None
        ]
        result[str(minimum)] = {
            "mapped": len(eligible),
            "rgbd_hand_core_complete": sum(
                bool(action["rgbd_hand_core_complete"]) for action in eligible
            ),
            "motion_core_complete": sum(
                bool(action["motion_core_complete"]) for action in eligible
            ),
            "scene_core_complete": sum(
                bool(action["scene_core_complete"]) for action in eligible
            ),
            "packaging_fields_complete": len(package_ready),
            "packable_mano_ge_0_50": sum(
                action["packable_mano_ge_0_50"] is True for action in eligible
            ),
            "packaging_fields_with_any_valid_hand": (
                sum(int(action["any_hand_valid_frames"]) > 0 for action in known_hand)
                if known_hand
                else None
            ),
            "packaging_fields_hand_coverage_ge_0_50": hand_count(0.50),
            "packaging_fields_hand_coverage_ge_0_80": hand_count(0.80),
            "packaging_fields_hand_coverage_eq_1_00": hand_count(1.00),
        }
    return result


def summarize_audit(
    root: Path,
    episodes: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    numeric_mode: str,
    thresholds: Sequence[int],
    elapsed_sec: float,
) -> dict[str, Any]:
    missing_files = Counter(
        name for episode in episodes for name in episode["missing_files"]
    )
    missing_keys = Counter(
        key for episode in episodes for key in episode["missing_hdf_keys"]
    )
    bad_shapes = Counter(
        value.split(":", 1)[0]
        for episode in episodes
        for value in episode["shape_error_keys"]
    )
    mapped = [action for action in actions if action["mapped"]]
    mapped_lengths = [int(action["num_frames"]) for action in mapped]
    scene_actions = [action for action in mapped if action["scene_core_complete"]]
    packaging_actions = [
        action for action in mapped if action["packaging_fields_complete"]
    ]
    return {
        "schema_version": "xperience10m_action_audit_v2",
        "root": str(root.resolve()),
        "numeric_mode": numeric_mode,
        "elapsed_sec": elapsed_sec,
        "packaging_policy": {
            "required_files": list(PACKAGING_REQUIRED_FILES),
            "required_hdf_keys": list(PACKAGING_REQUIRED_HDF_KEYS),
            "camera_intrinsics": "finite cam01/K=[fx,fy,cx,cy] with fx,fy>0",
            "camera_extrinsics": (
                "finite rigid cam01/T_c0_b plus aligned finite SLAM "
                "quat_wxyz/trans_xyz/frame_names with nonzero quaternions"
            ),
            "mano_valid_fraction_minimum": 0.50,
            "mano_valid_frame_rule": "at least one of left/right is valid",
            "hand_must_intersect_image": False,
        },
        "episodes": {
            "discovered": len(episodes),
            "hdf_open_ok": sum(bool(value["hdf_open_ok"]) for value in episodes),
            "caption_parse_ok": sum(
                bool(value["caption_parse_ok"]) for value in episodes
            ),
            "caption_frame_count_matches": sum(
                value["caption_frame_count_matches"] is True for value in episodes
            ),
            "caption_frame_count_mismatches": sum(
                value["caption_frame_count_matches"] is False for value in episodes
            ),
            "full_schema_complete": sum(
                bool(value["full_schema_complete"]) for value in episodes
            ),
            "motion_core_complete": sum(
                bool(value["motion_core_complete"]) for value in episodes
            ),
            "rgbd_hand_core_complete": sum(
                bool(value["rgbd_hand_core_complete"]) for value in episodes
            ),
            "scene_core_complete": sum(
                bool(value["scene_core_complete"]) for value in episodes
            ),
            "camera_intrinsics_complete": sum(
                bool(value["camera_intrinsics_complete"]) for value in episodes
            ),
            "camera_extrinsics_complete": sum(
                bool(value["camera_extrinsics_complete"]) for value in episodes
            ),
            "packaging_fields_complete": sum(
                bool(value["packaging_fields_complete"]) for value in episodes
            ),
            "errors": sum(bool(value["error"]) for value in episodes),
            "frame_stats": _quantiles(
                value["num_frames"]
                for value in episodes
                if value["num_frames"] is not None
            ),
            "fps_stats": _quantiles(
                value["fps"] for value in episodes if value["fps"] is not None
            ),
            "union_action_frame_stats": _quantiles(
                value["union_action_frames"] for value in episodes
            ),
            "missing_file_counts": dict(sorted(missing_files.items())),
            "missing_hdf_key_counts": dict(sorted(missing_keys.items())),
            "shape_error_key_counts": dict(sorted(bad_shapes.items())),
        },
        "actions": {
            "declared": len(actions),
            "mapped": len(mapped),
            "unmapped": len(actions) - len(mapped),
            "mapped_frame_stats": _quantiles(mapped_lengths),
            "mapped_total_frames_with_overlap": int(sum(mapped_lengths)),
            "mapped_union_frames_across_episodes": int(
                sum(int(value["union_action_frames"]) for value in episodes)
            ),
            "mapped_scene_core_complete": len(scene_actions),
            "mapped_packaging_fields_complete": len(packaging_actions),
            "mapped_packable_mano_ge_0_50": sum(
                action["packable_mano_ge_0_50"] is True for action in mapped
            ),
            "candidate_counts_by_min_frames": _candidate_counts(
                actions, thresholds
            ),
        },
    }


def summarize_action_labels(
    actions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    display: dict[str, str] = {}
    for action in actions:
        label = str(action["label"]).strip()
        key = " ".join(label.casefold().split())
        groups[key].append(action)
        display.setdefault(key, label)
    rows = []
    for key, records in groups.items():
        mapped = [record for record in records if record["mapped"]]
        stats = _quantiles(
            int(record["num_frames"])
            for record in mapped
            if record["num_frames"] is not None
        )
        hand_values = [
            float(record["any_hand_valid_fraction"])
            for record in mapped
            if record["any_hand_valid_fraction"] is not None
        ]
        rows.append(
            {
                "label": display[key],
                "normalized_label": key,
                "instances": len(records),
                "mapped_instances": len(mapped),
                "motion_core_instances": sum(
                    bool(record["motion_core_complete"]) for record in mapped
                ),
                "rgbd_hand_core_instances": sum(
                    bool(record["rgbd_hand_core_complete"]) for record in mapped
                ),
                "scene_core_instances": sum(
                    bool(record["scene_core_complete"]) for record in mapped
                ),
                "packaging_fields_complete_instances": sum(
                    bool(record["packaging_fields_complete"]) for record in mapped
                ),
                "packable_mano_ge_0_50_instances": sum(
                    record["packable_mano_ge_0_50"] is True for record in mapped
                ),
                "total_frames": int(stats["total"]),
                "min_frames": stats["min"],
                "p25_frames": stats["p25"],
                "median_frames": stats["median"],
                "p75_frames": stats["p75"],
                "p95_frames": stats["p95"],
                "max_frames": stats["max"],
                "mean_frames": stats["mean"],
                "mean_any_hand_valid_fraction": (
                    float(np.mean(hand_values)) if hand_values else None
                ),
            }
        )
    return sorted(rows, key=lambda row: (-int(row["instances"]), row["normalized_label"]))


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return ";".join(str(item) for item in value)
    if value is None:
        return ""
    return value


def _write_csv_atomic(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_thresholds(value: str) -> tuple[int, ...]:
    result = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not result or result[0] < 1:
        raise argparse.ArgumentTypeError("thresholds must be positive comma-separated integers")
    return tuple(result)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit all Xperience-10M episodes and map caption Current Action "
            "intervals onto the synchronized HDF5 frame timeline."
        )
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--numeric-mode",
        choices=("metadata", "joints", "mano"),
        default="mano",
        help=(
            "metadata reads no hand arrays; joints validates camera-space joints and "
            "positive-z translation; mano additionally applies the HandInfra adapter's "
            "proper-rotation and finite MANO checks."
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument(
        "--min-frame-thresholds",
        type=parse_thresholds,
        default=parse_thresholds("1,30,61,120,240,360,600"),
    )
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if not args.root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {args.root}")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("--shard-id must be in [0, num_shards)")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")
    if args.report_every < 1:
        raise ValueError("--report-every must be >= 1")


def main() -> int:
    args = parse_args()
    _validate_args(args)
    all_episodes = discover_episodes(args.root)
    selected = [
        path
        for index, path in enumerate(all_episodes)
        if index % args.num_shards == args.shard_id
    ]
    if args.limit is not None:
        selected = selected[: args.limit]
    suffix = (
        "" if args.num_shards == 1 else f".shard_{args.shard_id:03d}_of_{args.num_shards:03d}"
    )
    outputs = {
        "episodes": args.output_dir / f"episodes{suffix}.csv",
        "actions": args.output_dir / f"actions{suffix}.csv",
        "labels": args.output_dir / f"action_labels{suffix}.csv",
        "summary": args.output_dir / f"summary{suffix}.json",
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing audit outputs: "
            + ", ".join(str(path) for path in existing)
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    options = AuditOptions(
        root=str(args.root.resolve()),
        numeric_mode=args.numeric_mode,
    )
    tasks = [(str(path.resolve()), options) for path in selected]
    episodes: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    started = time.time()
    if args.workers == 1:
        iterator = map(audit_episode, tasks)
        for completed, result in enumerate(iterator, start=1):
            episodes.append(result["episode"])
            actions.extend(result["actions"])
            if completed % args.report_every == 0 or completed == len(tasks):
                print(
                    f"audited={completed}/{len(tasks)} actions={len(actions)} "
                    f"elapsed_sec={time.time() - started:.1f}",
                    flush=True,
                )
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=context,
        ) as executor:
            futures = [executor.submit(audit_episode, task) for task in tasks]
            for completed, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                episodes.append(result["episode"])
                actions.extend(result["actions"])
                if completed % args.report_every == 0 or completed == len(tasks):
                    print(
                        f"audited={completed}/{len(tasks)} actions={len(actions)} "
                        f"elapsed_sec={time.time() - started:.1f}",
                        flush=True,
                    )

    episodes.sort(key=lambda value: (value["uuid"], int(value["episode_index"])))
    def segment_sort_key(value: Any) -> tuple[int, Any]:
        try:
            return (0, int(value))
        except (TypeError, ValueError):
            return (1, str(value))

    actions.sort(
        key=lambda value: (
            value["uuid"],
            int(EPISODE_PATTERN.match(value["episode"]).group("index")),
            segment_sort_key(value["segment_id"]),
            int(value["action_index"]),
        )
    )
    elapsed = time.time() - started
    label_rows = summarize_action_labels(actions)
    summary = summarize_audit(
        args.root,
        episodes,
        actions,
        args.numeric_mode,
        args.min_frame_thresholds,
        elapsed,
    )
    summary["selection"] = {
        "all_discovered_episodes": len(all_episodes),
        "selected_episodes": len(selected),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "limit": args.limit,
        "workers": args.workers,
    }
    _write_csv_atomic(outputs["episodes"], episodes, EPISODE_FIELDS)
    _write_csv_atomic(outputs["actions"], actions, ACTION_FIELDS)
    label_fields = tuple(label_rows[0].keys()) if label_rows else ("label",)
    _write_csv_atomic(outputs["labels"], label_rows, label_fields)
    _write_json_atomic(outputs["summary"], summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(
        "outputs=" + ",".join(str(path) for path in outputs.values()),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
