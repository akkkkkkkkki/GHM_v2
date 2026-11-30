#!/usr/bin/env python3
"""Build reconstruction-only HOT3D-v3 HDF5 windows from full recordings.

This is the geometry/index stage of the pipeline.  It uses official HOT3D
camera calibration, converts fisheye frames to lazy pinhole-frame URIs, applies
the clockwise 90-degree image convention (and the matching camera-coordinate
and intrinsic transforms), and writes exact 120-frame main packages.

Images are not copied by default.  ``script/construct_dict.py`` can consume the
stored VRS URIs directly to build matching YOLO and GT-aug HaMeR sidecars.  DA3
can therefore be attached in a later, resumable stage without first consuming
tens of gigabytes for an intermediate PNG cache.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import torch
from manotorch.manolayer import ManoLayer
from scipy.spatial.transform import Rotation
import smplx


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hot3d_v3_io import (  # noqa: E402
    AriaVrsSequenceReader,
    Hot3DVrsFrameSpec,
    make_hot3d_vrs_uri,
)


DEFAULT_RAW_ROOT = Path("/inspire/dataset/hot3d/v3/hot3d/dataset")
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_raw"
)
DEFAULT_MANO_ROOT = ROOT_DIR / "assets/mano_v1_2"
DEFAULT_MASK_NAMES = (
    "mask_qa_pass.csv",
    "mask_good_exposure.csv",
    "mask_hand_visible.csv",
    "mask_hand_pose_available.csv",
    "mask_headset_pose_available.csv",
)
SIDE_NAMES = ("left", "right")
R_ROTATED_CAMERA_FROM_ORIGINAL_CAMERA = np.asarray(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float32,
)
TIP_JOINT_IDS = (4, 8, 12, 16, 20)
TIP_VERTEX_IDS = (744, 320, 443, 554, 671)


@dataclass(frozen=True)
class RecordingSpec:
    name: str
    path: Path
    headset: str
    stream_id: str


@dataclass(frozen=True)
class WindowSpec:
    seq_idx: int
    recording: str
    recording_path: str
    headset: str
    stream_id: str
    recording_window_index: int
    run_index: int
    run_length: int
    window_start_in_run: int
    raw_frame_start: int
    raw_frame_end: int
    timestamps_ns: tuple[int, ...]
    raw_frame_ids: tuple[int, ...]

    @property
    def join_key(self) -> str:
        return str(self.seq_idx)

    @property
    def output_name(self) -> str:
        return f"seq_{self.seq_idx:06d}.h5"


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"Cannot JSON encode {type(value)!r}")


def discover_recordings(raw_root: Path, headset: str) -> list[RecordingSpec]:
    if not raw_root.is_dir():
        raise FileNotFoundError(f"HOT3D dataset root not found: {raw_root}")
    wanted = str(headset).lower()
    recordings: list[RecordingSpec] = []
    for path in sorted(raw_root.glob("P*_*")):
        metadata_path = path / "metadata.json"
        if not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not bool(metadata.get("have_hand_object_pose_gt", False)):
            continue
        if not (path / "recording.vrs").is_file():
            continue
        device = str(metadata.get("headset", ""))
        normalized = device.lower()
        if wanted != "all" and normalized != wanted:
            continue
        stream_id = "214-1" if normalized == "aria" else "1201-1"
        recordings.append(
            RecordingSpec(
                name=path.name,
                path=path,
                headset=device,
                stream_id=stream_id,
            )
        )
    return recordings


def load_stream_mask(path: Path, stream_id: str) -> dict[int, bool]:
    values: dict[int, bool] = {}
    with path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if str(row["stream_id"]) != str(stream_id):
                continue
            values[int(row["timestamp[ns]"])] = str(row["mask"]) == "True"
    if not values:
        raise ValueError(f"No stream {stream_id} rows in {path}")
    return values


def exact_window_starts(run_length: int, window_size: int, stride: int) -> list[int]:
    """Return exact-length windows and include one overlapping tail window."""
    if run_length < window_size:
        return []
    starts = list(range(0, run_length - window_size + 1, stride))
    tail = run_length - window_size
    if starts[-1] != tail:
        starts.append(tail)
    return sorted(set(starts))


def valid_runs(
    masks: list[dict[int, bool]],
    *,
    max_gap_factor: float = 1.8,
) -> list[list[tuple[int, int]]]:
    """Return contiguous ``(raw_frame_index, timestamp)`` runs."""
    if not masks:
        raise ValueError("At least one mask is required")
    reference_timestamps = sorted(masks[0])
    positive_deltas = np.diff(np.asarray(reference_timestamps, dtype=np.int64))
    positive_deltas = positive_deltas[positive_deltas > 0]
    median_delta = float(np.median(positive_deltas)) if positive_deltas.size else 0.0
    max_gap = median_delta * float(max_gap_factor) if median_delta > 0 else np.inf

    runs: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    previous_timestamp: int | None = None
    for raw_index, timestamp in enumerate(reference_timestamps):
        valid = all(bool(mask.get(timestamp, False)) for mask in masks)
        gap_break = (
            previous_timestamp is not None
            and float(timestamp - previous_timestamp) > max_gap
        )
        if not valid or gap_break:
            if current:
                runs.append(current)
                current = []
        if valid:
            current.append((raw_index, timestamp))
        previous_timestamp = timestamp
    if current:
        runs.append(current)
    return runs


def plan_windows_for_recording(
    recording: RecordingSpec,
    *,
    window_size: int,
    stride: int,
    mask_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    masks = [
        load_stream_mask(recording.path / "masks" / name, recording.stream_id)
        for name in mask_names
    ]
    planned: list[dict[str, Any]] = []
    recording_window_index = 0
    for run_index, run in enumerate(valid_runs(masks)):
        for start in exact_window_starts(len(run), window_size, stride):
            frames = run[start : start + window_size]
            planned.append(
                {
                    "recording": recording,
                    "recording_window_index": recording_window_index,
                    "run_index": run_index,
                    "run_length": len(run),
                    "window_start_in_run": start,
                    "raw_frame_start": frames[0][0],
                    "raw_frame_end": frames[-1][0],
                    "timestamps_ns": tuple(frame[1] for frame in frames),
                    "raw_frame_ids": tuple(frame[0] for frame in frames),
                }
            )
            recording_window_index += 1
    return planned


def plan_all_windows(
    recordings: list[RecordingSpec],
    *,
    window_size: int,
    stride: int,
    mask_names: tuple[str, ...],
    limit_windows: int | None,
) -> list[WindowSpec]:
    windows: list[WindowSpec] = []
    for recording in recordings:
        for item in plan_windows_for_recording(
            recording,
            window_size=window_size,
            stride=stride,
            mask_names=mask_names,
        ):
            rec = item.pop("recording")
            windows.append(
                WindowSpec(
                    seq_idx=len(windows),
                    recording=rec.name,
                    recording_path=str(rec.path.resolve()),
                    headset=rec.headset,
                    stream_id=rec.stream_id,
                    **item,
                )
            )
            if limit_windows is not None and len(windows) >= limit_windows:
                return windows
    return windows


def quaternion_wxyz_to_matrix(values: Iterable[float]) -> np.ndarray:
    q = np.asarray(list(values), dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"Expected quaternion_wxyz shape (4,), got {q.shape}")
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix().astype(np.float32)


def pose_matrix(translation: Iterable[float], quaternion_wxyz: Iterable[float]) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = quaternion_wxyz_to_matrix(quaternion_wxyz)
    matrix[:3, 3] = np.asarray(list(translation), dtype=np.float32)
    return matrix


def load_headset_poses(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    poses: dict[int, np.ndarray] = {}
    with path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            timestamp = int(row["timestamp[ns]"])
            if timestamp not in wanted:
                continue
            poses[timestamp] = pose_matrix(
                [row["t_wo_x[m]"], row["t_wo_y[m]"], row["t_wo_z[m]"]],
                [row["q_wo_w"], row["q_wo_x"], row["q_wo_y"], row["q_wo_z"]],
            )
    missing = wanted.difference(poses)
    if missing:
        raise KeyError(f"{path}: missing {len(missing)} selected headset poses")
    return poses


def load_mano_rows(path: Path, wanted: set[int]) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            timestamp = int(item["timestamp_ns"])
            if timestamp in wanted:
                rows[timestamp] = item.get("hand_poses", {})
    missing = wanted.difference(rows)
    if missing:
        raise KeyError(f"{path}: missing {len(missing)} selected MANO rows")
    return rows


def load_hand_visibility(
    path: Path,
    stream_id: str,
    wanted: set[int],
) -> dict[int, np.ndarray]:
    result = {timestamp: np.zeros(2, dtype=np.bool_) for timestamp in wanted}
    with path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            timestamp = int(row["timestamp[ns]"])
            if timestamp not in wanted or row["stream_id"] != stream_id:
                continue
            hand_index = int(row["hand_index"])
            if hand_index not in (0, 1):
                continue
            try:
                visibility = float(row["visibility_ratio[%]"])
                coordinates = [
                    float(row[name])
                    for name in (
                        "x_min[pixel]",
                        "x_max[pixel]",
                        "y_min[pixel]",
                        "y_max[pixel]",
                    )
                ]
                present = visibility > 0.0 and bool(np.isfinite(coordinates).all())
            except (TypeError, ValueError):
                present = False
            result[timestamp][hand_index] = present
    return result


def canonical_joints(joints: torch.Tensor, verts: torch.Tensor) -> torch.Tensor:
    output = joints.clone()
    output[..., list(TIP_JOINT_IDS), :] = verts[..., list(TIP_VERTEX_IDS), :]
    return output


class ManoParameterConverter:
    """Convert official HOT3D PCA MANO into the current legacy package basis."""

    def __init__(self, mano_root: Path) -> None:
        import copy

        model_dir = mano_root / "models"
        self.smplx_layers = {
            "left": smplx.create(
                str(model_dir / "MANO_LEFT.pkl"),
                "mano",
                use_pca=True,
                is_rhand=False,
                num_pca_comps=15,
            ),
            "right": smplx.create(
                str(model_dir / "MANO_RIGHT.pkl"),
                "mano",
                use_pca=True,
                is_rhand=True,
                num_pca_comps=15,
            ),
        }
        self.package_layers = {
            side: ManoLayer(
                mano_assets_root=str(mano_root),
                side=side,
                use_pca=False,
                flat_hand_mean=True,
            ).eval()
            for side in SIDE_NAMES
        }
        self.corrected_left = copy.deepcopy(self.package_layers["left"])
        with torch.no_grad():
            self.corrected_left.th_shapedirs[:, 0, :] *= -1
        legacy_dirs = (
            self.package_layers["left"].th_shapedirs.detach().cpu().numpy().reshape(-1, 10)
        )
        corrected_dirs = (
            self.corrected_left.th_shapedirs.detach().cpu().numpy().reshape(-1, 10)
        )
        self.left_beta_map = np.linalg.lstsq(
            legacy_dirs,
            corrected_dirs,
            rcond=None,
        )[0].astype(np.float32)

    def expand_pose(self, side: str, pca: Iterable[float]) -> np.ndarray:
        values = np.asarray(list(pca), dtype=np.float32).reshape(-1)
        if values.shape != (15,):
            raise ValueError(f"Expected HOT3D PCA-15 for {side}, got {values.shape}")
        layer = self.smplx_layers[side]
        components = layer.hand_components[:15].detach().cpu().numpy()
        mean = layer.hand_mean.detach().cpu().numpy()
        return (mean + components.T @ values).astype(np.float32)

    def _geometry(
        self,
        layer: ManoLayer,
        global_orient: np.ndarray,
        pose: np.ndarray,
        beta: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        verts, joints = self._geometry_batch(
            layer,
            np.asarray(global_orient, dtype=np.float32)[None],
            np.asarray(pose, dtype=np.float32)[None],
            np.asarray(beta, dtype=np.float32)[None],
        )
        return verts[0], joints[0]

    def _geometry_batch(
        self,
        layer: ManoLayer,
        global_orient: np.ndarray,
        pose: np.ndarray,
        beta: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        theta = torch.from_numpy(
            np.concatenate([global_orient, pose], axis=-1)
        ).float()
        shape = torch.from_numpy(beta).float()
        with torch.no_grad():
            output = layer(theta, shape)
            joints = canonical_joints(output.joints, output.verts)
        return (
            output.verts.cpu().numpy().astype(np.float32),
            joints.cpu().numpy().astype(np.float32),
        )

    def convert_many(
        self,
        side: str,
        hands: list[dict[str, Any]],
        T_w2c: np.ndarray,
        *,
        chunk_size: int = 512,
    ) -> dict[str, np.ndarray]:
        """Vectorized equivalent of :meth:`convert` for one hand side."""
        if not hands:
            raise ValueError("convert_many needs at least one hand")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        T_w2c = np.asarray(T_w2c, dtype=np.float32)
        if T_w2c.shape != (len(hands), 4, 4):
            raise ValueError(
                f"Expected T_w2c shape {(len(hands), 4, 4)}, got {T_w2c.shape}"
            )

        pose = np.stack([self.expand_pose(side, hand["pose"]) for hand in hands])
        quaternion_wxyz = np.asarray(
            [hand["wrist_xform"]["q_wxyz"] for hand in hands],
            dtype=np.float64,
        )
        if quaternion_wxyz.shape != (len(hands), 4):
            raise ValueError(
                f"Expected quaternion_wxyz shape {(len(hands), 4)}, "
                f"got {quaternion_wxyz.shape}"
            )
        R_world = Rotation.from_quat(quaternion_wxyz[:, [1, 2, 3, 0]]).as_matrix()
        R_world = R_world.astype(np.float32)
        global_orient_w = Rotation.from_matrix(R_world).as_rotvec().astype(np.float32)
        source_transl_w = np.asarray(
            [hand["wrist_xform"]["t_xyz"] for hand in hands],
            dtype=np.float32,
        )
        original_beta = np.asarray([hand["betas"] for hand in hands], dtype=np.float32)
        if source_transl_w.shape != (len(hands), 3):
            raise ValueError(
                f"Expected wrist translation shape {(len(hands), 3)}, "
                f"got {source_transl_w.shape}"
            )
        if original_beta.shape != (len(hands), 10):
            raise ValueError(
                f"Expected HOT3D beta shape {(len(hands), 10)}, got {original_beta.shape}"
            )

        if side == "left":
            target_layer = self.corrected_left
            package_beta = np.einsum(
                "ij,fj->fi", self.left_beta_map, original_beta
            ).astype(np.float32)
        else:
            target_layer = self.package_layers[side]
            package_beta = original_beta.copy()
        package_layer = self.package_layers[side]

        output_chunks: dict[str, list[np.ndarray]] = defaultdict(list)
        for start in range(0, len(hands), chunk_size):
            end = min(start + chunk_size, len(hands))
            sl = slice(start, end)
            _target_verts_w0, target_joints_w0 = self._geometry_batch(
                target_layer,
                global_orient_w[sl],
                pose[sl],
                original_beta[sl],
            )
            _package_verts_w0, package_joints_w0 = self._geometry_batch(
                package_layer,
                global_orient_w[sl],
                pose[sl],
                package_beta[sl],
            )
            desired_wrist_w = target_joints_w0[:, 0] + source_transl_w[sl]
            package_transl_w = desired_wrist_w - package_joints_w0[:, 0]

            R_w2c = T_w2c[sl, :3, :3]
            t_w2c = T_w2c[sl, :3, 3]
            R_camera = np.einsum("fij,fjk->fik", R_w2c, R_world[sl])
            global_orient_c = Rotation.from_matrix(R_camera).as_rotvec().astype(
                np.float32
            )
            package_verts_c0, package_joints_c0 = self._geometry_batch(
                package_layer,
                global_orient_c,
                pose[sl],
                package_beta[sl],
            )
            desired_wrist_c = np.einsum(
                "fij,fj->fi", R_w2c, desired_wrist_w
            ) + t_w2c
            package_transl_c = desired_wrist_c - package_joints_c0[:, 0]
            output_chunks["pose"].append(pose[sl])
            output_chunks["shape"].append(package_beta[sl])
            output_chunks["official_shape"].append(original_beta[sl])
            output_chunks["global_orient_w"].append(global_orient_w[sl])
            output_chunks["transl_w"].append(package_transl_w.astype(np.float32))
            output_chunks["global_orient_c"].append(global_orient_c)
            output_chunks["transl_c"].append(package_transl_c.astype(np.float32))
            output_chunks["verts_c"].append(
                package_verts_c0 + package_transl_c[:, None]
            )
            output_chunks["joints_c"].append(
                package_joints_c0 + package_transl_c[:, None]
            )
        return {
            key: np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
            for key, chunks in output_chunks.items()
        }

    def convert(
        self,
        side: str,
        hand: dict[str, Any],
        T_w2c: np.ndarray,
    ) -> dict[str, np.ndarray]:
        pose = self.expand_pose(side, hand["pose"])
        wrist = hand["wrist_xform"]
        R_world = quaternion_wxyz_to_matrix(wrist["q_wxyz"])
        global_orient_w = Rotation.from_matrix(R_world).as_rotvec().astype(np.float32)
        source_transl_w = np.asarray(wrist["t_xyz"], dtype=np.float32)
        original_beta = np.asarray(hand["betas"], dtype=np.float32)
        if original_beta.shape != (10,):
            raise ValueError(f"Expected HOT3D beta-10 for {side}, got {original_beta.shape}")

        if side == "left":
            target_layer = self.corrected_left
            package_beta = (self.left_beta_map @ original_beta).astype(np.float32)
        else:
            target_layer = self.package_layers[side]
            package_beta = original_beta
        package_layer = self.package_layers[side]

        _target_verts_w0, target_joints_w0 = self._geometry(
            target_layer,
            global_orient_w,
            pose,
            original_beta,
        )
        _package_verts_w0, package_joints_w0 = self._geometry(
            package_layer,
            global_orient_w,
            pose,
            package_beta,
        )
        desired_wrist_w = target_joints_w0[0] + source_transl_w
        package_transl_w = desired_wrist_w - package_joints_w0[0]

        R_w2c = T_w2c[:3, :3]
        t_w2c = T_w2c[:3, 3]
        R_camera = R_w2c @ R_world
        global_orient_c = Rotation.from_matrix(R_camera).as_rotvec().astype(np.float32)
        _package_verts_c0, package_joints_c0 = self._geometry(
            package_layer,
            global_orient_c,
            pose,
            package_beta,
        )
        desired_wrist_c = R_w2c @ desired_wrist_w + t_w2c
        package_transl_c = desired_wrist_c - package_joints_c0[0]
        verts_c, joints_c = self._geometry(
            package_layer,
            global_orient_c,
            pose,
            package_beta,
        )
        verts_c += package_transl_c
        joints_c += package_transl_c
        return {
            "pose": pose,
            "shape": package_beta,
            "official_shape": original_beta,
            "global_orient_w": global_orient_w,
            "transl_w": package_transl_w.astype(np.float32),
            "global_orient_c": global_orient_c,
            "transl_c": package_transl_c.astype(np.float32),
            "verts_c": verts_c,
            "joints_c": joints_c,
        }


def project_points(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    projected = np.einsum("ij,kj->ki", K, points)
    return (projected[:, :2] / np.clip(projected[:, 2:3], 1e-8, None)).astype(np.float32)


def tight_square_bbox(kp2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    minimum = kp2d.min(axis=0)
    maximum = kp2d.max(axis=0)
    center = (minimum + maximum) * 0.5
    side = float(np.max(maximum - minimum))
    tight = np.asarray([center[0], center[1], side], dtype=np.float32)
    model = tight.copy()
    model[2] *= np.float32(1.5)
    return tight, model


def bbox_intersects_image(bbox: np.ndarray, width: int, height: int) -> bool:
    cx, cy, side = [float(v) for v in bbox]
    half = side * 0.5
    return side > 0 and cx + half >= 0 and cy + half >= 0 and cx - half < width and cy - half < height


def normalize_T_w2c(T_w2c: np.ndarray) -> np.ndarray:
    T_c2w = np.linalg.inv(T_w2c)
    R0 = T_c2w[0, :3, :3]
    t0 = T_c2w[0, :3, 3]
    normalized_c2w = np.repeat(np.eye(4, dtype=np.float32)[None], len(T_w2c), axis=0)
    normalized_c2w[:, :3, :3] = np.einsum("ij,fjk->fik", R0.T, T_c2w[:, :3, :3])
    normalized_c2w[:, :3, 3] = np.einsum(
        "ij,fj->fi",
        R0.T,
        T_c2w[:, :3, 3] - t0,
    )
    return np.linalg.inv(normalized_c2w).astype(np.float32)


def camera_motion(T_w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    relative = np.einsum(
        "fij,fkj->fik",
        T_w2c[1:, :3, :3],
        T_w2c[:-1, :3, :3],
    )
    angular = relative[:, :2, :].reshape(-1, 6).astype(np.float32)
    translation = np.diff(T_w2c[:, :3, 3], axis=0).astype(np.float32)
    return (
        np.concatenate([angular, angular[-1:]], axis=0),
        np.concatenate([translation, translation[-1:]], axis=0),
    )


def camera_to_gravity_rotation(
    R_w2c: np.ndarray,
    gravity_world: np.ndarray,
) -> np.ndarray:
    gravity_camera = np.einsum("fij,j->fi", R_w2c, gravity_world)
    camera_z = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    axis_x = np.cross(gravity_camera, camera_z[None])
    norm = np.linalg.norm(axis_x, axis=-1, keepdims=True)
    axis_x = axis_x / np.clip(norm, 1e-5, None)
    axis_x[norm[:, 0] < 1e-5] = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    axis_z = np.cross(axis_x, gravity_camera)
    R_gv2c = np.stack([axis_x, gravity_camera, axis_z], axis=-1)
    return np.swapaxes(R_gv2c, -1, -2).astype(np.float32)


def _array_group(
    handle: h5py.File,
    name: str,
    values: dict[str, np.ndarray],
    compression: str | None,
) -> None:
    group = handle.create_group(name)
    for key, value in values.items():
        group.create_dataset(key, data=value, compression=compression)


def write_main_h5(
    output_path: Path,
    payload: dict[str, Any],
    *,
    overwrite: bool,
    compression: str | None,
) -> str:
    if output_path.exists() and not overwrite:
        with h5py.File(output_path, "r") as existing:
            if (
                str(existing.attrs.get("join_key", "")) == str(payload["join_key"])
                and int(existing.attrs.get("length", -1)) == int(payload["length"])
                and str(existing.attrs.get("status", "")) == "complete"
            ):
                return "resumed"
        raise FileExistsError(f"Refusing to overwrite incomplete/mismatched {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    try:
        with h5py.File(temporary, "w", libver="latest") as handle:
            for key, value in payload["attrs"].items():
                handle.attrs[key] = value
            handle.attrs["status"] = "writing"
            handle.attrs["join_key"] = payload["join_key"]
            handle.attrs["length"] = payload["length"]

            static_names = {"K_fullimg", "gravity_vec", "first_img"}
            for name in (
                "K_fullimg",
                "gravity_vec",
                "R_c2gv",
                "T_w2c",
                "T_w2c_raw",
                "cam_angvel",
                "cam_tvel",
                "bbx_tight_xys",
                "bbx_xys",
                "kp2d",
                "first_img",
            ):
                if name not in payload:
                    continue
                handle.create_dataset(
                    name,
                    data=payload[name],
                    compression=None if name in static_names else compression,
                )

            handle.create_dataset(
                "image_paths",
                data=np.asarray(payload["image_paths"], dtype=object),
                dtype=h5py.string_dtype(encoding="utf-8"),
                compression=compression,
            )
            _array_group(handle, "mano_params_c", payload["mano_params_c"], compression)
            _array_group(handle, "mano_params_w", payload["mano_params_w"], compression)
            mask = handle.create_group("mask")
            for key, value in payload["mask"].items():
                if isinstance(value, np.ndarray):
                    mask.create_dataset(key, data=value, compression=compression)
                else:
                    mask.attrs[key] = value
            meta = handle.create_group("meta")
            for key, value in payload["meta_attrs"].items():
                meta.attrs[key] = value
            for key, value in payload["meta_arrays"].items():
                meta.create_dataset(key, data=value, compression=compression)
            handle.attrs["status"] = "complete"
            handle.flush()
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return "saved"


def build_recording_payloads(
    recording: RecordingSpec,
    windows: list[WindowSpec],
    *,
    converter: ManoParameterConverter,
    calibration_mode: str,
    rotate_cw: bool,
    include_first_img: bool,
) -> Iterable[tuple[WindowSpec, dict[str, Any]]]:
    if recording.headset.lower() != "aria":
        raise NotImplementedError(
            "Main-package generation currently supports Aria RGB recordings only. "
            "Quest3 needs an explicit left/right monochrome stream policy."
        )
    wanted = {timestamp for window in windows for timestamp in window.timestamps_ns}
    mano_rows = load_mano_rows(
        recording.path / "mano_hand_pose_trajectory.jsonl",
        wanted,
    )
    headset_poses = load_headset_poses(
        recording.path / "headset_trajectory.csv",
        wanted,
    )
    hand_visibility = load_hand_visibility(
        recording.path / "box2d_hands.csv",
        recording.stream_id,
        wanted,
    )
    reader = AriaVrsSequenceReader(
        recording.path / "recording.vrs",
        calibration=calibration_mode,
    )
    reference_timestamp = min(wanted)
    _T_device_camera, K, image_size, target_focal = reader.camera_geometry(
        reference_timestamp,
        recording.stream_id,
        target_focal=None,
        rotate_cw=rotate_cw,
    )
    width, height = image_size
    gravity = np.asarray([0.0, -1.0, 0.0], dtype=np.float32)
    camera_cache: dict[int, np.ndarray] = {}
    hand_cache: dict[tuple[int, int], dict[str, np.ndarray] | None] = {}

    def T_w2c_at(timestamp: int) -> np.ndarray:
        cached = camera_cache.get(timestamp)
        if cached is not None:
            return cached
        T_device_camera, _K, _size, _focal = reader.camera_geometry(
            timestamp,
            recording.stream_id,
            target_focal=target_focal,
            rotate_cw=rotate_cw,
        )
        T_world_camera = headset_poses[timestamp] @ T_device_camera
        T_w2c = np.linalg.inv(T_world_camera).astype(np.float32)
        if rotate_cw:
            rotation4 = np.eye(4, dtype=np.float32)
            rotation4[:3, :3] = R_ROTATED_CAMERA_FROM_ORIGINAL_CAMERA
            T_w2c = rotation4 @ T_w2c
        camera_cache[timestamp] = T_w2c
        return T_w2c

    for side_index, side in enumerate(SIDE_NAMES):
        side_timestamps: list[int] = []
        side_hands: list[dict[str, Any]] = []
        for timestamp in sorted(wanted):
            raw = mano_rows[timestamp].get(str(side_index))
            if isinstance(raw, dict):
                side_timestamps.append(timestamp)
                side_hands.append(raw)
            else:
                hand_cache[(timestamp, side_index)] = None
        if not side_hands:
            continue
        try:
            converted_batch = converter.convert_many(
                side,
                side_hands,
                np.stack([T_w2c_at(timestamp) for timestamp in side_timestamps]),
            )
        except (KeyError, TypeError, ValueError):
            # Preserve per-frame fault isolation for an unexpected malformed row.
            for timestamp, raw in zip(side_timestamps, side_hands):
                try:
                    hand_cache[(timestamp, side_index)] = converter.convert(
                        side,
                        raw,
                        T_w2c_at(timestamp),
                    )
                except (KeyError, TypeError, ValueError):
                    hand_cache[(timestamp, side_index)] = None
        else:
            for batch_index, timestamp in enumerate(side_timestamps):
                hand_cache[(timestamp, side_index)] = {
                    key: value[batch_index] for key, value in converted_batch.items()
                }

    for window in windows:
        length = len(window.timestamps_ns)
        if length != 120:
            raise ValueError(f"Expected an exact 120-frame window, got {length}")
        T_w2c_raw = np.stack([T_w2c_at(ts) for ts in window.timestamps_ns])
        T_w2c = normalize_T_w2c(T_w2c_raw)
        mano_c = {
            "pose": np.zeros((length, 2, 45), dtype=np.float32),
            "shape": np.zeros((length, 2, 10), dtype=np.float32),
            "global_orient": np.zeros((length, 2, 3), dtype=np.float32),
            "transl": np.zeros((length, 2, 3), dtype=np.float32),
        }
        mano_w = {key: np.zeros_like(value) for key, value in mano_c.items()}
        official_shape = np.zeros((length, 2, 10), dtype=np.float32)
        kp2d = np.zeros((length, 2, 21, 2), dtype=np.float32)
        bbx_tight = np.zeros((length, 2, 3), dtype=np.float32)
        bbx_model = np.zeros((length, 2, 3), dtype=np.float32)
        hand_valid = np.zeros((length, 2), dtype=np.bool_)
        bbox_valid = np.zeros((length, 2), dtype=np.bool_)

        for frame_index, timestamp in enumerate(window.timestamps_ns):
            for side_index in range(2):
                converted = hand_cache.get((timestamp, side_index))
                if converted is None:
                    continue
                joints_c = converted["joints_c"]
                if not np.isfinite(joints_c).all():
                    continue
                hand_valid[frame_index, side_index] = True
                for target, suffix in ((mano_c, "c"), (mano_w, "w")):
                    target["pose"][frame_index, side_index] = converted["pose"]
                    target["shape"][frame_index, side_index] = converted["shape"]
                    target["global_orient"][frame_index, side_index] = converted[
                        f"global_orient_{suffix}"
                    ]
                    target["transl"][frame_index, side_index] = converted[f"transl_{suffix}"]
                official_shape[frame_index, side_index] = converted["official_shape"]
                if float(joints_c[:, 2].min()) <= 1e-6:
                    continue
                projected = project_points(joints_c, K)
                if not np.isfinite(projected).all():
                    continue
                tight, model = tight_square_bbox(projected)
                bbox_is_valid = bool(
                    hand_visibility[timestamp][side_index]
                    and bbox_intersects_image(model, width, height)
                )
                if not bbox_is_valid:
                    # Keep MANO/hand validity, but masked visual-coordinate
                    # slots must remain zero. Model preprocessing computes
                    # bbox-derived features before applying has_bbx_mask.
                    continue
                kp2d[frame_index, side_index] = projected
                bbx_tight[frame_index, side_index] = tight
                bbx_model[frame_index, side_index] = model
                bbox_valid[frame_index, side_index] = True

        cam_angvel, cam_tvel = camera_motion(T_w2c)
        image_paths = [
            make_hot3d_vrs_uri(
                Hot3DVrsFrameSpec(
                    vrs_path=recording.path / "recording.vrs",
                    timestamp_ns=timestamp,
                    stream_id=recording.stream_id,
                    calibration=calibration_mode,
                    focal=target_focal,
                    rotate_cw=rotate_cw,
                )
            )
            for timestamp in window.timestamps_ns
        ]
        payload: dict[str, Any] = {
            "join_key": window.join_key,
            "length": length,
            "attrs": {
                "dataset_id": "hot3d",
                "dataset_schema_version": "genhand_ego_v6",
                "split": "train",
                "train_task": "reconstruction",
                "has_text": False,
                "contains_f_imgseq": False,
                "contains_imgseq": False,
                "contains_first_img": bool(include_first_img),
                "contains_xyzmap": False,
                "scene_pending_da3": True,
                "image_path_format": "hot3d_vrs_uri_v1",
                "image_width": int(width),
                "image_height": int(height),
                "camera_projection": "linear_pinhole",
                "camera_calibration_mode": calibration_mode,
                "image_rotation": "cw90" if rotate_cw else "none",
                "bbox_coordinate_space": "full_image_pixels",
                "bbox_source": "kp2d_all_21_joints_amodal",
                "bbox_schema_version": "gt_mano21_square_v1",
                "bbox_tight_expansion": 1.0,
                "bbox_model_expansion": 1.5,
                "hot3d_left_beta_schema": "corrected_to_legacy_linear_v1",
            },
            "K_fullimg": K,
            "gravity_vec": gravity,
            "R_c2gv": camera_to_gravity_rotation(T_w2c_raw[:, :3, :3], gravity),
            "T_w2c": T_w2c,
            "T_w2c_raw": T_w2c_raw,
            "cam_angvel": cam_angvel,
            "cam_tvel": cam_tvel,
            "bbx_tight_xys": bbx_tight,
            "bbx_xys": bbx_model,
            "kp2d": kp2d,
            "image_paths": image_paths,
            "mano_params_c": mano_c,
            "mano_params_w": mano_w,
            "mask": {
                "valid": True,
                "has_text": False,
                "bbx_xys": True,
                "spv_incam_only": False,
                "hand_valid_mask": hand_valid,
                "has_bbx_mask": bbox_valid,
                "has_img_mask": np.ones(length, dtype=np.bool_),
            },
            "meta_attrs": {
                "dataset_id": "hot3d",
                "seq_idx": int(window.seq_idx),
                "sequence_id": window.recording,
                "recording_name": window.recording,
                "length": length,
                "handside": "both",
                "is_ego": True,
                "headset": window.headset,
                "stream_id": window.stream_id,
                "source_vrs": str((recording.path / "recording.vrs").resolve()),
                "recording_window_index": int(window.recording_window_index),
                "run_index": int(window.run_index),
                "run_length": int(window.run_length),
                "window_start_in_run": int(window.window_start_in_run),
                "raw_frame_start": int(window.raw_frame_start),
                "raw_frame_end": int(window.raw_frame_end),
                "calibration_focal": float(target_focal),
            },
            "meta_arrays": {
                "raw_frame_ids": np.asarray(window.raw_frame_ids, dtype=np.int64),
                "raw_timestamp_ns": np.asarray(window.timestamps_ns, dtype=np.int64),
                "official_mano_shape": official_shape,
            },
        }
        if include_first_img:
            first_image = reader.read_rgb(
                window.timestamps_ns[0],
                recording.stream_id,
                target_focal=target_focal,
                rotate_cw=rotate_cw,
            )
            if first_image is None:
                raise FileNotFoundError(f"Failed to decode first image for {window.output_name}")
            payload["first_img"] = first_image
        yield window, payload


def write_inventory(
    output_root: Path,
    recordings: list[RecordingSpec],
    windows: list[WindowSpec],
    args: argparse.Namespace,
) -> tuple[Path, Path]:
    manifest_dir = output_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "hot3d_v3_reconstruction_windows.jsonl"
    temporary = manifest_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for window in windows:
            stream.write(json.dumps(asdict(window), default=_json_default, sort_keys=True) + "\n")
    os.replace(temporary, manifest_path)

    summary = {
        "raw_root": str(args.raw_root.resolve()),
        "output_root": str(output_root.resolve()),
        "headset": args.headset,
        "recordings": len(recordings),
        "windows": len(windows),
        "frames_with_tail_overlap": len(windows) * args.window_size,
        "window_size": args.window_size,
        "stride": args.stride,
        "required_masks": list(args.required_masks),
        "calibration_mode": args.calibration_mode,
        "rotate_cw": bool(not args.no_rotate_cw),
        "include_first_img": bool(args.include_first_img),
        "headset_counts": dict(Counter(window.headset for window in windows)),
    }
    summary_path = manifest_dir / "hot3d_v3_reconstruction_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path, summary_path


def available_bytes(path: Path) -> int:
    probe = path
    while not probe.exists():
        if probe.parent == probe:
            raise FileNotFoundError(f"Cannot resolve a filesystem for {path}")
        probe = probe.parent
    return int(shutil.disk_usage(probe).free)


def ensure_space(output_root: Path, selected_windows: int, reserve_gb: float, include_first_img: bool) -> None:
    # Geometry-only packages are normally 0.2--0.5 MB.  Keep a conservative
    # bound and include an uncompressed 1408^2 RGB image only when requested.
    estimated_per_window = 750_000 + (6_000_000 if include_first_img else 0)
    estimate = int(selected_windows * estimated_per_window)
    free = available_bytes(output_root)
    reserve = int(float(reserve_gb) * (1024**3))
    if free - estimate < reserve:
        raise RuntimeError(
            f"Refusing to start: free={free / 1024**3:.2f} GiB, estimated main-H5 "
            f"write={estimate / 1024**3:.2f} GiB, requested reserve={reserve_gb:.2f} GiB"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--headset", choices=("aria", "quest3", "all"), default="aria")
    parser.add_argument("--window-size", type=int, default=120)
    parser.add_argument("--stride", type=int, default=120)
    parser.add_argument("--calibration-mode", choices=("online", "factory"), default="online")
    parser.add_argument("--no-rotate-cw", action="store_true")
    parser.add_argument("--include-first-img", action="store_true")
    parser.add_argument("--required-mask", action="append", dest="required_masks")
    parser.add_argument("--limit-recordings", type=int, default=None)
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--compression", choices=("none", "lzf", "gzip"), default="lzf")
    parser.add_argument("--reserve-free-gb", type=float, default=5.0)
    parser.add_argument("--apply", action="store_true", help="Write main HDF5 packages.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.window_size != 120:
        raise ValueError("This reconstruction package contract requires --window-size 120")
    if args.stride <= 0:
        raise ValueError("--stride must be positive")
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("--shard-id must be in [0, --num-shards)")
    if args.reserve_free_gb < 0:
        raise ValueError("--reserve-free-gb must be non-negative")
    args.required_masks = tuple(args.required_masks or DEFAULT_MASK_NAMES)
    return args


def main() -> None:
    args = parse_args()
    raw_root = args.raw_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    recordings = discover_recordings(raw_root, args.headset)
    if args.limit_recordings is not None:
        recordings = recordings[: max(0, args.limit_recordings)]
    if not recordings:
        raise RuntimeError("No GT HOT3D recordings matched the requested inventory")
    windows = plan_all_windows(
        recordings,
        window_size=args.window_size,
        stride=args.stride,
        mask_names=args.required_masks,
        limit_windows=args.limit_windows,
    )
    if not windows:
        raise RuntimeError("No exact 120-frame valid windows were found")
    manifest_path, summary_path = write_inventory(output_root, recordings, windows, args)
    selected = [window for window in windows if window.seq_idx % args.num_shards == args.shard_id]
    print(
        f"inventory recordings={len(recordings)} windows={len(windows)} "
        f"selected_shard={len(selected)} headset={args.headset}",
        flush=True,
    )
    print(f"manifest={manifest_path} summary={summary_path}", flush=True)
    print(f"free_space={available_bytes(output_root) / 1024**3:.2f} GiB", flush=True)
    if not args.apply:
        print("DRY_RUN inventory complete; pass --apply to write main HDF5 files.", flush=True)
        return
    if any(window.headset.lower() != "aria" for window in selected):
        raise NotImplementedError(
            "Quest3 packaging is intentionally blocked until a mono stream choice is confirmed. "
            "Use --headset aria for the RGB reconstruction pass."
        )
    ensure_space(
        output_root,
        len(selected),
        args.reserve_free_gb,
        args.include_first_img,
    )
    converter = ManoParameterConverter(args.mano_root.expanduser().resolve())
    compression = None if args.compression == "none" else args.compression
    selected_by_recording: dict[str, list[WindowSpec]] = defaultdict(list)
    for window in selected:
        selected_by_recording[window.recording].append(window)
    recording_by_name = {recording.name: recording for recording in recordings}
    output_dir = output_root / "main" / "train"
    progress_path = output_root / "manifests" / f"package_progress_shard{args.shard_id:02d}.jsonl"
    counts: Counter[str] = Counter()
    completed = 0
    for recording_name in sorted(selected_by_recording):
        recording_windows = selected_by_recording[recording_name]
        recording = recording_by_name[recording_name]
        for window, payload in build_recording_payloads(
            recording,
            recording_windows,
            converter=converter,
            calibration_mode=args.calibration_mode,
            rotate_cw=not args.no_rotate_cw,
            include_first_img=args.include_first_img,
        ):
            output_path = output_dir / window.output_name
            status = write_main_h5(
                output_path,
                payload,
                overwrite=args.overwrite,
                compression=compression,
            )
            counts[status] += 1
            completed += 1
            row = {
                "seq_idx": window.seq_idx,
                "recording": recording_name,
                "output": str(output_path),
                "status": status,
                "bytes": output_path.stat().st_size,
                "sha256_timestamps": hashlib.sha256(
                    np.asarray(window.timestamps_ns, dtype=np.int64).tobytes()
                ).hexdigest(),
            }
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
            if completed % 20 == 0 or completed == len(selected):
                print(
                    f"progress={completed}/{len(selected)} status={dict(counts)} "
                    f"free={available_bytes(output_root) / 1024**3:.2f} GiB",
                    flush=True,
                )
    print(f"complete output={output_dir} status={dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
