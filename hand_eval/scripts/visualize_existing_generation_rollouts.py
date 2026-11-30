#!/usr/bin/env python3
"""Render existing generation rollouts as per-frame RGB-aligned MANO meshes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import cv2
import h5py
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import write_browser_compatible_rgb_video
from hand_eval.generation.adapters import DEFAULT_MANO_ASSETS_ROOT, ManifestEntry, ManoDecoder, load_entry, load_manifest
from hand_eval.generation.metrics import (
    _latentact_30step_view,
    _natural_key,
    _resample_numeric,
    _resample_numeric_at_times,
)
from hand_eval.generation.rotations import axis_angle_to_matrix, rotation_6d_to_matrix
from hand_eval.generation.schema import MotionSequence

PRIORITY_CONDITIONS = ("seq_53", "seq_619", "seq_1363", "seq_3804")
COLORS = {
    "ground_truth": (60, 220, 90),
    "genhand": (255, 145, 45),
    "genhand_no_wrist": (255, 145, 45),
    "genhand_oracle_2d_wrist": (185, 105, 255),
    "genhand_0917_step210k": (255, 145, 45),
    "genhand_0912_step310k": (185, 105, 255),
    "genhand_0912_step310k_no_wrist": (185, 105, 255),
    "genhand_0912_step310k_oracle_2d_wrist": (185, 105, 255),
    "genhand_0917_full_big_step170k_no_wrist": (185, 105, 255),
    "guidance_1": (255, 145, 45),
    "guidance_2": (55, 175, 255),
    "latentact": (55, 175, 255),
    "mdm": (185, 105, 255),
}
BG = (18, 22, 30)
OBJECT = (255, 70, 215)


@dataclass(frozen=True)
class Choice:
    rollout_id: str
    dtw_mm: float


@dataclass(frozen=True)
class CameraSequence:
    image_paths: tuple[str, ...]
    fallback_rgb: np.ndarray
    intrinsics: np.ndarray
    c0_to_camera: np.ndarray


@dataclass(frozen=True)
class Geometry:
    joints_c0: np.ndarray
    vertices_c0: np.ndarray
    valid: np.ndarray
    faces: tuple[np.ndarray, np.ndarray]
    object_c0: np.ndarray | None


class FrameReader:
    def __init__(self, fallback_rgb: np.ndarray) -> None:
        self.fallback = fallback_rgb
        self.capture: cv2.VideoCapture | None = None
        self.video_path: str | None = None
        self.last_frame = -1

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
        self.capture = None

    def read(self, uri: str) -> np.ndarray:
        if not uri:
            return self.fallback.copy()
        marker = "#frame="
        if marker not in uri:
            image = cv2.imread(uri, cv2.IMREAD_COLOR)
            return self.fallback.copy() if image is None else image[..., ::-1]
        video_path, frame_text = uri.rsplit(marker, 1)
        frame_number = int(frame_text)
        if self.video_path != video_path:
            self.close()
            self.capture = cv2.VideoCapture(video_path)
            self.video_path = video_path
            self.last_frame = -1
        if self.capture is None or not self.capture.isOpened():
            return self.fallback.copy()
        if frame_number != self.last_frame + 1:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = self.capture.read()
        if not ok:
            return self.fallback.copy()
        self.last_frame = frame_number
        return frame[..., ::-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--methods", nargs="+", default=["genhand", "latentact"])
    parser.add_argument("--method-label", action="append", default=[], metavar="METHOD=LABEL")
    parser.add_argument("--best-of", type=int, default=20)
    parser.add_argument(
        "--shared-rollout-selection-method",
        help=(
            "Select best/median rollout ids from this method and render those "
            "same rollout ids for every method. Useful for paired ablations "
            "whose rollout ids share the same random seeds."
        ),
    )
    parser.add_argument(
        "--resample-frames",
        type=int,
        help=(
            "Full-sequence render length (default: 120). For latentact_30step "
            "reports this must be omitted or equal the report's 30-step window."
        ),
    )
    parser.add_argument(
        "--full-native-sequence",
        action="store_true",
        help=(
            "Render every native prediction frame even when rollout selection "
            "scores come from a shorter evaluation protocol such as latentact_30step."
        ),
    )
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--panel-width", type=int, default=320)
    parser.add_argument("--hand", choices=("right", "left", "both"), default="right")
    parser.add_argument(
        "--mesh-style",
        choices=("shaded", "facets"),
        default="shaded",
        help=(
            "shaded uses a depth-tested solid MANO surface with a silhouette; "
            "facets preserves the legacy filled-triangle overlay"
        ),
    )
    parser.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ASSETS_ROOT)
    parser.add_argument("--mano-device", default="cpu")
    return parser.parse_args()


def torch_load(path: Path) -> Mapping[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected mapping in {path}")
    return value


def array(value: Any, ndim: int) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if result.ndim == ndim + 1 and result.shape[0] == 1:
        result = result[0]
    if result.ndim != ndim:
        raise ValueError(f"Expected {ndim}D array, got {result.shape}")
    return result.astype(np.float64)


def read_camera(path: Path) -> CameraSequence:
    with h5py.File(path, "r") as handle:
        fallback = np.asarray(handle["first_img"], dtype=np.uint8)
        if str(handle.attrs.get("first_img_color_space", "RGB")).upper() == "BGR":
            fallback = fallback[..., ::-1]
        K = np.asarray(handle["K_fullimg"], dtype=np.float64)
        if "image_paths" in handle:
            paths = tuple(item.decode() if isinstance(item, bytes) else str(item) for item in handle["image_paths"][:])
        else:
            paths = tuple("" for _ in range(len(handle["mano_params_c/pose"])))
        if "T_w2c_raw" in handle:
            transforms = np.asarray(handle["T_w2c_raw"], dtype=np.float64)
        else:
            transforms = np.broadcast_to(np.eye(4), (len(paths), 4, 4)).copy()
    c0_to_camera = transforms @ np.linalg.inv(transforms[0])
    return CameraSequence(paths, fallback, K, c0_to_camera)


def local_geometry(decoder: ManoDecoder, pose: np.ndarray, shape: np.ndarray, hand_index: int) -> tuple[np.ndarray, np.ndarray]:
    layer = decoder.layers[hand_index]
    pose = np.asarray(pose, dtype=np.float32)
    shape = np.asarray(shape, dtype=np.float32)
    if shape.ndim == 1:
        shape = np.broadcast_to(shape[None], (len(pose), 10))
    joints = []
    vertices = []
    with torch.inference_mode():
        for start in range(0, len(pose), decoder.chunk_size):
            stop = min(start + decoder.chunk_size, len(pose))
            hand_pose = torch.from_numpy(pose[start:stop]).to(decoder.device)
            zeros = torch.zeros((stop - start, 3), dtype=hand_pose.dtype, device=decoder.device)
            betas = torch.from_numpy(shape[start:stop]).to(decoder.device)
            output = layer(torch.cat((zeros, hand_pose), dim=-1), betas)
            joints.append(output.joints.cpu().numpy())
            vertices.append(output.verts.cpu().numpy())
    return np.concatenate(joints).astype(np.float64), np.concatenate(vertices).astype(np.float64)


def apply_root(local: np.ndarray, rotation: np.ndarray, translation: np.ndarray, root: np.ndarray) -> np.ndarray:
    return np.einsum("tij,tkj->tki", rotation, local - root[:, None]) + root[:, None] + translation[:, None]


def dual_geometry(decoder: ManoDecoder, pose: np.ndarray, shape: np.ndarray, orient: np.ndarray, transl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    all_joints = []
    all_vertices = []
    for hand_index in range(2):
        joints, vertices = local_geometry(decoder, pose[:, hand_index], shape[:, hand_index], hand_index)
        root = joints[:, 0]
        all_joints.append(apply_root(joints, orient[:, hand_index], transl[:, hand_index], root))
        all_vertices.append(apply_root(vertices, orient[:, hand_index], transl[:, hand_index], root))
    return np.stack(all_joints, axis=1), np.stack(all_vertices, axis=1)


def to_c0(points_ct: np.ndarray, c0_to_camera: np.ndarray) -> np.ndarray:
    result = np.empty_like(points_ct)
    for index in range(len(points_ct)):
        inverse = np.linalg.inv(c0_to_camera[index])
        result[index] = np.einsum("ij,...j->...i", inverse[:3, :3], points_ct[index]) + inverse[:3, 3]
    return result


def gt_geometry(path: Path, decoder: ManoDecoder, camera: CameraSequence, start: int, stop: int | None, object_c0: np.ndarray | None) -> Geometry:
    with h5py.File(path, "r") as handle:
        selection = slice(start, stop)
        pose = np.asarray(handle["mano_params_c/pose"][selection], dtype=np.float64)
        shape = np.asarray(handle["mano_params_c/shape"][selection], dtype=np.float64)
        orient = axis_angle_to_matrix(np.asarray(handle["mano_params_c/global_orient"][selection], dtype=np.float64))
        transl = np.asarray(handle["mano_params_c/transl"][selection], dtype=np.float64)
        if "mask/hand_valid_mask" in handle:
            valid = np.asarray(handle["mask/hand_valid_mask"][selection], dtype=bool)
        else:
            valid = np.ones(pose.shape[:2], dtype=bool)
    joints, vertices = dual_geometry(decoder, pose, shape, orient, transl)
    transforms = camera.c0_to_camera[start:stop]
    joints = to_c0(joints, transforms)
    vertices = to_c0(vertices, transforms)
    faces = tuple(layer.th_faces.cpu().numpy().astype(np.int32) for layer in decoder.layers)
    return Geometry(joints, vertices, valid, faces, object_c0)


def prediction_geometry(entry: ManifestEntry, motion: MotionSequence, decoder: ManoDecoder) -> Geometry:
    faces = tuple(layer.th_faces.cpu().numpy().astype(np.int32) for layer in decoder.layers)
    if entry.adapter == "canonical_npz":
        if entry.options.get("comparison_role") != "observed_first_frame_copy_baseline":
            raise ValueError(
                "Mesh visualization only supports canonical_npz for the "
                "observed-first-frame static baseline"
            )
        if entry.gt_h5 is None:
            raise ValueError("Static canonical_npz mesh rendering requires gt_h5")
        camera = read_camera(entry.gt_h5)
        source = gt_geometry(
            entry.gt_h5,
            decoder,
            camera,
            entry.gt_start_frame,
            entry.gt_stop_frame,
            motion.object_point_m,
        )
        length = motion.num_frames
        return Geometry(
            np.repeat(source.joints_c0[:1], length, axis=0),
            np.repeat(source.vertices_c0[:1], length, axis=0),
            np.repeat(source.valid[:1], length, axis=0),
            source.faces,
            motion.object_point_m,
        )
    if entry.adapter == "genhand_pt":
        payload = torch_load(entry.prediction_path)
        decode = payload["decode_dict"]
        pose = array(decode["hand_pose"], 3)
        shape = array(decode["betas"], 3)
        orient = axis_angle_to_matrix(array(decode["global_orient_c0"], 3))
        if "transl_c0" in decode:
            # Newer GenHand checkpoints decode absolute C0 translations
            # directly.  Older checkpoints expose per-frame translation
            # velocities and need the legacy integration path below.
            transl = array(decode["transl_c0"], 3)
        else:
            with h5py.File(entry.gt_h5, "r") as handle:
                transl0 = np.asarray(handle["mano_params_c/transl"][0], dtype=np.float64)
            velocity = array(decode["transl_vel_c0"], 3)
            velocity[0] = 0
            transl = transl0[None] + np.cumsum(velocity, axis=0)
        joints, vertices = dual_geometry(decoder, pose, shape, orient, transl)
        return Geometry(joints, vertices, motion.hand_valid, faces, motion.object_point_m)
    if entry.adapter == "latentact_npy":
        values = np.asarray(np.load(entry.prediction_path), dtype=np.float64)
        if values.ndim == 3:
            values = values[0]
        local_joints, local_vertices = local_geometry(decoder, values[:, 3:48], values[:, 48:58], 1)
        hand_rotation = axis_angle_to_matrix(values[:, :3])
        if bool(entry.options.get("use_predicted_camera_rotation", False)):
            camera_rotation = rotation_6d_to_matrix(values[:, 61:67])
        else:
            camera_rotation = np.broadcast_to(np.eye(3), (len(values), 3, 3)).copy()
        rotation = camera_rotation @ hand_rotation
        translation = np.einsum("tij,tj->ti", camera_rotation, values[:, 58:61]) + values[:, 67:70]
        # Match LatentAct's two-stage decode: MANO global orientation is about
        # the wrist, then the camera transform is about the camera origin.
        root = local_joints[:, 0]
        mano_joints = apply_root(
            local_joints, hand_rotation, np.zeros_like(values[:, 58:61]), root
        )
        mano_vertices = apply_root(
            local_vertices, hand_rotation, np.zeros_like(values[:, 58:61]), root
        )
        right_joints = (
            np.einsum(
                "tij,tkj->tki",
                camera_rotation,
                mano_joints + values[:, None, 58:61],
            )
            + values[:, None, 67:70]
        )
        right_vertices = (
            np.einsum(
                "tij,tkj->tki",
                camera_rotation,
                mano_vertices + values[:, None, 58:61],
            )
            + values[:, None, 67:70]
        )
        joints = np.zeros((len(values), 2, 21, 3), dtype=np.float64)
        vertices = np.zeros((len(values), 2, right_vertices.shape[1], 3), dtype=np.float64)
        joints[:, 1] = right_joints
        vertices[:, 1] = right_vertices
        return Geometry(joints, vertices, motion.hand_valid, faces, motion.object_point_m)
    if entry.adapter == "latentact_chunk_npy":
        metadata_path = Path(
            str(entry.options.get("metadata_path", entry.prediction_path.with_name("metadata.json")))
        ).expanduser().resolve()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        def metadata_array(key: str, default: str) -> np.ndarray:
            path = Path(str(metadata.get(key, default))).expanduser()
            if not path.is_absolute():
                path = metadata_path.parent / path
            return np.load(path.resolve())

        values = np.asarray(np.load(entry.prediction_path), dtype=np.float64)
        if values.ndim != 3 or values.shape[-1] < 70:
            raise ValueError(f"Expected chunk motion (B,T,D>=70), got {values.shape}")
        starts = np.asarray(
            metadata_array("window_starts_path", "window_starts.npy"), dtype=np.int64
        ).reshape(-1)
        segments = np.asarray(
            metadata_array("target_segments_path", "target_segments.npy"), dtype=np.int64
        )
        transforms = np.asarray(
            metadata_array("camera_transforms_path", "camera_transforms.npy"),
            dtype=np.float64,
        )
        batch_size, window_size = values.shape[:2]
        if starts.shape != (batch_size,) or segments.shape != (batch_size, 2):
            raise ValueError("Chunk visualization metadata does not match motion batch")
        flat = values.reshape(batch_size * window_size, -1)
        local_joints, local_vertices = local_geometry(
            decoder, flat[:, 3:48], flat[:, 48:58], 1
        )
        local_joints = local_joints.reshape(batch_size, window_size, 21, 3)
        local_vertices = local_vertices.reshape(
            batch_size, window_size, local_vertices.shape[1], 3
        )
        hand_rotation = axis_angle_to_matrix(flat[:, :3]).reshape(
            batch_size, window_size, 3, 3
        )
        if bool(
            entry.options.get(
                "use_predicted_camera_rotation",
                metadata.get("use_predicted_camera_rotation", True),
            )
        ):
            camera_rotation = rotation_6d_to_matrix(flat[:, 61:67]).reshape(
                batch_size, window_size, 3, 3
            )
        else:
            camera_rotation = np.broadcast_to(
                np.eye(3), (batch_size, window_size, 3, 3)
            ).copy()
        rotation = camera_rotation @ hand_rotation
        translation = (
            np.einsum("btij,btj->bti", camera_rotation, values[:, :, 58:61])
            + values[:, :, 67:70]
        )
        root = local_joints[:, :, :1]
        mano_joints = (
            np.einsum("btij,btkj->btki", hand_rotation, local_joints - root)
            + root
        )
        mano_vertices = (
            np.einsum("btij,btkj->btki", hand_rotation, local_vertices - root)
            + root
        )
        window_joints = (
            np.einsum(
                "btij,btkj->btki",
                camera_rotation,
                mano_joints + values[:, :, None, 58:61],
            )
            + values[:, :, None, 67:70]
        )
        window_vertices = (
            np.einsum(
                "btij,btkj->btki",
                camera_rotation,
                mano_vertices + values[:, :, None, 58:61],
            )
            + values[:, :, None, 67:70]
        )
        length = int(segments[-1, 1])
        right_joints = np.empty((length, 21, 3), dtype=np.float64)
        right_vertices = np.empty(
            (length, local_vertices.shape[2], 3), dtype=np.float64
        )
        first_camera = transforms[0]
        for index, (target_start, target_stop) in enumerate(segments.tolist()):
            model_start = int(starts[index])
            local_start = target_start - model_start
            local_stop = target_stop - model_start
            first_from_window = first_camera @ np.linalg.inv(transforms[model_start])
            for source, destination in (
                (window_joints, right_joints),
                (window_vertices, right_vertices),
            ):
                current = source[index, local_start:local_stop]
                destination[target_start:target_stop] = (
                    np.einsum("ij,tkj->tki", first_from_window[:3, :3], current)
                    + first_from_window[:3, 3]
                )
        joints = np.zeros((length, 2, 21, 3), dtype=np.float64)
        vertices = np.zeros(
            (length, 2, right_vertices.shape[1], 3), dtype=np.float64
        )
        joints[:, 1] = right_joints
        vertices[:, 1] = right_vertices
        return Geometry(
            joints, vertices, motion.hand_valid, faces, motion.object_point_m
        )
    if entry.adapter == "mdm_pt":
        payload = torch_load(entry.prediction_path)
        params = payload.get("prediction_mano_c0", payload.get("mano_params_c0"))
        pose = array(params.get("pose", params.get("hand_pose")), 3)
        shape = array(params.get("shape", params.get("betas")), 3)
        orient = axis_angle_to_matrix(array(params["global_orient"], 3))
        transl = array(params["transl"], 3)
        joints, vertices = dual_geometry(decoder, pose, shape, orient, transl)
        return Geometry(joints, vertices, motion.hand_valid, faces, motion.object_point_m)
    raise ValueError(f"Mesh visualization does not support {entry.adapter}")


def resample_geometry(value: Geometry, frames: int) -> Geometry:
    joints = []
    vertices = []
    valid = []
    for hand_index in range(2):
        j, vj = _resample_numeric(value.joints_c0[:, hand_index], value.valid[:, hand_index], frames)
        v, vv = _resample_numeric(value.vertices_c0[:, hand_index], value.valid[:, hand_index], frames)
        joints.append(j)
        vertices.append(v)
        valid.append(vj & vv)
    return Geometry(np.stack(joints, axis=1), np.stack(vertices, axis=1), np.stack(valid, axis=1), value.faces, value.object_c0)


def resample_geometry_at_times(
    value: Geometry,
    *,
    source_fps: float,
    target_times_s: np.ndarray,
) -> Geometry:
    """Sample mesh geometry on the same physical timestamps as metric evaluation."""

    joints = []
    vertices = []
    valid = []
    for hand_index in range(2):
        j, vj = _resample_numeric_at_times(
            value.joints_c0[:, hand_index],
            value.valid[:, hand_index],
            source_fps=source_fps,
            target_times_s=target_times_s,
        )
        v, vv = _resample_numeric_at_times(
            value.vertices_c0[:, hand_index],
            value.valid[:, hand_index],
            source_fps=source_fps,
            target_times_s=target_times_s,
        )
        joints.append(j)
        vertices.append(v)
        valid.append(vj & vv)
    return Geometry(
        np.stack(joints, axis=1),
        np.stack(vertices, axis=1),
        np.stack(valid, axis=1),
        value.faces,
        value.object_c0,
    )


def camera_indices_at_times(
    camera: CameraSequence,
    *,
    start_frame: int,
    source_fps: float,
    target_times_s: np.ndarray,
) -> np.ndarray:
    indices = start_frame + np.rint(target_times_s * source_fps).astype(np.int64)
    return np.clip(indices, 0, len(camera.image_paths) - 1)


def project(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    result = np.full((*points.shape[:-1], 2), np.nan)
    good = np.isfinite(points).all(axis=-1) & (points[..., 2] > 1e-4)
    if np.any(good):
        homogeneous = points[good] @ K.T
        result[good] = homogeneous[:, :2] / homogeneous[:, 2:3]
    return result


def transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return np.einsum("ij,...j->...i", matrix[:3, :3], points) + matrix[:3, 3]


def draw_mesh_facets(image: np.ndarray, vertices: np.ndarray, faces: np.ndarray, K: np.ndarray, color: tuple[int, int, int]) -> None:
    uv = project(vertices, K)
    face_vertices = vertices[faces]
    good = np.isfinite(uv[faces]).all(axis=(1, 2)) & (face_vertices[..., 2] > 1e-4).all(axis=1)
    polygons = np.rint(np.clip(uv[faces[good]], -10000, 10000)).astype(np.int32)
    if not len(polygons):
        return
    overlay = image.copy()
    cv2.fillPoly(overlay, list(polygons), color, lineType=cv2.LINE_AA)
    image[:] = cv2.addWeighted(overlay, 0.46, image, 0.54, 0)
    edge = tuple(max(int(component * 0.48), 15) for component in color)
    cv2.polylines(image, list(polygons[::3]), True, edge, 1, cv2.LINE_AA)


def draw_mesh_shaded(
    image: np.ndarray,
    vertices: np.ndarray,
    valid_hands: np.ndarray,
    faces: tuple[np.ndarray, np.ndarray],
    K: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    """Depth-test and shade a solid MANO surface without triangle-edge clutter."""
    if not np.any(valid_hands):
        return

    # This is the same CPU rasterizer used by the project's regular MANO
    # renderer.  Import lazily so legacy facet rendering stays lightweight.
    from demo.render_only import _render_mesh_rgb_cpu

    base_color = np.asarray(color, dtype=np.float32) / 255.0
    mesh_rgb, depth, _ = _render_mesh_rgb_cpu(
        verts_frame=np.asarray(vertices, dtype=np.float32),
        valid_hands=np.asarray(valid_hands, dtype=bool),
        left_faces=faces[0],
        right_faces=faces[1],
        left_color=base_color,
        right_color=base_color,
        K=np.asarray(K, dtype=np.float32),
        height=image.shape[0],
        width=image.shape[1],
    )
    mask = np.isfinite(depth) & (depth > 0.0)
    if not np.any(mask):
        return

    alpha = 0.82
    composite = image.astype(np.float32)
    composite[mask] = (
        (1.0 - alpha) * composite[mask]
        + alpha * mesh_rgb[mask].astype(np.float32)
    )
    image[:] = np.clip(composite, 0.0, 255.0).astype(np.uint8)

    # A single silhouette keeps the hand legible on busy RGB backgrounds
    # without exposing every MANO triangle.
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    outline = tuple(max(int(component * 0.48), 15) for component in color)
    cv2.drawContours(image, contours, -1, outline, 1, cv2.LINE_AA)


def label(image: np.ndarray, text: str, position: tuple[int, int], scale: float = 0.48, color: tuple[int, int, int] = (240, 242, 246), thickness: int = 1) -> None:
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def render_panel(geometry: Geometry, background: np.ndarray, K: np.ndarray, camera_transform: np.ndarray, frame_index: int, panel_width: int, hand_indices: Sequence[int], title: str, score: str, color: tuple[int, int, int], mesh_style: str) -> np.ndarray:
    source_height, source_width = background.shape[:2]
    image_height = max(2, round(source_height * panel_width / source_width))
    image = cv2.resize(background, (panel_width, image_height), interpolation=cv2.INTER_AREA)
    scaled_K = K.copy()
    scaled_K[0] *= panel_width / source_width
    scaled_K[1] *= image_height / source_height
    current_vertices = np.zeros_like(geometry.vertices_c0[frame_index])
    current_valid = np.zeros(2, dtype=bool)
    for hand_index in hand_indices:
        if geometry.valid[frame_index, hand_index]:
            current_vertices[hand_index] = transform(
                geometry.vertices_c0[frame_index, hand_index], camera_transform
            )
            current_valid[hand_index] = True
    if mesh_style == "shaded":
        draw_mesh_shaded(
            image,
            current_vertices,
            current_valid,
            geometry.faces,
            scaled_K,
            color,
        )
    else:
        for hand_index in hand_indices:
            if current_valid[hand_index]:
                draw_mesh_facets(
                    image,
                    current_vertices[hand_index],
                    geometry.faces[hand_index],
                    scaled_K,
                    color,
                )
    for hand_index in hand_indices:
        if not geometry.valid[frame_index, hand_index]:
            continue
        history = geometry.joints_c0[:frame_index + 1, hand_index, 0]
        history = transform(history, camera_transform)
        uv = project(history, scaled_K)
        finite = np.isfinite(uv).all(axis=-1)
        if np.count_nonzero(finite) > 1:
            points = np.rint(np.clip(uv[finite], -10000, 10000)).astype(np.int32)
            cv2.polylines(image, [points], False, color, 2, cv2.LINE_AA)
    if geometry.object_c0 is not None:
        point = project(transform(geometry.object_c0, camera_transform)[None], scaled_K)[0]
        if np.isfinite(point).all():
            cv2.drawMarker(image, tuple(np.rint(point).astype(int)), OBJECT, cv2.MARKER_CROSS, 18, 3, cv2.LINE_AA)
    header = np.full((64, panel_width, 3), BG, dtype=np.uint8)
    label(header, title, (10, 24), 0.63, color, 2)
    label(header, score, (10, 49), 0.39)
    footer = np.full((30, panel_width, 3), BG, dtype=np.uint8)
    label(footer, f"frame {frame_index + 1}/{len(geometry.joints_c0)}", (10, 20), 0.38)
    return np.concatenate((header, image, footer), axis=0)


def select(condition: Mapping[str, Any], best_of: int) -> dict[str, Choice]:
    scored = []
    ordered = sorted(condition["rollouts"], key=lambda item: _natural_key(str(item["rollout_id"])))[:best_of]
    for rollout in ordered:
        value = rollout.get("trajectory", {}).get("aggregate", {}).get("trajectory_dtw_mm")
        if value is not None and np.isfinite(value):
            scored.append(Choice(str(rollout["rollout_id"]), float(value)))
    if not scored:
        raise ValueError("No valid DTW rollouts")
    best = min(scored, key=lambda item: (item.dtw_mm, _natural_key(item.rollout_id)))
    median_value = float(np.median([item.dtw_mm for item in scored]))
    median = min(scored, key=lambda item: (abs(item.dtw_mm - median_value), item.dtw_mm, _natural_key(item.rollout_id)))
    return {"best": best, "median": median}


def report_scores(condition: Mapping[str, Any], rollout_id: str) -> dict[str, Any]:
    for rollout in condition["rollouts"]:
        if str(rollout["rollout_id"]) != rollout_id:
            continue
        aggregate = rollout["trajectory"]["aggregate"]
        return {
            "rollout_id": rollout_id,
            "trajectory_dtw_mm": aggregate.get("trajectory_dtw_mm"),
            "trajectory_relative_dtw_mm": aggregate.get(
                "trajectory_relative_dtw_mm"
            ),
        }
    raise KeyError(f"Rollout {rollout_id!r} is absent from the report")


def main() -> int:
    args = parse_args()
    method_labels = {}
    for value in args.method_label:
        method, separator, label_text = value.partition("=")
        if not separator or method not in args.methods or not label_text:
            raise ValueError(f"Invalid --method-label: {value!r}")
        method_labels[method] = label_text
    manifest_path = args.manifest.resolve()
    report_path = args.report.resolve() if args.report else manifest_path.parent / "report.json"
    output_dir = args.output_dir.resolve() if args.output_dir else manifest_path.parent / "comparison_visualizations"
    report = json.loads(report_path.read_text())
    if report.get("protocol", {}).get("best_selection_metric") != "trajectory_dtw_mm":
        raise ValueError("Report selection metric must be trajectory_dtw_mm")
    protocol = report.get("protocol", {})
    protocol_name = str(protocol.get("name", "full_sequence"))
    if args.full_native_sequence:
        if args.resample_frames is not None:
            raise ValueError(
                "--full-native-sequence and --resample-frames are mutually exclusive"
            )
        render_frames = None
    elif protocol_name == "latentact_30step":
        render_frames = int(
            protocol.get("latentact_window_steps", protocol.get("resample_frames", 30))
        )
        if args.resample_frames is not None and args.resample_frames != render_frames:
            raise ValueError(
                "latentact_30step visualization must use the report window: "
                f"requested {args.resample_frames}, report uses {render_frames}"
            )
    else:
        render_frames = args.resample_frames or 120
    entries = load_manifest(manifest_path)
    entry_index = {(entry.method, entry.condition_id, entry.rollout_id): entry for entry in entries}
    reports = {(item["method"], item["condition_id"]): item for item in report["conditions"]}
    if (
        args.shared_rollout_selection_method is not None
        and args.shared_rollout_selection_method not in args.methods
    ):
        raise ValueError(
            "--shared-rollout-selection-method must be one of --methods: "
            f"{args.shared_rollout_selection_method!r} not in {args.methods}"
        )
    shared = [condition for method, condition in reports if method == args.methods[0] and all((candidate, condition) in reports for candidate in args.methods)]
    priority = {value: index for index, value in enumerate(PRIORITY_CONDITIONS)}
    conditions = args.conditions or sorted(set(shared), key=lambda value: (priority.get(value, 99), _natural_key(value)))
    decoder = ManoDecoder(args.mano_assets_root, device=args.mano_device)
    hand_indices = (0, 1) if args.hand == "both" else ((0,) if args.hand == "left" else (1,))
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "kind": "per_frame_rgb_mano_mesh_best_median_dtw",
        "selection_metric": "trajectory_dtw_mm",
        "protocol": protocol_name,
        "render_mode": "full_native_sequence" if args.full_native_sequence else "protocol_window",
        "render_frames": "native" if render_frames is None else render_frames,
        "playback_fps": args.fps,
        "report_aggregate_hands": protocol.get("aggregate_hands"),
        "shared_rollout_selection_method": args.shared_rollout_selection_method,
        "conditions": [],
    }
    for condition_id in conditions:
        choices = {method: select(reports[(method, condition_id)], args.best_of) for method in args.methods}
        if args.shared_rollout_selection_method is not None:
            anchor_choices = choices[args.shared_rollout_selection_method]
            for method in args.methods:
                available_rollout_ids = {
                    str(item["rollout_id"])
                    for item in reports[(method, condition_id)]["rollouts"]
                }
                missing = {
                    choice.rollout_id
                    for choice in anchor_choices.values()
                    if choice.rollout_id not in available_rollout_ids
                }
                if missing:
                    raise ValueError(
                        f"Method {method!r} is missing paired rollout ids "
                        f"for {condition_id}: {sorted(missing)}"
                    )
                choices[method] = dict(anchor_choices)
        motion_cache: dict[tuple[str, str], MotionSequence] = {}
        geometry_cache: dict[tuple[str, str], Geometry] = {}
        condition_row: dict[str, Any] = {"condition_id": condition_id}
        ground_truth = None
        gt_geometry_value = None
        gt_start_frame = None
        camera = None
        ranks = ["best"]
        if any(
            choices[method]["median"].rollout_id
            != choices[method]["best"].rollout_id
            for method in args.methods
        ):
            ranks.append("median")
        for rank in ranks:
            geometries = {}
            scores = {}
            target_times_s = None
            camera_indices = None
            gt_render = None
            for method in args.methods:
                choice = choices[method][rank]
                entry = entry_index[(method, condition_id, choice.rollout_id)]
                key = (method, choice.rollout_id)
                if key not in motion_cache:
                    prediction, candidate_gt = load_entry(entry, decoder, ground_truth_override=ground_truth)
                    motion_cache[key] = prediction
                    geometry_cache[key] = prediction_geometry(entry, prediction, decoder)
                    if ground_truth is None:
                        ground_truth = candidate_gt
                        gt_start_frame = entry.gt_start_frame
                        camera = read_camera(entry.gt_h5)
                        gt_geometry_value = gt_geometry(entry.gt_h5, decoder, camera, entry.gt_start_frame, entry.gt_stop_frame, candidate_gt.object_point_m)
                prediction = motion_cache[key]
                if args.full_native_sequence:
                    current_times_s = (
                        np.arange(prediction.num_frames, dtype=np.float64)
                        / prediction.fps
                    )
                    if target_times_s is None:
                        target_times_s = current_times_s
                    elif not np.allclose(target_times_s, current_times_s):
                        raise ValueError(
                            "Methods disagree on native full-sequence timestamps "
                            f"for {condition_id}"
                        )
                    geometries[method] = geometry_cache[key]
                elif protocol_name == "latentact_30step":
                    _, _, current_times_s, _ = _latentact_30step_view(
                        prediction,
                        ground_truth,
                        window_steps=render_frames,
                    )
                    if target_times_s is None:
                        target_times_s = current_times_s
                    elif not np.allclose(target_times_s, current_times_s):
                        raise ValueError(
                            f"Methods disagree on evaluation timestamps for {condition_id}"
                        )
                    geometries[method] = resample_geometry_at_times(
                        geometry_cache[key],
                        source_fps=prediction.fps,
                        target_times_s=current_times_s,
                    )
                else:
                    geometries[method] = resample_geometry(
                        geometry_cache[key], render_frames
                    )
                scores[method] = report_scores(
                    reports[(method, condition_id)], choice.rollout_id
                )
            if args.full_native_sequence:
                assert target_times_s is not None
                assert gt_start_frame is not None
                gt_render = resample_geometry_at_times(
                    gt_geometry_value,
                    source_fps=ground_truth.fps,
                    target_times_s=target_times_s,
                )
                camera_indices = camera_indices_at_times(
                    camera,
                    start_frame=gt_start_frame,
                    source_fps=ground_truth.fps,
                    target_times_s=target_times_s,
                )
                condition_row["native_frames"] = int(len(target_times_s))
                condition_row["native_duration_s"] = float(
                    target_times_s[-1] if len(target_times_s) > 1 else 0.0
                )
            elif protocol_name == "latentact_30step":
                assert target_times_s is not None
                assert gt_start_frame is not None
                gt_render = resample_geometry_at_times(
                    gt_geometry_value,
                    source_fps=ground_truth.fps,
                    target_times_s=target_times_s,
                )
                camera_indices = camera_indices_at_times(
                    camera,
                    start_frame=gt_start_frame,
                    source_fps=ground_truth.fps,
                    target_times_s=target_times_s,
                )
            else:
                gt_render = resample_geometry(gt_geometry_value, render_frames)
                camera_indices = np.rint(
                    np.linspace(0, len(camera.image_paths) - 1, render_frames)
                ).astype(np.int64)
            reader = FrameReader(camera.fallback_rgb)
            frames = []
            try:
                for frame_index, camera_index in enumerate(camera_indices):
                    background = reader.read(camera.image_paths[camera_index])
                    K = camera.intrinsics[camera_index] if camera.intrinsics.ndim == 3 else camera.intrinsics
                    matrix = camera.c0_to_camera[camera_index]
                    panels = [render_panel(gt_render, background, K, matrix, frame_index, args.panel_width, hand_indices, f"GT | {condition_id}", f"{rank}-DTW comparison", COLORS["ground_truth"], args.mesh_style)]
                    for method in args.methods:
                        score = scores[method]
                        score_text = f"{score['rollout_id']} | DTW {score['trajectory_dtw_mm']:.1f} | rel {score['trajectory_relative_dtw_mm']:.1f} mm"
                        color_key = "genhand" if method.startswith("genhand") else "latentact" if method.startswith("latentact") else method
                        panels.append(render_panel(geometries[method], background, K, matrix, frame_index, args.panel_width, hand_indices, method_labels.get(method, method), score_text, COLORS.get(method, COLORS.get(color_key, (245, 205, 75))), args.mesh_style))
                    frames.append(np.concatenate(panels, axis=1))
            finally:
                reader.close()
            names = "_".join(args.methods)
            video_path = output_dir / condition_id / f"{rank}_dtw_gt_{names}_mesh.mp4"
            write_browser_compatible_rgb_video(video_path, frames, fps=args.fps)
            condition_row[rank] = {"video": str(video_path.resolve()), "methods": scores}
            print(f"[{condition_id} {rank}] {video_path}", flush=True)
        summary["conditions"].append(condition_row)
    summary_path = output_dir / "comparison_manifest.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Comparison manifest: {summary_path}")
    print("No model inference was run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
