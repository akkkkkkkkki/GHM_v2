#!/usr/bin/env python3
"""Annotate packaged EgoDex H5 sequences with the 16-frame ZFC MANO API.

The source v6 packages are never modified. Each successful API window is
checkpointed into an aligned sidecar H5. When every frame of a selected source
has been annotated, ``--materialize-dir`` can additionally create a complete,
training-ready copy whose MANO groups and masks are populated from the sidecar.

The safe default sends one 16-frame window from one source file. Use
``--all-windows`` and a deliberate file selection for complete materialization.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.zfc_infer_client import DEFAULT_SERVER_URL, ZfcInferClient


DEFAULT_INPUT_DIR = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6/egodex/train"
)
SIDES = ("left", "right")
N_FRAMES = ZfcInferClient.N_FRAMES
SIDECAR_SCHEMA = "egodex_zfc_mano_sidecar_v1"
MANO_SOURCE = "zfc_inference_protocol_v1"
FRAME_URI_RE = re.compile(r"^(?P<video>.+)#frame=(?P<frame>[0-9]+)$")
SEQ_FILE_RE = re.compile(r"^seq_(?P<index>[0-9]+)\.h5$")


@dataclass(frozen=True)
class FrameRef:
    video_path: Path
    frame_index: int


@dataclass(frozen=True)
class WindowPlan:
    start: int
    stop: int
    request_indices: tuple[int, ...]

    @property
    def real_length(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class SequenceInfo:
    source_path: Path
    length: int
    join_key: str
    K_fullimg: np.ndarray
    T_w2c_raw: np.ndarray
    frame_refs: tuple[FrameRef, ...]
    source_size: int
    source_mtime_ns: int


@dataclass(frozen=True)
class ResizeInfo:
    video: np.ndarray
    intrinsics: np.ndarray
    original_height: int
    original_width: int
    input_height: int
    input_width: int
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int


@dataclass(frozen=True)
class ApiWindow:
    mano_c: dict[str, np.ndarray]
    valid: np.ndarray
    detected: np.ndarray
    empty_token: np.ndarray
    observation_count: np.ndarray
    bboxes_api: np.ndarray
    bboxes_fullimg: np.ndarray
    T_cam_from_world: np.ndarray
    T_world_from_cam: np.ndarray
    intrinsics_native: np.ndarray
    fps: float
    camera_convention: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def decode_h5_text(value: Any) -> str:
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    return str(value)


def parse_frame_uri(value: Any) -> FrameRef:
    text = decode_h5_text(value)
    match = FRAME_URI_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"expected '<video>.mp4#frame=N', got {text!r}")
    return FrameRef(
        video_path=Path(match.group("video")),
        frame_index=int(match.group("frame")),
    )


def numeric_sequence_key(path: Path) -> tuple[int, int | str]:
    match = SEQ_FILE_RE.fullmatch(path.name)
    if match is not None:
        return (0, int(match.group("index")))
    return (1, path.name)


def build_window_plans(
    length: int,
    *,
    start_window_index: int = 0,
    max_windows: int | None = None,
) -> list[WindowPlan]:
    if length <= 0:
        raise ValueError(f"sequence length must be positive, got {length}")
    if start_window_index < 0:
        raise ValueError("start_window_index must be non-negative")
    if max_windows is not None and max_windows <= 0:
        raise ValueError("max_windows must be positive when set")

    plans: list[WindowPlan] = []
    for start in range(0, length, N_FRAMES):
        stop = min(start + N_FRAMES, length)
        indices = list(range(start, stop))
        indices.extend([stop - 1] * (N_FRAMES - len(indices)))
        plans.append(WindowPlan(start, stop, tuple(indices)))
    plans = plans[start_window_index:]
    if max_windows is not None:
        plans = plans[:max_windows]
    return plans


def load_sequence_info(path: Path) -> SequenceInfo:
    stat = path.stat()
    with h5py.File(path, "r") as h5_file:
        if "length" not in h5_file.attrs:
            raise KeyError(f"{path}: missing root length attribute")
        length = int(h5_file.attrs["length"])
        if length <= 0:
            raise ValueError(f"{path}: invalid length={length}")
        if "K_fullimg" not in h5_file:
            raise KeyError(f"{path}: missing K_fullimg")
        K_fullimg = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
        if K_fullimg.shape != (3, 3) or not np.isfinite(K_fullimg).all():
            raise ValueError(f"{path}: invalid K_fullimg shape/values")
        if K_fullimg[0, 0] <= 0 or K_fullimg[1, 1] <= 0:
            raise ValueError(f"{path}: K_fullimg has non-positive focal length")
        if "T_w2c_raw" not in h5_file:
            raise KeyError(f"{path}: missing T_w2c_raw required for world MANO")
        T_w2c_raw = np.asarray(h5_file["T_w2c_raw"], dtype=np.float32)
        if T_w2c_raw.shape != (length, 4, 4):
            raise ValueError(
                f"{path}: T_w2c_raw shape {T_w2c_raw.shape} != {(length, 4, 4)}"
            )
        if not np.isfinite(T_w2c_raw).all():
            raise ValueError(f"{path}: T_w2c_raw contains non-finite values")
        if "image_paths" not in h5_file:
            raise KeyError(f"{path}: missing aligned image_paths")
        raw_paths = h5_file["image_paths"][...]
        if len(raw_paths) != length:
            raise ValueError(
                f"{path}: image_paths length {len(raw_paths)} != {length}"
            )
        frame_refs = tuple(parse_frame_uri(value) for value in raw_paths)
        join_key = decode_h5_text(h5_file.attrs.get("join_key", path.stem))

    unique_videos = sorted({ref.video_path for ref in frame_refs}, key=str)
    missing_videos = [
        str(video_path) for video_path in unique_videos if not video_path.is_file()
    ]
    if missing_videos:
        raise FileNotFoundError(f"{path}: source video missing: {missing_videos[0]}")
    return SequenceInfo(
        source_path=path,
        length=length,
        join_key=join_key,
        K_fullimg=K_fullimg,
        T_w2c_raw=T_w2c_raw,
        frame_refs=frame_refs,
        source_size=int(stat.st_size),
        source_mtime_ns=int(stat.st_mtime_ns),
    )


def decode_video_frames(frame_refs: tuple[FrameRef, ...]) -> np.ndarray:
    """Decode exact MP4 frame references as RGB uint8 images."""
    if not frame_refs:
        raise ValueError("cannot decode an empty frame list")
    frames: list[np.ndarray] = []
    capture: cv2.VideoCapture | None = None
    current_path: Path | None = None
    expected_index: int | None = None
    try:
        for ref in frame_refs:
            if current_path != ref.video_path:
                if capture is not None:
                    capture.release()
                capture = cv2.VideoCapture(str(ref.video_path))
                if not capture.isOpened():
                    raise OSError(f"failed to open video: {ref.video_path}")
                current_path = ref.video_path
                expected_index = None
            assert capture is not None
            if expected_index != ref.frame_index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, float(ref.frame_index))
            ok, bgr = capture.read()
            if not ok or bgr is None:
                raise OSError(
                    f"failed to decode {ref.video_path} frame {ref.frame_index}"
                )
            if bgr.ndim != 3 or bgr.shape[2] != 3:
                raise ValueError(
                    f"unexpected decoded frame shape {bgr.shape} for {ref.video_path}"
                )
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            expected_index = ref.frame_index + 1
    finally:
        if capture is not None:
            capture.release()

    first_shape = frames[0].shape
    if any(frame.shape != first_shape for frame in frames):
        raise ValueError("one API window contains frames with different resolutions")
    return np.stack(frames, axis=0)


def resize_and_pad_video(
    frames_rgb: np.ndarray,
    K_fullimg: np.ndarray,
    *,
    min_side: int = 256,
    max_side: int = 512,
) -> ResizeInfo:
    """Aspect-preserving resize plus symmetric black padding for API bounds."""
    if min_side <= 0 or max_side < min_side:
        raise ValueError(f"invalid side bounds: min={min_side}, max={max_side}")
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(f"frames must have shape [F,H,W,3], got {frames_rgb.shape}")
    _, height, width, _ = frames_rgb.shape
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid source resolution {height}x{width}")

    scale = min(1.0, max_side / float(height), max_side / float(width))
    resized_height = max(1, int(round(height * scale)))
    resized_width = max(1, int(round(width * scale)))
    target_height = max(min_side, resized_height)
    target_width = max(min_side, resized_width)
    if target_height > max_side or target_width > max_side:
        raise ValueError(
            f"cannot fit {height}x{width} within [{min_side}, {max_side}]"
        )

    pad_y = (target_height - resized_height) // 2
    pad_x = (target_width - resized_width) // 2
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    output = np.zeros(
        (frames_rgb.shape[0], target_height, target_width, 3),
        dtype=np.float32,
    )
    for index, frame in enumerate(frames_rgb):
        if (resized_height, resized_width) != (height, width):
            resized = cv2.resize(
                frame,
                (resized_width, resized_height),
                interpolation=interpolation,
            )
        else:
            resized = frame
        output[
            index,
            pad_y : pad_y + resized_height,
            pad_x : pad_x + resized_width,
        ] = resized.astype(np.float32) / 255.0

    scale_x = resized_width / float(width)
    scale_y = resized_height / float(height)
    K_api = np.asarray(K_fullimg, dtype=np.float64).copy()
    K_api[0, 0] *= scale_x
    K_api[1, 1] *= scale_y
    K_api[0, 2] = K_api[0, 2] * scale_x + pad_x
    K_api[1, 2] = K_api[1, 2] * scale_y + pad_y
    intrinsics = np.asarray(
        [K_api[0, 0], K_api[1, 1], K_api[0, 2], K_api[1, 2]],
        dtype=np.float64,
    )
    return ResizeInfo(
        video=np.ascontiguousarray(output),
        intrinsics=intrinsics,
        original_height=height,
        original_width=width,
        input_height=target_height,
        input_width=target_width,
        scale_x=scale_x,
        scale_y=scale_y,
        pad_x=pad_x,
        pad_y=pad_y,
    )


def _expect_shape(name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"API {name} shape {array.shape} != {shape}")
    if array.dtype.kind in "fc" and not np.isfinite(array).all():
        raise ValueError(f"API {name} contains non-finite values")
    return array


def _rotation_matrix_to_axis_angle(
    matrices: np.ndarray,
    valid_mask: np.ndarray,
    *,
    name: str,
) -> np.ndarray:
    matrices = np.asarray(matrices, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if matrices.shape[:-2] != valid_mask.shape or matrices.shape[-2:] != (3, 3):
        raise ValueError(
            f"{name}: rotation shape {matrices.shape} is incompatible with "
            f"mask {valid_mask.shape}"
        )
    selected = matrices[valid_mask]
    if selected.size:
        identity = np.eye(3, dtype=np.float64)
        orth_error = np.max(
            np.abs(np.swapaxes(selected, -1, -2) @ selected - identity)
        )
        det_error = np.max(np.abs(np.linalg.det(selected) - 1.0))
        if orth_error > 5e-3 or det_error > 5e-3:
            raise ValueError(
                f"{name}: invalid rotation matrices "
                f"(orth_error={orth_error:.3g}, det_error={det_error:.3g})"
            )
    safe = matrices.copy()
    safe[~valid_mask] = np.eye(3, dtype=np.float64)
    rotvec = Rotation.from_matrix(safe.reshape(-1, 3, 3)).as_rotvec()
    return rotvec.reshape(*valid_mask.shape, 3).astype(np.float32)


def boxes_to_full_image(boxes_api: np.ndarray, resize: ResizeInfo) -> np.ndarray:
    boxes = np.asarray(boxes_api, dtype=np.float32).copy()
    boxes[..., [0, 2]] = (boxes[..., [0, 2]] - resize.pad_x) / resize.scale_x
    boxes[..., [1, 3]] = (boxes[..., [1, 3]] - resize.pad_y) / resize.scale_y
    boxes[..., [0, 2]] = np.clip(
        boxes[..., [0, 2]], 0.0, float(resize.original_width - 1)
    )
    boxes[..., [1, 3]] = np.clip(
        boxes[..., [1, 3]], 0.0, float(resize.original_height - 1)
    )
    return boxes


def standardize_api_window(result: dict[str, Any], resize: ResizeInfo) -> ApiWindow:
    valid = np.zeros((N_FRAMES, 2), dtype=bool)
    detected = np.zeros_like(valid)
    empty_token = np.zeros_like(valid)
    observation_count = np.zeros((N_FRAMES, 2), dtype=np.int32)
    pose = np.zeros((N_FRAMES, 2, 45), dtype=np.float32)
    shape = np.zeros((N_FRAMES, 2, 10), dtype=np.float32)
    global_orient = np.zeros((N_FRAMES, 2, 3), dtype=np.float32)
    transl = np.zeros((N_FRAMES, 2, 3), dtype=np.float32)
    boxes_api = np.zeros((N_FRAMES, 2, 5), dtype=np.float32)

    for side_index, side in enumerate(SIDES):
        hand = result.get(f"{side}_hand")
        if not isinstance(hand, dict):
            raise ValueError(f"API result is missing {side}_hand")
        hand_valid = _expect_shape(
            f"{side}.valid", hand.get("valid"), (N_FRAMES,)
        ).astype(bool)
        hand_detected = _expect_shape(
            f"{side}.detected", hand.get("detected"), (N_FRAMES,)
        ).astype(bool)
        hand_empty = _expect_shape(
            f"{side}.empty_token", hand.get("empty_token"), (N_FRAMES,)
        ).astype(bool)
        usable = hand_valid & ~hand_empty
        valid[:, side_index] = usable
        detected[:, side_index] = hand_detected
        empty_token[:, side_index] = hand_empty
        observation_count[:, side_index] = _expect_shape(
            f"{side}.observation_count",
            hand.get("observation_count"),
            (N_FRAMES,),
        ).astype(np.int32)

        global_matrices = _expect_shape(
            f"{side}.global_rot_matrix",
            hand.get("global_rot_matrix"),
            (N_FRAMES, 3, 3),
        )
        theta_matrices = _expect_shape(
            f"{side}.theta_matrix",
            hand.get("theta_matrix"),
            (N_FRAMES, 15, 3, 3),
        )
        global_orient[:, side_index] = _rotation_matrix_to_axis_angle(
            global_matrices,
            usable,
            name=f"{side}.global_rot_matrix",
        )
        theta_valid = np.broadcast_to(usable[:, None], (N_FRAMES, 15))
        pose[:, side_index] = _rotation_matrix_to_axis_angle(
            theta_matrices,
            theta_valid,
            name=f"{side}.theta_matrix",
        ).reshape(N_FRAMES, 45)
        shape[:, side_index] = _expect_shape(
            f"{side}.beta", hand.get("beta"), (N_FRAMES, 10)
        ).astype(np.float32)
        transl[:, side_index] = _expect_shape(
            f"{side}.t_hand", hand.get("t_hand"), (N_FRAMES, 3)
        ).astype(np.float32)
        boxes_api[:, side_index] = _expect_shape(
            f"bboxes.{side}", result.get("bboxes", {}).get(side), (N_FRAMES, 5)
        ).astype(np.float32)

    invalid = ~valid
    pose[invalid] = 0.0
    shape[invalid] = 0.0
    global_orient[invalid] = 0.0
    transl[invalid] = 0.0

    T_cam_from_world = _expect_shape(
        "camera_extrinsics",
        result.get("camera_extrinsics"),
        (N_FRAMES, 4, 4),
    ).astype(np.float32)
    T_world_from_cam = _expect_shape(
        "camera_extrinsics_inv",
        result.get("camera_extrinsics_inv"),
        (N_FRAMES, 4, 4),
    ).astype(np.float32)
    intrinsics_native = np.asarray(result.get("intrinsics_native"), dtype=np.float32)
    if intrinsics_native.size == 0 or not np.isfinite(intrinsics_native).all():
        raise ValueError("API intrinsics_native is empty or non-finite")

    return ApiWindow(
        mano_c={
            "pose": pose,
            "shape": shape,
            "global_orient": global_orient,
            "transl": transl,
        },
        valid=valid,
        detected=detected,
        empty_token=empty_token,
        observation_count=observation_count,
        bboxes_api=boxes_api,
        bboxes_fullimg=boxes_to_full_image(boxes_api, resize),
        T_cam_from_world=T_cam_from_world,
        T_world_from_cam=T_world_from_cam,
        intrinsics_native=intrinsics_native,
        fps=float(result.get("fps", 0.0)),
        camera_convention=str(result.get("camera_convention", "")),
    )


class ManoRootOffsetComputer:
    """Compute the MANO wrist offset for additive-translation conversion."""

    def __init__(self, assets_root: Path) -> None:
        import torch
        from manotorch.manolayer import ManoLayer

        if not assets_root.is_dir():
            raise FileNotFoundError(f"MANO assets root not found: {assets_root}")
        self.torch = torch
        self.layers = (
            ManoLayer(
                flat_hand_mean=True,
                side="left",
                mano_assets_root=str(assets_root),
                use_pca=False,
                ncomps=45,
            ),
            ManoLayer(
                flat_hand_mean=True,
                side="right",
                mano_assets_root=str(assets_root),
                use_pca=False,
                ncomps=45,
            ),
        )
        for layer in self.layers:
            layer.eval()

    def __call__(self, params: dict[str, np.ndarray]) -> np.ndarray:
        torch = self.torch
        frames = int(params["pose"].shape[0])
        offsets = np.zeros((frames, 2, 3), dtype=np.float32)
        with torch.no_grad():
            for side_index, layer in enumerate(self.layers):
                theta = np.concatenate(
                    [
                        params["global_orient"][:, side_index],
                        params["pose"][:, side_index],
                    ],
                    axis=-1,
                )
                output = layer(
                    torch.from_numpy(theta).float(),
                    torch.from_numpy(params["shape"][:, side_index]).float(),
                )
                offsets[:, side_index] = output.joints[:, 0].cpu().numpy()
        return offsets


def camera_to_world_mano(
    mano_c: dict[str, np.ndarray],
    T_w2c_raw: np.ndarray,
    valid: np.ndarray,
    root_offset_fn: Callable[[dict[str, np.ndarray]], np.ndarray],
) -> dict[str, np.ndarray]:
    """Convert additive MANO translations from camera to the dataset world.

    Translation conversion is done through the rendered wrist location, then
    the MANO wrist offset in the destination orientation is subtracted. This
    preserves the mesh exactly under the source package's raw camera transform.
    """
    frames = int(mano_c["pose"].shape[0])
    if T_w2c_raw.shape != (frames, 4, 4):
        raise ValueError(
            f"T_w2c_raw shape {T_w2c_raw.shape} != {(frames, 4, 4)}"
        )
    T_c2w = np.linalg.inv(np.asarray(T_w2c_raw, dtype=np.float64))
    R_c = Rotation.from_rotvec(
        np.asarray(mano_c["global_orient"], dtype=np.float64).reshape(-1, 3)
    ).as_matrix().reshape(frames, 2, 3, 3)
    R_w = np.einsum("fij,fhjk->fhik", T_c2w[:, :3, :3], R_c)
    global_orient_w = Rotation.from_matrix(R_w.reshape(-1, 3, 3)).as_rotvec()
    global_orient_w = global_orient_w.reshape(frames, 2, 3).astype(np.float32)
    mano_w = {
        "pose": np.asarray(mano_c["pose"], dtype=np.float32).copy(),
        "shape": np.asarray(mano_c["shape"], dtype=np.float32).copy(),
        "global_orient": global_orient_w,
        "transl": np.zeros((frames, 2, 3), dtype=np.float32),
    }

    offset_c = np.asarray(root_offset_fn(mano_c), dtype=np.float64)
    offset_w = np.asarray(root_offset_fn(mano_w), dtype=np.float64)
    if offset_c.shape != (frames, 2, 3) or offset_w.shape != (frames, 2, 3):
        raise ValueError("MANO root offset function returned an unexpected shape")
    wrist_c = offset_c + np.asarray(mano_c["transl"], dtype=np.float64)
    wrist_w = np.einsum(
        "fij,fhj->fhi", T_c2w[:, :3, :3], wrist_c
    ) + T_c2w[:, None, :3, 3]
    mano_w["transl"] = (wrist_w - offset_w).astype(np.float32)

    invalid = ~np.asarray(valid, dtype=bool)
    for value in mano_w.values():
        value[invalid] = 0.0
    return mano_w


def default_sidecar_dir(input_dir: Path) -> Path:
    if input_dir.name == "train" and input_dir.parent.name == "egodex":
        return input_dir.parents[2] / "zfc_mano_v1" / "egodex" / "train"
    return input_dir.parent / f"{input_dir.name}_zfc_mano_sidecars"


def _compression_kwargs() -> dict[str, Any]:
    return {
        "compression": "gzip",
        "compression_opts": 4,
        "shuffle": True,
        "chunks": True,
    }


def initialize_or_validate_sidecar(
    path: Path,
    info: SequenceInfo,
    *,
    server_url: str,
) -> None:
    if path.exists():
        with h5py.File(path, "r") as sidecar:
            if decode_h5_text(sidecar.attrs.get("schema", "")) != SIDECAR_SCHEMA:
                raise ValueError(f"{path}: incompatible sidecar schema")
            expected = {
                "source_size": info.source_size,
                "source_mtime_ns": info.source_mtime_ns,
                "length": info.length,
            }
            for key, value in expected.items():
                if int(sidecar.attrs.get(key, -1)) != int(value):
                    raise ValueError(
                        f"{path}: source fingerprint mismatch for {key}"
                    )
            if sidecar["mask/annotated_mask"].shape != (info.length,):
                raise ValueError(f"{path}: malformed annotated_mask")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists():
        temporary.unlink()
    try:
        with h5py.File(temporary, "w", libver="latest") as sidecar:
            sidecar.attrs["schema"] = SIDECAR_SCHEMA
            sidecar.attrs["created_at"] = utc_now()
            sidecar.attrs["source_path"] = str(info.source_path.resolve())
            sidecar.attrs["source_size"] = info.source_size
            sidecar.attrs["source_mtime_ns"] = info.source_mtime_ns
            sidecar.attrs["source_join_key"] = info.join_key
            sidecar.attrs["length"] = info.length
            sidecar.attrs["mano_source"] = MANO_SOURCE
            sidecar.attrs["server_url"] = server_url
            sidecar.attrs["protocol_version"] = ZfcInferClient.PROTOCOL_VERSION

            sidecar.create_dataset("K_fullimg", data=info.K_fullimg)
            sidecar.create_dataset(
                "source_frame_indices",
                data=np.asarray(
                    [ref.frame_index for ref in info.frame_refs], dtype=np.int64
                ),
                **_compression_kwargs(),
            )
            for group_name in ("mano_params_c", "mano_params_w"):
                group = sidecar.create_group(group_name)
                for name, tail in (
                    ("pose", (2, 45)),
                    ("shape", (2, 10)),
                    ("global_orient", (2, 3)),
                    ("transl", (2, 3)),
                ):
                    group.create_dataset(
                        name,
                        shape=(info.length, *tail),
                        dtype=np.float32,
                        fillvalue=0.0,
                        **_compression_kwargs(),
                    )
            mask = sidecar.create_group("mask")
            for name, tail in (
                ("annotated_mask", ()),
                ("hand_valid_mask", (2,)),
                ("hand_detected_mask", (2,)),
                ("hand_empty_token_mask", (2,)),
            ):
                mask.create_dataset(
                    name,
                    shape=(info.length, *tail),
                    dtype=np.bool_,
                    fillvalue=False,
                    **_compression_kwargs(),
                )
            sidecar.create_dataset(
                "observation_count",
                shape=(info.length, 2),
                dtype=np.int32,
                fillvalue=0,
                **_compression_kwargs(),
            )
            for name in (
                "bboxes_xyxy_score_api",
                "bboxes_xyxy_score_fullimg",
            ):
                sidecar.create_dataset(
                    name,
                    shape=(info.length, 2, 5),
                    dtype=np.float32,
                    fillvalue=0.0,
                    **_compression_kwargs(),
                )
            api = sidecar.create_group("api")
            api.create_dataset(
                "window_id",
                data=np.full(info.length, -1, dtype=np.int32),
                **_compression_kwargs(),
            )
            sidecar.create_group("windows")
            sidecar.flush()
        os.replace(temporary, path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def sidecar_annotated_mask(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as sidecar:
        return np.asarray(sidecar["mask/annotated_mask"], dtype=bool)


def write_sidecar_window(
    path: Path,
    plan: WindowPlan,
    api_window: ApiWindow,
    mano_w: dict[str, np.ndarray],
    resize: ResizeInfo,
    source_frame_indices: np.ndarray,
) -> None:
    real = plan.real_length
    window_name = f"start_{plan.start:06d}"
    with h5py.File(path, "r+") as sidecar:
        selection = slice(plan.start, plan.stop)
        for name in ("pose", "shape", "global_orient", "transl"):
            sidecar[f"mano_params_c/{name}"][selection] = api_window.mano_c[name][
                :real
            ]
            sidecar[f"mano_params_w/{name}"][selection] = mano_w[name]
        sidecar["mask/hand_valid_mask"][selection] = api_window.valid[:real]
        sidecar["mask/hand_detected_mask"][selection] = api_window.detected[:real]
        sidecar["mask/hand_empty_token_mask"][selection] = api_window.empty_token[
            :real
        ]
        sidecar["observation_count"][selection] = api_window.observation_count[:real]
        sidecar["bboxes_xyxy_score_api"][selection] = api_window.bboxes_api[:real]
        sidecar["bboxes_xyxy_score_fullimg"][selection] = (
            api_window.bboxes_fullimg[:real]
        )
        window_id = plan.start // N_FRAMES
        sidecar["api/window_id"][selection] = window_id

        windows = sidecar["windows"]
        if window_name in windows:
            del windows[window_name]
        window = windows.create_group(window_name)
        window.attrs["start"] = plan.start
        window.attrs["stop"] = plan.stop
        window.attrs["real_length"] = real
        window.attrs["completed_at"] = utc_now()
        window.attrs["source_fps"] = api_window.fps
        window.attrs["camera_convention"] = api_window.camera_convention
        window.attrs["original_height"] = resize.original_height
        window.attrs["original_width"] = resize.original_width
        window.attrs["input_height"] = resize.input_height
        window.attrs["input_width"] = resize.input_width
        window.attrs["scale_x"] = resize.scale_x
        window.attrs["scale_y"] = resize.scale_y
        window.attrs["pad_x"] = resize.pad_x
        window.attrs["pad_y"] = resize.pad_y
        window.create_dataset("request_frame_indices", data=source_frame_indices)
        window.create_dataset("K_api", data=resize.intrinsics)
        window.create_dataset("intrinsics_native", data=api_window.intrinsics_native)
        window.create_dataset(
            "T_cam_from_world", data=api_window.T_cam_from_world
        )
        window.create_dataset(
            "T_world_from_cam", data=api_window.T_world_from_cam
        )

        # Commit marker is written last. An interrupted earlier write is safely
        # re-run because its frames still appear unannotated on resume.
        sidecar.flush()
        sidecar["mask/annotated_mask"][selection] = True
        sidecar.attrs["updated_at"] = utc_now()
        sidecar.flush()


def _replace_dataset(group: h5py.Group, name: str, data: np.ndarray) -> None:
    if name in group:
        del group[name]
    group.create_dataset(name, data=data, **_compression_kwargs())


def materialize_training_copy(
    source_path: Path,
    sidecar_path: Path,
    output_path: Path,
    *,
    overwrite: bool,
) -> str:
    if output_path.resolve() in {source_path.resolve(), sidecar_path.resolve()}:
        raise ValueError("materialized output must differ from source and sidecar")
    if output_path.exists() and not overwrite:
        with h5py.File(output_path, "r") as existing:
            if (
                decode_h5_text(existing.attrs.get("mano_source", "")) == MANO_SOURCE
                and decode_h5_text(existing.attrs.get("zfc_source_path", ""))
                == str(source_path.resolve())
            ):
                return "already_materialized"
        raise FileExistsError(
            f"refusing to replace existing output without "
            f"--overwrite-materialized: {output_path}"
        )

    with h5py.File(sidecar_path, "r") as sidecar:
        annotated = np.asarray(sidecar["mask/annotated_mask"], dtype=bool)
        if not annotated.all():
            missing = int((~annotated).sum())
            raise ValueError(
                f"{sidecar_path}: cannot materialize with {missing} unlabeled frames"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    if temporary.exists():
        temporary.unlink()
    try:
        shutil.copy2(source_path, temporary)
        with h5py.File(sidecar_path, "r") as sidecar, h5py.File(
            temporary, "r+"
        ) as output:
            length = int(output.attrs["length"])
            if int(sidecar.attrs["length"]) != length:
                raise ValueError("source/sidecar length mismatch during materialization")
            for group_name in ("mano_params_c", "mano_params_w"):
                if group_name not in output:
                    raise KeyError(f"source is missing {group_name}")
                for name in ("pose", "shape", "global_orient", "transl"):
                    target = output[f"{group_name}/{name}"]
                    value = np.asarray(sidecar[f"{group_name}/{name}"])
                    if target.shape != value.shape:
                        raise ValueError(
                            f"{group_name}/{name} shape mismatch: "
                            f"{target.shape} vs {value.shape}"
                        )
                    target[...] = value

            mask_group = output.require_group("mask")
            zfc_valid = np.asarray(sidecar["mask/hand_valid_mask"], dtype=bool)
            if "hand_valid_mask" in mask_group:
                source_valid = np.asarray(mask_group["hand_valid_mask"], dtype=bool)
                if source_valid.shape != (length, 2):
                    raise ValueError("source hand_valid_mask has an unexpected shape")
            else:
                source_valid = np.ones((length, 2), dtype=bool)
            _replace_dataset(
                mask_group, "pre_zfc_hand_valid_mask", source_valid
            )
            _replace_dataset(mask_group, "zfc_valid_mask", zfc_valid)
            _replace_dataset(
                mask_group,
                "zfc_detected_mask",
                np.asarray(sidecar["mask/hand_detected_mask"], dtype=bool),
            )
            _replace_dataset(
                mask_group,
                "zfc_empty_token_mask",
                np.asarray(sidecar["mask/hand_empty_token_mask"], dtype=bool),
            )
            combined_valid = source_valid & zfc_valid
            if "hand_valid_mask" in mask_group:
                mask_group["hand_valid_mask"][...] = combined_valid
            else:
                _replace_dataset(mask_group, "hand_valid_mask", combined_valid)
            mask_group.attrs["has_mano"] = True

            output.attrs["mano_source"] = MANO_SOURCE
            output.attrs["zfc_source_path"] = str(source_path.resolve())
            output.attrs["zfc_sidecar_path"] = str(sidecar_path.resolve())
            output.attrs["zfc_materialized_at"] = utc_now()
            output.attrs["zfc_valid_hand_slots"] = int(combined_valid.sum())
            output.attrs["zfc_total_hand_slots"] = int(combined_valid.size)
            output.flush()
        os.replace(temporary, output_path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return "materialized"


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()


def collect_source_files(args: argparse.Namespace) -> list[Path]:
    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input directory not found: {input_dir}")
    if args.file:
        files = []
        for value in args.file:
            candidate = (input_dir / value).resolve()
            try:
                candidate.relative_to(input_dir)
            except ValueError as error:
                raise ValueError(f"--file escapes input directory: {value}") from error
            if not candidate.is_file():
                raise FileNotFoundError(f"selected H5 not found: {candidate}")
            files.append(candidate)
    else:
        files = sorted(input_dir.glob("*.h5"), key=numeric_sequence_key)
        files = files[args.start_file_index :]
        files = [
            path
            for global_index, path in enumerate(files)
            if global_index % args.num_shards == args.shard_index
        ]
        if not args.all_files:
            files = files[: args.max_files]
    if not files:
        raise FileNotFoundError("no EgoDex H5 files selected")
    return files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Checkpoint ZFC MANO annotations for packaged EgoDex H5 files."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument(
        "--sidecar-dir",
        type=Path,
        help="Default: sibling zfc_mano_v1/egodex/train directory.",
    )
    parser.add_argument(
        "--materialize-dir",
        type=Path,
        help="Optional directory for complete training-ready H5 copies.",
    )
    parser.add_argument(
        "--file",
        action="append",
        help="Specific filename relative to --input-dir; repeatable.",
    )
    parser.add_argument("--start-file-index", type=int, default=0)
    parser.add_argument("--max-files", type=int, default=1)
    parser.add_argument("--all-files", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--start-window-index", type=int, default=0)
    parser.add_argument(
        "--max-windows-per-file",
        type=int,
        default=1,
        help="Safe default is one 16-frame API request per selected file.",
    )
    parser.add_argument(
        "--all-windows",
        action="store_true",
        help="Cover every non-overlapping 16-frame chunk; required to materialize.",
    )
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--min-side", type=int, default=256)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument(
        "--mano-assets-root", type=Path, default=ROOT_DIR / "assets/mano_v1_2"
    )
    parser.add_argument("--overwrite-materialized", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--progress-jsonl",
        type=Path,
        help="Default: <sidecar-dir>/_progress.jsonl.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.start_file_index < 0:
        raise ValueError("--start-file-index must be non-negative")
    if args.max_files <= 0:
        raise ValueError("--max-files must be positive")
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must lie in [0, --num-shards)")
    if args.start_window_index < 0:
        raise ValueError("--start-window-index must be non-negative")
    if args.max_windows_per_file <= 0:
        raise ValueError("--max-windows-per-file must be positive")
    if args.materialize_dir is not None and not args.all_windows:
        raise ValueError("--materialize-dir requires --all-windows")
    if args.materialize_dir is not None and args.start_window_index != 0:
        raise ValueError("materialization requires --start-window-index=0")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args)
    args.input_dir = args.input_dir.resolve()
    sidecar_dir = (
        args.sidecar_dir.resolve()
        if args.sidecar_dir is not None
        else default_sidecar_dir(args.input_dir).resolve()
    )
    default_progress_name = (
        f"_progress_shard_{args.shard_index:03d}_of_{args.num_shards:03d}.jsonl"
        if args.num_shards > 1
        else "_progress.jsonl"
    )
    progress_path = (
        args.progress_jsonl.resolve()
        if args.progress_jsonl is not None
        else sidecar_dir / default_progress_name
    )
    files = collect_source_files(args)
    max_windows = None if args.all_windows else args.max_windows_per_file

    print(
        f"selected_files={len(files)} sidecar_dir={sidecar_dir} "
        f"progress_jsonl={progress_path}",
        flush=True,
    )
    if args.materialize_dir is not None:
        print(f"materialize_dir={args.materialize_dir.resolve()}", flush=True)
    if args.dry_run:
        planned_requests = 0
        preview: list[tuple[str, int, int]] = []
        for path in files:
            info = load_sequence_info(path)
            request_count = len(
                build_window_plans(
                    info.length,
                    start_window_index=args.start_window_index,
                    max_windows=max_windows,
                )
            )
            planned_requests += request_count
            if len(preview) < 10:
                preview.append((path.name, info.length, request_count))
        print(f"planned_api_requests={planned_requests}", flush=True)
        for name, length, request_count in preview:
            print(f"  {name}: frames={length} requests={request_count}")
        if len(files) > len(preview):
            print(f"  ... {len(files) - len(preview)} more files")
        return 0

    client = ZfcInferClient(
        server_url=args.server_url,
        timeout=args.timeout,
        retries=args.retries,
    )
    root_offset_fn = ManoRootOffsetComputer(args.mano_assets_root.resolve())
    completed_windows = 0
    skipped_windows = 0
    failed_windows = 0
    materialized_files = 0

    for file_index, source_path in enumerate(files, start=1):
        try:
            # Load and release one source at a time. Full train contains 14k+
            # packages, so retaining every frame URI/extrinsic in memory is not
            # viable for a long-running all-files job.
            info = load_sequence_info(source_path)
            sidecar_path = sidecar_dir / source_path.name
            initialize_or_validate_sidecar(
                sidecar_path,
                info,
                server_url=args.server_url,
            )
            plans = build_window_plans(
                info.length,
                start_window_index=args.start_window_index,
                max_windows=max_windows,
            )
            print(
                f"[{file_index}/{len(files)}] {source_path.name}: "
                f"{len(plans)} requested windows",
                flush=True,
            )
            for plan in plans:
                annotated = sidecar_annotated_mask(sidecar_path)
                if annotated[plan.start : plan.stop].all():
                    skipped_windows += 1
                    continue
                try:
                    real_refs = info.frame_refs[plan.start : plan.stop]
                    frames = decode_video_frames(real_refs)
                    if plan.real_length < N_FRAMES:
                        padding = np.repeat(
                            frames[-1:], N_FRAMES - plan.real_length, axis=0
                        )
                        frames = np.concatenate([frames, padding], axis=0)
                    resize = resize_and_pad_video(
                        frames,
                        info.K_fullimg,
                        min_side=args.min_side,
                        max_side=args.max_side,
                    )
                    result = client.infer(resize.video, resize.intrinsics)
                    if result is None:
                        raise RuntimeError("API attempts exhausted")
                    api_window = standardize_api_window(result, resize)
                    real = plan.real_length
                    mano_c_real = {
                        name: value[:real].copy()
                        for name, value in api_window.mano_c.items()
                    }
                    mano_w = camera_to_world_mano(
                        mano_c_real,
                        info.T_w2c_raw[plan.start : plan.stop],
                        api_window.valid[:real],
                        root_offset_fn,
                    )
                    request_frame_indices = np.asarray(
                        [info.frame_refs[index].frame_index for index in plan.request_indices],
                        dtype=np.int64,
                    )
                    write_sidecar_window(
                        sidecar_path,
                        plan,
                        api_window,
                        mano_w,
                        resize,
                        request_frame_indices,
                    )
                    completed_windows += 1
                    row = {
                        "time": utc_now(),
                        "status": "completed",
                        "source": str(info.source_path),
                        "sidecar": str(sidecar_path),
                        "start": plan.start,
                        "stop": plan.stop,
                        "valid_hand_slots": int(api_window.valid[:real].sum()),
                        "total_hand_slots": int(real * 2),
                    }
                    append_jsonl(progress_path, row)
                    print(
                        f"  frames {plan.start}:{plan.stop} complete; "
                        f"valid={row['valid_hand_slots']}/{row['total_hand_slots']}",
                        flush=True,
                    )
                except Exception as error:
                    failed_windows += 1
                    append_jsonl(
                        progress_path,
                        {
                            "time": utc_now(),
                            "status": "failed",
                            "source": str(info.source_path),
                            "sidecar": str(sidecar_path),
                            "start": plan.start,
                            "stop": plan.stop,
                            "error": f"{type(error).__name__}: {error}",
                        },
                    )
                    print(
                        f"  frames {plan.start}:{plan.stop} failed: {error}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if args.fail_fast:
                        raise

            if args.materialize_dir is not None:
                annotated = sidecar_annotated_mask(sidecar_path)
                if annotated.all():
                    output_path = args.materialize_dir.resolve() / info.source_path.name
                    status = materialize_training_copy(
                        info.source_path,
                        sidecar_path,
                        output_path,
                        overwrite=args.overwrite_materialized,
                    )
                    if status == "materialized":
                        materialized_files += 1
                    print(f"  {status}: {output_path}", flush=True)
                else:
                    failed_windows += 1
                    print(
                        f"  not materialized: {int((~annotated).sum())} frames missing",
                        file=sys.stderr,
                        flush=True,
                    )
        except Exception as error:
            failed_windows += 1
            print(
                f"[{file_index}/{len(files)}] {source_path.name} failed: {error}",
                file=sys.stderr,
                flush=True,
            )
            if args.fail_fast:
                raise

    print(
        "summary "
        f"completed_windows={completed_windows} "
        f"skipped_windows={skipped_windows} "
        f"failed_windows={failed_windows} "
        f"materialized_files={materialized_files}",
        flush=True,
    )
    return 1 if failed_windows else 0


if __name__ == "__main__":
    raise SystemExit(main())
