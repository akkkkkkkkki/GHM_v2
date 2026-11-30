from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np

from .rotations import axis_angle_to_matrix, rotation_6d_to_matrix
from .schema import MotionSequence


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MANO_ASSETS_ROOT = ROOT_DIR / "assets" / "mano_v1_2"
SUPPORTED_ADAPTERS = {
    "canonical_npz",
    "genhand_pt",
    "latentact_npy",
    "latentact_chunk_npy",
    "mdm_pt",
}


@dataclass(frozen=True)
class ManifestEntry:
    method: str
    condition_id: str
    rollout_id: str
    adapter: str
    prediction_path: Path
    fps: float
    gt_h5: Path | None = None
    gt_fps: float | None = None
    gt_start_frame: int = 0
    gt_stop_frame: int | None = None
    options: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ManifestEntry":
        required = (
            "method",
            "condition_id",
            "rollout_id",
            "adapter",
            "prediction_path",
            "fps",
        )
        missing = [key for key in required if key not in value]
        if missing:
            raise KeyError(f"Manifest entry is missing required fields: {missing}")
        adapter = str(value["adapter"])
        if adapter not in SUPPORTED_ADAPTERS:
            raise ValueError(
                f"Unsupported adapter {adapter!r}; choose from {sorted(SUPPORTED_ADAPTERS)}"
            )
        known = {
            *required,
            "gt_h5",
            "gt_fps",
            "gt_start_frame",
            "gt_stop_frame",
            "options",
        }
        inline_options = {key: item for key, item in value.items() if key not in known}
        nested_options = value.get("options", {})
        if not isinstance(nested_options, Mapping):
            raise TypeError("manifest options must be an object")
        options = {**nested_options, **inline_options}
        entry = cls(
            method=str(value["method"]),
            condition_id=str(value["condition_id"]),
            rollout_id=str(value["rollout_id"]),
            adapter=adapter,
            prediction_path=Path(str(value["prediction_path"])).expanduser().resolve(),
            fps=float(value["fps"]),
            gt_h5=(
                Path(str(value["gt_h5"])).expanduser().resolve()
                if value.get("gt_h5")
                else None
            ),
            gt_fps=float(value["gt_fps"]) if value.get("gt_fps") is not None else None,
            gt_start_frame=int(value.get("gt_start_frame", 0)),
            gt_stop_frame=(
                int(value["gt_stop_frame"])
                if value.get("gt_stop_frame") is not None
                else None
            ),
            options=options,
        )
        if not entry.prediction_path.is_file():
            raise FileNotFoundError(
                f"Prediction artifact does not exist: {entry.prediction_path}"
            )
        if entry.gt_h5 is not None and not entry.gt_h5.is_file():
            raise FileNotFoundError(f"GT H5 does not exist: {entry.gt_h5}")
        if entry.gt_start_frame < 0:
            raise ValueError("gt_start_frame must be non-negative")
        if (
            entry.gt_stop_frame is not None
            and entry.gt_stop_frame <= entry.gt_start_frame
        ):
            raise ValueError("gt_stop_frame must be greater than gt_start_frame")
        if not np.isfinite(entry.fps) or entry.fps <= 0:
            raise ValueError("fps must be finite and positive")
        if entry.gt_fps is not None and (
            not np.isfinite(entry.gt_fps) or entry.gt_fps <= 0
        ):
            raise ValueError("gt_fps must be finite and positive")
        return entry


class ManoDecoder:
    """Small cached CPU MANO decoder shared by all artifact adapters."""

    def __init__(
        self,
        mano_assets_root: str | Path = DEFAULT_MANO_ASSETS_ROOT,
        *,
        device: str = "cpu",
        chunk_size: int = 1024,
    ) -> None:
        import torch
        from manotorch.manolayer import ManoLayer

        self.torch = torch
        self.device = torch.device(device)
        self.chunk_size = int(chunk_size)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        root = str(Path(mano_assets_root).expanduser().resolve())
        kwargs = {
            "flat_hand_mean": True,
            "mano_assets_root": root,
            "use_pca": False,
            "ncomps": 45,
        }
        self.layers = [
            ManoLayer(side="left", **kwargs).to(self.device).eval(),
            ManoLayer(side="right", **kwargs).to(self.device).eval(),
        ]

    def decode_local_dual(self, pose: np.ndarray, shape: np.ndarray) -> np.ndarray:
        pose = np.asarray(pose, dtype=np.float32)
        shape = np.asarray(shape, dtype=np.float32)
        if pose.ndim == 4 and pose.shape[0] == 1:
            pose = pose[0]
        if shape.ndim == 4 and shape.shape[0] == 1:
            shape = shape[0]
        if pose.ndim != 3 or pose.shape[1:] != (2, 45):
            raise ValueError(f"Expected dual pose (T,2,45), got {pose.shape}")
        if shape.shape == (2, 10):
            shape = np.broadcast_to(shape[None], (len(pose), 2, 10))
        if shape.ndim != 3 or shape.shape != (len(pose), 2, 10):
            raise ValueError(f"Expected dual shape (T,2,10), got {shape.shape}")
        outputs: list[np.ndarray] = []
        with self.torch.inference_mode():
            for hand_index, layer in enumerate(self.layers):
                chunks: list[np.ndarray] = []
                for start in range(0, len(pose), self.chunk_size):
                    stop = min(start + self.chunk_size, len(pose))
                    hand_pose = self.torch.from_numpy(pose[start:stop, hand_index]).to(
                        self.device
                    )
                    zeros = self.torch.zeros(
                        (stop - start, 3), dtype=hand_pose.dtype, device=self.device
                    )
                    theta = self.torch.cat((zeros, hand_pose), dim=-1)
                    betas = self.torch.from_numpy(shape[start:stop, hand_index]).to(
                        self.device
                    )
                    chunks.append(layer(theta, betas).joints.detach().cpu().numpy())
                outputs.append(np.concatenate(chunks, axis=0))
        return np.stack(outputs, axis=1).astype(np.float64)

    def decode_local_right(self, pose: np.ndarray, shape: np.ndarray) -> np.ndarray:
        pose = np.asarray(pose, dtype=np.float32)
        shape = np.asarray(shape, dtype=np.float32)
        if pose.ndim == 3 and pose.shape[0] == 1:
            pose = pose[0]
        if shape.ndim == 3 and shape.shape[0] == 1:
            shape = shape[0]
        if pose.ndim != 2 or pose.shape[1] != 45:
            raise ValueError(f"Expected right pose (T,45), got {pose.shape}")
        if shape.shape == (10,):
            shape = np.broadcast_to(shape[None], (len(pose), 10))
        if shape.shape != (len(pose), 10):
            raise ValueError(f"Expected right shape (T,10), got {shape.shape}")
        layer = self.layers[1]
        chunks: list[np.ndarray] = []
        with self.torch.inference_mode():
            for start in range(0, len(pose), self.chunk_size):
                stop = min(start + self.chunk_size, len(pose))
                hand_pose = self.torch.from_numpy(pose[start:stop]).to(self.device)
                zeros = self.torch.zeros(
                    (stop - start, 3), dtype=hand_pose.dtype, device=self.device
                )
                theta = self.torch.cat((zeros, hand_pose), dim=-1)
                betas = self.torch.from_numpy(shape[start:stop]).to(self.device)
                chunks.append(layer(theta, betas).joints.detach().cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float64)


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _squeeze_leading_batch(value: Any, expected_ndim: int) -> np.ndarray:
    result = _as_numpy(value)
    if result.ndim == expected_ndim + 1 and result.shape[0] == 1:
        result = result[0]
    if result.ndim != expected_ndim:
        raise ValueError(f"Expected {expected_ndim} dimensions, got {result.shape}")
    return result


def _apply_root_transform(
    local_joints: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
) -> np.ndarray:
    if local_joints.shape[:2] != rotations.shape[:2] or rotations.shape[-2:] != (3, 3):
        raise ValueError(
            f"Root transform shape mismatch: {local_joints.shape}, {rotations.shape}"
        )
    if translations.shape != rotations.shape[:-2] + (3,):
        raise ValueError(
            f"Translation shape {translations.shape} does not match rotations {rotations.shape}"
        )
    return (
        np.einsum("thij,thkj->thki", rotations, local_joints - local_joints[:, :, :1]) + local_joints[:, :, :1] + translations[:, :, None]
    )


def _read_object_point(
    handle: h5py.File, options: Mapping[str, Any]
) -> np.ndarray | None:
    if options.get("object_point_m") is not None:
        point = np.asarray(options["object_point_m"], dtype=np.float64)
    elif options.get("object_point_path") is not None:
        point = np.asarray(np.load(str(options["object_point_path"])), dtype=np.float64)
    else:
        missing = [name for name in ("first_img", "xyzmap") if name not in handle]
        if missing:
            if bool(options.get("allow_missing_object_point", False)):
                return None
            raise KeyError(f"GT H5 is missing object-point inputs: {missing}")
        if "object_coord_ratio" in handle:
            ratio = np.asarray(handle["object_coord_ratio"], dtype=np.float64).reshape(
                -1
            )
        else:
            if bool(options.get("allow_missing_object_point", False)):
                return None
            raise KeyError(
                "GT H5 has no object_coord_ratio; provide object_point_m or object_point_path"
            )
        if ratio.shape != (2,) or not np.isfinite(ratio).all():
            raise ValueError(f"Invalid object_coord_ratio: {ratio}")
        image_height, image_width = handle["first_img"].shape[:2]
        map_height, map_width = handle["xyzmap"].shape[:2]
        image_x = min(max(int(round(ratio[0] * image_width)), 0), image_width - 1)
        image_y = min(max(int(round(ratio[1] * image_height)), 0), image_height - 1)
        map_x = min(
            max(int(round(image_x * map_width / image_width)), 0), map_width - 1
        )
        map_y = min(
            max(int(round(image_y * map_height / image_height)), 0), map_height - 1
        )
        point = np.asarray(handle["xyzmap"][map_y, map_x], dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all() or point[2] <= 0:
        raise ValueError(f"Invalid first-frame object point: {point}")
    return point


def _read_hand_valid(handle: h5py.File, length: int) -> np.ndarray:
    if "mask/hand_valid_mask" in handle:
        valid = np.asarray(handle["mask/hand_valid_mask"][:length], dtype=bool)
        if valid.shape != (min(length, handle["mask/hand_valid_mask"].shape[0]), 2):
            raise ValueError(f"Unexpected hand_valid_mask shape: {valid.shape}")
        if len(valid) < length:
            padded = np.zeros((length, 2), dtype=bool)
            padded[: len(valid)] = valid
            return padded
        return valid
    return np.ones((length, 2), dtype=bool)


def _valid_for_prediction(source_valid: np.ndarray, target_frames: int) -> np.ndarray:
    if len(source_valid) == target_frames:
        return source_valid.copy()
    indices = np.rint(
        np.linspace(0.0, max(len(source_valid) - 1, 0), target_frames)
    ).astype(np.int64)
    return source_valid[indices]


def _h5_path_from_artifact(payload: Mapping[str, Any], entry: ManifestEntry) -> Path:
    if entry.gt_h5 is not None:
        return entry.gt_h5
    for key in ("source_path", "sample_path", "h5"):
        value = payload.get(key)
        if isinstance(value, (str, Path)) and str(value):
            path = Path(str(value).split("#", 1)[0]).expanduser().resolve()
            if path.is_file():
                return path
    raise ValueError(
        f"Cannot infer gt_h5 for {entry.prediction_path}; add gt_h5 to the manifest"
    )


def _slice_bounds(total: int, start: int, stop: int | None) -> tuple[int, int]:
    resolved_stop = total if stop is None else min(stop, total)
    if start >= resolved_stop:
        raise ValueError(
            f"Empty GT frame range [{start}, {resolved_stop}) for length {total}"
        )
    return start, resolved_stop


def load_h5_ground_truth(
    h5_path: str | Path,
    *,
    condition_id: str,
    fps: float,
    decoder: ManoDecoder,
    start_frame: int = 0,
    stop_frame: int | None = None,
    options: Mapping[str, Any] | None = None,
) -> MotionSequence:
    options = options or {}
    h5_path = Path(h5_path).expanduser().resolve()
    with h5py.File(h5_path, "r") as handle:
        if "mano_params_c" not in handle or "T_w2c_raw" not in handle:
            raise KeyError(f"{h5_path} requires mano_params_c and T_w2c_raw")
        total = int(handle["mano_params_c/pose"].shape[0])
        start, stop = _slice_bounds(total, start_frame, stop_frame)
        pose = np.asarray(handle["mano_params_c/pose"][start:stop], dtype=np.float64)
        shape = np.asarray(handle["mano_params_c/shape"][start:stop], dtype=np.float64)
        orient_c = np.asarray(
            handle["mano_params_c/global_orient"][start:stop], dtype=np.float64
        )
        transl_c = np.asarray(
            handle["mano_params_c/transl"][start:stop], dtype=np.float64
        )
        transforms = np.asarray(handle["T_w2c_raw"][:], dtype=np.float64)
        if len(transforms) < stop or transforms.shape[-2:] != (4, 4):
            raise ValueError(f"Unexpected T_w2c_raw shape: {transforms.shape}")
        camera_to_c0 = transforms[0][None] @ np.linalg.inv(transforms[start:stop])
        root_rotation_c = axis_angle_to_matrix(orient_c)
        root_rotation_c0 = camera_to_c0[:, None, :3, :3] @ root_rotation_c
        full_valid = _read_hand_valid(handle, total)
        valid = full_valid[start:stop]
        object_point = _read_object_point(handle, options)
        source_fps = float(handle.attrs.get("source_fps", fps))
        h5_fps = float(handle.attrs.get("fps", fps))
        source_video_group = str(
            handle.attrs.get("holoassist_source_video_group", condition_id)
        )
        source_action_group = str(
            handle.attrs.get("holoassist_source_action_group", condition_id)
        )

    local_joints = decoder.decode_local_dual(pose, shape)
    # MANO rotates around its nonzero local wrist. Decode in the source camera
    # first, then transform the complete points into C0. Composing only the
    # rotation and translation parameters drops (R_camera - I) @ local_wrist.
    joints_c = _apply_root_transform(local_joints, root_rotation_c, transl_c)
    joints_c0 = (
        np.einsum("tij,thkj->thki", camera_to_c0[:, :3, :3], joints_c)
        + camera_to_c0[:, None, None, :3, 3]
    )
    return MotionSequence(
        condition_id=condition_id,
        method="ground_truth",
        rollout_id="gt",
        fps=fps,
        joints_m=joints_c0,
        global_orient=root_rotation_c0,
        hand_valid=valid,
        object_point_m=object_point,
        source_path=str(h5_path),
        metadata={
            "coordinate_frame": "fixed_first_camera_c0",
            "frame_range": [start, stop],
            "source_fps": source_fps,
            "h5_fps": h5_fps,
            "source_video_group": source_video_group,
            "source_action_group": source_action_group,
        },
    )


def _torch_load(path: Path) -> Mapping[str, Any]:
    import torch

    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected a mapping in {path}, got {type(value).__name__}")
    return value


def _load_source_valid_and_object(
    h5_path: Path, options: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray | None]:
    with h5py.File(h5_path, "r") as handle:
        length = int(handle["mano_params_c/pose"].shape[0])
        return _read_hand_valid(handle, length), _read_object_point(handle, options)


def _load_genhand(
    entry: ManifestEntry, decoder: ManoDecoder
) -> tuple[MotionSequence, Path]:
    payload = _torch_load(entry.prediction_path)
    decode = payload.get("decode_dict")
    if not isinstance(decode, Mapping):
        raise KeyError(f"{entry.prediction_path} has no decode_dict")
    h5_path = _h5_path_from_artifact(payload, entry)
    pose = _squeeze_leading_batch(decode["hand_pose"], 3).astype(np.float64)
    shape = _squeeze_leading_batch(decode["betas"], 3).astype(np.float64)
    frames = len(pose)
    with h5py.File(h5_path, "r") as handle:
        anchor_orient = np.asarray(
            handle["mano_params_c/global_orient"][0], dtype=np.float64
        )
        anchor_translation = np.asarray(
            handle["mano_params_c/transl"][0], dtype=np.float64
        )
    if "global_orient_c0" in decode:
        orient_c0 = axis_angle_to_matrix(
            _squeeze_leading_batch(decode["global_orient_c0"], 3)
        )
        orientation_source = "decode_dict.global_orient_c0"
    elif "delta_global_orient_c0" in decode:
        delta = axis_angle_to_matrix(
            _squeeze_leading_batch(decode["delta_global_orient_c0"], 3)
        )
        orient_c0 = axis_angle_to_matrix(anchor_orient)[None] @ delta
        orientation_source = "anchor_R @ decode_dict.delta_global_orient_c0"
    else:
        raise KeyError(
            "GenHand prediction lacks global_orient_c0/delta_global_orient_c0; "
            "moving-camera global_orient is not valid for this metric"
        )
    if "transl_c0" in decode:
        translation_c0 = _squeeze_leading_batch(decode["transl_c0"], 3).astype(
            np.float64
        )
        translation_source = "decode_dict.transl_c0"
    elif "transl_vel_c0" in decode:
        increments = _squeeze_leading_batch(decode["transl_vel_c0"], 3).astype(
            np.float64
        )
        increments = increments.copy()
        increments[0] = 0.0
        translation_c0 = anchor_translation[None] + np.cumsum(increments, axis=0)
        translation_source = "GT frame-0 anchor + cumsum(transl_vel_c0)"
    else:
        raise KeyError("GenHand prediction lacks transl_c0/transl_vel_c0")
    if len(translation_c0) != frames:
        raise ValueError("GenHand pose and camera-0 translation lengths differ")
    local_joints = decoder.decode_local_dual(pose, shape)
    joints = _apply_root_transform(local_joints, orient_c0, translation_c0)
    source_valid, object_point = _load_source_valid_and_object(h5_path, entry.options)
    valid = _valid_for_prediction(source_valid, frames)
    prediction = MotionSequence(
        condition_id=entry.condition_id,
        method=entry.method,
        rollout_id=entry.rollout_id,
        fps=entry.fps,
        joints_m=joints,
        global_orient=orient_c0,
        hand_valid=valid,
        object_point_m=object_point,
        source_path=str(entry.prediction_path),
        metadata={
            "adapter": entry.adapter,
            "coordinate_frame": "fixed_first_camera_c0",
            "orientation_source": orientation_source,
            "translation_source": translation_source,
        },
    )
    return prediction, h5_path


def _params_c0_sequence(
    params: Mapping[str, Any],
    *,
    condition_id: str,
    method: str,
    rollout_id: str,
    fps: float,
    object_point: np.ndarray | None,
    valid: np.ndarray,
    source_path: str,
    decoder: ManoDecoder,
    metadata: Mapping[str, Any],
) -> MotionSequence:
    pose_key = "pose" if "pose" in params else "hand_pose"
    shape_key = "shape" if "shape" in params else "betas"
    pose = _squeeze_leading_batch(params[pose_key], 3).astype(np.float64)
    shape = _squeeze_leading_batch(params[shape_key], 3).astype(np.float64)
    orient = axis_angle_to_matrix(_squeeze_leading_batch(params["global_orient"], 3))
    translation = _squeeze_leading_batch(params["transl"], 3).astype(np.float64)
    local_joints = decoder.decode_local_dual(pose, shape)
    joints = _apply_root_transform(local_joints, orient, translation)
    return MotionSequence(
        condition_id=condition_id,
        method=method,
        rollout_id=rollout_id,
        fps=fps,
        joints_m=joints,
        global_orient=orient,
        hand_valid=_valid_for_prediction(valid, len(pose)),
        object_point_m=object_point,
        source_path=source_path,
        metadata=metadata,
    )


def _load_mdm(
    entry: ManifestEntry, decoder: ManoDecoder
) -> tuple[MotionSequence, MotionSequence | None, Path]:
    payload = _torch_load(entry.prediction_path)
    params = payload.get("prediction_mano_c0", payload.get("mano_params_c0"))
    if not isinstance(params, Mapping):
        raise KeyError(
            f"{entry.prediction_path} lacks prediction_mano_c0/mano_params_c0"
        )
    h5_path = _h5_path_from_artifact(payload, entry)
    source_valid, object_point = _load_source_valid_and_object(h5_path, entry.options)
    prediction = _params_c0_sequence(
        params,
        condition_id=entry.condition_id,
        method=entry.method,
        rollout_id=entry.rollout_id,
        fps=entry.fps,
        object_point=object_point,
        valid=source_valid,
        source_path=str(entry.prediction_path),
        decoder=decoder,
        metadata={
            "adapter": entry.adapter,
            "coordinate_frame": "fixed_first_camera_c0",
        },
    )
    artifact_gt = None
    if entry.options.get("gt_source", "h5") == "artifact":
        gt_params = payload.get("ground_truth_mano_c0")
        if not isinstance(gt_params, Mapping):
            raise KeyError(
                "gt_source=artifact but MDM artifact has no ground_truth_mano_c0"
            )
        artifact_gt = _params_c0_sequence(
            gt_params,
            condition_id=entry.condition_id,
            method="ground_truth",
            rollout_id="gt",
            fps=entry.gt_fps or entry.fps,
            object_point=object_point,
            valid=source_valid,
            source_path=str(entry.prediction_path),
            decoder=decoder,
            metadata={
                "adapter": entry.adapter,
                "coordinate_frame": "fixed_first_camera_c0",
                "gt_source": "artifact",
            },
        )
    return prediction, artifact_gt, h5_path


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def _load_latentact(
    entry: ManifestEntry, decoder: ManoDecoder
) -> tuple[MotionSequence, Path]:
    motion = np.asarray(np.load(entry.prediction_path), dtype=np.float64)
    if motion.ndim == 3 and motion.shape[0] == 1:
        motion = motion[0]
    if motion.ndim != 2 or motion.shape[1] < 70:
        raise ValueError(
            f"LatentAct predicted_motion must have shape (T,D>=70), got {motion.shape}"
        )
    metadata_path = (
        Path(
            str(
                entry.options.get(
                    "metadata_path", entry.prediction_path.with_name("metadata.json")
                )
            )
        )
        .expanduser()
        .resolve()
    )
    metadata = _read_json(metadata_path) if metadata_path.is_file() else {}
    h5_path = _h5_path_from_artifact(metadata, entry)
    source_valid, h5_object_point = _load_source_valid_and_object(
        h5_path, entry.options
    )
    contact_path = entry.prediction_path.with_name("contact_point_3d.npy")
    object_point = (
        np.asarray(np.load(contact_path), dtype=np.float64).reshape(-1)
        if contact_path.is_file()
        else h5_object_point
    )
    if h5_object_point is None:
        raise ValueError(
            "LatentAct evaluation requires a shared H5 object/contact point; "
            "object-free datasets are not a valid LatentAct contact protocol"
        )
    if not np.allclose(object_point, h5_object_point, atol=2e-3, rtol=0.0):
        raise ValueError(
            "LatentAct contact point and H5 first-frame object point disagree: "
            f"{object_point.tolist()} vs {h5_object_point.tolist()}"
        )

    hand_rotation = axis_angle_to_matrix(motion[:, :3])
    if bool(entry.options.get("use_predicted_camera_rotation", False)):
        camera_rotation = rotation_6d_to_matrix(motion[:, 61:67])
        camera_rotation_source = "predicted motion[-9:-3]"
    else:
        camera_rotation = np.broadcast_to(np.eye(3), (len(motion), 3, 3)).copy()
        camera_rotation_source = "identity (released demo default)"
    root_rotation = camera_rotation @ hand_rotation
    root_translation = (
        np.einsum("tij,tj->ti", camera_rotation, motion[:, 58:61]) + motion[:, 67:70]
    )
    offset: np.ndarray | None = None
    if entry.options.get("translation_offset_m") is not None:
        offset = np.asarray(entry.options["translation_offset_m"], dtype=np.float64)
    elif entry.options.get("translation_offset_path") is not None:
        offset = np.asarray(
            np.load(str(entry.options["translation_offset_path"])), dtype=np.float64
        )
    if offset is not None:
        if offset.shape == (3,):
            root_translation = root_translation + offset[None]
        elif offset.shape == (len(motion), 3) and bool(
            entry.options.get("allow_per_frame_translation_alignment", False)
        ):
            root_translation = root_translation + offset
        else:
            raise ValueError(
                "LatentAct metric translation offset must be one fixed (3,) vector. "
                "Per-frame alignment is rejected unless explicitly enabled because it "
                "removes the trajectory being evaluated."
            )

    local_right = decoder.decode_local_right(motion[:, 3:48], motion[:, 48:58])
    # Match LatentAct's MANO decode exactly: MANO global orientation rotates
    # about the wrist, then the predicted camera transform rotates the whole
    # translated hand about the camera origin.
    wrist = local_right[:, :1]
    mano_joints = (
        np.einsum("tij,tkj->tki", hand_rotation, local_right - wrist) + wrist
    )
    right_joints = (
        np.einsum(
            "tij,tkj->tki",
            camera_rotation,
            mano_joints + motion[:, None, 58:61],
        )
        + motion[:, None, 67:70]
    )
    joints = np.zeros((len(motion), 2, right_joints.shape[1], 3), dtype=np.float64)
    orientations = np.broadcast_to(np.eye(3), (len(motion), 2, 3, 3)).copy()
    joints[:, 1] = right_joints
    orientations[:, 1] = root_rotation
    valid = np.zeros((len(motion), 2), dtype=bool)
    valid[:, 1] = _valid_for_prediction(source_valid, len(motion))[:, 1]
    prediction = MotionSequence(
        condition_id=entry.condition_id,
        method=entry.method,
        rollout_id=entry.rollout_id,
        fps=entry.fps,
        joints_m=joints,
        global_orient=orientations,
        hand_valid=valid,
        object_point_m=object_point,
        source_path=str(entry.prediction_path),
        metadata={
            "adapter": entry.adapter,
            "coordinate_frame": "fixed first-image/reference camera",
            "hand_scope": "right_only",
            "camera_rotation_source": camera_rotation_source,
            "fixed_translation_offset_applied": offset is not None
            and offset.shape == (3,),
        },
    )
    return prediction, h5_path


def _chunk_array_path(
    metadata_path: Path,
    metadata: Mapping[str, Any],
    key: str,
    default_name: str,
) -> Path:
    value = metadata.get(key, default_name)
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = metadata_path.parent / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"LatentAct chunk metadata references missing {key}: {path}")
    return path


def assemble_latentact_chunks(
    motion: np.ndarray,
    window_starts: np.ndarray,
    target_segments: np.ndarray,
    camera_transforms: np.ndarray,
    decoder: ManoDecoder,
    *,
    use_predicted_camera_rotation: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble raw 30-frame LatentAct windows in the action's first camera.

    ``target_segments`` says which global interval each model call supplies.
    This supports a final overlapping fallback window without blending or
    aligning any predicted hand trajectory to GT/contact geometry.
    """

    motion = np.asarray(motion, dtype=np.float64)
    starts = np.asarray(window_starts, dtype=np.int64).reshape(-1)
    segments = np.asarray(target_segments, dtype=np.int64)
    transforms = np.asarray(camera_transforms, dtype=np.float64)
    if motion.ndim != 3 or motion.shape[-1] < 70:
        raise ValueError(f"Expected LatentAct chunks (B,T,D>=70), got {motion.shape}")
    batch_size, window_size = motion.shape[:2]
    if starts.shape != (batch_size,) or segments.shape != (batch_size, 2):
        raise ValueError(
            "Chunk starts/segments do not match prediction batch: "
            f"motion={motion.shape}, starts={starts.shape}, segments={segments.shape}"
        )
    if transforms.ndim != 3 or transforms.shape[1:] != (4, 4):
        raise ValueError(f"Expected camera transforms (T,4,4), got {transforms.shape}")
    expected_start = 0
    for index, (target_start, target_stop) in enumerate(segments.tolist()):
        model_start = int(starts[index])
        if target_start != expected_start or target_stop <= target_start:
            raise ValueError(
                f"Target segments must be consecutive from zero, got {segments.tolist()}"
            )
        if target_start < model_start or target_stop > model_start + window_size:
            raise ValueError(
                f"Target [{target_start},{target_stop}) is outside model window "
                f"[{model_start},{model_start + window_size})"
            )
        if model_start < 0 or model_start >= len(transforms):
            raise ValueError(f"Window start {model_start} is outside camera transforms")
        expected_start = target_stop
    sequence_length = expected_start

    flat = motion.reshape(batch_size * window_size, -1)
    local = decoder.decode_local_right(flat[:, 3:48], flat[:, 48:58]).reshape(
        batch_size, window_size, -1, 3
    )
    hand_rotation = axis_angle_to_matrix(flat[:, :3]).reshape(
        batch_size, window_size, 3, 3
    )
    if use_predicted_camera_rotation:
        camera_rotation = rotation_6d_to_matrix(flat[:, 61:67]).reshape(
            batch_size, window_size, 3, 3
        )
    else:
        camera_rotation = np.broadcast_to(
            np.eye(3), (batch_size, window_size, 3, 3)
        ).copy()
    root_rotation = camera_rotation @ hand_rotation
    root_translation = (
        np.einsum("btij,btj->bti", camera_rotation, motion[:, :, 58:61])
        + motion[:, :, 67:70]
    )
    wrist = local[:, :, :1]
    mano_joints = (
        np.einsum("btij,btkj->btki", hand_rotation, local - wrist) + wrist
    )
    window_joints = (
        np.einsum(
            "btij,btkj->btki",
            camera_rotation,
            mano_joints + motion[:, :, None, 58:61],
        )
        + motion[:, :, None, 67:70]
    )

    joint_count = int(window_joints.shape[2])
    right_joints = np.empty((sequence_length, joint_count, 3), dtype=np.float64)
    right_orient = np.empty((sequence_length, 3, 3), dtype=np.float64)
    first_camera = transforms[0]
    for index, (target_start, target_stop) in enumerate(segments.tolist()):
        model_start = int(starts[index])
        first_from_window = first_camera @ np.linalg.inv(transforms[model_start])
        local_start = target_start - model_start
        local_stop = target_stop - model_start
        current_joints = window_joints[index, local_start:local_stop]
        right_joints[target_start:target_stop] = (
            np.einsum("ij,tkj->tki", first_from_window[:3, :3], current_joints)
            + first_from_window[:3, 3]
        )
        right_orient[target_start:target_stop] = (
            first_from_window[:3, :3]
            @ root_rotation[index, local_start:local_stop]
        )
    return right_joints, right_orient


def _load_latentact_chunks(
    entry: ManifestEntry, decoder: ManoDecoder
) -> tuple[MotionSequence, Path]:
    metadata_path = Path(
        str(entry.options.get("metadata_path", entry.prediction_path.with_name("metadata.json")))
    ).expanduser().resolve()
    metadata = _read_json(metadata_path)
    if metadata.get("protocol") != "latentact_full_action_direct_chunk_v1":
        raise ValueError(
            f"Unsupported LatentAct chunk protocol in {metadata_path}: "
            f"{metadata.get('protocol')!r}"
        )
    h5_path = _h5_path_from_artifact(metadata, entry)
    source_valid, object_point = _load_source_valid_and_object(h5_path, entry.options)
    if object_point is None:
        raise ValueError("LatentAct chunk comparison requires a shared H5 object point")
    motion = np.asarray(np.load(entry.prediction_path), dtype=np.float64)
    starts = np.load(
        _chunk_array_path(metadata_path, metadata, "window_starts_path", "window_starts.npy")
    )
    segments = np.load(
        _chunk_array_path(metadata_path, metadata, "target_segments_path", "target_segments.npy")
    )
    transforms = np.load(
        _chunk_array_path(metadata_path, metadata, "camera_transforms_path", "camera_transforms.npy")
    )
    use_predicted_camera_rotation = bool(
        entry.options.get(
            "use_predicted_camera_rotation",
            metadata.get("use_predicted_camera_rotation", True),
        )
    )
    right_joints, right_orient = assemble_latentact_chunks(
        motion,
        starts,
        segments,
        transforms,
        decoder,
        use_predicted_camera_rotation=use_predicted_camera_rotation,
    )
    frames, joint_count = right_joints.shape[:2]
    joints = np.zeros((frames, 2, joint_count, 3), dtype=np.float64)
    orient = np.broadcast_to(np.eye(3), (frames, 2, 3, 3)).copy()
    valid = np.zeros((frames, 2), dtype=bool)
    joints[:, 1] = right_joints
    orient[:, 1] = right_orient
    valid[:, 1] = _valid_for_prediction(source_valid, frames)[:, 1]
    prediction = MotionSequence(
        condition_id=entry.condition_id,
        method=entry.method,
        rollout_id=entry.rollout_id,
        fps=entry.fps,
        joints_m=joints,
        global_orient=orient,
        hand_valid=valid,
        object_point_m=object_point,
        source_path=str(entry.prediction_path),
        metadata={
            "adapter": entry.adapter,
            "coordinate_frame": "fixed_first_camera_c0",
            "hand_scope": "right_only",
            "window_starts": np.asarray(starts, dtype=int).tolist(),
            "target_segments": np.asarray(segments, dtype=int).tolist(),
            "posthoc_contact_registration": False,
            "window_blending": False,
            "camera_rotation_source": (
                "predicted motion[-9:-3]"
                if use_predicted_camera_rotation
                else "identity"
            ),
        },
    )
    return prediction, h5_path


def load_entry(
    entry: ManifestEntry,
    decoder: ManoDecoder,
    *,
    ground_truth_override: MotionSequence | None = None,
) -> tuple[MotionSequence, MotionSequence]:
    artifact_gt: MotionSequence | None = None
    if entry.adapter == "canonical_npz":
        prediction = MotionSequence.load_npz(
            entry.prediction_path,
            method=entry.method,
            condition_id=entry.condition_id,
            rollout_id=entry.rollout_id,
            fps=entry.fps,
            metadata={"adapter": entry.adapter},
        )
        if ground_truth_override is not None:
            if ground_truth_override.condition_id != entry.condition_id:
                raise ValueError(
                    "ground_truth_override condition does not match manifest entry: "
                    f"{ground_truth_override.condition_id!r} vs {entry.condition_id!r}"
                )
            return prediction, ground_truth_override
        if entry.gt_h5 is None:
            gt_npz = entry.options.get("gt_npz")
            if not gt_npz:
                raise ValueError("canonical_npz requires gt_h5 or options.gt_npz")
            ground_truth = MotionSequence.load_npz(
                gt_npz,
                method="ground_truth",
                condition_id=entry.condition_id,
                rollout_id="gt",
                fps=entry.gt_fps or entry.fps,
            )
            return prediction, ground_truth
        h5_path = entry.gt_h5
    elif entry.adapter == "genhand_pt":
        prediction, h5_path = _load_genhand(entry, decoder)
    elif entry.adapter == "mdm_pt":
        prediction, artifact_gt, h5_path = _load_mdm(entry, decoder)
    elif entry.adapter == "latentact_npy":
        prediction, h5_path = _load_latentact(entry, decoder)
    elif entry.adapter == "latentact_chunk_npy":
        prediction, h5_path = _load_latentact_chunks(entry, decoder)
    else:  # pragma: no cover - ManifestEntry validation protects this branch.
        raise AssertionError(entry.adapter)

    if ground_truth_override is not None:
        if ground_truth_override.condition_id != entry.condition_id:
            raise ValueError(
                "ground_truth_override condition does not match manifest entry: "
                f"{ground_truth_override.condition_id!r} vs {entry.condition_id!r}"
            )
        return prediction, ground_truth_override
    if artifact_gt is not None:
        return prediction, artifact_gt
    ground_truth = load_h5_ground_truth(
        h5_path,
        condition_id=entry.condition_id,
        fps=entry.gt_fps or entry.fps,
        decoder=decoder,
        start_frame=entry.gt_start_frame,
        stop_frame=entry.gt_stop_frame,
        options=entry.options,
    )
    return prediction, ground_truth


def load_manifest(path: str | Path) -> list[ManifestEntry]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        values = [
            json.loads(line)
            for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    else:
        payload = json.loads(text)
        values = payload.get("entries") if isinstance(payload, dict) else payload
    if not isinstance(values, list) or not values:
        raise ValueError(f"Manifest must contain a non-empty entry list: {path}")
    return [ManifestEntry.from_mapping(value) for value in values]
