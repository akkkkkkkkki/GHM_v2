"""Pack SHOW3D hand tracks into GENHAND v6-style joints-only HDF5 files.

SHOW3D provides UmeTrack landmarks instead of MANO parameters.  This writer
keeps the current GENHAND batch contract by storing real 3D joints alongside
zero-filled MANO placeholders and setting ``has_mano=False``.

Important source-data details handled here:

* video/calibration metadata comes from the main SHOW3D release while hand
  landmarks come from the separately released v2 hand-pose tree;
* released video frames are joined to hand poses by ``agt_frame_id`` and v2's
  released-frame ``index`` is checked independently;
* v2's corrected per-subject landmark scale is used (v1 is systematically
  undersized and must not be used for supervision or bounding boxes);
* SHOW3D millimetres are converted to metres;
* its moving, body-mounted rig frame is retained as the package ``world``
  frame and is explicitly labelled as non-physical in the metadata;
* rig-relative camera motion is retained for geometry, but temporal/global
  supervision and camera-motion conditioning are disabled;
* UmeTrack landmarks are reordered to MANO21 semantics.  UmeTrack has no MANO
  thumb-proximal landmark, so a finite interpolation is stored at joint 1 but
  that joint is always excluded from supervision;
* each headset view becomes an independent sample with aligned MP4 frame URIs.

The source tree is read-only.  Outputs are written through temporary files and
validated before atomic publication.  Full conversion is intentionally left to
an explicit command because the local hand-pose JSON tree is tens of gigabytes.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np


DEFAULT_SHOW3D_ROOT = Path("/inspire/dataset/show3d")
DEFAULT_DATASET_ROOT = DEFAULT_SHOW3D_ROOT / "v1copy"
DEFAULT_HAND_POSE_ROOT = DEFAULT_SHOW3D_ROOT / "v2-handpose" / "v2"
DEFAULT_HAND_POSE_VERSION = "v2"
DEFAULT_EXPORT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6/show3d"
)
DEFAULT_REBUILD_ROOT = DEFAULT_EXPORT_ROOT.parent / "show3d_rebuild_v3_staging"
SOURCE_HAND_KEYS = ("0", "1")
CAMERAS = ("headset0", "headset1")
CAMERA_TO_INDEX = {camera: index for index, camera in enumerate(CAMERAS)}

SOURCE_LANDMARK_COUNT = 21
MANO_JOINT_COUNT = 21
MISSING_MANO_THUMB_PROXIMAL = 1
SOURCE_TO_MANO = (
    5,     # wrist
    None,  # thumb proximal: absent from UmeTrack
    6,     # thumb intermediate
    7,     # thumb distal
    0,     # thumb tip
    8, 9, 10, 1,       # index
    11, 12, 13, 2,     # middle
    14, 15, 16, 3,     # ring
    17, 18, 19, 4,     # pinky
)
MANO_JOINT_NAMES = (
    "wrist",
    "thumb_proximal_missing",
    "thumb_intermediate",
    "thumb_distal",
    "thumb_tip",
    "index_proximal",
    "index_intermediate",
    "index_distal",
    "index_tip",
    "middle_proximal",
    "middle_intermediate",
    "middle_distal",
    "middle_tip",
    "ring_proximal",
    "ring_intermediate",
    "ring_distal",
    "ring_tip",
    "pinky_proximal",
    "pinky_intermediate",
    "pinky_distal",
    "pinky_tip",
)

BBOX_EXPANSION = 1.5
SCHEMA_VERSION = "genhand_show3d_joints_v3"
MANIFEST_SCHEMA_VERSION = "show3d_export_manifest_v2"
LAYOUT_VERSION = "genhand_ego_v6"
EPS_DEPTH_M = 1e-6
TIMESTAMP_TOLERANCE_S = 1e-5
SOURCE_PROJECTION_TOLERANCE_PX = 2e-3
DEFAULT_SOURCE_FPS = 60.0
DEFAULT_TEST_SUBJECTS = ("ASC023", "LSU826", "LYA722", "MHA016")
FIRST_IMG_SCHEMA_VERSION = "show3d_first_img_v1"


@dataclass(frozen=True)
class SceneSpec:
    subject_id: str
    scene_id: str
    split: str
    pose_path: Path
    scene_dir: Path
    caption_path: Path
    source_scene_idx: int = 0
    source_num_frames: int = 0
    declared_num_frames: int = 0
    activity: str = ""
    declared_fps: float = 0.0
    has_hand_pose: bool = True
    available_cameras: tuple[str, ...] = CAMERAS
    hand_pose_version: str = "unknown"
    source_split: str = "train"


@dataclass(frozen=True)
class BuildOptions:
    output_root: Path
    cameras: tuple[str, ...]
    frame_step: int
    confidence_threshold: float
    overwrite: bool
    adjust_first_frame: bool = False
    first_frame_min_ratio: float = 0.3
    first_frame_max_search: int = 200
    include_first_img: bool = False


@dataclass
class PackageResult:
    subject_id: str
    scene_id: str
    split: str
    camera: str
    output: str
    status: str
    frames: int = 0
    valid_left_frames: int = 0
    valid_right_frames: int = 0
    valid_bbox_slots: int = 0
    synthesized_camera_frames: int = 0
    timeline_source: str = ""
    error: str = ""
    source_scene_idx: int = -1
    first_frame_offset: int = 0
    first_frame_idx: int = 0
    first_frame_visibility: float = 0.0
    source_sampled_frames: int = 0

    @property
    def seq_idx(self) -> int | None:
        if self.camera not in CAMERA_TO_INDEX:
            return None
        return sequence_index(self.source_scene_idx, self.camera)


class FirstFrameVisibilityError(RuntimeError):
    """Raised when a camera sequence has no usable first-frame candidate."""


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_index(source_scene_idx: int, camera: str) -> int:
    """Map the official split-local scene row and headset view to ``seq_idx``."""
    if source_scene_idx < 0:
        raise ValueError(f"source_scene_idx must be non-negative, got {source_scene_idx}")
    try:
        camera_idx = CAMERA_TO_INDEX[camera]
    except KeyError as exc:
        raise ValueError(f"Unsupported SHOW3D camera: {camera}") from exc
    return 2 * int(source_scene_idx) + camera_idx


def package_join_key(seq_idx: int) -> str:
    return f"show3d_{int(seq_idx)}"


def package_path(output_root: Path, spec: SceneSpec, camera: str) -> Path:
    seq_idx = sequence_index(spec.source_scene_idx, camera)
    return output_root / spec.split / f"seq_{seq_idx}.h5"


def _package_build_config(
    spec: SceneSpec,
    camera: str,
    options: BuildOptions,
    caption: str,
) -> dict[str, Any]:
    return {
        "dataset_schema_version": SCHEMA_VERSION,
        "subject_id": spec.subject_id,
        "scene_id": spec.scene_id,
        "logical_split": spec.split,
        "source_official_split": spec.source_split,
        "source_scene_idx": int(spec.source_scene_idx),
        "camera": camera,
        "camera_idx": int(CAMERA_TO_INDEX[camera]),
        "source_hand_pose_version": spec.hand_pose_version,
        "frame_step": int(options.frame_step),
        "confidence_threshold": float(options.confidence_threshold),
        "adjust_first_frame": bool(options.adjust_first_frame),
        "first_frame_min_ratio": float(options.first_frame_min_ratio),
        "first_frame_max_search": int(options.first_frame_max_search),
        "include_first_img": bool(options.include_first_img),
        "caption": caption,
    }


def _package_build_config_sha256(
    spec: SceneSpec,
    camera: str,
    options: BuildOptions,
    caption: str,
) -> str:
    payload = json.dumps(
        _package_build_config(spec, camera, options, caption),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_official_index(dataset_root: Path, split: str) -> list[dict[str, Any]]:
    index_path = dataset_root / f"dataset_index_{split}.parquet"
    if not index_path.is_file():
        raise FileNotFoundError(f"SHOW3D official split index does not exist: {index_path}")
    try:
        import pandas as pd

        frame = pd.read_parquet(index_path)
    except ImportError as exc:
        raise ImportError(
            "Reading SHOW3D's official parquet index requires pandas and pyarrow. "
            "Filesystem discovery is intentionally not used because it would change IDs."
        ) from exc

    required = {
        "scene_id",
        "subject_id",
        "activity",
        "num_frames",
        "fps",
        "has_headset0",
        "has_headset1",
        "has_hand_pose",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"{index_path} is missing columns: {missing}")
    if frame["scene_id"].duplicated().any():
        duplicates = frame.loc[frame["scene_id"].duplicated(), "scene_id"].tolist()
        raise ValueError(f"{index_path} contains duplicate scene_id values: {duplicates[:5]}")
    return frame.to_dict(orient="records")


def _source_frame_count(scene_dir: Path, declared_num_frames: int) -> int:
    if declared_num_frames > 0:
        return declared_num_frames

    frame_info_path = scene_dir / "metadata" / "frame_info.json"
    if frame_info_path.is_file():
        frame_info = _load_json(frame_info_path)
        if not isinstance(frame_info, list):
            raise TypeError(f"frame_info.json must contain a list: {frame_info_path}")
        return len(frame_info)

    calibration_path = scene_dir / "camera_calibration" / "headset0.json"
    calibration = _load_json(calibration_path)
    return len(_calibration_records_by_index(calibration, "headset0"))


def discover_scenes(
    dataset_root: Path,
    split: str,
    hand_pose_root: Path | None = None,
    hand_pose_version: str = DEFAULT_HAND_POSE_VERSION,
    source_split: str | None = None,
    test_subjects: Iterable[str] | None = None,
) -> list[SceneSpec]:
    """Read SHOW3D's authoritative rows and apply an optional subject holdout."""
    if split not in {"train", "test", "all"}:
        raise ValueError(f"Unsupported SHOW3D split: {split}")

    hand_pose_root = (
        dataset_root / "hand_pose" / hand_pose_version
        if hand_pose_root is None
        else Path(hand_pose_root)
    )
    holdout_subjects = (
        None if test_subjects is None else {str(value) for value in test_subjects}
    )
    if holdout_subjects is not None:
        if not holdout_subjects:
            raise ValueError("SHOW3D TEST_SUBJECTS must not be empty")
        source_split = "train" if source_split is None else str(source_split)
        if source_split != "train":
            raise ValueError(
                "SHOW3D subject holdout requires SOURCE_SPLIT='train'"
            )
        source_splits = (source_split,)
    elif source_split is not None:
        source_split = str(source_split)
        if source_split not in {"train", "test"}:
            raise ValueError(f"Unsupported SHOW3D SOURCE_SPLIT: {source_split}")
        source_splits = (source_split,)
    else:
        source_splits = ("train", "test") if split == "all" else (split,)

    indexed_rows = [
        (scene_split, source_scene_idx, row)
        for scene_split in source_splits
        for source_scene_idx, row in enumerate(
            _read_official_index(dataset_root, scene_split)
        )
    ]
    if holdout_subjects is not None:
        source_subjects = {
            str(row["subject_id"]) for _, _, row in indexed_rows
        }
        unknown_subjects = sorted(holdout_subjects.difference(source_subjects))
        if unknown_subjects:
            raise ValueError(f"Unknown SHOW3D TEST_SUBJECTS: {unknown_subjects}")
        if holdout_subjects == source_subjects:
            raise ValueError("SHOW3D subject split would leave train empty")

    scenes: list[SceneSpec] = []
    for scene_split, source_scene_idx, row in indexed_rows:
        subject_id = str(row["subject_id"])
        logical_split = (
            scene_split
            if holdout_subjects is None
            else ("test" if subject_id in holdout_subjects else "train")
        )
        if split != "all" and logical_split != split:
            continue
        scene_id = str(row["scene_id"])
        scene_dir = dataset_root / "scenes" / subject_id / scene_id
        declared_num_frames = int(row["num_frames"])
        source_num_frames = _source_frame_count(scene_dir, declared_num_frames)
        available_cameras = tuple(
            camera
            for camera in CAMERAS
            if bool(row[f"has_{camera}"])
        )
        scenes.append(
            SceneSpec(
                subject_id=subject_id,
                scene_id=scene_id,
                split=logical_split,
                pose_path=(
                    hand_pose_root
                    / "scenes"
                    / subject_id
                    / scene_id
                    / "hand_pose.json"
                ),
                scene_dir=scene_dir,
                caption_path=(
                    dataset_root
                    / "captions"
                    / "v1"
                    / "scenes"
                    / subject_id
                    / scene_id
                    / "caption.json"
                ),
                source_scene_idx=source_scene_idx,
                source_num_frames=source_num_frames,
                declared_num_frames=declared_num_frames,
                activity=str(row["activity"]),
                declared_fps=float(row["fps"]),
                has_hand_pose=bool(row["has_hand_pose"]),
                available_cameras=available_cameras,
                hand_pose_version=hand_pose_version,
                source_split=scene_split,
            )
        )
    return scenes


def _unique_by_int_key(
    records: Iterable[dict[str, Any]], key: str, label: str
) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for record in records:
        record_key = int(record[key])
        if record_key in result:
            raise ValueError(f"Duplicate {label} {key}={record_key}")
        result[record_key] = record
    return result


def _pose_records_by_agt_id(pose_data: Any) -> dict[int, dict[str, Any]]:
    if not isinstance(pose_data, dict):
        raise TypeError("hand_pose.json must contain a dictionary")
    for dictionary_key, record in pose_data.items():
        if not isinstance(record, dict):
            raise TypeError(f"hand pose record {dictionary_key} must be a dictionary")
        if int(dictionary_key) != int(record["index"]):
            raise ValueError(
                f"hand pose dictionary key={dictionary_key} differs from "
                f"record index={record['index']}"
            )
    return _unique_by_int_key(pose_data.values(), "agt_frame_id", "hand pose")


def _calibration_records_by_index(
    calibration: dict[str, Any], camera: str
) -> dict[int, dict[str, Any]]:
    records = calibration.get("T_WorldFromCamera_by_index")
    if not isinstance(records, dict):
        raise KeyError(f"{camera} calibration has no T_WorldFromCamera_by_index")
    result = _unique_by_int_key(records.values(), "index", f"{camera} calibration")
    for key, record in records.items():
        if int(key) != int(record["index"]):
            raise ValueError(
                f"{camera} calibration dictionary key={key} differs from "
                f"record index={record['index']}"
            )
    return result


def recover_frame_info_from_calibrations(
    calibrations: dict[str, dict[str, Any]],
    pose_by_agt: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Recover the released timeline for the one local scene missing frame_info."""
    if not calibrations:
        raise ValueError("At least one camera calibration is required")

    ordered_cameras = sorted(calibrations)
    reference_camera = ordered_cameras[0]
    reference = _calibration_records_by_index(
        calibrations[reference_camera], reference_camera
    )
    expected_indices = list(range(len(reference)))
    if sorted(reference) != expected_indices:
        raise ValueError(
            f"Cannot recover frame_info: {reference_camera} indices are not contiguous from zero"
        )

    for camera in ordered_cameras[1:]:
        candidate = _calibration_records_by_index(calibrations[camera], camera)
        if sorted(candidate) != expected_indices:
            raise ValueError(
                f"Cannot recover frame_info: {camera} indices differ from {reference_camera}"
            )
        for frame_idx in expected_indices:
            left = reference[frame_idx]
            right = candidate[frame_idx]
            if int(left["agt_frame_id"]) != int(right["agt_frame_id"]):
                raise ValueError(
                    f"Cannot recover frame_info: camera AGT mismatch at index={frame_idx}"
                )
            if abs(float(left["timestamp"]) - float(right["timestamp"])) > TIMESTAMP_TOLERANCE_S:
                raise ValueError(
                    f"Cannot recover frame_info: camera timestamp mismatch at index={frame_idx}"
                )

    frame_info: list[dict[str, Any]] = []
    for frame_idx in expected_indices:
        calibration = reference[frame_idx]
        agt_frame_id = int(calibration["agt_frame_id"])
        pose = pose_by_agt.get(agt_frame_id)
        if pose is None:
            raise KeyError(
                f"Cannot recover frame_info: no hand pose for agt_frame_id={agt_frame_id}"
            )
        if "missing_cameras" not in pose:
            raise KeyError(
                "Cannot recover frame_info without missing_cameras in the aligned hand pose"
            )
        if abs(float(calibration["timestamp"]) - float(pose["timestamp"])) > TIMESTAMP_TOLERANCE_S:
            raise ValueError(
                f"Cannot recover frame_info: pose timestamp mismatch at index={frame_idx}"
            )
        frame_info.append(
            {
                "index": frame_idx,
                "agt_frame_id": agt_frame_id,
                "timestamp": float(calibration["timestamp"]),
                "missing_cameras": list(pose["missing_cameras"]),
            }
        )
    return frame_info


def source_fps_from_timeline(
    frame_info: list[dict[str, Any]], recording_info: dict[str, Any] | None
) -> tuple[float, str]:
    if len(frame_info) < 2:
        raise ValueError("At least two timeline frames are required to infer source fps")
    timestamps = np.asarray([float(frame["timestamp"]) for frame in frame_info])
    deltas = np.diff(timestamps)
    positive_deltas = deltas[np.isfinite(deltas) & (deltas > 0)]
    if len(positive_deltas) == 0:
        raise ValueError("Timeline timestamps do not contain a positive frame interval")
    inferred_fps = float(1.0 / np.median(positive_deltas))

    if recording_info is not None and "fps" in recording_info:
        source_fps = float(recording_info["fps"])
        if not np.isfinite(source_fps) or source_fps <= 0:
            raise ValueError(f"Invalid recording_info fps={source_fps}")
        if abs(source_fps - inferred_fps) > max(0.1, 0.01 * source_fps):
            raise ValueError(
                f"recording_info fps={source_fps} disagrees with timestamps ({inferred_fps:.6f})"
            )
        return source_fps, "recording_info"

    if abs(inferred_fps - DEFAULT_SOURCE_FPS) > 0.1:
        raise ValueError(
            f"Missing recording_info and inferred fps={inferred_fps:.6f}, expected 60"
        )
    return DEFAULT_SOURCE_FPS, "timestamps"


def _validate_frame_alignment(
    frame: dict[str, Any],
    pose: dict[str, Any],
    calibration: dict[str, Any],
    camera: str,
    hand_pose_version: str,
) -> None:
    frame_agt = int(frame["agt_frame_id"])
    frame_idx = int(frame["index"])
    if int(pose["agt_frame_id"]) != frame_agt:
        raise ValueError(f"Pose AGT mismatch at released frame {frame_idx}")
    if int(calibration["agt_frame_id"]) != frame_agt:
        raise ValueError(f"{camera} calibration AGT mismatch at released frame {frame_idx}")
    if int(calibration["index"]) != frame_idx:
        raise ValueError(f"{camera} calibration index mismatch at released frame {frame_idx}")
    if hand_pose_version == "v2" and int(pose["index"]) != frame_idx:
        raise ValueError(
            f"v2 hand pose index={pose['index']} differs from released frame "
            f"index={frame_idx}"
        )
    for label, record in (("pose", pose), (f"{camera} calibration", calibration)):
        delta = abs(float(record["timestamp"]) - float(frame["timestamp"]))
        if delta > TIMESTAMP_TOLERANCE_S:
            raise ValueError(
                f"{label} timestamp differs by {delta:.6g}s at released frame {frame_idx}"
            )


def invert_rigid(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(f"Expected finite 4x4 transform, got {T.shape}")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5, rtol=0.0):
        raise ValueError(f"Invalid homogeneous transform last row: {T[3].tolist()}")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=2e-3, rtol=0.0):
        raise ValueError("Camera calibration rotation is not orthonormal")
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = R.T
    result[:3, 3] = -(R.T @ T[:3, 3])
    return result


def _camera_from_rig(
    calibration_entry: dict[str, Any],
) -> np.ndarray | None:
    """Convert a released millimetre camera pose, preserving explicit gaps."""
    raw_transform = calibration_entry.get("T_WorldFromCamera")
    if raw_transform is None:
        return None
    T_rig_from_camera = np.asarray(raw_transform, dtype=np.float64).copy()
    if T_rig_from_camera.shape != (4, 4):
        raise ValueError(
            "SHOW3D T_WorldFromCamera must be a 4x4 matrix or null, got "
            f"{T_rig_from_camera.shape}"
        )
    T_rig_from_camera[:3, 3] /= 1000.0
    return invert_rigid(T_rig_from_camera).astype(np.float32)


def _fill_missing_camera_transforms(
    transforms: list[np.ndarray | None],
    camera: str,
) -> np.ndarray:
    """Hold the previous pose across gaps; backfill a missing prefix."""
    valid_positions = [
        position
        for position, transform in enumerate(transforms)
        if transform is not None
    ]
    if not valid_positions:
        raise ValueError(f"{camera} has no usable camera transform in selected frames")

    first_valid = valid_positions[0]
    previous = transforms[first_valid]
    if previous is None:  # Defensive: first_valid came from a non-null transform.
        raise AssertionError("First valid camera transform unexpectedly missing")
    filled: list[np.ndarray] = []
    for position, transform in enumerate(transforms):
        if transform is not None:
            previous = transform
            filled.append(transform)
            continue

        replacement = transforms[first_valid] if position < first_valid else previous
        if replacement is None:
            raise AssertionError("Camera transform placeholder unexpectedly missing")
        filled.append(replacement.copy())
    return np.stack(filled)


def normalize_T_w2c(T_w2c: np.ndarray) -> np.ndarray:
    """Match ``dataset.utils.normalize_T_w2c`` using NumPy."""
    T_w2c = np.asarray(T_w2c, dtype=np.float64)
    if T_w2c.ndim != 3 or T_w2c.shape[1:] != (4, 4):
        raise ValueError(f"Expected (F,4,4) T_w2c, got {T_w2c.shape}")
    if len(T_w2c) == 0:
        raise ValueError("Cannot normalize an empty camera trajectory")

    T_c2w = np.stack([invert_rigid(T) for T in T_w2c])
    R0 = T_c2w[0, :3, :3]
    t0 = T_c2w[0, :3, 3]
    norm_c2w = np.repeat(np.eye(4, dtype=np.float64)[None], len(T_w2c), axis=0)
    norm_c2w[:, :3, :3] = np.einsum("ij,fjk->fik", R0.T, T_c2w[:, :3, :3])
    norm_c2w[:, :3, 3] = np.einsum("ij,fj->fi", R0.T, T_c2w[:, :3, 3] - t0)
    return np.stack([invert_rigid(T) for T in norm_c2w]).astype(np.float32)


def compute_cam_angvel(R_w2c: np.ndarray) -> np.ndarray:
    R_w2c = np.asarray(R_w2c, dtype=np.float64)
    identity_6d = np.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    if len(R_w2c) == 1:
        return identity_6d[None]
    delta = np.einsum("fij,fkj->fik", R_w2c[1:], R_w2c[:-1])
    values = delta[:, :2, :].reshape(-1, 6).astype(np.float32)
    return np.concatenate([values, values[-1:]], axis=0)


def compute_cam_tvel(t_w2c: np.ndarray) -> np.ndarray:
    t_w2c = np.asarray(t_w2c, dtype=np.float32)
    if len(t_w2c) == 1:
        return np.zeros((1, 3), dtype=np.float32)
    values = t_w2c[1:] - t_w2c[:-1]
    return np.concatenate([values, values[-1:]], axis=0).astype(np.float32)


def get_R_c2gv(R_w2c: np.ndarray, gravity_in_rig: np.ndarray) -> np.ndarray:
    """Build the existing gravity-view rotation using nominal rig-down."""
    R_w2c = np.asarray(R_w2c, dtype=np.float64)
    gravity = np.asarray(gravity_in_rig, dtype=np.float64)
    axis_y = np.einsum("fij,j->fi", R_w2c, gravity)
    axis_z_camera = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    axis_x = np.cross(axis_y, axis_z_camera[None])
    norms = np.linalg.norm(axis_x, axis=-1, keepdims=True)
    axis_x = axis_x / np.maximum(norms, 1e-5)
    axis_x[norms[:, 0] < 1e-5] = [1.0, 0.0, 0.0]
    axis_z = np.cross(axis_x, axis_y)
    R_gv2c = np.stack([axis_x, axis_y, axis_z], axis=-1)
    return np.swapaxes(R_gv2c, -1, -2).astype(np.float32)


def umetrack_to_mano21(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (SOURCE_LANDMARK_COUNT, 3):
        raise ValueError(f"Expected UmeTrack (21,3), got {points.shape}")
    result = np.zeros((MANO_JOINT_COUNT, 3), dtype=np.float32)
    for target_idx, source_idx in enumerate(SOURCE_TO_MANO):
        if source_idx is not None:
            result[target_idx] = points[source_idx]
    result[MISSING_MANO_THUMB_PROXIMAL] = 0.5 * (points[5] + points[6])
    return result


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


def project_points(points_c: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points_c = np.asarray(points_c, dtype=np.float32)
    depth_valid = np.isfinite(points_c).all(axis=-1) & (points_c[..., 2] > EPS_DEPTH_M)
    projected = np.zeros((*points_c.shape[:-1], 2), dtype=np.float32)
    if depth_valid.any():
        p = points_c[depth_valid]
        projected[depth_valid, 0] = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]
        projected[depth_valid, 1] = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
    return projected, depth_valid


def _v2_source_landmarks_2d(
    hand_pose: dict[str, Any],
    camera: str,
) -> list[Any]:
    landmarks_2d = hand_pose.get("landmarks_2d")
    if not isinstance(landmarks_2d, dict) or camera not in landmarks_2d:
        raise KeyError(f"SHOW3D v2 hand pose has no landmarks_2d for {camera}")
    source_values = landmarks_2d[camera]
    if (
        not isinstance(source_values, list)
        or len(source_values) != SOURCE_LANDMARK_COUNT
    ):
        raise ValueError(
            f"SHOW3D v2 {camera} landmarks_2d must contain "
            f"{SOURCE_LANDMARK_COUNT} entries"
        )
    return source_values


def _v2_missing_camera_has_visible_2d(
    hand_pose: dict[str, Any],
    camera: str,
) -> bool:
    landmarks_2d = hand_pose.get("landmarks_2d")
    if not isinstance(landmarks_2d, dict) or camera not in landmarks_2d:
        raise KeyError(f"SHOW3D v2 hand pose has no landmarks_2d for {camera}")
    if landmarks_2d[camera] is None:
        return False
    return any(
        value is not None
        for value in _v2_source_landmarks_2d(hand_pose, camera)
    )


def validate_v2_source_projection(
    hand_pose: dict[str, Any],
    camera: str,
    projected_source: np.ndarray,
) -> float:
    """Check v2 world landmarks against its independently released 2D points."""
    source_values = _v2_source_landmarks_2d(hand_pose, camera)

    visible = np.asarray([value is not None for value in source_values], dtype=np.bool_)
    if not visible.any():
        return 0.0
    expected = np.asarray(
        [value for value in source_values if value is not None], dtype=np.float32
    )
    if expected.shape != (int(visible.sum()), 2) or not np.isfinite(expected).all():
        raise ValueError(f"SHOW3D v2 {camera} landmarks_2d contains invalid points")
    error = float(np.max(np.abs(projected_source[visible] - expected)))
    if error > SOURCE_PROJECTION_TOLERANCE_PX:
        raise ValueError(
            f"SHOW3D v2 source projection error={error:.6g}px for {camera}; "
            "pose/video/calibration timelines are not aligned"
        )
    return error


def square_bbox(projected: np.ndarray) -> np.ndarray:
    projected = np.asarray(projected, dtype=np.float32)
    if projected.ndim != 2 or projected.shape[1] != 2 or len(projected) == 0:
        raise ValueError(f"Expected non-empty (N,2) points, got {projected.shape}")
    mins = projected.min(axis=0)
    maxs = projected.max(axis=0)
    side = float(np.max(maxs - mins))
    if not np.isfinite(side) or side <= 1e-4:
        return np.zeros(3, dtype=np.float32)
    return np.asarray([*(0.5 * (mins + maxs)), side], dtype=np.float32)


def _bbox_inside_ratio(
    bbox_xys: np.ndarray,
    image_width: int,
    image_height: int,
) -> float:
    cx, cy, side = np.asarray(bbox_xys, dtype=np.float32).tolist()
    if not np.isfinite([cx, cy, side]).all() or side <= 1e-6:
        return 0.0
    half = 0.5 * side
    x1, y1 = cx - half, cy - half
    x2, y2 = cx + half, cy + half
    inside_width = max(0.0, min(x2, float(image_width)) - max(x1, 0.0))
    inside_height = max(0.0, min(y2, float(image_height)) - max(y1, 0.0))
    return float((inside_width * inside_height) / (side * side))


def _frame_any_visibility(
    frame: dict[str, Any],
    *,
    camera: str,
    pose_by_agt: dict[int, dict[str, Any]],
    calibration_by_index: dict[str, Any],
    K: np.ndarray,
    image_width: int,
    image_height: int,
    confidence_threshold: float,
) -> float:
    """Return the best in-image hand-bbox ratio for one released frame."""
    frame_idx = int(frame["index"])
    agt_frame_id = int(frame["agt_frame_id"])
    if camera in {str(value) for value in frame.get("missing_cameras", [])}:
        return 0.0

    pose = pose_by_agt.get(agt_frame_id)
    if pose is None:
        raise KeyError(f"No hand pose for agt_frame_id={agt_frame_id}")
    calibration_entry = calibration_by_index.get(str(frame_idx))
    if calibration_entry is None:
        raise KeyError(f"No {camera} calibration for released frame index={frame_idx}")
    if bool(calibration_entry.get("is_synthesized", False)):
        return 0.0
    T_camera_from_rig = _camera_from_rig(calibration_entry)
    if T_camera_from_rig is None:
        return 0.0

    best_ratio = 0.0
    for source_key in SOURCE_HAND_KEYS:
        hand_pose = pose.get("hand_poses", {}).get(source_key, {})
        if float(hand_pose.get("confidence", 0.0)) <= confidence_threshold:
            continue
        raw_points = hand_pose.get("landmarks_3d_mm")
        if raw_points is None:
            continue
        source_points_w = np.asarray(raw_points, dtype=np.float32)
        if (
            source_points_w.shape != (SOURCE_LANDMARK_COUNT, 3)
            or not np.isfinite(source_points_w).all()
        ):
            continue
        source_points_c = transform_points(
            T_camera_from_rig,
            source_points_w / 1000.0,
        )
        projected, depth_valid = project_points(source_points_c, K)
        if not bool(depth_valid.all()):
            continue
        bbox = square_bbox(projected)
        best_ratio = max(
            best_ratio,
            _bbox_inside_ratio(bbox, image_width, image_height),
        )
    return best_ratio


def _adjust_first_frame(
    selected_frames: list[dict[str, Any]],
    *,
    camera: str,
    pose_by_agt: dict[int, dict[str, Any]],
    calibration_by_index: dict[str, Any],
    K: np.ndarray,
    image_width: int,
    image_height: int,
    confidence_threshold: float,
    min_ratio: float,
    max_search: int,
) -> tuple[int | None, float]:
    """Find the earliest sampled frame with one sufficiently visible hand."""
    search_end = min(int(max_search), len(selected_frames))
    best_visibility = 0.0
    for offset, frame in enumerate(selected_frames[:search_end]):
        visibility = _frame_any_visibility(
            frame,
            camera=camera,
            pose_by_agt=pose_by_agt,
            calibration_by_index=calibration_by_index,
            K=K,
            image_width=image_width,
            image_height=image_height,
            confidence_threshold=confidence_threshold,
        )
        best_visibility = max(best_visibility, visibility)
        if visibility >= min_ratio:
            return offset, visibility
    return None, best_visibility


def _parse_video_frame_uri(uri: str) -> tuple[Path, int]:
    marker = "#frame="
    if marker not in uri:
        raise ValueError(f"Expected video-frame URI, got {uri!r}")
    video_text, frame_text = uri.rsplit(marker, 1)
    try:
        frame_idx = int(frame_text)
    except ValueError as exc:
        raise ValueError(f"Invalid video-frame URI, got {uri!r}") from exc
    if frame_idx < 0:
        raise ValueError(f"Video frame index must be non-negative: {uri!r}")
    return Path(video_text), frame_idx


def _decode_video_frame_uri_rgb(uri: str) -> np.ndarray:
    import cv2

    video_path, frame_idx = _parse_video_frame_uri(uri)
    if not video_path.is_file():
        raise FileNotFoundError(f"SHOW3D video does not exist: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise OSError(f"Failed to open SHOW3D video: {video_path}")
        if frame_idx and not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx):
            raise OSError(f"Failed to seek {video_path} to frame {frame_idx}")
        ok, frame_bgr = capture.read()
        if not ok or frame_bgr is None:
            raise OSError(f"Failed to read {video_path} frame {frame_idx}")
        decoded_next_frame = float(capture.get(cv2.CAP_PROP_POS_FRAMES))
        if (
            np.isfinite(decoded_next_frame)
            and abs(decoded_next_frame - float(frame_idx + 1)) > 0.5
        ):
            raise OSError(
                f"{video_path}: requested frame {frame_idx}, decoder advanced to "
                f"{decoded_next_frame:g}"
            )
    finally:
        capture.release()
    return frame_bgr[:, :, ::-1].copy()


def _camera_intrinsics(calibration: dict[str, Any]) -> np.ndarray:
    K = np.asarray(
        [
            [calibration["fx"], 0.0, calibration["cx"]],
            [0.0, calibration["fy"], calibration["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError(f"Invalid camera intrinsics: {K.tolist()}")
    return K


def _load_caption(path: Path, scene_id: str) -> tuple[str, dict[str, Any]]:
    if not path.is_file():
        return scene_id, {}
    value = _load_json(path)
    if not isinstance(value, dict):
        raise TypeError(f"Caption must be a dictionary: {path}")
    caption = str(value.get("overall_caption", "")).strip()
    return caption or scene_id, value


def build_camera_package(
    spec: SceneSpec,
    camera: str,
    frame_info: list[dict[str, Any]],
    pose_by_agt: dict[int, dict[str, Any]],
    calibration: dict[str, Any],
    source_fps: float,
    timeline_source: str,
    caption: str,
    caption_record: dict[str, Any],
    options: BuildOptions,
) -> dict[str, Any]:
    if camera not in CAMERAS:
        raise ValueError(f"Unsupported SHOW3D camera: {camera}")
    calibration_by_index = calibration.get("T_WorldFromCamera_by_index")
    if not isinstance(calibration_by_index, dict):
        raise KeyError(f"{camera} calibration has no T_WorldFromCamera_by_index")

    selected_frames = frame_info[:: options.frame_step]
    if not selected_frames:
        raise ValueError(f"No frames selected for {spec.subject_id}/{spec.scene_id}")
    source_sampled_frames = len(selected_frames)

    video_path = spec.scene_dir / f"{camera}.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing SHOW3D video: {video_path}")

    K = _camera_intrinsics(calibration)
    image_width = int(calibration["ImageSizeX"])
    image_height = int(calibration["ImageSizeY"])
    if options.adjust_first_frame:
        first_frame_offset, first_frame_visibility = _adjust_first_frame(
            selected_frames,
            camera=camera,
            pose_by_agt=pose_by_agt,
            calibration_by_index=calibration_by_index,
            K=K,
            image_width=image_width,
            image_height=image_height,
            confidence_threshold=options.confidence_threshold,
            min_ratio=options.first_frame_min_ratio,
            max_search=options.first_frame_max_search,
        )
        if first_frame_offset is None:
            raise FirstFrameVisibilityError(
                f"{spec.subject_id}/{spec.scene_id}/{camera} has no hand with "
                f"bbox visibility >= {options.first_frame_min_ratio:.3f} in its "
                f"first {min(options.first_frame_max_search, len(selected_frames))} "
                f"sampled frames (best={first_frame_visibility:.3f})"
            )
        selected_frames = selected_frames[first_frame_offset:]
    else:
        first_frame_offset = 0
        first_frame_visibility = _frame_any_visibility(
            selected_frames[0],
            camera=camera,
            pose_by_agt=pose_by_agt,
            calibration_by_index=calibration_by_index,
            K=K,
            image_width=image_width,
            image_height=image_height,
            confidence_threshold=options.confidence_threshold,
        )

    length = len(selected_frames)
    joints_w = np.zeros((length, 2, MANO_JOINT_COUNT, 3), dtype=np.float32)
    joints_c = np.zeros_like(joints_w)
    joint_confidence = np.zeros((length, 2, MANO_JOINT_COUNT), dtype=np.float32)
    kp2d = np.zeros((length, 2, MANO_JOINT_COUNT, 2), dtype=np.float32)
    hand_valid = np.zeros((length, 2), dtype=np.bool_)
    joint_valid = np.zeros((length, 2, MANO_JOINT_COUNT), dtype=np.bool_)
    bbox_tight = np.zeros((length, 2, 3), dtype=np.float32)
    bbox_model = np.zeros_like(bbox_tight)
    bbox_valid = np.zeros((length, 2), dtype=np.bool_)
    T_w2c_raw = np.zeros((length, 4, 4), dtype=np.float32)
    camera_pose_valid = np.zeros(length, dtype=np.bool_)
    has_img_mask = np.zeros(length, dtype=np.bool_)
    raw_frame_ids = np.zeros(length, dtype=np.int64)
    agt_frame_ids = np.zeros(length, dtype=np.int64)
    video_frame_indices = np.zeros(length, dtype=np.int64)
    timestamps = np.zeros(length, dtype=np.float64)
    image_paths: list[str] = []

    frame_contexts: list[
        tuple[
            dict[str, Any],
            dict[str, Any],
            set[str],
            bool,
        ]
    ] = []
    released_transforms: list[np.ndarray | None] = []
    for frame in selected_frames:
        frame_idx = int(frame["index"])
        agt_frame_id = int(frame["agt_frame_id"])
        pose = pose_by_agt.get(agt_frame_id)
        if pose is None:
            raise KeyError(
                f"No hand pose for agt_frame_id={agt_frame_id} in "
                f"{spec.subject_id}/{spec.scene_id}"
            )
        calibration_entry = calibration_by_index.get(str(frame_idx))
        if calibration_entry is None:
            raise KeyError(f"No {camera} calibration for released frame index={frame_idx}")
        _validate_frame_alignment(
            frame,
            pose,
            calibration_entry,
            camera,
            spec.hand_pose_version,
        )

        missing_cameras = {str(value) for value in frame.get("missing_cameras", [])}
        T_camera_from_rig = _camera_from_rig(calibration_entry)
        if T_camera_from_rig is None and camera not in missing_cameras:
            raise ValueError(
                f"{camera} has null T_WorldFromCamera at released frame "
                f"index={frame_idx}, but frame_info does not mark that camera missing"
            )
        is_synthesized = bool(calibration_entry.get("is_synthesized", False))
        frame_contexts.append(
            (frame, pose, missing_cameras, is_synthesized)
        )
        released_transforms.append(T_camera_from_rig)

    filled_transforms = _fill_missing_camera_transforms(released_transforms, camera)
    for output_idx, context in enumerate(frame_contexts):
        frame, pose, missing_cameras, is_synthesized = context
        frame_idx = int(frame["index"])
        agt_frame_id = int(frame["agt_frame_id"])
        T_camera_from_rig = filled_transforms[output_idx]
        T_w2c_raw[output_idx] = T_camera_from_rig

        transform_released = released_transforms[output_idx] is not None
        camera_pose_valid[output_idx] = transform_released and not is_synthesized
        has_img_mask[output_idx] = camera not in missing_cameras
        raw_frame_ids[output_idx] = frame_idx
        agt_frame_ids[output_idx] = agt_frame_id
        video_frame_indices[output_idx] = frame_idx
        timestamps[output_idx] = float(frame["timestamp"])
        image_paths.append(f"{video_path.resolve()}#frame={frame_idx:06d}")

        hand_poses = pose.get("hand_poses", {})
        for hand_idx, source_key in enumerate(SOURCE_HAND_KEYS):
            hand_pose = hand_poses.get(source_key, {})
            confidence = float(hand_pose.get("confidence", 0.0))
            raw_points = hand_pose.get("landmarks_3d_mm")
            geometry_available = raw_points is not None
            source_points_w: np.ndarray | None = None
            source_points_c: np.ndarray | None = None
            projected_source: np.ndarray | None = None
            source_depth_valid: np.ndarray | None = None
            if geometry_available:
                source_points_w = np.asarray(raw_points, dtype=np.float32)
                geometry_available = (
                    source_points_w.shape == (SOURCE_LANDMARK_COUNT, 3)
                    and bool(np.isfinite(source_points_w).all())
                )

            if geometry_available and source_points_w is not None:
                source_points_w = source_points_w / 1000.0
                mano_points_w = umetrack_to_mano21(source_points_w)
                mano_points_c = transform_points(T_camera_from_rig, mano_points_w)
                source_points_c = transform_points(T_camera_from_rig, source_points_w)
                projected_source, source_depth_valid = project_points(source_points_c, K)
                if spec.hand_pose_version == "v2":
                    if transform_released:
                        validate_v2_source_projection(
                            hand_pose,
                            camera,
                            projected_source,
                        )
                    elif _v2_missing_camera_has_visible_2d(hand_pose, camera):
                        raise ValueError(
                            f"SHOW3D v2 has visible {camera} landmarks_2d at "
                            f"released frame index={frame_idx}, but its camera "
                            "transform is null"
                        )
                joints_w[output_idx, hand_idx] = mano_points_w
                joints_c[output_idx, hand_idx] = mano_points_c
                projected, _ = project_points(mano_points_c, K)
                kp2d[output_idx, hand_idx] = projected
                joint_confidence[output_idx, hand_idx] = confidence
                joint_confidence[
                    output_idx, hand_idx, MISSING_MANO_THUMB_PROXIMAL
                ] = 0.0

            valid = bool(
                confidence > options.confidence_threshold
                and geometry_available
                and camera_pose_valid[output_idx]
            )
            hand_valid[output_idx, hand_idx] = valid
            if valid:
                joint_valid[output_idx, hand_idx] = True
                joint_valid[
                    output_idx, hand_idx, MISSING_MANO_THUMB_PROXIMAL
                ] = False

            if (
                valid
                and has_img_mask[output_idx]
                and projected_source is not None
                and source_depth_valid is not None
            ):
                if bool(source_depth_valid.all()):
                    tight = square_bbox(projected_source)
                    if tight[2] > 0:
                        bbox_tight[output_idx, hand_idx] = tight
                        bbox_model[output_idx, hand_idx] = tight
                        bbox_model[output_idx, hand_idx, 2] *= BBOX_EXPANSION
                        bbox_valid[output_idx, hand_idx] = True

    output_fps = source_fps / options.frame_step
    T_w2c = normalize_T_w2c(T_w2c_raw)
    gravity_vec = np.asarray([0.0, -1.0, 0.0], dtype=np.float32)
    R_c2gv = get_R_c2gv(T_w2c_raw[:, :3, :3], gravity_vec)
    cam_angvel = compute_cam_angvel(T_w2c[:, :3, :3])
    cam_tvel = compute_cam_tvel(T_w2c[:, :3, 3])
    motion_valid = np.zeros(length, dtype=np.bool_)
    if length > 1:
        motion_valid[:-1] = camera_pose_valid[:-1] & camera_pose_valid[1:]
        motion_valid[-1] = motion_valid[-2]
    cam_angvel[~motion_valid] = np.asarray(
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        dtype=np.float32,
    )
    cam_tvel[~motion_valid] = 0.0
    seq_idx = sequence_index(spec.source_scene_idx, camera)

    return {
        "length": length,
        "seq_idx": seq_idx,
        "join_key": package_join_key(seq_idx),
        "caption": caption,
        "caption_record": caption_record,
        "source_fps": source_fps,
        "fps": output_fps,
        "timeline_source": timeline_source,
        "image_width": image_width,
        "image_height": image_height,
        "first_frame_offset": int(first_frame_offset),
        "first_frame_idx": int(video_frame_indices[0]),
        "first_frame_visibility": float(first_frame_visibility),
        "source_sampled_frames": source_sampled_frames,
        "K_fullimg": K,
        "joints_3d_w": joints_w,
        "joints_3d_c": joints_c,
        "joint_confidence": joint_confidence,
        "kp2d": kp2d,
        "bbx_tight_xys": bbox_tight,
        "bbx_xys": bbox_model,
        "T_w2c_raw": T_w2c_raw,
        "T_w2c": T_w2c,
        "R_c2gv": R_c2gv,
        "gravity_vec": gravity_vec,
        "cam_angvel": cam_angvel,
        "cam_tvel": cam_tvel,
        "image_paths": image_paths,
        "hand_valid_mask": hand_valid,
        "joint_valid_mask": joint_valid,
        "has_bbx_mask": bbox_valid,
        "has_img_mask": has_img_mask,
        "camera_pose_valid": camera_pose_valid,
        "has_cam_mask": np.zeros(length, dtype=np.bool_),
        "raw_frame_ids": raw_frame_ids,
        "agt_frame_ids": agt_frame_ids,
        "video_frame_indices": video_frame_indices,
        "timestamps": timestamps,
    }


def _dataset_kwargs(value: np.ndarray) -> dict[str, Any]:
    if value.ndim == 0 or value.size == 0:
        return {}
    return {"compression": "gzip", "compression_opts": 4, "shuffle": True}


def _write_array(parent: h5py.Group, name: str, value: Any, dtype: Any | None = None) -> None:
    array = np.asarray(value, dtype=dtype)
    parent.create_dataset(name, data=array, dtype=dtype, **_dataset_kwargs(array))


def _write_first_img(parent: h5py.Group, value: np.ndarray) -> None:
    image = np.asarray(value, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected first_img HWC RGB, got {image.shape}")
    parent.create_dataset(
        "first_img",
        data=image,
        chunks=(min(256, image.shape[0]), min(256, image.shape[1]), 3),
        compression="gzip",
        compression_opts=4,
        shuffle=True,
        fletcher32=True,
    )


def _write_scalar_mask(group: h5py.Group, name: str, value: bool) -> None:
    group.attrs[name] = bool(value)
    group.create_dataset(name, data=np.bool_(value))


def _write_strings(parent: h5py.Group, name: str, values: list[str]) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    parent.create_dataset(
        name,
        data=np.asarray(values, dtype=object),
        dtype=dtype,
        compression="gzip" if values else None,
        compression_opts=4 if values else None,
    )


def write_package(
    output_path: Path,
    spec: SceneSpec,
    camera: str,
    package: dict[str, Any],
    options: BuildOptions,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()

    length = int(package["length"])
    source_landmark_scale = (
        "corrected_v2" if spec.hand_pose_version == "v2" else "unspecified"
    )
    build_config_sha256 = _package_build_config_sha256(
        spec,
        camera,
        options,
        str(package["caption"]),
    )
    first_img: np.ndarray | None = None
    first_img_sha256 = ""
    first_img_decoder = ""
    if options.include_first_img:
        if not bool(package["has_img_mask"][0]):
            raise ValueError(
                f"{spec.subject_id}/{spec.scene_id}/{camera}: adjusted first frame "
                "is marked as missing"
            )
        first_uri = str(package["image_paths"][0])
        _, uri_frame_idx = _parse_video_frame_uri(first_uri)
        if uri_frame_idx != int(package["video_frame_indices"][0]):
            raise ValueError(
                f"{spec.subject_id}/{spec.scene_id}/{camera}: first image URI frame "
                "does not match video_frame_indices[0]"
            )
        first_img = _decode_video_frame_uri_rgb(first_uri)
        expected_shape = (
            int(package["image_height"]),
            int(package["image_width"]),
            3,
        )
        if first_img.dtype != np.uint8 or first_img.shape != expected_shape:
            raise ValueError(
                f"{spec.subject_id}/{spec.scene_id}/{camera}: decoded first_img "
                f"shape/dtype={first_img.shape}/{first_img.dtype}, "
                f"expected={expected_shape}/uint8"
            )
        import cv2

        first_img_sha256 = hashlib.sha256(first_img.tobytes()).hexdigest()
        first_img_decoder = f"opencv-{cv2.__version__}"
    try:
        with h5py.File(temporary, "w") as output:
            output.attrs.update(
                {
                    "length": length,
                    "join_key": package["join_key"],
                    "seq_idx": int(package["seq_idx"]),
                    "sequence_id": f"{spec.subject_id}/{spec.scene_id}/{camera}",
                    "caption": package["caption"],
                    "has_text": bool(package["caption"]),
                    "dataset_id": "show3d",
                    "split": spec.split,
                    "dataset_schema_version": SCHEMA_VERSION,
                    "build_config_sha256": build_config_sha256,
                    "genhand_layout_version": LAYOUT_VERSION,
                    "contains_f_imgseq": False,
                    "contains_imgseq": False,
                    "contains_first_img": first_img is not None,
                    "image_path_format": "video_frame_uri",
                    "image_width": package["image_width"],
                    "image_height": package["image_height"],
                    "has_T_w2c_raw": True,
                    "raw_extrinsic_name": "T_w2c_raw",
                    "bbox_coordinate_space": "full_image_pixels",
                    "bbox_schema_version": "projected_umetrack21_square_v2",
                    "bbox_source": "projected_umetrack21_amodal",
                    "bbox_tight_expansion": 1.0,
                    "bbox_model_expansion": BBOX_EXPANSION,
                    "source_fps": package["source_fps"],
                    "fps": package["fps"],
                    "frame_step": options.frame_step,
                    "confidence_threshold": options.confidence_threshold,
                    "world_frame": "show3d_rig_attached",
                    "world_frame_is_physical": False,
                    "gravity_is_nominal_rig_down": True,
                    "temporal_global_supervision": False,
                    "camera_motion_conditioning": False,
                    "timeline_source": package["timeline_source"],
                    "source_index_file": str(
                        (
                            spec.scene_dir.parents[2]
                            / f"dataset_index_{spec.source_split}.parquet"
                        )
                        .resolve()
                    ),
                    "source_scene_idx": int(spec.source_scene_idx),
                    "camera_idx": int(CAMERA_TO_INDEX[camera]),
                    "source_hand_pose_version": spec.hand_pose_version,
                    "source_landmark_scale": source_landmark_scale,
                    "source_official_split": spec.source_split,
                    "first_frame_adjusted": bool(options.adjust_first_frame),
                    "first_frame_offset": int(package["first_frame_offset"]),
                    "first_frame_idx": int(package["first_frame_idx"]),
                    "first_frame_visibility": float(
                        package["first_frame_visibility"]
                    ),
                    "source_sampled_frames": int(
                        package["source_sampled_frames"]
                    ),
                    "first_frame_min_ratio": float(
                        options.first_frame_min_ratio
                    ),
                    "first_frame_max_search": int(
                        options.first_frame_max_search
                    ),
                    "first_img_schema_version": (
                        FIRST_IMG_SCHEMA_VERSION if first_img is not None else ""
                    ),
                    "first_img_color_space": (
                        "RGB" if first_img is not None else ""
                    ),
                    "first_img_sha256": first_img_sha256,
                    "first_img_decoder": first_img_decoder,
                    "source_pose_file": str(spec.pose_path.resolve()),
                    "source_scene_dir": str(spec.scene_dir.resolve()),
                    "source_camera": camera,
                    "complete": False,
                }
            )

            for name in (
                "K_fullimg",
                "joints_3d_w",
                "joints_3d_c",
                "joint_confidence",
                "kp2d",
                "bbx_tight_xys",
                "bbx_xys",
                "T_w2c_raw",
                "T_w2c",
                "R_c2gv",
                "gravity_vec",
                "cam_angvel",
                "cam_tvel",
            ):
                _write_array(output, name, package[name])
            _write_strings(output, "image_paths", package["image_paths"])
            if first_img is not None:
                _write_first_img(output, first_img)

            for mano_group_name in ("mano_params_c", "mano_params_w"):
                mano = output.create_group(mano_group_name)
                _write_array(mano, "pose", np.zeros((length, 2, 45), dtype=np.float32))
                _write_array(mano, "shape", np.zeros((length, 2, 10), dtype=np.float32))
                _write_array(mano, "global_orient", np.zeros((length, 2, 3), dtype=np.float32))
                _write_array(mano, "transl", np.zeros((length, 2, 3), dtype=np.float32))

            mask = output.create_group("mask")
            _write_scalar_mask(mask, "valid", True)
            _write_scalar_mask(mask, "has_text", bool(package["caption"]))
            _write_scalar_mask(mask, "has_mano", False)
            _write_scalar_mask(mask, "has_joint3d", True)
            _write_scalar_mask(mask, "has_2d", False)
            _write_scalar_mask(mask, "has_cam", True)
            _write_scalar_mask(mask, "spv_incam_only", True)
            _write_array(mask, "hand_valid_mask", package["hand_valid_mask"], np.bool_)
            _write_array(mask, "joint_valid_mask", package["joint_valid_mask"], np.bool_)
            _write_array(mask, "has_bbx_mask", package["has_bbx_mask"], np.bool_)
            _write_array(mask, "has_img_mask", package["has_img_mask"], np.bool_)

            condition = output.create_group("condition_mask")
            _write_array(condition, "has_2d_mask", np.zeros(length, dtype=np.bool_))
            _write_array(condition, "has_cam_mask", package["has_cam_mask"], np.bool_)
            _write_array(condition, "has_scene_mask", np.zeros(length, dtype=np.bool_))

            meta = output.create_group("meta")
            meta.attrs.update(
                {
                    "dataset_id": "show3d",
                    "seq_idx": int(package["seq_idx"]),
                    "scene_idx": int(spec.source_scene_idx),
                    "source_scene_idx": int(spec.source_scene_idx),
                    "sequence_id": f"{spec.subject_id}/{spec.scene_id}/{camera}",
                    "subject_id": spec.subject_id,
                    "scene_id": spec.scene_id,
                    "camera": camera,
                    "camera_idx": int(CAMERA_TO_INDEX[camera]),
                    "split": spec.split,
                    "source_official_split": spec.source_split,
                    "activity": spec.activity,
                    "source_num_frames": int(spec.source_num_frames),
                    "declared_num_frames": int(spec.declared_num_frames),
                    "declared_fps": float(spec.declared_fps),
                    "is_ego": True,
                    "handside": "both",
                    "length": length,
                    "source_fps": package["source_fps"],
                    "fps": package["fps"],
                    "world_frame": "show3d_rig_attached",
                    "world_frame_is_physical": False,
                    "temporal_global_supervision": False,
                    "camera_motion_conditioning": False,
                    "first_frame_adjusted": bool(options.adjust_first_frame),
                    "first_frame_offset": int(package["first_frame_offset"]),
                    "first_frame_idx": int(package["first_frame_idx"]),
                    "first_frame_visibility": float(
                        package["first_frame_visibility"]
                    ),
                    "source_sampled_frames": int(
                        package["source_sampled_frames"]
                    ),
                    "first_frame_min_ratio": float(
                        options.first_frame_min_ratio
                    ),
                    "first_frame_max_search": int(
                        options.first_frame_max_search
                    ),
                    "timeline_source": package["timeline_source"],
                    "source_hand_pose_version": spec.hand_pose_version,
                    "source_landmark_scale": source_landmark_scale,
                    "joint_order": json.dumps(MANO_JOINT_NAMES),
                    "umetrack_to_mano21": json.dumps(SOURCE_TO_MANO),
                    "missing_joint": "thumb_proximal/index_1",
                    "object_alias": str(package["caption_record"].get("object_alias", "")),
                    "action_hint": str(package["caption_record"].get("action_hint", "")),
                    "caption_hand": str(package["caption_record"].get("hand", "")),
                }
            )
            _write_array(meta, "raw_frame_ids", package["raw_frame_ids"], np.int64)
            _write_array(meta, "agt_frame_ids", package["agt_frame_ids"], np.int64)
            _write_array(meta, "video_frame_indices", package["video_frame_indices"], np.int64)
            _write_array(meta, "timestamps", package["timestamps"], np.float64)
            _write_array(
                meta, "camera_pose_valid", package["camera_pose_valid"], np.bool_
            )

            _write_strings(output, "text_options", [package["caption"]])
            _write_strings(output, "text_option_coord_state", ["without_coord"])
            _write_array(output, "text_option_group_id", np.zeros(1, dtype=np.int64))

            output.attrs["complete"] = True
            output.flush()
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _decode_strings(values: Any) -> list[str]:
    result = []
    for value in np.asarray(values).reshape(-1).tolist():
        result.append(value.decode("utf-8") if isinstance(value, bytes) else str(value))
    return result


def validate_package(
    path: Path,
    expected_length: int | None = None,
    expected_hand_pose_version: str | None = None,
    expected_first_img: bool | None = None,
    expected_spec: SceneSpec | None = None,
    expected_camera: str | None = None,
    expected_options: BuildOptions | None = None,
    expected_caption: str | None = None,
) -> dict[str, float | int]:
    """Validate layout plus the core coordinate/projection/bbox invariants."""
    with h5py.File(path, "r") as h5_file:
        length = int(h5_file.attrs["length"])
        if expected_length is not None and length != expected_length:
            raise ValueError(f"{path}: length={length}, expected={expected_length}")
        if h5_file.attrs.get("dataset_schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{path}: wrong dataset_schema_version")
        if not bool(h5_file.attrs.get("complete", False)):
            raise ValueError(f"{path}: incomplete package")
        if h5_file.attrs.get("dataset_id") != "show3d":
            raise ValueError(f"{path}: dataset_id must be show3d")
        source_hand_pose_version = str(
            h5_file.attrs.get("source_hand_pose_version", "")
        )
        if not source_hand_pose_version:
            raise ValueError(f"{path}: source_hand_pose_version is missing")
        if (
            expected_hand_pose_version is not None
            and source_hand_pose_version != expected_hand_pose_version
        ):
            raise ValueError(
                f"{path}: source_hand_pose_version={source_hand_pose_version}, "
                f"expected={expected_hand_pose_version}"
            )
        seq_idx = int(h5_file.attrs["seq_idx"])
        if path.stem != f"seq_{seq_idx}":
            raise ValueError(f"{path}: filename does not match seq_idx={seq_idx}")
        if h5_file.attrs.get("join_key") != package_join_key(seq_idx):
            raise ValueError(f"{path}: join_key does not match seq_idx={seq_idx}")
        if int(h5_file["meta"].attrs["seq_idx"]) != seq_idx:
            raise ValueError(f"{path}: top-level and meta seq_idx differ")
        expected_build_values = (
            expected_spec,
            expected_camera,
            expected_options,
            expected_caption,
        )
        if any(value is not None for value in expected_build_values):
            if any(value is None for value in expected_build_values):
                raise ValueError(
                    "Package build validation requires spec, camera, options, and caption"
                )
            assert expected_spec is not None
            assert expected_camera is not None
            assert expected_options is not None
            assert expected_caption is not None
            expected_sha256 = _package_build_config_sha256(
                expected_spec,
                expected_camera,
                expected_options,
                expected_caption,
            )
            actual_sha256 = str(h5_file.attrs.get("build_config_sha256", ""))
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    f"{path}: build_config_sha256={actual_sha256!r}, "
                    f"expected={expected_sha256!r}"
                )
            identity_attrs = {
                "sequence_id": (
                    f"{expected_spec.subject_id}/{expected_spec.scene_id}/"
                    f"{expected_camera}"
                ),
                "split": expected_spec.split,
                "source_official_split": expected_spec.source_split,
                "source_scene_idx": int(expected_spec.source_scene_idx),
                "camera_idx": int(CAMERA_TO_INDEX[expected_camera]),
            }
            for key, expected_value in identity_attrs.items():
                if h5_file.attrs.get(key) != expected_value:
                    raise ValueError(
                        f"{path}: {key}={h5_file.attrs.get(key)!r}, "
                        f"expected={expected_value!r}"
                    )

        required_shapes = {
            "joints_3d_c": (length, 2, 21, 3),
            "joints_3d_w": (length, 2, 21, 3),
            "joint_confidence": (length, 2, 21),
            "kp2d": (length, 2, 21, 2),
            "bbx_tight_xys": (length, 2, 3),
            "bbx_xys": (length, 2, 3),
            "T_w2c_raw": (length, 4, 4),
            "T_w2c": (length, 4, 4),
            "R_c2gv": (length, 3, 3),
            "cam_angvel": (length, 6),
            "cam_tvel": (length, 3),
            "K_fullimg": (3, 3),
            "image_paths": (length,),
            "mask/hand_valid_mask": (length, 2),
            "mask/joint_valid_mask": (length, 2, 21),
            "mask/has_bbx_mask": (length, 2),
            "mask/has_img_mask": (length,),
            "condition_mask/has_2d_mask": (length,),
            "condition_mask/has_cam_mask": (length,),
            "condition_mask/has_scene_mask": (length,),
            "meta/camera_pose_valid": (length,),
            "meta/raw_frame_ids": (length,),
            "meta/agt_frame_ids": (length,),
            "meta/video_frame_indices": (length,),
            "meta/timestamps": (length,),
        }
        for key, shape in required_shapes.items():
            if key not in h5_file or tuple(h5_file[key].shape) != shape:
                actual = tuple(h5_file[key].shape) if key in h5_file else None
                raise ValueError(f"{path}: {key} shape={actual}, expected={shape}")

        if bool(h5_file["mask/has_mano"][()]):
            raise ValueError(f"{path}: joints-only package has has_mano=True")
        if not bool(h5_file["mask/has_joint3d"][()]):
            raise ValueError(f"{path}: joints-only package has has_joint3d=False")
        if not bool(h5_file["mask/spv_incam_only"][()]):
            raise ValueError(f"{path}: SHOW3D must be camera-space supervision only")
        if np.asarray(h5_file["condition_mask/has_cam_mask"], dtype=bool).any():
            raise ValueError(f"{path}: rig-relative motion cannot be a physical camera condition")
        for group_name in ("mano_params_c", "mano_params_w"):
            for key, shape in {
                "pose": (length, 2, 45),
                "shape": (length, 2, 10),
                "global_orient": (length, 2, 3),
                "transl": (length, 2, 3),
            }.items():
                dataset = h5_file[f"{group_name}/{key}"]
                if tuple(dataset.shape) != shape or np.any(dataset[...]):
                    raise ValueError(f"{path}: invalid dummy {group_name}/{key}")

        hand_valid = np.asarray(h5_file["mask/hand_valid_mask"], dtype=bool)
        joint_valid = np.asarray(h5_file["mask/joint_valid_mask"], dtype=bool)
        if not np.array_equal(joint_valid[..., 0], hand_valid):
            raise ValueError(f"{path}: wrist validity must equal hand validity")
        if joint_valid[..., MISSING_MANO_THUMB_PROXIMAL].any():
            raise ValueError(f"{path}: missing UmeTrack thumb-proximal joint is supervised")
        if np.any(joint_valid.sum(axis=-1)[hand_valid] != 20):
            raise ValueError(f"{path}: every valid SHOW3D hand must supervise exactly 20 joints")
        if joint_valid[~hand_valid].any():
            raise ValueError(f"{path}: invalid SHOW3D hands contain valid joints")

        joints_w = np.asarray(h5_file["joints_3d_w"], dtype=np.float32)
        joints_c = np.asarray(h5_file["joints_3d_c"], dtype=np.float32)
        T_w2c_raw = np.asarray(h5_file["T_w2c_raw"], dtype=np.float32)
        transformed = np.einsum(
            "fij,fhkj->fhki", T_w2c_raw[:, :3, :3], joints_w
        ) + T_w2c_raw[:, None, None, :3, 3]
        if joint_valid.any():
            transform_error = float(np.max(np.abs(transformed - joints_c)[joint_valid]))
            if transform_error > 2e-5:
                raise ValueError(f"{path}: world-to-camera joint error={transform_error}")
        else:
            transform_error = 0.0

        K = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
        projected, depth_valid = project_points(joints_c, K)
        projection_mask = joint_valid & depth_valid
        stored_kp2d = np.asarray(h5_file["kp2d"], dtype=np.float32)
        if projection_mask.any():
            projection_error = float(
                np.max(np.abs(projected - stored_kp2d)[projection_mask])
            )
            if projection_error > 2e-3:
                raise ValueError(f"{path}: 3D-to-2D projection error={projection_error}")
        else:
            projection_error = 0.0

        tight = np.asarray(h5_file["bbx_tight_xys"], dtype=np.float32)
        model = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
        bbox_mask = np.asarray(h5_file["mask/has_bbx_mask"], dtype=bool)
        if bbox_mask.any():
            if not np.allclose(model[..., :2][bbox_mask], tight[..., :2][bbox_mask], atol=1e-4):
                raise ValueError(f"{path}: tight/model bbox centers differ")
            if not np.allclose(
                model[..., 2][bbox_mask],
                BBOX_EXPANSION * tight[..., 2][bbox_mask],
                atol=1e-3,
            ):
                raise ValueError(f"{path}: model bbox is not tight bbox * {BBOX_EXPANSION}")
        if np.any(tight[~bbox_mask]) or np.any(model[~bbox_mask]):
            raise ValueError(f"{path}: invalid bbox slots must be zero")

        first_frame_adjusted = bool(
            h5_file.attrs.get("first_frame_adjusted", False)
        )
        first_frame_offset = int(h5_file.attrs.get("first_frame_offset", 0))
        source_sampled_frames = int(
            h5_file.attrs.get("source_sampled_frames", length)
        )
        if first_frame_offset < 0:
            raise ValueError(f"{path}: first_frame_offset must be non-negative")
        if length + first_frame_offset != source_sampled_frames:
            raise ValueError(
                f"{path}: length({length}) + first_frame_offset"
                f"({first_frame_offset}) != source_sampled_frames"
                f"({source_sampled_frames})"
            )
        if first_frame_adjusted:
            first_frame_visibility = float(
                h5_file.attrs.get("first_frame_visibility", 0.0)
            )
            first_frame_min_ratio = float(
                h5_file.attrs.get("first_frame_min_ratio", 0.0)
            )
            first_frame_max_search = int(
                h5_file.attrs.get("first_frame_max_search", 0)
            )
            if first_frame_visibility + 1e-7 < first_frame_min_ratio:
                raise ValueError(
                    f"{path}: adjusted first-frame visibility "
                    f"{first_frame_visibility} < {first_frame_min_ratio}"
                )
            if first_frame_offset >= first_frame_max_search:
                raise ValueError(
                    f"{path}: first_frame_offset={first_frame_offset} is outside "
                    f"[0,{first_frame_max_search})"
                )
            if not bool(bbox_mask[0].any()):
                raise ValueError(f"{path}: adjusted first frame has no valid bbox")

        normalized_first_error = float(
            np.max(np.abs(np.asarray(h5_file["T_w2c"])[0] - np.eye(4)))
        )
        if normalized_first_error > 2e-4:
            raise ValueError(f"{path}: normalized first camera is not identity")
        image_paths = _decode_strings(h5_file["image_paths"][...])
        if any("#frame=" not in value for value in image_paths):
            raise ValueError(f"{path}: image_paths are not MP4 frame URIs")
        video_indices = np.asarray(h5_file["meta/video_frame_indices"], dtype=np.int64)
        uri_video_indices = np.asarray(
            [_parse_video_frame_uri(value)[1] for value in image_paths],
            dtype=np.int64,
        )
        if not np.array_equal(uri_video_indices, video_indices):
            raise ValueError(f"{path}: image_paths and video frame indices differ")
        raw_frame_ids = np.asarray(h5_file["meta/raw_frame_ids"], dtype=np.int64)
        if not np.array_equal(raw_frame_ids, video_indices):
            raise ValueError(f"{path}: raw_frame_ids must be released/video frame indices")
        if length > 1:
            expected_step = int(h5_file.attrs["frame_step"])
            if not np.all(np.diff(video_indices) == expected_step):
                raise ValueError(f"{path}: released video indices do not follow frame_step")

        contains_first_img = bool(h5_file.attrs.get("contains_first_img", False))
        if (
            expected_first_img is not None
            and contains_first_img != expected_first_img
        ):
            raise ValueError(
                f"{path}: contains_first_img={contains_first_img}, "
                f"expected={expected_first_img}"
            )
        if contains_first_img:
            if "first_img" not in h5_file:
                raise ValueError(f"{path}: contains_first_img=True but dataset is missing")
            first_img = h5_file["first_img"]
            expected_image_shape = (
                int(h5_file.attrs["image_height"]),
                int(h5_file.attrs["image_width"]),
                3,
            )
            if (
                tuple(first_img.shape) != expected_image_shape
                or first_img.dtype != np.dtype(np.uint8)
            ):
                raise ValueError(
                    f"{path}: first_img shape/dtype={first_img.shape}/{first_img.dtype}, "
                    f"expected={expected_image_shape}/uint8"
                )
            _, uri_frame_idx = _parse_video_frame_uri(image_paths[0])
            if uri_frame_idx != int(video_indices[0]):
                raise ValueError(f"{path}: first_img URI and video index differ")
            if int(h5_file.attrs.get("first_frame_idx", -1)) != int(
                video_indices[0]
            ):
                raise ValueError(f"{path}: first_frame_idx does not match package start")
            if int(h5_file["meta"].attrs.get("first_frame_idx", -1)) != int(
                video_indices[0]
            ):
                raise ValueError(f"{path}: meta/first_frame_idx does not match package start")
            if (
                h5_file.attrs.get("first_img_schema_version")
                != FIRST_IMG_SCHEMA_VERSION
            ):
                raise ValueError(f"{path}: invalid first_img_schema_version")
            if h5_file.attrs.get("first_img_color_space") != "RGB":
                raise ValueError(f"{path}: first_img_color_space must be RGB")
            stored_sha256 = str(h5_file.attrs.get("first_img_sha256", ""))
            actual_sha256 = hashlib.sha256(first_img[...].tobytes()).hexdigest()
            if stored_sha256 != actual_sha256:
                raise ValueError(f"{path}: first_img_sha256 mismatch")
        elif "first_img" in h5_file:
            raise ValueError(f"{path}: first_img exists but contains_first_img=False")

        return {
            "frames": length,
            "valid_left_frames": int(hand_valid[:, 0].sum()),
            "valid_right_frames": int(hand_valid[:, 1].sum()),
            "valid_bbox_slots": int(bbox_mask.sum()),
            "transform_max_abs_m": transform_error,
            "projection_max_abs_px": projection_error,
            "normalized_first_max_abs": normalized_first_error,
            "first_frame_offset": int(
                first_frame_offset
            ),
            "first_frame_idx": int(video_indices[0]),
            "first_frame_visibility": float(
                h5_file.attrs.get("first_frame_visibility", 0.0)
            ),
            "source_sampled_frames": int(
                source_sampled_frames
            ),
        }


def convert_scene(spec: SceneSpec, options: BuildOptions) -> list[PackageResult]:
    if not spec.has_hand_pose:
        raise RuntimeError(
            f"SHOW3D {spec.split} scene {spec.subject_id}/{spec.scene_id} has no "
            "official hand-pose annotation; joints-supervised export is unavailable"
        )
    unavailable = sorted(set(options.cameras).difference(spec.available_cameras))
    if unavailable:
        raise RuntimeError(
            f"SHOW3D scene {spec.subject_id}/{spec.scene_id} lacks cameras: {unavailable}"
        )
    frame_info_path = spec.scene_dir / "metadata" / "frame_info.json"
    recording_info_path = spec.scene_dir / "metadata" / "recording_info.json"
    pose_by_agt = _pose_records_by_agt_id(_load_json(spec.pose_path))
    caption, caption_record = _load_caption(spec.caption_path, spec.scene_id)
    calibrations = {
        camera: _load_json(spec.scene_dir / "camera_calibration" / f"{camera}.json")
        for camera in options.cameras
    }
    if frame_info_path.is_file():
        frame_info = _load_json(frame_info_path)
        if not isinstance(frame_info, list):
            raise TypeError(f"frame_info.json must contain a list: {frame_info_path}")
        timeline_source = "frame_info"
    else:
        frame_info = recover_frame_info_from_calibrations(calibrations, pose_by_agt)
        timeline_source = "camera_calibration_recovery"
    if spec.source_num_frames > 0 and len(frame_info) != spec.source_num_frames:
        raise ValueError(
            f"Official frame count={spec.source_num_frames} but aligned timeline has "
            f"{len(frame_info)} frames for {spec.subject_id}/{spec.scene_id}"
        )
    recording_info = _load_json(recording_info_path) if recording_info_path.is_file() else None
    source_fps, fps_source = source_fps_from_timeline(frame_info, recording_info)
    timeline_source = f"{timeline_source}+fps:{fps_source}"

    results: list[PackageResult] = []
    for camera in options.cameras:
        output_path = package_path(options.output_root, spec, camera)
        try:
            if output_path.is_file() and not options.overwrite:
                stats = validate_package(
                    output_path,
                    expected_hand_pose_version=spec.hand_pose_version,
                    expected_first_img=options.include_first_img,
                    expected_spec=spec,
                    expected_camera=camera,
                    expected_options=options,
                    expected_caption=caption,
                )
                results.append(
                    PackageResult(
                        subject_id=spec.subject_id,
                        scene_id=spec.scene_id,
                        split=spec.split,
                        camera=camera,
                        output=str(output_path),
                        status="skipped_valid",
                        frames=int(stats["frames"]),
                        valid_left_frames=int(stats["valid_left_frames"]),
                        valid_right_frames=int(stats["valid_right_frames"]),
                        valid_bbox_slots=int(stats["valid_bbox_slots"]),
                        source_scene_idx=spec.source_scene_idx,
                        first_frame_offset=int(stats["first_frame_offset"]),
                        first_frame_idx=int(stats["first_frame_idx"]),
                        first_frame_visibility=float(
                            stats["first_frame_visibility"]
                        ),
                        source_sampled_frames=int(
                            stats["source_sampled_frames"]
                        ),
                    )
                )
                continue

            calibration = calibrations[camera]
            package = build_camera_package(
                spec=spec,
                camera=camera,
                frame_info=frame_info,
                pose_by_agt=pose_by_agt,
                calibration=calibration,
                source_fps=source_fps,
                timeline_source=timeline_source,
                caption=caption,
                caption_record=caption_record,
                options=options,
            )
            write_package(output_path, spec, camera, package, options)
            stats = validate_package(
                output_path,
                expected_length=int(package["length"]),
                expected_hand_pose_version=spec.hand_pose_version,
                expected_first_img=options.include_first_img,
                expected_spec=spec,
                expected_camera=camera,
                expected_options=options,
                expected_caption=caption,
            )
        except FirstFrameVisibilityError as exc:
            results.append(
                PackageResult(
                    subject_id=spec.subject_id,
                    scene_id=spec.scene_id,
                    split=spec.split,
                    camera=camera,
                    output="",
                    status="skipped_first_frame_visibility",
                    error=str(exc),
                    source_scene_idx=spec.source_scene_idx,
                    source_sampled_frames=len(
                        frame_info[:: options.frame_step]
                    ),
                )
            )
            continue
        except Exception as exc:  # noqa: BLE001 - preserve the other camera result.
            results.append(
                PackageResult(
                    subject_id=spec.subject_id,
                    scene_id=spec.scene_id,
                    split=spec.split,
                    camera=camera,
                    output="",
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                    source_scene_idx=spec.source_scene_idx,
                    source_sampled_frames=len(
                        frame_info[:: options.frame_step]
                    ),
                )
            )
            continue
        results.append(
            PackageResult(
                subject_id=spec.subject_id,
                scene_id=spec.scene_id,
                split=spec.split,
                camera=camera,
                output=str(output_path),
                status="converted",
                frames=int(stats["frames"]),
                valid_left_frames=int(stats["valid_left_frames"]),
                valid_right_frames=int(stats["valid_right_frames"]),
                valid_bbox_slots=int(stats["valid_bbox_slots"]),
                synthesized_camera_frames=int((~package["camera_pose_valid"]).sum()),
                timeline_source=timeline_source,
                source_scene_idx=spec.source_scene_idx,
                first_frame_offset=int(package["first_frame_offset"]),
                first_frame_idx=int(package["first_frame_idx"]),
                first_frame_visibility=float(
                    package["first_frame_visibility"]
                ),
                source_sampled_frames=int(
                    package["source_sampled_frames"]
                ),
            )
        )
    return results


def _convert_scene_catching(spec: SceneSpec, options: BuildOptions) -> list[PackageResult]:
    try:
        return convert_scene(spec, options)
    except Exception as exc:  # noqa: BLE001 - record per-scene failures in manifest.
        return [
            PackageResult(
                subject_id=spec.subject_id,
                scene_id=spec.scene_id,
                split=spec.split,
                camera=camera,
                output="",
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                source_scene_idx=spec.source_scene_idx,
            )
            for camera in options.cameras
        ]


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _resolve_dataset_root(path: str | Path, split: str) -> Path:
    """Accept either the SHOW3D top-level root or the extracted media root."""
    root = Path(path).expanduser().resolve()
    if (root / f"dataset_index_{split}.parquet").is_file():
        return root
    media_root = root / "v1copy"
    if (media_root / f"dataset_index_{split}.parquet").is_file():
        return media_root
    return root


def _resolve_hand_pose_root(
    path: str | Path | None,
    dataset_root: Path,
    hand_pose_version: str,
) -> Path:
    if path not in {None, ""}:
        return Path(path).expanduser().resolve()

    candidates = (
        dataset_root.parent / "v2-handpose" / hand_pose_version,
        dataset_root / "hand_pose" / hand_pose_version,
        DEFAULT_HAND_POSE_ROOT,
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return candidates[0].resolve()


def _normalize_export_dataset_root(path: str | Path, split: str) -> Path:
    root = Path(path).expanduser()
    if root.name == split:
        return root.parent
    if root.name == "mano_hand_transl_v6":
        return root / "show3d"
    return root


class SHOW3D:
    """SHOW3D sequence dataset and joints-only GENHAND v6 package builder."""

    def __init__(self, cfg: Any, export_packages: bool = False):
        self.cfg = cfg
        self.name = "SHOW3D"
        self.data_mode = str(_cfg_get(cfg, "DATA_MODE", "3d_hp"))
        self.data_split = str(_cfg_get(cfg, "DATA_SPLIT", "train")).lower()
        if self.data_split not in {"train", "test"}:
            raise ValueError("SHOW3D DATA_SPLIT must be 'train' or 'test'")
        configured_test_subjects = _cfg_get(cfg, "TEST_SUBJECTS", None)
        if isinstance(configured_test_subjects, str):
            configured_test_subjects = [
                value.strip()
                for value in configured_test_subjects.split(",")
                if value.strip()
            ]
        self.test_subjects = (
            None
            if configured_test_subjects is None
            else tuple(sorted({str(value) for value in configured_test_subjects}))
        )
        self.source_split = str(
            _cfg_get(
                cfg,
                "SOURCE_SPLIT",
                "train" if self.test_subjects is not None else self.data_split,
            )
        ).lower()
        if self.source_split not in {"train", "test"}:
            raise ValueError("SHOW3D SOURCE_SPLIT must be 'train' or 'test'")

        configured_root = _cfg_get(cfg, "DATA_ROOT", DEFAULT_SHOW3D_ROOT)
        self.root = _resolve_dataset_root(configured_root, self.source_split)
        self.hand_pose_version = str(
            _cfg_get(cfg, "HAND_POSE_VERSION", DEFAULT_HAND_POSE_VERSION)
        ).strip()
        if self.hand_pose_version != DEFAULT_HAND_POSE_VERSION:
            raise ValueError(
                "SHOW3D currently supports only corrected HAND_POSE_VERSION='v2'"
            )
        self.hand_pose_root = _resolve_hand_pose_root(
            _cfg_get(cfg, "HAND_POSE_ROOT", None),
            self.root,
            self.hand_pose_version,
        )
        configured_cameras = _cfg_get(cfg, "CAMERAS", CAMERAS)
        if isinstance(configured_cameras, str):
            configured_cameras = (configured_cameras,)
        self.cameras = tuple(str(camera) for camera in configured_cameras)
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("SHOW3D CAMERAS must contain unique camera names")
        unknown_cameras = sorted(set(self.cameras).difference(CAMERAS))
        if unknown_cameras:
            raise ValueError(f"Unsupported SHOW3D cameras: {unknown_cameras}")

        self.frame_step = int(_cfg_get(cfg, "FRAME_STEP", 2))
        self.confidence_threshold = float(
            _cfg_get(cfg, "CONFIDENCE_THRESHOLD", 0.5)
        )
        self.adjust_first_frame = bool(
            _cfg_get(cfg, "ADJUST_FIRST_FRAME", True)
        )
        self.first_frame_min_ratio = float(
            _cfg_get(cfg, "FIRST_FRAME_MIN_RATIO", 0.3)
        )
        self.first_frame_max_search = int(
            _cfg_get(cfg, "FIRST_FRAME_MAX_SEARCH", 200)
        )
        self.include_first_img = bool(_cfg_get(cfg, "INCLUDE_FIRST_IMG", True))
        self.workers = int(_cfg_get(cfg, "WORKERS", 4))
        self.num_shards = int(_cfg_get(cfg, "NUM_SHARDS", 1))
        self.shard_id = int(_cfg_get(cfg, "SHARD_ID", 0))
        limit = _cfg_get(cfg, "LIMIT", None)
        self.limit = None if limit is None else int(limit)
        self.overwrite = bool(_cfg_get(cfg, "OVERWRITE", False))
        self.dry_run = bool(_cfg_get(cfg, "DRY_RUN", False))
        self.progress_every = int(_cfg_get(cfg, "PROGRESS_EVERY", 10))
        manifest = _cfg_get(cfg, "MANIFEST", None)
        self.manifest_path = Path(manifest).expanduser() if manifest else None
        self.export_packages = bool(export_packages)
        self.use_packaged_timeline = bool(
            _cfg_get(cfg, "USE_PACKAGED_TIMELINE", False)
        )

        if self.frame_step < 1:
            raise ValueError("SHOW3D FRAME_STEP must be >= 1")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("SHOW3D CONFIDENCE_THRESHOLD must be in [0, 1]")
        if not 0.0 < self.first_frame_min_ratio <= 1.0:
            raise ValueError("SHOW3D FIRST_FRAME_MIN_RATIO must be in (0, 1]")
        if self.first_frame_max_search < 1:
            raise ValueError("SHOW3D FIRST_FRAME_MAX_SEARCH must be >= 1")
        if self.workers < 1:
            raise ValueError("SHOW3D WORKERS must be >= 1")
        if self.num_shards < 1:
            raise ValueError("SHOW3D NUM_SHARDS must be >= 1")
        if self.shard_id < 0 or self.shard_id >= self.num_shards:
            raise ValueError("SHOW3D SHARD_ID must be in [0, NUM_SHARDS)")
        if self.limit is not None and self.limit < 1:
            raise ValueError("SHOW3D LIMIT must be >= 1")
        if self.progress_every < 1:
            raise ValueError("SHOW3D PROGRESS_EVERY must be >= 1")

        configured_export_root = _cfg_get(cfg, "EXPORT_ROOT", DEFAULT_EXPORT_ROOT)
        if configured_export_root in {None, ""}:
            configured_export_root = DEFAULT_EXPORT_ROOT
        self.export_dataset_root = _normalize_export_dataset_root(
            configured_export_root, self.data_split
        ).resolve()
        self.export_root = self.export_dataset_root / self.data_split
        if self.export_packages and not self.dry_run:
            self.export_root.mkdir(parents=True, exist_ok=True)

        self.sequences: list[PackageResult] = []
        self._cached_package_seq_idx: int | None = None
        self._cached_package: dict[str, Any] | None = None
        self.load_dataset()
        self._build_cache()

    def __len__(self) -> int:
        return len(self.seq_info)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.seq_info[index]

    def load_dataset(self) -> None:
        self.scenes = discover_scenes(
            self.root,
            self.data_split,
            hand_pose_root=self.hand_pose_root,
            hand_pose_version=self.hand_pose_version,
            source_split=self.source_split,
            test_subjects=self.test_subjects,
        )
        if not self.scenes:
            raise RuntimeError(
                f"No SHOW3D scenes found for logical split={self.data_split} "
                f"from official source split={self.source_split} under {self.root}"
            )

    def _packaged_timeline_manifest_path(self) -> Path:
        return self.manifest_path or self.export_dataset_root / (
            f"_show3d_manifest_{self.data_split}_shard_000_of_001.json"
        )

    def _timeline_records_from_manifest(
        self,
        manifest: dict[str, Any],
    ) -> dict[int, dict[str, Any]]:
        if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise ValueError("SHOW3D packaged timeline manifest has the wrong schema")
        if manifest.get("dataset_schema_version") != SCHEMA_VERSION:
            raise ValueError("SHOW3D packaged timeline has the wrong dataset schema")
        expected_config = {
            "split": self.data_split,
            "source_official_split": self.source_split,
            "hand_pose_version": self.hand_pose_version,
            "cameras": list(self.cameras),
            "frame_step": self.frame_step,
            "confidence_threshold": self.confidence_threshold,
            "adjust_first_frame": self.adjust_first_frame,
            "first_frame_min_ratio": self.first_frame_min_ratio,
            "first_frame_max_search": self.first_frame_max_search,
            "include_first_img": self.include_first_img,
            "num_shards": 1,
            "shard_id": 0,
        }
        for key, expected_value in expected_config.items():
            actual = manifest.get(key)
            if isinstance(expected_value, float):
                matches = bool(
                    isinstance(actual, (int, float))
                    and np.isclose(actual, expected_value, rtol=0.0, atol=1e-12)
                )
            else:
                matches = actual == expected_value
            if not matches:
                raise ValueError(
                    f"SHOW3D packaged timeline {key}={actual!r}, "
                    f"expected={expected_value!r}"
                )
        manifest_test_subjects = manifest.get("test_subjects")
        expected_test_subjects = (
            None if self.test_subjects is None else list(self.test_subjects)
        )
        if manifest_test_subjects != expected_test_subjects:
            raise ValueError(
                "SHOW3D packaged timeline TEST_SUBJECTS do not match the dataset config"
            )
        if int(manifest.get("errors", -1)) != 0:
            raise ValueError("SHOW3D packaged timeline manifest contains errors")
        if self.limit is not None:
            raise ValueError("Packaged timeline cannot be loaded with LIMIT")

        expected: dict[int, tuple[SceneSpec, str]] = {}
        for spec in self.scenes:
            for camera in self.cameras:
                if camera not in spec.available_cameras:
                    continue
                seq_idx = sequence_index(spec.source_scene_idx, camera)
                expected[seq_idx] = (spec, camera)

        raw_results = manifest.get("results")
        if not isinstance(raw_results, list):
            raise TypeError("SHOW3D packaged timeline manifest results must be a list")
        records: dict[int, dict[str, Any]] = {}
        allowed_statuses = {
            "converted",
            "skipped_valid",
            "skipped_first_frame_visibility",
        }
        for record in raw_results:
            if not isinstance(record, dict):
                raise TypeError("SHOW3D packaged timeline result must be a dictionary")
            seq_idx_value = record.get("seq_idx")
            if seq_idx_value is None:
                raise ValueError("SHOW3D packaged timeline result has no seq_idx")
            seq_idx = int(seq_idx_value)
            if seq_idx in records:
                raise ValueError(f"Duplicate SHOW3D packaged seq_idx={seq_idx}")
            if record.get("status") not in allowed_statuses:
                raise ValueError(
                    f"SHOW3D packaged seq_idx={seq_idx} has invalid status "
                    f"{record.get('status')!r}"
                )
            records[seq_idx] = record

        if set(records) != set(expected):
            missing = sorted(set(expected).difference(records))
            extra = sorted(set(records).difference(expected))
            raise ValueError(
                f"SHOW3D packaged timeline inventory mismatch: "
                f"missing={missing[:10]}, extra={extra[:10]}"
            )

        emitted_seq_idxs = {
            seq_idx
            for seq_idx, record in records.items()
            if record["status"] in {"converted", "skipped_valid"}
        }
        disk_files = sorted(self.export_root.glob("seq_*.h5"))
        disk_by_seq: dict[int, Path] = {}
        for path in disk_files:
            try:
                seq_idx = int(path.stem.removeprefix("seq_"))
            except ValueError as exc:
                raise ValueError(f"Invalid SHOW3D package filename: {path}") from exc
            if seq_idx in disk_by_seq:
                raise ValueError(f"Duplicate SHOW3D package seq_idx={seq_idx}")
            disk_by_seq[seq_idx] = path
        if set(disk_by_seq) != emitted_seq_idxs:
            missing = sorted(emitted_seq_idxs.difference(disk_by_seq))
            extra = sorted(set(disk_by_seq).difference(emitted_seq_idxs))
            raise ValueError(
                f"SHOW3D package directory does not match its manifest: "
                f"missing={missing[:10]}, extra={extra[:10]}"
            )

        for seq_idx in sorted(emitted_seq_idxs):
            spec, camera = expected[seq_idx]
            record = records[seq_idx]
            path = disk_by_seq[seq_idx]
            with h5py.File(path, "r") as h5_file:
                identity = {
                    "dataset_schema_version": SCHEMA_VERSION,
                    "dataset_id": "show3d",
                    "seq_idx": seq_idx,
                    "sequence_id": (
                        f"{spec.subject_id}/{spec.scene_id}/{camera}"
                    ),
                    "split": self.data_split,
                    "source_official_split": self.source_split,
                    "source_scene_idx": int(spec.source_scene_idx),
                    "source_hand_pose_version": self.hand_pose_version,
                    "contains_first_img": self.include_first_img,
                }
                for key, expected_value in identity.items():
                    if h5_file.attrs.get(key) != expected_value:
                        raise ValueError(
                            f"{path}: {key}={h5_file.attrs.get(key)!r}, "
                            f"expected={expected_value!r}"
                        )
                if not bool(h5_file.attrs.get("complete", False)):
                    raise ValueError(f"{path}: package is incomplete")
                length = int(h5_file.attrs["length"])
                first_frame_offset = int(
                    h5_file.attrs.get("first_frame_offset", 0)
                )
                source_sampled_frames = int(
                    h5_file.attrs.get("source_sampled_frames", length)
                )
                if length + first_frame_offset != source_sampled_frames:
                    raise ValueError(f"{path}: invalid cropped timeline lengths")
                record_values = {
                    "frames": length,
                    "first_frame_offset": first_frame_offset,
                    "first_frame_idx": int(
                        h5_file.attrs.get("first_frame_idx", -1)
                    ),
                    "source_sampled_frames": source_sampled_frames,
                }
                for key, expected_value in record_values.items():
                    if int(record.get(key, -1)) != expected_value:
                        raise ValueError(
                            f"{path}: manifest {key}={record.get(key)!r}, "
                            f"H5={expected_value}"
                        )
        return records

    def _load_packaged_timeline_records(
        self,
    ) -> dict[int, dict[str, Any]] | None:
        manifest_path = self._packaged_timeline_manifest_path()
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"SHOW3D packaged timeline manifest does not exist: {manifest_path}"
            )
        manifest = _load_json(manifest_path)
        if not isinstance(manifest, dict):
            raise TypeError(f"SHOW3D manifest must be a dictionary: {manifest_path}")
        if (
            manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
            or manifest.get("dataset_schema_version") != SCHEMA_VERSION
        ):
            raise ValueError(
                f"SHOW3D packaged timeline manifest is incompatible: {manifest_path}"
            )
        return self._timeline_records_from_manifest(manifest)

    def _build_cache(
        self,
        timeline_records: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        if timeline_records is None and self.use_packaged_timeline:
            timeline_records = self._load_packaged_timeline_records()
        self._cache_uses_packaged_timeline = timeline_records is not None
        self.seq_info: list[dict[str, Any]] = []
        self.seq2idxs: dict[int, range] = {}
        self._seq_meta_by_idx: dict[int, dict[str, Any]] = {}
        self._seq_spec_by_idx: dict[int, SceneSpec] = {}
        self._dataset_range_starts: list[int] = []
        self._dataset_range_ends: list[int] = []
        self._dataset_range_seq_idxs: list[int] = []

        next_dataset_idx = 0
        for spec in self.scenes:
            for camera in CAMERAS:
                if camera not in self.cameras or camera not in spec.available_cameras:
                    continue
                camera_idx = CAMERA_TO_INDEX[camera]
                seq_idx = sequence_index(spec.source_scene_idx, camera)
                source_sampled_frames = (
                    spec.source_num_frames + self.frame_step - 1
                ) // self.frame_step
                timeline_record = (
                    None if timeline_records is None else timeline_records[seq_idx]
                )
                if (
                    timeline_record is not None
                    and timeline_record["status"]
                    == "skipped_first_frame_visibility"
                ):
                    continue
                first_frame_offset = (
                    0
                    if timeline_record is None
                    else int(timeline_record["first_frame_offset"])
                )
                first_frame_idx = (
                    0
                    if timeline_record is None
                    else int(timeline_record["first_frame_idx"])
                )
                if (
                    timeline_record is not None
                    and int(timeline_record["source_sampled_frames"])
                    != source_sampled_frames
                ):
                    raise ValueError(
                        f"SHOW3D seq_idx={seq_idx} source sampled length mismatch: "
                        f"{timeline_record['source_sampled_frames']} != "
                        f"{source_sampled_frames}"
                    )
                length = (
                    source_sampled_frames
                    if timeline_record is None
                    else int(timeline_record["frames"])
                )
                if length < 1:
                    raise ValueError(f"SHOW3D seq_idx={seq_idx} has empty timeline")
                dataset_idxs = range(next_dataset_idx, next_dataset_idx + length)
                sequence_id = f"{spec.subject_id}/{spec.scene_id}/{camera}"
                meta = {
                    "dataset_id": "show3d",
                    "seq_idx": seq_idx,
                    "scene_idx": spec.source_scene_idx,
                    "source_scene_idx": spec.source_scene_idx,
                    "sequence_id": sequence_id,
                    "subject_id": spec.subject_id,
                    "scene_id": spec.scene_id,
                    "activity": spec.activity,
                    "camera": camera,
                    "camera_idx": camera_idx,
                    "view_idx": camera_idx,
                    "split": spec.split,
                    "source_official_split": spec.source_split,
                    "length": length,
                    "source_sampled_frames": source_sampled_frames,
                    "source_num_frames": spec.source_num_frames,
                    "declared_num_frames": spec.declared_num_frames,
                    "frame_step": self.frame_step,
                    "first_frame_idx": first_frame_idx,
                    "first_frame_offset": first_frame_offset,
                    "first_frame_adjustment_pending": (
                        self.adjust_first_frame and timeline_record is None
                    ),
                    "handside": "both",
                    "is_ego": True,
                    "join_key": package_join_key(seq_idx),
                    "scene_dir": str(spec.scene_dir),
                    "pose_path": str(spec.pose_path),
                    "hand_pose_version": spec.hand_pose_version,
                }
                self.seq_info.append(meta)
                self.seq2idxs[seq_idx] = dataset_idxs
                self._seq_meta_by_idx[seq_idx] = meta
                self._seq_spec_by_idx[seq_idx] = spec
                self._dataset_range_starts.append(next_dataset_idx)
                next_dataset_idx += length
                self._dataset_range_ends.append(next_dataset_idx)
                self._dataset_range_seq_idxs.append(seq_idx)
        self._cached_package_seq_idx = None
        self._cached_package = None

    def _resolve_dataset_idx(self, dataset_idx: int) -> tuple[dict[str, Any], int]:
        dataset_idx = int(dataset_idx)
        position = bisect_right(self._dataset_range_starts, dataset_idx) - 1
        if position < 0 or dataset_idx >= self._dataset_range_ends[position]:
            raise IndexError(f"SHOW3D frame dataset_idx out of range: {dataset_idx}")
        seq_idx = self._dataset_range_seq_idxs[position]
        return self._seq_meta_by_idx[seq_idx], dataset_idx - self._dataset_range_starts[position]

    def get_image_path(self, dataset_idx: int) -> str:
        seq_meta, local_idx = self._resolve_dataset_idx(dataset_idx)
        video_frame_idx = int(seq_meta.get("first_frame_idx", 0)) + (
            local_idx * self.frame_step
        )
        video_path = Path(seq_meta["scene_dir"]) / f"{seq_meta['camera']}.mp4"
        return f"{video_path.resolve()}#frame={video_frame_idx:06d}"

    def get_raw_img_size(self, dataset_idx: int) -> tuple[int, int]:
        seq_meta, _ = self._resolve_dataset_idx(dataset_idx)
        calibration = _load_json(
            Path(seq_meta["scene_dir"])
            / "camera_calibration"
            / f"{seq_meta['camera']}.json"
        )
        return int(calibration["ImageSizeX"]), int(calibration["ImageSizeY"])

    def get_cam_intr(self, dataset_idx: int) -> np.ndarray:
        seq_meta, _ = self._resolve_dataset_idx(dataset_idx)
        calibration = _load_json(
            Path(seq_meta["scene_dir"])
            / "camera_calibration"
            / f"{seq_meta['camera']}.json"
        )
        return _camera_intrinsics(calibration)

    def _build_package_for_seq(self, seq_idx: int) -> dict[str, Any]:
        if self._cached_package_seq_idx == seq_idx and self._cached_package is not None:
            return self._cached_package

        seq_meta = self._seq_meta_by_idx[seq_idx]
        spec = self._seq_spec_by_idx[seq_idx]
        camera = str(seq_meta["camera"])
        if not spec.has_hand_pose:
            raise RuntimeError(
                f"SHOW3D {spec.split} scene {spec.subject_id}/{spec.scene_id} has no "
                "official hand-pose annotation"
            )
        pose_by_agt = _pose_records_by_agt_id(_load_json(spec.pose_path))
        calibration = _load_json(
            spec.scene_dir / "camera_calibration" / f"{camera}.json"
        )
        frame_info_path = spec.scene_dir / "metadata" / "frame_info.json"
        if frame_info_path.is_file():
            frame_info = _load_json(frame_info_path)
            timeline_source = "frame_info"
        else:
            frame_info = recover_frame_info_from_calibrations(
                {camera: calibration}, pose_by_agt
            )
            timeline_source = "camera_calibration_recovery"
        recording_info_path = spec.scene_dir / "metadata" / "recording_info.json"
        recording_info = (
            _load_json(recording_info_path) if recording_info_path.is_file() else None
        )
        source_fps, fps_source = source_fps_from_timeline(frame_info, recording_info)
        caption, caption_record = _load_caption(spec.caption_path, spec.scene_id)
        package_options = self._build_options()
        if not self._cache_uses_packaged_timeline:
            package_options = replace(
                package_options,
                adjust_first_frame=False,
                include_first_img=False,
            )
        package = build_camera_package(
            spec=spec,
            camera=camera,
            frame_info=frame_info,
            pose_by_agt=pose_by_agt,
            calibration=calibration,
            source_fps=source_fps,
            timeline_source=f"{timeline_source}+fps:{fps_source}",
            caption=caption,
            caption_record=caption_record,
            options=package_options,
        )
        if int(package["length"]) != int(seq_meta["length"]):
            raise ValueError(
                f"SHOW3D seq_idx={seq_idx} package/cache length mismatch: "
                f"{package['length']} != {seq_meta['length']}"
            )
        if int(package["first_frame_offset"]) != int(
            seq_meta.get("first_frame_offset", 0)
        ):
            raise ValueError(
                f"SHOW3D seq_idx={seq_idx} package/cache first-frame offset mismatch"
            )
        if int(package["first_frame_idx"]) != int(
            seq_meta.get("first_frame_idx", 0)
        ):
            raise ValueError(
                f"SHOW3D seq_idx={seq_idx} package/cache first-frame index mismatch"
            )
        self._cached_package_seq_idx = seq_idx
        self._cached_package = package
        return package

    def _collect_hand_bbx_for_idx(
        self, dataset_idx: int
    ) -> dict[str, list[float] | None]:
        seq_meta, local_idx = self._resolve_dataset_idx(dataset_idx)
        package = self._build_package_for_seq(int(seq_meta["seq_idx"]))
        result: dict[str, list[float] | None] = {"lh": None, "rh": None}
        for hand_idx, hand_key in enumerate(("lh", "rh")):
            if not bool(package["has_bbx_mask"][local_idx, hand_idx]):
                continue
            cx, cy, side = package["bbx_tight_xys"][local_idx, hand_idx].tolist()
            half = 0.5 * side
            result[hand_key] = [cx - half, cy - half, cx + half, cy + half]
        return result

    def _build_options(self) -> BuildOptions:
        return BuildOptions(
            output_root=self.export_dataset_root,
            cameras=self.cameras,
            frame_step=self.frame_step,
            confidence_threshold=self.confidence_threshold,
            overwrite=self.overwrite,
            adjust_first_frame=self.adjust_first_frame,
            first_frame_min_ratio=self.first_frame_min_ratio,
            first_frame_max_search=self.first_frame_max_search,
            include_first_img=self.include_first_img,
        )

    def _selected_scenes(self) -> list[SceneSpec]:
        scenes = [
            spec
            for spec in self.scenes
            if spec.source_scene_idx % self.num_shards == self.shard_id
        ]
        if self.limit is not None:
            scenes = scenes[: self.limit]
        return scenes

    def build_sequence(self) -> list[PackageResult]:
        scenes = self._selected_scenes()
        package_count = len(scenes) * len(self.cameras)
        print(f"SHOW3D root: {self.root}", flush=True)
        print(
            f"Hand pose: {self.hand_pose_root} ({self.hand_pose_version})",
            flush=True,
        )
        print(f"Output root: {self.export_dataset_root}", flush=True)
        print(f"Scenes/packages: {len(scenes)} / {package_count}", flush=True)
        print(f"Cameras: {', '.join(self.cameras)}", flush=True)
        print(
            f"Frame step / confidence: {self.frame_step} / "
            f"{self.confidence_threshold}",
            flush=True,
        )
        print(
            "First frame: "
            f"adjust={self.adjust_first_frame} "
            f"min_ratio={self.first_frame_min_ratio} "
            f"max_search={self.first_frame_max_search} "
            f"include_rgb={self.include_first_img}",
            flush=True,
        )
        print(
            f"Logical/source split: {self.data_split}/{self.source_split}",
            flush=True,
        )
        print(f"Shard: {self.shard_id}/{self.num_shards}", flush=True)
        if self.dry_run:
            return []
        if not self.export_packages:
            raise RuntimeError(
                "SHOW3D.build_sequence() writes HDF5 packages; initialize with "
                "export_packages=True"
            )
        if not scenes:
            raise RuntimeError("No SHOW3D scenes matched the requested shard/limit")
        missing_pose = [spec for spec in scenes if not spec.has_hand_pose]
        if missing_pose:
            raise RuntimeError(
                f"SHOW3D {self.data_split} has no joints supervision for "
                f"{len(missing_pose)} selected scenes; the local test split has no "
                "hand-pose payload"
            )
        missing_pose_files = [
            spec.pose_path for spec in scenes if not spec.pose_path.is_file()
        ]
        if missing_pose_files:
            preview = ", ".join(str(path) for path in missing_pose_files[:3])
            raise FileNotFoundError(
                f"SHOW3D {self.hand_pose_version} is missing {len(missing_pose_files)} "
                f"selected pose files under {self.hand_pose_root}: {preview}"
            )

        options = self._build_options()
        results: list[PackageResult] = []
        if self.workers == 1:
            iterator = (_convert_scene_catching(scene, options) for scene in scenes)
            for completed, scene_results in enumerate(iterator, start=1):
                results.extend(scene_results)
                self._print_progress(completed, len(scenes), results)
        else:
            with ProcessPoolExecutor(max_workers=self.workers) as executor:
                futures = {
                    executor.submit(_convert_scene_catching, scene, options): scene
                    for scene in scenes
                }
                for completed, future in enumerate(as_completed(futures), start=1):
                    results.extend(future.result())
                    self._print_progress(completed, len(scenes), results)

        results.sort(key=lambda item: (item.source_scene_idx, item.camera))
        self.sequences = results
        manifest_path = self.manifest_path or self.export_dataset_root / (
            f"_show3d_manifest_{self.data_split}_shard_{self.shard_id:03d}_of_"
            f"{self.num_shards:03d}.json"
        )
        manifest_results = []
        for result in results:
            record = asdict(result)
            record["seq_idx"] = result.seq_idx
            manifest_results.append(record)
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "dataset_schema_version": SCHEMA_VERSION,
            "dataset_id": "show3d",
            "dataset_root": str(self.root),
            "source_index": str(
                (self.root / f"dataset_index_{self.source_split}.parquet").resolve()
            ),
            "source_index_sha256": _sha256_file(
                self.root / f"dataset_index_{self.source_split}.parquet"
            ),
            "source_scene_count": len(
                _read_official_index(self.root, self.source_split)
            ),
            "hand_pose_root": str(self.hand_pose_root),
            "hand_pose_version": self.hand_pose_version,
            "output_root": str(self.export_dataset_root),
            "split": self.data_split,
            "source_official_split": self.source_split,
            "test_subjects": (
                list(self.test_subjects)
                if self.test_subjects is not None
                else None
            ),
            "cameras": list(self.cameras),
            "frame_step": self.frame_step,
            "confidence_threshold": self.confidence_threshold,
            "adjust_first_frame": self.adjust_first_frame,
            "first_frame_min_ratio": self.first_frame_min_ratio,
            "first_frame_max_search": self.first_frame_max_search,
            "include_first_img": self.include_first_img,
            "first_frame_policy": {
                "camera_crop": "independent",
                "search_domain": "frame_info[::frame_step]",
                "search_interval": f"[0,{self.first_frame_max_search})",
                "bbox": "projected_umetrack21_tight_square",
                "visibility": "intersection_area/bbox_area",
                "threshold_inclusive": True,
            },
            "sequence_index_policy": (
                f"2 * official_{self.source_split}_row + camera_idx"
            ),
            "num_shards": self.num_shards,
            "shard_id": self.shard_id,
            "scenes": len(scenes),
            "expected_packages": package_count,
            "packages": len(results),
            "written_packages": sum(
                result.status in {"converted", "skipped_valid"}
                for result in results
            ),
            "skipped_first_frame_visibility": sum(
                result.status == "skipped_first_frame_visibility"
                for result in results
            ),
            "errors": sum(result.status == "error" for result in results),
            "text_embeddings": {
                "ready": False,
                "packages_with_text_embeds": 0,
                "note": "Run or reuse T5 embeddings only after HDF5 export.",
            },
            "results": manifest_results,
        }
        _write_json(manifest_path.resolve(), manifest)
        print(f"Manifest: {manifest_path}", flush=True)
        if manifest["errors"]:
            first_errors = [result for result in results if result.status == "error"][:5]
            details = "; ".join(
                f"{result.subject_id}/{result.scene_id}: {result.error}"
                for result in first_errors
            )
            raise RuntimeError(
                f"SHOW3D conversion failed for {manifest['errors']} packages. {details}"
            )
        if self.num_shards == 1 and self.limit is None:
            timeline_records = self._timeline_records_from_manifest(manifest)
            self._build_cache(timeline_records)
        return results

    def _print_progress(
        self, completed: int, total: int, results: list[PackageResult]
    ) -> None:
        if completed % self.progress_every == 0 or completed == total:
            errors = sum(result.status == "error" for result in results)
            skipped = sum(
                result.status == "skipped_first_frame_visibility"
                for result in results
            )
            print(
                f"[progress] scenes={completed}/{total} "
                f"skipped_visibility={skipped} errors={errors}",
                flush=True,
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pack corrected SHOW3D v2 UmeTrack joints into GENHAND v6-style "
            "HDF5 sequences."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_SHOW3D_ROOT,
        help=(
            "SHOW3D top-level root or media root containing scenes/ and the "
            "official split parquet files."
        ),
    )
    parser.add_argument(
        "--hand-pose-root",
        type=Path,
        default=None,
        help=(
            "Corrected hand-pose version root containing scenes/. Defaults to "
            "<dataset-root>/v2-handpose/v2."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_REBUILD_ROOT,
        help=(
            "Fresh SHOW3D staging root. Passing the mano_hand_transl_v6 root "
            "automatically appends show3d/, but a fresh sibling staging root is "
            "recommended for full rebuilds."
        ),
    )
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument(
        "--source-split",
        choices=("train",),
        default="train",
        help="Official labeled SHOW3D parquet split used as the source inventory.",
    )
    parser.add_argument(
        "--test-subjects",
        nargs="+",
        default=list(DEFAULT_TEST_SUBJECTS),
        help="Subject-held-out logical test set drawn from the source split.",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        choices=CAMERAS,
        default=list(CAMERAS),
        help="Each selected headset view is packed as an independent sample.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=2,
        help="Temporal subsampling step; 2 converts SHOW3D 60 fps to 30 fps.",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument(
        "--no-adjust-first-frame",
        dest="adjust_first_frame",
        action="store_false",
        help="Keep the source sequence start instead of trimming to a visible hand.",
    )
    parser.set_defaults(adjust_first_frame=True)
    parser.add_argument("--first-frame-min-ratio", type=float, default=0.3)
    parser.add_argument("--first-frame-max-search", type=int, default=200)
    parser.add_argument(
        "--no-first-img",
        dest="include_first_img",
        action="store_false",
        help="Do not decode and pack the adjusted sequence's first RGB frame.",
    )
    parser.set_defaults(include_first_img=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit scene jobs after sharding.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Only report discovered scene/package counts; do not read large pose "
            "JSON files."
        ),
    )
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--manifest", type=Path, default=None)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.frame_step < 1:
        raise ValueError("--frame-step must be >= 1")
    if not 0.0 <= args.confidence_threshold <= 1.0:
        raise ValueError("--confidence-threshold must be in [0,1]")
    if not 0.0 < args.first_frame_min_ratio <= 1.0:
        raise ValueError("--first-frame-min-ratio must be in (0,1]")
    if args.first_frame_max_search < 1:
        raise ValueError("--first-frame-max-search must be >= 1")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("--shard-id must be in [0, num_shards)")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")


def main() -> None:
    args = parse_args()
    _validate_args(args)
    cfg = {
        "DATA_ROOT": args.dataset_root,
        "HAND_POSE_ROOT": args.hand_pose_root,
        "HAND_POSE_VERSION": DEFAULT_HAND_POSE_VERSION,
        "DATA_SPLIT": args.split,
        "SOURCE_SPLIT": args.source_split,
        "TEST_SUBJECTS": args.test_subjects,
        "EXPORT_ROOT": args.output_root,
        "CAMERAS": tuple(args.cameras),
        "FRAME_STEP": args.frame_step,
        "CONFIDENCE_THRESHOLD": args.confidence_threshold,
        "ADJUST_FIRST_FRAME": args.adjust_first_frame,
        "FIRST_FRAME_MIN_RATIO": args.first_frame_min_ratio,
        "FIRST_FRAME_MAX_SEARCH": args.first_frame_max_search,
        "INCLUDE_FIRST_IMG": args.include_first_img,
        "WORKERS": args.workers,
        "NUM_SHARDS": args.num_shards,
        "SHARD_ID": args.shard_id,
        "LIMIT": args.limit,
        "OVERWRITE": args.overwrite,
        "DRY_RUN": args.dry_run,
        "PROGRESS_EVERY": args.progress_every,
        "MANIFEST": args.manifest,
    }
    dataset = SHOW3D(cfg, export_packages=True)
    dataset.build_sequence()


if __name__ == "__main__":
    main()
