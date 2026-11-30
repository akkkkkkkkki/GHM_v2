#!/usr/bin/env python3
"""Build action-level GenHand v6 HDF5 packages from audited Xperience-10M.

The inventory is sourced from the strict audit CSV.  Only rows whose complete
camera/hand contract passed and whose strict any-hand MANO coverage is at least
50 percent are materialized.  One action becomes one HDF5 package.  RGB remains
in the released MP4 and is referenced with ``mp4#frame=N`` locators.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DATASET_ID = "xperience"
SCHEMA_VERSION = "genhand_ego_v6"
LAYOUT_VERSION = "xperience_action_v1"
SOURCE_FPS = 20.0
IMAGE_WIDTH = 512
IMAGE_HEIGHT = 512
BBOX_MODEL_EXPANSION = 1.5
DEFAULT_SOURCE_ROOT = Path("/inspire/dataset/xperience-10m/hf")
DEFAULT_AUDIT_CSV = REPO_ROOT / "reports/xperience10m_audit_strict_v2/actions.csv"
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-body/public/qiuyang/xperience"
)
SIDE_NAMES = ("left", "right")
GRAVITY_WORLD = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)


class XperiencePackageError(RuntimeError):
    pass


@dataclass(frozen=True)
class ActionSpec:
    seq_idx: int
    join_key: str
    split: str
    action_id: str
    uuid: str
    episode: str
    segment_id: str
    action_index: int
    start_frame: int
    end_frame_inclusive: int
    length: int
    label: str
    description: str
    main_task: str
    sub_task: str
    mapping_mode: str
    any_hand_valid_frames: int
    any_hand_valid_fraction: float
    left_valid_frames: int
    right_valid_frames: int
    source_annotation: str
    source_video: str
    output_relpath: str


def _bool_text(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def capture_split(capture_id: str, val_fraction: float = 0.1) -> str:
    """Stable capture-disjoint split matching the Xperience online adapter."""
    if not 0.0 < float(val_fraction) < 1.0:
        raise ValueError(f"val_fraction must be in (0,1), got {val_fraction}")
    digest = hashlib.sha1(str(capture_id).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return "val" if bucket < float(val_fraction) else "train"


def _episode_sort_key(value: str) -> tuple[int, int | str]:
    suffix = str(value).removeprefix("ep")
    return (0, int(suffix)) if suffix.isdigit() else (1, str(value))


def _row_sort_key(row: Mapping[str, str]) -> tuple[Any, ...]:
    return (
        row["uuid"],
        _episode_sort_key(row["episode"]),
        int(row["start_frame"]),
        int(row["end_frame_inclusive"]),
        str(row["segment_id"]),
        int(row["action_index"]),
        row["action_id"],
    )


def load_audited_actions(
    audit_csv: Path,
    source_root: Path,
    output_root: Path,
    *,
    val_fraction: float,
) -> list[ActionSpec]:
    if not audit_csv.is_file():
        raise FileNotFoundError(f"Strict action audit CSV not found: {audit_csv}")
    required_columns = {
        "action_id",
        "uuid",
        "episode",
        "segment_id",
        "action_index",
        "start_frame",
        "end_frame_inclusive",
        "num_frames",
        "label",
        "description",
        "main_task",
        "sub_task",
        "mapping_mode",
        "packaging_fields_complete",
        "packable_mano_ge_0_50",
        "left_valid_frames",
        "right_valid_frames",
        "any_hand_valid_frames",
        "any_hand_valid_fraction",
    }
    rows: list[dict[str, str]] = []
    with audit_csv.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required_columns - set(reader.fieldnames or ())
        if missing:
            raise XperiencePackageError(
                f"Audit CSV is missing required columns: {sorted(missing)}"
            )
        for row in reader:
            if not _bool_text(row["packable_mano_ge_0_50"]):
                continue
            if not _bool_text(row["packaging_fields_complete"]):
                raise XperiencePackageError(
                    f"Packable row contradicts field completeness: {row['action_id']}"
                )
            rows.append(row)
    rows.sort(key=_row_sort_key)

    specs: list[ActionSpec] = []
    seen_actions: set[str] = set()
    for seq_idx, row in enumerate(rows):
        action_id = row["action_id"]
        if action_id in seen_actions:
            raise XperiencePackageError(f"Duplicate audited action_id: {action_id}")
        seen_actions.add(action_id)
        start = int(row["start_frame"])
        end = int(row["end_frame_inclusive"])
        length = int(row["num_frames"])
        if end - start + 1 != length or length <= 0:
            raise XperiencePackageError(
                f"Invalid audited interval for {action_id}: {start}..{end}, length={length}"
            )
        split = capture_split(row["uuid"], val_fraction)
        episode_dir = source_root / row["uuid"] / row["episode"]
        output_relpath = f"main/{split}/seq_{seq_idx:06d}.h5"
        specs.append(
            ActionSpec(
                seq_idx=seq_idx,
                join_key=str(seq_idx),
                split=split,
                action_id=action_id,
                uuid=row["uuid"],
                episode=row["episode"],
                segment_id=str(row["segment_id"]),
                action_index=int(row["action_index"]),
                start_frame=start,
                end_frame_inclusive=end,
                length=length,
                label=row["label"].strip(),
                description=row["description"].strip(),
                main_task=row["main_task"].strip(),
                sub_task=row["sub_task"].strip(),
                mapping_mode=row["mapping_mode"].strip(),
                any_hand_valid_frames=int(row["any_hand_valid_frames"]),
                any_hand_valid_fraction=float(row["any_hand_valid_fraction"]),
                left_valid_frames=int(row["left_valid_frames"]),
                right_valid_frames=int(row["right_valid_frames"]),
                source_annotation=str((episode_dir / "annotation.hdf5").resolve()),
                source_video=str((episode_dir / "stereo_left.mp4").resolve()),
                output_relpath=output_relpath,
            )
        )
    if not specs:
        raise XperiencePackageError("Strict audit selected no packable actions")
    return specs


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_inventory(
    specs: Sequence[ActionSpec],
    *,
    output_root: Path,
    source_root: Path,
    audit_csv: Path,
    val_fraction: float,
) -> tuple[Path, Path]:
    manifest_dir = output_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "xperience_actions.jsonl"
    temporary = manifest_path.with_name(f".{manifest_path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            for spec in specs:
                stream.write(
                    json.dumps(asdict(spec), ensure_ascii=False, sort_keys=True) + "\n"
                )
        os.replace(temporary, manifest_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    split_counts = Counter(spec.split for spec in specs)
    split_frames = Counter()
    split_captures: dict[str, set[str]] = defaultdict(set)
    split_episodes: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for spec in specs:
        split_frames[spec.split] += spec.length
        split_captures[spec.split].add(spec.uuid)
        split_episodes[spec.split].add((spec.uuid, spec.episode))
    overlap = split_captures["train"] & split_captures["val"]
    if overlap:
        raise XperiencePackageError(
            f"Capture-disjoint split failed for {len(overlap)} capture IDs"
        )
    lengths = np.asarray([spec.length for spec in specs], dtype=np.int64)
    summary = {
        "dataset_id": DATASET_ID,
        "dataset_schema_version": SCHEMA_VERSION,
        "layout_version": LAYOUT_VERSION,
        "source_root": str(source_root.resolve()),
        "strict_audit_csv": str(audit_csv.resolve()),
        "output_root": str(output_root.resolve()),
        "selection": "packaging_fields_complete and strict any-hand MANO coverage >= 0.50",
        "action_count": len(specs),
        "frames_with_action_overlap": int(sum(spec.length for spec in specs)),
        "hours_with_action_overlap_at_20fps": float(
            sum(spec.length for spec in specs) / SOURCE_FPS / 3600.0
        ),
        "capture_count": len({spec.uuid for spec in specs}),
        "episode_count": len({(spec.uuid, spec.episode) for spec in specs}),
        "val_fraction_hash_threshold": float(val_fraction),
        "split_policy": "sha1_capture_disjoint_v1",
        "splits": {
            split: {
                "actions": int(split_counts[split]),
                "frames_with_action_overlap": int(split_frames[split]),
                "captures": len(split_captures[split]),
                "episodes": len(split_episodes[split]),
            }
            for split in ("train", "val")
        },
        "capture_overlap_between_train_val": 0,
        "action_length_frames": {
            "min": int(lengths.min()),
            "p25": float(np.percentile(lengths, 25)),
            "median": float(np.percentile(lengths, 50)),
            "mean": float(lengths.mean()),
            "p75": float(np.percentile(lengths, 75)),
            "p90": float(np.percentile(lengths, 90)),
            "p95": float(np.percentile(lengths, 95)),
            "max": int(lengths.max()),
        },
        "action_count_at_least_frames": {
            str(threshold): int((lengths >= threshold).sum())
            for threshold in (30, 61, 120, 240, 360, 600)
        },
        "main_h5": "main/<split>/seq_<global_seq_idx>.h5",
        "sidecar_join": "sidecars/<kind>/xperience/<split>/<join_key>.h5",
    }
    summary_path = manifest_dir / "xperience_summary.json"
    _atomic_write_json(summary_path, summary)
    return manifest_path, summary_path


def read_inventory(path: Path) -> list[ActionSpec]:
    if not path.is_file():
        raise FileNotFoundError(f"Inventory not found: {path}")
    specs: list[ActionSpec] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                specs.append(ActionSpec(**json.loads(text)))
            except Exception as exc:
                raise XperiencePackageError(
                    f"Invalid inventory row {path}:{line_number}: {exc}"
                ) from exc
    return specs


def _rotation_matrix_valid(matrix: np.ndarray, tolerance: float = 2e-3) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Rotation matrix must end in (3,3), got {matrix.shape}")
    finite = np.isfinite(matrix).all(axis=(-2, -1))
    safe = np.where(finite[..., None, None], matrix, np.eye(3, dtype=np.float64))
    gram = safe @ np.swapaxes(safe, -2, -1)
    orth_error = np.max(
        np.abs(gram - np.eye(3, dtype=np.float64)), axis=(-2, -1)
    )
    determinant = np.linalg.det(safe)
    return finite & (orth_error <= tolerance) & (
        np.abs(determinant - 1.0) <= tolerance
    )


def _valid_transform(transform: np.ndarray) -> bool:
    transform = np.asarray(transform, dtype=np.float64)
    return bool(
        transform.shape == (4, 4)
        and np.isfinite(transform).all()
        and np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=2e-3)
        and bool(_rotation_matrix_valid(transform[:3, :3]).item())
    )


def compose_xperience_w2c(
    quat_wxyz: np.ndarray,
    trans_xyz: np.ndarray,
    T_c0_b: np.ndarray,
) -> np.ndarray:
    quaternion = np.asarray(quat_wxyz, dtype=np.float64)
    translation = np.asarray(trans_xyz, dtype=np.float64)
    rig = np.asarray(T_c0_b, dtype=np.float64)
    if quaternion.ndim != 2 or quaternion.shape[1] != 4:
        raise ValueError(f"Expected quaternion (F,4), got {quaternion.shape}")
    if translation.shape != (len(quaternion), 3):
        raise ValueError(f"Expected translation {(len(quaternion), 3)}, got {translation.shape}")
    if not _valid_transform(rig):
        raise ValueError("Invalid calibration/cam01/T_c0_b")
    norms = np.linalg.norm(quaternion, axis=1)
    if not (
        np.isfinite(quaternion).all()
        and np.isfinite(translation).all()
        and (norms > 1e-8).all()
    ):
        raise ValueError("Invalid SLAM quaternion/translation")
    xyzw = (quaternion / norms[:, None])[:, [1, 2, 3, 0]]
    world_to_body = np.repeat(
        np.eye(4, dtype=np.float64)[None], len(quaternion), axis=0
    )
    world_to_body[:, :3, :3] = Rotation.from_quat(xyzw).as_matrix()
    world_to_body[:, :3, 3] = translation
    return (rig[None] @ world_to_body).astype(np.float32)


def normalize_T_w2c(T_w2c: np.ndarray) -> np.ndarray:
    T_w2c = np.asarray(T_w2c, dtype=np.float64)
    if T_w2c.ndim != 3 or T_w2c.shape[1:] != (4, 4) or len(T_w2c) == 0:
        raise ValueError(f"Expected nonempty T_w2c (F,4,4), got {T_w2c.shape}")
    T_c2w = np.linalg.inv(T_w2c)
    R0 = T_c2w[0, :3, :3]
    t0 = T_c2w[0, :3, 3]
    normalized_c2w = np.repeat(
        np.eye(4, dtype=np.float64)[None], len(T_w2c), axis=0
    )
    normalized_c2w[:, :3, :3] = np.einsum(
        "ij,fjk->fik", R0.T, T_c2w[:, :3, :3]
    )
    normalized_c2w[:, :3, 3] = np.einsum(
        "ij,fj->fi", R0.T, T_c2w[:, :3, 3] - t0
    )
    return np.linalg.inv(normalized_c2w).astype(np.float32)


def camera_motion(T_w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    length = len(T_w2c)
    if length == 1:
        return (
            np.asarray([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float32),
            np.zeros((1, 3), dtype=np.float32),
        )
    relative = np.einsum(
        "fij,fkj->fik", T_w2c[1:, :3, :3], T_w2c[:-1, :3, :3]
    )
    angular = relative[:, :2, :].reshape(-1, 6).astype(np.float32)
    translation = np.diff(T_w2c[:, :3, 3], axis=0).astype(np.float32)
    return (
        np.concatenate([angular, angular[-1:]], axis=0),
        np.concatenate([translation, translation[-1:]], axis=0),
    )


def camera_to_gravity_rotation(
    R_w2c: np.ndarray,
    gravity_world: np.ndarray = GRAVITY_WORLD,
) -> np.ndarray:
    gravity_camera = np.einsum("fij,j->fi", R_w2c, gravity_world)
    camera_z = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    axis_x = np.cross(gravity_camera, camera_z[None])
    norm = np.linalg.norm(axis_x, axis=-1, keepdims=True)
    axis_x = axis_x / np.clip(norm, 1e-5, None)
    axis_x[norm[:, 0] < 1e-5] = np.asarray(
        [1.0, 0.0, 0.0], dtype=np.float32
    )
    axis_z = np.cross(axis_x, gravity_camera)
    R_gv2c = np.stack([axis_x, gravity_camera, axis_z], axis=-1)
    return np.swapaxes(R_gv2c, -1, -2).astype(np.float32)


EPISODE_ARRAY_PATHS = (
    "video/frame_number",
    "video/device_timestamp",
    "slam/quat_wxyz",
    "slam/trans_xyz",
) + tuple(
    f"hand_mocap/{side}_{suffix}"
    for side in SIDE_NAMES
    for suffix in (
        "joints_3d",
        "mano_hand_betas",
        "mano_hand_global_orient",
        "mano_hand_pose",
        "translation",
    )
)


def read_episode_arrays(annotation_path: Path) -> dict[str, np.ndarray]:
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Source annotation missing: {annotation_path}")
    with h5py.File(annotation_path, "r") as h5_file:
        required = (*EPISODE_ARRAY_PATHS, "calibration/cam01/K", "calibration/cam01/T_c0_b")
        missing = [path for path in required if path not in h5_file]
        if missing:
            raise XperiencePackageError(
                f"{annotation_path}: missing required arrays {missing}"
            )
        result = {path: np.asarray(h5_file[path]) for path in EPISODE_ARRAY_PATHS}
        result["calibration/cam01/K"] = np.asarray(
            h5_file["calibration/cam01/K"], dtype=np.float32
        )
        result["calibration/cam01/T_c0_b"] = np.asarray(
            h5_file["calibration/cam01/T_c0_b"], dtype=np.float32
        )
    lengths = {path: len(value) for path, value in result.items() if path in EPISODE_ARRAY_PATHS}
    if len(set(lengths.values())) != 1:
        raise XperiencePackageError(
            f"{annotation_path}: frame-array length mismatch {lengths}"
        )
    return result


def _slice(arrays: Mapping[str, np.ndarray], path: str, spec: ActionSpec) -> np.ndarray:
    return np.asarray(arrays[path][spec.start_frame : spec.end_frame_inclusive + 1])


def _project_valid_joints(
    joints_c: np.ndarray,
    joint_valid: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    length = len(joints_c)
    kp2d = np.zeros((length, 2, 21, 2), dtype=np.float32)
    bbox_tight = np.zeros((length, 2, 3), dtype=np.float32)
    bbox_model = np.zeros_like(bbox_tight)
    bbox_valid = np.zeros((length, 2), dtype=np.bool_)
    for frame_index in range(length):
        for side_index in range(2):
            mask = joint_valid[frame_index, side_index]
            if not bool(mask.any()):
                continue
            points = joints_c[frame_index, side_index, mask]
            projected_h = (K @ points.T).T
            projected = projected_h[:, :2] / projected_h[:, 2:3]
            kp2d[frame_index, side_index, mask] = projected.astype(np.float32)
            if len(projected) < 3 or not np.isfinite(projected).all():
                continue
            minimum = projected.min(axis=0)
            maximum = projected.max(axis=0)
            center = (minimum + maximum) * 0.5
            side = float(np.max(maximum - minimum))
            if not np.isfinite(side) or side <= 1.0:
                continue
            tight = np.asarray([center[0], center[1], side], dtype=np.float32)
            model = tight.copy()
            model[2] *= np.float32(BBOX_MODEL_EXPANSION)
            bbox_tight[frame_index, side_index] = tight
            bbox_model[frame_index, side_index] = model
            half = float(model[2]) * 0.5
            bbox_valid[frame_index, side_index] = bool(
                float(model[0]) + half >= 0.0
                and float(model[1]) + half >= 0.0
                and float(model[0]) - half < IMAGE_WIDTH
                and float(model[1]) - half < IMAGE_HEIGHT
            )
    return kp2d, bbox_tight, bbox_model, bbox_valid


def build_action_payload(
    spec: ActionSpec,
    arrays: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    if spec.end_frame_inclusive >= len(arrays["video/frame_number"]):
        raise XperiencePackageError(
            f"{spec.action_id}: interval exceeds source arrays"
        )
    K_flat = np.asarray(arrays["calibration/cam01/K"], dtype=np.float32).reshape(-1)
    if K_flat.shape != (4,) or not np.isfinite(K_flat).all() or (K_flat[:2] <= 0).any():
        raise XperiencePackageError(f"{spec.action_id}: invalid cam01/K {K_flat}")
    fx, fy, cx, cy = K_flat.tolist()
    K = np.asarray(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    T_w2c_raw = compose_xperience_w2c(
        _slice(arrays, "slam/quat_wxyz", spec),
        _slice(arrays, "slam/trans_xyz", spec),
        arrays["calibration/cam01/T_c0_b"],
    )
    T_w2c = normalize_T_w2c(T_w2c_raw)
    T_c2w_raw = np.linalg.inv(T_w2c_raw).astype(np.float32)
    cam_angvel, cam_tvel = camera_motion(T_w2c)

    length = spec.length
    mano_c = {
        "pose": np.zeros((length, 2, 45), dtype=np.float32),
        "shape": np.zeros((length, 2, 10), dtype=np.float32),
        "global_orient": np.zeros((length, 2, 3), dtype=np.float32),
        "transl": np.zeros((length, 2, 3), dtype=np.float32),
    }
    mano_w = {key: np.zeros_like(value) for key, value in mano_c.items()}
    joints_c = np.zeros((length, 2, 21, 3), dtype=np.float32)
    joints_w = np.zeros_like(joints_c)
    hand_valid = np.zeros((length, 2), dtype=np.bool_)
    joint_valid = np.zeros((length, 2, 21), dtype=np.bool_)

    for side_index, side in enumerate(SIDE_NAMES):
        source_joints = _slice(arrays, f"hand_mocap/{side}_joints_3d", spec).astype(
            np.float32
        )
        betas = _slice(arrays, f"hand_mocap/{side}_mano_hand_betas", spec).astype(
            np.float32
        )
        global_matrix = _slice(
            arrays, f"hand_mocap/{side}_mano_hand_global_orient", spec
        ).reshape(length, 3, 3)
        pose_matrix = _slice(
            arrays, f"hand_mocap/{side}_mano_hand_pose", spec
        ).reshape(length, 15, 3, 3)
        translation = _slice(
            arrays, f"hand_mocap/{side}_translation", spec
        ).astype(np.float32)

        finite_joints = np.isfinite(source_joints).all(axis=(1, 2))
        nonzero_joints = np.linalg.norm(
            np.nan_to_num(source_joints), axis=(1, 2)
        ) > 1e-8
        positive_joints = np.isfinite(source_joints).all(axis=-1) & (
            source_joints[..., 2] > 1e-4
        )
        valid = (
            finite_joints
            & nonzero_joints
            & (positive_joints.sum(axis=1) >= 11)
            & np.isfinite(betas).all(axis=1)
            & np.isfinite(translation).all(axis=1)
            & (translation[:, 2] > 1e-4)
            & _rotation_matrix_valid(global_matrix)
            & _rotation_matrix_valid(pose_matrix).all(axis=1)
        )
        valid_indices = np.flatnonzero(valid)
        if not len(valid_indices):
            continue

        global_aa = Rotation.from_matrix(global_matrix[valid]).as_rotvec().astype(
            np.float32
        )
        pose_aa = Rotation.from_matrix(
            pose_matrix[valid].reshape(-1, 3, 3)
        ).as_rotvec().reshape(-1, 45).astype(np.float32)
        world_global_matrix = np.einsum(
            "fij,fjk->fik",
            T_c2w_raw[valid_indices, :3, :3],
            global_matrix[valid],
        )
        world_global_aa = Rotation.from_matrix(world_global_matrix).as_rotvec().astype(
            np.float32
        )
        source_valid_joints = source_joints[valid]
        target_world_joints = (
            np.einsum(
                "fij,fkj->fki",
                T_c2w_raw[valid_indices, :3, :3],
                source_valid_joints,
            )
            + T_c2w_raw[valid_indices, None, :3, 3]
        ).astype(np.float32)

        # MANO's zero-translation wrist is the shape-dependent root center and
        # is invariant to global orientation.  Recover it exactly from the
        # released camera-space wrist and translation, then wrist-align the
        # world-space parameters.  A rigid transform of translation alone is
        # wrong because MANO rotates around this non-zero center.
        mano_root_center = source_valid_joints[:, 0] - translation[valid]
        world_translation = target_world_joints[:, 0] - mano_root_center

        mano_c["pose"][valid, side_index] = pose_aa
        mano_c["shape"][valid, side_index] = betas[valid]
        mano_c["global_orient"][valid, side_index] = global_aa
        mano_c["transl"][valid, side_index] = translation[valid]
        mano_w["pose"][valid, side_index] = pose_aa
        mano_w["shape"][valid, side_index] = betas[valid]
        mano_w["global_orient"][valid, side_index] = world_global_aa
        mano_w["transl"][valid, side_index] = world_translation
        joints_c[valid, side_index] = source_valid_joints
        joints_w[valid, side_index] = target_world_joints
        hand_valid[valid, side_index] = True
        joint_valid[valid, side_index] = positive_joints[valid]

    any_valid = hand_valid.any(axis=1)
    actual_fraction = float(any_valid.mean())
    if actual_fraction < 0.5:
        raise XperiencePackageError(
            f"{spec.action_id}: strict MANO coverage changed to {actual_fraction:.9f}"
        )
    if int(any_valid.sum()) != spec.any_hand_valid_frames:
        raise XperiencePackageError(
            f"{spec.action_id}: audited any-hand frames={spec.any_hand_valid_frames}, "
            f"rebuilt={int(any_valid.sum())}"
        )
    if tuple(hand_valid.sum(axis=0).tolist()) != (
        spec.left_valid_frames,
        spec.right_valid_frames,
    ):
        raise XperiencePackageError(
            f"{spec.action_id}: audited side coverage changed"
        )

    kp2d, bbox_tight, bbox_model, bbox_valid = _project_valid_joints(
        joints_c, joint_valid, K
    )
    source_frames = np.arange(
        spec.start_frame, spec.end_frame_inclusive + 1, dtype=np.int64
    )
    image_paths = [
        f"{spec.source_video}#frame={int(frame):06d}" for frame in source_frames
    ]
    caption = spec.description or spec.label
    if not caption:
        raise XperiencePackageError(f"{spec.action_id}: empty action text")
    return {
        "length": length,
        "caption": caption,
        "K_fullimg": K,
        "T_w2c_raw": T_w2c_raw,
        "T_w2c": T_w2c,
        "R_c2gv": camera_to_gravity_rotation(T_w2c_raw[:, :3, :3]),
        "gravity_vec": GRAVITY_WORLD.copy(),
        "cam_angvel": cam_angvel,
        "cam_tvel": cam_tvel,
        "mano_params_c": mano_c,
        "mano_params_w": mano_w,
        "joints_3d_c": joints_c,
        "joints_3d_w": joints_w,
        "kp2d": kp2d,
        "bbx_tight_xys": bbox_tight,
        "bbx_xys": bbox_model,
        "image_paths": image_paths,
        "hand_valid_mask": hand_valid,
        "joint_valid_mask": joint_valid,
        "has_bbx_mask": bbox_valid,
        "has_img_mask": np.ones(length, dtype=np.bool_),
        "has_cam_mask": np.ones(length, dtype=np.bool_),
        "has_scene_mask": np.zeros(length, dtype=np.bool_),
        "source_frame_indices": source_frames,
        "source_video_frame_number": _slice(
            arrays, "video/frame_number", spec
        ).astype(np.int64),
        "source_device_timestamp": _slice(
            arrays, "video/device_timestamp", spec
        ),
        "actual_any_hand_valid_fraction": actual_fraction,
    }


def _dataset_kwargs(value: np.ndarray, compression: str | None) -> dict[str, Any]:
    if value.ndim == 0 or value.size == 0 or compression is None:
        return {}
    kwargs: dict[str, Any] = {"compression": compression, "shuffle": True}
    if compression == "gzip":
        kwargs["compression_opts"] = 4
    return kwargs


def _write_array(
    parent: h5py.Group,
    name: str,
    value: Any,
    *,
    dtype: Any | None = None,
    compression: str | None,
) -> None:
    array = np.asarray(value, dtype=dtype)
    parent.create_dataset(
        name,
        data=array,
        dtype=dtype,
        **_dataset_kwargs(array, compression),
    )


def _write_strings(parent: h5py.Group, name: str, values: Sequence[str]) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    parent.create_dataset(name, data=np.asarray(list(values), dtype=object), dtype=dtype)


def _write_scalar_mask(group: h5py.Group, name: str, value: bool) -> None:
    group.attrs[name] = bool(value)
    group.create_dataset(name, data=np.bool_(value))


def write_package_atomic(
    output_path: Path,
    *,
    spec: ActionSpec,
    payload: Mapping[str, Any],
    compression: str | None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    try:
        with h5py.File(temporary, "w") as output:
            output.attrs.update(
                {
                    "status": "writing",
                    "complete": False,
                    "length": spec.length,
                    "join_key": spec.join_key,
                    "seq_idx": spec.seq_idx,
                    "sequence_id": spec.action_id,
                    "dataset_id": DATASET_ID,
                    "split": spec.split,
                    "dataset_schema_version": SCHEMA_VERSION,
                    "genhand_layout_version": LAYOUT_VERSION,
                    "train_task": "reconstruction",
                    "caption": payload["caption"],
                    "has_text": True,
                    "text_embeds_pending": True,
                    "contains_f_imgseq": False,
                    "contains_imgseq": False,
                    "contains_first_img": False,
                    "contains_xyzmap": False,
                    "scene_pending_da3": True,
                    "image_path_format": "video_frame_uri",
                    "image_width": IMAGE_WIDTH,
                    "image_height": IMAGE_HEIGHT,
                    "source_fps": SOURCE_FPS,
                    "fps": SOURCE_FPS,
                    "camera_projection": "linear_pinhole",
                    "camera_extrinsics_source": "cam01_T_c0_b_times_slam_world_to_body",
                    "world_frame": "xperience_slam_world_z_up",
                    "gravity_world": "[0,0,-1]",
                    "bbox_coordinate_space": "full_image_pixels",
                    "bbox_source": "projected_xperience_mano21",
                    "bbox_schema_version": "gt_mano21_square_v1",
                    "bbox_tight_expansion": 1.0,
                    "bbox_model_expansion": BBOX_MODEL_EXPANSION,
                    "mano_pose_source": "full_rotation_matrices_already_include_hand_mean",
                    "mano_axis_angle_contract": "flat_hand_mean_true_direct_full_axis_angle",
                    "mano_world_translation_conversion": "source_wrist_aligned_root_center_v1",
                    "hand_order": json.dumps(list(SIDE_NAMES)),
                    "selection_mano_valid_fraction_min": 0.5,
                }
            )
            for name in (
                "K_fullimg",
                "T_w2c_raw",
                "T_w2c",
                "R_c2gv",
                "gravity_vec",
                "cam_angvel",
                "cam_tvel",
                "joints_3d_c",
                "joints_3d_w",
                "kp2d",
                "bbx_tight_xys",
                "bbx_xys",
            ):
                _write_array(
                    output,
                    name,
                    payload[name],
                    dtype=np.float32,
                    compression=compression,
                )
            _write_strings(output, "image_paths", payload["image_paths"])
            _write_strings(output, "text_options", [str(payload["caption"])])
            _write_strings(output, "text_option_coord_state", ["without_coord"])
            _write_array(
                output,
                "text_option_group_id",
                np.zeros(1, dtype=np.int64),
                compression=compression,
            )

            for group_name in ("mano_params_c", "mano_params_w"):
                group = output.create_group(group_name)
                for key in ("pose", "shape", "global_orient", "transl"):
                    _write_array(
                        group,
                        key,
                        payload[group_name][key],
                        dtype=np.float32,
                        compression=compression,
                    )

            mask = output.create_group("mask")
            _write_scalar_mask(mask, "valid", True)
            _write_scalar_mask(mask, "has_text", True)
            _write_scalar_mask(mask, "has_mano", True)
            _write_scalar_mask(mask, "has_joint3d", True)
            _write_scalar_mask(mask, "has_2d", bool(payload["has_bbx_mask"].any()))
            _write_scalar_mask(mask, "has_cam", True)
            _write_scalar_mask(mask, "spv_incam_only", False)
            for name, dtype in (
                ("hand_valid_mask", np.bool_),
                ("joint_valid_mask", np.bool_),
                ("has_bbx_mask", np.bool_),
                ("has_img_mask", np.bool_),
            ):
                _write_array(
                    mask,
                    name,
                    payload[name],
                    dtype=dtype,
                    compression=compression,
                )

            condition = output.create_group("condition_mask")
            _write_array(
                condition,
                "has_2d_mask",
                payload["has_bbx_mask"].any(axis=1),
                dtype=np.bool_,
                compression=compression,
            )
            _write_array(
                condition,
                "has_cam_mask",
                payload["has_cam_mask"],
                dtype=np.bool_,
                compression=compression,
            )
            _write_array(
                condition,
                "has_scene_mask",
                payload["has_scene_mask"],
                dtype=np.bool_,
                compression=compression,
            )

            meta = output.create_group("meta")
            meta.attrs.update(
                {
                    "dataset_id": DATASET_ID,
                    "seq_idx": spec.seq_idx,
                    "sequence_id": spec.action_id,
                    "action_id": spec.action_id,
                    "capture_id": spec.uuid,
                    "episode": spec.episode,
                    "segment_id": spec.segment_id,
                    "action_index": spec.action_index,
                    "split": spec.split,
                    "length": spec.length,
                    "is_ego": True,
                    "handside": "both",
                    "label": spec.label,
                    "description": spec.description,
                    "main_task": spec.main_task,
                    "sub_task": spec.sub_task,
                    "mapping_mode": spec.mapping_mode,
                    "source_annotation": spec.source_annotation,
                    "source_video": spec.source_video,
                    "start_frame": spec.start_frame,
                    "end_frame_inclusive": spec.end_frame_inclusive,
                    "audited_any_hand_valid_frames": spec.any_hand_valid_frames,
                    "audited_any_hand_valid_fraction": spec.any_hand_valid_fraction,
                    "rebuilt_any_hand_valid_fraction": payload[
                        "actual_any_hand_valid_fraction"
                    ],
                }
            )
            for name in (
                "source_frame_indices",
                "source_video_frame_number",
                "source_device_timestamp",
            ):
                _write_array(
                    meta,
                    name,
                    payload[name],
                    compression=compression,
                )
            output.attrs["status"] = "complete"
            output.attrs["complete"] = True
            output.flush()
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def validate_package(
    path: Path,
    expected: ActionSpec | None = None,
    *,
    full: bool = True,
) -> dict[str, Any]:
    with h5py.File(path, "r") as h5_file:
        length = int(h5_file.attrs.get("length", -1))
        if str(h5_file.attrs.get("status", "")) != "complete" or not bool(
            h5_file.attrs.get("complete", False)
        ):
            raise XperiencePackageError(f"{path}: package is incomplete")
        if str(h5_file.attrs.get("dataset_id", "")) != DATASET_ID:
            raise XperiencePackageError(f"{path}: wrong dataset_id")
        if str(h5_file.attrs.get("dataset_schema_version", "")) != SCHEMA_VERSION:
            raise XperiencePackageError(f"{path}: wrong schema")
        if expected is not None:
            if length != expected.length:
                raise XperiencePackageError(f"{path}: manifest length mismatch")
            if str(h5_file.attrs.get("join_key", "")) != expected.join_key:
                raise XperiencePackageError(f"{path}: manifest join_key mismatch")
            if str(h5_file.attrs.get("sequence_id", "")) != expected.action_id:
                raise XperiencePackageError(f"{path}: manifest action_id mismatch")
        required_shapes = {
            "K_fullimg": (3, 3),
            "T_w2c_raw": (length, 4, 4),
            "T_w2c": (length, 4, 4),
            "R_c2gv": (length, 3, 3),
            "cam_angvel": (length, 6),
            "cam_tvel": (length, 3),
            "joints_3d_c": (length, 2, 21, 3),
            "joints_3d_w": (length, 2, 21, 3),
            "kp2d": (length, 2, 21, 2),
            "bbx_tight_xys": (length, 2, 3),
            "bbx_xys": (length, 2, 3),
            "image_paths": (length,),
            "mano_params_c/pose": (length, 2, 45),
            "mano_params_c/shape": (length, 2, 10),
            "mano_params_c/global_orient": (length, 2, 3),
            "mano_params_c/transl": (length, 2, 3),
            "mano_params_w/pose": (length, 2, 45),
            "mano_params_w/shape": (length, 2, 10),
            "mano_params_w/global_orient": (length, 2, 3),
            "mano_params_w/transl": (length, 2, 3),
            "mask/hand_valid_mask": (length, 2),
            "mask/joint_valid_mask": (length, 2, 21),
            "mask/has_bbx_mask": (length, 2),
            "mask/has_img_mask": (length,),
            "condition_mask/has_2d_mask": (length,),
            "condition_mask/has_cam_mask": (length,),
            "condition_mask/has_scene_mask": (length,),
            "meta/source_frame_indices": (length,),
        }
        for key, shape in required_shapes.items():
            if key not in h5_file or tuple(h5_file[key].shape) != shape:
                actual = tuple(h5_file[key].shape) if key in h5_file else None
                raise XperiencePackageError(
                    f"{path}: {key}={actual}, expected {shape}"
                )
        hand_valid = np.asarray(h5_file["mask/hand_valid_mask"], dtype=np.bool_)
        joint_valid = np.asarray(h5_file["mask/joint_valid_mask"], dtype=np.bool_)
        if float(hand_valid.any(axis=1).mean()) < 0.5:
            raise XperiencePackageError(f"{path}: MANO coverage below 50 percent")
        if bool((joint_valid & ~hand_valid[..., None]).any()):
            raise XperiencePackageError(f"{path}: joint mask exceeds hand mask")
        if not np.asarray(
            h5_file["condition_mask/has_cam_mask"], dtype=np.bool_
        ).all():
            raise XperiencePackageError(f"{path}: camera mask is incomplete")
        if np.asarray(
            h5_file["condition_mask/has_scene_mask"], dtype=np.bool_
        ).any():
            raise XperiencePackageError(f"{path}: main H5 falsely claims embedded scene")
        if not full:
            return {
                "length": length,
                "any_hand_valid_frames": int(hand_valid.any(axis=1).sum()),
            }
        for key in (
            "K_fullimg",
            "T_w2c_raw",
            "T_w2c",
            "R_c2gv",
            "cam_angvel",
            "cam_tvel",
            "joints_3d_c",
            "joints_3d_w",
            "kp2d",
            "bbx_tight_xys",
            "bbx_xys",
            "mano_params_c/pose",
            "mano_params_c/shape",
            "mano_params_c/global_orient",
            "mano_params_c/transl",
            "mano_params_w/pose",
            "mano_params_w/shape",
            "mano_params_w/global_orient",
            "mano_params_w/transl",
        ):
            if not np.isfinite(np.asarray(h5_file[key])).all():
                raise XperiencePackageError(f"{path}: non-finite values in {key}")
        T_raw = np.asarray(h5_file["T_w2c_raw"], dtype=np.float32)
        T_norm = np.asarray(h5_file["T_w2c"], dtype=np.float32)
        if float(np.max(np.abs(T_norm[0] - np.eye(4)))) > 3e-4:
            raise XperiencePackageError(f"{path}: normalized first camera is not identity")
        joints_c = np.asarray(h5_file["joints_3d_c"], dtype=np.float32)
        joints_w = np.asarray(h5_file["joints_3d_w"], dtype=np.float32)
        transformed = (
            np.einsum("fij,fhkj->fhki", T_raw[:, :3, :3], joints_w)
            + T_raw[:, None, None, :3, 3]
        )
        transform_error = (
            float(np.max(np.abs(transformed - joints_c)[joint_valid]))
            if joint_valid.any()
            else 0.0
        )
        if transform_error > 3e-4:
            raise XperiencePackageError(
                f"{path}: world-camera joint error={transform_error}"
            )
        K = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
        projected = np.zeros((length, 2, 21, 2), dtype=np.float32)
        valid_points = joints_c[joint_valid]
        projected_h = (K @ valid_points.T).T
        projected[joint_valid] = projected_h[:, :2] / projected_h[:, 2:3]
        projection_error = (
            float(
                np.max(
                    np.abs(projected - np.asarray(h5_file["kp2d"]))[joint_valid]
                )
            )
            if joint_valid.any()
            else 0.0
        )
        if projection_error > 2e-3:
            raise XperiencePackageError(f"{path}: projection error={projection_error}")
        return {
            "length": length,
            "left_valid_frames": int(hand_valid[:, 0].sum()),
            "right_valid_frames": int(hand_valid[:, 1].sum()),
            "any_hand_valid_frames": int(hand_valid.any(axis=1).sum()),
            "world_camera_max_error": transform_error,
            "projection_max_error": projection_error,
        }


def _existing_complete(path: Path, spec: ActionSpec) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    try:
        validate_package(path, spec, full=False)
    except Exception as exc:
        return False, str(exc)
    return True, "complete"


def _episode_shard(spec: ActionSpec, num_shards: int) -> int:
    payload = f"{spec.uuid}/{spec.episode}".encode("utf-8")
    return int.from_bytes(hashlib.sha1(payload).digest()[:8], "big") % num_shards


def select_specs(
    specs: Sequence[ActionSpec],
    *,
    split: str,
    num_shards: int,
    shard_id: int,
    limit: int | None,
) -> list[ActionSpec]:
    selected = [
        spec
        for spec in specs
        if (split == "all" or spec.split == split)
        and _episode_shard(spec, num_shards) == shard_id
    ]
    return selected if limit is None else selected[:limit]


def append_progress(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(value), ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def package_selected(args: argparse.Namespace, selected: Sequence[ActionSpec]) -> int:
    pending: list[ActionSpec] = []
    resumed = 0
    for spec in selected:
        output_path = args.output_root / spec.output_relpath
        complete, reason = _existing_complete(output_path, spec)
        if complete and not args.overwrite:
            resumed += 1
        else:
            if output_path.exists() and not args.overwrite:
                print(f"[resume] rebuild {output_path.name}: {reason}", flush=True)
            pending.append(spec)
    print(
        f"selected={len(selected)} pending={len(pending)} resumed={resumed} "
        f"split={args.split} shard={args.shard_id}/{args.num_shards}",
        flush=True,
    )
    if not args.apply:
        for spec in pending[:5]:
            print(
                f"[pending] {spec.action_id} frames={spec.start_frame}.."
                f"{spec.end_frame_inclusive} -> {spec.output_relpath}",
                flush=True,
            )
        print("DRY_RUN complete; pass --apply to write main HDF5 packages.")
        return 0
    if not pending:
        return 0

    compression = None if args.compression == "none" else args.compression
    by_episode: dict[tuple[str, str], list[ActionSpec]] = defaultdict(list)
    for spec in pending:
        by_episode[(spec.uuid, spec.episode)].append(spec)
    progress_path = args.output_root / "manifests" / (
        f"main_progress.{args.split}.shard_{args.shard_id:03d}_of_"
        f"{args.num_shards:03d}.jsonl"
    )
    started = time.perf_counter()
    written = 0
    failures = 0
    for episode_index, episode_key in enumerate(sorted(by_episode), start=1):
        episode_specs = sorted(by_episode[episode_key], key=lambda item: item.seq_idx)
        annotation_path = Path(episode_specs[0].source_annotation)
        video_path = Path(episode_specs[0].source_video)
        try:
            if not video_path.is_file():
                raise FileNotFoundError(f"Source stereo-left video missing: {video_path}")
            arrays = read_episode_arrays(annotation_path)
        except Exception as exc:
            if args.fail_fast:
                raise
            for spec in episode_specs:
                failures += 1
                append_progress(
                    progress_path,
                    {
                        "seq_idx": spec.seq_idx,
                        "action_id": spec.action_id,
                        "status": "failed",
                        "error": repr(exc),
                    },
                )
            print(f"[failed episode] {episode_key}: {exc!r}", flush=True)
            continue
        for spec in episode_specs:
            output_path = args.output_root / spec.output_relpath
            try:
                payload = build_action_payload(spec, arrays)
                write_package_atomic(
                    output_path,
                    spec=spec,
                    payload=payload,
                    compression=compression,
                )
                validation = validate_package(output_path, spec, full=True)
            except Exception as exc:
                failures += 1
                append_progress(
                    progress_path,
                    {
                        "seq_idx": spec.seq_idx,
                        "action_id": spec.action_id,
                        "status": "failed",
                        "error": repr(exc),
                    },
                )
                print(f"[failed] {spec.action_id}: {exc!r}", flush=True)
                if args.fail_fast:
                    raise
                continue
            written += 1
            append_progress(
                progress_path,
                {
                    "seq_idx": spec.seq_idx,
                    "action_id": spec.action_id,
                    "output": str(output_path),
                    "bytes": output_path.stat().st_size,
                    "status": "written",
                    **validation,
                },
            )
        if episode_index == 1 or episode_index % args.progress_every == 0:
            print(
                f"[episode {episode_index}/{len(by_episode)}] written={written} "
                f"failures={failures} elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    result = {
        "dataset_id": DATASET_ID,
        "split": args.split,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "selected": len(selected),
        "resumed": resumed,
        "written": written,
        "failures": failures,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _atomic_write_json(
        args.output_root
        / "manifests"
        / (
            f"main_result.{args.split}.shard_{args.shard_id:03d}_of_"
            f"{args.num_shards:03d}.json"
        ),
        result,
    )
    print(json.dumps(result, sort_keys=True), flush=True)
    return 1 if failures else 0


def validate_selected(args: argparse.Namespace, selected: Sequence[ActionSpec]) -> int:
    failures = []
    totals = Counter()
    for index, spec in enumerate(selected, start=1):
        path = args.output_root / spec.output_relpath
        try:
            report = validate_package(path, spec, full=args.full_audit)
        except Exception as exc:
            failures.append({"seq_idx": spec.seq_idx, "path": str(path), "error": repr(exc)})
            if args.fail_fast:
                raise
        else:
            totals["files"] += 1
            totals["frames"] += report["length"]
            totals["any_hand_valid_frames"] += report["any_hand_valid_frames"]
        if index % args.progress_every == 0:
            print(
                f"[validate {index}/{len(selected)}] ok={totals['files']} "
                f"failures={len(failures)}",
                flush=True,
            )
    report = {
        "selected": len(selected),
        "validated": totals["files"],
        "frames": totals["frames"],
        "any_hand_valid_frames": totals["any_hand_valid_frames"],
        "failures": failures,
        "full_audit": bool(args.full_audit),
    }
    _atomic_write_json(
        args.output_root
        / "manifests"
        / (
            f"main_validation.{args.split}.shard_{args.shard_id:03d}_of_"
            f"{args.num_shards:03d}.json"
        ),
        report,
    )
    print(json.dumps({**report, "failures": len(failures)}, sort_keys=True), flush=True)
    return 1 if failures else 0


def available_bytes(path: Path) -> int:
    probe = path
    while not probe.exists():
        if probe.parent == probe:
            raise FileNotFoundError(f"Cannot resolve filesystem for {path}")
        probe = probe.parent
    return int(shutil.disk_usage(probe).free)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--audit-csv", type=Path, default=DEFAULT_AUDIT_CSV)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--refresh-inventory",
        action="store_true",
        help="Rebuild the action manifest from the strict audit CSV.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--full-audit", action="store_true")
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--reserve-free-gib", type=float, default=20.0)
    args = parser.parse_args()
    if not 0.0 < args.val_fraction < 1.0:
        parser.error("--val-fraction must be in (0,1)")
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        parser.error("--shard-id must be in [0,--num-shards)")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.progress_every <= 0:
        parser.error("--progress-every must be positive")
    if args.reserve_free_gib < 0:
        parser.error("--reserve-free-gib must be non-negative")
    if args.validate_only and args.apply:
        parser.error("--validate-only and --apply are mutually exclusive")
    args.source_root = args.source_root.expanduser().resolve()
    args.audit_csv = args.audit_csv.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    return args


def main() -> int:
    args = parse_args()
    default_manifest = args.output_root / "manifests" / "xperience_actions.jsonl"
    manifest_path = (
        args.manifest.expanduser().resolve() if args.manifest is not None else default_manifest
    )
    if args.refresh_inventory or not manifest_path.is_file():
        specs = load_audited_actions(
            args.audit_csv,
            args.source_root,
            args.output_root,
            val_fraction=args.val_fraction,
        )
        manifest_path, summary_path = write_inventory(
            specs,
            output_root=args.output_root,
            source_root=args.source_root,
            audit_csv=args.audit_csv,
            val_fraction=args.val_fraction,
        )
        print(
            f"inventory={manifest_path} summary={summary_path} actions={len(specs)}",
            flush=True,
        )
    else:
        specs = read_inventory(manifest_path)
        print(f"inventory={manifest_path} actions={len(specs)}", flush=True)
    if args.prepare_only:
        return 0
    selected = select_specs(
        specs,
        split=args.split,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        limit=args.limit,
    )
    if not selected:
        raise XperiencePackageError("No inventory actions selected")
    print(
        f"free_space={available_bytes(args.output_root) / 1024**3:.2f} GiB",
        flush=True,
    )
    if available_bytes(args.output_root) < args.reserve_free_gib * 1024**3:
        raise XperiencePackageError(
            f"Free space is below --reserve-free-gib={args.reserve_free_gib}"
        )
    if args.validate_only:
        return validate_selected(args, selected)
    return package_selected(args, selected)


if __name__ == "__main__":
    raise SystemExit(main())
