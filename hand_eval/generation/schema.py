from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np


HAND_NAMES = ("left", "right")
SCHEMA_VERSION = "generation_geometry_v1"


@dataclass(frozen=True)
class MotionSequence:
    """One motion in the fixed first-camera coordinate system.

    ``joints_m`` is always dual-hand, even for a right-hand-only method. Missing
    hands are represented by ``hand_valid=False`` rather than zero-valued valid
    joints. ``global_orient`` stores rotation matrices, not axis-angle vectors.
    ``object_point_m`` is ``None`` only for explicitly object-free protocols.
    """

    condition_id: str
    method: str
    rollout_id: str
    fps: float
    joints_m: np.ndarray
    global_orient: np.ndarray
    hand_valid: np.ndarray
    object_point_m: np.ndarray | None
    source_path: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        joints = np.asarray(self.joints_m, dtype=np.float64)
        orient = np.asarray(self.global_orient, dtype=np.float64)
        valid = np.asarray(self.hand_valid, dtype=bool)
        object_point = (
            None
            if self.object_point_m is None
            else np.asarray(self.object_point_m, dtype=np.float64)
        )

        if not self.condition_id.strip():
            raise ValueError("condition_id must be non-empty")
        if not self.method.strip():
            raise ValueError("method must be non-empty")
        if not self.rollout_id.strip():
            raise ValueError("rollout_id must be non-empty")
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(f"fps must be finite and positive, got {self.fps}")
        if joints.ndim != 4 or joints.shape[1] != 2 or joints.shape[-1] != 3:
            raise ValueError(
                "joints_m must have shape (T, 2, J, 3), " f"got {joints.shape}"
            )
        if joints.shape[0] == 0 or joints.shape[2] == 0:
            raise ValueError("joints_m must contain at least one frame and one joint")
        expected_orient = (joints.shape[0], 2, 3, 3)
        if orient.shape != expected_orient:
            raise ValueError(
                f"global_orient must have shape {expected_orient}, got {orient.shape}"
            )
        if valid.shape != joints.shape[:2]:
            raise ValueError(
                f"hand_valid must have shape {joints.shape[:2]}, got {valid.shape}"
            )
        if object_point is not None:
            if object_point.shape != (3,):
                raise ValueError(
                    f"object_point_m must have shape (3,), got {object_point.shape}"
                )
            if not np.isfinite(object_point).all():
                raise ValueError("object_point_m contains NaN or Inf")
        if valid.any():
            if not np.isfinite(joints[valid]).all():
                raise ValueError("valid joints contain NaN or Inf")
            if not np.isfinite(orient[valid]).all():
                raise ValueError("valid global orientations contain NaN or Inf")
            selected = orient[valid]
            eye = np.eye(3, dtype=np.float64)
            orthogonality_error = np.max(
                np.abs(selected @ np.swapaxes(selected, -1, -2) - eye)
            )
            determinant_error = np.max(np.abs(np.linalg.det(selected) - 1.0))
            if orthogonality_error > 2e-3 or determinant_error > 2e-3:
                raise ValueError(
                    "global_orient contains invalid rotation matrices: "
                    f"orthogonality_error={orthogonality_error:.3g}, "
                    f"determinant_error={determinant_error:.3g}"
                )

        object.__setattr__(self, "joints_m", joints)
        object.__setattr__(self, "global_orient", orient)
        object.__setattr__(self, "hand_valid", valid)
        object.__setattr__(self, "object_point_m", object_point)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def num_frames(self) -> int:
        return int(self.joints_m.shape[0])

    @property
    def num_joints(self) -> int:
        return int(self.joints_m.shape[2])

    @property
    def wrist_m(self) -> np.ndarray:
        return self.joints_m[:, :, 0]

    def save_npz(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            schema_version=np.asarray(SCHEMA_VERSION),
            condition_id=np.asarray(self.condition_id),
            method=np.asarray(self.method),
            rollout_id=np.asarray(self.rollout_id),
            fps=np.asarray(self.fps, dtype=np.float64),
            joints_m=self.joints_m.astype(np.float32),
            global_orient=self.global_orient.astype(np.float32),
            hand_valid=self.hand_valid,
            has_object_point=np.asarray(self.object_point_m is not None),
            object_point_m=(
                self.object_point_m.astype(np.float32)
                if self.object_point_m is not None
                else np.zeros(3, dtype=np.float32)
            ),
            source_path=np.asarray(self.source_path or ""),
        )

    @classmethod
    def load_npz(
        cls,
        path: str | Path,
        *,
        method: str | None = None,
        condition_id: str | None = None,
        rollout_id: str | None = None,
        fps: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "MotionSequence":
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            version = str(data["schema_version"].item())
            if version != SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported canonical schema {version!r} in {path}; "
                    f"expected {SCHEMA_VERSION!r}"
                )
            has_object_point = (
                bool(data["has_object_point"].item())
                if "has_object_point" in data
                else "object_point_m" in data
            )
            return cls(
                condition_id=condition_id or str(data["condition_id"].item()),
                method=method or str(data["method"].item()),
                rollout_id=rollout_id or str(data["rollout_id"].item()),
                fps=float(fps if fps is not None else data["fps"].item()),
                joints_m=data["joints_m"],
                global_orient=data["global_orient"],
                hand_valid=data["hand_valid"],
                object_point_m=(data["object_point_m"] if has_object_point else None),
                source_path=str(data["source_path"].item()) or str(path),
                metadata=metadata or {},
            )
