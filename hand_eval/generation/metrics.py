from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from .rotations import geodesic_angle_deg
from .schema import HAND_NAMES, MotionSequence


@dataclass(frozen=True)
class EvaluationConfig:
    """Geometric generation evaluation protocol."""

    best_of: int = 20
    closest_frames: int = 20
    resample_frames: int = 120
    selection_metric: str = "trajectory_dtw_mm"
    aggregate_hands: str = "right"
    protocol: str = "full_sequence"
    latentact_window_steps: int = 30
    latentact_paper_common: bool = False

    def __post_init__(self) -> None:
        for name in (
            "best_of",
            "closest_frames",
            "resample_frames",
            "latentact_window_steps",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.selection_metric != "trajectory_dtw_mm":
            raise ValueError(
                "selection_metric is fixed to trajectory_dtw_mm so every reported "
                "best-rollout metric uses the same absolute-trajectory winner"
            )
        if self.aggregate_hands not in {"left", "right", "both"}:
            raise ValueError("aggregate_hands must be left, right, or both")
        if self.protocol not in {"full_sequence", "latentact_30step"}:
            raise ValueError(
                "protocol must be full_sequence or latentact_30step"
            )
        if self.latentact_paper_common:
            if self.protocol != "latentact_30step":
                raise ValueError(
                    "latentact_paper_common requires protocol=latentact_30step"
                )
            if self.best_of != 1:
                raise ValueError("latentact_paper_common requires best_of=1")
            if self.aggregate_hands != "right":
                raise ValueError(
                    "latentact_paper_common requires aggregate_hands=right"
                )

    @property
    def hand_indices(self) -> tuple[int, ...]:
        if self.aggregate_hands == "left":
            return (0,)
        if self.aggregate_hands == "right":
            return (1,)
        return (0, 1)


def _natural_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)
    )


def _summary(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"mean": None, "median": None, "p95": None, "count": 0}
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "count": int(array.size),
    }


def _resample_numeric(
    values: np.ndarray,
    valid: np.ndarray,
    target_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if values.shape[0] != valid.shape[0] or valid.ndim != 1:
        raise ValueError(f"Bad values/valid shapes: {values.shape}, {valid.shape}")
    if target_frames <= 0:
        raise ValueError("target_frames must be positive")

    source_frames = len(values)
    source_progress = np.linspace(0.0, 1.0, source_frames)
    target_progress = np.linspace(0.0, 1.0, target_frames)
    valid_indices = np.flatnonzero(valid)
    result = np.zeros((target_frames, *values.shape[1:]), dtype=np.float64)
    if valid_indices.size == 0:
        return result, np.zeros(target_frames, dtype=bool)
    if valid_indices.size == 1:
        result[...] = values[valid_indices[0]]
    else:
        flat = values.reshape(source_frames, -1)
        output_flat = result.reshape(target_frames, -1)
        for column in range(flat.shape[1]):
            output_flat[:, column] = np.interp(
                target_progress,
                source_progress[valid_indices],
                flat[valid_indices, column],
            )

    nearest = np.rint(target_progress * max(source_frames - 1, 0)).astype(np.int64)
    return result, valid[nearest]


def _resample_rotations_nearest(
    rotations: np.ndarray,
    valid: np.ndarray,
    target_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    rotations = np.asarray(rotations, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    indices = np.rint(
        np.linspace(0.0, max(len(rotations) - 1, 0), target_frames)
    ).astype(np.int64)
    return rotations[indices], valid[indices]


def _resample_numeric_at_times(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    source_fps: float,
    target_times_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly sample a sequence at physical timestamps.

    Unlike normalized-progress resampling, this preserves duration when the
    compared sequences have different native rates (30 Hz GenHand/H5 versus
    the original HoloAssist rate used by a LatentAct 30-step window).
    """

    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    target_times_s = np.asarray(target_times_s, dtype=np.float64)
    if values.shape[0] != valid.shape[0] or valid.ndim != 1:
        raise ValueError(f"Bad values/valid shapes: {values.shape}, {valid.shape}")
    if not np.isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"source_fps must be positive, got {source_fps}")
    if target_times_s.ndim != 1 or target_times_s.size == 0:
        raise ValueError("target_times_s must be a non-empty 1D array")
    if not np.isfinite(target_times_s).all() or np.any(np.diff(target_times_s) < 0):
        raise ValueError("target_times_s must be finite and non-decreasing")

    source_times_s = np.arange(len(values), dtype=np.float64) / float(source_fps)
    tolerance = 1e-8
    if target_times_s[-1] > source_times_s[-1] + tolerance:
        raise ValueError(
            "Requested evaluation window exceeds sequence duration: "
            f"target={target_times_s[-1]:.6f}s, source={source_times_s[-1]:.6f}s, "
            f"frames={len(values)}, fps={source_fps:g}"
        )
    query = np.clip(target_times_s, source_times_s[0], source_times_s[-1])
    valid_indices = np.flatnonzero(valid)
    result = np.zeros((len(query), *values.shape[1:]), dtype=np.float64)
    if valid_indices.size == 0:
        return result, np.zeros(len(query), dtype=bool)
    if valid_indices.size == 1:
        result[...] = values[valid_indices[0]]
    else:
        flat = values.reshape(len(values), -1)
        output_flat = result.reshape(len(query), -1)
        for column in range(flat.shape[1]):
            output_flat[:, column] = np.interp(
                query,
                source_times_s[valid_indices],
                flat[valid_indices, column],
            )
    nearest = np.rint(query * float(source_fps)).astype(np.int64)
    nearest = np.clip(nearest, 0, len(values) - 1)
    return result, valid[nearest]


def _resample_rotations_at_times(
    rotations: np.ndarray,
    valid: np.ndarray,
    *,
    source_fps: float,
    target_times_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rotations = np.asarray(rotations, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    target_times_s = np.asarray(target_times_s, dtype=np.float64)
    max_time = (len(rotations) - 1) / float(source_fps)
    if target_times_s[-1] > max_time + 1e-8:
        raise ValueError(
            "Requested rotation window exceeds sequence duration: "
            f"target={target_times_s[-1]:.6f}s, source={max_time:.6f}s"
        )
    indices = np.rint(target_times_s * float(source_fps)).astype(np.int64)
    indices = np.clip(indices, 0, len(rotations) - 1)
    return rotations[indices], valid[indices]


def _resample_sequence_at_times(
    sequence: MotionSequence,
    target_times_s: np.ndarray,
    *,
    target_fps: float,
) -> MotionSequence:
    joints = np.zeros(
        (len(target_times_s), 2, sequence.num_joints, 3), dtype=np.float64
    )
    orientations = np.broadcast_to(
        np.eye(3), (len(target_times_s), 2, 3, 3)
    ).copy()
    valid = np.zeros((len(target_times_s), 2), dtype=bool)
    for hand_index in range(2):
        joints[:, hand_index], numeric_valid = _resample_numeric_at_times(
            sequence.joints_m[:, hand_index],
            sequence.hand_valid[:, hand_index],
            source_fps=sequence.fps,
            target_times_s=target_times_s,
        )
        orientations[:, hand_index], rotation_valid = _resample_rotations_at_times(
            sequence.global_orient[:, hand_index],
            sequence.hand_valid[:, hand_index],
            source_fps=sequence.fps,
            target_times_s=target_times_s,
        )
        valid[:, hand_index] = numeric_valid & rotation_valid
    return MotionSequence(
        condition_id=sequence.condition_id,
        method=sequence.method,
        rollout_id=sequence.rollout_id,
        fps=target_fps,
        joints_m=joints,
        global_orient=orientations,
        hand_valid=valid,
        object_point_m=sequence.object_point_m,
        source_path=sequence.source_path,
        metadata={
            **sequence.metadata,
            "evaluation_timestamps_s": target_times_s.tolist(),
            "source_num_frames": sequence.num_frames,
            "source_sequence_fps": sequence.fps,
        },
    )


def _latentact_30step_view(
    sequence: MotionSequence,
    ground_truth: MotionSequence,
    *,
    window_steps: int,
) -> tuple[MotionSequence, MotionSequence, np.ndarray, float]:
    native_fps = float(ground_truth.metadata.get("source_fps", ground_truth.fps))
    if not np.isfinite(native_fps) or native_fps <= 0:
        raise ValueError(f"Invalid HoloAssist source_fps: {native_fps}")
    target_times_s = np.arange(window_steps, dtype=np.float64) / native_fps
    return (
        _resample_sequence_at_times(
            sequence, target_times_s, target_fps=native_fps
        ),
        _resample_sequence_at_times(
            ground_truth, target_times_s, target_fps=native_fps
        ),
        target_times_s,
        native_fps,
    )


def _resample_sequence_normalized(
    sequence: MotionSequence,
    *,
    target_frames: int,
    target_fps: float,
) -> MotionSequence:
    joints = np.zeros(
        (target_frames, 2, sequence.num_joints, 3), dtype=np.float64
    )
    orientations = np.broadcast_to(
        np.eye(3), (target_frames, 2, 3, 3)
    ).copy()
    valid = np.zeros((target_frames, 2), dtype=bool)
    for hand_index in range(2):
        joints[:, hand_index], numeric_valid = _resample_numeric(
            sequence.joints_m[:, hand_index],
            sequence.hand_valid[:, hand_index],
            target_frames,
        )
        orientations[:, hand_index], rotation_valid = _resample_rotations_nearest(
            sequence.global_orient[:, hand_index],
            sequence.hand_valid[:, hand_index],
            target_frames,
        )
        valid[:, hand_index] = numeric_valid & rotation_valid
    return MotionSequence(
        condition_id=sequence.condition_id,
        method=sequence.method,
        rollout_id=sequence.rollout_id,
        fps=target_fps,
        joints_m=joints,
        global_orient=orientations,
        hand_valid=valid,
        object_point_m=sequence.object_point_m,
        source_path=sequence.source_path,
        metadata={
            **sequence.metadata,
            "normalized_progress_resample": True,
            "source_num_frames": sequence.num_frames,
            "source_sequence_fps": sequence.fps,
        },
    )


def _dtw_mean_distance(left: np.ndarray, right: np.ndarray) -> float | None:
    """Mean Euclidean cost along the minimum-total-cost DTW path."""

    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1:] != right.shape[1:]:
        raise ValueError(
            f"DTW expects matching (T,D) arrays: {left.shape}, {right.shape}"
        )
    if len(left) == 0 or len(right) == 0:
        return None
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("DTW inputs contain NaN or Inf")

    cumulative = np.full((len(left) + 1, len(right) + 1), np.inf, dtype=np.float64)
    path_length = np.zeros((len(left) + 1, len(right) + 1), dtype=np.int32)
    cumulative[0, 0] = 0.0
    for left_index in range(1, len(left) + 1):
        for right_index in range(1, len(right) + 1):
            predecessors = (
                (left_index - 1, right_index - 1),
                (left_index - 1, right_index),
                (left_index, right_index - 1),
            )
            best_predecessor = min(
                predecessors,
                key=lambda index: (
                    cumulative[index],
                    path_length[index],
                    index,
                ),
            )
            local_cost = np.linalg.norm(left[left_index - 1] - right[right_index - 1])
            cumulative[left_index, right_index] = (
                cumulative[best_predecessor] + local_cost
            )
            path_length[left_index, right_index] = path_length[best_predecessor] + 1
    return float(cumulative[-1, -1] / path_length[-1, -1])


def acceleration_magnitude_mps2(sequence: MotionSequence) -> np.ndarray:
    """Return per-center-frame, per-hand, per-joint acceleration magnitude.

    Output shape is ``(T-2, 2, J)``. Invalid triplets are NaN. This is the
    absolute smoothness signal, not acceleration *error* against GT.
    """
    if sequence.num_frames < 3:
        return np.full((0, 2, sequence.num_joints), np.nan, dtype=np.float64)
    second_difference = (
        sequence.joints_m[:-2] - 2.0 * sequence.joints_m[1:-1] + sequence.joints_m[2:]
    )
    magnitude = np.linalg.norm(second_difference, axis=-1) * sequence.fps**2
    triplet_valid = (
        sequence.hand_valid[:-2] & sequence.hand_valid[1:-1] & sequence.hand_valid[2:]
    )
    return np.where(triplet_valid[..., None], magnitude, np.nan)


def smoothness_metrics(
    sequence: MotionSequence,
    *,
    hand_indices: Sequence[int] = (0, 1),
) -> dict[str, Any]:
    acceleration = acceleration_magnitude_mps2(sequence)
    selected_hands = tuple(int(index) for index in hand_indices)
    if not selected_hands or any(index not in (0, 1) for index in selected_hands):
        raise ValueError(
            f"hand_indices must be a non-empty subset of (0, 1): {hand_indices}"
        )
    per_hand: dict[str, Any] = {}
    for hand_index, hand_name in enumerate(HAND_NAMES):
        hand_values = acceleration[:, hand_index]
        hand_summary = _summary(hand_values.reshape(-1))
        hand_summary["per_joint_mean_mps2"] = [
            _summary(hand_values[:, joint_index])["mean"]
            for joint_index in range(sequence.num_joints)
        ]
        hand_summary["temporal_mean_mps2"] = [
            _summary(frame_values)["mean"] for frame_values in hand_values
        ]
        per_hand[hand_name] = hand_summary
    return {
        "acceleration_mps2": {
            **_summary(acceleration[:, selected_hands].reshape(-1)),
            "per_hand": per_hand,
            "aggregate_hands": [HAND_NAMES[index] for index in selected_hands],
            "definition": "norm(x[t-1]-2*x[t]+x[t+1])*fps^2 over valid MANO joints",
        }
    }


def _similarity_transform(
    prediction: np.ndarray, ground_truth: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Fit LatentAct's scale/rotation/translation Procrustes convention."""

    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1, 3)
    ground_truth = np.asarray(ground_truth, dtype=np.float64).reshape(-1, 3)
    if prediction.shape != ground_truth.shape or len(prediction) < 3:
        return None
    pred_mean = prediction.mean(axis=0, keepdims=True)
    gt_mean = ground_truth.mean(axis=0, keepdims=True)
    pred_centered = prediction - pred_mean
    gt_centered = ground_truth - gt_mean
    variance = float(np.sum(pred_centered**2))
    if not np.isfinite(variance) or variance <= 1e-16:
        return None
    covariance = pred_centered.T @ gt_centered
    left, _, right_t = np.linalg.svd(covariance)
    right = right_t.T
    correction = np.eye(3, dtype=np.float64)
    correction[-1, -1] = np.sign(np.linalg.det(left @ right.T))
    rotation = right @ correction @ left.T
    scale = float(np.trace(rotation @ covariance) / variance)
    translation = gt_mean.T - scale * rotation @ pred_mean.T
    return scale, rotation, translation


def _apply_similarity_transform(
    points: np.ndarray,
    transform: tuple[float, np.ndarray, np.ndarray],
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    original_shape = points.shape
    flat = points.reshape(-1, 3)
    scale, rotation, translation = transform
    return (scale * rotation @ flat.T + translation).T.reshape(original_shape)


def _similarity_aligned_points(
    prediction: np.ndarray, ground_truth: np.ndarray
) -> np.ndarray | None:
    """Apply LatentAct's scale/rotation/translation Procrustes convention."""

    transform = _similarity_transform(prediction, ground_truth)
    if transform is None:
        return None
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1, 3)
    return _apply_similarity_transform(prediction, transform)


def _pose_metrics_for_hands(
    prediction: MotionSequence,
    ground_truth: MotionSequence,
    hand_indices: Sequence[int],
) -> dict[str, Any]:
    """Compute the five LatentAct joint-error conventions for selected hands."""

    selected_hands = tuple(int(index) for index in hand_indices)
    valid = prediction.hand_valid[:, selected_hands] & ground_truth.hand_valid[
        :, selected_hands
    ]
    valid_pairs = np.argwhere(valid)
    if not len(valid_pairs):
        return {
            "mpjpe_mm": None,
            "mpjpe_ra_mm": None,
            "pa_mpjpe_frame_mm": None,
            "pa_mpjpe_global_mm": None,
            "pa_mpjpe_first_frame_mm": None,
            "valid_frames": 0,
            "valid_points": 0,
        }

    pred_blocks = np.stack(
        [prediction.joints_m[t, selected_hands[h]] for t, h in valid_pairs],
        axis=0,
    )
    gt_blocks = np.stack(
        [ground_truth.joints_m[t, selected_hands[h]] for t, h in valid_pairs],
        axis=0,
    )
    pred_points = pred_blocks.reshape(-1, 3)
    gt_points = gt_blocks.reshape(-1, 3)
    mpjpe_mm = float(
        np.linalg.norm(pred_points - gt_points, axis=-1).mean() * 1000.0
    )

    pred_root_relative = pred_blocks - pred_blocks[:, :1]
    gt_root_relative = gt_blocks - gt_blocks[:, :1]
    mpjpe_ra_mm = float(
        np.linalg.norm(pred_root_relative - gt_root_relative, axis=-1).mean()
        * 1000.0
    )

    frame_pa_errors: list[np.ndarray] = []
    for frame_index in range(prediction.num_frames):
        frame_hands = [
            selected_hands[local_index]
            for local_index in range(len(selected_hands))
            if valid[frame_index, local_index]
        ]
        if not frame_hands:
            continue
        frame_pred = prediction.joints_m[frame_index, frame_hands].reshape(-1, 3)
        frame_gt = ground_truth.joints_m[frame_index, frame_hands].reshape(-1, 3)
        aligned_frame = _similarity_aligned_points(frame_pred, frame_gt)
        if aligned_frame is not None:
            frame_pa_errors.append(np.linalg.norm(aligned_frame - frame_gt, axis=-1))
    pa_frame_mm = (
        float(np.concatenate(frame_pa_errors).mean() * 1000.0)
        if frame_pa_errors
        else None
    )

    globally_aligned = _similarity_aligned_points(pred_points, gt_points)
    pa_global_mm = (
        float(np.linalg.norm(globally_aligned - gt_points, axis=-1).mean() * 1000.0)
        if globally_aligned is not None
        else None
    )

    first_hands = [
        selected_hands[local_index]
        for local_index in range(len(selected_hands))
        if valid[0, local_index]
    ]
    pa_first_mm: float | None = None
    if first_hands:
        first_pred = prediction.joints_m[0, first_hands].reshape(-1, 3)
        first_gt = ground_truth.joints_m[0, first_hands].reshape(-1, 3)
        first_transform = _similarity_transform(first_pred, first_gt)
        if first_transform is not None:
            transformed = _apply_similarity_transform(pred_points, first_transform)
            pa_first_mm = float(
                np.linalg.norm(transformed - gt_points, axis=-1).mean() * 1000.0
            )

    return {
        "mpjpe_mm": mpjpe_mm,
        "mpjpe_ra_mm": mpjpe_ra_mm,
        "pa_mpjpe_frame_mm": pa_frame_mm,
        "pa_mpjpe_global_mm": pa_global_mm,
        "pa_mpjpe_first_frame_mm": pa_first_mm,
        "valid_frames": int(np.any(valid, axis=1).sum()),
        "valid_points": int(len(pred_points)),
    }


def pose_metrics(
    prediction: MotionSequence,
    ground_truth: MotionSequence,
    *,
    hand_indices: Sequence[int] = (0, 1),
) -> dict[str, Any]:
    """LatentAct-compatible MPJPE, RA-MPJPE, and three PA variants.

    ``pa_mpjpe_frame_mm`` matches ``mpjpe_pa`` (one transform per frame),
    ``pa_mpjpe_global_mm`` matches ``mpjpe_pa_g`` (one transform over T x J),
    and ``pa_mpjpe_first_frame_mm`` matches ``mpjpe_pa_f`` (fit on frame zero,
    then apply the same transform to the complete trajectory).
    """

    if prediction.joints_m.shape != ground_truth.joints_m.shape:
        raise ValueError(
            "pose_metrics requires time-aligned matching joint arrays: "
            f"{prediction.joints_m.shape} vs {ground_truth.joints_m.shape}"
        )
    selected_hands = tuple(int(index) for index in hand_indices)
    per_hand: dict[str, Any] = {}
    for hand_index, hand_name in enumerate(HAND_NAMES):
        per_hand[hand_name] = _pose_metrics_for_hands(
            prediction, ground_truth, (hand_index,)
        )
    aggregate = _pose_metrics_for_hands(
        prediction, ground_truth, selected_hands
    )
    return {
        "aggregate": aggregate,
        "per_hand": per_hand,
        "definitions": {
            "mpjpe_ra": "subtract each frame's predicted/GT wrist before MPJPE",
            "pa_mpjpe_frame": "one similarity transform per valid frame",
            "pa_mpjpe_global": "one similarity transform over all valid T x J points",
            "pa_mpjpe_first_frame": (
                "fit one similarity transform on frame zero and apply it to all frames"
            ),
        },
        "aggregate_hands": [HAND_NAMES[index] for index in selected_hands],
    }


def acceleration_error_metrics(
    prediction: MotionSequence,
    ground_truth: MotionSequence,
    *,
    hand_indices: Sequence[int] = (0, 1),
) -> dict[str, Any]:
    """Euclidean error between predicted and GT acceleration vectors."""

    if prediction.joints_m.shape != ground_truth.joints_m.shape:
        raise ValueError("acceleration error requires time-aligned joint arrays")
    if not np.isclose(prediction.fps, ground_truth.fps):
        raise ValueError("acceleration error requires a shared evaluation fps")
    selected_hands = tuple(int(index) for index in hand_indices)
    if prediction.num_frames < 3:
        empty = _summary([])
        return {
            "acceleration_error_mps2": {
                **empty,
                "per_hand": {name: dict(empty) for name in HAND_NAMES},
            }
        }
    pred_acceleration = (
        prediction.joints_m[:-2]
        - 2.0 * prediction.joints_m[1:-1]
        + prediction.joints_m[2:]
    ) * prediction.fps**2
    gt_acceleration = (
        ground_truth.joints_m[:-2]
        - 2.0 * ground_truth.joints_m[1:-1]
        + ground_truth.joints_m[2:]
    ) * ground_truth.fps**2
    valid = (
        prediction.hand_valid[:-2]
        & prediction.hand_valid[1:-1]
        & prediction.hand_valid[2:]
        & ground_truth.hand_valid[:-2]
        & ground_truth.hand_valid[1:-1]
        & ground_truth.hand_valid[2:]
    )
    error = np.linalg.norm(pred_acceleration - gt_acceleration, axis=-1)
    error = np.where(valid[..., None], error, np.nan)
    per_hand = {
        hand_name: _summary(error[:, hand_index].reshape(-1))
        for hand_index, hand_name in enumerate(HAND_NAMES)
    }
    return {
        "acceleration_error_mps2": {
            **_summary(error[:, selected_hands].reshape(-1)),
            "per_hand": per_hand,
            "aggregate_hands": [HAND_NAMES[index] for index in selected_hands],
            "definition": "mean norm(predicted acceleration - GT acceleration)",
        }
    }


def trajectory_metrics(
    prediction: MotionSequence,
    ground_truth: MotionSequence,
    *,
    target_frames: int,
    hand_indices: Sequence[int] = (0, 1),
) -> dict[str, Any]:
    if prediction.condition_id != ground_truth.condition_id:
        raise ValueError(
            f"Condition mismatch: {prediction.condition_id!r} vs {ground_truth.condition_id!r}"
        )
    per_hand: dict[str, Any] = {}
    all_trajectory_errors: list[float] = []
    dtw_values: list[float] = []
    relative_dtw_values: list[float] = []
    all_object_curve_errors: list[float] = []
    fde_values: list[float] = []
    min_distance_errors: list[float] = []
    closest_progress_errors: list[float] = []

    selected_hands = tuple(int(index) for index in hand_indices)
    if not selected_hands or any(index not in (0, 1) for index in selected_hands):
        raise ValueError(
            f"hand_indices must be a non-empty subset of (0, 1): {hand_indices}"
        )
    for hand_index, hand_name in enumerate(HAND_NAMES):
        pred_wrist, pred_valid = _resample_numeric(
            prediction.wrist_m[:, hand_index],
            prediction.hand_valid[:, hand_index],
            target_frames,
        )
        gt_wrist, gt_valid = _resample_numeric(
            ground_truth.wrist_m[:, hand_index],
            ground_truth.hand_valid[:, hand_index],
            target_frames,
        )
        valid = pred_valid & gt_valid
        if not valid.any():
            per_hand[hand_name] = {
                "trajectory_dtw_mm": None,
                "trajectory_relative_dtw_mm": None,
                "trajectory_ade_mm": None,
                "trajectory_fde_mm": None,
                "object_distance_curve_mae_mm": None,
                "object_min_distance_error_mm": None,
                "object_closest_progress_error": None,
                "valid_resampled_frames": 0,
            }
            continue

        trajectory_error_m = np.linalg.norm(pred_wrist - gt_wrist, axis=-1)
        valid_indices = np.flatnonzero(valid)
        final_index = int(valid_indices[-1])

        trajectory_values_mm = trajectory_error_m[valid] * 1000.0
        dtw_m = _dtw_mean_distance(
            pred_wrist[pred_valid],
            gt_wrist[gt_valid],
        )
        dtw_mm = float(dtw_m * 1000.0) if dtw_m is not None else None
        relative_dtw_m = _dtw_mean_distance(
            pred_wrist[pred_valid] - pred_wrist[0],
            gt_wrist[gt_valid] - gt_wrist[0],
        )
        relative_dtw_mm = (
            float(relative_dtw_m * 1000.0) if relative_dtw_m is not None else None
        )
        fde_mm = float(trajectory_error_m[final_index] * 1000.0)

        if hand_index in selected_hands:
            all_trajectory_errors.extend(trajectory_values_mm.tolist())
            if dtw_mm is not None:
                dtw_values.append(dtw_mm)
            if relative_dtw_mm is not None:
                relative_dtw_values.append(relative_dtw_mm)
            fde_values.append(fde_mm)

        hand_result: dict[str, Any] = {
            "trajectory_dtw_mm": dtw_mm,
            "trajectory_relative_dtw_mm": relative_dtw_mm,
            "trajectory_ade_mm": float(trajectory_values_mm.mean()),
            "trajectory_fde_mm": fde_mm,
            "object_distance_curve_mae_mm": None,
            "object_min_distance_error_mm": None,
            "object_closest_progress_error": None,
            "pred_object_min_distance_mm": None,
            "gt_object_min_distance_mm": None,
            "pred_object_closest_progress": None,
            "gt_object_closest_progress": None,
            "valid_resampled_frames": int(valid.sum()),
        }
        if (
            prediction.object_point_m is not None
            and ground_truth.object_point_m is not None
        ):
            pred_object_distance_m = np.linalg.norm(
                pred_wrist - prediction.object_point_m[None], axis=-1
            )
            gt_object_distance_m = np.linalg.norm(
                gt_wrist - ground_truth.object_point_m[None], axis=-1
            )
            object_curve_error_m = np.abs(pred_object_distance_m - gt_object_distance_m)
            pred_closest = int(valid_indices[np.argmin(pred_object_distance_m[valid])])
            gt_closest = int(valid_indices[np.argmin(gt_object_distance_m[valid])])
            progress_denominator = max(target_frames - 1, 1)
            curve_values_mm = object_curve_error_m[valid] * 1000.0
            min_distance_error_mm = float(
                abs(
                    pred_object_distance_m[valid].min()
                    - gt_object_distance_m[valid].min()
                )
                * 1000.0
            )
            closest_progress_error = (
                abs(pred_closest - gt_closest) / progress_denominator
            )
            hand_result.update(
                {
                    "object_distance_curve_mae_mm": float(curve_values_mm.mean()),
                    "object_min_distance_error_mm": min_distance_error_mm,
                    "object_closest_progress_error": float(closest_progress_error),
                    "pred_object_min_distance_mm": float(
                        pred_object_distance_m[valid].min() * 1000.0
                    ),
                    "gt_object_min_distance_mm": float(
                        gt_object_distance_m[valid].min() * 1000.0
                    ),
                    "pred_object_closest_progress": float(
                        pred_closest / progress_denominator
                    ),
                    "gt_object_closest_progress": float(
                        gt_closest / progress_denominator
                    ),
                }
            )
            if hand_index in selected_hands:
                all_object_curve_errors.extend(curve_values_mm.tolist())
                min_distance_errors.append(min_distance_error_mm)
                closest_progress_errors.append(float(closest_progress_error))
        per_hand[hand_name] = hand_result

    return {
        "aggregate": {
            "trajectory_dtw_mm": (float(np.mean(dtw_values)) if dtw_values else None),
            "trajectory_relative_dtw_mm": (
                float(np.mean(relative_dtw_values)) if relative_dtw_values else None
            ),
            "trajectory_ade_mm": (
                float(np.mean(all_trajectory_errors)) if all_trajectory_errors else None
            ),
            "trajectory_fde_mm": float(np.mean(fde_values)) if fde_values else None,
            "object_distance_curve_mae_mm": (
                float(np.mean(all_object_curve_errors))
                if all_object_curve_errors
                else None
            ),
            "object_min_distance_error_mm": (
                float(np.mean(min_distance_errors)) if min_distance_errors else None
            ),
            "object_closest_progress_error": (
                float(np.mean(closest_progress_errors))
                if closest_progress_errors
                else None
            ),
            "valid_resampled_points": len(all_trajectory_errors),
        },
        "per_hand": per_hand,
        "alignment": "linear normalized-progress resampling",
        "trajectory_dtw_definition": (
            "absolute camera-0 wrist paths; monotonic DTW; no spatial alignment"
        ),
        "trajectory_relative_dtw_definition": (
            "prediction and GT each subtract their own resampled frame-0 wrist "
            "before monotonic DTW; no rotation or scale alignment"
        ),
        "resample_frames": int(target_frames),
        "aggregate_hands": [HAND_NAMES[index] for index in selected_hands],
    }


def _centered_window_indices(
    center_index: int,
    *,
    window_frames: int,
    total_frames: int,
) -> np.ndarray:
    """Return a boundary-shifted contiguous window around one contact frame."""

    if total_frames <= 0 or window_frames <= 0:
        return np.empty(0, dtype=np.int64)
    size = min(int(window_frames), int(total_frames))
    center = int(np.clip(center_index, 0, total_frames - 1))
    start = center - size // 2
    start = max(0, min(start, total_frames - size))
    return np.arange(start, start + size, dtype=np.int64)


def closest_object_orientation_metrics(
    prediction: MotionSequence,
    ground_truth: MotionSequence,
    *,
    closest_frames: int,
    target_frames: int = 120,
    hand_indices: Sequence[int] = (0, 1),
) -> dict[str, Any]:
    selected_hands = tuple(int(index) for index in hand_indices)
    if not selected_hands or any(index not in (0, 1) for index in selected_hands):
        raise ValueError(
            f"hand_indices must be a non-empty subset of (0, 1): {hand_indices}"
        )
    empty_hand = {
        "mean_deg": None,
        "median_deg": None,
        "p95_deg": None,
        "count": 0,
        "selected_pred_frames": [],
        "matched_gt_frames": [],
        "pred_contact_frame": None,
        "gt_contact_frame": None,
        "pred_window_frames": [],
        "gt_window_frames": [],
        "matched_window_progress": [],
    }
    if prediction.object_point_m is None or ground_truth.object_point_m is None:
        return {
            "available": False,
            "reason": "object point is unavailable",
            "aggregate": {
                "mean_deg": None,
                "median_deg": None,
                "p95_deg": None,
                "count": 0,
            },
            "per_hand": {name: dict(empty_hand) for name in HAND_NAMES},
            "closest_frames_requested": int(closest_frames),
            "resample_frames": int(target_frames),
            "frame_matching": None,
            "distance_reference": None,
            "aggregate_hands": [HAND_NAMES[index] for index in selected_hands],
        }

    per_hand: dict[str, Any] = {}
    all_errors: list[float] = []
    for hand_index, hand_name in enumerate(HAND_NAMES):
        pred_wrist, pred_valid = _resample_numeric(
            prediction.wrist_m[:, hand_index],
            prediction.hand_valid[:, hand_index],
            target_frames,
        )
        gt_wrist, gt_valid = _resample_numeric(
            ground_truth.wrist_m[:, hand_index],
            ground_truth.hand_valid[:, hand_index],
            target_frames,
        )
        pred_orient, pred_orient_valid = _resample_rotations_nearest(
            prediction.global_orient[:, hand_index],
            prediction.hand_valid[:, hand_index],
            target_frames,
        )
        gt_orient, gt_orient_valid = _resample_rotations_nearest(
            ground_truth.global_orient[:, hand_index],
            ground_truth.hand_valid[:, hand_index],
            target_frames,
        )
        pred_valid = pred_valid & pred_orient_valid
        gt_valid = gt_valid & gt_orient_valid
        pred_candidates = np.flatnonzero(pred_valid)
        gt_candidates = np.flatnonzero(gt_valid)
        if pred_candidates.size == 0 or gt_candidates.size == 0:
            per_hand[hand_name] = dict(empty_hand)
            continue

        pred_distance = np.linalg.norm(
            pred_wrist[pred_candidates] - prediction.object_point_m[None],
            axis=-1,
        )
        gt_distance = np.linalg.norm(
            gt_wrist[gt_candidates] - ground_truth.object_point_m[None],
            axis=-1,
        )
        pred_contact = int(pred_candidates[np.argmin(pred_distance)])
        gt_contact = int(gt_candidates[np.argmin(gt_distance)])
        pred_window = _centered_window_indices(
            pred_contact,
            window_frames=closest_frames,
            total_frames=target_frames,
        )
        gt_window = _centered_window_indices(
            gt_contact,
            window_frames=closest_frames,
            total_frames=target_frames,
        )

        comparison_frames = min(len(pred_window), len(gt_window))
        progress = np.linspace(0.0, 1.0, comparison_frames)
        pred_positions = np.rint(progress * max(len(pred_window) - 1, 0)).astype(
            np.int64
        )
        gt_positions = np.rint(progress * max(len(gt_window) - 1, 0)).astype(np.int64)
        paired_pred = pred_window[pred_positions]
        paired_gt = gt_window[gt_positions]
        paired_valid = pred_valid[paired_pred] & gt_valid[paired_gt]
        matched_pred = paired_pred[paired_valid]
        matched_gt = paired_gt[paired_valid]
        matched_progress = progress[paired_valid]
        errors = geodesic_angle_deg(
            pred_orient[matched_pred],
            gt_orient[matched_gt],
        ).tolist()

        summary = _summary(errors)
        if hand_index in selected_hands:
            all_errors.extend(errors)
        per_hand[hand_name] = {
            "mean_deg": summary["mean"],
            "median_deg": summary["median"],
            "p95_deg": summary["p95"],
            "count": summary["count"],
            "selected_pred_frames": matched_pred.tolist(),
            "matched_gt_frames": matched_gt.tolist(),
            "pred_contact_frame": pred_contact,
            "gt_contact_frame": gt_contact,
            "pred_window_frames": pred_window.tolist(),
            "gt_window_frames": gt_window.tolist(),
            "matched_window_progress": matched_progress.tolist(),
        }

    aggregate = _summary(all_errors)
    return {
        "available": True,
        "aggregate": {
            "mean_deg": aggregate["mean"],
            "median_deg": aggregate["median"],
            "p95_deg": aggregate["p95"],
            "count": aggregate["count"],
        },
        "per_hand": per_hand,
        "closest_frames_requested": int(closest_frames),
        "resample_frames": int(target_frames),
        "frame_matching": (
            "prediction and GT independently center one contiguous window on "
            "their own minimum object-distance frame, then pair rotations at "
            "the same normalized progress within the two windows"
        ),
        "contact_frame_definition": (
            "minimum valid wrist-to-object distance after normalized-progress resampling"
        ),
        "distance_reference": "wrist joint to fixed first-frame object point",
        "aggregate_hands": [HAND_NAMES[index] for index in selected_hands],
    }


def _pairwise_diversity(
    left: MotionSequence,
    right: MotionSequence,
    *,
    target_frames: int,
    hand_indices: Sequence[int],
) -> dict[str, float | int | None]:
    trajectory_values: list[float] = []
    joint_values: list[float] = []
    pose_values: list[float] = []
    orientation_values: list[float] = []
    for hand_index in hand_indices:
        left_joints, left_valid = _resample_numeric(
            left.joints_m[:, hand_index], left.hand_valid[:, hand_index], target_frames
        )
        right_joints, right_valid = _resample_numeric(
            right.joints_m[:, hand_index],
            right.hand_valid[:, hand_index],
            target_frames,
        )
        left_orient, left_orient_valid = _resample_rotations_nearest(
            left.global_orient[:, hand_index],
            left.hand_valid[:, hand_index],
            target_frames,
        )
        right_orient, right_orient_valid = _resample_rotations_nearest(
            right.global_orient[:, hand_index],
            right.hand_valid[:, hand_index],
            target_frames,
        )
        valid = left_valid & right_valid
        if valid.any():
            joint_distance_mm = (
                np.linalg.norm(left_joints - right_joints, axis=-1) * 1000.0
            )
            trajectory_distance_mm = joint_distance_mm[:, 0]
            left_pose = left_joints - left_joints[:, :1]
            right_pose = right_joints - right_joints[:, :1]
            pose_distance_mm = np.linalg.norm(left_pose - right_pose, axis=-1) * 1000.0
            trajectory_values.extend(trajectory_distance_mm[valid].tolist())
            joint_values.extend(joint_distance_mm[valid].reshape(-1).tolist())
            pose_values.extend(pose_distance_mm[valid].reshape(-1).tolist())
        orient_valid = left_orient_valid & right_orient_valid
        if orient_valid.any():
            orientation_values.extend(
                geodesic_angle_deg(
                    left_orient[orient_valid], right_orient[orient_valid]
                ).tolist()
            )
    return {
        "trajectory_mean_mm": (
            float(np.mean(trajectory_values)) if trajectory_values else None
        ),
        "joint_global_mean_mm": float(np.mean(joint_values)) if joint_values else None,
        "pose_root_relative_mean_mm": (
            float(np.mean(pose_values)) if pose_values else None
        ),
        "global_orient_mean_deg": (
            float(np.mean(orientation_values)) if orientation_values else None
        ),
        "valid_trajectory_points": len(trajectory_values),
    }


def diversity_metrics(
    rollouts: Sequence[MotionSequence],
    *,
    target_frames: int,
    hand_indices: Sequence[int] = (0, 1),
) -> dict[str, Any]:
    selected_hands = tuple(int(index) for index in hand_indices)
    if not selected_hands or any(index not in (0, 1) for index in selected_hands):
        raise ValueError(
            f"hand_indices must be a non-empty subset of (0, 1): {hand_indices}"
        )
    if len(rollouts) < 2:
        return {
            "available": False,
            "reason": "requires at least two rollouts for the same condition",
            "rollout_count": len(rollouts),
            "pair_count": 0,
            "aggregate_hands": [HAND_NAMES[index] for index in selected_hands],
        }
    pair_metrics = [
        _pairwise_diversity(
            left,
            right,
            target_frames=target_frames,
            hand_indices=selected_hands,
        )
        for left, right in itertools.combinations(rollouts, 2)
    ]
    result: dict[str, Any] = {
        "available": True,
        "rollout_count": len(rollouts),
        "pair_count": len(pair_metrics),
        "definition": "mean pairwise distance between rollouts of the same condition",
        "aggregate_hands": [HAND_NAMES[index] for index in selected_hands],
    }
    for key in (
        "trajectory_mean_mm",
        "joint_global_mean_mm",
        "pose_root_relative_mean_mm",
        "global_orient_mean_deg",
    ):
        result[key] = _summary(
            value for pair in pair_metrics if (value := pair[key]) is not None
        )
    return result


def _mean_rollout_metric(
    rollout_reports: Sequence[dict[str, Any]], key: str
) -> dict[str, float | int | None]:
    return _summary(
        value
        for report in rollout_reports
        if (value := report["trajectory"]["aggregate"].get(key)) is not None
    )


def _mean_rollout_acceleration(
    rollout_reports: Sequence[dict[str, Any]],
) -> dict[str, float | int | None]:
    return _summary(
        value
        for report in rollout_reports
        if (value := report["smoothness"]["acceleration_mps2"].get("mean")) is not None
    )


def _mean_rollout_pose_metric(
    rollout_reports: Sequence[dict[str, Any]], key: str
) -> dict[str, float | int | None]:
    return _summary(
        value
        for report in rollout_reports
        if (value := report["pose"]["aggregate"].get(key)) is not None
    )


def _mean_rollout_acceleration_error(
    rollout_reports: Sequence[dict[str, Any]],
) -> dict[str, float | int | None]:
    return _summary(
        value
        for report in rollout_reports
        if (
            value := report["acceleration_error"]["acceleration_error_mps2"].get(
                "mean"
            )
        )
        is not None
    )


def evaluate_condition(
    rollouts: Sequence[MotionSequence],
    ground_truth: MotionSequence,
    config: EvaluationConfig | None = None,
) -> dict[str, Any]:
    """Evaluate one method on one condition, including oracle best-of-K."""
    config = config or EvaluationConfig()
    if not rollouts:
        raise ValueError("At least one rollout is required")
    methods = {rollout.method for rollout in rollouts}
    conditions = {rollout.condition_id for rollout in rollouts}
    if len(methods) != 1 or conditions != {ground_truth.condition_id}:
        raise ValueError(
            f"Expected one method and condition {ground_truth.condition_id!r}; "
            f"got methods={methods}, conditions={conditions}"
        )
    ordered = sorted(rollouts, key=lambda rollout: _natural_key(rollout.rollout_id))
    if config.latentact_paper_common and len(ordered) != 1:
        raise ValueError(
            "latentact_paper_common requires exactly one rollout per method/condition"
        )
    candidates = ordered[: config.best_of]
    evaluation_timestamps_s: np.ndarray | None = None
    evaluation_fps: float | None = None
    if config.protocol == "latentact_30step":
        evaluated_candidates: list[MotionSequence] = []
        evaluated_ground_truth: MotionSequence | None = None
        for rollout in candidates:
            evaluated_rollout, current_gt, timestamps, native_fps = (
                _latentact_30step_view(
                    rollout,
                    ground_truth,
                    window_steps=config.latentact_window_steps,
                )
            )
            evaluated_candidates.append(evaluated_rollout)
            evaluated_ground_truth = current_gt
            evaluation_timestamps_s = timestamps
            evaluation_fps = native_fps
        assert evaluated_ground_truth is not None
        metric_candidates = evaluated_candidates
        metric_ground_truth = evaluated_ground_truth
        metric_frames = config.latentact_window_steps
    else:
        metric_candidates = list(candidates)
        metric_ground_truth = ground_truth
        metric_frames = config.resample_frames

    if config.latentact_paper_common:
        if not metric_ground_truth.hand_valid[:, 1].all():
            raise ValueError(
                "latentact_paper_common requires GT right hand valid for all 30 steps"
            )
        if not metric_candidates[0].hand_valid[:, 1].all():
            raise ValueError(
                "latentact_paper_common requires predicted right hand valid for all 30 steps"
            )

    rollout_reports: list[dict[str, Any]] = []
    for source_rollout, rollout in zip(candidates, metric_candidates):
        trajectory = trajectory_metrics(
            rollout,
            metric_ground_truth,
            target_frames=metric_frames,
            hand_indices=config.hand_indices,
        )
        if config.protocol == "latentact_30step":
            pose_prediction = rollout
            pose_ground_truth = metric_ground_truth
        else:
            gt_duration_s = (
                (ground_truth.num_frames - 1) / ground_truth.fps
                if ground_truth.num_frames > 1
                else 0.0
            )
            aligned_fps = (
                (config.resample_frames - 1) / gt_duration_s
                if gt_duration_s > 0 and config.resample_frames > 1
                else ground_truth.fps
            )
            pose_prediction = _resample_sequence_normalized(
                rollout,
                target_frames=config.resample_frames,
                target_fps=aligned_fps,
            )
            pose_ground_truth = _resample_sequence_normalized(
                ground_truth,
                target_frames=config.resample_frames,
                target_fps=aligned_fps,
            )
        rollout_reports.append(
            {
                "rollout_id": rollout.rollout_id,
                "source_path": rollout.source_path,
                "num_frames": rollout.num_frames,
                "fps": rollout.fps,
                "source_num_frames": source_rollout.num_frames,
                "source_fps": source_rollout.fps,
                "smoothness": smoothness_metrics(
                    rollout, hand_indices=config.hand_indices
                ),
                "trajectory": trajectory,
                "pose": pose_metrics(
                    pose_prediction,
                    pose_ground_truth,
                    hand_indices=config.hand_indices,
                ),
                "acceleration_error": acceleration_error_metrics(
                    pose_prediction,
                    pose_ground_truth,
                    hand_indices=config.hand_indices,
                ),
            }
        )

    selectable = [
        (index, report["trajectory"]["aggregate"][config.selection_metric])
        for index, report in enumerate(rollout_reports)
        if report["trajectory"]["aggregate"][config.selection_metric] is not None
    ]
    if not selectable:
        raise ValueError(
            f"No rollout has a valid {config.selection_metric} against GT "
            f"for condition {ground_truth.condition_id}"
        )
    best_index, best_score = min(selectable, key=lambda item: (item[1], item[0]))
    best_rollout = metric_candidates[best_index]
    best_report = dict(rollout_reports[best_index])
    best_report["selection_metric"] = config.selection_metric
    best_report["selection_score"] = float(best_score)
    best_report["closest_object_global_orient"] = closest_object_orientation_metrics(
        best_rollout,
        metric_ground_truth,
        closest_frames=config.closest_frames,
        target_frames=metric_frames,
        hand_indices=config.hand_indices,
    )

    warnings: list[str] = []
    if len(candidates) < config.best_of:
        warnings.append(
            f"best-of-{config.best_of} requested but only {len(candidates)} rollout(s) available"
        )
    if len(ordered) > config.best_of:
        warnings.append(
            f"only the first {config.best_of} naturally sorted rollout ids were evaluated"
        )

    diversity = diversity_metrics(
        metric_candidates,
        target_frames=metric_frames,
        hand_indices=config.hand_indices,
    )
    if diversity.get("available"):
        diversity_means = [
            value.get("mean")
            for key, value in diversity.items()
            if key.endswith(("_mm", "_deg")) and isinstance(value, dict)
        ]
        finite_diversity = [
            float(value) for value in diversity_means if value is not None
        ]
        if finite_diversity and max(finite_diversity) <= 1e-8:
            warnings.append(
                "all evaluated rollouts are geometrically identical; diversity collapsed to zero"
            )

    return {
        "condition_id": ground_truth.condition_id,
        "method": candidates[0].method,
        "source_video_group": ground_truth.metadata.get(
            "source_video_group", ground_truth.condition_id
        ),
        "source_action_group": ground_truth.metadata.get(
            "source_action_group", ground_truth.condition_id
        ),
        "protocol": {
            "name": config.protocol,
            "best_of": config.best_of,
            "closest_frames": config.closest_frames,
            "resample_frames": metric_frames,
            "latentact_window_steps": config.latentact_window_steps,
            "evaluation_fps": evaluation_fps,
            "evaluation_duration_s": (
                float(evaluation_timestamps_s[-1])
                if evaluation_timestamps_s is not None
                else None
            ),
            "selection_metric": config.selection_metric,
            "aggregate_hands": config.aggregate_hands,
            "selection_rule": "one rollout selected once; all best metrics use that rollout",
            "paper_compatible_common_subset": config.latentact_paper_common,
        },
        "available_rollouts": len(ordered),
        "evaluated_rollouts": len(candidates),
        "ground_truth": {
            "num_frames": metric_ground_truth.num_frames,
            "fps": metric_ground_truth.fps,
            "source_num_frames": ground_truth.num_frames,
            "source_fps": ground_truth.fps,
            "holoassist_native_fps": ground_truth.metadata.get("source_fps"),
            "source_path": ground_truth.source_path,
            "smoothness": smoothness_metrics(
                metric_ground_truth, hand_indices=config.hand_indices
            ),
        },
        "best_rollout": best_report,
        "rollout_distribution": {
            **{
                key: _mean_rollout_metric(rollout_reports, key)
                for key in (
                    "trajectory_dtw_mm",
                    "trajectory_relative_dtw_mm",
                    "trajectory_ade_mm",
                    "trajectory_fde_mm",
                    "object_distance_curve_mae_mm",
                    "object_min_distance_error_mm",
                    "object_closest_progress_error",
                )
            },
            "acceleration_mean_mps2": _mean_rollout_acceleration(rollout_reports),
            "mpjpe_mm": _mean_rollout_pose_metric(rollout_reports, "mpjpe_mm"),
            "mpjpe_ra_mm": _mean_rollout_pose_metric(
                rollout_reports, "mpjpe_ra_mm"
            ),
            "pa_mpjpe_frame_mm": _mean_rollout_pose_metric(
                rollout_reports, "pa_mpjpe_frame_mm"
            ),
            "pa_mpjpe_global_mm": _mean_rollout_pose_metric(
                rollout_reports, "pa_mpjpe_global_mm"
            ),
            "pa_mpjpe_first_frame_mm": _mean_rollout_pose_metric(
                rollout_reports, "pa_mpjpe_first_frame_mm"
            ),
            "acceleration_error_mps2": _mean_rollout_acceleration_error(
                rollout_reports
            ),
        },
        "diversity": diversity,
        "rollouts": rollout_reports,
        "warnings": warnings,
    }
