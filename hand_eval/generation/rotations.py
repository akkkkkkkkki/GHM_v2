from __future__ import annotations

import numpy as np


def _skew(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    result = np.zeros((*vector.shape[:-1], 3, 3), dtype=np.float64)
    x, y, z = np.moveaxis(vector, -1, 0)
    result[..., 0, 1] = -z
    result[..., 0, 2] = y
    result[..., 1, 0] = z
    result[..., 1, 2] = -x
    result[..., 2, 0] = -y
    result[..., 2, 1] = x
    return result


def axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues conversion with a stable small-angle branch."""
    axis_angle = np.asarray(axis_angle, dtype=np.float64)
    if axis_angle.shape[-1] != 3:
        raise ValueError(f"Expected axis-angle (..., 3), got {axis_angle.shape}")
    theta = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    theta_safe = np.where(theta > 1e-12, theta, 1.0)
    axis = axis_angle / theta_safe
    K = _skew(axis)
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    sin_theta = np.sin(theta)[..., None]
    cos_theta = np.cos(theta)[..., None]
    result = eye + sin_theta * K + (1.0 - cos_theta) * (K @ K)

    small = theta[..., 0] <= 1e-8
    if np.any(small):
        small_K = _skew(axis_angle[small])
        result = result.copy()
        result[small] = np.eye(3) + small_K + 0.5 * (small_K @ small_K)
    return result


def rotation_6d_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    """Match the Zhou/PyTorch3D row-vector 6D rotation convention."""
    rotation_6d = np.asarray(rotation_6d, dtype=np.float64)
    if rotation_6d.shape[-1] != 6:
        raise ValueError(f"Expected rotation-6D (..., 6), got {rotation_6d.shape}")
    a1 = rotation_6d[..., :3]
    a2 = rotation_6d[..., 3:]
    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    if np.any(n1 < 1e-12):
        raise ValueError("rotation-6D has a zero first basis vector")
    b1 = a1 / n1
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    n2 = np.linalg.norm(b2, axis=-1, keepdims=True)
    if np.any(n2 < 1e-12):
        raise ValueError("rotation-6D basis vectors are collinear")
    b2 = b2 / n2
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-2)


def geodesic_angle_deg(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape or left.shape[-2:] != (3, 3):
        raise ValueError(
            f"Rotation shapes must match and end in (3,3), got {left.shape}, {right.shape}"
        )
    relative = np.swapaxes(left, -1, -2) @ right
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))
