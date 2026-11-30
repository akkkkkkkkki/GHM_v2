"""Timestamp-only joins and bounded within-chunk interpolation of predicted cameras."""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp


def timestamp_join(clip_ns, full_ns, *, chunk_size=1000, max_gap_ns=100_000_000):
    clip = np.asarray(clip_ns, dtype=np.int64)
    full = np.asarray(full_ns, dtype=np.int64)
    if (clip.ndim != 1 or full.ndim != 1 or not len(clip) or not len(full)
            or np.any(np.diff(clip) <= 0) or np.any(np.diff(full) <= 0)):
        raise ValueError("Timestamps must be nonempty, 1D and strictly increasing")
    if clip[0] < full[0] or clip[-1] > full[-1]:
        raise ValueError("Clip timestamp outside exported camera range; extrapolation forbidden")
    upper = np.searchsorted(full, clip)
    exact = full[upper] == clip
    lower = np.where(exact, upper, upper - 1)
    missing = ~exact
    if np.any(lower[missing] // chunk_size != upper[missing] // chunk_size):
        raise ValueError("Interpolation across independent SLAM chunks is forbidden")
    if np.any(full[upper[missing]] - full[lower[missing]] > max_gap_ns):
        raise ValueError("Missing camera interval exceeds maximum interpolation gap")
    alpha = np.zeros(len(clip), dtype=np.float64)
    alpha[missing] = ((clip[missing] - full[lower[missing]]) /
                      (full[upper[missing]] - full[lower[missing]]))
    return dict(clip_timestamps_ns=clip.tolist(), lower_frame_ids=lower.tolist(),
                upper_frame_ids=upper.tolist(), alpha=alpha.tolist(), exact=exact.tolist(),
                max_interpolation_gap_ns=max_gap_ns)


def sample_camera(rotation, translation, join):
    """Exact copies where possible; SLERP R and linear t for missing timestamps."""
    lower = np.asarray(join["lower_frame_ids"])
    upper = np.asarray(join["upper_frame_ids"])
    result_r = rotation[lower].clone()
    result_t = translation[lower].clone()
    for index, alpha in enumerate(join["alpha"]):
        if lower[index] == upper[index]:
            continue
        r = rotation[[lower[index], upper[index]]].double().cpu().numpy()
        interpolated = Slerp([0., 1.], Rotation.from_matrix(r))([alpha]).as_matrix()[0]
        result_r[index] = torch.as_tensor(interpolated, dtype=rotation.dtype, device=rotation.device)
        result_t[index] = (1-alpha)*translation[lower[index]] + alpha*translation[upper[index]]
    return result_r, result_t
