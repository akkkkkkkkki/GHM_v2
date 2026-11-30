"""Frozen first-pose baseline driven by input 2D wrist, at constant camera depth."""
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from hand_eval.generation.schema import MotionSequence

WRIST_BASELINE = "frozen_pose_follow_2d_wrist_fixed_depth"


def lift_wrist_to_c0(uv, intrinsics, world_to_camera, depth):
    uv = np.asarray(uv, dtype=np.float64)
    transforms = np.asarray(world_to_camera, dtype=np.float64)
    K = np.asarray(intrinsics, dtype=np.float64)
    if K.shape == (3, 3):
        K = np.broadcast_to(K, (len(uv), 3, 3))
    if uv.shape != (len(uv), 2) or K.shape != (len(uv), 3, 3):
        raise ValueError("Invalid wrist/intrinsics shapes")
    if transforms.shape != (len(uv), 4, 4) or not np.isfinite(depth) or depth <= 0:
        raise ValueError("Invalid cameras or first-frame depth")
    rays = np.einsum("tij,tj->ti", np.linalg.inv(K), np.c_[uv, np.ones(len(uv))])
    camera_points = rays * (depth / rays[:, 2:3])
    camera_to_c0 = transforms[0][None] @ np.linalg.inv(transforms)
    points = (np.einsum("tij,tj->ti", camera_to_c0[:, :3, :3], camera_points)
              + camera_to_c0[:, :3, 3])
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite lifted wrist")
    return points


def frozen_pose_wrist_baseline(gt: MotionSequence, h5_path: Path) -> MotionSequence:
    # This baseline uses GT only for the first-frame pose/depth. Later 3D hand
    # positions, rotations, and depth are never used to construct predictions.
    if gt.metadata.get("frame_range", [0])[0] != 0:
        raise ValueError("Wrist baseline requires a full action starting at frame 0")
    with h5py.File(h5_path, "r") as f:
        wrist = np.asarray(f["kp2d"][:, 1, 0], dtype=np.float64)
        K = np.asarray(f["K_fullimg"], dtype=np.float64)
        transforms = np.asarray(f["T_w2c_raw"], dtype=np.float64)
    if len(wrist) != gt.num_frames or not gt.hand_valid[:, 1].all():
        raise ValueError("Requires complete right-hand support at native H5 length")
    if wrist.shape[1] > 2 and not (wrist[:, 2] > 0.5).all():
        raise ValueError("Missing 2D wrist input; do not silently drop evaluation frames")
    root = lift_wrist_to_c0(wrist[:, :2], K, transforms, gt.wrist_m[0, 1, 2])
    joints = np.broadcast_to(gt.joints_m[:1], gt.joints_m.shape).copy()
    joints[:, 1] = gt.joints_m[0, 1] - gt.wrist_m[0, 1] + root[:, None]
    orient = np.broadcast_to(gt.global_orient[:1], gt.global_orient.shape).copy()
    valid = np.zeros_like(gt.hand_valid)
    valid[:, 1] = True
    return replace(
        gt, method=WRIST_BASELINE, rollout_id="fixed_pose_input_wrist", joints_m=joints,
        global_orient=orient, hand_valid=valid,
        metadata={**gt.metadata, "baseline": WRIST_BASELINE,
                  "depth": "first GT wrist camera-z, held constant in each current camera",
                  "pose": "first GT root-relative joints and orientation frozen in C0",
                  "future_inputs": "H5 pixel wrist and camera transforms; no future 3D hand"},
    )
