"""
MANO Encoder/Decoder for Hand Generation
Similar to GENMO's endecoder.py but for MANO parameters (dual hands)

cam0_vel encoding format (per hand):
- hand_pose_r6d: (B, L, 2, 15*6=90) -> 0:90 per hand
- betas: (B, L, 2, 10) -> 90:100 per hand
- global_orient_c_r6d: (B, L, 2, 6) -> 100:106 per hand (moving camera)
- global_orient_c0_r6d: (B, L, 2, 6) -> 106:112 per hand (first camera)
- transl_vel_c0: (B, L, 2, 3) -> 112:115 per hand (first-camera velocity)

cam0_rel_c0_vel uses the same layout, but stores delta_global_orient_c0_r6d
in the 106:112 slot. The delta is defined as R_c0(0)^T @ R_c0(t).

cam0_prev_local_delta also uses the same layout, but both motion fields are
adjacent-frame deltas expressed in the previous MANO root frame:
- delta_global_orient_prev_r6d[t] = R_c0(t-1)^T @ R_c0(t)
- transl_delta_prev_local[t] = R_c0(t-1)^T @ (p_c0(t) - p_c0(t-1))
Frame 0 stores identity rotation and zero translation delta.

cam0_prev_go_abs_transl keeps the same adjacent orientation delta, but stores
the offset-aware absolute MANO translation parameter in camera 0:
- delta_global_orient_prev_r6d[t] = R_c0(t-1)^T @ R_c0(t)
- transl_c0[t] transforms the physical MANO wrist into c0, then subtracts the
  zero-translation MANO wrist offset in c0.

cam0_abs_go_abs_transl stores both root fields absolutely in camera 0:
- global_orient_c0_r6d[t] = R_c0(t)
- transl_c0[t] uses the same offset-aware absolute MANO translation as
  cam0_prev_go_abs_transl.

Total per hand: 115 dims
Total for dual hands: 230 dims

TODO:
1. Adjust dimensions if MANO has different joint count
2. Compute and fill in normalization stats (mean/std) after collecting data
3. Add support for single-hand mode if needed
"""

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model.utils.geo_transform import (
    convert_bbx_xys_to_lurb,
    cvt_to_bi01_p2d,
    project_p2d,
)
from model.utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)


CAM0_VEL_ENCODE_TYPES = {"cam0_vel", "cam0_rel_c0_vel"}
CAM0_REL_C0_VEL_ENCODE_TYPE = "cam0_rel_c0_vel"
CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE = "cam0_prev_local_delta"
CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE = "cam0_prev_go_abs_transl"
CAM0_ABS_GO_ABS_TRANSL_ENCODE_TYPE = "cam0_abs_go_abs_transl"
CAM0_PREV_GO_ENCODE_TYPES = {
    CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE,
    CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE,
}
CAM0_ENCODE_TYPES = (
    CAM0_VEL_ENCODE_TYPES
    | CAM0_PREV_GO_ENCODE_TYPES
    | {CAM0_ABS_GO_ABS_TRANSL_ENCODE_TYPE}
)


def rollout_delta_global_orient_prev_rotmat(
    delta_global_orient_prev,
    init_global_orient_c0,
):
    """Compose adjacent root rotations from a frame-0 axis-angle anchor."""
    if delta_global_orient_prev.ndim != 4 or delta_global_orient_prev.shape[-2:] != (2, 3):
        raise ValueError(
            "Expected delta_global_orient_prev shape (B,L,2,3), got "
            f"{tuple(delta_global_orient_prev.shape)}"
        )
    if init_global_orient_c0.ndim == 4:
        if init_global_orient_c0.shape[1] < 1:
            raise ValueError("Frame-0 orientation anchor cannot be empty")
        init_global_orient_c0 = init_global_orient_c0[:, 0]
    expected_anchor_shape = (
        delta_global_orient_prev.shape[0],
        delta_global_orient_prev.shape[2],
        3,
    )
    if tuple(init_global_orient_c0.shape) != expected_anchor_shape:
        raise ValueError(
            f"Expected frame-0 orientation anchor {expected_anchor_shape}, "
            f"got {tuple(init_global_orient_c0.shape)}"
        )

    delta_rot = axis_angle_to_matrix(delta_global_orient_prev.float())
    current_rot = axis_angle_to_matrix(init_global_orient_c0.float())
    rotations = [current_rot]
    for frame_idx in range(1, delta_rot.shape[1]):
        current_rot = current_rot @ delta_rot[:, frame_idx]
        rotations.append(current_rot)
    return torch.stack(rotations, dim=1)


def rollout_transl_delta_prev_local(
    transl_delta_prev_local,
    global_orient_c0_rot,
    init_transl_c0,
):
    """Roll out adjacent MANO translations using the previous root rotation."""
    if transl_delta_prev_local.ndim != 4 or transl_delta_prev_local.shape[-2:] != (2, 3):
        raise ValueError(
            "Expected transl_delta_prev_local shape (B,L,2,3), got "
            f"{tuple(transl_delta_prev_local.shape)}"
        )
    expected_rot_shape = (*transl_delta_prev_local.shape[:-1], 3, 3)
    if tuple(global_orient_c0_rot.shape) != expected_rot_shape:
        raise ValueError(
            f"Expected global_orient_c0_rot shape {expected_rot_shape}, "
            f"got {tuple(global_orient_c0_rot.shape)}"
        )
    if init_transl_c0.ndim == 4:
        if init_transl_c0.shape[1] < 1:
            raise ValueError("Frame-0 translation anchor cannot be empty")
        init_transl_c0 = init_transl_c0[:, 0]
    expected_anchor_shape = (
        transl_delta_prev_local.shape[0],
        transl_delta_prev_local.shape[2],
        3,
    )
    if tuple(init_transl_c0.shape) != expected_anchor_shape:
        raise ValueError(
            f"Expected frame-0 translation anchor {expected_anchor_shape}, "
            f"got {tuple(init_transl_c0.shape)}"
        )

    local_steps = transl_delta_prev_local[:, 1:].float()
    world_steps = torch.einsum(
        "blhij,blhj->blhi",
        global_orient_c0_rot[:, :-1].float(),
        local_steps,
    )
    zero_step = torch.zeros_like(transl_delta_prev_local[:, :1], dtype=world_steps.dtype)
    increments_c0 = torch.cat([zero_step, world_steps], dim=1)
    return init_transl_c0[:, None].to(increments_c0) + increments_c0.cumsum(dim=1)


class MANOEnDecoder(nn.Module):
    """
    Encoder/Decoder for MANO parameters (dual hands)

    Key design choices:
    - Encodes both hands jointly (can mask out missing hands via hand_valid_mask)
    - Uses rotation 6D representation for stability
    - Normalizes with dataset statistics for better training
    """

    def __init__(
        self,
        stats_name="DEFAULT_01",
        stats_path=None,
        stats_key=None,
        encode_type="mano_dual",
        clip_std=False,
        num_hand_joints=15,  # MANO has 15 joints (excluding root)
        mano_assets_root="assets/mano_v1_2",
        flat_hand_mean=True,
        use_pca=False,
    ):
        super().__init__()

        self.encode_type = encode_type
        self.clip_std = clip_std
        self.stats_name = stats_name
        self.stats_path = self._resolve_stats_path(stats_path) if stats_path is not None else None
        self.stats_key = stats_key or stats_name
        self.num_hand_joints = num_hand_joints # 也就是pose的维数，是15
        self.mano_assets_root = self._resolve_mano_assets_root(mano_assets_root)

        if self.encode_type in CAM0_ENCODE_TYPES:
            if self.encode_type == CAM0_REL_C0_VEL_ENCODE_TYPE:
                c0_orient_key = "delta_global_orient_c0_r6d"
                translation_key = "transl_vel_c0"
            elif self.encode_type == CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE:
                c0_orient_key = "delta_global_orient_prev_r6d"
                translation_key = "transl_delta_prev_local"
            elif self.encode_type == CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE:
                c0_orient_key = "delta_global_orient_prev_r6d"
                translation_key = "transl_c0"
            elif self.encode_type == CAM0_ABS_GO_ABS_TRANSL_ENCODE_TYPE:
                c0_orient_key = "global_orient_c0_r6d"
                translation_key = "transl_c0"
            else:
                c0_orient_key = "global_orient_c0_r6d"
                translation_key = "transl_vel_c0"
            self.FEATURE_DIMS_PER_HAND = {
                "hand_pose_r6d": num_hand_joints * 6,  # 90
                "betas": 10,
                "global_orient_c_r6d": 6,
                c0_orient_key: 6,
                translation_key: 3,
            }
        else:
            # Legacy layout kept for older configs/checkpoints.
            self.FEATURE_DIMS_PER_HAND = {
                "hand_pose_r6d": num_hand_joints * 6,  # 90
                "betas": 10,
                "global_orient_r6d": 6,
                "global_orient_gv_r6d": 6,
                "local_transl_vel": 3,
            }

        self.motion_dim_per_hand = sum(self.FEATURE_DIMS_PER_HAND.values())  # 115
        self.motion_dim_total = self.motion_dim_per_hand * 2  # 230 for dual hands

        mean = torch.zeros(self.motion_dim_total, dtype=torch.float32)
        std = torch.ones(self.motion_dim_total, dtype=torch.float32)
        if self.stats_path is not None:
            try:
                mean, std = self._load_stats()
            except Exception as exc:
                print(f"Failed to load MANO stats from {self.stats_path}: {exc}")

        if clip_std:
            std = torch.clamp(std, 0.1, 1) # 限制上下界，防止std数据异常，导致归一化之后数值很奇怪

        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

        # Indices for decoding
        self._setup_indices()

        try:
            from manotorch.manolayer import ManoLayer
            from manotorch.axislayer import AxisLayerFK
            from manotorch.anatomy_loss import AnatomyConstraintLossEE
        except ImportError as exc:
            raise ImportError(
                "MANOEnDecoder requires `manotorch` with anatomy loss dependencies "
                "to instantiate MANO geometry layers."
            ) from exc

        self.mano_layer_left = ManoLayer(
            flat_hand_mean=flat_hand_mean,
            side="left",
            mano_assets_root=self.mano_assets_root,
            use_pca=use_pca,
            ncomps=45,
        )
        self.mano_layer_right = ManoLayer(
            flat_hand_mean=flat_hand_mean,
            side="right",
            mano_assets_root=self.mano_assets_root,
            use_pca=use_pca,
            ncomps=45,
        )
        self.anatomy_axis_layers = nn.ModuleList(
            [
                AxisLayerFK(side="left", mano_assets_root=self.mano_assets_root),
                AxisLayerFK(side="right", mano_assets_root=self.mano_assets_root),
            ]
        )
        self.anatomy_loss_ee = AnatomyConstraintLossEE(reduction="none")
        self.anatomy_loss_ee.setup()

    @staticmethod
    def _resolve_mano_assets_root(mano_assets_root):
        path = Path(mano_assets_root)
        if path.is_absolute():
            return str(path)

        try:
            from hydra.utils import to_absolute_path
        except ImportError:
            return str(path.resolve())

        return to_absolute_path(str(path))

    @staticmethod
    def _resolve_stats_path(path_value):
        path = Path(path_value)
        if path.is_absolute():
            return str(path)

        try:
            from hydra.utils import to_absolute_path
        except ImportError:
            return str(path.resolve())

        return to_absolute_path(str(path))
    def _load_stats(self):
        with Path(self.stats_path).open("r", encoding="utf-8") as f:
            stats_data = json.load(f)
        stats_entry = stats_data[self.stats_key]

        mean = torch.as_tensor(stats_entry["mean"], dtype=torch.float32)
        std = torch.as_tensor(stats_entry["std"], dtype=torch.float32)

        if mean.shape != (self.motion_dim_total,) or std.shape != (self.motion_dim_total,):
            raise ValueError(
                f"Expected stats shape {(self.motion_dim_total,)}, "
                f"got mean={tuple(mean.shape)}, std={tuple(std.shape)}"
            )

        std = torch.clamp(std, min=1e-6)
        return mean, std

    def _setup_indices(self):
        """
        Setup indices for encoding/decoding each component
        为每个字段自动计算索引
        """
        self.indices_per_hand = {}
        current_idx = 0

        for key, dim in self.FEATURE_DIMS_PER_HAND.items():
            self.indices_per_hand[key] = torch.arange(current_idx, current_idx + dim)
            current_idx += dim

    def normalize(self, x):
        """Normalize input using stored statistics"""
        return (x - self.mean.to(x)) / self.std.to(x)

    def denormalize(self, x_norm):
        """Denormalize input using stored statistics"""
        return x_norm * self.std.to(x_norm) + self.mean.to(x_norm)

    def get_local_transl_vel(self, transl, global_orient):
        """
        Compute local translation velocity in MANO coordinate frame

        Args:
            transl: (B, L, 2, 3) - translation in world space
            global_orient: (B, L, 2, 3) - global orientation (axis-angle)

        Returns:
            local_vel: (B, L, 2, 3) - velocity in local MANO frame
        """
        B, L, _, _ = transl.shape

        # Compute velocity in world space
        vel_world = torch.zeros_like(transl)
        vel_world[:, 1:] = transl[:, 1:] - transl[:, :-1]
        if L > 1:
            vel_world[:, 0] = vel_world[:, 1]  # Copy first frame

        # Convert to rotation matrices
        R = axis_angle_to_matrix(global_orient)  # (B, L, 2, 3, 3)

        # Transform velocity to local frame: v_local = R^T @ v_world
        vel_local = torch.einsum('blnij,blnj->blni', R.transpose(-1, -2), vel_world)

        return vel_local

    def get_mano_params_c0(self, mano_params_w, T_w2c_raw, ref_tensor=None):
        """Convert world-space MANO root parameters to the first raw camera frame."""
        if ref_tensor is None:
            ref_tensor = mano_params_w["transl"]
        if T_w2c_raw.ndim != 4 or T_w2c_raw.shape[-2:] != (4, 4):
            raise ValueError(f"Expected T_w2c_raw shape (B,L,4,4), got {tuple(T_w2c_raw.shape)}")

        global_orient_w = mano_params_w["global_orient"].to(ref_tensor)
        transl_w = mano_params_w["transl"].to(ref_tensor)
        R_w2c0 = T_w2c_raw[:, 0, :3, :3].to(ref_tensor)
        t_w2c0 = T_w2c_raw[:, 0, :3, 3].to(ref_tensor)

        R_w = axis_angle_to_matrix(global_orient_w)
        R_c0 = torch.einsum("bij,blhjk->blhik", R_w2c0, R_w)
        global_orient_c0 = matrix_to_axis_angle(R_c0)
        transl_c0 = torch.einsum("bij,blhj->blhi", R_w2c0, transl_w) + t_w2c0[:, None, None]
        return global_orient_c0, transl_c0

    def get_offset_aware_mano_params_c0(
        self,
        mano_params_w,
        T_w2c_raw,
        ref_tensor=None,
    ):
        """Convert MANO roots to c0 by transforming the physical wrist.

        MANO ``transl`` is an additive model parameter, not a physical point.
        This path is intentionally separate from the historical affine-c0
        encoding so existing checkpoints retain their exact target semantics.
        """
        if ref_tensor is None:
            ref_tensor = mano_params_w["transl"]
        global_orient_w = mano_params_w["global_orient"].to(ref_tensor)
        transl_w = mano_params_w["transl"].to(ref_tensor)
        hand_pose_w = mano_params_w["pose"].to(ref_tensor)
        betas_w = mano_params_w["shape"].to(ref_tensor)
        if global_orient_w.shape != transl_w.shape:
            raise ValueError(
                "Expected matching world global-orient/translation shapes, got "
                f"{tuple(global_orient_w.shape)} and {tuple(transl_w.shape)}"
            )
        if (
            hand_pose_w.shape[:3] != transl_w.shape[:3]
            or betas_w.shape[:3] != transl_w.shape[:3]
        ):
            raise ValueError(
                "World MANO pose, shape, and root parameters must share (B,L,H)"
            )

        R_w2c0 = T_w2c_raw[:, 0, :3, :3].to(ref_tensor)
        t_w2c0 = T_w2c_raw[:, 0, :3, 3].to(ref_tensor)
        R_w = axis_angle_to_matrix(global_orient_w.float())
        R_c0 = torch.einsum("bij,blhjk->blhik", R_w2c0.float(), R_w)
        global_orient_c0 = matrix_to_axis_angle(R_c0).to(ref_tensor)
        zero_transl = torch.zeros_like(transl_w)

        # These are target-construction MANO passes. Keeping them out of the
        # autograd graph prevents fixed MANO tensors from entering target grads.
        with torch.no_grad():
            wrist_w = self.mano_forward(
                pose=hand_pose_w,
                shape=betas_w,
                global_orient=global_orient_w,
                transl=transl_w,
            )["joints"][..., 0, :]
            wrist_c0 = (
                torch.einsum("bij,blhj->blhi", R_w2c0.to(wrist_w), wrist_w)
                + t_w2c0.to(wrist_w)[:, None, None]
            )
            root_offset_c0 = self.mano_forward(
                pose=hand_pose_w,
                shape=betas_w,
                global_orient=global_orient_c0,
                transl=zero_transl,
            )["joints"][..., 0, :]
            transl_c0 = wrist_c0 - root_offset_c0
        return global_orient_c0, transl_c0.to(ref_tensor)

    def get_transl_vel_c0(self, transl_c0):
        """Frame-to-frame translation delta in the first camera frame."""
        transl_vel_c0 = torch.zeros_like(transl_c0)
        transl_vel_c0[:, 1:] = transl_c0[:, 1:] - transl_c0[:, :-1]
        return transl_vel_c0

    def get_delta_global_orient_c0_r6d(self, global_orient_c0):
        """Return R_c0(0)^T @ R_c0(t) encoded as rotation 6D."""
        R_c0 = axis_angle_to_matrix(global_orient_c0)
        R_delta_c0 = R_c0[:, :1].transpose(-1, -2) @ R_c0
        return matrix_to_rotation_6d(R_delta_c0)

    def get_delta_global_orient_prev_r6d(self, global_orient_c0):
        """Return adjacent R_c0(t-1)^T @ R_c0(t), with identity at frame 0."""
        R_c0 = axis_angle_to_matrix(global_orient_c0)
        identity = torch.eye(3, device=R_c0.device, dtype=R_c0.dtype)
        identity = identity.reshape(1, 1, 1, 3, 3).expand(
            R_c0.shape[0], 1, R_c0.shape[2], -1, -1
        )
        adjacent = R_c0[:, :-1].transpose(-1, -2) @ R_c0[:, 1:]
        return matrix_to_rotation_6d(torch.cat([identity, adjacent], dim=1))

    def get_transl_delta_prev_local(self, transl_c0, global_orient_c0):
        """Return adjacent MANO translation deltas in the previous root frame."""
        if transl_c0.shape != global_orient_c0.shape:
            raise ValueError(
                "Expected matching transl/global-orient shapes, got "
                f"{tuple(transl_c0.shape)} and {tuple(global_orient_c0.shape)}"
            )
        R_c0 = axis_angle_to_matrix(global_orient_c0)
        delta_c0 = transl_c0[:, 1:] - transl_c0[:, :-1]
        delta_local = torch.einsum(
            "blhij,blhj->blhi",
            R_c0[:, :-1].transpose(-1, -2),
            delta_c0,
        )
        return torch.cat([torch.zeros_like(transl_c0[:, :1]), delta_local], dim=1)

    def rollout_delta_global_orient_prev(
        self,
        delta_global_orient_prev,
        init_global_orient_c0,
    ):
        """Return absolute c0 root orientation from adjacent local rotations."""
        rotations = rollout_delta_global_orient_prev_rotmat(
            delta_global_orient_prev,
            init_global_orient_c0,
        )
        return matrix_to_axis_angle(rotations).to(delta_global_orient_prev)

    def rollout_transl_delta_prev_local(
        self,
        transl_delta_prev_local,
        global_orient_c0,
        init_transl_c0,
    ):
        """Return absolute c0 MANO translation from adjacent local deltas."""
        rotations = axis_angle_to_matrix(global_orient_c0.float())
        return rollout_transl_delta_prev_local(
            transl_delta_prev_local,
            rotations,
            init_transl_c0,
        ).to(transl_delta_prev_local)

    def rollout_transl_vel_c0(self, transl_vel_c0, init_transl_c0):
        """Roll out first-camera-frame velocity from a first-frame translation anchor."""
        if init_transl_c0.ndim == 3:
            init_transl_c0 = init_transl_c0[:, None]
        increments = transl_vel_c0.clone()
        increments[:, 0] = 0
        return init_transl_c0[:, :1] + increments.cumsum(dim=1)

    def rollout_local_transl_vel(self, local_vel, global_orient, init_transl):
        """
        Rollout local velocity to get world space translation

        Args:
            local_vel: (B, L, 2, 3) - velocity in local frame
            global_orient: (B, L, 2, 3) - global orientation
            init_transl: (B, 1, 2, 3) - initial translation

        Returns:
            transl: (B, L, 2, 3) - translation in world space
        """
        # Convert to rotation matrices
        R = axis_angle_to_matrix(global_orient)  # (B, L, 2, 3, 3)

        # Transform velocity to world frame: v_world = R @ v_local
        vel_world = torch.einsum('blnij,blnj->blni', R, local_vel)

        # vel_world[:, t] stores the motion from frame t-1 to frame t.
        increments = vel_world.clone()
        increments[:, 0] = 0
        return init_transl[:, :1] + increments.cumsum(dim=1)

    def encode(self, inputs, normalize=True):
        """Encode motion targets in full precision, independent of ambient AMP.

        Lightning wraps the whole training/validation step in autocast.  The
        adjacent-rotation target contains near-identity matrix products whose
        fp16 error is strongly amplified by the small normalization std, so
        target construction must not inherit the model-forward precision.
        """
        reference = inputs["mano_params_c"]["pose"]
        with torch.autocast(device_type=reference.device.type, enabled=False):
            return self._encode_impl(inputs, normalize=normalize)

    def _encode_impl(self, inputs, normalize=True):
        """
        Encode MANO parameters to latent representation

        Args:
            inputs: dict containing:
                - mano_params_c: dict with keys [pose, shape, global_orient, transl]
                    Each has shape (B, L, 2, D) for dual hands
                - mano_params_w: same structure, world space
                - R_c2gv: (B, L, 3, 3) - rotation from camera to gravity-aligned frame

        Returns:
            x: (B, L, 230) - encoded latent representation
        """
        B, L = inputs["mano_params_c"]["pose"].shape[:2]

        mano_c = inputs["mano_params_c"]
        hand_pose = mano_c["pose"]  # (B, L, 2, 45)
        betas = mano_c["shape"]  # (B, L, 2, 10)
        global_orient_c = mano_c["global_orient"]  # (B, L, 2, 3)

        # Convert to 6D rotation representation
        hand_pose = hand_pose.reshape(B, L, 2, self.num_hand_joints, 3)
        hand_pose_r6d = matrix_to_rotation_6d(
            axis_angle_to_matrix(hand_pose)
        ).flatten(-2)  # (B, L, 2, 90)

        global_orient_c_R = axis_angle_to_matrix(global_orient_c)  # (B, L, 2, 3, 3)
        global_orient_c_r6d = matrix_to_rotation_6d(global_orient_c_R)  # (B, L, 2, 6)

        mano_w = inputs["mano_params_w"]
        if self.encode_type in CAM0_ENCODE_TYPES:
            if "T_w2c_raw" not in inputs:
                raise KeyError(f"{self.encode_type} encoding requires inputs['T_w2c_raw']")
            if self.encode_type in {
                CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE,
                CAM0_ABS_GO_ABS_TRANSL_ENCODE_TYPE,
            }:
                global_orient_c0, transl_c0 = self.get_offset_aware_mano_params_c0(
                    mano_w,
                    inputs["T_w2c_raw"],
                    ref_tensor=global_orient_c,
                )
                inputs["_cached_gt_c0_offset_aware"] = (
                    (
                        mano_w["transl"].data_ptr(),
                        inputs["T_w2c_raw"].data_ptr(),
                        tuple(mano_w["transl"].shape),
                        global_orient_c.device,
                        global_orient_c.dtype,
                    ),
                    global_orient_c0.detach(),
                    transl_c0.detach(),
                )
                if self.encode_type == CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE:
                    secondary_orient_r6d = self.get_delta_global_orient_prev_r6d(
                        global_orient_c0
                    )
                else:
                    secondary_orient_r6d = matrix_to_rotation_6d(
                        axis_angle_to_matrix(global_orient_c0)
                    )
                translation_feature = transl_c0
            else:
                global_orient_c0, transl_c0 = self.get_mano_params_c0(
                    mano_w,
                    inputs["T_w2c_raw"],
                    ref_tensor=global_orient_c,
                )
                inputs["_cached_gt_c0_affine"] = (
                    (
                        mano_w["transl"].data_ptr(),
                        inputs["T_w2c_raw"].data_ptr(),
                        tuple(mano_w["transl"].shape),
                        global_orient_c.device,
                        global_orient_c.dtype,
                    ),
                    global_orient_c0.detach(),
                    transl_c0.detach(),
                )
                if self.encode_type == CAM0_REL_C0_VEL_ENCODE_TYPE:
                    secondary_orient_r6d = self.get_delta_global_orient_c0_r6d(global_orient_c0)
                    translation_feature = self.get_transl_vel_c0(transl_c0)
                elif self.encode_type == CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE:
                    secondary_orient_r6d = self.get_delta_global_orient_prev_r6d(global_orient_c0)
                    translation_feature = self.get_transl_delta_prev_local(
                        transl_c0,
                        global_orient_c0,
                    )
                else:
                    secondary_orient_r6d = matrix_to_rotation_6d(axis_angle_to_matrix(global_orient_c0))
                    translation_feature = self.get_transl_vel_c0(transl_c0)
        else:
            # Legacy gravity-view orientation and local velocity.
            R_c2gv = inputs["R_c2gv"]  # (B, L, 3, 3)
            R_c2gv_expanded = R_c2gv.unsqueeze(2).expand(B, L, 2, 3, 3)
            global_orient_gv_R = torch.einsum("blnij,blnjk->blnik", R_c2gv_expanded, global_orient_c_R)
            secondary_orient_r6d = matrix_to_rotation_6d(global_orient_gv_R)
            translation_feature = self.get_local_transl_vel(
                mano_w["transl"], mano_w["global_orient"]
            )

        # Concatenate all features for each hand
        features_per_hand = []
        for hand_idx in range(2):  # left=0, right=1
            hand_features = torch.cat([
                hand_pose_r6d[:, :, hand_idx],      # 90
                betas[:, :, hand_idx],               # 10
                global_orient_c_r6d[:, :, hand_idx], # 6
                secondary_orient_r6d[:, :, hand_idx],# 6
                translation_feature[:, :, hand_idx], # 3
            ], dim=-1)  # (B, L, 115)
            features_per_hand.append(hand_features)

        # Concatenate both hands
        x = torch.cat(features_per_hand, dim=-1)  # (B, L, 230)

        if normalize:
            x = self.normalize(x)

        return x

    def decode(self, x_norm):
        """Decode normalized predictions in full precision under mixed precision.

        In particular, adjacent global-orientation deltas are represented as
        near-identity 6D rotations.  Running their 6D orthogonalization and
        axis-angle conversion in bf16 introduces per-frame errors that compound
        during rollout, so geometry decoding must not inherit ambient AMP.
        """
        with torch.autocast(device_type=x_norm.device.type, enabled=False):
            return self._decode_impl(x_norm.float())

    def _decode_impl(self, x_norm):
        """
        Decode latent representation to MANO parameters

        Args:
            x_norm: (B, L, 230) - normalized latent representation

        Returns:
            dict with keys:
                - hand_pose: (B, L, 2, 45) - hand pose in axis-angle
                - betas: (B, L, 2, 10) - shape parameters
                - global_orient: (B, L, 2, 3) - moving-camera orientation alias
                - global_orient_c: (B, L, 2, 3) - moving-camera orientation
                - global_orient_c0: (B, L, 2, 3) - first-camera orientation for cam0_vel
                - delta_global_orient_c0: (B, L, 2, 3) - relative first-camera orientation for cam0_rel_c0_vel
                - delta_global_orient_prev: (B, L, 2, 3) - adjacent previous-root rotation
                - transl_delta_prev_local: (B, L, 2, 3) - adjacent previous-root translation
                - transl_c0: (B, L, 2, 3) - offset-aware absolute first-camera translation
                - transl_vel_c0: (B, L, 2, 3) - first-camera translation velocity for legacy cam0 types
        """
        B, L, C = x_norm.shape
        assert C == self.motion_dim_total, f"Expected {self.motion_dim_total} dims, got {C}"

        # Denormalize
        x = self.denormalize(x_norm)

        # Split into two hands
        x_left = x[:, :, :self.motion_dim_per_hand]   # (B, L, 115)
        x_right = x[:, :, self.motion_dim_per_hand:]  # (B, L, 115)

        # Decode each hand
        decoded_hands = []
        for x_hand in [x_left, x_right]:
            # Extract components using indices
            hand_pose_r6d = x_hand[:, :, self.indices_per_hand["hand_pose_r6d"]]
            betas = x_hand[:, :, self.indices_per_hand["betas"]]
            if self.encode_type in CAM0_ENCODE_TYPES:
                global_orient_c_r6d = x_hand[:, :, self.indices_per_hand["global_orient_c_r6d"]]
                if self.encode_type == CAM0_REL_C0_VEL_ENCODE_TYPE:
                    secondary_c0_orient_r6d = x_hand[:, :, self.indices_per_hand["delta_global_orient_c0_r6d"]]
                    translation_feature = x_hand[:, :, self.indices_per_hand["transl_vel_c0"]]
                elif self.encode_type == CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE:
                    secondary_c0_orient_r6d = x_hand[:, :, self.indices_per_hand["delta_global_orient_prev_r6d"]]
                    translation_feature = x_hand[:, :, self.indices_per_hand["transl_delta_prev_local"]]
                elif self.encode_type == CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE:
                    secondary_c0_orient_r6d = x_hand[:, :, self.indices_per_hand["delta_global_orient_prev_r6d"]]
                    translation_feature = x_hand[:, :, self.indices_per_hand["transl_c0"]]
                elif self.encode_type == CAM0_ABS_GO_ABS_TRANSL_ENCODE_TYPE:
                    secondary_c0_orient_r6d = x_hand[:, :, self.indices_per_hand["global_orient_c0_r6d"]]
                    translation_feature = x_hand[:, :, self.indices_per_hand["transl_c0"]]
                else:
                    secondary_c0_orient_r6d = x_hand[:, :, self.indices_per_hand["global_orient_c0_r6d"]]
                    translation_feature = x_hand[:, :, self.indices_per_hand["transl_vel_c0"]]
            else:
                global_orient_c_r6d = x_hand[:, :, self.indices_per_hand["global_orient_r6d"]]
                global_orient_gv_r6d = x_hand[:, :, self.indices_per_hand["global_orient_gv_r6d"]]
                local_transl_vel = x_hand[:, :, self.indices_per_hand["local_transl_vel"]]

            # Convert 6D rotation back to axis-angle
            hand_pose = matrix_to_axis_angle(
                rotation_6d_to_matrix(hand_pose_r6d.reshape(B, L, self.num_hand_joints, 6))
            ).flatten(-2)  # (B, L, 45)

            global_orient_c = matrix_to_axis_angle(
                rotation_6d_to_matrix(global_orient_c_r6d)
            )  # (B, L, 3)

            decoded = {
                "hand_pose": hand_pose,
                "betas": betas,
                "global_orient": global_orient_c,
                "global_orient_c": global_orient_c,
            }
            if self.encode_type in CAM0_ENCODE_TYPES:
                c0_orient = matrix_to_axis_angle(rotation_6d_to_matrix(secondary_c0_orient_r6d))
                if self.encode_type == CAM0_REL_C0_VEL_ENCODE_TYPE:
                    decoded["delta_global_orient_c0"] = c0_orient
                    decoded["transl_vel_c0"] = translation_feature
                elif self.encode_type == CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE:
                    decoded["delta_global_orient_prev"] = c0_orient
                    decoded["transl_delta_prev_local"] = translation_feature
                elif self.encode_type == CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE:
                    decoded["delta_global_orient_prev"] = c0_orient
                    decoded["transl_c0"] = translation_feature
                elif self.encode_type == CAM0_ABS_GO_ABS_TRANSL_ENCODE_TYPE:
                    decoded["global_orient_c0"] = c0_orient
                    decoded["transl_c0"] = translation_feature
                else:
                    decoded["global_orient_c0"] = c0_orient
                    decoded["transl_vel_c0"] = translation_feature
            else:
                decoded["global_orient_gv"] = matrix_to_axis_angle(
                    rotation_6d_to_matrix(global_orient_gv_r6d)
                )
                decoded["local_transl_vel"] = local_transl_vel
            decoded_hands.append(decoded)

        # Stack both hands
        output = {
            "hand_pose": torch.stack([decoded_hands[0]["hand_pose"],
                                     decoded_hands[1]["hand_pose"]], dim=2),  # (B, L, 2, 45)
            "betas": torch.stack([decoded_hands[0]["betas"],
                                 decoded_hands[1]["betas"]], dim=2),  # (B, L, 2, 10)
            "global_orient": torch.stack([decoded_hands[0]["global_orient"],
                                         decoded_hands[1]["global_orient"]], dim=2),  # (B, L, 2, 3)
            "global_orient_c": torch.stack([decoded_hands[0]["global_orient_c"],
                                           decoded_hands[1]["global_orient_c"]], dim=2),  # (B, L, 2, 3)
        }
        if self.encode_type in CAM0_ENCODE_TYPES:
            if self.encode_type == CAM0_REL_C0_VEL_ENCODE_TYPE:
                output["delta_global_orient_c0"] = torch.stack(
                    [
                        decoded_hands[0]["delta_global_orient_c0"],
                        decoded_hands[1]["delta_global_orient_c0"],
                    ],
                    dim=2,
                )
                output["transl_vel_c0"] = torch.stack(
                    [decoded_hands[0]["transl_vel_c0"], decoded_hands[1]["transl_vel_c0"]],
                    dim=2,
                )
            elif self.encode_type == CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE:
                output["delta_global_orient_prev"] = torch.stack(
                    [
                        decoded_hands[0]["delta_global_orient_prev"],
                        decoded_hands[1]["delta_global_orient_prev"],
                    ],
                    dim=2,
                )
                output["transl_delta_prev_local"] = torch.stack(
                    [
                        decoded_hands[0]["transl_delta_prev_local"],
                        decoded_hands[1]["transl_delta_prev_local"],
                    ],
                    dim=2,
                )
            elif self.encode_type == CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE:
                output["delta_global_orient_prev"] = torch.stack(
                    [
                        decoded_hands[0]["delta_global_orient_prev"],
                        decoded_hands[1]["delta_global_orient_prev"],
                    ],
                    dim=2,
                )
                output["transl_c0"] = torch.stack(
                    [
                        decoded_hands[0]["transl_c0"],
                        decoded_hands[1]["transl_c0"],
                    ],
                    dim=2,
                )
            elif self.encode_type == CAM0_ABS_GO_ABS_TRANSL_ENCODE_TYPE:
                output["global_orient_c0"] = torch.stack(
                    [
                        decoded_hands[0]["global_orient_c0"],
                        decoded_hands[1]["global_orient_c0"],
                    ],
                    dim=2,
                )
                output["transl_c0"] = torch.stack(
                    [
                        decoded_hands[0]["transl_c0"],
                        decoded_hands[1]["transl_c0"],
                    ],
                    dim=2,
                )
            else:
                output["global_orient_c0"] = torch.stack(
                    [decoded_hands[0]["global_orient_c0"], decoded_hands[1]["global_orient_c0"]],
                    dim=2,
                )
                output["transl_vel_c0"] = torch.stack(
                    [decoded_hands[0]["transl_vel_c0"], decoded_hands[1]["transl_vel_c0"]],
                    dim=2,
                )
        else:
            output["global_orient_gv"] = torch.stack(
                [decoded_hands[0]["global_orient_gv"], decoded_hands[1]["global_orient_gv"]],
                dim=2,
            )
            output["local_transl_vel"] = torch.stack(
                [decoded_hands[0]["local_transl_vel"], decoded_hands[1]["local_transl_vel"]],
                dim=2,
            )

        return output

    def get_motion_dim(self):
        """Return total motion dimension"""
        return self.motion_dim_total

    def _expand_K_to_hands(self, K_fullimg, bbx_xys):
        """Expand camera intrinsics to match dual-hand tensors."""
        if K_fullimg.ndim == bbx_xys.ndim - 1:
            K_fullimg = K_fullimg[:, None, None]
        elif K_fullimg.ndim == bbx_xys.ndim:
            K_fullimg = K_fullimg.unsqueeze(2)
        else:
            raise ValueError(
                f"Unexpected K_fullimg shape {tuple(K_fullimg.shape)} for bbx_xys {tuple(bbx_xys.shape)}"
            )

        return K_fullimg.expand(*bbx_xys.shape[:-1], 3, 3)

    def compute_transl_full_cam(self, pred_cam, bbx_xys, K_fullimg):
        """Convert crop-space camera parameters to full camera translation."""
        K_expanded = self._expand_K_to_hands(K_fullimg, bbx_xys)
        s, tx, ty = pred_cam[..., 0], pred_cam[..., 1], pred_cam[..., 2]
        focal_length = K_expanded[..., 0, 0]
        icx = K_expanded[..., 0, 2]
        icy = K_expanded[..., 1, 2]
        sb = s * bbx_xys[..., 2]
        cx = 2 * (bbx_xys[..., 0] - icx) / (sb + 1e-9)
        cy = 2 * (bbx_xys[..., 1] - icy) / (sb + 1e-9) # 这俩恢复的是bbx中心的位置
        tz = 2 * focal_length / (sb + 1e-9)
        return torch.stack([tx + cx, ty + cy, tz], dim=-1)

    def get_a_pred_cam(self, transl, bbx_xys, K_fullimg):
        """Inverse of compute_transl_full_cam for dual-hand tensors."""
        K_expanded = self._expand_K_to_hands(K_fullimg, bbx_xys)
        f = K_expanded[..., 0, 0]
        cx = K_expanded[..., 0, 2]
        cy = K_expanded[..., 1, 2]
        gt_s = 2 * f / (transl[..., 2] * bbx_xys[..., 2] + 1e-9)
        gt_x = transl[..., 0] - transl[..., 2] / (f + 1e-9) * (bbx_xys[..., 0] - cx)
        gt_y = transl[..., 1] - transl[..., 2] / (f + 1e-9) * (bbx_xys[..., 1] - cy)
        return torch.stack([gt_s, gt_x, gt_y], dim=-1)

    def project_to_bi01(self, points, bbx_xys, K_fullimg):
        """Project 3D points to bbox-normalized [0, 1] coordinates."""
        with torch.cuda.amp.autocast(enabled=False):
          points = points.float()
          bbx_xys = bbx_xys.float()
          K_fullimg = K_fullimg.float()
          K_expanded = self._expand_K_to_hands(K_fullimg, bbx_xys)
          p2d = project_p2d(points, K_expanded)
          bbx_lurb = convert_bbx_xys_to_lurb(bbx_xys)
          return cvt_to_bi01_p2d(p2d, bbx_lurb)

    def normalize_kp2d_to_bi01(self, kp2d, bbx_xys):
        """Convert image-space 2D keypoints to bbox-normalized [0, 1] coordinates."""
        bbx_lurb = convert_bbx_xys_to_lurb(bbx_xys)
        return cvt_to_bi01_p2d(kp2d, bbx_lurb)

    def get_mano_params_incam(self, decode_dict, pred_cam, bbx_xys, K_fullimg):
        """Attach camera-space translation computed from predicted crop camera parameters."""
        return {
            "hand_pose": decode_dict["hand_pose"],
            "betas": decode_dict["betas"],
            "global_orient": decode_dict["global_orient"],
            "transl": self.compute_transl_full_cam(pred_cam, bbx_xys, K_fullimg),
        }

    def _get_corrected_left_gt_layer(self, device):
        """Return a frozen, checkpoint-neutral left MANO layer with fixed shapedirs."""
        cache_key = "_corrected_left_gt_layer_cache"
        mano_layer = self.__dict__.get(cache_key)
        if mano_layer is None:
            mano_layer = copy.deepcopy(self.mano_layer_left)
            # Match the conditional correction used by the official HOT3D/HaWoR
            # MANO loaders, while avoiding a double flip if assets are corrected
            # in a future installation.
            shapedir_difference = torch.sum(
                torch.abs(
                    self.mano_layer_left.th_shapedirs[:, 0, :]
                    - self.mano_layer_right.th_shapedirs[:, 0, :]
                )
            )
            if float(shapedir_difference.detach().cpu()) < 1.0:
                with torch.no_grad():
                    mano_layer.th_shapedirs[:, 0, :] *= -1
            mano_layer.requires_grad_(False)
            mano_layer.eval()
            # Bypass nn.Module.__setattr__: this inference-only target layer must
            # not add duplicate MANO tensors to checkpoints/state_dict.
            self.__dict__[cache_key] = mano_layer
        if mano_layer.th_shapedirs.device != torch.device(device):
            mano_layer.to(device=device)
        return mano_layer

    def mano_forward_corrected_left_gt(
        self,
        *,
        hand_pose,
        betas,
        global_orient,
        transl=None,
    ):
        """Decode left-hand GT with corrected shapedirs, preserving input parameters."""
        if hand_pose.ndim != 4 or hand_pose.shape[-2:] != (15, 3):
            if hand_pose.ndim != 3 or hand_pose.shape[-1] != 45:
                raise ValueError(
                    "Corrected left GT hand_pose must be (B,L,45) or (B,L,15,3), "
                    f"got {tuple(hand_pose.shape)}"
                )
        B, L = hand_pose.shape[:2]
        hand_pose = hand_pose.reshape(B, L, 45)
        if betas.shape != (B, L, 10):
            raise ValueError(f"Corrected left GT betas must be {(B, L, 10)}, got {tuple(betas.shape)}")
        if global_orient.shape != (B, L, 3):
            raise ValueError(
                f"Corrected left GT global_orient must be {(B, L, 3)}, "
                f"got {tuple(global_orient.shape)}"
            )
        if transl is None:
            transl = torch.zeros(B, L, 3, device=hand_pose.device, dtype=hand_pose.dtype)
        if transl.shape != (B, L, 3):
            raise ValueError(
                f"Corrected left GT transl must be {(B, L, 3)}, got {tuple(transl.shape)}"
            )

        mano_layer = self._get_corrected_left_gt_layer(hand_pose.device)
        pose_coeffs = torch.cat([global_orient, hand_pose], dim=-1).reshape(B * L, 48)
        output = mano_layer(pose_coeffs, betas.reshape(B * L, 10))
        joints = output.joints.reshape(B, L, -1, 3) + transl[:, :, None, :]
        verts = output.verts.reshape(B, L, -1, 3) + transl[:, :, None, :]
        return {"joints": joints, "verts": verts}

    def mano_forward(
        self,
        hand_pose=None,
        betas=None,
        global_orient=None,
        transl=None,
        pose=None,
        shape=None,
    ):
        """Run dual-hand MANO forward and return joints and vertices in the target frame."""
        if hand_pose is None:
            hand_pose = pose
        if betas is None:
            betas = shape
        if hand_pose is None or betas is None or global_orient is None:
            raise ValueError("MANO forward requires pose/shape/global_orient tensors.")

        B, L = hand_pose.shape[:2]
        if transl is None:
            transl = torch.zeros(B, L, 2, 3, device=hand_pose.device, dtype=hand_pose.dtype)

        joints_per_hand = []
        verts_per_hand = []
        mano_layers = [self.mano_layer_left, self.mano_layer_right]

        for hand_idx, mano_layer in enumerate(mano_layers):
            pose_coeffs = torch.cat(
                [global_orient[:, :, hand_idx], hand_pose[:, :, hand_idx]], dim=-1
            ).reshape(B * L, 48)
            betas_hand = betas[:, :, hand_idx].reshape(B * L, 10)
            transl_hand = transl[:, :, hand_idx].reshape(B * L, 3)

            mano_output = mano_layer(pose_coeffs, betas_hand)
            joints = mano_output.joints.reshape(B, L, -1, 3) + transl_hand.reshape(B, L, 1, 3)
            verts = mano_output.verts.reshape(B, L, -1, 3) + transl_hand.reshape(B, L, 1, 3)

            joints_per_hand.append(joints)
            verts_per_hand.append(verts)

        return {
            "joints": torch.stack(joints_per_hand, dim=2),
            "verts": torch.stack(verts_per_hand, dim=2),
        }
