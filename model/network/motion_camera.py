"""Projective camera conditioning for one motion token per frame.

Uses the camera blocks of PRoPE, with temporal RoPE on separate channels.
The existing camera conditions are Ci->C0; attention needs the inverse.
"""

import torch

from model.utils.rotation_conversions import rotation_6d_to_matrix


def build_motion_camera_projection(rotation_6d, translation, intrinsics, image_hw):
    """Return P, inverse(P), geometry validity; never infer image size from K."""
    batch, frames, _ = rotation_6d.shape
    if rotation_6d.shape != (batch, frames, 6) or translation.shape != (batch, frames, 3):
        raise ValueError("Motion camera expects rotation (B,T,6), translation (B,T,3)")
    with torch.autocast(device_type=rotation_6d.device.type, enabled=False):
        r6 = rotation_6d.float()
        t = translation.float()
        K = intrinsics.to(device=r6.device, dtype=torch.float32)
        hw = torch.as_tensor(image_hw, device=r6.device, dtype=torch.float32)
        if K.shape == (batch, 3, 3):
            K = K[:, None].expand(batch, frames, 3, 3)
        if hw.shape == (2,) and batch == 1:
            hw = hw[None]
        if hw.shape == (batch, 2):
            hw = hw[:, None].expand(batch, frames, 2)
        if K.shape != (batch, frames, 3, 3) or hw.shape != (batch, frames, 2):
            raise ValueError("Motion camera expects K (B,[T,]3,3), image_hw (B,[T,]2)")
        valid = (torch.isfinite(r6).all(-1) & torch.isfinite(t).all(-1)
                 & torch.isfinite(K).all(dim=(-1, -2))
                 & torch.isfinite(hw).all(-1) & (hw > 0).all(-1))
        # Reject degenerate 6D rotations before Gram-Schmidt normalization.
        safe_r6 = torch.nan_to_num(r6, nan=0., posinf=0., neginf=0.)
        valid = valid & (safe_r6[..., :3].norm(dim=-1) > 1e-6)
        valid = valid & (torch.linalg.cross(safe_r6[..., :3], safe_r6[..., 3:]).norm(dim=-1) > 1e-6)
        eye3 = torch.eye(3, device=r6.device)
        safe_K = torch.where(valid[..., None, None], K, eye3)
        safe_hw = torch.where(valid[..., None], hw, torch.ones_like(hw))
        normalized = safe_K.clone()
        normalized[..., 0, :] /= safe_hw[..., 1, None]
        normalized[..., 1, :] /= safe_hw[..., 0, None]
        normalized[..., 0, 2] -= 0.5
        normalized[..., 1, 2] -= 0.5
        inv_K, info = torch.linalg.inv_ex(normalized)
        valid = valid & (info == 0) & torch.isfinite(inv_K).all(dim=(-1, -2))
        normalized = torch.where(valid[..., None, None], normalized, eye3)
        inv_K = torch.where(valid[..., None, None], inv_K, eye3)
        rotation = rotation_6d_to_matrix(safe_r6)
        rotation = torch.where(valid[..., None, None], rotation, eye3)
        t = torch.where(valid[..., None], t, torch.zeros_like(t))
        eye4 = torch.eye(4, device=r6.device).expand(batch, frames, 4, 4)
        ci_to_c0 = eye4.clone()
        ci_to_c0[..., :3, :3] = rotation
        ci_to_c0[..., :3, 3] = t
        c0_to_ci = eye4.clone()
        c0_to_ci[..., :3, :3] = rotation.transpose(-1, -2)
        c0_to_ci[..., :3, 3] = -(rotation.transpose(-1, -2) @ t[..., None]).squeeze(-1)
        lift_K, lift_inv_K = eye4.clone(), eye4.clone()
        lift_K[..., :3, :3] = normalized
        lift_inv_K[..., :3, :3] = inv_K
        projection = lift_K @ c0_to_ci
        inverse = ci_to_c0 @ lift_inv_K
        return (torch.where(valid[..., None, None], projection, eye4),
                torch.where(valid[..., None, None], inverse, eye4), valid)


def apply_camera_matrix(features, matrix):
    """Apply a per-frame 4x4 matrix to each four-channel feature group."""
    grouped = features.reshape(*features.shape[:-1], -1, 4)
    return torch.einsum("btij,bhtgj->bhtgi", matrix, grouped).flatten(-2)
