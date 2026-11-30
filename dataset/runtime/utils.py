
"""
from gvhmr
"""
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
import numpy as np

def get_R_c2gv(R_w2c, axis_gravity_in_w=[0, 0, -1]):
    """
    Args:
        R_w2c: (*, 3, 3)
    Returns:
        R_c2gv: (*, 3, 3)
    """
    if isinstance(axis_gravity_in_w, list):
        axis_gravity_in_w = torch.tensor(axis_gravity_in_w).float()  # gravity direction in world coord
    axis_z_in_c = torch.tensor([0, 0, 1]).float()

    # get gv-coord axes in in c-coord
    axis_y_of_gv = R_w2c @ axis_gravity_in_w  # (*, 3)
    axis_x_of_gv = axis_y_of_gv.cross(axis_z_in_c.expand_as(axis_y_of_gv), dim=-1)
    # normalize
    axis_x_of_gv_norm = axis_x_of_gv.norm(dim=-1, keepdim=True)
    axis_x_of_gv = axis_x_of_gv / (axis_x_of_gv_norm + 1e-5)
    axis_x_of_gv[axis_x_of_gv_norm.squeeze(-1) < 1e-5] = torch.tensor([1.0, 0.0, 0.0])  # use cam x-axis as axis_x_of_gv
    axis_z_of_gv = axis_x_of_gv.cross(axis_y_of_gv, dim=-1)

    R_gv2c = torch.stack([axis_x_of_gv, axis_y_of_gv, axis_z_of_gv], dim=-1)  # (*, 3, 3)
    R_c2gv = R_gv2c.transpose(-1, -2)  # (*, 3, 3)
    return R_c2gv


def get_c_rootparam(global_orient, transl, T_w2c, offset):
    """
    Args:
        global_orient: torch.tensor, (F, 3)
        transl: torch.tensor, (F, 3)
        T_w2c: torch.tensor, (*, 4, 4)
        offset: torch.tensor, (3,)
    Returns:
        R_c: torch.tensor, (F, 3)
        t_c: torch.tensor, (F, 3)
    """
    assert global_orient.shape == transl.shape and len(global_orient.shape) == 2
    R_w = axis_angle_to_matrix(global_orient)  # (F, 3, 3)
    t_w = transl  # (F, 3)

    R_w2c = T_w2c[..., :3, :3]  # (*, 3, 3)
    t_w2c = T_w2c[..., :3, 3]  # (*, 3)
    if len(R_w2c.shape) == 2:
        R_w2c = R_w2c[None].expand(R_w.size(0), -1, -1)  # (F, 3, 3)
        t_w2c = t_w2c[None].expand(t_w.size(0), -1)

    R_c = matrix_to_axis_angle(R_w2c @ R_w)  # (F, 3)
    t_c = torch.einsum("fij,fj->fi", R_w2c, t_w + offset) + t_w2c - offset  # (F, 3)
    return R_c, t_c


"""
from genmo
"""

def compute_cam_angvel(R_w2c, padding_last=True):
    """
    R_w2c : (F, 3, 3)
    这个函数不是在求传统意义的 角速度ω 向量，而是在计算相机姿态的帧间增量并用 6D 旋转形式表示
    """
    # R @ R0 = R1, so R = R1 @ R0^T
    cam_angvel = matrix_to_rotation_6d(
        R_w2c[1:] @ R_w2c[:-1].transpose(-1, -2)
    )  # (F-1, 6)
    # cam_angvel = (cam_angvel - torch.tensor([[1, 0, 0, 0, 1, 0]])) * FPS
    assert padding_last
    cam_angvel = torch.cat([cam_angvel, cam_angvel[-1:]], dim=0)  # (F, 6)
    return cam_angvel.float()


def compute_cam_tvel(t_w2c, padding_last=True):
    """
    t_w2c : (F, 3)
    """
    cam_tvel = t_w2c[1:] - t_w2c[:-1]
    assert padding_last
    cam_tvel = torch.cat([cam_tvel, cam_tvel[-1:]], dim=0)  # (F, 3)
    return cam_tvel.float()

def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """
    Converts rotation matrices to 6D rotation representation by Zhou et al. [1]
    by dropping the last row. Note that 6D representation is not unique.
    Args:
        matrix: batch of rotation matrices of size (*, 3, 3)

    Returns:
        6D rotation representation, of size (*, 6)

    [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., & Li, H.
    On the Continuity of Rotation Representations in Neural Networks.
    IEEE Conference on Computer Vision and Pattern Recognition, 2019.
    Retrieved from http://arxiv.org/abs/1812.07035
    """
    return matrix[..., :2, :].clone().reshape(*matrix.size()[:-2], 6)

def as_identity(R):
    is_I = matrix_to_axis_angle(R).norm(dim=-1) < 1e-5
    R[is_I] = torch.eye(3)[None].expand(is_I.sum(), -1, -1).to(R)
    return R

def normalize_T_w2c(T_w2c):
    if T_w2c.ndim == 2:
        T_w2c = T_w2c[None]
    L = T_w2c.shape[0]
    device = T_w2c.device
    norm_T_c2w = torch.eye(4)[None].repeat(L, 1, 1).to(device)

    T_c2w = T_w2c.inverse()
    R_c2w = as_identity(T_c2w[:, :3, :3])
    t_c2w = T_c2w[:, :3, 3]

    # align the first frame
    R0_c2w = R_c2w[:1]
    t0_c2w = t_c2w[:1]
    norm_R_c2w = R0_c2w.mT @ R_c2w
    norm_t_c2w = (R0_c2w.mT @ (t_c2w - t0_c2w)[..., None])[..., 0]
    norm_T_c2w[:, :3, :3] = norm_R_c2w
    norm_T_c2w[:, :3, 3] = norm_t_c2w
    norm_T_w2c = norm_T_c2w.inverse()
    norm_T_w2c[:, :3, :3] = as_identity(norm_T_w2c[:, :3, :3])
    norm_T_w2c[:, 3, :3] = 0

    return norm_T_w2c

def get_valid_mask(max_len, valid_len, device="cpu"):
    mask = torch.zeros(max_len, dtype=torch.bool).to(device)
    mask[:valid_len] = True
    return mask

"""
me
"""
def invert_se3_batch(T):
    R = T[:, :3, :3]                   # (B,3,3)
    t = T[:, :3, 3]                    # (B,3)
    R_inv = R.transpose(1, 2)          # (B,3,3)
    t_inv = - torch.bmm(R_inv, t.unsqueeze(-1)).squeeze(-1)  # (B,3)
    T_inv = torch.eye(4, dtype=T.dtype, device=T.device).unsqueeze(0).repeat(T.size(0), 1, 1)
    T_inv[:, :3, :3] = R_inv
    T_inv[:, :3, 3] = t_inv
    return T_inv

def depth2xyz(depth, K_fullimg, is_minimeter=False):
    """
    agrg:
        depth: tensor (H, W) 不确定是什么单位
        K_fullimg: tensor (3,3) 的mat

    RETURN: 
        xyz_map: tensor (H, W, 3)
        mask:    tensor (H, W)
    TODO: 是否需要在这里取近景
    """

    depth = depth.to(torch.float32)

    if is_minimeter:
        depth = depth / 1000.0

    # 1. 有效深度 mask
    mask = (depth > 0) & (depth < 5.0)  # (L,H,W)

    # 2. 像素坐标网格 (注意 device 一致)
    h, w = depth.shape
    device = depth.device
    ys = torch.arange(h, device=device)
    xs = torch.arange(w, device=device)
    v, u = torch.meshgrid(ys, xs, indexing="ij")  # (H,W)
    v = v.expand(-1, -1)  # (H,W)
    u = u.expand(-1, -1)  # (H,W)

    # 3. 相机内参（假设单相机，K_fullimg: (3,3)）
    cx = K_fullimg[0, 2].to(device).float()
    cy = K_fullimg[1, 2].to(device).float()
    fx = K_fullimg[0, 0].to(device).float()
    fy = K_fullimg[1, 1].to(device).float()

    # 4. 反投影到相机坐标系
    z = depth  # (H,W)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    xyz_map = torch.stack((x, y, z), dim=-1)  # (H,W,3)
    # 可选：把无效深度的位置置零
    xyz_map[~mask] = 0.0

    return xyz_map, mask