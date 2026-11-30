"""
来自GVHMR的utils函数

"""
import torch

def compute_bbox_info_bedlam(bbx_xys, K_fullimg):
    """impl as in BEDLAM
    Args:
        bbx_xys: ((B), N, 3), in pixel space described by K_fullimg
        K_fullimg: ((B), (N), 3, 3)
    Returns:
        bbox_info: ((B), N, 3)
    """
    target_batch_shape = bbx_xys.shape[:-1]
    current_batch_ndim = K_fullimg.ndim - 2
    target_batch_ndim = len(target_batch_shape)

    if current_batch_ndim > target_batch_ndim:
        raise ValueError(
            f"Unexpected K_fullimg shape {tuple(K_fullimg.shape)} for bbx_xys {tuple(bbx_xys.shape)}"
        )

    while current_batch_ndim < target_batch_ndim:
        K_fullimg = K_fullimg.unsqueeze(-3)
        current_batch_ndim += 1

    K_fullimg = K_fullimg.expand(*target_batch_shape, 3, 3)
    fl = K_fullimg[..., 0, 0].unsqueeze(-1)
    icx = K_fullimg[..., 0, 2]
    icy = K_fullimg[..., 1, 2]

    cx, cy, b = bbx_xys[..., 0], bbx_xys[..., 1], bbx_xys[..., 2]
    bbox_info = torch.stack([cx - icx, cy - icy, b], dim=-1)
    bbox_info = bbox_info / fl
    return bbox_info
