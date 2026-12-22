"""Auxiliary supervision for the text-conditioned scene map, never a model input."""
import torch
from torch.nn import functional as F


def object_location_loss(inputs, output, patch_size=14):
    logits = output['scene_contact_logits'].float().mean(-1)
    b, n = logits.shape
    h, w = inputs['scene_spatial_size']
    rows, cols = h // patch_size, w // patch_size
    if rows * cols != n:
        raise ValueError(f'Scene grid mismatch {rows} x {cols} vs {n}')
    with torch.no_grad():
        uv = inputs['object_uv_label'].to(logits).detach()
        valid = ((uv >= 0) & (uv <= 1)).all(-1)
        uv = torch.where(valid[..., None], uv, torch.zeros_like(uv))
        # The unpadded view occupies the top-left of a collated image.
        hw = inputs.get('scene_valid_hw')
        scale = (hw.to(logits).flip(-1) / patch_size if hw is not None
                 else logits.new_tensor([[cols, rows]]))
        y, x = torch.meshgrid(torch.arange(rows, device=logits.device),
                              torch.arange(cols, device=logits.device), indexing='ij')
        grid = torch.stack((x, y), -1).reshape(1, n, 1, 2).float() + 0.5
        delta = grid - (uv * scale[:, None, :])[:, None, :, :]
        # One patch standard deviation. All available object centers are positives.
        target = ((-0.5 * delta.square().sum(-1)).exp() * valid[:, None, :]).amax(-1)
        mask = output['scene_patch_valid'].bool()
        active = valid.any(-1) & inputs['has_text_sample'].reshape(b).bool()
        active = active & inputs['has_scene_sample'].reshape(b).bool()
        mask = mask & active[:, None]
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    loss = (raw * (1 + 8 * target) * mask).sum() / mask.sum().clamp_min(1)
    return loss, mask.any(-1).float().mean()

