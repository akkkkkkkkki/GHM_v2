"""Read the full-image dimensions used by K_fullimg, without decoding RGB."""

import torch


def camera_image_hw(sample, fallback=None, depth_hw=None):
    """Return [height,width]; explicit metadata wins over cached image shape."""
    for container in (sample, sample.get("meta", {})):
        if not isinstance(container, dict):
            continue
        for hkey, wkey in (("image_height", "image_width"), ("img_height", "img_width")):
            if hkey in container and wkey in container:
                return torch.tensor([float(container[hkey]), float(container[wkey])])
    if "camera_image_hw" in sample:
        value = torch.as_tensor(sample["camera_image_hw"], dtype=torch.float32)
        if value.shape == (2,) and torch.isfinite(value).all() and (value > 0).all():
            return value
    if fallback is not None:
        return torch.tensor(fallback, dtype=torch.float32)
    image = sample.get("first_img")
    if torch.is_tensor(image) and image.ndim == 3 and image.shape[-1] == 3:
        return torch.tensor(image.shape[:2], dtype=torch.float32)
    # Some materialized EgoDex windows omit RGB but preserve a resized depth
    # map and its K_depth. Recover the exact resize scale only when both rows
    # of K are proportional (a crop/shift must not be mistaken for resizing).
    if depth_hw is None and torch.is_tensor(sample.get("xyzmap")):
        depth_hw = sample["xyzmap"].shape[:2]
    if depth_hw is not None and "K_fullimg" in sample and "K_depth" in sample:
        full = torch.as_tensor(sample["K_fullimg"], dtype=torch.float32)
        depth = torch.as_tensor(sample["K_depth"], dtype=torch.float32)
        if full.shape == (3, 3) and depth.shape == (3, 3):
            scale = full.diagonal()[:2] / depth.diagonal()[:2]
            if (torch.isfinite(scale).all() and (scale > 0).all()
                    and torch.allclose(full[:2], depth[:2] * scale[:, None], atol=1e-3, rtol=1e-5)):
                return torch.tensor(depth_hw, dtype=torch.float32) * scale.flip(0)
    # Unknown size disables camera geometry rather than assuming cx=W/2.
    return torch.zeros(2, dtype=torch.float32)
