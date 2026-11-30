"""Cache native HaMeR 2D from the exact frontend tokens and crop boxes."""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

from script.precompute_hamer_kp2d import decode_keypoints, load_decoder
from script.eval_metrics.hamer_cached_crops import DEFAULT_HAMER_ROOT


@lru_cache(maxsize=1)
def decoder(checkpoint: str):
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Native HaMeR 2D needs the frontend checkpoint: {path}")
    return load_decoder(path, DEFAULT_HAMER_ROOT, torch.device("cpu"))


def native_kp2d(sample, frontend, frontend_path: Path, length: int) -> torch.Tensor:
    # A different detector/crop can produce different tokens. Dataset-level
    # YOLO caches must not be paired with this frontend merely by sequence ID.
    bbox = torch.as_tensor(sample["bbx_xys"]).float()[:length].contiguous()
    stat = frontend_path.stat()
    identity = {
        "schema": "hamer_native_full_image_pixels_v1",
        "frontend": str(frontend_path.resolve()),
        "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "bbox_sha256": hashlib.sha256(bbox.numpy().tobytes()).hexdigest(),
        "length": length,
    }
    cache = frontend_path.with_suffix(".native_kp2d.pt")
    if cache.is_file():
        payload = torch.load(cache, map_location="cpu", weights_only=False)
        if payload.get("identity") == identity:
            value = payload["kp2d"]
            if tuple(value.shape) == (length, 2, 21, 3):
                return value
    model, cfg = decoder(str(frontend["checkpoint"]))
    # Older shared-detector frontends used crop rescale=2 by default.
    value = decode_keypoints(
        torch.as_tensor(frontend["f_imgseq"]).float()[:length], bbox,
        torch.as_tensor(frontend["has_f_imgseq_mask"]).bool()[:length], model,
        rescale_factor=float(frontend.get("rescale_factor", 2.0)),
        bbox_shape=cfg.MODEL.get("BBOX_SHAPE"), batch_size=256,
        device=torch.device("cpu"),
    )
    temporary = cache.with_name(f".{cache.name}.tmp.{os.getpid()}")
    try:
        torch.save({"identity": identity, "kp2d": value}, temporary)
        os.replace(temporary, cache)
    finally:
        temporary.unlink(missing_ok=True)
    return value
