"""T4: remove language semantics without resampling any conditioning mask."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

SCHEMA = "genhand-geometry-only-t5-v1"
COORD_PATTERN = re.compile(r"<\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*>")


def geometry_only_caption(caption: str) -> str:
    """Retain ordered numeric coordinates; no nouns, verbs, or hand labels."""
    return " ".join(
        f"<{float(m.group(1)):.4f},{float(m.group(2)):.4f}>"
        for m in COORD_PATTERN.finditer(caption)
    )


@lru_cache(maxsize=2)
def load_geometry_cache(root: str):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") != SCHEMA or not manifest.get("complete"):
        raise RuntimeError(f"Incomplete/incompatible T4 cache: {root}")
    texts = json.loads((root / "texts.json").read_text())
    rows = np.load(root / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    if rows.shape != (len(texts), 77, 1024):
        raise RuntimeError(f"Invalid T4 cache shape: {rows.shape}")
    return {text: i for i, text in enumerate(texts)}, rows


def geometry_only_text_embedding(batch: dict, cache_root: str) -> torch.Tensor:
    original = batch["encoded_text"]
    result = torch.zeros_like(original)
    active = batch["has_coord_sample"].reshape(original.shape[0], -1).any(dim=1)
    if not bool(active.any()):
        return result
    lookup, rows = load_geometry_cache(str(cache_root))
    captions = batch.get("caption", [])
    if isinstance(captions, str):
        captions = [captions]
    for index in active.nonzero(as_tuple=False).flatten().tolist():
        text = geometry_only_caption(captions[index])
        if not text or text not in lookup:
            raise RuntimeError(f"Missing geometry-only T5 row for {text!r}; rebuild the T4 cache")
        row = torch.from_numpy(np.array(rows[lookup[text]], copy=True))
        if tuple(row.shape) != tuple(original.shape[1:]):
            raise RuntimeError("T4 requires the original 77 x 1024 T5 representation")
        result[index] = row.to(device=original.device, dtype=original.dtype)
    return result
