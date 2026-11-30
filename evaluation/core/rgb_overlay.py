"""Opt-in, sparse RGB repairs shared by evaluation readers and cache keys.

Layout: ROOT/<dataset>/<split>/seq_N/000094.png. Source datasets are never
modified. No files for a sequence means no cache-identity change for it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

RGB_OVERLAY_ENV = "GEN_HAND_EVAL_RGB_OVERLAY_ROOT"


def configure_rgb_overlay(root: Path | None) -> Path | None:
    value = root if root is not None else os.environ.get(RGB_OVERLAY_ENV)
    if not value:
        return None
    resolved = Path(value).expanduser().resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(f"RGB overlay root does not exist: {resolved}")
    os.environ[RGB_OVERLAY_ENV] = str(resolved)
    return resolved


def sequence_overlay_files(dataset: str, split: str, seq: str) -> dict[str, Path]:
    value = os.environ.get(RGB_OVERLAY_ENV)
    if not value:
        return {}
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"RGB overlay root does not exist: {root}")
    dataset = {"hot3dclip": "hot3d", "oakink2clip_validall": "oakink2clip"}.get(
        dataset, dataset
    )
    seq = str(seq).removeprefix("seq_")
    if (
        not re.fullmatch(r"[a-zA-Z0-9_]+", dataset)
        or split not in {"train", "val", "test"}
        or not seq.isdigit()
    ):
        raise ValueError(f"Invalid RGB overlay sequence: {dataset}/{split}/{seq}")
    directory = root / dataset / split / f"seq_{seq}"
    files = {}
    for path in sorted(directory.glob("*.png")):
        if not re.fullmatch(r"[0-9]{6}\.png", path.name):
            raise ValueError(f"Expected a six-digit frame filename: {path}")
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"RGB overlay frame is empty or not a file: {path}")
        files[path.name] = path
    return files


def _files_signature(files: dict[str, Path]) -> str | None:
    if not files:
        return None
    rows = []
    for name, path in files.items():
        stat = path.stat()
        rows.append((name, str(path), stat.st_size, stat.st_mtime_ns))
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def sequence_overlay_signature(dataset: str, split: str, seq: str) -> str | None:
    return _files_signature(sequence_overlay_files(dataset, split, seq))


def apply_rgb_overlay(sample: dict[str, Any]) -> None:
    if not os.environ.get(RGB_OVERLAY_ENV):
        return
    meta = sample.get("meta")
    if not isinstance(meta, dict) or not sample.get("sample_path"):
        return
    path = Path(str(sample["sample_path"]))
    match = re.match(r"^seq_([0-9]+)(?:_|$)", path.stem)
    if match is None or path.parent.name not in {"train", "val", "test"}:
        return
    files = sequence_overlay_files(path.parent.parent.name, path.parent.name, match[1])
    if not files:
        return
    paths = meta.get("img_paths")
    if paths is None:
        raise KeyError(f"Cannot apply RGB overlay without resolved image paths: {path}")
    # Match original frame names, not list offsets: fixed-length windows retain
    # their base-sequence frame numbers.
    meta["img_paths"] = [str(files.get(Path(str(raw)).name, raw)) for raw in paths]
    meta["rgb_overlay_signature"] = _files_signature(files)
    meta["rgb_overlay_frames"] = sum(Path(str(raw)).name in files for raw in paths)
