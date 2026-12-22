"""Zero-copy adapter for Xperience Semantic V6 (`xperience_semantic_v6_20261212`).

Replaces the raw stride-10 sliding windows of `text120_ego_xperience` with the
re-labeled semantic action segments (`candidates_le120.jsonl`) whose start frame
aligns cleanly (0..10 frame lead-in) to a valid cached native-depth frame scene
in `SlidingSceneStore`, and attaches the corresponding v6 English caption and
precomputed T5-3B embedding (`features.jsonl` -> `captions_t5.npy`).
"""
from __future__ import annotations

import json
import os
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dataset.runtime.sliding_window import SlidingWindow


class XperienceSemanticV6Bank:
    def __init__(
        self,
        directory: str | Path,
        dataset: Any,
        *,
        max_leadin_frames: int = 10,
        min_window_frames: int = 16,
        max_open_npy: int = 16,
    ) -> None:
        raw_dir = Path(directory).expanduser()
        self.release_dir = raw_dir.resolve()
        # `features.jsonl` paths (e.g. "batches/b001/captions_t5.npy") are relative to the root
        # directory containing `current` / `batches` / `releases`.
        self.root_dir = (
            raw_dir.parent.resolve()
            if (raw_dir.name == "current" and (raw_dir.parent / "batches").is_dir())
            else (self.release_dir.parent.parent if self.release_dir.parent.name == "releases" else self.release_dir)
        )
        self.max_open_npy = max(1, int(max_open_npy))

        feat_map: dict[str, tuple[str, int]] = {}
        with open(self.release_dir / "features.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                feat_map[str(row["id"])] = (str(row["feature"]), int(row["row"]))

        stem_to_idx: dict[str, int] = {}
        for i, p in enumerate(dataset.files):
            st = Path(p).stem
            stem_to_idx[st] = i
            if st.startswith("seq_") and st[4:].isdigit():
                stem_to_idx[f"seq_{int(st[4:])}"] = i
        scene_store = getattr(dataset, "frame_scene_store", None)
        win_max = int(getattr(dataset, "window_size", 120))

        new_windows: list[SlidingWindow] = []
        entries: list[tuple[str, str, int]] = []  # (caption, rel_npy_path, row_idx)
        seen_keys: set[tuple[int, int, int]] = set()
        total_rows = 0
        exact_matches = 0

        with open(self.release_dir / "candidates_le120.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                total_rows += 1
                rec = json.loads(line)
                seg_id = str(rec["id"])
                feat_info = feat_map.get(seg_id)
                if feat_info is None:
                    continue
                file_idx = stem_to_idx.get(str(rec["source_id"]))
                if file_idx is None:
                    continue
                src_len = int(dataset.source_lengths[file_idx])
                fs = int(rec["frame_start"])
                fe = min(src_len, int(rec["frame_end_exclusive"]))
                if fs < 0 or fe <= fs:
                    continue

                if scene_store is not None:
                    entry_scene, offset = scene_store.bound[file_idx]
                    if entry_scene is None:
                        continue
                    pos = bisect_right(entry_scene.starts, offset + fs) - 1
                    if pos < 0:
                        continue
                    s_global = int(entry_scene.starts[pos])
                    s_local = s_global - offset
                    leadin = fs - s_local
                    if leadin < 0 or leadin > max_leadin_frames:
                        continue
                    if scene_store.rejection(file_idx, s_local) is not None:
                        continue
                else:
                    s_local = fs
                    leadin = 0

                e_local = min(fe, s_local + win_max)
                if e_local - s_local < min_window_frames:
                    continue
                uniq_key = (file_idx, s_local, e_local)
                if uniq_key in seen_keys:
                    continue
                seen_keys.add(uniq_key)
                if leadin == 0:
                    exact_matches += 1
                new_windows.append(
                    SlidingWindow(
                        file_index=file_idx,
                        start=s_local,
                        end=e_local,
                        source_length=src_len,
                    )
                )
                entries.append((str(rec["text"]).strip(), feat_info[0], feat_info[1]))

        if not new_windows:
            raise RuntimeError(
                f"XperienceSemanticV6Bank matched 0 windows from {self.release_dir}"
            )

        dataset.windows = new_windows
        dataset._cached_sequence_lengths = [w.end - w.start for w in new_windows]
        self.entries = entries
        self._npy_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._pid = os.getpid()
        if os.environ.get("RANK", "0") == "0":
            print(
                f"[xperience-v6] loaded {len(new_windows)}/{total_rows} segments "
                f"(exact_start={exact_matches}, release={self.release_dir.name})",
                flush=True,
            )

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_npy_cache": OrderedDict(), "_pid": None}

    def _get_npy(self, rel_path: str) -> np.ndarray:
        pid = os.getpid()
        if self._pid != pid:
            self._npy_cache.clear()
            self._pid = pid
        arr = self._npy_cache.get(rel_path)
        if arr is not None:
            self._npy_cache.move_to_end(rel_path)
            return arr
        while len(self._npy_cache) >= self.max_open_npy:
            self._npy_cache.popitem(last=False)
        full_path = self.root_dir / rel_path
        arr = np.load(full_path, mmap_mode="r", allow_pickle=False)
        self._npy_cache[rel_path] = arr
        return arr

    def attach(self, sample: dict[str, Any], index: int) -> None:
        # Preserve text_stripped_prob (e.g. 0.5): if base dataset stripped text, keep stripped.
        has_text = bool(sample.get("has_text", True))
        caption, rel_npy, row_idx = self.entries[int(index)]
        if has_text and caption:
            arr = self._get_npy(rel_npy)
            sample["caption"] = caption
            sample["text_embed"] = torch.from_numpy(np.array(arr[row_idx], dtype=np.float32, copy=True))
            sample["has_text"] = True
            sample.setdefault("mask", {})["has_text"] = True
            sample["text_options"] = [caption]
            sample["text_option_index"] = 0
        else:
            sample["caption"] = ""
            if torch.is_tensor(sample.get("text_embed")):
                sample["text_embed"] = torch.zeros_like(sample["text_embed"])
            sample["has_text"] = False
            sample.setdefault("mask", {})["has_text"] = False
        for k in ("coord_xyz", "coord_xyz_mask", "target_token_span_mask", "target_bbox", "target_bbox_mask"):
            sample.pop(k, None)
        sample["has_coord"] = False
        sample["coord_ratio"] = torch.zeros(1, 2)
        sample["coord_mask"] = torch.zeros(1, dtype=torch.bool)
        sample.setdefault("mask", {})["has_coord"] = False
