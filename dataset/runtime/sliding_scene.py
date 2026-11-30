"""Offline window-first RGB/XYZ conditioning and deterministic sampling exclusions.

The delivered depth caches are immutable. Compact indices are derived from their
audited manifests; no raw dataset, DA3 model or standalone-reader imports are used.
Known invalid/outlier/missing scenes are removed BEFORE a sampler sees the dataset.
Unexpected corruption after construction fails loudly, never substitutes a sample
independently on each DDP rank.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re

import h5py
import numpy as np
import torch


PACKAGE = re.compile(r"^seq_(\d+)(?:_w\d+_s(\d+)_e\d+)?\.(?:h5|pt)$")
SCHEMAS = {
    "xp": "xperience_native_frame_scene_v1",
    "hoi4d": "genhand_hoi4d_native_frame_scene_v1",
    "da3": "genhand_da3_frame_scene_v1",
}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _jsonl(path, expected_sha256=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for line in stream:
            digest.update(line)
            if line.strip():
                yield json.loads(line)
    if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
        raise ValueError(f"Scene index checksum mismatch: {path}")


def _under(root, relative):
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"Unsafe scene-cache path: {relative}")
    return path


def _opencv_intrinsics_compatible(value) -> bool:
    """Whether K matches every absolute-pixel consumer in this pipeline."""
    try:
        K = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(
        K.shape == (3, 3)
        and np.isfinite(K).all()
        and K[0, 0] > 0
        and K[1, 1] > 0
        and np.allclose(K[2], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-5)
        and np.allclose([K[0, 1], K[1, 0]], 0.0, rtol=0.0, atol=1e-5)
    )


@dataclass(frozen=True)
class SceneSequence:
    relative: str
    starts: tuple[int, ...]
    rows: tuple[int, ...]
    frame_ids: tuple[int, ...] | None
    excluded: frozenset[int]
    identity: str
    depth_outliers: frozenset[int] = frozenset()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _xp_depth_outliers(root):
    """Load the audited >100 m scene list without touching cached arrays."""
    complete = _json(root / "COMPLETE.json")
    summary_path = root / "reports/depth_over_100m_summary.json"
    summary = _json(summary_path)
    if (
        summary.get("schema_version") != "xperience_depth_outlier_exclusions_v1"
        or str(summary.get("status", "")).lower() != "complete"
        or float(summary.get("threshold_m", -1)) != 100.0
        or summary.get("source_complete_sha256") != _sha256(root / "COMPLETE.json")
        or summary.get("source_episodes_sha256")
        != _sha256(root / "manifests/episodes.train.jsonl")
        or summary.get("source_actions_sha256")
        != _sha256(root / "manifests/actions.train.jsonl")
    ):
        raise ValueError("XP >100 m depth exclusion summary is incompatible")
    report_path = _under(root, summary["report_relpath"])
    excluded = {}
    total = 0
    for row in _jsonl(report_path, summary["report_sha256"]):
        key = (str(row["uuid"]), str(row["episode"]))
        frames = {int(frame) for frame in row["source_frame_ids"]}
        lengths = {
            len(row[name])
            for name in (
                "source_frame_ids",
                "row_indices",
                "pixel_counts_over_threshold",
                "max_depth_m",
            )
        }
        if (
            not frames
            or len(frames) != len(row["source_frame_ids"])
            or lengths != {len(frames)}
            or any(int(count) <= 0 for count in row["pixel_counts_over_threshold"])
            or any(float(value) <= 100.0 for value in row["max_depth_m"])
            or key in excluded
        ):
            raise ValueError("Invalid or duplicate XP >100 m exclusion row")
        excluded[key] = frames
        total += len(frames)
    if (
        total != int(summary["outlier_scenes"])
        or len(excluded) != int(summary["affected_episodes"])
        or int(summary["episodes_scanned"]) != int(complete["counts"]["episodes"])
        or int(summary["scenes_scanned"]) != int(complete["counts"]["frames"])
        or summary.get("limit_episodes") is not None
    ):
        raise ValueError("XP >100 m depth exclusion counts disagree")
    return excluded


@lru_cache(maxsize=8)
def _scene_index(root_text: str, backend: str):
    """One small index per cache per process, shared by text/recon datasets."""
    root = Path(root_text)
    complete = _json(root / "COMPLETE.json")
    if str(complete.get("status", "")).lower() not in {
        "complete", "complete_with_approved_exclusion",
    }:
        raise ValueError(f"Scene cache has not passed delivery: {root}")
    index = {}
    if backend == "xp":
        invalid = {
            (r["uuid"], r["episode"]): set(r["source_frame_ids"])
            for r in _jsonl(root / "reports/invalid_scenes.jsonl")
        }
        if sum(len(frames) for frames in invalid.values()) != complete["invalid_scenes"]:
            raise ValueError("XP invalid-scene report disagrees with delivery")
        depth_outliers = _xp_depth_outliers(root)
        for r in _jsonl(root / "manifests/actions.train.jsonl",
                        complete["hashes"]["manifests/actions.train.jsonl"]):
            if r["split"] != "train":
                raise ValueError("XP manifest contains a non-training action")
            starts = tuple(r["window_starts"])
            frames = tuple(r["source_frame_ids"])
            if not len(starts) == len(frames) == len(r["row_indices"]):
                raise ValueError("XP frame index lengths disagree")
            bad = invalid.get((r["uuid"], r["episode"]), set())
            implausible = depth_outliers.get((r["uuid"], r["episode"]), set())
            key = Path(r["source_main_relpath"]).name
            entry = SceneSequence(
                r["episode_h5_relpath"], starts, tuple(r["row_indices"]), frames,
                frozenset(s for s, frame in zip(starts, frames) if frame in bad),
                str(r["join_key"]),
                frozenset(
                    s for s, frame in zip(starts, frames) if frame in implausible
                ),
            )
            if key in index:
                raise ValueError(f"Duplicate XP package: {key}")
            index[key] = entry
    elif backend == "hoi4d":
        inventory = _json(root / "inventory.json")
        manifest = inventory["manifests"]["requests"]
        request_path = _under(root, manifest["path"])
        raw = request_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
            raise ValueError("HOI4D request manifest checksum mismatch")
        bad = {(int(r["base_seq_id"]), int(r["source_relative_start"]))
               for r in _json(root / "gt_diagnostic_outliers.json")}
        grouped = {}
        for r in json.loads(raw)["requests"]:
            grouped.setdefault(int(r["base_seq_id"]), []).append(r)
        for seq, requests in grouped.items():
            requests.sort(key=lambda r: r["source_relative_start"])
            index[("hoi4d", seq)] = SceneSequence(
                requests[0]["output_file"],
                tuple(r["source_relative_start"] for r in requests),
                tuple(r["output_row"] for r in requests),
                tuple(r["raw_frame_id"] for r in requests),
                frozenset(s for sid, s in bad if sid == seq), str(seq),
            )
    elif backend == "da3":
        for r in _jsonl(root / "effective_sequences.jsonl", complete["effective_index_sha256"]):
            key = (r["family"], int(r["seq_id"]))
            if not r["ready"] or key in index:
                raise ValueError(f"Invalid effective DA3 index: {key}")
            starts = tuple(r["window_starts"])
            # Some upstream EgoDex C7 files encode K for row-vector
            # multiplication. The rest of GENHAND assumes OpenCV column-vector
            # intrinsics, and their cached kp2d/bboxes/scene are not safe to
            # repair independently at load time. Reject every affected window
            # before a distributed sampler sees the dataset.
            invalid_intrinsics = not _opencv_intrinsics_compatible(
                r.get("K_fullimg")
            )
            index[key] = SceneSequence(
                r["output_relpath"], starts, tuple(range(len(starts))), None,
                frozenset(starts if invalid_intrinsics else ()), str(r["seq_id"]),
            )
    else:
        raise ValueError(f"Unsupported frame-scene backend: {backend}")
    for entry in index.values():
        _under(root, entry.relative)
        if not entry.starts or any(a >= b for a, b in zip(entry.starts, entry.starts[1:])):
            raise ValueError(f"Non-monotonic scene starts: {entry.relative}")
    return index


def resolve_frame_scene_config(config, dataset_name, *, training=True):
    """Exact source registry keeps HOT3D raw separate from legacy HOT3D."""
    if not training or not config or not config.get("enabled", False):
        return None
    sources = config.get("sources", {})
    if dataset_name not in sources:
        raise ValueError(f"No sliding-scene route for training source {dataset_name}")
    route = dict(sources[dataset_name])
    if route["backend"] == "existing_static":
        return route
    route["root"] = str(config["roots"][route["backend"]])
    route["max_open_files"] = int(config.get("max_open_files", 2))
    return route


class SlidingSceneStore:
    def __init__(self, config, files):
        self.backend = str(config["backend"])
        self.family = str(config["family"])
        self.root = Path(config["root"]).expanduser().resolve()
        self.max_open = int(config.get("max_open_files", 2))
        if self.max_open < 1:
            raise ValueError("max_open_files must be positive")
        index = _scene_index(str(self.root), self.backend)
        self.bound = []
        self.files = list(files)
        present = {}
        for path in files:
            match = PACKAGE.fullmatch(path.name)
            if not match:
                raise ValueError(f"Unknown sliding-scene package name: {path}")
            offset = int(match[2] or 0)
            key = path.name if self.backend == "xp" else (self.family, int(match[1]))
            entry = index.get(key)
            if self.backend == "xp" and offset:
                raise ValueError("XP reader requires original action packages")
            if entry is not None:
                if entry.relative not in present:
                    cache_path = _under(self.root, entry.relative)
                    present[entry.relative] = cache_path.is_file() and cache_path.stat().st_size > 0
                if not present[entry.relative]:
                    entry = None
            self.bound.append((entry, offset))
        self._handles = OrderedDict()
        self._pid = os.getpid()

    def rejection(self, file_index, local_start):
        entry, offset = self.bound[file_index]
        if entry is None:
            return "missing_cache"
        start = offset + local_start
        if start in entry.excluded:
            if self.backend == "xp":
                return "invalid_native_depth"
            if self.backend == "hoi4d":
                return "gt_depth_outlier"
            return "invalid_intrinsics"
        if self.backend == "xp" and start in entry.depth_outliers:
            return "depth_over_100m"
        i = bisect_left(entry.starts, start)
        if i == len(entry.starts) or entry.starts[i] != start:
            return "uncached_start"
        return None

    def filter_windows(self, windows, dataset_name):
        counts = Counter()
        kept = []
        for window in windows:
            reason = self.rejection(window.file_index, window.start)
            if reason:
                counts[reason] += 1
            else:
                kept.append(window)
        self.filter_summary = {"candidates": len(windows), "kept": len(kept),
                               "dropped": len(windows) - len(kept), "reasons": dict(counts)}
        if os.environ.get("RANK", "0") == "0":
            print(f"[sliding-scene] {dataset_name} {json.dumps(self.filter_summary)}", flush=True)
        return kept

    def close(self):
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self):
        return {**self.__dict__, "_handles": OrderedDict(), "_pid": None}

    def _open(self, relative):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        if relative not in self._handles:
            while len(self._handles) >= self.max_open:
                _, old = self._handles.popitem(last=False)
                old.close()
            path = _under(self.root, relative)
            f = h5py.File(path, "r")
            try:
                coordinate = f.attrs.get("coordinate_frame", f.attrs.get("coordinate_space"))
                if (f.attrs.get("schema_version") != SCHEMAS[self.backend]
                        or f.attrs.get("status") != "complete"
                        or f.attrs.get("depth_unit") not in {"m", "meter"}
                        or coordinate != "per_frame_camera"):
                    raise ValueError(f"Incompatible frame-scene cache: {path}")
                if self.backend == "da3" and f.attrs.get("family") != self.family:
                    raise ValueError(f"Wrong scene family: {path}")
            except Exception:
                f.close()
                raise
            self._handles[relative] = f
        self._handles.move_to_end(relative)
        return self._handles[relative]

    def attach(self, sample, file_index, local_start):
        reason = self.rejection(file_index, local_start)
        if reason:
            raise RuntimeError(f"Excluded scene reached __getitem__: {reason}")
        entry, offset = self.bound[file_index]
        meta = sample.get("meta", {})
        # Called before SlidingWindowHandDataset replaces local-window metadata.
        for container in (sample, meta):
            original_offset = container.get("window_start")
            if original_offset is not None and int(original_offset) != offset:
                raise ValueError(f"Package scene offset disagrees with metadata: {self.files[file_index]}")
        if self.backend == "xp" and str(sample.get("join_key", meta.get("seq_idx"))) != entry.identity:
            raise ValueError("XP scene/action identity mismatch")
        start = offset + int(local_start)
        i = bisect_left(entry.starts, start)
        row = entry.rows[i]
        raw_key = {"xp": "source_frame_indices", "hoi4d": "raw_frame_ids"}.get(self.backend)
        source_raw_ids = meta.get(raw_key) if raw_key else None
        if source_raw_ids is not None and int(source_raw_ids[0]) != entry.frame_ids[i]:
            raise ValueError(f"Scene does not match the sliced motion's first raw frame: {self.files[file_index]}")
        try:
            f = self._open(entry.relative)
            if self.backend == "xp":
                if int(f["frame_ids"][row]) != entry.frame_ids[i]:
                    raise ValueError("XP scene frame ID mismatch")
                parts = Path(entry.relative).parts
                if len(parts) == 5 and tuple(f.attrs.get(k) for k in ("split", "uuid", "episode", "camera")) != (
                    "train", parts[2], parts[3], "stereo_left",
                ):
                    raise ValueError("XP scene episode/camera identity mismatch")
            elif int(f["window_starts"][row]) != start:
                raise ValueError("Scene row/start mismatch")
            if self.backend == "hoi4d" and int(f["raw_frame_ids"][row]) != entry.frame_ids[i]:
                raise ValueError("HOI4D scene raw-frame mismatch")
            if self.backend == "hoi4d" and "base_seq_id" in f.attrs and str(f.attrs["base_seq_id"]) != entry.identity:
                raise ValueError("HOI4D scene sequence identity mismatch")
            rgb, depth, K = f["rgb"][row], f["depth_m"][row], f["K_depth"][...]
            if (rgb.dtype != np.uint8 or depth.dtype != np.float32
                    or depth.ndim != 2 or rgb.shape != (*depth.shape, 3)
                    or K.dtype != np.float32 or K.shape != (3, 3) or not np.isfinite(K).all()
                    or K[0, 0] <= 0 or K[1, 1] <= 0
                    or not np.allclose(K[2], [0, 0, 1])
                    or not np.allclose([K[0, 1], K[1, 0]], 0)
                    or not np.isfinite(depth).all() or (depth < 0).any()):
                raise ValueError("Invalid scene RGB/depth/K")
            valid = depth > 0
            valid_key = {"xp": "valid_mask", "hoi4d": "depth_valid"}.get(self.backend)
            if valid_key and not np.array_equal(f[valid_key][row], valid):
                raise ValueError("Scene depth validity disagrees with cache")
            if not valid.any() or ("scene_valid" in f and not bool(f["scene_valid"][row])):
                raise ValueError("Invalid scene missing from sampling exclusion index")
            y, x = np.indices(depth.shape, dtype=np.float32)
            xyz = np.stack(((x - K[0, 2]) * depth / K[0, 0],
                            (y - K[1, 2]) * depth / K[1, 1], depth), axis=-1)
            xyz[~valid] = 0
            if not np.isfinite(xyz).all():
                raise ValueError("Non-finite scene XYZ")
        except (OSError, KeyError, ValueError, IndexError) as exc:
            raise RuntimeError(
                f"Cannot load admitted scene {self.family}/{entry.identity} start={start}; "
                "no static fallback or worker-local resampling. Rebuild the preflight "
                f"exclusion index before restarting. {exc}"
            ) from exc
        sample["first_img"] = torch.from_numpy(rgb)
        sample["xyzmap"] = torch.from_numpy(xyz)
        sample["K_depth"] = torch.from_numpy(K.astype(np.float32))
        sample.setdefault("condition_mask", {})["has_scene_mask"] = torch.ones(
            int(sample["length"]), dtype=torch.bool,
        )
        sample.setdefault("meta", {}).update({
            "scene_backend": self.backend, "scene_family": self.family,
            "scene_source_start": start, "scene_cache_file": str(self.root / entry.relative),
            "scene_cache_row": row,
            "scene_raw_frame_id": entry.frame_ids[i] if entry.frame_ids is not None else -1,
        })
