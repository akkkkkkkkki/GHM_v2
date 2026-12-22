from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

from dataset.runtime.h5_io import (
    _decode_h5_text_value,
    normalize_text_option_coord_states,
    normalize_text_options,
    parse_caption_coord_ratio,
)
from dataset.runtime.registry import (
    MATERIALIZED_WINDOW_FILENAME_PATTERN,
    MATERIALIZED_WINDOW_KEY_PATTERN,
    TARGET_XY_PATTERN,
    UNKNOWN_COORD,
    WITHOUT_COORD,
    WITH_COORD,
    _coordinate_dataset_aliases,
    _dataset_imgseq_aliases,
)

@dataclass(frozen=True)
class VisualConditionChoice:
    """One atomic bbox/f_imgseq source used by a training sample."""

    name: str
    source_type: str
    probability: float
    external_root: Path | None = None
    external_required: bool = True
    external_index: dict[str, Path] | None = None
    kp2d_root: Path | None = None
    kp2d_index: dict[str, Path] | None = None
    bbx_scale_factor: float | None = None


V6_CANONICAL_HAMER_RESCALE_FACTOR = 4.0 / 3.0


def resolve_sidecar_bbx_scale_to_v6_1p5x(
    imgseq_data: dict[str, Any],
    *,
    explicit_scale_factor: float | None = None,
    normalize_to_v6_1p5x: bool = False,
    path: Path | str | None = None,
) -> float:
    """Resolve multiplicative bbox-size scale converting sidecar ``bbx_xys`` to V6 ``1.5x`` convention.

    V6 canonical model boxes have ``bbox_model_expansion = 1.5`` and use
    ``hamer_rescale_factor = 4/3`` (yielding ``1.5 * 4/3 = 2.0x`` HaMeR crop).
    Raw detector sidecars (e.g. ``yolo``) store ``1.0x`` boxes with
    ``hamer_rescale_factor = 2.0`` (also yielding a ``2.0x`` HaMeR crop).
    Multiplying ``bbx_s`` by ``hamer_rescale_factor / (4/3) = 0.75 * hamer_rescale_factor``
    maps ``yolo`` (``2.0 -> 1.5``) and ``gt_aug`` (``4/3 -> 1.0``) onto the exact
    same V6 ``1.5x`` model box convention relative to ``f_imgseq``.
    """
    import math

    if explicit_scale_factor is not None:
        factor = float(explicit_scale_factor)
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError(
                f"sidecar bbx_scale_factor must be finite and positive, got {factor}"
            )
        return 1.0 if abs(factor - 1.0) <= 1e-6 else factor

    if not normalize_to_v6_1p5x:
        return 1.0

    raw_rescale = imgseq_data.get("hamer_rescale_factor")
    if raw_rescale is None:
        raise ValueError(
            "normalize_sidecar_bbx_to_v6_1p5x=True requires 'hamer_rescale_factor' "
            f"attribute in visual sidecar {path}, or an explicit choice bbx_scale_factor"
        )
    rescale = float(raw_rescale)
    if not math.isfinite(rescale) or rescale <= 0.0:
        raise ValueError(
            f"Invalid hamer_rescale_factor={raw_rescale!r} in visual sidecar {path}"
        )
    factor = rescale / V6_CANONICAL_HAMER_RESCALE_FACTOR
    return 1.0 if abs(factor - 1.0) <= 1e-6 else factor


def scale_valid_bbx_xys_size(bbx_xys: torch.Tensor, scale: float) -> torch.Tensor:
    """Scale square bbox side length ``s`` where ``s > 0``, preserving center ``(cx, cy)``."""
    scale = float(scale)
    if abs(scale - 1.0) <= 1e-6:
        return bbx_xys
    scaled = bbx_xys.clone()
    valid = scaled[..., 2] > 0
    scaled[..., 2] = torch.where(valid, scaled[..., 2] * scale, scaled[..., 2])
    return scaled



class SlidingCoordinateStore:
    """Read-only per-package coordinate sidecars for sliding-window samples.

    Sidecars are indexed by the materialized package filename (``seq_N``),
    then a single source-frame row is selected for each window.  Keeping this
    at the window view prevents the full ``[T,N,2]`` trajectory from entering
    the model or being mistaken for a sequence-major training field.
    """

    def __init__(
        self,
        root: Path | str,
        dataset_name: str | None,
        package_split: str,
        *,
        missing_policy: str = "disable_coord",
    ) -> None:
        self.root = Path(root).expanduser()
        self.dataset_name = str(dataset_name or "")
        self.package_split = str(package_split or "train")
        self.missing_policy = str(missing_policy)
        if self.missing_policy not in {"disable_coord", "error"}:
            raise ValueError(
                "coordinate_sidecar_missing_policy must be 'disable_coord' or 'error', "
                f"got {self.missing_policy!r}"
            )
        self.index: dict[str, Path] = {}
        for alias in _coordinate_dataset_aliases(self.dataset_name):
            directory = self.root / "sources" / alias / self.package_split
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.npz")):
                existing = self.index.get(path.stem)
                if existing is not None and existing.resolve() != path.resolve():
                    raise RuntimeError(
                        f"Duplicate coordinate sidecar key={path.stem!r}: "
                        f"{existing} and {path}"
                    )
                self.index[path.stem] = path
        self._cache: dict[Path, dict[str, Any]] = {}

    def _load(self, path: Path) -> dict[str, Any]:
        cached = self._cache.get(path)
        if cached is not None:
            return cached
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            required = {
                "source_frame_ids",
                "coord_ratio",
                "coord_valid",
                "instance_ids",
                "coordinate_kind",
            }
            missing = sorted(required - set(data.files))
            if missing:
                raise RuntimeError(f"Coordinate sidecar {path} missing keys={missing}")
            loaded = {
                "source_frame_ids": np.asarray(data["source_frame_ids"], dtype=np.int64),
                "coord_ratio": np.asarray(data["coord_ratio"], dtype=np.float32),
                "coord_valid": np.asarray(data["coord_valid"], dtype=bool),
                "instance_ids": np.asarray(data["instance_ids"]).astype(str),
                "coordinate_kind": np.asarray(data["coordinate_kind"]).astype(str),
            }
        frame_ids = loaded["source_frame_ids"]
        coords = loaded["coord_ratio"]
        valid = loaded["coord_valid"]
        if frame_ids.ndim != 1 or coords.ndim != 3 or coords.shape[-1] != 2:
            raise RuntimeError(
                f"Invalid coordinate sidecar shapes at {path}: "
                f"frames={frame_ids.shape}, coords={coords.shape}"
            )
        if valid.shape != coords.shape[:2]:
            raise RuntimeError(
                f"Coordinate valid shape mismatch at {path}: "
                f"valid={valid.shape}, coords={coords.shape}"
            )
        if loaded["instance_ids"].shape != (coords.shape[1],):
            raise RuntimeError(f"Invalid instance_ids shape at {path}")
        if loaded["coordinate_kind"].shape != (coords.shape[1],):
            raise RuntimeError(f"Invalid coordinate_kind shape at {path}")
        if np.any(valid & (~np.isfinite(coords).all(axis=-1))):
            raise RuntimeError(f"Nonfinite valid coordinate in {path}")
        if np.any(coords[valid] < 0.0) or np.any(coords[valid] >= 1.0):
            raise RuntimeError(f"Out-of-range valid coordinate in {path}")
        self._cache[path] = loaded
        # Keep a small bounded per-worker cache.  Sidecars are tiny, but a
        # long-running training process should not retain one numpy array per
        # package forever.
        if len(self._cache) > 64:
            self._cache.pop(next(iter(self._cache)))
        return loaded

    @staticmethod
    def _sample_frame_ids(sample: dict[str, Any]) -> Any:
        import numpy as np

        meta = sample.get("meta")
        if not isinstance(meta, dict):
            return None
        for key in ("raw_frame_ids", "frame_ids"):
            value = meta.get(key)
            if torch.is_tensor(value):
                return value.detach().cpu().numpy().astype("int64", copy=False).reshape(-1)
            if value is not None:
                try:
                    return np.asarray(value, dtype="int64").reshape(-1)
                except Exception:
                    continue
        return None

    def attach_window(
        self,
        sample: dict[str, Any],
        source_file: Path | str,
        *,
        window_start: int,
        window_end: int,
        source_length: int,
    ) -> bool:
        import numpy as np

        package_stem = Path(str(source_file)).stem
        path = self.index.get(package_stem)
        if path is None:
            if self.missing_policy == "error":
                raise KeyError(
                    f"Missing coordinate sidecar for dataset={self.dataset_name} "
                    f"package={package_stem} under {self.root}"
                )
            sample["coordinate_sidecar_status"] = "missing"
            sample["coord_ratio"] = torch.zeros(0, 2, dtype=torch.float32)
            sample["coord_mask"] = torch.zeros(0, dtype=torch.bool)
            sample["has_coord"] = False
            sample["coordinate_instance_ids"] = []
            sample["coordinate_kinds"] = []
            return False

        sidecar = self._load(path)
        frame_ids = sidecar["source_frame_ids"]
        coords = sidecar["coord_ratio"]
        valid = sidecar["coord_valid"]
        if frame_ids.shape[0] != int(source_length):
            raise RuntimeError(
                f"Coordinate sidecar length mismatch for {package_stem}: "
                f"sidecar={frame_ids.shape[0]}, package={source_length}"
            )
        if not (0 <= int(window_start) <= int(window_end) <= int(source_length)):
            raise ValueError(
                f"Invalid coordinate window [{window_start},{window_end}) "
                f"for source length {source_length}"
            )
        sample_ids = self._sample_frame_ids(sample)
        expected_ids = frame_ids[int(window_start) : int(window_end)]
        if sample_ids is not None and not np.array_equal(sample_ids, expected_ids):
            raise RuntimeError(
                f"Coordinate frame mismatch for {package_stem} window="
                f"[{window_start},{window_end}): "
                f"sample={sample_ids[:3].tolist()}... expected={expected_ids[:3].tolist()}..."
            )
        row = int(window_start)
        row_coords = torch.from_numpy(coords[row].copy())
        row_valid = torch.from_numpy(valid[row].copy()).to(dtype=torch.bool)
        # Zero invalid rows so no downstream branch can accidentally consume a
        # stale/undefined value even if it forgets the mask.
        if row_coords.numel():
            row_coords[~row_valid] = 0.0
        sample["coord_ratio"] = row_coords
        sample["coord_mask"] = row_valid
        sample["has_coord"] = bool(row_valid.any().item())
        sample["coordinate_instance_ids"] = sidecar["instance_ids"].tolist()
        sample["coordinate_kinds"] = sidecar["coordinate_kind"].tolist()
        sample["coordinate_sidecar_status"] = "ok"
        sample["coordinate_sidecar"] = str(path)
        return True


class SlidingCoordinateTextStore:
    """Window-aligned rewritten coordinate text and mmap-backed T5 embeddings."""

    def __init__(
        self,
        root: Path | str,
        dataset_name: str | None,
        package_split: str,
        *,
        missing_policy: str = "disable_coord",
    ) -> None:
        self.root = Path(root).expanduser()
        self.dataset_name = str(dataset_name or "")
        self.package_split = str(package_split or "train")
        self.missing_policy = str(missing_policy)
        if self.missing_policy not in {"disable_coord", "error"}:
            raise ValueError(
                "coordinate_text_sidecar_missing_policy must be "
                f"'disable_coord' or 'error', got {self.missing_policy!r}"
            )
        self.index: dict[str, Path] = {}
        for alias in _coordinate_dataset_aliases(self.dataset_name):
            directory = self.root / "sources" / alias / self.package_split
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.meta.npz")):
                package_stem = path.name[: -len(".meta.npz")]
                existing = self.index.get(package_stem)
                if existing is not None and existing.resolve() != path.resolve():
                    raise RuntimeError(
                        f"Duplicate coordinate text sidecar key={package_stem!r}: "
                        f"{existing} and {path}"
                    )
                self.index[package_stem] = path
        self._meta_cache: dict[Path, dict[str, Any]] = {}
        self._embedding_cache: dict[Path, Any] = {}

    def _load_meta(self, path: Path) -> dict[str, Any]:
        cached = self._meta_cache.get(path)
        if cached is not None:
            return cached
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            required = {
                "window_starts",
                "window_frame_ids",
                "option_indices",
                "fallback_option_indices",
                "option_slot_mask",
                "embedding_rows",
                "rewritten_texts",
                "meta_json",
            }
            missing = sorted(required - set(data.files))
            if missing:
                raise RuntimeError(
                    f"Coordinate text sidecar {path} missing keys={missing}"
                )
            metadata = json.loads(str(np.asarray(data["meta_json"]).item()))
            loaded = {
                "window_starts": np.asarray(data["window_starts"], dtype=np.int64),
                "window_frame_ids": np.asarray(data["window_frame_ids"], dtype=np.int64),
                "option_indices": np.asarray(data["option_indices"], dtype=np.int64),
                "fallback_option_indices": np.asarray(
                    data["fallback_option_indices"], dtype=np.int64
                ),
                "option_slot_mask": np.asarray(data["option_slot_mask"], dtype=bool),
                "embedding_rows": np.asarray(data["embedding_rows"], dtype=np.int64),
                "rewritten_texts": np.asarray(data["rewritten_texts"]).astype(str),
                "metadata": metadata,
            }
        starts = loaded["window_starts"]
        options = loaded["option_indices"]
        lookup = loaded["embedding_rows"]
        if loaded["window_frame_ids"].shape != starts.shape:
            raise RuntimeError(f"Invalid window_frame_ids shape in {path}")
        if loaded["fallback_option_indices"].shape != options.shape:
            raise RuntimeError(f"Invalid fallback option shape in {path}")
        if lookup.shape != (starts.shape[0], options.shape[0]):
            raise RuntimeError(f"Invalid embedding lookup shape in {path}")
        if loaded["option_slot_mask"].shape[0] != options.shape[0]:
            raise RuntimeError(f"Invalid option slot mask shape in {path}")
        self._meta_cache[path] = loaded
        if len(self._meta_cache) > 64:
            self._meta_cache.pop(next(iter(self._meta_cache)))
        return loaded

    def _load_embeddings(self, meta_path: Path, metadata: dict[str, Any]) -> Any:
        import numpy as np

        filename = str(metadata.get("embedding_file", ""))
        if not filename:
            raise RuntimeError(f"Missing embedding filename in {meta_path}")
        path = meta_path.parent / filename
        cached = self._embedding_cache.get(path)
        if cached is not None:
            return cached
        embeddings = np.load(path, mmap_mode="r", allow_pickle=False)
        expected_shape = tuple(int(value) for value in metadata["embedding_shape"])
        if tuple(embeddings.shape) != expected_shape or embeddings.dtype != np.float32:
            raise RuntimeError(
                f"Coordinate text embedding mismatch in {path}: "
                f"shape={embeddings.shape}, dtype={embeddings.dtype}, "
                f"expected={expected_shape}/float32"
            )
        self._embedding_cache[path] = embeddings
        # mmap objects retain a file descriptor.  Keep this cache deliberately
        # small per DataLoader worker while relying on the OS page cache.
        if len(self._embedding_cache) > 8:
            self._embedding_cache.pop(next(iter(self._embedding_cache)))
        return embeddings

    @staticmethod
    def _gate_coordinate_off(sample: dict[str, Any]) -> None:
        coord_ratio = sample.get("coord_ratio")
        if torch.is_tensor(coord_ratio):
            sample["coord_mask"] = torch.zeros(
                coord_ratio.shape[0], dtype=torch.bool
            )
        else:
            sample["coord_mask"] = torch.zeros(0, dtype=torch.bool)
        sample["has_coord"] = False

    def _fallback_without_coord(
        self,
        sample: dict[str, Any],
        *,
        selected_index: int,
        preferred_index: int | None,
        reason: str,
    ) -> bool:
        text_options = normalize_text_options(sample.get("text_options"))
        # _select_assembled_text replaces text_option_coord_state with the
        # selected scalar, so aligned mode preserves the original list here.
        states = normalize_text_option_coord_states(
            sample.get("_coordinate_text_all_states"),
            expected_len=len(text_options),
        )
        if not states:
            states = [
                WITH_COORD if parse_caption_coord_ratio(text).shape[0] else WITHOUT_COORD
                for text in text_options
            ]
        group_values = sample.get("_coordinate_text_all_groups")
        if torch.is_tensor(group_values):
            group_values = group_values.detach().cpu().reshape(-1).tolist()
        elif group_values is not None:
            try:
                group_values = list(group_values)
            except TypeError:
                group_values = None
        candidates: list[int] = []
        if preferred_index is not None and 0 <= preferred_index < len(text_options):
            candidates.append(int(preferred_index))
        if isinstance(group_values, list) and len(group_values) == len(text_options):
            selected_group = (
                group_values[selected_index]
                if 0 <= selected_index < len(group_values)
                else None
            )
            candidates.extend(
                index
                for index, state in enumerate(states)
                if state == WITHOUT_COORD and group_values[index] == selected_group
            )
        candidates.extend(
            index for index, state in enumerate(states) if state == WITHOUT_COORD
        )
        fallback_index = next(
            (index for index in dict.fromkeys(candidates) if 0 <= index < len(text_options)),
            None,
        )
        text_embeds = sample.get("text_embeds")
        if (
            fallback_index is not None
            and torch.is_tensor(text_embeds)
            and text_embeds.ndim == 3
            and fallback_index < text_embeds.shape[0]
        ):
            sample["caption"] = text_options[fallback_index]
            sample["text_embed"] = text_embeds[fallback_index]
            sample["text_option_index"] = int(fallback_index)
            sample["text_option_coord_state"] = WITHOUT_COORD
            sample["has_text"] = bool(sample["caption"].strip())
            sample.setdefault("mask", {})["has_text"] = sample["has_text"]
        else:
            sample["caption"] = ""
            sample["has_text"] = False
            sample.setdefault("mask", {})["has_text"] = False
            text_embed = sample.get("text_embed")
            if torch.is_tensor(text_embed):
                sample["text_embed"] = torch.zeros_like(text_embed)
            sample["text_option_index"] = -1
            sample["text_option_coord_state"] = WITHOUT_COORD
        self._gate_coordinate_off(sample)
        sample["coordinate_text_sidecar_status"] = f"fallback_without_coord:{reason}"
        return False

    def attach_window(
        self,
        sample: dict[str, Any],
        source_file: Path | str,
        *,
        window_start: int,
    ) -> bool:
        import numpy as np

        selected_index = int(sample.get("text_option_index", -1))
        selected_state = str(sample.get("text_option_coord_state", UNKNOWN_COORD)).strip()
        selected_has_numeric = parse_caption_coord_ratio(sample.get("caption")).shape[0] > 0
        selected_with_coord = selected_state == WITH_COORD or selected_has_numeric
        if not selected_with_coord:
            self._gate_coordinate_off(sample)
            sample["coordinate_text_sidecar_status"] = "selected_without_coord"
            return False

        package_stem = Path(str(source_file)).stem
        meta_path = self.index.get(package_stem)
        if meta_path is None:
            if self.missing_policy == "error":
                raise KeyError(
                    f"Missing coordinate text sidecar for dataset={self.dataset_name} "
                    f"package={package_stem} under {self.root}"
                )
            return self._fallback_without_coord(
                sample,
                selected_index=selected_index,
                preferred_index=None,
                reason="missing_sidecar",
            )

        sidecar = self._load_meta(meta_path)
        starts = sidecar["window_starts"]
        window_position = int(np.searchsorted(starts, int(window_start)))
        if window_position >= starts.shape[0] or int(starts[window_position]) != int(window_start):
            return self._fallback_without_coord(
                sample,
                selected_index=selected_index,
                preferred_index=None,
                reason="missing_window_start",
            )
        sample_frame_ids = SlidingCoordinateStore._sample_frame_ids(sample)
        expected_frame_id = int(sidecar["window_frame_ids"][window_position])
        if sample_frame_ids is not None and (
            sample_frame_ids.size == 0 or int(sample_frame_ids[0]) != expected_frame_id
        ):
            raise RuntimeError(
                f"Coordinate text frame mismatch for {package_stem} "
                f"window_start={window_start}: "
                f"sample={sample_frame_ids[:1].tolist()} expected={expected_frame_id}"
            )
        option_matches = np.flatnonzero(sidecar["option_indices"] == selected_index)
        if option_matches.size != 1:
            return self._fallback_without_coord(
                sample,
                selected_index=selected_index,
                preferred_index=None,
                reason="missing_option",
            )
        option_column = int(option_matches[0])
        fallback_index = int(sidecar["fallback_option_indices"][option_column])
        embedding_row = int(sidecar["embedding_rows"][window_position, option_column])
        if embedding_row < 0:
            return self._fallback_without_coord(
                sample,
                selected_index=selected_index,
                preferred_index=fallback_index,
                reason="invalid_coordinate_row",
            )

        embeddings = self._load_embeddings(meta_path, sidecar["metadata"])
        rewritten_texts = sidecar["rewritten_texts"]
        if not (0 <= embedding_row < embeddings.shape[0]) or embedding_row >= rewritten_texts.shape[0]:
            raise RuntimeError(
                f"Invalid coordinate text embedding row={embedding_row} in {meta_path}"
            )
        sample["caption"] = str(rewritten_texts[embedding_row])
        sample["text_embed"] = torch.from_numpy(
            np.asarray(embeddings[embedding_row], dtype=np.float32).copy()
        )
        sample["text_option_coord_state"] = WITH_COORD
        sample["has_text"] = True
        sample.setdefault("mask", {})["has_text"] = True
        option_mask = torch.from_numpy(
            sidecar["option_slot_mask"][option_column].copy()
        ).to(dtype=torch.bool)
        coord_mask = sample.get("coord_mask")
        if not torch.is_tensor(coord_mask) or coord_mask.shape != option_mask.shape:
            raise RuntimeError(
                f"Coordinate/text slot mismatch for {package_stem}: "
                f"coordinate={getattr(coord_mask, 'shape', None)}, text={option_mask.shape}"
            )
        sample["coord_mask"] = coord_mask.to(dtype=torch.bool) & option_mask
        sample["has_coord"] = bool(sample["coord_mask"].any().item())
        if not sample["has_coord"]:
            return self._fallback_without_coord(
                sample,
                selected_index=selected_index,
                preferred_index=fallback_index,
                reason="coordinate_mask_empty",
            )
        sample["coordinate_text_sidecar_status"] = "aligned_with_coord"
        sample["coordinate_text_sidecar"] = str(meta_path)
        sample["coordinate_text_embedding_row"] = int(embedding_row)
        return True


class SlidingInterleavedPromptStore:
    """Offline 3-state interleaved multimodal prompt sidecar (`sliding_interleaved_prompt_v1`).

    Samples dynamically per window draw across:
      - `deictic` (default 50%): noun-stripped `"object A" / "object B"` + `<TGT_k>` span mask
      - `aligned` (default 25%): noun-preserved `"(object A)"` + `<TGT_k>` span mask
      - `pure_text` (default 25%): `WITHOUT_COORD` caption (`has_coord=False`)
    """

    def __init__(
        self,
        root: Path | str,
        dataset_name: str | None,
        package_split: str,
        *,
        missing_policy: str = "disable_coord",
        deictic_prob: float = 0.50,
        aligned_prob: float = 0.25,
    ) -> None:
        self.root = Path(root).expanduser()
        self.dataset_name = str(dataset_name or "")
        self.package_split = str(package_split or "train")
        self.missing_policy = str(missing_policy)
        if self.missing_policy not in {"disable_coord", "error"}:
            raise ValueError(
                "coordinate_text_sidecar_missing_policy must be "
                f"'disable_coord' or 'error', got {self.missing_policy!r}"
            )
        self.deictic_prob = float(deictic_prob)
        self.aligned_prob = float(aligned_prob)
        self.index: dict[str, Path] = {}
        self.bank_paths: dict[Path, Path] = {}
        for alias in _coordinate_dataset_aliases(self.dataset_name):
            directory = self.root / "sources" / alias / self.package_split
            if not directory.is_dir():
                continue
            bank_path = directory / "_bank_embeddings.fp16.npy"
            for path in sorted(directory.glob("*.interleaved.npz")):
                package_stem = path.name[: -len(".interleaved.npz")]
                existing = self.index.get(package_stem)
                if existing is not None and existing.resolve() != path.resolve():
                    raise RuntimeError(
                        f"Duplicate interleaved prompt sidecar key={package_stem!r}: "
                        f"{existing} and {path}"
                    )
                self.index[package_stem] = path
                self.bank_paths[path] = bank_path
        self._pkg_cache: dict[Path, dict[str, Any]] = {}
        self._bank_cache: dict[Path, Any] = {}

    def _load_pkg(self, path: Path) -> dict[str, Any]:
        cached = self._pkg_cache.get(path)
        if cached is not None:
            return cached
        import numpy as np

        with np.load(path, allow_pickle=False) as d:
            loaded = {k: d[k] for k in d.files}
        self._pkg_cache[path] = loaded
        if len(self._pkg_cache) > 64:
            self._pkg_cache.pop(next(iter(self._pkg_cache)))
        return loaded

    def _load_bank(self, pkg_path: Path) -> Any:
        import numpy as np

        bank_path = self.bank_paths[pkg_path]
        cached = self._bank_cache.get(bank_path)
        if cached is not None:
            return cached
        arr = np.load(bank_path, mmap_mode="r", allow_pickle=False)
        self._bank_cache[bank_path] = arr
        if len(self._bank_cache) > 8:
            self._bank_cache.pop(next(iter(self._bank_cache)))
        return arr

    def _set_empty_span_mask(self, sample: dict[str, Any], max_text_len: int = 77) -> None:
        coord_ratio = sample.get("coord_ratio")
        num_slots = int(coord_ratio.shape[0]) if torch.is_tensor(coord_ratio) and coord_ratio.ndim >= 1 else 0
        sample["target_token_span_mask"] = torch.zeros((num_slots, max_text_len), dtype=torch.bool)

    def _fallback_pure_text(
        self,
        sample: dict[str, Any],
        *,
        selected_index: int,
        preferred_index: int | None,
        reason: str,
    ) -> bool:
        ok = SlidingCoordinateTextStore._fallback_without_coord(
            SlidingCoordinateTextStore.__new__(SlidingCoordinateTextStore),
            sample,
            selected_index=selected_index,
            preferred_index=preferred_index,
            reason=reason,
        )
        self._set_empty_span_mask(sample)
        return ok

    def attach_window(
        self,
        sample: dict[str, Any],
        source_file: Path | str,
        *,
        window_start: int,
    ) -> bool:
        import numpy as np

        selected_index = int(sample.get("text_option_index", -1))
        package_stem = Path(str(source_file)).stem
        pkg_path = self.index.get(package_stem)
        if pkg_path is None:
            if self.missing_policy == "error":
                raise KeyError(
                    f"Missing interleaved prompt sidecar for dataset={self.dataset_name} "
                    f"package={package_stem} under {self.root}"
                )
            self._set_empty_span_mask(sample)
            SlidingCoordinateTextStore._gate_coordinate_off(sample)
            sample["coordinate_text_sidecar_status"] = "interleaved_missing_sidecar"
            return False

        # 3-state draw on train split (`deictic` 50% / `aligned` 25% / `pure_text` 25%)
        if self.package_split == "train":
            u = float(torch.rand(()).item())
            if u >= (self.deictic_prob + self.aligned_prob):
                return self._fallback_pure_text(
                    sample,
                    selected_index=selected_index,
                    preferred_index=None,
                    reason="sampled_pure_text",
                )
            use_deictic = u < self.deictic_prob
        else:
            use_deictic = True

        pkg = self._load_pkg(pkg_path)
        starts = pkg["window_starts"]
        win_pos = int(np.searchsorted(starts, int(window_start)))
        if win_pos >= starts.shape[0] or int(starts[win_pos]) != int(window_start):
            return self._fallback_pure_text(
                sample,
                selected_index=selected_index,
                preferred_index=None,
                reason="missing_window_start",
            )

        deictic_rows = pkg["deictic_bank_rows"][win_pos]
        valid_cols = np.flatnonzero(deictic_rows >= 0)
        if valid_cols.size == 0:
            return self._fallback_pure_text(
                sample,
                selected_index=selected_index,
                preferred_index=None,
                reason="no_valid_option_at_window",
            )

        exact_cols = np.flatnonzero(
            (pkg["option_indices"] == selected_index) & (deictic_rows >= 0)
        )
        if exact_cols.size == 1:
            col = int(exact_cols[0])
        else:
            pick = int(torch.randint(int(valid_cols.size), ()).item()) if self.package_split == "train" else 0
            col = int(valid_cols[pick])

        fallback_index = int(pkg["fallback_option_indices"][col])
        loc_id = int(pkg["local_row_index"][win_pos, col])
        bank_row = int(
            pkg["deictic_bank_rows"][win_pos, col]
            if use_deictic
            else pkg["aligned_bank_rows"][win_pos, col]
        )
        if bank_row < 0 or loc_id < 0:
            return self._fallback_pure_text(
                sample,
                selected_index=selected_index,
                preferred_index=fallback_index,
                reason="negative_bank_row",
            )

        option_mask = torch.from_numpy(pkg["option_slot_mask"][col].copy()).to(dtype=torch.bool)
        coord_mask = sample.get("coord_mask")
        if not torch.is_tensor(coord_mask) or coord_mask.shape != option_mask.shape:
            return self._fallback_pure_text(
                sample,
                selected_index=selected_index,
                preferred_index=fallback_index,
                reason="coord_slot_mismatch",
            )
        merged_coord_mask = coord_mask.to(dtype=torch.bool) & option_mask
        if not bool(merged_coord_mask.any().item()):
            return self._fallback_pure_text(
                sample,
                selected_index=selected_index,
                preferred_index=fallback_index,
                reason="empty_merged_coord_mask",
            )

        bank = self._load_bank(pkg_path)
        emb = np.asarray(bank[bank_row], dtype=np.float32).copy()
        if use_deictic:
            caption = str(pkg["deictic_texts"][loc_id])
            span_mask = pkg["deictic_span_masks"][loc_id]
            state_tag = "interleaved_deictic"
        else:
            caption = str(pkg["aligned_texts"][loc_id])
            span_mask = pkg["aligned_span_masks"][loc_id]
            state_tag = "interleaved_aligned"

        sample["caption"] = caption
        sample["text_embed"] = torch.from_numpy(emb)
        sample["target_token_span_mask"] = torch.from_numpy(span_mask.copy()).to(dtype=torch.bool)
        sample["coord_mask"] = merged_coord_mask
        sample["has_coord"] = True
        sample["text_option_coord_state"] = WITH_COORD
        sample["has_text"] = True
        sample.setdefault("mask", {})["has_text"] = True
        sample["coordinate_text_sidecar_status"] = state_tag
        sample["coordinate_text_sidecar"] = str(pkg_path)
        return True



def _register_external_sidecar_key(
    index: dict[str, Path],
    key: str,
    path: Path,
    root: Path,
) -> None:
    key = str(key)
    if not key:
        return
    existing = index.get(key)
    if (
        existing is not None
        and existing != path
        and existing.resolve() != path.resolve()
    ):
        raise RuntimeError(
            f"Duplicate external visual sidecar key={key} under {root}: "
            f"{existing} and {path}"
        )
    index[key] = path


def _persistent_sidecar_index(
    *,
    kind: str,
    dataset_name: str | None,
    root: Path,
    split: str | None,
    candidate_dirs: list[Path],
    builder,
) -> dict[str, Path]:
    """Load or atomically build a shared directory index.

    DDP requires one dataset object per process, but it does not require every
    process to reopen thousands of sidecar HDF5 files just to rediscover the
    same key-to-path mapping. The optional cache validates directory identity
    and mtimes using a handful of stat calls. A file lock makes the cold-cache
    scan happen once even when all ranks start together.
    """
    cache_root_value = os.environ.get("GENHAND_DATASET_INDEX_CACHE_DIR")
    if not cache_root_value:
        return builder()

    normalized_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for directory in candidate_dirs:
        if not directory.is_dir():
            continue
        resolved = directory.resolve()
        if resolved not in seen_dirs:
            seen_dirs.add(resolved)
            normalized_dirs.append(resolved)
    directory_state = [
        {
            "path": str(directory),
            "mtime_ns": directory.stat().st_mtime_ns,
            "inode": directory.stat().st_ino,
        }
        for directory in normalized_dirs
    ]
    canonical_families = sorted(
        {
            alias
            for alias in _dataset_imgseq_aliases(dataset_name)
            if alias
            in {
                "oakink2clip",
                "hot3d",
                "hot3dclip",
                "arctic",
                "h2o",
                "hoi4d",
                "taco",
                "egodex",
                "show3d",
                "holoassist",
                "xperience",
            }
        }
    )
    identity = {
        "schema": "genhand-sidecar-index-v1",
        "kind": kind,
        "dataset_families": canonical_families,
        "root": str(root.resolve()),
        "split": split,
        "directories": [str(directory) for directory in normalized_dirs],
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cache_root = Path(cache_root_value).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"{kind}-{digest}.json"
    lock_path = cache_root / f"{kind}-{digest}.lock"

    def load_cached() -> dict[str, Path] | None:
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("identity") != identity:
            return None
        if payload.get("directory_state") != directory_state:
            return None
        raw_index = payload.get("index")
        if not isinstance(raw_index, dict) or not raw_index:
            return None
        return {str(key): Path(value) for key, value in raw_index.items()}

    import fcntl

    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        cached = load_cached()
        if cached is not None:
            if os.environ.get("RANK", "0") == "0":
                print(
                    f"[dataset-index] cache hit kind={kind} entries={len(cached)} "
                    f"path={cache_path}",
                    flush=True,
                )
            return cached

        index = builder()
        # Resolve each shared parent once instead of walking the same ancestor
        # chain for every feature file (tens of thousands for HoloAssist).
        canonical_parents = {
            parent: parent.resolve()
            for parent in {path.parent for path in index.values()}
        }
        payload = {
            "identity": identity,
            "directory_state": directory_state,
            "index": {
                str(key): str(
                    path.resolve()
                    if path.is_symlink()
                    else canonical_parents[path.parent] / path.name
                )
                for key, path in index.items()
            },
        }
        temporary = cache_path.with_suffix(f".json.tmp.{os.getpid()}")
        temporary.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, cache_path)
        if os.environ.get("RANK", "0") == "0":
            print(
                f"[dataset-index] cache built kind={kind} entries={len(index)} "
                f"path={cache_path}",
                flush=True,
            )
        return index


@lru_cache(maxsize=None)
def _build_external_imgseq_index_cached(
    dataset_name: str | None,
    root_string: str,
    split: str | None,
) -> dict[str, Path]:
    root = Path(root_string)
    if not root.exists():
        raise RuntimeError(f"External f_imgseq root does not exist: {root}")

    candidate_dirs: list[Path] = []
    if root.is_dir():
        candidate_dirs.extend([root, root / "bbx"])
        if split is not None:
            candidate_dirs.extend([root / split, root / split / "bbx"])
        for alias in _dataset_imgseq_aliases(dataset_name):
            candidate_dirs.append(root / alias)
            candidate_dirs.append(root / alias / "bbx")
            if split is not None:
                candidate_dirs.extend(
                    [
                        root / alias / split,
                        root / alias / split / "bbx",
                    ]
                )

    def build_index() -> dict[str, Path]:
        index: dict[str, Path] = {}
        seen_dirs: set[Path] = set()
        aliases = _dataset_imgseq_aliases(dataset_name)
        holoassist_filename_keys = "holoassist" in aliases
        xperience_filename_keys = "xperience" in aliases
        for directory in candidate_dirs:
            if not directory.is_dir():
                continue
            resolved_dir = directory.resolve()
            if resolved_dir in seen_dirs:
                continue
            seen_dirs.add(resolved_dir)
            for pattern in ("*.h5", "*.pt"):
                for path in sorted(directory.glob(pattern)):
                    _register_external_sidecar_key(index, path.stem, path, root)
                    if path.suffix != ".h5":
                        continue
                    # HoloAssist sidecars use the authoritative package join key
                    # as the filename: holoassist_<split>_<seq_idx>.h5.
                    if holoassist_filename_keys and path.stem.startswith("holoassist_"):
                        continue
                    # Xperience sidecars are materialized as
                    # <numeric join_key>.h5. Avoid opening all 132k HDF5 files
                    # merely to rediscover the same key from their attributes.
                    if xperience_filename_keys and path.stem.isdigit():
                        continue
                    # Some keys (notably HOI4D) contain "/" and cannot be
                    # represented by a flat filename. Preserve HDF5 aliases.
                    import h5py

                    with h5py.File(path, "r") as h5_file:
                        if "cache_key" in h5_file.attrs:
                            _register_external_sidecar_key(
                                index,
                                _decode_h5_text_value(h5_file.attrs["cache_key"]),
                                path,
                                root,
                            )
                        if "source_h5" in h5_file.attrs:
                            source_h5 = Path(
                                _decode_h5_text_value(h5_file.attrs["source_h5"])
                            )
                            _register_external_sidecar_key(
                                index,
                                source_h5.stem,
                                path,
                                root,
                            )
        if not index:
            raise RuntimeError(
                f"No external visual sidecar .h5/.pt files found for dataset={dataset_name}, "
                f"split={split} under {root}"
            )
        return index

    return _persistent_sidecar_index(
        kind="imgseq",
        dataset_name=dataset_name,
        root=root,
        split=split,
        candidate_dirs=candidate_dirs,
        builder=build_index,
    )


def build_external_imgseq_index(
    dataset_name: str | None,
    imgseq_root: Path,
    split: str | None,
) -> dict[str, Path]:
    root = Path(imgseq_root).expanduser().resolve()
    return _build_external_imgseq_index_cached(dataset_name, str(root), split)


@lru_cache(maxsize=None)
def _build_external_scene_index_cached(
    dataset_name: str | None,
    root_string: str,
    split: str | None,
) -> dict[str, Path]:
    """Index scene sidecars by their schema-required join-key filenames."""
    root = Path(root_string)
    if not root.exists():
        raise RuntimeError(f"External scene root does not exist: {root}")

    candidate_dirs = [root]
    if split is not None:
        candidate_dirs.append(root / split)
    for alias in _dataset_imgseq_aliases(dataset_name):
        candidate_dirs.append(root / alias)
        if split is not None:
            candidate_dirs.append(root / alias / split)

    def build_index() -> dict[str, Path]:
        index: dict[str, Path] = {}
        seen_dirs: set[Path] = set()
        for directory in candidate_dirs:
            if not directory.is_dir():
                continue
            resolved_dir = directory.resolve()
            if resolved_dir in seen_dirs:
                continue
            seen_dirs.add(resolved_dir)
            for path in sorted(directory.glob("*.h5")):
                _register_external_sidecar_key(index, path.stem, path, root)
        if not index:
            raise RuntimeError(
                f"No external scene .h5 files found for dataset={dataset_name}, "
                f"split={split} under {root}"
            )
        return index

    return _persistent_sidecar_index(
        kind="scene",
        dataset_name=dataset_name,
        root=root,
        split=split,
        candidate_dirs=candidate_dirs,
        builder=build_index,
    )


def build_external_scene_index(
    dataset_name: str | None,
    scene_root: Path,
    split: str | None,
) -> dict[str, Path]:
    root = Path(scene_root).expanduser().resolve()
    return _build_external_scene_index_cached(dataset_name, str(root), split)


def external_imgseq_key_candidates(sample: dict[str, Any], key: str) -> list[str]:
    """Return full-sequence and legacy aliases for an external sidecar."""
    key = str(key)
    candidates = [key]
    window_match = MATERIALIZED_WINDOW_KEY_PATTERN.match(key)
    if window_match is not None:
        candidates.append(window_match.group("base"))

    meta = sample.get("meta", {})
    if isinstance(meta, dict) and "seq_idx" in meta:
        candidates.append(str(meta["seq_idx"]))
    if "_" in key:
        candidates.append(key.rsplit("_", 1)[-1])
    return list(dict.fromkeys(candidates))


def external_sidecar_window_bounds(
    sample: dict[str, Any],
    *,
    external_length: int,
    sample_length: int,
    key: str,
    path: Path,
) -> tuple[int, int]:
    """Map a materialized 120h5 window onto its full-sequence sidecar."""
    if external_length == sample_length:
        return 0, external_length

    meta = sample.get("meta", {})

    def lookup_int(name: str) -> int | None:
        value = sample.get(name)
        if value is None and isinstance(meta, dict):
            value = meta.get(name)
        return int(value) if value is not None else None

    start = lookup_int("window_start")
    end = lookup_int("window_end")
    source_length = lookup_int("source_length")
    if start is None or end is None:
        match = MATERIALIZED_WINDOW_KEY_PATTERN.match(str(key))
        if match is not None:
            start = int(match.group("start"))
            end = int(match.group("end"))

    if start is None or end is None:
        raise RuntimeError(
            f"Length mismatch for external f_imgseq key={key}: "
            f"package={sample_length}, external={external_length}, path={path}; "
            "the package has no window_start/window_end metadata"
        )
    if source_length is not None and source_length != external_length:
        raise RuntimeError(
            f"External sidecar source length mismatch for key={key}: "
            f"package source_length={source_length}, external={external_length}, path={path}"
        )
    if start < 0 or end <= start or end > external_length:
        raise RuntimeError(
            f"Invalid external sidecar window [{start}, {end}) for "
            f"length={external_length}, key={key}, path={path}"
        )
    if end - start != sample_length:
        raise RuntimeError(
            f"External sidecar window length mismatch for key={key}: "
            f"window={end - start}, package={sample_length}, path={path}"
        )
    return start, end


def slice_external_visual_sidecar(
    payload: dict[str, Any],
    start: int,
    end: int,
    external_length: int,
) -> dict[str, Any]:
    """Slice time-major external conditioning tensors without touching metadata."""
    result = dict(payload)
    for key in ("f_imgseq", "bbx_xys"):
        value = result.get(key)
        if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == external_length:
            result[key] = value[start:end].contiguous()
    mask = result.get("mask")
    if isinstance(mask, dict):
        result["mask"] = dict(mask)
        for key, value in mask.items():
            if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == external_length:
                result["mask"][key] = value[start:end].contiguous()
    result["length"] = int(end - start)
    return result


def preserve_reference_visual_condition(sample: dict[str, Any]) -> None:
    """Keep package/reference visibility before attaching detector sidecars.

    Atomic visual sidecars intentionally replace ``bbx_xys`` and the active
    bbox/feature masks.  Infill evaluation still needs the package annotation
    that says whether a hand is actually inside the image; detector misses are
    a different protocol.  Preserve that reference exactly once so downstream
    code can distinguish the two cases after conditioning is replaced.
    """
    mask = sample.setdefault("mask", {})
    if not isinstance(mask, dict):
        raise TypeError(f"Expected sample.mask to be a dict, got {type(mask)!r}")

    if "reference_has_bbx_mask" not in mask:
        reference_mask = mask.get("has_bbx_mask")
        if reference_mask is not None:
            reference_mask = torch.as_tensor(reference_mask).detach().cpu().bool()
            mask["reference_has_bbx_mask"] = reference_mask.clone()

    if "reference_bbx_xys" not in sample and sample.get("bbx_xys") is not None:
        reference_bbx = torch.as_tensor(sample["bbx_xys"]).detach().cpu().float()
        sample["reference_bbx_xys"] = reference_bbx.clone()

