#!/usr/bin/env python3
"""Build and validate per-frame object-coordinate sidecars for sliding windows.

The source HDF5 files are never modified.  A sidecar stores the coordinates
for every source frame, while the loader is expected to read only the row at a
window's start frame.  This first implementation deliberately supports the
datasets for which the exported object poses can be joined by raw frame IDs:
OakInk2Clip and TACO.  HOI4D, ARCTIC and HOT3D are represented conservatively
by a first-frame-only legacy anchor until their original 2-D annotation source
has been verified.

This module is intentionally dependency-light (h5py, numpy, Pillow for
previews).  It is safe to run ``audit`` repeatedly and writes build artifacts
only below ``--output-root``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1"
)
DEFAULT_OBJECT_EXPORT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/object_export"
)
DEFAULT_CONFIG = Path(
    "/inspire/hdd/global_user/ky26130/outputs/runs/"
    "0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_20260910_221702/"
    "resolved_config.yaml"
)

COORD_RE = re.compile(
    r"<\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r"\s*,\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*>"
)
SEQ_RE = re.compile(r"^seq_(\d+)$")


@dataclass(frozen=True)
class SourceSpec:
    name: str
    h5_root: Path
    export_dataset: str | None
    dynamic_kind: str | None


SOURCE_SPECS = (
    SourceSpec(
        "oakink2clip",
        Path(
            "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
            "ego/oakink2clip/train"
        ),
        "oakink2clip",
        "mesh_bbox_center",
    ),
    SourceSpec(
        "taco",
        Path(
            "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
            "ego/taco/train"
        ),
        "taco",
        "object_origin",
    ),
    SourceSpec(
        "hoi4d",
        Path(
            "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
            "ego/hoi4d/train"
        ),
        "hoi4d",
        None,
    ),
    SourceSpec(
        "arctic",
        Path(
            "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
            "staging/arctic_abs40_min60_20260807/ego/arctic/train"
        ),
        None,
        None,
    ),
    SourceSpec(
        "hot3d",
        Path(
            "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
            "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/"
            "hot3d/train"
        ),
        None,
        None,
    ),
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.shape == ():
        return _decode(value.item())
    return value


def _scalar_attr(handle: h5py.File, key: str, default: Any = None) -> Any:
    if key in handle.attrs:
        return _decode(handle.attrs[key])
    if "meta" in handle and isinstance(handle["meta"], h5py.Group):
        meta = handle["meta"]
        if key in meta.attrs:
            return _decode(meta.attrs[key])
        if key in meta and isinstance(meta[key], h5py.Dataset):
            value = meta[key][()]
            if np.asarray(value).shape == ():
                return _decode(value)
    return default


def _text_list(handle: h5py.File, key: str) -> list[str]:
    if key not in handle or not isinstance(handle[key], h5py.Dataset):
        return []
    value = handle[key][()]
    value = np.asarray(value, dtype=object).reshape(-1) if np.asarray(value).ndim else [value]
    return [str(_decode(item)).strip() for item in value if str(_decode(item)).strip()]


def parse_coords(text: str) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in COORD_RE.findall(text)]


def unique_valid_coords(values: list[list[float]]) -> np.ndarray:
    """Match the dataset loader's unique coordinate semantics, fail-closed."""
    result: list[list[float]] = []
    seen: set[tuple[float, float]] = set()
    for value in values:
        if len(value) != 2 or not all(math.isfinite(float(item)) for item in value):
            continue
        point = (float(value[0]), float(value[1]))
        # Coordinates outside the normalized image are retained by the audit
        # metadata but cannot become a valid sidecar condition.
        if point[0] < 0.0 or point[0] >= 1.0 or point[1] < 0.0 or point[1] >= 1.0:
            continue
        key = (round(point[0], 6), round(point[1], 6))
        if key not in seen:
            seen.add(key)
            result.append([point[0], point[1]])
    return np.asarray(result, dtype=np.float32).reshape(-1, 2)


def _read_exclusions(root: Path) -> set[str]:
    path = root / ".excluded_packages.json"
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    names = payload.get("files", [])
    if not isinstance(names, list) or any(not isinstance(item, str) for item in names):
        raise ValueError(f"Invalid exclusion manifest: {path}")
    return {Path(item).name for item in names}


def iter_packages(spec: SourceSpec) -> tuple[list[Path], set[str]]:
    if not spec.h5_root.is_dir():
        return [], set()
    excluded = _read_exclusions(spec.h5_root)
    files = [
        path
        for path in sorted(spec.h5_root.glob("*.h5"))
        if path.name not in excluded
    ]
    return files, excluded


def parse_seq_number(path: Path) -> int | None:
    match = SEQ_RE.fullmatch(path.stem)
    return int(match.group(1)) if match else None


def source_frame_ids(handle: h5py.File, length: int) -> np.ndarray:
    if "meta" in handle and "raw_frame_ids" in handle["meta"]:
        values = np.asarray(handle["meta/raw_frame_ids"][()], dtype=np.int64).reshape(-1)
    elif "meta" in handle and "frame_ids" in handle["meta"]:
        values = np.asarray(handle["meta/frame_ids"][()], dtype=np.int64).reshape(-1)
    else:
        values = np.arange(length, dtype=np.int64)
    if values.shape != (length,):
        raise ValueError(f"frame id shape {values.shape} != ({length},)")
    return values


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _path_fingerprint(path: Path) -> str:
    """Cheap source fingerprint for a large immutable HDF5 package.

    Full HDF5 hashing would reread roughly 125 GB before the pilot/full build
    even starts.  The manifest records the canonical path, size and mtime in
    addition to this digest; validation can be extended with a full hash for a
    selected package when needed.
    """
    stat = path.stat()
    payload = f"{path.resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class MeshBounds:
    def __init__(self, root: Path):
        self.root = root
        self._bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._manifest: dict[str, dict[str, Any]] = {}
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in payload.get("meshes", []):
                if isinstance(item, dict) and item.get("mesh_key"):
                    self._manifest[str(item["mesh_key"])] = item

    def bounds(self, mesh_key: str) -> tuple[np.ndarray, np.ndarray]:
        mesh_key = str(mesh_key)
        if mesh_key in self._bounds:
            return self._bounds[mesh_key]
        item = self._manifest.get(mesh_key)
        if item is None:
            raise KeyError(f"mesh key not found in manifest: {mesh_key}")
        obj_path = self.root / str(item["obj_path"])
        if not obj_path.exists():
            raise FileNotFoundError(obj_path)
        vertices: list[list[float]] = []
        with obj_path.open("r", encoding="utf-8", errors="ignore") as stream:
            for line in stream:
                if line.startswith("v "):
                    fields = line.split()
                    if len(fields) >= 4:
                        try:
                            vertices.append([float(fields[1]), float(fields[2]), float(fields[3])])
                        except ValueError:
                            continue
        if not vertices:
            raise ValueError(f"OBJ has no vertices: {obj_path}")
        values = np.asarray(vertices, dtype=np.float32)
        result = (values.min(axis=0), values.max(axis=0))
        self._bounds[mesh_key] = result
        return result


_MESH_BOUNDS_CACHE: dict[str, MeshBounds] = {}


def _mesh_bounds_for(root: Path) -> MeshBounds:
    key = str(root.resolve())
    cached = _MESH_BOUNDS_CACHE.get(key)
    if cached is None:
        cached = MeshBounds(root)
        _MESH_BOUNDS_CACHE[key] = cached
    return cached


def _project_points(points_camera: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points_camera = np.asarray(points_camera, dtype=np.float32)
    finite = np.isfinite(points_camera).all(axis=-1) & (points_camera[..., 2] > 1e-8)
    uv = np.full(points_camera.shape[:-1] + (2,), np.nan, dtype=np.float32)
    if np.any(finite):
        xyz = points_camera[finite]
        projected = xyz @ np.asarray(K, dtype=np.float32).T
        uv[finite] = projected[:, :2] / projected[:, 2:3]
    return uv, finite


def _read_package_info(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        length = int(_scalar_attr(handle, "length", 0))
        if length <= 0 and "first_img" in handle:
            length = int(handle["first_img"].shape[0]) if handle["first_img"].ndim == 4 else 1
        frame_ids = source_frame_ids(handle, length)
        if "first_img" not in handle:
            raise ValueError("missing first_img")
        image_shape = tuple(int(x) for x in handle["first_img"].shape)
        if len(image_shape) != 3:
            raise ValueError(f"invalid first_img shape: {image_shape}")
        height, width = image_shape[:2]
        K = np.asarray(handle["K_fullimg"][()], dtype=np.float32)
        texts = _text_list(handle, "text_options")
        states = _text_list(handle, "text_option_coord_state")
        with_coord = []
        if len(states) == len(texts):
            with_coord = [text for text, state in zip(texts, states) if state == "with_coord"]
        if not with_coord:
            with_coord = [text for text in texts if parse_coords(text)]
        raw_coords = parse_coords(with_coord[0]) if with_coord else []
        coords = unique_valid_coords(raw_coords)
        stored = None
        if "object_coord_ratio" in handle:
            candidate = np.asarray(handle["object_coord_ratio"][()], dtype=np.float32).reshape(-1, 2)
            if candidate.size:
                stored = candidate
        dataset_id = str(_scalar_attr(handle, "dataset_id", ""))
        join_key = str(_scalar_attr(handle, "join_key", path.stem[4:]))
        meta = {
            "dataset_id": dataset_id,
            "join_key": join_key,
            "seq_idx": _scalar_attr(handle, "seq_idx", None),
            "seq_id": _scalar_attr(handle, "seq_id", None),
            "length": length,
            "image_shape": [height, width],
            "caption": str(_scalar_attr(handle, "caption", "")),
            "text_options": texts,
            "text_option_coord_state": states,
            "old_coords": coords,
            "old_coords_raw": raw_coords,
            "stored_object_coord_ratio": stored.tolist() if stored is not None else None,
            "source_h5": str(path),
            "source_h5_fingerprint": _path_fingerprint(path),
        }
        return {
            "length": length,
            "frame_ids": frame_ids,
            "K": K,
            "height": height,
            "width": width,
            "coords": np.asarray(coords, dtype=np.float32).reshape(-1, 2),
            "texts": texts,
            "meta": meta,
        }


def _export_path(spec: SourceSpec, path: Path, export_root: Path) -> Path | None:
    seq = parse_seq_number(path)
    if seq is None or spec.export_dataset is None:
        return None
    candidate = export_root / "sequences" / spec.export_dataset / "train" / f"seq_{seq}.npz"
    return candidate if candidate.exists() else None


def _normalise_ratio(uv: np.ndarray, width: int, height: int) -> np.ndarray:
    return uv / np.asarray([float(width), float(height)], dtype=np.float32)


def _bind_slots(
    old_coords: np.ndarray,
    first_ratios: np.ndarray,
    instance_keys: np.ndarray,
    *,
    max_distance: float = 0.08,
) -> tuple[list[int | None], list[str]]:
    """Match old prompt slots to exported instances using the verified first frame.

    The result is deliberately fail-closed: duplicate nearest instances or a
    large discrepancy are reported instead of silently sorting objects by x.
    """
    if old_coords.size == 0:
        return [], ["no_old_coordinate_slots"]
    if first_ratios.size == 0:
        return [], ["no_valid_first_frame_instances"]
    selected: list[int | None] = []
    reasons: list[str] = []
    used: set[int] = set()
    for coord in old_coords:
        distances = np.linalg.norm(first_ratios - coord[None, :], axis=1)
        order = np.argsort(distances)
        idx = int(order[0])
        distance = float(distances[idx])
        if not math.isfinite(distance) or distance > max_distance:
            reasons.append(
                f"binding_distance:{distance:.6f}:{coord.tolist()}"
            )
            # Keep the prompt slot as a first-frame legacy anchor.  This is
            # useful for a moving object whose exported pose is missing at the
            # package start, while remaining fail-closed for all nonzero
            # windows (the loader sees coord_valid=False there).
            selected.append(None)
            continue
        if idx in used:
            reasons.append(f"binding_duplicate_instance:{instance_keys[idx]}")
            selected.append(None)
            continue
        if len(order) > 1 and float(distances[int(order[1])]) - distance < 1e-5:
            reasons.append(f"binding_ambiguous:{coord.tolist()}")
            selected.append(None)
            continue
        used.add(idx)
        selected.append(idx)
    return selected, reasons


def _dynamic_sidecar(
    spec: SourceSpec,
    info: dict[str, Any],
    export_path: Path,
    export_root: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    with np.load(export_path, allow_pickle=False) as exported:
        required = {
            "frame_ids",
            "instance_keys",
            "mesh_keys",
            "valid_mask",
            "T_object_to_camera",
        }
        missing = sorted(required - set(exported.files))
        if missing:
            return None, {"status": "export_missing_keys", "missing": missing}
        export_frames = np.asarray(exported["frame_ids"], dtype=np.int64).reshape(-1)
        if not np.array_equal(export_frames, info["frame_ids"]):
            return None, {
                "status": "frame_mismatch",
                "h5_first_last": [int(info["frame_ids"][0]), int(info["frame_ids"][-1])],
                "export_first_last": [int(export_frames[0]), int(export_frames[-1])],
            }
        keys = np.asarray(exported["instance_keys"]).astype(str)
        mesh_keys = np.asarray(exported["mesh_keys"]).astype(str)
        valid_mask = np.asarray(exported["valid_mask"], dtype=bool)
        transforms = np.asarray(exported["T_object_to_camera"], dtype=np.float32)
        if transforms.ndim != 4 or transforms.shape[:2] != valid_mask.shape:
            return None, {"status": "export_shape_error", "transform_shape": list(transforms.shape)}
        if valid_mask.shape[0] != info["length"] or transforms.shape[-2:] != (4, 4):
            return None, {"status": "export_length_or_transform_error"}

        centers = np.zeros((keys.shape[0], 3), dtype=np.float32)
        coordinate_kind = spec.dynamic_kind or "object_origin"
        bounds_cache = _mesh_bounds_for(export_root / "meshes" / str(spec.export_dataset))
        for index, mesh_key in enumerate(mesh_keys.tolist()):
            if spec.dynamic_kind == "mesh_bbox_center":
                try:
                    low, high = bounds_cache.bounds(mesh_key)
                except Exception as exc:  # noqa: BLE001 - package audit continues.
                    return None, {"status": "mesh_missing", "mesh_key": mesh_key, "error": repr(exc)}
                centers[index] = (low + high) / 2.0

        points_camera = np.einsum(
            "tnij,nj->tni", transforms[..., :3, :3], centers
        ) + transforms[..., :3, 3]
        uv, positive_depth = _project_points(points_camera, info["K"])
        ratios = _normalise_ratio(uv, info["width"], info["height"])
        inside = (
            positive_depth
            & np.isfinite(ratios).all(axis=-1)
            & (ratios[..., 0] >= 0.0)
            & (ratios[..., 0] < 1.0)
            & (ratios[..., 1] >= 0.0)
            & (ratios[..., 1] < 1.0)
        )
        frame0_valid = inside[0] & valid_mask[0]
        old_coords = info["coords"]
        if old_coords.size == 0:
            return None, {"status": "no_coordinate_annotation"}
        selected_local, binding_reasons = _bind_slots(
            old_coords,
            ratios[0, frame0_valid],
            keys[frame0_valid],
        )
        valid_indices = np.flatnonzero(frame0_valid)
        selected_indices: list[int | None] = [
            (int(valid_indices[index]) if index is not None else None)
            for index in selected_local
        ]
        # A package may have a valid caption slot whose exported object pose
        # is absent at frame zero.  Keep that slot as a legacy first-frame
        # anchor and mark later rows unavailable instead of dropping the whole
        # action or guessing an identity from x/y order.
        coord_ratio = np.zeros((info["length"], len(selected_indices), 2), dtype=np.float32)
        coord_valid = np.zeros((info["length"], len(selected_indices)), dtype=bool)
        slot_keys: list[str] = []
        slot_kinds: list[str] = []
        for slot, instance_index in enumerate(selected_indices):
            if instance_index is None:
                coord_ratio[0, slot] = old_coords[slot]
                coord_valid[0, slot] = (
                    np.isfinite(old_coords[slot]).all()
                    and np.all(old_coords[slot] >= 0.0)
                    and np.all(old_coords[slot] < 1.0)
                )
                slot_keys.append(f"legacy_slot_{slot}")
                slot_kinds.append("legacy_first_frame_anchor")
            else:
                coord_ratio[:, slot] = ratios[:, instance_index, :]
                coord_valid[:, slot] = inside[:, instance_index] & valid_mask[:, instance_index]
                slot_keys.append(str(keys[instance_index]))
                slot_kinds.append(str(coordinate_kind))
        if not np.isfinite(coord_ratio[coord_valid]).all():
            return None, {"status": "nonfinite_projected_coordinate"}
        status = "dynamic_verified" if all(index is not None for index in selected_indices) else "partial_dynamic_legacy"
        payload = {
            "source_frame_ids": info["frame_ids"],
            "coord_ratio": coord_ratio,
            "coord_valid": coord_valid,
            "instance_ids": np.asarray(slot_keys),
            "coordinate_kind": np.asarray(slot_kinds),
            "meta_json": json.dumps(
                {
                    "schema": "genhand-sliding-coordinate-sidecar-v1",
                    "dataset": spec.name,
                    "split": "train",
                    "status": "dynamic_verified_first_frame_binding",
                    "source_h5": info["meta"]["source_h5"],
                    "source_h5_fingerprint": info["meta"]["source_h5_fingerprint"],
                    "export_npz": str(export_path),
                    "export_npz_sha256": _sha256_file(export_path),
                    "length": info["length"],
                    "image_shape": [info["height"], info["width"]],
                    "image_convention": "H5 first_img/K_fullimg; ratio=(u/W,v/H)",
                    "coordinate_kind": slot_kinds,
                    "instance_ids": slot_keys,
                    "binding_reasons": binding_reasons,
                    "prompt_old_coords": old_coords.tolist(),
                    "frame_ids_first_last": [int(info["frame_ids"][0]), int(info["frame_ids"][-1])],
                },
                sort_keys=True,
            ),
        }
        row = {
            "status": status,
            "coordinate_kind": ",".join(sorted(set(slot_kinds))),
            "num_frames": int(info["length"]),
            "num_slots": int(len(selected_indices)),
            "valid_rows": int(coord_valid.sum()),
            "total_rows": int(coord_valid.size),
            "first_frame_max_binding_error": float(
                np.max(
                    np.linalg.norm(
                        np.asarray(
                            [
                                ratios[0, instance_index] - old_coords[slot]
                                for slot, instance_index in enumerate(selected_indices)
                                if instance_index is not None
                            ],
                            dtype=np.float32,
                        ),
                        axis=-1,
                    )
                )
                if any(index is not None for index in selected_indices)
                else 0.0
            ),
            "instance_ids": slot_keys,
            "binding_reasons": binding_reasons,
            "dynamic_slot_count": int(sum(index is not None for index in selected_indices)),
            "legacy_slot_count": int(sum(index is None for index in selected_indices)),
        }
        return payload, row


def _static_sidecar(spec: SourceSpec, info: dict[str, Any], reason: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    coords = info["coords"]
    if coords.size == 0:
        stored = info.get("stored_object_coord_ratio")
        if stored is not None:
            coords = np.asarray(stored, dtype=np.float32).reshape(-1, 2)
    if coords.size == 0:
        return None, {"status": "no_coordinate_annotation", "reason": reason}
    length = int(info["length"])
    coord_ratio = np.zeros((length, coords.shape[0], 2), dtype=np.float32)
    coord_valid = np.zeros((length, coords.shape[0]), dtype=bool)
    coord_ratio[0] = coords
    coord_valid[0] = np.isfinite(coords).all(axis=-1) & (coords >= 0.0).all(axis=-1) & (coords < 1.0).all(axis=-1)
    instance_ids = np.asarray([f"legacy_slot_{index}" for index in range(coords.shape[0])])
    kind = "legacy_first_frame_anchor"
    payload = {
        "source_frame_ids": info["frame_ids"],
        "coord_ratio": coord_ratio,
        "coord_valid": coord_valid,
        "instance_ids": instance_ids,
        "coordinate_kind": np.asarray([kind] * len(instance_ids)),
        "meta_json": json.dumps(
            {
                "schema": "genhand-sliding-coordinate-sidecar-v1",
                "dataset": spec.name,
                "split": "train",
                "status": "legacy_first_frame_only",
                "reason": reason,
                "source_h5": info["meta"]["source_h5"],
                "source_h5_fingerprint": info["meta"]["source_h5_fingerprint"],
                "length": length,
                "image_shape": [info["height"], info["width"]],
                "image_convention": "H5 first_img/K_fullimg; ratio=(u/W,v/H)",
                "coordinate_kind": kind,
                "instance_ids": instance_ids.tolist(),
                "prompt_old_coords": coords.tolist(),
            },
            sort_keys=True,
        ),
    }
    return payload, {
        "status": "static_first_frame_only",
        "coordinate_kind": kind,
        "num_frames": length,
        "num_slots": int(coords.shape[0]),
        "valid_rows": int(coord_valid.sum()),
        "total_rows": int(coord_valid.size),
        "instance_ids": instance_ids.tolist(),
    }


def _sidecar_path(output_root: Path, spec: SourceSpec, h5_path: Path) -> Path:
    return output_root / "sources" / spec.name / "train" / f"{h5_path.stem}.npz"


def _write_npz_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="coord-write-", dir=str(path.parent)))
    try:
        temp_path = temp_dir / path.name
        np.savez_compressed(temp_path, **payload)
        os.replace(temp_path, path)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _select_pilot(paths: list[Path], count: int | None) -> list[Path]:
    if count is None or count <= 0 or len(paths) <= count:
        return paths
    indices = np.linspace(0, len(paths) - 1, count, dtype=np.int64)
    return [paths[int(index)] for index in np.unique(indices)]


def _source_rows(
    spec: SourceSpec,
    paths: list[Path],
    *,
    export_root: Path,
    output_root: Path,
    write: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        base = {
            "dataset": spec.name,
            "split": "train",
            "package": path.name,
            "package_path": str(path),
            "seq_number": parse_seq_number(path),
        }
        try:
            info = _read_package_info(path)
        except Exception as exc:  # noqa: BLE001 - report all bad packages.
            rows.append({**base, "status": "read_error", "error": repr(exc)})
            continue
        base.update(
            {
                "join_key": info["meta"]["join_key"],
                "length": info["length"],
                "raw_first_frame": int(info["frame_ids"][0]) if info["length"] else None,
                "old_coord_count": int(info["coords"].shape[0]),
                "old_coord_count_raw": len(info["meta"].get("old_coords_raw", [])),
                "old_coords": info["coords"].tolist(),
                "old_coords_raw": info["meta"].get("old_coords_raw", []),
                "image_shape": [info["height"], info["width"]],
            }
        )
        payload = None
        if spec.dynamic_kind is not None:
            export_path = _export_path(spec, path, export_root)
            if export_path is None:
                row = {**base, "status": "missing_export"}
            else:
                payload, row = _dynamic_sidecar(spec, info, export_path, export_root)
                row = {**base, **row, "export_path": str(export_path)}
        else:
            payload, row = _static_sidecar(spec, info, "original per-frame source not yet verified")
            row = {**base, **row}
        if payload is not None and write:
            sidecar_path = _sidecar_path(output_root, spec, path)
            _write_npz_atomic(sidecar_path, payload)
            row["sidecar"] = str(sidecar_path)
            row["sidecar_sha256"] = _sha256_file(sidecar_path)
            row["sidecar_size_bytes"] = sidecar_path.stat().st_size
        rows.append(row)
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load_manifest(root: Path) -> dict[str, Any]:
    path = root / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    total_bytes = 0
    total_frames = 0
    valid_rows = 0
    total_rows = 0
    for row in rows:
        status = str(row.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
        total_frames += int(row.get("length", row.get("num_frames", 0)) or 0)
        valid_rows += int(row.get("valid_rows", 0) or 0)
        total_rows += int(row.get("total_rows", 0) or 0)
        total_bytes += int(row.get("sidecar_size_bytes", 0) or 0)
    return {
        "package_count": len(rows),
        "status_counts": dict(sorted(counts.items())),
        "total_source_frames": total_frames,
        "coord_valid_rows": valid_rows,
        "coord_total_rows": total_rows,
        "coord_valid_fraction": valid_rows / total_rows if total_rows else 0.0,
        "sidecar_bytes": total_bytes,
    }


def command_audit(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    by_source: dict[str, Any] = {}
    for spec in SOURCE_SPECS:
        if args.datasets and spec.name not in args.datasets:
            continue
        paths, excluded = iter_packages(spec)
        if args.limit_per_dataset is not None:
            paths = paths[: args.limit_per_dataset]
        source_rows = _source_rows(
            spec,
            paths,
            export_root=args.object_export_root,
            output_root=args.output_root,
            write=False,
        )
        rows.extend(source_rows)
        by_source[spec.name] = {
            "source_root": str(spec.h5_root),
            "excluded_files": sorted(excluded),
            "inventory": _aggregate(source_rows),
        }
        print(f"[audit] {spec.name}: {_aggregate(source_rows)}", flush=True)
    payload = {
        "schema": "genhand-sliding-coordinate-audit-v1",
        "mode": "audit",
        "baseline_config": str(args.baseline_config),
        "object_export_root": str(args.object_export_root),
        "sources": by_source,
        "rows": rows,
    }
    _write_json(args.output_root / "reports" / "inventory.json", payload)
    print(f"[audit] wrote {args.output_root / 'reports' / 'inventory.json'}", flush=True)
    return 0


def command_build(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    by_source: dict[str, Any] = {}
    for spec in SOURCE_SPECS:
        if args.datasets and spec.name not in args.datasets:
            continue
        paths, excluded = iter_packages(spec)
        paths = _select_pilot(paths, args.pilot_per_source)
        source_rows = _source_rows(
            spec,
            paths,
            export_root=args.object_export_root,
            output_root=args.output_root,
            write=True,
        )
        rows.extend(source_rows)
        by_source[spec.name] = {
            "source_root": str(spec.h5_root),
            "excluded_files": sorted(excluded),
            "inventory": _aggregate(source_rows),
        }
        print(f"[build] {spec.name}: {_aggregate(source_rows)}", flush=True)
    scope = "pilot" if args.pilot_per_source else "full"
    payload = {
        "schema": "genhand-sliding-coordinate-sidecar-v1",
        "mode": "build",
        "scope": scope,
        "baseline_config": str(args.baseline_config),
        "baseline_config_sha256": _sha256_file(args.baseline_config) if args.baseline_config.exists() else None,
        "object_export_root": str(args.object_export_root),
        "sources": by_source,
        "rows": rows,
        "summary": _aggregate(rows),
        "complete": True,
    }
    _write_json(args.output_root / "manifest.json", payload)
    _write_json(args.output_root / "reports" / "coverage.json", payload["summary"] | {"sources": by_source})
    print(f"[build] wrote {args.output_root / 'manifest.json'}", flush=True)
    return 0


def _validate_sidecar(path: Path, row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {"source_frame_ids", "coord_ratio", "coord_valid", "instance_ids", "coordinate_kind", "meta_json"}
            errors.extend(f"missing:{key}" for key in sorted(required - set(data.files)))
            if errors:
                return errors
            frame_ids = np.asarray(data["source_frame_ids"])
            coords = np.asarray(data["coord_ratio"])
            valid = np.asarray(data["coord_valid"])
            instances = np.asarray(data["instance_ids"])
            kinds = np.asarray(data["coordinate_kind"])
            if frame_ids.ndim != 1:
                errors.append(f"frame_ids_shape:{frame_ids.shape}")
            if coords.ndim != 3 or coords.shape[-1] != 2:
                errors.append(f"coord_shape:{coords.shape}")
            if valid.shape != coords.shape[:2]:
                errors.append(f"valid_shape:{valid.shape}!={coords.shape[:2]}")
            if instances.shape != (coords.shape[1],):
                errors.append(f"instance_shape:{instances.shape}")
            if kinds.shape != (coords.shape[1],):
                errors.append(f"coordinate_kind_shape:{kinds.shape}")
            if frame_ids.shape[0] != int(row.get("length", frame_ids.shape[0])):
                errors.append(f"length:{frame_ids.shape[0]}!={row.get('length')}")
            if not np.isfinite(coords[valid]).all():
                errors.append("nonfinite_valid_coord")
            if np.any(coords[valid] < 0.0) or np.any(coords[valid] >= 1.0):
                errors.append("valid_coord_out_of_range")
            if frame_ids.size and np.any(np.diff(frame_ids.astype(np.int64)) < 0):
                errors.append("frame_ids_not_monotonic")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"read_error:{type(exc).__name__}:{exc}")
    return errors


def command_validate(args: argparse.Namespace) -> int:
    root = args.root or args.output_root
    manifest = _load_manifest(root)
    errors: list[dict[str, Any]] = []
    checked = 0
    for row in manifest.get("rows", []):
        sidecar = row.get("sidecar")
        if not sidecar:
            continue
        path = Path(sidecar)
        if not path.is_absolute():
            path = root / path
        checked += 1
        row_errors = _validate_sidecar(path, row)
        if row_errors:
            errors.append({"sidecar": str(path), "errors": row_errors})
    payload = {
        "schema": "genhand-sliding-coordinate-validation-v1",
        "root": str(root),
        "checked": checked,
        "error_count": len(errors),
        "errors": errors,
        "ok": not errors and bool(manifest.get("complete", False)),
    }
    _write_json(root / "reports" / "validation.json", payload)
    print(f"[validate] checked={checked} errors={len(errors)} ok={payload['ok']}", flush=True)
    return 0 if payload["ok"] else 1


def _draw_preview(image: np.ndarray, coords: np.ndarray, valid: np.ndarray, title: str, output: Path) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    array = np.asarray(image)
    if array.ndim != 3:
        return
    canvas = Image.fromarray(array[..., :3].astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    for index, (point, is_valid) in enumerate(zip(coords, valid)):
        if not bool(is_valid):
            continue
        x = float(point[0]) * width
        y = float(point[1]) * height
        radius = max(3, int(round(min(width, height) * 0.012)))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(255, 30, 30), outline=(255, 255, 255), width=2)
        draw.text((x + radius + 2, y - radius), str(index), fill=(255, 255, 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def command_visualize(args: argparse.Namespace) -> int:
    root = args.root or args.output_root
    manifest = _load_manifest(root)
    rows = [row for row in manifest.get("rows", []) if row.get("sidecar")]
    rows = rows[: max(0, int(args.max_windows))]
    rendered = 0
    for row in rows:
        sidecar = Path(row["sidecar"])
        with np.load(sidecar, allow_pickle=False) as data:
            coords = np.asarray(data["coord_ratio"])[0]
            valid = np.asarray(data["coord_valid"])[0]
        image_path = Path(row["package_path"])
        try:
            with h5py.File(image_path, "r") as handle:
                image = np.asarray(handle["first_img"][()])
        except Exception:
            continue
        output = root / "previews" / str(row["dataset"]) / f"{Path(row['package']).stem}.png"
        _draw_preview(image, coords, valid, str(row.get("join_key", "")), output)
        rendered += 1
    report = {"requested": int(args.max_windows), "rendered": rendered, "root": str(root)}
    _write_json(root / "reports" / "visualize.json", report)
    print(f"[visualize] rendered={rendered}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--object-export-root", type=Path, default=DEFAULT_OBJECT_EXPORT_ROOT)
    parser.add_argument("--baseline-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", nargs="+", choices=[spec.name for spec in SOURCE_SPECS], default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--limit-per-dataset", type=int, default=None)
    audit.set_defaults(function=command_audit)

    build = subparsers.add_parser("build")
    build.add_argument("--pilot-per-source", type=int, default=None)
    build.set_defaults(function=command_build)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--root", type=Path, default=None)
    validate.set_defaults(function=command_validate)

    visualize = subparsers.add_parser("visualize")
    visualize.add_argument("--root", type=Path, default=None)
    visualize.add_argument("--max-windows", type=int, default=80)
    visualize.set_defaults(function=command_visualize)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if getattr(args, "root", None) is not None:
        args.output_root = args.root
    args.output_root = args.output_root.expanduser()
    args.object_export_root = args.object_export_root.expanduser()
    args.baseline_config = args.baseline_config.expanduser()
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
