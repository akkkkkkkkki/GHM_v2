#!/usr/bin/env python3
"""Compare packed-dataset extrinsics in one Rerun recording.

The packed ``T_w2c_raw`` matrices are interpreted as::

    p_camera = T_w2c_raw @ p_world

For every sequence, camera 0 is used as the comparison frame:

    T_cam0_from_camt = T_w2c_raw[0] @ inv(T_w2c_raw[t])

No unit or scale normalization is applied. All distances are reported and
visualized in the source values, which are expected to be meters.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


ROOT_DIR = Path(__file__).resolve().parents[2]

PALETTE = (
    (31, 119, 180, 255),
    (255, 127, 14, 255),
    (44, 160, 44, 255),
    (214, 39, 40, 255),
    (148, 103, 189, 255),
    (140, 86, 75, 255),
    (227, 119, 194, 255),
    (127, 127, 127, 255),
    (188, 189, 34, 255),
    (23, 190, 207, 255),
)


@dataclass(frozen=True)
class Source:
    name: str
    data_dir: Path


@dataclass
class SequenceData:
    source: Source
    sample_path: Path
    label: str
    extrinsics_key: str
    T_w2c: Any
    K: Any | None
    image_size: tuple[int, int] | None
    roots_c: Any | None
    roots_w: Any | None
    root_source: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Put camera trajectories from multiple packed datasets into a single "
            "Rerun recording. T_w2c_raw is treated as world-to-camera; every "
            "sequence is additionally expressed in its own camera-0 frame."
        )
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Packed data directory. Repeat once per dataset.",
    )
    parser.add_argument(
        "--sample",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Specific .h5/.pt sample. Repeat once per dataset.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML containing data.train_sources/data.val_sources.",
    )
    parser.add_argument("--split", choices=("train", "val", "all"), default="train")
    parser.add_argument(
        "--source-name-regex",
        default=None,
        help="Only retain config/source names matching this regular expression.",
    )
    parser.add_argument(
        "--sequences-per-source",
        type=int,
        default=1,
        help="Number of randomly selected sequences per source.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=120,
        help="Uniformly subsample longer extrinsic sequences. <=0 keeps all frames.",
    )
    parser.add_argument(
        "--frustum-depth",
        type=float,
        default=0.20,
        help="Camera frustum depth in source units (expected meters).",
    )
    parser.add_argument(
        "--grid-extent",
        type=float,
        default=1.0,
        help="Half-extent of the cam0 XZ reference grid in meters.",
    )
    parser.add_argument(
        "--grid-step",
        type=float,
        default=0.25,
        help="Spacing of the cam0 XZ reference grid in meters.",
    )
    parser.add_argument(
        "--no-hand-roots",
        action="store_true",
        help="Do not log MANO translation/root trajectories when present.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT_DIR / "tmp" / "rerun_extrinsics_compare" / "comparison.rrd",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="JSON summary path; defaults to OUT with a .json suffix.",
    )
    parser.add_argument("--spawn", action="store_true", help="Open a Rerun viewer too.")
    parser.add_argument("--app-id", default="gen_hand_extrinsics_compare")
    return parser.parse_args()


def parse_named_path(value: str, option: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"{option} expects NAME=PATH, got {value!r}")
    name, raw_path = value.split("=", 1)
    name = name.strip()
    raw_path = raw_path.strip()
    if not name or not raw_path:
        raise ValueError(f"{option} expects non-empty NAME=PATH, got {value!r}")
    return name, Path(raw_path).expanduser()


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required when --config is used") from exc
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def sources_from_config(path: Path, split: str) -> list[Source]:
    cfg = load_yaml(path)
    data = cfg.get("data") or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: data must be a mapping")
    keys = []
    if split in {"train", "all"}:
        keys.append("train_sources")
    if split in {"val", "all"}:
        keys.append("val_sources")
    out: list[Source] = []
    for key in keys:
        entries = data.get(key) or []
        if not isinstance(entries, list):
            raise ValueError(f"{path}: data.{key} must be a list")
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict) or not entry.get("data_dir"):
                continue
            name = str(entry.get("name") or f"{key}_{index}")
            out.append(Source(name=name, data_dir=Path(str(entry["data_dir"])).expanduser()))
    return out


def resolve_inputs(args: argparse.Namespace) -> tuple[list[Source], list[tuple[str, Path]]]:
    sources = [Source(*parse_named_path(value, "--source")) for value in args.source]
    if args.config is not None:
        sources.extend(sources_from_config(args.config.expanduser(), args.split))
    samples = [parse_named_path(value, "--sample") for value in args.sample]

    if args.source_name_regex:
        pattern = re.compile(args.source_name_regex)
        sources = [source for source in sources if pattern.search(source.name)]
        samples = [(name, path) for name, path in samples if pattern.search(name)]

    unique_sources: dict[tuple[str, Path], Source] = {}
    for source in sources:
        key = (source.name, source.data_dir.resolve())
        unique_sources[key] = Source(source.name, source.data_dir.resolve())
    sources = list(unique_sources.values())
    samples = [(name, path.resolve()) for name, path in samples]
    if not sources and not samples:
        raise ValueError("Pass at least one --source, --sample, or --config")
    return sources, samples


def sample_files(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")
    return sorted(
        path
        for suffix in ("*.h5", "*.pt")
        for path in data_dir.glob(suffix)
        if path.is_file()
    )


def choose_samples(
    sources: Sequence[Source],
    explicit: Sequence[tuple[str, Path]],
    count: int,
    seed: int,
) -> list[tuple[Source, Path]]:
    if count <= 0:
        raise ValueError("--sequences-per-source must be positive")
    rng = random.Random(seed)
    selected: list[tuple[Source, Path]] = []
    for source in sources:
        candidates = sample_files(source.data_dir)
        if not candidates:
            raise FileNotFoundError(f"No .h5/.pt samples in {source.data_dir}")
        take = min(count, len(candidates))
        for path in sorted(rng.sample(candidates, take)):
            selected.append((source, path))
    for name, path in explicit:
        if not path.is_file():
            raise FileNotFoundError(f"Sample does not exist: {path}")
        selected.append((Source(name=name, data_dir=path.parent), path))
    return selected


def decode_scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        try:
            return decode_scalar(value.item())
        except (TypeError, ValueError):
            pass
    return value


def h5_value(handle: Any, key: str) -> Any | None:
    if key not in handle:
        return None
    return handle[key][...]


def h5_image_size(handle: Any) -> tuple[int, int] | None:
    for key in ("imgseq", "first_img"):
        if key not in handle:
            continue
        shape = tuple(handle[key].shape)
        if len(shape) == 4:
            shape = shape[1:]
        if len(shape) != 3:
            continue
        if shape[-1] in (3, 4):
            return int(shape[1]), int(shape[0])
        if shape[0] in (3, 4):
            return int(shape[2]), int(shape[1])
    return None


def normalize_root_shape(value: Any | None, length: int, np: Any) -> Any | None:
    if value is None:
        return None
    roots = np.asarray(value, dtype=np.float64)
    while roots.ndim > 3 and roots.shape[0] == 1:
        roots = roots[0]
    if roots.ndim == 2 and roots.shape[-1] == 3:
        roots = roots[:, None, :]
    if roots.ndim != 3 or roots.shape[-1] != 3:
        return None
    return roots[:length]


def sanitize_entity(value: str) -> str:
    value = value.replace("/", "_").replace("\\", "_")
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", value).strip("_") or "unnamed"


def load_h5_sequence(source: Source, path: Path, include_roots: bool) -> SequenceData:
    import h5py
    import numpy as np

    with h5py.File(path, "r") as handle:
        extrinsics_key = next((key for key in ("T_w2c_raw", "T_w2c") if key in handle), None)
        if extrinsics_key is None:
            raise KeyError(f"{path}: missing T_w2c_raw and T_w2c")
        T_w2c = np.asarray(handle[extrinsics_key][...], dtype=np.float64)
        K = h5_value(handle, "K_fullimg")
        image_size = h5_image_size(handle)
        roots_c = None
        roots_w = None
        root_source = None
        if include_roots:
            joints_c = h5_value(handle, "joints_3d_c")
            joints_w = h5_value(handle, "joints_3d_w")
            if joints_c is not None and joints_w is not None:
                roots_c = np.asarray(joints_c)[..., 0, :]
                roots_w = np.asarray(joints_w)[..., 0, :]
                root_source = "joints_3d wrist (joint 0)"
            else:
                roots_c = h5_value(handle, "mano_params_c/transl")
                roots_w = h5_value(handle, "mano_params_w/transl")
                if roots_c is not None or roots_w is not None:
                    root_source = "MANO transl (diagnostic only; offsets may differ)"
        dataset_id = None
        if "meta" in handle and "dataset_id" in handle["meta"]:
            dataset_id = decode_scalar(handle["meta/dataset_id"][()])
        dataset_id = str(dataset_id or source.name)

    T_w2c = normalize_extrinsics(T_w2c, np)
    length = len(T_w2c)
    roots_c = normalize_root_shape(roots_c, length, np)
    roots_w = normalize_root_shape(roots_w, length, np)
    label = sanitize_entity(f"{dataset_id}__{path.stem}")
    return SequenceData(
        source=source,
        sample_path=path,
        label=label,
        extrinsics_key=extrinsics_key,
        T_w2c=T_w2c,
        K=None if K is None else np.asarray(K, dtype=np.float64),
        image_size=image_size,
        roots_c=roots_c,
        roots_w=roots_w,
        root_source=root_source,
    )


def nested_get(mapping: dict[str, Any], keys: Sequence[str]) -> Any | None:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def as_numpy(value: Any, np: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def load_pt_sequence(source: Source, path: Path, include_roots: bool) -> SequenceData:
    try:
        import numpy as np
        import torch
    except ImportError as exc:
        raise RuntimeError("Loading .pt samples requires numpy and torch") from exc
    try:
        sample = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        sample = torch.load(path, map_location="cpu")
    if not isinstance(sample, dict):
        raise ValueError(f"{path}: expected a sample dictionary")
    extrinsics_key = next((key for key in ("T_w2c_raw", "T_w2c") if key in sample), None)
    if extrinsics_key is None:
        raise KeyError(f"{path}: missing T_w2c_raw and T_w2c")
    T_w2c = normalize_extrinsics(as_numpy(sample[extrinsics_key], np), np)
    roots_c = None
    roots_w = None
    root_source = None
    if include_roots:
        joints_c = sample.get("joints_3d_c")
        joints_w = sample.get("joints_3d_w")
        if joints_c is not None and joints_w is not None:
            roots_c = as_numpy(joints_c, np)[..., 0, :]
            roots_w = as_numpy(joints_w, np)[..., 0, :]
            root_source = "joints_3d wrist (joint 0)"
        else:
            roots_c = nested_get(sample, ("mano_params_c", "transl"))
            roots_w = nested_get(sample, ("mano_params_w", "transl"))
            if roots_c is not None or roots_w is not None:
                root_source = "MANO transl (diagnostic only; offsets may differ)"
    meta = sample.get("meta") if isinstance(sample.get("meta"), dict) else {}
    dataset_id = decode_scalar(meta.get("dataset_id")) if isinstance(meta, dict) else None
    return SequenceData(
        source=source,
        sample_path=path,
        label=sanitize_entity(f"{dataset_id or source.name}__{path.stem}"),
        extrinsics_key=extrinsics_key,
        T_w2c=T_w2c,
        K=None if sample.get("K_fullimg") is None else as_numpy(sample["K_fullimg"], np),
        image_size=None,
        roots_c=normalize_root_shape(roots_c, len(T_w2c), np),
        roots_w=normalize_root_shape(roots_w, len(T_w2c), np),
        root_source=root_source,
    )


def load_sequence(source: Source, path: Path, include_roots: bool) -> SequenceData:
    if path.suffix.lower() == ".h5":
        return load_h5_sequence(source, path, include_roots)
    if path.suffix.lower() == ".pt":
        return load_pt_sequence(source, path, include_roots)
    raise ValueError(f"Unsupported sample type: {path}")


def normalize_extrinsics(value: Any, np: Any) -> Any:
    T = np.asarray(value, dtype=np.float64)
    while T.ndim > 3 and T.shape[0] == 1:
        T = T[0]
    if T.ndim == 2:
        T = T[None]
    if T.ndim != 3 or T.shape[-2:] != (4, 4) or len(T) == 0:
        raise ValueError(f"Expected non-empty (F,4,4) extrinsics, got {T.shape}")
    if not np.isfinite(T).all():
        raise ValueError("Extrinsics contain NaN or Inf")
    return T


def uniform_indices(length: int, max_frames: int, np: Any) -> Any:
    if max_frames <= 0 or length <= max_frames:
        return np.arange(length, dtype=np.int64)
    return np.unique(np.linspace(0, length - 1, max_frames).round().astype(np.int64))


def cam0_from_cameras(T_w2c: Any, np: Any) -> Any:
    return T_w2c[:1] @ np.linalg.inv(T_w2c)


def raw_camera_poses(T_w2c: Any, np: Any) -> Any:
    return np.linalg.inv(T_w2c)


def transform_points(T_dst_src: Any, points_src: Any, np: Any) -> Any:
    points = np.asarray(points_src, dtype=np.float64)
    return np.einsum("...ij,...pj->...pi", T_dst_src[..., :3, :3], points) + T_dst_src[
        ..., :3, 3
    ][..., None, :]


def transform_camera_roots_to_cam0(roots_c: Any, T_c0_ct: Any, np: Any) -> Any:
    length = min(len(roots_c), len(T_c0_ct))
    return transform_points(T_c0_ct[:length], roots_c[:length], np)


def transform_world_roots_to_cam0(roots_w: Any, T_w2c0: Any, np: Any) -> Any:
    roots = np.asarray(roots_w, dtype=np.float64)
    return np.einsum("ij,...j->...i", T_w2c0[:3, :3], roots) + T_w2c0[:3, 3]


def rotation_angles(R: Any, np: Any) -> Any:
    trace = np.trace(R, axis1=-2, axis2=-1)
    cosine = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return np.arccos(cosine)


def percentile_payload(values: Any, np: Any) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return {"min": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "min": float(np.min(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def sequence_summary(sequence: SequenceData, np: Any) -> dict[str, Any]:
    T = sequence.T_w2c
    R = T[:, :3, :3]
    c2w = raw_camera_poses(T, np)
    c0 = cam0_from_cameras(T, np)
    centers_raw = c2w[:, :3, 3]
    centers_c0 = c0[:, :3, 3]
    steps = np.linalg.norm(np.diff(centers_c0, axis=0), axis=-1)
    path_length = float(np.sum(steps))
    displacement = np.linalg.norm(centers_c0 - centers_c0[:1], axis=-1)
    det = np.linalg.det(R)
    ortho = np.linalg.norm(np.swapaxes(R, -1, -2) @ R - np.eye(3), axis=(-2, -1))
    bottom = np.linalg.norm(T[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0]), axis=-1)
    relative_rotation = rotation_angles(c0[:, :3, :3], np)
    result: dict[str, Any] = {
        "source": sequence.source.name,
        "sample": str(sequence.sample_path),
        "extrinsics_key": sequence.extrinsics_key,
        "frames": int(len(T)),
        "assumption": "p_camera = T_w2c @ p_world; source distance unit kept unchanged",
        "rotation_det": percentile_payload(det, np),
        "rotation_orthogonality_error": percentile_payload(ortho, np),
        "homogeneous_bottom_row_error": percentile_payload(bottom, np),
        "camera_step": percentile_payload(steps, np),
        "trajectory_path_length": path_length,
        "max_displacement_from_cam0": float(np.max(displacement)),
        "relative_rotation_deg": percentile_payload(np.rad2deg(relative_rotation), np),
        "raw_camera_center_xyz_min": centers_raw.min(axis=0).tolist(),
        "raw_camera_center_xyz_max": centers_raw.max(axis=0).tolist(),
    }
    if sequence.roots_c is not None:
        result["root_source"] = sequence.root_source
        roots_c0 = transform_camera_roots_to_cam0(sequence.roots_c, c0, np)
        distance = np.linalg.norm(roots_c0 - centers_c0[: len(roots_c0), None, :], axis=-1)
        result["camera_to_hand_root_distance"] = percentile_payload(distance, np)
    roots_are_comparable = bool(
        sequence.root_source and sequence.root_source.startswith("joints_3d")
    )
    if roots_are_comparable and sequence.roots_c is not None and sequence.roots_w is not None:
        length = min(len(sequence.roots_c), len(sequence.roots_w), len(c0))
        roots_from_c = transform_camera_roots_to_cam0(sequence.roots_c[:length], c0[:length], np)
        roots_from_w = transform_world_roots_to_cam0(
            sequence.roots_w[:length], T[0], np
        )
        valid = np.isfinite(roots_from_c).all(axis=-1) & np.isfinite(roots_from_w).all(axis=-1)
        if np.any(valid):
            result["hand_root_camera_vs_world_l2"] = percentile_payload(
                np.linalg.norm(roots_from_c[valid] - roots_from_w[valid], axis=-1), np
            )
    return result


def select_K(sequence: SequenceData, index: int, np: Any) -> Any | None:
    if sequence.K is None:
        return None
    K = np.asarray(sequence.K, dtype=np.float64)
    if K.shape == (3, 3):
        return K
    if K.ndim == 3 and K.shape[-2:] == (3, 3):
        return K[min(index, len(K) - 1)]
    return None


def local_frustum(
    K: Any | None,
    image_size: tuple[int, int] | None,
    depth: float,
    np: Any,
) -> Any:
    if K is not None and image_size is not None:
        width, height = image_size
        uv = np.array(
            [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]]
        )
        corners = np.empty((4, 3), dtype=np.float64)
        corners[:, 0] = (uv[:, 0] - K[0, 2]) / max(abs(float(K[0, 0])), 1e-8) * depth
        corners[:, 1] = (uv[:, 1] - K[1, 2]) / max(abs(float(K[1, 1])), 1e-8) * depth
        corners[:, 2] = depth
    else:
        half = depth * 0.55
        corners = np.array(
            [
                [-half, -half, depth],
                [half, -half, depth],
                [half, half, depth],
                [-half, half, depth],
            ],
            dtype=np.float64,
        )
    return np.concatenate([np.zeros((1, 3), dtype=np.float64), corners], axis=0)


def frustum_strips_world(points: Any, np: Any) -> list[Any]:
    origin = points[0]
    corners = points[1:]
    return [
        np.stack([origin, corner]) for corner in corners
    ] + [np.concatenate([corners, corners[:1]], axis=0)]


def trajectory_strips(points: Any, np: Any) -> list[Any]:
    points = np.asarray(points, dtype=np.float32)
    return [points] if len(points) >= 2 else []


def grid_strips(extent: float, step: float, np: Any) -> list[Any]:
    if extent <= 0 or step <= 0:
        return []
    count = int(math.floor(extent / step))
    values = np.arange(-count, count + 1, dtype=np.float64) * step
    strips = []
    for value in values:
        strips.append(np.array([[-extent, 0.0, value], [extent, 0.0, value]]))
        strips.append(np.array([[value, 0.0, -extent], [value, 0.0, extent]]))
    return strips


def import_rerun() -> Any:
    try:
        import rerun as rr
    except ImportError:
        try:
            import rerun_sdk as rr
        except ImportError as exc:
            raise RuntimeError("Install rerun-sdk in the active environment") from exc
    return rr


def rr_log(rr: Any, path: str, archetype: Any, *, static: bool = False) -> None:
    try:
        rr.log(path, archetype, static=static)
    except TypeError:
        rr.log(path, archetype)


def rr_line_strips(
    rr: Any,
    path: str,
    strips: Iterable[Any],
    color: tuple[int, int, int, int],
    radius: float = 0.002,
    *,
    static: bool = True,
) -> None:
    import numpy as np

    strips = [np.asarray(strip, dtype=np.float32) for strip in strips if len(strip) >= 2]
    if not strips:
        return
    kwargs: dict[str, Any] = {"colors": np.asarray(color, dtype=np.uint8)}
    try:
        kwargs["radii"] = float(radius)
        archetype = rr.LineStrips3D(strips, **kwargs)
    except (TypeError, ValueError):
        kwargs.pop("radii", None)
        archetype = rr.LineStrips3D(strips, **kwargs)
    rr_log(rr, path, archetype, static=static)


def rr_points(
    rr: Any,
    path: str,
    points: Any,
    color: tuple[int, int, int, int],
    radius: float,
    *,
    static: bool = True,
) -> None:
    import numpy as np

    points = np.asarray(points, dtype=np.float32)
    if not points.size:
        return
    try:
        archetype = rr.Points3D(
            points,
            colors=np.asarray(color, dtype=np.uint8),
            radii=float(radius),
        )
    except (TypeError, ValueError):
        archetype = rr.Points3D(points, colors=np.asarray(color, dtype=np.uint8))
    rr_log(rr, path, archetype, static=static)


def log_reference(rr: Any, args: argparse.Namespace, np: Any) -> None:
    rr_line_strips(
        rr,
        "/cam0/reference/grid_xz_m",
        grid_strips(args.grid_extent, args.grid_step, np),
        (130, 130, 130, 100),
        radius=0.001,
    )
    axis_length = min(max(args.grid_step, 0.1), 0.5)
    origin = np.zeros(3)
    for name, endpoint, color in (
        ("x_right", (axis_length, 0.0, 0.0), (255, 60, 60, 255)),
        ("y_down", (0.0, axis_length, 0.0), (60, 255, 60, 255)),
        ("z_forward", (0.0, 0.0, axis_length), (60, 120, 255, 255)),
    ):
        rr_line_strips(
            rr,
            f"/cam0/reference/axes/{name}",
            [np.stack([origin, np.asarray(endpoint)])],
            color,
            radius=0.006,
        )


def log_sequence(
    rr: Any,
    sequence: SequenceData,
    source_index: int,
    args: argparse.Namespace,
    np: Any,
) -> None:
    color = PALETTE[source_index % len(PALETTE)]
    indices = uniform_indices(len(sequence.T_w2c), args.max_frames, np)
    T = sequence.T_w2c[indices]
    poses_cam0 = cam0_from_cameras(sequence.T_w2c, np)[indices]
    poses_raw = raw_camera_poses(sequence.T_w2c, np)[indices]
    base_cam0 = f"/cam0/datasets/{sanitize_entity(sequence.source.name)}/{sequence.label}"
    base_raw = f"/raw_world/datasets/{sanitize_entity(sequence.source.name)}/{sequence.label}"

    rr_line_strips(
        rr,
        f"{base_cam0}/camera_trajectory",
        trajectory_strips(poses_cam0[:, :3, 3], np),
        color,
        radius=0.004,
    )
    rr_points(rr, f"{base_cam0}/camera_centers", poses_cam0[:, :3, 3], color, radius=0.008)
    rr_line_strips(
        rr,
        f"{base_raw}/camera_trajectory",
        trajectory_strips(poses_raw[:, :3, 3], np),
        color,
        radius=0.004,
    )
    rr_points(rr, f"{base_raw}/camera_centers", poses_raw[:, :3, 3], color, radius=0.008)

    cam0_frustums: list[Any] = []
    raw_frustums: list[Any] = []
    for local_index, frame_index in enumerate(indices.tolist()):
        local = local_frustum(
            select_K(sequence, frame_index, np),
            sequence.image_size,
            args.frustum_depth,
            np,
        )
        points_cam0 = transform_points(poses_cam0[local_index], local[None], np)[0]
        points_raw = transform_points(poses_raw[local_index], local[None], np)[0]
        cam0_frustums.extend(frustum_strips_world(points_cam0, np))
        raw_frustums.extend(frustum_strips_world(points_raw, np))
    faint = (color[0], color[1], color[2], 90)
    rr_line_strips(rr, f"{base_cam0}/frustums", cam0_frustums, faint, radius=0.001)
    rr_line_strips(rr, f"{base_raw}/frustums", raw_frustums, faint, radius=0.001)

    if sequence.roots_c is not None:
        all_c0 = cam0_from_cameras(sequence.T_w2c, np)
        roots_c0 = transform_camera_roots_to_cam0(sequence.roots_c, all_c0, np)
        roots_c0 = roots_c0[indices[indices < len(roots_c0)]]
        for hand_index in range(roots_c0.shape[1]):
            hand_color = color if hand_index == 0 else (
                min(color[0] + 45, 255),
                min(color[1] + 45, 255),
                min(color[2] + 45, 255),
                color[3],
            )
            rr_line_strips(
                rr,
                f"{base_cam0}/hand_root_from_camera/hand_{hand_index}",
                trajectory_strips(roots_c0[:, hand_index], np),
                hand_color,
                radius=0.003,
            )
            rr_points(
                rr,
                f"{base_cam0}/hand_root_from_camera/hand_{hand_index}/points",
                roots_c0[:, hand_index],
                hand_color,
                radius=0.006,
            )
    roots_are_comparable = bool(
        sequence.root_source and sequence.root_source.startswith("joints_3d")
    )
    if roots_are_comparable and sequence.roots_w is not None:
        roots_w_c0 = transform_world_roots_to_cam0(sequence.roots_w, sequence.T_w2c[0], np)
        roots_w_c0 = roots_w_c0[indices[indices < len(roots_w_c0)]]
        for hand_index in range(roots_w_c0.shape[1]):
            rr_line_strips(
                rr,
                f"{base_cam0}/hand_root_from_world/hand_{hand_index}",
                trajectory_strips(roots_w_c0[:, hand_index], np),
                (255, 255, 255, 150),
                radius=0.0015,
            )


def send_blueprint(rr: Any) -> None:
    try:
        import rerun.blueprint as rrb

        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Horizontal(
                    rrb.Spatial3DView(origin="/cam0", name="cam0 comparison"),
                    rrb.Spatial3DView(origin="/raw_world", name="raw world"),
                    column_shares=[2, 1],
                )
            )
        )
    except Exception:
        pass


def start_recording(rr: Any, args: argparse.Namespace) -> None:
    try:
        rr.init(args.app_id, recording_id="extrinsics_compare")
    except TypeError:
        rr.init(args.app_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if (
        args.spawn
        and hasattr(rr, "set_sinks")
        and hasattr(rr, "FileSink")
        and hasattr(rr, "GrpcSink")
    ):
        if hasattr(rr, "spawn"):
            rr.spawn()
        rr.set_sinks(rr.FileSink(str(args.out)), rr.GrpcSink())
    else:
        rr.save(str(args.out))
    send_blueprint(rr)


def close_recording(rr: Any) -> None:
    for name in ("disconnect", "shutdown"):
        fn = getattr(rr, name, None)
        if fn is None:
            continue
        try:
            fn()
            return
        except Exception:
            pass


def cross_dataset_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_source.setdefault(str(row["source"]), []).append(row)
    return {
        "coordinate_assumption": {
            "extrinsics": "p_camera = T_w2c_raw @ p_world",
            "comparison_frame": "T_cam0_from_camt = T_w2c_raw[0] @ inv(T_w2c_raw[t])",
            "units": "source values kept unchanged; expected meters",
            "scale_normalization": False,
        },
        "sources": by_source,
    }


def main() -> None:
    args = parse_args()
    if args.frustum_depth <= 0:
        raise ValueError("--frustum-depth must be positive")
    sources, explicit = resolve_inputs(args)
    selected = choose_samples(
        sources,
        explicit,
        count=args.sequences_per_source,
        seed=args.seed,
    )

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("numpy is required") from exc

    sequences = [
        load_sequence(source, path, include_roots=not args.no_hand_roots)
        for source, path in selected
    ]
    rows = [sequence_summary(sequence, np) for sequence in sequences]
    summary = cross_dataset_summary(rows)
    summary_path = args.summary_out or args.out.with_suffix(".json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    rr = import_rerun()
    start_recording(rr, args)
    log_reference(rr, args, np)
    source_order = {source.name: index for index, source in enumerate(sources)}
    next_index = len(source_order)
    for sequence in sequences:
        if sequence.source.name not in source_order:
            source_order[sequence.source.name] = next_index
            next_index += 1
        log_sequence(rr, sequence, source_order[sequence.source.name], args, np)
    if hasattr(rr, "TextDocument"):
        text = "```json\n" + json.dumps(summary, indent=2, ensure_ascii=False) + "\n```"
        try:
            document = rr.TextDocument(text, media_type="text/markdown")
        except TypeError:
            document = rr.TextDocument(text)
        rr_log(rr, "/summary", document, static=True)
    close_recording(rr)

    print(f"wrote Rerun recording: {args.out}")
    print(f"wrote numeric summary: {summary_path}")
    for row in rows:
        print(
            f"[{row['source']}] {Path(row['sample']).name}: "
            f"frames={row['frames']} path={row['trajectory_path_length']:.6g} "
            f"max_disp={row['max_displacement_from_cam0']:.6g}"
        )


if __name__ == "__main__":
    main()
