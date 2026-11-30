from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


LEFT_COLOR = (26, 189, 179, 210)
RIGHT_COLOR = (242, 122, 84, 210)
LEFT_W2C_COLOR = (80, 140, 255, 180)
RIGHT_W2C_COLOR = (255, 220, 70, 180)
CAMERA_COLOR = (230, 230, 230, 255)
FRUSTUM_COLOR = (160, 160, 160, 180)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Randomly inspect packed hand samples in Rerun. The script logs "
            "camera-space MANO, world-space MANO, world-to-camera consistency, "
            "camera trajectory, and a projected mesh overlay image."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory containing packed .h5/.pt samples. Can be passed multiple times.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Experiment yaml with data.train_data_dirs and/or data.val_data_dirs.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "all"),
        default="train",
        help="Which config data dirs to scan when --config is used.",
    )
    parser.add_argument(
        "--sample-path",
        type=Path,
        action="append",
        default=[],
        help="Specific packed sample path to visualize. Can be passed multiple times.",
    )
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames to log per sequence. Use 0 or a negative value to log every frame.",
    )
    parser.add_argument(
        "--skip-imgseq",
        action="store_true",
        default=False,
        help="Do not load packed imgseq from H5 files; overlay will fall back to first_img.",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "tmp" / "rerun_data_check")
    parser.add_argument("--mano-assets-root", type=str, default="assets/mano_v1_2")
    parser.add_argument(
        "--frustum-depth",
        type=float,
        default=0.35,
        help="Camera frustum depth in world units.",
    )
    parser.add_argument(
        "--max-overlay-edges",
        type=int,
        default=1800,
        help="Maximum mesh edges drawn per hand on the image overlay.",
    )
    parser.add_argument(
        "--spawn",
        action="store_true",
        default=False,
        help="Also spawn/connect a Rerun viewer while writing .rrd files.",
    )
    parser.add_argument(
        "--app-id",
        type=str,
        default="gen_hand_data_check",
        help="Rerun application id.",
    )
    return parser.parse_args()


def import_runtime_deps():
    missing = []
    try:
        import numpy as np  # type: ignore
    except ImportError:
        missing.append("numpy")
        np = None
    try:
        import torch  # type: ignore
    except ImportError:
        missing.append("torch")
        torch = None
    try:
        import rerun as rr  # type: ignore
    except ImportError:
        try:
            import rerun_sdk as rr  # type: ignore
        except ImportError:
            missing.append("rerun-sdk")
            rr = None

    if missing:
        raise RuntimeError(
            "Missing runtime dependencies: "
            + ", ".join(missing)
            + ". Run this script inside the training/data environment."
        )
    return np, torch, rr


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(path)
        return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    except Exception:
        pass

    try:
        import yaml

        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as exc:
        raise RuntimeError(
            f"Failed to parse yaml config {path}. Install omegaconf/PyYAML in the active env."
        ) from exc


def as_path_list(value: Any) -> list[Path]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(item) for item in value]


def dirs_from_config(config_path: Path, split: str) -> list[Path]:
    cfg = load_yaml(config_path)
    data_cfg = cfg.get("data") or {}
    dirs: list[Path] = []
    if split in {"train", "all"}:
        dirs.extend(as_path_list(data_cfg.get("train_data_dirs")))
    if split in {"val", "all"}:
        dirs.extend(as_path_list(data_cfg.get("val_data_dirs")))
    return dirs


def iter_sample_files(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.glob("*.h5")) + sorted(data_dir.glob("*.pt"))
    return [path for path in files if path.is_file()]


def resolve_sample_paths(args: argparse.Namespace) -> list[Path]:
    paths = [path.expanduser() for path in args.sample_path]
    data_dirs = [path.expanduser() for path in args.data_dir]
    if args.config is not None:
        data_dirs.extend(dirs_from_config(args.config.expanduser(), args.split))

    for data_dir in data_dirs:
        if not data_dir.is_dir():
            print(f"[warn] skip missing data dir: {data_dir}", file=sys.stderr)
            continue
        paths.extend(iter_sample_files(data_dir))

    paths = sorted(dict.fromkeys(path.resolve() for path in paths))
    if not paths:
        raise FileNotFoundError(
            "No .h5/.pt samples found. Pass --data-dir, --config, or --sample-path."
        )
    if args.sample_path:
        return paths

    rng = random.Random(args.seed)
    if args.num_samples > 0 and len(paths) > args.num_samples:
        paths = rng.sample(paths, args.num_samples)
    return sorted(paths)


def sanitize_name(value: Any, fallback: str) -> str:
    if value is None:
        value = fallback
    text = str(value)
    text = text.replace("/", "_").replace("\\", "_")
    text = re.sub(r"[^A-Za-z0-9_.+-]+", "_", text).strip("_")
    return text or fallback


def text_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def json_safe(value: Any) -> Any:
    value = text_value(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "detach"):
        try:
            return json_safe(value.detach().cpu().tolist())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return json_safe(value.tolist())
        except Exception:
            pass
    return str(value)


def sample_label(sample: dict[str, Any], sample_path: Path, index: int) -> str:
    meta = sample.get("meta", {}) if isinstance(sample.get("meta"), dict) else {}
    dataset = text_value(meta.get("dataset_id")) or sample_path.parent.parent.name
    seq = (
        text_value(meta.get("seq_idx"))
        or text_value(meta.get("seq_id"))
        or text_value(meta.get("clip_id"))
        or sample_path.stem
    )
    chunk = text_value(meta.get("chunk_id"))
    parts = [f"{index:03d}", sanitize_name(dataset, "dataset"), sanitize_name(seq, "seq")]
    if chunk is not None:
        parts.append(f"chunk{sanitize_name(chunk, '0')}")
    parts.append(sanitize_name(sample_path.stem, "sample"))
    return "__".join(parts)


def to_tensor(value: Any, *, dtype: Any | None = None):
    import torch

    if torch.is_tensor(value):
        out = value.detach().cpu()
        return out.to(dtype=dtype) if dtype is not None else out
    return torch.as_tensor(value, dtype=dtype)


def ensure_batched(value: Any, batched_ndim: int):
    tensor = to_tensor(value)
    if tensor.ndim == batched_ndim - 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == batched_ndim:
        return tensor
    raise ValueError(f"Expected tensor ndim {batched_ndim - 1} or {batched_ndim}, got {tuple(tensor.shape)}")


def require_mano(sample: dict[str, Any], key: str) -> dict[str, Any]:
    value = sample.get(key)
    if not isinstance(value, dict):
        raise KeyError(f"sample does not contain {key}")
    for subkey in ("pose", "shape", "global_orient", "transl"):
        if subkey not in value:
            raise KeyError(f"sample[{key!r}] missing {subkey!r}")
    return value


def mano_forward(endecoder: Any, mano: dict[str, Any]) -> dict[str, Any]:
    import torch

    params = {
        "hand_pose": ensure_batched(mano["pose"], 4).to(dtype=torch.float32),
        "betas": ensure_batched(mano["shape"], 4).to(dtype=torch.float32),
        "global_orient": ensure_batched(mano["global_orient"], 4).to(dtype=torch.float32),
        "transl": ensure_batched(mano["transl"], 4).to(dtype=torch.float32),
    }
    with torch.no_grad():
        geom = endecoder.mano_forward(**params)
    return {key: value[0].detach().cpu() for key, value in geom.items()}


def tensor_to_numpy(value: Any):
    import numpy as np
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def sequence_length(sample: dict[str, Any], geom_c: dict[str, Any], geom_w: dict[str, Any]) -> int:
    candidates = [int(geom_c["verts"].shape[0]), int(geom_w["verts"].shape[0])]
    if "length" in sample:
        try:
            candidates.append(int(text_value(sample["length"])))
        except Exception:
            pass
    for key in ("T_w2c_raw", "T_w2c", "imgseq"):
        value = sample.get(key)
        if value is not None and hasattr(value, "shape") and len(value.shape) > 0:
            candidates.append(int(value.shape[0]))
    return max(1, min(candidates))


def uniform_frame_indices(length: int, max_frames: int) -> list[int]:
    import numpy as np

    if length <= 0:
        return []
    if max_frames <= 0 or length <= max_frames:
        return list(range(length))
    return sorted({int(idx) for idx in np.linspace(0, length - 1, max_frames)})


def select_K(sample: dict[str, Any], frame_idx: int):
    import numpy as np

    if "K_fullimg" not in sample:
        raise KeyError("sample does not contain K_fullimg")
    K = tensor_to_numpy(sample["K_fullimg"]).astype(np.float32)
    if K.shape == (3, 3):
        return K
    if K.ndim == 3 and K.shape[-2:] == (3, 3):
        return K[min(frame_idx, K.shape[0] - 1)]
    raise ValueError(f"Unexpected K_fullimg shape: {K.shape}")


def select_background(sample: dict[str, Any], frame_idx: int):
    import numpy as np

    image = None
    if "imgseq" in sample:
        imgseq = tensor_to_numpy(sample["imgseq"])
        if imgseq.ndim >= 4:
            image = imgseq[min(frame_idx, imgseq.shape[0] - 1)]
    if image is None and "first_img" in sample:
        image = tensor_to_numpy(sample["first_img"])
    if image is None:
        return None

    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] in (3, 4) and image.shape[-1] not in (3, 4):
        image = np.transpose(image, (1, 2, 0))
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if image.shape[-1] > 3:
        image = image[..., :3]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def select_extrinsics(sample: dict[str, Any]) -> tuple[Any | None, str | None, str | None]:
    for key in ("T_w2c_raw", "T_w2c"):
        if key not in sample:
            continue
        T = tensor_to_numpy(sample[key]).astype("float32")
        if T.ndim == 2:
            T = T[None]
        if T.ndim == 3 and T.shape[-2:] == (4, 4):
            warning = None if key == "T_w2c_raw" else "using normalized T_w2c because T_w2c_raw is missing"
            return T, key, warning
    return None, None, "missing both T_w2c_raw and T_w2c"


def transform_geom_w_to_camera(geom_w: dict[str, Any], T_w2c: Any, length: int) -> dict[str, Any]:
    import numpy as np

    out = {}
    T = np.asarray(T_w2c, dtype=np.float32)
    if T.shape[0] < length:
        raise ValueError(f"extrinsic length {T.shape[0]} < sequence length {length}")
    R = T[:length, :3, :3]
    t = T[:length, :3, 3]
    for key in ("verts", "joints"):
        value = tensor_to_numpy(geom_w[key])[:length].astype(np.float32)
        out[key] = np.einsum("fij,fhvj->fhvi", R, value) + t[:, None, None, :]
    return out


def camera_centers_world(T_w2c: Any, length: int):
    import numpy as np

    T = np.asarray(T_w2c, dtype=np.float32)[:length]
    R = T[:, :3, :3]
    t = T[:, :3, 3]
    return -np.einsum("fji,fj->fi", R, t)


def camera_frustum_world(K: Any, width: int, height: int, T_w2c_frame: Any, depth: float):
    import numpy as np

    K = np.asarray(K, dtype=np.float32)
    corners_uv = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]],
        dtype=np.float32,
    )
    z = float(depth)
    corners_cam = np.zeros((4, 3), dtype=np.float32)
    corners_cam[:, 0] = (corners_uv[:, 0] - K[0, 2]) * z / max(float(K[0, 0]), 1e-6)
    corners_cam[:, 1] = (corners_uv[:, 1] - K[1, 2]) * z / max(float(K[1, 1]), 1e-6)
    corners_cam[:, 2] = z
    points_cam = np.concatenate([np.zeros((1, 3), dtype=np.float32), corners_cam], axis=0)

    T = np.asarray(T_w2c_frame, dtype=np.float32)
    R_c2w = T[:3, :3].T
    t_c2w = -R_c2w @ T[:3, 3]
    points_w = (R_c2w @ points_cam.T).T + t_c2w
    origin = points_w[0]
    corners = points_w[1:]
    return [
        np.stack([origin, corners[0]], axis=0),
        np.stack([origin, corners[1]], axis=0),
        np.stack([origin, corners[2]], axis=0),
        np.stack([origin, corners[3]], axis=0),
        np.concatenate([corners, corners[:1]], axis=0),
    ]


def get_hand_valid(sample: dict[str, Any], frame_idx: int, geom_c: dict[str, Any]):
    import numpy as np

    mask = sample.get("mask", {}) if isinstance(sample.get("mask"), dict) else {}
    if "hand_valid_mask" in mask:
        value = tensor_to_numpy(mask["hand_valid_mask"])
        if value.ndim >= 2:
            return value[min(frame_idx, value.shape[0] - 1)].astype(bool)
    if "bbx_xys" in sample:
        bbx = tensor_to_numpy(sample["bbx_xys"])
        if bbx.ndim >= 3 and bbx.shape[-1] >= 3:
            return (bbx[min(frame_idx, bbx.shape[0] - 1), :, 2] > 0).astype(bool)

    joints = tensor_to_numpy(geom_c["joints"])
    frame = joints[min(frame_idx, joints.shape[0] - 1)]
    return np.isfinite(frame).all(axis=(-1, -2))


def mano_faces(endecoder: Any, side: int):
    import numpy as np
    import torch

    layer = endecoder.mano_layer_left if side == 0 else endecoder.mano_layer_right
    if hasattr(layer, "get_mano_closed_faces"):
        faces = layer.get_mano_closed_faces()
    else:
        faces = layer.th_faces
    if torch.is_tensor(faces):
        faces = faces.detach().cpu().numpy()
    return np.asarray(faces, dtype=np.int32)


def mesh_edges(faces: Any, max_edges: int):
    import numpy as np

    faces = np.asarray(faces, dtype=np.int32)
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]],
        axis=0,
    )
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    if max_edges > 0 and edges.shape[0] > max_edges:
        idx = np.linspace(0, edges.shape[0] - 1, max_edges).astype(np.int64)
        edges = edges[idx]
    return edges


def project_points(points_xyz: Any, K: Any):
    import numpy as np

    points = np.asarray(points_xyz, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)
    z = points[..., 2:3]
    z_safe = np.clip(z, 1e-6, None)
    u = points[..., 0:1] / z_safe * K[0, 0] + K[0, 2]
    v = points[..., 1:2] / z_safe * K[1, 1] + K[1, 2]
    return np.concatenate([u, v], axis=-1)


def blend_pixels(canvas: Any, xs: Any, ys: Any, color: tuple[int, int, int, int]) -> None:
    import numpy as np

    alpha = float(color[3]) / 255.0
    rgb = np.asarray(color[:3], dtype=np.float32)
    current = canvas[ys, xs].astype(np.float32)
    canvas[ys, xs] = np.clip(current * (1.0 - alpha) + rgb * alpha, 0, 255).astype(np.uint8)


def draw_line(canvas: Any, p0: Any, p1: Any, color: tuple[int, int, int, int]) -> None:
    import numpy as np

    h, w = canvas.shape[:2]
    x0, y0 = np.round(p0).astype(np.int32)
    x1, y1 = np.round(p1).astype(np.int32)
    steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    if steps <= 0:
        return
    xs = np.round(np.linspace(x0, x1, steps)).astype(np.int32)
    ys = np.round(np.linspace(y0, y1, steps)).astype(np.int32)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if np.any(valid):
        blend_pixels(canvas, xs[valid], ys[valid], color)


def draw_projected_wireframe(
    canvas: Any,
    verts: Any,
    faces: Any,
    K: Any,
    color: tuple[int, int, int, int],
    max_edges: int,
) -> None:
    import numpy as np

    verts = np.asarray(verts, dtype=np.float32)
    uv = project_points(verts, K)
    z = verts[:, 2]
    for i0, i1 in mesh_edges(faces, max_edges=max_edges):
        if z[i0] <= 0.0 or z[i1] <= 0.0:
            continue
        if not np.isfinite(uv[i0]).all() or not np.isfinite(uv[i1]).all():
            continue
        draw_line(canvas, uv[i0], uv[i1], color)


def make_overlay_image(
    sample: dict[str, Any],
    geom_c: dict[str, Any],
    geom_w2c: dict[str, Any] | None,
    faces_by_side: list[Any],
    frame_idx: int,
    args: argparse.Namespace,
):
    import numpy as np

    background = select_background(sample, frame_idx)
    if background is None:
        return None
    K = select_K(sample, frame_idx)
    canvas = np.ascontiguousarray(background.copy())
    hand_valid = get_hand_valid(sample, frame_idx, geom_c)
    verts_c = tensor_to_numpy(geom_c["verts"])

    for side, color in ((0, LEFT_COLOR), (1, RIGHT_COLOR)):
        if side >= len(hand_valid) or not bool(hand_valid[side]):
            continue
        draw_projected_wireframe(
            canvas,
            verts_c[frame_idx, side],
            faces_by_side[side],
            K,
            color,
            args.max_overlay_edges,
        )

    if geom_w2c is not None:
        verts_w2c = geom_w2c["verts"]
        for side, color in ((0, LEFT_W2C_COLOR), (1, RIGHT_W2C_COLOR)):
            if side >= len(hand_valid) or not bool(hand_valid[side]):
                continue
            draw_projected_wireframe(
                canvas,
                verts_w2c[frame_idx, side],
                faces_by_side[side],
                K,
                color,
                max(200, args.max_overlay_edges // 2),
            )
    return canvas


def rr_set_time(rr: Any, frame_idx: int) -> None:
    if hasattr(rr, "set_time_sequence"):
        rr.set_time_sequence("frame", int(frame_idx))
    else:
        rr.set_time("frame", sequence=int(frame_idx))


def rr_log(rr: Any, path: str, archetype: Any, *, static: bool = False) -> None:
    try:
        rr.log(path, archetype, static=static)
    except TypeError:
        rr.log(path, archetype)


def rr_log_text(rr: Any, path: str, text: str, *, static: bool = False) -> None:
    if not hasattr(rr, "TextDocument"):
        return
    try:
        archetype = rr.TextDocument(text, media_type="text/markdown")
    except TypeError:
        archetype = rr.TextDocument(text)
    rr_log(rr, path, archetype, static=static)


def rr_log_scalar(rr: Any, path: str, value: float) -> None:
    try:
        if hasattr(rr, "Scalars"):
            rr_log(rr, path, rr.Scalars(float(value)))
        elif hasattr(rr, "Scalar"):
            rr_log(rr, path, rr.Scalar(float(value)))
    except Exception:
        pass


def rr_log_mesh(
    rr: Any,
    path: str,
    verts: Any,
    faces: Any,
    color: tuple[int, int, int, int],
) -> None:
    import numpy as np

    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.uint32)
    colors = np.tile(np.asarray(color, dtype=np.uint8), (verts.shape[0], 1))
    try:
        mesh = rr.Mesh3D(
            vertex_positions=verts,
            triangle_indices=faces,
            vertex_colors=colors,
        )
    except TypeError:
        mesh = rr.Mesh3D(verts, triangle_indices=faces, vertex_colors=colors)
    rr_log(rr, path, mesh)


def rr_log_line_strips(
    rr: Any,
    path: str,
    strips: list[Any],
    color: tuple[int, int, int, int],
    *,
    static: bool = False,
) -> None:
    import numpy as np

    clean_strips = [np.asarray(strip, dtype=np.float32) for strip in strips if len(strip) >= 2]
    if not clean_strips:
        return
    try:
        archetype = rr.LineStrips3D(clean_strips, colors=np.asarray(color, dtype=np.uint8))
    except TypeError:
        archetype = rr.LineStrips3D(clean_strips)
    rr_log(rr, path, archetype, static=static)


def rr_log_points(
    rr: Any,
    path: str,
    points: Any,
    color: tuple[int, int, int, int],
    radius: float,
) -> None:
    import numpy as np

    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        return
    try:
        archetype = rr.Points3D(points, colors=np.asarray(color, dtype=np.uint8), radii=radius)
    except TypeError:
        archetype = rr.Points3D(points)
    rr_log(rr, path, archetype)


def send_blueprint_if_available(rr: Any) -> None:
    try:
        import rerun.blueprint as rrb  # type: ignore

        blueprint = rrb.Blueprint(
            rrb.Horizontal(
                rrb.Vertical(
                    rrb.Spatial3DView(origin="/world", name="world"),
                    rrb.Spatial3DView(origin="/camera_space", name="camera"),
                ),
                rrb.Spatial2DView(origin="/image", name="projection"),
                column_shares=[2, 1],
            )
        )
        rr.send_blueprint(blueprint)
    except Exception:
        return


def format_summary(
    sample: dict[str, Any],
    sample_path: Path,
    length: int,
    frames: list[int],
    extrinsic_key: str | None,
    warning: str | None,
    diff_summary: dict[str, float] | None,
) -> str:
    meta = sample.get("meta", {}) if isinstance(sample.get("meta"), dict) else {}
    background = {
        "has_imgseq": "imgseq" in sample,
        "has_first_img": "first_img" in sample,
    }
    for key in ("imgseq", "first_img"):
        value = sample.get(key)
        if value is not None and hasattr(value, "shape"):
            background[f"{key}_shape"] = list(value.shape)
    payload = {
        "source_file": str(sample_path),
        "meta": {str(k): json_safe(v) for k, v in meta.items()},
        "length": length,
        "logged_frames": frames,
        "background": background,
        "extrinsic_key": extrinsic_key,
        "warning": warning,
        "camera_world_consistency": diff_summary,
        "overlay_colors": {
            "mano_c_left": LEFT_COLOR,
            "mano_c_right": RIGHT_COLOR,
            "mano_w_to_c_left": LEFT_W2C_COLOR,
            "mano_w_to_c_right": RIGHT_W2C_COLOR,
        },
    }
    return "```json\n" + json.dumps(payload, indent=2, ensure_ascii=False) + "\n```"


def compute_diff_summary(
    sample: dict[str, Any],
    geom_c: dict[str, Any],
    geom_w2c: dict[str, Any] | None,
    frames: list[int],
) -> dict[str, float] | None:
    import numpy as np

    if geom_w2c is None:
        return None
    joints_c = tensor_to_numpy(geom_c["joints"])
    joints_w2c = geom_w2c["joints"]
    values = []
    for frame_idx in frames:
        hand_valid = get_hand_valid(sample, frame_idx, geom_c)
        diff = np.linalg.norm(joints_c[frame_idx] - joints_w2c[frame_idx], axis=-1)
        for side in range(min(2, len(hand_valid))):
            if bool(hand_valid[side]):
                values.extend(diff[side].reshape(-1).tolist())
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float32)
    return {
        "mean_joint_l2": float(np.mean(arr)),
        "median_joint_l2": float(np.median(arr)),
        "max_joint_l2": float(np.max(arr)),
    }


def start_rerun_recording(rr: Any, app_id: str, recording_id: str, out_path: Path, spawn: bool) -> None:
    try:
        rr.init(app_id, recording_id=recording_id)
    except TypeError:
        rr.init(app_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if spawn and hasattr(rr, "set_sinks") and hasattr(rr, "FileSink") and hasattr(rr, "GrpcSink"):
        if hasattr(rr, "spawn"):
            try:
                rr.spawn()
            except Exception:
                pass
        rr.set_sinks(rr.FileSink(str(out_path)), rr.GrpcSink())
    else:
        if spawn:
            print(
                "[warn] this Rerun version does not expose set_sinks/FileSink/GrpcSink; "
                "saving .rrd only",
                file=sys.stderr,
            )
        rr.save(str(out_path))
    send_blueprint_if_available(rr)


def close_rerun_recording(rr: Any) -> None:
    for name in ("disconnect", "shutdown"):
        fn = getattr(rr, name, None)
        if fn is None:
            continue
        try:
            fn()
            return
        except Exception:
            pass


def log_sample(
    rr: Any,
    sample: dict[str, Any],
    sample_path: Path,
    out_path: Path,
    index: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from model.mano_endecoder import MANOEnDecoder

    mano_c = require_mano(sample, "mano_params_c")
    mano_w = require_mano(sample, "mano_params_w")
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root)
    geom_c = mano_forward(endecoder, mano_c)
    geom_w = mano_forward(endecoder, mano_w)
    length = sequence_length(sample, geom_c, geom_w)
    frames = uniform_frame_indices(length, args.max_frames)
    faces_by_side = [mano_faces(endecoder, 0), mano_faces(endecoder, 1)]

    T_w2c, extrinsic_key, warning = select_extrinsics(sample)
    geom_w2c = None
    camera_centers = None
    if T_w2c is not None:
        geom_w2c = transform_geom_w_to_camera(geom_w, T_w2c, length)
        camera_centers = camera_centers_world(T_w2c, length)

    diff_summary = compute_diff_summary(sample, geom_c, geom_w2c, frames)
    label = sample_label(sample, sample_path, index)
    start_rerun_recording(rr, args.app_id, label, out_path, args.spawn)

    rr_log_text(
        rr,
        "/summary",
        format_summary(sample, sample_path, length, frames, extrinsic_key, warning, diff_summary),
        static=True,
    )

    if camera_centers is not None and camera_centers.shape[0] >= 2:
        rr_log_line_strips(rr, "/world/camera_trajectory", [camera_centers], CAMERA_COLOR, static=True)

    verts_c = tensor_to_numpy(geom_c["verts"])[:length]
    joints_c = tensor_to_numpy(geom_c["joints"])[:length]
    verts_w = tensor_to_numpy(geom_w["verts"])[:length]
    joints_w = tensor_to_numpy(geom_w["joints"])[:length]

    for frame_idx in frames:
        rr_set_time(rr, frame_idx)
        hand_valid = get_hand_valid(sample, frame_idx, geom_c)
        for side, side_name, color in ((0, "left", LEFT_COLOR), (1, "right", RIGHT_COLOR)):
            if side >= len(hand_valid) or not bool(hand_valid[side]):
                continue
            rr_log_mesh(
                rr,
                f"/world/hand_{side_name}_w",
                verts_w[frame_idx, side],
                faces_by_side[side],
                color,
            )
            rr_log_points(
                rr,
                f"/world/hand_{side_name}_w/joints",
                joints_w[frame_idx, side],
                color,
                radius=0.004,
            )
            rr_log_mesh(
                rr,
                f"/camera_space/hand_{side_name}_c",
                verts_c[frame_idx, side],
                faces_by_side[side],
                color,
            )
            rr_log_points(
                rr,
                f"/camera_space/hand_{side_name}_c/joints",
                joints_c[frame_idx, side],
                color,
                radius=0.004,
            )
            if geom_w2c is not None:
                w2c_color = LEFT_W2C_COLOR if side == 0 else RIGHT_W2C_COLOR
                rr_log_mesh(
                    rr,
                    f"/camera_space/hand_{side_name}_w_to_c",
                    geom_w2c["verts"][frame_idx, side],
                    faces_by_side[side],
                    w2c_color,
                )

        if T_w2c is not None and camera_centers is not None:
            rr_log_points(
                rr,
                "/world/current_camera",
                camera_centers[frame_idx : frame_idx + 1],
                CAMERA_COLOR,
                radius=0.015,
            )
            background = select_background(sample, frame_idx)
            if background is not None:
                K = select_K(sample, frame_idx)
                strips = camera_frustum_world(
                    K,
                    width=int(background.shape[1]),
                    height=int(background.shape[0]),
                    T_w2c_frame=T_w2c[frame_idx],
                    depth=args.frustum_depth,
                )
                rr_log_line_strips(rr, "/world/current_camera/frustum", strips, FRUSTUM_COLOR)

        overlay = make_overlay_image(sample, geom_c, geom_w2c, faces_by_side, frame_idx, args)
        if overlay is not None and hasattr(rr, "Image"):
            rr_log(rr, "/image/projected_mesh", rr.Image(overlay))

        if geom_w2c is not None:
            diff = abs(joints_c[frame_idx] - geom_w2c["joints"][frame_idx]).mean()
            rr_log_scalar(rr, "/stats/mean_abs_joint_camera_vs_world_to_camera", float(diff))

    close_rerun_recording(rr)
    return {
        "path": str(sample_path),
        "rrd": str(out_path),
        "length": length,
        "frames": len(frames),
        "extrinsic_key": extrinsic_key,
        "warning": warning,
        "diff_summary": diff_summary,
    }


def main() -> None:
    args = parse_args()
    if not args.skip_imgseq:
        os.environ["GENHAND_LOAD_IMGSEQ"] = "1"
    _, _, rr = import_runtime_deps()
    from dataset.hand_dataset import load_data

    sample_paths = resolve_sample_paths(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    reports = []
    for index, sample_path in enumerate(sample_paths):
        try:
            sample = load_data(sample_path)
            sample["source_file"] = str(sample_path)
            out_path = args.out_dir / f"{sample_label(sample, sample_path, index)}.rrd"
            report = log_sample(rr, sample, sample_path, out_path, index, args)
            reports.append(report)
            print(
                f"[ok] {sample_path} -> {out_path} "
                f"frames={report['frames']} extrinsic={report['extrinsic_key']} "
                f"diff={report['diff_summary']}"
            )
        except Exception as exc:
            reports.append({"path": str(sample_path), "error": repr(exc)})
            print(f"[error] {sample_path}: {exc}", file=sys.stderr)

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote summary: {summary_path}")

    if any("error" in row for row in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
