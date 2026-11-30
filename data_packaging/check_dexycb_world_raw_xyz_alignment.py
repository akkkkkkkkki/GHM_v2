"""
这个是check有了绝对外参之后，手mesh是否能和xyzmap对上再一个空间交互的脚本。输出mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import load_data  # noqa: E402
from demo.common import write_browser_compatible_rgb_video  # noqa: E402
from model.mano_endecoder import MANOEnDecoder  # noqa: E402


LEFT_COLOR = np.array([0.10, 0.74, 0.70], dtype=np.float32)
RIGHT_COLOR = np.array([0.95, 0.48, 0.33], dtype=np.float32)
MANO_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check whether DexYCB world MANO transformed with raw T_w2c aligns "
            "with camera-space MANO and xyzmap."
        ),
    )
    parser.add_argument("sample_path", type=Path, help="Path to a DexYCB .h5 or .pt sample.")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "alignment_check_out")
    parser.add_argument("--frame-idx", type=int, default=0)
    parser.add_argument("--render-all", action="store_true", default=False)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--max-points", type=int, default=30000, help="Maximum xyzmap points to render. Set 0 to keep all valid points.")
    parser.add_argument("--min-camera-z", type=float, default=0.02)
    parser.add_argument("--point-size", type=float, default=0.35)
    parser.add_argument(
        "--xyz-rgb",
        action="store_true",
        default=False,
        help="Color 3D xyzmap points with first_img RGB. Default renders xyzmap in gray.",
    )
    parser.add_argument(
        "--color-hands",
        action="store_true",
        default=True,
        help="Use cyan/orange hand colors in 3D overlays.",
    )
    parser.add_argument(
        "--show-hand-vertices",
        action="store_true",
        default=False,
        help="Draw MANO vertices in 3D overlays. Default hides them so xyzmap points stay visible.",
    )
    parser.add_argument(
        "--show-hand-mesh",
        action="store_true",
        default=False,
        help="Draw MANO mesh triangle edges in 3D overlays. Default uses only sparse joint bones.",
    )
    parser.add_argument(
        "--show-hand-labels",
        action="store_true",
        default=False,
        help="Draw left/right hand text labels in 3D overlays.",
    )
    parser.add_argument(
        "--rgb-background",
        action="store_true",
        default=False,
        help="Keep RGB background in camera overlay. Default converts background to grayscale.",
    )
    parser.add_argument("--mesh-alpha", type=float, default=0.12)
    parser.add_argument("--mano-assets-root", type=str, default="assets/mano_v1_2")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--camera-elev", type=float, default=22.0)
    parser.add_argument("--camera-azim", type=float, default=-62.0)
    parser.add_argument(
        "--camlike-elev",
        type=float,
        default=68.0,
        help="3D point-cloud camera-like view elevation. Higher is more front-on; lower is more oblique.",
    )
    parser.add_argument(
        "--camlike-azim",
        type=float,
        default=-82.0,
        help="3D point-cloud camera-like view azimuth.",
    )
    parser.add_argument(
        "--view-angles",
        type=str,
        default="22,-62;18,-110;18,-20;55,-62",
        help=(
            "Semicolon-separated elev,azim pairs for extra 3D views, e.g. "
            "'22,-62;18,-110;55,-62'. Use an empty string to disable."
        ),
    )
    parser.add_argument("--axis-margin", type=float, default=0.10)
    parser.add_argument(
        "--camlike-zoom-radius",
        type=float,
        default=0.0,
        help=(
            "Meters around the hand center to include in the camera-like 3D overlay. "
            "Default 0 keeps the full xyzmap."
        ),
    )
    parser.add_argument(
        "--camlike-min-xyz-points",
        type=int,
        default=2500,
        help=(
            "Minimum nearest xyzmap points to keep in the zoomed camera-like 3D overlay. "
            "This prevents the scene from disappearing when the radius crop is too tight."
        ),
    )
    parser.add_argument(
        "--camlike-contact-radius",
        type=float,
        default=0.08,
        help=(
            "Meters from MANO vertices to keep xyzmap points for the camera-like 3D overlay. "
            "Set 0 to disable the contact-focused crop."
        ),
    )
    parser.add_argument(
        "--camlike-point-alpha",
        type=float,
        default=0.75,
        help="Point-cloud alpha used by the camera-like 3D overlay.",
    )
    parser.add_argument(
        "--camlike-point-size",
        type=float,
        default=1.4,
        help="Point-cloud marker size used by the camera-like 3D overlay.",
    )
    parser.add_argument(
        "--camlike-point-gray",
        type=float,
        default=0.25,
        help="Gray value for camera-like 3D xyzmap points; lower is darker.",
    )
    parser.add_argument(
        "--camlike-axis-margin",
        type=float,
        default=0.18,
        help="Axis margin for the zoomed camera-like 3D overlay.",
    )
    parser.add_argument(
        "--camlike-camera-frame",
        type=int,
        default=0,
        help="Raw camera frame used as the fixed coordinate system for camlike_3d_overlay.",
    )
    return parser.parse_args()


def to_tensor(value: Any, *, dtype: torch.dtype = torch.float32, device: torch.device | None = None) -> torch.Tensor:
    if torch.is_tensor(value):
        out = value.detach().to(dtype=dtype)
    else:
        out = torch.as_tensor(value, dtype=dtype)
    if device is not None:
        out = out.to(device)
    return out


def require_key(sample: dict[str, Any], key: str) -> Any:
    if key not in sample:
        raise KeyError(f"sample does not contain required key: {key}")
    return sample[key]


def require_mano(sample: dict[str, Any], key: str) -> dict[str, Any]:
    value = require_key(sample, key)
    if not isinstance(value, dict):
        raise TypeError(f"sample[{key!r}] must be a dict, got {type(value)}")
    for subkey in ("pose", "shape", "global_orient", "transl"):
        if subkey not in value:
            raise KeyError(f"sample[{key!r}] does not contain required key: {subkey}")
    return value


def select_frame_tensor(value: Any, frame_idx: int, *, name: str, device: torch.device | None = None) -> torch.Tensor:
    tensor = to_tensor(value, device=device)
    if tensor.ndim == 0:
        raise ValueError(f"{name} must have at least one dimension.")
    idx = min(frame_idx, int(tensor.shape[0]) - 1)
    return tensor[idx]


def prepare_mano_frame(mano: dict[str, Any], frame_idx: int, device: torch.device) -> dict[str, torch.Tensor]:
    prepared = {}
    for out_key, in_key in (
        ("pose", "pose"),
        ("shape", "shape"),
        ("global_orient", "global_orient"),
        ("transl", "transl"),
    ):
        frame_value = select_frame_tensor(mano[in_key], frame_idx, name=f"mano.{in_key}", device=device)
        if frame_value.ndim != 2 or frame_value.shape[0] != 2:
            raise ValueError(
                f"Expected mano.{in_key}[frame] shape (2, D), got {tuple(frame_value.shape)}"
            )
        prepared[out_key] = frame_value.unsqueeze(0).unsqueeze(0)
    return prepared


def load_xyzmap(sample: dict[str, Any], frame_idx: int, min_camera_z: float, max_points: int) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    xyz_value = require_key(sample, "xyzmap")
    xyz = to_tensor(xyz_value).detach().cpu().numpy().astype(np.float32)
    xyz_source_frame = 0
    if xyz.ndim == 4:
        xyz_source_frame = min(frame_idx, xyz.shape[0] - 1)
        xyz = xyz[xyz_source_frame]
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"Expected xyzmap shape (H, W, 3) or (F, H, W, 3), got {xyz.shape}")

    rgb = None
    if "first_img" in sample:
        rgb_arr = to_tensor(sample["first_img"]).detach().cpu().numpy()
        if rgb_arr.ndim == 4:
            rgb_arr = rgb_arr[min(xyz_source_frame, rgb_arr.shape[0] - 1)]
        if rgb_arr.ndim == 3 and rgb_arr.shape[:2] == xyz.shape[:2] and rgb_arr.shape[-1] == 3:
            rgb = rgb_arr.astype(np.float32)
            if rgb.max() > 1.0:
                rgb = rgb / 255.0
            rgb = np.clip(rgb, 0.0, 1.0)

    valid = np.isfinite(xyz).all(axis=-1)
    valid &= np.linalg.norm(xyz, axis=-1) > 1e-8
    valid &= xyz[..., 2] > float(min_camera_z)

    xyz_points = xyz[valid].reshape(-1, 3)
    rgb_points = rgb[valid].reshape(-1, 3) if rgb is not None else None

    if max_points > 0 and xyz_points.shape[0] > max_points:
        keep = np.linspace(0, xyz_points.shape[0] - 1, num=max_points, dtype=np.int64)
        xyz_points = xyz_points[keep]
        if rgb_points is not None:
            rgb_points = rgb_points[keep]

    meta = {
        "xyzmap_shape": list(xyz.shape),
        "xyz_source_frame": int(xyz_source_frame),
        "valid_xyz_points": int(xyz_points.shape[0]),
    }
    return xyz_points.astype(np.float32), rgb_points, meta


def get_sequence_length(sample: dict[str, Any]) -> int:
    length = sample.get("length")
    if length is not None:
        if torch.is_tensor(length):
            return int(length.detach().cpu().reshape(-1)[0].item())
        return int(length)
    mano_w = require_mano(sample, "mano_params_w")
    return int(to_tensor(mano_w["pose"]).shape[0])


def frame_indices(length: int, args: argparse.Namespace) -> list[int]:
    if args.render_all:
        count = min(length, max(1, int(args.max_frames)))
        if count == length:
            return list(range(length))
        return np.linspace(0, length - 1, num=count, dtype=int).tolist()
    if args.frame_idx < 0 or args.frame_idx >= length:
        raise IndexError(f"frame_idx={args.frame_idx} out of range for length={length}")
    return [int(args.frame_idx)]


def load_background(
    sample: dict[str, Any],
    frame_idx: int,
    fallback_shape: tuple[int, int],
    *,
    rgb_background: bool,
) -> np.ndarray:
    image_value = sample.get("imgseq", sample.get("first_img"))
    if image_value is None:
        height, width = fallback_shape
        return np.full((height, width, 3), 255, dtype=np.uint8)

    image = to_tensor(image_value).detach().cpu().numpy()
    if image.ndim == 4:
        image = image[min(frame_idx, image.shape[0] - 1)]
    if image.ndim != 3 or image.shape[-1] != 3:
        height, width = fallback_shape
        return np.full((height, width, 3), 255, dtype=np.uint8)
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if image.max() <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
    if not rgb_background:
        image_float = image.astype(np.float32)
        gray = (
            0.299 * image_float[..., 0]
            + 0.587 * image_float[..., 1]
            + 0.114 * image_float[..., 2]
        )
        image = np.repeat(gray[..., None], 3, axis=-1).astype(np.uint8)
    return np.ascontiguousarray(image)


def get_K(sample: dict[str, Any], device: torch.device | None = None) -> torch.Tensor:
    K = to_tensor(require_key(sample, "K_fullimg"), device=device)
    if K.ndim == 3:
        K = K[0]
    if K.shape != (3, 3):
        raise ValueError(f"Expected K_fullimg shape (3, 3) or (B, 3, 3), got {tuple(K.shape)}")
    return K


def project_points(points_xyz: np.ndarray, K: np.ndarray) -> np.ndarray:
    points_xyz = np.asarray(points_xyz, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)
    z = points_xyz[..., 2:3]
    z_safe = np.clip(z, 1e-6, None)
    u = points_xyz[..., 0:1] / z_safe * K[0, 0] + K[0, 2]
    v = points_xyz[..., 1:2] / z_safe * K[1, 1] + K[1, 2]
    return np.concatenate([u, v], axis=-1)


def draw_projected_hand(
    canvas: np.ndarray,
    verts: np.ndarray,
    joints: np.ndarray,
    K: np.ndarray,
    color: tuple[int, int, int],
    *,
    muted: bool,
) -> None:
    import cv2

    height, width = canvas.shape[:2]
    verts_uv = project_points(verts, K)
    joints_uv = project_points(joints, K)
    verts_z = verts[:, 2]
    joints_z = joints[:, 2]
    alpha = 0.25 if muted else 0.55
    radius = 1 if muted else 2
    joint_radius = 3 if muted else 4

    overlay = canvas.copy()
    for uv, depth in zip(verts_uv, verts_z):
        if not np.isfinite(uv).all() or float(depth) <= 0.0:
            continue
        x, y = np.round(uv).astype(np.int32)
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(overlay, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)

    for joint_idx, (uv, depth) in enumerate(zip(joints_uv, joints_z)):
        if not np.isfinite(uv).all() or float(depth) <= 0.0:
            continue
        x, y = np.round(uv).astype(np.int32)
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(overlay, (int(x), int(y)), joint_radius, color, -1, cv2.LINE_AA)
            if not muted:
                cv2.putText(
                    overlay,
                    str(joint_idx),
                    (int(x) + 3, int(y) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.32,
                    color,
                    1,
                    cv2.LINE_AA,
                )

    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)


def render_camera_overlay(
    background_rgb: np.ndarray,
    geom_c: dict[str, torch.Tensor],
    geom_w_to_c: dict[str, torch.Tensor],
    K: torch.Tensor,
    frame_idx: int,
    args: argparse.Namespace,
) -> np.ndarray:
    import cv2

    canvas = np.ascontiguousarray(background_rgb.copy())
    verts_c = geom_c["verts"][0, 0].detach().cpu().numpy()
    joints_c = geom_c["joints"][0, 0].detach().cpu().numpy()
    verts_w_to_c = geom_w_to_c["verts"][0, 0].detach().cpu().numpy()
    joints_w_to_c = geom_w_to_c["joints"][0, 0].detach().cpu().numpy()
    K_np = K.detach().cpu().numpy()

    if args.color_hands:
        muted_colors = ((0, (0, 145, 145)), (1, (185, 90, 30)))
        bright_colors = ((0, (0, 235, 235)), (1, (255, 120, 45)))
    else:
        muted_colors = ((0, (150, 150, 150)), (1, (105, 105, 105)))
        bright_colors = ((0, (20, 20, 20)), (1, (65, 65, 65)))

    for side, color in muted_colors:
        draw_projected_hand(canvas, verts_c[side], joints_c[side], K_np, color, muted=True)
    for side, color in bright_colors:
        draw_projected_hand(canvas, verts_w_to_c[side], joints_w_to_c[side], K_np, color, muted=False)

    cv2.putText(
        canvas,
        "bright: world -> T_w2c_raw   muted: mano_params_c",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "bright: world -> T_w2c_raw   muted: mano_params_c",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"frame {frame_idx}",
        (12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    return canvas


def save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def write_rgb_video(path: Path, frames_rgb: list[np.ndarray], fps: float) -> None:
    write_browser_compatible_rgb_video(path, frames_rgb, fps)


def mano_faces(endecoder: MANOEnDecoder, side: int) -> np.ndarray:
    layer = endecoder.mano_layer_left if side == 0 else endecoder.mano_layer_right
    faces = layer.get_mano_closed_faces()
    if torch.is_tensor(faces):
        faces = faces.detach().cpu().numpy()
    return np.asarray(faces, dtype=np.int32)


def transform_world_geom_to_raw_camera(
    geom_w: dict[str, torch.Tensor],
    t_w2c_raw_frame: torch.Tensor,
) -> dict[str, torch.Tensor]:
    R = t_w2c_raw_frame[:3, :3]
    t = t_w2c_raw_frame[:3, 3]
    out: dict[str, torch.Tensor] = {}
    for key in ("verts", "joints"):
        value = geom_w[key]
        out[key] = torch.einsum("ij,...j->...i", R, value) + t
    return out


def set_axes_equal(ax: Any, points: np.ndarray, margin: float) -> None:
    mins = np.nanmin(points, axis=0)
    maxs = np.nanmax(points, axis=0)
    center = (mins + maxs) * 0.5
    span = float(np.nanmax(maxs - mins))
    if not np.isfinite(span) or span <= 1e-8:
        span = 1.0
    span *= 0.5 * (1.0 + margin)
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def crop_xyz_near_reference(
    xyz_points: np.ndarray,
    xyz_rgb: np.ndarray | None,
    reference_points: np.ndarray,
    *,
    radius: float,
    min_points: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    if not xyz_points.size or radius <= 0.0:
        return xyz_points, xyz_rgb

    finite_ref = np.isfinite(reference_points).all(axis=-1)
    refs = reference_points[finite_ref]
    if not refs.size:
        return xyz_points, xyz_rgb

    min_dist2 = np.full(xyz_points.shape[0], np.inf, dtype=np.float32)
    chunk_size = 2048
    for start in range(0, xyz_points.shape[0], chunk_size):
        end = min(start + chunk_size, xyz_points.shape[0])
        diff = xyz_points[start:end, None, :] - refs[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        min_dist2[start:end] = np.min(dist2, axis=1)

    keep = min_dist2 <= float(radius) * float(radius)
    min_points = max(0, int(min_points))
    if min_points > 0 and int(keep.sum()) < min_points:
        nearest_count = min(min_points, xyz_points.shape[0])
        nearest_idx = np.argpartition(min_dist2, nearest_count - 1)[:nearest_count]
        keep = np.zeros(xyz_points.shape[0], dtype=bool)
        keep[nearest_idx] = True

    if not keep.any():
        return xyz_points, xyz_rgb
    cropped_rgb = xyz_rgb[keep] if xyz_rgb is not None and xyz_rgb.shape[0] == keep.shape[0] else xyz_rgb
    return xyz_points[keep], cropped_rgb


def render_overlay(
    out_path: Path | None,
    xyz_points: np.ndarray,
    xyz_rgb: np.ndarray | None,
    verts_c: np.ndarray,
    verts_w_to_c: np.ndarray,
    joints_c: np.ndarray,
    joints_w_to_c: np.ndarray,
    endecoder: MANOEnDecoder,
    args: argparse.Namespace,
    *,
    elev: float | None = None,
    azim: float | None = None,
    zoom_radius: float | None = None,
    axis_margin: float | None = None,
    min_zoom_xyz_points: int = 0,
    point_alpha: float | None = None,
    point_size: float | None = None,
    point_gray: float | None = None,
    show_direct_mesh: bool = True,
    contact_radius: float | None = None,
) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(10, 9))
    try:
        ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    except TypeError:
        ax = fig.add_subplot(111, projection="3d")

    hand_points_for_zoom = np.concatenate([verts_c.reshape(-1, 3), verts_w_to_c.reshape(-1, 3)], axis=0)
    if contact_radius is not None and contact_radius > 0:
        xyz_points, xyz_rgb = crop_xyz_near_reference(
            xyz_points,
            xyz_rgb,
            hand_points_for_zoom,
            radius=float(contact_radius),
            min_points=min_zoom_xyz_points,
        )

    if zoom_radius is not None and zoom_radius > 0:
        finite_hand = np.isfinite(hand_points_for_zoom).all(axis=-1)
        if finite_hand.any():
            zoom_center = np.nanmean(hand_points_for_zoom[finite_hand], axis=0)
            if xyz_points.size:
                xyz_dist = np.linalg.norm(xyz_points - zoom_center[None, :], axis=-1)
                keep_xyz = xyz_dist <= float(zoom_radius)
                min_points = max(0, int(min_zoom_xyz_points))
                if min_points > 0 and int(keep_xyz.sum()) < min_points:
                    nearest_count = min(min_points, xyz_points.shape[0])
                    nearest_idx = np.argpartition(xyz_dist, nearest_count - 1)[:nearest_count]
                    keep_xyz = np.zeros(xyz_points.shape[0], dtype=bool)
                    keep_xyz[nearest_idx] = True
                if keep_xyz.any():
                    xyz_points = xyz_points[keep_xyz]
                    if xyz_rgb is not None and xyz_rgb.shape[0] == keep_xyz.shape[0]:
                        xyz_rgb = xyz_rgb[keep_xyz]

    plot_points = [xyz_points] if xyz_points.size else []
    if args.color_hands:
        hand_styles = ((0, LEFT_COLOR, "left"), (1, RIGHT_COLOR, "right"))
    else:
        hand_styles = (
            (0, np.array([0.12, 0.12, 0.12], dtype=np.float32), "left"),
            (1, np.array([0.30, 0.30, 0.30], dtype=np.float32), "right"),
        )

    for side, color, name in hand_styles:
        faces = mano_faces(endecoder, side)
        direct = verts_c[side]
        transformed = verts_w_to_c[side]
        direct_joints = joints_c[side]
        transformed_joints = joints_w_to_c[side]
        mesh_face_alpha = 0.0
        mesh_edge_alpha = float(np.clip(args.mesh_alpha, 0.0, 1.0))

        if show_direct_mesh and args.show_hand_mesh:
            direct_color = np.clip(color * 0.45 + 0.35, 0.0, 1.0)
            direct_mesh = Poly3DCollection(
                direct[faces],
                facecolors=np.append(direct_color, mesh_face_alpha),
                edgecolors=np.append(direct_color, mesh_edge_alpha),
                linewidths=0.08,
                zorder=1,
            )
            ax.add_collection3d(direct_mesh)
            plot_points.append(direct)
        if args.show_hand_mesh:
            transformed_mesh = Poly3DCollection(
                transformed[faces],
                facecolors=np.append(color, mesh_face_alpha),
                edgecolors=np.append(color * 0.65, mesh_edge_alpha),
                linewidths=0.12,
                zorder=2,
            )
            ax.add_collection3d(transformed_mesh)
        if show_direct_mesh:
            direct_bones = Line3DCollection(
                [direct_joints[[start, end]] for start, end in MANO_BONES],
                colors=[np.append(np.clip(color * 0.45 + 0.35, 0.0, 1.0), 0.45)],
                linewidths=1.2,
                zorder=1,
            )
            ax.add_collection3d(direct_bones)
            plot_points.append(direct_joints)
        transformed_bones = Line3DCollection(
            [transformed_joints[[start, end]] for start, end in MANO_BONES],
            colors=[np.append(color, 0.9)],
            linewidths=1.8,
            zorder=2,
        )
        ax.add_collection3d(transformed_bones)
        ax.scatter(
            transformed_joints[:, 0],
            transformed_joints[:, 1],
            transformed_joints[:, 2],
            s=14.0,
            c=[color],
            alpha=0.9,
            linewidths=0,
            depthshade=False,
            zorder=3,
        )
        if args.show_hand_vertices:
            ax.scatter(
                transformed[:, 0],
                transformed[:, 1],
                transformed[:, 2],
                s=1.0,
                c=[color],
                alpha=0.02,
                linewidths=0,
                depthshade=False,
                zorder=3,
            )
        if args.show_hand_labels:
            root = transformed_joints[0]
            ax.text(root[0], root[1], root[2], f"{name}: world->raw cam", fontsize=8, color=color)
        plot_points.append(transformed)
        plot_points.append(transformed_joints)

    if plot_points:
        set_axes_equal(
            ax,
            np.concatenate(plot_points, axis=0),
            args.axis_margin if axis_margin is None else axis_margin,
        )

    if xyz_points.size:
        if args.xyz_rgb and xyz_rgb is not None:
            ax.scatter(
                xyz_points[:, 0],
                xyz_points[:, 1],
                xyz_points[:, 2],
                s=args.point_size if point_size is None else float(point_size),
                c=xyz_rgb,
                alpha=0.6 if point_alpha is None else float(point_alpha),
                linewidths=0,
                depthshade=False,
                zorder=20,
            )
        else:
            gray = 0.58 if point_gray is None else float(point_gray)
            ax.scatter(
                xyz_points[:, 0],
                xyz_points[:, 1],
                xyz_points[:, 2],
                s=args.point_size if point_size is None else float(point_size),
                color=(gray, gray, gray),
                alpha=0.5 if point_alpha is None else float(point_alpha),
                linewidths=0,
                depthshade=False,
                zorder=20,
            )

    ax.set_xlabel("X_c")
    ax.set_ylabel("Y_c")
    ax.set_zlabel("Z_c")
    ax.view_init(
        elev=args.camera_elev if elev is None else elev,
        azim=args.camera_azim if azim is None else azim,
    )
    ax.set_title("DexYCB xyzmap + MANO camera check\nbright: world -> T_w2c_raw, muted: mano_params_c")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = np.ascontiguousarray(rgba[..., :3])
    plt.close(fig)
    return rgb


def parse_view_angles(value: str) -> list[tuple[float, float]]:
    if not value.strip():
        return []
    angles = []
    for item in value.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [part.strip() for part in item.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Invalid --view-angles item {item!r}; expected elev,azim")
        angles.append((float(parts[0]), float(parts[1])))
    return angles


def tensor_to_jsonable(value: Any) -> Any:
    if torch.is_tensor(value):
        return tensor_to_jsonable(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return tensor_to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): tensor_to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [tensor_to_jsonable(v) for v in value]
    return value


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    sample = load_data(args.sample_path)
    if "T_w2c_raw" not in sample:
        raise KeyError(
            "sample does not contain T_w2c_raw. Patch DexYCB packages first; "
            "do not use normalized T_w2c for this check."
        )

    mano_w = require_mano(sample, "mano_params_w")
    mano_c = require_mano(sample, "mano_params_c")
    t_w2c_raw = to_tensor(sample["T_w2c_raw"], device=device)
    if t_w2c_raw.ndim != 3 or t_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(f"Expected T_w2c_raw shape (F, 4, 4), got {tuple(t_w2c_raw.shape)}")

    length = min(get_sequence_length(sample), int(t_w2c_raw.shape[0]))
    frames = frame_indices(length, args)
    frame_idx = frames[0]

    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device)
    endecoder.eval()
    K = get_K(sample, device=device)

    with torch.no_grad():
        geom_w = endecoder.mano_forward(**prepare_mano_frame(mano_w, frame_idx, device))
        geom_c = endecoder.mano_forward(**prepare_mano_frame(mano_c, frame_idx, device))
        geom_w_to_c = transform_world_geom_to_raw_camera(geom_w, t_w2c_raw[frame_idx])

    verts_c = geom_c["verts"][0, 0].detach().cpu()
    verts_w_to_c = geom_w_to_c["verts"][0, 0].detach().cpu()
    joints_c = geom_c["joints"][0, 0].detach().cpu()
    joints_w_to_c = geom_w_to_c["joints"][0, 0].detach().cpu()
    transl_c = select_frame_tensor(mano_c["transl"], frame_idx, name="mano_params_c.transl")
    transl_w = select_frame_tensor(mano_w["transl"], frame_idx, name="mano_params_w.transl", device=device)
    R = t_w2c_raw[frame_idx, :3, :3]
    t = t_w2c_raw[frame_idx, :3, 3]
    transl_w_to_c = (torch.einsum("ij,hj->hi", R, transl_w) + t).detach().cpu()

    vert_l2 = torch.linalg.norm(verts_w_to_c - verts_c, dim=-1)
    joint_l2 = torch.linalg.norm(joints_w_to_c - joints_c, dim=-1)
    transl_l2 = torch.linalg.norm(transl_w_to_c - transl_c, dim=-1)

    xyz_points, xyz_rgb, xyz_meta = load_xyzmap(
        sample,
        frame_idx=frame_idx,
        min_camera_z=args.min_camera_z,
        max_points=args.max_points,
    )
    camlike_camera_frame = min(max(int(args.camlike_camera_frame), 0), int(t_w2c_raw.shape[0]) - 1)

    out_dir = args.out_dir / args.sample_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    view_angles = parse_view_angles(args.view_angles)
    if not view_angles:
        view_angles = [(float(args.camera_elev), float(args.camera_azim))]
    overlay_paths = []
    for view_idx, (elev, azim) in enumerate(view_angles):
        overlay_path = out_dir / (
            f"frame_{frame_idx:04d}_world_raw_xyz_overlay"
            f"_view{view_idx:02d}_e{elev:g}_a{azim:g}.png"
        )
        render_overlay(
            overlay_path,
            xyz_points=xyz_points,
            xyz_rgb=xyz_rgb,
            verts_c=verts_c.numpy(),
            verts_w_to_c=verts_w_to_c.numpy(),
            joints_c=joints_c.numpy(),
            joints_w_to_c=joints_w_to_c.numpy(),
            endecoder=endecoder,
            args=args,
            elev=elev,
            azim=azim,
        )
        overlay_paths.append(str(overlay_path))

    fallback_shape = tuple(xyz_meta["xyzmap_shape"][:2])
    camera_frames: list[np.ndarray] = []
    camlike_3d_frames: list[np.ndarray] = []
    camera_metrics = []
    for cur_frame_idx in frames:
        with torch.no_grad():
            cur_geom_w = endecoder.mano_forward(**prepare_mano_frame(mano_w, cur_frame_idx, device))
            cur_geom_c = endecoder.mano_forward(**prepare_mano_frame(mano_c, cur_frame_idx, device))
            cur_geom_w_to_c = transform_world_geom_to_raw_camera(cur_geom_w, t_w2c_raw[cur_frame_idx])
            cur_geom_w_to_camlike = transform_world_geom_to_raw_camera(
                cur_geom_w,
                t_w2c_raw[camlike_camera_frame],
            )

        cur_verts_c = cur_geom_c["verts"][0, 0].detach().cpu()
        cur_verts_w_to_c = cur_geom_w_to_c["verts"][0, 0].detach().cpu()
        cur_joints_c = cur_geom_c["joints"][0, 0].detach().cpu()
        cur_joints_w_to_c = cur_geom_w_to_c["joints"][0, 0].detach().cpu()
        cur_vert_l2 = torch.linalg.norm(cur_verts_w_to_c - cur_verts_c, dim=-1)
        cur_joint_l2 = torch.linalg.norm(cur_joints_w_to_c - cur_joints_c, dim=-1)
        camera_metrics.append(
            {
                "frame_idx": int(cur_frame_idx),
                "verts_mean_l2": float(cur_vert_l2.mean().item()),
                "verts_max_l2": float(cur_vert_l2.max().item()),
                "joints_mean_l2": float(cur_joint_l2.mean().item()),
                "joints_max_l2": float(cur_joint_l2.max().item()),
            }
        )

        background = load_background(
            sample,
            cur_frame_idx,
            fallback_shape=fallback_shape,
            rgb_background=args.rgb_background,
        )
        camera_frames.append(
            render_camera_overlay(
                background,
                cur_geom_c,
                cur_geom_w_to_c,
                K,
                cur_frame_idx,
                args,
            )
        )
        camlike_3d_frames.append(
            render_overlay(
                None,
                xyz_points=xyz_points,
                xyz_rgb=xyz_rgb,
                verts_c=cur_geom_w_to_camlike["verts"][0, 0].detach().cpu().numpy(),
                verts_w_to_c=cur_geom_w_to_camlike["verts"][0, 0].detach().cpu().numpy(),
                joints_c=cur_geom_w_to_camlike["joints"][0, 0].detach().cpu().numpy(),
                joints_w_to_c=cur_geom_w_to_camlike["joints"][0, 0].detach().cpu().numpy(),
                endecoder=endecoder,
                args=args,
                elev=args.camlike_elev,
                azim=args.camlike_azim,
                zoom_radius=args.camlike_zoom_radius,
                axis_margin=args.camlike_axis_margin,
                min_zoom_xyz_points=args.camlike_min_xyz_points,
                point_alpha=args.camlike_point_alpha,
                point_size=args.camlike_point_size,
                point_gray=args.camlike_point_gray,
                show_direct_mesh=False,
                contact_radius=args.camlike_contact_radius,
            )
        )

    camera_png_path = out_dir / f"frame_{frame_idx:04d}_camera_overlay.png"
    camera_video_path = out_dir / "camera_overlay.mp4"
    camlike_3d_png_path = out_dir / f"frame_{frame_idx:04d}_camlike_3d_overlay.png"
    camlike_3d_video_path = out_dir / "camlike_3d_overlay.mp4"
    if camera_frames:
        save_rgb(camera_png_path, camera_frames[0])
        if len(camera_frames) > 1:
            write_rgb_video(camera_video_path, camera_frames, fps=args.fps)
    if camlike_3d_frames:
        save_rgb(camlike_3d_png_path, camlike_3d_frames[0])
        if len(camlike_3d_frames) > 1:
            write_rgb_video(camlike_3d_video_path, camlike_3d_frames, fps=args.fps)

    summary = {
        "sample_path": str(args.sample_path),
        "frame_idx": int(frame_idx),
        "frames": [int(item) for item in frames],
        "has_T_w2c_raw": True,
        "T_w2c_raw_shape": list(t_w2c_raw.shape),
        "overlay_paths": overlay_paths,
        "camera_overlay_path": str(camera_png_path) if camera_frames else None,
        "camera_overlay_video_path": str(camera_video_path) if len(camera_frames) > 1 else None,
        "camlike_3d_overlay_path": str(camlike_3d_png_path) if camlike_3d_frames else None,
        "camlike_3d_overlay_video_path": (
            str(camlike_3d_video_path) if len(camlike_3d_frames) > 1 else None
        ),
        "camlike_camera_frame": int(camlike_camera_frame),
        "xyz": xyz_meta,
        "world_to_raw_cam_vs_mano_c": {
            "verts_mean_l2": float(vert_l2.mean().item()),
            "verts_max_l2": float(vert_l2.max().item()),
            "joints_mean_l2": float(joint_l2.mean().item()),
            "joints_max_l2": float(joint_l2.max().item()),
            "transl_mean_l2": float(transl_l2.mean().item()),
            "transl_max_l2": float(transl_l2.max().item()),
        },
        "camera_overlay_metrics": camera_metrics,
        "note": (
            "Bright hand mesh is mano_params_w transformed by T_w2c_raw[frame_idx]. "
            "Muted hand mesh is mano_params_c directly. These should overlap if raw "
            "world/camera alignment is correct. The camera overlay draws projected "
            "vertices/joints on the RGB background; it is the primary alignment check."
        ),
    }
    summary_path = out_dir / f"frame_{frame_idx:04d}_alignment_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(tensor_to_jsonable(summary), f, indent=2, ensure_ascii=True)

    print(json.dumps(tensor_to_jsonable(summary), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
