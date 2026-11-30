#!/usr/bin/env python3
"""Render a reconstruction c0 rollout inside the first-frame 3D point cloud.

The point cloud in ``sample['xyzmap']`` is already expressed in the raw first
camera.  This script decodes the prediction with the same implementation used
by ``demo/render_only.py --geometry-source world_raw``, but keeps every rollout
frame in that fixed camera-0 coordinate system.  The resulting video therefore
shows actual c0 motion rather than a moving-camera projection.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import (  # noqa: E402
    load_pt,
    save_json,
    write_browser_compatible_rgb_video,
)
from demo.render_only import (  # noqa: E402
    _compute_gt_world_raw_cam_geom,
    _compute_pred_world_raw_cam_geom,
    _nearest_valid_pred_anchor_frame_indices,
)


HAND_SPECS = (
    (0, "left", np.array([0.10, 0.72, 0.68], dtype=np.float32)),
    (1, "right", np.array([0.92, 0.36, 0.24], dtype=np.float32)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Draw a reconstruction c0 rollout and its wrist trajectories in "
            "sample.xyzmap from the first raw camera."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing sample.pt and predict_output.pt.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--video-name", default="c0_rollout_first_pointcloud.mp4")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Render every Nth rollout frame; the final frame is always included.",
    )
    parser.add_argument(
        "--max-render-frames",
        type=int,
        default=0,
        help="Evenly subsample to at most this many video frames; 0 keeps all.",
    )
    parser.add_argument("--max-points", type=int, default=30000)
    parser.add_argument("--point-size", type=float, default=0.45)
    parser.add_argument("--point-alpha", type=float, default=0.34)
    parser.add_argument("--mesh-alpha", type=float, default=0.48)
    parser.add_argument(
        "--scene-crop-margin",
        type=float,
        default=0.25,
        help=(
            "Keep xyz points within this many meters of the full predicted "
            "rollout bounds. Pass a negative value to disable cropping."
        ),
    )
    parser.add_argument("--min-camera-z", type=float, default=0.02)
    parser.add_argument(
        "--max-camera-z",
        type=float,
        default=3.0,
        help="Discard farther xyz points; pass 0 to disable the upper limit.",
    )
    parser.add_argument("--camera-elev", type=float, default=22.0)
    parser.add_argument("--camera-azim", type=float, default=-62.0)
    parser.add_argument("--axis-margin", type=float, default=0.06)
    parser.add_argument("--figure-width", type=float, default=9.6)
    parser.add_argument("--figure-height", type=float, default=8.4)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument(
        "--c0-anchor-source",
        choices=("pred", "gt"),
        default="pred",
        help=(
            "pred matches the direct-vs-c0 renderer: independently use the "
            "nearest valid direct prediction as each hand's absolute anchor."
        ),
    )
    parser.add_argument(
        "--show-full-trajectory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw the complete trajectory faintly behind the cumulative path.",
    )
    parser.add_argument(
        "--show-gt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also draw GT transformed into the same first-camera coordinates.",
    )
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    return parser.parse_args()


def to_numpy(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def hand_valid_mask(sample: dict[str, Any], frames: int) -> np.ndarray:
    mask = sample.get("mask")
    value = mask.get("hand_valid_mask") if isinstance(mask, dict) else None
    if value is None:
        return np.ones((frames, 2), dtype=bool)
    valid = to_numpy(value).astype(bool)
    if valid.ndim == 3 and valid.shape[0] == 1:
        valid = valid[0]
    if valid.ndim == 1 and valid.shape[0] == frames:
        valid = np.repeat(valid[:, None], 2, axis=1)
    if valid.shape != (frames, 2):
        raise ValueError(
            f"Expected hand_valid_mask shape {(frames, 2)}, got {valid.shape}"
        )
    return valid


def selected_frame_indices(
    length: int,
    frame_stride: int,
    max_render_frames: int,
) -> list[int]:
    if length < 1:
        raise ValueError("Prediction contains no frames")
    if frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    frames = list(range(0, length, frame_stride))
    if frames[-1] != length - 1:
        frames.append(length - 1)
    if max_render_frames > 0 and len(frames) > max_render_frames:
        if max_render_frames == 1:
            frames = [length - 1]
        else:
            positions = np.linspace(0, len(frames) - 1, max_render_frames, dtype=int)
            frames = [frames[index] for index in np.unique(positions)]
    return frames


def resize_point_colors(first_img: Any, height: int, width: int) -> np.ndarray:
    import cv2

    image = to_numpy(first_img)
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected first_img HWC RGB, got {image.shape}")
    if image.shape[:2] != (height, width):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32)
    if image.max(initial=0.0) > 1.0:
        image /= 255.0
    return np.clip(image, 0.0, 1.0)


def load_first_pointcloud(
    sample: dict[str, Any],
    focus_points: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    if "xyzmap" not in sample:
        raise KeyError("sample.pt does not contain xyzmap")
    xyzmap = to_numpy(sample["xyzmap"]).astype(np.float32)
    if xyzmap.ndim == 4:
        xyzmap = xyzmap[0]
    if xyzmap.ndim != 3 or xyzmap.shape[-1] != 3:
        raise ValueError(f"Expected xyzmap HWC with 3 channels, got {xyzmap.shape}")

    colors = None
    if "first_img" in sample:
        colors = resize_point_colors(
            sample["first_img"],
            height=xyzmap.shape[0],
            width=xyzmap.shape[1],
        )

    valid = np.isfinite(xyzmap).all(axis=-1)
    valid &= np.linalg.norm(xyzmap, axis=-1) > 1e-8
    valid &= xyzmap[..., 2] > args.min_camera_z
    if args.max_camera_z > 0:
        valid &= xyzmap[..., 2] <= args.max_camera_z
    points = xyzmap[valid]
    point_colors = colors[valid] if colors is not None else None
    valid_before_crop = int(points.shape[0])

    crop_applied = args.scene_crop_margin >= 0 and focus_points.size > 0
    crop_fallback = False
    if crop_applied:
        focus_min = np.nanmin(focus_points, axis=0) - args.scene_crop_margin
        focus_max = np.nanmax(focus_points, axis=0) + args.scene_crop_margin
        keep = np.logical_and(points >= focus_min[None], points <= focus_max[None]).all(
            axis=1
        )
        if int(keep.sum()) >= 100:
            points = points[keep]
            if point_colors is not None:
                point_colors = point_colors[keep]
        else:
            crop_fallback = True

    points_after_crop = int(points.shape[0])
    if args.max_points > 0 and points.shape[0] > args.max_points:
        rng = np.random.default_rng(17)
        keep = np.sort(
            rng.choice(points.shape[0], size=args.max_points, replace=False)
        )
        points = points[keep]
        if point_colors is not None:
            point_colors = point_colors[keep]

    meta = {
        "source": "sample.xyzmap",
        "source_frame_idx": 0,
        "coordinate_space": "raw_camera_frame_0",
        "xyzmap_shape": list(xyzmap.shape),
        "colored_from": "sample.first_img resized to xyzmap" if colors is not None else None,
        "valid_points_before_crop": valid_before_crop,
        "scene_crop_margin_m": args.scene_crop_margin,
        "crop_applied": crop_applied and not crop_fallback,
        "crop_fallback_to_full_cloud": crop_fallback,
        "points_after_crop": points_after_crop,
        "rendered_points": int(points.shape[0]),
    }
    return points.astype(np.float32), point_colors, meta


def geometry_arrays(geom: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    verts = to_numpy(geom["verts"]).astype(np.float32)
    joints = to_numpy(geom["joints"]).astype(np.float32)
    if verts.ndim == 5 and verts.shape[0] == 1:
        verts = verts[0]
    if joints.ndim == 5 and joints.shape[0] == 1:
        joints = joints[0]
    if verts.ndim != 4 or verts.shape[1] != 2 or verts.shape[-1] != 3:
        raise ValueError(f"Unexpected MANO verts shape: {verts.shape}")
    if joints.ndim != 4 or joints.shape[1] != 2 or joints.shape[-1] != 3:
        raise ValueError(f"Unexpected MANO joints shape: {joints.shape}")
    if not np.isfinite(verts).all() or not np.isfinite(joints).all():
        raise ValueError("Decoded c0 geometry contains non-finite values")
    return verts, joints


def prediction_faces(prediction: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    faces = []
    for key in ("left_faces", "right_faces"):
        if key not in prediction:
            raise KeyError(f"predict_output.pt does not contain {key}")
        value = to_numpy(prediction[key]).astype(np.int32)
        if value.ndim != 2 or value.shape[-1] != 3:
            raise ValueError(f"Unexpected {key} shape: {value.shape}")
        faces.append(value)
    return faces[0], faces[1]


def focus_geometry_points(verts: np.ndarray, active_hands: np.ndarray) -> np.ndarray:
    chunks = [verts[:, side].reshape(-1, 3) for side in range(2) if active_hands[side]]
    if not chunks:
        raise RuntimeError("No hand is valid anywhere in this sequence")
    return np.concatenate(chunks, axis=0)


def equal_axis_limits(points: np.ndarray, margin: float) -> tuple[np.ndarray, float]:
    finite = points[np.isfinite(points).all(axis=-1)]
    if not finite.size:
        raise ValueError("Cannot set 3D bounds from an empty point set")
    mins = finite.min(axis=0)
    maxs = finite.max(axis=0)
    center = (mins + maxs) * 0.5
    half_span = float(np.max(maxs - mins)) * 0.5
    if not np.isfinite(half_span) or half_span < 1e-5:
        half_span = 0.5
    return center, half_span * (1.0 + margin)


def trajectory_length(points: np.ndarray) -> float:
    if points.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=-1).sum())


def render_frame(
    *,
    frame_idx: int,
    pred_verts: np.ndarray,
    pred_joints: np.ndarray,
    gt_verts: np.ndarray | None,
    gt_joints: np.ndarray | None,
    faces: tuple[np.ndarray, np.ndarray],
    hand_valid: np.ndarray,
    active_hands: np.ndarray,
    anchor_frames: np.ndarray,
    xyz_points: np.ndarray,
    xyz_colors: np.ndarray | None,
    axis_center: np.ndarray,
    axis_half_span: float,
    args: argparse.Namespace,
) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(
        figsize=(args.figure_width, args.figure_height),
        dpi=args.dpi,
    )
    ax = fig.add_subplot(111, projection="3d")

    if xyz_points.size:
        colors = (
            xyz_colors
            if xyz_colors is not None
            else np.full((xyz_points.shape[0], 3), 0.52, dtype=np.float32)
        )
        ax.scatter(
            xyz_points[:, 0],
            xyz_points[:, 1],
            xyz_points[:, 2],
            s=args.point_size,
            c=colors,
            alpha=args.point_alpha,
            linewidths=0,
            rasterized=True,
        )

    for side, name, color in HAND_SPECS:
        if not active_hands[side]:
            continue
        pred_traj = pred_joints[:, side, 0]
        if args.show_full_trajectory:
            ax.plot(
                pred_traj[:, 0],
                pred_traj[:, 1],
                pred_traj[:, 2],
                color=color,
                alpha=0.24,
                linewidth=1.2,
                linestyle=":",
            )
        visited = pred_traj[: frame_idx + 1]
        ax.plot(
            visited[:, 0],
            visited[:, 1],
            visited[:, 2],
            color=color,
            alpha=0.98,
            linewidth=2.7,
            label=f"pred {name} wrist",
        )
        anchor_idx = int(anchor_frames[side])
        anchor_point = pred_traj[anchor_idx]
        ax.scatter(
            anchor_point[0],
            anchor_point[1],
            anchor_point[2],
            s=58,
            c=[color],
            edgecolors="black",
            linewidths=0.6,
            marker="*",
            depthshade=False,
        )
        ax.text(
            anchor_point[0],
            anchor_point[1],
            anchor_point[2],
            f"  anchor f{anchor_idx}",
            color=color,
            fontsize=7,
        )

        if hand_valid[frame_idx, side]:
            verts = pred_verts[frame_idx, side]
            mesh = Poly3DCollection(
                verts[faces[side]],
                facecolors=np.append(color, args.mesh_alpha),
                edgecolors=np.append(color * 0.60, min(0.65, args.mesh_alpha)),
                linewidths=0.12,
            )
            ax.add_collection3d(mesh)
            current = pred_traj[frame_idx]
            ax.scatter(
                current[0],
                current[1],
                current[2],
                s=28,
                c=[color],
                edgecolors="white",
                linewidths=0.7,
                depthshade=False,
            )

        if gt_joints is not None:
            gt_color = np.clip(color * 0.52, 0.0, 1.0)
            gt_traj = gt_joints[:, side, 0]
            if args.show_full_trajectory:
                ax.plot(
                    gt_traj[:, 0],
                    gt_traj[:, 1],
                    gt_traj[:, 2],
                    color=gt_color,
                    alpha=0.22,
                    linewidth=1.0,
                    linestyle=":",
                )
            gt_visited = gt_traj[: frame_idx + 1]
            ax.plot(
                gt_visited[:, 0],
                gt_visited[:, 1],
                gt_visited[:, 2],
                color=gt_color,
                alpha=0.92,
                linewidth=1.8,
                linestyle="--",
                label=f"GT {name} wrist",
            )
            if gt_verts is not None and hand_valid[frame_idx, side]:
                verts = gt_verts[frame_idx, side]
                gt_mesh = Poly3DCollection(
                    verts[faces[side]],
                    facecolors=np.append(gt_color, 0.14),
                    edgecolors=np.append(gt_color, 0.18),
                    linewidths=0.08,
                )
                ax.add_collection3d(gt_mesh)

    ax.set_xlim(axis_center[0] - axis_half_span, axis_center[0] + axis_half_span)
    ax.set_ylim(axis_center[1] - axis_half_span, axis_center[1] + axis_half_span)
    ax.set_zlim(axis_center[2] - axis_half_span, axis_center[2] + axis_half_span)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    ax.set_xlabel("x_c0 [m]")
    ax.set_ylabel("y_c0 [m]")
    ax.set_zlabel("z_c0 [m]")
    ax.view_init(elev=args.camera_elev, azim=args.camera_azim)
    ax.set_title(
        "C0 rollout in first-frame point cloud\n"
        f"rollout frame {frame_idx}/{pred_verts.shape[0] - 1}"
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return image


def save_rgb(path: Path, image: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(path),
        cv2.cvtColor(image.astype(np.uint8, copy=False), cv2.COLOR_RGB2BGR),
    )


def validate_args(args: argparse.Namespace) -> None:
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.max_points < 0:
        raise ValueError("--max-points must be non-negative")
    if args.point_size <= 0:
        raise ValueError("--point-size must be positive")
    if not 0.0 <= args.point_alpha <= 1.0:
        raise ValueError("--point-alpha must be in [0, 1]")
    if not 0.0 <= args.mesh_alpha <= 1.0:
        raise ValueError("--mesh-alpha must be in [0, 1]")
    if args.dpi <= 0 or args.figure_width <= 0 or args.figure_height <= 0:
        raise ValueError("Figure dimensions and DPI must be positive")
    for name in ("sample.pt", "predict_output.pt"):
        path = args.data_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)


def main() -> None:
    args = parse_args()
    validate_args(args)

    sample_path = args.data_dir / "sample.pt"
    prediction_path = args.data_dir / "predict_output.pt"
    sample = load_pt(sample_path)
    prediction = load_pt(prediction_path)

    decode_dict = prediction.get("decode_dict")
    if not isinstance(decode_dict, dict):
        raise KeyError("predict_output.pt does not contain decode_dict")
    hand_pose = decode_dict.get("hand_pose")
    if hand_pose is None:
        raise KeyError("prediction.decode_dict does not contain hand_pose")
    length = int(to_numpy(hand_pose).shape[0])
    valid = hand_valid_mask(sample, length)
    active_hands = valid.any(axis=0)
    first_valid = np.flatnonzero(valid.any(axis=1))
    if not first_valid.size:
        raise RuntimeError("No valid hand frame exists in this sample")

    pred_anchor_tensor = None
    if args.c0_anchor_source == "pred":
        pred_anchor_tensor = _nearest_valid_pred_anchor_frame_indices(
            sample,
            prediction,
        )
        anchor_frames = to_numpy(pred_anchor_tensor)[0].astype(np.int64)
    else:
        anchor_frames = np.zeros(2, dtype=np.int64)

    pred_geom = _compute_pred_world_raw_cam_geom(
        prediction=prediction,
        raw_sample=sample,
        mano_assets_root=args.mano_assets_root,
        orientation_source="pred_global_orient_gv",
        translation_rollout_source="sample_w",
        c0_anchor_source=args.c0_anchor_source,
        anchor_frame_idx=int(first_valid[0]),
        use_cam0_render=True,
        pred_anchor_frame_indices=pred_anchor_tensor,
    )
    pred_verts, pred_joints = geometry_arrays(pred_geom)
    if pred_verts.shape[0] != length:
        raise ValueError(
            f"Decoded geometry length {pred_verts.shape[0]} != prediction length {length}"
        )

    gt_verts = gt_joints = None
    if args.show_gt:
        gt_geom = _compute_gt_world_raw_cam_geom(
            sample,
            args.mano_assets_root,
            use_cam0_render=True,
        )
        if gt_geom is None:
            raise KeyError("--show-gt requires sample.mano_params_w")
        gt_verts, gt_joints = geometry_arrays(gt_geom)

    faces = prediction_faces(prediction)
    focus_points = focus_geometry_points(pred_verts, active_hands)
    xyz_points, xyz_colors, xyz_meta = load_first_pointcloud(
        sample,
        focus_points,
        args,
    )
    bounds_points = [focus_points]
    if xyz_points.size:
        bounds_points.append(xyz_points)
    if gt_verts is not None:
        bounds_points.append(focus_geometry_points(gt_verts, active_hands))
    axis_center, axis_half_span = equal_axis_limits(
        np.concatenate(bounds_points, axis=0),
        args.axis_margin,
    )

    frames = selected_frame_indices(
        length,
        args.frame_stride,
        args.max_render_frames,
    )
    print(
        "C0 anchors: "
        + ", ".join(
            f"{name}=f{int(anchor_frames[side])}"
            for side, name, _ in HAND_SPECS
            if active_hands[side]
        ),
        flush=True,
    )
    print(
        f"Rendering {len(frames)} frames with {xyz_points.shape[0]} first-frame xyz points",
        flush=True,
    )

    images: list[np.ndarray] = []
    for output_idx, frame_idx in enumerate(frames):
        images.append(
            render_frame(
                frame_idx=frame_idx,
                pred_verts=pred_verts,
                pred_joints=pred_joints,
                gt_verts=gt_verts,
                gt_joints=gt_joints,
                faces=faces,
                hand_valid=valid,
                active_hands=active_hands,
                anchor_frames=anchor_frames,
                xyz_points=xyz_points,
                xyz_colors=xyz_colors,
                axis_center=axis_center,
                axis_half_span=axis_half_span,
                args=args,
            )
        )
        if output_idx == 0 or (output_idx + 1) % 25 == 0 or output_idx + 1 == len(frames):
            print(
                f"  rendered {output_idx + 1}/{len(frames)} (rollout frame {frame_idx})",
                flush=True,
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    video_path = args.out_dir / args.video_name
    final_image_path = args.out_dir / "c0_rollout_first_pointcloud_final.png"
    write_browser_compatible_rgb_video(video_path, images, fps=args.fps)
    save_rgb(final_image_path, images[-1])

    path_lengths = {
        name: trajectory_length(pred_joints[:, side, 0])
        for side, name, _ in HAND_SPECS
        if active_hands[side]
    }
    manifest = {
        "kind": "reconstruction_c0_rollout_first_frame_pointcloud",
        "sample_path": str(sample_path.resolve()),
        "prediction_path": str(prediction_path.resolve()),
        "video_path": str(video_path.resolve()),
        "final_image_path": str(final_image_path.resolve()),
        "coordinate_space": "raw_camera_frame_0",
        "extrinsic": "T_w2c_raw[0]",
        "pointcloud": xyz_meta,
        "rollout": {
            "decoder": "demo.render_only._compute_pred_world_raw_cam_geom(use_cam0_render=True)",
            "representation_keys": sorted(decode_dict.keys()),
            "anchor_source": args.c0_anchor_source,
            "anchor_policy": (
                "nearest_valid_direct_prediction_per_hand"
                if args.c0_anchor_source == "pred"
                else "gt_frame_zero"
            ),
            "anchor_frames": {
                name: int(anchor_frames[side])
                for side, name, _ in HAND_SPECS
                if active_hands[side]
            },
            "trajectory_source": "decoded MANO wrist joint 0",
            "trajectory_length_m": path_lengths,
        },
        "show_gt": bool(args.show_gt),
        "sequence_length": length,
        "rendered_frame_indices": frames,
        "fps": args.fps,
        "active_hands": [
            name
            for side, name, _ in HAND_SPECS
            if active_hands[side]
        ],
        "camera_view": {
            "elev": args.camera_elev,
            "azim": args.camera_azim,
            "axis_center": axis_center.tolist(),
            "axis_half_span": axis_half_span,
        },
    }
    manifest_path = args.out_dir / "c0_rollout_first_pointcloud_manifest.json"
    save_json(manifest_path, manifest)
    print(f"Video: {video_path}", flush=True)
    print(f"Final frame: {final_image_path}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
