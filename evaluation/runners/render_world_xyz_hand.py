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

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import load_pt, save_json, tensor_to_python  # noqa: E402
from model.mano_endecoder import MANOEnDecoder  # noqa: E402


LEFT_COLOR = np.array([0.10, 0.74, 0.70], dtype=np.float32)
RIGHT_COLOR = np.array([0.95, 0.48, 0.33], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render predicted and GT hand motion. By default this skips xyzmap "
            "points; pass --show-xyz when a point cloud overlay is needed."
        ),
    )
    parser.add_argument(
        "data_dir",
        type=Path,
        default=None,
        nargs="?",
        help="Directory containing sample.pt and predict_output.pt.",
    )
    parser.add_argument("--sample-path", type=Path, default=None)
    parser.add_argument("--prediction-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "world_render_out")
    parser.add_argument(
        "--exact-out-dir",
        action="store_true",
        default=False,
        help="Write renders directly into --out-dir instead of adding an auto-named subdirectory.",
    )
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument(
        "--space",
        choices=["cam", "world", "cam_from_world"],
        default="cam_from_world",
        help=(
            "cam: render pred_mano_params_c/mano_params_c in camera coordinates. "
            "world: render transl_w rollout in world coordinates. "
            "cam_from_world: render transl_w rollout, then transform the hand to the "
            "selected camera frame coordinates."
        ),
    )
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--frame-idx", type=int, default=0)
    parser.add_argument("--render-all", action="store_true", default=False)
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--xyz-frame-idx", type=int, default=0)
    parser.add_argument("--show-xyz", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-points", type=int, default=20000)
    parser.add_argument("--point-size", type=float, default=0.4)
    parser.add_argument("--mesh-alpha", type=float, default=0.35)
    parser.add_argument("--gt-mesh-alpha", type=float, default=0.16)
    parser.add_argument("--show-gt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show-trajectories", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mano-assets-root", type=str, default="assets/mano_v1_2")
    parser.add_argument(
        "--orientation-source",
        choices=["sample_w", "pred_global_orient_gv"],
        default="pred_global_orient_gv",
        help=(
            "pred_global_orient_gv uses decoded global_orient_gv as the predicted "
            "world/gravity-aligned mesh orientation. sample_w uses sample "
            "mano_params_w.global_orient for orientation, matching the training "
            "rollout loss and useful only for ablations/debugging."
        ),
    )
    parser.add_argument("--camera-elev", type=float, default=22.0)
    parser.add_argument("--camera-azim", type=float, default=-62.0)
    parser.add_argument("--axis-margin", type=float, default=0.10)
    parser.add_argument("--min-camera-z", type=float, default=0.02)
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.data_dir is not None:
        sample_path = args.sample_path or args.data_dir / "sample.pt"
        prediction_path = args.prediction_path or args.data_dir / "predict_output.pt"
        out_dir = args.out_dir if args.exact_out_dir else args.out_dir / f"world__{args.data_dir.name}"
    else:
        if args.sample_path is None or args.prediction_path is None:
            raise ValueError("Pass data_dir or provide both --sample-path and --prediction-path.")
        sample_path = args.sample_path
        prediction_path = args.prediction_path
        out_dir = (
            args.out_dir
            if args.exact_out_dir
            else args.out_dir / f"world__{prediction_path.stem}__{sample_path.stem}"
        )
    return sample_path, prediction_path, out_dir


def to_tensor(value: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().cpu().to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


def ensure_batched(value: torch.Tensor, batched_ndim: int) -> torch.Tensor:
    if value.ndim == batched_ndim - 1:
        return value.unsqueeze(0)
    if value.ndim == batched_ndim:
        return value
    return value


def squeeze_optional_batch(value: torch.Tensor) -> torch.Tensor:
    if value.ndim > 0 and value.shape[0] == 1:
        return value[0]
    return value


def get_sequence_length(sample: dict[str, Any], prediction: dict[str, Any]) -> int:
    if "length" in sample:
        length = sample["length"]
        if torch.is_tensor(length):
            return int(length.detach().cpu().reshape(-1)[0].item())
        return int(length)
    decode_dict = prediction.get("decode_dict", {})
    hand_pose = decode_dict.get("hand_pose")
    if torch.is_tensor(hand_pose):
        return int(hand_pose.shape[0])
    raise KeyError("Could not infer sequence length.")


def frame_indices(length: int, args: argparse.Namespace) -> list[int]:
    if args.render_all:
        count = min(length, max(1, int(args.max_frames)))
        if count == length:
            return list(range(length))
        return np.linspace(0, length - 1, num=count, dtype=int).tolist()
    if args.frame_idx < 0 or args.frame_idx >= length:
        raise IndexError(f"frame_idx={args.frame_idx} out of range for length={length}")
    return [args.frame_idx]


def select_sequence_item(value: Any, frame_idx: int | None = None) -> np.ndarray:
    arr = to_tensor(value).numpy()
    if frame_idx is not None and arr.ndim >= 4:
        frame_idx = min(frame_idx, arr.shape[0] - 1)
        arr = arr[frame_idx]
    return np.asarray(arr)


def load_xyz_points(
    sample: dict[str, Any],
    xyz_frame_idx: int,
    max_points: int,
    min_camera_z: float,
    space: str,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    if "xyzmap" not in sample:
        raise KeyError("sample does not contain xyzmap.")

    xyz_cam = select_sequence_item(sample["xyzmap"], frame_idx=xyz_frame_idx).astype(np.float32)
    if xyz_cam.ndim != 3 or xyz_cam.shape[-1] != 3:
        raise ValueError(f"Expected xyzmap shape (H, W, 3), got {xyz_cam.shape}")

    rgb = None
    if "first_img" in sample:
        rgb_candidate = select_sequence_item(sample["first_img"], frame_idx=xyz_frame_idx)
        if rgb_candidate.shape[:2] == xyz_cam.shape[:2] and rgb_candidate.shape[-1] == 3:
            rgb = rgb_candidate.astype(np.float32)
            if rgb.max() > 1.0:
                rgb = rgb / 255.0
            rgb = np.clip(rgb, 0.0, 1.0)

    valid = np.isfinite(xyz_cam).all(axis=-1)
    valid &= np.linalg.norm(xyz_cam, axis=-1) > 1e-8
    if min_camera_z is not None:
        valid &= xyz_cam[..., 2] > float(min_camera_z)

    xyz_flat = xyz_cam[valid].reshape(-1, 3)
    rgb_flat = rgb[valid].reshape(-1, 3) if rgb is not None else None

    transform_meta: dict[str, Any] = {
        "xyz_source_frame": int(xyz_frame_idx),
        "space": space,
    }
    if space in {"cam", "cam_from_world"}:
        xyz_out = xyz_flat
        transform_meta["xyz_transform"] = "identity_camera_space"
    elif "T_w2c" in sample:
        T_w2c = to_tensor(sample["T_w2c"]).numpy()
        if T_w2c.ndim == 3:
            t_idx = min(xyz_frame_idx, T_w2c.shape[0] - 1)
            T = T_w2c[t_idx]
        else:
            t_idx = 0
            T = T_w2c
        R = T[:3, :3]
        t = T[:3, 3]
        xyz_out = (xyz_flat - t[None, :]) @ R
        transform_meta["xyz_transform"] = "camera_to_world_via_T_w2c"
        transform_meta["xyz_transform_frame"] = int(t_idx)
    else:
        xyz_out = xyz_flat
        transform_meta["xyz_transform"] = "identity_no_T_w2c_found"

    if xyz_out.shape[0] > max_points:
        rng = np.random.default_rng(17)
        keep = rng.choice(xyz_out.shape[0], size=max_points, replace=False)
        xyz_out = xyz_out[keep]
        if rgb_flat is not None:
            rgb_flat = rgb_flat[keep]

    transform_meta["num_xyz_points"] = int(xyz_out.shape[0])
    return xyz_out.astype(np.float32), rgb_flat, transform_meta


def get_valid_hands(sample: dict[str, Any], frame_idx: int) -> np.ndarray:
    mask = sample.get("mask", {})
    hand_valid = mask.get("hand_valid_mask")
    if hand_valid is None:
        return np.ones(2, dtype=bool)
    hand_valid_t = to_tensor(hand_valid, dtype=torch.bool)
    hand_valid_t = squeeze_optional_batch(hand_valid_t)
    if hand_valid_t.ndim == 1:
        return np.array([bool(hand_valid_t[frame_idx]), bool(hand_valid_t[frame_idx])])
    frame_idx = min(frame_idx, hand_valid_t.shape[0] - 1)
    return hand_valid_t[frame_idx].detach().cpu().numpy().astype(bool)


def compute_pred_world_geom(
    sample: dict[str, Any],
    prediction: dict[str, Any],
    endecoder: MANOEnDecoder,
    orientation_source: str,
) -> dict[str, torch.Tensor]:
    decode_dict = prediction["decode_dict"]

    hand_pose = ensure_batched(to_tensor(decode_dict["hand_pose"]), 4)
    betas = ensure_batched(to_tensor(decode_dict["betas"]), 4)

    mano_w = sample.get("mano_params_w")
    if not isinstance(mano_w, dict):
        raise KeyError("sample does not contain mano_params_w required for world rollout init.")

    sample_global_orient_w = ensure_batched(to_tensor(mano_w["global_orient"]), 4)
    sample_transl_w = ensure_batched(to_tensor(mano_w["transl"]), 4)

    if orientation_source == "pred_global_orient_gv":
        global_orient = ensure_batched(to_tensor(decode_dict["global_orient_gv"]), 4)
    else:
        global_orient = sample_global_orient_w

    init_transl = sample_transl_w[:, [0]]
    if "local_transl_vel" in decode_dict:
        local_vel = ensure_batched(
            to_tensor(decode_dict["local_transl_vel"]),
            4,
        )
        pred_transl_w = endecoder.rollout_local_transl_vel(
            local_vel,
            sample_global_orient_w,
            init_transl,
        )
    elif "relative_transl_w" in decode_dict:
        pred_transl_w = init_transl + ensure_batched(
            to_tensor(decode_dict["relative_transl_w"]),
            4,
        )
    elif "relative_transl_gv0" in decode_dict:
        if "T_w2c_raw" not in sample or "R_c2gv" not in sample:
            raise KeyError(
                "relative_gv0 world rendering requires T_w2c_raw and R_c2gv"
            )
        relative_w = endecoder.relative_transl_gv0_to_world_from_extrinsics(
            ensure_batched(to_tensor(decode_dict["relative_transl_gv0"]), 4),
            ensure_batched(to_tensor(sample["R_c2gv"]), 4)[:, 0],
            ensure_batched(to_tensor(sample["T_w2c_raw"]), 4)[:, 0],
        )
        pred_transl_w = init_transl + relative_w
    else:
        raise KeyError(
            "decode_dict must contain local_transl_vel or relative_transl_gv0"
        )

    with torch.no_grad():
        geom_w = endecoder.mano_forward(
            hand_pose=hand_pose,
            betas=betas,
            global_orient=global_orient,
            transl=pred_transl_w,
        )

    geom_w["pred_transl_w"] = pred_transl_w
    geom_w["global_orient_source"] = orientation_source
    return geom_w


def compute_gt_world_geom(
    sample: dict[str, Any],
    endecoder: MANOEnDecoder,
) -> dict[str, torch.Tensor]:
    mano_w = sample.get("mano_params_w")
    if not isinstance(mano_w, dict):
        raise KeyError("sample does not contain mano_params_w required for GT world hand.")

    hand_pose = ensure_batched(to_tensor(mano_w["pose"]), 4)
    betas = ensure_batched(to_tensor(mano_w["shape"]), 4)
    global_orient = ensure_batched(to_tensor(mano_w["global_orient"]), 4)
    transl = ensure_batched(to_tensor(mano_w["transl"]), 4)

    with torch.no_grad():
        geom_w = endecoder.mano_forward(
            hand_pose=hand_pose,
            betas=betas,
            global_orient=global_orient,
            transl=transl,
        )
    geom_w["transl_w"] = transl
    return geom_w


def compute_pred_cam_geom(
    prediction: dict[str, Any],
    endecoder: MANOEnDecoder,
) -> dict[str, torch.Tensor]:
    pred_mano_params_c = prediction.get("pred_mano_params_c")
    if not isinstance(pred_mano_params_c, dict):
        raise KeyError("prediction does not contain pred_mano_params_c.")

    hand_pose = ensure_batched(to_tensor(pred_mano_params_c["hand_pose"]), 4)
    betas = ensure_batched(to_tensor(pred_mano_params_c["betas"]), 4)
    global_orient = ensure_batched(to_tensor(pred_mano_params_c["global_orient"]), 4)
    transl = ensure_batched(to_tensor(pred_mano_params_c["transl"]), 4)

    with torch.no_grad():
        geom_c = endecoder.mano_forward(
            hand_pose=hand_pose,
            betas=betas,
            global_orient=global_orient,
            transl=transl,
        )
    geom_c["pred_transl_c"] = transl
    return geom_c


def compute_gt_cam_geom(
    sample: dict[str, Any],
    endecoder: MANOEnDecoder,
) -> dict[str, torch.Tensor]:
    mano_c = sample.get("mano_params_c")
    if not isinstance(mano_c, dict):
        raise KeyError("sample does not contain mano_params_c required for GT camera hand.")

    hand_pose = ensure_batched(to_tensor(mano_c["pose"]), 4)
    betas = ensure_batched(to_tensor(mano_c["shape"]), 4)
    global_orient = ensure_batched(to_tensor(mano_c["global_orient"]), 4)
    transl = ensure_batched(to_tensor(mano_c["transl"]), 4)

    with torch.no_grad():
        geom_c = endecoder.mano_forward(
            hand_pose=hand_pose,
            betas=betas,
            global_orient=global_orient,
            transl=transl,
        )
    geom_c["transl_c"] = transl
    return geom_c


def world_geom_to_camera(
    geom_w: dict[str, torch.Tensor],
    sample: dict[str, Any],
    camera_frame_idx: int,
    *,
    pred: bool,
) -> dict[str, torch.Tensor]:
    if "T_w2c" not in sample:
        raise KeyError("sample does not contain T_w2c required for cam_from_world mode.")

    T_w2c = to_tensor(sample["T_w2c"])
    if T_w2c.ndim == 3:
        frame_idx = min(camera_frame_idx, T_w2c.shape[0] - 1)
        T = T_w2c[frame_idx]
    else:
        frame_idx = 0
        T = T_w2c

    R = T[:3, :3]
    t = T[:3, 3]

    out: dict[str, torch.Tensor] = {}
    for key in ("verts", "joints"):
        value = geom_w[key]
        out[key] = torch.einsum("ij,...j->...i", R, value) + t

    transl_key = "pred_transl_w" if pred else "transl_w"
    transl_c_key = "pred_transl_c_from_w" if pred else "transl_c_from_w"
    out[transl_c_key] = torch.einsum("ij,...j->...i", R, geom_w[transl_key]) + t
    out["source_space"] = "world_transformed_to_camera"
    out["camera_frame_idx"] = torch.tensor(frame_idx)
    return out


def mano_faces(endecoder: MANOEnDecoder, side: int) -> np.ndarray:
    layer = endecoder.mano_layer_left if side == 0 else endecoder.mano_layer_right
    faces = layer.get_mano_closed_faces()
    if torch.is_tensor(faces):
        faces = faces.detach().cpu().numpy()
    return np.asarray(faces, dtype=np.int32)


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


def render_frame_3d(
    sample: dict[str, Any],
    pred_geom: dict[str, torch.Tensor],
    gt_geom: dict[str, torch.Tensor] | None,
    xyz_points: np.ndarray,
    xyz_rgb: np.ndarray | None,
    endecoder: MANOEnDecoder,
    frame_idx: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    pred_verts_all = squeeze_optional_batch(pred_geom["verts"]).detach().cpu().numpy()
    pred_joints_all = squeeze_optional_batch(pred_geom["joints"]).detach().cpu().numpy()
    if args.space == "world":
        pred_transl_key = "pred_transl_w"
        gt_transl_key = "transl_w"
    elif args.space == "cam_from_world":
        pred_transl_key = "pred_transl_c_from_w"
        gt_transl_key = "transl_c_from_w"
    else:
        pred_transl_key = "pred_transl_c"
        gt_transl_key = "transl_c"
    pred_transl_all = squeeze_optional_batch(pred_geom[pred_transl_key]).detach().cpu().numpy()
    frame_idx = min(frame_idx, pred_verts_all.shape[0] - 1)
    gt_verts_all = gt_joints_all = gt_transl_all = None
    if gt_geom is not None:
        gt_verts_all = squeeze_optional_batch(gt_geom["verts"]).detach().cpu().numpy()
        gt_joints_all = squeeze_optional_batch(gt_geom["joints"]).detach().cpu().numpy()
        gt_transl_all = squeeze_optional_batch(gt_geom[gt_transl_key]).detach().cpu().numpy()
    valid_hands = get_valid_hands(sample, frame_idx)

    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(111, projection="3d")

    if args.show_xyz and xyz_points.size:
        colors = xyz_rgb if xyz_rgb is not None else np.full_like(xyz_points, 0.55)
        ax.scatter(
            xyz_points[:, 0],
            xyz_points[:, 1],
            xyz_points[:, 2],
            s=args.point_size,
            c=colors,
            alpha=0.35,
            linewidths=0,
        )

    plot_points = [xyz_points] if args.show_xyz and xyz_points.size else []
    hand_names: list[str] = []
    for side, color, name in ((0, LEFT_COLOR, "left"), (1, RIGHT_COLOR, "right")):
        if side >= len(valid_hands) or not bool(valid_hands[side]):
            continue
        faces = mano_faces(endecoder, side)

        if gt_verts_all is not None and args.show_gt:
            gt_verts = gt_verts_all[frame_idx, side]
            gt_joints = gt_joints_all[frame_idx, side]
            gt_color = np.clip(color * 0.45, 0.0, 1.0)
            gt_mesh = Poly3DCollection(
                gt_verts[faces],
                facecolors=np.append(gt_color, args.gt_mesh_alpha),
                edgecolors=np.append(gt_color, args.gt_mesh_alpha),
                linewidths=0.1,
            )
            ax.add_collection3d(gt_mesh)
            ax.scatter(
                gt_joints[:, 0],
                gt_joints[:, 1],
                gt_joints[:, 2],
                s=6,
                c=[gt_color],
                alpha=0.6,
                marker="x",
            )
            plot_points.extend([gt_verts, gt_joints, gt_transl_all[:, side]])

        verts = pred_verts_all[frame_idx, side]
        joints = pred_joints_all[frame_idx, side]
        mesh = Poly3DCollection(
            verts[faces],
            facecolors=np.append(color, args.mesh_alpha),
            edgecolors=np.append(color * 0.65, args.mesh_alpha),
            linewidths=0.15,
        )
        ax.add_collection3d(mesh)
        ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], s=8, c=[color], alpha=0.95)
        root = joints[0]
        ax.text(root[0], root[1], root[2], f"{name} f{frame_idx}", fontsize=8, color=color)
        plot_points.extend([verts, joints, pred_transl_all[:, side]])

        if args.show_trajectories:
            pred_traj = pred_transl_all[: frame_idx + 1, side]
            ax.plot(
                pred_traj[:, 0],
                pred_traj[:, 1],
                pred_traj[:, 2],
                color=color,
                linewidth=2.0,
                label=f"pred {name}",
            )
            if gt_transl_all is not None and args.show_gt:
                gt_traj = gt_transl_all[: frame_idx + 1, side]
                gt_color = np.clip(color * 0.45, 0.0, 1.0)
                ax.plot(
                    gt_traj[:, 0],
                    gt_traj[:, 1],
                    gt_traj[:, 2],
                    color=gt_color,
                    linestyle="--",
                    linewidth=2.0,
                    label=f"gt {name}",
                )
        hand_names.append(name)

    if plot_points:
        set_axes_equal(ax, np.concatenate(plot_points, axis=0), args.axis_margin)

    suffix = "_w" if args.space == "world" else "_c"
    ax.set_xlabel(f"X{suffix}")
    ax.set_ylabel(f"Y{suffix}")
    ax.set_zlabel(f"Z{suffix}")
    ax.view_init(elev=args.camera_elev, azim=args.camera_azim)
    title_prefix = f"{args.space} xyzmap + " if args.show_xyz else f"{args.space} "
    ax.set_title(f"{title_prefix}pred/GT hand | frame {frame_idx}")
    if args.show_trajectories and hand_names:
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = np.ascontiguousarray(rgba[..., :3])
    plt.close(fig)

    return rgb, {
        "frame_idx": int(frame_idx),
        "valid_hands": hand_names,
        f"pred_{pred_transl_key}": pred_transl_all[frame_idx].tolist(),
        f"gt_{gt_transl_key}": gt_transl_all[frame_idx].tolist() if gt_transl_all is not None else None,
    }


def write_video(path: Path, frames_rgb: list[np.ndarray], fps: float) -> None:
    if not frames_rgb:
        raise ValueError("No frames to write.")

    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {path}")
    try:
        for frame in frames_rgb:
            if frame.shape[:2] != (height, width):
                raise ValueError(
                    f"All frames must have same size {(height, width)}, got {frame.shape[:2]}"
                )
            writer.write(cv2.cvtColor(frame.astype(np.uint8, copy=False), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def main() -> None:
    args = parse_args()
    sample_path, prediction_path, out_dir = resolve_paths(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample = load_pt(sample_path)
    prediction = load_pt(prediction_path)
    length = get_sequence_length(sample, prediction)
    frames = frame_indices(length, args)

    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root)
    if args.space == "cam":
        pred_geom = compute_pred_cam_geom(prediction, endecoder)
        gt_geom = compute_gt_cam_geom(sample, endecoder) if args.show_gt else None
    elif args.space == "cam_from_world":
        pred_geom_w = compute_pred_world_geom(
            sample=sample,
            prediction=prediction,
            endecoder=endecoder,
            orientation_source=args.orientation_source,
        )
        gt_geom_w = compute_gt_world_geom(sample, endecoder) if args.show_gt else None
        pred_geom = world_geom_to_camera(
            pred_geom_w,
            sample,
            camera_frame_idx=args.xyz_frame_idx,
            pred=True,
        )
        gt_geom = (
            world_geom_to_camera(
                gt_geom_w,
                sample,
                camera_frame_idx=args.xyz_frame_idx,
                pred=False,
            )
            if gt_geom_w is not None
            else None
        )
    else:
        pred_geom = compute_pred_world_geom(
            sample=sample,
            prediction=prediction,
            endecoder=endecoder,
            orientation_source=args.orientation_source,
        )
        gt_geom = compute_gt_world_geom(sample, endecoder) if args.show_gt else None

    if args.show_xyz:
        xyz_points, xyz_rgb, xyz_meta = load_xyz_points(
            sample=sample,
            xyz_frame_idx=args.xyz_frame_idx,
            max_points=args.max_points,
            min_camera_z=args.min_camera_z,
            space=args.space,
        )
    else:
        xyz_points = np.empty((0, 3), dtype=np.float32)
        xyz_rgb = None
        xyz_meta = {
            "enabled": False,
            "space": args.space,
            "num_xyz_points": 0,
        }

    rendered = []
    frames_rgb: list[np.ndarray] = []
    for frame_idx in frames:
        frame_rgb, frame_meta = render_frame_3d(
            sample=sample,
            pred_geom=pred_geom,
            gt_geom=gt_geom,
            xyz_points=xyz_points,
            xyz_rgb=xyz_rgb,
            endecoder=endecoder,
            frame_idx=frame_idx,
            args=args,
        )
        frames_rgb.append(frame_rgb)
        rendered.append(frame_meta)

    default_video_name = (
        f"{args.space}_xyz_hand.mp4" if args.show_xyz else f"{args.space}_pred_gt_hand.mp4"
    )
    video_name = args.video_name or default_video_name
    video_path = out_dir / video_name
    write_video(video_path, frames_rgb, fps=args.fps)

    meta = {
        "sample_path": str(sample_path),
        "prediction_path": str(prediction_path),
        "out_dir": str(out_dir),
        "length": int(length),
        "frames": frames,
        "video_path": str(video_path),
        "fps": float(args.fps),
        "space": args.space,
        "show_xyz": bool(args.show_xyz),
        "orientation_source": args.orientation_source,
        "xyz": xyz_meta,
        "camera_view": {
            "elev": args.camera_elev,
            "azim": args.camera_azim,
        },
        "rendered": rendered,
        "note": (
            "cam mode renders pred_mano_params_c and sample mano_params_c directly "
            "in camera coordinates. world mode renders rollout of "
            "decode_dict.local_transl_vel. cam_from_world renders that same world "
            "rollout transformed into the selected camera frame. xyzmap is only "
            "included when --show-xyz is set."
        ),
    }
    save_json(out_dir / f"{args.space}_render_meta.json", tensor_to_python(meta))
    print(f"[{args.space}_render] wrote {out_dir}")


if __name__ == "__main__":
    main()
