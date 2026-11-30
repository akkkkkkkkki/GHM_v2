from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import cv2
import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    RawManoRuntime,
    load_json,
    load_pt,
    raw_sequence,
)
from script.eval_metrics.build_hot3d_c0_abs_single_anchor import (  # noqa: E402
    offset_aware_c0_to_world,
)
from model.utils.rotation_conversions import (  # noqa: E402
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)


DEFAULT_LABEL = (
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/"
    "epoch259-val_loss_total576.4554"
)
DEFAULT_RUN_ROOT = ROOT_DIR / "outputs/hot3d_c0_infill_no_post" / DEFAULT_LABEL
DEFAULT_REPORT_ROOT = ROOT_DIR / "reports/hot3d_c0_infill_no_post" / DEFAULT_LABEL
DEFAULT_PROCESSED_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed"
)

GT_COLOR = np.array([0.20, 0.78, 0.30], dtype=np.float32)
REGRESSION_COLOR = np.array([0.16, 0.45, 0.95], dtype=np.float32)
ROLLOUT_COLOR = np.array([0.92, 0.20, 0.18], dtype=np.float32)
CAMERA_COLOR = np.array([0.18, 0.18, 0.18], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize the exact HOT3D hybrid evaluation prediction in world space: "
            "visible hands use regression and missing hands use no-post C0 rollout."
        )
    )
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument(
        "--source-subdir",
        default="regression_source",
        help="Subdirectory under run-root containing the visible/source prediction run.",
    )
    parser.add_argument(
        "--source-prediction-name",
        default="ours_infill_all",
        help="Prediction directory name for the visible/source prediction.",
    )
    parser.add_argument(
        "--visible-geometry",
        choices=("direct", "c0"),
        default="direct",
        help=(
            "Geometry used outside missing gaps: direct uses pred_geom_c in each "
            "moving camera; c0 decodes the source motion entirely in fixed C0."
        ),
    )
    parser.add_argument(
        "--rollout-subdir",
        default="c0_missing_only",
        help="Subdirectory under run-root containing the missing-frame rollout run.",
    )
    parser.add_argument(
        "--rollout-prediction-name",
        default="ours_regression_c0_no_post",
        help="Prediction directory name for the missing-frame rollout.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_REPORT_ROOT / "hot3d_hawor_anchored_le60_manifest.json",
    )
    parser.add_argument(
        "--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT
    )
    parser.add_argument(
        "--mano-assets-root", type=Path, default=ROOT_DIR / "assets/mano_v1_2"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "visualizations/hot3d_c0_hybrid_world/epoch259",
    )
    parser.add_argument("--seq", nargs="+", default=["240", "83", "216"])
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--elev", type=float, default=22.0)
    parser.add_argument("--azim", type=float, default=-62.0)
    parser.add_argument("--dpi", type=int, default=110)
    parser.add_argument("--width", type=float, default=21.0)
    parser.add_argument("--height", type=float, default=10.0)
    parser.add_argument("--axis-margin", type=float, default=0.12)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Render evenly sampled frames when positive; 0 renders the full sequence.",
    )
    parser.add_argument(
        "--suffix",
        default="",
        help="Optional suffix added before .mp4, useful for previews.",
    )
    return parser.parse_args()


def as_tensor(value: Any, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().cpu().to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


def as_bool(value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().cpu().bool()
    return torch.as_tensor(value).bool()


def prediction_paths(
    run_root: Path,
    seq: str,
    *,
    source_subdir: str,
    source_prediction_name: str,
    rollout_subdir: str,
    rollout_prediction_name: str,
) -> tuple[Path, Path, Path]:
    regression_dir = (
        run_root
        / source_subdir
        / "run/hot3d/test"
        / f"seq_{seq}"
        / "predictions"
        / source_prediction_name
    )
    rollout_dir = (
        run_root
        / rollout_subdir
        / "run/hot3d/test"
        / f"seq_{seq}"
        / "predictions"
        / rollout_prediction_name
    )
    return (
        regression_dir / "sample.pt",
        regression_dir / "predict_output.pt",
        rollout_dir / "predict_output.pt",
    )


def camera_points_to_world(
    points_c: torch.Tensor, t_w2c_raw: torch.Tensor
) -> torch.Tensor:
    length = min(points_c.shape[0], t_w2c_raw.shape[0])
    points_c = points_c[:length].float()
    t_c2w = torch.linalg.inv(t_w2c_raw[:length].float())
    return (
        torch.einsum("fij,fhkj->fhki", t_c2w[:, :3, :3], points_c)
        + t_c2w[:, None, None, :3, 3]
    )


def manifest_target_mask(
    sequence_row: dict[str, Any], length: int
) -> torch.Tensor:
    mask = torch.zeros(length, 2, dtype=torch.bool)
    for segment in sequence_row["segments"]:
        start = int(segment["start"])
        end = int(segment["end_exclusive"])
        hand = int(segment["side_index"])
        if not (0 <= start < end <= length and hand in (0, 1)):
            raise ValueError(
                f"Invalid manifest segment seq={sequence_row.get('seq')}: {segment}"
            )
        mask[start:end, hand] = True
    return mask


def finite_mesh_mask(verts: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(verts).reshape(verts.shape[0], verts.shape[1], -1).all(
        dim=-1
    )


def load_sequence(
    args: argparse.Namespace,
    seq: str,
    sequence_row: dict[str, Any],
    runtime: RawManoRuntime,
) -> dict[str, Any]:
    sample_path, regression_path, rollout_path = prediction_paths(
        args.run_root,
        seq,
        source_subdir=args.source_subdir,
        source_prediction_name=args.source_prediction_name,
        rollout_subdir=args.rollout_subdir,
        rollout_prediction_name=args.rollout_prediction_name,
    )
    for path in (sample_path, regression_path, rollout_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    sample = load_pt(sample_path)
    regression = load_pt(regression_path)
    rollout = load_pt(rollout_path)
    t_w2c_raw = as_tensor(sample["T_w2c_raw"])
    rollout_verts_w = as_tensor(rollout["pred_verts_w"])
    rollout_joints_w = as_tensor(rollout["pred_joints_w"])
    if args.visible_geometry == "direct":
        pred_geom_c = regression.get("pred_geom_c")
        if not isinstance(pred_geom_c, dict) or "verts" not in pred_geom_c:
            raise KeyError(
                f"Source prediction has no pred_geom_c.verts: {regression_path}"
            )
        regression_verts_c = as_tensor(pred_geom_c["verts"])
        regression_joints_c = as_tensor(pred_geom_c["joints"])
        length = min(
            int(sample["length"]),
            regression_verts_c.shape[0],
            rollout_verts_w.shape[0],
            t_w2c_raw.shape[0],
        )
        regression_verts_w = camera_points_to_world(
            regression_verts_c[:length], t_w2c_raw[:length]
        )
        regression_joints_w = camera_points_to_world(
            regression_joints_c[:length], t_w2c_raw[:length]
        )
    else:
        decode = regression.get("decode_dict")
        required = (
            "hand_pose",
            "betas",
            "delta_global_orient_prev",
            "transl_c0",
        )
        if not isinstance(decode, dict) or any(key not in decode for key in required):
            raise KeyError(
                f"Source prediction cannot decode C0 geometry; required={required}: "
                f"{regression_path}"
            )
        length = min(
            int(sample["length"]),
            as_tensor(decode["hand_pose"]).shape[0],
            rollout_verts_w.shape[0],
            t_w2c_raw.shape[0],
        )
        regression_verts_w = torch.empty(length, 2, 778, 3)
        regression_joints_w = torch.empty(length, 2, 21, 3)
        params_c = regression.get("pred_mano_params_c")
        if not isinstance(params_c, dict) or "global_orient" not in params_c:
            raise KeyError(
                "C0 visible geometry requires predicted direct frame-0 GO as "
                f"a non-GT anchor: {regression_path}"
            )
        direct_go_c = as_tensor(params_c["global_orient"])
        delta_rotation = axis_angle_to_matrix(
            as_tensor(decode["delta_global_orient_prev"])[:length]
        )
        current_rotation = axis_angle_to_matrix(direct_go_c[0])
        global_orient_c0_rotations = []
        for frame_index in range(length):
            if frame_index > 0:
                current_rotation = (
                    current_rotation @ delta_rotation[frame_index]
                )
            global_orient_c0_rotations.append(current_rotation)
        global_orient_c0 = matrix_to_axis_angle(
            torch.stack(global_orient_c0_rotations)
        )
        for hand, side in enumerate(("left", "right")):
            pose = as_tensor(decode["hand_pose"])[:length, hand]
            betas = as_tensor(decode["betas"])[:length, hand]
            hand_global_orient_c0 = global_orient_c0[:, hand]
            transl_c0 = as_tensor(decode["transl_c0"])[:length, hand]
            global_orient_w, transl_w = offset_aware_c0_to_world(
                runtime,
                side=side,
                global_orient_c0=hand_global_orient_c0,
                transl_c0=transl_c0,
                hand_pose=pose,
                betas=betas,
                t_w2c0=t_w2c_raw[0],
            )
            joints_w, verts_w = runtime.geometry(
                side, global_orient_w, pose, betas
            )
            regression_joints_w[:, hand] = joints_w + transl_w[:, None]
            regression_verts_w[:, hand] = verts_w + transl_w[:, None]
    rollout_verts_w = rollout_verts_w[:length]
    rollout_joints_w = rollout_joints_w[:length]

    mask_dict = sample["mask"]
    bbox_mask = as_bool(mask_dict["has_bbx_mask"])[:length]
    feature_mask = as_bool(mask_dict["has_f_imgseq_mask"])[:length]
    if feature_mask.ndim == 1:
        feature_mask = feature_mask[:, None].expand(length, 2)
    visible_mask = (
        bbox_mask
        & feature_mask
        & finite_mesh_mask(regression_verts_w)
    )
    rollout_valid = as_bool(rollout["prediction_valid_mask"])[:length]
    rollout_target = as_bool(rollout["prediction_target_mask"])[:length]
    manifest_target = manifest_target_mask(sequence_row, length)
    requested_target = as_bool(
        rollout.get("prediction_requested_mask", manifest_target)
    )[:length]
    unexpected_target = rollout_target & (~requested_target)
    if bool(unexpected_target.any()):
        count = int(unexpected_target.sum().item())
        raise ValueError(
            f"seq_{seq}: rollout emits {count} slots absent from its requested mask"
        )
    skipped_target = requested_target & (~rollout_target)
    if bool(skipped_target.any()):
        print(
            f"[hybrid-world] seq_{seq}: {int(skipped_target.sum().item())} "
            "requested regression-missing hand-frames were skipped by rollout "
            "(for example, no previous YOLO-valid anchor)",
            flush=True,
        )

    # Target rollout has priority. Context rollout is shown only where no visual
    # condition exists, matching the left-anchor no-post reconstruction path.
    rollout_display = (
        rollout_valid
        & finite_mesh_mask(rollout_verts_w)
        & ((~visible_mask) | rollout_target)
    )
    regression_display = visible_mask & (~rollout_target)

    raw = raw_sequence(sample, args.processed_root, runtime)
    gt_verts_w = raw["gt_verts"][:length].float()
    gt_joints_w = raw["gt_joints"][:length].float()
    gt_mask = raw["gt_exists"][:length].bool() & finite_mesh_mask(gt_verts_w)

    hybrid_verts_w = torch.full_like(regression_verts_w, float("nan"))
    hybrid_joints_w = torch.full_like(regression_joints_w, float("nan"))
    hybrid_verts_w[regression_display] = regression_verts_w[regression_display]
    hybrid_joints_w[regression_display] = regression_joints_w[regression_display]
    hybrid_verts_w[rollout_display] = rollout_verts_w[rollout_display]
    hybrid_joints_w[rollout_display] = rollout_joints_w[rollout_display]

    camera_to_world = torch.linalg.inv(t_w2c_raw[:length])
    camera_centers = camera_to_world[:, :3, 3]
    return {
        "seq": seq,
        "length": length,
        "sample_path": sample_path,
        "image_paths": [str(path) for path in sample["image_paths"][:length]],
        "regression_path": regression_path,
        "rollout_path": rollout_path,
        "gt_verts_w": gt_verts_w,
        "gt_joints_w": gt_joints_w,
        "gt_mask": gt_mask,
        "hybrid_verts_w": hybrid_verts_w,
        "hybrid_joints_w": hybrid_joints_w,
        "regression_mask": regression_display,
        "rollout_mask": rollout_display,
        "rollout_target_mask": rollout_target,
        "requested_target_mask": requested_target,
        "rollout_segments": rollout.get("segments", []),
        "manifest_target_mask": manifest_target,
        "camera_centers": camera_centers,
    }


def mano_faces(runtime: RawManoRuntime, hand: int) -> np.ndarray:
    side = ("left", "right")[hand]
    faces = runtime.layers[side].get_mano_closed_faces()
    if torch.is_tensor(faces):
        faces = faces.detach().cpu().numpy()
    return np.asarray(faces, dtype=np.int32)


def sequence_bounds(data: dict[str, Any], margin: float) -> tuple[np.ndarray, float]:
    roots: list[np.ndarray] = []
    for key, mask_key in (
        ("gt_joints_w", "gt_mask"),
        ("hybrid_joints_w", "regression_mask"),
        ("hybrid_joints_w", "rollout_mask"),
    ):
        joints = data[key]
        mask = data[mask_key]
        selected = joints[..., 0, :][mask]
        if selected.numel():
            roots.append(selected.numpy())
    if not roots:
        raise ValueError(f"seq_{data['seq']}: no finite GT or prediction roots")
    points = np.concatenate(roots, axis=0)
    mins = np.min(points, axis=0)
    maxs = np.max(points, axis=0)
    center = (mins + maxs) * 0.5
    half_span = max(float(np.max(maxs - mins)) * 0.5, 0.10)
    half_span += max(float(margin), 0.0)
    return center, half_span


def frame_mode(data: dict[str, Any], frame: int, hand: int) -> str:
    if bool(data["rollout_mask"][frame, hand]):
        return (
            "rollout-target"
            if bool(data["rollout_target_mask"][frame, hand])
            else "rollout-context"
        )
    if bool(data["regression_mask"][frame, hand]):
        return "regression"
    return "none"


def no_prediction_reason(data: dict[str, Any], frame: int, hand: int) -> str:
    for segment in data["rollout_segments"]:
        if (
            int(segment.get("side_index", -1)) == hand
            and int(segment.get("start", -1)) <= frame
            < int(segment.get("end_exclusive", -1))
            and segment.get("status") == "skipped"
        ):
            reason = str(segment.get("reason") or "rollout skipped")
            return f"SKIPPED: {reason.replace(chr(95), chr(32))}"
    if bool(data["requested_target_mask"][frame, hand]):
        return "SKIPPED: unavailable rollout"
    return "NO PRED: outside valid hybrid mask"


def render_frame(
    data: dict[str, Any],
    runtime: RawManoRuntime,
    frame: int,
    center: np.ndarray,
    half_span: float,
    args: argparse.Namespace,
) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(args.width, args.height), dpi=args.dpi)
    grid = fig.add_gridspec(2, 4, width_ratios=(1.40, 1.0, 1.0, 1.0))
    rgb_ax = fig.add_subplot(grid[:, 0])
    axes = [
        (
            fig.add_subplot(grid[0, 1], projection="3d"),
            fig.add_subplot(grid[0, 2], projection="3d"),
            fig.add_subplot(grid[0, 3], projection="3d"),
        ),
        (
            fig.add_subplot(grid[1, 1], projection="3d"),
            fig.add_subplot(grid[1, 2], projection="3d"),
            fig.add_subplot(grid[1, 3], projection="3d"),
        ),
    ]
    upto = slice(0, frame + 1)
    cameras = data["camera_centers"][upto].numpy()
    rgb_path = Path(data["image_paths"][frame])
    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(f"Failed to read GT RGB frame: {rgb_path}")
    rgb_ax.imshow(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB))
    rgb_ax.set_title(f"GT RGB | frame {frame}\n{rgb_path.name}", fontsize=11)
    rgb_ax.axis("off")

    def configure_axis(ax: Any) -> None:
        ax.set_xlim(center[0] - half_span, center[0] + half_span)
        ax.set_ylim(center[1] - half_span, center[1] + half_span)
        ax.set_zlim(center[2] - half_span, center[2] + half_span)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("World X (m)", fontsize=7)
        ax.set_ylabel("World Y (m)", fontsize=7)
        ax.set_zlabel("World Z (m)", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.plot(
            cameras[:, 0], cameras[:, 1], cameras[:, 2],
            color=CAMERA_COLOR, linewidth=0.8, alpha=0.30,
        )
        ax.scatter(
            cameras[-1, 0], cameras[-1, 1], cameras[-1, 2],
            color=CAMERA_COLOR, marker="^", s=20, depthshade=False,
        )

    def add_mesh(
        ax: Any, verts: np.ndarray, faces: np.ndarray, color: np.ndarray, alpha: float
    ) -> None:
        ax.add_collection3d(
            Poly3DCollection(
                verts[faces],
                facecolor=(*color, alpha),
                edgecolor=(*color * 0.65, min(alpha * 0.55, 0.45)),
                linewidth=0.10,
            )
        )

    for hand, (gt_ax, pred_ax, overlay_ax) in enumerate(axes):
        side = ("LEFT HAND", "RIGHT HAND")[hand]
        faces = mano_faces(runtime, hand)
        for ax in (gt_ax, pred_ax, overlay_ax):
            configure_axis(ax)

        gt_exists = bool(data["gt_mask"][frame, hand])
        if gt_exists:
            gt_verts = data["gt_verts_w"][frame, hand].numpy()
            add_mesh(gt_ax, gt_verts, faces, GT_COLOR, 0.72)
            add_mesh(overlay_ax, gt_verts, faces, GT_COLOR, 0.30)

        gt_roots = data["gt_joints_w"][upto, hand, 0].numpy()
        gt_valid = data["gt_mask"][upto, hand].numpy()
        if gt_valid.any():
            for ax, alpha in ((gt_ax, 0.88), (overlay_ax, 0.68)):
                ax.plot(
                    gt_roots[gt_valid, 0],
                    gt_roots[gt_valid, 1],
                    gt_roots[gt_valid, 2],
                    color=GT_COLOR, linestyle="--", linewidth=1.2, alpha=alpha,
                )
        gt_ax.set_title(f"{side} — GT ONLY", fontsize=10, color="#176b2c")

        mode = frame_mode(data, frame, hand)
        error_text = ""
        if mode != "none":
            color = REGRESSION_COLOR if mode == "regression" else ROLLOUT_COLOR
            pred_verts = data["hybrid_verts_w"][frame, hand].numpy()
            add_mesh(pred_ax, pred_verts, faces, color, 0.76)
            add_mesh(overlay_ax, pred_verts, faces, color, 0.64)
            if gt_exists:
                pred_joints = data["hybrid_joints_w"][frame, hand]
                gt_joints = data["gt_joints_w"][frame, hand]
                abs_error = (
                    torch.linalg.norm(pred_joints - gt_joints, dim=-1).mean().item()
                    * 1000.0
                )
                wrist_error = (
                    torch.linalg.norm(pred_joints[0] - gt_joints[0]).item()
                    * 1000.0
                )
                error_text = f"Abs {abs_error:.1f} mm | Wrist {wrist_error:.1f} mm"
        else:
            error_text = no_prediction_reason(data, frame, hand)

        roots = data["hybrid_joints_w"][upto, hand, 0].numpy()
        for mask_key, color in (
            ("regression_mask", REGRESSION_COLOR),
            ("rollout_mask", ROLLOUT_COLOR),
        ):
            valid = data[mask_key][upto, hand].numpy()
            if valid.any():
                for ax, alpha in ((pred_ax, 0.80), (overlay_ax, 0.64)):
                    ax.scatter(
                        roots[valid, 0], roots[valid, 1], roots[valid, 2],
                        color=color, s=6, alpha=alpha, depthshade=False,
                    )

        mode_label = mode.upper() if mode != "none" else "NO PRED"
        pred_ax.set_title(
            f"{side} — PRED ONLY: {mode_label}\n{error_text}",
            fontsize=10, color="#263c78" if mode != "none" else "#a33",
        )
        overlay_ax.set_title(
            f"{side} — GT + PRED: {mode_label}\n{error_text}",
            fontsize=10, color="#58376f" if mode != "none" else "#a33",
        )
        if mode == "none":
            for ax in (pred_ax, overlay_ax):
                ax.text2D(
                    0.5, 0.48, error_text, transform=ax.transAxes,
                    ha="center", va="center", fontsize=8, color="#a33",
                    bbox={"facecolor": "white", "edgecolor": "#d99", "alpha": 0.92},
                )

    seq = data["seq"]
    length = data["length"]
    fig.suptitle(
        f"HOT3D seq_{seq} | frame {frame}/{length - 1} | GT RGB + GT world vs prediction world vs overlay",
        fontsize=13,
    )
    fig.legend(
        handles=[
            Patch(facecolor=GT_COLOR, alpha=0.75, label="HOT3D GT"),
            Patch(facecolor=REGRESSION_COLOR, alpha=0.75, label="visible regression"),
            Patch(facecolor=ROLLOUT_COLOR, alpha=0.75, label="missing C0 rollout"),
        ],
        loc="lower center", ncol=3, fontsize=9,
    )
    fig.subplots_adjust(
        left=0.01, right=0.99, bottom=0.07, top=0.92, wspace=0.02, hspace=0.18
    )
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = np.ascontiguousarray(rgba[..., :3])
    plt.close(fig)
    return rgb


def selected_frames(length: int, max_frames: int) -> list[int]:
    if max_frames <= 0 or max_frames >= length:
        return list(range(length))
    return np.unique(
        np.linspace(0, length - 1, num=max_frames, dtype=np.int64)
    ).tolist()


def encode_h264(staging_path: Path, output_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        candidate = Path(sys.executable).with_name("ffmpeg")
        ffmpeg = str(candidate) if candidate.is_file() else None
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found; cannot write VSCode-compatible H.264")

    encoded_path = output_path.with_name(f".{output_path.stem}.h264.tmp.mp4")
    encoded_path.unlink(missing_ok=True)
    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(staging_path),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(encoded_path),
            ],
            check=True,
        )
        if not encoded_path.is_file() or encoded_path.stat().st_size == 0:
            raise RuntimeError(f"H.264 video was not written: {encoded_path}")
        os.replace(encoded_path, output_path)
    finally:
        encoded_path.unlink(missing_ok=True)


def render_sequence(
    data: dict[str, Any],
    runtime: RawManoRuntime,
    args: argparse.Namespace,
) -> Path:
    frames = selected_frames(data["length"], args.max_frames)
    center, half_span = sequence_bounds(data, args.axis_margin)
    suffix = f"_{args.suffix}" if args.suffix else ""
    video_path = args.out_dir / f"seq_{data['seq']}_hybrid_world{suffix}.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path = video_path.with_name(f".{video_path.stem}.mp4v.tmp.mp4")
    staging_path.unlink(missing_ok=True)
    writer: cv2.VideoWriter | None = None
    try:
        for position, frame in enumerate(frames, start=1):
            rgb = render_frame(data, runtime, frame, center, half_span, args)
            if writer is None:
                height, width = rgb.shape[:2]
                writer = cv2.VideoWriter(
                    str(staging_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(args.fps),
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open video writer: {staging_path}")
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if position == 1 or position == len(frames) or position % 25 == 0:
                print(
                    f"[hybrid-world] seq_{data['seq']} "
                    f"{position}/{len(frames)} frame={frame}",
                    flush=True,
                )
    finally:
        if writer is not None:
            writer.release()

    try:
        encode_h264(staging_path, video_path)
    finally:
        staging_path.unlink(missing_ok=True)

    metadata = {
        "seq": data["seq"],
        "video": str(video_path),
        "sample": str(data["sample_path"]),
        "regression_prediction": str(data["regression_path"]),
        "rollout_prediction": str(data["rollout_path"]),
        "visible_geometry": args.visible_geometry,
        "manifest": str(args.manifest),
        "processed_root": str(args.processed_root),
        "rgb_source": "sample.image_paths",
        "first_rgb_path": data["image_paths"][0],
        "length": data["length"],
        "rendered_frames": frames,
        "fps": args.fps,
        "codec": "h264/libx264",
        "layout": "left=GT RGB; right rows=left/right hands and columns=GT/prediction/GT+prediction overlay",
        "colors": {
            "gt": GT_COLOR.tolist(),
            "visible_regression": REGRESSION_COLOR.tolist(),
            "missing_c0_rollout": ROLLOUT_COLOR.tolist(),
        },
        "counts": {
            "gt_hand_frames": int(data["gt_mask"].sum().item()),
            "regression_hand_frames": int(data["regression_mask"].sum().item()),
            "rollout_hand_frames": int(data["rollout_mask"].sum().item()),
            "rollout_target_hand_frames": int(
                data["rollout_target_mask"].sum().item()
            ),
            "manifest_requested_target_hand_frames": int(
                data["manifest_target_mask"].sum().item()
            ),
            "skipped_manifest_hand_frames": int(
                (
                    data["manifest_target_mask"]
                    & (~data["rollout_target_mask"])
                ).sum().item()
            ),
        },
        "world_bounds": {
            "center": center.tolist(),
            "half_span": float(half_span),
        },
    }
    meta_path = video_path.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return video_path


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    rows = {str(row["seq"]): row for row in manifest["sequences"]}
    seqs = [str(value).removeprefix("seq_") for value in args.seq]
    missing = [seq for seq in seqs if seq not in rows]
    if missing:
        raise KeyError(f"Sequences are absent from manifest: {missing}")

    runtime = RawManoRuntime(args.mano_assets_root)
    videos: list[Path] = []
    for seq in seqs:
        print(f"[hybrid-world] loading seq_{seq}", flush=True)
        data = load_sequence(args, seq, rows[seq], runtime)
        video = render_sequence(data, runtime, args)
        videos.append(video)
        print(f"[hybrid-world] wrote {video}", flush=True)

    print("[hybrid-world] completed", flush=True)
    for video in videos:
        print(video, flush=True)


if __name__ == "__main__":
    main()
