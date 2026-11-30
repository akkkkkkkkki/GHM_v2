#!/usr/bin/env python3
"""Render one ARCTIC infill gap as exact MANO meshes in raw world space.

Unlike the all-method skeleton comparison, this renderer only shows GT and
Ours regression: both have complete MANO parameters, so no joint-to-mesh IK or
other geometry approximation is needed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.eval_arctic_regression_infill_metrics import (  # noqa: E402
    build_case_protocol,
    gt_joints_c0,
    params_to_joints,
    prediction_directory,
    prediction_params,
)
from script.eval_metrics.model_metrics import load_mano_params  # noqa: E402
from script.eval_metrics.reconstruction_infill import (  # noqa: E402
    load_pt,
    resolve_image_paths,
)
from script.eval_metrics.visualize_arctic_allgap_comparison import (  # noqa: E402
    latest_comparison,
    read_json,
    resolve_sources,
)


GT_COLOR = np.array([0.24, 0.86, 0.48], dtype=np.float32)
PRED_COLOR = np.array([1.00, 0.34, 0.29], dtype=np.float32)
CAMERA_COLOR = np.array([0.32, 0.68, 1.00], dtype=np.float32)
OBSERVED_COLOR = "#3d8bfd"
OFFIMAGE_COLOR = "#ef5350"
DETECTOR_MISS_COLOR = "#ab63d3"
BACKGROUND = "#10141d"
PANEL = "#171d28"


@dataclass
class WorldData:
    row: dict[str, Any]
    segment: dict[str, Any]
    sample_path: Path
    prediction_path: Path
    images: list[str]
    boxes: torch.Tensor
    masks: dict[str, torch.Tensor]
    gt_verts_w: torch.Tensor
    pred_verts_w: torch.Tensor
    gt_joints_w: torch.Tensor
    pred_joints_w: torch.Tensor
    gt_joints_c0: torch.Tensor
    pred_joints_c0: torch.Tensor
    valid: torch.Tensor
    faces: np.ndarray
    cameras_w: torch.Tensor


def parse_gap(value: str) -> tuple[str, int]:
    case_id, separator, index = value.rpartition(":")
    if not separator or not case_id:
        raise argparse.ArgumentTypeError("Expected CASE_ID:SEGMENT_INDEX")
    try:
        return case_id.removeprefix("seq_"), int(index)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Segment index must be an integer") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gap", required=True, type=parse_gap)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT / "assets/mano_v1_2")
    parser.add_argument("--context", type=int, default=8)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--elev", type=float, default=20.0)
    parser.add_argument("--azim", type=float, default=-68.0)
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args()
    args.comparison = (args.comparison or latest_comparison()).expanduser().resolve()
    if args.output_dir is None:
        args.output_dir = args.comparison.parent / "visualizations/world_mesh"
    args.output_dir = args.output_dir.expanduser().resolve()
    args.mano_assets_root = args.mano_assets_root.expanduser().resolve()
    if args.context < 0 or args.frame_stride <= 0 or args.fps <= 0 or args.dpi <= 0:
        parser.error("context >= 0 and frame-stride/fps/dpi > 0 are required")
    return args


def _safe_mano_geometry(
    endecoder: MANOEnDecoder,
    params: dict[str, torch.Tensor],
    valid: torch.Tensor,
) -> dict[str, torch.Tensor]:
    safe = {
        key: torch.where(valid[..., None], value, torch.zeros_like(value))[None]
        for key, value in params.items()
    }
    with torch.no_grad():
        geometry = endecoder.mano_forward(
            hand_pose=safe["hand_pose"],
            betas=safe["betas"],
            global_orient=safe["global_orient_c0"],
            transl=safe["transl_c0"],
        )
    return {key: value[0].cpu() for key, value in geometry.items()}


def _camera_geometry_to_world(
    value: torch.Tensor, camera_to_world: torch.Tensor
) -> torch.Tensor:
    return (
        torch.einsum("fij,fh...j->fh...i", camera_to_world[:, :3, :3], value)
        + camera_to_world[:, None, None, :3, 3]
    )


def _c0_geometry_to_world(value: torch.Tensor, camera0_to_world: torch.Tensor) -> torch.Tensor:
    return (
        torch.einsum("ij,fh...j->fh...i", camera0_to_world[:3, :3], value)
        + camera0_to_world[None, None, None, :3, 3]
    )


def load_world_data(args: argparse.Namespace) -> WorldData:
    sources = resolve_sources(args.comparison)
    rows = read_json(sources.manifest)["sequences"]
    case_key, segment_index = args.gap
    matches = [
        row for row in rows
        if str(row["case_id"]).removeprefix("seq_") == case_key
    ]
    if not matches:
        raise KeyError(f"Unknown ARCTIC case: {case_key}")
    row = matches[0]
    if not 0 <= segment_index < len(row["segments"]):
        raise IndexError(f"{row['case_id']}: gap index {segment_index} is out of range")
    segment = row["segments"][segment_index]

    pred_dir = prediction_directory(
        Path(sources.ours_report["source_run"]),
        str(row["case_id"]),
        str(sources.ours_report["prediction_name"]),
    )
    sample_path = pred_dir / "sample.pt"
    prediction_path = pred_dir / "predict_output.pt"
    sample = load_pt(sample_path)
    prediction = load_pt(prediction_path)
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).cpu().eval()

    gt_c0, gt_finite = gt_joints_c0(sample, endecoder)
    protocol, masks = build_case_protocol(sample, prediction, gt_finite=gt_finite)
    expected = [
        (int(value["start"]), int(value["end_exclusive"]), int(value["side_index"]))
        for value in row["segments"]
    ]
    actual = [
        (int(value["start"]), int(value["end_exclusive"]), int(value["side_index"]))
        for value in protocol["segments"]
    ]
    if expected != actual:
        raise RuntimeError(f"{row['case_id']}: manifest and regression gaps differ")

    params, pred_valid = prediction_params(
        prediction,
        sample,
        protocol,
        masks["all_targets"],
        masks["observed"],
        "regression",
    )
    pred_c0 = _safe_mano_geometry(endecoder, params, pred_valid)
    pred_joints_c0 = params_to_joints(endecoder, params, pred_valid)
    with torch.no_grad():
        gt_camera = {
            key: value[0].cpu()
            for key, value in endecoder.mano_forward(
                **load_mano_params(sample["mano_params_c"], torch.device("cpu"))
            ).items()
        }

    world_to_camera = torch.as_tensor(sample["T_w2c_raw"]).float().cpu()
    camera_to_world = torch.linalg.inv(world_to_camera)
    gt_verts_w = _camera_geometry_to_world(gt_camera["verts"], camera_to_world)
    gt_joints_w = _camera_geometry_to_world(gt_camera["joints"], camera_to_world)
    pred_verts_w = _c0_geometry_to_world(pred_c0["verts"], camera_to_world[0])
    pred_joints_w = _c0_geometry_to_world(pred_c0["joints"], camera_to_world[0])
    pred_verts_w[~pred_valid] = float("nan")
    pred_joints_w[~pred_valid] = float("nan")

    side = int(segment["side_index"])
    layer = (endecoder.mano_layer_left, endecoder.mano_layer_right)[side]
    faces = layer.th_faces.detach().cpu().numpy()
    return WorldData(
        row=row,
        segment=segment,
        sample_path=sample_path,
        prediction_path=prediction_path,
        images=resolve_image_paths(sample, int(row["length"])),
        boxes=torch.as_tensor(sample["bbx_xys"]).float().cpu(),
        masks={key: value.cpu() for key, value in masks.items()},
        gt_verts_w=gt_verts_w,
        pred_verts_w=pred_verts_w,
        gt_joints_w=gt_joints_w,
        pred_joints_w=pred_joints_w,
        gt_joints_c0=gt_c0,
        pred_joints_c0=pred_joints_c0,
        valid=pred_valid.cpu(),
        faces=faces,
        cameras_w=camera_to_world[:, :3, 3],
    )


def frame_status(data: WorldData, frame: int) -> tuple[str, str]:
    side = int(data.segment["side_index"])
    if bool(data.masks["observed"][frame, side]):
        return "DETECTED / MODEL INPUT", OBSERVED_COLOR
    if bool(data.masks["true_offimage"][frame, side]):
        return "OFF-IMAGE TARGET / NO INPUT", OFFIMAGE_COLOR
    if bool(data.masks["detector_missing"][frame, side]):
        return "DETECTOR MISS / NO INPUT", DETECTOR_MISS_COLOR
    return "MISSING TARGET / NO INPUT", OFFIMAGE_COLOR


def world_bounds(
    data: WorldData, clip_start: int, clip_end: int
) -> tuple[np.ndarray, float]:
    side = int(data.segment["side_index"])
    values = [data.gt_verts_w[clip_start:clip_end, side]]
    pred = data.pred_verts_w[clip_start:clip_end, side]
    if torch.isfinite(pred).any():
        values.append(pred)
    points = torch.cat(values).reshape(-1, 3).numpy()
    points = points[np.isfinite(points).all(axis=-1)]
    low, high = np.percentile(points, [0.3, 99.7], axis=0)
    center = (low + high) * 0.5
    half = max(float(np.max(high - low)) * 0.56, 0.13)
    return center, half


def frame_errors_mm(data: WorldData, clip_start: int, clip_end: int) -> np.ndarray:
    side = int(data.segment["side_index"])
    pred = data.pred_joints_c0[clip_start:clip_end, side]
    gt = data.gt_joints_c0[clip_start:clip_end, side]
    error = torch.linalg.vector_norm(pred - gt, dim=-1).mean(-1) * 1000.0
    return error.numpy()


def _style_axis(ax: Any) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="#aeb8c8", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#394150")


def render_frame(
    data: WorldData,
    frame: int,
    clip_start: int,
    clip_end: int,
    center: np.ndarray,
    half: float,
    errors: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(16, 9), dpi=args.dpi, facecolor=BACKGROUND)
    grid = fig.add_gridspec(
        2, 3,
        width_ratios=(1.16, 1.0, 1.0),
        height_ratios=(1.0, 0.43),
        left=0.025, right=0.98, bottom=0.075, top=0.90,
        wspace=0.18, hspace=0.22,
    )
    rgb_ax = fig.add_subplot(grid[:, 0])
    mesh_ax = fig.add_subplot(grid[0, 1:], projection="3d")
    path_ax = fig.add_subplot(grid[1, 1])
    error_ax = fig.add_subplot(grid[1, 2])
    for ax in (rgb_ax, path_ax, error_ax):
        _style_axis(ax)

    side = int(data.segment["side_index"])
    side_label = ("LEFT", "RIGHT")[side]
    start = int(data.segment["start"])
    end = int(data.segment["end_exclusive"])
    status, status_color = frame_status(data, frame)

    image_bgr = cv2.imread(data.images[frame], cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(data.images[frame])
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgb_ax.imshow(image)
    if bool(data.masks["observed"][frame, side]):
        x, y, size = data.boxes[frame, side].tolist()
        if np.isfinite([x, y, size]).all() and size > 0:
            rgb_ax.add_patch(Rectangle(
                (x - size / 2, y - size / 2), size, size,
                fill=False, edgecolor=status_color, linewidth=2.5,
            ))
    rgb_ax.text(
        0.025, 0.975, f"ARCTIC RGB  |  local frame {frame}",
        transform=rgb_ax.transAxes, va="top", color="white", fontsize=12,
        weight="bold", bbox={"facecolor": "#090c12", "alpha": 0.78, "pad": 7, "edgecolor": "none"},
    )
    rgb_ax.text(
        0.025, 0.905, f"{side_label}: {status}",
        transform=rgb_ax.transAxes, va="top", color=status_color, fontsize=11,
        weight="bold", bbox={"facecolor": "#090c12", "alpha": 0.78, "pad": 6, "edgecolor": "none"},
    )
    rgb_ax.axis("off")

    def add_mesh(verts: torch.Tensor, color: np.ndarray, alpha: float) -> None:
        value = verts.numpy()
        if not np.isfinite(value).all():
            return
        mesh_ax.add_collection3d(Poly3DCollection(
            value[data.faces],
            facecolor=(*color, alpha),
            edgecolor=(*np.clip(color * 0.58, 0, 1), min(0.34, alpha)),
            linewidth=0.08,
            antialiased=True,
        ))

    add_mesh(data.gt_verts_w[frame, side], GT_COLOR, 0.30)
    if bool(data.valid[frame, side]):
        add_mesh(data.pred_verts_w[frame, side], PRED_COLOR, 0.86)
    upto = slice(clip_start, frame + 1)
    gt_wrist = data.gt_joints_w[upto, side, 0].numpy()
    pred_wrist = data.pred_joints_w[upto, side, 0].numpy()
    mesh_ax.plot(*gt_wrist.T, color=GT_COLOR, linewidth=1.7, alpha=0.78)
    finite = np.isfinite(pred_wrist).all(axis=-1)
    if finite.any():
        mesh_ax.plot(*pred_wrist[finite].T, color=PRED_COLOR, linewidth=1.7, alpha=0.82)
    mesh_ax.set_xlim(center[0] - half, center[0] + half)
    mesh_ax.set_ylim(center[1] - half, center[1] + half)
    mesh_ax.set_zlim(center[2] - half, center[2] + half)
    mesh_ax.set_box_aspect((1, 1, 1))
    mesh_ax.view_init(elev=args.elev, azim=args.azim)
    mesh_ax.set_facecolor(PANEL)
    for axis in (mesh_ax.xaxis, mesh_ax.yaxis, mesh_ax.zaxis):
        axis.pane.set_facecolor((0.09, 0.12, 0.17, 1.0))
        axis.pane.set_edgecolor((0.25, 0.29, 0.36, 0.6))
    mesh_ax.tick_params(colors="#9faaba", labelsize=7)
    mesh_ax.set_xlabel("World X (m)", color="#c8d0dc", fontsize=8)
    mesh_ax.set_ylabel("World Y (m)", color="#c8d0dc", fontsize=8)
    mesh_ax.set_zlabel("World Z (m)", color="#c8d0dc", fontsize=8)
    current_error = errors[frame - clip_start]
    mesh_ax.set_title(
        f"Exact MANO mesh in ARCTIC raw world  |  MPJPE {current_error:.1f} mm",
        color="white", fontsize=12, pad=9,
    )
    mesh_ax.legend(
        handles=[
            Patch(facecolor=GT_COLOR, alpha=0.45, label="ARCTIC GT"),
            Patch(facecolor=PRED_COLOR, alpha=0.90, label="Ours regression"),
        ],
        loc="upper right", bbox_to_anchor=(0.99, 0.99),
        facecolor="#202633", edgecolor="#414a59", labelcolor="white",
        fontsize=8, framealpha=0.92,
    )

    # World-space overview: camera path plus GT/predicted wrist trajectories.
    camera = data.cameras_w[clip_start:clip_end].numpy()
    gt_path = data.gt_joints_w[clip_start:clip_end, side, 0].numpy()
    pred_path = data.pred_joints_w[clip_start:clip_end, side, 0].numpy()
    path_ax.plot(camera[:, 0], camera[:, 1], color=CAMERA_COLOR, linewidth=1.4, label="camera")
    path_ax.plot(gt_path[:, 0], gt_path[:, 1], color=GT_COLOR, linewidth=2.0, label="GT wrist")
    valid_path = np.isfinite(pred_path).all(axis=-1)
    path_ax.plot(pred_path[valid_path, 0], pred_path[valid_path, 1], color=PRED_COLOR, linewidth=2.0, label="Ours wrist")
    path_ax.scatter(camera[frame - clip_start, 0], camera[frame - clip_start, 1], marker="^", s=34, color=CAMERA_COLOR, zorder=4)
    path_ax.scatter(gt_path[frame - clip_start, 0], gt_path[frame - clip_start, 1], s=34, color=GT_COLOR, zorder=4)
    if np.isfinite(pred_path[frame - clip_start]).all():
        path_ax.scatter(pred_path[frame - clip_start, 0], pred_path[frame - clip_start, 1], s=34, color=PRED_COLOR, zorder=5)
    path_ax.set_title("World XY trajectory (camera + wrist)", color="white", fontsize=9)
    path_ax.set_xlabel("World X (m)", color="#b8c1cf", fontsize=8)
    path_ax.set_ylabel("World Y (m)", color="#b8c1cf", fontsize=8)
    path_ax.set_aspect("equal", adjustable="datalim")
    path_ax.legend(loc="best", fontsize=7, facecolor="#202633", labelcolor="white", framealpha=0.9)
    path_ax.grid(color="#3c4555", alpha=0.35, linewidth=0.6)

    frame_axis = np.arange(clip_start, clip_end)
    error_ax.axvspan(start, end - 1, color=OFFIMAGE_COLOR, alpha=0.11)
    error_ax.plot(frame_axis, errors, color=PRED_COLOR, linewidth=2.2)
    error_ax.scatter([frame], [current_error], color="white", edgecolor=PRED_COLOR, s=48, zorder=5)
    error_ax.axvline(frame, color="white", alpha=0.45, linewidth=0.8)
    error_ax.set_xlim(clip_start, clip_end - 1)
    upper = max(float(np.nanpercentile(errors, 98)) * 1.18, 30.0)
    error_ax.set_ylim(0, upper)
    error_ax.set_title("Per-frame C0 MPJPE", color="white", fontsize=9)
    error_ax.set_xlabel("Local frame", color="#b8c1cf", fontsize=8)
    error_ax.set_ylabel("mm", color="#b8c1cf", fontsize=8)
    error_ax.grid(color="#3c4555", alpha=0.35, linewidth=0.6)
    error_ax.text(
        0.98, 0.91, f"{current_error:.1f} mm", transform=error_ax.transAxes,
        ha="right", va="top", color="white", fontsize=11, weight="bold",
    )

    fig.suptitle(
        f"{data.row['case_id']}  |  gap {start}:{end}  |  {side_label.lower()} hand  |  frame {frame}",
        color="white", fontsize=15, weight="bold", y=0.965,
    )
    fig.text(
        0.5, 0.025,
        "Blue = detected/model input    Red = true off-image target    Purple = detector miss target",
        ha="center", color="#aeb8c8", fontsize=9,
    )
    fig.canvas.draw()
    output = np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return output


def encode_h264(staging: Path, output: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        candidate = Path(sys.executable).with_name("ffmpeg")
        ffmpeg = str(candidate) if candidate.is_file() else None
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found")
    temporary = output.with_name(f".{output.stem}.h264.tmp.mp4")
    temporary.unlink(missing_ok=True)
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error", "-i", str(staging),
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
            ],
            check=True,
        )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def render(data: WorldData, args: argparse.Namespace) -> Path:
    start = int(data.segment["start"])
    end = int(data.segment["end_exclusive"])
    clip_start = max(0, start - args.context)
    clip_end = min(int(data.row["length"]), end + args.context)
    frames = list(range(clip_start, clip_end, args.frame_stride))
    center, half = world_bounds(data, clip_start, clip_end)
    errors = frame_errors_mm(data, clip_start, clip_end)
    side = int(data.segment["side_index"])
    side_label = ("left", "right")[side]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{data.row['case_id']}_gap{args.gap[1]:03d}_{start}_{end}_world_mesh"
    output = args.output_dir / f"{stem}.mp4"
    staging = args.output_dir / f".{stem}.mp4v.tmp.mp4"
    poster = args.output_dir / f"{stem}_poster.png"
    writer: cv2.VideoWriter | None = None
    poster_frame = (start + end - 1) // 2
    try:
        for position, frame in enumerate(frames, 1):
            rgb = render_frame(
                data, frame, clip_start, clip_end, center, half, errors, args
            )
            if writer is None:
                height, width = rgb.shape[:2]
                writer = cv2.VideoWriter(
                    str(staging), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open video writer: {staging}")
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if frame == poster_frame or (not poster.is_file() and position == len(frames)):
                cv2.imwrite(str(poster), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if position == 1 or position == len(frames) or position % 10 == 0:
                print(f"[arctic-world-mesh] {position}/{len(frames)} frame={frame}", flush=True)
    finally:
        if writer is not None:
            writer.release()
    try:
        encode_h264(staging, output)
    finally:
        staging.unlink(missing_ok=True)

    target_error = errors[start - clip_start:end - clip_start]
    metadata = {
        "schema": "arctic_regression_infill_world_mesh_v1",
        "video": str(output.resolve()),
        "poster": str(poster.resolve()),
        "comparison": str(args.comparison),
        "sample": str(data.sample_path),
        "prediction": str(data.prediction_path),
        "case_id": data.row["case_id"],
        "segment_index": args.gap[1],
        "segment": data.segment,
        "side": side_label,
        "coordinate_frame": "ARCTIC raw world via inverse(sample.T_w2c_raw)",
        "mesh_source": {
            "gt": "sample.mano_params_c through MANO",
            "ours": "regression_decode_dict through MANO (no joint-to-mesh IK)",
        },
        "rendered_frames": frames,
        "gap_mpjpe_mm": float(np.nanmean(target_error)),
        "world_bounds": {"center": center.tolist(), "half_span": half},
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"[arctic-world-mesh] video: {output}", flush=True)
    print(f"[arctic-world-mesh] poster: {poster}", flush=True)
    return output


def main() -> None:
    args = parse_args()
    render(load_world_data(args), args)


if __name__ == "__main__":
    main()
