#!/usr/bin/env python3
"""Render ARCTIC GT, direct-camera, and C0 rollout in raw world coordinates."""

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

from script.eval_metrics.reconstruction_infill import (  # noqa: E402
    load_reconstruction_infill,
)
from script.eval_metrics.sequence_hybrid import load_sequence_hybrid  # noqa: E402


GT_COLOR = np.array([0.18, 0.76, 0.29], dtype=np.float32)
DIRECT_COLOR = np.array([0.13, 0.42, 0.92], dtype=np.float32)
C0_COLOR = np.array([0.92, 0.18, 0.16], dtype=np.float32)
CAMERA_COLOR = np.array([0.12, 0.12, 0.12], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path)
    source.add_argument("--source-data-dir", type=Path)
    parser.add_argument("--infill-data-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--mano-assets-root",
        type=Path,
        default=ROOT_DIR / "assets/mano_v1_2",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--elev", type=float, default=22.0)
    parser.add_argument("--azim", type=float, default=-62.0)
    parser.add_argument("--dpi", type=int, default=105)
    parser.add_argument("--width", type=float, default=19.0)
    parser.add_argument("--height", type=float, default=9.5)
    parser.add_argument("--axis-margin", type=float, default=0.10)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Render evenly sampled frames when positive; 0 renders every frame.",
    )
    parser.add_argument("--filename", default="arctic_direct_vs_c0_world.mp4")
    return parser.parse_args()


def _selected_frames(length: int, max_frames: int) -> list[int]:
    if max_frames <= 0 or max_frames >= length:
        return list(range(length))
    return np.unique(
        np.linspace(0, length - 1, num=max_frames, dtype=np.int64)
    ).tolist()


def _sequence_bounds(data: dict[str, Any], margin: float) -> tuple[np.ndarray, float]:
    roots: list[np.ndarray] = []
    valid = data["masks"]["all"]
    for geometry_key, finite_key in (
        ("gt_w", "gt_finite_mask"),
        ("direct_w", "direct_plausible_mask"),
        ("rollout_w", "rollout_plausible_mask"),
    ):
        selected = valid & data[finite_key]
        values = data[geometry_key]["joints"][..., 0, :][selected]
        if values.numel():
            roots.append(values.numpy())
    if not roots:
        raise ValueError("No plausible ARCTIC roots available for world visualization")
    points = np.concatenate(roots, axis=0)
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = (mins + maxs) * 0.5
    half_span = max(float(np.max(maxs - mins)) * 0.5 + max(margin, 0.0), 0.12)
    return center, half_span


def _frame_status(data: dict[str, Any], frame: int, hand: int) -> str:
    routed = data["masks"].get("routed_infill")
    if bool(data["masks"]["infill"][frame, hand]):
        return "REFERENCE-MISSING INFILL"
    if bool(data["masks"]["detector_missing"][frame, hand]):
        return "DETECTOR-MISSING INFILL"
    if routed is not None and bool(routed[frame, hand]):
        return "INFILL"
    direct = data["masks"].get("direct")
    if direct is not None and bool(direct[frame, hand]):
        return "DIRECT"
    if bool(data["masks"]["visible"][frame, hand]):
        return "VISIBLE"
    return "NO GT"


def _joint_error_mm(
    pred: torch.Tensor,
    gt: torch.Tensor,
) -> tuple[float, float]:
    error = torch.linalg.norm(pred - gt, dim=-1) * 1000.0
    return float(error.mean().item()), float(error[0].item())


def _render_frame(
    data: dict[str, Any],
    frame: int,
    center: np.ndarray,
    half_span: float,
    args: argparse.Namespace,
) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    third_label = str(data.get("third_method_label", "C0 ROLLOUT"))
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(args.width, args.height), dpi=args.dpi)
    grid = fig.add_gridspec(2, 4, width_ratios=(1.38, 1.0, 1.0, 1.0))
    rgb_ax = fig.add_subplot(grid[:, 0])
    axes = [
        (
            fig.add_subplot(grid[hand, 1], projection="3d"),
            fig.add_subplot(grid[hand, 2], projection="3d"),
            fig.add_subplot(grid[hand, 3], projection="3d"),
        )
        for hand in range(2)
    ]

    rgb_path = Path(data["image_paths"][frame])
    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(f"Failed to read ARCTIC RGB frame: {rgb_path}")
    rgb_ax.imshow(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB))
    source_start = data["window"].get("window_start") or 0
    rgb_ax.set_title(
        f"ARCTIC RGB | local {frame} | source {source_start + frame}\n{rgb_path.name}",
        fontsize=10,
    )
    rgb_ax.axis("off")

    cameras = data["camera_centers_w"][: frame + 1].numpy()

    def configure_axis(ax: Any) -> None:
        ax.set_xlim(center[0] - half_span, center[0] + half_span)
        ax.set_ylim(center[1] - half_span, center[1] + half_span)
        ax.set_zlim(center[2] - half_span, center[2] + half_span)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("World X (m)", fontsize=6)
        ax.set_ylabel("World Y (m)", fontsize=6)
        ax.set_zlabel("World Z (m)", fontsize=6)
        ax.tick_params(labelsize=5)
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.plot(
            cameras[:, 0],
            cameras[:, 1],
            cameras[:, 2],
            color=CAMERA_COLOR,
            linewidth=0.8,
            alpha=0.32,
        )
        ax.scatter(
            cameras[-1, 0],
            cameras[-1, 1],
            cameras[-1, 2],
            color=CAMERA_COLOR,
            marker="^",
            s=18,
            depthshade=False,
        )

    def add_mesh(
        ax: Any,
        verts: np.ndarray,
        faces: np.ndarray,
        color: np.ndarray,
        alpha: float,
    ) -> None:
        ax.add_collection3d(
            Poly3DCollection(
                verts[faces],
                facecolor=(*color, alpha),
                edgecolor=(*color * 0.60, min(0.4, alpha * 0.45)),
                linewidth=0.08,
            )
        )

    valid = data["masks"]["all"]
    for hand, (gt_ax, direct_ax, c0_ax) in enumerate(axes):
        side = ("LEFT", "RIGHT")[hand]
        faces = data["faces"][("left", "right")[hand]].numpy()
        for ax in (gt_ax, direct_ax, c0_ax):
            configure_axis(ax)

        gt_ok = bool(valid[frame, hand] and data["gt_finite_mask"][frame, hand])
        direct_ok = bool(
            valid[frame, hand] and data["direct_plausible_mask"][frame, hand]
        )
        c0_ok = bool(
            valid[frame, hand] and data["rollout_plausible_mask"][frame, hand]
        )
        if gt_ok:
            gt_verts = data["gt_w"]["verts"][frame, hand].numpy()
            add_mesh(gt_ax, gt_verts, faces, GT_COLOR, 0.76)
            add_mesh(direct_ax, gt_verts, faces, GT_COLOR, 0.25)
            add_mesh(c0_ax, gt_verts, faces, GT_COLOR, 0.25)
        if direct_ok:
            add_mesh(
                direct_ax,
                data["direct_w"]["verts"][frame, hand].numpy(),
                faces,
                DIRECT_COLOR,
                0.70,
            )
        if c0_ok:
            add_mesh(
                c0_ax,
                data["rollout_w"]["verts"][frame, hand].numpy(),
                faces,
                C0_COLOR,
                0.70,
            )

        upto = slice(0, frame + 1)
        for ax, geometry_key, finite_key, color in (
            (gt_ax, "gt_w", "gt_finite_mask", GT_COLOR),
            (direct_ax, "direct_w", "direct_plausible_mask", DIRECT_COLOR),
            (c0_ax, "rollout_w", "rollout_plausible_mask", C0_COLOR),
        ):
            trajectory_valid = (valid & data[finite_key])[upto, hand].numpy()
            roots = data[geometry_key]["joints"][upto, hand, 0].numpy()
            if trajectory_valid.any():
                ax.plot(
                    roots[trajectory_valid, 0],
                    roots[trajectory_valid, 1],
                    roots[trajectory_valid, 2],
                    color=color,
                    linewidth=1.0,
                    alpha=0.72,
                )

        status = _frame_status(data, frame, hand)
        gt_ax.set_title(f"{side} — GT WORLD\n{status}", fontsize=9, color="#176b2c")
        direct_error = (
            "INVALID PREDICTION GEOMETRY" if gt_ok and not direct_ok else "n/a"
        )
        c0_error = (
            "INVALID PREDICTION GEOMETRY" if gt_ok and not c0_ok else "n/a"
        )
        if gt_ok and direct_ok:
            mean_error, wrist_error = _joint_error_mm(
                data["direct_w"]["joints"][frame, hand],
                data["gt_w"]["joints"][frame, hand],
            )
            direct_error = f"J {mean_error:.1f} | wrist {wrist_error:.1f} mm"
        if gt_ok and c0_ok:
            mean_error, wrist_error = _joint_error_mm(
                data["rollout_w"]["joints"][frame, hand],
                data["gt_w"]["joints"][frame, hand],
            )
            c0_error = f"J {mean_error:.1f} | wrist {wrist_error:.1f} mm"
        direct_ax.set_title(
            f"{side} — DIRECT + GT\n{direct_error}",
            fontsize=9,
            color="#234c91",
        )
        c0_ax.set_title(
            f"{side} — {third_label} + GT\n{c0_error}",
            fontsize=9,
            color="#9a2523",
        )

    anchors = data["anchor_frame_indices"].tolist()
    fig.suptitle(
        f"ARCTIC direct vs {third_label} in raw world | frame {frame}/{data['length'] - 1} | "
        f"anchors L/R={anchors[0]}/{anchors[1]}",
        fontsize=12,
    )
    fig.legend(
        handles=[
            Patch(facecolor=GT_COLOR, alpha=0.75, label="ARCTIC GT"),
            Patch(facecolor=DIRECT_COLOR, alpha=0.75, label="direct go_c + pred_cam"),
            Patch(facecolor=C0_COLOR, alpha=0.75, label=third_label),
        ],
        loc="lower center",
        ncol=3,
        fontsize=8,
    )
    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        bottom=0.07,
        top=0.91,
        wspace=0.02,
        hspace=0.18,
    )
    fig.canvas.draw()
    rgb = np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return rgb


def _encode_h264(staging_path: Path, output_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        candidate = Path(sys.executable).with_name("ffmpeg")
        ffmpeg = str(candidate) if candidate.is_file() else None
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found")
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
        os.replace(encoded_path, output_path)
    finally:
        encoded_path.unlink(missing_ok=True)


def render(data: dict[str, Any], args: argparse.Namespace) -> Path:
    frames = _selected_frames(data["length"], args.max_frames)
    center, half_span = _sequence_bounds(data, args.axis_margin)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.out_dir / args.filename
    staging_path = output_path.with_name(f".{output_path.stem}.mp4v.tmp.mp4")
    staging_path.unlink(missing_ok=True)
    writer: cv2.VideoWriter | None = None
    try:
        for position, frame in enumerate(frames, start=1):
            rgb = _render_frame(data, frame, center, half_span, args)
            if writer is None:
                height, width = rgb.shape[:2]
                writer = cv2.VideoWriter(
                    str(staging_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    args.fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open video writer: {staging_path}")
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if position == 1 or position == len(frames) or position % 20 == 0:
                print(
                    f"[arctic-world] {position}/{len(frames)} frame={frame}",
                    flush=True,
                )
    finally:
        if writer is not None:
            writer.release()
    try:
        _encode_h264(staging_path, output_path)
    finally:
        staging_path.unlink(missing_ok=True)

    window_start = data["window"].get("window_start") or 0
    is_hybrid = data.get("third_method_label") == "HYBRID"
    metadata = {
        "protocol": (
            "arctic_reference_missing_sidecar_hybrid_v2"
            if is_hybrid
            else "arctic_true_offimage_reconstruction_infill_v1"
        ),
        "video": str(output_path.resolve()),
        "sample": str(data["sample_path"]),
        "prediction": str(data["prediction_path"]),
        "infill_prediction": str(data.get("infill_prediction_path", "")),
        "coordinate_frame": "ARCTIC raw world via inverse(sample.T_w2c_raw)",
        "length": data["length"],
        "rendered_frames_local": frames,
        "rendered_frames_source": [window_start + frame for frame in frames],
        "window": data["window"],
        "pred_anchor_frames_local": data["anchor_frame_indices"].tolist(),
        "pred_anchor_frames_source": [
            window_start + int(value)
            for value in data["anchor_frame_indices"].tolist()
        ],
        "mask_sources": data["mask_sources"],
        "counts": {
            **{
                name: int(mask.sum().item())
                for name, mask in data["masks"].items()
            },
            "direct_invalid_on_valid_gt": int(
                (data["masks"]["all"] & ~data["direct_plausible_mask"]).sum().item()
            ),
            "c0_invalid_on_valid_gt": int(
                (data["masks"]["all"] & ~data["rollout_plausible_mask"]).sum().item()
            ),
        },
        "fps": args.fps,
        "world_bounds": {"center": center.tolist(), "half_span": half_span},
        "colors": {
            "gt": GT_COLOR.tolist(),
            "direct": DIRECT_COLOR.tolist(),
            "c0_rollout": C0_COLOR.tolist(),
        },
    }
    meta_path = output_path.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"World video: {output_path}", flush=True)
    print(f"Metadata: {meta_path}", flush=True)
    return output_path


def main() -> None:
    args = parse_args()
    if args.fps <= 0 or args.dpi <= 0 or args.width <= 0 or args.height <= 0:
        raise ValueError("fps/dpi/width/height must be positive")
    if args.data_dir is not None:
        data = load_reconstruction_infill(
            args.data_dir,
            mano_assets_root=args.mano_assets_root,
        )
    else:
        if args.infill_data_dir is None:
            raise ValueError("--source-data-dir requires --infill-data-dir")
        data = load_sequence_hybrid(
            args.source_data_dir,
            args.infill_data_dir,
            mano_assets_root=args.mano_assets_root,
            require_reference_visibility=True,
        )
        data["rollout_c"] = data["hybrid_c"]
        data["rollout_w"] = data["hybrid_w"]
        data["rollout_plausible_mask"] = data["hybrid_plausible_mask"]
        data["third_method_label"] = "HYBRID"
    render(data, args)


if __name__ == "__main__":
    main()
