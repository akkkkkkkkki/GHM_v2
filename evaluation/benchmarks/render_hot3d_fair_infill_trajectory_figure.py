#!/usr/bin/env python3
"""Render static HOT3D world-space infill trajectory comparisons."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.render_arctic_infill_trajectory_figure import (  # noqa: E402
    automatic_view,
    panel_bounds,
    select_frames,
)
from script.eval_metrics.visualize_hot3d_fair_infill_world import (  # noqa: E402
    DEFAULT_HAWOR_OUTPUT,
    DEFAULT_HAWOR_ROOT,
    MANO_ASSETS,
    RawManoRuntime,
    load_scene,
    read_json,
)


METHODS = ("gt", "ours_regression", "ours_interpolation", "hawor")
LABELS = {
    "gt": "Ground Truth",
    "ours_regression": "Ours Regression",
    "ours_interpolation": "Interpolation / Hold",
    "hawor": "HaWoR Released Infiller",
}
SOURCES = {
    "gt": "filled GT · native MANO",
    "ours_regression": "checkpoint regression · native MANO",
    "ours_interpolation": "regression anchor interpolation · native MANO",
    "hawor": "released infiller replay · native MANO",
}
COLORS = {
    "gt": np.array([0.10, 0.72, 0.39]),
    "ours_regression": np.array([0.10, 0.63, 0.86]),
    "ours_interpolation": np.array([0.96, 0.58, 0.16]),
    "hawor": np.array([0.61, 0.37, 0.80]),
}
ERROR_CONNECTOR_COLORS = ("#e69f00", "#cc4778", "#5e3c99")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--seq", nargs="+", required=True)
    parser.add_argument(
        "--gap-index",
        type=int,
        nargs="+",
        help="Zero-based gap indices. Defaults to every gap in each sequence.",
    )
    parser.add_argument(
        "--all-gaps",
        action="store_true",
        help="Render one full-window figure per sequence and highlight every gap.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mano-assets-root", type=Path, default=MANO_ASSETS)
    parser.add_argument("--hawor-output-root", type=Path, default=DEFAULT_HAWOR_OUTPUT)
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument(
        "--hawor-weight",
        type=Path,
        default=DEFAULT_HAWOR_ROOT / "weights/hawor/checkpoints/infiller.pt",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--ours-visible-geometry",
        choices=("direct", "single_anchor_c0"),
        default="direct",
        help="direct is metric-consistent and is the paper default.",
    )
    parser.add_argument("--repair-duplicate-hand-boxes", action="store_true")
    parser.add_argument(
        "--pred-cam-context-root",
        type=Path,
        help="Replace Ours' observed gray context with materialized pred-cam world geometry.",
    )
    parser.add_argument(
        "--detector-repaired-root",
        type=Path,
        help=(
            "Root produced by materialize_hot3d_detector_repaired.py. Overrides "
            "both Ours and HaWoR with predictions rerun under the same repair mask."
        ),
    )
    parser.add_argument(
        "--pred-cam-detector-error-fallback",
        action="store_true",
        help=(
            "For visualization only: reject temporally inconsistent detector boxes, "
            "keep direct C0 geometry on those frames, and mark them as unobserved context."
        ),
    )
    parser.add_argument("--scope", choices=("gap", "window"), default="window")
    parser.add_argument("--context", type=int, default=8)
    parser.add_argument("--poses", type=int, default=8)
    parser.add_argument(
        "--max-context-meshes",
        type=int,
        help="Cap gray context meshes without reducing colored infill meshes.",
    )
    parser.add_argument(
        "--gap-meshes-per-gap",
        type=int,
        help="Use an explicit, equal number of colored mesh samples per gap.",
    )
    parser.add_argument(
        "--rgb-frames",
        type=int,
        default=8,
        help="Number of RGB thumbnails; independent of the mesh pose count.",
    )
    parser.add_argument("--elev", type=float)
    parser.add_argument("--azim", type=float)
    parser.add_argument(
        "--view-mode",
        choices=("automatic", "spread"),
        default="spread",
        help="spread searches for a view that separates the sampled trajectory.",
    )
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--figure-width", type=float, default=20.0)
    parser.add_argument("--figure-height", type=float, default=8.6)
    parser.add_argument(
        "--camera-zoom",
        type=float,
        default=1.0,
        help=(
            "Zoom the shared 3D view without changing world coordinates or scale "
            "between methods (values above 1 enlarge the meshes)."
        ),
    )
    parser.add_argument(
        "--infill-insets",
        action="store_true",
        help=(
            "Add matched circular close-ups at each gap midpoint in "
            "handflow_overlay figures (at most two gaps)."
        ),
    )
    parser.add_argument(
        "--show-error-connectors",
        action="store_true",
        help=(
            "In handflow_overlay figures, connect corresponding target-frame "
            "GT and predicted wrists with thin dotted segments."
        ),
    )
    parser.add_argument(
        "--presentation-style",
        choices=("standard", "handflow_overlay"),
        default="standard",
        help=(
            "handflow_overlay draws the same sampled GT and prediction meshes "
            "on top of each other with temporal light-to-dark encoding."
        ),
    )
    parser.add_argument("--formats", default="png,pdf")
    args = parser.parse_args()
    args.metrics = args.metrics.expanduser().resolve()
    args.seq = [str(value).removeprefix("seq_") for value in args.seq]
    if args.output_dir is None:
        args.output_dir = args.metrics.parent / "visualizations/trajectory_figures"
    for key in (
        "output_dir",
        "mano_assets_root",
        "hawor_output_root",
        "hawor_root",
        "hawor_weight",
        "pred_cam_context_root",
        "detector_repaired_root",
    ):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().resolve())
    args.formats = tuple(value.strip() for value in args.formats.split(",") if value.strip())
    if not args.formats or any(value not in {"png", "pdf"} for value in args.formats):
        parser.error("--formats must contain png and/or pdf")
    if args.all_gaps and args.gap_index:
        parser.error("--all-gaps and --gap-index are mutually exclusive")
    if args.detector_repaired_root is not None and args.pred_cam_detector_error_fallback:
        parser.error(
            "--detector-repaired-root already reruns both methods; do not combine it "
            "with --pred-cam-detector-error-fallback"
        )
    if (
        args.context < 0
        or args.poses < 3
        or args.rgb_frames < 3
        or args.dpi <= 0
        or (args.max_context_meshes is not None and args.max_context_meshes < 0)
        or (args.gap_meshes_per_gap is not None and args.gap_meshes_per_gap < 1)
        or args.figure_width <= 0
        or args.figure_height <= 0
    ):
        parser.error("context >= 0, poses/rgb-frames >= 3 and dpi > 0 are required")
    return args


def component_metrics(
    prediction: torch.Tensor,
    truth: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, float | int | None]:
    finite = (
        valid
        & torch.isfinite(prediction).flatten(1).all(-1)
        & torch.isfinite(truth).flatten(1).all(-1)
    )
    if not bool(finite.any()):
        return {"frames": 0, "absolute": None, "wrist": None, "root_relative": None}
    estimate = prediction[finite]
    target = truth[finite]
    return {
        "frames": int(finite.sum()),
        "absolute": float(torch.linalg.vector_norm(estimate - target, dim=-1).mean() * 1000),
        "wrist": float(torch.linalg.vector_norm(estimate[:, 0] - target[:, 0], dim=-1).mean() * 1000),
        "root_relative": float(
            torch.linalg.vector_norm(
                (estimate - estimate[:, :1]) - (target - target[:, :1]), dim=-1
            ).mean()
            * 1000
        ),
    }


def contiguous_true_runs(mask: np.ndarray) -> list[np.ndarray]:
    """Return index runs without bridging across invalid frames."""
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    splits = np.flatnonzero(np.diff(indices) > 1) + 1
    return [run for run in np.split(indices, splits) if len(run)]


def select_all_window_frames(
    length: int,
    segments: list[dict[str, Any]],
    count: int,
) -> list[int]:
    """Sample a complete window while reserving poses inside every gap."""
    base = np.linspace(0, length - 1, count).round().astype(np.int64).tolist()
    mandatory = [0, length - 1]
    preferred: list[int] = []
    for segment in segments:
        start, end = int(segment["start"]), int(segment["end_exclusive"])
        gap_count = min(3, max(1, end - start))
        samples = (
            np.linspace(start, end - 1, gap_count).round().astype(np.int64).tolist()
        )
        mandatory.append(samples[len(samples) // 2])
        preferred.extend(samples)
        preferred.extend(
            value
            for value in (segment.get("left_observation"), segment.get("right_observation"))
            if value is not None and 0 <= int(value) < length
        )
    mandatory = sorted(set(int(value) for value in mandatory))
    candidates = sorted(set(base + mandatory + [int(value) for value in preferred]))
    protected = set(mandatory)
    while len(candidates) > count:
        removable = [value for value in candidates if value not in protected]
        if not removable:
            break
        density = []
        for value in removable:
            index = candidates.index(value)
            left = candidates[index - 1] if index else value
            right = candidates[index + 1] if index + 1 < len(candidates) else value
            density.append((right - left, value))
        candidates.remove(min(density)[1])
    return candidates


def thin_context_frames(
    frames: list[int],
    target_mask: torch.Tensor,
    max_context_meshes: int | None,
) -> list[int]:
    """Thin only gray context samples while preserving every infill sample."""
    if max_context_meshes is None:
        return frames
    target = [frame for frame in frames if bool(target_mask[frame])]
    context = [frame for frame in frames if not bool(target_mask[frame])]
    if len(context) > max_context_meshes:
        if max_context_meshes == 0:
            context = []
        else:
            indices = np.linspace(0, len(context) - 1, max_context_meshes)
            context = [context[index] for index in np.round(indices).astype(np.int64)]
    return sorted(set(target + context))


def balanced_window_mesh_frames(
    length: int,
    segments: list[dict[str, Any]],
    gap_meshes_per_gap: int,
    context_meshes: int,
) -> list[int]:
    """Select equally dense infill gaps plus sparse full-window context."""
    target_mask = np.zeros(length, dtype=bool)
    target: list[int] = []
    for segment in segments:
        start, end = int(segment["start"]), int(segment["end_exclusive"])
        target_mask[start:end] = True
        count = min(gap_meshes_per_gap, max(1, end - start))
        target.extend(
            np.linspace(start, end - 1, count).round().astype(np.int64).tolist()
        )
    candidates = np.flatnonzero(~target_mask)
    if context_meshes <= 0 or not len(candidates):
        context: list[int] = []
    else:
        count = min(context_meshes, len(candidates))
        selected = np.linspace(0, len(candidates) - 1, count).round().astype(np.int64)
        context = candidates[selected].tolist()
    return sorted(set(int(value) for value in target + context))


def budgeted_window_mesh_frames(
    length: int,
    segments: list[dict[str, Any]],
    total_meshes: int,
    context_meshes: int,
) -> list[int]:
    """Split one fixed mesh budget between global context and every gap."""
    context_meshes = min(context_meshes, max(0, total_meshes - len(segments)))
    target_budget = max(len(segments), total_meshes - context_meshes)
    base, remainder = divmod(target_budget, len(segments))
    target_mask = np.zeros(length, dtype=bool)
    target: list[int] = []
    for index, segment in enumerate(segments):
        start, end = int(segment["start"]), int(segment["end_exclusive"])
        target_mask[start:end] = True
        requested = base + (1 if index < remainder else 0)
        count = min(requested, max(1, end - start))
        target.extend(
            np.linspace(start, end - 1, count).round().astype(np.int64).tolist()
        )
    candidates = np.flatnonzero(~target_mask)
    if context_meshes <= 0 or not len(candidates):
        context: list[int] = []
    else:
        count = min(context_meshes, len(candidates))
        selected = np.linspace(0, len(candidates) - 1, count).round().astype(np.int64)
        context = candidates[selected].tolist()
    return sorted(set(int(value) for value in target + context))


def trajectory_spread_view(
    points: torch.Tensor,
    fallback: tuple[float, float],
) -> tuple[float, float]:
    """Choose a moderate view that maximizes projected trajectory separation."""
    value = points.detach().cpu().numpy()
    value = value[np.isfinite(value).all(axis=-1)]
    if len(value) < 3 or float(np.linalg.norm(np.ptp(value, axis=0))) < 1e-6:
        return fallback
    best: tuple[float, float, float] | None = None
    for elev in (15.0, 23.0, 32.0, 40.0):
        elevation = np.deg2rad(elev)
        for azim in np.arange(-180.0, 180.0, 10.0):
            azimuth = np.deg2rad(azim)
            horizontal = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
            vertical = np.array(
                [
                    -np.sin(elevation) * np.cos(azimuth),
                    -np.sin(elevation) * np.sin(azimuth),
                    np.cos(elevation),
                ]
            )
            projected = np.stack((value @ horizontal, value @ vertical), axis=-1)
            centered = projected - projected.mean(axis=0, keepdims=True)
            variance = float(np.square(centered).sum() / len(centered))
            pairwise = np.linalg.norm(
                projected[:, None, :] - projected[None, :, :], axis=-1
            )
            distances = pairwise[np.triu_indices(len(projected), k=1)]
            separation = float(np.quantile(distances, 0.25)) if len(distances) else 0.0
            score = variance + 0.5 * separation * separation
            if best is None or score > best[0]:
                best = (score, elev, float(azim))
    return fallback if best is None else (best[1], best[2])


def visualizer_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        metrics=args.metrics,
        ours_sample_override=None,
        ours_prediction_override=None,
        hawor_geometry_override=None,
        hawor_output_root=args.hawor_output_root,
        hawor_root=args.hawor_root,
        hawor_weight=args.hawor_weight,
        mano_assets_root=args.mano_assets_root,
        device=args.device,
        ours_visible_geometry=args.ours_visible_geometry,
        repair_duplicate_hand_boxes=args.repair_duplicate_hand_boxes,
        output_dir=args.metrics.parent / "visualizations/fair_infill_world",
        force_hawor_geometry=False,
        max_points=40000,
        scene_crop_margin=0.30,
        min_camera_z=0.02,
        max_camera_z=3.0,
    )


def detector_error_fallback_mask(scene: Any) -> torch.Tensor:
    """Find high-confidence detector identity/position discontinuities.

    The test is intentionally conservative: a frame is rejected only when its
    box moves by more than 1.5 average box widths from the preceding observed
    frame of the same side, or when a newly appearing side closely matches the
    opposite-side box from the immediately preceding frame.  This catches
    left/right slot switches without treating ordinary hand motion as missing.
    """
    sample = torch.load(scene.sample_path, map_location="cpu", weights_only=False)
    boxes = torch.as_tensor(sample["bbx_xys"]).float()[: scene.length]
    observed = scene.methods["ours_regression"].observed[: scene.length]
    rejected = torch.zeros_like(observed)
    for frame in range(1, scene.length):
        for side in range(2):
            if not bool(observed[frame, side]):
                continue
            current = boxes[frame, side]
            if bool(observed[frame - 1, side]):
                previous = boxes[frame - 1, side]
                scale = float(((current[2] + previous[2]) / 2).clamp_min(1))
                center_step = float(torch.linalg.vector_norm(current[:2] - previous[:2]))
                scale_ratio = float(
                    torch.maximum(
                        current[2].clamp_min(1) / previous[2].clamp_min(1),
                        previous[2].clamp_min(1) / current[2].clamp_min(1),
                    )
                )
                if center_step / scale > 1.5 or scale_ratio > 2.0:
                    rejected[frame, side] = True
                    continue
            other = 1 - side
            if not bool(observed[frame - 1, side]) and bool(observed[frame - 1, other]):
                previous_other = boxes[frame - 1, other]
                scale = float(((current[2] + previous_other[2]) / 2).clamp_min(1))
                cross_step = float(
                    torch.linalg.vector_norm(current[:2] - previous_other[:2])
                )
                if cross_step / scale < 0.5:
                    # Once a sole detection changes hand slots, its identity is
                    # ambiguous until both hands are observed together again.
                    recovery = next(
                        (
                            future
                            for future in range(frame + 1, scene.length)
                            if bool(observed[future].all())
                        ),
                        scene.length,
                    )
                    rejected[frame:recovery, side] = observed[frame:recovery, side]
    return rejected


def apply_pred_cam_context(
    scene: Any,
    root: Path,
    detector_error_fallback: bool = False,
) -> Path:
    """Replace only observed, non-target Ours geometry for visualization."""
    path = root / f"seq_{scene.seq}" / "pred_cam_context_world.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "hot3d_pred_cam_context_world_v1":
        raise ValueError(f"Unsupported pred-cam context cache: {path}")
    verts_w = torch.as_tensor(payload["verts_w"]).float()
    joints_w = torch.as_tensor(payload["joints_w"]).float()
    valid = torch.as_tensor(payload["valid"]).bool()
    cached_observed = torch.as_tensor(payload["observed"]).bool()
    fallback = (
        detector_error_fallback_mask(scene)
        if detector_error_fallback
        else torch.zeros_like(cached_observed)
    )
    for key in ("ours_regression", "ours_interpolation"):
        method = scene.methods[key]
        if not torch.equal(method.observed, cached_observed):
            raise RuntimeError(f"seq_{scene.seq}: pred-cam observed-mask mismatch")
        replace = method.observed & ~method.target & valid & ~fallback
        method.verts_w[replace] = verts_w[replace]
        method.joints_w[replace] = joints_w[replace]
        method.valid |= replace
    if bool(fallback.any()):
        for key in ("ours_regression", "ours_interpolation"):
            method = scene.methods[key]
            method.observed[fallback] = False
            method.unscored_detector_miss[fallback] = True
        records = {
            "left": torch.nonzero(fallback[:, 0], as_tuple=False).flatten().tolist(),
            "right": torch.nonzero(fallback[:, 1], as_tuple=False).flatten().tolist(),
        }
        scene.pred_cam_fallback_frames = records
        print(
            f"[hot3d-trajectory] seq_{scene.seq}: detector-error -> direct C0 "
            f"fallback {records}",
            flush=True,
        )
    else:
        scene.pred_cam_fallback_frames = {"left": [], "right": []}
    print(f"[hot3d-trajectory] seq_{scene.seq}: pred-cam gray context {path}", flush=True)
    return path


def render_one(
    scene: Any,
    segment: dict[str, Any],
    segment_index: int,
    args: argparse.Namespace,
    all_segments: list[dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Ellipse, Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    target_segments = all_segments if all_segments is not None else [segment]
    side = int(target_segments[0]["side_index"])
    if any(int(value["side_index"]) != side for value in target_segments):
        raise ValueError(f"seq_{scene.seq}: mixed hand sides in one all-window figure")
    if all_segments is not None:
        clip_start, clip_end = 0, scene.length
        if args.gap_meshes_per_gap is not None:
            context_count = (
                args.max_context_meshes
                if args.max_context_meshes is not None
                else max(0, args.poses - args.gap_meshes_per_gap * len(target_segments))
            )
            mesh_frames = balanced_window_mesh_frames(
                scene.length,
                target_segments,
                args.gap_meshes_per_gap,
                context_count,
            )
        elif args.max_context_meshes is not None:
            mesh_frames = budgeted_window_mesh_frames(
                scene.length,
                target_segments,
                args.poses,
                args.max_context_meshes,
            )
        else:
            mesh_frames = select_all_window_frames(scene.length, target_segments, args.poses)
        rgb_frames = select_all_window_frames(scene.length, target_segments, args.rgb_frames)
    else:
        clip_start, clip_end, mesh_frames = select_frames(
            scene.length, segment, args.scope, args.context, args.poses
        )
        _, _, rgb_frames = select_frames(
            scene.length, segment, args.scope, args.context, args.rgb_frames
        )
    joints = {"gt": scene.gt_joints_w[:, side]}
    valid = {"gt": scene.gt_valid[:, side]}
    for method in METHODS[1:]:
        geometry = scene.methods[method]
        joints[method] = geometry.joints_w[:, side]
        valid[method] = geometry.valid[:, side]

    target_mask = torch.zeros(scene.length, dtype=torch.bool)
    for value in target_segments:
        target_mask[int(value["start"]):int(value["end_exclusive"])] = True
    mesh_frames = thin_context_frames(
        mesh_frames, target_mask, args.max_context_meshes
    )
    frame_index = torch.as_tensor(mesh_frames, dtype=torch.long)
    vertices = {"gt": scene.gt_verts_w[frame_index, side]}
    for method in METHODS[1:]:
        vertices[method] = scene.methods[method].verts_w[frame_index, side]
    metrics = {
        method: component_metrics(
            joints[method][target_mask],
            joints["gt"][target_mask],
            valid[method][target_mask] & valid["gt"][target_mask],
        )
        for method in METHODS[1:]
    }
    auto_elev, auto_azim = automatic_view(
        scene.gt_joints_w, clip_start, clip_end, side
    )
    if args.view_mode == "spread":
        view_elev, view_azim = trajectory_spread_view(
            joints["gt"][torch.as_tensor(mesh_frames), 0],
            (auto_elev, auto_azim),
        )
    else:
        view_elev, view_azim = auto_elev, auto_azim
    elev = view_elev if args.elev is None else args.elev
    azim = view_azim if args.azim is None else args.azim

    shared_vertices = torch.cat([vertices[key] for key in METHODS], dim=0)
    shared_trajectories = torch.cat(
        [joints[key][clip_start:clip_end, 0] for key in METHODS], dim=0
    )
    center, half = panel_bounds(shared_vertices, shared_trajectories)

    overlay_mode = args.presentation_style == "handflow_overlay"
    panel_methods = METHODS[1:] if overlay_mode else METHODS
    fig = plt.figure(
        figsize=(args.figure_width, args.figure_height),
        dpi=args.dpi,
        facecolor="white",
    )
    outer = fig.add_gridspec(
        2,
        len(panel_methods),
        height_ratios=(0.34, 1.0),
        left=0.018,
        right=0.985,
        bottom=0.075,
        top=0.91,
        wspace=0.025,
        hspace=0.10,
    )
    input_grid = outer[0, :].subgridspec(1, len(rgb_frames), wspace=0.018)
    observed = scene.methods["ours_regression"].observed[:, side]
    for position, frame in enumerate(rgb_frames):
        ax = fig.add_subplot(input_grid[0, position])
        image_bgr = cv2.imread(scene.image_paths[frame], cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(scene.image_paths[frame])
        ax.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        is_target = bool(target_mask[frame])
        border = "#e84d55" if is_target else "#3f83d5" if bool(observed[frame]) else "#8a52b3"
        ax.add_patch(
            Rectangle(
                (0, 0),
                1,
                1,
                transform=ax.transAxes,
                fill=False,
                edgecolor=border,
                linewidth=4,
            )
        )
        ax.set_title(f"frame {frame}", fontsize=9, color=border, pad=3, weight="bold")
        ax.axis("off")

    floor_z = center[2] - half * 0.94
    floor = np.array(
        [
            [center[0] - half * 0.88, center[1] - half * 0.88, floor_z],
            [center[0] + half * 0.88, center[1] - half * 0.88, floor_z],
            [center[0] + half * 0.88, center[1] + half * 0.88, floor_z],
            [center[0] - half * 0.88, center[1] + half * 0.88, floor_z],
        ]
    )
    gt_overlay_base = np.array([0.35, 0.82, 0.43])
    inset_frame_groups: list[list[int]] = []
    if overlay_mode and args.infill_insets:
        for value in target_segments[:2]:
            start = int(value["start"])
            end = int(value["end_exclusive"])
            # Cover the entire scored gap rather than selecting only its
            # visually convenient centre. Early/mid/late samples make drift
            # and endpoint failures visible under the same support as metrics.
            inset_frame_groups.append(
                sorted(
                    set(
                        np.linspace(start, end - 1, 3)
                        .round()
                        .astype(np.int64)
                        .tolist()
                    )
                )
            )
    inset_shared_bounds: list[tuple[np.ndarray, float]] = []
    for local_frames in inset_frame_groups:
        local_index = torch.as_tensor(local_frames, dtype=torch.long)
        shared_parts = [
            scene.gt_verts_w[local_index, side].detach().cpu().numpy().reshape(-1, 3)
        ]
        shared_parts.extend(
            scene.methods[method].verts_w[local_index, side]
            .detach()
            .cpu()
            .numpy()
            .reshape(-1, 3)
            for method in panel_methods
        )
        shared_parts = [value for value in shared_parts if np.isfinite(value).all()]
        if shared_parts:
            shared_values = np.concatenate(shared_parts, axis=0)
            shared_center = (
                shared_values.min(axis=0) + shared_values.max(axis=0)
            ) / 2
            shared_half = max(
                float(np.ptp(shared_values, axis=0).max()) * 0.60, 1e-4
            )
        else:
            shared_center = center.copy()
            shared_half = half
        inset_shared_bounds.append((shared_center, shared_half))
    for panel_index, method in enumerate(panel_methods):
        inset_parent = None
        if overlay_mode and args.infill_insets:
            panel_grid = outer[1, panel_index].subgridspec(
                2, 1, height_ratios=(0.70, 0.30), hspace=0.01
            )
            ax = fig.add_subplot(panel_grid[0, 0], projection="3d")
            inset_parent = fig.add_subplot(panel_grid[1, 0])
            inset_parent.set_facecolor("white")
            inset_parent.axis("off")
        else:
            ax = fig.add_subplot(outer[1, panel_index], projection="3d")
        # Overlay panels are already separated and titled by method. A shared
        # prediction color makes frame-to-frame and cross-method offsets easier
        # to compare; green remains reserved for GT.
        base = COLORS["ours_regression"] if overlay_mode else COLORS[method]
        trajectory = joints[method][clip_start:clip_end, 0].numpy()
        finite_line = np.isfinite(trajectory).all(axis=-1)
        if overlay_mode:
            gt_trajectory = joints["gt"][clip_start:clip_end, 0].numpy()
            gt_finite = np.isfinite(gt_trajectory).all(axis=-1)
            ax.add_collection3d(
                Poly3DCollection(
                    [floor],
                    facecolor="#e5e5e5",
                    edgecolor="#c8c8c8",
                    linewidth=0.6,
                    alpha=0.48,
                )
            )
            # HandFlow-style visual grammar: paired meshes carry the temporal
            # story; trajectories stay faint and secondary.
            for values, line_color in (
                (gt_trajectory, "#49a95c"),
                (trajectory, tuple(np.clip(base * 0.72, 0, 1))),
            ):
                finite = np.isfinite(values).all(axis=-1)
                for run in contiguous_true_runs(finite):
                    ax.plot(
                        values[run, 0],
                        values[run, 1],
                        values[run, 2],
                        color=line_color,
                        linewidth=0.9,
                        alpha=0.18,
                    )
            for pose_index, frame in enumerate(mesh_frames):
                fraction = pose_index / max(len(mesh_frames) - 1, 1)
                temporal_strength = 0.35 + 0.65 * fraction
                is_target_pose = bool(target_mask[frame])
                prediction_base = (
                    base if is_target_pose else np.array([0.62, 0.66, 0.70])
                )
                gt_base = (
                    gt_overlay_base
                    if is_target_pose
                    else np.array([0.58, 0.68, 0.61])
                )
                method_color = np.clip(
                    (1.0 - temporal_strength) * np.ones(3)
                    + temporal_strength * prediction_base,
                    0,
                    1,
                )
                gt_color = np.clip(
                    (1.0 - temporal_strength) * np.ones(3)
                    + temporal_strength * gt_base,
                    0,
                    1,
                )
                pred_value = vertices[method][pose_index].numpy()
                gt_value = vertices["gt"][pose_index].numpy()
                pred_ok = np.isfinite(pred_value).all()
                gt_ok = np.isfinite(gt_value).all()
                # Soft projected silhouettes replace the strong floor paths
                # used by the diagnostic layout.
                shadow_source = gt_value if gt_ok else pred_value
                if np.isfinite(shadow_source).all():
                    shadow = shadow_source.copy()
                    shadow[:, 2] = floor_z + 0.001
                    ax.add_collection3d(
                        Poly3DCollection(
                            shadow[scene.faces[side]],
                            facecolor=(0.18, 0.18, 0.18, 0.025 + 0.025 * fraction),
                            edgecolor="none",
                            linewidth=0,
                        )
                    )
                # Prediction first; translucent green GT is deliberately
                # painted second so corresponding pose errors stay visible.
                if pred_ok:
                    pred_alpha = (
                        0.50 + 0.40 * fraction
                        if is_target_pose
                        else 0.10 + 0.14 * fraction
                    )
                    ax.add_collection3d(
                        Poly3DCollection(
                            pred_value[scene.faces[side]],
                            facecolor=(*method_color, pred_alpha),
                            edgecolor=(
                                *np.clip(method_color * 0.76, 0, 1),
                                0.16 if is_target_pose else 0.06,
                            ),
                            linewidth=0.06,
                            antialiased=True,
                            zsort="average",
                        )
                    )
                if gt_ok:
                    gt_face_alpha = (
                        0.12 + 0.18 * fraction
                        if is_target_pose
                        else 0.035 + 0.045 * fraction
                    )
                    gt_edge_alpha = (
                        0.38 + 0.22 * fraction
                        if is_target_pose
                        else 0.10 + 0.08 * fraction
                    )
                    ax.add_collection3d(
                        Poly3DCollection(
                            gt_value[scene.faces[side]],
                            facecolor=(*gt_color, gt_face_alpha),
                            edgecolor=(
                                *np.clip(gt_color * 0.62, 0, 1),
                                gt_edge_alpha,
                            ),
                            linewidth=0.18,
                            antialiased=True,
                            zsort="average",
                        )
                    )
                if args.show_error_connectors and is_target_pose:
                    pred_wrist = joints[method][frame, 0].numpy()
                    gt_wrist = joints["gt"][frame, 0].numpy()
                    if np.isfinite(pred_wrist).all() and np.isfinite(gt_wrist).all():
                        ax.plot(
                            [gt_wrist[0], pred_wrist[0]],
                            [gt_wrist[1], pred_wrist[1]],
                            [gt_wrist[2], pred_wrist[2]],
                            color="#303030",
                            linewidth=0.75,
                            linestyle=(0, (1.4, 1.8)),
                            alpha=0.62,
                            zorder=30,
                        )

            ax.set_xlim(center[0] - half, center[0] + half)
            ax.set_ylim(center[1] - half, center[1] + half)
            ax.set_zlim(center[2] - half, center[2] + half)
            ax.set_box_aspect((1, 1, 1), zoom=args.camera_zoom)
            ax.view_init(elev=elev, azim=azim)
            ax.set_proj_type("ortho")
            ax.set_facecolor("#fbfbfb")
            ax.set_axis_off()
            ax.grid(False)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.pane.fill = False
                axis.pane.set_edgecolor((1, 1, 1, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            values = metrics[method]
            metric_text = (
                f"Abs {values['absolute']:.0f}  ·  Wrist {values['wrist']:.0f}  ·  "
                f"Root-rel {values['root_relative']:.0f} mm"
                if values["absolute"] is not None
                else "No valid target prediction"
            )
            ax.set_title(
                f"{LABELS[method]}\n{metric_text}",
                fontsize=11,
                color="#171717",
                pad=2,
                linespacing=1.08,
                weight="bold" if method == "ours_regression" else "normal",
            )
            if args.infill_insets:
                assert inset_parent is not None
                width = 0.32 if len(inset_frame_groups) > 1 else 0.42
                starts = (0.16, 0.52) if len(inset_frame_groups) > 1 else (0.29,)
                for inset_index, (local_frames, inset_left) in enumerate(
                    zip(inset_frame_groups, starts)
                ):
                    inset_ax = inset_parent.inset_axes(
                        [inset_left, 0.01, width, 0.98], projection="3d"
                    )
                    local_index = torch.as_tensor(local_frames, dtype=torch.long)
                    pred_inset = scene.methods[method].verts_w[
                        local_index, side
                    ].detach().cpu().numpy()
                    gt_inset = scene.gt_verts_w[
                        local_index, side
                    ].detach().cpu().numpy()
                    inset_center, inset_half = inset_shared_bounds[inset_index]
                    if np.isfinite(pred_inset).all() or np.isfinite(gt_inset).all():
                        clip_circle = Circle(
                            (0.5, 0.5), 0.48, transform=inset_ax.transAxes
                        )
                        pred_wrists = []
                        gt_wrists = []
                        for local_pose_index, local_frame in enumerate(local_frames):
                            local_fraction = local_pose_index / max(len(local_frames) - 1, 1)
                            temporal_strength = 0.38 + 0.62 * local_fraction
                            inset_method_color = np.clip(
                                (1.0 - temporal_strength) * np.ones(3)
                                + temporal_strength * base,
                                0,
                                1,
                            )
                            inset_gt_color = np.clip(
                                (1.0 - temporal_strength) * np.ones(3)
                                + temporal_strength * gt_overlay_base,
                                0,
                                1,
                            )
                            pred_value = pred_inset[local_pose_index]
                            gt_value = gt_inset[local_pose_index]
                            if np.isfinite(pred_value).all():
                                collection = Poly3DCollection(
                                    pred_value[scene.faces[side]],
                                    facecolor=(*inset_method_color, 0.52 + 0.36 * local_fraction),
                                    edgecolor=(*np.clip(inset_method_color * 0.72, 0, 1), 0.30),
                                    linewidth=0.10,
                                    antialiased=True,
                                    zsort="average",
                                )
                                collection.set_clip_path(clip_circle)
                                inset_ax.add_collection3d(collection)
                                pred_wrists.append(
                                    scene.methods[method].joints_w[local_frame, side, 0]
                                    .detach()
                                    .cpu()
                                    .numpy()
                                )
                            if np.isfinite(gt_value).all():
                                collection = Poly3DCollection(
                                    gt_value[scene.faces[side]],
                                    facecolor=(*inset_gt_color, 0.05 + 0.07 * local_fraction),
                                    edgecolor=(*np.clip(inset_gt_color * 0.58, 0, 1), 0.64 + 0.18 * local_fraction),
                                    linewidth=0.22,
                                    antialiased=True,
                                    zsort="average",
                                )
                                collection.set_clip_path(clip_circle)
                                inset_ax.add_collection3d(collection)
                                gt_wrists.append(
                                    scene.gt_joints_w[local_frame, side, 0]
                                    .detach()
                                    .cpu()
                                    .numpy()
                                )
                        for wrist_values, line_color in (
                            (pred_wrists, tuple(np.clip(base * 0.72, 0, 1))),
                            (gt_wrists, "#39924d"),
                        ):
                            if len(wrist_values) > 1:
                                wrist_values = np.stack(wrist_values)
                                inset_ax.plot(
                                    wrist_values[:, 0],
                                    wrist_values[:, 1],
                                    wrist_values[:, 2],
                                    color=line_color,
                                    linewidth=1.0,
                                    alpha=0.72,
                                )
                        if args.show_error_connectors:
                            for connector_index, local_frame in enumerate(local_frames):
                                pred_wrist = (
                                    scene.methods[method].joints_w[local_frame, side, 0]
                                    .detach()
                                    .cpu()
                                    .numpy()
                                )
                                gt_wrist = (
                                    scene.gt_joints_w[local_frame, side, 0]
                                    .detach()
                                    .cpu()
                                    .numpy()
                                )
                                if np.isfinite(pred_wrist).all() and np.isfinite(gt_wrist).all():
                                    connector_color = ERROR_CONNECTOR_COLORS[
                                        connector_index % len(ERROR_CONNECTOR_COLORS)
                                    ]
                                    inset_ax.plot(
                                        [gt_wrist[0], pred_wrist[0]],
                                        [gt_wrist[1], pred_wrist[1]],
                                        [gt_wrist[2], pred_wrist[2]],
                                        color=connector_color,
                                        linewidth=1.8,
                                        alpha=0.96,
                                        zorder=30,
                                    )
                                    inset_ax.scatter(
                                        [gt_wrist[0], pred_wrist[0]],
                                        [gt_wrist[1], pred_wrist[1]],
                                        [gt_wrist[2], pred_wrist[2]],
                                        color=connector_color,
                                        s=8,
                                        depthshade=False,
                                        zorder=31,
                                    )
                        inset_ax.set_xlim(inset_center[0] - inset_half, inset_center[0] + inset_half)
                        inset_ax.set_ylim(inset_center[1] - inset_half, inset_center[1] + inset_half)
                        inset_ax.set_zlim(inset_center[2] - inset_half, inset_center[2] + inset_half)
                        inset_ax.set_box_aspect((1, 1, 1), zoom=1.08)
                    inset_ax.view_init(elev=elev, azim=azim)
                    inset_ax.set_proj_type("ortho")
                    inset_ax.set_zorder(10)
                    inset_ax.patch.set_facecolor("white")
                    inset_ax.patch.set_alpha(1.0)
                    inset_ax.grid(False)
                    inset_ax.set_xticks([])
                    inset_ax.set_yticks([])
                    inset_ax.set_zticks([])
                    for inset_axis in (inset_ax.xaxis, inset_ax.yaxis, inset_ax.zaxis):
                        inset_axis.pane.fill = False
                        inset_axis.pane.set_edgecolor((1, 1, 1, 0))
                        inset_axis.line.set_color((1, 1, 1, 0))
                    inset_box = inset_ax.get_position()
                    ellipse_center = (
                        inset_box.x0 + inset_box.width / 2,
                        inset_box.y0 + inset_box.height / 2,
                    )
                    ellipse_height = inset_box.height * 0.96
                    ellipse_width = (
                        ellipse_height * args.figure_height / args.figure_width
                    )
                    fig.add_artist(
                        Ellipse(
                            ellipse_center,
                            ellipse_width,
                            ellipse_height,
                            transform=fig.transFigure,
                            fill=False,
                            edgecolor="#555555",
                            linewidth=1.0,
                            zorder=20,
                        )
                    )
                    legend_xs = np.linspace(
                        inset_left + width * 0.20,
                        inset_left + width * 0.80,
                        len(local_frames),
                    )
                    for connector_index, (legend_x, local_frame) in enumerate(
                        zip(legend_xs, local_frames)
                    ):
                        inset_parent.text(
                            legend_x,
                            -0.015,
                            f"━ {local_frame}",
                            transform=inset_parent.transAxes,
                            ha="center",
                            va="top",
                            fontsize=6.8,
                            color=ERROR_CONNECTOR_COLORS[
                                connector_index % len(ERROR_CONNECTOR_COLORS)
                            ],
                            weight="bold",
                        )
            else:
                ax.text2D(
                    0.04,
                    0.025,
                    "GT OVERLAY  +  PREDICTION",
                    transform=ax.transAxes,
                    fontsize=7.5,
                    color="#555555",
                    weight="bold",
                )
            continue
        # The complete window is context. Draw each valid run independently so
        # detector misses never create a fictitious straight bridge.
        for run in contiguous_true_runs(finite_line):
            ax.plot(
                trajectory[run, 0],
                trajectory[run, 1],
                trajectory[run, 2],
                color="#686868",
                linewidth=1.55,
                alpha=0.72,
            )
        target_line_mask = target_mask[clip_start:clip_end].numpy().copy()
        target_line_mask &= finite_line
        for run in contiguous_true_runs(target_line_mask):
            ax.plot(
                trajectory[run, 0],
                trajectory[run, 1],
                trajectory[run, 2],
                color=np.clip(base * 0.58, 0, 1),
                linewidth=2.8,
                alpha=0.98,
            )
        ax.add_collection3d(
            Poly3DCollection(
                [floor], facecolor="#d8d8d8", edgecolor="#b7b7b7", alpha=0.55
            )
        )
        for run in contiguous_true_runs(finite_line):
            ax.plot(
                trajectory[run, 0],
                trajectory[run, 1],
                np.full(len(run), floor_z + 0.001),
                color="#777777",
                linewidth=1.0,
                alpha=0.24,
            )
        # Paint context first, then infill, so the colored target meshes remain
        # legible even when a dense full-window sampling overlaps spatially.
        mesh_order = sorted(
            range(len(mesh_frames)),
            key=lambda index: bool(target_mask[mesh_frames[index]]),
        )
        for pose_index in mesh_order:
            mesh = vertices[method][pose_index]
            value = mesh.numpy()
            if not np.isfinite(value).all():
                continue
            frame = mesh_frames[pose_index]
            is_target_pose = bool(target_mask[frame])
            if is_target_pose:
                owner = next(
                    value
                    for value in target_segments
                    if int(value["start"]) <= frame < int(value["end_exclusive"])
                )
                owner_start = int(owner["start"])
                owner_end = int(owner["end_exclusive"])
                fraction = (frame - owner_start) / max(owner_end - owner_start - 1, 1)
                early = 0.55 * np.ones(3) + 0.45 * base
                late = 0.62 * base
                color = np.clip((1 - fraction) * early + fraction * late, 0, 1)
                alpha = 0.94
            else:
                color = np.array([0.52, 0.52, 0.52])
                alpha = 0.22
            ax.add_collection3d(
                Poly3DCollection(
                    value[scene.faces[side]],
                    facecolor=(*color, alpha),
                    edgecolor="none",
                    linewidth=0,
                    antialiased=True,
                )
            )
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)
        ax.set_box_aspect((1, 1, 1), zoom=args.camera_zoom)
        ax.view_init(elev=elev, azim=azim)
        ax.set_proj_type("ortho")
        ax.set_facecolor("#f1f1f1")
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
            axis.pane.set_edgecolor((1, 1, 1, 0))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        if method == "gt":
            metric_text = f"reference\n{SOURCES[method]}"
        else:
            values = metrics[method]
            if args.detector_repaired_root is not None:
                source = (
                    "shared-mask rerun · native MANO · pred-cam context"
                    if method.startswith("ours_")
                    else "shared-mask rerun · released infiller · native MANO"
                )
            else:
                source = SOURCES[method]
                if args.pred_cam_context_root is not None and method.startswith("ours_"):
                    source += " · pred-cam gray context"
            metric_text = (
                f"Abs {values['absolute']:.0f} | wrist {values['wrist']:.0f} | "
                f"Root-rel {values['root_relative']:.0f} mm\n{source}"
                if values["absolute"] is not None
                else f"no valid target prediction\n{source}"
            )
        ax.set_title(
            f"{LABELS[method]}\n{metric_text}",
            fontsize=10,
            color="#171717",
            pad=1,
            linespacing=1.05,
            weight="bold" if method == "ours_regression" else "normal",
        )
        ax.text2D(
            0.04,
            0.025,
            "GRAY = WINDOW CONTEXT   ·   COLOR = INFILL",
            transform=ax.transAxes,
            fontsize=7.5,
            color="#555555",
            weight="bold",
        )

    geometry_label = (
        "metric-consistent direct geometry"
        if args.ours_visible_geometry == "direct" and not args.repair_duplicate_hand_boxes
        else "visualization geometry; official metrics unchanged"
    )
    target_label = (
        f"window 0:{scene.length}  ·  {len(target_segments)} gap"
        f"{'s' if len(target_segments) != 1 else ''}"
        if all_segments is not None
        else f"gap {int(segment['start'])}:{int(segment['end_exclusive'])}"
    )
    fig.suptitle(
        f"HOT3D world-space infill trajectory  ·  seq_{scene.seq}  ·  "
        f"{target_label}  ·  right hand",
        fontsize=19,
        weight="bold",
        y=0.97,
    )
    footer = (
        "Green = target ground truth  ·  blue = target prediction  ·  gray = context  ·  "
        "pale → dark = early → late  ·  "
        + (
            "paired links = same-frame wrist error  ·  "
            if args.show_error_connectors
            else ""
        )
        + "identical sampled frames and shared world view"
        if overlay_mode
        else (
            "Shared world view/limits · red=target, blue=observed context, "
            "purple=unscored detector miss · gray=full window, color=infill · "
            f"{geometry_label} · view elev {elev:.1f}°, azim {azim:.1f}°"
        )
    )
    fig.text(0.5, 0.025, footer, ha="center", fontsize=9, color="#555555")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    repair_tag = "_duplicate_repaired" if args.repair_duplicate_hand_boxes else ""
    context_tag = "_predcam_context" if (
        args.pred_cam_context_root is not None or args.detector_repaired_root is not None
    ) else ""
    repaired_tag = "_detector_repaired" if args.detector_repaired_root is not None else ""
    style_tag = "_handflow_overlay" if overlay_mode else ""
    if all_segments is not None:
        stem = (
            f"seq_{scene.seq}_window_0_{scene.length}_all_gaps_"
            f"{args.ours_visible_geometry}{context_tag}{repaired_tag}{repair_tag}{style_tag}_trajectory_methods"
        )
    else:
        stem = (
            f"seq_{scene.seq}_gap{segment_index:03d}_{int(segment['start'])}_"
            f"{int(segment['end_exclusive'])}_{args.scope}_{args.ours_visible_geometry}"
            f"{context_tag}{repaired_tag}{repair_tag}{style_tag}_trajectory_methods"
        )
    png_path = args.output_dir / f"{stem}.png"
    pdf_path = args.output_dir / f"{stem}.pdf"
    if "png" in args.formats:
        fig.savefig(png_path, dpi=args.dpi, facecolor="white")
    if "pdf" in args.formats:
        fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    metadata = {
        "schema": "hot3d_fair_infill_trajectory_figure_v1",
        "metrics": str(args.metrics),
        "seq": scene.seq,
        "segment_index": segment_index,
        "segment": segment if all_segments is None else None,
        "segments": target_segments,
        "all_gaps": all_segments is not None,
        "scope": args.scope,
        "clip": [clip_start, clip_end],
        "sampled_frames": mesh_frames,
        "mesh_sampled_frames": mesh_frames,
        "rgb_sampled_frames": rgb_frames,
        "side": "right",
        "view": {"elev": elev, "azim": azim},
        "view_mode": args.view_mode,
        "figure_size_inches": [args.figure_width, args.figure_height],
        "camera_zoom": args.camera_zoom,
        "infill_insets": args.infill_insets,
        "infill_insets_shared_scale": bool(inset_frame_groups),
        "show_error_connectors": args.show_error_connectors,
        "infill_inset_frame_groups": inset_frame_groups,
        "presentation_style": args.presentation_style,
        "max_context_meshes": args.max_context_meshes,
        "gap_meshes_per_gap": args.gap_meshes_per_gap,
        "pred_cam_context_root": (
            str(args.pred_cam_context_root)
            if args.pred_cam_context_root is not None
            else None
        ),
        "pred_cam_detector_error_fallback": args.pred_cam_detector_error_fallback,
        "detector_repaired_root": (
            str(args.detector_repaired_root)
            if args.detector_repaired_root is not None
            else None
        ),
        "pred_cam_fallback_frames": getattr(
            scene, "pred_cam_fallback_frames", {"left": [], "right": []}
        ),
        "geometry_mode": args.ours_visible_geometry,
        "duplicate_hand_repair": scene.visual_repairs,
        "component_metrics_on_display_geometry_mm": metrics,
        "mesh_sources": SOURCES,
        "bounds": "shared_across_all_methods",
        "figure_png": str(png_path) if "png" in args.formats else None,
        "figure_pdf": str(pdf_path) if "pdf" in args.formats else None,
    }
    png_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"[hot3d-trajectory] {png_path}", flush=True)
    return png_path, pdf_path


def main() -> None:
    args = parse_args()
    metrics = read_json(args.metrics)
    manifest = read_json(Path(metrics["manifest"]))
    rows = {str(row["seq"]): row for row in manifest["sequences"]}
    available_seeds = [int(seed) for seed in metrics.get("seeds", [])]
    seed = args.seed if args.seed is not None else available_seeds[0]
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).eval()
    runtime = RawManoRuntime(args.mano_assets_root)
    vis_args = visualizer_args(args)
    for seq in args.seq:
        if seq not in rows:
            raise KeyError(f"seq_{seq} is absent from the metrics manifest")
        if args.detector_repaired_root is not None:
            repaired_seq_root = args.detector_repaired_root / f"seq_{seq}"
            vis_args.ours_prediction_override = repaired_seq_root / "predict_output.pt"
            vis_args.hawor_geometry_override = repaired_seq_root / "hawor_geometry_world.pt"
        else:
            vis_args.ours_prediction_override = None
            vis_args.hawor_geometry_override = None
        scene = load_scene(vis_args, metrics, rows[seq], seed, endecoder, runtime)
        pred_cam_root = (
            args.detector_repaired_root
            if args.detector_repaired_root is not None
            else args.pred_cam_context_root
        )
        if pred_cam_root is not None:
            apply_pred_cam_context(
                scene,
                pred_cam_root,
                detector_error_fallback=args.pred_cam_detector_error_fallback,
            )
        if args.all_gaps:
            segments = rows[seq]["segments"]
            if not segments:
                print(f"[hot3d-trajectory] seq_{seq}: no gaps; skipped", flush=True)
                continue
            render_one(scene, segments[0], -1, args, all_segments=segments)
            continue
        indices = args.gap_index or list(range(len(rows[seq]["segments"])))
        for segment_index in indices:
            if not 0 <= segment_index < len(rows[seq]["segments"]):
                raise IndexError(f"seq_{seq}: gap index {segment_index} is out of range")
            render_one(scene, rows[seq]["segments"][segment_index], segment_index, args)


if __name__ == "__main__":
    main()
