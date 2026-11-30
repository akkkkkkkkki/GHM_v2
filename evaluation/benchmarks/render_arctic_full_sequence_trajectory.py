#!/usr/bin/env python3
"""Render one complete ARCTIC source sequence in a shared world frame.

Unlike the gap/window figure, this script stitches every non-overlapping
120-frame model window back onto the original source timeline.  Each window's
camera-0 prediction is transformed through that window's camera-0 pose before
stitching, so window boundaries remain in one physical ARCTIC world frame.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.eval_arctic_regression_infill_metrics import (  # noqa: E402
    build_case_protocol,
    gt_joints_c0,
    params_to_joints,
    prediction_directory,
    prediction_params,
)
from script.eval_metrics.model_metrics import load_mano_params  # noqa: E402
from script.eval_metrics.reconstruction_infill import load_pt  # noqa: E402
from script.eval_metrics.render_arctic_infill_trajectory_figure import (  # noqa: E402
    COLORS,
    LABELS,
    METHODS,
    SOURCES,
    automatic_view,
    dyn_vertices_world,
    fit_meshes_to_joints,
    mano_vertices_from_params,
    panel_bounds,
    transform_camera_sequence_to_world,
    transform_points,
)
from script.eval_metrics.score_dynhamr_full_infill import (  # noqa: E402
    prediction_joints as full_prediction_joints,
)
from script.eval_metrics.score_dynhamr_hmp_infill import (  # noqa: E402
    prediction_joints_c0 as hmp_prediction_joints,
)
from script.eval_metrics.visualize_arctic_allgap_comparison import (  # noqa: E402
    latest_comparison,
    read_json,
    resolve_sources,
)


@dataclass
class WindowData:
    row: dict[str, Any]
    baseline_row: dict[str, Any]
    start: int
    end: int
    sample: dict[str, Any]
    params: dict[str, tuple[dict[str, torch.Tensor], torch.Tensor]]
    joints_c0: dict[str, torch.Tensor]
    camera_to_world: torch.Tensor
    frontend: dict[str, Any]
    hmp_path: Path | None
    full_path: Path | None


@dataclass
class FullSequenceData:
    seq: str
    source_length: int
    side: int
    frames: list[int]
    faces: np.ndarray
    trajectories_w: dict[str, torch.Tensor]
    vertices_w: dict[str, torch.Tensor]
    metrics_mm: dict[str, dict[str, float] | None]
    fit_residual_mm: dict[str, float]
    target_ranges: list[tuple[int, int, int]]
    auto_elev: float
    auto_azim: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument(
        "--experiment-root",
        type=Path,
        required=True,
        help=(
            "Full-sequence regression experiment directory containing inputs/, "
            "regression_source/, and external_baselines/."
        ),
    )
    parser.add_argument(
        "--comparison",
        type=Path,
        help="Existing all-gap comparison used for the frozen Dyn-HaMR caches.",
    )
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--poses", type=int, default=24)
    parser.add_argument("--fit-steps", type=int, default=300)
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT / "assets/mano_v1_2")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--elev", type=float)
    parser.add_argument("--azim", type=float)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--figure-width", type=float, default=28.0)
    parser.add_argument("--figure-height", type=float, default=14.0)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--formats", default="png,pdf")
    args = parser.parse_args()
    args.seq = str(args.seq).removeprefix("seq_")
    args.experiment_root = args.experiment_root.expanduser().resolve()
    args.comparison = (args.comparison or latest_comparison()).expanduser().resolve()
    args.mano_assets_root = args.mano_assets_root.expanduser().resolve()
    args.output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else args.experiment_root / "visualizations/full_sequence_trajectory"
    )
    args.formats = tuple(value.strip() for value in args.formats.split(",") if value.strip())
    if args.poses < 3 or args.fit_steps <= 0 or args.dpi <= 0:
        parser.error("--poses >= 3 and positive --fit-steps/--dpi are required")
    if any(value not in {"png", "pdf"} for value in args.formats):
        parser.error("--formats must contain png and/or pdf")
    return args


def _source_rows(manifest: Path, seq: str) -> tuple[list[dict[str, Any]], int]:
    payload = read_json(manifest)
    rows = [
        row for row in payload.get("sequences", payload.get("windows", []))
        if str(row.get("seq")) == seq
    ]
    rows.sort(key=lambda row: int(row["window_start"]))
    if not rows:
        raise KeyError(f"seq_{seq} is absent from {manifest}")
    source_length = int(rows[0]["source_length"])
    cursor = 0
    for row in rows:
        start, end = int(row["window_start"]), int(row["window_end"])
        if start != cursor:
            raise RuntimeError(
                f"seq_{seq} is not complete: expected a window at {cursor}, got {start}. "
                "Rebuild with --include-no-infill."
            )
        cursor = end
    if cursor != source_length:
        raise RuntimeError(
            f"seq_{seq} coverage ends at {cursor}, source length is {source_length}"
        )
    return rows, source_length


def _baseline_by_case(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["case_id"]): row for row in read_json(path)["sequences"]}


def _to_world_c0(value: torch.Tensor, camera_to_world: torch.Tensor) -> torch.Tensor:
    return transform_points(value, camera_to_world[0])


def _load_direct_frontend(
    row: dict[str, Any], camera_to_world: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    frontend_path = Path(row["frontend"])
    payload = load_pt(frontend_path)
    prediction = payload.get("prediction")
    if not isinstance(prediction, dict):
        raise RuntimeError(
            f"Decoded HaMeR geometry is missing from {frontend_path}. "
            "Run decode_arctic_hamer_frontend.py for the full-sequence manifest."
        )
    geometry = prediction["pred_geom_c"]
    vertices_c = torch.as_tensor(geometry["verts"]).float()
    joints_c_raw = torch.as_tensor(geometry["joints"]).float()
    joints_c = canonicalize_mano21_joints(joints_c_raw, vertices_c)
    valid = torch.as_tensor(payload["prediction_mask"]).bool()
    vertices_w = transform_camera_sequence_to_world(vertices_c, camera_to_world)
    joints_w = transform_camera_sequence_to_world(joints_c, camera_to_world)
    vertices_w[~valid] = float("nan")
    joints_w[~valid] = float("nan")
    return joints_w, vertices_w


def _full_metrics(
    prediction: torch.Tensor, truth: torch.Tensor, side: int
) -> dict[str, float]:
    estimate = prediction[:, side]
    target = truth[:, side]
    valid = (
        torch.isfinite(estimate).flatten(1).all(-1)
        & torch.isfinite(target).flatten(1).all(-1)
    )
    if not bool(valid.any()):
        return {"absolute": float("nan"), "wrist": float("nan"), "root_relative": float("nan")}
    estimate, target = estimate[valid], target[valid]
    return {
        "absolute": float(torch.linalg.vector_norm(estimate - target, dim=-1).mean() * 1000.0),
        "wrist": float(torch.linalg.vector_norm(estimate[:, 0] - target[:, 0], dim=-1).mean() * 1000.0),
        "root_relative": float(
            torch.linalg.vector_norm(
                (estimate - estimate[:, :1]) - (target - target[:, :1]), dim=-1
            ).mean() * 1000.0
        ),
    }


def _shared_source_frames(
    length: int,
    target_ranges: list[tuple[int, int, int]],
    side: int,
    count: int,
) -> list[int]:
    """Choose exact source times once, without method-dependent validity shifts."""
    base = np.linspace(0, length - 1, count).round().astype(np.int64).tolist()
    gap_midpoints = sorted({
        (start + end - 1) // 2
        for start, end, side_index in target_ranges
        if side_index == side
    })
    if len(gap_midpoints) > count - 2:
        keep = np.linspace(0, len(gap_midpoints) - 1, count - 2).round().astype(np.int64)
        gap_midpoints = [gap_midpoints[index] for index in keep]
    mandatory = {0, length - 1, *gap_midpoints}
    selected = sorted(set(base) | mandatory)
    while len(selected) > count:
        removable = [value for value in selected if value not in mandatory]
        if not removable:
            break
        density = []
        for value in removable:
            index = selected.index(value)
            left = selected[index - 1] if index else value
            right = selected[index + 1] if index + 1 < len(selected) else value
            density.append((right - left, value))
        selected.remove(min(density)[1])
    return selected


def load_data(args: argparse.Namespace) -> FullSequenceData:
    source_manifest = args.experiment_root / "inputs/test_manifest.json"
    baseline_manifest = args.experiment_root / "external_baselines/protocol/manifest.json"
    source_run = args.experiment_root / "regression_source/run"
    hawor_root = args.experiment_root / "external_baselines/hawor"
    for path in (source_manifest, baseline_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    rows, source_length = _source_rows(source_manifest, args.seq)
    baseline_rows = _baseline_by_case(baseline_manifest)
    dyn_sources = resolve_sources(args.comparison)
    side = ("left", "right").index(args.side)
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).cpu().eval()

    trajectories = {
        method: torch.full((source_length, 2, 21, 3), float("nan"))
        for method in METHODS
    }
    windows: list[WindowData] = []
    target_ranges: list[tuple[int, int, int]] = []
    for row in rows:
        case_id = str(row["case_id"])
        start, end = int(row["window_start"]), int(row["window_end"])
        base_row = baseline_rows.get(case_id)
        if base_row is None:
            raise KeyError(f"Missing baseline row for {case_id}")
        ours_dir = prediction_directory(source_run, case_id, "ours_regression_infill")
        sample = load_pt(ours_dir / "sample.pt")
        prediction = load_pt(ours_dir / "predict_output.pt")
        gt_c0, gt_finite = gt_joints_c0(sample, endecoder)
        protocol, masks = build_case_protocol(sample, prediction, gt_finite=gt_finite)
        params: dict[str, tuple[dict[str, torch.Tensor], torch.Tensor]] = {}
        joints_c0: dict[str, torch.Tensor] = {"gt": gt_c0}
        for method, mode in (
            ("ours_regression", "regression"),
            ("ours_interpolation", "interpolation"),
        ):
            params[method] = prediction_params(
                prediction, sample, protocol, masks["all_targets"], masks["observed"], mode
            )
            joints_c0[method] = params_to_joints(endecoder, *params[method])
        camera_to_world = torch.linalg.inv(torch.as_tensor(sample["T_w2c_raw"]).float())
        for method in ("gt", "ours_regression", "ours_interpolation"):
            trajectories[method][start:end] = _to_world_c0(
                joints_c0[method], camera_to_world
            )

        hawor_path = hawor_root / "predictions" / case_id / "predict_output.pt"
        hawor = load_pt(hawor_path)
        hawor_joints = torch.as_tensor(hawor["pred_joints_c0"]).float()
        hawor_joints[~torch.as_tensor(hawor["valid"]).bool()] = float("nan")
        joints_c0["hawor"] = hawor_joints
        trajectories["hawor"][start:end] = _to_world_c0(hawor_joints, camera_to_world)

        frontend = load_pt(Path(base_row["frontend"]))
        direct_joints_w, _direct_vertices_w = _load_direct_frontend(base_row, camera_to_world)
        hmp_path = dyn_sources.hmp_root / f"{case_id}.npz"
        full_path = dyn_sources.full_root / f"{case_id}.npz"
        if hmp_path.is_file():
            for method, cache_key in (
                ("dynhamr_slerp", "slerp"),
                ("dynhamr_hmp", "hmp"),
            ):
                value = hmp_prediction_joints(base_row, hmp_path, cache_key, endecoder)
                joints_c0[method] = value
                trajectories[method][start:end] = _to_world_c0(value, camera_to_world)
        else:
            trajectories["dynhamr_slerp"][start:end] = direct_joints_w
            trajectories["dynhamr_hmp"][start:end] = direct_joints_w
        if full_path.is_file():
            value = full_prediction_joints(base_row, full_path)
            joints_c0["dynhamr_full"] = value
            trajectories["dynhamr_full"][start:end] = _to_world_c0(value, camera_to_world)
        else:
            trajectories["dynhamr_full"][start:end] = direct_joints_w
        for segment in protocol["segments"]:
            target_ranges.append(
                (
                    start + int(segment["start"]),
                    start + int(segment["end_exclusive"]),
                    int(segment["side_index"]),
                )
            )
        windows.append(
            WindowData(
                row=row,
                baseline_row=base_row,
                start=start,
                end=end,
                sample=sample,
                params=params,
                joints_c0=joints_c0,
                camera_to_world=camera_to_world,
                frontend=frontend,
                hmp_path=hmp_path if hmp_path.is_file() else None,
                full_path=full_path if full_path.is_file() else None,
            )
        )
        print(f"[full-sequence] loaded {case_id}", flush=True)

    frames = _shared_source_frames(source_length, target_ranges, side, args.poses)
    frame_to_window: dict[int, tuple[WindowData, int]] = {}
    for frame in frames:
        window = next(value for value in windows if value.start <= frame < value.end)
        frame_to_window[frame] = (window, frame - window.start)
    vertices = {
        method: torch.full((len(frames), 778, 3), float("nan"))
        for method in METHODS
    }
    fit_residual: dict[str, list[float]] = {"hawor": [], "dynhamr_full": []}
    for window in windows:
        positions = [index for index, frame in enumerate(frames) if window.start <= frame < window.end]
        if not positions:
            continue
        local = [frames[index] - window.start for index in positions]
        index = torch.as_tensor(local, dtype=torch.long)
        with torch.no_grad():
            gt_geometry = endecoder.mano_forward(
                **load_mano_params(window.sample["mano_params_c"], torch.device("cpu"))
            )
        vertices["gt"][positions] = transform_camera_sequence_to_world(
            gt_geometry["verts"][0, index, side], window.camera_to_world[index]
        )
        for method in ("ours_regression", "ours_interpolation"):
            params, valid = window.params[method]
            mesh_c0 = mano_vertices_from_params(endecoder, params, valid, local, side)
            vertices[method][positions] = transform_points(mesh_c0, window.camera_to_world[0])

        direct_joints_w, direct_vertices_w = _load_direct_frontend(
            window.baseline_row, window.camera_to_world
        )
        if window.hmp_path is not None:
            for method, cache_key in (("dynhamr_slerp", "slerp"), ("dynhamr_hmp", "hmp")):
                vertices[method][positions] = dyn_vertices_world(
                    window.hmp_path, cache_key, endecoder, local, side, window.camera_to_world
                )
        else:
            vertices["dynhamr_slerp"][positions] = direct_vertices_w[index, side]
            vertices["dynhamr_hmp"][positions] = direct_vertices_w[index, side]

        ours_params, _ = window.params["ours_regression"]
        for method in ("hawor", "dynhamr_full"):
            if method == "dynhamr_full" and window.full_path is None:
                vertices[method][positions] = direct_vertices_w[index, side]
                continue
            target = window.joints_c0[method]
            valid = torch.isfinite(target).flatten(2).all(-1)
            fitted, residual = fit_meshes_to_joints(
                target, ours_params, valid, local, side, endecoder, args.fit_steps
            )
            vertices[method][positions] = transform_points(fitted, window.camera_to_world[0])
            if np.isfinite(residual):
                fit_residual[method].append(residual)

    metrics: dict[str, dict[str, float] | None] = {"gt": None}
    for method in METHODS:
        if method != "gt":
            metrics[method] = _full_metrics(trajectories[method], trajectories["gt"], side)
    gt_for_view = trajectories["gt"]
    auto_elev, auto_azim = automatic_view(gt_for_view, 0, source_length, side)
    layer = (endecoder.mano_layer_left, endecoder.mano_layer_right)[side]
    return FullSequenceData(
        seq=args.seq,
        source_length=source_length,
        side=side,
        frames=frames,
        faces=layer.th_faces.detach().cpu().numpy(),
        trajectories_w=trajectories,
        vertices_w=vertices,
        metrics_mm=metrics,
        fit_residual_mm={
            key: float(np.mean(value)) if value else float("nan")
            for key, value in fit_residual.items()
        },
        target_ranges=target_ranges,
        auto_elev=auto_elev,
        auto_azim=auto_azim,
    )


def _plot_runs(ax: Any, value: np.ndarray, **kwargs: Any) -> None:
    finite = np.isfinite(value).all(axis=-1)
    padded = np.pad(finite.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.nonzero(changes == 1)[0]
    ends = np.nonzero(changes == -1)[0]
    for start, end in zip(starts, ends):
        if end - start > 1:
            run = value[start:end]
            ax.plot(run[:, 0], run[:, 1], run[:, 2], **kwargs)


def _is_target_frame(data: FullSequenceData, frame: int) -> bool:
    return any(
        side == data.side and start <= frame < end
        for start, end, side in data.target_ranges
    )


def render(data: FullSequenceData, args: argparse.Namespace) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    elev = data.auto_elev if args.elev is None else args.elev
    azim = data.auto_azim if args.azim is None else args.azim
    all_vertices = torch.cat([data.vertices_w[key] for key in METHODS], dim=0)
    all_trajectories = torch.cat(
        [data.trajectories_w[key][:, data.side, 0] for key in METHODS], dim=0
    )
    center, half = panel_bounds(all_vertices, all_trajectories)
    fig = plt.figure(
        figsize=(args.figure_width, args.figure_height), dpi=args.dpi, facecolor="white"
    )
    grid = fig.add_gridspec(
        2, 4, left=0.018, right=0.988, bottom=0.055, top=0.925,
        wspace=0.025, hspace=0.075,
    )
    for panel_index, method in enumerate(METHODS):
        ax = fig.add_subplot(grid[panel_index // 4, panel_index % 4], projection="3d")
        trajectory = data.trajectories_w[method][:, data.side, 0].numpy()
        base = COLORS[method]
        _plot_runs(
            ax, trajectory, color=np.clip(base * 0.52, 0, 1), linewidth=2.2, alpha=0.9
        )
        # The protocol mask is shared by every method. Draw target trajectory
        # portions in red so infill remains visible even when sparse meshes
        # overlap or a method has no valid prediction for an unsupported gap.
        for target_start, target_end, target_side in data.target_ranges:
            if target_side != data.side:
                continue
            _plot_runs(
                ax,
                trajectory[target_start:target_end],
                color="#e84d55",
                linewidth=4.0,
                alpha=0.98,
                zorder=20,
            )
        floor_z = center[2] - half * 0.94
        floor = np.array([
            [center[0] - half * 0.88, center[1] - half * 0.88, floor_z],
            [center[0] + half * 0.88, center[1] - half * 0.88, floor_z],
            [center[0] + half * 0.88, center[1] + half * 0.88, floor_z],
            [center[0] - half * 0.88, center[1] + half * 0.88, floor_z],
        ])
        ax.add_collection3d(Poly3DCollection(
            [floor], facecolor="#d8d8d8", edgecolor="#b7b7b7", alpha=0.48
        ))
        for frame, mesh in zip(data.frames, data.vertices_w[method]):
            value = mesh.numpy()
            if not np.isfinite(value).all():
                continue
            fraction = frame / max(data.source_length - 1, 1)
            is_target = _is_target_frame(data, frame)
            if is_target:
                # Strong method colour marks an infilled target pose. Time is
                # still encoded by the pale-to-dark ramp inside this group.
                early = 0.46 * np.ones(3) + 0.54 * base
                late = 0.48 * base
            else:
                # Directly visible poses stay crisp and opaque, but deliberately
                # low-saturation so they cannot be mistaken for infill.
                early = 0.84 * np.ones(3) + 0.16 * base
                late = 0.66 * np.ones(3) + 0.34 * base
            color = np.clip((1.0 - fraction) * early + fraction * late, 0, 1)
            ax.add_collection3d(Poly3DCollection(
                value[data.faces], facecolor=(*color, 1.0), edgecolor="none",
                linewidth=0.0, antialiased=True,
            ))
            if is_target:
                wrist = trajectory[frame]
                if np.isfinite(wrist).all():
                    ax.scatter(
                        [wrist[0]], [wrist[1]], [wrist[2]],
                        marker="D", s=26, color="#e84d55",
                        edgecolors="white", linewidths=0.7,
                        depthshade=False, zorder=30,
                    )
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_proj_type("ortho")
        ax.set_facecolor("#f1f1f1")
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
            axis.pane.set_edgecolor((1, 1, 1, 0))
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        if method == "gt":
            metric_text = "reference · native MANO"
        else:
            metric = data.metrics_mm[method]
            assert metric is not None
            metric_text = (
                f"full support: C0 {metric['absolute']:.0f} | wrist {metric['wrist']:.0f} | "
                f"RR {metric['root_relative']:.0f} mm"
            )
        ax.set_title(
            f"{LABELS[method]}\n{metric_text}", fontsize=10.5, pad=2,
            weight="bold" if method == "ours_regression" else "normal",
        )
        ax.text2D(
            0.04, 0.025, "LIGHT = VISIBLE   ·   SATURATED + RED = INFILL",
            transform=ax.transAxes, fontsize=8.2, color="#555555", weight="bold",
        )

    info = fig.add_subplot(grid[1, 3])
    info.axis("off")
    hand = ("left", "right")[data.side]
    info.text(0.03, 0.94, "Complete source sequence", fontsize=18, weight="bold", va="top")
    info.text(
        0.03, 0.82,
        f"seq_{data.seq} · {data.source_length} frames · {hand} hand\n"
        f"{len(data.frames)} identical sampled frames in every panel\n"
        "One world coordinate system, view, and scale.\n"
        "No method-specific recentering or zoom.",
        fontsize=11, va="top", linespacing=1.3, color="#333333",
    )
    timeline_x, timeline_y, timeline_w, timeline_h = 0.03, 0.625, 0.91, 0.035
    info.add_patch(Rectangle(
        (timeline_x, timeline_y), timeline_w, timeline_h,
        transform=info.transAxes, facecolor="#76a9dc", edgecolor="#4b73a0",
        linewidth=0.8,
    ))
    for start, end in [
        (start, end)
        for start, end, side_index in data.target_ranges
        if side_index == data.side
    ]:
        info.add_patch(Rectangle(
            (timeline_x + timeline_w * start / data.source_length, timeline_y),
            timeline_w * (end - start) / data.source_length,
            timeline_h,
            transform=info.transAxes, facecolor="#e84d55", edgecolor="none",
        ))
    info.text(timeline_x, timeline_y - 0.030, "0", transform=info.transAxes,
              fontsize=8.0, color="#555555", va="top")
    info.text(timeline_x + timeline_w, timeline_y - 0.030, str(data.source_length),
              transform=info.transAxes, fontsize=8.0, color="#555555", va="top", ha="right")
    info.text(
        timeline_x + timeline_w * 0.5, timeline_y - 0.030,
        "BLUE = DIRECTLY VISIBLE    ·    RED = INFILL",
        transform=info.transAxes, fontsize=8.2, color="#555555",
        va="top", ha="center", weight="bold",
    )
    info.text(
        0.03, 0.52,
        "Sampled source frames\n" + ", ".join(str(value) for value in data.frames),
        fontsize=10.5, va="top", linespacing=1.45, family="monospace", wrap=True,
    )
    side_ranges = [(start, end) for start, end, side_index in data.target_ranges if side_index == data.side]
    info.text(
        0.03, 0.34,
        "Missing intervals for this hand\n" + (
            ", ".join(f"{start}:{end}" for start, end in side_ranges) if side_ranges else "none"
        ),
        fontsize=10.5, va="top", linespacing=1.45, family="monospace",
    )
    info.text(
        0.03, 0.20,
        "Visual-only joint→MANO fit residual\n"
        f"HaWoR: {data.fit_residual_mm['hawor']:.1f} mm\n"
        f"Dyn-HaMR full: {data.fit_residual_mm['dynhamr_full']:.1f} mm",
        fontsize=10.5, va="top", linespacing=1.45, color="#6a3f78",
    )
    info.text(
        0.03, 0.01,
        f"View: elev {elev:.1f}°, azim {azim:.1f}°\n"
        "Use --elev / --azim to rotate all panels together.",
        fontsize=10.5, va="bottom", color="#555555", style="italic",
    )
    fig.suptitle(
        f"ARCTIC full world-space trajectory · seq_{data.seq} · frames 0:{data.source_length}",
        fontsize=22, weight="bold", y=0.976,
    )
    fig.text(
        0.5, 0.018,
        "Sparse meshes are sampled at the same source times; full curves use every available prediction frame.",
        ha="center", fontsize=10, color="#555555",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"seq_{data.seq}_full_{data.source_length}f_{hand}_trajectory_methods"
    if args.suffix:
        stem += f"_{args.suffix}"
    png = args.output_dir / f"{stem}.png"
    pdf = args.output_dir / f"{stem}.pdf"
    if "png" in args.formats:
        fig.savefig(png, dpi=args.dpi, facecolor="white")
    if "pdf" in args.formats:
        fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    metadata = {
        "schema": "arctic_full_sequence_trajectory_figure_v1",
        "seq": data.seq,
        "source_length": data.source_length,
        "side": hand,
        "sampled_source_frames": data.frames,
        "target_ranges": data.target_ranges,
        "bounds": "shared_across_all_methods",
        "view": {"elev": elev, "azim": azim},
        "metrics_full_support_mm": data.metrics_mm,
        "visual_fit_residual_mm": data.fit_residual_mm,
        "visual_status_encoding": {
            "direct_visible": "light low-saturation mesh and method-colour trajectory",
            "infill_target": "saturated mesh, red trajectory overlay, red wrist diamond",
        },
        "experiment_root": str(args.experiment_root),
        "comparison": str(args.comparison),
    }
    png.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if "png" in args.formats:
        print(f"[full-sequence] PNG: {png}", flush=True)
    if "pdf" in args.formats:
        print(f"[full-sequence] PDF: {pdf}", flush=True)
    return png, pdf


def main() -> None:
    args = parse_args()
    render(load_data(args), args)


if __name__ == "__main__":
    main()
