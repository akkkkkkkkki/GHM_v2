#!/usr/bin/env python3
"""Render a HaWoR-Fig.3-style static ARCTIC infill comparison.

Each method is shown from one fixed world-space view.  Sparse MANO meshes are
laid along the complete selected clip, making the whole motion readable in a
single image.  GT, Ours, interpolation, Dyn SLERP and Dyn HMP use native MANO
parameters.  HaWoR and Dyn-HaMR full are explicitly labelled as visual MANO
fits because their frozen evaluation caches retain only MANO21 joints.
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

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.cam_metrics import (  # noqa: E402
    MANO21_TIP_JOINT_IDS,
    MANO21_TIP_VERTEX_IDS,
)
from script.eval_metrics.eval_arctic_regression_infill_metrics import (  # noqa: E402
    build_case_protocol,
    gt_joints_c0,
    prediction_directory,
    prediction_params,
)
from script.eval_metrics.model_metrics import load_mano_params  # noqa: E402
from script.eval_metrics.reconstruction_infill import (  # noqa: E402
    load_pt,
    resolve_image_paths,
)
from script.eval_metrics.visualize_arctic_allgap_comparison import (  # noqa: E402
    CaseData,
    gap_error,
    latest_comparison,
    load_case,
    read_json,
    resolve_sources,
)
from script.eval_metrics.visualize_arctic_regression_world_mesh import (  # noqa: E402
    parse_gap,
)


METHODS = (
    "gt",
    "ours_regression",
    "ours_interpolation",
    "hawor",
    "dynhamr_slerp",
    "dynhamr_hmp",
    "dynhamr_full",
)
LABELS = {
    "gt": "Ground Truth",
    "ours_regression": "Ours regression",
    "ours_interpolation": "Interpolation",
    "hawor": "HaWoR",
    "dynhamr_slerp": "Dyn SLERP",
    "dynhamr_hmp": "Dyn HMP",
    "dynhamr_full": "Dyn-HaMR full",
}
SOURCES = {
    "gt": "native MANO",
    "ours_regression": "native MANO",
    "ours_interpolation": "native MANO",
    "hawor": "MANO fit to cached joints",
    "dynhamr_slerp": "native MANO",
    "dynhamr_hmp": "native MANO",
    "dynhamr_full": "MANO fit to cached joints",
}
COLORS = {
    "gt": np.array([0.10, 0.72, 0.39]),
    "ours_regression": np.array([0.10, 0.63, 0.86]),
    "ours_interpolation": np.array([0.96, 0.58, 0.16]),
    "hawor": np.array([0.61, 0.37, 0.80]),
    "dynhamr_slerp": np.array([0.46, 0.55, 0.66]),
    "dynhamr_hmp": np.array([0.88, 0.38, 0.57]),
    "dynhamr_full": np.array([0.13, 0.68, 0.63]),
}


@dataclass
class FigureData:
    case: CaseData
    row: dict[str, Any]
    segment: dict[str, Any]
    frames: list[int]
    clip_start: int
    clip_end: int
    side: int
    image_paths: list[str]
    faces: np.ndarray
    vertices_w: dict[str, torch.Tensor]
    joints_w: dict[str, torch.Tensor]
    mpjpe_mm: dict[str, float | None]
    component_metrics_mm: dict[str, dict[str, float]]
    fit_residual_mm: dict[str, float]
    auto_elev: float
    auto_azim: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gap", required=True, type=parse_gap)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT / "assets/mano_v1_2")
    parser.add_argument("--scope", choices=("gap", "window"), default="gap")
    parser.add_argument("--context", type=int, default=8)
    parser.add_argument("--poses", type=int, default=7)
    parser.add_argument("--fit-steps", type=int, default=300)
    parser.add_argument("--elev", type=float)
    parser.add_argument("--azim", type=float)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--figure-width", type=float, default=20.0)
    parser.add_argument("--figure-height", type=float, default=12.0)
    parser.add_argument(
        "--suffix",
        default="",
        help="Optional filename suffix, for example large.",
    )
    parser.add_argument(
        "--formats",
        default="png,pdf",
        help="Comma-separated output formats: png,pdf (use png under tight quota).",
    )
    args = parser.parse_args()
    args.comparison = (args.comparison or latest_comparison()).expanduser().resolve()
    if args.output_dir is None:
        args.output_dir = args.comparison.parent / "visualizations/trajectory_figures"
    args.output_dir = args.output_dir.expanduser().resolve()
    args.mano_assets_root = args.mano_assets_root.expanduser().resolve()
    if (
        args.context < 0 or args.poses < 3 or args.fit_steps <= 0
        or args.dpi <= 0 or args.figure_width <= 0 or args.figure_height <= 0
    ):
        parser.error(
            "context >= 0 and poses/fit-steps/dpi/figure-width/figure-height > 0 are required"
        )
    if args.suffix and not args.suffix.replace("-", "").replace("_", "").isalnum():
        parser.error("--suffix may contain only letters, digits, hyphens, and underscores")
    args.formats = tuple(value.strip() for value in args.formats.split(",") if value.strip())
    if not args.formats or any(value not in {"png", "pdf"} for value in args.formats):
        parser.error("--formats must contain png and/or pdf")
    return args


def transform_points(value: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    """Apply one 4x4 transform to (...,3) points."""
    return torch.einsum("ij,...j->...i", transform[:3, :3], value) + transform[:3, 3]


def transform_camera_sequence_to_world(
    value: torch.Tensor, camera_to_world: torch.Tensor
) -> torch.Tensor:
    return (
        torch.einsum("fij,f...j->f...i", camera_to_world[:, :3, :3], value)
        + camera_to_world[:, :3, 3].reshape(len(value), *([1] * (value.ndim - 2)), 3)
    )


def select_frames(
    length: int,
    segment: dict[str, Any],
    scope: str,
    context: int,
    count: int,
) -> tuple[int, int, list[int]]:
    start, end = int(segment["start"]), int(segment["end_exclusive"])
    if scope == "window":
        clip_start, clip_end = 0, length
    else:
        clip_start, clip_end = max(0, start - context), min(length, end + context)
    base = np.linspace(clip_start, clip_end - 1, count).round().astype(np.int64)
    # Preserve both clip ends and observed anchors, and reserve roughly one
    # third of the pose budget for evenly distributed target frames.  This
    # keeps a full-window figure informative about the actual infill interval.
    target_sample_count = min(max(3, (count + 2) // 3), max(1, end - start))
    target_samples = np.linspace(
        start, end - 1, target_sample_count
    ).round().astype(np.int64).tolist()
    mandatory = [
        value for value in (
            clip_start, clip_end - 1,
            segment.get("left_observation"), *target_samples,
            segment.get("right_observation"),
        )
        if value is not None and clip_start <= int(value) < clip_end
    ]
    candidates = sorted(set(base.tolist() + [int(value) for value in mandatory]))
    if len(candidates) > count:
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
    return clip_start, clip_end, candidates


def mano_vertices_from_params(
    endecoder: MANOEnDecoder,
    params: dict[str, torch.Tensor],
    valid: torch.Tensor,
    frames: list[int],
    side: int,
) -> torch.Tensor:
    index = torch.as_tensor(frames, dtype=torch.long)
    layer = (endecoder.mano_layer_left, endecoder.mano_layer_right)[side]
    pose = torch.cat(
        (params["global_orient_c0"][index, side], params["hand_pose"][index, side]),
        dim=-1,
    )
    with torch.no_grad():
        output = layer(pose, params["betas"][index, side])
    vertices = output.verts + params["transl_c0"][index, side, None]
    vertices[~valid[index, side]] = float("nan")
    return vertices.cpu()


def dyn_vertices_world(
    path: Path,
    method: str,
    endecoder: MANOEnDecoder,
    frames: list[int],
    side: int,
    camera_to_world: torch.Tensor,
) -> torch.Tensor:
    with np.load(path) as values:
        orient = torch.from_numpy(values[f"{method}_global_orient"][frames, side]).float()
        pose = torch.from_numpy(values[f"{method}_hand_pose"][frames, side]).float()
        betas = torch.from_numpy(values[f"{method}_betas"][frames, side]).float()
        transl = torch.from_numpy(values[f"{method}_transl_c"][frames, side]).float()
        valid = torch.from_numpy(values[f"{method}_valid"][frames, side].astype(bool))
    layer = (endecoder.mano_layer_left, endecoder.mano_layer_right)[side]
    with torch.no_grad():
        output = layer(torch.cat((orient, pose), dim=-1), betas)
    camera_vertices = output.verts + transl[:, None]
    world = transform_camera_sequence_to_world(
        camera_vertices, camera_to_world[torch.as_tensor(frames)]
    )
    world[~valid] = float("nan")
    return world.cpu()


def differentiable_canonical_joints(
    joints: torch.Tensor, vertices: torch.Tensor
) -> torch.Tensor:
    canonical = joints.clone()
    canonical[..., list(MANO21_TIP_JOINT_IDS), :] = vertices[
        ..., list(MANO21_TIP_VERTEX_IDS), :
    ]
    return canonical


def fit_meshes_to_joints(
    target: torch.Tensor,
    init_params: dict[str, torch.Tensor],
    valid: torch.Tensor,
    frames: list[int],
    side: int,
    endecoder: MANOEnDecoder,
    steps: int,
) -> tuple[torch.Tensor, float]:
    """Fit MANO only for visualization; evaluation continues to use cached joints."""
    index = torch.as_tensor(frames, dtype=torch.long)
    selected_valid = valid[index, side] & torch.isfinite(target[index, side]).flatten(1).all(-1)
    output_vertices = torch.full((len(frames), 778, 3), float("nan"))
    if not bool(selected_valid.any()):
        return output_vertices, float("nan")
    positions = selected_valid.nonzero(as_tuple=False).flatten()
    source_frames = index[positions]
    target_joints = target[source_frames, side].detach().float()
    layer = (endecoder.mano_layer_left, endecoder.mano_layer_right)[side]
    orient = init_params["global_orient_c0"][source_frames, side].detach().clone().requires_grad_()
    hand_pose = init_params["hand_pose"][source_frames, side].detach().clone().requires_grad_()
    betas = init_params["betas"][source_frames, side].detach().clone()
    translation = target_joints[:, 0].detach().clone().requires_grad_()
    orient_initial = orient.detach().clone()
    pose_initial = hand_pose.detach().clone()
    optimizer = torch.optim.Adam((orient, hand_pose, translation), lr=0.02)
    for _ in range(steps):
        optimizer.zero_grad()
        geometry = layer(torch.cat((orient, hand_pose), dim=-1), betas)
        vertices = geometry.verts + translation[:, None]
        joints = differentiable_canonical_joints(
            geometry.joints + translation[:, None], vertices
        )
        data_loss = torch.nn.functional.smooth_l1_loss(
            joints, target_joints, beta=0.005
        )
        regularizer = (
            2e-6 * (hand_pose - pose_initial).square().mean()
            + 2e-7 * (orient - orient_initial).square().mean()
        )
        (data_loss + regularizer).backward()
        optimizer.step()
    with torch.no_grad():
        geometry = layer(torch.cat((orient, hand_pose), dim=-1), betas)
        vertices = geometry.verts + translation[:, None]
        joints = differentiable_canonical_joints(
            geometry.joints + translation[:, None], vertices
        )
        residual = float(
            torch.linalg.vector_norm(joints - target_joints, dim=-1).mean() * 1000.0
        )
    output_vertices[positions] = vertices.detach().cpu()
    return output_vertices, residual


def automatic_view(joints_w: torch.Tensor, clip_start: int, clip_end: int, side: int) -> tuple[float, float]:
    wrists = joints_w[clip_start:clip_end, side, 0].numpy()
    wrists = wrists[np.isfinite(wrists).all(axis=-1)]
    if len(wrists) < 2:
        return 23.0, -68.0
    xy = wrists[:, :2] - wrists[:, :2].mean(axis=0)
    covariance = xy.T @ xy
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major = eigenvectors[:, int(np.argmax(eigenvalues))]
    theta = np.degrees(np.arctan2(major[1], major[0]))
    azim = float(((theta - 90.0 + 180.0) % 360.0) - 180.0)
    return 23.0, azim


def load_figure_data(args: argparse.Namespace) -> FigureData:
    sources = resolve_sources(args.comparison)
    rows = read_json(sources.manifest)["sequences"]
    case_key, segment_index = args.gap
    row = next(
        (value for value in rows if str(value["case_id"]).removeprefix("seq_") == case_key),
        None,
    )
    if row is None:
        raise KeyError(f"Unknown ARCTIC case: {case_key}")
    if not 0 <= segment_index < len(row["segments"]):
        raise IndexError(f"{row['case_id']}: gap index {segment_index} is out of range")
    segment = row["segments"][segment_index]
    side = int(segment["side_index"])
    clip_start, clip_end, frames = select_frames(
        int(row["length"]), segment, args.scope, args.context, args.poses
    )

    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).cpu().eval()
    case = load_case(sources, row, endecoder)
    pred_dir = prediction_directory(
        Path(sources.ours_report["source_run"]),
        str(row["case_id"]),
        str(sources.ours_report["prediction_name"]),
    )
    sample = load_pt(pred_dir / "sample.pt")
    prediction = load_pt(pred_dir / "predict_output.pt")
    gt_c0, gt_finite = gt_joints_c0(sample, endecoder)
    protocol, masks = build_case_protocol(sample, prediction, gt_finite=gt_finite)
    params_by_method: dict[str, tuple[dict[str, torch.Tensor], torch.Tensor]] = {}
    for name, method in (
        ("ours_regression", "regression"),
        ("ours_interpolation", "interpolation"),
    ):
        params_by_method[name] = prediction_params(
            prediction, sample, protocol, masks["all_targets"], masks["observed"], method
        )

    world_to_camera = torch.as_tensor(sample["T_w2c_raw"]).float()
    camera_to_world = torch.linalg.inv(world_to_camera)
    camera0_to_world = camera_to_world[0]
    frame_index = torch.as_tensor(frames, dtype=torch.long)
    with torch.no_grad():
        gt_geometry = endecoder.mano_forward(
            **load_mano_params(sample["mano_params_c"], torch.device("cpu"))
        )
    vertices_w: dict[str, torch.Tensor] = {
        "gt": transform_camera_sequence_to_world(
            gt_geometry["verts"][0, frame_index, side], camera_to_world[frame_index]
        )
    }
    for method in ("ours_regression", "ours_interpolation"):
        params, valid = params_by_method[method]
        vertices_c0 = mano_vertices_from_params(
            endecoder, params, valid, frames, side
        )
        vertices_w[method] = transform_points(vertices_c0, camera0_to_world)

    hmp_path = sources.hmp_root / f"seq_{row['seq']}.npz"
    vertices_w["dynhamr_slerp"] = dyn_vertices_world(
        hmp_path, "slerp", endecoder, frames, side, camera_to_world
    )
    vertices_w["dynhamr_hmp"] = dyn_vertices_world(
        hmp_path, "hmp", endecoder, frames, side, camera_to_world
    )

    ours_params, _ours_valid = params_by_method["ours_regression"]
    fit_residual_mm: dict[str, float] = {}
    for method in ("hawor", "dynhamr_full"):
        target = case.predictions[method]
        valid = torch.isfinite(target).flatten(2).all(-1)
        fitted_c0, residual = fit_meshes_to_joints(
            target, ours_params, valid, frames, side, endecoder, args.fit_steps
        )
        vertices_w[method] = transform_points(fitted_c0, camera0_to_world)
        fit_residual_mm[method] = residual
        print(f"[trajectory-figure] {method} mesh-fit residual={residual:.2f} mm", flush=True)

    joints_w = {
        "gt": transform_points(case.gt, camera0_to_world),
        **{
            method: transform_points(value, camera0_to_world)
            for method, value in case.predictions.items()
        },
    }
    mpjpe = {
        "gt": None,
        **{
            method: gap_error(value, case.gt, segment)[0]
            for method, value in case.predictions.items()
        },
    }
    component_metrics: dict[str, dict[str, float]] = {}
    start, end = int(segment["start"]), int(segment["end_exclusive"])
    truth = case.gt[start:end, side]
    for method, prediction_joints in case.predictions.items():
        estimate = prediction_joints[start:end, side]
        finite = (
            torch.isfinite(estimate).flatten(1).all(-1)
            & torch.isfinite(truth).flatten(1).all(-1)
        )
        estimate_valid, truth_valid = estimate[finite], truth[finite]
        component_metrics[method] = {
            "absolute": float(
                torch.linalg.vector_norm(estimate_valid - truth_valid, dim=-1).mean()
                * 1000.0
            ),
            "wrist": float(
                torch.linalg.vector_norm(
                    estimate_valid[:, 0] - truth_valid[:, 0], dim=-1
                ).mean()
                * 1000.0
            ),
            "root_relative": float(
                torch.linalg.vector_norm(
                    (estimate_valid - estimate_valid[:, :1])
                    - (truth_valid - truth_valid[:, :1]),
                    dim=-1,
                ).mean()
                * 1000.0
            ),
        }
    layer = (endecoder.mano_layer_left, endecoder.mano_layer_right)[side]
    auto_elev, auto_azim = automatic_view(joints_w["gt"], clip_start, clip_end, side)
    return FigureData(
        case=case,
        row=row,
        segment=segment,
        frames=frames,
        clip_start=clip_start,
        clip_end=clip_end,
        side=side,
        image_paths=resolve_image_paths(sample, int(row["length"])),
        faces=layer.th_faces.detach().cpu().numpy(),
        vertices_w=vertices_w,
        joints_w=joints_w,
        mpjpe_mm=mpjpe,
        component_metrics_mm=component_metrics,
        fit_residual_mm=fit_residual_mm,
        auto_elev=auto_elev,
        auto_azim=auto_azim,
    )


def panel_bounds(vertices: torch.Tensor, trajectory: torch.Tensor) -> tuple[np.ndarray, float]:
    arrays = [vertices.reshape(-1, 3).numpy(), trajectory.reshape(-1, 3).numpy()]
    points = np.concatenate(arrays)
    points = points[np.isfinite(points).all(axis=-1)]
    low, high = np.percentile(points, [0.5, 99.5], axis=0)
    center = (low + high) * 0.5
    half = max(float(np.max(high - low)) * 0.58, 0.14)
    return center, half


def render(data: FigureData, args: argparse.Namespace) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    elev = data.auto_elev if args.elev is None else args.elev
    azim = data.auto_azim if args.azim is None else args.azim
    fig = plt.figure(
        figsize=(args.figure_width, args.figure_height),
        dpi=args.dpi,
        facecolor="white",
    )
    outer = fig.add_gridspec(
        3, 4, height_ratios=(0.34, 1.0, 1.0),
        left=0.018, right=0.985, bottom=0.045, top=0.925,
        wspace=0.03, hspace=0.10,
    )
    input_grid = outer[0, :].subgridspec(1, len(data.frames), wspace=0.018)
    target_start = int(data.segment["start"])
    target_end = int(data.segment["end_exclusive"])
    shared_vertices = torch.cat([data.vertices_w[key] for key in METHODS], dim=0)
    shared_trajectories = torch.cat([
        data.joints_w[key][data.clip_start:data.clip_end, data.side, 0]
        for key in METHODS
    ], dim=0)
    shared_center, shared_half = panel_bounds(
        shared_vertices, shared_trajectories
    )
    for position, frame in enumerate(data.frames):
        ax = fig.add_subplot(input_grid[0, position])
        image_bgr = cv2.imread(data.image_paths[frame], cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(data.image_paths[frame])
        ax.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        is_target = target_start <= frame < target_end
        border = "#e84d55" if is_target else "#3f83d5"
        ax.add_patch(Rectangle(
            (0, 0), 1, 1, transform=ax.transAxes, fill=False,
            edgecolor=border, linewidth=4,
        ))
        ax.set_title(f"frame {frame}", fontsize=9, color=border, pad=3, weight="bold")
        ax.axis("off")

    for panel_index, method in enumerate(METHODS):
        row = 1 + panel_index // 4
        column = panel_index % 4
        ax = fig.add_subplot(outer[row, column], projection="3d")
        vertices = data.vertices_w[method]
        trajectory = data.joints_w[method][
            data.clip_start:data.clip_end, data.side, 0
        ]
        center, half = shared_center, shared_half
        base = COLORS[method]
        line = trajectory.numpy()
        finite_line = np.isfinite(line).all(axis=-1)
        ax.plot(
            line[finite_line, 0], line[finite_line, 1], line[finite_line, 2],
            color=np.clip(base * 0.55, 0, 1), linewidth=2.3, alpha=0.92,
        )
        floor_z = center[2] - half * 0.94
        x0, x1 = center[0] - half * 0.88, center[0] + half * 0.88
        y0, y1 = center[1] - half * 0.88, center[1] + half * 0.88
        floor = np.array([
            [x0, y0, floor_z], [x1, y0, floor_z],
            [x1, y1, floor_z], [x0, y1, floor_z],
        ])
        ax.add_collection3d(Poly3DCollection(
            [floor], facecolor="#d8d8d8", edgecolor="#b7b7b7", alpha=0.55,
        ))
        if finite_line.any():
            ax.plot(
                line[finite_line, 0], line[finite_line, 1],
                np.full(int(finite_line.sum()), floor_z + 0.001),
                color="#777777", linewidth=1.2, alpha=0.34,
            )
        for pose_index, (frame, mesh) in enumerate(zip(data.frames, vertices)):
            value = mesh.numpy()
            if not np.isfinite(value).all():
                continue
            fraction = pose_index / max(len(data.frames) - 1, 1)
            # Deliberately strong sequential ramp: early poses are pale and
            # late poses are dark.  Fully opaque, edgeless surfaces stay crisp
            # where meshes overlap.
            early = 0.68 * np.ones(3) + 0.32 * base
            late = 0.62 * base
            color = np.clip((1.0 - fraction) * early + fraction * late, 0, 1)
            ax.add_collection3d(Poly3DCollection(
                value[data.faces], facecolor=(*color, 1.0),
                edgecolor="none", linewidth=0.0, antialiased=True,
            ))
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
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        if method == "gt":
            metric = f"reference\n{SOURCES[method]}"
        else:
            values = data.component_metrics_mm[method]
            metric = (
                f"C0 {values['absolute']:.0f} | wrist {values['wrist']:.0f} | "
                f"RR {values['root_relative']:.0f} mm\n{SOURCES[method]}"
            )
        ax.set_title(
            f"{LABELS[method]}\n{metric}",
            fontsize=9.2, color="#171717", pad=1, linespacing=1.05,
            weight="bold" if method == "ours_regression" else "normal",
        )
        ax.text2D(
            0.04, 0.025, "PALE = EARLY   →   DARK = LATE",
            transform=ax.transAxes, fontsize=7.5, color="#555555", weight="bold",
        )

    info_ax = fig.add_subplot(outer[2, 3])
    info_ax.axis("off")
    info_ax.text(0.03, 0.93, "How to read", fontsize=16, weight="bold", va="top")
    info_ax.text(
        0.03, 0.82,
        "One fixed world-space direction for every method.\n"
        "Shared world limits and scale across panels.\n"
        "Meshes progress from light to saturated.\n"
        "Red input borders are missing target frames;\n"
        "blue borders are detected context frames.",
        fontsize=11, va="top", linespacing=1.45, color="#333333",
    )
    info_ax.text(
        0.03, 0.56,
        f"View: elev {elev:.1f}°, azim {azim:.1f}°\n"
        f"Shown: {data.clip_start}:{data.clip_end} ({args.scope})\n"
        f"Target: {target_start}:{target_end}\n"
        f"Hand: {('left', 'right')[data.side]}",
        fontsize=11, va="top", linespacing=1.45, family="monospace",
    )
    fit_text = "\n".join(
        f"{LABELS[key]} fit residual: {value:.1f} mm"
        for key, value in data.fit_residual_mm.items()
    )
    info_ax.text(
        0.03, 0.31,
        "Visual-only joint→MANO fitting\n" + fit_text,
        fontsize=10, va="top", linespacing=1.45, color="#6a3f78",
    )
    info_ax.text(
        0.03, 0.08,
        "Use --elev / --azim to rotate the shared view.",
        fontsize=10, va="bottom", color="#555555", style="italic",
    )

    fig.suptitle(
        f"ARCTIC world-space infill trajectory  ·  {data.row['case_id']}  ·  gap {target_start}:{target_end}",
        fontsize=19, weight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.015,
        "Static trajectory layout inspired by HaWoR Fig. 3; quantitative scores use original cached joints, never fitted meshes.",
        ha="center", fontsize=9, color="#555555",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"{data.row['case_id']}_gap{args.gap[1]:03d}_"
        f"{target_start}_{target_end}_{args.scope}_trajectory_methods"
    )
    if args.suffix:
        stem += f"_{args.suffix}"
    png_path = args.output_dir / f"{stem}.png"
    pdf_path = args.output_dir / f"{stem}.pdf"
    if "png" in args.formats:
        fig.savefig(png_path, dpi=args.dpi, facecolor="white")
    if "pdf" in args.formats:
        fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    metadata = {
        "schema": "arctic_infill_trajectory_figure_v1",
        "figure_png": str(png_path.resolve()) if "png" in args.formats else None,
        "figure_pdf": str(pdf_path.resolve()) if "pdf" in args.formats else None,
        "comparison": str(args.comparison),
        "case_id": data.row["case_id"],
        "segment_index": args.gap[1],
        "segment": data.segment,
        "scope": args.scope,
        "clip": [data.clip_start, data.clip_end],
        "sampled_frames": data.frames,
        "figure_inches": [args.figure_width, args.figure_height],
        "dpi": args.dpi,
        "view": {"elev": elev, "azim": azim, "automatic": args.elev is None and args.azim is None},
        "mesh_sources": SOURCES,
        "bounds": "shared_across_all_methods",
        "gap_mpjpe_mm": data.mpjpe_mm,
        "gap_component_metrics_mm": data.component_metrics_mm,
        "visual_fit_residual_mm": data.fit_residual_mm,
        "note": "HaWoR and Dyn-HaMR full mesh fits are visualization only; metrics use cached joints.",
    }
    png_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if "png" in args.formats:
        print(f"[trajectory-figure] PNG: {png_path}", flush=True)
    if "pdf" in args.formats:
        print(f"[trajectory-figure] PDF: {pdf_path}", flush=True)
    return png_path, pdf_path


def main() -> None:
    args = parse_args()
    render(load_figure_data(args), args)


if __name__ == "__main__":
    main()
