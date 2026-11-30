from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.hot3d_top_error_frames import (  # noqa: E402
    DEFAULT_IMAGE_ROOT,
    HAND_NAMES,
    image_path_for_frame,
    project_points,
    torch_load,
)

SKELETON = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


METRIC_LABELS = {
    "mpjpe_abs_mm": "MPJPE abs",
    "mpjpe_root_mm": "MPJPE root",
    "pa_mpjpe_mm": "PA-MPJPE",
    "mpvpe_abs_mm": "MPVPE abs",
    "mpvpe_root_mm": "MPVPE root",
    "transl_l2_mm": "Transl. L2",
    "root_l2_mm": "Root L2",
}


def metric_slug(metric: str) -> str:
    return metric.removesuffix("_mm").replace("_", "-")


def rows_from_report(report_path: Path, selection: str, top_n: int, metric: str) -> list[dict[str, Any]]:
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    if "per_frame" in payload:
        rows = payload["per_frame"]
        if selection in HAND_NAMES:
            rows = [row for row in rows if row.get("hand") == selection]
        elif selection != "overall":
            raise ValueError(f"Unsupported selection: {selection}")
        rows = [row for row in rows if row.get(metric) is not None]
        rows = sorted(rows, key=lambda row: float(row[metric]), reverse=True)
    else:
        if metric != "mpjpe_abs_mm":
            raise KeyError(f"{report_path} does not contain per_frame rows; rerun hot3d_top_error_frames.py first.")
        if selection == "overall":
            rows = payload["top50_by_mpjpe_abs"]
        elif selection in HAND_NAMES:
            rows = payload["top20_by_hand"][selection]
        else:
            raise ValueError(f"Unsupported selection: {selection}")
    return rows[:top_n]


def data_dir_for_row(eval_root: Path, row: dict[str, Any]) -> Path:
    return eval_root / f"seq_{row['seq']}" / ".work" / "regression_direct"


def case_geometry(
    row: dict[str, Any],
    eval_root: Path,
    endecoder: MANOEnDecoder,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    data_dir = data_dir_for_row(eval_root, row)
    sample = torch_load(data_dir / "sample.pt")
    prediction = torch_load(data_dir / "predict_output.pt")
    frame_idx = int(row["frame_idx"])
    hand_idx = HAND_NAMES.index(row["hand"])

    gt_params = {
        "hand_pose": sample["mano_params_c"]["pose"][frame_idx : frame_idx + 1].unsqueeze(0),
        "betas": sample["mano_params_c"]["shape"][frame_idx : frame_idx + 1].unsqueeze(0),
        "global_orient": sample["mano_params_c"]["global_orient"][frame_idx : frame_idx + 1].unsqueeze(0),
        "transl": sample["mano_params_c"]["transl"][frame_idx : frame_idx + 1].unsqueeze(0),
    }
    with torch.no_grad():
        gt_geom = endecoder.mano_forward(**gt_params)
    gt_joints = gt_geom["joints"][0, 0, hand_idx].detach().cpu().float().numpy()
    pred_joints = prediction["pred_geom_c"]["joints"][frame_idx, hand_idx].detach().cpu().float().numpy()
    meta = sample.get("meta", {})
    case_meta = {
        "seq": row["seq"],
        "frame_idx": frame_idx,
        "raw_frame_id": row.get("raw_frame_id"),
        "timestamp_ns": row.get("timestamp_ns"),
        "hand": row["hand"],
        "sample_path": str(data_dir / "sample.pt"),
        "prediction_path": str(data_dir / "predict_output.pt"),
        "metrics": {
            "mpjpe_abs_mm": row.get("mpjpe_abs_mm"),
            "mpjpe_root_mm": row.get("mpjpe_root_mm"),
            "pa_mpjpe_mm": row.get("pa_mpjpe_mm"),
            "mpvpe_abs_mm": row.get("mpvpe_abs_mm"),
            "mpvpe_root_mm": row.get("mpvpe_root_mm"),
            "transl_l2_mm": row.get("transl_l2_mm"),
            "root_l2_mm": row.get("root_l2_mm"),
        },
        "sequence_id": meta.get("sequence_id") if isinstance(meta, dict) else None,
    }
    return case_meta, gt_joints, pred_joints


def line_strips(points: np.ndarray) -> list[np.ndarray]:
    return [points[[a, b]] for a, b in SKELETON]


def error_strips(gt: np.ndarray, pred: np.ndarray) -> list[np.ndarray]:
    return [np.stack([gt[index], pred[index]], axis=0) for index in range(gt.shape[0])]


def root_aligned(points: np.ndarray, offset: np.ndarray) -> np.ndarray:
    return points - points[:1] + offset[None]


def make_overlay_image(case: dict[str, Any], gt: np.ndarray, pred: np.ndarray, image_root: Path) -> np.ndarray | None:
    from PIL import Image, ImageDraw, ImageFont

    sample = torch_load(Path(case["sample_path"]))
    frame_idx = int(case["frame_idx"])
    hand_idx = HAND_NAMES.index(case["hand"])
    image_path = image_path_for_frame(sample, image_root, frame_idx)
    if not image_path.is_file():
        return None

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    intrinsics = sample["K_fullimg"].float()
    gt_uv = project_points(torch.from_numpy(gt), intrinsics).numpy()
    pred_uv = project_points(torch.from_numpy(pred), intrinsics).numpy()
    cx, cy, size = [float(x) for x in sample["bbx_xys"][frame_idx, hand_idx].tolist()]
    half = 0.5 * size
    bbox = [cx - half, cy - half, cx + half, cy + half]

    finite_points: list[tuple[float, float]] = []
    for uv in (gt_uv, pred_uv):
        for x, y in uv:
            if np.isfinite(x) and np.isfinite(y):
                finite_points.append((float(x), float(y)))
    xs = [bbox[0], bbox[2]] + [x for x, _ in finite_points if -width <= x <= 2 * width]
    ys = [bbox[1], bbox[3]] + [y for _, y in finite_points if -height <= y <= 2 * height]
    margin = max(50.0, 0.35 * size)
    x1, x2 = max(0.0, min(xs) - margin), min(float(width), max(xs) + margin)
    y1, y2 = max(0.0, min(ys) - margin), min(float(height), max(ys) + margin)
    max_side = 760.0
    if (x2 - x1) > max_side or (y2 - y1) > max_side:
        side = min(max_side, max(size * 2.2, 360.0))
        x1, x2 = max(0.0, cx - side / 2), min(float(width), cx + side / 2)
        y1, y2 = max(0.0, cy - side / 2), min(float(height), cy + side / 2)

    crop = image.crop((int(x1), int(y1), int(x2), int(y2)))
    draw = ImageDraw.Draw(crop)

    def shifted(point: Any) -> tuple[float, float]:
        return float(point[0]) - x1, float(point[1]) - y1

    bbox_shifted = [bbox[0] - x1, bbox[1] - y1, bbox[2] - x1, bbox[3] - y1]
    draw.rectangle(bbox_shifted, outline=(40, 160, 255), width=3)
    for color, uv in (((40, 220, 80), gt_uv), ((255, 50, 80), pred_uv)):
        for a, b in SKELETON:
            xa, ya = shifted(uv[a])
            xb, yb = shifted(uv[b])
            if (
                -50 <= xa <= crop.size[0] + 50
                and -50 <= ya <= crop.size[1] + 50
                and -50 <= xb <= crop.size[0] + 50
                and -50 <= yb <= crop.size[1] + 50
            ):
                draw.line((xa, ya, xb, yb), fill=color, width=3)
        for joint_idx, point in enumerate(uv):
            x, y = shifted(point)
            if -8 <= x <= crop.size[0] + 8 and -8 <= y <= crop.size[1] + 8:
                radius = 6 if joint_idx == 0 else 4
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(0, 0, 0))

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except OSError:
        font = None
        small = None
    metrics = case["metrics"]
    title = (
        f"seq {case['seq']} frame {case['frame_idx']} {case['hand']}  "
        f"abs {metrics['mpjpe_abs_mm']:.1f} root {metrics['mpjpe_root_mm']:.1f} "
        f"pa {metrics['pa_mpjpe_mm']:.1f} mm"
    )
    text_bbox = draw.textbbox((0, 0), title, font=font)
    draw.rectangle((0, 0, min(crop.size[0], text_bbox[2] + 12), 54), fill=(0, 0, 0))
    draw.text((6, 5), title, fill=(255, 255, 255), font=font)
    draw.text((6, 31), "green=GT  red=Ours pred  blue=bbox", fill=(230, 230, 230), font=small)
    return np.asarray(crop)


def markdown_for_case(index: int, case: dict[str, Any]) -> str:
    metrics = case["metrics"]
    return "\n".join(
        [
            f"### Case {index}: seq {case['seq']} frame {case['frame_idx']} {case['hand']}",
            "",
            f"- raw_frame_id: `{case.get('raw_frame_id')}`",
            f"- sequence_id: `{case.get('sequence_id')}`",
            f"- MPJPE abs: `{metrics.get('mpjpe_abs_mm'):.2f} mm`",
            f"- MPJPE root: `{metrics.get('mpjpe_root_mm'):.2f} mm`",
            f"- PA-MPJPE: `{metrics.get('pa_mpjpe_mm'):.2f} mm`",
            f"- Transl. L2: `{metrics.get('transl_l2_mm'):.2f} mm`",
            "",
            "Color: green = GT, red = Ours pred, yellow = per-joint error vectors.",
            "`camera_space` is absolute camera coordinates. `root_aligned` subtracts each hand's wrist/root.",
        ]
    )


def write_rerun(
    out_path: Path,
    cases: list[tuple[dict[str, Any], np.ndarray, np.ndarray]],
    overlay_dir: Path | None,
    image_root: Path,
) -> None:
    try:
        import rerun as rr  # type: ignore
    except ImportError:
        import rerun_sdk as rr  # type: ignore

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rr.init("hot3d_ours_top_error_3d")
    rr.save(str(out_path))
    try:
        rr.log("world", rr.ViewCoordinates.RDF, static=True)
    except Exception:
        pass

    axes = [
        np.asarray([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]], dtype=np.float32),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.15, 0.0]], dtype=np.float32),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.15]], dtype=np.float32),
    ]
    rr.log("world/axes/x_red_y_green_z_blue", rr.LineStrips3D(axes, colors=np.asarray([[255, 80, 80], [80, 255, 80], [80, 140, 255]], dtype=np.uint8)), static=True)

    for index, (case, gt, pred) in enumerate(cases, 1):
        try:
            rr.set_time_sequence("case", index)
        except Exception:
            rr.set_time("case", sequence=index)

        rr.log("case/info", rr.TextDocument(markdown_for_case(index, case), media_type="text/markdown"))

        gt_color = np.asarray([40, 220, 80], dtype=np.uint8)
        pred_color = np.asarray([255, 50, 80], dtype=np.uint8)
        err_color = np.asarray([255, 220, 60], dtype=np.uint8)

        rr.log("world/camera_space/gt/joints", rr.Points3D(gt, colors=gt_color, radii=0.006))
        rr.log("world/camera_space/gt/skeleton", rr.LineStrips3D(line_strips(gt), colors=gt_color, radii=0.0025))
        rr.log("world/camera_space/pred/joints", rr.Points3D(pred, colors=pred_color, radii=0.006))
        rr.log("world/camera_space/pred/skeleton", rr.LineStrips3D(line_strips(pred), colors=pred_color, radii=0.0025))
        rr.log("world/camera_space/error_vectors", rr.LineStrips3D(error_strips(gt, pred), colors=err_color, radii=0.0015))

        offset = np.asarray([0.30, 0.0, 0.0], dtype=np.float32)
        gt_root = root_aligned(gt, offset)
        pred_root = root_aligned(pred, offset)
        rr.log("world/root_aligned/gt/joints", rr.Points3D(gt_root, colors=gt_color, radii=0.006))
        rr.log("world/root_aligned/gt/skeleton", rr.LineStrips3D(line_strips(gt_root), colors=gt_color, radii=0.0025))
        rr.log("world/root_aligned/pred/joints", rr.Points3D(pred_root, colors=pred_color, radii=0.006))
        rr.log("world/root_aligned/pred/skeleton", rr.LineStrips3D(line_strips(pred_root), colors=pred_color, radii=0.0025))
        rr.log("world/root_aligned/error_vectors", rr.LineStrips3D(error_strips(gt_root, pred_root), colors=err_color, radii=0.0015))

        overlay = make_overlay_image(case, gt, pred, image_root)
        if overlay is not None:
            rr.log("overlay/2d", rr.Image(overlay))
        elif overlay_dir is not None:
            pattern = f"top*seq{case['seq']}_f{int(case['frame_idx']):03d}*"
            candidates = sorted(overlay_dir.glob(pattern))
            if candidates:
                from PIL import Image

                image = np.asarray(Image.open(candidates[0]).convert("RGB"))
                rr.log("overlay/2d", rr.Image(image))


def add_skeleton_trace(fig: Any, row: int, col: int, points: np.ndarray, name: str, color: str, showlegend: bool) -> None:
    import plotly.graph_objects as go

    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    for a, b in SKELETON:
        xs.extend([float(points[a, 0]), float(points[b, 0]), None])
        ys.extend([float(points[a, 1]), float(points[b, 1]), None])
        zs.extend([float(points[a, 2]), float(points[b, 2]), None])
    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines",
            name=name,
            line=dict(color=color, width=5),
            showlegend=showlegend,
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            mode="markers",
            name=f"{name} joints",
            marker=dict(color=color, size=3),
            showlegend=False,
        ),
        row=row,
        col=col,
    )


def write_plotly_html(
    out_path: Path,
    cases: list[tuple[dict[str, Any], np.ndarray, np.ndarray]],
    *,
    root_align: bool,
) -> None:
    from plotly.subplots import make_subplots

    cols = 4
    rows = int(np.ceil(len(cases) / cols))
    titles = [
        f"{i}. s{case['seq']} f{case['frame_idx']} {case['hand']}<br>"
        f"abs {case['metrics']['mpjpe_abs_mm']:.1f} root {case['metrics']['mpjpe_root_mm']:.1f} "
        f"pa {case['metrics'].get('pa_mpjpe_mm', 0.0):.1f}"
        for i, (case, _gt, _pred) in enumerate(cases, 1)
    ]
    fig = make_subplots(rows=rows, cols=cols, specs=[[{"type": "scene"} for _ in range(cols)] for _ in range(rows)], subplot_titles=titles)
    for index, (_case, gt, pred) in enumerate(cases):
        row = index // cols + 1
        col = index % cols + 1
        if root_align:
            offset = np.zeros(3, dtype=np.float32)
            gt_plot = root_aligned(gt, offset)
            pred_plot = root_aligned(pred, offset)
        else:
            gt_plot = gt
            pred_plot = pred
        add_skeleton_trace(fig, row, col, gt_plot, "GT", "rgb(40,220,80)", showlegend=index == 0)
        add_skeleton_trace(fig, row, col, pred_plot, "Ours pred", "rgb(255,50,80)", showlegend=index == 0)
    fig.update_layout(
        title="HOT3D Ours Top Error 3D Skeletons" + (" (root-aligned)" if root_align else " (camera-space)"),
        height=max(360, 320 * rows),
        width=1450,
        margin=dict(l=10, r=10, t=80, b=10),
    )
    scene_updates = dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z")
    for i in range(1, len(cases) + 1):
        fig.update_layout(**{f"scene{i if i > 1 else ''}": scene_updates})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs="cdn")


def set_axes_equal(ax: Any, gt: np.ndarray, pred: np.ndarray) -> None:
    points = np.concatenate([gt, pred], axis=0)
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = (mins + maxs) * 0.5
    radius = max(float((maxs - mins).max()) * 0.55, 0.04)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def draw_mpl_skeleton(ax: Any, points: np.ndarray, color: str, label: str | None = None) -> None:
    for index, (a, b) in enumerate(SKELETON):
        ax.plot(
            [points[a, 0], points[b, 0]],
            [points[a, 1], points[b, 1]],
            [points[a, 2], points[b, 2]],
            color=color,
            linewidth=1.8,
            label=label if index == 0 else None,
        )
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], color=color, s=8)


def write_matplotlib_contact_sheet(
    out_path: Path,
    cases: list[tuple[dict[str, Any], np.ndarray, np.ndarray]],
    *,
    root_align: bool,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 4
    rows = int(np.ceil(len(cases) / cols))
    fig = plt.figure(figsize=(4.2 * cols, 3.8 * rows), dpi=160)
    for index, (case, gt, pred) in enumerate(cases, 1):
        ax = fig.add_subplot(rows, cols, index, projection="3d")
        if root_align:
            gt_plot = root_aligned(gt, np.zeros(3, dtype=np.float32))
            pred_plot = root_aligned(pred, np.zeros(3, dtype=np.float32))
        else:
            gt_plot = gt
            pred_plot = pred
        draw_mpl_skeleton(ax, gt_plot, "#28dc50", "GT")
        draw_mpl_skeleton(ax, pred_plot, "#ff3250", "Ours")
        for joint_idx in range(gt_plot.shape[0]):
            ax.plot(
                [gt_plot[joint_idx, 0], pred_plot[joint_idx, 0]],
                [gt_plot[joint_idx, 1], pred_plot[joint_idx, 1]],
                [gt_plot[joint_idx, 2], pred_plot[joint_idx, 2]],
                color="#e0b000",
                linewidth=0.6,
                alpha=0.7,
            )
        set_axes_equal(ax, gt_plot, pred_plot)
        ax.set_title(
            f"{index}. s{case['seq']} f{case['frame_idx']} {case['hand']}\n"
            f"abs {case['metrics']['mpjpe_abs_mm']:.1f} root {case['metrics']['mpjpe_root_mm']:.1f} "
            f"pa {case['metrics'].get('pa_mpjpe_mm', 0.0):.1f}",
            fontsize=8,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.view_init(elev=22, azim=-65)
        if index == 1:
            ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export HOT3D top-error frames as interactive 3D Rerun/Plotly visualizations.")
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--frame-errors-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--selection", choices=["overall", "left", "right"], default="right")
    parser.add_argument("--metric", choices=sorted(METRIC_LABELS), default="mpjpe_abs_mm")
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--overlay-dir", type=Path)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_rows = rows_from_report(args.frame_errors_json, args.selection, args.top_n, args.metric)
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).cpu().eval()
    cases = [case_geometry(row, args.eval_root.resolve(), endecoder) for row in selected_rows]

    prefix = f"top{args.top_n}_{args.selection}_{metric_slug(args.metric)}"
    rrd_path = out_dir / f"{prefix}_3d.rrd"
    write_rerun(rrd_path, cases, args.overlay_dir, args.image_root)
    write_plotly_html(out_dir / f"{prefix}_camera_space_3d.html", cases, root_align=False)
    write_plotly_html(out_dir / f"{prefix}_root_aligned_3d.html", cases, root_align=True)
    write_matplotlib_contact_sheet(out_dir / f"{prefix}_camera_space_3d.png", cases, root_align=False)
    write_matplotlib_contact_sheet(out_dir / f"{prefix}_root_aligned_3d.png", cases, root_align=True)

    metadata = {
        "selection": args.selection,
        "metric": args.metric,
        "metric_label": METRIC_LABELS[args.metric],
        "top_n": args.top_n,
        "eval_root": str(args.eval_root.resolve()),
        "frame_errors_json": str(args.frame_errors_json.resolve()),
        "rrd": str(rrd_path),
        "plotly_camera_space": str(out_dir / f"{prefix}_camera_space_3d.html"),
        "plotly_root_aligned": str(out_dir / f"{prefix}_root_aligned_3d.html"),
        "png_camera_space": str(out_dir / f"{prefix}_camera_space_3d.png"),
        "png_root_aligned": str(out_dir / f"{prefix}_root_aligned_3d.png"),
        "cases": [case for case, _gt, _pred in cases],
    }
    (out_dir / f"{prefix}_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {rrd_path}")
    print(f"wrote {out_dir / f'{prefix}_camera_space_3d.html'}")
    print(f"wrote {out_dir / f'{prefix}_root_aligned_3d.html'}")
    print(f"wrote {out_dir / f'{prefix}_camera_space_3d.png'}")
    print(f"wrote {out_dir / f'{prefix}_root_aligned_3d.png'}")
    print(f"wrote {out_dir / f'{prefix}_metadata.json'}")


if __name__ == "__main__":
    main()
