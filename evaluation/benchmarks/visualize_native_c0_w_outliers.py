#!/usr/bin/env python3
"""Visualize sequence-level native-C0 W-MPJPE outliers.

The generated dashboard is intentionally tailored to diagnosing the gap between
W-MPJPE (Sim(3) fitted on the first two valid frames) and WA-MPJPE (Sim(3)
fitted on all valid frames).  It uses cached predictions, so it does not run the
model again.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.c0_rollout_metrics import (  # noqa: E402
    batch_extrinsics,
    camera_points_to_c0,
    prediction_rollout_features,
)
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    _get_mano_endecoder,
    batch_similarity_transform_parameters,
    load_mano_params,
    to_tensor,
    valid_hand_mask,
)


HAND_INDEX = {"left": 0, "right": 1}
HAND_EDGES = tuple(
    edge
    for finger_start in (1, 5, 9, 13, 17)
    for edge in (
        (0, finger_start),
        (finger_start, finger_start + 1),
        (finger_start + 1, finger_start + 2),
        (finger_start + 2, finger_start + 3),
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-report", type=Path, required=True)
    parser.add_argument(
        "--seqs",
        nargs="*",
        help="Sequence IDs. Defaults to the five largest right-hand W outliers.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--mano-assets-root",
        type=Path,
        default=ROOT_DIR / "assets" / "mano_v1_2",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def fmt(value: Any, digits: int = 1) -> str:
    return f"{float(value):.{digits}f}" if finite(value) else "n/a"


def matching_handflow_report(native_path: Path) -> Path | None:
    suffix = "_ours_native_c0.json"
    if not native_path.name.endswith(suffix):
        return None
    candidate = native_path.with_name(
        native_path.name.removesuffix(suffix) + "_handflow_shared_yolo.json"
    )
    return candidate if candidate.is_file() else None


def row_by_seq(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["seq"]): row for row in rows}


def apply_sim3(
    points: torch.Tensor,
    scale: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
) -> torch.Tensor:
    return (
        scale[0] * torch.einsum("ij,fnj->fni", rotation[0], points.double())
        + translation[0]
    ).float()


def align_hand(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    hand_index: int,
    reference: str,
) -> tuple[torch.Tensor, np.ndarray, list[int]]:
    valid_indices = torch.nonzero(mask[:, hand_index], as_tuple=False).flatten()
    if valid_indices.numel() < 2:
        raise ValueError("W diagnostic requires at least two valid frames")
    fit_indices = valid_indices[:2] if reference == "first2" else valid_indices
    pred_fit = pred[fit_indices, hand_index].reshape(1, -1, 3)
    gt_fit = gt[fit_indices, hand_index].reshape(1, -1, 3)
    scale, rotation, translation, transform_valid = (
        batch_similarity_transform_parameters(pred_fit, gt_fit)
    )
    if not bool(transform_valid[0]):
        raise ValueError("Degenerate Sim(3) alignment")
    aligned = apply_sim3(pred[:, hand_index], scale, rotation, translation)
    per_frame = torch.full((pred.shape[0],), float("nan"))
    errors = torch.linalg.norm(aligned - gt[:, hand_index], dim=-1).mean(dim=-1) * 1000.0
    per_frame[valid_indices] = errors[valid_indices]
    return aligned, per_frame.numpy(), valid_indices.tolist()


def reconstruct_native_c0(
    row: dict[str, Any],
    device: torch.device,
    endecoder: Any,
) -> dict[str, Any]:
    sample_path = Path(str(row["sample"]))
    prediction_path = Path(str(row["prediction"]))
    sample = torch.load(sample_path, map_location="cpu", weights_only=False)
    prediction = torch.load(prediction_path, map_location="cpu", weights_only=False)
    params_c = load_mano_params(sample["mano_params_c"], device)
    t_w2c_raw = batch_extrinsics(sample["T_w2c_raw"], device)
    features, _ = prediction_rollout_features(prediction, params_c, device, "pred")
    if "transl_c0" not in features:
        raise NotImplementedError(
            "This visualizer currently requires an absolute transl_c0 prediction"
        )
    with torch.no_grad():
        pred_geom = endecoder.mano_forward(
            hand_pose=features["hand_pose"],
            betas=features["betas"],
            global_orient=features["global_orient_c0"],
            transl=features["transl_c0"],
        )
        gt_geom_c = endecoder.mano_forward(**params_c)

    bbx_all = to_tensor(sample["bbx_xys"])
    if bbx_all.ndim == 4 and bbx_all.shape[0] == 1:
        bbx_all = bbx_all[0]
    length = min(
        int(sample.get("length", pred_geom["joints"].shape[1])),
        pred_geom["joints"].shape[1],
        gt_geom_c["joints"].shape[1],
        t_w2c_raw.shape[1],
        bbx_all.shape[0],
    )
    pred_joints = pred_geom["joints"][0, :length].detach().cpu()
    pred_verts = pred_geom["verts"][0, :length].detach().cpu()
    gt_joints_c = gt_geom_c["joints"][:, :length]
    gt_verts_c = gt_geom_c["verts"][:, :length]
    gt_joints = camera_points_to_c0(gt_joints_c, t_w2c_raw[:, :length])[0]
    gt_verts = camera_points_to_c0(gt_verts_c, t_w2c_raw[:, :length])[0]
    pred_joints = canonicalize_mano21_joints(pred_joints, pred_verts)
    gt_joints = canonicalize_mano21_joints(
        gt_joints.detach().cpu(), gt_verts.detach().cpu()
    )
    mask = valid_hand_mask(sample, bbx_all[:length], length)
    return {
        "sample": sample,
        "pred": pred_joints,
        "gt": gt_joints,
        "mask": mask,
        "t_w2c_raw": t_w2c_raw[0, :length].detach().cpu(),
        "length": length,
    }


def project_c0(points: torch.Tensor, t_w2c_raw: torch.Tensor, k: torch.Tensor) -> np.ndarray:
    t_ct_from_c0 = t_w2c_raw @ torch.linalg.inv(t_w2c_raw[0])
    points_c = torch.einsum("fij,fnj->fni", t_ct_from_c0[:, :3, :3], points)
    points_c = points_c + t_ct_from_c0[:, None, :3, 3]
    z = points_c[..., 2:3]
    projected = torch.einsum("ij,fnj->fni", k.float(), points_c)
    projected = projected[..., :2] / z.clamp_min(1e-6)
    projected[~torch.isfinite(projected)] = float("nan")
    return projected.numpy()


def draw_skeleton(ax: Any, xy: np.ndarray, color: str, label: str) -> None:
    if not np.isfinite(xy).all():
        return
    for start, end in HAND_EDGES:
        ax.plot(
            [xy[start, 0], xy[end, 0]],
            [xy[start, 1], xy[end, 1]],
            color=color,
            linewidth=1.8,
            alpha=0.9,
        )
    ax.scatter(xy[:, 0], xy[:, 1], s=8, color=color, label=label, zorder=3)


def montage_axis(
    ax: Any,
    sample: dict[str, Any],
    frame: int,
    gt_xy: np.ndarray,
    pred_xy: np.ndarray,
    frame_w_error: float,
    frame_wa_error: float,
    tag: str,
) -> None:
    image = Image.open(sample["image_paths"][frame]).convert("RGB")
    ax.imshow(image)
    draw_skeleton(ax, gt_xy[frame], "#00d084", "GT")
    draw_skeleton(ax, pred_xy[frame], "#ff2f92", "W-aligned pred")
    bbox = to_tensor(sample["bbx_xys"])[frame, HAND_INDEX["right"]].cpu().numpy()
    if np.isfinite(bbox).all() and bbox[2] > 0:
        cx, cy, size = bbox
        half = size * 0.65
        ax.add_patch(
            plt.Rectangle(
                (cx - half, cy - half),
                2 * half,
                2 * half,
                fill=False,
                edgecolor="#ffd166",
                linewidth=1.5,
            )
        )
        # Crop closely enough to see the hand but retain large W projection drift.
        finite_xy = np.concatenate([gt_xy[frame], pred_xy[frame]], axis=0)
        finite_xy = finite_xy[np.isfinite(finite_xy).all(axis=1)]
        if finite_xy.size:
            x0 = min(cx - half, float(finite_xy[:, 0].min()))
            x1 = max(cx + half, float(finite_xy[:, 0].max()))
            y0 = min(cy - half, float(finite_xy[:, 1].min()))
            y1 = max(cy + half, float(finite_xy[:, 1].max()))
            width = min(max(x1 - x0, y1 - y0) * 1.18, image.width)
            center_x = np.clip((x0 + x1) / 2, width / 2, image.width - width / 2)
            center_y = np.clip((y0 + y1) / 2, width / 2, image.height - width / 2)
            ax.set_xlim(center_x - width / 2, center_x + width / 2)
            ax.set_ylim(center_y + width / 2, center_y - width / 2)
    ax.set_title(
        f"{tag}: frame {frame}\nW {fmt(frame_w_error)} mm · WA {fmt(frame_wa_error)} mm",
        fontsize=10,
    )
    ax.axis("off")


def trajectory_axis(
    ax: Any,
    gt: np.ndarray,
    pred: np.ndarray,
    valid: list[int],
    x_dim: int,
    y_dim: int,
    title: str,
) -> None:
    indices = np.asarray(valid, dtype=int)
    origin = gt[indices[0], 0].copy()
    gt_root = (gt[indices, 0] - origin) * 1000.0
    pred_root = (pred[indices, 0] - origin) * 1000.0
    ax.plot(gt_root[:, x_dim], gt_root[:, y_dim], color="#00a76f", lw=2, label="GT")
    ax.plot(
        pred_root[:, x_dim],
        pred_root[:, y_dim],
        color="#d81b60",
        lw=1.6,
        linestyle="--",
        label="Pred",
    )
    ax.scatter(gt_root[:2, x_dim], gt_root[:2, y_dim], color="#00a76f", s=42, marker="*")
    ax.scatter(pred_root[:2, x_dim], pred_root[:2, y_dim], color="#d81b60", s=42, marker="*")
    for pos in np.linspace(0, len(indices) - 1, min(6, len(indices)), dtype=int):
        ax.annotate(str(indices[pos]), (gt_root[pos, x_dim], gt_root[pos, y_dim]), fontsize=7)
    axis_names = ("X", "Y", "Z")
    ax.set_xlabel(f"{axis_names[x_dim]} from GT start (mm)")
    ax.set_ylabel(f"{axis_names[y_dim]} from GT start (mm)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=8)


def plot_sequence(
    seq: str,
    report_row: dict[str, Any],
    reconstructed: dict[str, Any],
    output_path: Path,
    handflow_row: dict[str, Any] | None,
) -> dict[str, Any]:
    hand = HAND_INDEX["right"]
    pred = reconstructed["pred"]
    gt = reconstructed["gt"]
    mask = reconstructed["mask"]
    pred_w, error_w, valid = align_hand(pred, gt, mask, hand, "first2")
    pred_wa, error_wa, _ = align_hand(pred, gt, mask, hand, "all")
    recomputed_w = float(np.nanmean(error_w))
    recomputed_wa = float(np.nanmean(error_wa))
    reported_right = report_row["per_hand"]["right"]
    for name, recomputed, reported in (
        ("W", recomputed_w, reported_right.get("w_mpjpe_mm")),
        ("WA", recomputed_wa, reported_right.get("wa_mpjpe_mm")),
    ):
        # The cached report may have been decoded on GPU while diagnostics are
        # commonly regenerated on CPU, so allow tiny MANO/Sim(3) numeric drift.
        if finite(reported) and not np.isclose(recomputed, float(reported), atol=5e-2):
            raise ValueError(
                f"seq {seq} right {name} mismatch: plot={recomputed}, report={reported}"
            )
    k = to_tensor(reconstructed["sample"]["K_fullimg"]).cpu()
    gt_xy = project_c0(gt[:, hand], reconstructed["t_w2c_raw"], k)
    pred_w_xy = project_c0(pred_w, reconstructed["t_w2c_raw"], k)

    valid_errors = np.asarray([error_w[index] for index in valid])
    peak_frame = valid[int(np.nanargmax(valid_errors))]
    frame_candidates = [valid[0], valid[1], peak_frame, valid[-1]]
    frame_tags = ["anchor 1", "anchor 2", "peak", "last"]

    fig = plt.figure(figsize=(18, 12), constrained_layout=True)
    grid = GridSpec(3, 4, figure=fig, height_ratios=(1.0, 1.0, 0.9))
    for col, (frame, tag) in enumerate(zip(frame_candidates, frame_tags, strict=True)):
        montage_axis(
            fig.add_subplot(grid[0, col]),
            reconstructed["sample"],
            frame,
            gt_xy,
            pred_w_xy,
            error_w[frame],
            error_wa[frame],
            tag,
        )

    gt_np = gt[:, hand].numpy()
    pred_w_np = pred_w.numpy()
    pred_wa_np = pred_wa.numpy()
    trajectory_axis(
        fig.add_subplot(grid[1, 0:2]),
        gt_np,
        pred_w_np,
        valid,
        0,
        2,
        "W alignment: right wrist trajectory, X–Z view",
    )
    trajectory_axis(
        fig.add_subplot(grid[1, 2:4]),
        gt_np,
        pred_wa_np,
        valid,
        0,
        2,
        "WA alignment: right wrist trajectory, X–Z view",
    )

    error_ax = fig.add_subplot(grid[2, 0:3])
    frames = np.arange(reconstructed["length"])
    error_ax.plot(frames, error_w, color="#d81b60", lw=1.8, label="W: first-2 fit")
    error_ax.plot(frames, error_wa, color="#1565c0", lw=1.5, label="WA: all-frame fit")
    error_ax.axvline(valid[0], color="#555", ls=":", lw=1)
    error_ax.axvline(valid[1], color="#555", ls=":", lw=1)
    error_ax.axvline(peak_frame, color="#d81b60", ls="--", lw=1, alpha=0.7)
    error_ax.fill_between(frames, 0, 1, where=~mask[:, hand].numpy(), color="#bbb", alpha=0.25, transform=error_ax.get_xaxis_transform(), label="invalid")
    error_ax.set_xlabel("Frame")
    error_ax.set_ylabel("Right-hand joint error (mm)")
    error_ax.set_title("Per-frame error after the two sequence-level alignments")
    error_ax.grid(alpha=0.25)
    error_ax.legend(loc="best", fontsize=8)

    summary_ax = fig.add_subplot(grid[2, 3])
    summary_ax.axis("off")
    right = report_row["per_hand"]["right"]
    left = report_row["per_hand"]["left"]
    lines = [
        f"seq {seq}",
        "",
        f"Right W   {fmt(right.get('w_mpjpe_mm'))} mm",
        f"Right WA  {fmt(right.get('wa_mpjpe_mm'))} mm",
        f"Left W    {fmt(left.get('w_mpjpe_mm'))} mm",
        f"Left WA   {fmt(left.get('wa_mpjpe_mm'))} mm",
        f"Valid R/L {right.get('valid_hand_frames', 0)}/{left.get('valid_hand_frames', 0)}",
        f"Peak frame {peak_frame}: {fmt(error_w[peak_frame])} mm",
    ]
    if handflow_row is not None:
        handflow_right = handflow_row.get("per_hand", {}).get("right", {})
        lines.extend(
            [
                "",
                f"HandFlow R-W  {fmt(handflow_right.get('native_world_w_mpjpe_mm'))} mm",
                f"HandFlow R-WA {fmt(handflow_right.get('native_world_wa_mpjpe_mm'))} mm",
            ]
        )
    summary_ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=11,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f7f7f7", "edgecolor": "#ccc"},
    )
    fig.suptitle(
        f"Native-C0 W diagnostic · seq {seq} · right hand\n"
        "Green = GT, magenta = prediction after first-two-frame Sim(3)",
        fontsize=15,
    )
    fig.savefig(output_path, dpi=145, bbox_inches="tight")
    plt.close(fig)
    return {
        "seq": seq,
        "output": output_path.name,
        "right_w": right.get("w_mpjpe_mm"),
        "right_wa": right.get("wa_mpjpe_mm"),
        "left_w": left.get("w_mpjpe_mm"),
        "peak_frame": peak_frame,
        "peak_error": float(error_w[peak_frame]),
        "recomputed_right_w": recomputed_w,
        "recomputed_right_wa": recomputed_wa,
    }


def plot_overview(
    rows: list[dict[str, Any]],
    selected: set[str],
    output_path: Path,
    handflow_rows: dict[str, dict[str, Any]],
) -> None:
    ordered = sorted(
        rows,
        key=lambda row: float(row["per_hand"]["right"].get("w_mpjpe_mm") or -1),
    )
    seqs = [str(row["seq"]) for row in ordered]
    right_w = np.asarray([row["per_hand"]["right"].get("w_mpjpe_mm") for row in ordered], float)
    right_wa = np.asarray([row["per_hand"]["right"].get("wa_mpjpe_mm") for row in ordered], float)
    left_w = np.asarray([row["per_hand"]["left"].get("w_mpjpe_mm") for row in ordered], float)
    hf_w = np.asarray(
        [
            handflow_rows.get(seq, {}).get("per_hand", {}).get("right", {}).get(
                "native_world_w_mpjpe_mm", np.nan
            )
            for seq in seqs
        ],
        float,
    )
    rank = np.arange(len(ordered))
    colors = ["#d81b60" if seq in selected else "#f5a3c3" for seq in seqs]

    fig, axes = plt.subplots(2, 1, figsize=(18, 9), constrained_layout=True)
    axes[0].bar(rank, right_w, color=colors, alpha=0.9, label="Ours right W")
    axes[0].plot(rank, left_w, color="#1565c0", marker=".", lw=1.2, label="Ours left W")
    axes[0].plot(rank, right_wa, color="#ff8f00", marker=".", lw=1.2, label="Ours right WA")
    if np.isfinite(hf_w).any():
        axes[0].plot(rank, hf_w, color="#555", ls="--", lw=1.2, label="HandFlow right W")
    axes[0].axhline(100, color="#d32f2f", ls=":", lw=1)
    axes[0].set_ylabel("Error (mm)")
    axes[0].set_title("All common70 sequences, sorted by Ours right-hand W")
    axes[0].grid(axis="y", alpha=0.2)
    axes[0].legend(ncol=4, fontsize=9)

    gap = right_w - left_w
    axes[1].bar(rank, gap, color=["#c62828" if value > 0 else "#1976d2" for value in gap])
    axes[1].axhline(0, color="#333", lw=0.8)
    axes[1].set_ylabel("Right W − Left W (mm)")
    axes[1].set_xlabel("Sequence (same order as top panel)")
    axes[1].grid(axis="y", alpha=0.2)
    tick_positions = [index for index, seq in enumerate(seqs) if seq in selected]
    axes[1].set_xticks(
        tick_positions,
        [seqs[index] for index in tick_positions],
        rotation=55,
        ha="right",
    )
    for index in tick_positions:
        axes[0].annotate(
            seqs[index],
            (index, right_w[index]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_index(
    output_dir: Path,
    native_report: Path,
    overview_name: str,
    results: list[dict[str, Any]],
) -> None:
    cards = []
    for result in results:
        cards.append(
            f"""
            <section class="card">
              <h2>seq {html.escape(result['seq'])}</h2>
              <p>Right W/WA: {fmt(result['right_w'])}/{fmt(result['right_wa'])} mm ·
                 Left W: {fmt(result['left_w'])} mm ·
                 peak frame: {result['peak_frame']} ({fmt(result['peak_error'])} mm)</p>
              <a href="{html.escape(result['output'])}"><img src="{html.escape(result['output'])}" loading="lazy"></a>
            </section>
            """
        )
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Native-C0 W outlier diagnostics</title>
  <style>
    body {{ margin: 0; padding: 28px; background: #f3f5f7; color: #17202a; font: 15px/1.5 system-ui, sans-serif; }}
    main {{ max-width: 1500px; margin: auto; }}
    .card {{ background: white; border-radius: 12px; padding: 18px; margin: 20px 0; box-shadow: 0 2px 12px #00000012; }}
    img {{ width: 100%; height: auto; border: 1px solid #e5e7eb; border-radius: 7px; }}
    code {{ overflow-wrap: anywhere; }}
  </style>
</head>
<body><main>
  <h1>Native-C0 W outlier diagnostics</h1>
  <p>W uses a Sim(3) fitted on the first two valid frames; WA fits all valid frames.
     Input: <code>{html.escape(str(native_report))}</code></p>
  <p>In each sequence panel, green is GT and magenta is the prediction after the
     first-two-frame W alignment. Gray regions in the error plot are invalid right-hand
     frames. A large magenta–blue gap isolates anchor/trajectory inconsistency.</p>
  <section class="card"><h2>common70 overview</h2><a href="{overview_name}"><img src="{overview_name}"></a></section>
  {''.join(cards)}
</main></body></html>
"""
    (output_dir / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    args = parse_args()
    native_path = args.native_report.expanduser().resolve()
    report = load_json(native_path)
    rows = report["shared_yolo"]["per_seq"]
    rows_by_seq = row_by_seq(rows)
    requested = [str(seq) for seq in args.seqs] if args.seqs else [
        str(row["seq"])
        for row in sorted(
            rows,
            key=lambda row: float(row["per_hand"]["right"].get("w_mpjpe_mm") or -1),
            reverse=True,
        )[:5]
    ]
    missing = [seq for seq in requested if seq not in rows_by_seq]
    if missing:
        raise KeyError(f"Sequences are absent from native report: {missing}")

    handflow_path = matching_handflow_report(native_path)
    handflow_rows: dict[str, dict[str, Any]] = {}
    if handflow_path is not None:
        handflow_rows = row_by_seq(load_json(handflow_path)["per_seq"])

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    endecoder = _get_mano_endecoder(args.mano_assets_root.expanduser().resolve(), device)

    overview_name = "common70_right_w_overview.png"
    plot_overview(rows, set(requested), output_dir / overview_name, handflow_rows)
    results = []
    for index, seq in enumerate(requested, start=1):
        print(f"[{index}/{len(requested)}] reconstruct seq_{seq}", flush=True)
        reconstructed = reconstruct_native_c0(rows_by_seq[seq], device, endecoder)
        output_path = output_dir / f"seq_{seq}_native_c0_w_diagnostic.png"
        results.append(
            plot_sequence(
                seq,
                rows_by_seq[seq],
                reconstructed,
                output_path,
                handflow_rows.get(seq),
            )
        )
    write_index(output_dir, native_path, overview_name, results)
    manifest = {
        "native_report": str(native_path),
        "handflow_report": str(handflow_path) if handflow_path else None,
        "sequences": results,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Dashboard: {output_dir / 'index.html'}")


if __name__ == "__main__":
    main()
