#!/usr/bin/env python3
"""Visualize GT/detector bbox and pred_cam scale diagnostics for HOT3D clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image


HAND_NAMES = ("left", "right")
HAND_COLORS = ("#2ca02c", "#1f77b4")
GT_COLOR = "#2ca02c"
DETECTOR_COLOR = "#ff7f0e"


def as_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def draw_square(ax, xys: np.ndarray, color: str, linestyle: str, label: str) -> None:
    x, y, size = (float(v) for v in xys)
    if not np.isfinite([x, y, size]).all() or size <= 0:
        return
    ax.add_patch(
        Rectangle(
            (x - size / 2, y - size / 2),
            size,
            size,
            fill=False,
            edgecolor=color,
            linewidth=2.0,
            linestyle=linestyle,
            label=label,
        )
    )


def gt_pred_cam_s(sample: dict) -> np.ndarray:
    transl = as_numpy(sample["mano_params_c"]["transl"])
    bbox = as_numpy(sample["bbx_xys"])
    intrinsics = as_numpy(sample["K_fullimg"])
    focal = float(intrinsics[0, 0])
    return 2.0 * focal / (transl[..., 2] * bbox[..., 2] + 1e-9)


def load_training_gt_aug_attrs(path: Path) -> dict:
    with h5py.File(path, "r") as handle:
        return {key: value.item() if isinstance(value, np.generic) else value for key, value in handle.attrs.items()}


def valid_bbox_ratio(gt_sample: dict, detector_sample: dict) -> tuple[np.ndarray, np.ndarray]:
    gt_bbox = as_numpy(gt_sample["bbx_xys"])
    det_bbox = as_numpy(detector_sample["bbx_xys"])
    gt_mask = as_numpy(gt_sample["mask"]["has_bbx_mask"]).astype(bool)
    det_mask = as_numpy(detector_sample["mask"]["has_bbx_mask"]).astype(bool)
    valid = gt_mask & det_mask & (gt_bbox[..., 2] > 0) & (det_bbox[..., 2] > 0)
    ratio = np.full(valid.shape, np.nan, dtype=np.float32)
    ratio[valid] = gt_bbox[..., 2][valid] / det_bbox[..., 2][valid]
    return ratio, valid


def add_image_strip(
    figure,
    grid,
    source_h5: Path,
    gt_bbox: np.ndarray,
    detector_bbox: np.ndarray,
    frames: list[int],
) -> None:
    with h5py.File(source_h5, "r") as handle:
        image_paths = handle["meta/img_paths"][:]
    for column, frame in enumerate(frames):
        path_value = image_paths[frame]
        image_path = Path(path_value.decode() if isinstance(path_value, bytes) else str(path_value))
        ax = figure.add_subplot(grid[0, column])
        ax.imshow(Image.open(image_path).convert("RGB"))
        for hand_idx, hand_name in enumerate(HAND_NAMES):
            draw_square(
                ax,
                gt_bbox[frame, hand_idx],
                GT_COLOR,
                "-",
                "GT bbox" if hand_idx == 0 else "_nolegend_",
            )
            draw_square(
                ax,
                detector_bbox[frame, hand_idx],
                DETECTOR_COLOR,
                "--",
                "detector bbox" if hand_idx == 0 else "_nolegend_",
            )
        ax.set_title(f"frame {frame}")
        ax.axis("off")
        if column == 0:
            ax.legend(loc="lower left", fontsize=8)


def plot_sequence(
    *,
    seq: int,
    run_root: Path,
    frontend_root: Path,
    output_dir: Path,
    training_attrs: dict,
) -> dict:
    seq_root = run_root / "hot3d" / "test" / f"seq_{seq}"
    gt_sample = torch.load(seq_root / "inputs" / "gt" / "sample.pt", map_location="cpu", weights_only=False)
    detector_sample = torch.load(
        seq_root / "inputs" / "detector" / "sample.pt", map_location="cpu", weights_only=False
    )
    prediction = torch.load(
        seq_root / "predictions" / "ours_gt" / "predict_output.pt",
        map_location="cpu",
        weights_only=False,
    )
    frontend_seq = frontend_root / "hot3d" / "test" / f"seq_{seq}"
    hamer_metadata = json.loads(
        (frontend_seq / "hamer_gt_rescale_1p3333333.json").read_text()
    )

    gt_bbox = as_numpy(gt_sample["bbx_xys"])
    detector_bbox = as_numpy(detector_sample["bbx_xys"])
    ratio, ratio_valid = valid_bbox_ratio(gt_sample, detector_sample)
    target_s = gt_pred_cam_s(gt_sample)
    predicted_s = as_numpy(prediction["pred_cam"])[..., 0]
    hand_valid = as_numpy(gt_sample["mask"]["hand_valid_mask"]).astype(bool)
    crop_rescale = float(hamer_metadata["rescale_factor"])
    frames = [0, 50, 100, 149]

    figure = plt.figure(figsize=(18, 12), constrained_layout=True)
    grid = figure.add_gridspec(3, 4, height_ratios=(1.3, 1.0, 1.0))
    source_h5 = Path(hamer_metadata["source_h5"])
    add_image_strip(figure, grid, source_h5, gt_bbox, detector_bbox, frames)

    ax_ratio = figure.add_subplot(grid[1, :2])
    ax_crop = figure.add_subplot(grid[1, 2:])
    ax_left = figure.add_subplot(grid[2, :2])
    ax_right = figure.add_subplot(grid[2, 2:])
    frame_axis = np.arange(gt_bbox.shape[0])

    for hand_idx, (hand_name, color) in enumerate(zip(HAND_NAMES, HAND_COLORS)):
        ax_ratio.plot(frame_axis, ratio[:, hand_idx], color=color, label=hand_name, linewidth=1.4)
    ax_ratio.axhline(1.0, color="black", linewidth=0.8, alpha=0.5)
    ax_ratio.set_title("GT bbox size / detector bbox size")
    ax_ratio.set_xlabel("frame")
    ax_ratio.set_ylabel("ratio")
    ax_ratio.grid(alpha=0.2)
    ax_ratio.legend()

    for hand_idx, (hand_name, color) in enumerate(zip(HAND_NAMES, HAND_COLORS)):
        ax_crop.plot(
            frame_axis,
            gt_bbox[:, hand_idx, 2] * crop_rescale,
            color=color,
            linewidth=1.5,
            label=f"GT HaMeR crop ({hand_name})",
        )
        ax_crop.plot(
            frame_axis,
            detector_bbox[:, hand_idx, 2],
            color=color,
            linewidth=1.0,
            linestyle="--",
            alpha=0.75,
            label=f"detector HaMeR crop ({hand_name})",
        )
    ax_crop.set_title(f"Actual crop input size (GT rescale={crop_rescale:.4g}; detector rescale=1)")
    ax_crop.set_xlabel("frame")
    ax_crop.set_ylabel("full-image pixels")
    ax_crop.grid(alpha=0.2)
    ax_crop.legend(ncol=2, fontsize=8)

    for hand_idx, ax in enumerate((ax_left, ax_right)):
        valid = hand_valid[:, hand_idx] & np.isfinite(target_s[:, hand_idx])
        target = np.where(valid, target_s[:, hand_idx], np.nan)
        predicted = np.where(valid, predicted_s[:, hand_idx], np.nan)
        ax.plot(frame_axis, target, color="black", linewidth=1.7, label="gt_pred_cam_s")
        ax.plot(frame_axis, predicted, color="#d62728", linewidth=1.4, label="model pred_cam_s")
        ax.set_title(f"{HAND_NAMES[hand_idx]} camera scale")
        ax.set_xlabel("frame")
        ax.set_ylabel("s")
        ax.grid(alpha=0.2)
        ax.legend()

    figure.suptitle(
        f"HOT3D seq_{seq}: GT vs detector crop and GT-stream camera scale\n"
        "Training GT-Aug: base GT bbox × sampled scale, then HaMeR × "
        f"{float(training_attrs['hamer_rescale_factor']):.4g}; "
        f"scale∈[{float(training_attrs['gt_bbox_augmentation_scale_min']):.1f},"
        f"{float(training_attrs['gt_bbox_augmentation_scale_max']):.1f}], "
        f"p={float(training_attrs['gt_bbox_augmentation_probability']):.1f}, "
        f"center shift≤{float(training_attrs['gt_bbox_augmentation_center_shift_factor']):.2f}×size",
        fontsize=14,
    )
    output_path = output_dir / f"hot3d_seq_{seq}_bbox_cam_diagnostics.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)

    summary = {
        "seq": seq,
        "figure": str(output_path),
        "gt_hamer_rescale": crop_rescale,
        "bbox_ratio_gt_over_detector": {},
        "gt_effective_crop_over_detector": {},
        "camera_scale": {},
    }
    for hand_idx, hand_name in enumerate(HAND_NAMES):
        values = ratio[:, hand_idx][ratio_valid[:, hand_idx]]
        effective_values = values * crop_rescale
        valid = hand_valid[:, hand_idx] & np.isfinite(target_s[:, hand_idx]) & np.isfinite(predicted_s[:, hand_idx])
        summary["bbox_ratio_gt_over_detector"][hand_name] = {
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "p10": float(np.percentile(values, 10)),
            "p90": float(np.percentile(values, 90)),
        }
        summary["gt_effective_crop_over_detector"][hand_name] = {
            "median": float(np.median(effective_values)),
            "mean": float(np.mean(effective_values)),
        }
        summary["camera_scale"][hand_name] = {
            "gt_mean": float(np.mean(target_s[:, hand_idx][valid])),
            "pred_mean": float(np.mean(predicted_s[:, hand_idx][valid])),
            "bias_pred_minus_gt": float(
                np.mean(predicted_s[:, hand_idx][valid] - target_s[:, hand_idx][valid])
            ),
            "mae": float(
                np.mean(np.abs(predicted_s[:, hand_idx][valid] - target_s[:, hand_idx][valid]))
            ),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--frontend-root", type=Path, required=True)
    parser.add_argument("--training-gt-aug-sidecar", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seq", type=int, nargs="+", default=[99, 254, 346])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_attrs = load_training_gt_aug_attrs(args.training_gt_aug_sidecar)
    summaries = [
        plot_sequence(
            seq=seq,
            run_root=args.run_root,
            frontend_root=args.frontend_root,
            output_dir=args.output_dir,
            training_attrs=training_attrs,
        )
        for seq in args.seq
    ]
    report = {
        "training_gt_aug": {
            key: training_attrs[key]
            for key in (
                "gt_bbox_source_bbox_model_expansion",
                "gt_bbox_augmentation_probability",
                "gt_bbox_augmentation_scale_distribution",
                "gt_bbox_augmentation_scale_min",
                "gt_bbox_augmentation_scale_max",
                "gt_bbox_augmentation_center_shift_factor",
                "gt_bbox_augmentation_temporal_mode",
                "hamer_rescale_factor",
            )
        },
        "sequences": summaries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
