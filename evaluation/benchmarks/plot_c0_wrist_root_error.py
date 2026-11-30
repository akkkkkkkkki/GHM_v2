from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.c0_rollout_metrics import (  # noqa: E402
    batch_extrinsics,
    camera_points_to_c0,
    camera_pose_to_c0,
    predicted_camera_pose_to_c0,
    prediction_rollout_features,
    rollout_c0_geometry,
    world_points_to_camera,
)
from script.eval_metrics.model_metrics import (  # noqa: E402
    load_mano_params,
    load_pt,
    maybe_squeeze_batch,
    to_tensor,
    valid_hand_mask,
)


HAND_NAMES = ("left", "right")
HAND_COLORS = ("#0072B2", "#D55E00")


def _summary(values: np.ndarray) -> dict[str, float | int | None]:
    valid_indices = np.flatnonzero(np.isfinite(values))
    if valid_indices.size == 0:
        return {
            "valid_frames": 0,
            "mean_mm": None,
            "median_mm": None,
            "p95_mm": None,
            "max_mm": None,
            "max_frame": None,
        }
    valid_values = values[valid_indices]
    local_max_index = int(np.argmax(valid_values))
    return {
        "valid_frames": int(valid_indices.size),
        "mean_mm": float(np.mean(valid_values)),
        "median_mm": float(np.median(valid_values)),
        "p95_mm": float(np.percentile(valid_values, 95)),
        "max_mm": float(valid_values[local_max_index]),
        "max_frame": int(valid_indices[local_max_index]),
    }


def _resolve_data_dir(seq_dir: Path, prediction_name: str) -> Path:
    data_dir = seq_dir / ".work" / prediction_name
    required = (data_dir / "sample.pt", data_dir / "predict_output.pt")
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing reconstruction cache files: {missing}")
    return data_dir


def compute_wrist_errors(
    data_dir: Path,
    device: torch.device,
    mano_assets_root: str,
    anchor_source: str,
) -> dict[str, Any]:
    sample_path = data_dir / "sample.pt"
    prediction_path = data_dir / "predict_output.pt"
    sample = load_pt(sample_path)
    prediction = load_pt(prediction_path)

    if not isinstance(sample.get("mano_params_c"), dict):
        raise KeyError(f"Sample has no camera MANO ground truth: {sample_path}")
    if not isinstance(sample.get("mano_params_w"), dict):
        raise KeyError(f"Sample has no world MANO ground truth: {sample_path}")
    if "T_w2c_raw" not in sample:
        raise KeyError(f"Sample has no T_w2c_raw: {sample_path}")

    endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root).to(device).eval()
    params_c = load_mano_params(sample["mano_params_c"], device)
    t_w2c_raw = batch_extrinsics(sample["T_w2c_raw"], device)
    camera_gt_global_orient_c0, camera_gt_transl_c0 = camera_pose_to_c0(
        endecoder,
        params_c,
        t_w2c_raw,
    )

    features, feature_sources = prediction_rollout_features(
        prediction,
        params_c,
        device,
        anchor_source,
    )
    if anchor_source == "pred":
        _, _, direct_transl_c0 = predicted_camera_pose_to_c0(
            endecoder,
            prediction,
            device,
            t_w2c_raw,
        )
        first_translation_c0 = direct_transl_c0[:, 0]
        translation_anchor = "prediction.pred_mano_params_c frame 0"
    else:
        first_translation_c0 = camera_gt_transl_c0[:, 0]
        translation_anchor = "sample.mano_params_c frame 0"

    pred_geom_w = rollout_c0_geometry(
        endecoder,
        features,
        first_translation_c0,
        t_w2c_raw,
    )
    with torch.no_grad():
        gt_geom_c = endecoder.mano_forward(**params_c)

    bbx_all = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)
    length = min(
        int(sample.get("length", pred_geom_w["joints"].shape[1])),
        pred_geom_w["joints"].shape[1],
        gt_geom_c["joints"].shape[1],
        t_w2c_raw.shape[1],
        bbx_all.shape[0],
    )
    pred_joints_c = world_points_to_camera(
        pred_geom_w["joints"][:, :length],
        t_w2c_raw[:, :length],
    )
    pred_joints_c0 = camera_points_to_c0(
        pred_joints_c,
        t_w2c_raw[:, :length],
    )[0]
    gt_joints_c0 = camera_points_to_c0(
        gt_geom_c["joints"][:, :length],
        t_w2c_raw[:, :length],
    )[0]

    eval_observation_mask = valid_hand_mask(sample, bbx_all[:length], length)
    sample_mask = sample.get("mask", {})
    hand_mask_value = sample_mask.get("hand_valid_mask")
    if hand_mask_value is None:
        hand_mask = torch.ones((length, 2), dtype=torch.bool)
    else:
        hand_mask = maybe_squeeze_batch(to_tensor(hand_mask_value), 2)[:length].bool()
        if hand_mask.shape != (length, 2):
            raise ValueError(
                f"Expected hand_valid_mask shape {(length, 2)}, got {tuple(hand_mask.shape)}"
            )
    finite_mask = (
        torch.isfinite(pred_joints_c0[..., 0, :]).all(dim=-1)
        & torch.isfinite(gt_joints_c0[..., 0, :]).all(dim=-1)
    ).detach().cpu()
    valid_mask = hand_mask.bool() & finite_mask
    wrist_error_mm = (
        torch.linalg.norm(
            pred_joints_c0[..., 0, :] - gt_joints_c0[..., 0, :],
            dim=-1,
        )
        * 1000.0
    ).detach().cpu()
    wrist_error_mm = wrist_error_mm.masked_fill(~valid_mask, float("nan")).numpy()
    valid_mask_np = valid_mask.numpy()
    observation_mask_np = eval_observation_mask.numpy()

    summaries = {
        hand_name: _summary(wrist_error_mm[:, hand_idx])
        for hand_idx, hand_name in enumerate(HAND_NAMES)
    }
    return {
        "sample_path": str(sample_path),
        "prediction_path": str(prediction_path),
        "frames": length,
        "anchor_source": anchor_source,
        "anchor_frames": {"left": 0, "right": 0},
        "translation_anchor": translation_anchor,
        "orientation_source": feature_sources["orientation"],
        "coordinate_frame": "fixed first raw camera C0",
        "metric": "physical MANO joint-0 (wrist/root) 3D L2 error",
        "unit": "mm",
        "errors_mm": wrist_error_mm,
        "valid_mask": valid_mask_np,
        "observation_mask": observation_mask_np,
        "summary": summaries,
    }


def save_csv(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = result["errors_mm"]
    valid = result["valid_mask"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame",
                "left_valid",
                "left_visual_observed",
                "left_wrist_error_mm",
                "right_valid",
                "right_visual_observed",
                "right_wrist_error_mm",
            ]
        )
        for frame_idx in range(result["frames"]):
            writer.writerow(
                [
                    frame_idx,
                    int(valid[frame_idx, 0]),
                    int(result["observation_mask"][frame_idx, 0]),
                    f"{errors[frame_idx, 0]:.6f}" if valid[frame_idx, 0] else "",
                    int(valid[frame_idx, 1]),
                    int(result["observation_mask"][frame_idx, 1]),
                    f"{errors[frame_idx, 1]:.6f}" if valid[frame_idx, 1] else "",
                ]
            )


def save_json(path: Path, result: dict[str, Any]) -> None:
    payload = {
        key: value
        for key, value in result.items()
        if key not in {"errors_mm", "valid_mask", "observation_mask"}
    }
    payload["per_frame"] = [
        {
            "frame": frame_idx,
            **{
                f"{hand_name}_valid": bool(result["valid_mask"][frame_idx, hand_idx])
                for hand_idx, hand_name in enumerate(HAND_NAMES)
            },
            **{
                f"{hand_name}_visual_observed": bool(
                    result["observation_mask"][frame_idx, hand_idx]
                )
                for hand_idx, hand_name in enumerate(HAND_NAMES)
            },
            **{
                f"{hand_name}_wrist_error_mm": (
                    float(result["errors_mm"][frame_idx, hand_idx])
                    if result["valid_mask"][frame_idx, hand_idx]
                    else None
                )
                for hand_idx, hand_name in enumerate(HAND_NAMES)
            },
        }
        for frame_idx in range(result["frames"])
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def save_plot(path: Path, result: dict[str, Any]) -> None:
    frames = np.arange(result["frames"])
    errors = result["errors_mm"]
    fig, ax = plt.subplots(figsize=(13, 5.8))
    for hand_idx, (hand_name, color) in enumerate(zip(HAND_NAMES, HAND_COLORS)):
        summary = result["summary"][hand_name]
        label = (
            f"{hand_name.capitalize()} "
            f"(mean {summary['mean_mm']:.1f}, max {summary['max_mm']:.1f} mm)"
        )
        ax.plot(
            frames,
            errors[:, hand_idx],
            color=color,
            linewidth=1.8,
            label=label,
        )
        missing_observation = (
            result["valid_mask"][:, hand_idx]
            & ~result["observation_mask"][:, hand_idx]
        )
        if bool(missing_observation.any()):
            ax.scatter(
                frames[missing_observation],
                errors[missing_observation, hand_idx],
                color=color,
                marker="x",
                linewidth=1.5,
                s=40,
                zorder=4,
            )
        max_frame = summary["max_frame"]
        if max_frame is not None:
            ax.scatter(
                [max_frame],
                [errors[max_frame, hand_idx]],
                color=color,
                edgecolor="white",
                linewidth=0.8,
                s=44,
                zorder=3,
            )
            ax.annotate(
                f"f{max_frame}: {errors[max_frame, hand_idx]:.1f}",
                (max_frame, errors[max_frame, hand_idx]),
                xytext=(5, 7),
                textcoords="offset points",
                color=color,
                fontsize=8,
            )

    ax.set_title("C0 rollout physical wrist/root error per frame")
    ax.set_xlabel("Frame")
    ax.set_ylabel("3D wrist/root L2 error (mm)")
    ax.set_xlim(0, max(result["frames"] - 1, 1))
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True)
    ax.text(
        0.995,
        0.02,
        f"anchor: {result['anchor_source']} frame 0 | x: no visual/bbox observation",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot per-frame physical wrist/root error for a cached C0 rollout."
    )
    parser.add_argument("--seq-dir", type=Path, required=True)
    parser.add_argument("--prediction-name", default="reconstruction")
    parser.add_argument("--anchor-source", choices=("pred", "gt"), default="pred")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--out-csv", type=Path)
    parser.add_argument("--out-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seq_dir = args.seq_dir.expanduser().resolve()
    data_dir = _resolve_data_dir(seq_dir, args.prediction_name)
    result = compute_wrist_errors(
        data_dir,
        torch.device(args.device),
        args.mano_assets_root,
        args.anchor_source,
    )

    out_plot = args.out or seq_dir / "c0_wrist_root_error_per_frame.png"
    out_csv = args.out_csv or out_plot.with_suffix(".csv")
    out_json = args.out_json or out_plot.with_suffix(".json")
    save_plot(out_plot, result)
    save_csv(out_csv, result)
    save_json(out_json, result)

    for hand_name in HAND_NAMES:
        summary = result["summary"][hand_name]
        print(
            f"{hand_name}: valid={summary['valid_frames']}, "
            f"mean={summary['mean_mm']:.3f} mm, "
            f"median={summary['median_mm']:.3f} mm, "
            f"p95={summary['p95_mm']:.3f} mm, "
            f"max={summary['max_mm']:.3f} mm @ frame {summary['max_frame']}"
        )
    print(f"Plot: {out_plot}")
    print(f"CSV: {out_csv}")
    print(f"JSON: {out_json}")


if __name__ == "__main__":
    main()
