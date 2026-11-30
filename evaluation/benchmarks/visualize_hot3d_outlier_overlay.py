#!/usr/bin/env python3
"""Render HOT3D outlier clips with 2D joint overlays and an X-Z side view."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import write_browser_compatible_rgb_video
from script.eval_metrics.model_metrics import (
    _get_mano_endecoder,
    geom_from_params,
    load_mano_params,
)


EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
GT_COLORS = ((45, 210, 70), (45, 210, 70))
PRED_COLORS = ((255, 70, 70), (255, 70, 70))


def project(joints: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    z = np.maximum(joints[:, 2], 1e-8)
    return np.stack(
        [
            intrinsics[0, 0] * joints[:, 0] / z + intrinsics[0, 2],
            intrinsics[1, 1] * joints[:, 1] / z + intrinsics[1, 2],
        ],
        axis=-1,
    )


def draw_skeleton(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    *,
    thickness: int,
) -> None:
    finite = np.isfinite(points).all(axis=-1)
    rounded = np.round(points).astype(np.int32)
    for start, end in EDGES:
        if finite[start] and finite[end]:
            cv2.line(
                image,
                tuple(rounded[start]),
                tuple(rounded[end]),
                color,
                thickness,
                cv2.LINE_AA,
            )
    for point, is_finite in zip(rounded, finite):
        if is_finite:
            cv2.circle(image, tuple(point), thickness + 1, color, -1, cv2.LINE_AA)


def draw_side_view(
    panel: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    valid: np.ndarray,
) -> None:
    height, width = panel.shape[:2]
    points = np.concatenate([gt[valid], pred[valid]], axis=0)
    if points.size == 0:
        return
    x_min, x_max = np.nanpercentile(points[:, 0], [2, 98])
    z_min, z_max = np.nanpercentile(points[:, 2], [2, 98])
    x_pad = max(float(x_max - x_min) * 0.25, 0.04)
    z_pad = max(float(z_max - z_min) * 0.25, 0.04)
    x_min, x_max = float(x_min - x_pad), float(x_max + x_pad)
    z_min, z_max = float(z_min - z_pad), float(z_max + z_pad)

    def map_xz(joints: np.ndarray) -> np.ndarray:
        x = 25 + (joints[:, 0] - x_min) / max(x_max - x_min, 1e-8) * (width - 50)
        y = height - 35 - (joints[:, 2] - z_min) / max(z_max - z_min, 1e-8) * (height - 85)
        return np.stack([x, y], axis=-1)

    cv2.putText(panel, "camera X-Z side view", (18, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(panel, "GT", (18, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, GT_COLORS[0], 2, cv2.LINE_AA)
    cv2.putText(panel, "Pred", (75, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, PRED_COLORS[0], 2, cv2.LINE_AA)
    for hand in range(2):
        if not valid[hand]:
            continue
        draw_skeleton(panel, map_xz(gt[hand]), GT_COLORS[hand], thickness=2)
        draw_skeleton(panel, map_xz(pred[hand]), PRED_COLORS[hand], thickness=2)
    cv2.line(panel, (25, height - 35), (width - 25, height - 35), (110, 110, 110), 1)
    cv2.putText(panel, "X", (width - 25, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(panel, "Z", (8, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)


def render_sequence(
    *,
    seq: int,
    run_root: Path,
    image_root: Path,
    output_dir: Path,
    mano_assets_root: Path,
    fps: float,
) -> Path:
    prediction_dir = run_root / "hot3d" / "test" / f"seq_{seq}" / "predictions" / "ours_gt"
    sample = torch.load(prediction_dir / "sample.pt", map_location="cpu", weights_only=False)
    prediction = torch.load(
        prediction_dir / "predict_output.pt", map_location="cpu", weights_only=False
    )
    device = torch.device("cpu")
    gt_params = load_mano_params(sample["mano_params_c"], device)
    gt_joints = geom_from_params(
        _get_mano_endecoder(mano_assets_root, device), gt_params
    )["joints"].numpy()
    pred_joints = prediction["pred_geom_c"]["joints"].detach().cpu().numpy()
    intrinsics = sample["K_fullimg"].detach().cpu().numpy()
    valid = sample["mask"]["hand_valid_mask"].detach().cpu().numpy().astype(bool)
    gt_bbox = sample["bbx_xys"].detach().cpu().numpy()
    pred_cam = prediction["pred_cam"].detach().cpu().numpy()
    focal = float(intrinsics[0, 0])
    gt_s = 2.0 * focal / (
        gt_params["transl"][0, ..., 2].detach().cpu().numpy() * gt_bbox[..., 2] + 1e-9
    )

    with h5py.File(image_root / "hot3d" / "test" / f"seq_{seq}.h5", "r") as handle:
        raw_paths = handle["meta/img_paths"][:]
    image_paths = [
        Path(value.decode() if isinstance(value, bytes) else str(value))
        for value in raw_paths
    ]

    frames = []
    for frame_idx, image_path in enumerate(image_paths[: len(pred_joints)]):
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (704, 704), interpolation=cv2.INTER_AREA)
        scale = 704.0 / float(max(sample["first_img"].shape[:2]))
        scaled_intrinsics = intrinsics.copy()
        scaled_intrinsics[:2] *= scale
        for hand in range(2):
            if not valid[frame_idx, hand]:
                continue
            draw_skeleton(
                image,
                project(gt_joints[frame_idx, hand], scaled_intrinsics),
                GT_COLORS[hand],
                thickness=2,
            )
            draw_skeleton(
                image,
                project(pred_joints[frame_idx, hand], scaled_intrinsics),
                PRED_COLORS[hand],
                thickness=2,
            )

        panel = np.full((704, 400, 3), 24, dtype=np.uint8)
        draw_side_view(panel, gt_joints[frame_idx], pred_joints[frame_idx], valid[frame_idx])
        mpjpe = np.linalg.norm(pred_joints[frame_idx] - gt_joints[frame_idx], axis=-1)
        for hand in range(2):
            if not valid[frame_idx, hand]:
                continue
            y = 570 + hand * 54
            cv2.putText(
                panel,
                f"{'L' if hand == 0 else 'R'}: MPJPE={np.mean(mpjpe[hand])*1000:.1f} mm",
                (18, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.53,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                f"s GT={gt_s[frame_idx, hand]:.2f} Pred={pred_cam[frame_idx, hand, 0]:.2f}",
                (18, y + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            image,
            f"seq_{seq} frame {frame_idx}   GT=green  Pred=red",
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        frames.append(np.concatenate([image, panel], axis=1))

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"hot3d_seq_{seq}_ours_gtbox_outlier_overlay.mp4"
    write_browser_compatible_rgb_video(output_path, frames, fps=fps)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mano-assets-root", type=Path, default=Path("assets/mano_v1_2"))
    parser.add_argument("--seq", type=int, nargs="+", default=[99, 254, 346])
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    for seq in args.seq:
        print(
            render_sequence(
                seq=seq,
                run_root=args.run_root,
                image_root=args.image_root,
                output_dir=args.output_dir,
                mano_assets_root=args.mano_assets_root,
                fps=args.fps,
            )
        )


if __name__ == "__main__":
    main()
