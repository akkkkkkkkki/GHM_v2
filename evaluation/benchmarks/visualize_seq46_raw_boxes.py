from __future__ import annotations

import json
from pathlib import Path

import cv2
import h5py
import numpy as np


IMAGE_H5 = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego_img/hot3d/test/seq_46.h5"
)
GT_H5 = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5_hamer_v3/hot3d/test/seq_46.h5"
)
DETECTIONS = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/shared_detector_eval/"
    "eval_out/shared_detector_frontend/shared_hawor_yolo_v1/hot3d/test/seq_46/detections.npz"
)
OUTPUT_DIR = Path("reports/visualizations/hot3d_seq46_raw_pixel_boxes")

DETECTOR_COLOR = (40, 40, 240)  # BGR red
GT_COLOR = (40, 220, 70)  # BGR green
HAND_NAMES = ("L", "R")


def decode_path(value: object) -> Path:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return Path(str(value))


def draw_square(image: np.ndarray, box: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    cx, cy, size = [float(value) for value in box]
    half = size / 2.0
    p1 = (int(round(cx - half)), int(round(cy - half)))
    p2 = (int(round(cx + half)), int(round(cy + half)))
    cv2.rectangle(image, p1, p2, color, thickness, cv2.LINE_AA)
    cv2.circle(image, (int(round(cx)), int(round(cy))), max(3, thickness // 2), color, -1, cv2.LINE_AA)


def annotate(image: np.ndarray, frame: int, det: np.ndarray, gt: np.ndarray) -> None:
    lines = [
        f"HOT3D/test seq_46 frame {frame} - raw pixel coordinates (1408x1408)",
        "RED: shared detector square   GREEN: v3 kp2d x1.5 bbox",
    ]
    for hand in (0, 1):
        ratio = float(det[hand, 2] / gt[hand, 2])
        lines.append(
            f"{HAND_NAMES[hand]}: detector={det[hand, 2]:.1f}px  "
            f"v3={gt[hand, 2]:.1f}px  detector/v3={ratio:.3f}"
        )
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (image.shape[1], 142), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.72, image, 0.28, 0, image)
    for index, line in enumerate(lines):
        color = (245, 245, 245)
        cv2.putText(
            image,
            line,
            (18, 31 + index * 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            color,
            2,
            cv2.LINE_AA,
        )


def resize_panel(image: np.ndarray, size: int = 560) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def main() -> None:
    with h5py.File(IMAGE_H5, "r") as handle:
        image_paths = [decode_path(value) for value in handle["meta/img_paths"][...]]
    with h5py.File(GT_H5, "r") as handle:
        gt_boxes = np.asarray(handle["bbx_xys"][...], dtype=np.float32)
    arrays = np.load(DETECTIONS)
    det_boxes = np.asarray(arrays["bbx_xys"], dtype=np.float32)
    det_mask = np.asarray(arrays["detection_mask"], dtype=bool)

    gt_mask = np.isfinite(gt_boxes).all(axis=-1) & (gt_boxes[..., 2] > 1.0)
    valid_frames = np.flatnonzero((det_mask & gt_mask).all(axis=1))
    if valid_frames.size < 5:
        raise RuntimeError(f"Only {valid_frames.size} frames have both detector and v3 boxes")
    positions = np.linspace(0, valid_frames.size - 1, 5).round().astype(int)
    selected_frames = valid_frames[positions]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rendered = []
    rows = []
    for frame in selected_frames.tolist():
        image = cv2.imread(str(image_paths[frame]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(image_paths[frame])
        if image.shape[:2] != (1408, 1408):
            raise ValueError(f"Unexpected image shape at frame {frame}: {image.shape}")
        for hand in (0, 1):
            draw_square(image, gt_boxes[frame, hand], GT_COLOR, 7)
            draw_square(image, det_boxes[frame, hand], DETECTOR_COLOR, 7)
        annotate(image, frame, det_boxes[frame], gt_boxes[frame])
        frame_path = OUTPUT_DIR / f"seq46_frame_{frame:03d}_raw_1408.png"
        if not cv2.imwrite(str(frame_path), image):
            raise OSError(frame_path)
        rendered.append(image)
        rows.append(
            {
                "frame": int(frame),
                "image_path": str(image_paths[frame]),
                "render_path": str(frame_path.resolve()),
                "detector_box_size_px": det_boxes[frame, :, 2].tolist(),
                "v3_box_size_px": gt_boxes[frame, :, 2].tolist(),
                "detector_over_v3": (det_boxes[frame, :, 2] / gt_boxes[frame, :, 2]).tolist(),
            }
        )

    top = np.concatenate([resize_panel(image) for image in rendered[:3]], axis=1)
    blank = np.full_like(resize_panel(rendered[0]), 18)
    bottom = np.concatenate([resize_panel(image) for image in rendered[3:]] + [blank], axis=1)
    montage = np.concatenate([top, bottom], axis=0)
    montage_path = OUTPUT_DIR / "seq46_detector_vs_v3_raw_pixel_montage.jpg"
    if not cv2.imwrite(str(montage_path), montage, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(montage_path)
    summary_path = OUTPUT_DIR / "seq46_detector_vs_v3_raw_pixel_summary.json"
    summary_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"montage: {montage_path.resolve()}")
    print(f"full-resolution frames: {OUTPUT_DIR.resolve()}/seq46_frame_*_raw_1408.png")
    print(f"summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
