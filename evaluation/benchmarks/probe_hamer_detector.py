from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_HAMER_ROOT = ROOT_DIR / "thirdparty/hamer"
DEFAULT_IMAGE_DIR = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/add_img/hot3d/test/seq_46"
)
DEFAULT_OUTPUT_DIR = ROOT_DIR / "reports/visualizations/hamer_detector_seq46_probe"
HAND_NAMES = ("left", "right")
HAND_COLORS = ((255, 220, 40), (30, 140, 255))  # BGR cyan/orange


def select_images(image_dir: Path, num_frames: int) -> tuple[list[Path], np.ndarray]:
    paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise FileNotFoundError(f"No images under {image_dir}")
    count = min(num_frames, len(paths))
    indices = np.linspace(0, len(paths) - 1, count).round().astype(np.int64)
    return [paths[int(index)] for index in indices], indices


def load_models(hamer_root: Path, device: torch.device):
    if device.type != "cuda":
        raise RuntimeError("HaMeR's official DefaultPredictor_Lazy hardcodes CUDA; run this probe on a GPU node.")
    os.chdir(hamer_root)
    sys.path.insert(0, str(hamer_root))
    from detectron2.config import LazyConfig
    from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy
    from vitpose_model import ViTPoseModel

    cfg_path = hamer_root / "hamer/configs/cascade_mask_rcnn_vitdet_h_75ep.py"
    body_weights = hamer_root / "_DATA/model_final_f05665.pkl"
    cfg = LazyConfig.load(str(cfg_path))
    cfg.train.init_checkpoint = str(body_weights)
    for index in range(3):
        cfg.model.roi_heads.box_predictors[index].test_score_thresh = 0.25
    body_detector = DefaultPredictor_Lazy(cfg)
    pose_detector = ViTPoseModel(device)
    return body_detector, pose_detector, body_weights


def hand_box_from_keypoints(keypoints: np.ndarray, threshold: float, scale: float) -> tuple[np.ndarray, bool]:
    valid = keypoints[:, 2] > threshold
    if int(valid.sum()) <= 3:
        return np.zeros(3, dtype=np.float32), False
    points = keypoints[valid, :2]
    xy_min = points.min(axis=0)
    xy_max = points.max(axis=0)
    center = (xy_min + xy_max) / 2.0
    size = float(np.max(xy_max - xy_min) * scale)
    return np.asarray([center[0], center[1], size], dtype=np.float32), size > 1.0


def square_xyxy(box: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    cx, cy, size = [float(value) for value in box]
    half = size / 2.0
    return (int(round(cx - half)), int(round(cy - half))), (int(round(cx + half)), int(round(cy + half)))


def render_frame(
    image: np.ndarray,
    frame_index: int,
    body_boxes: np.ndarray,
    keypoints: np.ndarray,
    hand_boxes: np.ndarray,
    hand_mask: np.ndarray,
    canonical_scale: float,
) -> np.ndarray:
    canvas = image.copy()
    for body_box in body_boxes:
        x1, y1, x2, y2 = np.round(body_box).astype(int)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 180, 180), 3, cv2.LINE_AA)
    for hand in (0, 1):
        if not hand_mask[hand]:
            continue
        for x, y, score in keypoints[hand]:
            if score > 0.5:
                cv2.circle(canvas, (int(round(x)), int(round(y))), 4, HAND_COLORS[hand], -1, cv2.LINE_AA)
        p1, p2 = square_xyxy(hand_boxes[hand])
        cv2.rectangle(canvas, p1, p2, HAND_COLORS[hand], 6, cv2.LINE_AA)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], 94), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)
    status = ", ".join(f"{HAND_NAMES[hand]}={bool(hand_mask[hand])}" for hand in (0, 1))
    cv2.putText(
        canvas,
        f"frame {frame_index}  person_boxes={len(body_boxes)}  {status}",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"HaMeR ViTPose predicted hand kp bbox x {canonical_scale:g}; no GT used",
        (16, 73),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return canvas


def make_montage(images: list[np.ndarray], output: Path) -> None:
    panel_size = 420
    panels = [cv2.resize(image, (panel_size, panel_size), interpolation=cv2.INTER_AREA) for image in images]
    columns = 5
    rows = (len(panels) + columns - 1) // columns
    blank = np.full((panel_size, panel_size, 3), 18, dtype=np.uint8)
    panels.extend([blank] * (rows * columns - len(panels)))
    montage = np.concatenate(
        [np.concatenate(panels[row * columns : (row + 1) * columns], axis=1) for row in range(rows)],
        axis=0,
    )
    if not cv2.imwrite(str(output), montage, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe the official HaMeR body+ViTPose detector without GT.")
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--body-threshold", type=float, default=0.5)
    parser.add_argument("--keypoint-threshold", type=float, default=0.5)
    parser.add_argument("--canonical-scale", type=float, default=1.5)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths, frame_indices = select_images(args.image_dir.expanduser().resolve(), args.num_frames)
    device = torch.device(args.device)
    body_detector, pose_detector, body_weights = load_models(args.hamer_root.expanduser().resolve(), device)

    count = len(paths)
    hand_boxes = np.zeros((count, 2, 3), dtype=np.float32)
    hand_keypoints = np.zeros((count, 2, 21, 3), dtype=np.float32)
    hand_mask = np.zeros((count, 2), dtype=bool)
    body_counts = np.zeros(count, dtype=np.int64)
    rendered: list[np.ndarray] = []

    for local_index, (frame_index, path) in enumerate(zip(frame_indices.tolist(), paths)):
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(path)
        output = body_detector(image_bgr)
        instances = output["instances"]
        valid = (instances.pred_classes == 0) & (instances.scores > args.body_threshold)
        body_boxes = instances.pred_boxes.tensor[valid].detach().cpu().numpy()
        body_scores = instances.scores[valid].detach().cpu().numpy()
        body_counts[local_index] = len(body_boxes)

        if len(body_boxes):
            detections = np.concatenate([body_boxes, body_scores[:, None]], axis=1)
            poses = pose_detector.predict_pose(image_bgr[:, :, ::-1], [detections])
        else:
            poses = []

        best_score = np.full(2, -np.inf, dtype=np.float32)
        for pose in poses:
            all_keypoints = np.asarray(pose["keypoints"], dtype=np.float32)
            candidates = (all_keypoints[-42:-21], all_keypoints[-21:])
            for hand, keypoints in enumerate(candidates):
                valid_kp = keypoints[:, 2] > args.keypoint_threshold
                score = float(keypoints[valid_kp, 2].mean()) if valid_kp.any() else -np.inf
                box, has_box = hand_box_from_keypoints(keypoints, args.keypoint_threshold, args.canonical_scale)
                if has_box and score > best_score[hand]:
                    best_score[hand] = score
                    hand_boxes[local_index, hand] = box
                    hand_keypoints[local_index, hand] = keypoints
                    hand_mask[local_index, hand] = True

        rendered.append(
            render_frame(
                image_bgr,
                frame_index,
                body_boxes,
                hand_keypoints[local_index],
                hand_boxes[local_index],
                hand_mask[local_index],
                args.canonical_scale,
            )
        )
        print(
            f"[{local_index + 1}/{count}] frame={frame_index} persons={len(body_boxes)} "
            f"left={bool(hand_mask[local_index, 0])} right={bool(hand_mask[local_index, 1])}",
            flush=True,
        )

    artifact_path = output_dir / "hamer_detector_probe.npz"
    np.savez_compressed(
        artifact_path,
        frame_indices=frame_indices,
        image_paths=np.asarray([str(path) for path in paths]),
        bbx_xys=hand_boxes,
        kp2d=hand_keypoints,
        detection_mask=hand_mask,
        body_counts=body_counts,
    )
    montage_path = output_dir / "hamer_detector_probe_montage.jpg"
    make_montage(rendered, montage_path)
    for frame_index, image in zip(frame_indices.tolist(), rendered):
        cv2.imwrite(str(output_dir / f"frame_{frame_index:03d}.png"), image)
    summary = {
        "protocol": "HaMeR ViTDet person detector + ViTPose whole-body keypoints",
        "uses_gt": False,
        "image_dir": str(args.image_dir.expanduser().resolve()),
        "num_sampled_frames": count,
        "body_threshold": args.body_threshold,
        "keypoint_threshold": args.keypoint_threshold,
        "canonical_scale": args.canonical_scale,
        "body_weights": str(body_weights),
        "frames_with_person": int((body_counts > 0).sum()),
        "left_hand_frames": int(hand_mask[:, 0].sum()),
        "right_hand_frames": int(hand_mask[:, 1].sum()),
        "both_hand_frames": int(hand_mask.all(axis=1).sum()),
        "hand_slot_coverage": float(hand_mask.mean()),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"montage: {montage_path}", flush=True)
    print(f"artifact: {artifact_path}", flush=True)


if __name__ == "__main__":
    main()
