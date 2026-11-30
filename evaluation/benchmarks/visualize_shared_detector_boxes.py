from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import h5py
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_CACHE_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/"
    "shared_detector_eval/eval_out/shared_detector_frontend/shared_hawor_yolo_v1"
)
DEFAULT_DATASETS = (
    ("taco", "test"),
    ("oakink2clip", "val"),
    ("arctic", "train"),
    ("h2o", "test"),
    ("hot3d", "test"),
    ("hot3d", "train"),
)
HAND_NAMES = ("left", "right")
HAND_COLORS = ((255, 220, 40), (30, 140, 255))  # BGR: cyan, orange


@dataclass(frozen=True)
class Detection:
    dataset: str
    split: str
    seq: str
    frame: int
    hand: int
    image_path: Path
    box_xys: np.ndarray
    normalized_size: float


def decode_path(value: Any) -> Path:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    path = Path(str(value))
    return path if path.is_absolute() else Path("/") / path


def load_image_paths(source_h5: Path) -> list[Path]:
    with h5py.File(source_h5, "r") as handle:
        values = np.asarray(handle["meta/img_paths"][...]).reshape(-1)
        length = int(handle.attrs.get("length", len(values)))
    return [decode_path(value) for value in values[:length]]


def image_size(path: Path) -> tuple[int, int]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    height, width = image.shape[:2]
    return width, height


def collect_detections(cache_root: Path, dataset: str, split: str) -> list[Detection]:
    records: list[Detection] = []
    split_root = cache_root / dataset / split
    for seq_dir in sorted(split_root.glob("seq_*")):
        manifest_path = seq_dir / "manifest.json"
        detection_path = seq_dir / "detections.npz"
        if not manifest_path.is_file() or not detection_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_h5 = Path(manifest["source_h5"])
        paths = load_image_paths(source_h5)
        if not paths:
            continue
        width, height = image_size(paths[0])
        normalizer = float(min(width, height))
        arrays = np.load(detection_path)
        boxes = np.asarray(arrays["bbx_xys"], dtype=np.float32)
        mask = np.asarray(arrays["detection_mask"], dtype=bool)
        length = min(len(paths), boxes.shape[0], mask.shape[0])
        for frame, hand in np.argwhere(mask[:length]):
            box = boxes[frame, hand]
            if not np.isfinite(box).all() or box[2] <= 1.0:
                continue
            records.append(
                Detection(
                    dataset=dataset,
                    split=split,
                    seq=seq_dir.name.removeprefix("seq_"),
                    frame=int(frame),
                    hand=int(hand),
                    image_path=paths[int(frame)],
                    box_xys=box.copy(),
                    normalized_size=float(box[2] / normalizer),
                )
            )
    if not records:
        raise FileNotFoundError(f"No detector records under {split_root}")
    return records


def nearest_quantile(records: list[Detection], quantile: float) -> Detection:
    values = np.asarray([record.normalized_size for record in records])
    target = float(np.quantile(values, quantile))
    return records[int(np.argmin(np.abs(values - target)))]


def boxes_for_frame(cache_root: Path, record: Detection) -> tuple[np.ndarray, np.ndarray]:
    path = cache_root / record.dataset / record.split / f"seq_{record.seq}" / "detections.npz"
    arrays = np.load(path)
    return (
        np.asarray(arrays["bbx_xys"][record.frame], dtype=np.float32),
        np.asarray(arrays["detection_mask"][record.frame], dtype=bool),
    )


def draw_square(image: np.ndarray, box: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    cx, cy, size = [float(value) for value in box]
    half = size / 2.0
    pt1 = (int(round(cx - half)), int(round(cy - half)))
    pt2 = (int(round(cx + half)), int(round(cy + half)))
    cv2.rectangle(image, pt1, pt2, color, thickness, cv2.LINE_AA)


def letterbox(image: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float, int, int]:
    source_h, source_w = image.shape[:2]
    scale = min(width / source_w, height / source_h)
    resized_w = max(1, int(round(source_w * scale)))
    resized_h = max(1, int(round(source_h * scale)))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    offset_x = (width - resized_w) // 2
    offset_y = (height - resized_h) // 2
    canvas[offset_y : offset_y + resized_h, offset_x : offset_x + resized_w] = resized
    return canvas, scale, offset_x, offset_y


def make_montage(
    cache_root: Path,
    grouped: list[tuple[str, str, list[Detection]]],
    output: Path,
) -> None:
    quantiles = (0.1, 0.5, 0.9)
    panel_w, panel_h = 600, 430
    header_h = 72
    montage = np.full((len(grouped) * panel_h + header_h, len(quantiles) * panel_w, 3), 18, dtype=np.uint8)
    cv2.putText(
        montage,
        "Detector-only square boxes (cyan=left, orange=right; Q by box size / image short side)",
        (22, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    for row, (dataset, split, records) in enumerate(grouped):
        for col, quantile in enumerate(quantiles):
            record = nearest_quantile(records, quantile)
            image = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(record.image_path)
            frame_boxes, frame_mask = boxes_for_frame(cache_root, record)
            for hand in (0, 1):
                if frame_mask[hand]:
                    thickness = 8 if hand == record.hand else 5
                    draw_square(image, frame_boxes[hand], HAND_COLORS[hand], thickness)
            panel, _, _, _ = letterbox(image, panel_w, panel_h)
            label = (
                f"{dataset}/{split}  Q{int(quantile * 100):02d}  "
                f"seq_{record.seq} f{record.frame} {HAND_NAMES[record.hand]}  "
                f"b={record.box_xys[2]:.0f}px ({record.normalized_size:.3f}x short side)"
            )
            cv2.rectangle(panel, (0, 0), (panel_w, 38), (0, 0, 0), -1)
            cv2.putText(panel, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (245, 245, 245), 1, cv2.LINE_AA)
            y0 = header_h + row * panel_h
            x0 = col * panel_w
            montage[y0 : y0 + panel_h, x0 : x0 + panel_w] = panel
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), montage, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f"Could not write {output}")


def make_distribution(grouped: list[tuple[str, str, list[Detection]]], output: Path) -> dict[str, Any]:
    values = [np.asarray([record.normalized_size for record in records]) for _, _, records in grouped]
    labels = [f"{dataset}\n{split}" for dataset, split, _ in grouped]
    fig, axis = plt.subplots(figsize=(11.5, 5.8), constrained_layout=True)
    plot = axis.boxplot(values, tick_labels=labels, showfliers=False, patch_artist=True, widths=0.62)
    for box, color in zip(plot["boxes"], plt.cm.Set2(np.linspace(0.05, 0.95, len(values)))):
        box.set_facecolor(color)
        box.set_alpha(0.85)
    axis.set_ylabel("Detector square size / image short side")
    axis.set_title("Shared detector box-size distribution (detector only)")
    axis.grid(axis="y", alpha=0.25)
    summaries: dict[str, Any] = {}
    for index, ((dataset, split, _), array) in enumerate(zip(grouped, values), start=1):
        q10, median, q90 = np.quantile(array, (0.1, 0.5, 0.9))
        axis.text(index, q90 + 0.015, f"med={median:.3f}", ha="center", va="bottom", fontsize=8)
        summaries[f"{dataset}/{split}"] = {
            "count": int(array.size),
            "normalized_size_q10": float(q10),
            "normalized_size_median": float(median),
            "normalized_size_q90": float(q90),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize shared detector boxes without GT overlays.")
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/visualizations"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grouped = [
        (dataset, split, collect_detections(args.cache_root, dataset, split))
        for dataset, split in DEFAULT_DATASETS
    ]
    montage_path = (args.output_dir / "detector_only_box_montage.jpg").resolve()
    distribution_path = (args.output_dir / "detector_only_box_size_distribution.png").resolve()
    summary_path = (args.output_dir / "detector_only_box_size_summary.json").resolve()
    make_montage(args.cache_root, grouped, montage_path)
    summaries = make_distribution(grouped, distribution_path)
    summary_path.write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"montage: {montage_path}")
    print(f"distribution: {distribution_path}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
