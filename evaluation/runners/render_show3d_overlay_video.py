#!/usr/bin/env python3
"""Render SHOW3D joints and tracker-derived boxes over the released videos."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
HAND_NAMES = ("left", "right")
JOINT_COLORS_BGR = ((255, 220, 60), (60, 140, 255))
TIGHT_COLOR_BGR = (70, 220, 90)
MODEL_COLOR_BGR = (255, 180, 40)
INVALID_COLOR_BGR = (60, 60, 230)
VALID_COLOR_BGR = (80, 210, 100)

HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass
class Sample:
    path: Path
    name: str
    length: int
    fps: float
    image_paths: list[str]
    source_frame_ids: np.ndarray
    kp2d: np.ndarray
    bbox_tight: np.ndarray
    bbox_model: np.ndarray
    hand_valid: np.ndarray
    joint_valid: np.ndarray
    bbox_valid: np.ndarray
    confidence: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a side-by-side SHOW3D RGB, joints, bbox, and mask video."
    )
    parser.add_argument(
        "--sample-path",
        type=Path,
        action="append",
        required=True,
        help="SHOW3D seq_*.h5. Repeat to render multiple synchronized views.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "tmp" / "show3d_rerun" / "show3d_overlay.mp4",
    )
    parser.add_argument("--start", type=int, default=0, help="First packed H5 frame.")
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="Exclusive packed H5 frame. Defaults to the full sequence.",
    )
    parser.add_argument(
        "--view-width",
        type=int,
        default=512,
        help="Output width per synchronized camera view.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Output FPS. Defaults to the packed H5 fps attribute.",
    )
    return parser.parse_args()


def decode_text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def load_sample(path: Path) -> Sample:
    path = path.expanduser().resolve()
    with h5py.File(path, "r") as h5_file:
        if decode_text(h5_file.attrs.get("dataset_id", "")) != "show3d":
            raise ValueError(f"Not a SHOW3D package: {path}")
        length = int(h5_file.attrs["length"])
        name = decode_text(
            h5_file["meta"].attrs.get(
                "camera", h5_file.attrs.get("source_camera", path.stem)
            )
        )
        values = {
            "image_paths": [
                decode_text(value) for value in h5_file["image_paths"][...]
            ],
            "source_frame_ids": np.asarray(
                h5_file["meta/video_frame_indices"], dtype=np.int64
            ),
            "kp2d": np.asarray(h5_file["kp2d"], dtype=np.float32),
            "bbox_tight": np.asarray(
                h5_file["bbx_tight_xys"], dtype=np.float32
            ),
            "bbox_model": np.asarray(h5_file["bbx_xys"], dtype=np.float32),
            "hand_valid": np.asarray(
                h5_file["mask/hand_valid_mask"], dtype=bool
            ),
            "joint_valid": np.asarray(
                h5_file["mask/joint_valid_mask"], dtype=bool
            ),
            "bbox_valid": np.asarray(
                h5_file["mask/has_bbx_mask"], dtype=bool
            ),
            "confidence": np.asarray(
                h5_file["joint_confidence"], dtype=np.float32
            )[..., 0],
        }
        fps = float(h5_file.attrs.get("fps", 30.0))

    expected = {
        "source_frame_ids": (length,),
        "kp2d": (length, 2, 21, 2),
        "bbox_tight": (length, 2, 3),
        "bbox_model": (length, 2, 3),
        "hand_valid": (length, 2),
        "joint_valid": (length, 2, 21),
        "bbox_valid": (length, 2),
        "confidence": (length, 2),
    }
    if len(values["image_paths"]) != length:
        raise ValueError(f"{path}: image_paths length mismatch")
    for key, shape in expected.items():
        if values[key].shape != shape:
            raise ValueError(
                f"{path}: {key} shape={values[key].shape}, expected={shape}"
            )
    return Sample(path=path, name=name, length=length, fps=fps, **values)


class FrameReader:
    def __init__(self) -> None:
        self.captures: dict[str, cv2.VideoCapture] = {}
        self.next_frames: dict[str, int] = {}

    def read(self, uri: str) -> np.ndarray:
        if "#frame=" not in uri:
            frame = cv2.imread(uri)
            if frame is None:
                raise FileNotFoundError(uri)
            return frame

        video_path, frame_text = uri.rsplit("#frame=", 1)
        frame_idx = int(frame_text)
        capture = self.captures.get(video_path)
        if capture is None:
            capture = cv2.VideoCapture(video_path)
            if not capture.isOpened():
                raise OSError(f"Failed to open video: {video_path}")
            self.captures[video_path] = capture
            self.next_frames[video_path] = 0

        next_frame = self.next_frames[video_path]
        gap = frame_idx - next_frame
        if 0 < gap <= 64:
            for _ in range(gap):
                if not capture.grab():
                    raise OSError(
                        f"Failed to seek {video_path} to frame {frame_idx}"
                    )
        elif gap != 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

        ok, frame = capture.read()
        self.next_frames[video_path] = frame_idx + 1
        if not ok or frame is None:
            raise OSError(f"Failed to read {video_path} frame {frame_idx}")
        return frame

    def close(self) -> None:
        for capture in self.captures.values():
            capture.release()
        self.captures.clear()


def draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.65,
    color: tuple[int, int, int] = (245, 245, 245),
    thickness: int = 2,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_square_bbox(
    image: np.ndarray,
    bbox: np.ndarray,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    cx, cy, side = (float(value) for value in bbox)
    if not np.isfinite([cx, cy, side]).all() or side <= 0:
        return
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    cv2.rectangle(image, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)


def draw_hand(
    image: np.ndarray,
    points: np.ndarray,
    valid: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    for joint0, joint1 in HAND_EDGES:
        if not (bool(valid[joint0]) and bool(valid[joint1])):
            continue
        point0 = tuple(np.rint(points[joint0]).astype(np.int32))
        point1 = tuple(np.rint(points[joint1]).astype(np.int32))
        cv2.line(image, point0, point1, color, 4, cv2.LINE_AA)
    for joint_idx in np.flatnonzero(valid):
        point = tuple(np.rint(points[joint_idx]).astype(np.int32))
        radius = 7 if int(joint_idx) == 0 else 5
        cv2.circle(image, point, radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, point, radius, color, -1, cv2.LINE_AA)


def render_view(sample: Sample, packed_idx: int, frame: np.ndarray) -> np.ndarray:
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (width, 112), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.64, canvas, 0.36, 0, canvas)

    source_frame = int(sample.source_frame_ids[packed_idx])
    draw_text(
        canvas,
        f"{sample.name} | packed {packed_idx}/{sample.length - 1} | video {source_frame}",
        (18, 32),
        scale=0.72,
    )
    status_parts = []
    for hand_idx, hand_name in enumerate(HAND_NAMES):
        is_valid = bool(sample.hand_valid[packed_idx, hand_idx])
        confidence = float(sample.confidence[packed_idx, hand_idx])
        status_parts.append(
            f"{hand_name[0].upper()}: conf={confidence:.3f} valid={int(is_valid)}"
        )
    draw_text(
        canvas,
        " | ".join(status_parts),
        (18, 66),
        scale=0.66,
        color=(
            VALID_COLOR_BGR
            if bool(sample.hand_valid[packed_idx].all())
            else INVALID_COLOR_BGR
        ),
    )
    if not bool(sample.hand_valid[packed_idx].any()):
        draw_text(
            canvas,
            "NO VALID HAND SUPERVISION",
            (18, 100),
            scale=0.72,
            color=INVALID_COLOR_BGR,
        )

    for hand_idx in range(2):
        if bool(sample.bbox_valid[packed_idx, hand_idx]):
            draw_square_bbox(
                canvas,
                sample.bbox_tight[packed_idx, hand_idx],
                TIGHT_COLOR_BGR,
                4,
            )
            draw_square_bbox(
                canvas,
                sample.bbox_model[packed_idx, hand_idx],
                MODEL_COLOR_BGR,
                5,
            )
        if bool(sample.hand_valid[packed_idx, hand_idx]):
            draw_hand(
                canvas,
                sample.kp2d[packed_idx, hand_idx],
                sample.joint_valid[packed_idx, hand_idx],
                JOINT_COLORS_BGR[hand_idx],
            )

    return canvas


def add_header(
    panels: list[np.ndarray],
    packed_idx: int,
    source_frame: int,
) -> np.ndarray:
    content = np.concatenate(panels, axis=1)
    header_height = 86
    output = np.zeros(
        (content.shape[0] + header_height, content.shape[1], 3), dtype=np.uint8
    )
    output[header_height:] = content
    draw_text(
        output,
        "SHOW3D source tracker overlay (not human GT)",
        (18, 30),
        scale=0.78,
    )
    draw_text(
        output,
        "green=tight landmark bbox | blue=tracker bbox x1.5 | cyan=left joints | orange=right joints",
        (18, 62),
        scale=0.62,
    )
    draw_text(
        output,
        f"H5 frame={packed_idx}, released video frame={source_frame}",
        (output.shape[1] - 390, 30),
        scale=0.52,
        color=(210, 210, 210),
        thickness=1,
    )
    return output


def main() -> None:
    args = parse_args()
    samples = [load_sample(path) for path in args.sample_path]
    if args.view_width < 160:
        raise ValueError("--view-width must be >= 160")
    if len({sample.name for sample in samples}) != len(samples):
        raise ValueError("Duplicate camera names")

    length = samples[0].length
    frame_ids = samples[0].source_frame_ids
    for sample in samples[1:]:
        if sample.length != length:
            raise ValueError("Synchronized samples must have equal lengths")
        if not np.array_equal(frame_ids, sample.source_frame_ids):
            raise ValueError("Synchronized samples must use identical source frames")

    start = int(args.start)
    end = length if args.end is None else int(args.end)
    if start < 0 or end <= start or end > length:
        raise ValueError(f"Invalid frame range [{start},{end}) for length={length}")
    fps = float(args.fps) if args.fps is not None else samples[0].fps
    if fps <= 0:
        raise ValueError("Output fps must be positive")

    reader = FrameReader()
    try:
        first_frame = reader.read(samples[0].image_paths[start])
        input_height, input_width = first_frame.shape[:2]
        view_height = int(round(input_height * args.view_width / input_width))
        output_size = (
            args.view_width * len(samples),
            view_height + 86,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            output_size,
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {args.output}")
        try:
            for packed_idx in range(start, end):
                panels = []
                for sample_idx, sample in enumerate(samples):
                    frame = (
                        first_frame
                        if packed_idx == start and sample_idx == 0
                        else reader.read(sample.image_paths[packed_idx])
                    )
                    rendered = render_view(sample, packed_idx, frame)
                    panels.append(
                        cv2.resize(
                            rendered,
                            (args.view_width, view_height),
                            interpolation=cv2.INTER_AREA,
                        )
                    )
                output = add_header(
                    panels,
                    packed_idx,
                    int(samples[0].source_frame_ids[packed_idx]),
                )
                writer.write(output)
                if (packed_idx - start + 1) % 100 == 0:
                    print(
                        f"[progress] {packed_idx - start + 1}/{end - start}",
                        flush=True,
                    )
        finally:
            writer.release()
    finally:
        reader.close()

    valid_any = samples[0].hand_valid[start:end].any(axis=1)
    print(f"Video: {args.output.resolve()}")
    print(
        f"Frames={end - start} fps={fps:g} "
        f"annotated={int(valid_any.sum())} missing={int((~valid_any).sum())}"
    )


if __name__ == "__main__":
    main()
