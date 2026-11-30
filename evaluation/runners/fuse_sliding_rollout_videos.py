#!/usr/bin/env python3
"""Fuse overlapping sliding-window rollout videos on their source timeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.compare_arctic_generation_methods import _encode_h264  # noqa: E402


def parse_window(value: str) -> tuple[int, int, Path]:
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("window must be START:END:VIDEO")
    try:
        start, end = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("window START/END must be integers") from exc
    if start < 0 or end <= start:
        raise argparse.ArgumentTypeError(f"invalid window [{start},{end})")
    return start, end, Path(parts[2])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window",
        type=parse_window,
        action="append",
        required=True,
        help="START:END:VIDEO; repeat in source-timeline order.",
    )
    parser.add_argument("--source-length", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    return parser.parse_args()


def read_video(path: Path, expected_frames: int) -> tuple[list[np.ndarray], float]:
    if not path.is_file():
        raise FileNotFoundError(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if len(frames) != expected_frames:
        raise ValueError(
            f"Video frame count mismatch for {path}: "
            f"expected={expected_frames}, actual={len(frames)}"
        )
    if fps <= 0:
        raise ValueError(f"Invalid FPS {fps} in {path}")
    return frames, fps


def fuse_video_frames(
    windows: list[tuple[int, int, list[np.ndarray]]],
    source_length: int,
) -> tuple[list[np.ndarray], list[dict[str, int]]]:
    windows = sorted(windows, key=lambda item: (item[0], item[1]))
    if not windows:
        raise ValueError("At least one window is required")
    if windows[0][0] != 0 or windows[-1][1] != source_length:
        raise ValueError(
            "Windows must cover the source endpoints: "
            f"first_start={windows[0][0]}, last_end={windows[-1][1]}, "
            f"source_length={source_length}"
        )

    start0, end0, first_frames = windows[0]
    output: list[np.ndarray | None] = [None] * source_length
    output[start0:end0] = first_frames
    covered_end = end0
    overlaps: list[dict[str, int]] = []

    for start, end, frames in windows[1:]:
        if start > covered_end:
            raise ValueError(
                f"Gap between [0,{covered_end}) and next window [{start},{end})"
            )
        if end <= covered_end:
            raise ValueError(
                f"Window [{start},{end}) does not extend coverage [0,{covered_end})"
            )
        overlap_end = min(covered_end, end)
        overlap_count = overlap_end - start
        if overlap_count > 0:
            alpha = np.linspace(0.0, 1.0, overlap_count, dtype=np.float32)
            for offset, source_frame in enumerate(range(start, overlap_end)):
                previous = output[source_frame]
                current = frames[offset]
                if previous is None:
                    raise RuntimeError(f"Missing previous frame {source_frame}")
                if previous.shape != current.shape:
                    raise ValueError(
                        f"Window frame size mismatch at source frame {source_frame}: "
                        f"{previous.shape} vs {current.shape}"
                    )
                weight = float(alpha[offset])
                output[source_frame] = cv2.addWeighted(
                    previous,
                    1.0 - weight,
                    current,
                    weight,
                    0.0,
                )
            overlaps.append({"start": start, "end": overlap_end})

        extension_start = max(start, covered_end)
        local_start = extension_start - start
        output[extension_start:end] = frames[local_start:]
        covered_end = end

    if any(frame is None for frame in output):
        missing = [index for index, frame in enumerate(output) if frame is None]
        raise RuntimeError(f"Fused timeline has missing frames: {missing[:10]}")
    return [frame for frame in output if frame is not None], overlaps


def write_video(frames: list[np.ndarray], fps: float, output_path: Path) -> None:
    if not frames:
        raise ValueError("Cannot write an empty video")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path = output_path.with_name(f".{output_path.stem}.staging.mp4")
    staging_path.unlink(missing_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(staging_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create staging video: {staging_path}")
    try:
        for index, frame in enumerate(frames):
            if frame.shape[:2] != (height, width):
                raise ValueError(
                    f"Frame {index} size {frame.shape[:2]} != {(height, width)}"
                )
            writer.write(frame)
    finally:
        writer.release()
    try:
        _encode_h264(staging_path, output_path)
    finally:
        staging_path.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    if args.source_length <= 0:
        raise ValueError("--source-length must be positive")

    loaded: list[tuple[int, int, list[np.ndarray]]] = []
    fps: float | None = None
    rows: list[dict[str, object]] = []
    for start, end, path in args.window:
        frames, window_fps = read_video(path, end - start)
        if fps is None:
            fps = window_fps
        elif abs(fps - window_fps) > 1e-3:
            raise ValueError(f"Window FPS mismatch: {fps} vs {window_fps} in {path}")
        loaded.append((start, end, frames))
        rows.append({"start": start, "end": end, "video": str(path.resolve())})

    fused, overlaps = fuse_video_frames(loaded, args.source_length)
    assert fps is not None
    write_video(fused, fps, args.out)
    manifest = {
        "kind": "sliding-rollout-video-fusion",
        "source_length": args.source_length,
        "fps": fps,
        "windows": rows,
        "overlaps": overlaps,
        "fusion": "linear pixel cross-fade on the source-frame timeline",
        "output": str(args.out.resolve()),
    }
    manifest_path = args.manifest or args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Fused rollout video: {args.out}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
