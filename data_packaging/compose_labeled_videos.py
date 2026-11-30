#!/usr/bin/env python3
"""Compose frame-aligned videos into one labeled horizontal comparison."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.compare_arctic_generation_methods import (  # noqa: E402
    _encode_h264,
    _panel,
    _resampled_frames,
    _video_timing,
)


def parse_input(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("--input must be LABEL=VIDEO")
    return label.strip(), Path(path).expanduser()


def compose_labeled_videos(
    inputs: Sequence[tuple[str, Path]],
    output_path: Path,
    panel_height: int,
) -> dict[str, Any]:
    import cv2

    if len(inputs) < 2:
        raise ValueError("At least two input videos are required")
    if panel_height <= 0:
        raise ValueError("panel_height must be positive")

    missing = [path for _, path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing input videos: {missing}")

    timings = [_video_timing(path) for _, path in inputs]
    frame_counts = {count for count, _ in timings}
    if len(frame_counts) != 1:
        raise ValueError(f"Input videos are not frame aligned: {timings}")
    fps_values = [fps for _, fps in timings]
    if max(fps_values) - min(fps_values) > 1e-3:
        raise ValueError(f"Input videos use different FPS: {fps_values}")

    target_frames = timings[0][0]
    fps = max(1, int(round(timings[0][1])))
    iterators: list[Iterator[Any]] = [
        _resampled_frames(path, target_frames) for _, path in inputs
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path = output_path.with_name(f".{output_path.stem}.mpeg4.tmp.mp4")
    staging_path.unlink(missing_ok=True)
    first_frame = None
    writer = None
    try:
        for frames in zip(*iterators):
            panels = [
                _panel(frame, panel_height, label)
                for frame, (label, _) in zip(frames, inputs)
            ]
            comparison = np.concatenate(panels, axis=1)
            if comparison.shape[1] % 2:
                comparison = np.pad(comparison, ((0, 0), (0, 1), (0, 0)))
            if comparison.shape[0] % 2:
                comparison = np.pad(comparison, ((0, 1), (0, 0), (0, 0)))
            if first_frame is None:
                first_frame = comparison.copy()
            if writer is None:
                writer = cv2.VideoWriter(
                    str(staging_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(fps),
                    (comparison.shape[1], comparison.shape[0]),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create {staging_path}")
            writer.write(comparison)
    finally:
        if writer is not None:
            writer.release()

    if first_frame is None or not staging_path.is_file():
        raise RuntimeError("No comparison frames were produced")
    if shutil.which("ffmpeg") is None:
        environment_ffmpeg = Path(sys.executable).resolve().parent / "ffmpeg"
        if environment_ffmpeg.is_file():
            os.environ["PATH"] = (
                f"{environment_ffmpeg.parent}{os.pathsep}"
                f"{os.environ.get('PATH', '')}"
            )
    try:
        _encode_h264(staging_path, output_path)
    finally:
        staging_path.unlink(missing_ok=True)

    frame0_path = output_path.with_name(f"{output_path.stem}_frame0.png")
    if not cv2.imwrite(str(frame0_path), first_frame):
        raise RuntimeError(f"Could not write {frame0_path}")
    manifest = {
        "kind": "labeled-horizontal-video-comparison",
        "inputs": [
            {"label": label, "video": str(path.resolve())}
            for label, path in inputs
        ],
        "output": str(output_path.resolve()),
        "frame0": str(frame0_path.resolve()),
        "frames": target_frames,
        "fps": fps,
        "panel_height": panel_height,
        "layout": f"1x{len(inputs)}",
        "temporal_alignment": "exact_source_frame_alignment",
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=parse_input,
        action="append",
        required=True,
        help="LABEL=VIDEO; repeat in left-to-right order.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel-height", type=int, default=540)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = compose_labeled_videos(args.input, args.out, args.panel_height)
    print(f"Comparison video: {manifest['output']}")
    print(f"Frame 0: {manifest['frame0']}")
    print(f"Manifest: {args.out.with_suffix('.manifest.json')}")


if __name__ == "__main__":
    main()
