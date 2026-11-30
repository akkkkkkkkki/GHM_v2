#!/usr/bin/env python3
"""Visualize EgoDex 3D hand joints projected onto same-name MP4 frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np


HAND_SIDES = ("left", "right")
SIDE_TO_INDEX = {"left": 0, "right": 1}
JOINT_NAMES = [
    "Hand",
    "ThumbKnuckle",
    "ThumbIntermediateBase",
    "ThumbIntermediateTip",
    "ThumbTip",
    "IndexFingerKnuckle",
    "IndexFingerIntermediateBase",
    "IndexFingerIntermediateTip",
    "IndexFingerTip",
    "MiddleFingerKnuckle",
    "MiddleFingerIntermediateBase",
    "MiddleFingerIntermediateTip",
    "MiddleFingerTip",
    "RingFingerKnuckle",
    "RingFingerIntermediateBase",
    "RingFingerIntermediateTip",
    "RingFingerTip",
    "LittleFingerKnuckle",
    "LittleFingerIntermediateBase",
    "LittleFingerIntermediateTip",
    "LittleFingerTip",
]
SKELETON_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]
SIDE_COLORS = {
    "left": (40, 220, 40),
    "right": (40, 80, 255),
}
HDF5_SUFFIXES = {".h5", ".hdf5"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay projected EgoDex hand joints on MP4 frames."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hdf5", type=Path, help="One .h5/.hdf5 sequence file.")
    source.add_argument("--root", type=Path, help="Directory to scan recursively.")
    source.add_argument(
        "--json",
        type=Path,
        help="JSON report from check_h5_camera_intrinsic_empty.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/egodex_projection_vis"),
        help="Directory for visualization outputs.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=8,
        help="Number of frames to visualize per sequence.",
    )
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Only visualize the first N sequences.",
    )
    parser.add_argument(
        "--camera-transform",
        choices=("c2w", "w2c"),
        default="c2w",
        help=(
            "Meaning of transforms/camera in HDF5. EgoDex default appears to be "
            "c2w, so it is inverted before projection."
        ),
    )
    parser.add_argument(
        "--prefer-copy",
        action="store_true",
        help="With --json, prefer copy_destination/mp4_copy_destination when present.",
    )
    parser.add_argument(
        "--frame-offset",
        type=int,
        default=0,
        help="Read MP4 frame index as hdf5_frame + offset.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Also save an overlay MP4 for each sequence.",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=15.0,
        help="FPS for --save-video outputs.",
    )
    parser.add_argument(
        "--point-radius",
        type=int,
        default=3,
        help="Joint point radius in pixels.",
    )
    return parser.parse_args()


def discover_hdf5(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in HDF5_SUFFIXES else []
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in HDF5_SUFFIXES)


def hdf5_from_json(report_path: Path, prefer_copy: bool) -> list[Path]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    records = report.get("sequences_with_intrinsic", [])
    paths: list[Path] = []
    for record in records:
        key = "copy_destination" if prefer_copy else "hdf5_path"
        candidate = record.get(key) or record.get("hdf5_path")
        if candidate:
            paths.append(Path(candidate))
    return paths


def read_intrinsics(f: h5py.File) -> np.ndarray:
    if "camera" in f and "intrinsic" in f["camera"]:
        K = np.asarray(f["camera"]["intrinsic"][:], dtype=np.float32)
    elif "camera/intrinsic" in f:
        K = np.asarray(f["camera/intrinsic"][:], dtype=np.float32)
    else:
        raise KeyError("missing camera/intrinsic")
    K = np.squeeze(K)
    if K.shape != (3, 3):
        raise ValueError(f"camera/intrinsic shape must be (3, 3), got {K.shape}")
    return K


def read_transform_group(f: h5py.File, key: str) -> np.ndarray | None:
    full_key = f"transforms/{key}"
    if full_key not in f:
        return None
    value = np.asarray(f[full_key][:], dtype=np.float32)
    if value.ndim != 3 or value.shape[-2:] != (4, 4):
        raise ValueError(f"{full_key} must have shape (F, 4, 4), got {value.shape}")
    return value


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


def read_sequence_geometry(
    hdf5_path: Path,
    camera_transform: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(hdf5_path, "r") as f:
        K = read_intrinsics(f)
        T_camera = read_transform_group(f, "camera")
        if T_camera is None:
            raise KeyError("missing transforms/camera")
        T_w2c = np.linalg.inv(T_camera) if camera_transform == "c2w" else T_camera

        length = int(T_w2c.shape[0])
        joints_w = np.full((length, 2, len(JOINT_NAMES), 3), np.nan, dtype=np.float32)
        for side in HAND_SIDES:
            side_idx = SIDE_TO_INDEX[side]
            for joint_idx, joint_name in enumerate(JOINT_NAMES):
                transforms = read_transform_group(f, f"{side}{joint_name}")
                if transforms is None:
                    continue
                n = min(length, transforms.shape[0])
                joints_w[:n, side_idx, joint_idx] = transforms[:n, :3, 3]

    joints_c = np.full_like(joints_w, np.nan)
    for frame_idx in range(length):
        valid = np.isfinite(joints_w[frame_idx]).all(axis=-1)
        if valid.any():
            joints_c[frame_idx, valid] = transform_points(
                T_w2c[frame_idx],
                joints_w[frame_idx, valid],
            )
    return K, joints_c, T_w2c


def project_points(K: np.ndarray, points_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = points_c[:, 2]
    valid = np.isfinite(points_c).all(axis=1) & (z > 1e-6)
    uv = np.full((points_c.shape[0], 2), np.nan, dtype=np.float32)
    if valid.any():
        proj = points_c[valid] @ K.T
        uv[valid] = proj[:, :2] / proj[:, 2:3]
    return uv, valid


def draw_hand(
    image: np.ndarray,
    uv: np.ndarray,
    valid: np.ndarray,
    color: tuple[int, int, int],
    radius: int,
) -> None:
    h, w = image.shape[:2]
    in_img = (
        valid
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < h)
    )
    for i, j in SKELETON_EDGES:
        if in_img[i] and in_img[j]:
            p1 = tuple(np.round(uv[i]).astype(int))
            p2 = tuple(np.round(uv[j]).astype(int))
            cv2.line(image, p1, p2, color, 2, cv2.LINE_AA)
    for idx, ok in enumerate(in_img):
        if ok:
            p = tuple(np.round(uv[idx]).astype(int))
            cv2.circle(image, p, radius, color, -1, cv2.LINE_AA)


def read_frame(cap: cv2.VideoCapture, frame_idx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    return frame if ok else None


def sample_frame_indices(length: int, num_frames: int) -> list[int]:
    if length <= 0:
        return []
    if num_frames >= length:
        return list(range(length))
    return np.linspace(0, length - 1, num_frames).round().astype(int).tolist()


def visualize_sequence(
    hdf5_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> bool:
    mp4_path = hdf5_path.with_suffix(".mp4")
    if not mp4_path.exists():
        print(f"[skip] missing mp4 for {hdf5_path}")
        return False

    K, joints_c, _ = read_sequence_geometry(hdf5_path, args.camera_transform)
    length = int(joints_c.shape[0])
    frame_indices = sample_frame_indices(length, args.num_frames)
    if not frame_indices:
        print(f"[skip] zero-length sequence {hdf5_path}")
        return False

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        print(f"[skip] failed to open mp4 {mp4_path}")
        return False

    seq_name = hdf5_path.stem
    task_name = hdf5_path.parent.name
    seq_out = output_dir / task_name / seq_name
    seq_out.mkdir(parents=True, exist_ok=True)

    writer = None
    if args.save_video:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_path = seq_out / f"{seq_name}_projection.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, args.video_fps, (width, height))

    for frame_idx in frame_indices:
        video_frame_idx = frame_idx + args.frame_offset
        frame = read_frame(cap, video_frame_idx)
        if frame is None:
            print(f"[warn] failed to read frame {video_frame_idx} from {mp4_path}")
            continue

        projected_counts = []
        for side in HAND_SIDES:
            side_idx = SIDE_TO_INDEX[side]
            uv, valid = project_points(K, joints_c[frame_idx, side_idx])
            draw_hand(frame, uv, valid, SIDE_COLORS[side], args.point_radius)
            projected_counts.append(
                f"{side}={int(np.isfinite(uv).all(axis=1).sum())}/{len(JOINT_NAMES)}"
            )

        label = f"{hdf5_path.name} frame={frame_idx} video={video_frame_idx} " + " ".join(projected_counts)
        cv2.putText(
            frame,
            label,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(seq_out / f"frame_{frame_idx:05d}.jpg"), frame)
        if writer is not None:
            writer.write(frame)

    cap.release()
    if writer is not None:
        writer.release()
    print(f"[ok] {hdf5_path} -> {seq_out}")
    return True


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.hdf5 is not None:
        hdf5_paths = [args.hdf5.expanduser().resolve()]
    elif args.root is not None:
        hdf5_paths = discover_hdf5(args.root.expanduser().resolve())
    else:
        hdf5_paths = hdf5_from_json(args.json.expanduser().resolve(), args.prefer_copy)

    hdf5_paths = [path for path in hdf5_paths if path.exists()]
    if args.max_sequences is not None:
        hdf5_paths = hdf5_paths[: args.max_sequences]
    if not hdf5_paths:
        print("No existing .h5/.hdf5 files to visualize.")
        return 1

    ok_count = 0
    for hdf5_path in hdf5_paths:
        try:
            ok_count += int(visualize_sequence(hdf5_path, args.output_dir, args))
        except Exception as exc:
            print(f"[error] {hdf5_path}: {exc}")

    print()
    print(f"Visualized: {ok_count}/{len(hdf5_paths)} sequences")
    print(f"Output dir: {args.output_dir.resolve()}")
    return 0 if ok_count > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
