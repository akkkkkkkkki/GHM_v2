from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from projectaria_tools.core.calibration import (
    FISHEYE624,
    CameraCalibration,
    distort_by_calibration,
    get_linear_camera_calibration,
)
from projectaria_tools.core.sophus import SE3


CAMERA_ID = "214-1"
CAMERA_LABEL = "camera-rgb"
R_IMAGE_CW_FROM_ORIGINAL = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def make_source_calibration(calib: dict[str, Any]) -> CameraCalibration:
    t_device_camera = calib.get("T_device_from_camera", {})
    q = t_device_camera.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
    t = t_device_camera.get("translation_xyz", [0.0, 0.0, 0.0])
    transform = SE3.from_quat_and_translation(q[0], q[1:4], t)

    return CameraCalibration(
        calib.get("label", CAMERA_LABEL),
        FISHEYE624,
        calib["projection_params"],
        transform,
        int(calib["image_width"]),
        int(calib["image_height"]),
        None,
        float(calib.get("max_solid_angle", 1.0)),
        calib.get("serial_number", ""),
    )


def calibration_to_k(calib: CameraCalibration) -> list[list[float]]:
    fx, fy = [float(v) for v in calib.get_focal_lengths()]
    cx, cy = [float(v) for v in calib.get_principal_point()]
    return [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]


def rotate_k_cw(k: list[list[float]], height: int) -> list[list[float]]:
    fx = float(k[0][0])
    fy = float(k[1][1])
    cx = float(k[0][2])
    cy = float(k[1][2])
    return [[fy, 0.0, height - 1.0 - cy], [0.0, fx, cx], [0.0, 0.0, 1.0]]


def pose_dict_to_matrix(transform: dict[str, Any]) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    q = transform["quaternion_wxyz"]
    t = transform["translation_xyz"]
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix().astype(np.float32)
    T[:3, 3] = np.asarray(t, dtype=np.float32)
    return T


def matrix_to_pose_dict(T: np.ndarray) -> dict[str, list[float]]:
    from scipy.spatial.transform import Rotation

    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return {
        "quaternion_wxyz": [
            float(q_xyzw[3]),
            float(q_xyzw[0]),
            float(q_xyzw[1]),
            float(q_xyzw[2]),
        ],
        "translation_xyz": [float(v) for v in T[:3, 3]],
    }


def rotate_camera_pose_cw(t_world_from_camera: dict[str, Any]) -> dict[str, list[float]]:
    T_world_from_camera = pose_dict_to_matrix(t_world_from_camera)
    R4 = np.eye(4, dtype=np.float32)
    R4[:3, :3] = R_IMAGE_CW_FROM_ORIGINAL
    T_world_from_rotated_camera = T_world_from_camera @ R4.T
    return matrix_to_pose_dict(T_world_from_rotated_camera)


def copy_hands_json(hands_path: Path, out_hands_dir: Path) -> Path:
    """Copy hands.json to output directory without transformation.

    We keep wrist_xform in original camera coordinates and will rotate at runtime.

    Args:
        hands_path: Original hands.json path
        out_hands_dir: Output directory for hands.json

    Returns:
        Path to the copied hands.json
    """
    hands = load_json(hands_path)

    # Save hands.json without modification
    out_hands_path = out_hands_dir / hands_path.name
    with out_hands_path.open("w", encoding="utf-8") as f:
        json.dump(hands, f, indent=2)

    return out_hands_path


def iter_clip_dirs(raw_root: Path) -> list[Path]:
    if list(raw_root.glob("*.info.json")):
        return [raw_root]
    return sorted(p for p in raw_root.iterdir() if p.is_dir() and list(p.glob("*.info.json")))


def preprocess_frame(
    clip_dir: Path,
    info_path: Path,
    image_out_dir: Path,
    hands_out_dir: Path,
    overwrite: bool,
    rotate_cw: bool,
) -> dict[str, Any] | None:
    stem = info_path.name.split(".")[0]
    frame_idx = int(stem)
    cameras_path = clip_dir / f"{stem}.cameras.json"
    hands_path = clip_dir / f"{stem}.hands.json"
    raw_img_path = clip_dir / f"{stem}.image_{CAMERA_ID}.jpg"
    if not cameras_path.exists() or not raw_img_path.exists() or not hands_path.exists():
        return None

    info = load_json(info_path)
    timestamp_ns = int(info["image_timestamps_ns"][CAMERA_ID])
    out_img_path = image_out_dir / f"{timestamp_ns}.png"

    cameras = load_json(cameras_path)
    cam_entry = cameras[CAMERA_ID]
    source_calib = make_source_calibration(cam_entry["calibration"])
    width, height = [int(v) for v in source_calib.get_image_size()]
    focal = float(source_calib.get_focal_lengths()[0])
    target_calib = get_linear_camera_calibration(width, height, focal)
    k_linear = calibration_to_k(target_calib)
    out_width = height if rotate_cw else width
    out_height = width if rotate_cw else height
    if rotate_cw:
        k_linear = rotate_k_cw(k_linear, height)
    # Keep T_world_from_camera unchanged (HandInfra style: rotate coordinates at runtime, not preprocessing)
    t_world_from_camera = cam_entry["T_world_from_camera"]

    if overwrite or not out_img_path.exists():
        raw_img = imageio.imread(raw_img_path)
        undistorted = distort_by_calibration(raw_img, target_calib, source_calib)
        if rotate_cw:
            undistorted = np.rot90(undistorted, k=-1).copy()
        imageio.imwrite(out_img_path, undistorted)

    # Copy hands.json without transformation (keep original camera coordinates)
    out_hands_path = copy_hands_json(hands_path, hands_out_dir)

    return {
        "frame_idx": frame_idx,
        "timestamp_ns": timestamp_ns,
        "raw_image": str(raw_img_path),
        "undistort_image": str(out_img_path),
        "info_json": str(info_path),
        "cameras_json": str(cameras_path),
        "hands_json": str(out_hands_path),
        "objects_json": str(clip_dir / f"{stem}.objects.json"),
        "image_width": out_width,
        "image_height": out_height,
        "K_linear": k_linear,
        "fisheye_projection_params": cam_entry["calibration"]["projection_params"],
        "T_world_from_camera": t_world_from_camera,
        "rotation_applied": "cw90" if rotate_cw else "none",
    }


def preprocess_clip(
    clip_dir: Path,
    out_root: Path,
    overwrite: bool = False,
    rotate_cw: bool = True,
    workers: int = 1,
) -> Path:
    info_paths = sorted(clip_dir.glob("*.info.json"))
    if not info_paths:
        raise RuntimeError(f"No *.info.json files found in {clip_dir}")

    first_info = load_json(info_paths[0])
    hot3d_sequence_id = str(first_info.get("sequence_id") or clip_dir.name)
    sequence_id = clip_dir.name
    seq_out = out_root / sequence_id
    image_out_dir = seq_out / "undistort_images" / CAMERA_LABEL
    image_out_dir.mkdir(parents=True, exist_ok=True)
    hands_out_dir = seq_out / "processed_hands"
    hands_out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "sequence_id": sequence_id,
        "hot3d_sequence_id": hot3d_sequence_id,
        "source_clip": str(clip_dir),
        "camera_id": CAMERA_ID,
        "camera_label": CAMERA_LABEL,
        "frames": [],
    }

    if workers <= 1:
        for info_path in info_paths:
            frame = preprocess_frame(clip_dir, info_path, image_out_dir, hands_out_dir, overwrite, rotate_cw)
            if frame is not None:
                manifest["frames"].append(frame)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(preprocess_frame, clip_dir, info_path, image_out_dir, hands_out_dir, overwrite, rotate_cw)
                for info_path in info_paths
            ]
            done = 0
            for future in as_completed(futures):
                frame = future.result()
                if frame is not None:
                    manifest["frames"].append(frame)
                done += 1
                if done % 50 == 0 or done == len(futures):
                    print(f"[preprocess_hot3d_pinhole] {clip_dir.name}: {done}/{len(futures)} frames")

    manifest["frames"].sort(key=lambda x: x["frame_idx"])
    manifest_path = seq_out / "frame_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Undistort HOT3D-style 214-1 fisheye frames to pinhole images.")
    parser.add_argument("--raw-root", required=True, type=Path, help="Raw clip dir or directory containing clip dirs.")
    parser.add_argument("--out-root", required=True, type=Path, help="Processed output root.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate images even if they already exist.")
    parser.add_argument(
        "--no-rotate-cw",
        action="store_true",
        help="Keep Project Aria's original image orientation instead of applying HOT3D's clockwise 90 degree fix.",
    )
    parser.add_argument("--workers", type=int, default=63, help="Number of frame-level worker threads.")
    args = parser.parse_args()

    manifests = []
    for clip_dir in iter_clip_dirs(args.raw_root):
        manifest = preprocess_clip(
            clip_dir,
            args.out_root,
            overwrite=args.overwrite,
            rotate_cw=not args.no_rotate_cw,
            workers=max(1, args.workers),
        )
        manifests.append(str(manifest))
        print(f"[preprocess_hot3d_pinhole] wrote {manifest}")

    if not manifests:
        raise RuntimeError(f"No clip directories found under {args.raw_root}")


if __name__ == "__main__":
    main()
