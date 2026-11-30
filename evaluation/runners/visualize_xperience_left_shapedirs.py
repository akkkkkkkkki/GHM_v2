#!/usr/bin/env python3
"""Compare the two left-MANO shapedirs conventions on raw Xperience data.

The released ``left_joints_3d`` arrays are treated as the reference.  The
released pose, betas, and translation are decoded once with the legacy
MANO_LEFT asset and once after negating the x component of its shapedirs.
Nothing from the local Xperience packaging pipeline is read by this script.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import cv2
import h5py
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from manotorch.manolayer import ManoLayer


ROOT = Path(__file__).resolve().parents[2]
MANO_ROOT = ROOT / "assets/mano_v1_2"
DEFAULT_OUTPUT = ROOT / "reports/xperience_left_shapedirs_comparison.png"
DEFAULT_METRICS = ROOT / "reports/xperience_left_shapedirs_comparison.json"

CASES = (
    (
        Path(
            "/inspire/dataset/xperience-10m/hf/"
            "03f00b2b-052d-4a8f-ad13-006c9dd0bcb9/ep6"
        ),
        10,
    ),
    (
        Path(
            "/inspire/dataset/xperience-10m/hf/"
            "03f00b2b-052d-4a8f-ad13-006c9dd0bcb9/ep7"
        ),
        241,
    ),
    (
        Path(
            "/inspire/dataset/xperience-10m/hf/"
            "03f00b2b-052d-4a8f-ad13-006c9dd0bcb9/ep8"
        ),
        220,
    ),
)

TIP_JOINT_IDS = (4, 8, 12, 16, 20)
TIP_VERTEX_IDS = (744, 320, 443, 554, 671)
SKELETON = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


def make_layers() -> tuple[ManoLayer, ManoLayer]:
    legacy = ManoLayer(
        mano_assets_root=str(MANO_ROOT),
        side="left",
        use_pca=False,
        flat_hand_mean=True,
    ).eval()
    x_flipped = copy.deepcopy(legacy)
    with torch.no_grad():
        x_flipped.th_shapedirs[:, 0, :] *= -1
    return legacy, x_flipped.eval()


def decode(
    layer: ManoLayer,
    global_matrix: np.ndarray,
    pose_matrices: np.ndarray,
    betas: np.ndarray,
    translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pose = np.concatenate(
        [
            Rotation.from_matrix(global_matrix).as_rotvec(),
            Rotation.from_matrix(pose_matrices).as_rotvec().reshape(-1),
        ]
    ).astype(np.float32)[None]
    with torch.no_grad():
        output = layer(
            torch.from_numpy(pose),
            torch.from_numpy(betas.astype(np.float32)[None]),
        )
    joints = output.joints.clone()
    joints[:, list(TIP_JOINT_IDS)] = output.verts[:, list(TIP_VERTEX_IDS)]
    return (
        joints[0].numpy() + translation[None],
        output.verts[0].numpy() + translation[None],
    )


def project(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    homogeneous = points @ intrinsics.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def read_frame(path: Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, bgr = capture.read()
    finally:
        capture.release()
    if not ok or bgr is None:
        raise RuntimeError(f"Could not read frame {frame_index} from {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def align_wrist(
    reference: np.ndarray,
    joints: np.ndarray,
    vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    offset = reference[:1] - joints[:1]
    return joints + offset, vertices + offset


def draw_skeleton(axis, uv: np.ndarray, color: str, *, width: float, label=None):
    for edge_index, (start, end) in enumerate(SKELETON):
        axis.plot(
            uv[[start, end], 0],
            uv[[start, end], 1],
            color=color,
            linewidth=width,
            label=label if edge_index == 0 else None,
            zorder=4,
        )
    axis.scatter(
        uv[:, 0], uv[:, 1], s=18, c=color, edgecolors="black",
        linewidths=0.35, zorder=5,
    )


def draw_mesh(axis, uv: np.ndarray, faces: np.ndarray, color: str):
    sampled = faces[::4]
    segments = np.concatenate(
        [uv[sampled[:, [0, 1]]], uv[sampled[:, [1, 2]]], uv[sampled[:, [2, 0]]]],
        axis=0,
    )
    axis.add_collection(
        LineCollection(segments, colors=color, linewidths=0.35, alpha=0.25, zorder=2)
    )


def crop_axis(axis, image: np.ndarray, reference_uv: np.ndarray, title: str):
    axis.imshow(image)
    minimum = reference_uv.min(axis=0)
    maximum = reference_uv.max(axis=0)
    center = (minimum + maximum) * 0.5
    size = max(float(np.max(maximum - minimum)) * 1.75, 150.0)
    axis.set_xlim(center[0] - size / 2, center[0] + size / 2)
    axis.set_ylim(center[1] + size / 2, center[1] - size / 2)
    axis.set_title(title, fontsize=10, pad=6)
    axis.axis("off")


def load_case(
    episode_dir: Path,
    frame_index: int,
    legacy: ManoLayer,
    x_flipped: ManoLayer,
) -> dict[str, object]:
    annotation_path = episode_dir / "annotation.hdf5"
    with h5py.File(annotation_path, "r") as h5_file:
        raw_joints = np.asarray(
            h5_file["hand_mocap/left_joints_3d"][frame_index], dtype=np.float32
        )
        betas = np.asarray(
            h5_file["hand_mocap/left_mano_hand_betas"][frame_index], dtype=np.float32
        )
        global_matrix = np.asarray(
            h5_file["hand_mocap/left_mano_hand_global_orient"][frame_index]
        ).reshape(3, 3)
        pose_matrices = np.asarray(
            h5_file["hand_mocap/left_mano_hand_pose"][frame_index]
        ).reshape(15, 3, 3)
        translation = np.asarray(
            h5_file["hand_mocap/left_translation"][frame_index], dtype=np.float32
        )
        intrinsics_flat = np.asarray(h5_file["calibration/cam01/K"]).reshape(-1)
    intrinsics = np.asarray(
        [
            [intrinsics_flat[0], 0.0, intrinsics_flat[2]],
            [0.0, intrinsics_flat[1], intrinsics_flat[3]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    legacy_joints, legacy_vertices = decode(
        legacy, global_matrix, pose_matrices, betas, translation
    )
    flipped_joints, flipped_vertices = decode(
        x_flipped, global_matrix, pose_matrices, betas, translation
    )
    legacy_joints, legacy_vertices = align_wrist(
        raw_joints, legacy_joints, legacy_vertices
    )
    flipped_joints, flipped_vertices = align_wrist(
        raw_joints, flipped_joints, flipped_vertices
    )
    image = read_frame(episode_dir / "stereo_left.mp4", frame_index)

    return {
        "episode": episode_dir.name,
        "frame": frame_index,
        "image": image,
        "betas": betas,
        "raw_joints": raw_joints,
        "raw_uv": project(raw_joints, intrinsics),
        "legacy_joints": legacy_joints,
        "legacy_uv": project(legacy_joints, intrinsics),
        "legacy_vertices_uv": project(legacy_vertices, intrinsics),
        "flipped_joints": flipped_joints,
        "flipped_uv": project(flipped_joints, intrinsics),
        "flipped_vertices_uv": project(flipped_vertices, intrinsics),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--arrow-scale", type=float, default=8.0)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    legacy, x_flipped = make_layers()
    faces = legacy.th_faces.detach().cpu().numpy()
    cases = [load_case(path, frame, legacy, x_flipped) for path, frame in CASES]

    figure, axes = plt.subplots(len(cases), 4, figsize=(16, 12), dpi=180)
    metrics = []
    for row_index, case in enumerate(cases):
        raw = case["raw_joints"]
        legacy_joints = case["legacy_joints"]
        flipped_joints = case["flipped_joints"]
        raw_uv = case["raw_uv"]
        legacy_uv = case["legacy_uv"]
        flipped_uv = case["flipped_uv"]
        image = case["image"]

        legacy_error = np.linalg.norm(legacy_joints - raw, axis=-1)
        flipped_error = np.linalg.norm(flipped_joints - raw, axis=-1)
        legacy_pixel_error = np.linalg.norm(legacy_uv - raw_uv, axis=-1)
        flipped_pixel_error = np.linalg.norm(flipped_uv - raw_uv, axis=-1)
        metrics.append(
            {
                "episode": case["episode"],
                "frame": case["frame"],
                "beta_norm": float(np.linalg.norm(case["betas"])),
                "legacy_same_basis_mpjpe_mm": float(legacy_error.mean() * 1000.0),
                "legacy_same_basis_max_mm": float(legacy_error.max() * 1000.0),
                "legacy_same_basis_mean_pixel": float(legacy_pixel_error.mean()),
                "x_flipped_mpjpe_mm": float(flipped_error.mean() * 1000.0),
                "x_flipped_max_mm": float(flipped_error.max() * 1000.0),
                "x_flipped_mean_pixel": float(flipped_pixel_error.mean()),
            }
        )

        axis = axes[row_index, 0]
        draw_skeleton(axis, raw_uv, "#00e5ff", width=2.5)
        crop_axis(
            axis, image, raw_uv,
            f"Raw Xperience reference\n{case['episode']} frame {case['frame']}",
        )

        axis = axes[row_index, 1]
        draw_mesh(axis, case["legacy_vertices_uv"], faces, "#00ff66")
        draw_skeleton(axis, raw_uv, "#00e5ff", width=3.2, label="raw")
        draw_skeleton(axis, legacy_uv, "#00ff66", width=1.25, label="decoded")
        crop_axis(
            axis, image, raw_uv,
            f"Original/legacy shapedirs\nMPJPE {legacy_error.mean()*1000:.6f} mm",
        )

        axis = axes[row_index, 2]
        draw_mesh(axis, case["flipped_vertices_uv"], faces, "#ff3b66")
        draw_skeleton(axis, raw_uv, "#00e5ff", width=3.2, label="raw")
        draw_skeleton(axis, flipped_uv, "#ff3b66", width=1.25, label="decoded")
        crop_axis(
            axis, image, raw_uv,
            f"x-shapedirs multiplied by -1\nMPJPE {flipped_error.mean()*1000:.3f} mm",
        )

        axis = axes[row_index, 3]
        draw_skeleton(axis, raw_uv, "#00e5ff", width=2.0)
        displacement = (flipped_uv - raw_uv) * float(args.arrow_scale)
        axis.quiver(
            raw_uv[:, 0], raw_uv[:, 1], displacement[:, 0], displacement[:, 1],
            angles="xy", scale_units="xy", scale=1.0, color="#ff1744",
            width=0.008, headwidth=4.5, headlength=5.5, zorder=6,
        )
        amplified = raw_uv + displacement
        axis.scatter(
            amplified[:, 0], amplified[:, 1], s=24, c="#ff1744",
            edgecolors="black", linewidths=0.35, zorder=7,
        )
        crop_axis(
            axis, image, np.concatenate([raw_uv, amplified], axis=0),
            f"x-flip error vectors shown {args.arrow_scale:g}x\n"
            f"actual max {flipped_error.max()*1000:.2f} mm",
        )

    figure.suptitle(
        "Raw Xperience left-hand MANO convention test\n"
        "cyan = released left_joints_3d; green/red = decode from released pose + beta",
        fontsize=15,
        y=0.995,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    figure.savefig(args.output, bbox_inches="tight")
    plt.close(figure)

    summary = {
        "reference": "raw Xperience annotation.hdf5/hand_mocap/left_joints_3d",
        "uses_packaged_xperience_data": False,
        "comparison_is_wrist_aligned": True,
        "cases": metrics,
        "mean_legacy_same_basis_mpjpe_mm": float(
            np.mean([row["legacy_same_basis_mpjpe_mm"] for row in metrics])
        ),
        "mean_x_flipped_mpjpe_mm": float(
            np.mean([row["x_flipped_mpjpe_mm"] for row in metrics])
        ),
        "conclusion": "raw Xperience matches legacy MANO_LEFT; do not negate x-shapedirs",
    }
    args.metrics.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output}")
    print(f"wrote {args.metrics}")


if __name__ == "__main__":
    main()
