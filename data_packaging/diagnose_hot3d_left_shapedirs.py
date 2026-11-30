from __future__ import annotations

import argparse
import copy
import json
import pickle
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from manotorch.manolayer import ManoLayer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5_hamer_v4/hot3d/test"
)
DEFAULT_MANO_ROOT = ROOT / "assets/mano_v1_2"
DEFAULT_OUTPUT_DIR = ROOT / "reports/hot3d_left_shapedirs_diagnostic"
TIP_JOINT_IDS = (4, 8, 12, 16, 20)
TIP_VERTEX_IDS = (744, 320, 443, 554, 671)
SKELETON = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


def load_pickle(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def make_left_layers(mano_root: Path) -> tuple[ManoLayer, ManoLayer]:
    current = ManoLayer(
        mano_assets_root=str(mano_root),
        side="left",
        use_pca=False,
        flat_hand_mean=True,
    )
    fixed = copy.deepcopy(current)
    with torch.no_grad():
        fixed.th_shapedirs[:, 0, :] *= -1
    return current.eval(), fixed.eval()


def canonical_joints(joints: torch.Tensor, verts: torch.Tensor) -> torch.Tensor:
    joints = joints.clone()
    joints[:, list(TIP_JOINT_IDS)] = verts[:, list(TIP_VERTEX_IDS)]
    return joints


def forward(
    layer: ManoLayer,
    pose: torch.Tensor,
    shape: torch.Tensor,
    transl: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        output = layer(pose, shape)
    joints = canonical_joints(output.joints, output.verts)
    return joints + transl[:, None], output.verts + transl[:, None]


def wrist_align(
    reference_joints: torch.Tensor,
    joints: torch.Tensor,
    verts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    delta = reference_joints[:, :1] - joints[:, :1]
    return joints + delta, verts + delta


def project(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    uvw = points @ intrinsics.T
    return uvw[:, :2] / np.clip(uvw[:, 2:3], 1e-8, None)


def draw_mesh(
    axis,
    image: np.ndarray,
    verts_uv: np.ndarray,
    joints_uv: np.ndarray,
    faces: np.ndarray,
    color: str,
    title: str,
    crop: tuple[float, float, float],
) -> None:
    axis.imshow(image)
    triangles = verts_uv[faces[::6]]
    segments = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]],
        axis=0,
    )
    axis.add_collection(LineCollection(segments, colors=color, linewidths=0.45, alpha=0.48))
    for start, end in SKELETON:
        axis.plot(
            joints_uv[[start, end], 0],
            joints_uv[[start, end], 1],
            color=color,
            linewidth=1.8,
        )
    axis.scatter(joints_uv[:, 0], joints_uv[:, 1], s=8, c=color, edgecolors="black", linewidths=0.25)
    cx, cy, size = crop
    half = max(float(size), 120.0) * 0.7
    axis.set_xlim(cx - half, cx + half)
    axis.set_ylim(cy + half, cy - half)
    axis.set_title(title, fontsize=10)
    axis.axis("off")


def frame_geometry(
    h5_file: h5py.File,
    frame_index: int,
    current_layer: ManoLayer,
    fixed_layer: ManoLayer,
) -> dict[str, np.ndarray]:
    pose = np.concatenate(
        [
            h5_file["mano_params_c/global_orient"][frame_index, 0],
            h5_file["mano_params_c/pose"][frame_index, 0],
        ]
    )
    shape = h5_file["mano_params_c/shape"][frame_index, 0]
    transl = h5_file["mano_params_c/transl"][frame_index, 0]
    pose_t = torch.from_numpy(pose).float()[None]
    shape_t = torch.from_numpy(shape).float()[None]
    transl_t = torch.from_numpy(transl).float()[None]
    joints_current, verts_current = forward(current_layer, pose_t, shape_t, transl_t)
    joints_fixed, verts_fixed = forward(fixed_layer, pose_t, shape_t, transl_t)
    joints_fixed, verts_fixed = wrist_align(joints_current, joints_fixed, verts_fixed)
    return {
        "joints_current": joints_current[0].numpy(),
        "verts_current": verts_current[0].numpy(),
        "joints_fixed": joints_fixed[0].numpy(),
        "verts_fixed": verts_fixed[0].numpy(),
        "shape": shape,
    }


def select_examples(package_root: Path, requested: list[int], limit: int) -> list[tuple[int, int]]:
    candidates: list[tuple[float, int, int]] = []
    paths = (
        [package_root / f"seq_{seq}.h5" for seq in requested]
        if requested
        else sorted(package_root.glob("seq_*.h5"))
    )
    for path in paths:
        if not path.exists():
            continue
        with h5py.File(path, "r") as h5_file:
            valid = np.asarray(h5_file["mask/hand_valid_mask"][:, 0], dtype=bool)
            shapes = np.asarray(h5_file["mano_params_c/shape"][:, 0])
            indices = np.flatnonzero(valid & (np.abs(shapes).sum(axis=-1) > 0))
            if indices.size:
                frame_index = int(indices[0])
                seq = int(path.stem.removeprefix("seq_"))
                candidates.append((float(np.linalg.norm(shapes[frame_index])), seq, frame_index))
    candidates.sort(reverse=True)
    return [(seq, frame_index) for _, seq, frame_index in candidates[:limit]]


def inspect_shapedirs(mano_root: Path) -> dict[str, float | bool]:
    left = np.asarray(load_pickle(mano_root / "models/MANO_LEFT.pkl")["shapedirs"])
    right = np.asarray(load_pickle(mano_root / "models/MANO_RIGHT.pkl")["shapedirs"])
    same_x_l1 = float(np.abs(left[:, 0] - right[:, 0]).sum())
    mirrored_x_l1 = float(np.abs(-left[:, 0] - right[:, 0]).sum())
    return {
        "left_right_same_x_l1": same_x_l1,
        "left_right_mirrored_x_l1": mirrored_x_l1,
        "official_smplx_bug_condition": same_x_l1 < 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=DEFAULT_PACKAGE_ROOT)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seqs", type=int, nargs="*", default=[10, 46, 99])
    parser.add_argument("--num-examples", type=int, default=3)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    current_layer, fixed_layer = make_left_layers(args.mano_root)
    examples = select_examples(args.package_root, args.seqs, args.num_examples)
    if not examples:
        raise RuntimeError(f"No visible left-hand examples found under {args.package_root}")

    rows: list[dict[str, float | int | list[float]]] = []
    fig, axes = plt.subplots(len(examples), 3, figsize=(13.5, 4.5 * len(examples)), squeeze=False)
    faces = current_layer.th_faces.detach().cpu().numpy()
    for row_index, (seq, frame_index) in enumerate(examples):
        path = args.package_root / f"seq_{seq}.h5"
        with h5py.File(path, "r") as h5_file:
            geometry = frame_geometry(h5_file, frame_index, current_layer, fixed_layer)
            intrinsics = np.asarray(h5_file["K_fullimg"])
            image = np.asarray(h5_file["first_img"])
            # first_img is the only RGB frame packaged; selected examples use frame 0.
            if frame_index != 0:
                raise RuntimeError(f"seq_{seq}: first visible left frame is {frame_index}, not first_img")
            bbox = np.asarray(h5_file["bbx_xys"][frame_index, 0])

        joints_current_uv = project(geometry["joints_current"], intrinsics)
        verts_current_uv = project(geometry["verts_current"], intrinsics)
        joints_fixed_uv = project(geometry["joints_fixed"], intrinsics)
        verts_fixed_uv = project(geometry["verts_fixed"], intrinsics)
        crop = (float(bbox[0]), float(bbox[1]), float(bbox[2]))
        draw_mesh(
            axes[row_index, 0], image, verts_current_uv, joints_current_uv, faces,
            "#00d9ff", f"seq_{seq} current: left shapedirs x unchanged", crop,
        )
        draw_mesh(
            axes[row_index, 1], image, verts_fixed_uv, joints_fixed_uv, faces,
            "#ff2ca8", f"seq_{seq} fixed: left shapedirs x *= -1", crop,
        )
        draw_mesh(
            axes[row_index, 2], image, verts_current_uv, joints_current_uv, faces,
            "#00d9ff", f"seq_{seq} overlay: cyan=current, magenta=fixed", crop,
        )
        triangles = verts_fixed_uv[faces[::6]]
        segments = np.concatenate(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]],
            axis=0,
        )
        axes[row_index, 2].add_collection(
            LineCollection(segments, colors="#ff2ca8", linewidths=0.45, alpha=0.48)
        )
        for start, end in SKELETON:
            axes[row_index, 2].plot(
                joints_fixed_uv[[start, end], 0],
                joints_fixed_uv[[start, end], 1],
                color="#ff2ca8",
                linewidth=1.8,
            )

        vertex_delta_mm = np.linalg.norm(
            geometry["verts_current"] - geometry["verts_fixed"], axis=-1
        ) * 1000.0
        joint_delta_mm = np.linalg.norm(
            geometry["joints_current"] - geometry["joints_fixed"], axis=-1
        ) * 1000.0
        joint_delta_px = np.linalg.norm(joints_current_uv - joints_fixed_uv, axis=-1)
        rows.append(
            {
                "seq": seq,
                "frame": frame_index,
                "shape": geometry["shape"].astype(float).tolist(),
                "mean_vertex_delta_mm": float(vertex_delta_mm.mean()),
                "max_vertex_delta_mm": float(vertex_delta_mm.max()),
                "mean_joint_delta_mm": float(joint_delta_mm.mean()),
                "max_joint_delta_mm": float(joint_delta_mm.max()),
                "mean_joint_delta_px": float(joint_delta_px.mean()),
                "max_joint_delta_px": float(joint_delta_px.max()),
            }
        )

    fig.suptitle(
        "HOT3D left MANO shapedirs diagnostic (fixed geometry wrist-aligned to current)",
        fontsize=14,
    )
    fig.tight_layout()
    figure_path = args.output_dir / "current_vs_fixed_overlay.png"
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "interpretation": (
            "The fix negates the x component of the LEFT MANO shape blend directions; "
            "it does not negate final camera/world x coordinates."
        ),
        "shapedirs": inspect_shapedirs(args.mano_root),
        "examples": rows,
        "figure": str(figure_path),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
