from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from manotorch.manolayer import ManoLayer


ROOT = Path(__file__).resolve().parents[2]
MANO_ROOT = ROOT / "assets/mano_v1_2"
OUTPUT_DIR = ROOT / "reports/left_shapedirs_rgb_overlay"

# HOT3D deliberately points to the original v6 package, before left-beta refit.
DATASETS = {
    "hot3d_v6_pre_refit": Path(
        "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
        "mano_hand_transl_v6/hot3d/train"
    ),
    "oakink2clip": Path(
        "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
        "ego/oakink2clip/train"
    ),
    "taco": Path(
        "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/taco/train"
    ),
    "hoi4d": Path(
        "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/hoi4d/train"
    ),
    "arctic": Path(
        "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/arctic/train"
    ),
    "h2o": Path(
        "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/h2o/train"
    ),
    "egodex": Path(
        "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
        "mano_hand_transl_v6/egodex/train"
    ),
    "show3d": Path(
        "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
        "mano_hand_transl_v6/show3d_rebuild_v3_staging/train"
    ),
}

TIP_JOINT_IDS = (4, 8, 12, 16, 20)
TIP_VERTEX_IDS = (744, 320, 443, 554, 671)
SKELETON = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
SAME_RIGHT_COLOR = "#00e5ff"
LEFT_COLOR = "#ff2ca8"


def numeric_key(path: Path) -> int:
    return int(path.stem.removeprefix("seq_"))


def evenly_sample(paths: list[Path], count: int) -> list[Path]:
    if len(paths) <= count:
        return paths
    indices = np.linspace(0, len(paths) - 1, count, dtype=int)
    return [paths[index] for index in indices]


def make_layers(mano_root: Path):
    same_right = ManoLayer(
        mano_assets_root=str(mano_root),
        side="left",
        use_pca=False,
        flat_hand_mean=True,
    ).eval()
    left = copy.deepcopy(same_right)
    with torch.no_grad():
        left.th_shapedirs[:, 0, :] *= -1
    return same_right, left


def project(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    homogeneous = points @ intrinsics.T
    return homogeneous[:, :2] / np.clip(homogeneous[:, 2:3], 1e-8, None)


def forward(layer, pose: np.ndarray, shape: np.ndarray, transl: np.ndarray):
    with torch.no_grad():
        output = layer(
            torch.from_numpy(pose).float()[None],
            torch.from_numpy(shape).float()[None],
        )
    joints = output.joints.clone()
    joints[:, list(TIP_JOINT_IDS)] = output.verts[:, list(TIP_VERTEX_IDS)]
    transl_t = torch.from_numpy(transl).float()[None, None]
    return (
        (joints + transl_t)[0].numpy(),
        (output.verts + transl_t)[0].numpy(),
    )


def decode_first_frame(h5_file, same_right_layer, left_layer) -> dict | None:
    valid = bool(h5_file["mask/hand_valid_mask"][0, 0])
    shape = np.asarray(h5_file["mano_params_c/shape"][0, 0])
    if not valid or not np.isfinite(shape).all() or np.abs(shape).sum() <= 1e-8:
        return None
    pose = np.concatenate(
        [
            np.asarray(h5_file["mano_params_c/global_orient"][0, 0]),
            np.asarray(h5_file["mano_params_c/pose"][0, 0]),
        ]
    )
    transl = np.asarray(h5_file["mano_params_c/transl"][0, 0])
    intrinsics = np.asarray(h5_file["K_fullimg"])
    same_joints, same_verts = forward(same_right_layer, pose, shape, transl)
    left_joints, left_verts = forward(left_layer, pose, shape, transl)
    same_joints_uv = project(same_joints, intrinsics)
    same_verts_uv = project(same_verts, intrinsics)
    left_joints_uv = project(left_joints, intrinsics)
    left_verts_uv = project(left_verts, intrinsics)
    all_uv = np.concatenate(
        [same_joints_uv, same_verts_uv, left_joints_uv, left_verts_uv], axis=0
    )
    if not np.isfinite(all_uv).all():
        return None
    height, width = h5_file["first_img"].shape[:2]
    center = np.median(np.concatenate([same_joints_uv, left_joints_uv]), axis=0)
    if not (-0.25 * width < center[0] < 1.25 * width):
        return None
    if not (-0.25 * height < center[1] < 1.25 * height):
        return None
    joint_delta_mm = np.linalg.norm(same_joints - left_joints, axis=-1) * 1000.0
    return {
        "shape": shape,
        "same_joints_uv": same_joints_uv,
        "same_verts_uv": same_verts_uv,
        "left_joints_uv": left_joints_uv,
        "left_verts_uv": left_verts_uv,
        "joint_delta_mm": float(joint_delta_mm.mean()),
        "max_joint_delta_mm": float(joint_delta_mm.max()),
        "image_height": int(height),
        "image_width": int(width),
    }


def collect_candidates(data_dir, scan_count, same_right_layer, left_layer) -> list[dict]:
    paths = sorted(data_dir.glob("seq_*.h5"), key=numeric_key)
    candidates = []
    for path in evenly_sample(paths, min(scan_count, len(paths))):
        with h5py.File(path, "r") as h5_file:
            if "first_img" not in h5_file:
                continue
            decoded = decode_first_frame(h5_file, same_right_layer, left_layer)
        if decoded is not None:
            candidates.append(
                {
                    "path": str(path),
                    "seq": numeric_key(path),
                    **decoded,
                }
            )
    return candidates


def select_quantiles(candidates: list[dict], count: int) -> list[dict]:
    ordered = sorted(candidates, key=lambda item: item["joint_delta_mm"])
    if len(ordered) <= count:
        return ordered
    # Avoid only showing extreme betas: span representative geometry deltas.
    positions = np.linspace(0.15, 0.90, count)
    indices = np.rint(positions * (len(ordered) - 1)).astype(int)
    return [ordered[index] for index in indices]


def crop_limits(record: dict) -> tuple[float, float, float]:
    points = np.concatenate(
        [
            record["same_joints_uv"],
            record["same_verts_uv"],
            record["left_joints_uv"],
            record["left_verts_uv"],
        ],
        axis=0,
    )
    height = record["image_height"]
    width = record["image_width"]
    usable = (
        (points[:, 0] > -0.25 * width)
        & (points[:, 0] < 1.25 * width)
        & (points[:, 1] > -0.25 * height)
        & (points[:, 1] < 1.25 * height)
    )
    points = points[usable]
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    center = (lower + upper) * 0.5
    half = max(float((upper - lower).max()) * 0.66, min(height, width) * 0.07)
    return float(center[0]), float(center[1]), half


def setup_axis(axis, image, crop, title: str) -> None:
    axis.imshow(image)
    cx, cy, half = crop
    height, width = image.shape[:2]
    axis.set_xlim(max(0.0, cx - half), min(float(width), cx + half))
    axis.set_ylim(min(float(height), cy + half), max(0.0, cy - half))
    axis.set_title(title, fontsize=9)
    axis.axis("off")


def add_mesh(axis, verts_uv, joints_uv, faces, color: str) -> None:
    triangles = verts_uv[faces[::5]]
    segments = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    )
    axis.add_collection(
        LineCollection(segments, colors=color, linewidths=0.5, alpha=0.58)
    )
    for start, end in SKELETON:
        axis.plot(
            joints_uv[[start, end], 0],
            joints_uv[[start, end], 1],
            color=color,
            linewidth=2.0,
        )
    axis.scatter(joints_uv[:, 0], joints_uv[:, 1], s=7, c=color)


def render_dataset(dataset: str, records: list[dict], faces, output_path: Path) -> None:
    figure, axes = plt.subplots(len(records), 3, figsize=(12.6, 4.0 * len(records)))
    axes = np.atleast_2d(axes)
    for row, record in enumerate(records):
        with h5py.File(record["path"], "r") as h5_file:
            image = np.asarray(h5_file["first_img"])
        crop = crop_limits(record)
        setup_axis(axes[row, 0], image, crop, f"seq_{record['seq']} | RGB only")
        setup_axis(
            axes[row, 1],
            image,
            crop,
            f"SAME-AS-RIGHT shapedirs | cyan | delta={record['joint_delta_mm']:.1f}mm",
        )
        add_mesh(
            axes[row, 1],
            record["same_verts_uv"],
            record["same_joints_uv"],
            faces,
            SAME_RIGHT_COLOR,
        )
        setup_axis(
            axes[row, 2],
            image,
            crop,
            "independent LEFT shapedirs | magenta",
        )
        add_mesh(
            axes[row, 2],
            record["left_verts_uv"],
            record["left_joints_uv"],
            faces,
            LEFT_COLOR,
        )
    figure.suptitle(
        f"{dataset}: RGB-only left shapedirs comparison (no kp2d used)", fontsize=14
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def json_record(record: dict) -> dict:
    omitted = {
        "shape",
        "same_joints_uv",
        "same_verts_uv",
        "left_joints_uv",
        "left_verts_uv",
    }
    result = {key: value for key, value in record.items() if key not in omitted}
    result["shape"] = np.asarray(record["shape"]).astype(float).tolist()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mano-root", type=Path, default=MANO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--scan-per-dataset", type=int, default=160)
    parser.add_argument("--examples-per-dataset", type=int, default=5)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    same_right_layer, left_layer = make_layers(args.mano_root)
    faces = same_right_layer.th_faces.detach().cpu().numpy()
    report = {
        "method": (
            "RGB-only overlays. kp2d is never read. Samples require frame-0 left MANO "
            "validity and nonzero beta; selection spans shapedirs geometry-delta quantiles."
        ),
        "hot3d_source": "original v6 before left-beta refit",
        "datasets": {},
    }
    for dataset, data_dir in DATASETS.items():
        candidates = collect_candidates(
            data_dir, args.scan_per_dataset, same_right_layer, left_layer
        )
        selected = select_quantiles(candidates, args.examples_per_dataset)
        if not selected:
            report["datasets"][dataset] = {
                "source": str(data_dir),
                "status": "no_nonzero_left_mano_beta",
                "candidate_count": 0,
            }
            continue
        figure_path = args.output_dir / f"{dataset}_rgb_overlay.png"
        render_dataset(dataset, selected, faces, figure_path)
        report["datasets"][dataset] = {
            "source": str(data_dir),
            "status": "rendered",
            "candidate_count": len(candidates),
            "figure": str(figure_path),
            "examples": [json_record(record) for record in selected],
        }

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
