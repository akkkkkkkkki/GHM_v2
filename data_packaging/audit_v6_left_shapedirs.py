from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.diagnose_hot3d_left_shapedirs import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    SKELETON,
    forward,
    make_left_layers,
    project,
    wrist_align,
)

DEFAULT_V6_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v6"
)
DEFAULT_OUTPUT_DIR = ROOT / "reports/v6_left_shapedirs_audit"
DATASETS = ("arctic", "oakink2clip", "taco", "h2o", "hoi4d")


def numeric_sequence_key(path: Path) -> int:
    return int(path.stem.removeprefix("seq_"))


def decode_path(value) -> Path:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return Path(str(value))


def sample_paths(paths: list[Path], count: int) -> list[Path]:
    if len(paths) <= count:
        return paths
    indices = np.linspace(0, len(paths) - 1, count, dtype=int)
    return [paths[index] for index in indices]


def load_record(path: Path, current_layer, fixed_layer) -> dict | None:
    with h5py.File(path, "r") as h5_file:
        valid = np.asarray(h5_file["mask/hand_valid_mask"][:, 0], dtype=bool)
        shapes = np.asarray(h5_file["mano_params_c/shape"][:, 0])
        candidates = np.flatnonzero(valid & (np.abs(shapes).sum(axis=-1) > 0))
        if not candidates.size:
            return None
        frame = int(candidates[len(candidates) // 2])
        image_path = decode_path(h5_file["image_paths"][frame])
        if not image_path.is_file():
            return None

        pose = np.concatenate(
            [
                h5_file["mano_params_c/global_orient"][frame, 0],
                h5_file["mano_params_c/pose"][frame, 0],
            ]
        )
        shape = np.asarray(h5_file["mano_params_c/shape"][frame, 0])
        transl = np.asarray(h5_file["mano_params_c/transl"][frame, 0])
        intrinsics = np.asarray(h5_file["K_fullimg"])
        target_uv = np.asarray(h5_file["kp2d"][frame, 0])[..., :2]
        bbox = np.asarray(h5_file["bbx_xys"][frame, 0])

    pose_t = torch.from_numpy(pose).float()[None]
    shape_t = torch.from_numpy(shape).float()[None]
    transl_t = torch.from_numpy(transl).float()[None]
    joints_current, verts_current = forward(current_layer, pose_t, shape_t, transl_t)
    joints_fixed, verts_fixed = forward(fixed_layer, pose_t, shape_t, transl_t)
    joints_fixed, verts_fixed = wrist_align(joints_current, joints_fixed, verts_fixed)

    joints_current = joints_current[0].numpy()
    verts_current = verts_current[0].numpy()
    joints_fixed = joints_fixed[0].numpy()
    verts_fixed = verts_fixed[0].numpy()
    joints_current_uv = project(joints_current, intrinsics)
    verts_current_uv = project(verts_current, intrinsics)
    joints_fixed_uv = project(joints_fixed, intrinsics)
    verts_fixed_uv = project(verts_fixed, intrinsics)
    return {
        "path": str(path),
        "seq": numeric_sequence_key(path),
        "frame": frame,
        "image_path": str(image_path),
        "bbox": bbox,
        "shape": shape,
        "joints_current_uv": joints_current_uv,
        "verts_current_uv": verts_current_uv,
        "joints_fixed_uv": joints_fixed_uv,
        "verts_fixed_uv": verts_fixed_uv,
        "mean_joint_delta_mm": float(
            np.linalg.norm(joints_current - joints_fixed, axis=-1).mean() * 1000.0
        ),
        "current_to_stored_kp2d_px": float(
            np.linalg.norm(joints_current_uv - target_uv, axis=-1).mean()
        ),
        "fixed_to_stored_kp2d_px": float(
            np.linalg.norm(joints_fixed_uv - target_uv, axis=-1).mean()
        ),
    }


def draw(axis, image, verts_uv, joints_uv, faces, color, title, bbox) -> None:
    axis.imshow(image)
    triangles = verts_uv[faces[::6]]
    segments = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    )
    axis.add_collection(LineCollection(segments, colors=color, linewidths=0.45, alpha=0.5))
    for start, end in SKELETON:
        axis.plot(
            joints_uv[[start, end], 0],
            joints_uv[[start, end], 1],
            color=color,
            linewidth=1.8,
        )
    axis.scatter(joints_uv[:, 0], joints_uv[:, 1], s=7, c=color)
    cx, cy, size = [float(value) for value in bbox]
    half = max(size * 0.72, 100.0)
    axis.set_xlim(cx - half, cx + half)
    axis.set_ylim(cy + half, cy - half)
    axis.set_title(title, fontsize=9)
    axis.axis("off")


def aggregate(records: list[dict]) -> dict:
    joint_delta = np.asarray([record["mean_joint_delta_mm"] for record in records])
    current_error = np.asarray([record["current_to_stored_kp2d_px"] for record in records])
    fixed_error = np.asarray([record["fixed_to_stored_kp2d_px"] for record in records])
    return {
        "samples": len(records),
        "joint_delta_mm_median": float(np.median(joint_delta)),
        "joint_delta_mm_p90": float(np.percentile(joint_delta, 90)),
        "current_to_stored_kp2d_px_median": float(np.median(current_error)),
        "fixed_to_stored_kp2d_px_median": float(np.median(fixed_error)),
        "fixed_closer_to_stored_kp2d_fraction": float(np.mean(fixed_error < current_error)),
        "warning": (
            "Stored kp2d is not independent evidence: it may have been generated by "
            "the same uncorrected MANO runtime."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v6-root", type=Path, default=DEFAULT_V6_ROOT)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--samples-per-dataset", type=int, default=80)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    current_layer, fixed_layer = make_left_layers(args.mano_root)
    faces = current_layer.th_faces.detach().cpu().numpy()
    all_records: dict[str, list[dict]] = {}
    selected: dict[str, dict] = {}
    for dataset in DATASETS:
        paths = sorted((args.v6_root / dataset / "train").glob("seq_*.h5"), key=numeric_sequence_key)
        records = []
        for path in sample_paths(paths, args.samples_per_dataset):
            record = load_record(path, current_layer, fixed_layer)
            if record is not None:
                records.append(record)
        if not records:
            raise RuntimeError(f"No usable left-hand samples found for {dataset}")
        all_records[dataset] = records
        ordered = sorted(records, key=lambda item: item["mean_joint_delta_mm"])
        selected[dataset] = ordered[int(round(0.75 * (len(ordered) - 1)))]

    figure, axes = plt.subplots(len(DATASETS), 3, figsize=(13.5, 4.4 * len(DATASETS)))
    for row, dataset in enumerate(DATASETS):
        record = selected[dataset]
        image = np.asarray(Image.open(record["image_path"]).convert("RGB"))
        draw(
            axes[row, 0],
            image,
            record["verts_current_uv"],
            record["joints_current_uv"],
            faces,
            "#00d9ff",
            f"{dataset} seq_{record['seq']} current",
            record["bbox"],
        )
        draw(
            axes[row, 1],
            image,
            record["verts_fixed_uv"],
            record["joints_fixed_uv"],
            faces,
            "#ff2ca8",
            f"{dataset} seq_{record['seq']} fixed x shapedirs",
            record["bbox"],
        )
        draw(
            axes[row, 2],
            image,
            record["verts_current_uv"],
            record["joints_current_uv"],
            faces,
            "#00d9ff",
            (
                f"overlay; geometry delta={record['mean_joint_delta_mm']:.1f} mm\n"
                "cyan=current, magenta=fixed"
            ),
            record["bbox"],
        )
        triangles = record["verts_fixed_uv"][faces[::6]]
        segments = np.concatenate(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
        )
        axes[row, 2].add_collection(
            LineCollection(segments, colors="#ff2ca8", linewidths=0.45, alpha=0.5)
        )
        for start, end in SKELETON:
            axes[row, 2].plot(
                record["joints_fixed_uv"][[start, end], 0],
                record["joints_fixed_uv"][[start, end], 1],
                color="#ff2ca8",
                linewidth=1.8,
            )

    figure.suptitle(
        "GENHAND v6 left MANO shapedirs audit (75th-percentile geometry-change examples)",
        fontsize=14,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    figure_path = args.output_dir / "current_vs_fixed_montage.png"
    figure.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    summary = {
        "figure": str(figure_path),
        "method": (
            "Evenly sample train sequences, use the middle valid left-hand frame, "
            "negate only LEFT shapedirs x, and wrist-align fixed geometry to current."
        ),
        "datasets": {dataset: aggregate(records) for dataset, records in all_records.items()},
        "selected_examples": {
            dataset: {
                key: (
                    value.tolist()
                    if isinstance(value, np.ndarray)
                    else value
                )
                for key, value in record.items()
                if key
                not in {
                    "joints_current_uv",
                    "verts_current_uv",
                    "joints_fixed_uv",
                    "verts_fixed_uv",
                    "bbox",
                }
            }
            for dataset, record in selected.items()
        },
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
