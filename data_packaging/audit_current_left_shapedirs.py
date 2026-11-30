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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.diagnose_hot3d_left_shapedirs import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    SKELETON,
    forward,
    inspect_shapedirs,
    make_left_layers,
    project,
)


CURRENT_DATASETS = {
    "hot3d": Path(
        "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
        "mano_hand_transl_v6_hot3d_left_refit/hot3d/train"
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

OUTPUT_DIR = ROOT / "reports/current_left_shapedirs_audit"
LEGACY_COLOR = "#00d9ff"
CORRECTED_COLOR = "#ff2ca8"
STORED_GT_COLOR = "#ffe600"


def numeric_sequence_key(path: Path) -> int:
    return int(path.stem.removeprefix("seq_"))


def evenly_sample(paths: list[Path], count: int) -> list[Path]:
    if len(paths) <= count:
        return paths
    indices = np.linspace(0, len(paths) - 1, count, dtype=int)
    return [paths[index] for index in indices]


def valid_left_indices(h5_file: h5py.File, require_nonzero_shape: bool) -> np.ndarray:
    valid = np.asarray(h5_file["mask/hand_valid_mask"][:, 0], dtype=bool)
    finite = np.isfinite(np.asarray(h5_file["mano_params_c/shape"][:, 0])).all(axis=-1)
    if require_nonzero_shape:
        nonzero = np.abs(np.asarray(h5_file["mano_params_c/shape"][:, 0])).sum(axis=-1) > 1e-8
        valid &= nonzero
    return np.flatnonzero(valid & finite)


def decode_frame(
    h5_file: h5py.File,
    frame: int,
    legacy_layer,
    corrected_layer,
) -> dict[str, np.ndarray | float]:
    pose = np.concatenate(
        [
            np.asarray(h5_file["mano_params_c/global_orient"][frame, 0]),
            np.asarray(h5_file["mano_params_c/pose"][frame, 0]),
        ]
    )
    shape = np.asarray(h5_file["mano_params_c/shape"][frame, 0])
    transl = np.asarray(h5_file["mano_params_c/transl"][frame, 0])
    intrinsics = np.asarray(h5_file["K_fullimg"])
    stored_uv = np.asarray(h5_file["kp2d"][frame, 0])[..., :2]

    pose_t = torch.from_numpy(pose).float()[None]
    shape_t = torch.from_numpy(shape).float()[None]
    transl_t = torch.from_numpy(transl).float()[None]
    legacy_joints, legacy_verts = forward(legacy_layer, pose_t, shape_t, transl_t)
    corrected_joints, corrected_verts = forward(corrected_layer, pose_t, shape_t, transl_t)

    legacy_joints = legacy_joints[0].numpy()
    legacy_verts = legacy_verts[0].numpy()
    corrected_joints = corrected_joints[0].numpy()
    corrected_verts = corrected_verts[0].numpy()
    legacy_uv = project(legacy_joints, intrinsics)
    corrected_uv = project(corrected_joints, intrinsics)
    bbox = np.asarray(h5_file["bbx_xys"][frame, 0])
    bbox_scale = max(float(bbox[2]), 1.0)
    point_mask = np.isfinite(stored_uv).all(axis=-1)
    point_mask &= np.linalg.norm(stored_uv, axis=-1) > 1e-6
    valid_stored_points = int(point_mask.sum())
    if valid_stored_points:
        legacy_error = np.linalg.norm(
            legacy_uv[point_mask] - stored_uv[point_mask], axis=-1
        )
        corrected_error = np.linalg.norm(
            corrected_uv[point_mask] - stored_uv[point_mask], axis=-1
        )
        legacy_error_px = float(legacy_error.mean())
        corrected_error_px = float(corrected_error.mean())
    else:
        legacy_error_px = float("nan")
        corrected_error_px = float("nan")
    geometry_delta = np.linalg.norm(legacy_joints - corrected_joints, axis=-1) * 1000.0
    return {
        "shape": shape,
        "bbox": bbox,
        "stored_uv": stored_uv,
        "legacy_uv": legacy_uv,
        "legacy_verts_uv": project(legacy_verts, intrinsics),
        "corrected_uv": corrected_uv,
        "corrected_verts_uv": project(corrected_verts, intrinsics),
        "valid_stored_points": valid_stored_points,
        "legacy_error_px": legacy_error_px,
        "corrected_error_px": corrected_error_px,
        "legacy_error_bbox_fraction": float(legacy_error_px / bbox_scale),
        "corrected_error_bbox_fraction": float(corrected_error_px / bbox_scale),
        "mean_joint_delta_mm": float(geometry_delta.mean()),
        "max_joint_delta_mm": float(geometry_delta.max()),
    }


def collect_records(
    dataset: str,
    data_dir: Path,
    samples: int,
    legacy_layer,
    corrected_layer,
) -> tuple[list[dict], dict]:
    paths = sorted(data_dir.glob("seq_*.h5"), key=numeric_sequence_key)
    if not paths:
        raise FileNotFoundError(f"No seq_*.h5 under {data_dir}")

    records = []
    left_valid_frames = 0
    nonzero_left_shape_frames = 0
    for path in evenly_sample(paths, samples):
        with h5py.File(path, "r") as h5_file:
            valid_indices = valid_left_indices(h5_file, require_nonzero_shape=False)
            nonzero_indices = valid_left_indices(h5_file, require_nonzero_shape=True)
            left_valid_frames += int(valid_indices.size)
            nonzero_left_shape_frames += int(nonzero_indices.size)
            candidate_indices = nonzero_indices if nonzero_indices.size else valid_indices
            if not candidate_indices.size:
                continue
            frame = int(candidate_indices[len(candidate_indices) // 2])
            geometry = decode_frame(h5_file, frame, legacy_layer, corrected_layer)
            records.append(
                {
                    "dataset": dataset,
                    "path": str(path),
                    "seq": numeric_sequence_key(path),
                    "frame": frame,
                    **geometry,
                }
            )
    counts = {
        "available_sequences": len(paths),
        "sampled_sequences": min(samples, len(paths)),
        "usable_sequences": len(records),
        "sampled_left_valid_frames": left_valid_frames,
        "sampled_nonzero_left_shape_frames": nonzero_left_shape_frames,
    }
    return records, counts


def select_render_record(
    data_dir: Path,
    records: list[dict],
    legacy_layer,
    corrected_layer,
) -> dict:
    # first_img always corresponds to frame 0. Prefer a valid frame-0 example,
    # ranked by the visible geometry change between the two hypotheses.
    candidates = []
    ordered_paths = sorted(data_dir.glob("seq_*.h5"), key=numeric_sequence_key)
    for path in evenly_sample(ordered_paths, min(120, len(ordered_paths))):
        with h5py.File(path, "r") as h5_file:
            valid = valid_left_indices(h5_file, require_nonzero_shape=False)
            if not valid.size or valid[0] != 0 or "first_img" not in h5_file:
                continue
            geometry = decode_frame(h5_file, 0, legacy_layer, corrected_layer)
            height, width = h5_file["first_img"].shape[:2]
            stored_uv = geometry["stored_uv"]
            inside = (
                np.isfinite(stored_uv).all(axis=-1)
                & (stored_uv[:, 0] >= 0)
                & (stored_uv[:, 0] < width)
                & (stored_uv[:, 1] >= 0)
                & (stored_uv[:, 1] < height)
            )
            geometry["visible_stored_fraction"] = float(inside.mean())
            candidates.append(
                {
                    "dataset": records[0]["dataset"],
                    "path": str(path),
                    "seq": numeric_sequence_key(path),
                    "frame": 0,
                    **geometry,
                }
            )
    if candidates:
        has_nonzero_shape = any(np.abs(item["shape"]).sum() > 1e-8 for item in candidates)
        visible = [item for item in candidates if item["visible_stored_fraction"] >= 0.75]
        pool = visible or candidates
        if has_nonzero_shape:
            best = max(
                pool,
                key=lambda item: (
                    item["visible_stored_fraction"], item["mean_joint_delta_mm"]
                ),
            )
        else:
            best = max(
                pool,
                key=lambda item: (
                    item["visible_stored_fraction"],
                    item["valid_stored_points"],
                    float(item["bbox"][2]),
                ),
            )
        with h5py.File(best["path"], "r") as h5_file:
            return {**best, "image": np.asarray(h5_file["first_img"])}

    # Fallback for an unusual package without a valid first-frame left hand.
    record = max(records, key=lambda item: item["mean_joint_delta_mm"])
    with h5py.File(record["path"], "r") as h5_file:
        if record["frame"] != 0:
            raise RuntimeError(
                f"{record['dataset']}: no valid frame-0 left hand can be rendered from first_img"
            )
        return {**record, "image": np.asarray(h5_file["first_img"])}


def add_mesh(axis, verts_uv, faces, color: str, alpha: float = 0.52) -> None:
    triangles = verts_uv[faces[::6]]
    segments = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    )
    axis.add_collection(
        LineCollection(segments, colors=color, linewidths=0.45, alpha=alpha)
    )


def add_skeleton(axis, joints_uv, color: str, linewidth: float = 1.8) -> None:
    for start, end in SKELETON:
        axis.plot(
            joints_uv[[start, end], 0],
            joints_uv[[start, end], 1],
            color=color,
            linewidth=linewidth,
        )
    axis.scatter(
        joints_uv[:, 0],
        joints_uv[:, 1],
        s=8,
        c=color,
        edgecolors="black",
        linewidths=0.2,
    )


def setup_axis(axis, record: dict, title: str) -> None:
    axis.imshow(record["image"])
    height, width = record["image"].shape[:2]
    point_sets = [record["stored_uv"]]
    if np.abs(record["shape"]).sum() > 1e-8:
        point_sets.extend([record["legacy_uv"], record["corrected_uv"]])
    points = np.concatenate(point_sets, axis=0)
    usable = np.isfinite(points).all(axis=-1)
    usable &= (points[:, 0] > -0.25 * width) & (points[:, 0] < 1.25 * width)
    usable &= (points[:, 1] > -0.25 * height) & (points[:, 1] < 1.25 * height)
    if usable.any():
        lower = points[usable].min(axis=0)
        upper = points[usable].max(axis=0)
        cx, cy = ((lower + upper) * 0.5).tolist()
        half = max(float((upper - lower).max()) * 0.72, min(height, width) * 0.08)
    else:
        cx, cy, size = [float(value) for value in record["bbox"]]
        half = max(size * 0.62, min(height, width) * 0.08)
    axis.set_xlim(max(0.0, cx - half), min(float(width), cx + half))
    axis.set_ylim(min(float(height), cy + half), max(0.0, cy - half))
    axis.set_title(title, fontsize=9)
    axis.axis("off")


def render_montage(selected: dict[str, dict], faces: np.ndarray, output_path: Path) -> None:
    figure, axes = plt.subplots(len(selected), 3, figsize=(13.5, 4.1 * len(selected)))
    for row, (dataset, record) in enumerate(selected.items()):
        if np.abs(record["shape"]).sum() <= 1e-8:
            titles = (
                f"{dataset} seq_{record['seq']} | stored joint GT",
                f"{dataset} | beta is identically zero",
                "SAME-AS-RIGHT == LEFT shapedirs; no MANO-shape supervision",
            )
            for column, title in enumerate(titles):
                setup_axis(axes[row, column], record, title)
                if record["valid_stored_points"]:
                    add_skeleton(
                        axes[row, column], record["stored_uv"], STORED_GT_COLOR
                    )
            continue
        legacy_title = (
            f"{dataset} seq_{record['seq']} | SAME-AS-RIGHT\n"
            f"to stored GT: {record['legacy_error_px']:.2f}px"
        )
        corrected_title = (
            f"{dataset} seq_{record['seq']} | LEFT shapedirs\n"
            f"to stored GT: {record['corrected_error_px']:.2f}px"
        )
        overlay_title = (
            "yellow=stored GT, cyan=same-as-right, magenta=LEFT\n"
            f"hypothesis delta: {record['mean_joint_delta_mm']:.2f}mm"
        )

        setup_axis(axes[row, 0], record, legacy_title)
        add_mesh(axes[row, 0], record["legacy_verts_uv"], faces, LEGACY_COLOR)
        add_skeleton(axes[row, 0], record["stored_uv"], STORED_GT_COLOR)

        setup_axis(axes[row, 1], record, corrected_title)
        add_mesh(axes[row, 1], record["corrected_verts_uv"], faces, CORRECTED_COLOR)
        add_skeleton(axes[row, 1], record["stored_uv"], STORED_GT_COLOR)

        setup_axis(axes[row, 2], record, overlay_title)
        add_skeleton(axes[row, 2], record["stored_uv"], STORED_GT_COLOR, linewidth=2.2)
        add_skeleton(axes[row, 2], record["legacy_uv"], LEGACY_COLOR)
        add_skeleton(axes[row, 2], record["corrected_uv"], CORRECTED_COLOR)

    figure.suptitle(
        "Current training datasets: left GT shapedirs convention audit",
        fontsize=14,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.99))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(records: list[dict], counts: dict) -> dict:
    legacy = np.asarray([record["legacy_error_px"] for record in records])
    corrected = np.asarray([record["corrected_error_px"] for record in records])
    legacy_norm = np.asarray([record["legacy_error_bbox_fraction"] for record in records])
    corrected_norm = np.asarray(
        [record["corrected_error_bbox_fraction"] for record in records]
    )
    delta = np.asarray([record["mean_joint_delta_mm"] for record in records])
    shape_is_zero = counts["sampled_nonzero_left_shape_frames"] == 0
    if shape_is_zero:
        return {
            **counts,
            "verdict": "shape_zero_shapedirs_irrelevant",
            "same_as_right_error_px_median": None,
            "left_shapedirs_error_px_median": None,
            "same_as_right_error_bbox_percent_median": None,
            "left_shapedirs_error_bbox_percent_median": None,
            "left_shapedirs_closer_fraction": None,
            "hypothesis_joint_delta_mm_median": 0.0,
        }
    if float(np.nanmedian(legacy)) + 1e-5 < float(np.nanmedian(corrected)):
        verdict = "same_as_right_shapedirs_matches_stored_gt"
    elif float(np.nanmedian(corrected)) + 1e-5 < float(np.nanmedian(legacy)):
        verdict = "independent_left_shapedirs_matches_stored_gt"
    else:
        verdict = "indistinguishable"
    return {
        **counts,
        "verdict": verdict,
        "same_as_right_error_px_median": float(np.median(legacy)),
        "left_shapedirs_error_px_median": float(np.median(corrected)),
        "same_as_right_error_bbox_percent_median": float(np.median(legacy_norm) * 100.0),
        "left_shapedirs_error_bbox_percent_median": float(
            np.median(corrected_norm) * 100.0
        ),
        "left_shapedirs_closer_fraction": float(np.mean(corrected < legacy)),
        "hypothesis_joint_delta_mm_median": float(np.median(delta)),
    }


def jsonable_record(record: dict) -> dict:
    omitted = {
        "image",
        "shape",
        "bbox",
        "stored_uv",
        "legacy_uv",
        "legacy_verts_uv",
        "corrected_uv",
        "corrected_verts_uv",
    }
    result = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in record.items()
        if key not in omitted
    } | {"shape": np.asarray(record["shape"]).astype(float).tolist()}
    if np.abs(record["shape"]).sum() <= 1e-8:
        for key in (
            "legacy_error_px",
            "corrected_error_px",
            "legacy_error_bbox_fraction",
            "corrected_error_bbox_fraction",
        ):
            result[key] = None
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--samples-per-dataset", type=int, default=80)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    legacy_layer, corrected_layer = make_left_layers(args.mano_root)
    faces = legacy_layer.th_faces.detach().cpu().numpy()
    summaries = {}
    selected = {}
    for dataset, data_dir in CURRENT_DATASETS.items():
        records, counts = collect_records(
            dataset,
            data_dir,
            args.samples_per_dataset,
            legacy_layer,
            corrected_layer,
        )
        if not records:
            raise RuntimeError(f"No usable left-hand records found for {dataset}")
        summaries[dataset] = summarize(records, counts)
        selected[dataset] = select_render_record(
            data_dir,
            records,
            legacy_layer,
            corrected_layer,
        )

    figure_path = args.output_dir / "left_gt_shapedirs_montage.png"
    render_montage(selected, faces, figure_path)
    report = {
        "scope": {
            "active_experiments": [
                "mix50_direct_mano0_show3d_hot3d_left_refit_tune1_lr1p75e4",
                "mix50_direct_mano0_show3d_hot3d_left_refit_tune1_lr2e4",
            ],
            "datasets": {key: str(value) for key, value in CURRENT_DATASETS.items()},
        },
        "hypotheses": {
            "same_as_right": "installed LEFT MANO asset unchanged",
            "left_shapedirs": "installed LEFT MANO shapedirs[:, 0, :] multiplied by -1",
        },
        "shapedirs_asset_check": inspect_shapedirs(args.mano_root),
        "metric_note": (
            "Errors are decoded 21-joint reprojection errors to packaged kp2d. "
            "This tests package/runtime convention exactly; kp2d may itself have "
            "been produced from MANO and is not always independent image evidence."
        ),
        "datasets": summaries,
        "selected_examples": {
            dataset: jsonable_record(record) for dataset, record in selected.items()
        },
        "figure": str(figure_path),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
