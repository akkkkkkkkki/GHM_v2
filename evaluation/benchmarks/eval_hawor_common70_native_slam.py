#!/usr/bin/env python3
"""Score common70 HaWoR hands with HaWoR's predicted HOT3D camera.

HaWoR estimates camera motion in independent 1000-frame chunks.  The full
common70 result follows its released evaluator and uses one fixed, no-scale GT
SE(3) gauge alignment per chunk.  The report also includes a strict subset of
clips contained in one chunk; there the W/WA Sim(3) metric is invariant to that
fixed gauge, and the raw predicted trajectory is scored directly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.h5_sample import (  # noqa: E402
    load_eval_sample,
    override_bbox_from_sample,
    override_gt_from_sample,
)
from script.eval_metrics.hawor_hot3d_sample import sample_hand_valid_mask  # noqa: E402
from script.eval_metrics.hawor_camera_timestamps import timestamp_join, sample_camera  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    geom_from_params,
    load_mano_params,
    masked_world_mpjpe_metrics_mm,
    maybe_squeeze_batch,
    sequence_extrinsics,
    to_tensor,
    uses_hot3d_corrected_left_gt,
)


DEFAULT_VIDEO_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_testset_export"
)
DEFAULT_SLAM_ROOT = ROOT / "outputs/hawor_hot3d_native_slam"
HANDS = ("left", "right")
HAND_TO_INDEX = {name: index for index, name in enumerate(HANDS)}
SLAM_CHUNK = 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate common70 HaWoR hands with predicted HaWoR SLAM."
    )
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--slam-root", type=Path, default=DEFAULT_SLAM_ROOT)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--seq-manifest", type=Path,
                        help="Optional JSON with seqs to select, retaining original prediction provenance")
    parser.add_argument("--timestamp-sample-root", type=Path,
                        help="seq_N/inputs/detector/sample.pt root containing meta.raw_timestamp_ns")
    parser.add_argument("--geometry-output-root", type=Path,
                        help="Optional fresh directory for timestamp-corrected world geometry and exact masks")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def quaternion_to_matrix_xyzw(quaternion: torch.Tensor) -> torch.Tensor:
    """Convert HaWoR's stored xyzw quaternion to rotation matrices."""

    x, y, z, w = torch.unbind(quaternion.double(), -1)
    norm = (quaternion.double() ** 2).sum(dim=-1)
    scale = 2.0 / norm
    matrix = torch.stack(
        (
            1 - scale * (y * y + z * z),
            scale * (x * y - z * w),
            scale * (x * z + y * w),
            scale * (x * y + z * w),
            1 - scale * (x * x + z * z),
            scale * (y * z - x * w),
            scale * (x * z - y * w),
            scale * (y * z + x * w),
            1 - scale * (x * x + y * y),
        ),
        dim=-1,
    )
    return matrix.reshape(-1, 3, 3).float()


def rigid_align_no_scale(
    source: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit R,t such that R @ source + t approximates target."""

    x = source.double()
    y = target.double()
    mu_x = x.mean(dim=0)
    mu_y = y.mean(dim=0)
    covariance = (y - mu_y).T @ (x - mu_x) / len(x)
    u, _, vh = torch.linalg.svd(covariance)
    correction = torch.eye(3, dtype=torch.double)
    if torch.det(u) * torch.det(vh) < 0:
        correction[-1, -1] = -1
    rotation = u @ correction @ vh
    translation = mu_y - rotation @ mu_x
    return rotation.float(), translation.float()


def load_gt_c2w(video_dir: Path, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    with (video_dir / "head_pose.pkl").open("rb") as stream:
        head_to_world = torch.from_numpy(np.asarray(pickle.load(stream))).float()
    with (video_dir / "ego_extrinsics.pkl").open("rb") as stream:
        camera_to_head = torch.from_numpy(np.asarray(pickle.load(stream))).float()
    rotation_90 = torch.tensor(
        [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=torch.float32,
    )
    camera_to_world = torch.einsum(
        "tij,jk->tik", torch.einsum("tij,tjk->tik", head_to_world, camera_to_head), rotation_90
    )
    if len(camera_to_world) < length:
        raise ValueError(
            f"{video_dir.name}: GT camera length {len(camera_to_world)} < {length}"
        )
    return camera_to_world[:length, :3, :3], camera_to_world[:length, :3, 3]


def slam_path(slam_root: Path, video: str, start: int, end: int) -> Path:
    name = f"hawor_slam_w_scale_{start}_{end}.npz"
    candidates = (
        slam_root / video / "preprocess/SLAM" / name,
        slam_root / video / "SLAM" / name,
        slam_root / video / name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Missing HaWoR SLAM cache; checked: " + ", ".join(map(str, candidates)))


def load_slam_trajectories(
    *, slam_root: Path, video_dir: Path, length: int
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[str],
]:
    gt_rotation, gt_translation = load_gt_c2w(video_dir, length)
    raw_rotations: list[torch.Tensor] = []
    raw_translations: list[torch.Tensor] = []
    aligned_rotations: list[torch.Tensor] = []
    aligned_translations: list[torch.Tensor] = []
    paths: list[str] = []
    for start in range(0, length, SLAM_CHUNK):
        end = min(length, start + SLAM_CHUNK)
        path = slam_path(slam_root, video_dir.name, start, end)
        with np.load(path, allow_pickle=False) as data:
            trajectory = torch.from_numpy(np.asarray(data["traj"])).float()
            scale = float(np.asarray(data["scale"]).item())
        if tuple(trajectory.shape) != (end - start, 7):
            raise ValueError(
                f"{path}: expected trajectory {(end - start, 7)}, got {tuple(trajectory.shape)}"
            )
        translation = trajectory[:, :3] * scale
        rotation = quaternion_to_matrix_xyzw(trajectory[:, 3:])
        gauge_r, gauge_t = rigid_align_no_scale(
            translation, gt_translation[start:end]
        )
        raw_rotations.append(rotation)
        raw_translations.append(translation)
        aligned_rotations.append(torch.einsum("ij,tjk->tik", gauge_r, rotation))
        aligned_translations.append(
            torch.einsum("ij,tj->ti", gauge_r, translation) + gauge_t
        )
        paths.append(str(path))
    return (
        torch.cat(raw_rotations)[:length],
        torch.cat(raw_translations)[:length],
        torch.cat(aligned_rotations)[:length],
        torch.cat(aligned_translations)[:length],
        gt_rotation,
        gt_translation,
        paths,
    )


def transform_points(
    points: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor
) -> torch.Tensor:
    return torch.einsum("tij,thnj->thni", rotation, points) + translation[:, None, None, :]


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for metric in ("w", "wa"):
        value_key = f"{metric}_mpjpe_mm"
        count_key = f"{metric}_valid_hand_frames"
        pairs = [
            (float(row[value_key]), int(row[count_key]))
            for row in rows
            if row.get(value_key) is not None and int(row.get(count_key, 0)) > 0
        ]
        count = sum(weight for _, weight in pairs)
        result[value_key] = (
            sum(value * weight for value, weight in pairs) / count if count else None
        )
        result[count_key] = count
    result["valid_hand_frames"] = sum(
        int(row.get("valid_hand_frames", 0)) for row in rows
    )
    result["protocol_valid_hand_frames"] = sum(
        int(row.get("protocol_valid_hand_frames", 0)) for row in rows
    )
    result["gt_valid_hand_frames"] = sum(
        int(row.get("gt_valid_hand_frames", 0)) for row in rows
    )
    return result


def per_hand_metrics(
    pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor
) -> dict[str, dict[str, Any]]:
    result = {}
    for hand, hand_index in HAND_TO_INDEX.items():
        mask = torch.zeros_like(valid)
        mask[:, hand_index] = valid[:, hand_index]
        result[hand] = masked_world_mpjpe_metrics_mm(pred, gt, mask)
        result[hand]["valid_hand_frames"] = int(mask.sum().item())
    return result


def aggregate_per_hand(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        hand: aggregate([row["per_hand"][hand] for row in rows]) for hand in HANDS
    }


def sample_meta(row: dict[str, Any]) -> tuple[Path, str]:
    path_value = row.get("gt_sample_path") or row.get("gt_h5_path") or row.get("h5_path")
    if not isinstance(path_value, str):
        raise ValueError(f"seq_{row.get('seq')}: missing GT H5 path")
    path = Path(path_value).expanduser().resolve()
    import h5py

    with h5py.File(path, "r") as handle:
        recording = str(handle["meta"].attrs["hot3d_sequence_id"])
    return path, recording


def clip_timestamps(sample, seq, root, length, recording):
    timestamp_sample = sample
    source = sample.get("sample_path")
    if root is not None:
        source = str(root / f"seq_{seq}/inputs/detector/sample.pt")
        timestamp_sample = torch_load(Path(source))
    meta = timestamp_sample.get("meta", {})
    if meta.get("hot3d_sequence_id") != recording:
        raise ValueError(f"seq_{seq}: timestamp source recording mismatch")
    if "raw_timestamp_ns" not in meta:
        raise ValueError(f"seq_{seq}: missing raw_timestamp_ns; supply --timestamp-sample-root. No pose-based fallback.")
    values = torch.as_tensor(meta["raw_timestamp_ns"]).cpu().numpy()
    if values.shape != (length,):
        raise ValueError(f"seq_{seq}: timestamp length mismatch")
    return values, source


def main() -> None:
    args = parse_args()
    if args.geometry_output_root is not None:
        if args.output_json.exists() or args.geometry_output_root.exists():
            raise FileExistsError("Geometry export requires fresh output paths")
        args.geometry_output_root.mkdir(parents=True)
    source_path = args.source_report.expanduser().resolve()
    prediction_root = args.prediction_root.expanduser().resolve()
    video_root = args.video_root.expanduser().resolve()
    slam_root = args.slam_root.expanduser().resolve()
    report = load_json(source_path)
    source_hash = sha256(source_path)
    rows = report.get("per_seq")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Source report has no per_seq rows")
    seqs = [str(row["seq"]) for row in rows]
    if seqs != [str(value) for value in report.get("seqs", [])]:
        raise ValueError("Source report per_seq order does not match seqs")
    if args.seq_manifest is not None:
        wanted = [str(s) for s in load_json(args.seq_manifest)["seqs"]]
        if len(set(wanted)) != len(wanted) or not set(wanted).issubset(seqs):
            raise ValueError("Invalid sequence selection")
        by_seq = {str(r["seq"]): r for r in rows}
        rows = [by_seq[s] for s in wanted]
        seqs = wanted

    metadata = {str(row["seq"]): sample_meta(row) for row in rows}

    rows_by_recording: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_recording[metadata[str(row["seq"])][1]].append(row)

    device = torch.device(args.device)
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device).eval()
    camera_cache: dict[str, tuple[torch.Tensor, ...]] = {}
    slam_files: dict[str, list[str]] = {}
    result_rows: list[dict[str, Any]] = []
    max_pose_join_rotation_error = 0.0
    max_pose_join_translation_error = 0.0

    for recording, recording_rows in rows_by_recording.items():
        video_dir = video_root / recording
        length = len(list((video_dir / "extracted_images").glob("*.jpg")))
        if length <= 0:
            raise FileNotFoundError(video_dir / "extracted_images/*.jpg")
        with (video_dir / "tt_list.pkl").open("rb") as stream:
            full_timestamps = np.asarray(pickle.load(stream), dtype=np.int64)
        if len(full_timestamps) != length:
            raise ValueError(f"{recording}: timestamps/images length mismatch")
        raw_r, raw_t, aligned_r, aligned_t, gt_r, gt_t, paths = load_slam_trajectories(
            slam_root=slam_root, video_dir=video_dir, length=length
        )
        camera_cache[recording] = (raw_r, raw_t, aligned_r, aligned_t, gt_r, gt_t)
        slam_files[recording] = paths

        for row in recording_rows:
            seq = str(row["seq"])
            gt_path, _ = metadata[seq]

            sample_path_value = row.get("sample_path") or row.get("h5_path")
            if not isinstance(sample_path_value, str):
                raise ValueError(f"seq_{seq}: missing sample path")
            sample = load_eval_sample(Path(sample_path_value))
            gt_sample_value = row.get("gt_sample_path") or row.get("gt_h5_path")
            if isinstance(gt_sample_value, str):
                sample = override_gt_from_sample(sample, Path(gt_sample_value))
            bbox_value = row.get("bbox_sample_path") or row.get("bbox_h5_path")
            if isinstance(bbox_value, str):
                sample = override_bbox_from_sample(sample, Path(bbox_value))
            length_clip = int(sample.get("length", len(sample["bbx_xys"])))
            bbx = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)[:length_clip]
            gt_valid = sample_hand_valid_mask(sample, bbx, length_clip)
            protocol_valid = gt_valid & torch.isfinite(bbx).all(dim=-1) & (bbx[..., 2] > 1.0)

            if "mano_params_w" not in sample:
                raise KeyError(f"seq_{seq}: authoritative GT has no mano_params_w")
            gt_params = load_mano_params(sample["mano_params_w"], device)
            gt_geom = geom_from_params(
                endecoder,
                gt_params,
                corrected_left=uses_hot3d_corrected_left_gt(sample, "hot3d"),
            )
            gt_joints_w = canonicalize_mano21_joints(
                gt_geom["joints"][:length_clip], gt_geom["verts"][:length_clip]
            )
            t_w2c = sequence_extrinsics(sample["T_w2c_raw"], length_clip, torch.device("cpu"))
            raw_r, raw_t, aligned_r, aligned_t, full_gt_r, full_gt_t = camera_cache[
                recording
            ]
            timestamps, timestamp_source = clip_timestamps(
                sample, seq, args.timestamp_sample_root, length_clip, recording)
            join = timestamp_join(timestamps, full_timestamps, chunk_size=SLAM_CHUNK)
            frame_ids = np.asarray(join["lower_frame_ids"])
            upper_ids = np.asarray(join["upper_frame_ids"])
            exact = np.asarray(join["exact"])
            # GT poses validate exact timestamp joins, never choose their indices
            # or substitute for the predicted camera at missing timestamps.
            clip_c2w = torch.linalg.inv(t_w2c.double()).float()
            join_r_error = float(torch.linalg.norm(full_gt_r[frame_ids[exact]] - clip_c2w[exact, :3, :3], dim=(-2,-1)).max()) if exact.any() else 0.
            join_t_error = float(torch.linalg.norm(full_gt_t[frame_ids[exact]] - clip_c2w[exact, :3, 3], dim=-1).max()) if exact.any() else 0.
            if max(join_r_error, join_t_error) > 1e-4:
                raise ValueError(f"seq_{seq}: exact-timestamp GT camera validation failed")
            max_pose_join_rotation_error = max(
                max_pose_join_rotation_error, join_r_error
            )
            max_pose_join_translation_error = max(
                max_pose_join_translation_error, join_t_error
            )

            prediction_path = prediction_root / f"seq_{seq}" / "predict_output.pt"
            prediction = torch_load(prediction_path)
            provenance = prediction.get("common70_provenance", {})
            if provenance.get("source_report_sha256") != source_hash:
                raise ValueError(f"seq_{seq}: prediction provenance does not match source report")
            if str(provenance.get("seq")) != seq:
                raise ValueError(f"seq_{seq}: prediction provenance has the wrong sequence")
            pred_joints_c = canonicalize_mano21_joints(
                torch.as_tensor(prediction["pred_geom_c"]["joints"]).float()[:length_clip],
                torch.as_tensor(prediction["pred_geom_c"]["verts"]).float()[:length_clip],
            )
            pred_valid = torch.as_tensor(prediction["valid"]).bool()[:length_clip]
            valid = gt_valid & pred_valid
            observed_counts = {
                "gt_valid_hand_frames": int(gt_valid.sum().item()),
                "protocol_valid_hand_frames": int(protocol_valid.sum().item()),
                "valid_hand_frames": int(valid.sum().item()),
            }
            for key, observed in observed_counts.items():
                expected = int(row.get(key, observed))
                if observed != expected:
                    raise ValueError(
                        f"seq_{seq}: {key} changed from source report: "
                        f"expected={expected}, observed={observed}"
                    )

            sampled_r, sampled_t = sample_camera(aligned_r, aligned_t, join)
            pred_world = transform_points(pred_joints_c, sampled_r, sampled_t)
            if args.geometry_output_root is not None:
                torch.save({"schema": "hawor_timestamp_world_geometry_v1", "seq": seq,
                            "source_report_sha256": source_hash,
                            "prediction_path": str(prediction_path),
                            "pred_world": pred_world.cpu(), "gt_world": gt_joints_w.cpu(),
                            "gt_valid": gt_valid.cpu(), "protocol_valid": protocol_valid.cpu(),
                            "valid": valid.cpu(), "timestamp_mapping": join},
                           args.geometry_output_root / f"seq_{seq}.pt")
            metrics = masked_world_mpjpe_metrics_mm(pred_world, gt_joints_w, valid)
            metrics["valid_hand_frames"] = int(valid.sum().item())
            anchor_requested = protocol_valid & protocol_valid[:1]
            anchor_valid = valid & anchor_requested
            anchor_metrics = masked_world_mpjpe_metrics_mm(
                pred_world, gt_joints_w, anchor_valid
            )
            anchor_metrics.update(
                {
                    "requested_hand_frames": int(anchor_requested.sum().item()),
                    "protocol_valid_hand_frames": int(
                        anchor_requested.sum().item()
                    ),
                    "gt_valid_hand_frames": int(anchor_requested.sum().item()),
                    "valid_hand_frames": int(anchor_valid.sum().item()),
                    "per_hand": per_hand_metrics(
                        pred_world, gt_joints_w, anchor_valid
                    ),
                }
            )
            crosses_chunk = int(frame_ids[0] // SLAM_CHUNK) != int(upper_ids[-1] // SLAM_CHUNK)
            raw_metrics = None
            if not crosses_chunk:
                sampled_raw_r, sampled_raw_t = sample_camera(raw_r, raw_t, join)
                pred_world_raw = transform_points(pred_joints_c, sampled_raw_r, sampled_raw_t)
                raw_metrics = masked_world_mpjpe_metrics_mm(
                    pred_world_raw, gt_joints_w, valid
                )
                raw_metrics["valid_hand_frames"] = int(valid.sum().item())
                raw_metrics["per_hand"] = per_hand_metrics(
                    pred_world_raw, gt_joints_w, valid
                )
                for key in ("w_mpjpe_mm", "wa_mpjpe_mm"):
                    if metrics[key] is not None and raw_metrics[key] is not None:
                        if abs(float(metrics[key]) - float(raw_metrics[key])) > 1e-3:
                            raise ValueError(
                                f"seq_{seq}: fixed-gauge invariance failed for {key}: "
                                f"aligned={metrics[key]} raw={raw_metrics[key]}"
                            )

            result_rows.append(
                {
                    "seq": seq,
                    "recording": recording,
                    "full_frame_start": int(frame_ids[0]),
                    "full_frame_end": int(upper_ids[-1]),
                    "timestamp_mapping": {**join, "timestamp_source": timestamp_source,
                                          "interpolated_video_frames": int((~exact).sum()),
                                          "interpolated_valid_hand_frames": int(valid[~exact].sum())},
                    "crosses_slam_chunk": crosses_chunk,
                    "prediction_path": str(prediction_path),
                    "gt_h5_path": str(gt_path),
                    "gt_valid_hand_frames": observed_counts["gt_valid_hand_frames"],
                    "protocol_valid_hand_frames": observed_counts[
                        "protocol_valid_hand_frames"
                    ],
                    **metrics,
                    "per_hand": per_hand_metrics(pred_world, gt_joints_w, valid),
                    "first_frame_shared_yolo": anchor_metrics,
                    "raw_slam_single_chunk_metrics": raw_metrics,
                }
            )

    order = {seq: index for index, seq in enumerate(seqs)}
    result_rows.sort(key=lambda row: order[row["seq"]])
    single_chunk_rows = [row for row in result_rows if not row["crosses_slam_chunk"]]
    single_chunk_raw_rows = []
    for row in single_chunk_rows:
        raw = row["raw_slam_single_chunk_metrics"]
        if not isinstance(raw, dict):
            raise TypeError(f"seq_{row['seq']}: missing raw single-chunk metrics")
        single_chunk_raw_rows.append(
            {
                **row,
                **raw,
                "per_hand": raw["per_hand"],
            }
        )
    output = {
        "schema": "hawor_hot3d_native_slam_timestamp_v2",
        "seqs": seqs,
        "source_report": str(source_path),
        "source_report_sha256": source_hash,
        "prediction_root": str(prediction_root),
        "geometry_output_root": str(args.geometry_output_root) if args.geometry_output_root else None,
        "video_root": str(video_root),
        "slam_root": str(slam_root),
        "camera_source": "HaWoR masked DROID-SLAM with Metric3D scale",
        "camera_gauge": (
            "released HaWoR protocol: one fixed no-scale GT SE(3) alignment per "
            "independent 1000-frame SLAM chunk"
        ),
        "prediction_route": "HaWoR camera-space MANO21 projected by predicted SLAM c2w",
        "gt_target_route": (
            "packaged HOT3D mano_params_w defines GT world joints; T_w2c_raw is "
            "used only to validate exact timestamp matches, not choose frame indices"
        ),
        "world_alignment_schema": "per_hand_first_two_valid_w_wa_sim3_c0_v2",
        "frame_mapping": {
            "rule": (
                "per-frame raw_timestamp_ns joined to full-video tt_list.pkl; missing timestamps "
                "use predicted-camera translation interpolation and rotation SLERP within one SLAM chunk; "
                "no extrapolation or cross-chunk interpolation; maximum gap 100ms"
            ),
            "interpolated_video_frames": sum(r["timestamp_mapping"]["interpolated_video_frames"] for r in result_rows),
            "interpolated_valid_hand_frames": sum(r["timestamp_mapping"]["interpolated_valid_hand_frames"] for r in result_rows),
            "max_exact_timestamp_rotation_disagreement_frobenius": (
                max_pose_join_rotation_error
            ),
            "max_exact_timestamp_translation_disagreement_m": (
                max_pose_join_translation_error
            ),
        },
        "aggregate": aggregate(result_rows),
        "per_hand": aggregate_per_hand(result_rows),
        "per_seq": result_rows,
        "first_frame_shared_yolo": {
            "require_valid_first_frame": True,
            "requested_hand_frames": sum(
                int(row["first_frame_shared_yolo"]["requested_hand_frames"])
                for row in result_rows
            ),
            "aggregate": aggregate(
                [row["first_frame_shared_yolo"] for row in result_rows]
            ),
            "per_hand": aggregate_per_hand(
                [row["first_frame_shared_yolo"] for row in result_rows]
            ),
        },
        "single_slam_chunk": {
            "num_seqs": len(single_chunk_rows),
            "seqs": [row["seq"] for row in single_chunk_rows],
            "aggregate": aggregate(single_chunk_raw_rows),
            "per_hand": aggregate_per_hand(single_chunk_raw_rows),
            "note": (
                "Raw HaWoR SLAM is scored without GT gauge alignment. Because each clip "
                "stays inside one SLAM chunk, W/WA is invariant to the omitted fixed gauge."
            ),
        },
        "slam_files": slam_files,
    }
    output_path = args.output_json.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(output_path)


if __name__ == "__main__":
    main()
