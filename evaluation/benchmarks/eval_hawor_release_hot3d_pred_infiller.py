#!/usr/bin/env python3
"""Closest public reconstruction of HaWoR Table 4(b) on native HOT3D.

The released repository does not contain the Table 4(b) evaluator.  This
script connects the two released pieces without using GT MANO as infiller
context:

1. load HaWoR's cached GT-projected HOT3D tracks;
2. run the released HaWoR image regressor on every visible track chunk;
3. transform those predicted camera-space MANO parameters to world space;
4. fill GT-invisible, two-sided gaps with Last Pose, LERP, or the released
   120-frame infiller; and
5. report missing-frame PA plus the released 100-frame W/WA interpretations.

Camera-space predictions are cached separately from metric evaluation so the
same expensive frontend can be reused with GT or HaWoR-SLAM cameras.  The
report also records visible-frame and immediate-endpoint PA; visible PA should
be close to the paper's 4.79 mm before a 6.22 mm infiller comparison is
meaningful.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.eval_metrics import eval_hawor_release_hot3d_infiller as base  # noqa: E402
from script.eval_metrics.eval_hawor_release_hot3d_pa import (  # noqa: E402
    load_model as load_hand_model,
)


DEFAULT_HAWOR_ROOT = Path("/inspire/hdd/project/robot-dna/ky26130/HaWoR")
DEFAULT_VIDEO_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_testset_export"
)
DEFAULT_NATIVE_ROOT = ROOT / "outputs/hawor_hot3d_native_slam"
DEFAULT_PREDICTION_ROOT = ROOT / "outputs/hawor_release_hot3d_pred_context"
DEFAULT_OUTPUT_ROOT = ROOT / "reports/hawor_release_hot3d_pred_infiller"
PROTOCOL_VERSION = "hawor_native_pred_context_table4_reconstruction_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument(
        "--native-root",
        type=Path,
        default=DEFAULT_NATIVE_ROOT,
        help="Root containing official preprocess_gtdet_tracks.npy and SLAM caches.",
    )
    parser.add_argument(
        "--prediction-root", type=Path, default=DEFAULT_PREDICTION_ROOT
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weight", type=Path)
    parser.add_argument(
        "--camera-source", choices=("gt", "hawor_slam"), default="gt"
    )
    parser.add_argument(
        "--min-chunk-len",
        type=int,
        default=1,
        help=(
            "Minimum contiguous visible track length passed to HaWoR. "
            "16 matches the released HOT3D evaluator; 1 matches demo inference."
        ),
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(base.METHOD_LABELS),
        default=list(base.METHOD_LABELS),
    )
    parser.add_argument("--hand", choices=("right", "left", "both"), default="right")
    parser.add_argument("--video", action="append")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--metric-chunk-length", type=int, default=100)
    parser.add_argument("--mano-chunk-length", type=int, default=512)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-predictions", action="store_true")
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Validate all native inputs without loading either neural network.",
    )
    parser.add_argument(
        "--frontend-only",
        action="store_true",
        help="Generate prediction caches and report visible PA without infilling.",
    )
    return parser.parse_args()


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    for name in (
        "hawor_root",
        "video_root",
        "native_root",
        "prediction_root",
        "output_root",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else args.hawor_root / "weights/hawor/checkpoints/hawor.ckpt"
    )
    args.weight = (
        args.weight.expanduser().resolve()
        if args.weight is not None
        else args.hawor_root / "weights/hawor/checkpoints/infiller.pt"
    )
    if args.min_chunk_len <= 0:
        raise ValueError("--min-chunk-len must be positive")
    if args.horizon <= 1:
        raise ValueError("--horizon must be greater than 1")
    if args.metric_chunk_length <= 1:
        raise ValueError("--metric-chunk-length must be greater than 1")
    if args.mano_chunk_length <= 0:
        raise ValueError("--mano-chunk-length must be positive")
    args.methods = list(dict.fromkeys(args.methods))
    return args


def track_path(args: argparse.Namespace, video: str) -> Path:
    candidates = (
        args.native_root / video / "preprocess/preprocess_gtdet_tracks.npy",
        args.video_root / video / "preprocess/preprocess_gtdet_tracks.npy",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"{video}: missing preprocess_gtdet_tracks.npy; searched "
        + ", ".join(str(path) for path in candidates)
    )


def load_tracks(path: Path) -> dict[int, list[dict[str, Any]]]:
    value = np.load(path, allow_pickle=True)
    tracks = value.item()
    if not isinstance(tracks, dict) or not {0, 1}.issubset(tracks):
        raise ValueError(f"Unexpected track structure in {path}")
    return tracks


def split_track_chunks(
    track: Iterable[dict[str, Any]],
    *,
    exists: np.ndarray,
    length: int,
    min_chunk_len: int,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    rows = list(track)[:length]
    if len(rows) != length:
        raise ValueError(f"Track has {len(rows)} frames, expected {length}")
    detected = np.asarray([bool(row["det"]) for row in rows], dtype=bool)
    valid = detected & np.asarray(exists[:length], dtype=bool)
    all_frames = np.asarray([int(row["frame"]) for row in rows], dtype=np.int64)
    all_boxes = np.concatenate([np.asarray(row["det_box"]) for row in rows], axis=0)
    frames = all_frames[valid]
    boxes = all_boxes[valid]
    if len(frames) == 0:
        return [], [], valid
    breaks = np.flatnonzero(np.diff(frames) != 1) + 1
    frame_groups = np.split(frames, breaks)
    box_groups = np.split(boxes, breaks)
    kept = [
        (frame_group, box_group)
        for frame_group, box_group in zip(frame_groups, box_groups)
        if len(frame_group) >= min_chunk_len
    ]
    return (
        [value[0] for value in kept],
        [value[1] for value in kept],
        valid,
    )


def prediction_cache_path(args: argparse.Namespace, video: str) -> Path:
    return args.prediction_root / f"minlen{args.min_chunk_len}" / f"{video}.npz"


def expected_cache_meta(
    args: argparse.Namespace, video: str, length: int
) -> dict[str, Any]:
    checkpoint = args.checkpoint
    return {
        "protocol": PROTOCOL_VERSION,
        "video": video,
        "length": length,
        "min_chunk_len": args.min_chunk_len,
        "checkpoint": str(checkpoint),
        "checkpoint_size": checkpoint.stat().st_size,
        "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
    }


def read_prediction_cache(
    path: Path, expected_meta: dict[str, Any]
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]] | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as value:
            meta = json.loads(str(value["meta_json"].item()))
            if meta != expected_meta:
                return None
            parameters = {
                key: value[key].astype(np.float32, copy=True)
                for key in ("trans", "rot", "hand_pose", "betas")
            }
            valid = value["valid"].astype(bool, copy=True)
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return None
    length = int(expected_meta["length"])
    expected_shapes = {
        "trans": (2, length, 3),
        "rot": (2, length, 3),
        "hand_pose": (2, length, 45),
        "betas": (2, length, 10),
    }
    if any(parameters[key].shape != shape for key, shape in expected_shapes.items()):
        return None
    if valid.shape != (2, length):
        return None
    return parameters, valid, meta


def write_prediction_cache(
    path: Path,
    *,
    parameters: dict[str, np.ndarray],
    valid: np.ndarray,
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        **parameters,
        valid=valid.astype(np.uint8),
        meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    os.replace(temporary, path)


def predict_camera_parameters(
    *,
    args: argparse.Namespace,
    video: str,
    model: torch.nn.Module,
    runtime: dict[str, Any],
    gt_parameters: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    video_dir = args.video_root / video
    paths = base.image_paths(video_dir)
    length = len(paths)
    parameters = {
        "trans": np.zeros((2, length, 3), dtype=np.float32),
        "rot": np.zeros((2, length, 3), dtype=np.float32),
        "hand_pose": np.zeros((2, length, 45), dtype=np.float32),
        "betas": np.zeros((2, length, 10), dtype=np.float32),
    }
    prediction_valid = np.zeros((2, length), dtype=bool)
    tracks = load_tracks(track_path(args, video))
    focal = float((video_dir / "focal.txt").read_text().strip())
    first_image = __import__("cv2").imread(str(paths[0]))
    if first_image is None:
        raise FileNotFoundError(paths[0])
    image_center = [first_image.shape[0] / 2.0, first_image.shape[1] / 2.0]
    to_axis_angle = runtime["rotation_matrix_to_angle_axis"]
    chunk_lengths: dict[str, list[int]] = {}
    projected_valid_counts: dict[str, int] = {}

    for side_index, side in enumerate(base.SIDES):
        frame_chunks, box_chunks, projected_valid = split_track_chunks(
            tracks[side_index],
            exists=gt_parameters["exists"][side_index],
            length=length,
            min_chunk_len=args.min_chunk_len,
        )
        projected_valid_counts[side] = int(projected_valid.sum())
        chunk_lengths[side] = [int(len(frames)) for frames in frame_chunks]
        for frames, boxes in zip(frame_chunks, box_chunks):
            images = [str(paths[int(frame)]) for frame in frames]
            with torch.inference_mode():
                output = model.inference(
                    images,
                    boxes,
                    img_focal=focal,
                    img_center=image_center,
                    device=str(args.device),
                    do_flip=side == "left",
                )
                root = to_axis_angle(output["pred_rotmat"][:, 0])
                pose = to_axis_angle(output["pred_rotmat"][:, 1:])
                if side == "left":
                    root[..., 1:] *= -1
                    pose[..., 1:] *= -1
                parameters["trans"][side_index, frames] = (
                    output["pred_trans"][:, 0].detach().cpu().numpy()
                )
                parameters["rot"][side_index, frames] = root.detach().cpu().numpy()
                parameters["hand_pose"][side_index, frames] = (
                    pose.reshape(len(frames), 45).detach().cpu().numpy()
                )
                parameters["betas"][side_index, frames] = (
                    output["pred_shape"].detach().cpu().numpy()
                )
            prediction_valid[side_index, frames] = True

    stats = {
        "track_path": str(track_path(args, video)),
        "projected_valid_counts": projected_valid_counts,
        "predicted_counts": {
            side: int(prediction_valid[index].sum())
            for index, side in enumerate(base.SIDES)
        },
        "chunk_lengths": chunk_lengths,
    }
    return parameters, prediction_valid, stats


def ensure_prediction_cache(
    *,
    args: argparse.Namespace,
    video: str,
    model: torch.nn.Module | None,
    runtime: dict[str, Any],
) -> Path:
    length = len(base.image_paths(args.video_root / video))
    expected = expected_cache_meta(args, video, length)
    path = prediction_cache_path(args, video)
    cached = None if args.force_predictions else read_prediction_cache(path, expected)
    if cached is not None:
        print(f"[hawor-pred-context] reuse {video}: {path}", flush=True)
        return path
    if model is None:
        raise RuntimeError(f"Prediction cache missing or stale for {video}: {path}")
    gt_parameters = base.load_gt_parameters(args.video_root / video, length)
    parameters, valid, stats = predict_camera_parameters(
        args=args,
        video=video,
        model=model,
        runtime=runtime,
        gt_parameters=gt_parameters,
    )
    meta = dict(expected)
    meta["stats"] = stats
    # Only stable cache identity fields participate in validation.
    write_prediction_cache(
        path,
        parameters=parameters,
        valid=valid,
        meta=expected,
    )
    metadata_path = path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[hawor-pred-context] wrote {video}: "
        f"left={int(valid[0].sum())} right={int(valid[1].sum())}",
        flush=True,
    )
    return path


def run_target_gaps(
    *,
    source_parameters: dict[str, np.ndarray],
    exists: np.ndarray,
    target_visible: np.ndarray,
    context_valid: np.ndarray,
    methods: list[str],
    selected_side_indices: list[int],
    model: torch.nn.Module | None,
    runtime: dict[str, Any],
    device: torch.device,
    horizon: int,
) -> tuple[
    dict[str, dict[str, np.ndarray]],
    dict[str, np.ndarray],
    list[dict[str, int]],
    dict[str, int],
]:
    predictions, prediction_valid = base.initialize_predictions(
        source_parameters, context_valid, methods
    )
    target_missing = exists & ~target_visible
    completed: list[dict[str, int]] = []
    skipped: defaultdict[str, int] = defaultdict(int)
    for side_index in selected_side_indices:
        for start, end in base.contiguous_segments(target_missing[side_index]):
            selected = base.select_release_window(
                visible=context_valid,
                side_index=side_index,
                start=start,
                end=end,
                horizon=horizon,
            )
            if selected is None:
                skipped["no_pred_context_release_window"] += 1
                continue
            window_start, window_end, left_anchor, right_anchor = selected
            window_parameters = {
                key: value[:, window_start:window_end].copy()
                for key, value in source_parameters.items()
            }
            window_valid = context_valid[:, window_start:window_end].copy()
            with torch.inference_mode():
                outputs = base.run_window(
                    parameters=window_parameters,
                    valid=window_valid,
                    methods=methods,
                    model=model,
                    runtime=runtime,
                    device=device,
                    horizon=horizon,
                )
            local_start = start - window_start
            local_end = end - window_start
            for method, output in outputs.items():
                for key in predictions[method]:
                    predictions[method][key][side_index, start:end] = output[key][
                        side_index, local_start:local_end
                    ]
                prediction_valid[method][side_index, start:end] = True
            completed.append(
                {
                    "side_index": side_index,
                    "start": start,
                    "end_exclusive": end,
                    "length": end - start,
                    "left_anchor": left_anchor,
                    "right_anchor": right_anchor,
                    "window_start": window_start,
                    "window_end_exclusive": window_end,
                }
            )
    return predictions, prediction_valid, completed, dict(skipped)


def pa_for_mask(
    *,
    gt_joints: torch.Tensor,
    pred_joints: torch.Tensor,
    mask: np.ndarray,
    runtime: dict[str, Any],
) -> dict[str, float | int | None]:
    finite = np.isfinite(pred_joints.numpy()).all(axis=(-1, -2))
    selected = torch.from_numpy(mask & finite)
    gt = gt_joints[selected]
    pred = pred_joints[selected]
    if len(gt) == 0:
        return {"frames": 0, "pa_sum": 0.0, "pa_mpjpe_mm": None}
    aligned = runtime["batch_compute_similarity_transform_torch"](pred, gt)
    errors = (
        torch.linalg.vector_norm(aligned - gt, dim=-1).mean(dim=-1).numpy()
        * 1000.0
    )
    return {
        "frames": int(len(errors)),
        "pa_sum": float(errors.sum()),
        "pa_mpjpe_mm": float(errors.mean()),
    }


def process_video(
    *,
    args: argparse.Namespace,
    video: str,
    runtime: dict[str, Any],
    device: torch.device,
    infiller_model: torch.nn.Module | None,
) -> dict[str, Any]:
    video_dir = args.video_root / video
    length = len(base.image_paths(video_dir))
    gt_parameters = base.load_gt_parameters(video_dir, length)
    gt_joints = base.decode_joints(gt_parameters, runtime, args.mano_chunk_length)
    recomputed_visible, gt_camera = base.gt_visibility(
        video_dir=video_dir,
        video_root=args.video_root,
        video=video,
        gt_parameters=gt_parameters,
        gt_joints_w=gt_joints,
        runtime=runtime,
        length=length,
    )
    tracks = load_tracks(track_path(args, video))
    target_visible = np.zeros((2, length), dtype=bool)
    for side_index in range(2):
        rows = list(tracks[side_index])[:length]
        if len(rows) != length:
            raise ValueError(
                f"{video}: track has {len(rows)} frames, expected {length}"
            )
        target_visible[side_index] = np.asarray(
            [bool(row["det"]) for row in rows], dtype=bool
        ) & gt_parameters["exists"][side_index]
    expected = expected_cache_meta(args, video, length)
    cached = read_prediction_cache(prediction_cache_path(args, video), expected)
    if cached is None:
        raise RuntimeError(f"Missing validated prediction cache for {video}")
    camera_parameters, regressor_valid, _ = cached
    context_valid = regressor_valid & target_visible

    if args.camera_source == "gt":
        source_r_c2w, source_t_c2w = gt_camera[2], gt_camera[3]
    else:
        source_r_c2w, source_t_c2w = base.load_aligned_slam_camera(
            video_root=args.video_root,
            video=video,
            slam_root=args.native_root,
            gt_camera=gt_camera,
            runtime=runtime,
            length=length,
        )
    source_parameters = base.camera_to_world_parameters(
        camera_parameters=camera_parameters,
        r_c2w=source_r_c2w,
        t_c2w=source_t_c2w,
        runtime=runtime,
    )
    source_joints = base.decode_joints(
        source_parameters, runtime, args.mano_chunk_length
    )
    side_indices = base.metric_side_indices(args.hand)
    selected_context = context_valid[side_indices]
    visible_pa = pa_for_mask(
        gt_joints=gt_joints[side_indices].reshape(-1, 21, 3),
        pred_joints=source_joints[side_indices].reshape(-1, 21, 3),
        mask=selected_context.reshape(-1),
        runtime=runtime,
    )

    if args.frontend_only:
        return {
            "video": video,
            "frames": length,
            "hand": args.hand,
            "camera_source": args.camera_source,
            "prediction_cache": str(prediction_cache_path(args, video)),
            "context_frames": int(selected_context.sum()),
            "visible_pa": visible_pa,
            "methods": {},
            "segments": [],
            "completed_segments": 0,
            "completed_missing_hand_frames": 0,
            "skipped_segments": {},
        }

    predictions, prediction_valid, completed, skipped = run_target_gaps(
        source_parameters=source_parameters,
        exists=gt_parameters["exists"],
        target_visible=target_visible,
        context_valid=context_valid,
        methods=args.methods,
        selected_side_indices=side_indices,
        model=infiller_model,
        runtime=runtime,
        device=device,
        horizon=args.horizon,
    )
    endpoint_mask = np.zeros_like(context_valid)
    for segment in completed:
        side_index = int(segment["side_index"])
        endpoint_mask[side_index, int(segment["left_anchor"])] = True
        endpoint_mask[side_index, int(segment["right_anchor"])] = True
    endpoint_selected = endpoint_mask[side_indices]
    endpoint_pa = pa_for_mask(
        gt_joints=gt_joints[side_indices].reshape(-1, 21, 3),
        pred_joints=source_joints[side_indices].reshape(-1, 21, 3),
        mask=endpoint_selected.reshape(-1),
        runtime=runtime,
    )

    method_results: dict[str, Any] = {}
    for method in args.methods:
        pred_joints = base.decode_joints(
            predictions[method], runtime, args.mano_chunk_length
        )
        method_results[method] = base.evaluate_method(
            gt_joints=gt_joints,
            pred_joints=pred_joints,
            gt_trans=torch.from_numpy(gt_parameters["trans"]),
            pred_trans=torch.from_numpy(predictions[method]["trans"]),
            exists=gt_parameters["exists"],
            visible=target_visible,
            pred_valid=prediction_valid[method],
            completed_segments=completed,
            side_indices=side_indices,
            metric_chunk_length=args.metric_chunk_length,
            runtime=runtime,
        )

    selected_exists = gt_parameters["exists"][side_indices]
    selected_missing = selected_exists & ~target_visible[side_indices]
    return {
        "video": video,
        "frames": length,
        "hand": args.hand,
        "camera_source": args.camera_source,
        "prediction_cache": str(prediction_cache_path(args, video)),
        "gt_hand_frames": int(selected_exists.sum()),
        "gt_invisible_hand_frames": int(selected_missing.sum()),
        "context_frames": int(selected_context.sum()),
        "cached_vs_recomputed_visibility_disagreement_frames": int(
            (target_visible != recomputed_visible).sum()
        ),
        "visible_pa": visible_pa,
        "endpoint_pa": endpoint_pa,
        "completed_segments": len(completed),
        "completed_missing_hand_frames": sum(int(row["length"]) for row in completed),
        "skipped_segments": skipped,
        "methods": method_results,
        "segments": completed,
    }


def aggregate_pa(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    values = [row[key] for row in rows if key in row]
    count = sum(int(value["frames"]) for value in values)
    total = sum(float(value["pa_sum"]) for value in values)
    return {
        "frames": count,
        "pa_mpjpe_mm": total / count if count else None,
    }


def audit_video(args: argparse.Namespace, video: str) -> dict[str, Any]:
    video_dir = args.video_root / video
    length = len(base.image_paths(video_dir))
    gt = base.load_gt_parameters(video_dir, length)
    tracks = load_tracks(track_path(args, video))
    sides: dict[str, Any] = {}
    target_visible = np.zeros((2, length), dtype=bool)
    retained_context = np.zeros((2, length), dtype=bool)
    for side_index, side in enumerate(base.SIDES):
        chunks, _, projected_valid = split_track_chunks(
            tracks[side_index],
            exists=gt["exists"][side_index],
            length=length,
            min_chunk_len=args.min_chunk_len,
        )
        target_visible[side_index] = projected_valid
        for chunk in chunks:
            retained_context[side_index, chunk] = True
        sides[side] = {
            "exists_frames": int(gt["exists"][side_index].sum()),
            "projected_visible_frames": int(projected_valid.sum()),
            "retained_chunks": len(chunks),
            "retained_frames": sum(len(chunk) for chunk in chunks),
            "chunk_lengths": [int(len(chunk)) for chunk in chunks],
        }
    selected_side_indices = base.metric_side_indices(args.hand)
    compatible_segments = 0
    compatible_frames = 0
    target_segments = 0
    target_frames = 0
    for side_index in selected_side_indices:
        missing = gt["exists"][side_index] & ~target_visible[side_index]
        for start, end in base.contiguous_segments(missing):
            target_segments += 1
            target_frames += end - start
            selected = base.select_release_window(
                visible=retained_context,
                side_index=side_index,
                start=start,
                end=end,
                horizon=args.horizon,
            )
            if selected is not None:
                compatible_segments += 1
                compatible_frames += end - start
    row: dict[str, Any] = {
        "video": video,
        "frames": length,
        "track_path": str(track_path(args, video)),
        "sides": sides,
        "target_invisible_segments": target_segments,
        "target_invisible_frames": target_frames,
        "release_compatible_segments": compatible_segments,
        "release_compatible_frames": compatible_frames,
    }
    if args.camera_source == "hawor_slam":
        found, missing = base.required_slam_paths(
            video_root=args.video_root,
            video=video,
            slam_root=args.native_root,
            length=length,
        )
        row["slam_paths"] = [str(path) for path in found]
        row["missing_slam_chunks"] = len(missing)
    return row


def markdown_summary(summary: dict[str, Any]) -> str:
    def fmt(value: Any) -> str:
        return "N/A" if value is None else f"{float(value):.3f}"

    lines = [
        "# HaWoR native HOT3D predicted-context infiller evaluation",
        "",
        f"- Camera source: `{summary['camera_source']}`",
        f"- Hand source: `{summary['hand_source']}`",
        f"- Minimum regressor chunk: {summary['min_chunk_len']}",
        f"- Videos: {summary['video_count']}",
        f"- Completed gaps/frames: {summary['completed_segments']}/{summary['completed_missing_hand_frames']}",
        f"- Visible context PA: {fmt(summary['visible_pa']['pa_mpjpe_mm'])} mm over {summary['visible_pa']['frames']} frames",
        f"- Immediate endpoint PA: {fmt(summary['endpoint_pa']['pa_mpjpe_mm'])} mm over {summary['endpoint_pa']['frames']} frames",
        "",
        "The public release has no Table 4(b) evaluator; each scoring scope is named explicitly.",
        "",
    ]
    if not summary["aggregate"]:
        return "\n".join(lines) + "\n"
    titles = {
        "paper100_fit_full_score_missing": "100-frame fit, invisible frames scored",
        "per_gap_missing_only": "Per-gap fit and score",
        "paper100_full_invisible_chunks": "100-frame full-slice fit and score",
    }
    for protocol, title in titles.items():
        lines.extend(
            [
                f"## {title}",
                "",
                "| Method | Frames | PA | W | WA | RTE |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for method, label in base.METHOD_LABELS.items():
            if method not in summary["aggregate"]:
                continue
            metric = summary["aggregate"][method][protocol]
            lines.append(
                f"| {label} | {metric['pa_frames']} | "
                f"{fmt(metric['pa_mpjpe_mm'])} | {fmt(metric['w_mpjpe_mm'])} | "
                f"{fmt(metric['wa_mpjpe_mm'])} | {fmt(metric['rte_percent'])} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Paper Table 4(b)",
            "",
            "| Method | PA | W | WA | RTE |",
            "|---|---:|---:|---:|---:|",
            "| Last Pose | 7.83 | 116.79 | 78.78 | 13.04 |",
            "| LERP | 6.33 | 75.01 | 49.16 | 9.39 |",
            "| Proposed infiller | 6.22 | 66.25 | 37.22 | 7.41 |",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = resolve_args(parse_args())
    for path in (args.hawor_root, args.video_root, args.native_root):
        if not path.is_dir():
            raise FileNotFoundError(path)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.frontend_only and "proposed" in args.methods and not args.weight.is_file():
        raise FileNotFoundError(args.weight)
    videos = base.selected_videos(args.video_root, args.video, args.max_videos)
    variant = (
        f"pred_hand_{args.camera_source}_camera_{args.hand}_"
        f"minlen{args.min_chunk_len}"
    )
    output_dir = args.output_root / variant
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.audit_only:
        rows = [audit_video(args, video) for video in videos]
        payload = {
            "protocol": PROTOCOL_VERSION,
            "camera_source": args.camera_source,
            "min_chunk_len": args.min_chunk_len,
            "video_count": len(rows),
            "videos": rows,
        }
        output_path = output_dir / "audit.json"
        output_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        print(f"[hawor-pred-infiller] wrote {output_path}")
        return

    device = base.resolve_device(args.device)
    args.device = str(device)
    old_cwd = Path.cwd()
    os.chdir(args.hawor_root)
    try:
        runtime = base.install_hawor_imports(args.hawor_root, device)
        missing_predictions = []
        for video in videos:
            length = len(base.image_paths(args.video_root / video))
            expected = expected_cache_meta(args, video, length)
            if args.force_predictions or read_prediction_cache(
                prediction_cache_path(args, video), expected
            ) is None:
                missing_predictions.append(video)

        hand_model = None
        if missing_predictions:
            print(
                f"[hawor-pred-context] {len(missing_predictions)} prediction caches missing",
                flush=True,
            )
            hand_model = load_hand_model(args.checkpoint, args.hawor_root, device)
        for index, video in enumerate(videos, start=1):
            print(
                f"[hawor-pred-context] {index}/{len(videos)} {video}", flush=True
            )
            ensure_prediction_cache(
                args=args,
                video=video,
                model=hand_model,
                runtime=runtime,
            )
        if hand_model is not None:
            del hand_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        infiller_model = (
            base.build_infiller_model(
                weight=args.weight,
                runtime=runtime,
                device=device,
                horizon=args.horizon,
            )
            if not args.frontend_only and "proposed" in args.methods
            else None
        )
        rows: list[dict[str, Any]] = []
        for index, video in enumerate(videos, start=1):
            output_path = output_dir / f"{video}.json"
            if output_path.is_file() and args.resume and not args.force:
                row = json.loads(output_path.read_text(encoding="utf-8"))
                required_methods = set() if args.frontend_only else set(args.methods)
                if required_methods.issubset(row.get("methods", {})):
                    print(
                        f"[hawor-pred-infiller] reuse {index}/{len(videos)} {video}",
                        flush=True,
                    )
                    rows.append(row)
                    continue
            print(
                f"[hawor-pred-infiller] run {index}/{len(videos)} {video}",
                flush=True,
            )
            row = process_video(
                args=args,
                video=video,
                runtime=runtime,
                device=device,
                infiller_model=infiller_model,
            )
            output_path.write_text(
                json.dumps(row, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            rows.append(row)
            print(
                f"[hawor-pred-infiller] done {video}: "
                f"visible_PA={row['visible_pa']['pa_mpjpe_mm']} "
                f"gaps={row['completed_segments']}",
                flush=True,
            )
    finally:
        os.chdir(old_cwd)

    aggregate = {} if args.frontend_only else base.aggregate_metric_rows(rows)
    summary = {
        "protocol": PROTOCOL_VERSION,
        "hawor_root": str(args.hawor_root),
        "video_root": str(args.video_root),
        "native_root": str(args.native_root),
        "checkpoint": str(args.checkpoint),
        "infiller_weight": str(args.weight),
        "camera_source": args.camera_source,
        "hand_source": "HaWoR regressor predictions from GT-projected HOT3D crops",
        "visibility": "official GT MANO21 projection, >=2 joints inside image",
        "hand": args.hand,
        "min_chunk_len": args.min_chunk_len,
        "horizon": args.horizon,
        "metric_chunk_length": args.metric_chunk_length,
        "video_count": len(rows),
        "completed_segments": sum(int(row["completed_segments"]) for row in rows),
        "completed_missing_hand_frames": sum(
            int(row["completed_missing_hand_frames"]) for row in rows
        ),
        "visible_pa": aggregate_pa(rows, "visible_pa"),
        "endpoint_pa": aggregate_pa(rows, "endpoint_pa"),
        "aggregate": aggregate,
        "paper_table4_reference": {
            "last_pose": {"pa": 7.83, "w": 116.79, "wa": 78.78, "rte": 13.04},
            "lerp": {"pa": 6.33, "w": 75.01, "wa": 49.16, "rte": 9.39},
            "proposed": {"pa": 6.22, "w": 66.25, "wa": 37.22, "rte": 7.41},
        },
        "videos": rows,
    }
    summary_json = output_dir / "summary.json"
    summary_md = output_dir / "summary.md"
    summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary_md.write_text(markdown_summary(summary), encoding="utf-8")
    print(f"[hawor-pred-infiller] wrote {summary_json}")
    print(f"[hawor-pred-infiller] wrote {summary_md}")


if __name__ == "__main__":
    main()
