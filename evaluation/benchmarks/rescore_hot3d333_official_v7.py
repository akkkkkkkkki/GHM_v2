#!/usr/bin/env python3
"""Re-score cached HOT3D predictions against the official v7 joint target.

This script deliberately changes only the evaluation target.  Predictions are
read from each method's native cache; in particular HandFlow's mirrored-left
inference output is consumed as-is.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.cam_metrics import canonicalize_mano21_joints, resolve_eval_fps
from script.eval_metrics.h5_sample import load_eval_sample
from script.eval_metrics.model_metrics import (
    HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA,
    _get_mano_endecoder,
    camera_points_to_first_camera,
    coordinate_joint_metric_bundle,
    geom_from_params,
    joint_metric_bundle,
    load_mano_params,
    masked_mean_l2_mm,
    prefixed_coordinate_joint_metrics,
    pseudo_world_metric_metadata,
    root_relative_points,
    sequence_extrinsics,
    valid_hand_mask,
)
from script.eval_metrics.shared_detector_protocol import METRIC_KEYS, weighted_average


DEFAULT_V7_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v7/hot3d/test"
)
DEFAULT_RUN_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/eval_out/"
    "shared_detector_runs/"
    "0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_"
    "20260910_221702__step00320000_ego_rand333_seed20260626__shared_detector__"
    "hamer_gt_rescale_1p3333333__hot3d_unfiltered/hot3d/test"
)
DEFAULT_HANDFLOW_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/handflow_hot3d_all333_shared_ours_yolo"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/"
    "hot3d333_official_v7"
)
HAND_NAMES = (("left", 0), ("right", 1))


def sequence_number(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[-1])


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def tensor(value: Any) -> torch.Tensor:
    return torch.as_tensor(value).detach().cpu().float()


def decode_official_gt(
    sample: dict[str, Any], device: torch.device, mano_assets_root: Path
) -> tuple[torch.Tensor, torch.Tensor]:
    if sample.get("hot3d_left_gt_convention") != "original_beta_corrected_left_shapedirs":
        raise ValueError("Input is not a HOT3D v7 official-GT package")
    endecoder = _get_mano_endecoder(mano_assets_root, device)
    params = load_mano_params(sample["mano_params_c"], device)
    geom = geom_from_params(endecoder, params, corrected_left=True)
    joints = tensor(geom["joints"])
    verts = tensor(geom["verts"])
    return canonicalize_mano21_joints(joints, verts), verts


def load_or_decode_official_gt(
    sample: dict[str, Any],
    v7_path: Path,
    cache_path: Path,
    device: torch.device,
    mano_assets_root: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cache_path.is_file():
        try:
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(cache_path, map_location="cpu")
        if (
            payload.get("schema") == HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA
            and payload.get("source_h5") == str(v7_path)
            and payload.get("source_mtime_ns") == v7_path.stat().st_mtime_ns
        ):
            return tensor(payload["joints"]), tensor(payload["verts"])
    joints, verts = decode_official_gt(sample, device, mano_assets_root)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + f".tmp.{os.getpid()}")
    torch.save(
        {
            "schema": HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA,
            "source_h5": str(v7_path),
            "source_mtime_ns": v7_path.stat().st_mtime_ns,
            "joints": joints,
            "verts": verts,
        },
        temporary,
    )
    temporary.replace(cache_path)
    return joints, verts


def load_native_prediction(
    method: str,
    seq: str,
    run_root: Path,
    handflow_root: Path,
    ours_prediction_root: Path | None,
    ours_cache_name: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, str]:
    if method in {"ours", "hamer"}:
        if method == "ours" and ours_prediction_root is not None:
            path = ours_prediction_root / f"seq_{seq}" / "predict_output.pt"
        else:
            cache_name = ours_cache_name if method == "ours" else "hamer_detector"
            path = run_root / f"seq_{seq}" / "predictions" / cache_name / "predict_output.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        geom = payload["pred_geom_c"]
        joints, verts = tensor(geom["joints"]), tensor(geom["verts"])
        if joints.ndim == 5 and joints.shape[0] == 1:
            joints = joints[0]
        if verts.ndim == 5 and verts.shape[0] == 1:
            verts = verts[0]
        return canonicalize_mano21_joints(joints, verts), verts, None, str(path)

    if method == "handflow":
        path = handflow_root / f"seq_{seq}" / "handflow.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as payload:
            # HandFlow stores its native OpenPose-ordered joints in metres
            # (MANOForwardKinematics converts its internal millimetres back to m).
            joints = tensor(payload["joints_cam"])
            detected = torch.as_tensor(payload["detection_valid"]).bool()
        return joints, None, detected, str(path)

    raise ValueError(method)


def score_scope(
    pred_joints: torch.Tensor,
    pred_verts: torch.Tensor | None,
    gt_joints: torch.Tensor,
    gt_verts: torch.Tensor,
    mask: torch.Tensor,
    fps: float,
    t_w2c: torch.Tensor,
) -> dict[str, Any]:
    camera_metrics = coordinate_joint_metric_bundle(pred_joints, gt_joints, mask, fps)
    pred_c0 = camera_points_to_first_camera(pred_joints, t_w2c)
    gt_c0 = camera_points_to_first_camera(gt_joints, t_w2c)
    c0_metrics = coordinate_joint_metric_bundle(pred_c0, gt_c0, mask, fps)
    row: dict[str, Any] = {
        "valid_hand_frames": int(mask.sum().item()),
        **joint_metric_bundle(pred_joints, gt_joints, mask, fps),
        **prefixed_coordinate_joint_metrics(camera_metrics, "camera"),
        **prefixed_coordinate_joint_metrics(c0_metrics, "c0"),
    }
    for key in ("w_mpjpe_mm", "wa_mpjpe_mm", "w_valid_hand_frames", "wa_valid_hand_frames"):
        row[key] = c0_metrics.get(key)
    if pred_verts is None:
        row["mpvpe_abs_mm"] = None
        row["mpvpe_root_relative_mm"] = None
    else:
        row["mpvpe_abs_mm"] = masked_mean_l2_mm(pred_verts, gt_verts, mask)
        row["mpvpe_root_relative_mm"] = masked_mean_l2_mm(
            root_relative_points(pred_verts, pred_joints[:, :, 0]),
            root_relative_points(gt_verts, gt_joints[:, :, 0]),
            mask,
        )
    return row


def score_sequence(
    method: str,
    seq: str,
    v7_path: Path,
    run_root: Path,
    handflow_root: Path,
    gt_cache_root: Path,
    ours_prediction_root: Path | None,
    ours_cache_name: str,
    device: torch.device,
    mano_assets_root: Path,
) -> dict[str, Any]:
    sample = load_eval_sample(v7_path)
    old_sample_path = run_root / f"seq_{seq}" / "inputs" / "detector" / "sample.pt"
    try:
        old_sample = torch.load(old_sample_path, map_location="cpu", weights_only=False)
    except TypeError:
        old_sample = torch.load(old_sample_path, map_location="cpu")
    bbox = tensor(old_sample["bbx_xys"])
    length = min(int(sample["length"]), bbox.shape[0])
    sample["bbx_xys"] = bbox[:length]
    gt_joints, gt_verts = load_or_decode_official_gt(
        sample,
        v7_path,
        gt_cache_root / f"seq_{seq}.pt",
        device,
        mano_assets_root,
    )
    pred_joints, pred_verts, native_valid, prediction_path = load_native_prediction(
        method, seq, run_root, handflow_root, ours_prediction_root, ours_cache_name
    )
    length = min(length, len(gt_joints), len(pred_joints))
    gt_joints, gt_verts = gt_joints[:length], gt_verts[:length]
    pred_joints = pred_joints[:length]
    pred_verts = pred_verts[:length] if pred_verts is not None else None
    mask = valid_hand_mask(sample, bbox, length)
    finite = torch.isfinite(pred_joints).flatten(-2).all(dim=-1)
    if pred_verts is not None:
        finite &= torch.isfinite(pred_verts).flatten(-2).all(dim=-1)
    if native_valid is not None:
        finite &= native_valid[:length]
    protocol_mask = mask.clone()
    mask &= finite
    _, fps, fps_source = resolve_eval_fps("hot3d", None, v7_path)
    extrinsics_key = "T_w2c_raw" if "T_w2c_raw" in sample else "T_w2c"
    t_w2c = sequence_extrinsics(sample[extrinsics_key], length, device)
    row = score_scope(
        pred_joints, pred_verts, gt_joints, gt_verts, mask, fps, t_w2c
    )
    row.update(
        {
            "seq": seq,
            "frames": length,
            "prediction": prediction_path,
            "gt_h5": str(v7_path),
            "gt_geometry_schema": HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA,
            "protocol_mask": "shared_hawor_yolo_detector_and_official_gt_valid",
            "gt_valid_hand_frames": int(
                torch.as_tensor(sample["mask"]["hand_valid_mask"])[:length].sum().item()
            ),
            "protocol_valid_hand_frames": int(protocol_mask.sum().item()),
            "prediction_coverage": float(mask.sum().item() / max(int(protocol_mask.sum()), 1)),
            "eval_dataset": "hot3d",
            "eval_fps": fps,
            "eval_fps_source": fps_source,
            **pseudo_world_metric_metadata(extrinsics_key),
        }
    )
    row["detector_coverage"] = row["protocol_valid_hand_frames"] / max(
        row["gt_valid_hand_frames"], 1
    )
    row["per_hand"] = {}
    for hand_name, hand_index in HAND_NAMES:
        hand_mask = torch.zeros_like(mask)
        hand_mask[:, hand_index] = mask[:, hand_index]
        hand_row = score_scope(
            pred_joints, pred_verts, gt_joints, gt_verts, hand_mask, fps, t_w2c
        )
        hand_row.update(
            {
                "gt_valid_hand_frames": int(
                    torch.as_tensor(sample["mask"]["hand_valid_mask"])[:length, hand_index]
                    .sum()
                    .item()
                ),
                "protocol_valid_hand_frames": int(protocol_mask[:, hand_index].sum().item()),
            }
        )
        row["per_hand"][hand_name] = hand_row
    return row


def build_report(
    method: str,
    seqs: list[str],
    rows: list[dict[str, Any]],
    v7_root: Path,
    selection: str,
) -> dict[str, Any]:
    per_hand = {}
    for hand_name, _ in HAND_NAMES:
        per_hand[hand_name] = weighted_average(
            [row["per_hand"][hand_name] for row in rows], METRIC_KEYS
        )
    return {
        "kind": f"hot3d-{selection}-official-v7-shared-detector-rescore",
        "method": method,
        "dataset": "hot3d",
        "split": "test",
        "seqs": seqs,
        "completed_sequences": len(rows),
        "expected_sequences": len(seqs),
        "selection": selection,
        "protocol_mask": "shared_hawor_yolo_detector_and_official_gt_valid",
        "gt_reference_root": str(v7_root.parent.parent),
        "gt_geometry_schema": HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA,
        "prediction_policy": "native_cached_output_unchanged",
        "aggregate": weighted_average(rows, METRIC_KEYS),
        "per_hand": per_hand,
        "per_seq": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v7-root", type=Path, default=DEFAULT_V7_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--handflow-root", type=Path, default=DEFAULT_HANDFLOW_ROOT)
    parser.add_argument("--ours-prediction-root", type=Path)
    parser.add_argument(
        "--ours-cache-name",
        default="ours_detector",
        help="Prediction-cache directory under each sequence for --method ours.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--gt-cache-root", type=Path)
    parser.add_argument("--selection", choices=("all333", "common70"), default="all333")
    parser.add_argument(
        "--common70-root",
        type=Path,
        default=Path("/inspire/hdd/global_user/ky26130/outputs/handflow_hot3d_common70"),
    )
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT_DIR / "assets/mano_v1_2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--method", action="append", choices=("ours", "hamer", "handflow"))
    parser.add_argument("--seq", action="append")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_paths = sorted(args.v7_root.glob("seq_*.h5"), key=sequence_number)
    if len(all_paths) != 333:
        raise RuntimeError(f"Expected 333 v7 clips, found {len(all_paths)} under {args.v7_root}")
    selected = {str(value).removeprefix("seq_") for value in args.seq or []}
    if args.selection == "common70":
        selected.update(
            path.name.removeprefix("seq_")
            for path in args.common70_root.glob("seq_*")
            if path.is_dir()
        )
        if len(selected) != 70:
            raise RuntimeError(f"Expected common70 to contain 70 clips, got {len(selected)}")
    paths = [path for path in all_paths if not selected or path.stem.removeprefix("seq_") in selected]
    if selected and len(paths) != len(selected):
        raise FileNotFoundError(f"Missing requested sequences: {sorted(selected - {p.stem.removeprefix('seq_') for p in paths})}")
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Require num_shards >= 1 and 0 <= shard_id < num_shards")
    paths = paths[args.shard_id :: args.num_shards]
    methods = args.method or ["ours", "hamer", "handflow"]
    device = torch.device(args.device)
    for method in methods:
        rows = []
        for index, path in enumerate(paths, 1):
            seq = path.stem.removeprefix("seq_")
            cache_path = args.output_root / "per_seq" / method / f"seq_{seq}.json"
            if cache_path.is_file() and not args.force:
                row = json.loads(cache_path.read_text())
                if row.get("gt_geometry_schema") == HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA:
                    rows.append(row)
                    print(f"[{method} {index}/{len(paths)}] reuse seq_{seq}", flush=True)
                    continue
            row = score_sequence(
                method,
                seq,
                path,
                args.run_root,
                args.handflow_root,
                args.gt_cache_root or args.output_root / "official_gt_geometry",
                args.ours_prediction_root,
                args.ours_cache_name,
                device,
                args.mano_assets_root,
            )
            atomic_json(cache_path, row)
            rows.append(row)
            print(f"[{method} {index}/{len(paths)}] seq_{seq}", flush=True)
        report = build_report(
            method,
            [p.stem.removeprefix("seq_") for p in paths],
            rows,
            args.v7_root,
            args.selection,
        )
        suffix = (
            args.selection
            if len(paths) == (333 if args.selection == "all333" else 70)
            else f"shard{args.shard_id:02d}of{args.num_shards:02d}"
            if args.num_shards > 1
            else f"{len(paths)}seq"
        )
        report_path = args.output_root / f"{method}_{suffix}.json"
        atomic_json(report_path, report)
        print(f"[{method}] report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
