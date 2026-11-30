from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder
from script.eval_metrics.cam_metrics import (
    MANO21_TIP_VERTEX_IDS,
    canonicalize_mano21_joints,
)
from script.eval_metrics.c0_rollout_metrics import (
    load_mano_params,
    load_pt,
    prediction_rollout_features,
)
from script.eval_metrics.model_metrics import batch_similarity_transform


@dataclass
class MetricAccumulator:
    sums: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def add(self, key: str, values: torch.Tensor) -> None:
        finite = values.detach().cpu().double()
        finite = finite[torch.isfinite(finite)]
        if finite.numel() == 0:
            return
        self.sums[key] = self.sums.get(key, 0.0) + float(finite.sum().item())
        self.counts[key] = self.counts.get(key, 0) + int(finite.numel())

    def result(self) -> dict[str, Any]:
        return {
            key: self.sums[key] / self.counts[key]
            for key in sorted(self.sums)
            if self.counts.get(key, 0) > 0
        } | {f"n_{key}": value for key, value in sorted(self.counts.items())}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare StableHand and GenHand predictions after native MANO decoding, "
            "using StableHand GT, a shared MANO21 definition, and one shared mask."
        )
    )
    parser.add_argument("--ours-run-root", type=Path, required=True)
    parser.add_argument("--stablehand-root", type=Path, required=True)
    parser.add_argument(
        "--ours-prediction-name",
        default="ours_infill_all",
        help="Prediction cache name below each seq_*/predictions directory.",
    )
    parser.add_argument(
        "--mask",
        choices=("stable", "stable_and_ours_bbox"),
        default="stable",
    )
    parser.add_argument(
        "--ours-cache-caveat",
        default=None,
        help="Free-form provenance warning recorded in the output report.",
    )
    parser.add_argument(
        "--mano-assets-root",
        type=Path,
        default=ROOT / "assets" / "mano_v1_2",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser.parse_args()


def add_stablehand_import_path(stablehand_root: Path) -> None:
    value = str(stablehand_root.resolve())
    if value not in sys.path:
        # Keep GenHand first so `model.mano_endecoder` remains unambiguous.
        sys.path.insert(1, value)


def smplx_geometry(
    layer: torch.nn.Module,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    transl: np.ndarray,
    betas: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        result = layer(
            global_orient=torch.as_tensor(global_orient, dtype=torch.float32),
            hand_pose=torch.as_tensor(hand_pose, dtype=torch.float32),
            transl=torch.as_tensor(transl, dtype=torch.float32),
            betas=torch.as_tensor(betas, dtype=torch.float32),
            return_verts=True,
        )
    return result.joints.detach().cpu(), result.vertices.detach().cpu()


def smplx_mano21(joints16: torch.Tensor, verts: torch.Tensor) -> torch.Tensor:
    """Map SMPL-X MANO's native 16 joints to the shared MANO21 ordering."""

    chains = (
        (13, 14, 15),  # thumb
        (1, 2, 3),  # index
        (4, 5, 6),  # middle
        (10, 11, 12),  # ring
        (7, 8, 9),  # little
    )
    pieces = [joints16[:, 0:1]]
    for chain, tip_vertex in zip(chains, MANO21_TIP_VERTEX_IDS, strict=True):
        pieces.append(joints16[:, list(chain)])
        pieces.append(verts[:, tip_vertex : tip_vertex + 1])
    return torch.cat(pieces, dim=1)


def transform_points(points: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    rotation = transform[:3, :3].to(points)
    translation = transform[:3, 3].to(points)
    return torch.einsum("ij,thnj->thni", rotation, points) + translation


def mano21_to_stable_mano16(joints: torch.Tensor) -> torch.Tensor:
    """Return the native MANO 16-joint order used by StableHand/smplx."""

    # MANO21 is wrist, then thumb/index/middle/ring/little chains with tips.
    # SMPL-X MANO16 is wrist, then index/middle/little/ring/thumb chains.
    indices = (0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3)
    return joints[:, :, list(indices)]


def decode_stablehand(
    gt_path: Path,
    prediction_path: Path,
    mano: dict[str, torch.nn.Module],
    *,
    canonical: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from data_loaders.tcanon import gravity_down, tcanon_forward
    from eval.metrics import _gt_rot6d_to_rotvec, _quat_wxyz_to_rotvec

    with np.load(gt_path, allow_pickle=True) as gt_npz:
        gt = {key: gt_npz[key] for key in gt_npz.files}
    with np.load(prediction_path, allow_pickle=True) as pred_npz:
        prediction = {key: pred_npz[key] for key in pred_npz.files}

    if canonical:
        gt, _ = tcanon_forward(
            gt,
            gravity_down("hot3d"),
            mano,
            hand_convention="legacy",
        )

    gt_joints: list[torch.Tensor] = []
    gt_verts: list[torch.Tensor] = []
    pred_joints: list[torch.Tensor] = []
    pred_verts: list[torch.Tensor] = []
    frames = int(gt["left_aa"].shape[0])
    for hand, prefix in (("left", "L"), ("right", "R")):
        layer = mano[hand]
        beta_gt = np.repeat(
            np.asarray(gt[f"{hand}_betas"], dtype=np.float32)[None],
            frames,
            axis=0,
        )
        joint_gt_16, vert_gt = smplx_geometry(
            layer,
            _gt_rot6d_to_rotvec(gt[f"{hand}_rot_6d"], True),
            np.asarray(gt[f"{hand}_aa"], dtype=np.float32),
            np.asarray(gt[f"{hand}_trans"], dtype=np.float32),
            beta_gt,
        )
        joint_pred_16, vert_pred = smplx_geometry(
            layer,
            _quat_wxyz_to_rotvec(prediction[f"{prefix}_q"], True),
            np.asarray(prediction[f"{prefix}_poses"], dtype=np.float32).reshape(frames, 45),
            np.asarray(prediction[f"{prefix}_t"], dtype=np.float32),
            np.repeat(
                np.asarray(prediction[f"{prefix}_beta"], dtype=np.float32)[None],
                frames,
                axis=0,
            ),
        )
        gt_joints.append(smplx_mano21(joint_gt_16, vert_gt))
        gt_verts.append(vert_gt)
        pred_joints.append(smplx_mano21(joint_pred_16, vert_pred))
        pred_verts.append(vert_pred)

    return (
        torch.stack(pred_joints, dim=1),
        torch.stack(pred_verts, dim=1),
        torch.stack(gt_joints, dim=1),
        torch.stack(gt_verts, dim=1),
    )


def decode_ours_c0(
    sample: dict[str, Any],
    prediction: dict[str, Any],
    endecoder: MANOEnDecoder,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    params_c = load_mano_params(sample["mano_params_c"], device)
    features, _ = prediction_rollout_features(
        prediction,
        params_c,
        device,
        "pred",
    )
    if "transl_c0" not in features:
        raise ValueError("This evaluator currently requires absolute decode_dict.transl_c0")
    with torch.no_grad():
        geometry = endecoder.mano_forward(
            hand_pose=features["hand_pose"],
            betas=features["betas"],
            global_orient=features["global_orient_c0"],
            transl=features["transl_c0"],
        )
    joints = geometry["joints"][0].detach().cpu()
    verts = geometry["verts"][0].detach().cpu()
    return canonicalize_mano21_joints(joints, verts), verts


def selected_mask(
    stable_gt_path: Path,
    sample: dict[str, Any],
    protocol: str,
) -> torch.Tensor:
    with np.load(stable_gt_path, allow_pickle=True) as gt:
        mask = torch.from_numpy(
            np.stack([gt["left_valid"], gt["right_valid"]], axis=1).astype(bool)
        )
    if protocol == "stable_and_ours_bbox":
        sample_mask = sample.get("mask")
        if not isinstance(sample_mask, dict) or "has_bbx_mask" not in sample_mask:
            raise KeyError("sample.mask.has_bbx_mask is required for the shared bbox mask")
        ours_bbox = torch.as_tensor(sample_mask["has_bbx_mask"]).bool()
        if ours_bbox.ndim == 3 and ours_bbox.shape[0] == 1:
            ours_bbox = ours_bbox[0]
        mask &= ours_bbox[: mask.shape[0]]
    return mask


def accumulate_metrics(
    accumulator: MetricAccumulator,
    pred_joints: torch.Tensor,
    pred_verts: torch.Tensor,
    gt_joints: torch.Tensor,
    gt_verts: torch.Tensor,
    mask: torch.Tensor,
    fps: float,
) -> None:
    pred_joints = pred_joints.float()
    pred_verts = pred_verts.float()
    gt_joints = gt_joints.float()
    gt_verts = gt_verts.float()
    mask = mask.bool()

    pred_root = pred_joints[:, :, :1]
    gt_root = gt_joints[:, :, :1]
    root_error = torch.linalg.norm(pred_root - gt_root, dim=-1) * 1000.0
    accumulator.add("wrist_position_error_mm", root_error[mask])
    vertex_error = torch.linalg.norm(pred_verts - gt_verts, dim=-1) * 1000.0
    accumulator.add("mpvpe_mm", vertex_error[mask])
    root_vertex_error = torch.linalg.norm(
        (pred_verts - pred_root) - (gt_verts - gt_root), dim=-1
    ) * 1000.0
    accumulator.add("root_relative_mpvpe_mm", root_vertex_error[mask])

    joint_sets = (
        ("", mano21_to_stable_mano16(pred_joints), mano21_to_stable_mano16(gt_joints)),
        ("mano21_", pred_joints, gt_joints),
    )
    for prefix, pred_joint_set, gt_joint_set in joint_sets:
        joint_error = torch.linalg.norm(pred_joint_set - gt_joint_set, dim=-1) * 1000.0
        accumulator.add(f"{prefix}mpjpe_mm", joint_error[mask])

        root_joint_error = torch.linalg.norm(
            (pred_joint_set - pred_joint_set[:, :, :1])
            - (gt_joint_set - gt_joint_set[:, :, :1]),
            dim=-1,
        ) * 1000.0
        accumulator.add(f"{prefix}root_relative_mpjpe_mm", root_joint_error[mask])

        pred_selected = pred_joint_set[mask]
        gt_selected = gt_joint_set[mask]
        if pred_selected.numel() > 0:
            aligned = batch_similarity_transform(pred_selected, gt_selected)
            pa_error = torch.linalg.norm(aligned - gt_selected, dim=-1) * 1000.0
            accumulator.add(f"{prefix}pa_mpjpe_mm", pa_error)

        if pred_joint_set.shape[0] >= 3:
            triplet_mask = mask[:-2] & mask[1:-1] & mask[2:]
            pred_accel = (
                pred_joint_set[:-2]
                - 2.0 * pred_joint_set[1:-1]
                + pred_joint_set[2:]
            ) * fps**2
            gt_accel = (
                gt_joint_set[:-2]
                - 2.0 * gt_joint_set[1:-1]
                + gt_joint_set[2:]
            ) * fps**2
            accel_error = torch.linalg.norm(pred_accel - gt_accel, dim=-1)
            accumulator.add(f"{prefix}accel_error_mps2", accel_error[triplet_mask])


def per_method_metrics(
    pred_joints: torch.Tensor,
    pred_verts: torch.Tensor,
    gt_joints: torch.Tensor,
    gt_verts: torch.Tensor,
    mask: torch.Tensor,
    fps: float,
) -> dict[str, Any]:
    all_acc = MetricAccumulator()
    accumulate_metrics(all_acc, pred_joints, pred_verts, gt_joints, gt_verts, mask, fps)
    result: dict[str, Any] = {
        "valid_hand_frames": int(mask.sum().item()),
        "all": all_acc.result(),
        "per_hand": {},
    }
    for hand, index in (("left", 0), ("right", 1)):
        hand_acc = MetricAccumulator()
        hand_mask = torch.zeros_like(mask)
        hand_mask[:, index] = mask[:, index]
        accumulate_metrics(
            hand_acc,
            pred_joints,
            pred_verts,
            gt_joints,
            gt_verts,
            hand_mask,
            fps,
        )
        result["per_hand"][hand] = {
            "valid_hand_frames": int(hand_mask.sum().item()),
            **hand_acc.result(),
        }
    return result


def main() -> None:
    args = parse_args()
    add_stablehand_import_path(args.stablehand_root)
    from utils.mano import create_mano_layers

    device = torch.device(args.device)
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device).eval()
    stable_left, stable_right = create_mano_layers(
        args.stablehand_root / "data_loaders" / "mano_models",
        "patched",
    )
    stable_mano = {"left": stable_left, "right": stable_right}

    test_root = args.ours_run_root / "hot3d" / "test"
    sequence_dirs = sorted(test_root.glob("seq_*"))
    stable_gt_root = args.stablehand_root / "data" / "hot3d" / "clips_gt"
    stable_pred_root = args.stablehand_root / "outputs" / "benchmark_hot3d244"

    aggregate = {"stablehand": MetricAccumulator(), "ours": MetricAccumulator()}
    aggregate_hands = {
        method: {"left": MetricAccumulator(), "right": MetricAccumulator()}
        for method in aggregate
    }
    clips: dict[str, Any] = {}
    skipped: list[dict[str, str]] = []

    for sequence_dir in sequence_dirs:
        ours_dir = sequence_dir / "predictions" / args.ours_prediction_name
        sample_path = ours_dir / "sample.pt"
        ours_prediction_path = ours_dir / "predict_output.pt"
        if not sample_path.is_file() or not ours_prediction_path.is_file():
            continue
        sample = load_pt(sample_path)
        clip_id = str(sample.get("meta", {}).get("sequence_id", ""))
        stable_gt_path = stable_gt_root / f"{clip_id}.npz"
        stable_prediction_path = stable_pred_root / f"{clip_id}.npz"
        if not stable_gt_path.is_file() or not stable_prediction_path.is_file():
            continue

        with np.load(stable_gt_path, allow_pickle=True) as gt:
            stable_timestamps = np.asarray(gt["timestamps_ns"])
        ours_timestamps = torch.as_tensor(sample["meta"]["raw_timestamp_ns"]).cpu().numpy()
        if not np.array_equal(stable_timestamps, ours_timestamps):
            skipped.append({"seq": sequence_dir.name, "clip": clip_id, "reason": "timestamp_mismatch"})
            continue

        ours_prediction = load_pt(ours_prediction_path)
        ours_joints_c0, ours_verts_c0 = decode_ours_c0(
            sample,
            ours_prediction,
            endecoder,
            device,
        )
        stable_joints, stable_verts, stable_gt_canon_joints, stable_gt_canon_verts = decode_stablehand(
            stable_gt_path,
            stable_prediction_path,
            stable_mano,
            canonical=True,
        )
        _, _, stable_gt_world_joints, stable_gt_world_verts = decode_stablehand(
            stable_gt_path,
            stable_prediction_path,
            stable_mano,
            canonical=False,
        )
        t_w2c0 = torch.as_tensor(sample["T_w2c_raw"], dtype=torch.float32)[0]
        stable_gt_c0_joints = transform_points(stable_gt_world_joints, t_w2c0)
        stable_gt_c0_verts = transform_points(stable_gt_world_verts, t_w2c0)

        mask = selected_mask(stable_gt_path, sample, args.mask)
        method_data = {
            "stablehand": (
                stable_joints,
                stable_verts,
                stable_gt_canon_joints,
                stable_gt_canon_verts,
            ),
            "ours": (
                ours_joints_c0,
                ours_verts_c0,
                stable_gt_c0_joints,
                stable_gt_c0_verts,
            ),
        }
        clip_result: dict[str, Any] = {
            "seq": sequence_dir.name,
            "valid_hand_frames": int(mask.sum().item()),
            "metrics": {},
        }
        for method, (pred_j, pred_v, gt_j, gt_v) in method_data.items():
            length = min(pred_j.shape[0], gt_j.shape[0], mask.shape[0])
            pred_j, pred_v = pred_j[:length], pred_v[:length]
            gt_j, gt_v = gt_j[:length], gt_v[:length]
            method_mask = mask[:length]
            clip_result["metrics"][method] = per_method_metrics(
                pred_j,
                pred_v,
                gt_j,
                gt_v,
                method_mask,
                args.fps,
            )
            accumulate_metrics(
                aggregate[method], pred_j, pred_v, gt_j, gt_v, method_mask, args.fps
            )
            for hand, index in (("left", 0), ("right", 1)):
                one_hand = torch.zeros_like(method_mask)
                one_hand[:, index] = method_mask[:, index]
                accumulate_metrics(
                    aggregate_hands[method][hand],
                    pred_j,
                    pred_v,
                    gt_j,
                    gt_v,
                    one_hand,
                    args.fps,
                )
        clips[clip_id] = clip_result
        print(
            f"{clip_id} ({sequence_dir.name}) valid={int(mask.sum())} "
            f"Stable={clip_result['metrics']['stablehand']['all']['mpjpe_mm']:.2f} "
            f"Ours={clip_result['metrics']['ours']['all']['mpjpe_mm']:.2f}",
            flush=True,
        )

    summary = {
        method: {
            "all": accumulator.result(),
            "per_hand": {
                hand: hand_acc.result()
                for hand, hand_acc in aggregate_hands[method].items()
            },
        }
        for method, accumulator in aggregate.items()
    }
    report = {
        "schema": "stablehand_gt_native_decode_shared_mano21_v1",
        "scope": {
            "clips": len(clips),
            "clip_ids": sorted(clips),
            "mask": args.mask,
            "fps": args.fps,
        },
        "protocol": {
            "gt": "StableHand HOT3D clips_gt, patched-left MANO",
            "primary_joint_definition": "StableHand/smplx native MANO16",
            "supplemental_joint_definition": "MANO21: common 16 kinematic joints plus shared topology tips (744,320,443,554,671)",
            "stablehand_prediction_decode": "StableHand patched-left SMPL-X MANO in its gravity-canonical frame",
            "ours_prediction_decode": "GenHand model-native MANOEnDecoder decode_dict absolute C0 geometry",
            "ours_gt_frame": "StableHand raw-world GT rigidly transformed by ours sample.T_w2c_raw[0] into C0",
            "alignment": "none for MPJPE/MPVPE; per-frame Sim(3) only for PA-MPJPE",
            "metric_names": {
                "mpjpe_mm": "direct mean error over all joints",
                "root_relative_mpjpe_mm": "mean all-joint error after subtracting each hand's wrist; called Root-MPJPE in the older common70 report",
                "wrist_position_error_mm": "error of joint 0 (wrist) only; not the older report's Root-MPJPE",
            },
            "aggregation": "point-weighted across selected hand-frames; acceleration never crosses clip boundaries",
            "ours_cache_caveat": args.ours_cache_caveat,
        },
        "inputs": {
            "ours_run_root": str(args.ours_run_root),
            "ours_prediction_name": args.ours_prediction_name,
            "stablehand_root": str(args.stablehand_root),
        },
        "summary": summary,
        "clips": clips,
        "skipped": skipped,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"scope": report["scope"], "summary": summary}, indent=2))
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
