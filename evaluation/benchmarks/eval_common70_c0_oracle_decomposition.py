#!/usr/bin/env python3
"""Oracle-decompose naive C0 errors on the common70 first-frame-valid mask."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.c0_rollout_metrics import (  # noqa: E402
    batch_extrinsics,
    camera_points_to_c0,
    prediction_rollout_features,
    predicted_camera_pose_to_c0,
    rollout_c0_geometry,
    world_mano_params_to_offset_aware_c0,
    world_points_to_camera,
)
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    load_mano_params,
    load_pt,
    masked_world_mpjpe_metrics_mm,
    maybe_squeeze_batch,
    to_tensor,
    valid_hand_mask,
)


SOURCE_SCHEMAS = {
    "ours_hot3d_common70_naive_c0_rollout_v1",
    "ours_hot3d_all333_naive_c0_rollout_v1",
}
OUTPUT_SCHEMA = "ours_hot3d_common70_c0_oracle_decomposition_v1"
HANDS = (("left", 0), ("right", 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--handflow-report", type=Path)
    parser.add_argument(
        "--validity-prediction-root",
        type=Path,
        help="Optional seq_<id>/predict_output.pt root whose valid mask is intersected.",
    )
    parser.add_argument("--scope", choices=("shared_yolo", "all_gt_valid"), default="shared_yolo")
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT / "assets/mano_v1_2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", type=Path, required=True)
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


def batch_tensor(value: Any, device: torch.device) -> torch.Tensor:
    tensor = to_tensor(value).to(device)
    return tensor.unsqueeze(0) if tensor.ndim == 3 else tensor


def aggregate_metric_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for metric in ("w", "wa"):
        value_key = f"{metric}_mpjpe_mm"
        count_key = f"{metric}_valid_hand_frames"
        pairs = [
            (float(row[value_key]), int(row[count_key]))
            for row in rows
            if row.get(value_key) is not None and int(row.get(count_key, 0)) > 0
        ]
        count = sum(weight for _, weight in pairs)
        output[value_key] = (
            sum(value * weight for value, weight in pairs) / count if count else None
        )
        output[count_key] = count
    output["valid_hand_frames"] = output["w_valid_hand_frames"]
    return output


def weighted_scalar(rows: list[dict[str, Any]], key: str, count_key: str) -> float | None:
    pairs = [
        (float(row[key]), int(row[count_key]))
        for row in rows
        if row.get(key) is not None and int(row.get(count_key, 0)) > 0
    ]
    count = sum(weight for _, weight in pairs)
    return sum(value * weight for value, weight in pairs) / count if count else None


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    xx = sum((value - mean_x) ** 2 for value in xs)
    yy = sum((value - mean_y) ** 2 for value in ys)
    if xx <= 0.0 or yy <= 0.0:
        return None
    return sum(
        (x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)
    ) / math.sqrt(xx * yy)


def motion_metrics(
    joints_c0: torch.Tensor,
    bbx: torch.Tensor,
    hand_mask: torch.Tensor,
    hand_index: int,
) -> dict[str, Any]:
    valid = hand_mask[:, hand_index]
    adjacent = valid[1:] & valid[:-1]
    adjacent_count = int(adjacent.sum().item())
    root = joints_c0[:, hand_index, 0]
    root_relative = joints_c0[:, hand_index] - root[:, None]
    root_step = torch.linalg.norm(root[1:] - root[:-1], dim=-1) * 1000.0
    articulation_step = (
        torch.linalg.norm(root_relative[1:] - root_relative[:-1], dim=-1).mean(-1)
        * 1000.0
    )
    bbox_scale = bbx[:, hand_index, 2]
    return {
        "valid_hand_frames": int(valid.sum().item()),
        "valid_adjacent_pairs": adjacent_count,
        "root_motion_mm_per_frame": (
            float(root_step[adjacent].mean()) if adjacent_count else None
        ),
        "articulation_motion_mm_per_frame": (
            float(articulation_step[adjacent].mean()) if adjacent_count else None
        ),
        "mean_bbox_scale_px": (
            float(bbox_scale[valid].mean()) if bool(valid.any()) else None
        ),
    }


def main() -> None:
    args = parse_args()
    source_path = args.source_report.expanduser().resolve()
    output_path = args.output_json.expanduser().resolve()
    source = load_json(source_path)
    if source.get("schema") not in SOURCE_SCHEMAS:
        raise ValueError(f"Unexpected source schema: {source.get('schema')!r}")
    if source.get("require_valid_first_frame") is not True:
        raise ValueError("Source report does not use the first-frame anchor mask")
    block = source.get(args.scope)
    rows = block.get("per_seq") if isinstance(block, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Source report has no {args.scope} rows")

    handflow_by_seq: dict[str, dict[str, Any]] = {}
    handflow_path = None
    if args.handflow_report is not None:
        handflow_path = args.handflow_report.expanduser().resolve()
        handflow = load_json(handflow_path)
        handflow_rows = (
            handflow.get("per_seq")
            if args.scope == "shared_yolo"
            else handflow.get("all_gt_valid", {}).get("per_seq")
        )
        if not isinstance(handflow_rows, list):
            raise ValueError("HandFlow report has no compatible per-sequence rows")
        handflow_by_seq = {str(row["seq"]): row for row in handflow_rows}

    validity_root = (
        args.validity_prediction_root.expanduser().resolve()
        if args.validity_prediction_root is not None
        else None
    )
    if validity_root is not None and not validity_root.is_dir():
        raise FileNotFoundError(validity_root)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    # Tiny 3x3 alignment SVDs are substantially slower with a large CPU thread pool.
    torch.set_num_threads(1)
    endecoder = MANOEnDecoder(
        mano_assets_root=args.mano_assets_root.expanduser().resolve()
    ).to(device).eval()

    result_rows: list[dict[str, Any]] = []
    for index, source_row in enumerate(rows, start=1):
        seq = str(source_row["seq"])
        sample_path = Path(str(source_row["sample"])).expanduser().resolve()
        prediction_path = Path(str(source_row["prediction"])).expanduser().resolve()
        sample = load_pt(sample_path)
        prediction = load_pt(prediction_path)
        params_c = load_mano_params(sample["mano_params_c"], device)
        params_w = load_mano_params(sample["mano_params_w"], device)
        t_w2c_raw = batch_extrinsics(sample["T_w2c_raw"], device)
        base_features, feature_sources = prediction_rollout_features(
            prediction, params_c, device, "pred"
        )
        if "transl_c0" not in base_features:
            raise ValueError(f"seq_{seq}: oracle decomposition requires absolute transl_c0")
        decode = prediction.get("decode_dict")
        if not isinstance(decode, dict) or "global_orient_c0" not in decode:
            raise ValueError(f"seq_{seq}: missing absolute global_orient_c0")
        absolute_orientation = batch_tensor(decode["global_orient_c0"], device)
        gt_orientation, gt_translation = world_mano_params_to_offset_aware_c0(
            endecoder, params_w, t_w2c_raw
        )
        _, _, direct_translation = predicted_camera_pose_to_c0(
            endecoder, prediction, device, t_w2c_raw
        )

        variants = {
            "pred_delta_orientation": dict(base_features),
            "pred_absolute_orientation": {
                **base_features,
                "global_orient_c0": absolute_orientation,
            },
            "gt_translation": {
                **base_features,
                "transl_c0": gt_translation,
            },
            "gt_orientation": {
                **base_features,
                "global_orient_c0": gt_orientation,
            },
            "gt_root": {
                **base_features,
                "global_orient_c0": gt_orientation,
                "transl_c0": gt_translation,
            },
            "gt_pose_shape": {
                **base_features,
                "hand_pose": params_c["hand_pose"],
                "betas": params_c["betas"],
            },
            "full_gt": {
                **base_features,
                "hand_pose": params_c["hand_pose"],
                "betas": params_c["betas"],
                "global_orient_c0": gt_orientation,
                "transl_c0": gt_translation,
            },
        }

        with torch.no_grad():
            gt_geom_c = endecoder.mano_forward(**params_c)
        bbx_all = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)
        length = min(
            int(sample.get("length", bbx_all.shape[0])),
            bbx_all.shape[0],
            t_w2c_raw.shape[1],
            gt_geom_c["joints"].shape[1],
            *(features["transl_c0"].shape[1] for features in variants.values()),
        )
        bbx = bbx_all[:length]
        mask = valid_hand_mask(sample, bbx, length)
        mask = mask & mask[:1]
        validity_prediction = None
        if validity_root is not None:
            validity_path = validity_root / f"seq_{seq}" / "predict_output.pt"
            validity_prediction = load_pt(validity_path)
            external_valid = maybe_squeeze_batch(
                to_tensor(validity_prediction["valid"]), 2
            )[:length].bool()
            if tuple(external_valid.shape) != tuple(mask.shape):
                raise ValueError(
                    f"seq_{seq}: external validity shape {tuple(external_valid.shape)} "
                    f"does not match mask {tuple(mask.shape)}"
                )
            mask = mask & external_valid
        gt_joints_c0 = camera_points_to_c0(
            gt_geom_c["joints"][:, :length], t_w2c_raw[:, :length]
        )[0].detach().cpu()
        gt_verts_c0 = camera_points_to_c0(
            gt_geom_c["verts"][:, :length], t_w2c_raw[:, :length]
        )[0].detach().cpu()
        gt_joints_c0 = canonicalize_mano21_joints(gt_joints_c0, gt_verts_c0)

        variant_metrics: dict[str, dict[str, dict[str, Any]]] = {}
        for name, features in variants.items():
            geom_w = rollout_c0_geometry(
                endecoder,
                features,
                direct_translation[:, 0],
                t_w2c_raw,
            )
            fixed_w2c0 = t_w2c_raw[:, :1].expand(-1, length, -1, -1)
            pred_joints_c0 = world_points_to_camera(
                geom_w["joints"][:, :length], fixed_w2c0
            )[0].detach().cpu()
            pred_verts_c0 = world_points_to_camera(
                geom_w["verts"][:, :length], fixed_w2c0
            )[0].detach().cpu()
            pred_joints_c0 = canonicalize_mano21_joints(
                pred_joints_c0, pred_verts_c0
            )
            variant_metrics[name] = {}
            for hand_name, hand_index in HANDS:
                hand_mask = torch.zeros_like(mask)
                hand_mask[:, hand_index] = mask[:, hand_index]
                variant_metrics[name][hand_name] = {
                    "valid_hand_frames": int(hand_mask.sum().item()),
                    **masked_world_mpjpe_metrics_mm(
                        pred_joints_c0, gt_joints_c0, hand_mask
                    ),
                }

        expected_right = int(
            source_row["per_hand"]["right"].get("valid_hand_frames", 0) or 0
        )
        observed_right = int(
            variant_metrics["pred_delta_orientation"]["right"][
                "valid_hand_frames"
            ]
        )
        if validity_root is None and observed_right != expected_right:
            raise ValueError(
                f"seq_{seq}: right-hand mask changed: "
                f"expected={expected_right}, observed={observed_right}"
            )
        baseline_w = variant_metrics["pred_delta_orientation"]["right"].get(
            "w_mpjpe_mm"
        )
        reported_w = source_row["per_hand"]["right"].get("w_mpjpe_mm")
        if validity_root is None and baseline_w is not None and reported_w is not None:
            if abs(float(baseline_w) - float(reported_w)) > 1e-3:
                raise ValueError(
                    f"seq_{seq}: baseline reproduction failed: "
                    f"oracle={baseline_w}, report={reported_w}"
                )

        motion = {
            hand_name: motion_metrics(gt_joints_c0, bbx, mask, hand_index)
            for hand_name, hand_index in HANDS
        }
        handflow_right = None
        if handflow_by_seq:
            handflow_row = handflow_by_seq.get(seq)
            if handflow_row is None:
                raise ValueError(f"seq_{seq}: missing HandFlow row")
            handflow_right = handflow_row["per_hand"]["right"].get(
                "native_world_w_mpjpe_mm"
            )
        result_rows.append(
            {
                "seq": seq,
                "sample": str(sample_path),
                "prediction": str(prediction_path),
                "variants": variant_metrics,
                "motion": motion,
                "handflow_right_w_mpjpe_mm": handflow_right,
            }
        )
        print(f"[c0-oracle] {index}/{len(rows)} seq_{seq}", flush=True)

    variant_names = list(result_rows[0]["variants"])
    aggregate: dict[str, dict[str, dict[str, Any]]] = {}
    for variant in variant_names:
        aggregate[variant] = {
            hand_name: aggregate_metric_rows(
                [row["variants"][variant][hand_name] for row in result_rows]
            )
            for hand_name, _ in HANDS
        }

    motion_aggregate: dict[str, dict[str, Any]] = {}
    for hand_name, _ in HANDS:
        hand_rows = [row["motion"][hand_name] for row in result_rows]
        motion_aggregate[hand_name] = {
            "valid_hand_frames": sum(
                int(row["valid_hand_frames"]) for row in hand_rows
            ),
            "valid_adjacent_pairs": sum(
                int(row["valid_adjacent_pairs"]) for row in hand_rows
            ),
            "root_motion_mm_per_frame": weighted_scalar(
                hand_rows, "root_motion_mm_per_frame", "valid_adjacent_pairs"
            ),
            "articulation_motion_mm_per_frame": weighted_scalar(
                hand_rows,
                "articulation_motion_mm_per_frame",
                "valid_adjacent_pairs",
            ),
            "mean_bbox_scale_px": weighted_scalar(
                hand_rows, "mean_bbox_scale_px", "valid_hand_frames"
            ),
        }

    correlation: dict[str, float | int | None] = {}
    right_rows = [
        row
        for row in result_rows
        if int(row["motion"]["right"]["valid_hand_frames"]) > 0
        and row["variants"]["pred_delta_orientation"]["right"].get(
            "w_mpjpe_mm"
        )
        is not None
    ]
    right_w = [
        float(row["variants"]["pred_delta_orientation"]["right"]["w_mpjpe_mm"])
        for row in right_rows
    ]
    for key in (
        "root_motion_mm_per_frame",
        "articulation_motion_mm_per_frame",
        "mean_bbox_scale_px",
    ):
        pairs = [
            (
                float(row["motion"]["right"][key]),
                float(row["variants"]["pred_delta_orientation"]["right"]["w_mpjpe_mm"]),
            )
            for row in right_rows
            if row["motion"]["right"].get(key) is not None
        ]
        correlation[f"right_w_vs_{key}_pearson"] = pearson(
            [pair[0] for pair in pairs], [pair[1] for pair in pairs]
        )
    hf_pairs = [
        (
            float(row["variants"]["pred_delta_orientation"]["right"]["w_mpjpe_mm"])
            - float(row["handflow_right_w_mpjpe_mm"]),
            row,
        )
        for row in right_rows
        if row.get("handflow_right_w_mpjpe_mm") is not None
    ]
    for key in ("root_motion_mm_per_frame", "articulation_motion_mm_per_frame"):
        pairs = [
            (float(row["motion"]["right"][key]), gap)
            for gap, row in hf_pairs
            if row["motion"]["right"].get(key) is not None
        ]
        correlation[f"ours_minus_handflow_right_w_vs_{key}_pearson"] = pearson(
            [pair[0] for pair in pairs], [pair[1] for pair in pairs]
        )
    correlation["num_right_sequences"] = len(right_w)

    payload = {
        "schema": OUTPUT_SCHEMA,
        "source_report": str(source_path),
        "source_report_sha256": sha256(source_path),
        "handflow_report": str(handflow_path) if handflow_path else None,
        "handflow_report_sha256": sha256(handflow_path) if handflow_path else None,
        "scope": args.scope,
        "mask": "shared protocol hand mask AND the same hand is valid at frame 0",
        "validity_prediction_root": str(validity_root) if validity_root else None,
        "variant_definitions": {
            "pred_delta_orientation": "full prediction; adjacent delta_global_orient_prev rollout",
            "pred_absolute_orientation": "replace rollout orientation with predicted absolute global_orient_c0",
            "gt_translation": "predicted pose/shape/orientation with GT transl_c0",
            "gt_orientation": "predicted pose/shape/translation with GT global_orient_c0",
            "gt_root": "predicted pose/shape with GT transl_c0 and GT global_orient_c0",
            "gt_pose_shape": "GT hand_pose/betas with predicted translation and rollout orientation",
            "full_gt": "GT hand_pose/betas/translation/orientation sanity oracle",
        },
        "prediction_orientation_source": feature_sources["orientation"],
        "aggregate": aggregate,
        "motion_aggregate": motion_aggregate,
        "motion_correlations": correlation,
        "per_seq": result_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(output_path, flush=True)


if __name__ == "__main__":
    main()
