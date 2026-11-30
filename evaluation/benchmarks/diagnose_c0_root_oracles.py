#!/usr/bin/env python3
"""Offline root-oracle diagnostics on existing common70 prediction caches.

Never modifies predictions, official reports, checkpoints, or training. All
oracle rows use GT and are diagnostic counterfactuals, not model performance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle
from script.eval_metrics.c0_rollout_metrics import (
    batch_extrinsics, camera_points_to_c0, prediction_rollout_features,
    rotation_geodesic_deg, world_mano_params_to_offset_aware_c0,
)
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.eval_hot3d_common70 import aggregate_native_c0_rows
from script.eval_metrics.model_metrics import (
    _get_mano_endecoder, load_mano_params, load_pt, masked_world_mpjpe_metrics_mm,
    maybe_squeeze_batch, to_tensor, valid_hand_mask,
)


def decode(endecoder, pose, shape, go, transl):
    return endecoder.mano_forward(
        hand_pose=pose, betas=shape, global_orient=go, transl=transl,
    )


def offset_aware_camera_gt(endecoder, params_c, extrinsics):
    """Transform decoded camera GT and recover C0 transl from its physical wrist.

    MANO transl is not a point: rigidly transforming it directly would be wrong.
    Use camera GT because it is exactly the official native-C0 evaluator target.
    """
    geometry_c = endecoder.mano_forward(**params_c)
    target = {key: camera_points_to_c0(value, extrinsics)
              for key, value in geometry_c.items() if key in {"joints", "verts"}}
    c0_from_ct = extrinsics[:, :1] @ torch.linalg.inv(extrinsics)
    rot = c0_from_ct[:, :, None, :3, :3] @ axis_angle_to_matrix(params_c["global_orient"])
    go = matrix_to_axis_angle(rot)
    zero = torch.zeros_like(params_c["transl"])
    offset = decode(endecoder, params_c["hand_pose"], params_c["betas"], go, zero)
    transl = target["joints"][..., 0, :] - offset["joints"][..., 0, :]
    return go, transl, target


def shift_wrist(geometry, wrist):
    displacement = wrist - geometry["joints"][..., 0, :]
    return {key: value + displacement[..., None, :]
            for key, value in geometry.items() if key in {"joints", "verts"}}


def build_oracles(endecoder, features, gt_go, gt_transl, target, gt_params):
    """Parameter swaps plus wrist-controlled variants to expose root-offset effects."""
    pose, shape = features["hand_pose"], features["betas"]
    pred_go, pred_transl = features["global_orient_c0"], features["transl_c0"]
    baseline = decode(endecoder, pose, shape, pred_go, pred_transl)
    gt_go_only = decode(endecoder, pose, shape, gt_go, pred_transl)
    both_roots = decode(endecoder, pose, shape, gt_go, gt_transl)
    return {
        "prediction": baseline,
        "gt_go_only": gt_go_only,
        "gt_transl_only": decode(endecoder, pose, shape, pred_go, gt_transl),
        "gt_go_and_transl": both_roots,
        "gt_go_keep_pred_wrist": shift_wrist(gt_go_only, baseline["joints"][..., 0, :]),
        "gt_wrist_keep_pred_go": shift_wrist(baseline, target["joints"][..., 0, :]),
        "gt_go_and_wrist": shift_wrist(both_roots, target["joints"][..., 0, :]),
        "all_gt_sanity": decode(endecoder, gt_params["hand_pose"], gt_params["betas"],
                                gt_go, gt_transl),
    }


def metric_row(pred_joints, target_joints, mask):
    result = {"valid_hand_frames": int(mask.sum()),
              **masked_world_mpjpe_metrics_mm(pred_joints, target_joints, mask)}
    result["per_hand"] = {}
    for index, hand in enumerate(("left", "right")):
        one = torch.zeros_like(mask)
        one[:, index] = mask[:, index]
        result["per_hand"][hand] = {
            "valid_hand_frames": int(one.sum()),
            **masked_world_mpjpe_metrics_mm(pred_joints, target_joints, one),
        }
    return result


def canonical(geometry):
    return canonicalize_mano21_joints(geometry["joints"][0].cpu(), geometry["verts"][0].cpu())


@torch.inference_mode()
def evaluate_sequence(source, expected, endecoder, device, tolerance):
    sample, prediction = load_pt(Path(source["sample"])), load_pt(Path(source["prediction"]))
    params = load_mano_params(sample["mano_params_c"], device)
    extrinsics = batch_extrinsics(sample["T_w2c_raw"], device)
    features, feature_sources = prediction_rollout_features(prediction, params, device, "pred")
    decode_fields = prediction["decode_dict"]
    if "transl_c0" not in features or "global_orient_c0" not in decode_fields:
        raise ValueError("This diagnostic requires absolute C0 GO and transl predictions")
    if any(key in decode_fields for key in ("delta_global_orient_prev", "delta_global_orient_c0")):
        raise ValueError("Use an absolute GO checkpoint, not a recovered delta-GO cache")
    bbx = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)
    length = min(int(sample["length"]), features["transl_c0"].shape[1],
                 params["transl"].shape[1], extrinsics.shape[1], bbx.shape[0])
    params = {key: value[:, :length] for key, value in params.items()}
    features = {key: value[:, :length] for key, value in features.items()}
    extrinsics = extrinsics[:, :length]
    mask = valid_hand_mask(sample, bbx[:length], length)
    gt_go, gt_transl, target = offset_aware_camera_gt(endecoder, params, extrinsics)
    oracles = build_oracles(endecoder, features, gt_go, gt_transl, target, params)
    target_joints = canonical(target)
    rows = {}
    for name, geometry in oracles.items():
        joints = canonical(geometry)
        if not bool(torch.isfinite(joints[mask]).all()):
            raise ValueError(f"Nonfinite {name} geometry on the fixed evaluation mask")
        row = metric_row(joints, target_joints, mask)
        for count in ("valid_hand_frames", "w_valid_hand_frames", "wa_valid_hand_frames"):
            if row[count] != expected[count]:
                raise ValueError(f"{source['seq']} {name}: changed mask count {count}")
        rows[name] = row
    baseline_diff = {}
    for key in ("w_mpjpe_mm", "wa_mpjpe_mm"):
        baseline_diff[key] = rows["prediction"][key] - expected[key]
        if abs(rows["prediction"][key] - expected[key]) > tolerance:
            raise ValueError(f"Baseline failed reproduction: seq {source['seq']} {key}: "
                             f"{rows['prediction'][key]} vs {expected[key]}")
    roundtrip = max(float(torch.linalg.vector_norm(
        (oracles["all_gt_sanity"][key] - target[key])[0].cpu()[mask], dim=-1,
    ).max()) * 1000 for key in ("joints", "verts"))
    if roundtrip > 0.1:
        raise ValueError(f"GT offset-aware round trip error {roundtrip} mm")
    metrics = {
        "go_error_deg": rotation_geodesic_deg(features["global_orient_c0"][0], gt_go[0]).cpu(),
        "transl_error_mm": torch.linalg.vector_norm(features["transl_c0"][0] - gt_transl[0], dim=-1).cpu() * 1000,
        "wrist_error_mm": torch.linalg.vector_norm(
            oracles["prediction"]["joints"][0, ..., 0, :] - target["joints"][0, ..., 0, :], dim=-1,
        ).cpu() * 1000,
    }
    first_two = torch.zeros_like(mask)
    for hand in range(2):
        indices = torch.nonzero(mask[:, hand], as_tuple=False).flatten()[:2]
        first_two[indices, hand] = True
    errors = {scope: {key: float(value[selected].mean()) for key, value in metrics.items()}
              for scope, selected in (("all_valid", mask), ("first_two_valid", first_two))}
    errors["all_valid"]["count"] = int(mask.sum())
    errors["first_two_valid"]["count"] = int(first_two.sum())
    if isinstance(sample.get("mano_params_w"), dict):
        params_w = {key: value[:, :length] for key, value in
                    load_mano_params(sample["mano_params_w"], device).items()}
        train_go, train_transl = world_mano_params_to_offset_aware_c0(endecoder, params_w, extrinsics)
        errors["train_gt_vs_eval_gt"] = {
            "go_error_deg": float(rotation_geodesic_deg(train_go[0], gt_go[0]).cpu()[mask].mean()),
            "transl_error_mm": float(torch.linalg.vector_norm(train_transl[0]-gt_transl[0], dim=-1).cpu()[mask].mean())*1000,
            "count": int(mask.sum()),
        }
    return {"seq": str(source["seq"]), "sample": source["sample"],
            "prediction": source["prediction"], "feature_sources": feature_sources,
            "variants": rows, "parameter_errors": errors, "gt_roundtrip_max_mm": roundtrip,
            "baseline_minus_official_mm": baseline_diff}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Smoke test only; results marked partial")
    # CPU/GPU MANO float32 kernels and the first-two-frame Sim3 fit can differ
    # by a few hundredths of a millimetre; record every discrepancy explicitly.
    parser.add_argument("--baseline-tolerance-mm", type=float, default=0.05)
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("threads and limit must be positive")
    if args.baseline_tolerance_mm < 0:
        parser.error("baseline tolerance must be non-negative")
    torch.set_num_threads(args.threads)
    summary = json.loads(args.summary_report.read_text())
    source_path = Path(summary["source_reports"]["detected_only"])
    native_path = Path(summary["comparison"]["ours_native_c0_source"])
    source_report = json.loads(source_path.read_text())
    native_report = json.loads(native_path.read_text())
    if native_report["selection_sha256"] != summary["selection"]["sha256"]:
        raise ValueError("Selection SHA mismatch")
    sources = source_report["per_seq"]
    expected = native_report["shared_yolo"]["per_seq"]
    if [str(row["seq"]) for row in sources] != summary["selection"]["seqs"]:
        raise ValueError("Source sequence order differs from summary")
    if [row["seq"] for row in expected] != [row["seq"] for row in sources]:
        raise ValueError("Native/source sequence order differs")
    if args.limit:
        sources, expected = sources[:args.limit], expected[:args.limit]
    # Refuse to overwrite another diagnostic run, including one still running.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    endecoder = _get_mano_endecoder(ROOT / "assets/mano_v1_2", torch.device(args.device))
    rows = []
    for index, (source, reference) in enumerate(zip(sources, expected), 1):
        row = evaluate_sequence(source, reference, endecoder, torch.device(args.device),
                                args.baseline_tolerance_mm)
        rows.append(row)
        (args.output_dir / f"seq_{row['seq']}.json").write_text(json.dumps(row, indent=2, allow_nan=False)+"\n")
        print(f"[{index}/{len(sources)}] seq {row['seq']} baseline W={row['variants']['prediction']['w_mpjpe_mm']:.3f}", flush=True)
    variants = {}
    for name in rows[0]["variants"]:
        entries = [row["variants"][name] for row in rows]
        variants[name] = aggregate_native_c0_rows(entries)
        variants[name]["per_hand"] = {
            hand: aggregate_native_c0_rows([row["per_hand"][hand] for row in entries])
            for hand in ("left", "right")
        }
    errors = {}
    for scope in rows[0]["parameter_errors"]:
        entries = [row["parameter_errors"][scope] for row in rows]
        count = sum(row["count"] for row in entries)
        errors[scope] = {key: sum(row[key]*row["count"] for row in entries)/count
                         for key in entries[0] if key != "count"}
        errors[scope]["count"] = count
    payload = {
        "schema": "c0_absolute_root_oracle_diagnostic_v1", "diagnostic_only": True,
        "partial": len(rows) != summary["selection"]["expected_clips"],
        "checkpoint": summary["checkpoint"], "source_summary": str(args.summary_report),
        "source_summary_sha256": hashlib.sha256(args.summary_report.read_bytes()).hexdigest(),
        "selection_sha256": summary["selection"]["sha256"], "completed_clips": len(rows),
        "mask": "same cached shared-YOLO and GT-valid hand frames as official report",
        "alignment": "independent per-hand Sim3; W first two valid frames; WA all valid frames; refit for each variant",
        "gt_root_source": "camera MANO GT converted to C0 through physical wrist, not affine translation",
        "baseline_reproduction_tolerance_mm": args.baseline_tolerance_mm,
        "baseline_max_sequence_difference_mm": max(abs(value) for row in rows
            for value in row["baseline_minus_official_mm"].values()),
        "gt_roundtrip_max_mm": max(row["gt_roundtrip_max_mm"] for row in rows),
        "variants": variants, "parameter_errors": errors, "per_seq": rows,
        "notes": [
            "All variants except prediction use GT: never report them as model scores.",
            "Parameter swaps keep predicted articulation and shape; GT transl uses GT shape's root offset.",
            "Wrist-controlled variants additionally remove effects of shape-dependent MANO root offsets.",
            "Oracle gains are not additive causal loss contributions or guaranteed trainable gains.",
            "No checkpoint, source cache, official report, or training configuration was modified.",
        ],
    }
    (args.output_dir / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    lines = ["# C0 root oracle diagnostic", "", "GT-oracle diagnostics only; not model performance.", "",
             f"Source checkpoint: `{summary['checkpoint']}`", "",
             f"Clips: {len(rows)}; partial: {payload['partial']}; units: mm, lower is better.", "",
             "| Variant | W | WA | Left W | Right W |", "|---|---:|---:|---:|---:|"]
    for name, row in variants.items():
        lines.append(f"| {name} | {row['w_mpjpe_mm']:.4f} | {row['wa_mpjpe_mm']:.4f} | "
                     f"{row['per_hand']['left']['w_mpjpe_mm']:.4f} | {row['per_hand']['right']['w_mpjpe_mm']:.4f} |")
    lines += ["", *payload["notes"], "", f"GT round-trip max error: {payload['gt_roundtrip_max_mm']:.6f} mm.", ""]
    (args.output_dir / "report.md").write_text("\n".join(lines))
    print(json.dumps({"variants": variants, "parameter_errors": errors}, indent=2), flush=True)


if __name__ == "__main__":
    main()
