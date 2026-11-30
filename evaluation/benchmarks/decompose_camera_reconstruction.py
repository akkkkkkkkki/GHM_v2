#!/usr/bin/env python3
"""CPU-only paired diagnosis of cached camera-space reconstruction predictions.

GT substitutions are diagnostic oracles, not deployable reconstruction scores.
All diagnostics use the original shared-detector/official-GT support. A mismatch
with either source report is an error, rather than a reason to drop more frames.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model.utils.rotation_conversions import axis_angle_to_matrix
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints, resolve_eval_fps
from script.eval_metrics.h5_sample import load_h5_sample
from script.eval_metrics.model_metrics import (
    HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA,
    joint_metric_bundle,
    valid_hand_mask,
)
from script.eval_metrics.shared_detector_protocol import weighted_average

REPLAY_KEYS = (
    "mpjpe_abs_mm", "mpjpe_root_relative_mm", "pa_mpjpe_mm",
    "cam_rte_percent", "cam_accel_error_mps2",
)
COUNTS = ("valid_hand_frames", "valid_rte_frames", "valid_accel_triplets")


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def unbatch(value, ndim):
    value = torch.as_tensor(value).detach().cpu().float()
    if value.ndim == ndim + 1 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != ndim:
        raise ValueError(f"Expected {ndim} dimensions, found {tuple(value.shape)}")
    return value


def diagnostic_arrays(pred, gt, pred_aa, gt_aa):
    # Double precision makes the small-angle rotation calculation stable.
    pred, gt = pred.double(), gt.double()
    pred_r = axis_angle_to_matrix(pred_aa.double())
    gt_r = axis_angle_to_matrix(gt_aa.double())
    rel = pred_r @ gt_r.transpose(-1, -2)
    cosine = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    delta = pred[..., 0, :] - gt[..., 0, :]
    gt_xyz = pred - delta[..., None, :]
    depth_delta = delta * delta.new_tensor([0, 0, 1])
    xy_delta = delta * delta.new_tensor([1, 1, 0])
    rotation_correction = gt_r @ pred_r.transpose(-1, -2)
    gt_xyz_rotation = torch.einsum(
        "fhij,fhkj->fhki", rotation_correction, pred - pred[..., :1, :]
    ) + gt[..., :1, :]

    def mp(points):
        return torch.linalg.vector_norm(points - gt, dim=-1).mean(-1) * 1000

    result = {
        "wrist_l2_mm": torch.linalg.vector_norm(delta, dim=-1) * 1000,
        "wrist_xy_l2_mm": torch.linalg.vector_norm(delta[..., :2], dim=-1) * 1000,
        "global_orientation_deg": torch.rad2deg(torch.acos(cosine)),
        "raw_mpjpe_mm": mp(pred),
        "gt_wrist_xyz_mpjpe_mm": mp(gt_xyz),
        "gt_wrist_z_mpjpe_mm": mp(pred - depth_delta[..., None, :]),
        "gt_wrist_xy_mpjpe_mm": mp(pred - xy_delta[..., None, :]),
        "gt_wrist_xyz_and_orientation_mpjpe_mm": mp(gt_xyz_rotation),
    }
    for axis, name in enumerate("xyz"):
        result[f"wrist_{name}_mae_mm"] = delta[..., axis].abs() * 1000
        result[f"wrist_{name}_bias_mm"] = delta[..., axis] * 1000
    return result


def self_test():
    gt = torch.arange(126, dtype=torch.float64).reshape(1, 2, 21, 3) / 1000
    aa = torch.zeros(1, 2, 3, dtype=torch.float64)
    pred = gt + torch.tensor([0., 0., .01])
    arrays = diagnostic_arrays(pred, gt, aa, aa)
    expected = {
        "wrist_l2_mm": 10, "wrist_xy_l2_mm": 0, "wrist_z_mae_mm": 10,
        "raw_mpjpe_mm": 10, "gt_wrist_xyz_mpjpe_mm": 0,
        "gt_wrist_z_mpjpe_mm": 0, "gt_wrist_xy_mpjpe_mm": 10,
        "global_orientation_deg": 0,
    }
    for key, value in expected.items():
        torch.testing.assert_close(arrays[key], torch.full_like(arrays[key], value), atol=1e-5, rtol=0)
    pred_aa = aa.clone()
    pred_aa[..., 2] = math.pi / 2
    rotation = axis_angle_to_matrix(pred_aa)
    pred = torch.einsum("fhij,fhkj->fhki", rotation, gt - gt[..., :1, :]) + gt[..., :1, :]
    arrays = diagnostic_arrays(pred, gt, pred_aa, aa)
    torch.testing.assert_close(arrays["global_orientation_deg"], torch.full((1, 2), 90., dtype=torch.float64))
    torch.testing.assert_close(arrays["gt_wrist_xyz_and_orientation_mpjpe_mm"], torch.zeros((1, 2), dtype=torch.float64), atol=1e-8, rtol=0)
    print("Synthetic translation and rotation checks passed", flush=True)


def check_replay(actual, expected, context):
    errors = {}
    for key in REPLAY_KEYS:
        if actual.get(key) is None or expected.get(key) is None:
            if actual.get(key) != expected.get(key):
                raise ValueError(f"{context}: missing {key}")
            continue
        error = abs(actual[key] - expected[key])
        # Check both models using ONE official GT cache. Historical reports can
        # have small numerical differences from separate MANO geometry caches.
        # Bound the replay discrepancy below half the reported 0.01 mm digit.
        tolerance = 0.005 if key.endswith("mm") else 1e-4
        if error > tolerance:
            raise ValueError(f"{context}: {key} differs by {error}: {actual[key]} vs {expected[key]}")
        errors[key] = error
    for key in COUNTS:
        if actual[key] != expected[key]:
            raise ValueError(f"{context}: {key} {actual[key]} != {expected[key]}")
    return errors


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def run(args):
    paths = {"full": args.full_report, "reg_only": args.reg_report}
    reports = {name: json.loads(path.read_text()) for name, path in paths.items()}
    indexes = {name: {str(r["seq"]): r for r in report["per_seq"]} for name, report in reports.items()}
    seqs = sorted(indexes["full"], key=int)
    if set(seqs) != set(indexes["reg_only"]):
        raise ValueError("Sequence sets differ")
    for report in reports.values():
        if report["gt_geometry_schema"] != HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA:
            raise ValueError("Unexpected GT geometry schema")
        if len(seqs) != report["expected_sequences"] or len(seqs) != report["completed_sequences"]:
            raise ValueError("Incomplete input report")

    args.output_root.mkdir(parents=True, exist_ok=True)
    replay_rows = {name: [] for name in paths}
    accumulated = {name: {} for name in paths}
    per_seq, frame_rows, support = [], [], []
    mask_dump = {}
    max_replay_errors = {key: 0. for key in REPLAY_KEYS}
    for index, seq in enumerate(seqs, 1):
        source = {name: rows[seq] for name, rows in indexes.items()}
        gt_path = Path(source["full"]["gt_h5"])
        if gt_path != Path(source["reg_only"]["gt_h5"]):
            raise ValueError(f"seq {seq}: different GT paths")
        sample = load_h5_sample(gt_path)
        if sample.get("hot3d_left_gt_convention") != "original_beta_corrected_left_shapedirs":
            raise ValueError(f"seq {seq}: incorrect left-hand convention")
        cache_path = args.gt_cache_root / f"seq_{seq}.pt"
        cache = load_pt(cache_path)
        if (cache.get("schema") != HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA
                or cache.get("source_h5") != str(gt_path)
                or cache.get("source_mtime_ns") != gt_path.stat().st_mtime_ns):
            raise ValueError(f"Stale or mismatched GT cache: {cache_path}")
        gt = unbatch(cache["joints"], 4)
        gt_aa = unbatch(sample["mano_params_c"]["global_orient"], 3)
        lengths, masks, boxes = {}, {}, {}
        loaded = {}
        for name, row in source.items():
            pred_path = Path(row["prediction"])
            payload = load_pt(pred_path)
            joints = unbatch(payload["pred_geom_c"]["joints"], 4)
            verts = unbatch(payload["pred_geom_c"]["verts"], 4)
            joints = canonicalize_mano21_joints(joints, verts)
            pred_aa = unbatch(payload["pred_mano_params_c"]["global_orient"], 3)
            original_input = load_pt(pred_path.parents[2] / "inputs/detector/sample.pt")
            bbox = unbatch(original_input["bbx_xys"], 3)
            length = min(int(sample["length"]), len(bbox), len(gt), len(joints))
            if length != row["frames"] or len(pred_aa) < length or len(gt_aa) < length:
                raise ValueError(f"seq {seq}/{name}: frame length mismatch")
            mask = valid_hand_mask(sample, bbox[:length], length)
            for label, value in (("joints", joints), ("verts", verts), ("orientation", pred_aa), ("gt", gt), ("gt_orientation", gt_aa)):
                if not torch.isfinite(value[:length][mask]).all():
                    raise ValueError(f"seq {seq}/{name}: nonfinite {label} on scoring support")
            lengths[name], masks[name], boxes[name] = length, mask, bbox[:length]
            loaded[name] = joints[:length], pred_aa[:length]
            del original_input, payload, verts
        if lengths["full"] != lengths["reg_only"] or not torch.equal(masks["full"], masks["reg_only"]):
            raise ValueError(f"seq {seq}: scoring supports differ")
        if not torch.equal(boxes["full"], boxes["reg_only"]):
            raise ValueError(f"seq {seq}: detector boxes differ")
        length, mask = lengths["full"], masks["full"]
        gt, gt_aa = gt[:length], gt_aa[:length]
        _, fps, _ = resolve_eval_fps("hot3d", None, gt_path)
        mask_hash = hashlib.sha256(mask.numpy().tobytes()).hexdigest()
        mask_dump[f"seq_{seq}"] = mask.numpy()
        support.append({"seq": seq, "frames": length, "valid_hand_frames": int(mask.sum()), "mask_sha256": mask_hash})

        for name, (joints, pred_aa) in loaded.items():
            replay = joint_metric_bundle(joints, gt, mask, fps)
            replay["valid_hand_frames"] = int(mask.sum())
            errors = check_replay(replay, source[name], f"seq {seq}/{name}")
            for key, error in errors.items():
                max_replay_errors[key] = max(max_replay_errors[key], error)
            replay_rows[name].append(replay)
            arrays = diagnostic_arrays(joints, gt, pred_aa, gt_aa)
            for hand, hindex in (("both", None), ("left", 0), ("right", 1)):
                selection = mask.clone()
                if hindex is not None:
                    selection[:, 1 - hindex] = False
                    hand_replay = joint_metric_bundle(joints, gt, selection, fps)
                    hand_replay["valid_hand_frames"] = int(selection.sum())
                    hand_errors = check_replay(hand_replay, source[name]["per_hand"][hand], f"seq {seq}/{name}/{hand}")
                    for key, error in hand_errors.items():
                        max_replay_errors[key] = max(max_replay_errors[key], error)
                values = {key: value[selection].numpy() for key, value in arrays.items()}
                for key, value in values.items():
                    if not np.isfinite(value).all():
                        raise ValueError(f"Nonfinite diagnostic {name}/{seq}/{hand}/{key}")
                    accumulated[name].setdefault(hand, {}).setdefault(key, []).append(value)
                per_seq.append({"model": name, "seq": seq, "hand": hand,
                                "valid_hand_frames": int(selection.sum()),
                                **{key: float(value.mean()) if len(value) else None for key, value in values.items()}})
            for frame, hand in mask.nonzero().tolist():
                frame_rows.append({"model": name, "seq": seq, "frame_index": frame,
                                   "hand": "left" if hand == 0 else "right",
                                   **{key: float(value[frame, hand]) for key, value in arrays.items()}})
        if index % 5 == 0 or index == len(seqs):
            print(f"[{index}/{len(seqs)}] seq_{seq}: paired support and source metrics verified", flush=True)

    summaries, replay_aggregate = [], {}
    for name in paths:
        aggregate = weighted_average(replay_rows[name], REPLAY_KEYS)
        # Do not emit unrelated world metrics or coverage denominators that
        # were not collected by this camera-only diagnostic.
        replay_aggregate[name] = {key: aggregate[key] for key in (*REPLAY_KEYS, *COUNTS)}
        check_replay(replay_aggregate[name], reports[name]["aggregate"], f"aggregate/{name}")
        for hand, metrics in accumulated[name].items():
            joined = {key: np.concatenate(value) for key, value in metrics.items()}
            row = {"model": name, "hand": hand,
                   "valid_hand_frames": len(next(iter(joined.values()))),
                   **{key: float(value.mean()) for key, value in joined.items()}}
            for axis in "xyz":
                row[f"wrist_{axis}_rmse_mm"] = float(np.sqrt(np.square(joined[f"wrist_{axis}_bias_mm"]).mean()))
            summaries.append(row)
    output = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu", "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sources": {name: {"report": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in paths.items()},
        "gt_cache_root": str(args.gt_cache_root),
        "completed_sequences": len(seqs), "support": support,
        "mask_and_detector_bbox_exact_match": True,
        "source_metric_replay_passed": True, "max_sequence_or_hand_replay_error": max_replay_errors,
        "replay_tolerance": {"mm_metrics": 0.005, "other_metrics": 0.0001},
        "replayed_metrics": replay_aggregate, "summary": summaries,
        "notes": [
            "All errors use camera coordinates; Z is optical depth, XY are camera-plane distances in mm, not pixels.",
            "The wrist is canonical MANO21 joint 0, not the raw MANO transl parameter.",
            "Orientation is the geodesic angle between predicted and official GT camera-space MANO global rotations.",
            "GT wrist XYZ correction equals root-relative MPJPE; it is not independent evidence.",
            "GT substitutions are post-hoc diagnostic oracles, not model inputs or deployable results.",
            "Norm-valued metric differences are not an additive causal decomposition.",
            "This comparison alone does not identify the training mechanism or training-seed variance.",
        ],
    }
    (args.output_root / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    write_csv(args.output_root / "summary.csv", summaries)
    write_csv(args.output_root / "per_sequence.csv", per_seq)
    write_csv(args.output_root / "per_frame.csv", frame_rows)
    np.savez_compressed(args.output_root / "scoring_masks.npz", **mask_dump)
    print(json.dumps({"output": str(args.output_root), "summary": [r for r in summaries if r["hand"] == "both"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-report", type=Path)
    parser.add_argument("--reg-report", type=Path)
    parser.add_argument("--gt-cache-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    self_test()
    if args.self_test:
        return
    for name in ("full_report", "reg_report", "gt_cache_root", "output_root"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    run(args)


if __name__ == "__main__":
    main()
