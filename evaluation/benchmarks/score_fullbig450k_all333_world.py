#!/usr/bin/env python3
"""Score explicit all333 paired direct-C0 predictions and corrected HaWoR geometry.

Every mask is exported. Alignment is refitted for each support set, never obtained
by filtering already-aligned errors. Existing common70 reports remain read-only.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.run_fullbig450k_all333_world import (
    CHECKPOINT, COMMON70, CONFIG, DEFAULT_OUTPUT, DETECTOR, GT, GT_CACHE,
    HAWOR_SOURCE, VIPE, read, require, sha, signature, write,
)
from script.eval_metrics.c0_rollout_metrics import camera_points_to_c0, prediction_rollout_features
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.h5_sample import load_eval_sample
from script.eval_metrics.model_metrics import _get_mano_endecoder, masked_world_mpjpe_metrics_mm, valid_hand_mask
from script.eval_metrics.make_camera_source_w_report import aggregate_rows

METHODS = ("ghm_gt", "ghm_vipe", "hawor")
SCOPES = ("both", "left", "right")
GT_SCHEMA = "hot3d_original_beta_corrected_left_shapedirs_v1"
REPRO_TOLERANCE_MM = 0.01


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def counts(mask):
    return dict(both=int(mask.sum()), left=int(mask[:, 0].sum()), right=int(mask[:, 1].sum()))


def score(points, target, mask):
    require(points.shape == target.shape and points.shape[:2] == mask.shape,
            "Scoring must not silently truncate frames")
    require(bool(torch.isfinite(points[mask]).all()) and bool(torch.isfinite(target[mask]).all()),
            "Nonfinite geometry on selected mask")
    result = {}
    for scope in SCOPES:
        selected = mask.clone()
        if scope != "both":
            selected[:, 1 if scope == "left" else 0] = False
        result[scope] = dict(masked_world_mpjpe_metrics_mm(points, target, selected),
                             valid_hand_frames=int(selected.sum()))
    return result


def coverage(metrics, valid_gt, requested):
    out = dict(metrics, gt_valid_hand_frames=valid_gt, protocol_valid_hand_frames=requested)
    for prefix, denominator in (("protocol", requested), ("gt", valid_gt)):
        out[f"coverage_of_{prefix}"] = metrics["valid_hand_frames"] / denominator if denominator else None
        for metric in ("w", "wa"):
            out[f"{metric}_coverage_of_{prefix}"] = metrics[f"{metric}_valid_hand_frames"] / denominator if denominator else None
    return out


def summarize(rows, field):
    result = {}
    for scope in SCOPES:
        result[scope] = {}
        for method in METHODS:
            metrics = aggregate_rows([r[field][method][scope] for r in rows])
            # W excludes one-frame hands; preserve actual mask support separately.
            metrics["valid_hand_frames"] = sum(r[field][method][scope]["valid_hand_frames"] for r in rows)
            result[scope][method] = coverage(metrics, sum(r["gt_counts"][scope] for r in rows),
                                           sum(r["protocol_counts"][scope] for r in rows))
    return result


def metric_deltas(actual, expected, tolerance=REPRO_TOLERANCE_MM):
    result = {}
    passed = True
    for metric in ("w", "wa"):
        key = metric + "_mpjpe_mm"
        count = metric + "_valid_hand_frames"
        a, b = actual[key], expected[key]
        delta = None if a is None or b is None else a - b
        ok = actual[count] == expected[count] and (
            (a is None and b is None) or (delta is not None and abs(delta) <= tolerance))
        passed &= ok
        result[metric] = dict(actual_mm=a, reference_mm=b, delta_mm=delta,
                              actual_frames=actual[count], reference_frames=expected[count], passed=ok)
    return dict(passed=passed, metrics=result)


def native_c0(prediction, endecoder):
    # Empty anchors: neither predicted C0 orientation nor translation can be filled from GT.
    features, sources = prediction_rollout_features(prediction, {}, torch.device("cpu"), "pred")
    require("transl_c0" in features and "global_orient_c0" in features, "Direct C0 features missing")
    with torch.inference_mode():
        geom = endecoder.mano_forward(hand_pose=features["hand_pose"], betas=features["betas"],
                                     global_orient=features["global_orient_c0"], transl=features["transl_c0"])
    return canonicalize_mano21_joints(geom["joints"][0], geom["verts"][0]).cpu(), sources


def verify_prediction(directory, method, seq, manifest, manifest_hash):
    marker = read(directory / "paired_run_completed.json")
    contract = marker["contract"]
    require(contract["run_manifest_sha256"] == manifest_hash and contract["seq"] == seq
            and contract["method"] == method, f"seq_{seq}: wrong paired inference provenance")
    require(marker["prediction"] == signature(directory / "predict_output.pt"), "Prediction changed")
    meta = read(directory / "regression_direct_meta.json")
    require(Path(meta["checkpoint_path"]).resolve() == CHECKPOINT.resolve()
            and meta["mode"] == "reconstruction_regression_direct"
            and meta["inference_code_fingerprint"] == manifest["inference_code_fingerprint"],
            f"seq_{seq}: wrong checkpoint/inference mode/code")
    require(Path(meta["source_sample_path"]).resolve() ==
            (Path(manifest["detector_root"]) / f"seq_{seq}/inputs/detector/sample.pt").resolve(), "Wrong detector inputs")
    override = meta.get("camera_trajectory_override")
    if method == "ghm_gt":
        require(override is None, "GT branch unexpectedly overrides camera")
    else:
        require(override and override["source"] == "vipe_c2w_inverse"
                and Path(override["path"]).resolve() == (VIPE / f"seq_{seq}/vipe.npz").resolve(),
                "ViPE branch camera source incorrect")
    return dict(prediction=signature(directory / "predict_output.pt"),
                metadata=signature(directory / "regression_direct_meta.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_root.resolve()
    require(not (output / "report.json").exists(), "Refusing to overwrite completed report")
    torch.set_num_threads(1)
    manifest_path = output / "run_manifest.json"
    manifest = read(manifest_path)
    manifest_hash = sha(manifest_path)
    seqs = manifest["seqs"]
    require(len(seqs) == len(set(seqs)) == 333, "Incomplete sequence manifest")
    require(manifest["checkpoint"] == signature(CHECKPOINT) and manifest["config"] == signature(CONFIG),
            "Pinned checkpoint/config changed")
    for source in manifest["code"] + manifest["inputs"]:
        require(signature(source["path"]) == source, f"Source changed during run: {source['path']}")
    hawor_path = output / "hawor/report.json"
    hawor = read(hawor_path)
    require(hawor["schema"] == "hawor_hot3d_native_slam_timestamp_v2" and hawor["seqs"] == seqs,
            "Require complete timestamp-corrected all333 HaWoR")
    require(hawor["source_report_sha256"] == sha(HAWOR_SOURCE), "HaWoR provenance changed")
    hw_rows = {str(r["seq"]): r for r in hawor["per_seq"]}
    source_rows = {str(r["seq"]): r for r in read(manifest["seq_manifest"])["per_seq"]}
    reference = read(COMMON70)
    ref_rows = {str(r["seq"]): r for r in reference["per_seq"]}
    endecoder = _get_mano_endecoder(ROOT / "assets/mano_v1_2", torch.device("cpu"))
    rows, reproduction = [], []
    (output / "masks").mkdir(exist_ok=True)
    (output / "per_seq").mkdir(exist_ok=True)
    for seq in seqs:
        sample = load_eval_sample(GT / f"seq_{seq}.h5")
        geometry = load(GT_CACHE / f"seq_{seq}.pt")
        require(geometry["schema"] == GT_SCHEMA and geometry["source_h5"] == str(GT / f"seq_{seq}.h5")
                and geometry["source_mtime_ns"] == (GT / f"seq_{seq}.h5").stat().st_mtime_ns,
                f"seq_{seq}: stale official-v7 geometry")
        gt_cam = geometry["joints"].float()
        n = len(gt_cam)
        extrinsics = torch.as_tensor(sample["T_w2c_raw"]).float()
        require(extrinsics.shape == (n, 4, 4), "GT camera shape mismatch")
        gt = camera_points_to_c0(gt_cam.unsqueeze(0), extrinsics.unsqueeze(0))[0]
        detector = load(Path(manifest["detector_root"]) / f"seq_{seq}/inputs/detector/sample.pt")
        boxes = torch.as_tensor(detector["bbx_xys"]).float()
        require(boxes.shape == (n, 2, 3) and bool(torch.isfinite(boxes).all()), "Invalid detector boxes")
        gt_valid = torch.as_tensor(sample["mask"]["hand_valid_mask"]).bool()
        if "joint_valid_mask" in sample["mask"]:
            gt_valid &= torch.as_tensor(sample["mask"]["joint_valid_mask"]).bool().all(-1)
        protocol = valid_hand_mask(sample, boxes, n)
        require(int(protocol.sum()) == source_rows[seq]["protocol_valid_hand_frames"],
                f"seq_{seq}: official detector support changed")
        require(bool(torch.isfinite(gt[gt_valid]).all()), "Nonfinite official GT")
        points, targets, masks, prediction_sources, feature_sources = {}, {}, {}, {}, {}
        for method in METHODS[:2]:
            directory = output / "predictions" / method / f"seq_{seq}"
            prediction_sources[method] = verify_prediction(directory, method, seq, manifest, manifest_hash)
            points[method], feature_sources[method] = native_c0(load(directory / "predict_output.pt"), endecoder)
            require(points[method].shape == gt.shape, "Prediction must cover complete clip")
            finite = torch.isfinite(points[method]).all((-1, -2))
            require(bool(finite[protocol].all()), f"seq_{seq}: {method} cannot cover the fixed protocol mask")
            masks[method] = protocol.clone()
            targets[method] = gt
        hp = Path(hawor["geometry_output_root"]) / f"seq_{seq}.pt"
        hg = load(hp)
        require(hg["schema"] == "hawor_timestamp_world_geometry_v1" and hg["seq"] == seq
                and hg["source_report_sha256"] == hawor["source_report_sha256"], "Wrong HaWoR world geometry")
        require(torch.equal(hg["gt_valid"], gt_valid) and torch.equal(hg["protocol_valid"], protocol),
                f"seq_{seq}: HaWoR detector/official-valid mask differs")
        points["hawor"], targets["hawor"] = hg["pred_world"].float(), hg["gt_world"].float()
        require(points["hawor"].shape == gt.shape, "Incomplete HaWoR geometry")
        # The same official GT in two fixed gauges; do not transform GHM predictions.
        hawor_gt_c0 = torch.einsum("ij,thnj->thni", extrinsics[0, :3, :3], targets["hawor"]) + extrinsics[0, :3, 3]
        target_error_m = float((hawor_gt_c0[gt_valid] - gt[gt_valid]).abs().max()) if gt_valid.any() else 0.
        require(target_error_m < 1e-4, f"seq_{seq}: HaWoR target is not the same official-v7 geometry")
        masks["hawor"] = hg["valid"].bool() & torch.isfinite(points["hawor"]).all((-1, -2))
        require(not bool((masks["hawor"] & ~protocol).any()), "HaWoR supports frames outside protocol")
        common = protocol & masks["hawor"]
        require(torch.equal(masks["ghm_gt"], masks["ghm_vipe"]), "Paired GHM masks differ")
        row = dict(seq=seq, frames=n, gt_counts=counts(gt_valid), protocol_counts=counts(protocol),
                   matched_counts=counts(common), crosses_slam_chunk=hw_rows[seq]["crosses_slam_chunk"],
                   timestamp_mapping=hw_rows[seq]["timestamp_mapping"],
                   official_gt_gauge_check_max_abs_m=target_error_m,
                   prediction_sources=prediction_sources, feature_sources=feature_sources,
                   hawor_world_geometry=signature(hp), original={}, matched={})
        for method in METHODS:
            row["original"][method] = score(points[method], targets[method], masks[method])
            row["matched"][method] = score(points[method], targets[method], common)
            for field in ("original", "matched"):
                for scope in SCOPES:
                    row[field][method][scope] = coverage(row[field][method][scope], row["gt_counts"][scope],
                                                        row["protocol_counts"][scope])
        hw_reference = dict(both=hw_rows[seq], **hw_rows[seq]["per_hand"])
        for scope in SCOPES:
            require(metric_deltas(row["original"]["hawor"][scope], hw_reference[scope], 0.001)["passed"],
                    f"seq_{seq}: HaWoR exported geometry fails native score reproduction")
        archive = dict(gt_valid=gt_valid.numpy(), protocol_valid=protocol.numpy(),
                       ghm_gt_valid=masks["ghm_gt"].numpy(), ghm_vipe_valid=masks["ghm_vipe"].numpy(),
                       hawor_valid=masks["hawor"].numpy(), common_valid=common.numpy())
        if seq in ref_rows:
            frozen_path = Path(ref_rows[seq]["mask_path"])
            require(sha(frozen_path) == ref_rows[seq]["mask_sha256"], "Frozen common70 mask changed")
            with np.load(frozen_path, allow_pickle=False) as f:
                frozen = torch.from_numpy(f["common_valid"].copy()).bool()
            require(frozen.shape == common.shape and not bool((frozen & ~common).any()),
                    f"seq_{seq}: current predictions cannot cover frozen common70 mask")
            row["common70_frozen"] = {m: score(points[m], targets[m], frozen) for m in METHODS}
            checks = {m: {s: metric_deltas(row["common70_frozen"][m][s], ref_rows[seq]["matched"][m][s])
                           for s in SCOPES} for m in METHODS}
            reproduction.append(dict(seq=seq, exact_mask_equal=torch.equal(common, frozen), checks=checks))
            archive["common70_frozen"] = frozen.numpy()
        mask_path = output / f"masks/seq_{seq}.npz"
        if mask_path.exists():
            with np.load(mask_path) as f:
                require(set(f.files) == set(archive) and all(np.array_equal(f[k], v) for k, v in archive.items()),
                        "Refusing to replace a different existing mask")
        else:
            np.savez_compressed(mask_path, **archive)
        row["mask_path"], row["mask_sha256"] = str(mask_path), sha(mask_path)
        write(output / f"per_seq/seq_{seq}.json", row)
        rows.append(row)
        print(f"SCORED {len(rows)}/{len(seqs)} seq_{seq}", flush=True)
    frozen_rows = [r for r in rows if "common70_frozen" in r]
    require(len(frozen_rows) == 70, "Common70 extraction incomplete")
    frozen_summary = summarize(frozen_rows, "common70_frozen")
    aggregate_checks = {m: {s: metric_deltas(frozen_summary[s][m], reference["matched"][s][m])
                            for s in SCOPES} for m in METHODS}
    per_seq_pass = all(c["passed"] for r in reproduction for hand in r["checks"].values() for c in hand.values())
    aggregate_pass = all(c["passed"] for hand in aggregate_checks.values() for c in hand.values())
    check = dict(reference=signature(COMMON70), tolerance_mm=REPRO_TOLERANCE_MM,
                 passed=per_seq_pass and aggregate_pass, per_sequence_passed=per_seq_pass,
                 aggregate_passed=aggregate_pass, scores=frozen_summary, checks=aggregate_checks, per_seq=reproduction)
    write(output / "common70_reproduction.json", check)
    single = [r for r in rows if not r["crosses_slam_chunk"]]
    result = dict(schema="fullbig450k_all333_official_v7_direct_world_v1", seqs=seqs,
                  completed_sequences=len(rows), expected_sequences=333, units="mm", gt_geometry_schema=GT_SCHEMA,
                  prediction_uses_time_varying_gt_extrinsics=False,
                  prediction_routes=dict(ghm_gt="offset-aware direct C0 MANO, GT camera condition only",
                                         ghm_vipe="offset-aware direct C0 MANO, ViPE camera condition only",
                                         hawor=hawor["prediction_route"]),
                  world_alignment_schema="per_hand_first_two_valid_w_wa_sim3_c0_v2",
                  aggregation="metric-valid hand-frame weighting, not equal-sequence weighting",
                  protocol="official-v7 valid hands/joints intersect shared detector; paired GHM masks identical",
                  coverage_denominators="coverage_of_protocol: GT-valid AND detector-valid; coverage_of_gt: all GT-valid",
                  source_manifest=signature(manifest_path), hawor_source=signature(hawor_path),
                  camera_gauge=hawor["camera_gauge"], frame_mapping=hawor["frame_mapping"],
                  original=summarize(rows, "original"), matched=summarize(rows, "matched"),
                  cross_chunk_seqs=[r["seq"] for r in rows if r["crosses_slam_chunk"]],
                  single_chunk_sensitivity=dict(seqs=[r["seq"] for r in single], matched=summarize(single, "matched")),
                  common70_reproduction=check, paper_ready=check["passed"], per_seq=rows)
    # Verify code has not changed between preflight, inference, and report finalization.
    for source in manifest["code"]:
        require(signature(source["path"]) == source, "Scoring code changed during run")
    lines = ["# Full-big 450K HOT3D all333: direct world / official-v7", "",
             "Same checkpoint, detector input, and protocol mask; regression inference; reconstruction kp2d disabled.",
             "GHM predictions are decoded directly in C0, never projected using per-frame GT extrinsics.",
             "W: per-hand first-two-valid-frame Sim(3); WA: all-valid-frame Sim(3). Units: mm.",
             "Aggregates weight metric-valid hand frames. Masks and per-sequence scores are saved.", ""]
    for field, label in (("original", "Original supports"), ("matched", "Identical-mask main comparison")):
        lines += [f"## {label}", "", "| Method | Hand | W | WA | W frames | WA frames | Protocol coverage |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for method in METHODS:
            for scope in SCOPES:
                x = result[field][scope][method]
                lines.append(f"| {method} | {scope} | {x['w_mpjpe_mm']:.4f} | {x['wa_mpjpe_mm']:.4f} | "
                             f"{x['w_valid_hand_frames']} | {x['wa_valid_hand_frames']} | {100*x['coverage_of_protocol']:.2f}% |")
        lines += [""]
    lines += ["## Provenance and checks", "", f"Checkpoint: `{CHECKPOINT}`", f"Config: `{CONFIG}`",
              f"333 clip manifest: `{manifest['seq_manifest']}`", f"HaWoR gauge: {hawor['camera_gauge']}.",
              f"Cross-chunk clips: {len(result['cross_chunk_seqs'])}; protocol unchanged; no GT-free stitching claim.",
              f"Common70 frozen-mask reproduction (per-sequence and aggregate, tolerance {REPRO_TOLERANCE_MM} mm): "
              + ("PASS." if check["passed"] else "FAIL — investigate common70_reproduction.json before paper use."),
              "See run_manifest.json for checkpoint/config/input/code hashes; report.json and per_seq/ for full results.",
              "Historical reports and the paper are not overwritten."]
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    write(output / "report.json", result)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
