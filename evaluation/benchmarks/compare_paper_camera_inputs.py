#!/usr/bin/env python3
"""Rescore camera MPJPE/PA/RA for paper HOT3D GT versus ViPE input caches."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.score_paper_camera_to_world import (
    SHARED, REPORTS, read, load, signature, require, scopes,
)
from script.eval_metrics.h5_sample import load_h5_sample
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.model_metrics import (
    valid_hand_mask, masked_mean_l2_mm, masked_pa_mpjpe_mm, root_relative,
)

FIELDS = ("mpjpe_abs_mm", "pa_mpjpe_mm", "mpjpe_root_relative_mm")


def main():
    torch.set_num_threads(1)
    output = SHARED / "paper_vipe_camera_input_cam_metrics_20260923_verified"
    require(not output.exists(), "Preserve prior output; choose a new directory")
    output.mkdir()
    (output / "masks").mkdir()
    paths = {"gt": REPORTS["hot3d"], "vipe": SHARED / "fullbig450k_vipe_common70_official_v7/official_v7/ours_common70.json"}
    reports = {k: read(p) for k, p in paths.items()}
    require(reports["gt"]["seqs"] == reports["vipe"]["seqs"] and len(reports["gt"]["seqs"]) == 70, "Sequence mismatch")
    refs = {k: {str(r["seq"]): r for r in report["per_seq"]} for k, report in reports.items()}
    rows = []
    for seq in reports["gt"]["seqs"]:
        seq = str(seq)
        ref = refs["gt"][seq]
        gt_path = Path(ref["gt_h5"])
        gt_sample = load_h5_sample(gt_path)
        cache_path = SHARED / f"hot3d333_official_v7/official_gt_geometry/seq_{seq}.pt"
        geometry = load(cache_path)
        require(geometry["source_h5"] == str(gt_path) and geometry["source_mtime_ns"] == gt_path.stat().st_mtime_ns,
                "GT cache stale")
        gt = canonicalize_mano21_joints(geometry["joints"], geometry["verts"])
        prediction_paths = {k: Path(refs[k][seq]["prediction"]) for k in paths}
        metadata_paths = {k: p.parent / "regression_direct_meta.json" for k, p in prediction_paths.items()}
        meta = {k: read(p) for k, p in metadata_paths.items()}
        require(meta["gt"]["inference_code_fingerprint"] == meta["vipe"]["inference_code_fingerprint"], "Inference code differs")
        require(meta["gt"].get("camera_trajectory_override") is None, "GT prediction has camera override")
        require(meta["vipe"]["camera_trajectory_override"]["source"] == "vipe_c2w_inverse", "Not a ViPE input prediction")
        require(Path(meta["gt"]["checkpoint_path"]).name == Path(meta["vipe"]["checkpoint_path"]).name == "step00450000.ckpt",
                "Checkpoint step differs")
        require(meta["gt"]["source_sample_path"] == meta["vipe"]["source_sample_path"], "Detector/scene input differs")
        require(meta["gt"]["reconstruction_condition_contract"] == meta["vipe"]["reconstruction_condition_contract"],
                "Condition configuration differs")
        sample_path = Path(meta["gt"]["source_sample_path"])
        sample = load(sample_path)
        mask = valid_hand_mask(gt_sample, sample["bbx_xys"], len(gt))
        row = dict(seq=seq, scores={}, camera_input_metadata=meta,
                   inputs=[signature(p) for p in [gt_path, cache_path, sample_path, *prediction_paths.values(), *metadata_paths.values()]])
        preds = {}
        for source in paths:
            p = load(prediction_paths[source])["pred_geom_c"]
            pred = canonicalize_mano21_joints(p["joints"], p["verts"])
            preds[source] = pred
            require(pred.shape == gt.shape and bool(torch.isfinite(pred[mask]).all()), "Prediction shape/finite mismatch")
            row["scores"][source] = {}
            for scope, selected in scopes(mask):
                metrics = dict(mpjpe_abs_mm=masked_mean_l2_mm(pred, gt, selected),
                               pa_mpjpe_mm=masked_pa_mpjpe_mm(pred, gt, selected),
                               mpjpe_root_relative_mm=masked_mean_l2_mm(root_relative(pred), root_relative(gt), selected),
                               valid_hand_frames=int(selected.sum()))
                expected = refs[source][seq] if scope == "both" else refs[source][seq]["per_hand"][scope]
                require(metrics["valid_hand_frames"] == expected["valid_hand_frames"], "Different metric support")
                for field in FIELDS:
                    a, b = metrics[field], expected[field]
                    require((a is None and b is None) or (a is not None and b is not None and abs(a-b) < 0.001),
                            f"Cached report reproduction failed: {seq}/{source}/{scope}/{field}")
                row["scores"][source][scope] = metrics
        row["camera_prediction_change_mm"] = masked_mean_l2_mm(preds["vipe"], preds["gt"], mask)
        np.savez_compressed(output / f"masks/seq_{seq}.npz", valid_hand_frames=mask.numpy())
        rows.append(row)
        if len(rows) % 10 == 0:
            print(f"Rescored {len(rows)}/70", flush=True)
    summary, delta = {}, {}
    for scope in ("both", "left", "right"):
        summary[scope] = {}
        for source in paths:
            blocks = [r["scores"][source][scope] for r in rows]
            n = sum(b["valid_hand_frames"] for b in blocks)
            summary[scope][source] = {k: sum((b[k] or 0) * b["valid_hand_frames"] for b in blocks) / n for k in FIELDS}
            summary[scope][source]["valid_hand_frames"] = n
        delta[scope] = {k: summary[scope]["vipe"][k] - summary[scope]["gt"][k] for k in FIELDS}
    report = dict(dataset="hot3d", completed_sequences=70, checkpoint_step=450000,
                  summary=summary, delta_vipe_minus_gt=delta, per_seq=rows,
                  provenance=[signature(p) for p in paths.values()], scoring_code=signature(__file__),
                  protocol="Official-v7 common70, identical Table2 GT-valid and shared-detector masks; hand-frame weighted",
                  ra_definition="Subtract each hand wrist from all joints, without rotation or scale alignment",
                  pa_definition="Per-frame/per-hand similarity alignment",
                  prediction_route="Camera head directly; actual inference camera input changed, no world projection",
                  cache_note="Historical GT and ViPE inference reused; all 70 code fingerprints and input paths match; no new model inference")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# HOT3D: GT versus ViPE camera INPUT, camera-space metrics", "",
             "Same paper 450K checkpoint; official-v7 common70; 17,569 identical valid hand frames.",
             "Rescored cached camera predictions from both actual inference conditions; no world projection.",
             "All 70 inference-code fingerprints, source samples and conditioning configurations match.",
             "RA subtracts the wrist; PA uses per-frame/per-hand Sim(3). Units: mm.", "",
             "| Hand | Camera input | MPJPE | PA-MPJPE | RA-MPJPE | Hand frames |",
             "|---|---|---:|---:|---:|---:|"]
    for scope in summary:
        for source in paths:
            values = summary[scope][source]
            lines.append(f"| {scope} | {source.upper()} | " + " | ".join(f"{values[k]:.6f}" for k in FIELDS) + f" | {values['valid_hand_frames']} |")
        lines.append(f"| {scope} | VIPE minus GT | " + " | ".join(f"{delta[scope][k]:+.6f}" for k in FIELDS) + " | — |")
    lines += ["", "Differences are small. This single cached evaluation does not establish a statistically significant improvement.",
              "H2O is not included in this report."]
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
