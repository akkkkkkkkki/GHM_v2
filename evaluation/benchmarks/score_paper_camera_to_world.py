#!/usr/bin/env python3
"""Project the current paper's cached Ours camera joints using GT and ViPE c2w.

Both projection routes use identical camera predictions, including their original
GT camera conditioning at inference. No native C0 decoding or model inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.h5_sample import load_h5_sample
from script.eval_metrics.model_metrics import (
    _get_mano_endecoder, geom_from_params, load_mano_params,
    masked_world_mpjpe_metrics_mm, valid_hand_mask,
)
from script.eval_metrics.make_camera_source_w_report import aggregate_rows

BASE = ROOT.parent
SHARED = BASE / "outputs/shared_detector_eval"
REPORTS = {
    "hot3d": BASE / "outputs/runs/0917_xperience_holoassist_full_big_no_latentact_20260917_171017/auto_eval/official_v7/step_450000/ours_common70.json",
    "h2o": SHARED / "h2o_ckpt_sweep_20260923/low_noise_epoch09/report.json",
}
VIPE = {
    "hot3d": BASE / "outputs/handflow_hot3d_common70_shared_ours_yolo",
    "h2o": BASE / "outputs/handflow_ego_full_shared_ours_yolo/h2o/test",
}
MATCHED = SHARED / "common70_world_matched_timestamp_fixed_official_v7_450k/report.json"
SCOPES = ("both", "left", "right")


def read(path):
    return json.loads(Path(path).read_text())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def signature(path):
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def project(points, c2w):
    require(c2w.shape == (len(points), 4, 4), "Camera/frame shape mismatch")
    require(bool(torch.isfinite(c2w).all()), "Nonfinite camera")
    require(torch.allclose(c2w[:, 3], torch.tensor([0., 0., 0., 1.]).expand(len(points), 4), atol=1e-5),
            "Invalid homogeneous camera transform")
    return torch.einsum("fij,fhkj->fhki", c2w[:, :3, :3], points) + c2w[:, None, None, :3, 3]


def scopes(mask):
    for scope in SCOPES:
        selected = mask.clone()
        if scope != "both":
            selected[:, 1 if scope == "left" else 0] = False
        yield scope, selected


def score(pred, gt, mask):
    require(pred.shape == gt.shape and pred.shape[:2] == mask.shape, "Geometry/mask shape mismatch")
    require(bool(torch.isfinite(pred[mask]).all() & torch.isfinite(gt[mask]).all()), "Invalid selected geometry")
    return {s: dict(masked_world_mpjpe_metrics_mm(pred, gt, m), valid_hand_frames=int(m.sum()))
            for s, m in scopes(mask)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=SHARED / "paper_camera_to_world_20260923")
    parser.add_argument("--datasets", nargs="+", choices=list(REPORTS), default=list(REPORTS))
    args = parser.parse_args()
    require(not args.output_root.exists(), "Choose a new output directory; existing results are preserved")
    torch.set_num_threads(1)
    args.output_root.mkdir(parents=True)
    matched = {str(r["seq"]): r for r in read(MATCHED)["per_seq"]}
    results = {}
    endecoder = None
    for dataset in args.datasets:
        reference = read(REPORTS[dataset])
        rows = []
        directory = args.output_root / dataset
        (directory / "masks").mkdir(parents=True)
        for index, ref in enumerate(reference["per_seq"], 1):
            seq = str(ref["seq"])
            prediction = load(ref["prediction"])
            geom = prediction["pred_geom_c"]
            pred_cam = canonicalize_mano21_joints(geom["joints"], geom["verts"]).cpu()
            sample_path = Path(ref.get("sample", prediction["sample_path"]))
            sample = load(sample_path)
            inputs = [signature(ref["prediction"]), signature(sample_path)]
            if dataset == "hot3d":
                gt_path = Path(ref["gt_h5"])
                gt_sample = load_h5_sample(gt_path)
                cache_path = SHARED / f"hot3d333_official_v7/official_gt_geometry/seq_{seq}.pt"
                cache = load(cache_path)
                require(cache["schema"] == reference["gt_geometry_schema"] and
                        cache["source_h5"] == str(gt_path) and
                        cache["source_mtime_ns"] == gt_path.stat().st_mtime_ns, "Stale GT cache")
                gt_cam = canonicalize_mano21_joints(cache["joints"], cache["verts"])
                inputs += [signature(gt_path), signature(cache_path)]
            else:
                gt_sample = sample
                if endecoder is None:
                    endecoder = _get_mano_endecoder(ROOT / "assets/mano_v1_2", torch.device("cpu"))
                gt_geom = geom_from_params(endecoder, load_mano_params(sample["mano_params_c"], torch.device("cpu")))
                gt_cam = canonicalize_mano21_joints(gt_geom["joints"], gt_geom["verts"])
            require(pred_cam.shape == gt_cam.shape == (ref["frames"], 2, 21, 3), "No frame truncation allowed")
            extr = torch.as_tensor(gt_sample["T_w2c_raw"]).float()
            gt_c2w = torch.linalg.inv(extr)
            gt_world = project(gt_cam, gt_c2w)
            projected = {"gt": project(pred_cam, gt_c2w)}
            vipe_path = VIPE[dataset] / f"seq_{seq}/vipe.npz"
            with np.load(vipe_path, allow_pickle=False) as f:
                vipe_c2w = torch.from_numpy(f["c2w"].copy()).float()
                vipe_source = str(f["source_h5"].item())
                vipe_recording = str(f["recording_id"].item())
            require(Path(vipe_source).stem == f"seq_{seq}" and dataset in Path(vipe_source).parts,
                    "ViPE sequence/dataset mismatch")
            expected_recording = (gt_sample["meta"]["hot3d_sequence_id"] if dataset == "hot3d"
                                  else gt_sample["meta"]["clip_id"])
            require(vipe_recording == expected_recording, "ViPE clip identity mismatch")
            if dataset == "hot3d":
                with h5py.File(vipe_source) as vf, h5py.File(gt_path) as gf:
                    require(np.array_equal(vf["meta/raw_timestamp_ns"][:], gf["meta/raw_timestamp_ns"][:]),
                            "ViPE and official GT frame timestamps differ")
            projected["vipe"] = project(pred_cam, vipe_c2w)
            inputs.append(signature(vipe_path))
            mask = valid_hand_mask(gt_sample, torch.as_tensor(sample["bbx_xys"]).float(), len(gt_cam))
            require(int(mask.sum()) == ref["valid_hand_frames"], "Camera table support mismatch")
            masks = {"table2": mask}
            if dataset == "hot3d":
                frozen = matched[seq]
                sig = signature(frozen["mask_path"])
                require(sig["sha256"] == frozen["mask_sha256"], "World table mask changed")
                with np.load(frozen["mask_path"]) as f:
                    masks["table3_matched"] = torch.from_numpy(f["common_valid"].copy()).bool()
                    require(torch.equal(mask, torch.from_numpy(f["protocol_valid"].copy()).bool()), "Table2 mask mismatch")
                require(not bool((masks["table3_matched"] & ~mask).any()), "World mask outside camera support")
                inputs.append(sig)
            camera_check = {}
            for scope, selected in scopes(mask):
                expected = ref if scope == "both" else ref["per_hand"][scope]
                actual = float(torch.linalg.norm(pred_cam[selected] - gt_cam[selected], dim=-1).mean() * 1000) if selected.any() else None
                # H2O reference decoded GT MANO on CUDA; this job is CPU-only.
                tolerance = 0.005 if dataset == "h2o" else 0.001
                require(actual is None or abs(actual - expected["mpjpe_abs_mm"]) < tolerance,
                        f"{dataset}/{seq}/{scope}: camera MPJPE failed reproduction")
                camera_check[scope] = dict(mpjpe_abs_mm=actual, valid_hand_frames=int(selected.sum()),
                                           reference_mpjpe_abs_mm=expected["mpjpe_abs_mm"])
            # Identical rigid transforms preserve absolute joint errors frame by frame.
            invariance = float((torch.linalg.norm(projected["gt"][mask] - gt_world[mask], dim=-1) -
                                torch.linalg.norm(pred_cam[mask] - gt_cam[mask], dim=-1)).abs().max() * 1000)
            require(invariance < 0.01, "GT projection failed rigid-distance invariance")
            scores = {name: {route: score(points, gt_world, selected) for route, points in projected.items()}
                      for name, selected in masks.items()}
            # Existing GT-extrinsic scores use a fixed first-camera coordinate gauge.
            # W/WA must be invariant to replacing that gauge with the actual world.
            for scope in SCOPES:
                expected = ref if scope == "both" else ref["per_hand"][scope]
                for metric in ("w_mpjpe_mm", "wa_mpjpe_mm"):
                    a, b = scores["table2"]["gt"][scope][metric], expected[metric]
                    require((a is None and b is None) or (a is not None and b is not None and abs(a-b) < 0.01),
                            f"{dataset}/{seq}/{scope}/{metric}: fixed-gauge reproduction failed {a} vs {b}")
            mask_path = directory / f"masks/seq_{seq}.npz"
            np.savez_compressed(mask_path, **{k: v.numpy() for k, v in masks.items()})
            row = dict(seq=seq, scores=scores, camera_check=camera_check, inputs=inputs,
                       vipe_source_h5=vipe_source, vipe_recording_id=vipe_recording, mask=signature(mask_path),
                       gt_projection_max_distance_delta_mm=invariance)
            rows.append(row)
            (directory / f"seq_{seq}.json").write_text(json.dumps(row, indent=2) + "\n")
            if index % 10 == 0 or index == len(reference["per_seq"]):
                print(f"{dataset}: {index}/{len(reference['per_seq'])}", flush=True)
        summary = {support: {route: {scope: aggregate_rows([r["scores"][support][route][scope] for r in rows])
                                    for scope in SCOPES} for route in projected} for support in masks}
        camera = {}
        for scope in SCOPES:
            count = sum(r["camera_check"][scope]["valid_hand_frames"] for r in rows)
            value = sum((r["camera_check"][scope]["mpjpe_abs_mm"] or 0) * r["camera_check"][scope]["valid_hand_frames"] for r in rows) / count
            expected = reference["aggregate"] if scope == "both" else reference["per_hand"][scope]
            require(abs(value - expected["mpjpe_abs_mm"]) < (0.005 if dataset == "h2o" else 0.001),
                    "Aggregate camera reproduction failed")
            require(round(value, 2) == round(expected["mpjpe_abs_mm"], 2), "Camera paper cell changed")
            camera[scope] = dict(mpjpe_abs_mm=value, valid_hand_frames=count)
        results[dataset] = dict(summary=summary, camera_reproduced=camera, per_seq=rows,
                                source_report=signature(REPORTS[dataset]), completed_sequences=len(rows))
    report = dict(schema="paper_same_camera_predictions_gt_vipe_world_v1", results=results,
                  script=signature(__file__), units="mm", native_c0_used=False,
                  camera_predictions="Exact current Table2 cached pred_geom_c; unchanged across GT/ViPE routes",
                  inference_camera_condition="Original Table2 predictions; GT camera conditioning retained in both routes",
                  camera_reproduction_tolerance_mm=dict(hot3d=0.001, h2o=0.005, paper_rounded_cells="exact"),
                  transformation="J_world(t) = c2w(t).R @ J_cam(t) + c2w(t).t; GT target always uses inverse(T_w2c_raw)",
                  vipe_scale="Stored ViPE c2w used as-is, as in existing HandFlow scorer; no GT trajectory calibration",
                  alignment="Per sequence and hand: W first two valid frames, WA all valid frames, Sim(3); hand-frame weighted",
                  matched_source=signature(MATCHED))
    (args.output_root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Paper Ours camera-to-world projection", "",
             "Same Table2 camera predictions for GT and ViPE projection; no native C0 decoding or inference rerun.",
             "Original GT camera conditioning at inference is retained; ViPE here changes only the output projection.",
             "W: per-hand first-two-valid Sim(3); WA: per-hand all-valid Sim(3); hand-frame weighted. Units: mm.", "",
             "| Dataset / support | Extrinsics | W Both / Left / Right | WA Both / Left / Right | Hand frames |",
             "|---|---|---|---|---:|"]
    for dataset, result in results.items():
        for support, routes in result["summary"].items():
            for route, values in routes.items():
                w = " / ".join(f"{values[s]['w_mpjpe_mm']:.4f}" for s in SCOPES)
                wa = " / ".join(f"{values[s]['wa_mpjpe_mm']:.4f}" for s in SCOPES)
                lines.append(f"| {dataset} / {support} | {route.upper()} | {w} | {wa} | {values['both']['valid_hand_frames']} |")
    lines += ["", "Checks passed: per-sequence/per-hand and aggregate camera MPJPE reproduction; exact masks;",
              "GT rigid-distance invariance; GT projected W/WA reproduce existing fixed-gauge scores within 0.01 mm.",
              "H2O GT MANO is decoded on CPU (original report: CUDA); camera tolerance 0.005 mm, paper rounded cells match exactly.",
              "No paper source files changed. Per-sequence scores, source hashes, and masks are saved alongside report.json."]
    (args.output_root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
