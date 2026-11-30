#!/usr/bin/env python3
"""Audit exact common70 camera provenance and quantify ViPE versus GT motion."""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.score_paper_camera_to_world import (
    SHARED, VIPE, REPORTS, MATCHED, read, load, require, signature, project, score, SCOPES,
)
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.make_camera_source_w_report import aggregate_rows


def sim3(x, y):
    """Fit scale * R @ x + t to y, with proper rotation, in float64."""
    xc, yc = x-x.mean(0), y-y.mean(0)
    u, singular, vt = np.linalg.svd(yc.T @ xc / len(x))
    signs = np.ones(3)
    signs[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(signs) @ vt
    variance = np.mean(np.sum(xc*xc, axis=1))
    require(variance > 1e-12, "Degenerate camera trajectory")
    scale = float((singular*signs).sum()/variance)
    translation = y.mean(0) - scale * rotation @ x.mean(0)
    return scale, rotation, translation


def angle_deg(a, b):
    relative = np.swapaxes(a, -1, -2) @ b
    return np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1)-1)/2, -1, 1)))


def stats(values):
    v = np.concatenate(values)
    return dict(mean=float(v.mean()), median=float(np.median(v)),
                rmse=float(np.sqrt(np.mean(v*v))), p95=float(np.quantile(v, .95)), max=float(v.max()))


def main():
    torch.set_num_threads(1)
    output = SHARED / "paper_vipe_vs_gt_camera_audit_20260924"
    require(not output.exists(), "Preserve prior audit")
    output.mkdir()
    camera_report = read(REPORTS["hot3d"])
    projection_path = SHARED / "paper_camera_to_world_20260923_complete/report.json"
    prior = {r["seq"]: r for r in read(projection_path)["results"]["hot3d"]["per_seq"]}
    native_path = SHARED / "fullbig450k_vipe_common70_official_v7/official_v7/native_world_common70.json"
    native = {str(r["seq"]): r for r in read(native_path)["per_seq"]}
    matched = {str(r["seq"]): r for r in read(MATCHED)["per_seq"]}
    distributions = {k: [] for k in ("first_frame_position_mm", "first_frame_rotation_deg", "sim3_ate_mm",
                                    "one_step_translation_mm", "one_step_rotation_deg")}
    rows = []
    for ref in camera_report["per_seq"]:
        seq = str(ref["seq"])
        vipe_path = VIPE["hot3d"] / f"seq_{seq}/vipe.npz"
        meta_path = SHARED / f"fullbig450k_vipe_common70_official_v7/predictions/seq_{seq}/regression_direct_meta.json"
        meta = read(meta_path)
        input_path = Path(meta["camera_trajectory_override"]["path"])
        require(meta["camera_trajectory_override"]["source"] == "vipe_c2w_inverse", "Wrong model input")
        require(input_path.resolve() == vipe_path.resolve(), "Input and projection VIPE files differ")
        current = signature(vipe_path)
        previous = next(s for s in prior[seq]["inputs"] if s["path"] == str(vipe_path))
        require(current["sha256"] == previous["sha256"], "VIPE file changed since projection scoring")
        with np.load(vipe_path, allow_pickle=False) as f:
            v = f["c2w"].astype(np.float64)
            vipe_source = str(f["source_h5"].item())
        with h5py.File(ref["gt_h5"]) as f, h5py.File(vipe_source) as sf:
            g = np.linalg.inv(f["T_w2c_raw"][:].astype(np.float64))
            require(np.array_equal(f["meta/raw_timestamp_ns"][:], sf["meta/raw_timestamp_ns"][:]), "Frame timestamps differ")
            timestamps = f["meta/raw_timestamp_ns"][:]
        require(g.shape == v.shape == (150, 4, 4), "Frame mismatch")
        gv, vv = np.linalg.inv(g[0]) @ g, np.linalg.inv(v[0]) @ v
        position = np.linalg.norm(vv[:, :3, 3]-gv[:, :3, 3], axis=-1)*1000
        rotation = angle_deg(vv[:, :3, :3], gv[:, :3, :3])
        scale, align_r, align_t = sim3(v[:, :3, 3], g[:, :3, 3])
        aligned_position = scale * (v[:, :3, 3] @ align_r.T) + align_t
        ate = np.linalg.norm(aligned_position-g[:, :3, 3], axis=-1)*1000
        vd, gd = np.linalg.inv(v[:-1]) @ v[1:], np.linalg.inv(g[:-1]) @ g[1:]
        dt_error = np.linalg.norm(vd[:, :3, 3]-gd[:, :3, 3], axis=-1)*1000
        dr_error = angle_deg(vd[:, :3, :3], gd[:, :3, :3])
        arrays = dict(first_frame_position_mm=position, first_frame_rotation_deg=rotation, sim3_ate_mm=ate,
                      one_step_translation_mm=dt_error, one_step_rotation_deg=dr_error)
        for k, values in arrays.items():
            distributions[k].append(values)
        gt_cache = SHARED / f"hot3d333_official_v7/official_gt_geometry/seq_{seq}.pt"
        geometry = load(gt_cache)
        require(geometry["source_mtime_ns"] == Path(ref["gt_h5"]).stat().st_mtime_ns, "Stale GT")
        gt_cam = canonicalize_mano21_joints(geometry["joints"], geometry["verts"])
        gt_world = project(gt_cam, torch.from_numpy(g).float())
        gt_with_vipe = project(gt_cam, torch.from_numpy(v).float())
        hf_path = vipe_path.parent / "handflow.npz"
        with np.load(hf_path, allow_pickle=False) as f:
            hf_cam = torch.from_numpy(f["joints_cam"].copy()).float()
            hf_detected = torch.from_numpy(f["detection_valid"].copy()).bool()
        require(hf_cam.shape == gt_cam.shape, "HandFlow frames differ")
        hf_world = {"gt": project(hf_cam, torch.from_numpy(g).float()),
                    "vipe": project(hf_cam, torch.from_numpy(v).float())}
        mask_path = Path(matched[seq]["mask_path"])
        require(signature(mask_path)["sha256"] == matched[seq]["mask_sha256"], "Mask changed")
        with np.load(mask_path) as f:
            masks = {"table2": torch.from_numpy(f["protocol_valid"].copy()).bool(),
                     "table3_matched": torch.from_numpy(f["common_valid"].copy()).bool()}
        require(bool(hf_detected[masks["table2"]].all()), "HandFlow missing detection")
        scores = {support: {"handflow_gt": score(hf_world["gt"], gt_world, mask),
                            "handflow_vipe": score(hf_world["vipe"], gt_world, mask),
                            "gt_hands_vipe": score(gt_with_vipe, gt_world, mask)} for support, mask in masks.items()}
        for scope in SCOPES:
            for metric in ("w_mpjpe_mm", "wa_mpjpe_mm"):
                for support, expected in (("table2", native[seq]["handflow_native_vipe_world"][scope]),
                                          ("table3_matched", matched[seq]["matched"]["handflow"][scope])):
                    actual = scores[support]["handflow_vipe"][scope][metric]
                    require((actual is None and expected[metric] is None) or
                            (actual is not None and expected[metric] is not None and abs(actual-expected[metric]) < .001),
                            "HandFlow native world reproduction failed")
        row = dict(seq=seq, frames=len(g), duration_seconds=float((timestamps[-1]-timestamps[0])*1e-9),
                   vipe_to_gt_camera_center_sim3_scale=scale,
                   gt_path_length_mm=float(np.linalg.norm(np.diff(g[:, :3, 3], axis=0), axis=1).sum()*1000),
                   vipe_path_length_mm=float(np.linalg.norm(np.diff(v[:, :3, 3], axis=0), axis=1).sum()*1000),
                   errors={k: stats([a]) for k, a in arrays.items()},
                   first_frame_endpoint_position_mm=float(position[-1]),
                   first_frame_endpoint_rotation_deg=float(rotation[-1]),
                   same_vipe_resolved_file=str(vipe_path.resolve()), scores=scores,
                   sources=[signature(p) for p in (vipe_path, meta_path, Path(ref["gt_h5"]), gt_cache, hf_path, mask_path)])
        rows.append(row)
        (output / f"seq_{seq}.json").write_text(json.dumps(row, indent=2) + "\n")
        if len(rows) % 10 == 0:
            print(f"Audited {len(rows)}/70", flush=True)
    summary = {support: {method: {s: aggregate_rows([r["scores"][support][method][s] for r in rows]) for s in SCOPES}
                         for method in scores[support]} for support in scores}
    report = dict(dataset="HOT3D common70", sequences=len(rows), frames=sum(r["frames"] for r in rows),
                  identical_vipe_files=70, camera_errors={k: stats(a) for k, a in distributions.items()},
                  sim3_scale=stats([np.array([r["vipe_to_gt_camera_center_sim3_scale"] for r in rows])]),
                  world_scores=summary, per_seq=rows,
                  protocols=dict(first_frame="Compare inv(T0) @ Tt, each trajectory in its own first-camera frame; scale unchanged",
                                 sim3_ate="One Sim(3) fitted to all 150 camera centers per clip; diagnostic uses GT to fit scale/rotation/translation",
                                 relative_pose="Consecutive camera transforms at ~30 Hz; translation scale unchanged",
                                 gt_hands_vipe="Project perfect GT camera hand joints through stored ViPE; compare to GT-world joints using usual hand W/WA; camera-only diagnostic, not an additive error decomposition"),
                  script=signature(__file__), references=[signature(p) for p in (projection_path, native_path, MATCHED)])
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# HOT3D common70: HandFlow/Ours VIPE provenance and GT-camera differences", "",
             "70/70 Ours VIPE-input files and output-projection files resolve to the exact HandFlow VIPE file.",
             "All VIPE hashes match the prior Ours projection report; exact GT/VIPE source timestamps verified.",
             "HandFlow native W/WA independently reproduced on both Table2 and Table3 masks within 0.001 mm.", "",
             "Camera errors use all 10,500 frames (70 clips x 150); first-frame comparisons retain original scale.",
             "| Metric | Mean | Median | RMSE | P95 |", "|---|---:|---:|---:|---:|"]
    for key, value in report["camera_errors"].items():
        lines.append(f"| {key} | " + " | ".join(f"{value[k]:.6f}" for k in ("mean", "median", "rmse", "p95")) + " |")
    lines += ["", f"Per-clip ViPE-to-GT camera-center Sim(3) scale: {report['sim3_scale']}", "",
              "| Mask | Prediction | W Both / Left / Right (mm) | WA Both / Left / Right (mm) |", "|---|---|---|---|"]
    for support, methods in summary.items():
        for method, values in methods.items():
            lines.append(f"| {support} | {method} | " + " | ".join(" / ".join(f"{values[s][m]:.4f}" for s in SCOPES)
                         for m in ("w_mpjpe_mm", "wa_mpjpe_mm")) + " |")
    lines += ["", "First-frame gauge removes only initial world-frame pose, not metric-scale error.",
              "Sim(3) ATE additionally fits camera scale and trajectory rotation/translation to GT; it is a diagnostic, not the projection used for hand scoring.",
              "GT-hands + ViPE isolates camera effects under hand W/WA alignment; its error is not a bound or additive component of model error."]
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
