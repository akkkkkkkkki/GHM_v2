#!/usr/bin/env python3
"""CPU-only common70 world scoring on exact HaWoR-supported hand frames.

GHM GT/ViPE and HandFlow are rescored from cached geometry. HaWoR's existing
per-sequence scores are retained ONLY if its original mask is unchanged.
This does not repair/revalidate HaWoR's camera time mapping or chunk stitching.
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
from script.eval_metrics.c0_rollout_metrics import camera_points_to_c0, prediction_rollout_features
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.model_metrics import _get_mano_endecoder, masked_world_mpjpe_metrics_mm
from script.eval_metrics.make_camera_source_w_report import aggregate_rows

BASE = ROOT.parent
SHARED = BASE / "outputs/shared_detector_eval"
VIPE = SHARED / "fullbig450k_vipe_common70_official_v7"
SCOPES = ("both", "left", "right")
METHODS = ("ghm_gt", "ghm_vipe", "handflow", "hawor")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(points, gt, mask):
    result = {}
    for scope in SCOPES:
        selected = mask.clone()
        if scope != "both":
            selected[:, 1 if scope == "left" else 0] = False
        result[scope] = masked_world_mpjpe_metrics_mm(points, gt, selected)
        result[scope]["valid_hand_frames"] = int(selected.sum())
    return result


def require_same_mask(common, original):
    # Equal counts alone cannot justify reusing W/WA: the alignment frames matter.
    require(torch.equal(common, original),
            "HaWoR mask changed: cached W/WA cannot be reused; native SLAM rescoring is required")


def check_metrics(actual, expected, label):
    for key in ("w", "wa"):
        count = f"{key}_valid_hand_frames"
        value = f"{key}_mpjpe_mm"
        require(actual[count] == expected[count], f"{label}: support mismatch")
        if actual[count]:
            require(abs(actual[value] - expected[value]) < 0.001,
                    f"{label}: original full-mask score failed reproduction: {actual[value]} vs {expected[value]}")


def aggregate(rows, field):
    return {scope: {method: aggregate_rows([r[field][method][scope] for r in rows])
                    for method in METHODS} for scope in SCOPES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path,
                        default=SHARED / "common70_world_matched_official_v7_450k")
    args = parser.parse_args()
    output = args.output_root.resolve()
    require(not output.exists(), "Output already exists; choose a new --output-root to preserve prior audits")
    torch.set_num_threads(1)
    manifest_path = VIPE / "run_manifest.json"
    manifest = read(manifest_path)
    camera_paths = {"ghm_gt": Path(manifest["gt_camera_reference"]),
                    "ghm_vipe": VIPE / "official_v7/ours_common70.json"}
    native_paths = {"ghm_gt": Path(manifest["gt_native_reference"]),
                    "ghm_vipe": VIPE / "official_v7/native_world_common70.json"}
    cameras = {k: read(p) for k, p in camera_paths.items()}
    natives = {k: read(p) for k, p in native_paths.items()}
    hawor_path = SHARED / "hot3d333_vipe_mlp8_step350_vs_hawor_slam/hawor_native_slam.json"
    hawor = read(hawor_path)
    hawor_source_path = Path(hawor["source_report"])
    source_hash = sha(hawor_source_path)
    require(source_hash == hawor["source_report_sha256"], "HaWoR camera source changed")
    hawor_source = {str(r["seq"]): r for r in read(hawor_source_path)["per_seq"]}
    hawor_rows = {str(r["seq"]): r for r in hawor["per_seq"]}
    seqs = cameras["ghm_gt"]["seqs"]
    require(len(set(seqs)) == 70, "Expected exactly 70 sequences")
    for report in (*cameras.values(), *natives.values()):
        require(report["seqs"] == seqs and report["completed_sequences"] == 70,
                "Mismatched sequence manifests")
    camera_rows = {k: {str(r["seq"]): r for r in p["per_seq"]} for k, p in cameras.items()}
    native_rows = {k: {str(r["seq"]): r for r in p["per_seq"]} for k, p in natives.items()}
    endecoder = _get_mano_endecoder(ROOT / "assets/mano_v1_2", torch.device("cpu"))
    output.mkdir(parents=True)
    (output / "masks").mkdir()
    rows = []
    for i, seq in enumerate(seqs, 1):
        seq = str(seq)
        ref = camera_rows["ghm_gt"][seq]
        hw = hawor_rows[seq]
        length = ref["frames"]
        gt_path = Path(ref["gt_h5"])
        require(str(gt_path) == hw["gt_h5_path"] == camera_rows["ghm_vipe"][seq]["gt_h5"], "GT source mismatch")
        with h5py.File(gt_path) as f:
            gt_valid = torch.from_numpy(f["mask/hand_valid_mask"][:]).bool()
            if "joint_valid_mask" in f["mask"]:
                gt_valid &= torch.from_numpy(f["mask/joint_valid_mask"][:]).all(-1)
            extrinsics = torch.from_numpy(f["T_w2c_raw"][:]).float()
        detector_path = Path(manifest["source_run"]) / f"seq_{seq}/inputs/detector/sample.pt"
        bbox = torch.as_tensor(load(detector_path)["bbx_xys"]).float()
        with h5py.File(hawor_source[seq]["bbox_h5_path"]) as f:
            hbbox = torch.from_numpy(f["bbx_xys"][:]).float()
        require(torch.equal(bbox, hbbox), f"seq_{seq}: bbox differs")
        protocol = gt_valid & (bbox[..., 2] > 0)
        require(torch.equal(protocol, gt_valid & torch.isfinite(hbbox).all(-1) & (hbbox[..., 2] > 1)),
                f"seq_{seq}: protocol mask differs")
        require(int(protocol.sum()) == ref["protocol_valid_hand_frames"] == hw["protocol_valid_hand_frames"],
                "Reported protocol count changed")
        geometry = load(SHARED / f"hot3d333_official_v7/official_gt_geometry/seq_{seq}.pt")
        require(geometry["schema"] == "hot3d_original_beta_corrected_left_shapedirs_v1"
                and geometry["source_h5"] == str(gt_path)
                and geometry["source_mtime_ns"] == gt_path.stat().st_mtime_ns, "Stale GT geometry cache")
        gt = camera_points_to_c0(geometry["joints"].float().unsqueeze(0), extrinsics.unsqueeze(0))[0]
        points, finite = {}, {}
        input_signatures = []
        for method in ("ghm_gt", "ghm_vipe"):
            path = Path(camera_rows[method][seq]["prediction"])
            stat = path.stat()
            input_signatures.append(dict(method=method, path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
            features, _ = prediction_rollout_features(load(path), {}, torch.device("cpu"), "pred")
            require("transl_c0" in features, "Expected direct C0 translations")
            with torch.inference_mode():
                geom = endecoder.mano_forward(hand_pose=features["hand_pose"], betas=features["betas"],
                                             global_orient=features["global_orient_c0"], transl=features["transl_c0"])
            points[method] = canonicalize_mano21_joints(geom["joints"][0], geom["verts"][0]).cpu()
            finite[method] = torch.isfinite(points[method]).all((-1, -2))
        hf_dir = Path(manifest["vipe_root"]) / f"seq_{seq}"
        with np.load(hf_dir / "handflow.npz") as f:
            joints = torch.from_numpy(f["joints_cam"].copy()).float()
            detected = torch.from_numpy(f["detection_valid"].copy()).bool()
        with np.load(hf_dir / "vipe.npz") as f:
            c2w = torch.from_numpy(f["c2w"].copy()).float()
        transforms = torch.linalg.inv(c2w[:1]) @ c2w
        homogeneous = torch.cat((joints, torch.ones((*joints.shape[:-1], 1))), -1)
        points["handflow"] = torch.einsum("fij,fhkj->fhki", transforms, homogeneous)[..., :3]
        finite["handflow"] = detected & torch.isfinite(points["handflow"]).all((-1, -2))
        hp = load(hw["prediction_path"])
        require(hp["common70_provenance"]["source_report_sha256"] == source_hash, "HaWoR provenance changed")
        hawor_original_mask = gt_valid & hp["valid"].bool()
        finite["hawor"] = hp["valid"].bool()
        for geometry_key in ("joints", "verts"):
            finite["hawor"] &= torch.isfinite(hp["pred_geom_c"][geometry_key]).all((-1, -2))
        common = protocol.clone()
        for method in METHODS:
            require(finite[method].shape == protocol.shape == (length, 2), "Frame shape mismatch")
            common &= finite[method]
        require_same_mask(common, hawor_original_mask)
        retained = torch.zeros_like(protocol)
        short_chunks = []
        anchors = []
        for h, hand in enumerate(("left", "right")):
            ids = np.flatnonzero(protocol[:, h].numpy())
            for chunk in np.split(ids, np.where(np.diff(ids) != 1)[0] + 1):
                if len(chunk) >= 16:
                    retained[chunk, h] = True
                elif len(chunk):
                    short_chunks.append(dict(hand=hand, start=int(chunk[0]), end_exclusive=int(chunk[-1]+1), length=len(chunk)))
            a = torch.where(protocol[:, h])[0][:2].tolist()
            b = torch.where(common[:, h])[0][:2].tolist()
            if a != b:
                anchors.append(dict(hand=hand, original_first_two=a, common_first_two=b))
        require_same_mask(retained, hawor_original_mask)
        full, matched = {}, {}
        for method in points:
            require(bool(finite[method][protocol].all()), f"Unexpected missing {method} predictions")
            full[method] = score(points[method], gt, protocol)
            matched[method] = score(points[method], gt, common)
            previous = native_rows["ghm_gt" if method == "handflow" else method][seq]
            previous = previous["handflow_native_vipe_world" if method == "handflow" else "ours_native_c0"]
            for scope in SCOPES:
                check_metrics(full[method][scope], previous[scope], f"{seq}/{method}/{scope}")
        full["hawor"] = {"both": {k: hw[k] for k in ("w_mpjpe_mm", "wa_mpjpe_mm", "w_valid_hand_frames", "wa_valid_hand_frames", "valid_hand_frames")},
                         **hw["per_hand"]}
        for scope in SCOPES:
            count = int(common.sum()) if scope == "both" else int(common[:, 0 if scope == "left" else 1].sum())
            require(full["hawor"][scope]["w_valid_hand_frames"] == full["hawor"][scope]["wa_valid_hand_frames"] == count,
                    "HaWoR stored metric count differs")
        matched["hawor"] = full["hawor"]
        if not hw["crosses_slam_chunk"]:
            raw = hw["raw_slam_single_chunk_metrics"]
            for scope in SCOPES:
                check_metrics(raw if scope == "both" else raw["per_hand"][scope], full["hawor"][scope], f"{seq}/raw_gauge/{scope}")
        mask_path = output / f"masks/seq_{seq}.npz"
        np.savez_compressed(mask_path, official_valid=gt_valid.numpy(), protocol_valid=protocol.numpy(),
                            common_valid=common.numpy(), hawor_original_valid=hawor_original_mask.numpy(),
                            **{f"{k}_prediction_valid": v.numpy() for k, v in finite.items()})
        rows.append(dict(seq=seq, frames=length, requested_hand_frames=int(protocol.sum()),
                         common_hand_frames=int(common.sum()), crosses_slam_chunk=hw["crosses_slam_chunk"],
                         mask_path=str(mask_path), mask_sha256=sha(mask_path),
                         short_chunks=short_chunks, changed_w_anchors=anchors,
                         prediction_signatures=input_signatures, original=full, matched=matched))
        print(f"[{i}/70] seq_{seq}: {int(protocol.sum())} -> {int(common.sum())} hand frames", flush=True)
    single = [r for r in rows if not r["crosses_slam_chunk"]]
    original, matched = aggregate(rows, "original"), aggregate(rows, "matched")
    for scope in SCOPES:
        require(len({matched[scope][m]["w_valid_hand_frames"] for m in METHODS}) == 1, "Unequal aggregate support")
    requested = sum(r["requested_hand_frames"] for r in rows)
    sources = [manifest_path, *camera_paths.values(), *native_paths.values(), hawor_path, hawor_source_path,
               Path(__file__), ROOT / "script/eval_metrics/model_metrics.py", ROOT / "model/mano_endecoder.py"]
    report = dict(schema="common70_official_v7_world_exact_matched_v1", completed_sequences=len(rows), seqs=seqs,
                  requested_hand_frames=requested, matched_hand_frames=sum(r["common_hand_frames"] for r in rows),
                  short_chunk_count=sum(len(r["short_chunks"]) for r in rows),
                  short_chunk_frames=sum(c["length"] for r in rows for c in r["short_chunks"]),
                  changed_w_anchor_hand_sequences=sum(len(r["changed_w_anchors"]) for r in rows),
                  coverage={m: original["both"][m]["valid_hand_frames"]/requested for m in METHODS},
                  original=original, matched=matched, per_seq=rows,
                  single_chunk_sensitivity=dict(seqs=[r["seq"] for r in single], scores=aggregate(single, "matched")),
                  sources=[dict(path=str(p), sha256=sha(p)) for p in sources],
                  hawor_score_policy="Retained original per-sequence scores after exact unchanged-mask and finite-geometry checks; NOT rerun SLAM world scoring",
                  unresolved="HaWoR frame-time mapping and 10 cross-chunk gauge joins remain unverified; full-video source unavailable")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Common70 official-v7: exact matched-support world comparison", "",
             "CPU rescore from cached predictions; no training or network inference.", "",
             f"Requested: {requested}; common: {report['matched_hand_frames']}. HaWoR coverage: {report['coverage']['hawor']:.2%}.",
             "GHM GT/ViPE and HandFlow were re-aligned and rescored, including W's first two reference frames.",
             "HaWoR scores are retained only after verifying the common mask exactly equals its original score mask.",
             "HaWoR camera time mapping and cross-chunk gauge issues are NOT resolved by matching masks.", "",
             "| Method | Original both W / WA | Matched left W / WA | Matched right W / WA | Matched both W / WA |", "|---|---:|---:|---:|---:|"]
    def pair(x):
        return f"{x['w_mpjpe_mm']:.2f} / {x['wa_mpjpe_mm']:.2f}"
    for m in METHODS:
        lines.append(f"| {m} | {pair(original['both'][m])} | " + " | ".join(pair(matched[s][m]) for s in ("left", "right", "both")) + " |")
    lines += ["", "## Fixed single-SLAM-chunk sensitivity subset", "",
              f"Same {len(single)} clips for every method; same matched mask. HaWoR raw/aligned scores verified within 0.001 mm.",
              "This changes the sequence subset and is not a replacement for the full common70 result.", "",
              "| Method | Both W / WA | Hand frames |", "|---|---:|---:|"]
    for m in METHODS:
        x = report["single_chunk_sensitivity"]["scores"]["both"][m]
        lines.append(f"| {m} | {pair(x)} | {x['valid_hand_frames']} |")
    lines += ["", "All source hashes, per-sequence scores, masks and changed alignment anchors are in report.json and masks/.",
              "The paper table has not been changed by this script."]
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
