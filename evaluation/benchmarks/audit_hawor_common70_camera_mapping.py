#!/usr/bin/env python3
"""Audit HaWoR timestamp joins and actual SLAM boundaries, without inference."""
import json
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.eval_hawor_common70_native_slam import load_slam_trajectories, transform_points, aggregate, per_hand_metrics
from script.eval_metrics.model_metrics import _get_mano_endecoder, load_mano_params, geom_from_params, masked_world_mpjpe_metrics_mm
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.h5_sample import load_eval_sample

BASE = ROOT.parent
SHARED = BASE / "outputs/shared_detector_eval"
OUT = SHARED / "hawor_common70_camera_mapping_audit_20260923"


def angle(a, b):
    x = a.double().T @ b.double()
    return float(torch.rad2deg(torch.acos(((torch.trace(x)-1)/2).clamp(-1, 1))))


def main():
    torch.set_num_threads(1)
    if OUT.exists():
        raise FileExistsError(OUT)
    source_path = ROOT / "ccfa-workfiles/common70_official_native_c0_audit/review_hawor_common70.json"
    source = json.loads(source_path.read_text())
    full = json.loads(Path(source["source"]).read_text())
    manifest = json.loads((SHARED / "fullbig450k_vipe_common70_official_v7/run_manifest.json").read_text())
    video = Path(full["video_root"])
    endecoder = _get_mano_endecoder(ROOT / "assets/mano_v1_2", torch.device("cpu"))
    cache, results, rescored = {}, [], []
    for row in source["per_seq"]:
        seq, rec = str(row["seq"]), row["recording"]
        if rec not in cache:
            with (video / rec / "tt_list.pkl").open("rb") as f:
                tt = np.asarray(pickle.load(f), dtype=np.int64)
            poses = load_slam_trajectories(slam_root=Path(full["slam_root"]), video_dir=video/rec, length=len(tt))
            cache[rec] = tt, poses
        tt, (raw_r, raw_t, ar, at, gr, gt, paths) = cache[rec]
        detector = torch.load(Path(manifest["source_run"]) / f"seq_{seq}/inputs/detector/sample.pt", map_location="cpu", weights_only=False)
        ts = torch.as_tensor(detector["meta"]["raw_timestamp_ns"]).numpy().astype(np.int64)
        lookup = {int(t): i for i, t in enumerate(tt)}
        exact = np.array([lookup.get(int(t), -1) for t in ts])
        nearest = np.array([int(np.abs(tt-t).argmin()) for t in ts])
        old = np.arange(row["full_frame_start"], row["full_frame_end"]+1)
        sample = load_eval_sample(Path(row["gt_h5_path"]))
        cp = torch.linalg.inv(torch.as_tensor(sample["T_w2c_raw"]).double()).float()
        def pose_error(ids):
            return (torch.linalg.norm(gt[ids]-cp[:, :3, 3], dim=-1).numpy(),
                    torch.linalg.norm(gr[ids]-cp[:, :3, :3], dim=(-2,-1)).numpy())
        te, re = pose_error(old)
        nt, nr = pose_error(nearest)
        p = torch.load(row["prediction_path"], map_location="cpu", weights_only=False)
        mask = torch.as_tensor(sample["mask"]["hand_valid_mask"]).bool() & p["valid"].bool()
        jc = canonicalize_mano21_joints(p["pred_geom_c"]["joints"].float(), p["pred_geom_c"]["verts"].float())
        with torch.inference_mode():
            g = geom_from_params(endecoder, load_mano_params(sample["mano_params_w"], torch.device("cpu")), corrected_left=True)
        jw = canonicalize_mano21_joints(g["joints"], g["verts"])
        pred = transform_points(jc, ar[old], at[old])
        metrics = masked_world_mpjpe_metrics_mm(pred, jw, mask)
        hand = per_hand_metrics(pred, jw, mask)
        diffs = [abs(metrics[k]-row[k]) for k in ("w_mpjpe_mm", "wa_mpjpe_mm")]
        if int(mask.sum()) != row["valid_hand_frames"]:
            raise ValueError((seq, "original support changed"))
        rescored.append(dict(metrics, valid_hand_frames=int(mask.sum()), per_hand=hand))
        bad = (te>1e-4)|(re>1e-4)
        entry = dict(seq=seq, recording=rec, original_frame_ids=old.tolist(),
                     clip_timestamps_ns=ts.tolist(), exact_timestamp_ids=exact.tolist(),
                     nearest_timestamp_ids=nearest.tolist(),
                     missing_exact_timestamps=int((exact<0).sum()),
                     exact_timestamp_wrong_index=int(((exact>=0)&(exact!=old)).sum()),
                     nearest_timestamp_changed_index=int((nearest!=old).sum()),
                     max_old_timestamp_error_ms=float(np.max(np.abs(tt[old]-ts))/1e6),
                     max_nearest_timestamp_error_ms=float(np.max(np.abs(tt[nearest]-ts))/1e6),
                     old_pose_bad_frames=int(bad.sum()), old_pose_bad_valid_hand_frames=int(mask[bad].sum()),
                     old_pose_translation_max_mm=float(te.max()*1000), old_pose_rotation_max_fro=float(re.max()),
                     nearest_pose_translation_max_mm=float(nt.max()*1000), nearest_pose_rotation_max_fro=float(nr.max()),
                     original_metrics=metrics, original_metrics_reproduction_error_mm=max(diffs),
                     crosses_chunk=row["crosses_slam_chunk"], boundaries=[])
        if not row["crosses_slam_chunk"]:
            raw = masked_world_mpjpe_metrics_mm(transform_points(jc, raw_r[old], raw_t[old]), jw, mask)
            entry["raw_aligned_max_metric_diff_mm"] = max(abs(raw[k]-metrics[k]) for k in ("w_mpjpe_mm", "wa_mpjpe_mm"))
        else:
            for i in np.flatnonzero(np.diff(old//1000)) + 1:
                j = int(old[i])
                entry["boundaries"].append(dict(clip_frame=int(i), full_frame=j,
                    aligned_camera_step_mm=float(torch.linalg.norm(at[j]-at[j-1])*1000),
                    gt_camera_step_mm=float(torch.linalg.norm(gt[j]-gt[j-1])*1000),
                    aligned_rotation_step_deg=angle(ar[j-1], ar[j]),
                    gt_rotation_step_deg=angle(gr[j-1], gr[j])))
            # Each independent chunk can be scored without any GT gauge; this is
            # an invariance check, NOT a replacement full-trajectory score.
            chunk_diffs = []
            for chunk in np.unique(old//1000):
                cm = mask & torch.from_numpy((old//1000==chunk)[:,None])
                aligned = masked_world_mpjpe_metrics_mm(pred, jw, cm)
                raw = masked_world_mpjpe_metrics_mm(transform_points(jc, raw_r[old], raw_t[old]), jw, cm)
                for k in ("w_mpjpe_mm", "wa_mpjpe_mm"):
                    if raw[k] is not None:
                        chunk_diffs.append(abs(raw[k]-aligned[k]))
            entry["within_chunk_raw_aligned_max_diff_mm"] = max(chunk_diffs, default=0.)
        results.append(entry)
        print(f"[{len(results)}/70] seq_{seq}: exact timestamp index mismatches={entry['exact_timestamp_wrong_index']}, missing timestamps={entry['missing_exact_timestamps']}", flush=True)
    stats = dict(sequences=70,
        pose_inconsistent_sequences=[r["seq"] for r in results if r["old_pose_bad_frames"]],
        exact_timestamp_misindexed_sequences=[r["seq"] for r in results if r["exact_timestamp_wrong_index"]],
        missing_timestamp_sequences=[r["seq"] for r in results if r["missing_exact_timestamps"]],
        exact_timestamp_misindexed_frames=sum(r["exact_timestamp_wrong_index"] for r in results),
        missing_exact_timestamp_frames=sum(r["missing_exact_timestamps"] for r in results),
        pose_bad_valid_hand_frames=sum(r["old_pose_bad_valid_hand_frames"] for r in results),
        max_old_pose_translation_mm=max(r["old_pose_translation_max_mm"] for r in results),
        max_original_metric_reproduction_error_mm=max(r["original_metrics_reproduction_error_mm"] for r in results),
        recomputed_original_aggregate=aggregate(rescored),
        single_chunk_max_gauge_metric_diff_mm=max(r.get("raw_aligned_max_metric_diff_mm",0) for r in results))
    report = dict(summary=stats, per_seq=results, source=str(source_path), video_root=str(video),
                  note="Timestamp nearest-neighbour is diagnostic only, not a validated correction. No raw independent chunks are concatenated for scoring. Cross-boundary steps do not isolate the causal contribution of GT gauge versus SLAM/scale error.")
    OUT.mkdir(parents=True)
    (OUT/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(stats,indent=2))
    print("CROSS_BOUNDARIES",json.dumps([dict(seq=r["seq"],boundaries=r["boundaries"]) for r in results if r["crosses_chunk"]],indent=2))
    print("SAVED", OUT/"report.json")


if __name__ == "__main__":
    main()
