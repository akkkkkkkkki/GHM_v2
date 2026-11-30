#!/usr/bin/env python3
"""Score direct C0 predictions on the paper's frozen 16,914-frame HOT3D mask."""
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
from script.eval_metrics.make_camera_source_w_report import aggregate_rows
from script.eval_metrics.model_metrics import _get_mano_endecoder, masked_world_mpjpe_metrics_mm

BASE = ROOT.parent
RUN = BASE / "outputs/runs/0924_motion_prope_no_latentact_bs256_20260923_185131"
PAPER = BASE / "outputs/shared_detector_eval/common70_world_matched_timestamp_fixed_official_v7_450k/report.json"
GT_CACHE = BASE / "outputs/shared_detector_eval/hot3d333_official_v7/official_gt_geometry"


def load(path: Path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, default=50000)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.step <= 0:
        parser.error("--step must be positive")
    checkpoint = args.checkpoint or RUN / f"checkpoints/recovery/step{args.step:08d}.ckpt"
    camera_path = RUN / f"auto_eval/official_v7/step_{args.step}/ours_common70.json"
    native_path = RUN / f"auto_eval/official_v7/step_{args.step}/native_world_common70.json"
    output = RUN / f"auto_eval/official_v7/step_{args.step}/paper_matched_world.json"
    for path in (checkpoint, camera_path, native_path, PAPER):
        if not path.is_file():
            parser.error(f"missing input: {path}")
    torch.set_num_threads(1)
    camera, native, paper = load(camera_path), load(native_path), load(PAPER)
    assert camera["seqs"] == native["seqs"] == paper["seqs"]
    assert camera["completed_sequences"] == native["completed_sequences"] == paper["completed_sequences"] == 70
    assert native["prediction_uses_time_varying_gt_extrinsics"] is False
    decoder = _get_mano_endecoder(ROOT / "assets/mano_v1_2", torch.device("cpu"))
    rows = []
    for current, original, direct in zip(camera["per_seq"], paper["per_seq"], native["per_seq"]):
        seq = str(current["seq"])
        assert seq == str(original["seq"]) == str(direct["seq"])
        assert current["frames"] == original["frames"]
        assert current["gt_h5"] == str(Path(current["gt_h5"]).resolve())
        mask_path = Path(original["mask_path"])
        assert hashlib.sha256(mask_path.read_bytes()).hexdigest() == original["mask_sha256"]
        with np.load(mask_path, allow_pickle=False) as value:
            mask = torch.from_numpy(value["common_valid"].copy()).bool()
            protocol = torch.from_numpy(value["protocol_valid"].copy()).bool()
        assert mask.shape == protocol.shape == (current["frames"], 2)
        assert torch.all(mask <= protocol)
        assert int(mask.sum()) == original["common_hand_frames"]
        assert int(protocol.sum()) == current["protocol_valid_hand_frames"]
        prediction = torch.load(current["prediction"], map_location="cpu", weights_only=False)
        features, _ = prediction_rollout_features(prediction, {}, torch.device("cpu"), "pred")
        assert "transl_c0" in features
        with torch.inference_mode():
            geometry = decoder.mano_forward(
                hand_pose=features["hand_pose"], betas=features["betas"],
                global_orient=features["global_orient_c0"], transl=features["transl_c0"])
        points = canonicalize_mano21_joints(geometry["joints"][0], geometry["verts"][0]).cpu()
        cache = torch.load(GT_CACHE / f"seq_{seq}.pt", map_location="cpu", weights_only=False)
        gt_h5 = Path(current["gt_h5"])
        assert cache["schema"] == "hot3d_original_beta_corrected_left_shapedirs_v1"
        assert cache["source_h5"] == str(gt_h5) and cache["source_mtime_ns"] == gt_h5.stat().st_mtime_ns
        with h5py.File(gt_h5) as f:
            extrinsics = torch.from_numpy(f["T_w2c_raw"][:]).float()
        length = current["frames"]
        gt = camera_points_to_c0(cache["joints"][:length].float().unsqueeze(0),
                                 extrinsics[:length].unsqueeze(0))[0]
        assert len(points) >= length and torch.isfinite(points[:length][protocol]).all()
        scores = {}
        for hand, index in (("both", None), ("left", 0), ("right", 1)):
            selected = mask.clone()
            full = protocol.clone()
            if index is not None:
                selected[:, 1 - index] = False
                full[:, 1 - index] = False
            observed = masked_world_mpjpe_metrics_mm(points[:length], gt, full)
            prior = direct["ours_native_c0"][hand]
            for metric in ("w", "wa"):
                key = f"{metric}_mpjpe_mm"
                count_key = f"{metric}_valid_hand_frames"
                assert observed[count_key] == prior[count_key], (seq, hand, count_key)
                if observed[count_key] == 0:
                    assert observed[key] is prior[key] is None, (seq, hand, key)
                else:
                    assert observed[key] is not None and prior[key] is not None
                    assert abs(observed[key] - prior[key]) < 0.001, (seq, hand, key)
            scores[hand] = dict(valid_hand_frames=int(selected.sum()),
                                **masked_world_mpjpe_metrics_mm(points[:length], gt, selected))
        rows.append(dict(seq=seq, prediction=current["prediction"],
                         mask_path=str(mask_path), scopes=scores))
        print(f"[{len(rows)}/70] seq_{seq}", flush=True)
    scopes = {hand: aggregate_rows([row["scopes"][hand] for row in rows])
              for hand in ("both", "left", "right")}
    assert scopes["both"]["w_valid_hand_frames"] == scopes["both"]["wa_valid_hand_frames"] == 16914
    result = dict(schema="prope_paper_matched_world_v1", checkpoint=str(checkpoint),
                  metric_target="hot3d_official_v7_joints", coordinate_source="decoded_native_c0",
                  prediction_uses_time_varying_gt_extrinsics=False, paper_reference=str(PAPER),
                  camera_report=str(camera_path), native_report=str(native_path), completed_sequences=70,
                  seqs=camera["seqs"], scopes=scopes, per_seq=rows)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(scopes, indent=2))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
