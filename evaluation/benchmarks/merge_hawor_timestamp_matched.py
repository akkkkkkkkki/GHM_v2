"""Merge timestamp-corrected HaWoR into the frozen exact-mask comparison."""
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.make_camera_source_w_report import aggregate_rows


def main():
    shared = ROOT.parent / "outputs/shared_detector_eval"
    old_path = shared / "common70_world_matched_official_v7_450k/report.json"
    fixed_path = shared / "hawor_common70_timestamp_fixed_20260923/hawor_native_slam.json"
    output = shared / "common70_world_matched_timestamp_fixed_official_v7_450k"
    if output.exists():
        raise FileExistsError(output)
    old = json.loads(old_path.read_text())
    fixed = json.loads(fixed_path.read_text())
    assert fixed["schema"] == "hawor_hot3d_native_slam_timestamp_v2"
    assert fixed["seqs"] == old["seqs"]
    assert fixed["frame_mapping"]["interpolated_video_frames"] == 11
    fixed_rows = {r["seq"]: r for r in fixed["per_seq"]}
    for row in old["per_seq"]:
        f = fixed_rows[row["seq"]]
        mask_path = Path(row["mask_path"])
        assert hashlib.sha256(mask_path.read_bytes()).hexdigest() == row["mask_sha256"]
        with np.load(mask_path) as archive:
            common = archive["common_valid"]
        with h5py.File(f["gt_h5_path"]) as h5:
            valid = h5["mask/hand_valid_mask"][:].astype(bool)
            if "joint_valid_mask" in h5["mask"]:
                valid &= h5["mask/joint_valid_mask"][:].all(-1)
        pred = torch.load(f["prediction_path"], map_location="cpu", weights_only=False)
        valid &= pred["valid"].numpy().astype(bool)
        for name in ("joints", "verts"):
            valid &= np.isfinite(pred["pred_geom_c"][name].numpy()).all((-1, -2))
        assert np.array_equal(common, valid)
        assert row["crosses_slam_chunk"] == f["crosses_slam_chunk"]
        row["before_timestamp_fix_hawor"] = row["matched"]["hawor"]
        row["matched"]["hawor"] = dict(both={k: f[k] for k in
            ("w_mpjpe_mm", "wa_mpjpe_mm", "w_valid_hand_frames", "wa_valid_hand_frames", "valid_hand_frames")}, **f["per_hand"])
        row["hawor_timestamp_mapping"] = f["timestamp_mapping"]
        for scope, index in (("both", None), ("left", 0), ("right", 1)):
            n = int(valid.sum()) if index is None else int(valid[:, index].sum())
            x = row["matched"]["hawor"][scope]
            assert x["w_valid_hand_frames"] == x["wa_valid_hand_frames"] == n
    methods = ("handflow", "hawor", "ghm_gt", "ghm_vipe")
    def aggregate(rows):
        return {s: {m: aggregate_rows([r["matched"][m][s] for r in rows]) for m in methods}
                for s in ("left", "right", "both")}
    old["before_timestamp_fix_matched"] = old["matched"]
    old["matched"] = aggregate(old["per_seq"])
    old["single_chunk_sensitivity"]["scores"] = aggregate([r for r in old["per_seq"] if not r["crosses_slam_chunk"]])
    old["schema"] = "common70_official_v7_world_exact_matched_timestamp_v2"
    old["sources"].extend(dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                           for p in (old_path, fixed_path, Path(__file__),
                                     ROOT/"script/eval_metrics/hawor_camera_timestamps.py",
                                     ROOT/"script/eval_metrics/eval_hawor_common70_native_slam.py"))
    old["hawor_score_policy"] = "Rescored from native predicted SLAM using exact timestamps plus bounded within-chunk interpolation; original matched mask retained exactly"
    old["unresolved"] = "Released per-chunk GT gauge protocol retained; no GT-free chunk-stitching comparison. Timestamp mapping is corrected."
    old["historical_fields"] = "original and before_timestamp_fix_* retain the pre-fix values; use matched for the current comparison"
    old["frame_mapping"] = fixed["frame_mapping"]
    output.mkdir()
    (output / "report.json").write_text(json.dumps(old, indent=2)+"\n")
    lines = ["# Common70 official-v7: matched support + corrected HaWoR timestamps", "",
             "All methods: 7,658 left / 9,256 right / 16,914 hand frames.",
             "GHM/HandFlow scores unchanged. HaWoR rescored; no training or inference.", "",
             "| Method | Left W / WA | Right W / WA | Both W / WA |", "|---|---:|---:|---:|"]
    for m in methods:
        pairs = [f"{old['matched'][s][m]['w_mpjpe_mm']:.2f} / {old['matched'][s][m]['wa_mpjpe_mm']:.2f}" for s in ("left", "right", "both")]
        lines.append(f"| {m} | " + " | ".join(pairs) + " |")
    lines += ["", "HaWoR original both W/WA: 43.51 / 16.29; timestamp-corrected: 43.49 / 16.24.",
              "11 missing video timestamps (15 scored hand frames) use SLERP rotation and linear translation",
              "between predicted cameras in the same SLAM chunk. No extrapolation or cross-chunk interpolation.",
              "HaWoR coverage remains 96.27%; the per-chunk GT gauge protocol is unchanged.",
              "Original reports are preserved. Exact mask paths/hashes and all source reports are in report.json."]
    (output / "summary.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
