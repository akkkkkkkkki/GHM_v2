"""Complete paired GHM metrics independently of a blocked HaWoR camera stage."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.score_fullbig450k_all333_world import (
    CHECKPOINT, CONFIG, DEFAULT_OUTPUT, COMMON70, GT, GT_CACHE, GT_SCHEMA,
    SCOPES, REPRO_TOLERANCE_MM, read, load, require, signature, sha, write,
    load_eval_sample, camera_points_to_c0, valid_hand_mask, native_c0,
    verify_prediction, counts, score, coverage, aggregate_rows, metric_deltas,
)
from script.eval_metrics.model_metrics import _get_mano_endecoder

METHODS = ("ghm_gt", "ghm_vipe")


def aggregate(rows, key):
    result = {}
    for scope in SCOPES:
        result[scope] = {}
        for method in METHODS:
            blocks = [r[key][method][scope] for r in rows]
            metrics = aggregate_rows(blocks)
            metrics["valid_hand_frames"] = sum(b["valid_hand_frames"] for b in blocks)
            result[scope][method] = coverage(metrics, sum(r["gt_counts"][scope] for r in rows),
                                           sum(r["protocol_counts"][scope] for r in rows))
    return result


def main():
    torch.set_num_threads(1)
    root = DEFAULT_OUTPUT
    output = root / "ghm_only"
    require(not output.exists(), "Existing GHM-only report is preserved")
    manifest_path = root / "run_manifest.json"
    manifest, manifest_hash = read(manifest_path), sha(manifest_path)
    require(manifest["checkpoint"] == signature(CHECKPOINT) and manifest["config"] == signature(CONFIG),
            "Pinned model changed")
    for source in manifest["code"]:
        require(signature(source["path"]) == source, "Code changed since inference")
    ref = read(COMMON70)
    refs = {str(r["seq"]): r for r in ref["per_seq"]}
    inputs = {s["path"]: s for s in manifest["inputs"]}
    require(len(manifest["seqs"]) == len(set(manifest["seqs"])) == 333, "Incomplete manifest")
    endecoder = _get_mano_endecoder(ROOT / "assets/mano_v1_2", torch.device("cpu"))
    (output / "masks").mkdir(parents=True)
    (output / "per_seq").mkdir()
    rows, checks = [], []
    for seq in manifest["seqs"]:
        gt_path = GT / f"seq_{seq}.h5"
        cache_path = GT_CACHE / f"seq_{seq}.pt"
        input_path = Path(manifest["detector_root"]) / f"seq_{seq}/inputs/detector/sample.pt"
        for path in (gt_path, cache_path, input_path):
            require(signature(path) == inputs[str(path)], f"Input changed: {path}")
        sample = load_eval_sample(gt_path)
        geometry = load(cache_path)
        require(geometry["schema"] == GT_SCHEMA and geometry["source_h5"] == str(gt_path)
                and geometry["source_mtime_ns"] == gt_path.stat().st_mtime_ns, "Stale GT")
        gt_cam = geometry["joints"].float()
        gt = camera_points_to_c0(gt_cam[None], torch.as_tensor(sample["T_w2c_raw"]).float()[None])[0]
        boxes = torch.as_tensor(load(input_path)["bbx_xys"]).float()
        mask = valid_hand_mask(sample, boxes, len(gt))
        valid = torch.as_tensor(sample["mask"]["hand_valid_mask"]).bool()
        if "joint_valid_mask" in sample["mask"]:
            valid &= torch.as_tensor(sample["mask"]["joint_valid_mask"]).bool().all(-1)
        row = dict(seq=seq, frames=len(gt), gt_counts=counts(valid), protocol_counts=counts(mask),
                   scores={}, prediction_sources={}, feature_sources={})
        masks = dict(gt_valid=valid.numpy(), protocol_valid=mask.numpy(),
                     ghm_gt_valid=mask.numpy(), ghm_vipe_valid=mask.numpy())
        frozen = None
        if seq in refs:
            require(sha(refs[seq]["mask_path"]) == refs[seq]["mask_sha256"], "Frozen mask changed")
            with np.load(refs[seq]["mask_path"]) as f:
                frozen = torch.from_numpy(f["common_valid"].copy()).bool()
            require(not bool((frozen & ~mask).any()), "Frozen mask outside GHM support")
            masks["common70_frozen"] = frozen.numpy()
            row["common70_frozen"] = {}
        for method in METHODS:
            directory = root / "predictions" / method / f"seq_{seq}"
            row["prediction_sources"][method] = verify_prediction(directory, method, seq, manifest, manifest_hash)
            points, sources = native_c0(load(directory / "predict_output.pt"), endecoder)
            row["feature_sources"][method] = sources
            row["scores"][method] = score(points, gt, mask)
            if frozen is not None:
                row["common70_frozen"][method] = score(points, gt, frozen)
                for scope in SCOPES:
                    checks.append(dict(seq=seq, method=method, hand=scope,
                                       **metric_deltas(row["common70_frozen"][method][scope],
                                                       refs[seq]["matched"][method][scope])))
        path = output / f"masks/seq_{seq}.npz"
        np.savez_compressed(path, **masks)
        row["mask_path"], row["mask_sha256"] = str(path), sha(path)
        write(output / f"per_seq/seq_{seq}.json", row)
        rows.append(row)
        if len(rows) % 25 == 0:
            print(f"GHM scored {len(rows)}/333", flush=True)
    frozen_rows = [r for r in rows if "common70_frozen" in r]
    require(len(frozen_rows) == 70, "Missing common70")
    summary = aggregate(rows, "scores")
    frozen_summary = aggregate(frozen_rows, "common70_frozen")
    ag_checks = {m: {s: metric_deltas(frozen_summary[s][m], ref["matched"][s][m]) for s in SCOPES} for m in METHODS}
    passed = all(r["passed"] for r in checks) and all(c["passed"] for v in ag_checks.values() for c in v.values())
    result = dict(schema="fullbig450k_all333_paired_ghm_native_world_v1", seqs=manifest["seqs"],
                  completed_sequences=333, units="mm", gt_geometry_schema=GT_SCHEMA,
                  prediction_uses_time_varying_gt_extrinsics=False, paired_masks_identical=True,
                  summary=summary, per_seq=rows, manifest=signature(manifest_path),
                  scoring_code=signature(Path(__file__)),
                  hawor_comparison_complete=False,
                  hawor_status="Timestamp-corrected stage blocked by camera-export boundary; no old HaWoR scores reused",
                  common70_reproduction=dict(passed=passed, tolerance_mm=REPRO_TOLERANCE_MM,
                    reference=signature(COMMON70), summary=frozen_summary, aggregate_checks=ag_checks, per_seq_checks=checks))
    write(output / "report.json", result)
    lines = ["# Full-big 450K all333: paired GHM native-world evaluation", "",
             "333/333 clips for both conditions; same checkpoint, detector inputs and scoring mask.",
             "Reconstruction kp2d disabled; regression inference; direct offset-aware C0 MANO decode.",
             "No time-varying GT-extrinsic projection of predictions. W/WA use per-hand Sim(3) and hand-frame weighting.", "",
             "| Camera input | Hand | W (mm) | WA (mm) | W frames | WA frames | Coverage of protocol |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        for scope in SCOPES:
            x = summary[scope][method]
            lines.append(f"| {method} | {scope} | {x['w_mpjpe_mm']:.4f} | {x['wa_mpjpe_mm']:.4f} | "
                         f"{x['w_valid_hand_frames']} | {x['wa_valid_hand_frames']} | {100*x['coverage_of_protocol']:.2f}% |")
    lines += ["", f"Common70 frozen-mask reproduction (0.01 mm per-sequence and aggregate): {'PASS' if passed else 'FAIL'}.",
              "HaWoR comparison is NOT complete: timestamp-corrected scoring hit an out-of-export-range timestamp.",
              "No old HaWoR all333 scores are substituted. This is a paired GHM result, not the three-method paper table.",
              f"Checkpoint: `{CHECKPOINT}`", f"Run manifest: `{manifest_path}`"]
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
