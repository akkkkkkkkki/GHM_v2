"""Paired missing-frame-only consistency ablation; regression is primary."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.run_consistency_infill_common70 import OUT, PAIRS, read, require, sig, sha, write
from script.eval_metrics import eval_hot3d_ckpt_infill_fair as fair
from model.mano_endecoder import MANOEnDecoder

LABELS = tuple(PAIRS)
SCOPES = ("primary_anchored", "all_targets", "left", "right", "two_sided", "left_only", "right_only",
          "short_1_15", "medium_16_30", "long_31_60", "extra_long_61_plus")
METRICS = ("gap_macro_mpjpe_abs_mm", "gap_macro_pa_mpjpe_mm", "gap_macro_wrist_l2_mm", "boundary_velocity_error_mm")


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def paired_bootstrap(rows, n=5000):
    # Resample clips, keeping both models and all gaps within each sampled clip paired.
    rng = np.random.default_rng(20260923)
    result = {}
    for metric in METRICS[:3]:
        valid = [r for r in rows if all(r["matched"][m]["primary_anchored"].get(metric) is not None for m in LABELS)]
        a = np.array([r["matched"][LABELS[0]]["primary_anchored"][metric] for r in valid])
        b = np.array([r["matched"][LABELS[1]]["primary_anchored"][metric] for r in valid])
        w = np.array([r["matched"][LABELS[0]]["primary_anchored"]["valid_gaps"] for r in valid])
        if not len(w):
            result[metric] = None
            continue
        indices = rng.integers(0, len(w), size=(n, len(w)))
        deltas = ((b-a)[indices] * w[indices]).sum(1) / w[indices].sum(1)
        result[metric] = dict(without_minus_with_mm=float(np.sum((b-a)*w)/w.sum()),
                             ci95_mm=np.quantile(deltas, [.025, .975]).tolist(),
                             clip_count=len(w), bootstrap_repeats=n)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output_root
    require(not (output / "report.json").exists(), "Completed report already exists")
    torch.set_num_threads(1)
    audit = read(output / "run_manifest.json")
    steps = {label: audit["models"][label]["global_step"] for label in LABELS}
    matched_steps = len(set(steps.values())) == 1
    require(audit["evaluator_code"] == fair.fair_inference_code_fingerprint(), "Evaluator changed during inference")
    sources, run_dirs, summaries = {}, {}, {}
    for label in LABELS:
        ckpt = Path(audit["models"][label]["checkpoint"]["path"])
        require(sig(ckpt) == audit["models"][label]["checkpoint"], "Checkpoint changed")
        last = read(output / label / "last_batch.json")["results"]
        require(len(last) == 1, "Unexpected checkpoint count")
        p = Path(last[0]["metrics"])
        sources[label], run_dirs[label], summaries[label] = sig(p), p.parent, read(p)
        require(Path(summaries[label]["checkpoint"]).resolve() == ckpt.resolve(), "Wrong scored checkpoint")
        require(summaries[label]["config"]["config_sha256"] == audit["models"][label]["config"]["sha256"], "Wrong scored config")
        require(summaries[label]["selection"]["split"] == "common70", "Wrong infill split")
        require(summaries[label]["selection"]["subset_sha256"] == audit["selected"]["subset_sha256"], "Different gap masks")
    decoder = MANOEnDecoder(mano_assets_root=fair.MANO_ASSETS).eval()
    (output / "masks").mkdir(exist_ok=True)
    rows = []
    for row in audit["selected"]["sequences"]:
        seq = str(row["seq"])
        gt = fair.gt_joints_c0(row, decoder)
        target = fair.row_target_mask(row)
        points, observations = {}, {}
        inputs = {}
        for label in LABELS:
            directory = run_dirs[label]
            inputs[label] = load(directory / f"inputs/seq_{seq}/sample.pt")
            fair.audit_controlled_sample(inputs[label], row)
            prediction = load(directory / f"predictions/seed_1234/seq_{seq}/predict_output.pt")
            params, valid, frozen, observed = fair.prediction_params(prediction, inputs[label], row, "regression")
            require(torch.equal(frozen, target), "Target mask differs")
            points[label] = fair.params_to_joints(decoder, params, valid)
            observations[label] = observed
        require(torch.equal(observations[LABELS[0]], observations[LABELS[1]]), "Observation masks differ")
        for key in ("bbx_xys", "f_imgseq", "kp2d", "T_w2c_raw", "first_img", "xyzmap"):
            a, b = torch.as_tensor(inputs[LABELS[0]][key]), torch.as_tensor(inputs[LABELS[1]][key])
            require(a.shape == b.shape and torch.allclose(a.float(), b.float(), rtol=0, atol=0, equal_nan=True),
                    f"seq_{seq}: paired input differs: {key}")
        finite = {m: torch.isfinite(points[m]).all((-1,-2)) & torch.isfinite(gt).all((-1,-2)) for m in LABELS}
        common = finite[LABELS[0]] & finite[LABELS[1]]
        record = dict(seq=seq, original={}, matched={},
                      model_support_identical=torch.equal(target & finite[LABELS[0]], target & finite[LABELS[1]]))
        for field in ("original", "matched"):
            for label in LABELS:
                pred = points[label].clone()
                if field == "matched":
                    # Mask geometry rather than editing the requested population or gap boundaries.
                    pred[~common] = float("nan")
                record[field][label] = {scope: fair.score_one(pred, gt, fair.scope_mask(row, scope), observations[label], row)
                                        for scope in SCOPES}
        p = output / f"masks/seq_{seq}.npz"
        np.savez_compressed(p, target=target.numpy(), observed=observations[LABELS[0]].numpy(),
                            with_valid=(target & finite[LABELS[0]]).numpy(),
                            without_valid=(target & finite[LABELS[1]]).numpy(), common_valid=(target & common).numpy())
        record["mask"] = sig(p)
        rows.append(record)
    summary = {field: {m: {s: fair.aggregate([r[field][m][s] for r in rows]) for s in SCOPES} for m in LABELS}
               for field in ("original", "matched")}
    for label in LABELS:
        for metric in METRICS:
            actual = summary["original"][label]["primary_anchored"][metric]
            expected = summaries[label]["methods"]["regression"][summaries[label]["primary_scope"]][metric]
            require((actual is None and expected is None) or abs(actual-expected) < 1e-4, "Original fair score did not reproduce")
    result = dict(schema="consistency_common70_infill_missing_only_v2", step=next(iter(steps.values())) if matched_steps else None,
                  steps=steps, matched_steps=matched_steps,
                  config_confounded=audit.get("config_confounded", False),
                  selection_note=audit.get("selection_note", "Fixed matched-step pair"),
                  primary_method="regression", primary_aggregation="equal-gap macro", units="mm",
                  common70_population=70, target_clips=len(rows), target_gaps=64, target_hand_frames=1629,
                  original=summary["original"], matched=summary["matched"],
                  paired_clip_bootstrap=paired_bootstrap(rows),
                  bootstrap_caveat="Conditional on these two training runs; clip bootstrap is not training-seed uncertainty",
                  training_caveat=audit["caveat"], gt_protocol=audit["gt_protocol"],
                  manifest=sig(output / "run_manifest.json"), scoring_code=sig(Path(__file__)),
                  sources=sources, per_seq=rows,
                  supplementary_ddim={m: summaries[m]["methods"]["ddim"][summaries[m]["primary_scope"]] for m in LABELS})
    write(output / "report.json", result)
    title = (f"matched step {next(iter(steps.values())):,}" if matched_steps else
             f"EXPLORATORY unequal steps: with {steps[LABELS[0]]:,}, without {steps[LABELS[1]]:,}")
    if result["config_confounded"]:
        title = "EXPLORATORY cross-config MLP8 vs MLP4, " + title
    lines = [f"# Consistency comparison: common70 infill, {title}", "",
             result["selection_note"], "",
             "Primary: regression infill, scored only on frozen missing targets; equal-gap macro metrics.",
             "70 selected clips; 39 contain targets; 64 gaps / 1,629 requested hand frames.",
             "Existing invisible-filled GT protocol, NOT official-v7 reconstruction GT.", "",
             "| Model | MPJPE | PA-MPJPE | Wrist | Boundary velocity | Valid gaps | Valid frames |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label in LABELS:
        x = summary["matched"][label]["primary_anchored"]
        values = ["—" if x[k] is None else f"{x[k]:.4f}" for k in METRICS]
        lines.append(f"| {label} | " + " | ".join(values) + f" | {x['valid_gaps']}/{x['requested_gaps']} | {x['valid_hand_frames']}/{x['requested_hand_frames']} |")
    x, y = [summary["matched"][m]["primary_anchored"] for m in LABELS]
    lines += ["", "Without minus with (positive favors the with-consistency MODEL; attribution depends on confounds):"]
    for k in METRICS:
        if x[k] is not None and y[k] is not None:
            lines.append(f"- {k}: {y[k]-x[k]:+.4f} mm")
    lines += ["", "Paired-clip bootstrap intervals (conditional on these runs, not training-seed uncertainty):"]
    for k, value in result["paired_clip_bootstrap"].items():
        if value is not None:
            lo, hi = value["ci95_mm"]
            lines.append(f"- {k}: 95% interval [{lo:.4f}, {hi:.4f}] mm")
    lines += ["", "All-target coverage (including no-anchor gaps):"]
    for label in LABELS:
        a = summary["matched"][label]["all_targets"]
        lines.append(f"- {label}: {a['valid_hand_frames']}/{a['requested_hand_frames']} hand frames; "
                     f"frame-weighted MPJPE={a['mpjpe_abs_mm']}, PA={a['pa_mpjpe_mm']}, wrist={a['wrist_l2_mm']} mm; "
                     f"boundary diagnostic uses {a['boundary_pairs']} pairs (displacement, not mm/s)")
    lines += ["", "Matched masks and original support scores are both saved. No reconstruction W/WA was evaluated.",
              "DDIM-2/seed1234 is retained only as a supplementary result from the unchanged evaluator; not used to select the primary outcome.",
              audit["caveat"],
              ("Cross-config comparison cannot isolate the effect of consistency; this does not ablate the world branch itself."
               if result["config_confounded"] else
               "Interpretation is limited to consistency helping/hurting infill; this does not ablate the world branch itself.")]
    (output / "summary.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
