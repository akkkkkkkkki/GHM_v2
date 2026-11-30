#!/usr/bin/env python3
"""Summarize all-K diversity, mean error, DTW-selected error and oracle minima."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean

METRICS = {
    "trajectory_dtw_mm": ("trajectory", "aggregate", "trajectory_dtw_mm"),
    "trajectory_relative_dtw_mm": ("trajectory", "aggregate", "trajectory_relative_dtw_mm"),
    "mpjpe_mm": ("pose", "aggregate", "mpjpe_mm"),
    "mpjpe_ra_mm": ("pose", "aggregate", "mpjpe_ra_mm"),
    "pa_mpjpe_frame_mm": ("pose", "aggregate", "pa_mpjpe_frame_mm"),
    "pa_mpjpe_global_mm": ("pose", "aggregate", "pa_mpjpe_global_mm"),
    "pa_mpjpe_first_frame_mm": ("pose", "aggregate", "pa_mpjpe_first_frame_mm"),
    "object_min_distance_error_mm": ("trajectory", "aggregate", "object_min_distance_error_mm"),
    "acceleration_error_mps2": ("acceleration_error", "acceleration_error_mps2", "mean"),
}
DIVERSITY = ["trajectory_mean_mm", "joint_global_mean_mm", "pose_root_relative_mean_mm", "global_orient_mean_deg"]
GO_SELECTED = "contact_aligned_go_deg_at_dtw_best"
GO_MEAN = "contact_aligned_go_deg_mean_k"


def numeric(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def metric_value(rollout, path):
    value = rollout
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return float(value) if numeric(value) else None


def condition_rows(report, records, seeds):
    expected_ids = {f"seed_{seed}" for seed in seeds}
    k = len(expected_ids)
    if k < 2 or k != len(seeds):
        raise ValueError("Need distinct seeds and K >= 2")
    record_by_id = {r["condition_id"]: r for r in records}
    methods = {c["method"] for c in report["conditions"]}
    expected = Counter((m, cid) for m in methods for cid in record_by_id)
    actual = Counter((c["method"], c["condition_id"]) for c in report["conditions"])
    if not methods or expected != actual:
        raise ValueError("Report methods must cover exactly the selected actions once")
    rows = []
    for condition in report["conditions"]:
        rollouts = condition["rollouts"]
        if len(rollouts) != k or {r["rollout_id"] for r in rollouts} != expected_ids:
            raise ValueError(f"Missing/duplicate seeds: {condition['method']} {condition['condition_id']}")
        diversity = condition["diversity"]
        if not diversity.get("available") or diversity["pair_count"] != k * (k - 1) // 2:
            raise ValueError("Expected diversity over every unordered pair of all K rollouts")
        for key in DIVERSITY:
            if diversity.get(key, {}).get("count") != k * (k - 1) // 2:
                raise ValueError(f"Incomplete pair support for {key}: {condition['condition_id']}")
        best = condition["best_rollout"]
        if best.get("selection_metric") != "trajectory_dtw_mm" or best["rollout_id"] not in expected_ids:
            raise ValueError("Expected a single DTW-selected rollout from the K candidates")
        record = record_by_id[condition["condition_id"]]
        row = {"method": condition["method"], "condition_id": condition["condition_id"],
               "source_video_group": record["source_video_group"],
               "ours_val": record.get("genhand_source_split") == "val" and record.get("genhand_train_video_overlap") is False,
               "k": k, "pair_count": diversity["pair_count"], "dtw_selected_rollout": best["rollout_id"]}
        for key in DIVERSITY:
            row[f"diversity_{key}"] = diversity[key]["mean"]
        row[GO_SELECTED] = metric_value(best, ("closest_object_global_orient", "aggregate", "mean_deg"))
        go_values = [metric_value(r, ("closest_object_global_orient", "aggregate", "mean_deg")) for r in rollouts]
        row['contact_aligned_go_valid_k'] = sum(v is not None for v in go_values)
        row[GO_MEAN] = mean(go_values) if all(v is not None for v in go_values) else None
        for metric, path in METRICS.items():
            values = [(r["rollout_id"], metric_value(r, path)) for r in rollouts]
            valid = [(rid, val) for rid, val in values if val is not None]
            # No mean/best on a smaller K when a sample lacks this metric.
            complete = len(valid) == k
            winner = min(valid, key=lambda pair: (pair[1], int(pair[0].split("_")[-1]))) if complete else (None, None)
            row[f"{metric}_valid_k"] = len(valid)
            row[f"{metric}_mean_k"] = mean(v for _, v in valid) if complete else None
            row[f"{metric}_at_dtw_best"] = metric_value(best, path) if complete else None
            row[f"{metric}_oracle_min_k"] = winner[1]
            row[f"{metric}_oracle_rollout"] = winner[0]
        rows.append(row)
    return rows


def format_value(value):
    return "—" if value is None else f"{value:.3f}"


def aggregate(rows):
    output = {}
    for group in ("all", "ours_val"):
        output[group] = {}
        for method in sorted({r["method"] for r in rows}):
            selected = [r for r in rows if r["method"] == method and (group == "all" or r["ours_val"])]
            keys = [f"diversity_{key}" for key in DIVERSITY]
            keys.append(GO_SELECTED)
            keys.append(GO_MEAN)
            keys += [f"{metric}_{stat}" for metric in METRICS for stat in ("mean_k", "at_dtw_best", "oracle_min_k")]
            values = {}
            for key in keys:
                valid = [r[key] for r in selected if numeric(r[key])]
                values[key] = {"mean": mean(valid) if valid else None, "count": len(valid)}
            output[group][method] = {"condition_count": len(selected), "metrics": values}
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--run-config", type=Path, help="Record the actual checkpoint and sampling configuration in the summary.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = p.parse_args()
    run_config = json.loads(args.run_config.read_text()) if args.run_config else None
    report = json.loads(args.report.read_text())
    records = json.loads(args.selection.read_text())["records"]
    rows = condition_rows(report, records, args.seeds)
    summary = aggregate(rows)
    k = len(args.seeds)
    notes = [
        f"K={k}, seeds={args.seeds}; right hand, full actions in C0, 120 normalized-progress frames.",
        "Diversity is the within-condition mean over all K(K-1)/2 unordered rollout pairs, then an equal-action mean. No accuracy-based filtering.",
        "Wrist/global-joint/root-relative distances are in mm; global orientation distance is in degrees. Larger diversity is not automatically better quality.",
        "Root-relative diversity subtracts each frame's own wrist, retains hand rotation, and follows the existing 21-joint metric (including the zero wrist term); it is not finger-only diversity.",
        "Mean K is the average error over all samples. At DTW best selects one rollout per action by minimum absolute trajectory DTW and uses that same rollout for every metric.",
        "Contact-aligned GO is a prediction-versus-GT orientation error (degrees, lower is better), distinct from orientation diversity. It uses the report's contact-centered window (20 frames in this run). Mean K is reported only when GO is available for all K rollouts of an action; otherwise it is unavailable. At DTW best uses the previously selected sample, not a GO-specific oracle winner.",
        "Oracle min K separately minimizes each metric per action. Different columns can use different samples; this is a GT-assisted bound, not one deployable prediction. All listed error metrics are lower-is-better.",
        "An action contributes to an error metric only if all K values are finite. N reports supported actions, not rollouts. Missing support is never silently treated as zero.",
        "Ours +/- wrist use the same checkpoint, CFG=1, DDIM=5. The wrist branch observes future GT 2D wrist; the no-wrist branch uses generation mode. Both retain the existing other conditions.",
        "LatentAct uses stochastic codebook sampling, released contacts and chunk-start RGB; raw 30-frame chunks are concatenated without blending. Its inputs differ from both Ours branches.",
        "LatentAct seeds restart independently for each action, with all chunks sampled together. Identical decoded outcomes remain in K and contribute zero pair distances.",
        "all is the existing action-holdout population; ours_val is the official-validation-video subset. No action is selected by its prediction quality.",
    ]
    if run_config:
        notes.insert(0, f"Ours checkpoint: {run_config['checkpoint']}. The 350k base manifest fixes the action set and GT only; all Ours samples are generated anew with this selected checkpoint.")
        if run_config.get('mdm'):
            mdm = run_config['mdm']
            notes.insert(1, f"MDM checkpoint: {mdm['checkpoint']}; CFG={mdm['cfg']}, {mdm['sampler']}, {mdm['device']}; conditions: {mdm['conditioning']}. Existing Ours/LatentAct predictions are reused. MDM seeds 0–4 are newly sampled; the previous single seed 1234 is excluded.")
    lines = [f"# Generation diversity and best-of-{k}", "", *[f"- {note}" for note in notes], ""]
    for group, methods in summary.items():
        lines += [f"## {group}", "", "| Method | N | Wrist diversity mm | Global joint diversity mm | Root-relative diversity mm | Orientation diversity deg |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for method, data in methods.items():
            vals = [format_value(data["metrics"][f"diversity_{key}"]["mean"]) for key in DIVERSITY]
            lines.append(f"| {method} | {data['condition_count']} | " + " | ".join(vals) + " |")
        lines += ["", "| Method | N (all K GO valid) | Contact-aligned GO mean K (deg) ↓ | N (selected GO valid) | GO at DTW best (deg) ↓ |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for method, data in methods.items():
            go = data["metrics"][GO_SELECTED]
            go_mean = data["metrics"][GO_MEAN]
            lines.append(f"| {method} | {go_mean['count']} | {format_value(go_mean['mean'])} | {go['count']} | {format_value(go['mean'])} |")
        lines += ["", "| Metric | Method | N (all K valid) | Mean K | At DTW best | Oracle min K |", "| --- | --- | ---: | ---: | ---: | ---: |"]
        for metric in METRICS:
            for method, data in methods.items():
                vals = [format_value(data["metrics"][f"{metric}_{stat}"]["mean"]) for stat in ("mean_k", "at_dtw_best", "oracle_min_k")]
                n = data["metrics"][f"{metric}_mean_k"]["count"]
                lines.append(f"| {metric} | {method} | {n} | " + " | ".join(vals) + " |")
        lines.append("")
    if report.get("warnings"):
        lines += ["## Evaluator warnings", "", *[f"- {warning}" for warning in report["warnings"]], ""]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (args.output_dir / "diversity_bestof.json").write_text(json.dumps({"notes": notes, "run_config": run_config, "summary": summary}, indent=2, allow_nan=False) + "\n")
    with (args.output_dir / "diversity_bestof_per_condition.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.output_dir / "summary.md")


if __name__ == "__main__":
    main()
