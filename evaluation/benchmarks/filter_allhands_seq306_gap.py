#!/usr/bin/env python3
"""Derive all-hand reports excluding only seq_306 right [126, 133)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


EXCLUDED_SEQ = "306"
EXCLUDED_START = 126
EXCLUDED_END = 133
EXCLUDED_SIDE = 1
FILTERED_SCOPES = (
    "primary_anchored",
    "all_targets",
    "left",
    "right",
    "two_sided",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--hawor", type=Path, required=True)
    parser.add_argument("--hmp", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--hmp-prediction-dir", type=Path, required=True)
    parser.add_argument("--full-prediction-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def exclusion() -> dict[str, Any]:
    return {
        "seq": EXCLUDED_SEQ,
        "side": "right",
        "side_index": EXCLUDED_SIDE,
        "start": EXCLUDED_START,
        "end_exclusive": EXCLUDED_END,
        "reason": "user-requested exclusion of catastrophic Dyn-HaMR full gap",
        "applied_to_every_method": True,
    }


def update_selection(report: dict[str, Any]) -> None:
    selection = report.get("selection", {})
    if "selected_segments" in selection:
        selection["selected_segments"] = int(selection["selected_segments"]) - 1
    if "selected_frames" in selection:
        selection["selected_frames"] = int(selection["selected_frames"]) - (
            EXCLUDED_END - EXCLUDED_START
        )
    report["exclusion"] = exclusion()


def score_for_record(
    record: dict[str, Any], method: str, scope: str, empty: dict[str, Any]
) -> dict[str, Any]:
    scores = record["methods"][method]
    if str(record["seq"]) != EXCLUDED_SEQ:
        return scores[scope]
    if scope in ("primary_anchored", "all_targets", "two_sided"):
        # seq_306 has exactly two requested gaps: the retained left gap and the
        # excluded right gap.  Its left scope is therefore the exact retained
        # contribution for both combined scopes.
        return scores["left"]
    if scope == "right":
        return empty
    return scores[scope]


def filter_ours(raw: dict[str, Any]) -> dict[str, Any]:
    from script.eval_metrics import eval_hot3d_ckpt_infill_fair as fair

    result = copy.deepcopy(raw)
    empty = fair.aggregate([])
    first = list(raw["first_seed_per_sequence"].values())
    for method in ("regression", "interpolation"):
        for scope in FILTERED_SCOPES:
            result["methods"][method][scope] = fair.aggregate(
                [score_for_record(row, method, scope, empty) for row in first]
            )

    per_seed_scopes: dict[str, dict[str, dict[str, Any]]] = {}
    for seed, seed_report in raw["ddim_seeds"].items():
        per_seed_scopes[seed] = {}
        for scope in FILTERED_SCOPES:
            aggregate = fair.aggregate(
                [
                    score_for_record(row, "ddim", scope, empty)
                    for row in seed_report["per_sequence"]
                ]
            )
            result["ddim_seeds"][seed]["scopes"][scope] = aggregate
            per_seed_scopes[seed][scope] = aggregate

    for scope in FILTERED_SCOPES:
        rows = [per_seed_scopes[str(seed)][scope] for seed in raw["seeds"]]
        summary = dict(rows[0])
        for metric in (*fair.METRIC_WEIGHTS, "prediction_coverage"):
            values = [
                float(row[metric])
                for row in rows
                if row.get(metric) is not None
                and math.isfinite(float(row[metric]))
            ]
            summary[metric] = statistics.fmean(values) if values else None
            summary[f"{metric}_seed_std"] = (
                statistics.pstdev(values)
                if len(values) > 1
                else 0.0
                if values
                else None
            )
        result["methods"]["ddim"][scope] = summary
    update_selection(result)
    return result


def filter_hawor(raw: dict[str, Any]) -> dict[str, Any]:
    from script.eval_metrics import eval_hot3d_ckpt_infill_fair as fair

    result = copy.deepcopy(raw)
    empty = fair.aggregate([])
    for scope in FILTERED_SCOPES:
        rows = []
        for record in raw["per_sequence"]:
            scores = record["scopes"]
            if str(record["seq"]) != EXCLUDED_SEQ:
                rows.append(scores[scope])
            elif scope in ("primary_anchored", "all_targets", "two_sided"):
                rows.append(scores["left"])
            elif scope == "right":
                rows.append(empty)
            else:
                rows.append(scores[scope])
        result["scopes"][scope] = fair.aggregate(rows)
    # The released infiller completed both seq_306 gaps in the source report.
    result["completed_segments"] = int(result["completed_segments"]) - 1
    update_selection(result)
    return result


def filtered_scope_mask(row: dict[str, Any], scope: str):
    from script.eval_metrics import eval_hot3d_ckpt_infill_fair as fair

    mask = filtered_scope_mask.original(row, scope).clone()
    if str(row["seq"]) == EXCLUDED_SEQ:
        mask[EXCLUDED_START:EXCLUDED_END, EXCLUDED_SIDE] = False
    return mask


def run_dyn_scorers(args: argparse.Namespace, output: Path) -> tuple[Path, Path]:
    from script.eval_metrics import eval_hot3d_ckpt_infill_fair as fair
    from script.eval_metrics import score_dynhamr_full_infill as full_score
    from script.eval_metrics import score_dynhamr_hmp_infill as hmp_score

    filtered_scope_mask.original = fair.scope_mask
    fair.scope_mask = filtered_scope_mask
    hmp_output = output / "hmp"
    full_output = output / "full"

    saved_argv = sys.argv
    try:
        sys.argv = [
            "score_dynhamr_hmp_infill.py",
            "--manifest",
            str(args.manifest),
            "--prediction-dir",
            str(args.hmp_prediction_dir),
            "--output-dir",
            str(hmp_output),
        ]
        hmp_score.main()
        hmp_path = hmp_output / "metrics.json"
        hmp_report = read_json(hmp_path)
        update_selection(hmp_report)
        hmp_path.write_text(
            json.dumps(hmp_report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        sys.argv = [
            "score_dynhamr_full_infill.py",
            "--manifest",
            str(args.manifest),
            "--prediction-dir",
            str(args.full_prediction_dir),
            "--output-dir",
            str(full_output),
            "--hmp-metrics",
            str(hmp_path),
        ]
        full_score.main()
        full_path = full_output / "metrics.json"
        full_report = read_json(full_path)
        if "full_two_sided_gap_mpjpe" in full_report:
            rows = full_report["full_two_sided_gap_mpjpe"]
            full_report["full_two_sided_gap_mpjpe"] = [
                row
                for row in rows
                if not (
                    str(row.get("seq")) == EXCLUDED_SEQ
                    and int(row.get("start", -1)) == EXCLUDED_START
                    and int(row.get("end_exclusive", -1)) == EXCLUDED_END
                )
            ]
            if len(full_report["full_two_sided_gap_mpjpe"]) != len(rows) - 1:
                raise RuntimeError("Expected to remove exactly one full per-gap record")
        update_selection(full_report)
        full_path.write_text(
            json.dumps(full_report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    finally:
        sys.argv = saved_argv
        fair.scope_mask = filtered_scope_mask.original
    return hmp_path, full_path


def write_report(path: Path, report: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def main() -> None:
    args = parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    ours_path = write_report(output / "ours/metrics.json", filter_ours(read_json(args.ours)))
    hawor_path = write_report(
        output / "hawor/metrics.json", filter_hawor(read_json(args.hawor))
    )
    hmp_path, full_path = run_dyn_scorers(args, output)
    sources = {
        "ours": str(ours_path),
        "hawor": str(hawor_path),
        "hmp": str(hmp_path),
        "full": str(full_path),
    }
    (output / "filtered_metrics.json").write_text(
        json.dumps(
            {"exclusion": exclusion(), "metrics": sources},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(sources, indent=2))


if __name__ == "__main__":
    main()
