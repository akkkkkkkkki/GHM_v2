from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


REPORT_MASKS = (
    "anchored_short_1_15",
    "anchored_medium_16_30",
    "anchored_long_31_60",
    "anchored_le15",
    "anchored_le30",
    "anchored_le60",
    "anchored_anchor_all",
)

FRAME_WEIGHTED = (
    "mpjpe_abs_mm",
    "wrist_l2_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
)
ALIGNED_WEIGHTED = (
    "c0_w_mpjpe_mm",
    "c0_wa_mpjpe_mm",
    "c0_w_se3_mpjpe_mm",
    "c0_wa_se3_mpjpe_mm",
)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def weighted_value(
    rows: list[dict[str, Any]],
    value_key: str,
    weight_key: str,
) -> float | None:
    pairs = [
        (float(row[value_key]), int(row[weight_key]))
        for row in rows
        if row.get(value_key) is not None and int(row.get(weight_key, 0)) > 0
    ]
    denominator = sum(weight for _, weight in pairs)
    if denominator == 0:
        return None
    return sum(value * weight for value, weight in pairs) / denominator


def merge_mask_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [int(length) for row in rows for length in row.get("segment_lengths", [])]
    merged: dict[str, Any] = {
        "hand_frames": sum(int(row.get("hand_frames", 0)) for row in rows),
        "evaluable_hand_frames": sum(
            int(row.get("evaluable_hand_frames", 0)) for row in rows
        ),
        "segments": len(lengths),
        "segment_lengths": lengths,
        "aligned_evaluable_hand_frames": sum(
            int(row.get("aligned_evaluable_hand_frames", 0)) for row in rows
        ),
        "rte_evaluable_hand_frames": sum(
            int(row.get("rte_evaluable_hand_frames", 0)) for row in rows
        ),
        "aligned_segments": sum(int(row.get("aligned_segments", 0)) for row in rows),
        "rte_segments": sum(int(row.get("rte_segments", 0)) for row in rows),
        "translation_evaluable_hand_frames": sum(
            int(row.get("translation_evaluable_hand_frames", 0)) for row in rows
        ),
    }
    for key in FRAME_WEIGHTED:
        merged[key] = weighted_value(rows, key, "evaluable_hand_frames")
    for key in ALIGNED_WEIGHTED:
        merged[key] = weighted_value(rows, key, "aligned_evaluable_hand_frames")
    merged["c0_rte_percent"] = weighted_value(
        rows, "c0_rte_percent", "rte_evaluable_hand_frames"
    )
    merged["transl_l2_mm"] = weighted_value(
        rows, "transl_l2_mm", "translation_evaluable_hand_frames"
    )
    return merged


def merge_validation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "hand_frames": sum(int(row.get("hand_frames", 0)) for row in rows),
        "mpjpe_root_relative_mm": weighted_value(
            rows, "mpjpe_root_relative_mm", "hand_frames"
        ),
        "pa_mpjpe_mm": weighted_value(rows, "pa_mpjpe_mm", "hand_frames"),
    }


def merge_reports(
    reports: list[dict[str, Any]],
    *,
    sources: list[Path],
) -> dict[str, Any]:
    if not reports:
        raise ValueError("At least one metric report is required")
    paper_pa = float(reports[0].get("paper_pa_mpjpe_mm", 6.22))
    by_seq: dict[str, list[dict[str, Any]]] = {}
    for report in reports:
        for row in report.get("per_sequence", []):
            by_seq.setdefault(str(row["seq"]), []).append(row)

    per_sequence: list[dict[str, Any]] = []
    for seq in sorted(by_seq, key=int):
        rows = by_seq[seq]
        first = rows[0]
        merged_masks = {
            mask: merge_mask_rows(
                [row["masks"][mask] for row in rows if mask in row.get("masks", {})]
            )
            for mask in REPORT_MASKS
        }
        validation_by_component = [
            row["packaged_gt_validation"]
            for row in rows
            if isinstance(row.get("packaged_gt_validation"), dict)
        ]
        per_sequence.append(
            {
                "seq": seq,
                "sequence_id": first.get("sequence_id"),
                "gt_sample_path": first.get("gt_sample_path"),
                "gt_geometry_schema": first.get("gt_geometry_schema"),
                "pose_max_abs_diff_vs_packaged_gt": max(
                    (
                        float(row["pose_max_abs_diff_vs_packaged_gt"])
                        for row in rows
                        if row.get("pose_max_abs_diff_vs_packaged_gt") is not None
                    ),
                    default=None,
                ),
                "packaged_gt_validation": (
                    validation_by_component[0]
                    if validation_by_component
                    else {
                        "hand_frames": 0,
                        "mpjpe_root_relative_mm": None,
                        "pa_mpjpe_mm": None,
                    }
                ),
                "masks": merged_masks,
            }
        )

    aggregate: dict[str, dict[str, Any]] = {}
    for mask in REPORT_MASKS:
        merged = merge_mask_rows([row["masks"][mask] for row in per_sequence])
        lengths = merged.pop("segment_lengths")
        pa = merged.get("pa_mpjpe_mm")
        merged.update(
            {
                "segment_length_min": min(lengths) if lengths else None,
                "segment_length_median": (
                    float(statistics.median(lengths)) if lengths else None
                ),
                "segment_length_max": max(lengths) if lengths else None,
                "abs_delta_from_paper_pa_mm": (
                    abs(float(pa) - paper_pa) if pa is not None else None
                ),
            }
        )
        aggregate[mask] = merged

    validation_by_seq = [
        row["packaged_gt_validation"]
        for row in per_sequence
        if isinstance(row.get("packaged_gt_validation"), dict)
    ]
    schemas = sorted(
        {
            str(row["gt_geometry_schema"])
            for row in per_sequence
            if row.get("gt_geometry_schema") is not None
        }
    )
    ranked = sorted(
        (
            {"mask": mask, **values}
            for mask, values in aggregate.items()
            if values.get("pa_mpjpe_mm") is not None
        ),
        key=lambda row: (
            float(row["abs_delta_from_paper_pa_mm"]),
            -int(row["hand_frames"]),
        ),
    )
    return {
        "run_root": "derived_disjoint_scope_merge",
        "processed_root": reports[0].get("processed_root"),
        "gt_h5_root": reports[0].get("gt_h5_root"),
        "gt_geometry_schemas": schemas,
        "paper_pa_mpjpe_mm": paper_pa,
        "evaluation_profile": "derived_disjoint_scope_merge",
        "derived_from": [str(path.resolve()) for path in sources],
        "motion_metric_protocol": reports[0].get("motion_metric_protocol"),
        "sequence_count": len(per_sequence),
        "seqs": [row["seq"] for row in per_sequence],
        "raw_pose_max_abs_diff_vs_packaged_gt": max(
            (
                float(row["pose_max_abs_diff_vs_packaged_gt"])
                for row in per_sequence
                if row.get("pose_max_abs_diff_vs_packaged_gt") is not None
            ),
            default=None,
        ),
        "packaged_gt_validation": merge_validation(validation_by_seq),
        "aggregate": aggregate,
        "ranked_by_numeric_pa_closeness_only": ranked,
        "per_sequence": per_sequence,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge metrics from disjoint HOT3D absolute-anchor scopes."
    )
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    reports = [load_json(path) for path in args.input]
    payload = merge_reports(reports, sources=args.input)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(args.out_json)


if __name__ == "__main__":
    main()
