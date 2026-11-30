from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROWS = (
    ("1–15", "anchored_short_1_15", "disjoint"),
    ("16–30", "anchored_medium_16_30", "disjoint"),
    ("31–60", "anchored_long_31_60", "disjoint"),
    (">60", "anchored_over_60", "disjoint"),
    ("≤15", "anchored_le15", "cumulative"),
    ("≤30", "anchored_le30", "cumulative"),
    ("≤60", "anchored_le60", "cumulative"),
)
TOTAL_ROWS = (("All selected gaps", "anchored_anchor_all", "total"),)
ANCHOR_ROWS = (
    ("Two-sided", "anchored_anchor_two_sided", "anchor"),
    ("Left-only", "anchored_anchor_left_only", "anchor"),
    ("Right-only", "anchored_anchor_right_only", "anchor"),
)
DISPLAY_ROWS = TOTAL_ROWS + ROWS
REPORT_ROWS = DISPLAY_ROWS + ANCHOR_ROWS
METRICS = (
    ("Abs MPJPE (mm)", "mpjpe_abs_mm"),
    ("Root-relative MPJPE (mm)", "mpjpe_root_relative_mm"),
    ("PA-MPJPE (mm)", "pa_mpjpe_mm"),
    ("Wrist L2 (mm)", "wrist_l2_mm"),
    ("C0-W-MPJPE (mm)", "c0_w_mpjpe_mm"),
    ("C0-WA-MPJPE (mm)", "c0_wa_mpjpe_mm"),
    ("C0-W-SE3-MPJPE (mm)", "c0_w_se3_mpjpe_mm"),
    ("C0-WA-SE3-MPJPE (mm)", "c0_wa_se3_mpjpe_mm"),
    ("C0-RTE (%)", "c0_rte_percent"),
)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def metric_row(report: dict[str, Any], key: str) -> dict[str, Any]:
    source = report.get("aggregate", {}).get(key, {})
    return {
        "selected_hand_frames": int(source.get("hand_frames", 0)),
        "evaluable_hand_frames": int(source.get("evaluable_hand_frames", 0)),
        "rte_evaluable_hand_frames": int(
            source.get("rte_evaluable_hand_frames", 0)
        ),
        **{
            metric_key: optional_float(source.get(metric_key))
            for _, metric_key in METRICS
        },
    }


def fmt(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a same-gap Ours-vs-HaWoR HOT3D infill metric table."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--hawor", type=Path, required=True)
    parser.add_argument("--ours-checkpoint", required=True)
    parser.add_argument(
        "--ours-label",
        default="Ours C0 rollout (no post)",
        help="Method label used for the Ours rows in the Markdown and JSON.",
    )
    parser.add_argument(
        "--ours-context",
        default="nearest earlier visible anchor; no endpoint correction",
    )
    parser.add_argument("--hawor-checkpoint", required=True)
    parser.add_argument("--hawor-infiller-weight", required=True)
    parser.add_argument(
        "--hawor-label",
        default="HaWoR official infiller",
        help="Method label used for the HaWoR rows in the Markdown and JSON.",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    ours = load_json(args.ours)
    hawor = load_json(args.hawor)
    ours_gt = ours.get("gt_h5_root")
    hawor_gt = hawor.get("gt_h5_root")
    if ours_gt != hawor_gt:
        raise ValueError(
            f"Ours and HaWoR reports use different GT roots: {ours_gt!r} vs {hawor_gt!r}"
        )

    has_anchor_breakdown = all(
        key in ours.get("aggregate", {}) and key in hawor.get("aggregate", {})
        for _, key, _ in ANCHOR_ROWS
    )
    methods = {
        args.ours_label: {
            key: metric_row(ours, key) for _, key, _ in REPORT_ROWS
        },
        args.hawor_label: {
            key: metric_row(hawor, key) for _, key, _ in REPORT_ROWS
        },
    }
    payload = {
        "protocol": {
            "selection": "same complete finite gaps for both methods",
            "hand": manifest.get("protocol", {}).get("hand", "both"),
            "gt_root": ours_gt,
            "metric_protocol": ours.get("motion_metric_protocol"),
            "ours_context": args.ours_context,
            "hawor_context": "official 120-frame maximum-coverage infiller window",
        },
        "manifest": str(args.manifest),
        "source_manifest": manifest.get("source"),
        "sequence_count": int(manifest.get("sequence_count", 0)),
        "segments": int(manifest.get("selected_segments", 0)),
        "hand_frames": int(manifest.get("selected_frames", 0)),
        "excluded_gap_reasons": manifest.get("skip_reasons", {}),
        "checkpoints": {
            "ours": args.ours_checkpoint,
            "hawor_image_regressor": args.hawor_checkpoint,
            "hawor_infiller": args.hawor_infiller_weight,
        },
        "source_reports": {"ours": str(args.ours), "hawor": str(args.hawor)},
        "methods": methods,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# HOT3D C0 Infill — Ours vs HaWoR",
        "",
        "Both methods are scored on the exact same complete missing gaps against "
        "the same HOT3D GT. All alignments are fitted independently per gap.",
        "",
        f"- Common sequences: {payload['sequence_count']}",
        f"- Common gaps: {payload['segments']}",
        f"- Common hand-frames: {payload['hand_frames']}",
        "- Excluded gaps: "
        + (
            ", ".join(
                f"{name}={count}"
                for name, count in payload["excluded_gap_reasons"].items()
            )
            or "none"
        ),
        f"- Ours checkpoint: `{args.ours_checkpoint}`",
        f"- HaWoR image checkpoint: `{args.hawor_checkpoint}`",
        f"- HaWoR infiller: `{args.hawor_infiller_weight}`",
        f"- GT root: `{ours_gt}`",
        "",
        "## Accuracy",
        "",
        "| Range | Method | Frames | Abs (mm) | RA (mm) | PA (mm) | Wrist (mm) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, key, _row_type in DISPLAY_ROWS:
        for method_name, method in methods.items():
            row = method[key]
            lines.append(
                f"| {label} | {method_name} | "
                f"{row['evaluable_hand_frames']} | "
                f"{fmt(row['mpjpe_abs_mm'])} | "
                f"{fmt(row['mpjpe_root_relative_mm'])} | "
                f"{fmt(row['pa_mpjpe_mm'])} | {fmt(row['wrist_l2_mm'])} |"
            )
    lines.extend(
        [
            "",
            "## Gap-level trajectory alignment",
            "",
            "| Range | Method | C0-W-MPJPE (mm) | C0-WA-MPJPE (mm) | C0-W-SE3-MPJPE (mm) | C0-WA-SE3-MPJPE (mm) | C0-RTE (%) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key, _row_type in DISPLAY_ROWS:
        for method_name, method in methods.items():
            row = method[key]
            lines.append(
                f"| {label} | {method_name} | "
                f"{fmt(row['c0_w_mpjpe_mm'])} | "
                f"{fmt(row['c0_wa_mpjpe_mm'])} | "
                f"{fmt(row['c0_w_se3_mpjpe_mm'])} | "
                f"{fmt(row['c0_wa_se3_mpjpe_mm'])} | "
                f"{fmt(row['c0_rte_percent'])} |"
            )
    if has_anchor_breakdown:
        lines.extend(
            [
                "",
                "## By temporal-anchor availability",
                "",
                "These are the three disjoint temporal-anchor groups.",
                "",
                "| Anchor group | Method | Frames | Abs (mm) | RA (mm) | PA (mm) | Wrist (mm) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for label, key, _row_type in ANCHOR_ROWS:
            for method_name, method in methods.items():
                row = method[key]
                lines.append(
                    f"| {label} | {method_name} | "
                    f"{row['evaluable_hand_frames']} | "
                    f"{fmt(row['mpjpe_abs_mm'])} | "
                    f"{fmt(row['mpjpe_root_relative_mm'])} | "
                    f"{fmt(row['pa_mpjpe_mm'])} | "
                    f"{fmt(row['wrist_l2_mm'])} |"
                )
        lines.extend(
            [
                "",
                "| Anchor group | Method | C0-W (mm) | C0-WA (mm) | C0-W-SE3 (mm) | C0-WA-SE3 (mm) | C0-RTE (%) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for label, key, _row_type in ANCHOR_ROWS:
            for method_name, method in methods.items():
                row = method[key]
                lines.append(
                    f"| {label} | {method_name} | "
                    f"{fmt(row['c0_w_mpjpe_mm'])} | "
                    f"{fmt(row['c0_wa_mpjpe_mm'])} | "
                    f"{fmt(row['c0_w_se3_mpjpe_mm'])} | "
                    f"{fmt(row['c0_wa_se3_mpjpe_mm'])} | "
                    f"{fmt(row['c0_rte_percent'])} |"
                )
    lines.extend(
        [
            "",
            "PA uses one Sim(3) per frame. C0-W/WA use Sim(3), fitted on the first "
            "two frames or the full gap. C0-W/WA-SE3 use the same scopes with scale "
            "fixed to 1. C0-RTE uses "
            "one fixed-scale rigid wrist-trajectory alignment per gap.",
            "HaWoR is allowed its official bidirectional 120-frame context, while "
            f"Ours uses {args.ours_context}; this table compares "
            "the complete methods rather than equalizing their context mechanisms.",
            "",
        ]
    )
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(args.out_md)


if __name__ == "__main__":
    main()
