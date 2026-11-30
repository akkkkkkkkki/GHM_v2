from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.make_hot3d_c0_infill_report import (  # noqa: E402
    format_number,
    render_report,
)


BASE_DESCRIPTION = (
    "Regression predictions are used on visible frames. Selected invisible "
    "hand-frames are reconstructed from the checkpoint's decoded C0 motion "
    "representation using the nearest earlier YOLO-valid regression anchor. "
    "Representation-specific motion is rolled forward, or backward for leading "
    "gaps, without right-endpoint or post correction."
)
METHOD_DESCRIPTION = (
    "Regression predictions are used on visible frames. For each selected "
    "two-sided missing gap, the checkpoint's decoded C0 motion is reconstructed "
    "forward from the visible left anchor and backward from the visible right "
    "anchor using its representation-specific rollout. Translation trajectories "
    "are blended with smoothstep weights; root orientations use SO(3) geodesic "
    "interpolation. One-sided gaps retain the source no-post rollout. No "
    "ground-truth endpoint is used."
)
ANCHOR_ROWS = (
    ("All", "anchored_anchor_all", None),
    ("Two-sided", "anchored_anchor_two_sided", "two_sided"),
    ("Left-only", "anchored_anchor_left_only", "left_only"),
    ("Right-only", "anchored_anchor_right_only", "right_only"),
)


def format_coverage(evaluable: int, selected: int) -> str:
    return "—" if selected == 0 else f"{100.0 * evaluable / selected:.1f}%"


def render_anchor_breakdown(
    metrics: dict[str, Any],
    comparison: dict[str, Any],
) -> str:
    aggregate = metrics.get("aggregate", {})
    if "anchored_anchor_all" not in aggregate:
        return ""
    lines = [
        "",
        "## Metrics by temporal-anchor availability",
        "",
        "The combined row contains the three disjoint anchor groups below it.",
        "",
        "| Anchor group | Gaps | Frames | Evaluable | Coverage | Abs (mm) | Wrist (mm) | RA (mm) | PA (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, metric_key, _comparison_key in ANCHOR_ROWS:
        values = aggregate.get(metric_key, {})
        selected = int(values.get("hand_frames", 0))
        evaluable = int(values.get("evaluable_hand_frames", 0))
        lines.append(
            f"| {label} | {int(values.get('segments', 0))} | {selected} | "
            f"{evaluable} | {format_coverage(evaluable, selected)} | "
            f"{format_number(values.get('mpjpe_abs_mm'))} | "
            f"{format_number(values.get('wrist_l2_mm'))} | "
            f"{format_number(values.get('mpjpe_root_relative_mm'))} | "
            f"{format_number(values.get('pa_mpjpe_mm'))} |"
        )
    lines.extend(
        [
            "",
            "| Anchor group | W Sim(3) | WA Sim(3) | W SE(3) | WA SE(3) | RTE (%) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, metric_key, _comparison_key in ANCHOR_ROWS:
        values = aggregate.get(metric_key, {})
        lines.append(
            f"| {label} | {format_number(values.get('c0_w_mpjpe_mm'))} | "
            f"{format_number(values.get('c0_wa_mpjpe_mm'))} | "
            f"{format_number(values.get('c0_w_se3_mpjpe_mm'))} | "
            f"{format_number(values.get('c0_wa_se3_mpjpe_mm'))} | "
            f"{format_number(values.get('c0_rte_percent'))} |"
        )

    grouped = comparison.get("by_anchor_type", {})
    if grouped:
        lines.extend(
            [
                "",
                "### Bidirectional minus no-post by anchor group",
                "",
                "Negative deltas are better. One-sided rows should be unchanged because "
                "they intentionally retain the matching no-post rollout.",
                "",
                "| Anchor group | Gaps | Frames | ΔW | ΔWA | ΔW SE(3) | ΔWA SE(3) | ΔRTE |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, _metric_key, comparison_key in ANCHOR_ROWS:
            values = (
                comparison.get("weighted", {})
                if comparison_key is None
                else grouped.get(comparison_key, {}).get("weighted", {})
            )
            lines.append(
                f"| {label} | {int(values.get('segments', 0))} | "
                f"{int(values.get('hand_frames', 0))} | "
                f"{format_number(values.get('delta_w_mpjpe_mm'))} | "
                f"{format_number(values.get('delta_wa_mpjpe_mm'))} | "
                f"{format_number(values.get('delta_w_se3_mpjpe_mm'))} | "
                f"{format_number(values.get('delta_wa_se3_mpjpe_mm'))} | "
                f"{format_number(values.get('delta_rte_percent'))} |"
            )
    return "\n".join(lines)




def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the full HOT3D bidirectional infill evaluation report."
    )
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--segment-comparison-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--hot3d-root", required=True)
    parser.add_argument("--visual-sidecar-root", required=True)
    parser.add_argument("--processed-root", required=True)
    parser.add_argument("--blend-curve", default="smoothstep")
    parser.add_argument(
        "--anchor-scope",
        choices=("two-sided", "all"),
        default="two-sided",
    )
    args = parser.parse_args()

    metrics = load_object(args.input_json)
    comparison = load_object(args.segment_comparison_json)
    report = render_report(
        metrics,
        checkpoint_path=args.checkpoint_path,
        hot3d_root=args.hot3d_root,
        visual_sidecar_root=args.visual_sidecar_root,
        processed_root=args.processed_root,
    )
    report = report.replace(
        "# HOT3D C0 Infill — Invisible Frames Only",
        "# HOT3D Bidirectional C0 Infill — Invisible Frames Only",
        1,
    ).replace(BASE_DESCRIPTION, METHOD_DESCRIPTION, 1)
    if args.anchor_scope == "all":
        report = report.replace(
            "over the same two-sided anchored gaps",
            "over the same selected anchored gaps",
        )
        report += render_anchor_breakdown(metrics, comparison)

    weighted = comparison["weighted"]
    outcomes = comparison["segment_outcomes"]
    report += "\n".join(
        [
            "",
            "## Full-gap comparison against no-post",
            "",
            "Each manifest gap is evaluated independently over all of its missing "
            "frames. Delta is bidirectional minus no-post, so negative is better.",
            "",
            "| Metric | No-post | Bidirectional | Delta |",
            "|---|---:|---:|---:|",
            "| W Sim(3) (mm) | "
            f"{format_number(weighted['baseline_w_mpjpe_mm'])} | "
            f"{format_number(weighted['candidate_w_mpjpe_mm'])} | "
            f"{format_number(weighted['delta_w_mpjpe_mm'])} |",
            "| WA Sim(3) (mm) | "
            f"{format_number(weighted['baseline_wa_mpjpe_mm'])} | "
            f"{format_number(weighted['candidate_wa_mpjpe_mm'])} | "
            f"{format_number(weighted['delta_wa_mpjpe_mm'])} |",
            "| W SE(3) (mm) | "
            f"{format_number(weighted['baseline_w_se3_mpjpe_mm'])} | "
            f"{format_number(weighted['candidate_w_se3_mpjpe_mm'])} | "
            f"{format_number(weighted['delta_w_se3_mpjpe_mm'])} |",
            "| WA SE(3) (mm) | "
            f"{format_number(weighted['baseline_wa_se3_mpjpe_mm'])} | "
            f"{format_number(weighted['candidate_wa_se3_mpjpe_mm'])} | "
            f"{format_number(weighted['delta_wa_se3_mpjpe_mm'])} |",
            "| RTE (%) | "
            f"{format_number(weighted['baseline_rte_percent'])} | "
            f"{format_number(weighted['candidate_rte_percent'])} | "
            f"{format_number(weighted['delta_rte_percent'])} |",
            "",
            f"- Complete gaps: {int(outcomes['segments'])}",
            f"- W improved / worsened: {int(outcomes['w_improved'])} / "
            f"{int(outcomes['w_worsened'])}",
            f"- WA improved / worsened: {int(outcomes['wa_improved'])} / "
            f"{int(outcomes['wa_worsened'])}",
            f"- Both W and WA improved: {int(outcomes['both_improved'])}",
            f"- Both W and WA worsened: {int(outcomes['both_worsened'])}",
            f"- Mixed or unchanged: {int(outcomes['mixed_or_unchanged'])}",
            f"- Blend curve: {args.blend_curve}",
            f"- Per-gap comparison JSON: {args.segment_comparison_json.resolve()}",
            "",
        ]
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(report, encoding="utf-8")
    print(args.out_md)


if __name__ == "__main__":
    main()
