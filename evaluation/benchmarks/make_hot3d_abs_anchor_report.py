from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


RANGE_ROWS = (
    ("1–15", "anchored_short_1_15"),
    ("16–30", "anchored_medium_16_30"),
    ("31–60", "anchored_long_31_60"),
    ("≤15", "anchored_le15"),
    ("≤30", "anchored_le30"),
    ("≤60", "anchored_le60"),
    ("All selected", "anchored_anchor_all"),
)
METRICS = (
    ("Frames", "evaluable_hand_frames"),
    ("Abs (mm)", "mpjpe_abs_mm"),
    ("RA (mm)", "mpjpe_root_relative_mm"),
    ("PA (mm)", "pa_mpjpe_mm"),
    ("Wrist (mm)", "wrist_l2_mm"),
    ("Transl (mm)", "transl_l2_mm"),
    ("C0-W (mm)", "c0_w_mpjpe_mm"),
    ("C0-WA (mm)", "c0_wa_mpjpe_mm"),
    ("C0-W-SE3 (mm)", "c0_w_se3_mpjpe_mm"),
    ("C0-WA-SE3 (mm)", "c0_wa_se3_mpjpe_mm"),
    ("C0-RTE (%)", "c0_rte_percent"),
)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.3f}"


def report_rows(metric: dict[str, Any]) -> dict[str, dict[str, Any]]:
    aggregate = metric.get("aggregate", {})
    return {
        key: {
            metric_key: aggregate.get(key, {}).get(metric_key)
            for _, metric_key in METRICS
        }
        for _, key in RANGE_ROWS
    }


def single_report(
    *,
    manifest: dict[str, Any],
    metric: dict[str, Any],
    method_label: str,
    checkpoint: str,
    metric_json: Path,
) -> str:
    rows = report_rows(metric)
    lines = [
        f"# HOT3D absolute-transl single-anchor — {method_label}",
        "",
        "This report evaluates one deterministic single-anchor prediction policy. "
        "`transl_c0` is copied as an absolute per-frame prediction; only GO is "
        "recovered from one direct anchor for each gap. "
        "There is no opposite-anchor use, fusion, endpoint correction, or translation integration.",
        "",
        f"- Scope: `{manifest.get('scope')}`",
        f"- Sequences: {manifest.get('sequence_count', 0)}",
        f"- Gaps: {manifest.get('selected_segments', 0)}",
        f"- Selected hand-frames: {manifest.get('selected_frames', 0)}",
        f"- Checkpoint: `{checkpoint}`",
        f"- Metric JSON: `{metric_json}`",
        "",
        "| Gap range | Frames | Abs (mm) | RA (mm) | PA (mm) | Wrist (mm) | Transl (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in RANGE_ROWS:
        row = rows[key]
        lines.append(
            f"| {label} | {fmt(row['evaluable_hand_frames'])} | "
            f"{fmt(row['mpjpe_abs_mm'])} | {fmt(row['mpjpe_root_relative_mm'])} | "
            f"{fmt(row['pa_mpjpe_mm'])} | {fmt(row['wrist_l2_mm'])} | "
            f"{fmt(row['transl_l2_mm'])} |"
        )
    lines.extend(
        [
            "",
            "| Gap range | C0-W (mm) | C0-WA (mm) | C0-W-SE3 (mm) | C0-WA-SE3 (mm) | C0-RTE (%) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key in RANGE_ROWS:
        row = rows[key]
        lines.append(
            f"| {label} | {fmt(row['c0_w_mpjpe_mm'])} | "
            f"{fmt(row['c0_wa_mpjpe_mm'])} | {fmt(row['c0_w_se3_mpjpe_mm'])} | "
            f"{fmt(row['c0_wa_se3_mpjpe_mm'])} | {fmt(row['c0_rte_percent'])} |"
        )
    return "\n".join(lines) + "\n"


def comparison_payload(
    *,
    manifest: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
    checkpoint: str,
    left_path: Path,
    right_path: Path,
) -> dict[str, Any]:
    return {
        "protocol": {
            "scope": "same two-sided gaps",
            "translation": "identical direct absolute transl_c0 policy in both methods",
            "left_orientation": "forward composition from only the direct left GO anchor",
            "right_orientation": "backward inversion from only the direct right GO anchor",
            "fusion": False,
        },
        "checkpoint": checkpoint,
        "manifest_scope": manifest.get("scope"),
        "sequence_count": int(manifest.get("sequence_count", 0)),
        "selected_segments": int(manifest.get("selected_segments", 0)),
        "selected_frames": int(manifest.get("selected_frames", 0)),
        "source_reports": {
            "left_forward": str(left_path),
            "right_backward": str(right_path),
        },
        "methods": {
            "left_forward": report_rows(left),
            "right_backward": report_rows(right),
        },
    }


def comparison_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# HOT3D absolute-transl — left-forward vs right-backward",
        "",
        "Both independent methods are evaluated on the exact same two-sided gaps. "
        "They share the same per-frame absolute `transl_c0`; the only controlled "
        "difference is which single direct GO anchor is used. No fusion is present.",
        "",
        f"- Sequences: {payload['sequence_count']}",
        f"- Gaps: {payload['selected_segments']}",
        f"- Hand-frames: {payload['selected_frames']}",
        f"- Checkpoint: `{payload['checkpoint']}`",
        "",
        "| Gap range | Method | Frames | Abs (mm) | RA (mm) | PA (mm) | Wrist (mm) | Transl (mm) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    methods = payload["methods"]
    for label, key in RANGE_ROWS:
        for method_name in ("left_forward", "right_backward"):
            row = methods[method_name][key]
            lines.append(
                f"| {label} | {method_name} | {fmt(row['evaluable_hand_frames'])} | "
                f"{fmt(row['mpjpe_abs_mm'])} | {fmt(row['mpjpe_root_relative_mm'])} | "
                f"{fmt(row['pa_mpjpe_mm'])} | {fmt(row['wrist_l2_mm'])} | "
                f"{fmt(row['transl_l2_mm'])} |"
            )
    lines.extend(
        [
            "",
            "| Gap range | Method | C0-W (mm) | C0-WA (mm) | C0-W-SE3 (mm) | C0-WA-SE3 (mm) | C0-RTE (%) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key in RANGE_ROWS:
        for method_name in ("left_forward", "right_backward"):
            row = methods[method_name][key]
            lines.append(
                f"| {label} | {method_name} | {fmt(row['c0_w_mpjpe_mm'])} | "
                f"{fmt(row['c0_wa_mpjpe_mm'])} | {fmt(row['c0_w_se3_mpjpe_mm'])} | "
                f"{fmt(row['c0_wa_se3_mpjpe_mm'])} | {fmt(row['c0_rte_percent'])} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write HOT3D independent absolute-translation anchor reports."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    single = subparsers.add_parser("single")
    single.add_argument("--manifest", type=Path, required=True)
    single.add_argument("--metric-json", type=Path, required=True)
    single.add_argument("--method-label", required=True)
    single.add_argument("--checkpoint", required=True)
    single.add_argument("--out-md", type=Path, required=True)

    comparison = subparsers.add_parser("comparison")
    comparison.add_argument("--manifest", type=Path, required=True)
    comparison.add_argument("--left", type=Path, required=True)
    comparison.add_argument("--right", type=Path, required=True)
    comparison.add_argument("--checkpoint", required=True)
    comparison.add_argument("--out-json", type=Path, required=True)
    comparison.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    if args.command == "single":
        metric = load_json(args.metric_json)
        text = single_report(
            manifest=manifest,
            metric=metric,
            method_label=args.method_label,
            checkpoint=args.checkpoint,
            metric_json=args.metric_json,
        )
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(text, encoding="utf-8")
        print(args.out_md)
        return

    left = load_json(args.left)
    right = load_json(args.right)
    payload = comparison_payload(
        manifest=manifest,
        left=left,
        right=right,
        checkpoint=args.checkpoint,
        left_path=args.left,
        right_path=args.right,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.out_md.write_text(comparison_markdown(payload), encoding="utf-8")
    print(args.out_md)


if __name__ == "__main__":
    main()
