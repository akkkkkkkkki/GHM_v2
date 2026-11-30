#!/usr/bin/env python3
"""Build one Markdown table comparing C0 metrics across inference modes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence


METRICS = (
    ("MPVPE abs (mm)", "mpvpe_abs_mm", False),
    ("MPVPE root (mm)", "mpvpe_root_relative_mm", False),
    ("MPJPE abs (mm)", "mpjpe_abs_mm", False),
    ("MPJPE root (mm)", "mpjpe_root_relative_mm", False),
    ("PA-MPJPE (mm)", "pa_mpjpe_mm", False),
    ("W-MPJPE (mm)", "w_mpjpe_mm", False),
    ("WA-MPJPE (mm)", "wa_mpjpe_mm", False),
    ("Cam RTE (%)", "cam_rte_percent", False),
    ("Accel. (m/s²)", "cam_accel_error_mps2", False),
    ("PA-AUC", "pa_joint_auc_0_50", True),
)
POSE_METRICS = (
    ("Direct transl. (mm)", "direct_transl_l2_mm"),
    ("C0 transl. (mm)", "rollout_transl_l2_mm"),
    ("Direct rot. (deg)", "direct_global_orient_geodesic_deg"),
    ("C0 rot. (deg)", "rollout_global_orient_geodesic_deg"),
)


def parse_report(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("--report must be LABEL=JSON")
    return label.strip(), Path(path).expanduser()


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_rows(reports: Sequence[tuple[str, Path]]) -> list[dict[str, Any]]:
    if len(reports) < 2:
        raise ValueError("At least two mode reports are required")
    rows: list[dict[str, Any]] = []
    reference_identity = None
    for label, path in reports:
        if not path.is_file():
            raise FileNotFoundError(path)
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not isinstance(report.get("aggregate"), dict):
            raise ValueError(f"Malformed C0 rollout report: {path}")
        identity = (
            tuple(str(seq) for seq in report.get("seqs", [])),
            report.get("dataset"),
            report.get("bbox_protocol"),
            report.get("translation_anchor_source"),
            report.get("require_valid_first_frame"),
            report.get("c0_rollout_schema_version"),
        )
        if reference_identity is None:
            reference_identity = identity
        elif identity != reference_identity:
            raise ValueError(
                f"Non-comparable sequence/protocol identity in {path}: "
                f"expected={reference_identity}, actual={identity}"
            )
        rows.append(
            {
                "mode": label,
                "source_json": str(path.resolve()),
                "source_markdown": str(path.with_suffix(".md").resolve()),
                "valid_hand_frames": int(
                    report["aggregate"].get("valid_hand_frames", 0) or 0
                ),
                "metrics": {
                    key: report["aggregate"].get(key)
                    for _, key, _ in METRICS
                },
                "pose_metrics": {
                    key: report["aggregate"].get(key)
                    for _, key in POSE_METRICS
                },
            }
        )
    assert reference_identity is not None
    for row in rows:
        row["identity"] = {
            "seqs": list(reference_identity[0]),
            "dataset": reference_identity[1],
            "bbox_protocol": reference_identity[2],
            "translation_anchor_source": reference_identity[3],
            "require_valid_first_frame": reference_identity[4],
            "c0_rollout_schema_version": reference_identity[5],
        }
    return rows


def winning_modes(
    rows: Sequence[dict[str, Any]],
    key: str,
    *,
    higher_is_better: bool,
    block: str,
) -> set[str]:
    values = [
        (finite(row[block].get(key)), row["mode"])
        for row in rows
    ]
    valid = [(value, mode) for value, mode in values if value is not None]
    if not valid:
        return set()
    target = (
        max(value for value, _ in valid)
        if higher_is_better
        else min(value for value, _ in valid)
    )
    return {
        mode
        for value, mode in valid
        if math.isclose(value, target, rel_tol=1e-12, abs_tol=1e-12)
    }


def format_value(value: Any, winner: bool) -> str:
    number = finite(value)
    if number is None:
        return "n/a"
    rendered = f"{number:.3f}"
    return f"**{rendered}**" if winner else rendered


def metric_table(
    rows: Sequence[dict[str, Any]],
    definitions: Sequence[tuple[str, str, bool]],
    block: str,
) -> list[str]:
    winners = {
        key: winning_modes(
            rows,
            key,
            higher_is_better=higher_is_better,
            block=block,
        )
        for _, key, higher_is_better in definitions
    }
    lines = [
        "| Mode | Valid hand-frames | "
        + " | ".join(label for label, _, _ in definitions)
        + " |",
        "|---|---:|" + "---:|" * len(definitions),
    ]
    for row in rows:
        values = [
            format_value(row[block].get(key), row["mode"] in winners[key])
            for _, key, _ in definitions
        ]
        lines.append(
            f"| {row['mode']} | {row['valid_hand_frames']} | "
            + " | ".join(values)
            + " |"
        )
    return lines


def build_markdown(payload: dict[str, Any]) -> str:
    rows = payload["rows"]
    identity = payload["identity"]
    lines = [
        "# Regression vs DDIM C0 rollout evaluation",
        "",
        f"- Checkpoint: `{payload['checkpoint']}`",
        f"- Dataset: `{identity['dataset']}`",
        "- Sequences: " + ", ".join(f"`{seq}`" for seq in identity["seqs"]),
        f"- C0 anchor source: `{identity['translation_anchor_source']}`",
        "- DDIM-1 is a one-step diffusion sample, not direct regression.",
        "- Bold marks the best finite value across inference modes; lower is better except PA-AUC.",
        "",
        "## Geometry and camera metrics",
        "",
        *metric_table(rows, METRICS, "metrics"),
        "",
        "## Direct vs C0 root-parameter errors",
        "",
        *metric_table(
            rows,
            tuple((label, key, False) for label, key in POSE_METRICS),
            "pose_metrics",
        ),
        "",
        "## Full per-mode reports",
        "",
    ]
    for row in rows:
        lines.append(
            f"- {row['mode']}: JSON `{row['source_json']}`; "
            f"Markdown `{row['source_markdown']}`"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=parse_report, action="append", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.report)
    payload = {
        "kind": "regression-vs-ddim-c0-rollout-comparison",
        "checkpoint": args.checkpoint,
        "identity": rows[0].pop("identity"),
        "rows": rows,
    }
    for row in rows[1:]:
        row.pop("identity")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(build_markdown(payload), encoding="utf-8")
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Markdown: {args.out_md}")
    print(f"JSON: {args.out_json}")


if __name__ == "__main__":
    main()
