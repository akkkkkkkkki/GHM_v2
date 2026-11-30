#!/usr/bin/env python3
"""Compose one ARCTIC all-gap comparison from method-specific reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SCHEMA = "arctic_allgap_infill_comparison_v3"
FRAME_WEIGHTED_KEYS = (
    "requested_hand_frames",
    "valid_hand_frames",
    "prediction_coverage",
    "mpjpe_abs_mm",
    "wrist_l2_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "gap_w_mpjpe_mm",
    "gap_wa_mpjpe_mm",
    "boundary_velocity_error_mm",
)
EQUAL_GAP_KEYS = (
    "requested_gaps",
    "valid_gaps",
    "gap_w_valid_gaps",
    "gap_wa_valid_gaps",
    "gap_macro_mpjpe_abs_mm",
    "gap_macro_wrist_l2_mm",
    "gap_macro_mpjpe_root_relative_mm",
    "gap_macro_pa_mpjpe_mm",
    "gap_macro_w_mpjpe_mm",
    "gap_macro_wa_mpjpe_mm",
)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_scope(
    table: dict[str, dict[str, Any]], scope: str
) -> None:
    requested = {
        int(value["requested_hand_frames"]) for value in table.values()
    }
    if len(requested) != 1:
        detail = {
            name: value["requested_hand_frames"]
            for name, value in table.items()
        }
        raise RuntimeError(f"{scope} requested support differs: {detail}")


def select_metrics(
    table: dict[str, dict[str, Any]], keys: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    return {
        method: {key: row.get(key) for key in keys}
        for method, row in table.items()
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    ours = read(args.ours)
    hawor = read(args.hawor)
    hmp = read(args.hmp)
    full = read(args.dynhamr)
    for name, report in (("hawor", hawor), ("hmp", hmp), ("dynhamr", full)):
        if report.get("dataset") not in (None, "arctic"):
            raise ValueError(
                f"{name} report is for {report.get('dataset')}, not ARCTIC"
            )
    full_target = {
        "ours_regression": ours["methods"]["regression"]["all_targets"],
        "ours_interpolation": ours["methods"]["interpolation"]["all_targets"],
        "hawor": hawor["scopes"]["all_targets"],
    }
    two_sided = {
        "ours_regression": ours["methods"]["regression"]["two_sided"],
        "ours_interpolation": ours["methods"]["interpolation"]["two_sided"],
        "hawor": hawor["scopes"]["two_sided"],
        "dynhamr_slerp": hmp["methods"]["slerp"]["two_sided"],
        "dynhamr_hmp": hmp["methods"]["hmp"]["two_sided"],
        "dynhamr_full": full["methods"]["full"]["two_sided"],
    }
    validate_scope(full_target, "all_targets")
    validate_scope(two_sided, "two_sided")
    return {
        "schema": SCHEMA,
        "dataset": "arctic",
        "protocol": (
            "same frozen non-overlapping ARCTIC windows, target masks, "
            "observed masks, C0 GT, and requested-frame denominators"
        ),
        "support_policy": {
            "all_targets": (
                "Ours and HaWoR; includes two-sided and one-sided gaps"
            ),
            "two_sided": (
                "matched support for all methods; Dyn-HaMR is an "
                "inbetweening baseline and is not evaluated one-sided"
            ),
        },
        "aggregation": {
            "frame_weighted": (
                "Each valid target hand-frame has equal weight. Gap-W/Gap-WA "
                "are first computed independently per contiguous gap and then "
                "weighted by that gap's valid target hand-frame count."
            ),
            "equal_gap_macro": (
                "Each metric is first computed independently per contiguous "
                "target gap, then every evaluable gap has weight one."
            ),
            "gap_w": (
                "Per-gap Sim(3) fitted on the first two valid target frames; "
                "one-frame gaps cannot contribute."
            ),
            "gap_wa": (
                "Per-gap Sim(3) fitted on all valid target frames; gaps with at "
                "least one valid target frame can contribute."
            ),
        },
        "sources": {
            "ours": str(args.ours),
            "hawor": str(args.hawor),
            "dynhamr_hmp": str(args.hmp),
            "dynhamr_full": str(args.dynhamr),
        },
        "tables": {
            "all_targets": full_target,
            "two_sided": two_sided,
        },
        "comparison_tables": {
            "frame_weighted": {
                "all_targets": select_metrics(full_target, FRAME_WEIGHTED_KEYS),
                "two_sided": select_metrics(two_sided, FRAME_WEIGHTED_KEYS),
            },
            "equal_gap_macro": {
                "all_targets": select_metrics(full_target, EQUAL_GAP_KEYS),
                "two_sided": select_metrics(two_sided, EQUAL_GAP_KEYS),
            },
        },
    }


def show(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3f}"


def render_frame_weighted_table(
    title: str, values: dict[str, dict[str, Any]]
) -> list[str]:
    lines = [
        f"### {title}",
        "",
        (
            "| Method | Valid/Requested | Coverage | C0 MPJPE | Wrist | "
            "Root-relative | PA-MPJPE | Gap-W | Gap-WA | Boundary velocity |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, row in values.items():
        lines.append(
            "| "
            + " | ".join(
                (
                    method,
                    f"{row['valid_hand_frames']}/{row['requested_hand_frames']}",
                    show(row.get("prediction_coverage")),
                    show(row.get("mpjpe_abs_mm")),
                    show(row.get("wrist_l2_mm")),
                    show(row.get("mpjpe_root_relative_mm")),
                    show(row.get("pa_mpjpe_mm")),
                    show(row.get("gap_w_mpjpe_mm")),
                    show(row.get("gap_wa_mpjpe_mm")),
                    show(row.get("boundary_velocity_error_mm")),
                )
            )
            + " |"
        )
    lines.append("")
    return lines


def render_equal_gap_table(
    title: str, values: dict[str, dict[str, Any]]
) -> list[str]:
    lines = [
        f"### {title}",
        "",
        (
            "| Method | Valid/Requested gaps | W gaps | WA gaps | C0 MPJPE | "
            "Wrist | Root-relative | PA-MPJPE | Gap-W | Gap-WA |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, row in values.items():
        lines.append(
            "| "
            + " | ".join(
                (
                    method,
                    f"{row['valid_gaps']}/{row['requested_gaps']}",
                    str(row["gap_w_valid_gaps"]),
                    str(row["gap_wa_valid_gaps"]),
                    show(row.get("gap_macro_mpjpe_abs_mm")),
                    show(row.get("gap_macro_wrist_l2_mm")),
                    show(row.get("gap_macro_mpjpe_root_relative_mm")),
                    show(row.get("gap_macro_pa_mpjpe_mm")),
                    show(row.get("gap_macro_w_mpjpe_mm")),
                    show(row.get("gap_macro_wa_mpjpe_mm")),
                )
            )
            + " |"
        )
    lines.append("")
    return lines


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ARCTIC all-gap infill comparison",
        "",
        "所有距离单位为 mm；缺失预测保留在 requested 分母并降低 coverage。",
        "Frame-weighted 让每个有效 target hand-frame 等权；equal-gap macro "
        "先逐 gap 计算，再让每个可评 gap 等权。",
        "Gap-W 在每个 gap 的前两个有效 target 帧上拟合 Sim(3)，Gap-WA 在该 "
        "gap 的全部有效 target 帧上拟合 Sim(3)。",
        "",
        "## Frame-weighted method comparison",
        "",
    ]
    frame_tables = report["comparison_tables"]["frame_weighted"]
    lines.extend(
        render_frame_weighted_table(
            "All target gaps", frame_tables["all_targets"]
        )
    )
    lines.extend(
        render_frame_weighted_table(
            "Matched two-sided support",
            frame_tables["two_sided"],
        )
    )
    lines.extend(["## Equal-gap method comparison", ""])
    gap_tables = report["comparison_tables"]["equal_gap_macro"]
    lines.extend(
        render_equal_gap_table(
            "All target gaps", gap_tables["all_targets"]
        )
    )
    lines.extend(
        render_equal_gap_table(
            "Matched two-sided support", gap_tables["two_sided"]
        )
    )
    lines.extend(
        [
            (
                "Dyn-HaMR 只报告 two-sided inbetweening；不把 one-sided "
                "缺口过滤后冒充全量结果。"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--hawor", type=Path, required=True)
    parser.add_argument("--hmp", type=Path, required=True)
    parser.add_argument("--dynhamr", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for key in ("ours", "hawor", "hmp", "dynhamr", "out_json", "out_md"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    report = build(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.out_md.write_text(markdown(report), encoding="utf-8")
    print(f"[ARCTIC comparison] {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
