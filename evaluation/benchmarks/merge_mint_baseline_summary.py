#!/usr/bin/env python3
"""Build one official-GT comparison report with MINT and existing baselines."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


SCOPES = (("both", "Both", "overall"), ("left", "Left", "left"), ("right", "Right", "right"))
METRICS = (
    ("MPVPE abs ↓", "mpvpe_abs_mm", False),
    ("MPVPE root ↓", "mpvpe_root_relative_mm", False),
    ("Cam MPJPE ↓", "mpjpe_abs_mm", False),
    ("Root MPJPE ↓", "mpjpe_root_relative_mm", False),
    ("PA-MPJPE ↓", "pa_mpjpe_mm", False),
    ("W (GT-ext C0) ↓", "w_mpjpe_mm", False),
    ("WA (GT-ext C0) ↓", "wa_mpjpe_mm", False),
    ("Cam RTE (%) ↓", "cam_rte_percent", False),
    ("Accel. ↓", "cam_accel_error_mps2", False),
    ("PA-AUC ↑", "pa_joint_auc_0_50", True),
)
METHOD_ORDER = {
    name: index
    for index, name in enumerate(
        ("Ours", "HaMeR", "HaWoR", "WiLoR", "HandFlow", "ACE-Ego-Hand", "MINT†")
    )
}
DATASET_ORDER = (
    "HOT3D/all333 official-v7",
    "HOT3D/common70 official-v7",
    "TACO/test",
    "OakInk2Clip/val",
    "H2O/test",
)
MINT_DATASETS = {
    "HOT3D/all333 official-v7": "genhand_hot3d_official_v7",
    "TACO/test": "genhand_taco_test",
    "OakInk2Clip/val": "genhand_oakink2clip_val",
    "H2O/test": "genhand_h2o_test",
}
EXPECTED_MINT_VALID = {
    "HOT3D/all333 official-v7": {"both": 83150, "left": 38492, "right": 44658},
    "HOT3D/common70 official-v7": {"both": 17569, "left": 7903, "right": 9666},
    "TACO/test": {"both": 62473, "left": 31340, "right": 31133},
    "OakInk2Clip/val": {"both": 44876, "left": 21421, "right": 23455},
    "H2O/test": {"both": 23179, "left": 11584, "right": 11595},
}


def finite(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def baseline_row(row: dict[str, Any], dataset: str, scope: str) -> dict[str, Any]:
    copied = dict(row)
    copied.update(
        dataset=dataset,
        hand=scope,
        display_method=str(row.get("display_method") or row.get("method")),
        protocol="shared_detector",
        rank_eligible=True,
    )
    return copied


def mint_row(
    report: dict[str, Any], dataset_key: str, dataset: str, scope: str, report_scope: str
) -> dict[str, Any]:
    hands = report["heads"]["hands"][dataset_key]["mean_by_side"][report_scope]
    world = report["heads"]["hands_world"][dataset_key]["mean_by_side"][report_scope]
    valid = int(round(hands["n_frames"]))
    protocol_valid = EXPECTED_MINT_VALID[dataset][scope]
    return {
        "dataset": dataset,
        "hand": scope,
        "method": "MINT",
        "display_method": "MINT†",
        "protocol": "shared_detector",
        "rank_eligible": True,
        # Camera/root/PA use the same target joints and exact same scoring mask.
        # MINT's W/WA alignment still uses 100-frame chunks, so those diagnostic
        # columns are shown but intentionally excluded from rank styling.
        "rank_metrics": ["mpjpe_abs_mm", "mpjpe_root_relative_mm", "pa_mpjpe_mm"],
        "valid_hand_frames": valid,
        "protocol_valid_hand_frames": protocol_valid,
        "prediction_coverage": valid / protocol_valid if protocol_valid else None,
        "mpvpe_abs_mm": None,
        "mpvpe_root_relative_mm": None,
        "mpjpe_abs_mm": finite(hands.get("Cam_MPJPE")),
        "mpjpe_root_relative_mm": finite(hands.get("MPJPE")),
        "pa_mpjpe_mm": finite(hands.get("PA_MPJPE")),
        # Useful diagnostic, but MINT evaluates 100-frame valid-track chunks;
        # shared-detector baselines fit one sequence-wide alignment per hand.
        "w_mpjpe_mm": finite(world.get("W_MPJPE_slam")),
        "wa_mpjpe_mm": finite(world.get("WA_MPJPE_slam")),
        "cam_rte_percent": None,
        "cam_accel_error_mps2": None,
        "pa_joint_auc_0_50": None,
    }


def fmt(value: Any, metric: str) -> str:
    number = finite(value)
    if number is None:
        return "—"
    return f"{number:.4f}" if metric == "pa_joint_auc_0_50" else f"{number:.2f}"


def ranked_cells(rows: list[dict[str, Any]], metric: str, higher: bool) -> dict[int, str]:
    candidates = [
        (index, finite(row.get(metric)))
        for index, row in enumerate(rows)
        if row.get("rank_eligible", True)
        and (not row.get("rank_metrics") or metric in row["rank_metrics"])
    ]
    candidates = [(index, value) for index, value in candidates if value is not None]
    candidates.sort(key=lambda pair: pair[1], reverse=higher)
    distinct: list[float] = []
    for _, value in candidates:
        assert value is not None
        if not any(math.isclose(value, old, rel_tol=1e-12, abs_tol=1e-12) for old in distinct):
            distinct.append(value)
    best = distinct[0] if distinct else None
    second = distinct[1] if len(distinct) > 1 else None
    cells = {}
    for index, row in enumerate(rows):
        value = finite(row.get(metric))
        text = fmt(value, metric)
        if not row.get("rank_eligible", True):
            cells[index] = text
        elif row.get("rank_metrics") and metric not in row["rank_metrics"]:
            cells[index] = text
        elif value is not None and best is not None and math.isclose(value, best):
            cells[index] = f"**{text}**"
        elif value is not None and second is not None and math.isclose(value, second):
            cells[index] = f"<u>{text}</u>"
        else:
            cells[index] = text
    return cells


def build_rows(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    ego = json.loads(args.ego_baselines.read_text(encoding="utf-8"))
    hot_all = json.loads(args.hot3d_all333.read_text(encoding="utf-8"))
    hot_common = json.loads(args.hot3d_common70.read_text(encoding="utf-8"))
    mint_all = json.loads(args.mint_summary.read_text(encoding="utf-8"))
    mint_common = json.loads(args.mint_common70.read_text(encoding="utf-8"))
    if mint_all.get("evaluation_protocol") != "shared_detector":
        raise ValueError(
            f"MINT summary is not shared-detector output: {args.mint_summary}"
        )

    rows_by_scope: dict[str, list[dict[str, Any]]] = {key: [] for key, _, _ in SCOPES}
    for scope, _, report_scope in SCOPES:
        for row in hot_all["tables"][scope]:
            rows_by_scope[scope].append(
                baseline_row(row, "HOT3D/all333 official-v7", scope)
            )
        rows_by_scope[scope].append(
            mint_row(
                mint_all,
                MINT_DATASETS["HOT3D/all333 official-v7"],
                "HOT3D/all333 official-v7",
                scope,
                report_scope,
            )
        )

        for row in hot_common["tables"][scope]:
            rows_by_scope[scope].append(
                baseline_row(row, "HOT3D/common70 official-v7", scope)
            )
        rows_by_scope[scope].append(
            mint_row(
                mint_common,
                "genhand_hot3d_official_v7",
                "HOT3D/common70 official-v7",
                scope,
                report_scope,
            )
        )

        for row in ego["rows"][scope]:
            dataset = str(row["dataset"])
            rows_by_scope[scope].append(baseline_row(row, dataset, scope))
        for dataset, dataset_key in MINT_DATASETS.items():
            if dataset.startswith("HOT3D/"):
                continue
            rows_by_scope[scope].append(
                mint_row(mint_all, dataset_key, dataset, scope, report_scope)
            )
    for scope, rows in rows_by_scope.items():
        for row in rows:
            if row.get("method") != "MINT":
                continue
            expected = EXPECTED_MINT_VALID[row["dataset"]][scope]
            protocol_valid = int(row.get("protocol_valid_hand_frames") or 0)
            observed = int(row.get("valid_hand_frames") or 0)
            if protocol_valid != expected or observed > protocol_valid:
                raise ValueError(
                    f"MINT shared-detector count mismatch for {row['dataset']}/{scope}: "
                    f"valid={observed}, protocol_valid={protocol_valid}, expected={expected}"
                )
    return rows_by_scope


def render(rows_by_scope: dict[str, list[dict[str, Any]]], sources: dict[str, str]) -> str:
    lines = [
        "# MINT 与现有 baselines 统一汇总",
        "",
        "HOT3D 使用 refit 前 official-v7 original-GT joints；其余数据集使用各自 official GT。",
        "",
        "**加粗**/下划线是同一 shared-detector 协议内的最优/第二名。"
        "MINT 的 Cam/Root/PA 指标使用完全相同的有效帧，参与对应列排名。",
        "",
        "† MINT 仍为 native full-image detector-free 推理；只在计分时应用 official GT valid ∩ "
        "shared HaWoR-YOLO mask。MINT W/WA 按 100-frame valid-track chunks 对齐，"
        "而 baseline W/WA 是每手每序列一次对齐，因此 MINT 的 W/WA 仅作诊断性并排、不参与排名。",
        "",
    ]
    headers = ["Dataset", "Method", "Valid", *[title for title, _, _ in METRICS]]
    for scope, title, _ in SCOPES:
        lines.extend((f"## {title}", ""))
        scope_rows = rows_by_scope[scope]
        for dataset in DATASET_ORDER:
            rows = [row for row in scope_rows if row["dataset"] == dataset]
            rows.sort(key=lambda row: METHOD_ORDER.get(str(row["display_method"]), 999))
            rank_maps = {
                metric: ranked_cells(rows, metric, higher)
                for _, metric, higher in METRICS
            }
            lines.append(f"### {dataset}")
            lines.append("")
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for index, row in enumerate(rows):
                cells = [
                    dataset,
                    str(row["display_method"]),
                    str(int(row.get("valid_hand_frames") or 0)),
                ]
                cells.extend(rank_maps[metric][index] for _, metric, _ in METRICS)
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

    lines.extend(("## Sources", ""))
    for label, source in sources.items():
        lines.append(f"- {label}: `{source}`")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ego-baselines", required=True, type=Path)
    parser.add_argument("--hot3d-all333", required=True, type=Path)
    parser.add_argument("--hot3d-common70", required=True, type=Path)
    parser.add_argument("--mint-summary", required=True, type=Path)
    parser.add_argument("--mint-common70", required=True, type=Path)
    parser.add_argument("--output-prefix", required=True, type=Path)
    args = parser.parse_args()

    rows = build_rows(args)
    sources = {
        "TACO/OakInk2Clip/H2O baselines": str(args.ego_baselines.resolve()),
        "HOT3D all333 baselines": str(args.hot3d_all333.resolve()),
        "HOT3D common70 baselines": str(args.hot3d_common70.resolve()),
        "MINT full splits": str(args.mint_summary.resolve()),
        "MINT HOT3D common70": str(args.mint_common70.resolve()),
    }
    output = args.output_prefix.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    md_path = output.with_suffix(".md")
    json_path = output.with_suffix(".json")
    md_path.write_text(render(rows, sources), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "schema": "mint_shared_detector_vs_baselines_v1",
                "sources": sources,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(md_path)
    print(json_path)


if __name__ == "__main__":
    main()
