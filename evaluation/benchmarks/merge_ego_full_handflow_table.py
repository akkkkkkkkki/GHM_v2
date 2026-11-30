#!/usr/bin/env python3
"""Merge full-dataset shared-detector baselines with HandFlow aggregates."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


METRICS = (
    ("MPVPE abs ↓", "mpvpe_abs_mm", False),
    ("MPVPE root ↓", "mpvpe_root_relative_mm", False),
    ("MPJPE abs ↓", "mpjpe_abs_mm", False),
    ("MPJPE root ↓", "mpjpe_root_relative_mm", False),
    ("PA-MPJPE ↓", "pa_mpjpe_mm", False),
    ("W-MPJPE ↓", "w_mpjpe_mm", False),
    ("WA-MPJPE ↓", "wa_mpjpe_mm", False),
    ("Cam RTE (%) ↓", "cam_rte_percent", False),
    ("Accel. ↓", "cam_accel_error_mps2", False),
    ("PA-AUC ↑", "pa_joint_auc_0_50", True),
)
SCOPE_TITLES = (("both", "Both"), ("left", "Left"), ("right", "Right"))
DATASET_LABELS = {
    ("taco", "test"): "TACO/test",
    ("oakink2clip", "val"): "OakInk2Clip/val",
    ("h2o", "test"): "H2O/test",
    ("arctic", "test"): "ARCTIC/test",
}
METHOD_ORDER = {name: i for i, name in enumerate(("Ours", "HaMeR", "HaWoR", "WiLoR", "HandFlow"))}


def finite_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def handflow_rows(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    dataset = str(payload["dataset"])
    split = str(payload["split"])
    label = DATASET_LABELS.get((dataset, split), f"{dataset}/{split}")
    completed = int(payload["completed_clips"])
    expected = int(payload["expected_clips"])
    if completed != expected or payload.get("missing_clips"):
        raise ValueError(f"incomplete HandFlow aggregate {path}: {completed}/{expected}")
    metrics = payload["metrics"]
    camera = metrics["camera_shared_detector"]
    world = metrics["c0_shared_detector"]
    missing_vertex_scopes = [
        scope
        for scope, _ in SCOPE_TITLES
        if finite_number(camera[scope].get("mpvpe_abs_mm")) is None
        or finite_number(camera[scope].get("mpvpe_root_relative_mm")) is None
    ]
    if missing_vertex_scopes:
        raise ValueError(
            f"HandFlow aggregate {path} lacks MPVPE for scopes "
            f"{missing_vertex_scopes}; rerun its metrics and aggregate phases"
        )
    rows: list[dict[str, Any]] = []
    for scope, _ in SCOPE_TITLES:
        cam = camera[scope]
        wrld = world[scope]
        rows.append(
            {
                "dataset": label,
                "method": "HandFlow",
                "display_method": "HandFlow",
                "hand": scope,
                "display_hand": scope.title(),
                "mpvpe_abs_mm": finite_number(cam.get("mpvpe_abs_mm")),
                "mpvpe_root_relative_mm": finite_number(
                    cam.get("mpvpe_root_relative_mm")
                ),
                "mpjpe_abs_mm": finite_number(cam.get("mpjpe_mm")),
                "mpjpe_root_relative_mm": finite_number(cam.get("root_relative_mpjpe_mm")),
                "pa_mpjpe_mm": finite_number(cam.get("pa_mpjpe_mm")),
                "w_mpjpe_mm": finite_number(wrld.get("w_mpjpe_mm")),
                "wa_mpjpe_mm": finite_number(wrld.get("wa_mpjpe_mm")),
                "cam_rte_percent": finite_number(cam.get("rte_percent")),
                "cam_accel_error_mps2": finite_number(cam.get("accel_error_mps2")),
                "pa_joint_auc_0_50": finite_number(cam.get("pa_auc_0_50")),
                "valid_hand_frames": int(cam.get("valid_frames", 0)),
                "source": str(path),
            }
        )
    return rows, payload


def display_method(row: dict[str, Any]) -> str:
    return str(row.get("display_method") or row.get("method") or "unknown")


def format_value(value: Any, metric: str) -> str:
    number = finite_number(value)
    if number is None:
        return "—"
    if metric == "pa_joint_auc_0_50":
        return f"{number:.4f}"
    return f"{number:.2f}"


def ranked_cells(rows: list[dict[str, Any]], metric: str, higher: bool) -> dict[int, str]:
    values = [(i, finite_number(row.get(metric))) for i, row in enumerate(rows)]
    ranked = [(i, value) for i, value in values if value is not None]
    ranked.sort(key=lambda item: item[1], reverse=higher)
    distinct: list[float] = []
    for _, value in ranked:
        assert value is not None
        if not any(math.isclose(value, seen, rel_tol=1e-12, abs_tol=1e-12) for seen in distinct):
            distinct.append(value)
    best = distinct[0] if distinct else None
    second = distinct[1] if len(distinct) > 1 else None
    result: dict[int, str] = {}
    for i, value in values:
        text = format_value(value, metric)
        if value is not None and best is not None and math.isclose(value, best, rel_tol=1e-12, abs_tol=1e-12):
            text = f"**{text}**"
        elif value is not None and second is not None and math.isclose(value, second, rel_tol=1e-12, abs_tol=1e-12):
            text = f"<u>{text}</u>"
        result[i] = text
    return result


def render_markdown(rows_by_scope: dict[str, list[dict[str, Any]]], source: Path) -> str:
    lines = [
        "# Full-dataset shared-detector evaluation",
        "",
        "All methods in the detector tables use the same shared HaWoR-YOLO detections. "
        "Best is **bold** and second-best is <u>underlined</u>, ranked within each dataset and hand scope.",
        "",
        "HandFlow MPVPE is reconstructed from its predicted MANO pose, shape, and translation. "
        "For HandFlow, camera metrics use `camera_shared_detector`; W/WA use "
        "`c0_shared_detector` with the same GT extrinsics protocol as the other methods. "
        "Its native ViPE-world metrics remain in the source aggregate and are not mixed into this table.",
        "",
        f"Baseline source: `{source}`",
        "",
    ]
    headers = ["Dataset", "Method", *[title for title, _, _ in METRICS]]
    for scope, title in SCOPE_TITLES:
        lines.extend((f"## {title}", ""))
        scope_rows = rows_by_scope[scope]
        datasets = list(dict.fromkeys(str(row["dataset"]) for row in scope_rows))
        for dataset in datasets:
            rows = [row for row in scope_rows if row["dataset"] == dataset]
            rows.sort(key=lambda row: METHOD_ORDER.get(display_method(row), 999))
            rank_maps = {
                metric: ranked_cells(rows, metric, higher)
                for _, metric, higher in METRICS
            }
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for i, row in enumerate(rows):
                cells = [dataset, display_method(row)]
                cells.extend(rank_maps[metric][i] for _, metric, _ in METRICS)
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-table-json", type=Path, required=True)
    parser.add_argument("--handflow-aggregate", type=Path, action="append", required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument(
        "--method",
        dest="methods",
        action="append",
        choices=tuple(METHOD_ORDER),
        help=(
            "Keep only this display method; may be repeated. The default keeps "
            "every method in the shared table plus HandFlow."
        ),
    )
    args = parser.parse_args()

    shared = json.loads(args.shared_table_json.read_text(encoding="utf-8"))
    detector = shared["tables"]["detector"]
    both_rows = [dict(row, hand="both", display_hand="Both") for row in detector["rows"]]
    per_hand_rows = [dict(row) for row in detector["per_hand_rows"]]
    handflow_payloads = []
    for aggregate in args.handflow_aggregate:
        rows, payload = handflow_rows(aggregate.resolve())
        handflow_payloads.append(payload)
        both_rows.append(rows[0])
        per_hand_rows.extend(rows[1:])

    rows_by_scope = {
        "both": both_rows,
        "left": [row for row in per_hand_rows if row.get("hand") == "left"],
        "right": [row for row in per_hand_rows if row.get("hand") == "right"],
    }
    if args.methods:
        selected = set(args.methods)
        rows_by_scope = {
            scope: [row for row in rows if display_method(row) in selected]
            for scope, rows in rows_by_scope.items()
        }
        missing = {
            method
            for method in selected
            if not any(
                display_method(row) == method
                for rows in rows_by_scope.values()
                for row in rows
            )
        }
        if missing:
            raise ValueError(f"Requested methods are absent from inputs: {sorted(missing)}")
    output_prefix = args.output_prefix.resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    md_path = output_prefix.with_suffix(".md")
    json_path = output_prefix.with_suffix(".json")
    md_path.write_text(render_markdown(rows_by_scope, args.shared_table_json.resolve()), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "schema": "ego_full_shared_detector_with_handflow_v2_gt_ext_c0",
                "baseline_source": str(args.shared_table_json.resolve()),
                "handflow_sources": [str(path.resolve()) for path in args.handflow_aggregate],
                "rows": rows_by_scope,
                "handflow_aggregates": handflow_payloads,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(md_path)
    print(json_path)


if __name__ == "__main__":
    main()
