#!/usr/bin/env python3
"""Make ranked all333 or held-out common70 tables from official-v7 reports."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.model_metrics import HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA
from script.eval_metrics.shared_detector_protocol import METRIC_KEYS, weighted_average


DEFAULT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/hot3d333_official_v7"
)
DEFAULT_COMMON70_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/handflow_hot3d_common70"
)
METHODS = (
    ("Ours", "ours_all333.json"),
    ("HaMeR", "hamer_all333.json"),
    ("HaWoR", "hawor_all333.json"),
    ("WiLoR", "wilor_all333.json"),
    ("HandFlow", "handflow_all333.json"),
    ("ACE-Ego-Hand", "ace_all333.json"),
)
COLUMNS = (
    ("valid_hand_frames", "Valid", None),
    ("mpvpe_abs_mm", "MPVPE ↓", False),
    ("mpjpe_abs_mm", "Cam MPJPE ↓", False),
    ("mpjpe_root_relative_mm", "Root MPJPE ↓", False),
    ("pa_mpjpe_mm", "PA-MPJPE ↓", False),
    ("w_mpjpe_mm", "W (C0) ↓", False),
    ("wa_mpjpe_mm", "WA (C0) ↓", False),
    ("cam_rte_percent", "Cam RTE (%) ↓", False),
    ("cam_accel_error_mps2", "Accel. ↓", False),
    ("pa_joint_auc_0_50", "PA-AUC ↑", True),
)


def load_report(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    seqs = payload.get("seqs", [])
    if len(seqs) != 333 or len(set(map(str, seqs))) != 333:
        raise ValueError(f"{path} is not a unique all333 report")
    if payload.get("gt_geometry_schema") != HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA:
        raise ValueError(f"{path} does not use official HOT3D v7 GT")
    return payload


def scopes(
    payload: dict[str, Any], selected_seqs: set[str] | None
) -> dict[str, dict[str, Any]]:
    if selected_seqs is None and isinstance(payload.get("per_hand"), dict):
        left = payload["per_hand"]["left"]
        right = payload["per_hand"]["right"]
        both = payload["aggregate"]
    else:
        rows = [
            row
            for row in payload["per_seq"]
            if selected_seqs is None
            or str(row.get("seq", row.get("sequence"))) in selected_seqs
        ]
        expected = 333 if selected_seqs is None else len(selected_seqs)
        if len(rows) != expected:
            raise ValueError(
                f"{payload.get('method', payload.get('baseline'))}: expected "
                f"{expected} selected rows, got {len(rows)}"
            )
        both = weighted_average(rows, METRIC_KEYS)
        left = weighted_average([row["per_hand"]["left"] for row in rows], METRIC_KEYS)
        right = weighted_average([row["per_hand"]["right"] for row in rows], METRIC_KEYS)
    return {"both": both, "left": left, "right": right}


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def rank_styles(rows: list[dict[str, Any]], key: str, higher: bool) -> dict[str, int]:
    values = [(row["method"], float(row[key])) for row in rows if finite(row.get(key))]
    values.sort(key=lambda item: item[1], reverse=higher)
    ranks: dict[str, int] = {}
    rank = 0
    previous = None
    for index, (method, value) in enumerate(values, 1):
        if previous is None or not math.isclose(value, previous, rel_tol=1e-9, abs_tol=1e-12):
            rank = index
            previous = value
        ranks[method] = rank
    return ranks


def show(value: Any, key: str, rank: int | None) -> str:
    if not finite(value):
        return "—"
    if key == "valid_hand_frames":
        return str(int(value))
    precision = 4 if key == "pa_joint_auc_0_50" else 2
    text = f"{float(value):.{precision}f}"
    if rank == 1:
        return f"**{text}**"
    if rank == 2:
        return f"<u>{text}</u>"
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--selection", choices=("all333", "common70"), default="all333")
    parser.add_argument("--common70-root", type=Path, default=DEFAULT_COMMON70_ROOT)
    parser.add_argument(
        "--ours-report",
        type=Path,
        help="Override the default ours_all333.json (for example, step340k).",
    )
    parser.add_argument("--ours-checkpoint-label", default="step00320000")
    parser.add_argument("--out-prefix", type=Path)
    args = parser.parse_args()
    selected_seqs = None
    if args.selection == "common70":
        selected_seqs = {
            path.name.removeprefix("seq_")
            for path in args.common70_root.glob("seq_*")
            if path.is_dir()
        }
        if len(selected_seqs) != 70:
            raise ValueError(
                f"Expected 70 common70 sequence directories, got {len(selected_seqs)}"
            )
    num_sequences = 333 if selected_seqs is None else 70
    reports = []
    for name, filename in METHODS:
        path = args.ours_report if name == "Ours" and args.ours_report else args.root / filename
        reports.append((name, path, load_report(path)))
    rows_by_scope: dict[str, list[dict[str, Any]]] = {name: [] for name in ("both", "left", "right")}
    sources = {}
    for method, path, report in reports:
        sources[method] = str(path)
        for scope, metrics in scopes(report, selected_seqs).items():
            rows_by_scope[scope].append({"method": method, **metrics})

    prefix = args.out_prefix or args.root / (
        f"hot3d_{args.selection}_official_v7_shared_detector"
    )
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")
    payload = {
        "kind": f"hot3d-{args.selection}-official-v7-ranked-table",
        "dataset": "HOT3D/test",
        "selection": args.selection,
        "num_sequences": num_sequences,
        "gt_geometry_schema": HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA,
        "gt_target": "v7 original pre-refit MANO parameters decoded with official corrected left shapedirs",
        "prediction_policy": "each method's native prediction output is unchanged",
        "bbox_protocol": "shared HaWoR-YOLO detector",
        "sources": sources,
        "tables": rows_by_scope,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    lines = [
        f"# HOT3D Clips {args.selection} — official v7 GT / shared detector",
        "",
        "所有方法保持各自原生预测方式；只将比较 target 统一为 refit 前的 v7 original-GT MANO joints（左手用 official corrected shapedirs 解码）。",
        "",
        "检测框统一复用 shared HaWoR-YOLO detector。**最佳**，<u>第二名</u>；HandFlow 没有 mesh，ACE 本次只做 joint-GT 重评分，因此 MPVPE 记为 —。",
    ]
    for scope, title in (("both", "Both"), ("left", "Left"), ("right", "Right")):
        rows = rows_by_scope[scope]
        ranks = {
            key: rank_styles(rows, key, bool(higher))
            for key, _, higher in COLUMNS
            if higher is not None
        }
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Method | " + " | ".join(label for _, label, _ in COLUMNS) + " |",
                "|---|" + "|".join("---:" for _ in COLUMNS) + "|",
            ]
        )
        for row in rows:
            cells = []
            for key, _, higher in COLUMNS:
                rank = None if higher is None else ranks[key].get(row["method"])
                cells.append(show(row.get(key), key, rank))
            lines.append(f"| {row['method']} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- GT schema: `{HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA}`",
            f"- Ours checkpoint: {args.ours_checkpoint_label}",
            "- HaMeR 与 HandFlow：复用既有 all333 prediction geometry；HaWoR 与 WiLoR：因旧缓存无 joints，重新推理。",
            "- ACE-Ego-Hand：复用 480×480 native tiled inference 的前 149 帧；预测 geometry 不变，仅替换 official joint target。",
            (
                "- common70 selection：HandFlow 官方 held-out 的 5 个 recordings，共 70 clips；"
                "直接从同一 all333 per-sequence cache 严格筛选。"
                if args.selection == "common70"
                else "- all333 selection：HOT3D Clips test 全量 333 clips。"
            ),
            f"- Machine-readable table: `{json_path}`",
            "",
        ]
    )
    md_path.write_text("\n".join(lines))
    print(md_path)
    print(json_path)


if __name__ == "__main__":
    main()
