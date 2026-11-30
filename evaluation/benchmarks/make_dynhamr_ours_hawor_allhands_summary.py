#!/usr/bin/env python3
"""Combine all-hand fair-infill reports on one frozen HOT3D manifest."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


BASE_METHOD_ORDER = (
    ("Ours regression", "ours", "regression"),
    ("Ours interpolation", "ours", "interpolation"),
    ("Ours DDIM", "ours", "ddim"),
    ("HaWoR released infiller", "hawor", None),
    ("Dyn-HaMR Stage-I HMP", "hmp", "hmp"),
    ("Dyn-HaMR full", "full", "full"),
)
SCOPES = ("primary_anchored", "all_targets", "left", "right", "two_sided")
SCOPE_LABELS = {
    "primary_anchored": "主要 infill（至少一个同手 anchor）",
    "all_targets": "全部左右手 gaps",
    "left": "左手 gaps",
    "right": "右手 gaps",
    "two_sided": "有双侧 anchor 的 gaps",
}
FRAME_METRICS = (
    ("C0 MPJPE", "mpjpe_abs_mm"),
    ("Wrist L2", "wrist_l2_mm"),
    ("Root-rel MPJPE", "mpjpe_root_relative_mm"),
    ("PA-MPJPE", "pa_mpjpe_mm"),
    ("Gap-W", "gap_w_mpjpe_mm"),
    ("Gap-WA", "gap_wa_mpjpe_mm"),
    ("Boundary vel.", "boundary_velocity_error_mm"),
)
MACRO_METRICS = (
    ("C0 MPJPE", "gap_macro_mpjpe_abs_mm"),
    ("Wrist L2", "gap_macro_wrist_l2_mm"),
    ("Root-rel MPJPE", "gap_macro_mpjpe_root_relative_mm"),
    ("PA-MPJPE", "gap_macro_pa_mpjpe_mm"),
    ("Gap-W", "gap_macro_w_mpjpe_mm"),
    ("Gap-WA", "gap_macro_wa_mpjpe_mm"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--hawor", type=Path, required=True)
    parser.add_argument("--hmp", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument(
        "--handflow",
        type=Path,
        help="Optional frozen-mask HandFlow metrics.json from the fair scorer.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def method_scopes(reports: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    methods: dict[str, dict[str, Any]] = {}
    method_order = list(BASE_METHOD_ORDER)
    if "handflow" in reports:
        method_order.insert(3, ("HandFlow", "handflow", None))
    for label, source, method in method_order:
        report = reports[source]
        methods[label] = report["scopes"] if method is None else report["methods"][method]
    return methods


def validate(reports: dict[str, dict[str, Any]], methods: dict[str, dict[str, Any]]) -> None:
    selection_hashes = {
        str(report.get("selection", {}).get("selection_sha256"))
        for report in reports.values()
    }
    if len(selection_hashes) != 1 or "None" in selection_hashes:
        raise ValueError(f"Selection hashes differ: {selection_hashes}")

    exclusions = {
        json.dumps(report.get("exclusion"), sort_keys=True)
        for report in reports.values()
    }
    if len(exclusions) != 1:
        raise ValueError(f"Exclusions differ between methods: {exclusions}")

    for name in ("ours", "hawor", "handflow"):
        if name not in reports:
            continue
        hands = sorted(reports[name].get("target_hands", []))
        if hands != ["left", "right"]:
            raise ValueError(f"{name} target_hands is {hands}, expected left + right")

    for scope in SCOPES:
        requested = {
            (
                int(scopes[scope]["requested_gaps"]),
                int(scopes[scope]["requested_hand_frames"]),
            )
            for scopes in methods.values()
        }
        if len(requested) != 1:
            raise ValueError(f"Requested population differs for {scope}: {requested}")


def finite_values(
    methods: dict[str, dict[str, Any]], scope: str, key: str, *, reverse: bool = False
) -> list[float]:
    return sorted(
        {
            float(scopes[scope][key])
            for scopes in methods.values()
            if scopes[scope].get(key) is not None
            and math.isfinite(float(scopes[scope][key]))
        },
        reverse=reverse,
    )


def mark(value: Any, ranking: list[float], rendered: str) -> str:
    if value is None:
        return rendered
    number = float(value)
    if ranking and math.isclose(number, ranking[0]):
        return f"**{rendered}**"
    if len(ranking) > 1 and math.isclose(number, ranking[1]):
        return f"<u>{rendered}</u>"
    return rendered


def metric_cell(
    methods: dict[str, dict[str, Any]], scopes: dict[str, Any], scope: str, key: str
) -> str:
    value = scopes[scope].get(key)
    rendered = "—" if value is None else f"{float(value):.2f}"
    return mark(value, finite_values(methods, scope, key), rendered)


def coverage_cells(
    methods: dict[str, dict[str, Any]],
    scopes: dict[str, Any],
    scope: str,
    valid_key: str,
    requested_key: str,
) -> tuple[str, str]:
    row = scopes[scope]
    valid, requested = int(row[valid_key]), int(row[requested_key])
    ratio = valid / requested if requested else None
    rankings = sorted(
        {
            int(candidate[scope][valid_key]) / int(candidate[scope][requested_key])
            for candidate in methods.values()
            if int(candidate[scope][requested_key])
        },
        reverse=True,
    )
    count = f"{valid}/{requested}"
    percent = "—" if ratio is None else f"{100.0 * ratio:.1f}%"
    return mark(ratio, rankings, count), mark(ratio, rankings, percent)


def render_table(
    methods: dict[str, dict[str, Any]],
    scope: str,
    *,
    macro: bool,
) -> list[str]:
    metric_defs = MACRO_METRICS if macro else FRAME_METRICS
    valid_key = "valid_gaps" if macro else "valid_hand_frames"
    requested_key = "requested_gaps" if macro else "requested_hand_frames"
    head = ["Method", "Valid/Requested", "Coverage", *(label for label, _ in metric_defs)]
    lines = [
        "| " + " | ".join(head) + " |",
        "|---|" + "|".join("---:" for _ in head[1:]) + "|",
    ]
    for label, scopes in methods.items():
        count, percent = coverage_cells(
            methods, scopes, scope, valid_key, requested_key
        )
        cells = [
            label,
            count,
            percent,
            *(metric_cell(methods, scopes, scope, key) for _, key in metric_defs),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render(result: dict[str, Any]) -> str:
    methods = result["methods"]
    lines = [
        "# HOT3D 左右手 gap infill 汇总",
        "",
        "所有方法使用同一个 frozen shared-YOLO target/observation manifest。"
        "请求集合同时包含左手和右手；单位均为 mm。",
        "",
        "**粗体为最优**，<u>下划线为第二名</u>。误差越低越好，coverage 越高越好。"
        "误差只聚合有限预测，因此低 coverage 方法需结合 coverage 解读。",
        "",
    ]
    for item in result["exclusions"]:
        lines.extend(
            [
                f"共同排除：`seq_{item['seq']}` {item['side']} "
                f"`[{item['start']}, {item['end_exclusive']})`，"
                f"共 {item['end_exclusive'] - item['start']} 个目标手帧。",
                "",
            ]
        )
    if result["full_extreme_gaps"]:
        lines.extend(
            [
                "> Dyn-HaMR full 数值审计：以下有限预测仍明显发散，当前正式口径保留它们：",
                "> "
                + "；".join(
                    f"seq_{row['seq']} [{row['start']}, {row['end_exclusive']}) "
                    f"C0 MPJPE={row['mpjpe_abs_mm']:.2f} mm"
                    for row in result["full_extreme_gaps"]
                )
                + "。",
                "",
            ]
        )
    for scope in SCOPES:
        population = result["population"][scope]
        lines.extend(
            [
                f"## {SCOPE_LABELS[scope]}",
                "",
                f"请求集合：{population['gaps']} 个 gap / "
                f"{population['hand_frames']} 个目标手帧。",
                "",
                "### 帧加权",
                "",
                *render_table(methods, scope, macro=False),
                "",
                "### 等 gap 加权",
                "",
                "每个存在有限预测的连续 gap 权重相同。",
                "",
                *render_table(methods, scope, macro=True),
                "",
            ]
        )
    lines.extend(
        [
            "## 口径说明",
            "",
            "- Ours regression/interpolation/DDIM、HaWoR"
            + (" 与 HandFlow" if "HandFlow" in methods else "")
            + " 请求全部左右手 gap。",
            (
                "- Ours 在至少有一个同手 anchor 的支持上覆盖 "
                f"{methods['Ours regression']['all_targets']['valid_hand_frames']}/"
                f"{methods['Ours regression']['all_targets']['requested_hand_frames'] - methods['Ours regression']['no_anchor']['requested_hand_frames']} 帧、"
                f"{methods['Ours regression']['all_targets']['valid_gaps']}/"
                f"{methods['Ours regression']['all_targets']['requested_gaps'] - methods['Ours regression']['no_anchor']['requested_gaps']} gaps；"
                f"整体 coverage 的缺口来自 {methods['Ours regression']['no_anchor']['requested_gaps']} 个左手 no-anchor gap / "
                f"{methods['Ours regression']['no_anchor']['requested_hand_frames']} 帧。"
            ),
            "- Dyn-HaMR Stage-I HMP/full 需要目标 gap 两侧都有可见 anchor；"
            "不满足条件的 gap 保留在 all/left/right coverage 分母中。",
            *(
                [
                    "- HandFlow 使用官方 checkpoint；目标帧从共享检测条件中强制清除，"
                    "未受影响的序列复用经过逐序列验证的 seed-0 缓存。"
                ]
                if "HandFlow" in methods
                else []
            ),
            "- DDIM 汇总 seeds 1234、2345、3456。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    paths: dict[str, Path] = {
        key: getattr(args, key).expanduser().resolve()
        for key in ("ours", "hawor", "hmp", "full")
    }
    if args.handflow is not None:
        paths["handflow"] = args.handflow.expanduser().resolve()
    reports = {key: read_json(path) for key, path in paths.items()}
    methods = method_scopes(reports)
    validate(reports, methods)
    first = next(iter(methods.values()))
    population = {
        scope: {
            "gaps": int(first[scope]["requested_gaps"]),
            "hand_frames": int(first[scope]["requested_hand_frames"]),
        }
        for scope in SCOPES
    }
    result = {
        "schema": (
            "dynhamr_ours_hawor_handflow_allhands_comparison_v2"
            if "handflow" in reports
            else "dynhamr_ours_hawor_allhands_comparison_v1"
        ),
        "selection_sha256": reports["ours"]["selection"]["selection_sha256"],
        "target_hands": ["left", "right"],
        "exclusions": (
            [reports["ours"]["exclusion"]]
            if reports["ours"].get("exclusion") is not None
            else []
        ),
        "population": population,
        "sources": {key: str(path) for key, path in paths.items()},
        "methods": methods,
        "full_extreme_gaps": sorted(
            [
                row
                for row in reports["full"].get("full_two_sided_gap_mpjpe", [])
                if row.get("mpjpe_abs_mm") is not None
                and float(row["mpjpe_abs_mm"]) > 10_000.0
            ],
            key=lambda row: float(row["mpjpe_abs_mm"]),
            reverse=True,
        ),
    }
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rendered = render(result)
    (output / "comparison.md").write_text(rendered, encoding="utf-8")
    (output / "final_summary.md").write_text(rendered, encoding="utf-8")
    print(output / "final_summary.md")


if __name__ == "__main__":
    main()
