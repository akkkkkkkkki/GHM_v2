#!/usr/bin/env python3
"""Combine ours, HaWoR, and Dyn-HaMR on one filtered gap population."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


WORKSPACE = Path(__file__).resolve().parents[3]
FAIR_ROOT = WORKSPACE / "outputs/hot3d_fair_infill"
DEFAULT_OUTPUT = FAIR_ROOT / "comparisons/dynhamr_ours_hawor_excluding_seq306"
DEFAULT_OURS = DEFAULT_OUTPUT / "ours_epoch14/metrics.json"
DEFAULT_HAWOR = FAIR_ROOT / "hawor_shared_yolo_v1/metrics_all_test_f2ce31ae9e6d.json"
DEFAULT_HMP = FAIR_ROOT / "dynhamr_full_shared_yolo_v1/metrics_excluding_seq306/hmp/metrics.json"
DEFAULT_FULL = FAIR_ROOT / "dynhamr_full_shared_yolo_v1/metrics_excluding_seq306/metrics.json"
ORIGINAL_HAWOR_COMPARISON = FAIR_ROOT / (
    "comparisons/"
    "0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_"
    "wrist_mano0_20260910_221702__epoch14-val_loss_total0.0336__allgap_"
    "dual_input/comparison.md"
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", type=Path, default=DEFAULT_OURS)
    parser.add_argument("--hawor", type=Path, default=DEFAULT_HAWOR)
    parser.add_argument("--hmp", type=Path, default=DEFAULT_HMP)
    parser.add_argument("--full", type=Path, default=DEFAULT_FULL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def method_scopes(
    ours: dict[str, Any],
    hawor: dict[str, Any],
    hmp: dict[str, Any],
    full: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    return {
        "Ours regression": ours["methods"]["regression"],
        "Ours interpolation": ours["methods"]["interpolation"],
        "Ours DDIM": ours["methods"]["ddim"],
        "HaWoR released infiller": hawor["scopes"],
        "Dyn-HaMR Stage-I HMP": hmp["methods"]["hmp"],
        "Dyn-HaMR full": full["methods"]["full"],
    }


def validate(
    ours: dict[str, Any],
    hawor: dict[str, Any],
    hmp: dict[str, Any],
    full: dict[str, Any],
) -> None:
    reports = (ours, hawor, hmp, full)
    hashes = {report["selection"]["selection_sha256"] for report in reports}
    if len(hashes) != 1:
        raise ValueError(f"Selection hashes differ: {hashes}")
    for name, report in zip(("ours", "hawor", "hmp", "full"), reports):
        selection = report["selection"]
        if int(selection["selected_segments"]) != 115 or int(selection["selected_frames"]) != 2201:
            raise ValueError(f"{name} does not use the 115-gap/2201-frame population")
    if ours["selection"].get("subset_sha256") != hawor["selection"].get("subset_sha256"):
        raise ValueError("Ours and HaWoR filtered subset hashes differ")
    for name, report in (("hmp", hmp), ("full", full)):
        if report.get("excluded_sequences") != ["306"]:
            raise ValueError(f"{name} does not declare seq_306 exclusion")


def show(value: Any) -> str:
    return "—" if value is None else f"{float(value):.2f}"


def coverage(valid: int, requested: int) -> str:
    return "—" if requested == 0 else f"{100.0 * valid / requested:.1f}%"


def improvement(candidate: float, baseline: float) -> float:
    return 100.0 * (baseline - candidate) / baseline


def render(result: dict[str, Any]) -> str:
    methods = result["methods"]

    def marked_metric(scopes: dict[str, Any], scope: str, key: str) -> str:
        value = scopes[scope].get(key)
        finite = sorted({
            float(candidate[scope][key])
            for candidate in methods.values()
            if candidate[scope].get(key) is not None
            and math.isfinite(float(candidate[scope][key]))
        })
        rendered = show(value)
        if value is not None and finite and math.isclose(float(value), finite[0]):
            return f"**{rendered}**"
        if value is not None and len(finite) > 1 and math.isclose(float(value), finite[1]):
            return f"<u>{rendered}</u>"
        return rendered

    def marked_coverage(scopes: dict[str, Any], scope: str, numerator: str, denominator: str) -> tuple[str, str]:
        row = scopes[scope]
        valid = int(row[numerator])
        requested = int(row[denominator])
        ratio = valid / requested if requested else 0.0
        ratios = sorted({
            int(candidate[scope][numerator]) / int(candidate[scope][denominator])
            for candidate in methods.values()
            if int(candidate[scope][denominator]) > 0
        }, reverse=True)
        count_text = f"{valid}/{requested}"
        coverage_text = coverage(valid, requested)
        if ratios and math.isclose(ratio, ratios[0]):
            count_text = f"**{count_text}**"
            coverage_text = f"**{coverage_text}**"
        elif len(ratios) > 1 and math.isclose(ratio, ratios[1]):
            count_text = f"<u>{count_text}</u>"
            coverage_text = f"<u>{coverage_text}</u>"
        return count_text, coverage_text

    frame_rows = []
    macro_rows = []
    coverage_rows = []
    allgap_detail_rows = []
    allgap_macro_rows = []
    for label, scopes in methods.items():
        two = scopes["two_sided"]
        all_targets = scopes["all_targets"]
        two_frame_count, two_frame_coverage = marked_coverage(
            scopes, "two_sided", "valid_hand_frames", "requested_hand_frames"
        )
        two_gap_count, two_gap_coverage = marked_coverage(
            scopes, "two_sided", "valid_gaps", "requested_gaps"
        )
        all_frame_count, all_frame_coverage = marked_coverage(
            scopes, "all_targets", "valid_hand_frames", "requested_hand_frames"
        )
        all_gap_count, all_gap_coverage = marked_coverage(
            scopes, "all_targets", "valid_gaps", "requested_gaps"
        )
        frame_rows.append(
            f"| {label} | {two_frame_count} | {two_frame_coverage} "
            f"| {marked_metric(scopes, 'two_sided', 'mpjpe_abs_mm')} "
            f"| {marked_metric(scopes, 'two_sided', 'wrist_l2_mm')} "
            f"| {marked_metric(scopes, 'two_sided', 'mpjpe_root_relative_mm')} "
            f"| {marked_metric(scopes, 'two_sided', 'pa_mpjpe_mm')} "
            f"| {marked_metric(scopes, 'two_sided', 'gap_w_mpjpe_mm')} "
            f"| {marked_metric(scopes, 'two_sided', 'gap_wa_mpjpe_mm')} |"
        )
        macro_rows.append(
            f"| {label} | {two_gap_count} | {two_gap_coverage} "
            f"| {marked_metric(scopes, 'two_sided', 'gap_macro_mpjpe_abs_mm')} "
            f"| {marked_metric(scopes, 'two_sided', 'gap_macro_wrist_l2_mm')} "
            f"| {marked_metric(scopes, 'two_sided', 'gap_macro_mpjpe_root_relative_mm')} "
            f"| {marked_metric(scopes, 'two_sided', 'gap_macro_pa_mpjpe_mm')} "
            f"| {marked_metric(scopes, 'two_sided', 'gap_macro_w_mpjpe_mm')} "
            f"| {marked_metric(scopes, 'two_sided', 'gap_macro_wa_mpjpe_mm')} |"
        )
        coverage_rows.append(
            f"| {label} | {all_frame_count} | {all_frame_coverage} "
            f"| {all_gap_count} | {all_gap_coverage} "
            f"| {marked_metric(scopes, 'all_targets', 'mpjpe_abs_mm')} |"
        )
        allgap_detail_rows.append(
            f"| {label} | {all_frame_count} | {all_frame_coverage} | {all_gap_count} "
            f"| {marked_metric(scopes, 'all_targets', 'mpjpe_abs_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'wrist_l2_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'mpjpe_root_relative_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'pa_mpjpe_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'gap_w_mpjpe_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'gap_wa_mpjpe_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'boundary_velocity_error_mm')} |"
        )
        allgap_macro_rows.append(
            f"| {label} | {all_gap_count} | {all_gap_coverage} "
            f"| {marked_metric(scopes, 'all_targets', 'gap_macro_mpjpe_abs_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'gap_macro_wrist_l2_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'gap_macro_mpjpe_root_relative_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'gap_macro_pa_mpjpe_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'gap_macro_w_mpjpe_mm')} "
            f"| {marked_metric(scopes, 'all_targets', 'gap_macro_wa_mpjpe_mm')} |"
        )

    ours = methods["Ours regression"]["two_sided"]
    hawor = methods["HaWoR released infiller"]["two_sided"]
    full = methods["Dyn-HaMR full"]["two_sided"]
    hmp = methods["Dyn-HaMR Stage-I HMP"]["two_sided"]
    return "\n".join(
        [
            "# Ours、HaWoR 与 Dyn-HaMR gap infill 汇总",
            "",
            "评测采用 shared-detector HOT3D test 右手出画协议。聚合前，所有方法都排除 "
            "`seq_306` [126, 133)。",
            "",
            "Ours 使用 `epoch14-val_loss_total0.0336.ckpt`，与指定的 HaWoR 对比文件一致；"
            "DDIM 是 seeds 1234/2345/3456 的均值。",
            "",
            "表格标记：**粗体为最优**，<u>下划线为第二名</u>；误差越低越好，coverage 越高越好。",
            "",
            "## 相同请求集合：two-sided gaps",
            "",
            "请求集合为 62 个 gap / 946 个目标手帧。Accuracy 只在有限预测上计算，"
            "因此必须同时报告 coverage。",
            "",
            "### 帧加权",
            "",
            "| Method | Valid/Requested frames | Coverage | C0 MPJPE | Wrist L2 | Root-rel MPJPE | PA-MPJPE | Gap-W | Gap-WA |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *frame_rows,
            "",
            "### 等 gap macro",
            "",
            "每个可评连续 gap 权重相同。HaWoR 只在 60/62 个 gap 上有效，"
            "其 macro accuracy 以这 60 个 gap 为条件。",
            "",
            "| Method | Valid/Requested gaps | Coverage | C0 MPJPE | Wrist L2 | Root-rel MPJPE | PA-MPJPE | Gap-W | Gap-WA |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *macro_rows,
            "",
            "W 至少需要两个有效帧：ours/HMP/full 使用 59 个 gap，HaWoR 使用 57 个；"
            "WA 分别使用 62 和 60 个。",
            "",
            "## 完整 all-gap coverage",
            "",
            "请求集合为 115 个 gap / 2201 个目标手帧。C0 列以各方法的有效预测为条件，"
            "不能作为 matched-support 排名。",
            "",
            "| Method | Valid/Requested frames | Frame coverage | Valid/Requested gaps | Gap coverage | Conditional C0 MPJPE |",
            "|---|---:|---:|---:|---:|---:|",
            *coverage_rows,
            "",
            "## All-gap 完整数值：Ours、HaWoR 与 Dyn-HaMR",
            "",
            "请求分母统一为剩余的 115 个 gap / 2201 个目标手帧。Ours 为 100% "
            "coverage；HaWoR 和 Dyn-HaMR 的误差只在各自有效预测上计算，必须结合 coverage 解读。",
            "",
            "### 帧加权 accuracy",
            "",
            "| Method | Valid/Requested frames | Coverage | Valid/Requested gaps | C0 MPJPE | Wrist L2 | Root-rel MPJPE | PA-MPJPE | Gap-W | Gap-WA | Boundary vel. |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *allgap_detail_rows,
            "",
            "### 等 gap macro accuracy",
            "",
            "每个可评 gap 等权。HaWoR 与 Dyn-HaMR 的 macro 仍是条件结果：未预测的 gap "
            "保留在 coverage 分母中，但不进入误差均值。",
            "",
            "| Method | Valid/Requested gaps | Coverage | C0 MPJPE | Wrist L2 | Root-rel MPJPE | PA-MPJPE | Gap-W | Gap-WA |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *allgap_macro_rows,
            "",
            "## 结论",
            "",
            f"- Ours regression 的 two-sided C0 最低：帧加权 "
            f"{ours['mpjpe_abs_mm']:.2f} mm，等 gap "
            f"{ours['gap_macro_mpjpe_abs_mm']:.2f} mm。",
            f"- 相比 Dyn-HaMR full，ours 的 C0 在帧加权下降 "
            f"{improvement(ours['mpjpe_abs_mm'], full['mpjpe_abs_mm']):.1f}%；"
            f"等 gap 下降 "
            f"{improvement(ours['gap_macro_mpjpe_abs_mm'], full['gap_macro_mpjpe_abs_mm']):.1f}%。",
            f"- 相比 HaWoR 的有效预测，ours 的 C0 在两种聚合下均下降 "
            f"{improvement(ours['mpjpe_abs_mm'], hawor['mpjpe_abs_mm']):.1f}%；"
            "ours 还覆盖了 HaWoR 缺失的两个 two-sided gap。",
            f"- 排除异常 gap 后，Full 相比 Stage-I HMP 明显改善：帧加权 "
            f"{hmp['mpjpe_abs_mm']:.2f} → {full['mpjpe_abs_mm']:.2f} mm，"
            f"等 gap {hmp['gap_macro_mpjpe_abs_mm']:.2f} → "
            f"{full['gap_macro_mpjpe_abs_mm']:.2f} mm。",
            "",
            "## 口径说明",
            "",
            "- 所有方法使用相同的冻结 target/observation masks。Ours 和 Dyn-HaMR "
            "读取缓存 HaMeR observation；HaWoR 使用相同 shared detector boxes 和其发布的 RGB regressor。",
            "- Dyn-HaMR HMP/full 只输出 two-sided gaps，所以 all-gap coverage 为 "
            "62/115；没有按预测成功与否筛选测试集。",
            "- 指定 HaWoR 报告中的 GT-bbox 部分属于 oracle-input ablation，"
            "不放入主对比表。",
            "",
            f"原始 HaWoR 对比：`{result['sources']['original_hawor_comparison']}`",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    paths = {key: getattr(args, key).expanduser().resolve() for key in ("ours", "hawor", "hmp", "full")}
    reports = {key: read_json(path) for key, path in paths.items()}
    validate(reports["ours"], reports["hawor"], reports["hmp"], reports["full"])
    methods = method_scopes(reports["ours"], reports["hawor"], reports["hmp"], reports["full"])
    result = {
        "schema": "dynhamr_ours_hawor_filtered_gap_comparison_v1",
        "exclusion": {
            "seq": "306",
            "start": 126,
            "end_exclusive": 133,
            "reason": "user-requested exclusion of catastrophic Dyn-HaMR full gap",
            "applied_to_every_method": True,
        },
        "population": {
            "all_targets": {"gaps": 115, "hand_frames": 2201},
            "two_sided": {"gaps": 62, "hand_frames": 946},
        },
        "selection_sha256": reports["ours"]["selection"]["selection_sha256"],
        "subset_sha256": reports["ours"]["selection"]["subset_sha256"],
        "ours_checkpoint": reports["ours"]["checkpoint"],
        "sources": {
            **{key: str(path) for key, path in paths.items()},
            "original_hawor_comparison": str(ORIGINAL_HAWOR_COMPARISON),
        },
        "methods": methods,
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
    print(output / "comparison.md")


if __name__ == "__main__":
    main()
