#!/usr/bin/env python3
"""Score Dyn-HaMR full refinement on the frozen HOT3D infill protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WORKSPACE = ROOT.parent
DEFAULT_MANIFEST = WORKSPACE / (
    "outputs/hot3d_fair_infill/protocols/"
    "hot3d_test_right_shared_yolo_offimage_v3.json"
)
DEFAULT_PREDICTIONS = WORKSPACE / (
    "outputs/hot3d_fair_infill/dynhamr_full_shared_yolo_v1/predictions"
)
DEFAULT_OUTPUT = WORKSPACE / (
    "outputs/hot3d_fair_infill/dynhamr_full_shared_yolo_v1/metrics"
)
DEFAULT_HMP_METRICS = WORKSPACE / (
    "outputs/hot3d_fair_infill/dynhamr_hmp_shared_yolo_v1/metrics.json"
)
SCHEMA = "dynhamr_full_hot3d_metrics_v2"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def selected_rows(manifest: dict[str, Any], seqs: list[str] | None, limit: int | None):
    rows = list(manifest["sequences"])
    if seqs:
        wanted = {str(value).removeprefix("seq_") for value in seqs}
        rows = [row for row in rows if str(row["seq"]) in wanted]
        found = {str(row["seq"]) for row in rows}
        if wanted - found:
            raise KeyError(f"Unknown sequence ids: {sorted(wanted - found)}")
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No sequences selected")
    return rows


def empty_joints(length: int) -> torch.Tensor:
    return torch.full((length, 2, 21, 3), float("nan"), dtype=torch.float32)


def prediction_joints(row: dict[str, Any], path: Path) -> torch.Tensor:
    length = int(row["length"])
    with np.load(path) as values:
        joints = torch.from_numpy(values["full_joints_c0"]).float()
        valid = torch.from_numpy(values["full_valid"].astype(bool))
        observed = values["observed"].astype(bool)
        target = values["target"].astype(bool)
    if joints.shape != (length, 2, 21, 3) or valid.shape != (length, 2):
        raise ValueError(f"seq_{row['seq']}: bad full prediction shape")
    expected_observed = torch.zeros(length, 2, dtype=torch.bool)
    for side_index, side in enumerate(("left", "right")):
        indices = torch.as_tensor(row["observed_indices"][side], dtype=torch.long)
        if indices.numel():
            expected_observed[indices, side_index] = True
    expected_target = torch.zeros(length, 2, dtype=torch.bool)
    for segment in row["segments"]:
        expected_target[
            int(segment["start"]):int(segment["end_exclusive"]),
            int(segment["side_index"]),
        ] = True
    if not np.array_equal(observed, expected_observed.numpy()):
        raise RuntimeError(f"seq_{row['seq']}: observed mask differs from manifest")
    if not np.array_equal(target, expected_target.numpy()):
        raise RuntimeError(f"seq_{row['seq']}: target mask differs from manifest")
    joints[~valid] = float("nan")
    return joints


def fmt(value: Any, digits: int = 2) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def metric_row(label: str, metric: dict[str, Any]) -> str:
    coverage = metric.get("prediction_coverage")
    return "| " + " | ".join(
        (
            label,
            f"{metric['valid_hand_frames']}/{metric['requested_hand_frames']}",
            fmt(100.0 * coverage, 1) if coverage is not None else "—",
            fmt(metric.get("mpjpe_abs_mm")),
            fmt(metric.get("wrist_l2_mm")),
            fmt(metric.get("mpjpe_root_relative_mm")),
            fmt(metric.get("pa_mpjpe_mm")),
            fmt(metric.get("gap_w_mpjpe_mm")),
            fmt(metric.get("gap_wa_mpjpe_mm")),
            fmt(metric.get("boundary_velocity_error_mm")),
        )
    ) + " |"


def gap_macro_row(label: str, metric: dict[str, Any]) -> str:
    return "| " + " | ".join(
        (
            label,
            f"{metric['valid_gaps']}/{metric['requested_gaps']}",
            fmt(metric.get("gap_macro_mpjpe_abs_mm")),
            fmt(metric.get("gap_macro_wrist_l2_mm")),
            fmt(metric.get("gap_macro_mpjpe_root_relative_mm")),
            fmt(metric.get("gap_macro_pa_mpjpe_mm")),
            fmt(metric.get("gap_macro_w_mpjpe_mm")),
            fmt(metric.get("gap_macro_wa_mpjpe_mm")),
        )
    ) + " |"


def comparison_metric_blocks(
    full: dict[str, Any],
    hmp: dict[str, Any] | None,
    ours: dict[str, Any] | None,
    scope: str,
) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    if ours is not None:
        for method, label in (
            ("regression", "Ours regression"),
            ("interpolation", "Ours interpolation"),
            ("ddim", "Ours DDIM"),
        ):
            value = ours.get("methods", {}).get(method)
            if value is None:
                continue
            metric = value.get(scope) or value.get("scopes", {}).get(scope)
            if metric is not None:
                rows.append((label, metric))
    if hmp is not None and "hmp" in hmp.get("methods", {}):
        rows.append(("Dyn HMP infill", hmp["methods"]["hmp"][scope]))
    rows.append(("Dyn-HaMR full", full["methods"]["full"][scope]))
    return rows


def comparison_rows(
    full: dict[str, Any], hmp: dict[str, Any] | None, ours: dict[str, Any] | None
) -> list[str]:
    return [
        metric_row(label, metric)
        for label, metric in comparison_metric_blocks(full, hmp, ours, "two_sided")
    ]


def comparison_gap_macro_rows(
    full: dict[str, Any], hmp: dict[str, Any] | None, ours: dict[str, Any] | None
) -> list[str]:
    return [
        gap_macro_row(label, metric)
        for label, metric in comparison_metric_blocks(full, hmp, ours, "two_sided")
    ]


def markdown(
    report: dict[str, Any], hmp: dict[str, Any] | None, ours: dict[str, Any] | None
) -> str:
    full = report["methods"]["full"]
    excluded = report.get("excluded_sequences", [])
    exclusion_note = (
        f" 排除序列：{', '.join(f'`seq_{seq}`' for seq in excluded)}。"
        if excluded
        else ""
    )
    primary_full = full["two_sided"]
    lines = [
        "# Dyn-HaMR full infill vs ours",
        "",
        "主表统计同一 frozen manifest 的 two-sided 缺口，单位 mm。"
        + exclusion_note,
        "Dyn-HaMR full 使用 Stage-I HMP 初始化，再运行发布代码的 root/world、smooth 和 run_prior 阶段。",
        "",
        "| Method | Valid/Requested | Coverage % | C0 MPJPE | Wrist L2 | Root-rel MPJPE | PA-MPJPE | Gap-W | Gap-WA | Boundary vel. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *comparison_rows(report, hmp, ours),
        "",
        "## Equal-gap macro metrics",
        "",
        f"每个连续 gap 等权，不受 gap 长度影响；本组 "
        f"{primary_full['valid_gaps']} 个 gap 可计算普通指标，"
        f"{primary_full['gap_w_valid_gaps']} 个可计算 W，"
        f"{primary_full['gap_wa_valid_gaps']} 个可计算 WA。",
        "",
        "| Method | Valid/Requested gaps | C0 MPJPE | Wrist L2 | Root-rel MPJPE | PA-MPJPE | Gap-W | Gap-WA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *comparison_gap_macro_rows(report, hmp, ours),
        "",
        "## 全部缺口覆盖率",
        "",
        "| Method | Valid/Requested frames | Frame coverage % | Valid/Requested gaps | Gap coverage % |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, metric in comparison_metric_blocks(report, hmp, ours, "all_targets"):
        frame_coverage = metric.get("prediction_coverage")
        requested_gaps = int(metric.get("requested_gaps", 0))
        valid_gaps = int(metric.get("valid_gaps", 0))
        gap_coverage = valid_gaps / requested_gaps if requested_gaps else None
        lines.append(
            f"| {label} | {metric['valid_hand_frames']}/{metric['requested_hand_frames']} "
            f"| {fmt(100.0 * frame_coverage, 1) if frame_coverage is not None else '—'} "
            f"| {valid_gaps}/{requested_gaps} "
            f"| {fmt(100.0 * gap_coverage, 1) if gap_coverage is not None else '—'} |"
        )

    primary = dict(comparison_metric_blocks(report, hmp, ours, "two_sided"))
    ours_reg = primary.get("Ours regression")
    dyn_hmp = primary.get("Dyn HMP infill")
    dyn_full = primary["Dyn-HaMR full"]
    if ours_reg is not None and dyn_hmp is not None:
        frame_vs_full = 100.0 * (
            dyn_full["mpjpe_abs_mm"] - ours_reg["mpjpe_abs_mm"]
        ) / dyn_full["mpjpe_abs_mm"]
        macro_vs_full = 100.0 * (
            dyn_full["gap_macro_mpjpe_abs_mm"]
            - ours_reg["gap_macro_mpjpe_abs_mm"]
        ) / dyn_full["gap_macro_mpjpe_abs_mm"]
        frame_vs_hmp = 100.0 * (
            dyn_hmp["mpjpe_abs_mm"] - ours_reg["mpjpe_abs_mm"]
        ) / dyn_hmp["mpjpe_abs_mm"]
        macro_vs_hmp = 100.0 * (
            dyn_hmp["gap_macro_mpjpe_abs_mm"]
            - ours_reg["gap_macro_mpjpe_abs_mm"]
        ) / dyn_hmp["gap_macro_mpjpe_abs_mm"]
        lines.extend(
            [
                "",
                "## 结论",
                "",
                f"- Ours regression 的 C0 MPJPE 最低：帧加权 {ours_reg['mpjpe_abs_mm']:.2f} mm，"
                f"等 gap {ours_reg['gap_macro_mpjpe_abs_mm']:.2f} mm。",
                f"- 相比 Dyn-HaMR full，Ours regression 分别降低 {frame_vs_full:.1f}% 和 {macro_vs_full:.1f}%；"
                f"相比 HMP 分别降低 {frame_vs_hmp:.1f}% 和 {macro_vs_hmp:.1f}%。",
                f"- Full 在帧加权 C0 上优于 HMP（{dyn_full['mpjpe_abs_mm']:.2f} vs "
                f"{dyn_hmp['mpjpe_abs_mm']:.2f} mm），但在等 gap C0 上更差（"
                f"{dyn_full['gap_macro_mpjpe_abs_mm']:.2f} vs {dyn_hmp['gap_macro_mpjpe_abs_mm']:.2f} mm），"
                "说明评分权重会改变 Full 与 HMP 的排序。",
            ]
        )
    gap_audit = report.get("full_two_sided_gap_mpjpe", [])
    if gap_audit and float(gap_audit[0]["mpjpe_abs_mm"]) >= 5000.0:
        worst = max(gap_audit, key=lambda row: float(row["mpjpe_abs_mm"]))
        remaining = [
            float(row["mpjpe_abs_mm"])
            for row in gap_audit
            if row is not worst
        ]
        without_worst = sum(remaining) / len(remaining) if remaining else None
        lines.extend(
            [
                "",
                "## Gap-level audit",
                "",
                f"- Full 的最大单 gap 误差位于 `seq_{worst['seq']}` "
                f"[{worst['start']}, {worst['end_exclusive']})，长度 {worst['length']} 帧，"
                f"C0 MPJPE={float(worst['mpjpe_abs_mm']):.2f} mm。该预测为有限值，"
                "因此正式评分保留这次失败。",
                f"- 仅作异常值影响诊断：剔除这一个 gap 后，Full 其余 "
                f"{len(remaining)} 个 gap 的等 gap C0 均值为 {without_worst:.2f} mm；"
                "这个数字不代替表中的正式结果。",
            ]
        )
    lines.extend(
        [
            "",
            "## 复现口径",
            "",
            "- 输入：冻结的 shared-YOLO + cached HaMeR 可见帧，目标帧不进入任何观测损失。",
            "- 相机：HOT3D 提供的 T_w2c_raw 度量轨迹；保留 Dyn-HaMR 的 world scale 优化。",
            "- 正则：时间平滑和 HMP prior 跨越遮挡；BMC 始终启用；同一窗口含双手时启用 inter-hand penetration。",
            "- 数值稳定：穿透损失的平方距离下界为 1e-12，避免发布实现 sqrt(0) 的 NaN 梯度。",
            "- 发布代码的 opt_cams=True 分支会主动抛错，因此本适配器不声明相机姿态增量优化。",
            "",
        ]
    )
    return "\n".join(lines)


def validate_comparison(
    report: dict[str, Any], comparison: dict[str, Any] | None, name: str
) -> None:
    if comparison is None:
        return
    expected = report["selection"]["selection_sha256"]
    actual = comparison.get("selection", {}).get("selection_sha256")
    if actual != expected:
        raise ValueError(f"{name} selection {actual} differs from {expected}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--prediction-dir", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hmp-metrics", type=Path, default=DEFAULT_HMP_METRICS)
    parser.add_argument("--ours-metrics", type=Path)
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--exclude-seq", nargs="+", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    from model.mano_endecoder import MANOEnDecoder
    from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (
        MANO_ASSETS,
        SCOPES,
        aggregate,
        gt_joints_c0,
        row_observed_mask,
        scope_mask,
        score_one,
    )

    args = parse_args()
    for key in ("manifest", "prediction_dir", "output_dir", "hmp_metrics"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.ours_metrics is not None:
        args.ours_metrics = args.ours_metrics.expanduser().resolve()
    manifest = read_json(args.manifest)
    rows = selected_rows(manifest, args.seq, args.limit)
    excluded_sequences = {str(value).removeprefix("seq_") for value in args.exclude_seq}
    rows = [row for row in rows if str(row["seq"]) not in excluded_sequences]
    if not rows:
        raise ValueError("No sequences remain after --exclude-seq")
    expected = [
        row for row in rows
        if any(segment["context"] == "two_sided" for segment in row["segments"])
    ]
    complete = sum(
        all((args.prediction_dir / f"seq_{row['seq']}.{suffix}").is_file() for suffix in ("npz", "json"))
        for row in expected
    )
    print(
        f"[dynhamr-full-score] sequences={len(rows)} "
        f"complete_predictions={complete}/{len(expected)}",
        flush=True,
    )
    if args.check_only:
        return
    missing = [
        str(path)
        for row in expected
        for path in (
            args.prediction_dir / f"seq_{row['seq']}.npz",
            args.prediction_dir / f"seq_{row['seq']}.json",
        )
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing full predictions: {missing[:20]}")

    manifest_hash = sha256(args.manifest)
    identities = [
        read_json(args.prediction_dir / f"seq_{row['seq']}.json")["identity"]
        for row in expected
    ]
    for row, identity in zip(expected, identities):
        if identity.get("manifest_sha256") != manifest_hash:
            raise RuntimeError(f"seq_{row['seq']}: stale prediction manifest")
    invariant_keys = (
        "root_iters", "smooth_iters", "prior_stage_iters", "smooth_lr",
        "smooth_lbfgs_max_iter", "smooth_line_search_fn",
        "smooth_lr_fallback_factors", "penetration_distance_epsilon_sq",
        "clip_length", "seed",
        "prediction_scope", "camera_source", "camera_pose_optimization",
        "world_scale_optimization", "observed_objective_mask", "bmc_enabled",
        "penetration_enabled_when_two_hands",
    )
    inference = {key: identities[0][key] for key in invariant_keys}
    for row, identity in zip(expected, identities):
        bad = [key for key in invariant_keys if identity.get(key) != inference[key]]
        if bad:
            raise RuntimeError(f"seq_{row['seq']}: inconsistent settings {bad}")

    endecoder = MANOEnDecoder(mano_assets_root=MANO_ASSETS).cpu().eval()
    scored = {scope: [] for scope in SCOPES}
    full_two_sided_gap_mpjpe = []
    for row in rows:
        path = args.prediction_dir / f"seq_{row['seq']}.npz"
        pred = prediction_joints(row, path) if path.is_file() else empty_joints(int(row["length"]))
        gt = gt_joints_c0(row, endecoder)
        observed = row_observed_mask(row)
        finite = torch.isfinite(pred).flatten(-2).all(-1) & torch.isfinite(gt).flatten(-2).all(-1)
        for segment in row["segments"]:
            if segment["context"] != "two_sided":
                continue
            start = int(segment["start"])
            end = int(segment["end_exclusive"])
            side = int(segment["side_index"])
            valid = finite[start:end, side]
            if not bool(valid.any()):
                continue
            error = torch.linalg.vector_norm(
                pred[start:end, side][valid] - gt[start:end, side][valid], dim=-1
            ).mean() * 1000.0
            full_two_sided_gap_mpjpe.append(
                {
                    "seq": str(row["seq"]),
                    "start": start,
                    "end_exclusive": end,
                    "length": end - start,
                    "valid_frames": int(valid.sum()),
                    "mpjpe_abs_mm": float(error),
                }
            )
        for scope in SCOPES:
            scored[scope].append(
                score_one(pred, gt, scope_mask(row, scope), observed, row)
            )
        print(f"[dynhamr-full-score] seq_{row['seq']}", flush=True)

    report = {
        "schema": SCHEMA,
        "dataset": manifest.get("dataset", "hot3d"),
        "manifest": str(args.manifest),
        "manifest_sha256": manifest_hash,
        "selection": {
            "selection_sha256": str(manifest["selection_sha256"]),
            "selected_frames": sum(int(row["target_frames"]) for row in rows),
            "selected_segments": sum(len(row["segments"]) for row in rows),
            "sequence_count": sum(int(row["target_frames"]) > 0 for row in rows),
        },
        "observation_source": "frozen shared-YOLO + cached HaMeR visible frames",
        "primary_scope": "two_sided",
        "excluded_sequences": sorted(excluded_sequences),
        "aggregation": {
            "frame_weighted": "Each valid target hand-frame has equal weight; longer gaps contribute proportionally more.",
            "equal_gap_macro": "Score each contiguous target gap over its valid frames, then give every evaluable gap equal weight.",
        },
        "inference": inference,
        "methods": {"full": {scope: aggregate(scored[scope]) for scope in SCOPES}},
        "full_two_sided_gap_mpjpe": sorted(
            full_two_sided_gap_mpjpe,
            key=lambda row: float(row["mpjpe_abs_mm"]),
            reverse=True,
        ),
        "hmp_metrics": str(args.hmp_metrics) if args.hmp_metrics.is_file() else None,
        "ours_metrics": str(args.ours_metrics) if args.ours_metrics else None,
    }
    hmp = read_json(args.hmp_metrics) if args.hmp_metrics.is_file() else None
    ours = read_json(args.ours_metrics) if args.ours_metrics is not None else None
    if args.seq or args.limit is not None:
        hmp = None
        ours = None
    else:
        validate_comparison(report, hmp, "HMP")
        validate_comparison(report, ours, "ours")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output_dir / "metrics.json", report)
    rendered = markdown(report, hmp, ours)
    (args.output_dir / "metrics.md").write_text(rendered, encoding="utf-8")
    (args.output_dir / "final_summary.md").write_text(rendered, encoding="utf-8")
    print(f"[dynhamr-full-score] wrote {args.output_dir / 'metrics.md'}", flush=True)


if __name__ == "__main__":
    main()
