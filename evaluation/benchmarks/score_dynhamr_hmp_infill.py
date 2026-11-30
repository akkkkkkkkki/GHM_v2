#!/usr/bin/env python3
"""Score Dyn-HaMR/HMP infill with the existing fair HOT3D metrics."""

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
DEFAULT_MANIFEST = (
    WORKSPACE
    / "outputs/hot3d_fair_infill/protocols/"
    "hot3d_test_right_shared_yolo_offimage_v3.json"
)
DEFAULT_PREDICTIONS = (
    WORKSPACE / "outputs/hot3d_fair_infill/dynhamr_hmp_shared_yolo_v1/predictions"
)
DEFAULT_OUTPUT = (
    WORKSPACE / "outputs/hot3d_fair_infill/dynhamr_hmp_shared_yolo_v1"
)
SCHEMA = "dynhamr_hmp_hot3d_metrics_v2"
METHODS = ("slerp", "hmp")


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
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def selected_rows(
    manifest: dict[str, Any], seqs: list[str] | None, limit: int | None
) -> list[dict[str, Any]]:
    rows = list(manifest["sequences"])
    if seqs:
        requested = {str(value).removeprefix("seq_") for value in seqs}
        rows = [row for row in rows if str(row["seq"]) in requested]
        found = {str(row["seq"]) for row in rows}
        if requested - found:
            raise KeyError(f"Unknown sequence ids: {sorted(requested - found)}")
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No sequences selected")
    return rows


def empty_joints(length: int) -> torch.Tensor:
    return torch.full((length, 2, 21, 3), float("nan"), dtype=torch.float32)


def prediction_joints_c0(
    row: dict[str, Any], path: Path, method: str, endecoder: Any
) -> torch.Tensor:
    from script.eval_metrics.c0_rollout_metrics import (
        batch_extrinsics,
        camera_points_to_c0,
    )
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
    from script.eval_metrics.h5_sample import load_eval_sample

    length = int(row["length"])
    with np.load(path) as values:
        valid = torch.from_numpy(values[f"{method}_valid"].astype(bool))
        hand_pose = torch.from_numpy(values[f"{method}_hand_pose"]).float()
        betas = torch.from_numpy(values[f"{method}_betas"]).float()
        orient = torch.from_numpy(values[f"{method}_global_orient"]).float()
        transl = torch.from_numpy(values[f"{method}_transl_c"]).float()
    # Keep old right-only cache files readable while new all-hand runs store
    # the native (L,2,...) representation.
    if valid.ndim == 1:
        valid_both = torch.zeros(length, 2, dtype=torch.bool)
        valid_both[:, 1] = valid
        valid = valid_both
        hand_pose_both = torch.zeros(length, 2, 45)
        betas_both = torch.zeros(length, 2, 10)
        orient_both = torch.zeros(length, 2, 3)
        transl_both = torch.zeros(length, 2, 3)
        hand_pose_both[:, 1] = hand_pose
        betas_both[:, 1] = betas
        orient_both[:, 1] = orient
        transl_both[:, 1] = transl
        hand_pose, betas, orient, transl = (
            hand_pose_both,
            betas_both,
            orient_both,
            transl_both,
        )
    expected = {
        "valid": (length, 2),
        "hand_pose": (length, 2, 45),
        "betas": (length, 2, 10),
        "global_orient": (length, 2, 3),
        "transl_c": (length, 2, 3),
    }
    actual = {
        "valid": tuple(valid.shape),
        "hand_pose": tuple(hand_pose.shape),
        "betas": tuple(betas.shape),
        "global_orient": tuple(orient.shape),
        "transl_c": tuple(transl.shape),
    }
    if actual != expected:
        raise ValueError(f"seq_{row['seq']} {method}: bad prediction shapes {actual}")

    params = {
        "hand_pose": torch.zeros(1, length, 2, 45),
        "betas": torch.zeros(1, length, 2, 10),
        "global_orient": torch.zeros(1, length, 2, 3),
        "transl": torch.zeros(1, length, 2, 3),
    }
    for key, value in (
        ("hand_pose", hand_pose),
        ("betas", betas),
        ("global_orient", orient),
        ("transl", transl),
    ):
        params[key][0][valid] = value[valid]
    with torch.no_grad():
        geometry = endecoder.mano_forward(**params)
    camera = canonicalize_mano21_joints(geometry["joints"][0], geometry["verts"][0])
    sample = load_eval_sample(Path(row["filled_gt_h5"]))
    c0 = camera_points_to_c0(
        camera[None], batch_extrinsics(sample["T_w2c_raw"], torch.device("cpu"))
    )[0].cpu()
    c0[~valid] = float("nan")
    return c0


def fmt(value: Any, digits: int = 2) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def metric_row(label: str, metric: dict[str, Any]) -> str:
    return "| " + " | ".join(
        (
            label,
            f"{metric['valid_hand_frames']}/{metric['requested_hand_frames']}",
            fmt(100.0 * metric["prediction_coverage"], 1)
            if metric["prediction_coverage"] is not None
            else "—",
            fmt(metric["mpjpe_abs_mm"]),
            fmt(metric["wrist_l2_mm"]),
            fmt(metric["mpjpe_root_relative_mm"]),
            fmt(metric["pa_mpjpe_mm"]),
            fmt(metric["gap_w_mpjpe_mm"]),
            fmt(metric["gap_wa_mpjpe_mm"]),
            fmt(metric["boundary_velocity_error_mm"]),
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


def markdown(report: dict[str, Any], ours: dict[str, Any] | None) -> str:
    inference = report["inference"]
    excluded = report.get("excluded_sequences", [])
    exclusion_note = (
        f" 排除序列：{', '.join(f'`seq_{seq}`' for seq in excluded)}。"
        if excluded
        else ""
    )
    lines = [
        "# Dyn-HaMR HMP infill vs ours",
        "",
        "主表只统计左右都有观测锚点的缺口（two-sided，HMP 的 inbetweening 能力范围）。"
        + exclusion_note,
        "输入是同一份冻结 shared-YOLO + HaMeR 可见帧缓存；所有数值均由现有 HOT3D C0 scorer 计算，单位 mm。",
        "",
        "| Method | Valid/Requested | Coverage % | C0 MPJPE | Wrist L2 | Root-rel MPJPE | PA-MPJPE | Gap-W | Gap-WA | Boundary vel. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if ours is not None:
        for method, label in (
            ("regression", "Ours regression"),
            ("interpolation", "Ours interpolation"),
            ("ddim", "Ours DDIM"),
        ):
            if method in ours.get("methods", {}):
                lines.append(metric_row(label, ours["methods"][method]["two_sided"]))
    lines.extend(
        metric_row(label, report["methods"][method]["two_sided"])
        for method, label in (("slerp", "Dyn input SLERP"), ("hmp", "Dyn HMP infill"))
    )
    lines.extend(
        [
            "",
            "## Equal-gap macro metrics",
            "",
            "每个连续 gap 等权，不受 gap 长度影响；W 至少需要两个有效帧，WA 至少需要一个。",
            "",
            "| Method | Valid/Requested gaps | C0 MPJPE | Wrist L2 | Root-rel MPJPE | PA-MPJPE | Gap-W | Gap-WA |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    if ours is not None:
        for method, label in (
            ("regression", "Ours regression"),
            ("interpolation", "Ours interpolation"),
            ("ddim", "Ours DDIM"),
        ):
            if method in ours.get("methods", {}):
                lines.append(gap_macro_row(label, ours["methods"][method]["two_sided"]))
    lines.extend(
        gap_macro_row(label, report["methods"][method]["two_sided"])
        for method, label in (("slerp", "Dyn input SLERP"), ("hmp", "Dyn HMP infill"))
    )
    lines.extend(
        [
            "",
            "## 全部缺口的覆盖率",
            "",
            "单边缺口保留在分母中，但 HMP 不为它们输出预测。",
            "",
            "| Method | Valid/Requested | Coverage % |",
            "|---|---:|---:|",
        ]
    )
    coverage_rows = []
    if ours is not None:
        coverage_rows.extend(
            (ours["methods"][method]["all_targets"], label)
            for method, label in (
                ("regression", "Ours regression"),
                ("interpolation", "Ours interpolation"),
                ("ddim", "Ours DDIM"),
            )
            if method in ours.get("methods", {})
        )
    coverage_rows.extend(
        (report["methods"][method]["all_targets"], label)
        for method, label in (("slerp", "Dyn input SLERP"), ("hmp", "Dyn HMP infill"))
    )
    for metric, label in coverage_rows:
        coverage = metric["prediction_coverage"]
        lines.append(
            f"| {label} | {metric['valid_hand_frames']}/{metric['requested_hand_frames']} "
            f"| {fmt(100.0 * coverage, 1) if coverage is not None else '—'} |"
        )
    lines.extend(
        [
            "",
            "## 复现口径",
            "",
            f"- HMP 固定 {inference['clip_length']} 帧、{inference['fps']} FPS；"
            f"SLERP 后以可见帧为监督优化 latent {inference['iterations']} 次"
            f"（lr={inference['learning_rate']}，rot/pos={inference['lambda_rot']}/"
            f"{inference['lambda_pos']}）。",
            "- HMP checkpoint 不输出全局平移，因此 root orientation、translation 和 betas 沿用 SLERP/线性插值；HMP 负责补全 15 个手部关节旋转。",
            "- Dyn-HaMR 发布仓库没有独立 Stage-I masked-infill CLI；这里复用了其 bundled HMP 权重，并按 HMP 官方 motion-inbetweening 目标实现适配器。",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--prediction-dir", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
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
    for key in ("manifest", "prediction_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.ours_metrics is not None:
        args.ours_metrics = args.ours_metrics.expanduser().resolve()
    manifest = read_json(args.manifest)
    rows = selected_rows(manifest, args.seq, args.limit)
    excluded_sequences = {str(value).removeprefix("seq_") for value in args.exclude_seq}
    rows = [row for row in rows if str(row["seq"]) not in excluded_sequences]
    if not rows:
        raise ValueError("No sequences remain after --exclude-seq")
    expected_rows = [
        row
        for row in rows
        if any(segment["context"] == "two_sided" for segment in row["segments"])
    ]
    if not expected_rows:
        raise ValueError("No selected sequence has a two-sided gap")
    missing = [
        path
        for row in expected_rows
        for path in (
            args.prediction_dir / f"seq_{row['seq']}.npz",
            args.prediction_dir / f"seq_{row['seq']}.json",
        )
        if not path.is_file()
    ]
    complete_rows = sum(
        all(
            (args.prediction_dir / f"seq_{row['seq']}.{suffix}").is_file()
            for suffix in ("npz", "json")
        )
        for row in expected_rows
    )
    manifest_sha = sha256(args.manifest)
    ours = read_json(args.ours_metrics) if args.ours_metrics is not None else None
    selection_sha = str(manifest["selection_sha256"])
    if ours is not None:
        if args.seq or args.limit is not None:
            raise ValueError("--ours-metrics comparison requires the complete manifest")
        ours_selection = str(ours.get("selection", {}).get("selection_sha256"))
        if ours_selection != selection_sha:
            raise ValueError(
                f"Ours selection {ours_selection} differs from manifest {selection_sha}"
            )
        if ours.get("observation_source") != "shared_yolo":
            raise ValueError(
                "--ours-metrics must be a shared-YOLO fair result, got "
                f"{ours.get('observation_source')!r}"
            )
    print(
        f"[dynhamr-score] sequences={len(rows)} two_sided_sequences={len(expected_rows)} "
        f"complete_prediction_rows={complete_rows}/{len(expected_rows)}",
        flush=True,
    )
    if args.check_only:
        return
    if missing:
        raise FileNotFoundError(f"Missing HMP predictions: {[str(path) for path in missing[:20]]}")

    identities = [
        read_json(args.prediction_dir / f"seq_{row['seq']}.json")["identity"]
        for row in expected_rows
    ]
    inference_keys = (
        "clip_length",
        "fps",
        "iterations",
        "learning_rate",
        "lambda_rot",
        "lambda_pos",
        "seed",
        "prediction_scope",
        "root_orientation_policy",
        "translation_policy",
        "shape_policy",
        "hmp_config_sha256",
        "model_weights",
    )
    inference = {key: identities[0][key] for key in inference_keys}
    for row, identity in zip(expected_rows, identities):
        if identity.get("manifest_sha256") != manifest_sha:
            raise RuntimeError(f"seq_{row['seq']}: prediction manifest is stale")
        inconsistent = [key for key in inference_keys if identity.get(key) != inference[key]]
        if inconsistent:
            raise RuntimeError(
                f"seq_{row['seq']}: inconsistent inference settings {inconsistent}"
            )

    endecoder = MANOEnDecoder(mano_assets_root=MANO_ASSETS).cpu().eval()
    scored = {method: {scope: [] for scope in SCOPES} for method in METHODS}
    for row in rows:
        path = args.prediction_dir / f"seq_{row['seq']}.npz"
        predictions = (
            {
                method: prediction_joints_c0(row, path, method, endecoder)
                for method in METHODS
            }
            if path.is_file()
            else {method: empty_joints(int(row["length"])) for method in METHODS}
        )
        gt = gt_joints_c0(row, endecoder)
        observed = row_observed_mask(row)
        for method in METHODS:
            for scope in SCOPES:
                requested = scope_mask(row, scope)
                scored[method][scope].append(
                    score_one(predictions[method], gt, requested, observed, row)
                )
        print(f"[dynhamr-score] seq_{row['seq']}", flush=True)

    report = {
        "schema": SCHEMA,
        "dataset": manifest.get("dataset", "hot3d"),
        "manifest": str(args.manifest),
        "manifest_sha256": manifest_sha,
        "selection": {
            "selection_sha256": selection_sha,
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
        "methods": {
            method: {
                scope: aggregate(scored[method][scope]) for scope in SCOPES
            }
            for method in METHODS
        },
        "ours_metrics": str(args.ours_metrics) if args.ours_metrics else None,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output_dir / "metrics.json", report)
    (args.output_dir / "metrics.md").write_text(
        markdown(report, ours), encoding="utf-8"
    )
    print(f"[dynhamr-score] wrote {args.output_dir / 'metrics.md'}", flush=True)


if __name__ == "__main__":
    main()
