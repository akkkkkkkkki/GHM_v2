#!/usr/bin/env python3
"""Evaluate sidecar-routed direct, diffusion infill, and hybrid sequences."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.build_hot3d_c0_infill_no_post import manifest_case_id  # noqa: E402
from script.eval_metrics.cam_metrics import resolve_eval_fps  # noqa: E402
from script.eval_metrics.reconstruction_infill import geometry_metrics  # noqa: E402
from script.eval_metrics.sequence_hybrid import (  # noqa: E402
    hybrid_boundary_metrics,
    load_sequence_hybrid,
    prediction_directory,
)


REPORT_VERSION = 2
METHODS = ("direct", "infill", "hybrid")
DEFAULT_MASKS = (
    "all",
    "direct",
    "routed_infill",
    "true_offimage",
    "detector_missing",
)
MASK_CHOICES = (
    "all",
    "direct",
    "routed_infill",
    "true_offimage",
    "detector_missing",
    "visible",
)
METRIC_WEIGHTS = {
    "mpvpe_abs_mm": "valid_hand_frames",
    "mpvpe_root_relative_mm": "valid_hand_frames",
    "mpjpe_abs_mm": "valid_hand_frames",
    "mpjpe_root_relative_mm": "valid_hand_frames",
    "pa_mpjpe_mm": "valid_hand_frames",
    "pa_joint_auc_0_50": "valid_hand_frames",
    "cam_rte_percent": "valid_rte_frames",
    "cam_accel_error_mps2": "valid_accel_triplets",
    "w_mpjpe_mm": "aligned_evaluable_hand_frames",
    "wa_mpjpe_mm": "aligned_evaluable_hand_frames",
    "w_se3_mpjpe_mm": "aligned_evaluable_hand_frames",
    "wa_se3_mpjpe_mm": "aligned_evaluable_hand_frames",
    "rte_percent": "rte_evaluable_hand_frames",
}
COUNT_KEYS = (
    "valid_hand_frames",
    "valid_rte_frames",
    "valid_accel_triplets",
    "aligned_evaluable_hand_frames",
    "rte_evaluable_hand_frames",
    "aligned_segments",
    "rte_segments",
)


def _method_metrics(
    data: dict[str, Any],
    method: str,
    requested: torch.Tensor,
    fps: float,
) -> dict[str, Any]:
    plausible = data[f"{method}_plausible_mask"]
    evaluated = requested & plausible
    metrics = geometry_metrics(
        pred_c=data[f"{method}_c"],
        gt_c=data["gt_c"],
        pred_w=data[f"{method}_w"],
        gt_w=data["gt_w"],
        hand_mask=evaluated,
        fps=fps,
    )
    requested_count = int(requested.sum().item())
    evaluated_count = int(evaluated.sum().item())
    return {
        "requested_hand_frames": requested_count,
        "evaluable_hand_frames": evaluated_count,
        "invalid_hand_frames": requested_count - evaluated_count,
        "coverage": (
            evaluated_count / requested_count if requested_count else None
        ),
        **metrics,
    }


def _evaluate_scope(
    data: dict[str, Any],
    requested: torch.Tensor,
    fps: float,
) -> dict[str, Any]:
    return {
        "requested_hand_frames": int(requested.sum().item()),
        "methods": {
            method: _method_metrics(data, method, requested, fps)
            for method in METHODS
        },
        "hybrid_boundaries": hybrid_boundary_metrics(
            data,
            valid_mask=requested,
        ),
    }


def evaluate_one(
    row: dict[str, Any],
    *,
    source_run: Path,
    source_prediction_name: str,
    infill_run: Path,
    infill_prediction_name: str,
    dataset: str,
    split: str,
    case_field: str,
    masks: tuple[str, ...],
    fps: float,
    mano_assets_root: Path,
    require_reference_visibility: bool,
) -> dict[str, Any]:
    case_id = manifest_case_id(row, case_field)
    source_dir = prediction_directory(
        source_run,
        dataset,
        split,
        case_id,
        source_prediction_name,
    )
    infill_dir = prediction_directory(
        infill_run,
        dataset,
        split,
        case_id,
        infill_prediction_name,
    )
    data = load_sequence_hybrid(
        source_dir,
        infill_dir,
        mano_assets_root=mano_assets_root,
        require_reference_visibility=require_reference_visibility,
    )
    return {
        "case_id": case_id,
        "source_sequence": str(row.get("seq", case_id)),
        "window_start": row.get("window_start"),
        "window_end": row.get("window_end"),
        "length": data["length"],
        "source_prediction": str(data["prediction_path"].resolve()),
        "infill_prediction": str(data["infill_prediction_path"].resolve()),
        "mask_sources": data["mask_sources"],
        "condition_counts": {
            "direct": int(data["masks"]["direct"].sum().item()),
            "infill": int(data["masks"]["routed_infill"].sum().item()),
        },
        "scopes": {
            name: _evaluate_scope(data, data["masks"][name], fps)
            for name in masks
        },
    }


def _aggregate_method(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "requested_hand_frames": sum(
            int(block.get("requested_hand_frames", 0)) for block in blocks
        ),
        "evaluable_hand_frames": sum(
            int(block.get("evaluable_hand_frames", 0)) for block in blocks
        ),
        "invalid_hand_frames": sum(
            int(block.get("invalid_hand_frames", 0)) for block in blocks
        ),
    }
    requested = result["requested_hand_frames"]
    result["coverage"] = (
        result["evaluable_hand_frames"] / requested if requested else None
    )
    for key in COUNT_KEYS:
        result[key] = sum(int(block.get(key, 0) or 0) for block in blocks)
    for metric, weight_key in METRIC_WEIGHTS.items():
        pairs = [
            (block.get(metric), int(block.get(weight_key, 0) or 0))
            for block in blocks
        ]
        denominator = sum(
            weight
            for value, weight in pairs
            if value is not None and math.isfinite(float(value)) and weight > 0
        )
        result[metric] = (
            sum(
                float(value) * weight
                for value, weight in pairs
                if value is not None and math.isfinite(float(value)) and weight > 0
            )
            / denominator
            if denominator
            else None
        )
    return result


def _aggregate_boundaries(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    count = sum(int(block.get("boundary_pairs", 0)) for block in blocks)
    result: dict[str, Any] = {"boundary_pairs": count}
    for key in ("wrist_step_mm", "wrist_velocity_error_mm"):
        result[key] = (
            sum(
                float(block[key]) * int(block["boundary_pairs"])
                for block in blocks
                if block.get(key) is not None and int(block["boundary_pairs"]) > 0
            )
            / count
            if count
            else None
        )
    return result


def _aggregate_scope(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    blocks = [row["scopes"][name] for row in rows]
    return {
        "requested_hand_frames": sum(
            int(block["requested_hand_frames"]) for block in blocks
        ),
        "methods": {
            method: _aggregate_method(
                [block["methods"][method] for block in blocks]
            )
            for method in METHODS
        },
        "hybrid_boundaries": _aggregate_boundaries(
            [block["hybrid_boundaries"] for block in blocks]
        ),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = list(manifest.get("sequences", manifest.get("windows", [])))
    if args.case:
        requested = set(args.case)
        rows = [
            row
            for row in rows
            if manifest_case_id(row, args.case_field) in requested
        ]
    if not rows:
        raise ValueError(f"No cases selected from {args.manifest}")

    masks = tuple(dict.fromkeys(args.mask or DEFAULT_MASKS))
    dataset, fps, fps_source = resolve_eval_fps(
        args.dataset,
        args.fps,
        args.source_run,
    )
    cases = [
        evaluate_one(
            row,
            source_run=args.source_run,
            source_prediction_name=args.source_prediction_name,
            infill_run=args.infill_run,
            infill_prediction_name=args.infill_prediction_name,
            dataset=args.dataset,
            split=args.split,
            case_field=args.case_field,
            masks=masks,
            fps=fps,
            mano_assets_root=args.mano_assets_root,
            require_reference_visibility=args.require_reference_visibility,
        )
        for row in rows
    ]
    return {
        "report_version": REPORT_VERSION,
        "protocol": "reference_missing_sidecar_routed_hybrid_v2",
        "dataset": dataset,
        "split": args.split,
        "fps": fps,
        "fps_source": fps_source,
        "manifest": str(args.manifest.resolve()),
        "source_run": str(args.source_run.resolve()),
        "source_prediction_name": args.source_prediction_name,
        "infill_run": str(args.infill_run.resolve()),
        "infill_prediction_name": args.infill_prediction_name,
        "routing": (
            "direct iff active sidecar has_bbx_mask & has_f_imgseq_mask remains "
            "after protocol-missing strict-clear; protocol-missing or detector-"
            "missing frames use bidirectional diffusion infill"
        ),
        "anchor_policy": (
            "nearest usable predicted direct anchors; two-sided gaps use "
            "bidirectional blending; no GT anchor"
        ),
        "masks": list(masks),
        "num_cases": len(cases),
        "aggregate": {
            name: _aggregate_scope(cases, name) for name in masks
        },
        "cases": cases,
    }


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def build_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# {report['dataset'].upper()} direct + diffusion infill hybrid metrics",
        "",
        f"- Protocol: `{report['protocol']}`",
        f"- Cases: {report['num_cases']}",
        f"- FPS: {report['fps']} ({report['fps_source']})",
        f"- Routing: {report['routing']}",
        f"- Anchors: {report['anchor_policy']}",
        "",
        "| Scope | Method | Evaluated/requested | Coverage | MPJPE abs (mm) | MPJPE RR (mm) | PA-MPJPE (mm) | W (mm) | WA (mm) | RTE (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope in report["masks"]:
        block = report["aggregate"][scope]
        for method in METHODS:
            metrics = block["methods"][method]
            lines.append(
                "| "
                + " | ".join(
                    (
                        scope,
                        method,
                        (
                            f"{metrics['evaluable_hand_frames']}/"
                            f"{metrics['requested_hand_frames']}"
                        ),
                        _fmt(metrics.get("coverage"), 3),
                        _fmt(metrics.get("mpjpe_abs_mm")),
                        _fmt(metrics.get("mpjpe_root_relative_mm")),
                        _fmt(metrics.get("pa_mpjpe_mm")),
                        _fmt(metrics.get("w_mpjpe_mm")),
                        _fmt(metrics.get("wa_mpjpe_mm")),
                        _fmt(metrics.get("rte_percent")),
                    )
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## Direct/infill stitching boundaries",
            "",
            "| Scope | Boundary pairs | Hybrid wrist step (mm) | Hybrid wrist velocity error (mm) |",
            "|---|---:|---:|---:|",
        ]
    )
    for scope in report["masks"]:
        boundary = report["aggregate"][scope]["hybrid_boundaries"]
        lines.append(
            "| "
            + " | ".join(
                (
                    scope,
                    str(boundary["boundary_pairs"]),
                    _fmt(boundary.get("wrist_step_mm")),
                    _fmt(boundary.get("wrist_velocity_error_mm")),
                )
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--source-prediction-name", default="ours_diffusion_inpaint_all")
    parser.add_argument("--infill-run", type=Path, required=True)
    parser.add_argument(
        "--infill-prediction-name",
        default="ours_diffusion_inpaint_c0_bidirectional",
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--case-field", default="seq")
    parser.add_argument("--case", action="append")
    parser.add_argument("--mask", action="append", choices=MASK_CHOICES)
    parser.add_argument("--fps", type=float)
    parser.add_argument(
        "--mano-assets-root",
        type=Path,
        default=ROOT_DIR / "assets/mano_v1_2",
    )
    parser.add_argument("--require-reference-visibility", action="store_true")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    args.out_md.write_text(build_markdown(report), encoding="utf-8")
    hybrid_all = report["aggregate"]["all"]["methods"]["hybrid"]
    print(
        f"{report['dataset']} hybrid: "
        f"{hybrid_all['evaluable_hand_frames']}/"
        f"{hybrid_all['requested_hand_frames']} hand-frames, "
        f"MPJPE={_fmt(hybrid_all.get('mpjpe_abs_mm'))} mm"
    )
    print(f"JSON: {args.out_json}")
    print(f"Markdown: {args.out_md}")


if __name__ == "__main__":
    main()
