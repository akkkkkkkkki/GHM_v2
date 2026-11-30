#!/usr/bin/env python3
"""Evaluate direct-camera and C0-rollout ARCTIC reconstruction on infill slots."""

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

from script.eval_metrics.cam_metrics import resolve_eval_fps  # noqa: E402
from script.eval_metrics.reconstruction_infill import (  # noqa: E402
    MASK_NAMES,
    geometry_metrics,
    load_reconstruction_infill,
)


REPORT_VERSION = 2
DEFAULT_MASKS = (
    "infill",
    "observed",
    "visible",
    "detector_missing",
    "condition_missing",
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


def _seq_sort_key(path: Path) -> tuple[int, str]:
    value = path.name.removeprefix("seq_").split("_", 1)[0]
    return (int(value), path.name) if value.isdigit() else (10**12, path.name)


def _find_sequence_dirs(
    eval_root: Path,
    prediction_name: str,
    seq_values: list[str] | None,
) -> list[Path]:
    candidates = sorted(eval_root.glob("seq_*"), key=_seq_sort_key)
    if seq_values:
        wanted = {
            item
            for value in seq_values
            for item in value.replace(",", " ").split()
        }
        candidates = [
            path
            for path in candidates
            if path.name in wanted
            or path.name.removeprefix("seq_") in wanted
            or path.name.split("_w", 1)[0].removeprefix("seq_") in wanted
        ]
    complete = [
        path
        for path in candidates
        if (path / ".work" / prediction_name / "sample.pt").is_file()
        and (path / ".work" / prediction_name / "predict_output.pt").is_file()
    ]
    if not complete:
        raise FileNotFoundError(
            f"No complete .work/{prediction_name} caches under {eval_root}"
        )
    return complete


def _evaluate_method(
    data: dict[str, Any],
    method: str,
    hand_mask: torch.Tensor,
    fps: float,
) -> dict[str, Any]:
    prefix = "direct" if method == "direct" else "rollout"
    return geometry_metrics(
        pred_c=data[f"{prefix}_c"],
        gt_c=data["gt_c"],
        pred_w=data[f"{prefix}_w"],
        gt_w=data["gt_w"],
        hand_mask=hand_mask,
        fps=fps,
    )


def _metric_delta(
    direct: dict[str, Any],
    rollout: dict[str, Any],
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for key in METRIC_WEIGHTS:
        direct_value = direct.get(key)
        rollout_value = rollout.get(key)
        result[key] = (
            float(rollout_value) - float(direct_value)
            if direct_value is not None and rollout_value is not None
            else None
        )
    return result


def _evaluate_scope(
    data: dict[str, Any],
    requested: torch.Tensor,
    fps: float,
) -> dict[str, Any]:
    direct_mask = requested & data["direct_plausible_mask"]
    rollout_mask = requested & data["rollout_plausible_mask"]
    shared_mask = direct_mask & rollout_mask
    direct = _evaluate_method(data, "direct", direct_mask, fps)
    rollout = _evaluate_method(data, "rollout", rollout_mask, fps)
    shared_direct = _evaluate_method(data, "direct", shared_mask, fps)
    shared_rollout = _evaluate_method(data, "rollout", shared_mask, fps)
    return {
        "requested_hand_frames": int(requested.sum().item()),
        "direct_evaluable_hand_frames": int(direct_mask.sum().item()),
        "c0_evaluable_hand_frames": int(rollout_mask.sum().item()),
        "shared_evaluable_hand_frames": int(shared_mask.sum().item()),
        "direct_invalid_hand_frames": int((requested & ~direct_mask).sum().item()),
        "c0_invalid_hand_frames": int((requested & ~rollout_mask).sum().item()),
        "direct": direct,
        "c0_rollout": rollout,
        "shared_comparison": {
            "direct": shared_direct,
            "c0_rollout": shared_rollout,
            "c0_minus_direct": _metric_delta(shared_direct, shared_rollout),
        },
    }


def _evaluate_mask(
    data: dict[str, Any],
    mask_name: str,
    fps: float,
) -> dict[str, Any]:
    requested = data["masks"][mask_name]
    result = _evaluate_scope(data, requested, fps)
    per_hand: dict[str, Any] = {}
    for hand_name, hand_index in (("left", 0), ("right", 1)):
        one_hand = torch.zeros_like(requested)
        one_hand[:, hand_index] = requested[:, hand_index]
        per_hand[hand_name] = _evaluate_scope(data, one_hand, fps)
    result["per_hand"] = per_hand
    return result


def evaluate_one(
    seq_dir: Path,
    *,
    prediction_name: str,
    masks: tuple[str, ...],
    fps: float,
    mano_assets_root: Path,
    require_reference_visibility: bool,
) -> dict[str, Any]:
    data_dir = seq_dir / ".work" / prediction_name
    data = load_reconstruction_infill(
        data_dir,
        mano_assets_root=mano_assets_root,
        require_reference_visibility=require_reference_visibility,
    )
    window_start = data["window"].get("window_start") or 0
    local_anchors = [int(value) for value in data["anchor_frame_indices"].tolist()]
    return {
        "sequence_dir": seq_dir.name,
        "sample": str(data["sample_path"]),
        "prediction": str(data["prediction_path"]),
        "length": data["length"],
        "window": data["window"],
        "pred_anchor_frames_local": {
            "left": local_anchors[0],
            "right": local_anchors[1],
        },
        "pred_anchor_frames_source": {
            "left": window_start + local_anchors[0],
            "right": window_start + local_anchors[1],
        },
        "mask_sources": data["mask_sources"],
        "masks": {
            mask_name: _evaluate_mask(data, mask_name, fps)
            for mask_name in masks
        },
    }


def _aggregate_method(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        key: sum(int(block.get(key, 0) or 0) for block in blocks)
        for key in COUNT_KEYS
    }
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


def _aggregate_scope(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    direct = _aggregate_method([block["direct"] for block in blocks])
    rollout = _aggregate_method([block["c0_rollout"] for block in blocks])
    shared_direct = _aggregate_method(
        [block["shared_comparison"]["direct"] for block in blocks]
    )
    shared_rollout = _aggregate_method(
        [block["shared_comparison"]["c0_rollout"] for block in blocks]
    )
    count_keys = (
        "requested_hand_frames",
        "direct_evaluable_hand_frames",
        "c0_evaluable_hand_frames",
        "shared_evaluable_hand_frames",
        "direct_invalid_hand_frames",
        "c0_invalid_hand_frames",
    )
    result: dict[str, Any] = {
        key: sum(int(block[key]) for block in blocks) for key in count_keys
    }
    result.update(
        {
            "direct": direct,
            "c0_rollout": rollout,
            "shared_comparison": {
                "direct": shared_direct,
                "c0_rollout": shared_rollout,
                "c0_minus_direct": _metric_delta(shared_direct, shared_rollout),
            },
        }
    )
    return result


def _aggregate_mask(rows: list[dict[str, Any]], mask_name: str) -> dict[str, Any]:
    blocks = [row["masks"][mask_name] for row in rows]
    result = _aggregate_scope(blocks)
    result["per_hand"] = {
        hand_name: _aggregate_scope(
            [block["per_hand"][hand_name] for block in blocks]
        )
        for hand_name in ("left", "right")
    }
    return result


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    masks = tuple(dict.fromkeys(args.mask or DEFAULT_MASKS))
    sequence_dirs = _find_sequence_dirs(
        args.eval_root,
        args.prediction_name,
        args.seq,
    )
    dataset, fps, fps_source = resolve_eval_fps("arctic", args.fps, args.eval_root)
    rows = [
        evaluate_one(
            seq_dir,
            prediction_name=args.prediction_name,
            masks=masks,
            fps=fps,
            mano_assets_root=args.mano_assets_root,
            require_reference_visibility=not args.allow_visibility_fallback,
        )
        for seq_dir in sequence_dirs
    ]
    return {
        "report_version": REPORT_VERSION,
        "protocol": "arctic_true_offimage_reconstruction_infill_v1",
        "dataset": dataset,
        "fps": fps,
        "fps_source": fps_source,
        "eval_root": str(args.eval_root.resolve()),
        "prediction_name": args.prediction_name,
        "coordinate_frames": {
            "camera_metrics": "per-frame raw camera c_t",
            "world_metrics": "ARCTIC raw world via inverse(sample.T_w2c_raw)",
            "world_alignment": "per-contiguous-target-segment Sim(3)",
            "prediction_validity": (
                "finite joints and vertices with every camera coordinate below 10 m "
                "in absolute value"
            ),
        },
        "mask_definitions": {
            "infill": "GT-valid & not package/reference visible",
            "observed": "GT-valid & usable bbox/image-feature condition",
            "visible": "GT-valid & package/reference visible",
            "detector_missing": (
                "GT-valid & package/reference visible & no usable sidecar condition"
            ),
            "condition_missing": "GT-valid & no usable sidecar condition",
        },
        "masks": list(masks),
        "num_windows": len(rows),
        "aggregate": {
            mask_name: _aggregate_mask(rows, mask_name) for mask_name in masks
        },
        "windows": rows,
    }


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def build_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ARCTIC reconstruction infill metrics",
        "",
        f"- Protocol: `{report['protocol']}`",
        f"- Windows: {report['num_windows']}",
        f"- FPS: {report['fps']} ({report['fps_source']})",
        "- Infill means GT-valid but outside the package/reference image visibility mask.",
        "- C0 uses the nearest usable predicted-camera anchor independently per hand.",
        "- Method-specific counts exclude non-finite or implausible prediction geometry (|coordinate| >= 10 m).",
        "- Direct-vs-C0 deltas in JSON are computed only on their shared valid hand-frames.",
        "",
        "| Mask | Method | Hand-frames | MPJPE abs (mm) | MPJPE RR (mm) | PA-MPJPE (mm) | Segment W (mm) | Segment WA (mm) | Segment RTE (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mask_name in report["masks"]:
        block = report["aggregate"][mask_name]
        for method_name, label in (("direct", "Direct"), ("c0_rollout", "C0 rollout")):
            metrics = block[method_name]
            lines.append(
                "| "
                + " | ".join(
                    (
                        mask_name,
                        label,
                        str(metrics.get("valid_hand_frames", 0)),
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
            "## Shared-frame comparison",
            "",
            "| Mask | Shared hand-frames | Direct MPJPE (mm) | C0 MPJPE (mm) | C0 - Direct (mm) | Direct PA (mm) | C0 PA (mm) | Direct Segment W (mm) | C0 Segment W (mm) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mask_name in report["masks"]:
        block = report["aggregate"][mask_name]
        shared = block["shared_comparison"]
        direct = shared["direct"]
        rollout = shared["c0_rollout"]
        delta = shared["c0_minus_direct"]
        lines.append(
            "| "
            + " | ".join(
                (
                    mask_name,
                    str(block["shared_evaluable_hand_frames"]),
                    _fmt(direct.get("mpjpe_abs_mm")),
                    _fmt(rollout.get("mpjpe_abs_mm")),
                    _fmt(delta.get("mpjpe_abs_mm")),
                    _fmt(direct.get("pa_mpjpe_mm")),
                    _fmt(rollout.get("pa_mpjpe_mm")),
                    _fmt(direct.get("w_mpjpe_mm")),
                    _fmt(rollout.get("w_mpjpe_mm")),
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "`Segment W/WA/RTE` is computed independently on each contiguous selected target segment, so frames outside the requested mask are not leaked into the alignment.",
            "",
        ]
    )
    return "\n".join(lines)


def print_summary(report: dict[str, Any]) -> None:
    print(
        f"ARCTIC infill report: windows={report['num_windows']} fps={report['fps']}",
        flush=True,
    )
    for mask_name in report["masks"]:
        block = report["aggregate"][mask_name]
        direct = block["direct"]
        rollout = block["c0_rollout"]
        print(
            f"[{mask_name}] requested={block['requested_hand_frames']} "
            f"n_direct={direct.get('valid_hand_frames', 0)} "
            f"n_c0={rollout.get('valid_hand_frames', 0)} "
            f"MPJPE direct={_fmt(direct.get('mpjpe_abs_mm'))}mm "
            f"c0={_fmt(rollout.get('mpjpe_abs_mm'))}mm; "
            f"PA direct={_fmt(direct.get('pa_mpjpe_mm'))}mm "
            f"c0={_fmt(rollout.get('pa_mpjpe_mm'))}mm; "
            f"segment-W direct={_fmt(direct.get('w_mpjpe_mm'))}mm "
            f"c0={_fmt(rollout.get('w_mpjpe_mm'))}mm",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--prediction-name", default="reconstruction")
    parser.add_argument("--seq", action="append")
    parser.add_argument("--mask", action="append", choices=MASK_NAMES)
    parser.add_argument("--fps", type=float)
    parser.add_argument(
        "--mano-assets-root",
        type=Path,
        default=ROOT_DIR / "assets/mano_v1_2",
    )
    parser.add_argument(
        "--allow-visibility-fallback",
        action="store_true",
        help="Allow active detector has_bbx_mask when preserved reference visibility is absent.",
    )
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    print_summary(report)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
        print(f"JSON: {args.out_json}", flush=True)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(build_markdown(report), encoding="utf-8")
        print(f"Markdown: {args.out_md}", flush=True)
    if args.out_json is None and args.out_md is None:
        print(text, end="")


if __name__ == "__main__":
    main()
