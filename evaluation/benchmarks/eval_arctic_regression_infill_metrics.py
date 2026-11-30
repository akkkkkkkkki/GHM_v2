#!/usr/bin/env python3
"""Score one-pass ARCTIC regression on frozen missing-hand windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.build_hot3d_c0_infill_no_post import (  # noqa: E402
    manifest_case_id,
)
from script.eval_metrics.c0_rollout_metrics import (  # noqa: E402
    batch_extrinsics,
    camera_points_to_c0,
)
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (  # noqa: E402
    LENGTH_SCOPES,
    aggregate,
    camera_go_to_c0,
    gap_bin,
    interpolation_params,
    nearest_observation,
    params_to_joints,
    rollout_target_orientations,
    score_one,
    sequence_segments,
)
from script.eval_metrics.reconstruction_infill import (  # noqa: E402
    evaluation_masks,
    load_pt,
)
from script.eval_metrics.model_metrics import load_mano_params  # noqa: E402
from script.eval_metrics.run_arctic_regression_infill_model import (  # noqa: E402
    PREDICTION_NAME,
    PROTOCOL,
    SCHEMA,
)


REPORT_SCHEMA = "arctic_allgap_infill_ours_metrics_v3"
METHODS = ("regression", "interpolation")
SCOPES = (
    "primary_anchored",
    "all_targets",
    "true_offimage",
    "detector_missing",
    "two_sided",
    "left_only",
    "right_only",
    "no_anchor",
    "short_1_15",
    "medium_16_30",
    "long_31_60",
    "extra_long_61_plus",
    "left",
    "right",
)


def prediction_directory(
    source_run: Path,
    case_id: str,
    prediction_name: str,
) -> Path:
    directory = case_id if case_id.startswith("seq_") else f"seq_{case_id}"
    return (
        source_run
        / "arctic"
        / "test"
        / directory
        / "predictions"
        / prediction_name
    )


def build_case_protocol(
    sample: dict[str, Any],
    prediction: dict[str, Any],
    *,
    gt_finite: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    observed_raw = torch.as_tensor(prediction["observed_hand_mask"]).bool()
    length = int(sample["length"])
    if tuple(observed_raw.shape) != (length, 2):
        raise ValueError(
            "Expected observed_hand_mask shape "
            f"{(length, 2)}, got {tuple(observed_raw.shape)}"
        )
    masks, _ = evaluation_masks(
        sample,
        length=length,
        gt_finite=gt_finite,
        require_reference_visibility=True,
    )
    observed = masks["all"] & observed_raw
    target = masks["all"] & ~observed_raw
    masks = {
        **masks,
        "observed": observed,
        "all_targets": target,
        "true_offimage": target & masks["infill"],
        "detector_missing": target & masks["detector_missing"],
    }
    segments = segments_from_masks(target, observed)
    return {"segments": segments}, masks


def segments_from_masks(
    target: torch.Tensor,
    observed: torch.Tensor,
) -> list[dict[str, Any]]:
    segments = []
    for start, end, side in sequence_segments(target):
        left, right, context = nearest_observation(observed, start, end, side)
        segments.append(
            {
                "start": start,
                "end_exclusive": end,
                "side_index": side,
                "length": end - start,
                "length_bin": gap_bin(end - start),
                "left_observation": left,
                "right_observation": right,
                "context": context,
            }
        )
    return segments


def direct_regression_params(
    prediction: dict[str, Any],
    sample: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    decoded = {
        key: torch.as_tensor(value).float()
        for key, value in prediction["regression_decode_dict"].items()
    }
    direct = {
        "hand_pose": decoded["hand_pose"],
        "betas": decoded["betas"],
        "transl_c0": decoded["transl_c0"],
        "global_orient_c0": camera_go_to_c0(
            decoded["global_orient_c"],
            torch.as_tensor(sample["T_w2c_raw"]).float(),
        ),
    }
    return decoded, direct


def prediction_params(
    prediction: dict[str, Any],
    sample: dict[str, Any],
    row: dict[str, Any],
    target: torch.Tensor,
    observed: torch.Tensor,
    method: str,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    decoded, direct = direct_regression_params(prediction, sample)
    if method == "interpolation":
        values, valid = interpolation_params(direct, row, target)
    elif method == "regression":
        values = {
            "hand_pose": decoded["hand_pose"].clone(),
            "betas": decoded["betas"].clone(),
            "transl_c0": decoded["transl_c0"].clone(),
        }
        encoding = str(prediction["encode_type"])
        if encoding == "cam0_abs_go_abs_transl":
            values["global_orient_c0"] = decoded["global_orient_c0"].clone()
            valid = target.clone()
        elif encoding == "cam0_prev_go_abs_transl":
            values["global_orient_c0"], valid = rollout_target_orientations(
                decoded["delta_global_orient_prev"],
                direct["global_orient_c0"],
                row,
                target,
            )
        else:
            raise ValueError(
                "ARCTIC regression infill follows the current HOT3D evaluator and "
                "supports cam0_prev_go_abs_transl or cam0_abs_go_abs_transl; got "
                f"{encoding!r}"
            )
    else:
        raise ValueError(f"Unsupported ARCTIC infill method: {method}")
    for key, value in values.items():
        value[observed] = direct[key][observed]
        valid &= torch.isfinite(value).reshape(*target.shape, -1).all(-1)
    direct_finite = torch.ones_like(observed)
    for value in direct.values():
        direct_finite &= torch.isfinite(value).reshape(*observed.shape, -1).all(-1)
    valid |= observed & direct_finite
    return values, valid


def gt_joints_c0(
    sample: dict[str, Any],
    endecoder: MANOEnDecoder,
) -> tuple[torch.Tensor, torch.Tensor]:
    mano_params = sample.get("mano_params_c")
    if not isinstance(mano_params, dict):
        raise KeyError("ARCTIC sample has no camera MANO ground truth")
    params = load_mano_params(mano_params, torch.device("cpu"))
    with torch.no_grad():
        geometry = endecoder.mano_forward(**params)
    joints_c = geometry["joints"][0].cpu()
    verts_c = geometry["verts"][0].cpu()
    finite = (
        torch.isfinite(joints_c).reshape(*joints_c.shape[:2], -1).all(-1)
        & torch.isfinite(verts_c).reshape(*verts_c.shape[:2], -1).all(-1)
    )
    camera = canonicalize_mano21_joints(joints_c, verts_c)
    c0 = camera_points_to_c0(
        camera[None],
        batch_extrinsics(sample["T_w2c_raw"], torch.device("cpu")),
    )[0].cpu()
    return c0, finite


def scope_mask(
    row: dict[str, Any],
    masks: dict[str, torch.Tensor],
    scope: str,
) -> torch.Tensor:
    target = masks["all_targets"]
    if scope in ("all_targets", "true_offimage", "detector_missing"):
        return masks[scope]
    selected = torch.zeros_like(target)
    if scope == "left":
        selected[:, 0] = target[:, 0]
        return selected
    if scope == "right":
        selected[:, 1] = target[:, 1]
        return selected
    for segment in row["segments"]:
        include = (
            segment["context"] != "no_anchor"
            if scope == "primary_anchored"
            else segment["context"] == scope
            if scope in ("two_sided", "left_only", "right_only", "no_anchor")
            else segment["length_bin"] == scope
        )
        if include:
            selected[
                int(segment["start"]) : int(segment["end_exclusive"]),
                int(segment["side_index"]),
            ] = True
    return selected & target


def evaluate_one(
    manifest_row: dict[str, Any],
    *,
    source_run: Path,
    prediction_name: str,
    case_field: str,
    endecoder: MANOEnDecoder,
) -> dict[str, Any]:
    case_id = manifest_case_id(manifest_row, case_field)
    directory = prediction_directory(source_run, case_id, prediction_name)
    prediction_path = directory / "predict_output.pt"
    sample_path = directory / "sample.pt"
    if not prediction_path.is_file() or not sample_path.is_file():
        raise FileNotFoundError(
            f"Incomplete regression cache for {case_id}: {directory}"
        )
    prediction = load_pt(prediction_path)
    if prediction.get("schema") != SCHEMA or prediction.get("protocol") != PROTOCOL:
        raise ValueError(
            f"Not an ARCTIC one-pass regression prediction: {prediction_path}"
        )
    sample = load_pt(sample_path)
    gt, gt_finite = gt_joints_c0(sample, endecoder)
    row, masks = build_case_protocol(
        sample,
        prediction,
        gt_finite=gt_finite,
    )
    scores = {}
    for method in METHODS:
        params, valid = prediction_params(
            prediction,
            sample,
            row,
            masks["all_targets"],
            masks["observed"],
            method,
        )
        pred = params_to_joints(endecoder, params, valid)
        scores[method] = {
            scope: score_one(
                pred,
                gt,
                scope_mask(row, masks, scope),
                masks["observed"],
                row,
            )
            for scope in SCOPES
        }
    return {
        "case_id": case_id,
        "source_sequence": str(manifest_row.get("seq", case_id)),
        "window_start": manifest_row.get("window_start"),
        "window_end": manifest_row.get("window_end"),
        "segments": row["segments"],
        "scores": scores,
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
        raise ValueError(f"No ARCTIC cases selected from {args.manifest}")
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).eval()
    cases = [
        evaluate_one(
            row,
            source_run=args.source_run,
            prediction_name=args.prediction_name,
            case_field=args.case_field,
            endecoder=endecoder,
        )
        for row in rows
    ]
    methods = {
        method: {
            scope: aggregate(
                [case["scores"][method][scope] for case in cases]
            )
            for scope in SCOPES
        }
        for method in METHODS
    }
    return {
        "schema": REPORT_SCHEMA,
        "protocol": PROTOCOL,
        "method_names": list(METHODS),
        "inference": (
            "one forward_regression_test call per non-overlapping window; "
            "no DDIM and no bidirectional blending"
        ),
        "orientation_decode": (
            "current HOT3D fair-eval semantics: absolute C0 orientation directly, "
            "or previous-frame orientation deltas unfolded from one available "
            "predicted regression anchor"
        ),
        "aggregation": {
            "frame_weighted": (
                "Ordinary metrics give each valid target hand-frame equal weight. "
                "Gap-W/Gap-WA are computed per gap and weighted by valid target "
                "hand-frame count."
            ),
            "equal_gap_macro": (
                "Compute every metric independently per contiguous target gap, "
                "then give every evaluable gap equal weight."
            ),
        },
        "checkpoint": str(args.ckpt.resolve()),
        "manifest": str(args.manifest.resolve()),
        "source_run": str(args.source_run.resolve()),
        "prediction_name": args.prediction_name,
        "num_cases": len(cases),
        "primary_scope": "primary_anchored",
        "methods": methods,
        # Kept for readers of the earlier regression-only report.
        "scopes": methods["regression"],
        "gap_length_population": {
            scope: {
                "label": label,
                "gap_count": sum(
                    segment["length_bin"] == scope
                    for case in cases
                    for segment in case["segments"]
                ),
                "target_hand_frames": sum(
                    int(segment["length"])
                    for case in cases
                    for segment in case["segments"]
                    if segment["length_bin"] == scope
                ),
            }
            for scope, label in LENGTH_SCOPES
        },
        "cases": cases,
    }


def show(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ARCTIC test all-gap infill: regression vs interpolation",
        "",
        f"Checkpoint: `{report['checkpoint']}`",
        "",
        (
            "一次 `forward_regression_test` 直接预测整段；"
            "没有 DDIM，也没有双向融合。"
        ),
        "",
        "## Frame-weighted metrics",
        "",
        (
            "| Method | Scope | Frames | Coverage | C0 MPJPE (mm) | Wrist (mm) | "
            "RR MPJPE (mm) | PA-MPJPE (mm) | Gap-W (mm) | Gap-WA (mm) | "
            "Boundary velocity error (mm) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        for scope in SCOPES:
            value = report["methods"][method][scope]
            lines.append(
                "| "
                + " | ".join(
                    (
                        method,
                        scope,
                        f"{value['valid_hand_frames']}/{value['requested_hand_frames']}",
                        show(value.get("prediction_coverage")),
                        show(value.get("mpjpe_abs_mm")),
                        show(value.get("wrist_l2_mm")),
                        show(value.get("mpjpe_root_relative_mm")),
                        show(value.get("pa_mpjpe_mm")),
                        show(value.get("gap_w_mpjpe_mm")),
                        show(value.get("gap_wa_mpjpe_mm")),
                        show(value.get("boundary_velocity_error_mm")),
                    )
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## Equal-gap macro metrics",
            "",
            (
                "每个连续 gap 先独立计算指标，再让每个可评 gap 等权；"
                "W 至少需要两个有效 target 帧，WA 至少需要一个。"
            ),
            "",
            (
                "| Method | Scope | Valid/Requested gaps | W gaps | WA gaps | "
                "C0 MPJPE (mm) | Wrist (mm) | RR MPJPE (mm) | PA-MPJPE (mm) | "
                "Gap-W (mm) | Gap-WA (mm) |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in METHODS:
        for scope in SCOPES:
            value = report["methods"][method][scope]
            lines.append(
                "| "
                + " | ".join(
                    (
                        method,
                        scope,
                        f"{value['valid_gaps']}/{value['requested_gaps']}",
                        str(value["gap_w_valid_gaps"]),
                        str(value["gap_wa_valid_gaps"]),
                        show(value.get("gap_macro_mpjpe_abs_mm")),
                        show(value.get("gap_macro_wrist_l2_mm")),
                        show(value.get("gap_macro_mpjpe_root_relative_mm")),
                        show(value.get("gap_macro_pa_mpjpe_mm")),
                        show(value.get("gap_macro_w_mpjpe_mm")),
                        show(value.get("gap_macro_wa_mpjpe_mm")),
                    )
                )
                + " |"
            )
    lines.extend(
        [
            "",
            (
                "上面的首张表是 frame-weighted：普通指标按有效 target "
                "hand-frame 聚合；Gap-W/Gap-WA 先逐 gap 计算，再按该 gap 的"
                "有效 target hand-frame 数加权。"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--prediction-name", default=PREDICTION_NAME)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--case-field", default="case_id")
    parser.add_argument("--case", action="append")
    parser.add_argument(
        "--mano-assets-root",
        type=Path,
        default=ROOT_DIR / "assets/mano_v1_2",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.manifest = args.manifest.expanduser().resolve()
    args.source_run = args.source_run.expanduser().resolve()
    args.ckpt = args.ckpt.expanduser().resolve()
    args.mano_assets_root = args.mano_assets_root.expanduser().resolve()
    report = build_report(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.out_md.write_text(render_markdown(report), encoding="utf-8")
    primary = report["methods"]["regression"][report["primary_scope"]]
    print(
        "ARCTIC regression infill: "
        f"{primary['valid_hand_frames']}/{primary['requested_hand_frames']} "
        f"hand-frames, C0 MPJPE={show(primary.get('mpjpe_abs_mm'))} mm",
        flush=True,
    )
    print(f"JSON: {args.out_json}", flush=True)
    print(f"Markdown: {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
