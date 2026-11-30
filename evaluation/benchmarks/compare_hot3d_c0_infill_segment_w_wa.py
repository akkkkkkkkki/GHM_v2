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

from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.h5_sample import load_eval_sample  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    masked_segment_motion_metrics,
)
from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    DEFAULT_PROCESSED_ROOT,
    RawManoRuntime,
    canonical_prediction_geometry,
    load_json,
    load_pt,
    raw_sequence,
)


DEFAULT_BASELINE_PREDICTION = "ours_diffusion_inpaint_c0_no_post"
DEFAULT_CANDIDATE_PREDICTION = "ours_diffusion_inpaint_c0_bidirectional"
METRIC_KEYS = (
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    "w_se3_mpjpe_mm",
    "wa_se3_mpjpe_mm",
    "rte_percent",
)
ANCHOR_TYPES = ("two_sided", "left_only", "right_only")


def segment_anchor_type(segment: dict[str, Any]) -> str:
    declared = segment.get("anchor_type")
    if declared in (*ANCHOR_TYPES, "neither"):
        return str(declared)
    has_left = segment.get("left_anchor") is not None
    has_right = segment.get("right_anchor") is not None
    if has_left and has_right:
        return "two_sided"
    if has_left:
        return "left_only"
    if has_right:
        return "right_only"
    return "neither"




def prediction_path(run: Path, seq: str, prediction_name: str) -> Path:
    return (
        run
        / "hot3d/test"
        / f"seq_{seq}"
        / "predictions"
        / prediction_name
        / "predict_output.pt"
    )


def canonical_world_joints(
    path: Path,
    runtime: RawManoRuntime,
) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(path)
    prediction = load_pt(path)
    joints, verts, prediction_space = canonical_prediction_geometry(
        prediction, runtime
    )
    if prediction_space != "world":
        raise ValueError(f"Expected world prediction in {path}, got {prediction_space}")
    return canonicalize_mano21_joints(joints, verts)


def weighted_metrics(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    total_frames = sum(int(row["length"]) for row in rows)
    result: dict[str, float | int | None] = {
        "segments": len(rows),
        "hand_frames": total_frames,
    }
    for method in ("baseline", "candidate"):
        for key in METRIC_KEYS:
            pairs = [
                (float(row[method][key]), int(row["length"]))
                for row in rows
                if row[method][key] is not None
            ]
            denominator = sum(weight for _, weight in pairs)
            result[f"{method}_{key}"] = (
                sum(value * weight for value, weight in pairs) / denominator
                if denominator
                else None
            )
    for key in METRIC_KEYS:
        baseline = result[f"baseline_{key}"]
        candidate = result[f"candidate_{key}"]
        result[f"delta_{key}"] = (
            float(candidate) - float(baseline)
            if baseline is not None and candidate is not None
            else None
        )
    return result


def segment_outcomes(rows: list[dict[str, Any]]) -> dict[str, int]:
    tolerance = 1e-6

    def direction(value: float | None) -> int:
        if value is None or abs(value) <= tolerance:
            return 0
        return -1 if value < 0.0 else 1

    outcomes = {
        "segments": len(rows),
        "w_improved": 0,
        "w_worsened": 0,
        "w_unchanged_or_unavailable": 0,
        "wa_improved": 0,
        "wa_worsened": 0,
        "wa_unchanged_or_unavailable": 0,
        "both_improved": 0,
        "both_worsened": 0,
        "mixed_or_unchanged": 0,
    }
    for row in rows:
        delta = row["candidate_minus_baseline"]
        w_direction = direction(delta["w_mpjpe_mm"])
        wa_direction = direction(delta["wa_mpjpe_mm"])
        outcomes[
            "w_improved"
            if w_direction < 0
            else "w_worsened"
            if w_direction > 0
            else "w_unchanged_or_unavailable"
        ] += 1
        outcomes[
            "wa_improved"
            if wa_direction < 0
            else "wa_worsened"
            if wa_direction > 0
            else "wa_unchanged_or_unavailable"
        ] += 1
        if w_direction < 0 and wa_direction < 0:
            outcomes["both_improved"] += 1
        elif w_direction > 0 and wa_direction > 0:
            outcomes["both_worsened"] += 1
        else:
            outcomes["mixed_or_unchanged"] += 1
    return outcomes


def segment_metrics(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    *,
    start: int,
    end: int,
    side_index: int,
) -> dict[str, float | int | None]:
    segment_length = end - start
    if segment_length < 1:
        raise ValueError(f"Expected positive segment length, got [{start}, {end})")
    common_length = min(pred_joints.shape[0], gt_joints.shape[0])
    if end > common_length:
        raise IndexError(
            f"Segment [{start}, {end}) exceeds prediction/GT length {common_length}"
        )
    hand_mask = torch.ones(segment_length, 1, dtype=torch.bool)
    return masked_segment_motion_metrics(
        pred_joints[start:end, side_index : side_index + 1],
        gt_joints[start:end, side_index : side_index + 1],
        hand_mask,
    )


def format_value(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare no-post and bidirectional W/WA on every complete HOT3D "
            "infill gap; each gap receives its own alignment transform."
        )
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--seq",
        nargs="+",
        help="Optional sequence ids; omit to compare every sequence in the manifest.",
    )
    parser.add_argument("--baseline-run", type=Path)
    parser.add_argument(
        "--baseline-prediction-name", default=DEFAULT_BASELINE_PREDICTION
    )
    parser.add_argument("--candidate-run", type=Path)
    parser.add_argument(
        "--candidate-prediction-name", default=DEFAULT_CANDIDATE_PREDICTION
    )
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument(
        "--gt-h5-root",
        type=Path,
        help="Optional package root containing hot3d/test/seq_*.h5.",
    )
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()

    baseline_run = args.baseline_run or args.run_root / "c0_missing_only/run"
    candidate_run = (
        args.candidate_run or args.run_root / "c0_bidirectional_anchored/run"
    )
    manifest = load_json(args.manifest)
    rows_by_seq = {str(row["seq"]): row for row in manifest["sequences"]}
    available_in_order = [str(row["seq"]) for row in manifest["sequences"]]
    seqs = (
        [str(value).removeprefix("seq_") for value in args.seq]
        if args.seq
        else available_in_order
    )
    missing = sorted(set(seqs) - rows_by_seq.keys())
    if missing:
        raise KeyError(f"Sequences are absent from manifest: {missing}")

    runtime = RawManoRuntime(args.mano_assets_root)
    sequence_rows: list[dict[str, Any]] = []
    all_segments: list[dict[str, Any]] = []
    for seq in seqs:
        manifest_row = rows_by_seq[seq]
        gt_path = (
            args.gt_h5_root / "hot3d/test" / f"seq_{seq}.h5"
            if args.gt_h5_root is not None
            else Path(manifest_row["h5_path"])
        )
        if not gt_path.is_file():
            raise FileNotFoundError(gt_path)
        gt_sample = load_eval_sample(gt_path)
        raw = raw_sequence(gt_sample, args.processed_root, runtime)
        gt_joints = canonicalize_mano21_joints(
            raw["gt_joints"], raw["gt_verts"]
        )
        baseline_joints = canonical_world_joints(
            prediction_path(baseline_run, seq, args.baseline_prediction_name),
            runtime,
        )
        candidate_joints = canonical_world_joints(
            prediction_path(candidate_run, seq, args.candidate_prediction_name),
            runtime,
        )

        segment_rows: list[dict[str, Any]] = []
        for segment_index, segment in enumerate(manifest_row["segments"]):
            start = int(segment["start"])
            end = int(segment["end_exclusive"])
            side_index = int(segment["side_index"])
            baseline = segment_metrics(
                baseline_joints,
                gt_joints,
                start=start,
                end=end,
                side_index=side_index,
            )
            candidate = segment_metrics(
                candidate_joints,
                gt_joints,
                start=start,
                end=end,
                side_index=side_index,
            )
            comparison = {
                key: (
                    float(candidate[key]) - float(baseline[key])
                    if baseline[key] is not None and candidate[key] is not None
                    else None
                )
                for key in METRIC_KEYS
            }
            row = {
                "seq": seq,
                "segment_index": segment_index,
                "side": segment.get("side", ("left", "right")[side_index]),
                "side_index": side_index,
                "start": start,
                "end_exclusive": end,
                "length": end - start,
                "anchor_type": segment_anchor_type(segment),
                "baseline": baseline,
                "candidate": candidate,
                "candidate_minus_baseline": comparison,
            }
            segment_rows.append(row)
            all_segments.append(row)
        sequence_rows.append(
            {
                "seq": seq,
                "sequence_id": manifest_row.get("sequence_id"),
                "segments": segment_rows,
                "weighted": weighted_metrics(segment_rows),
            }
        )

    by_anchor_type: dict[str, dict[str, Any]] = {}
    for anchor_name in ANCHOR_TYPES:
        anchor_rows = [
            row for row in all_segments if row["anchor_type"] == anchor_name
        ]
        by_anchor_type[anchor_name] = {
            "weighted": weighted_metrics(anchor_rows),
            "segment_outcomes": segment_outcomes(anchor_rows),
        }

    payload = {
        "protocol": {
            "scope": "each complete manifest gap, excluding visible anchors",
            "w": "fit one Sim(3) on the first two gap frames and score the full gap",
            "wa": "fit one Sim(3) on all gap frames and score the full gap",
            "aggregation": "hand-frame-weighted across independently aligned gaps",
            "delta": "candidate minus baseline; positive means worse error",
        },
        "manifest": str(args.manifest.resolve()),
        "baseline_run": str(baseline_run.resolve()),
        "baseline_prediction_name": args.baseline_prediction_name,
        "candidate_run": str(candidate_run.resolve()),
        "candidate_prediction_name": args.candidate_prediction_name,
        "sequences": sequence_rows,
        "weighted": weighted_metrics(all_segments),
        "segment_outcomes": segment_outcomes(all_segments),
        "by_anchor_type": by_anchor_type,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    print(
        "seq side frames | W baseline -> candidate (delta) | "
        "WA baseline -> candidate (delta)"
    )
    for row in all_segments:
        baseline = row["baseline"]
        candidate = row["candidate"]
        delta = row["candidate_minus_baseline"]
        print(
            f"{row['seq']:>3} {row['side']:<5} "
            f"{row['start']:>3}:{row['end_exclusive']:<3} "
            f"({row['length']:>2}) | "
            f"{format_value(baseline['w_mpjpe_mm'])} -> "
            f"{format_value(candidate['w_mpjpe_mm'])} "
            f"({format_value(delta['w_mpjpe_mm'])}) | "
            f"{format_value(baseline['wa_mpjpe_mm'])} -> "
            f"{format_value(candidate['wa_mpjpe_mm'])} "
            f"({format_value(delta['wa_mpjpe_mm'])})"
        )
    weighted = payload["weighted"]
    print(
        "weighted       | "
        f"{format_value(weighted['baseline_w_mpjpe_mm'])} -> "
        f"{format_value(weighted['candidate_w_mpjpe_mm'])} "
        f"({format_value(weighted['delta_w_mpjpe_mm'])}) | "
        f"{format_value(weighted['baseline_wa_mpjpe_mm'])} -> "
        f"{format_value(weighted['candidate_wa_mpjpe_mm'])} "
        f"({format_value(weighted['delta_wa_mpjpe_mm'])})"
    )
    if args.out_json is not None:
        print(args.out_json)


if __name__ == "__main__":
    main()
