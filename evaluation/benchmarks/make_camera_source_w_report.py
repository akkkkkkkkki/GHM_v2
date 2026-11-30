from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


OURS_SCHEMA = "ours_hot3d_common70_naive_c0_rollout_v1"
HANDFLOW_SCHEMA = "handflow_hot3d_common70_shared_yolo_v3"
W_ALIGNMENT_SCHEMA = "per_hand_first_two_valid_w_wa_sim3_c0_v2"
HANDS = ("left", "right")


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_float(value: Any, *, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def aggregate_rows(
    rows: list[dict[str, Any]],
    *,
    prefix: str = "",
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for metric in ("w", "wa"):
        value_key = f"{prefix}{metric}_mpjpe_mm"
        count_key = f"{prefix}{metric}_valid_hand_frames"
        numerator = 0.0
        denominator = 0
        for row in rows:
            count = int(row.get(count_key, 0) or 0)
            value = row.get(value_key)
            if count <= 0 or value is None:
                continue
            numerator += finite_float(value, label=value_key) * count
            denominator += count
        result[f"{metric}_mpjpe_mm"] = (
            numerator / denominator if denominator else None
        )
        result[f"{metric}_valid_hand_frames"] = denominator
    result["valid_hand_frames"] = result["w_valid_hand_frames"]
    return result


def per_hand_aggregates(
    rows: list[dict[str, Any]],
    *,
    prefix: str = "",
) -> dict[str, dict[str, Any]]:
    return {
        hand: aggregate_rows(
            [row["per_hand"][hand] for row in rows],
            prefix=prefix,
        )
        for hand in HANDS
    }


def report_scope(
    report: dict[str, Any],
    scope: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    block = report[scope]
    return block["aggregate"], block["per_seq"]


def make_method_row(
    *,
    method: str,
    camera_source: str,
    prediction_route: str,
    gt_target_route: str,
    aggregate: dict[str, Any],
    rows: list[dict[str, Any]],
    prefix: str,
    requested_hand_frames: int,
    source: Path,
) -> dict[str, Any]:
    recomputed = aggregate_rows(rows, prefix=prefix)
    for key in ("w_mpjpe_mm", "wa_mpjpe_mm"):
        report_value = finite_float(
            aggregate[f"{prefix}{key}"], label=f"{method} {key}"
        )
        if abs(report_value - float(recomputed[key])) > 1e-9:
            raise ValueError(
                f"{method} aggregate mismatch for {key}: "
                f"report={report_value} recomputed={recomputed[key]}"
            )
    return make_preaggregated_method_row(
        method=method,
        camera_source=camera_source,
        prediction_route=prediction_route,
        gt_target_route=gt_target_route,
        aggregate=aggregate,
        per_hand=per_hand_aggregates(rows, prefix=prefix),
        prefix=prefix,
        requested_hand_frames=requested_hand_frames,
        source=source,
    )


def make_preaggregated_method_row(
    *,
    method: str,
    camera_source: str,
    prediction_route: str,
    gt_target_route: str,
    aggregate: dict[str, Any],
    per_hand: dict[str, dict[str, Any]],
    prefix: str,
    requested_hand_frames: int,
    source: Path,
) -> dict[str, Any]:
    metrics = {
        "w_mpjpe_mm": finite_float(
            aggregate[f"{prefix}w_mpjpe_mm"], label=f"{method} W"
        ),
        "wa_mpjpe_mm": finite_float(
            aggregate[f"{prefix}wa_mpjpe_mm"], label=f"{method} WA"
        ),
        "w_valid_hand_frames": int(
            aggregate[f"{prefix}w_valid_hand_frames"]
        ),
        "wa_valid_hand_frames": int(
            aggregate[f"{prefix}wa_valid_hand_frames"]
        ),
    }
    metrics["valid_hand_frames"] = metrics["w_valid_hand_frames"]
    if metrics["w_valid_hand_frames"] != metrics["wa_valid_hand_frames"]:
        raise ValueError(f"{method} has different W and WA supports")
    recomputed = aggregate_rows(list(per_hand.values()))
    for key in ("w_mpjpe_mm", "wa_mpjpe_mm"):
        if abs(metrics[key] - float(recomputed[key])) > 1e-9:
            raise ValueError(
                f"{method} aggregate mismatch for {key}: "
                f"report={metrics[key]} recomputed={recomputed[key]}"
            )
    if metrics["valid_hand_frames"] > requested_hand_frames:
        raise ValueError(
            f"{method} evaluates {metrics['valid_hand_frames']} frames but only "
            f"{requested_hand_frames} were requested"
        )
    return {
        "method": method,
        "camera_source": camera_source,
        "prediction_route": prediction_route,
        "gt_target_route": gt_target_route,
        "requested_hand_frames": requested_hand_frames,
        "coverage": metrics["valid_hand_frames"] / max(requested_hand_frames, 1),
        **metrics,
        "per_hand": per_hand,
        "source": str(source),
        "source_sha256": sha256(source),
    }


def aggregate_baseline_on_anchor_hands(
    baseline_rows: list[dict[str, Any]],
    anchor_rows: list[dict[str, Any]],
    *,
    prefix: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Keep a baseline sequence-hand iff the naive-C0 anchor is valid at t=0."""

    if len(baseline_rows) != len(anchor_rows):
        raise ValueError("Baseline and anchor reports have different row counts")
    selected: dict[str, list[dict[str, Any]]] = {hand: [] for hand in HANDS}
    for baseline, anchor in zip(baseline_rows, anchor_rows, strict=True):
        if str(baseline.get("seq")) != str(anchor.get("seq")):
            raise ValueError("Baseline and anchor report sequence orders differ")
        for hand in HANDS:
            anchor_count = int(
                anchor["per_hand"][hand].get("valid_hand_frames", 0) or 0
            )
            if anchor_count > 0:
                selected[hand].append(baseline["per_hand"][hand])
    per_hand = {
        hand: aggregate_rows(selected[hand], prefix=prefix) for hand in HANDS
    }
    aggregate = aggregate_rows(
        [row for hand in HANDS for row in selected[hand]], prefix=prefix
    )
    return aggregate, per_hand


def audit_camera_override(
    run_root: Path,
    expected_seqs: list[str],
    expected_source: str | None,
) -> dict[str, Any]:
    rows = []
    missing = []
    invalid = []
    for seq in expected_seqs:
        path = (
            run_root
            / f"seq_{seq}/predictions/ours_detector/regression_direct_meta.json"
        )
        if not path.is_file():
            missing.append(str(path))
            continue
        metadata = load_json(path)
        override = metadata.get("camera_trajectory_override")
        actual_source = (
            override.get("source") if isinstance(override, dict) else None
        )
        if actual_source != expected_source:
            invalid.append(
                {
                    "seq": seq,
                    "path": str(path),
                    "expected": expected_source,
                    "actual": actual_source,
                }
            )
        if isinstance(override, dict):
            trajectory_path = Path(str(override.get("path", "")))
            if not trajectory_path.is_file():
                invalid.append(
                    {
                        "seq": seq,
                        "path": str(path),
                        "reason": "recorded trajectory path is missing",
                        "trajectory_path": str(trajectory_path),
                    }
                )
        rows.append(str(path))
    if missing or invalid:
        raise ValueError(
            "Camera-input provenance audit failed: "
            f"missing={len(missing)} invalid={len(invalid)}; "
            f"examples={(missing + [str(item) for item in invalid])[:3]}"
        )
    return {
        "expected_source": expected_source or "sample_gt_T_w2c_raw",
        "audited_sequences": len(rows),
        "status": "pass",
        "metadata_files": rows,
    }


def delta(new: dict[str, Any], reference: dict[str, Any]) -> dict[str, float]:
    result = {}
    for key in ("w_mpjpe_mm", "wa_mpjpe_mm"):
        absolute = float(new[key]) - float(reference[key])
        result[f"{key}_absolute"] = absolute
        result[f"{key}_percent"] = 100.0 * absolute / float(reference[key])
    return result


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "ours_gt": args.ours_gt,
        "ours_vipe": args.ours_vipe,
        "hawor_native_slam": args.hawor_native_slam,
        "handflow_vipe": args.handflow_vipe,
    }
    if args.hawor_gt_extrinsic_diagnostic is not None:
        paths["hawor_gt_extrinsic_diagnostic"] = (
            args.hawor_gt_extrinsic_diagnostic
        )
    reports = {name: load_json(path) for name, path in paths.items()}
    for name in ("ours_gt", "ours_vipe"):
        if reports[name].get("schema") != OURS_SCHEMA:
            raise ValueError(f"Unexpected {name} schema: {reports[name].get('schema')}")
        if reports[name].get("evaluator_applies_time_varying_gt_extrinsics_to_prediction") is not False:
            raise ValueError(f"{name} is not a naive-C0 rollout report")
        if reports[name].get("translation_anchor_source") != "pred":
            raise ValueError(f"{name} does not use the predicted C0 anchor")
        if reports[name].get("require_valid_first_frame") is not True:
            raise ValueError(f"{name} does not require a valid first-frame anchor")
    if reports["handflow_vipe"].get("schema") != HANDFLOW_SCHEMA:
        raise ValueError("Unexpected HandFlow report schema")
    if reports["hawor_native_slam"].get("schema") != "hawor_hot3d_common70_native_slam_v1":
        raise ValueError("Unexpected HaWoR native-SLAM report schema")
    if reports["hawor_native_slam"].get("world_alignment_schema") != W_ALIGNMENT_SCHEMA:
        raise ValueError("Unexpected HaWoR native-SLAM W/WA alignment schema")
    diagnostic = reports.get("hawor_gt_extrinsic_diagnostic")
    if diagnostic is not None and (
        diagnostic.get("world_metric_coordinate_frame") != "first_raw_camera_c0_fixed"
    ):
        raise ValueError("Optional HaWoR diagnostic is not GT-extrinsic C0")

    expected_seqs = [str(value) for value in reports["ours_gt"]["seqs"]]
    for name, report in reports.items():
        if [str(value) for value in report.get("seqs", [])] != expected_seqs:
            raise ValueError(f"{name} sequence selection differs from ours_gt")
    selection_hashes = {
        reports[name].get("selection_sha256")
        for name in ("ours_gt", "ours_vipe", "handflow_vipe")
    }
    if len(selection_hashes) != 1 or None in selection_hashes:
        raise ValueError(f"Selection hash mismatch: {selection_hashes}")

    ours_gt_agg, ours_gt_rows = report_scope(reports["ours_gt"], "shared_yolo")
    ours_vipe_agg, ours_vipe_rows = report_scope(
        reports["ours_vipe"], "shared_yolo"
    )
    handflow_rows = reports["handflow_vipe"]["per_seq"]
    handflow_agg, handflow_per_hand = aggregate_baseline_on_anchor_hands(
        handflow_rows, ours_gt_rows, prefix="native_world_"
    )
    hawor_controlled = reports["hawor_native_slam"].get(
        "first_frame_shared_yolo"
    )
    if not isinstance(hawor_controlled, dict):
        raise ValueError("HaWoR report has no first-frame controlled block")
    requested = int(ours_gt_agg["valid_hand_frames"])
    if int(ours_vipe_agg["valid_hand_frames"]) != requested:
        raise ValueError("Ours GT and ViPE reports use different hand-frame masks")
    if int(handflow_agg["valid_hand_frames"]) != requested:
        raise ValueError("Anchor-filtered HandFlow and Ours masks differ")
    if int(hawor_controlled["requested_hand_frames"]) != requested:
        raise ValueError("Anchor-filtered HaWoR and Ours requested masks differ")
    base_shared_requested = int(
        ours_gt_agg["valid_hand_frames_before_anchor_filter"]
    )

    shared_rows = [
        make_method_row(
            method="Ours naive C0 rollout — GT camera input",
            camera_source="HOT3D GT T_w2c_raw model condition",
            prediction_route=reports["ours_gt"]["prediction_route"],
            gt_target_route="HOT3D GT T_w2c_raw defines target C0 only",
            aggregate=ours_gt_agg,
            rows=ours_gt_rows,
            prefix="",
            requested_hand_frames=requested,
            source=paths["ours_gt"],
        ),
        make_method_row(
            method="Ours naive C0 rollout — ViPE camera input",
            camera_source="inverse(HandFlow ViPE c2w) model condition",
            prediction_route=reports["ours_vipe"]["prediction_route"],
            gt_target_route="HOT3D GT T_w2c_raw defines target C0 only",
            aggregate=ours_vipe_agg,
            rows=ours_vipe_rows,
            prefix="",
            requested_hand_frames=requested,
            source=paths["ours_vipe"],
        ),
        make_preaggregated_method_row(
            method="HaWoR camera joints — native predicted SLAM",
            camera_source="HaWoR masked DROID-SLAM + Metric3D scale",
            prediction_route=(
                "HaWoR joints_cam(t) projected with predicted SLAM c2w; released "
                "per-1000-frame fixed GT SE(3) gauge"
            ),
            gt_target_route="HOT3D GT T_w2c_raw defines GT world target only",
            aggregate=hawor_controlled["aggregate"],
            per_hand=hawor_controlled["per_hand"],
            prefix="",
            requested_hand_frames=requested,
            source=paths["hawor_native_slam"],
        ),
        make_preaggregated_method_row(
            method="HandFlow camera joints — ViPE world",
            camera_source="HandFlow predicted ViPE c2w",
            prediction_route="HandFlow joints_cam(t) projected with predicted ViPE c2w",
            gt_target_route="HOT3D GT T_w2c_raw defines GT world target only",
            aggregate=handflow_agg,
            per_hand=handflow_per_hand,
            prefix="",
            requested_hand_frames=requested,
            source=paths["handflow_vipe"],
        ),
    ]
    right_requested = int(
        shared_rows[0]["per_hand"]["right"]["valid_hand_frames"]
    )
    for row in (shared_rows[1], shared_rows[3]):
        if int(row["per_hand"]["right"]["valid_hand_frames"]) != right_requested:
            raise ValueError(
                f"{row['method']} right-hand mask differs from Ours GT"
            )

    all_gt_rows = []
    for name, method, camera_source in (
        (
            "ours_gt",
            "Ours naive C0 rollout — GT camera input",
            "HOT3D GT T_w2c_raw model condition",
        ),
        (
            "ours_vipe",
            "Ours naive C0 rollout — ViPE camera input",
            "inverse(HandFlow ViPE c2w) model condition",
        ),
    ):
        aggregate, rows = report_scope(reports[name], "all_gt_valid")
        all_gt_rows.append(
            make_method_row(
                method=method,
                camera_source=camera_source,
                prediction_route=reports[name]["prediction_route"],
                gt_target_route="HOT3D GT T_w2c_raw defines target C0 only",
                aggregate=aggregate,
                rows=rows,
                prefix="",
                requested_hand_frames=int(
                    aggregate["valid_hand_frames_before_anchor_filter"]
                ),
                source=paths[name],
            )
        )
    hf_all = reports["handflow_vipe"]["all_gt_valid"]
    all_gt_rows.append(
        make_method_row(
            method="HandFlow camera joints — ViPE world",
            camera_source="HandFlow predicted ViPE c2w",
            prediction_route="HandFlow joints_cam(t) projected with predicted ViPE c2w",
            gt_target_route="HOT3D GT T_w2c_raw defines GT world target only",
            aggregate=hf_all["aggregate"],
            rows=hf_all["per_seq"],
            prefix="native_world_",
            requested_hand_frames=int(hf_all["aggregate"]["valid_hand_frames"]),
            source=paths["handflow_vipe"],
        )
    )

    audits = {}
    if args.ours_gt_run_root is not None:
        audits["ours_gt_camera_input"] = audit_camera_override(
            args.ours_gt_run_root, expected_seqs, None
        )
    if args.ours_vipe_run_root is not None:
        audits["ours_vipe_camera_input"] = audit_camera_override(
            args.ours_vipe_run_root, expected_seqs, "vipe_c2w_inverse"
        )

    return {
        "schema": "hot3d_common70_camera_source_w_comparison_v3",
        "selection_sha256": next(iter(selection_hashes)),
        "seqs": expected_seqs,
        "protocol": {
            "dataset": "HOT3D common70",
            "joint_definition": "MANO21 with shared fingertip vertices",
            "w_alignment": "independent Sim(3) per sequence and hand, fitted on first two valid frames",
            "wa_alignment": "independent Sim(3) per sequence and hand, fitted on all valid frames",
            "aggregation": "hand-frame weighted",
            "shared_yolo_hand_frames_before_first_frame_filter": (
                base_shared_requested
            ),
            "controlled_first_frame_shared_yolo_requested_hand_frames": (
                requested
            ),
        },
        "controlled_first_frame_shared_yolo": {
            "rows": shared_rows,
            "right_hand_requested_frames": right_requested,
            "ours_vipe_minus_ours_gt": delta(shared_rows[1], shared_rows[0]),
            "support_note": (
                f"The shared-YOLO protocol has {base_shared_requested} hand-frames. "
                "The controlled comparison keeps a sequence-hand only when it is valid "
                "in frame 0, matching naive-C0 anchoring. Ours GT, Ours ViPE, and "
                "HandFlow ViPE use all retained hand-frames. HaWoR is scored only where "
                "its temporal frontend returned a finite prediction; its coverage is "
                "recorded explicitly. HaWoR's "
                "released camera protocol uses its predicted motion and Metric3D scale, "
                "plus one fixed GT SE(3) gauge transform per 1000-frame SLAM chunk."
            ),
        },
        "all_gt_valid": {
            "rows": all_gt_rows,
            "ours_vipe_minus_ours_gt": delta(all_gt_rows[1], all_gt_rows[0]),
            "support_note": (
                "Ours requires a valid frame-0 hand anchor and therefore excludes "
                "otherwise GT-valid hand tracks absent at frame 0. HandFlow is shown on "
                "all GT-valid frames. HaWoR is omitted because it has no prediction for "
                "detector-missed or discarded short temporal fragments."
            ),
        },
        "camera_input_audits": audits,
        "hawor_single_slam_chunk": reports["hawor_native_slam"][
            "single_slam_chunk"
        ],
        "hawor_gt_extrinsic_diagnostic": (
            {
                "source": str(paths["hawor_gt_extrinsic_diagnostic"]),
                "aggregate": diagnostic["aggregate"],
                "note": (
                    "Diagnostic only: HaWoR camera-space hands projected by the "
                    "time-varying HOT3D GT extrinsics. Excluded from the main table."
                ),
            }
            if diagnostic is not None
            else None
        ),
        "conclusion": {
            "hawor_current_w_route": (
                "HaWoR camera-space joints projected with HaWoR's predicted masked "
                "DROID-SLAM trajectory and Metric3D scale; GT supplies only the released "
                "fixed per-chunk gauge and the evaluation target"
            ),
            "ours_gt_route": (
                "naive C0 rollout from the predicted frame-0 anchor, with GT camera "
                "trajectory consumed by the model"
            ),
            "ours_vipe_route": (
                "naive C0 rollout from the predicted frame-0 anchor, with predicted "
                "ViPE camera trajectory consumed by the model"
            ),
        },
    }


def fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# HOT3D common70 camera-source W/WA evaluation",
        "",
        "## Main result: shared HaWoR-YOLO mask + valid frame-0 anchor",
        "",
        "| Method | Camera source / projection | Evaluated / requested | W (mm) | WA (mm) |",
        "|---|---|---:|---:|---:|",
    ]
    controlled = report["controlled_first_frame_shared_yolo"]
    for row in controlled["rows"]:
        route = f"{row['camera_source']}; {row['prediction_route']}"
        lines.append(
            f"| {row['method']} | {route} | "
            f"{row['valid_hand_frames']:,} / {row['requested_hand_frames']:,} "
            f"({100.0 * row['coverage']:.2f}%) | "
            f"{fmt(row['w_mpjpe_mm'])} | {fmt(row['wa_mpjpe_mm'])} |"
        )
    change = controlled["ours_vipe_minus_ours_gt"]
    lines.extend(
        [
            "",
            (
                "Replacing only Ours' GT camera condition with ViPE changes W by "
                f"{change['w_mpjpe_mm_absolute']:+.2f} mm "
                f"({change['w_mpjpe_mm_percent']:+.2f}%) and WA by "
                f"{change['wa_mpjpe_mm_absolute']:+.2f} mm "
                f"({change['wa_mpjpe_mm_percent']:+.2f}%)."
            ),
            "",
            f"Support note: {controlled['support_note']}",
            "",
            "## Single right hand: shared mask + valid frame-0 anchor",
            "",
            "| Method | Evaluated / requested | W (mm) | WA (mm) |",
            "|---|---:|---:|---:|",
        ]
    )
    right_requested = int(controlled["right_hand_requested_frames"])
    for row in controlled["rows"]:
        metrics = row["per_hand"]["right"]
        valid = int(metrics["valid_hand_frames"])
        lines.append(
            f"| {row['method']} | {valid:,} / {right_requested:,} "
            f"({100.0 * valid / max(right_requested, 1):.2f}%) | "
            f"{fmt(metrics['w_mpjpe_mm'])} | {fmt(metrics['wa_mpjpe_mm'])} |"
        )
    lines.extend(
        [
            "",
            "## All GT-valid hand frames",
            "",
            "| Method | Hand-frames | W (mm) | WA (mm) |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in report["all_gt_valid"]["rows"]:
        lines.append(
            f"| {row['method']} | {row['valid_hand_frames']:,} | "
            f"{fmt(row['w_mpjpe_mm'])} | {fmt(row['wa_mpjpe_mm'])} |"
        )
    lines.extend(
        [
            "",
            f"Support note: {report['all_gt_valid']['support_note']}",
            "",
            "## Interpretation",
            "",
            (
                "The HaWoR main row uses HaWoR's own masked DROID-SLAM trajectory and "
                "Metric3D scale. Matching the released evaluator, each independent "
                "1000-frame SLAM chunk receives one fixed no-scale GT SE(3) gauge "
                "transform; no time-varying GT camera trajectory is applied to the hand."
            ),
            "",
            (
                "The `hawor_single_slam_chunk` block reports clips that never cross a "
                "1000-frame boundary using raw predicted SLAM. W/WA is invariant to a "
                "single fixed gauge transform, so this block isolates predicted camera "
                "motion without GT-assisted chunk stitching."
            ),
            "",
            (
                "Ours-GT and Ours-ViPE both score the model's naive C0 rollout from "
                "the predicted frame-0 anchor. The "
                "evaluator does not apply time-varying GT extrinsics to either "
                "prediction; GT extrinsics only construct the GT target. The difference "
                "between those two rows isolates the camera-condition source for the "
                "same checkpoint and hand-frame mask."
            ),
            "",
            "## Camera-input provenance audit",
            "",
        ]
    )
    for name, audit in report["camera_input_audits"].items():
        lines.append(
            f"- {name}: {audit['status']}, {audit['audited_sequences']}/"
            f"{len(report['seqs'])} sequences, source `{audit['expected_source']}`."
        )
    lines.extend(
        [
            "",
            "## Sources",
            "",
        ]
    )
    for row in controlled["rows"]:
        lines.append(f"- {row['method']}: `{row['source']}`")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine Ours/HaWoR/HandFlow W/WA camera-source evaluations."
    )
    parser.add_argument("--ours-gt", type=Path, required=True)
    parser.add_argument("--ours-vipe", type=Path, required=True)
    parser.add_argument("--hawor-native-slam", type=Path, required=True)
    parser.add_argument("--hawor-gt-extrinsic-diagnostic", type=Path)
    parser.add_argument("--handflow-vipe", type=Path, required=True)
    parser.add_argument("--ours-gt-run-root", type=Path)
    parser.add_argument("--ours-vipe-run-root", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_markdown(report), encoding="utf-8")
    print(args.output_json)
    print(args.output_md)


if __name__ == "__main__":
    main()
