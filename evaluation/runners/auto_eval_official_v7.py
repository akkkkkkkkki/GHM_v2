#!/usr/bin/env python3
"""Re-score one auto-eval prediction cache against official HOT3D v7 joints.

The normal auto-eval report is deliberately left untouched.  This command
writes a second, keeper-compatible metrics stream below
``RUN/auto_eval/official_v7``. Camera metrics and GT-extrinsic diagnostics
come from the camera rescorer; a separate pass scores the actual native C0
and ViPE trajectories. Only fully rescored rows can enter the world-aware
keeper ranking.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = Path(
    os.environ.get("GENMO_PYTHON", "/root/miniconda3/envs/genmo/bin/python")
)
DEFAULT_V7_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v7/hot3d/test"
)
DEFAULT_HANDFLOW_REPORT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/"
    "hot3d333_official_v7/handflow_common70.json"
)
GLOBAL_HANDFLOW_REPORT = ROOT_DIR.parent / "outputs/shared_detector_reference/hot3d333_official_v7/handflow_common70.json"
DEFAULT_GT_CACHE = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/"
    "hot3d333_official_v7/official_gt_geometry"
)
RESCORE_SCRIPT = ROOT_DIR / "script/eval_metrics/rescore_hot3d333_official_v7.py"
HANDS = ("both", "left", "right")
METRICS_SCHEMA = "genhand_auto_eval_official_v7_metrics_v3"
LEGACY_METRICS_SCHEMA = "genhand_auto_eval_official_v7_metrics_v1"
NATIVE_SCRIPT = ROOT_DIR / "script/eval_metrics/rescore_common70_native_official_v7.py"
DEFAULT_HANDFLOW_ROOT = ROOT_DIR.parent / "outputs/handflow_hot3d_common70_shared_ours_yolo"


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def accessible_handflow_report(path: Path) -> Path:
    """Use the exact global copy when the default project-backed link is absent."""
    if (not path.is_file() and path.resolve() == DEFAULT_HANDFLOW_REPORT.resolve()
            and GLOBAL_HANDFLOW_REPORT.is_file()):
        print(f"[official-v7] using global copy of default HandFlow report: {GLOBAL_HANDFLOW_REPORT}", flush=True)
        return GLOBAL_HANDFLOW_REPORT
    return path


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def scope(report: dict[str, Any], hand: str) -> dict[str, Any]:
    value = report.get("aggregate") if hand == "both" else (report.get("per_hand") or {}).get(hand)
    if not isinstance(value, dict):
        raise ValueError(f"Official report has no {hand} metrics")
    return value


def finite_metric(metrics: dict[str, Any], key: str) -> float:
    value = metrics.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Missing numeric metric {key!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite metric {key!r}: {result}")
    return result


def validate_report(report: dict[str, Any], *, method: str) -> None:
    if report.get("method") != method:
        raise ValueError(f"Expected method={method!r}, got {report.get('method')!r}")
    if report.get("selection") != "common70":
        raise ValueError("Keeper scoring requires official-v7 common70")
    if report.get("completed_sequences") != 70 or report.get("expected_sequences") != 70:
        raise ValueError("Official-v7 report is not complete 70/70")
    if "mano_hand_transl_v7" not in str(report.get("gt_reference_root")):
        raise ValueError("Official-v7 report does not identify the v7 GT root")
    for hand in HANDS:
        values = scope(report, hand)
        for key in (
            "mpjpe_abs_mm",
            "mpjpe_root_relative_mm",
            "pa_mpjpe_mm",
            "w_mpjpe_mm",
            "wa_mpjpe_mm",
            "cam_accel_error_mps2",
        ):
            finite_metric(values, key)


def keeper_row(
    step: int,
    official_report_path: Path,
    official: dict[str, Any],
    handflow: dict[str, Any],
    source_report_path: Path,
    source: dict[str, Any],
    native: dict[str, Any],
    native_report_path: Path,
) -> dict[str, Any]:
    if handflow.get("seqs") != official.get("seqs"):
        raise ValueError("Ours and HandFlow camera reports select different sequences")
    if (native.get("schema") != "common70_official_v7_native_world_v1"
            or native.get("prediction_uses_time_varying_gt_extrinsics") is not False
            or native.get("metric_target") != "hot3d_official_v7_joints"
            or native.get("completed_sequences") != 70
            or native.get("seqs") != official.get("seqs")):
        raise ValueError("Missing or mismatched official-v7 native trajectory report")
    detected: dict[str, Any] = {}
    scopes: dict[str, Any] = {}
    for hand in HANDS:
        ours = scope(official, hand)
        hf = scope(handflow, hand)
        if hf.get("valid_hand_frames") != ours.get("valid_hand_frames"):
            raise ValueError(f"Ours and HandFlow camera supports differ: {hand}")
        native_scope = native["scopes"][hand]
        for name in ("ours_native_c0", "handflow_native_vipe_world"):
            values = native_scope[name]
            for count in ("valid_hand_frames", "w_valid_hand_frames", "wa_valid_hand_frames"):
                if values.get(count) != ours.get("valid_hand_frames"):
                    raise ValueError(f"Native support differs from camera support: {hand}/{name}/{count}")
            for key in ("w_mpjpe_mm", "wa_mpjpe_mm"):
                finite_metric(values, key)
        detected[hand] = {
            "valid_hand_frames": ours.get("valid_hand_frames"),
            "mpjpe_mm": finite_metric(ours, "mpjpe_abs_mm"),
            "root_relative_mpjpe_mm": finite_metric(ours, "mpjpe_root_relative_mm"),
            "pa_mpjpe_mm": finite_metric(ours, "pa_mpjpe_mm"),
            "accel_error_mps2": finite_metric(ours, "cam_accel_error_mps2"),
        }
        scopes[hand] = {
            "handflow_shared_yolo": {
                "mpjpe_mm": finite_metric(hf, "mpjpe_abs_mm"),
                "pa_mpjpe_mm": finite_metric(hf, "pa_mpjpe_mm"),
                "coordinates": {
                    "camera": {
                        "root_relative_mpjpe_mm": finite_metric(
                            hf, "mpjpe_root_relative_mm"
                        )
                    }
                },
            },
            "world_grounded_shared_yolo": {
                # rescore_hot3d333_official_v7.py maps camera predictions with
                # the time-varying GT extrinsics.  These numbers are useful as
                # a GT-camera oracle, but they are not the model's decoded C0
                # trajectory and must never be labelled native C0.
                "ours_gt_extrinsic_projected_c0": {
                    "w_mpjpe_mm": finite_metric(ours, "w_mpjpe_mm"),
                    "wa_mpjpe_mm": finite_metric(ours, "wa_mpjpe_mm"),
                    "prediction_uses_time_varying_gt_extrinsics": True,
                },
                "handflow_gt_extrinsic_projected_c0": {
                    "w_mpjpe_mm": finite_metric(hf, "w_mpjpe_mm"),
                    "wa_mpjpe_mm": finite_metric(hf, "wa_mpjpe_mm"),
                    "prediction_uses_time_varying_gt_extrinsics": True,
                },
                **native_scope,
            },
        }
    return {
        "step": step,
        "report": str(official_report_path),
        "source_refit_report": str(source_report_path),
        "checkpoint": source.get("checkpoint"),
        "selection_sha256": (source.get("selection") or {}).get("sha256"),
        "metrics": {"detected_only": detected},
        "comparison_scopes": scopes,
        "metric_target": "hot3d_official_v7_joints",
        "native_world_validated": True,
        "native_world_report": str(native_report_path),
        "world_metric_semantics": (
            "ours_native_c0 decodes predicted C0 fields; handflow_native_vipe_world "
            "uses predicted ViPE poses; GT-extrinsic projection diagnostics are separate"
        ),
    }


def update_metrics(path: Path, run_dir: Path, run_name: str, row: dict[str, Any]) -> None:
    if path.is_file():
        payload = load_object(path)
        if payload.get("schema") not in (METRICS_SCHEMA, LEGACY_METRICS_SCHEMA, "genhand_auto_eval_official_v7_metrics_v2"):
            raise ValueError(f"Refusing to update incompatible metrics file: {path}")
        # Atomically migrate every historical row so one metrics stream cannot
        # contain two names for the same GT-extrinsic projection diagnostic.
        if payload.get("schema") != METRICS_SCHEMA:
            for old_row in payload.get("reports", []):
                if not isinstance(old_row, dict):
                    continue
                for old_scope in (old_row.get("comparison_scopes") or {}).values():
                    world = (old_scope or {}).get("world_grounded_shared_yolo") or {}
                    oracle = world.pop("ours_native_c0", None)
                    if isinstance(oracle, dict):
                        oracle["prediction_uses_time_varying_gt_extrinsics"] = True
                        world["ours_gt_extrinsic_projected_c0"] = oracle
                    hf_oracle = world.pop("handflow_native_vipe_world", None)
                    if isinstance(hf_oracle, dict):
                        hf_oracle["prediction_uses_time_varying_gt_extrinsics"] = True
                        world["handflow_gt_extrinsic_projected_c0"] = hf_oracle
                old_row["native_world_validated"] = False
                old_row["world_metric_semantics"] = (
                    "Ours and HandFlow W/WA are GT-extrinsic projection diagnostics; "
                    "native trajectory rescoring is pending"
                )
            payload["schema"] = METRICS_SCHEMA
    else:
        payload = {
            "schema": METRICS_SCHEMA,
            "run_dir": str(run_dir),
            "run_name": run_name,
            "metric_target": "hot3d_official_v7_joints",
            "reports": [],
        }
    reports = {
        int(item["step"]): item
        for item in payload.get("reports", [])
        if isinstance(item, dict) and isinstance(item.get("step"), int)
    }
    reports[int(row["step"])] = row
    payload["reports"] = [reports[step] for step in sorted(reports)]
    atomic_json(path, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--v7-root", type=Path, default=DEFAULT_V7_ROOT)
    parser.add_argument("--handflow-report", type=Path, default=DEFAULT_HANDFLOW_REPORT)
    parser.add_argument("--gt-cache-root", type=Path, default=DEFAULT_GT_CACHE)
    parser.add_argument("--handflow-root", type=Path, default=DEFAULT_HANDFLOW_ROOT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    output_dir = run_dir / "auto_eval/official_v7" / f"step_{args.step}"
    official_path = output_dir / "ours_common70.json"
    source = load_object(args.source_report)
    if args.force or not official_path.is_file():
        command = [
            str(args.python),
            str(RESCORE_SCRIPT),
            "--selection", "common70",
            "--method", "ours",
            "--device", "cpu",
            "--v7-root", str(args.v7_root),
            "--run-root", str(args.run_root),
            "--output-root", str(output_dir),
            "--gt-cache-root", str(args.gt_cache_root),
        ]
        if args.force:
            command.append("--force")
        subprocess.run(command, cwd=ROOT_DIR, check=True)

    official = load_object(official_path)
    args.handflow_report = accessible_handflow_report(args.handflow_report)
    handflow = load_object(args.handflow_report)
    validate_report(official, method="ours")
    validate_report(handflow, method="handflow")
    native_path = output_dir / "native_world_common70.json"
    command = [str(args.python), str(NATIVE_SCRIPT),
               "--official-report", str(official_path), "--run-root", str(args.run_root),
               "--handflow-root", str(args.handflow_root), "--gt-cache-root", str(args.gt_cache_root),
               "--output", str(native_path)]
    if args.force:
        command.append("--force")
    subprocess.run(command, cwd=ROOT_DIR, check=True,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    row = keeper_row(
        args.step,
        official_path,
        official,
        handflow,
        args.source_report,
        source,
        load_object(native_path),
        native_path,
    )
    metrics_path = run_dir / "auto_eval/official_v7/metrics.json"
    update_metrics(metrics_path, run_dir, args.run_name, row)
    print(f"official-v7 keeper metrics updated: step={args.step} path={metrics_path}")


if __name__ == "__main__":
    main()
