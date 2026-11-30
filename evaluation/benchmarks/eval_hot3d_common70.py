#!/usr/bin/env python3
"""Evaluate Ours on the 70 HOT3D clips held out by Ours, HaWoR, and HandFlow.

This is a fixed-split driver around ``eval_ckpt_shared_detector.py``.  It writes
combined, left-hand, and right-hand metrics for both the all-GT-frame Ours
infill result and the detected-frame-only Ours result.  Camera-output diagnostics
are kept separate from the fixed-frame comparison: Ours uses its native c0
head, while HandFlow uses its predicted ViPE c2w trajectory.  Camera-motion
input provenance is reported separately from output-coordinate provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
DEFAULT_HOT3D_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval"
)
DEFAULT_HANDFLOW_AGGREGATE = Path(
    "/inspire/hdd/global_user/ky26130/outputs/"
    "handflow_hot3d_common70_shared_ours_yolo/aggregate.json"
)
SHARED_EVAL_SCRIPT = ROOT_DIR / "script/eval_metrics/eval_ckpt_shared_detector.py"

COMMON_RECORDING_CLIP_COUNTS = {
    "P0001_9b6feab7": 12,
    "P0011_76ea6d47": 16,
    "P0011_cee8fe4f": 9,
    "P0012_f7e3880b": 8,
    "P0014_84ea2dcc": 25,
}
EXPECTED_CLIPS = sum(COMMON_RECORDING_CLIP_COUNTS.values())
EXPECTED_FRAMES_PER_CLIP = 150
HAND_NAMES = ("left", "right")

SUMMARY_METRIC_KEYS = (
    "mpvpe_abs_mm",
    "mpvpe_root_relative_mm",
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    "cam_accel_error_mps2",
    "cam_rte_percent",
    "pa_joint_auc_0_50",
    "camera_mpjpe_abs_mm",
    "camera_mpjpe_root_relative_mm",
    "camera_pa_mpjpe_mm",
    "camera_w_mpjpe_mm",
    "camera_wa_mpjpe_mm",
    "camera_accel_error_mps2",
    "camera_rte_percent",
    "camera_pa_joint_auc_0_50",
    "c0_mpjpe_abs_mm",
    "c0_mpjpe_root_relative_mm",
    "c0_pa_mpjpe_mm",
    "c0_w_mpjpe_mm",
    "c0_wa_mpjpe_mm",
    "c0_accel_error_mps2",
    "c0_rte_percent",
    "c0_pa_joint_auc_0_50",
    "native_world_mpjpe_abs_mm",
    "native_world_mpjpe_root_relative_mm",
    "native_world_pa_mpjpe_mm",
    "native_world_w_mpjpe_mm",
    "native_world_wa_mpjpe_mm",
    "native_world_accel_error_mps2",
    "native_world_rte_percent",
    "native_world_pa_joint_auc_0_50",
)
SUMMARY_NAME_MAP = {
    "mpvpe_abs_mm": "mpvpe_mm",
    "mpvpe_root_relative_mm": "root_relative_mpvpe_mm",
    "mpjpe_abs_mm": "mpjpe_mm",
    "mpjpe_root_relative_mm": "root_relative_mpjpe_mm",
    "pa_mpjpe_mm": "pa_mpjpe_mm",
    "w_mpjpe_mm": "w_mpjpe_mm",
    "wa_mpjpe_mm": "wa_mpjpe_mm",
    "cam_accel_error_mps2": "accel_error_mps2",
    "cam_rte_percent": "rte_percent",
    "pa_joint_auc_0_50": "pa_auc_0_50",
}

COORDINATE_METRIC_OUTPUT_KEYS = (
    "mpjpe_mm",
    "root_relative_mpjpe_mm",
    "pa_mpjpe_mm",
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    "accel_error_mps2",
    "rte_percent",
    "pa_auc_0_50",
)

COORDINATE_SOURCE_SUFFIXES = {
    "mpjpe_mm": "mpjpe_abs_mm",
    "root_relative_mpjpe_mm": "mpjpe_root_relative_mm",
    "pa_mpjpe_mm": "pa_mpjpe_mm",
    "w_mpjpe_mm": "w_mpjpe_mm",
    "wa_mpjpe_mm": "wa_mpjpe_mm",
    "accel_error_mps2": "accel_error_mps2",
    "rte_percent": "rte_percent",
    "pa_auc_0_50": "pa_joint_auc_0_50",
}

SUMMARY_WEIGHT_KEYS = (
    "valid_hand_frames",
    "valid_accel_triplets",
    "valid_rte_frames",
    "w_valid_hand_frames",
    "wa_valid_hand_frames",
    "camera_valid_accel_triplets",
    "camera_valid_rte_frames",
    "camera_w_valid_hand_frames",
    "camera_wa_valid_hand_frames",
    "c0_valid_accel_triplets",
    "c0_valid_rte_frames",
    "c0_w_valid_hand_frames",
    "c0_wa_valid_hand_frames",
    "native_world_valid_accel_triplets",
    "native_world_valid_rte_frames",
    "native_world_w_valid_hand_frames",
    "native_world_wa_valid_hand_frames",
)

REPORT_COORDINATES = ("camera", "c0", "native_world")
CONTROLLED_COORDINATES = ("camera", "c0")
OURS_NATIVE_C0_SCHEMA = "ours_hot3d_common70_native_c0_v3"
OURS_NATIVE_C0_ALL_GT_METHOD = "Ours-NativeC0-AllGT"
OURS_NATIVE_C0_SHARED_METHOD = "Ours-NativeC0-SharedYOLO"
WORLD_GROUNDED_METRIC_KEYS = ("w_mpjpe_mm", "wa_mpjpe_mm")
NATIVE_C0_MD_BEGIN = "<!-- common70-native-c0:start -->"
NATIVE_C0_MD_END = "<!-- common70-native-c0:end -->"
JOINT_COMPARISON_MD_BEGIN = "<!-- common70-joint-comparison:start -->"
JOINT_COMPARISON_MD_END = "<!-- common70-joint-comparison:end -->"


@dataclass(frozen=True)
class CommonClip:
    seq: str
    path: Path
    recording: str
    length: int
    gt_valid_left: int
    gt_valid_right: int


def decode_h5_scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def normalize_hot3d_root(root: Path) -> Path:
    """Return the package parent whose child is ``hot3d``."""

    resolved = root.expanduser().resolve()
    return resolved.parent if resolved.name == "hot3d" else resolved


def sequence_number(path: Path) -> int:
    match = re.fullmatch(r"seq_(\d+)\.h5", path.name)
    if match is None:
        raise ValueError(f"Unexpected HOT3D package name: {path.name}")
    return int(match.group(1))


def discover_common_clips(
    hot3d_root: Path,
    expected_recording_counts: dict[str, int] | None = None,
    expected_frames_per_clip: int | None = EXPECTED_FRAMES_PER_CLIP,
) -> list[CommonClip]:
    expected = expected_recording_counts or COMMON_RECORDING_CLIP_COUNTS
    split_root = normalize_hot3d_root(hot3d_root) / "hot3d/test"
    if not split_root.is_dir():
        raise FileNotFoundError(f"HOT3D test package directory not found: {split_root}")

    clips: list[CommonClip] = []
    for path in sorted(split_root.glob("seq_*.h5"), key=sequence_number):
        with h5py.File(path, "r") as handle:
            recording = str(
                decode_h5_scalar(handle["meta"].attrs["hot3d_sequence_id"])
            )
            if recording not in expected:
                continue
            length = int(handle.attrs["length"])
            valid = np.asarray(handle["mask/hand_valid_mask"], dtype=bool)
        if valid.shape != (length, 2):
            raise ValueError(
                f"{path}: expected hand_valid_mask {(length, 2)}, got {valid.shape}"
            )
        if expected_frames_per_clip is not None and length != expected_frames_per_clip:
            raise ValueError(
                f"{path}: expected {expected_frames_per_clip} frames, got {length}"
            )
        clips.append(
            CommonClip(
                seq=str(sequence_number(path)),
                path=path,
                recording=recording,
                length=length,
                gt_valid_left=int(valid[:, 0].sum()),
                gt_valid_right=int(valid[:, 1].sum()),
            )
        )

    observed = Counter(clip.recording for clip in clips)
    if observed != Counter(expected):
        raise RuntimeError(
            "HOT3D common70 selection mismatch: "
            f"expected={dict(sorted(expected.items()))}, "
            f"observed={dict(sorted(observed.items()))}"
        )
    return clips


def selection_sha256(clips: list[CommonClip]) -> str:
    # Match the manifest identity used by HandFlow's HOT3D common70 runner.
    text = "\n".join(f"{clip.path.name}\t{clip.recording}" for clip in clips)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sanitize(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return clean or "run"


def default_run_tag(ckpt: Path) -> str:
    # Recovery checkpoints live below ``<run>/checkpoints/recovery``.  Using the
    # immediate parent in that case collapses every training run to the same
    # ``recovery__step...`` tag and lets equal-step evaluations overwrite each
    # other.  Prefer the run encoded by the standard ``outputs/runs/<run>``
    # layout, then fall back to the directory above the nearest checkpoints
    # ancestor for non-standard output roots.
    parts = ckpt.parts
    run_indices = [
        index for index, part in enumerate(parts[:-1]) if part == "runs"
    ]
    if run_indices and run_indices[-1] + 1 < len(parts):
        run_name = parts[run_indices[-1] + 1]
    else:
        checkpoint_indices = [
            index
            for index, part in enumerate(parts[:-1])
            if part == "checkpoints"
        ]
        if checkpoint_indices and checkpoint_indices[-1] > 0:
            run_name = parts[checkpoint_indices[-1] - 1]
        else:
            run_name = ckpt.parent.name
    epoch_name = ckpt.stem.split("-val_", 1)[0]
    return sanitize(f"{run_name}__{epoch_name}__hot3d_common70")


def build_shared_eval_command(
    args: argparse.Namespace,
    clips: list[CommonClip],
    run_tag: str,
    report_tag: str | None = None,
) -> list[str]:
    report_tag = report_tag or run_tag
    command = [
        sys.executable,
        str(SHARED_EVAL_SCRIPT),
        "--ckpt",
        str(args.ckpt),
        "--datasets",
        "hot3d:test",
        "--num-seqs",
        str(len(clips)),
        "--seed",
        str(args.seed),
        "--hot3d-root",
        str(args.hot3d_root),
        "--hamer-gt-rescale-factor",
        str(args.hamer_gt_rescale_factor),
        "--device",
        args.device,
        "--gpu-ids",
        args.gpu_ids,
        "--output-root",
        str(args.output_root),
        "--run-tag",
        run_tag,
        "--report-prefix",
        report_tag,
        "--ours-inference-mode",
        args.ours_inference_mode,
        "--skip-baselines",
    ]
    for clip in clips:
        command.extend(["--seq", clip.seq])
    if args.diffusion_steps is not None:
        command.extend(["--diffusion-steps", str(args.diffusion_steps)])
    if args.max_gpu_workers is not None:
        command.extend(["--max-gpu-workers", str(args.max_gpu_workers)])
    if getattr(args, "ours_vipe_c2w_root", None) is not None:
        command.extend(["--ours-vipe-c2w-root", str(args.ours_vipe_c2w_root)])
    command.extend(["--ours-kp2d-source", getattr(args, "ours_kp2d_source", "package")])
    if getattr(args, "ours_kp2d_frame_stride", None) is not None:
        command.extend(
            ["--ours-kp2d-frame-stride", str(args.ours_kp2d_frame_stride)]
        )
    for flag in (
        "ours_disable_kp2d",
        "ours_disable_f_imgseq",
        "ours_disable_scene",
        "force_frontend",
        "force_predictions",
        "force_metrics",
        "metrics_only",
        "dry_run",
    ):
        if bool(getattr(args, flag, False)):
            command.append("--" + flag.replace("_", "-"))
    return command


def inference_tag(args: argparse.Namespace) -> str:
    if args.ours_inference_mode == "regression":
        return "regression"
    return f"diffusion{int(args.diffusion_steps)}"


def inference_report_tag(run_tag: str, args: argparse.Namespace) -> str:
    tag = inference_tag(args)
    return run_tag if tag == "regression" else sanitize(f"{run_tag}__{tag}")


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in SUMMARY_METRIC_KEYS:
        coordinate_prefix = next(
            (
                coordinate
                for coordinate in REPORT_COORDINATES
                if key.startswith(f"{coordinate}_")
            ),
            None,
        )
        base_key = key[len(coordinate_prefix) + 1 :] if coordinate_prefix else key
        if base_key in ("cam_accel_error_mps2", "accel_error_mps2"):
            weight_suffix = "valid_accel_triplets"
        elif base_key in ("cam_rte_percent", "rte_percent"):
            weight_suffix = "valid_rte_frames"
        elif base_key == "w_mpjpe_mm":
            weight_suffix = "w_valid_hand_frames"
        elif base_key == "wa_mpjpe_mm":
            weight_suffix = "wa_valid_hand_frames"
        else:
            weight_suffix = "valid_hand_frames"
        weight_key = (
            f"{coordinate_prefix}_{weight_suffix}"
            if coordinate_prefix and weight_suffix != "valid_hand_frames"
            else weight_suffix
        )
        pairs = [
            (float(row[key]), int(row.get(weight_key, 0) or 0))
            for row in rows
            if finite_number(row.get(key)) and int(row.get(weight_key, 0) or 0) > 0
        ]
        denominator = sum(weight for _, weight in pairs)
        result[key] = (
            sum(value * weight for value, weight in pairs) / denominator
            if denominator
            else None
        )
    for key in SUMMARY_WEIGHT_KEYS:
        result[key] = sum(int(row.get(key, 0) or 0) for row in rows)
    return result


def coordinate_scope_metrics(
    aggregate: dict[str, Any],
    coordinate: str,
) -> dict[str, Any]:
    if coordinate not in REPORT_COORDINATES:
        raise ValueError(f"Unsupported coordinate frame: {coordinate}")
    values: dict[str, Any] = {}
    for output_key, source_suffix in COORDINATE_SOURCE_SUFFIXES.items():
        source_key = f"{coordinate}_{source_suffix}"
        value = aggregate.get(source_key)
        values[output_key] = float(value) if finite_number(value) else None

    values.update(
        {
            "valid_hand_frames": int(aggregate.get("valid_hand_frames", 0) or 0),
            "valid_accel_triplets": int(
                aggregate.get(f"{coordinate}_valid_accel_triplets", 0) or 0
            ),
            "valid_rte_frames": int(
                aggregate.get(f"{coordinate}_valid_rte_frames", 0) or 0
            ),
            "w_valid_hand_frames": int(
                aggregate.get(f"{coordinate}_w_valid_hand_frames", 0) or 0
            ),
            "wa_valid_hand_frames": int(
                aggregate.get(f"{coordinate}_wa_valid_hand_frames", 0) or 0
            ),
        }
    )
    return values


def scope_metrics(
    aggregate: dict[str, Any],
    gt_valid_frames: int,
    detected_gt_frames: int,
) -> dict[str, Any]:
    valid_frames = int(aggregate.get("valid_hand_frames", 0) or 0)
    result = {
        "gt_valid_hand_frames": int(gt_valid_frames),
        "valid_hand_frames": valid_frames,
        "evaluated_fraction": valid_frames / max(int(gt_valid_frames), 1),
        "detected_gt_hand_frames": int(detected_gt_frames),
        "detection_recall": detected_gt_frames / max(int(gt_valid_frames), 1),
        "valid_accel_triplets": int(aggregate.get("valid_accel_triplets", 0) or 0),
        "valid_rte_frames": int(aggregate.get("valid_rte_frames", 0) or 0),
    }
    for source_key, output_key in SUMMARY_NAME_MAP.items():
        value = aggregate.get(source_key)
        result[output_key] = float(value) if finite_number(value) else None
    result["coordinates"] = {
        coordinate: coordinate_scope_metrics(aggregate, coordinate)
        for coordinate in REPORT_COORDINATES
    }
    return result


def validate_and_split_report(
    report: dict[str, Any],
    clips: list[CommonClip],
    expected_method: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    expected_seqs = [clip.seq for clip in clips]
    if report.get("method") != expected_method:
        raise ValueError(
            f"Expected {expected_method} report, got {report.get('method')!r}"
        )
    if list(report.get("seqs", [])) != expected_seqs:
        raise ValueError(
            f"{expected_method} report sequence order does not match common70 selection"
        )

    per_seq = report.get("per_seq")
    if not isinstance(per_seq, list) or len(per_seq) != len(clips):
        raise ValueError(
            f"Expected {len(clips)} per-sequence rows, got "
            f"{len(per_seq) if isinstance(per_seq, list) else type(per_seq)!r}"
        )
    per_hand_rows: dict[str, list[dict[str, Any]]] = {hand: [] for hand in HAND_NAMES}
    for row in per_seq:
        per_hand = row.get("per_hand") if isinstance(row, dict) else None
        if not isinstance(per_hand, dict):
            raise ValueError(f"Report row has no per_hand metrics: {row}")
        for hand in HAND_NAMES:
            hand_row = per_hand.get(hand)
            if not isinstance(hand_row, dict):
                raise ValueError(f"Report row has no {hand} metrics")
            per_hand_rows[hand].append(hand_row)

    return dict(report["aggregate"]), {
        hand: aggregate_rows(rows) for hand, rows in per_hand_rows.items()
    }


def summarize_ours_reports(
    detector_report: dict[str, Any],
    all_gt_report: dict[str, Any],
    clips: list[CommonClip],
    ckpt: Path,
    detector_report_path: Path,
    all_gt_report_path: Path,
) -> dict[str, Any]:
    expected_seqs = [clip.seq for clip in clips]
    detector_both, detector_hands = validate_and_split_report(
        detector_report, clips, "Ours-Detector"
    )
    all_gt_both, all_gt_hands = validate_and_split_report(
        all_gt_report, clips, "Ours-Infill-OracleBBox"
    )

    gt_left = sum(clip.gt_valid_left for clip in clips)
    gt_right = sum(clip.gt_valid_right for clip in clips)
    detected_left = int(detector_hands["left"].get("valid_hand_frames", 0) or 0)
    detected_right = int(detector_hands["right"].get("valid_hand_frames", 0) or 0)
    gt_counts = {"both": gt_left + gt_right, "left": gt_left, "right": gt_right}
    detected_counts = {
        "both": detected_left + detected_right,
        "left": detected_left,
        "right": detected_right,
    }
    aggregate_by_protocol = {
        "all_gt_oracle_bbox": {
            "both": all_gt_both,
            "left": all_gt_hands["left"],
            "right": all_gt_hands["right"],
        },
        "detected_only": {
            "both": detector_both,
            "left": detector_hands["left"],
            "right": detector_hands["right"],
        },
    }
    metrics = {
        protocol: {
            scope: scope_metrics(
                aggregate_by_protocol[protocol][scope],
                gt_counts[scope],
                detected_counts[scope],
            )
            for scope in ("both", "left", "right")
        }
        for protocol in ("all_gt_oracle_bbox", "detected_only")
    }
    return {
        "schema": "ours_hot3d_common70_v2",
        "checkpoint": str(ckpt),
        "source_reports": {
            "all_gt_oracle_bbox": str(all_gt_report_path),
            "detected_only": str(detector_report_path),
        },
        "selection": {
            "expected_clips": EXPECTED_CLIPS,
            "completed_clips": len(clips),
            "frames": sum(clip.length for clip in clips),
            "recordings": list(COMMON_RECORDING_CLIP_COUNTS),
            "recording_clip_counts": dict(COMMON_RECORDING_CLIP_COUNTS),
            "seqs": expected_seqs,
            "sha256": selection_sha256(clips),
        },
        "protocol": {
            "input": "shared_hawor_yolo_v1_detector_bbox",
            "primary_method": "Ours-Infill-OracleBBox",
            "primary_evaluation_mask": "all_gt_valid",
            "primary_missing_detection_camera_policy": "gt_bbox_for_full_camera_decode",
            "secondary_method": "Ours-Detector",
            "secondary_evaluation_mask": "gt_valid_and_detector_bbox_valid",
            "coordinate_frames": {
                "camera": "moving_raw_camera_ct",
                "c0": "gt_camera_trajectory_to_first_raw_camera_c0_fixed",
            },
            "coordinate_metrics": list(COORDINATE_METRIC_OUTPUT_KEYS),
            "w_wa_alignment": "per_hand_sequence_sim3_in_each_coordinate_frame",
        },
        "metrics": metrics,
    }


def handflow_shared_yolo_report_path(output_root: Path, run_tag: str) -> Path:
    return output_root / "reports" / f"{run_tag}_handflow_shared_yolo.json"


def ours_native_c0_report_path(output_root: Path, run_tag: str) -> Path:
    return output_root / "reports" / f"{run_tag}_ours_native_c0.json"


def checkpoint_camera_conditioning(checkpoint: Path) -> dict[str, Any]:
    """Audit camera-motion conditioning from the checkpoint's resolved config."""

    config_path = checkpoint.expanduser().resolve().parent.parent / "resolved_config.yaml"
    result: dict[str, Any] = {
        "resolved_config": str(config_path),
        "camera_condition_mode": None,
        "uses_time_varying_gt_extrinsics_as_model_input": None,
        "model_input_route": "unknown",
    }
    if not config_path.is_file():
        return result
    text = config_path.read_text(encoding="utf-8")
    match = re.search(r"(?m)^\s+camera_condition_mode:\s*([^\s#]+)", text)
    if match is None:
        return result
    mode = match.group(1).strip("'\"")
    result["camera_condition_mode"] = mode
    if mode == "relative_c0_pose":
        result.update(
            {
                "uses_time_varying_gt_extrinsics_as_model_input": True,
                "model_input_route": (
                    "camera_relative_c0_condition(sample.T_w2c_raw) -> "
                    "f_cam_angvel/f_cam_tvel"
                ),
            }
        )
    elif mode == "adjacent_velocity":
        result.update(
            {
                "uses_time_varying_gt_extrinsics_as_model_input": None,
                "model_input_route": "sample.cam_angvel/sample.cam_tvel",
            }
        )
    return result


def aggregate_native_c0_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for metric_key in WORLD_GROUNDED_METRIC_KEYS:
        weight_key = (
            "w_valid_hand_frames"
            if metric_key == "w_mpjpe_mm"
            else "wa_valid_hand_frames"
        )
        pairs = [
            (float(row[metric_key]), int(row.get(weight_key, 0) or 0))
            for row in rows
            if finite_number(row.get(metric_key))
            and int(row.get(weight_key, 0) or 0) > 0
        ]
        denominator = sum(weight for _, weight in pairs)
        result[metric_key] = (
            sum(value * weight for value, weight in pairs) / denominator
            if denominator
            else None
        )
    for key in (
        "valid_hand_frames",
        "w_valid_hand_frames",
        "wa_valid_hand_frames",
    ):
        result[key] = sum(int(row.get(key, 0) or 0) for row in rows)
    return result


def world_grounded_scope_metrics(aggregate: dict[str, Any]) -> dict[str, Any]:
    return {
        "valid_hand_frames": int(aggregate.get("valid_hand_frames", 0) or 0),
        "w_mpjpe_mm": (
            float(aggregate["w_mpjpe_mm"])
            if finite_number(aggregate.get("w_mpjpe_mm"))
            else None
        ),
        "w_valid_hand_frames": int(
            aggregate.get("w_valid_hand_frames", 0) or 0
        ),
        "wa_mpjpe_mm": (
            float(aggregate["wa_mpjpe_mm"])
            if finite_number(aggregate.get("wa_mpjpe_mm"))
            else None
        ),
        "wa_valid_hand_frames": int(
            aggregate.get("wa_valid_hand_frames", 0) or 0
        ),
    }


def native_c0_metric_row(result: dict[str, Any]) -> dict[str, Any]:
    row = {
        key: result.get(key)
        for key in (
            "valid_hand_frames",
            "w_mpjpe_mm",
            "w_valid_hand_frames",
            "wa_mpjpe_mm",
            "wa_valid_hand_frames",
        )
    }
    row.update(
        {
            "sample": result.get("sample"),
            "prediction": result.get("prediction"),
            "feature_sources": result.get("feature_sources"),
            "prediction_geometry_route": result.get("prediction_geometry_route"),
            "prediction_uses_time_varying_gt_extrinsics": result.get(
                "prediction_uses_time_varying_gt_extrinsics"
            ),
            "gt_target_extrinsics": result.get("gt_target_extrinsics"),
            "orientation_anchor": result.get("orientation_anchor"),
            "translation_anchor_source": result.get("translation_anchor_source"),
            "require_valid_first_frame": result.get("require_valid_first_frame"),
        }
    )
    per_hand = result.get("per_hand")
    if isinstance(per_hand, dict):
        row["per_hand"] = {
            hand: {
                key: per_hand.get(hand, {}).get(key)
                for key in (
                    "valid_hand_frames",
                    "w_mpjpe_mm",
                    "w_valid_hand_frames",
                    "wa_mpjpe_mm",
                    "wa_valid_hand_frames",
                )
            }
            for hand in HAND_NAMES
        }
    return row


def render_native_c0_shared_table_section(
    native_c0: dict[str, Any],
    native_c0_path: Path,
) -> str:
    """Render native-C0 metrics beside, but separate from, GT-ext diagnostics."""

    def show(value: Any) -> str:
        return f"{float(value):.4f}" if finite_number(value) else "—"

    lines = [
        NATIVE_C0_MD_BEGIN,
        "## Native C0 head — direct model output",
        "",
        (
            "These W/WA values decode the model's native `decode_dict` C0 "
            "motion/root fields. The evaluator does **not** transform the Ci "
            "prediction with time-varying GT extrinsics. They are therefore "
            "separate from every `W-MPJPE (GT-ext C0)` column above."
        ),
        "",
        "| Protocol | Scope | Valid | W-MPJPE (mm) | WA-MPJPE (mm) |",
        "|---|---|---:|---:|---:|",
    ]
    for protocol, protocol_label in (
        ("shared_yolo", "Shared HaWoR-YOLO mask"),
        ("all_gt_valid", "All GT-valid frames (oracle-bbox/infill)"),
    ):
        block = native_c0.get(protocol, {})
        scopes = [("both", block.get("aggregate", {}))]
        per_seq = block.get("per_seq", [])
        for hand in HAND_NAMES:
            hand_rows = [
                row.get("per_hand", {}).get(hand, {})
                for row in per_seq
                if isinstance(row, dict)
            ]
            scopes.append((hand, aggregate_native_c0_rows(hand_rows)))
        for scope, aggregate in scopes:
            lines.append(
                f"| {protocol_label} | {scope} | "
                f"{int(aggregate.get('valid_hand_frames', 0) or 0)} | "
                f"{show(aggregate.get('w_mpjpe_mm'))} | "
                f"{show(aggregate.get('wa_mpjpe_mm'))} |"
            )
    lines.extend(
        [
            "",
            f"Source: `{native_c0_path}`",
            NATIVE_C0_MD_END,
        ]
    )
    return "\n".join(lines)


def update_shared_detector_markdown_with_native_c0(
    table_path: Path,
    native_c0: dict[str, Any],
    native_c0_path: Path,
) -> bool:
    """Insert or replace the native-C0 section in a common70 table report."""

    if not table_path.is_file():
        return False
    content = table_path.read_text(encoding="utf-8")
    section = render_native_c0_shared_table_section(native_c0, native_c0_path)
    if NATIVE_C0_MD_BEGIN in content:
        start = content.index(NATIVE_C0_MD_BEGIN)
        end = content.index(NATIVE_C0_MD_END, start) + len(NATIVE_C0_MD_END)
        updated = content[:start] + section + content[end:]
    else:
        source_header = "\n## Source Files\n"
        if source_header not in content:
            raise ValueError(
                f"Shared-detector Markdown has no Source Files section: {table_path}"
            )
        updated = content.replace(
            source_header,
            f"\n{section}\n\n## Source Files\n",
            1,
        )
    if updated == content:
        return False
    table_path.write_text(updated, encoding="utf-8")
    return True


def render_common70_joint_comparison_section(
    summary: dict[str, Any],
    detector_rows: list[dict[str, Any]],
    detector_per_hand_rows: list[dict[str, Any]],
    handflow_source: Path,
) -> str:
    """Render the joint-only common70 comparison, including HandFlow."""

    def show(
        value: Any,
        precision: int = 2,
        best: bool = False,
        second: bool = False,
    ) -> str:
        if not finite_number(value):
            return "—"
        text = f"{float(value):.{precision}f}"
        if best:
            return f"**{text}**"
        return f"<u>{text}</u>" if second else text

    method_rows: list[list[dict[str, Any]]] = []
    for row in detector_rows:
        if row.get("dataset") != "HOT3D/test":
            continue
        method = row.get("display_method", row.get("method", "unknown"))
        grouped_rows = [
            {
                "method": row.get("display_method", row.get("method", "unknown")),
                "scope": "both",
                "valid": row.get("valid_hand_frames"),
                "mpjpe": row.get("mpjpe_abs_mm"),
                "root_mpjpe": row.get("mpjpe_root_relative_mm"),
                "pa_mpjpe": row.get("pa_mpjpe_mm"),
                "w_mpjpe": row.get("w_mpjpe_mm"),
                "wa_mpjpe": row.get("wa_mpjpe_mm"),
                "rte": row.get("cam_rte_percent"),
                "accel": row.get("cam_accel_error_mps2"),
                "pa_auc": row.get("pa_joint_auc_0_50"),
            }
        ]
        for hand in HAND_NAMES:
            hand_row = next(
                (
                    candidate
                    for candidate in detector_per_hand_rows
                    if candidate.get("dataset") == "HOT3D/test"
                    and candidate.get("display_method", candidate.get("method"))
                    == method
                    and candidate.get("hand") == hand
                ),
                None,
            )
            if hand_row is None:
                continue
            grouped_rows.append(
                {
                    "method": method,
                    "scope": hand,
                    "valid": hand_row.get("valid_hand_frames"),
                    "mpjpe": hand_row.get("mpjpe_abs_mm"),
                    "root_mpjpe": hand_row.get("mpjpe_root_relative_mm"),
                    "pa_mpjpe": hand_row.get("pa_mpjpe_mm"),
                    "w_mpjpe": hand_row.get("w_mpjpe_mm"),
                    "wa_mpjpe": hand_row.get("wa_mpjpe_mm"),
                    "rte": hand_row.get("cam_rte_percent"),
                    "accel": hand_row.get("cam_accel_error_mps2"),
                    "pa_auc": hand_row.get("pa_joint_auc_0_50"),
                }
            )
        method_rows.append(grouped_rows)

    comparison = summary.get("comparison", {})
    handflow_rows = []
    for scope in ("both", "left", "right"):
        handflow = comparison.get("scopes", {}).get(scope, {}).get(
            "handflow_shared_yolo", {}
        )
        camera = handflow.get("coordinates", {}).get("camera", {})
        c0 = handflow.get("coordinates", {}).get("c0", {})
        if not handflow or not camera or not c0:
            raise ValueError(
                f"HandFlow shared-YOLO {scope} metrics are missing from common70 summary"
            )
        handflow_rows.append(
            {
                "method": "HandFlow",
                "scope": scope,
                "valid": handflow.get("valid_frames"),
                "mpjpe": camera.get("mpjpe_mm"),
                "root_mpjpe": camera.get("root_relative_mpjpe_mm"),
                "pa_mpjpe": camera.get("pa_mpjpe_mm"),
                "w_mpjpe": c0.get("w_mpjpe_mm"),
                "wa_mpjpe": c0.get("wa_mpjpe_mm"),
                "rte": camera.get("rte_percent"),
                "accel": camera.get("accel_error_mps2"),
                "pa_auc": camera.get("pa_auc_0_50"),
            }
        )
    ours_index = next(
        (
            index
            for index, grouped_rows in enumerate(method_rows)
            if grouped_rows[0]["method"] == "Ours"
        ),
        -1,
    )
    method_rows.insert(
        ours_index + 1 if ours_index >= 0 else len(method_rows), handflow_rows
    )

    shared_frames = int(handflow_rows[0]["valid"] or 0)
    lines = [
        JOINT_COMPARISON_MD_BEGIN,
        "## HOT3D common70 — shared-detector joint comparison",
        "",
        (
            "This is the combined joint-metric view for Ours and all available "
            "baselines. All methods receive the same HaWoR-YOLO boxes/detection "
            "mask. `Valid` remains method-specific: HaWoR's official temporal "
            "parser may discard detected runs shorter than 16 frames. Bold marks "
            "the best value and underline marks the second best within each scope; "
            "`Valid` is not ranked."
        ),
    ]
    for scope, title in (("both", "Both"), ("left", "Left"), ("right", "Right")):
        scope_rows = []
        for grouped_rows in method_rows:
            row = next(
                (candidate for candidate in grouped_rows if candidate["scope"] == scope),
                None,
            )
            if row is not None:
                scope_rows.append(row)
        metric_keys = (
            "mpjpe",
            "root_mpjpe",
            "pa_mpjpe",
            "w_mpjpe",
            "wa_mpjpe",
            "rte",
            "accel",
            "pa_auc",
        )
        best_values = {}
        second_values = {}
        for key in metric_keys:
            values = [float(row[key]) for row in scope_rows if finite_number(row[key])]
            ordered = sorted(set(values), reverse=key == "pa_auc")
            best_values[key] = ordered[0] if ordered else None
            second_values[key] = ordered[1] if len(ordered) > 1 else None

        lines.extend(
            [
                "",
                f"### {title}",
                "",
                "| Method | Valid | Cam MPJPE ↓ | Cam root MPJPE ↓ | PA-MPJPE ↓ | "
                "W-MPJPE (GT-ext C0) ↓ | WA-MPJPE (GT-ext C0) ↓ | Cam RTE (%) ↓ | "
                "Accel. ↓ | PA-AUC ↑ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in scope_rows:
            is_best = {
                key: finite_number(row[key])
                and float(row[key]) == best_values[key]
                for key in metric_keys
            }
            is_second = {
                key: finite_number(row[key])
                and float(row[key]) == second_values[key]
                for key in metric_keys
            }
            lines.append(
                f"| {row['method']} | {int(row['valid'] or 0)} | "
                f"{show(row['mpjpe'], best=is_best['mpjpe'], second=is_second['mpjpe'])} | "
                f"{show(row['root_mpjpe'], best=is_best['root_mpjpe'], second=is_second['root_mpjpe'])} | "
                f"{show(row['pa_mpjpe'], best=is_best['pa_mpjpe'], second=is_second['pa_mpjpe'])} | "
                f"{show(row['w_mpjpe'], best=is_best['w_mpjpe'], second=is_second['w_mpjpe'])} | "
                f"{show(row['wa_mpjpe'], best=is_best['wa_mpjpe'], second=is_second['wa_mpjpe'])} | "
                f"{show(row['rte'], best=is_best['rte'], second=is_second['rte'])} | "
                f"{show(row['accel'], best=is_best['accel'], second=is_second['accel'])} | "
                f"{show(row['pa_auc'], 4, best=is_best['pa_auc'], second=is_second['pa_auc'])} |"
            )
    lines.extend(
        [
            "",
            (
                f"Shared protocol size: {shared_frames} GT-valid detected "
                "hand-frames. HandFlow exposes joints rather than mesh vertices, "
                "so this combined view intentionally omits MPVPE. HandFlow native "
                "ViPE-world W/WA remains in the dedicated Ours-vs-HandFlow report."
            ),
            "",
            f"HandFlow source: `{handflow_source}`",
            JOINT_COMPARISON_MD_END,
        ]
    )
    return "\n".join(lines)


def update_shared_detector_markdown_with_joint_comparison(
    table_path: Path,
    table_json_path: Path,
    summary: dict[str, Any],
    handflow_source: Path,
) -> bool:
    """Insert or replace the common70 joint table in the shared report."""

    if not table_path.is_file() or not table_json_path.is_file():
        return False
    content = table_path.read_text(encoding="utf-8")
    table_payload = json.loads(table_json_path.read_text(encoding="utf-8"))
    detector_rows = table_payload.get("tables", {}).get("detector", {}).get(
        "rows", []
    )
    detector_per_hand_rows = table_payload.get("tables", {}).get(
        "detector", {}
    ).get("per_hand_rows", [])
    if not isinstance(detector_rows, list):
        raise ValueError(f"Shared-detector JSON has no detector rows: {table_json_path}")
    if not isinstance(detector_per_hand_rows, list):
        raise ValueError(
            f"Shared-detector JSON has no detector per-hand rows: {table_json_path}"
        )
    section = render_common70_joint_comparison_section(
        summary, detector_rows, detector_per_hand_rows, handflow_source
    )
    if JOINT_COMPARISON_MD_BEGIN in content:
        start = content.index(JOINT_COMPARISON_MD_BEGIN)
        end = content.index(JOINT_COMPARISON_MD_END, start) + len(
            JOINT_COMPARISON_MD_END
        )
        updated = content[:start] + section + content[end:]
    else:
        detector_header = "\n## Detector bbox\n"
        if detector_header not in content:
            raise ValueError(
                f"Shared-detector Markdown has no Detector bbox section: {table_path}"
            )
        updated = content.replace(
            detector_header,
            f"\n{section}\n\n## Detector bbox\n",
            1,
        )
    if updated == content:
        return False
    table_path.write_text(updated, encoding="utf-8")
    return True


def compute_ours_native_c0_report(
    detector_report: dict[str, Any],
    detector_report_path: Path,
    all_gt_report: dict[str, Any],
    all_gt_report_path: Path,
    clips: list[CommonClip],
    output_path: Path,
    device_name: str,
    checkpoint: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate the model's native c0 head on the two common70 masks.

    Unlike the controlled GT-camera-c0 block, the predicted trajectory here is
    reconstructed from ``decode_dict`` c0 motion/root fields.  The GT extrinsics
    define the target c0 frame, but their time-varying motion is not applied by
    the evaluator to a predicted camera-space hand trajectory.  Model input
    conditioning is audited separately because this checkpoint consumes a
    relative camera trajectory built from ``T_w2c_raw``.
    """

    expected_seqs = [clip.seq for clip in clips]
    protocol_specs = (
        (
            "all_gt_valid",
            all_gt_report,
            OURS_NATIVE_C0_ALL_GT_METHOD,
            "all_gt_valid_with_oracle_bbox_infill",
        ),
        (
            "shared_yolo",
            detector_report,
            OURS_NATIVE_C0_SHARED_METHOD,
            "gt_valid_and_shared_hawor_yolo_v1_bbox_valid",
        ),
    )
    camera_conditioning = checkpoint_camera_conditioning(checkpoint)
    source_paths = [detector_report_path, all_gt_report_path]
    resolved_config = Path(str(camera_conditioning["resolved_config"]))
    if resolved_config.is_file():
        source_paths.append(resolved_config)
    for _, report, _, _ in protocol_specs:
        rows = report.get("per_seq")
        if not isinstance(rows, list) or [str(row.get("seq")) for row in rows] != expected_seqs:
            raise ValueError("Ours source report sequence order does not match common70")
        for row in rows:
            sample_path = Path(str(row.get("sample", "")))
            prediction_path = Path(str(row.get("prediction", "")))
            if not sample_path.is_file():
                raise FileNotFoundError(f"Ours native-c0 sample is missing: {sample_path}")
            if not prediction_path.is_file():
                raise FileNotFoundError(
                    f"Ours native-c0 prediction is missing: {prediction_path}"
                )
            if sample_path.parent != prediction_path.parent:
                raise ValueError(
                    "Native-c0 sample/prediction must share one data directory: "
                    f"{sample_path} vs {prediction_path}"
                )
            source_paths.extend((sample_path, prediction_path))

    selection_hash = selection_sha256(clips)
    if output_path.is_file() and not force:
        newest_source = max(path.stat().st_mtime_ns for path in source_paths)
        if output_path.stat().st_mtime_ns >= newest_source:
            cached = json.loads(output_path.read_text(encoding="utf-8"))
            if (
                cached.get("schema") == OURS_NATIVE_C0_SCHEMA
                and cached.get("selection_sha256") == selection_hash
                and list(cached.get("seqs", [])) == expected_seqs
                and all(
                    isinstance(cached.get(protocol), dict)
                    for protocol in ("all_gt_valid", "shared_yolo")
                )
            ):
                print(f"[common70] reuse Ours native-c0 metrics: {output_path}")
                return cached

    import torch

    from script.eval_metrics.c0_rollout_metrics import evaluate_native_c0_w_wa
    from script.eval_metrics.model_metrics import _get_mano_endecoder

    resolved_device = (
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else "cpu"
        if device_name == "auto"
        else device_name
    )
    device = torch.device(resolved_device)
    endecoder = _get_mano_endecoder(ROOT_DIR / "assets/mano_v1_2", device)

    protocol_reports: dict[str, Any] = {}
    for protocol, source_report, method, protocol_mask in protocol_specs:
        rows = []
        for index, (clip, source_row) in enumerate(
            zip(clips, source_report["per_seq"], strict=True), start=1
        ):
            prediction_path = Path(str(source_row["prediction"]))
            evaluated = evaluate_native_c0_w_wa(
                prediction_path.parent,
                "hot3d",
                device,
                endecoder,
                bbox_protocol=protocol_mask,
            )
            row = {
                "seq": clip.seq,
                **native_c0_metric_row(evaluated),
            }
            rows.append(row)
            print(
                f"[common70] Ours native-c0 {protocol} "
                f"{index}/{len(clips)} seq_{clip.seq}",
                flush=True,
            )
        protocol_reports[protocol] = {
            "method": method,
            "protocol_mask": protocol_mask,
            "seqs": expected_seqs,
            "aggregate": aggregate_native_c0_rows(rows),
            "per_seq": rows,
        }

    payload = {
        "schema": OURS_NATIVE_C0_SCHEMA,
        "method": "Ours-NativeC0",
        "selection_sha256": selection_hash,
        "seqs": expected_seqs,
        "prediction_route": (
            "predict_output.decode_dict native c0 motion/root fields; evaluator "
            "does not post-transform joints_cam with GT extrinsics"
        ),
        "gt_target_route": (
            "HOT3D T_w2c_raw expresses GT joints in fixed first-camera c0; "
            "GT extrinsics are target/evaluation data only"
        ),
        "coordinate_frame": "predicted_fixed_first_camera_c0",
        "world_grounded": True,
        "model_camera_conditioning": camera_conditioning,
        "evaluator_applies_time_varying_gt_extrinsics_to_prediction": False,
        **protocol_reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[common70] Ours native-c0 JSON: {output_path}", flush=True)
    return payload


def compute_handflow_shared_yolo_report(
    detector_report: dict[str, Any],
    detector_report_path: Path,
    clips: list[CommonClip],
    handflow_output_root: Path,
    output_path: Path,
    device_name: str,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate cached HandFlow joints on Ours' exact shared-YOLO mask."""

    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
    from script.eval_metrics.model_metrics import (
        _get_mano_endecoder,
        camera_points_to_first_camera,
        camera_points_to_world,
        coordinate_joint_metric_bundle,
        geom_from_params,
        joint_metric_bundle,
        load_mano_params,
        load_pt,
        prefixed_coordinate_joint_metrics,
        sequence_extrinsics,
    )

    import torch

    expected_seqs = [clip.seq for clip in clips]
    if list(detector_report.get("seqs", [])) != expected_seqs:
        raise ValueError("Ours detector report does not match common70 selection")
    detector_rows = {
        str(row["seq"]): row for row in detector_report.get("per_seq", [])
    }
    source_triples: list[tuple[Path, Path, Path]] = []
    for clip in clips:
        row = detector_rows.get(clip.seq)
        if not isinstance(row, dict):
            raise ValueError(f"Ours detector report has no seq_{clip.seq} row")
        sample_path = Path(str(row.get("sample", "")))
        handflow_path = handflow_output_root / f"seq_{clip.seq}/handflow.npz"
        vipe_path = handflow_output_root / f"seq_{clip.seq}/vipe.npz"
        if not sample_path.is_file():
            raise FileNotFoundError(f"Ours detector sample is missing: {sample_path}")
        if not handflow_path.is_file():
            raise FileNotFoundError(f"HandFlow prediction is missing: {handflow_path}")
        if not vipe_path.is_file():
            raise FileNotFoundError(f"HandFlow ViPE trajectory is missing: {vipe_path}")
        source_triples.append((sample_path, handflow_path, vipe_path))

    if output_path.is_file() and not force:
        newest_source = max(
            path.stat().st_mtime_ns
            for triple in source_triples
            for path in triple
        )
        newest_source = max(newest_source, detector_report_path.stat().st_mtime_ns)
        if output_path.stat().st_mtime_ns >= newest_source:
            cached = json.loads(output_path.read_text(encoding="utf-8"))
            if (
                cached.get("schema") == "handflow_hot3d_common70_shared_yolo_v3"
                and cached.get("selection_sha256") == selection_sha256(clips)
                and list(cached.get("seqs", [])) == expected_seqs
                and isinstance(cached.get("all_gt_valid"), dict)
            ):
                print(f"[common70] reuse HandFlow shared-YOLO metrics: {output_path}")
                return cached

    resolved_device = (
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else "cpu"
        if device_name == "auto"
        else device_name
    )
    device = torch.device(resolved_device)
    print(f"[common70] HandFlow shared-YOLO metric device={device}", flush=True)
    endecoder = _get_mano_endecoder(ROOT_DIR / "assets/mano_v1_2", device)

    def metrics_for(
        pred_joints_camera: torch.Tensor,
        gt_joints_camera: torch.Tensor,
        pred_joints_c0: torch.Tensor,
        gt_joints_c0: torch.Tensor,
        pred_joints_native_world: torch.Tensor,
        gt_joints_native_world: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, Any]:
        camera_metrics = coordinate_joint_metric_bundle(
            pred_joints_camera,
            gt_joints_camera,
            mask,
            30.0,
        )
        c0_metrics = coordinate_joint_metric_bundle(
            pred_joints_c0,
            gt_joints_c0,
            mask,
            30.0,
        )
        native_world_metrics = coordinate_joint_metric_bundle(
            pred_joints_native_world,
            gt_joints_native_world,
            mask,
            30.0,
        )
        row = {
            # Preserve the historical flat fields: framewise values are camera
            # metrics, while unprefixed W/WA remain c0 aliases.
            **joint_metric_bundle(
                pred_joints_camera,
                gt_joints_camera,
                mask,
                30.0,
            ),
            **prefixed_coordinate_joint_metrics(camera_metrics, "camera"),
            **prefixed_coordinate_joint_metrics(c0_metrics, "c0"),
            **prefixed_coordinate_joint_metrics(
                native_world_metrics,
                "native_world",
            ),
            "w_mpjpe_mm": c0_metrics.get("w_mpjpe_mm"),
            "wa_mpjpe_mm": c0_metrics.get("wa_mpjpe_mm"),
            "w_valid_hand_frames": c0_metrics.get("w_valid_hand_frames", 0),
            "wa_valid_hand_frames": c0_metrics.get("wa_valid_hand_frames", 0),
            "valid_hand_frames": int(mask.sum().item()),
        }
        return row

    rows_by_protocol: dict[str, list[dict[str, Any]]] = {
        "all_gt_valid": [],
        "shared_yolo": [],
    }
    for index, (clip, (sample_path, handflow_path, vipe_path)) in enumerate(
        zip(clips, source_triples, strict=True), start=1
    ):
        sample = load_pt(sample_path)
        gt_params = load_mano_params(sample["mano_params_c"], device)
        gt_geom = geom_from_params(endecoder, gt_params)
        gt_joints = canonicalize_mano21_joints(
            gt_geom["joints"], gt_geom["verts"]
        )
        with np.load(handflow_path, allow_pickle=False) as prediction:
            pred_joints = torch.from_numpy(
                np.asarray(prediction["joints_cam"], dtype=np.float32)
            )
        with np.load(vipe_path, allow_pickle=False) as vipe:
            c2w_vipe = torch.from_numpy(
                np.asarray(vipe["c2w"], dtype=np.float32)
            )
        length = min(
            clip.length,
            len(pred_joints),
            len(gt_joints),
            len(c2w_vipe),
        )
        pred_joints = pred_joints[:length]
        gt_joints = gt_joints[:length]
        c2w_vipe = c2w_vipe[:length]
        extrinsics_key = (
            "T_w2c_raw"
            if "T_w2c_raw" in sample
            else "T_w2c"
            if "T_w2c" in sample
            else None
        )
        if extrinsics_key is None:
            raise KeyError(f"{sample_path}: no T_w2c_raw/T_w2c for c0 metrics")
        t_w2c = sequence_extrinsics(sample[extrinsics_key], length, device)
        pred_joints_c0 = camera_points_to_first_camera(
            pred_joints.to(device),
            t_w2c,
        )
        gt_joints_c0 = camera_points_to_first_camera(
            gt_joints.to(device),
            t_w2c,
        )
        gt_joints_native_world = camera_points_to_world(
            gt_joints.to(device),
            t_w2c,
        )
        pred_homogeneous = torch.cat(
            [
                pred_joints.float(),
                torch.ones((*pred_joints.shape[:-1], 1), dtype=torch.float32),
            ],
            dim=-1,
        )
        pred_joints_native_world = torch.einsum(
            "fij,fhkj->fhki",
            c2w_vipe.float(),
            pred_homogeneous,
        )[..., :3]
        gt_valid = torch.as_tensor(
            sample["mask"]["hand_valid_mask"], dtype=torch.bool
        )[:length]
        detector_valid = torch.as_tensor(
            sample["mask"]["has_bbx_mask"], dtype=torch.bool
        )[:length]
        bbox = torch.as_tensor(sample["bbx_xys"]).float()[:length]
        bbox_valid = torch.isfinite(bbox).all(dim=-1) & (bbox[..., 2] > 0)
        finite = (
            torch.isfinite(pred_joints).flatten(-2).all(dim=-1)
            & torch.isfinite(gt_joints).flatten(-2).all(dim=-1)
        )
        all_gt_mask = gt_valid & finite
        shared_mask = gt_valid & detector_valid & bbox_valid & finite
        for protocol, protocol_mask in (
            ("all_gt_valid", all_gt_mask),
            ("shared_yolo", shared_mask),
        ):
            row = {
                "seq": clip.seq,
                **metrics_for(
                    pred_joints,
                    gt_joints,
                    pred_joints_c0,
                    gt_joints_c0,
                    pred_joints_native_world,
                    gt_joints_native_world,
                    protocol_mask,
                ),
                "gt_valid_hand_frames": int(gt_valid.sum().item()),
                "per_hand": {},
            }
            for hand_index, hand in enumerate(HAND_NAMES):
                hand_mask = torch.zeros_like(protocol_mask)
                hand_mask[:, hand_index] = protocol_mask[:, hand_index]
                row["per_hand"][hand] = metrics_for(
                    pred_joints,
                    gt_joints,
                    pred_joints_c0,
                    gt_joints_c0,
                    pred_joints_native_world,
                    gt_joints_native_world,
                    hand_mask,
                )
            rows_by_protocol[protocol].append(row)
        print(
            f"[common70] HandFlow shared-YOLO {index}/{len(clips)} seq_{clip.seq}",
            flush=True,
        )

    all_gt_report = {
        "method": "HandFlow-AllGT",
        "protocol_mask": "all_gt_valid",
        "seqs": expected_seqs,
        "aggregate": aggregate_rows(rows_by_protocol["all_gt_valid"]),
        "per_seq": rows_by_protocol["all_gt_valid"],
    }
    shared_rows = rows_by_protocol["shared_yolo"]
    payload = {
        "schema": "handflow_hot3d_common70_shared_yolo_v3",
        "method": "HandFlow-SharedYOLO",
        "protocol_mask": "gt_valid_and_shared_hawor_yolo_v1_bbox_valid",
        "coordinate_frames": {
            "camera": "moving_raw_camera_ct",
            "c0": "gt_camera_trajectory_to_first_raw_camera_c0_fixed",
            "native_world": "handflow_predicted_ViPE_c2w_world",
        },
        "selection_sha256": selection_sha256(clips),
        "source_detector_report": str(detector_report_path),
        "handflow_output_root": str(handflow_output_root),
        "seqs": expected_seqs,
        "aggregate": aggregate_rows(shared_rows),
        "per_seq": shared_rows,
        "all_gt_valid": all_gt_report,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[common70] HandFlow shared-YOLO JSON: {output_path}", flush=True)
    return payload


def add_handflow_comparison(
    summary: dict[str, Any],
    ours_native_c0: dict[str, Any],
    ours_native_c0_path: Path,
    handflow: dict[str, Any],
    handflow_path: Path,
    handflow_shared_yolo: dict[str, Any],
    handflow_shared_yolo_path: Path,
    clips: list[CommonClip],
) -> dict[str, Any]:
    selection = summary["selection"]
    expected_hash = selection["sha256"]
    if ours_native_c0.get("schema") != OURS_NATIVE_C0_SCHEMA:
        raise ValueError(
            f"Unexpected Ours native-c0 schema: {ours_native_c0.get('schema')!r}"
        )
    if ours_native_c0.get("selection_sha256") != expected_hash:
        raise ValueError(
            "Ours native-c0 selection differs from common70: "
            f"summary={expected_hash}, native_c0="
            f"{ours_native_c0.get('selection_sha256')}"
        )
    ours_native_all_gt = ours_native_c0.get("all_gt_valid")
    ours_native_shared = ours_native_c0.get("shared_yolo")
    if not isinstance(ours_native_all_gt, dict) or not isinstance(
        ours_native_shared, dict
    ):
        raise ValueError("Ours native-c0 report is missing protocol blocks")
    native_all_gt_both, native_all_gt_hands = validate_and_split_report(
        ours_native_all_gt,
        clips,
        OURS_NATIVE_C0_ALL_GT_METHOD,
    )
    native_shared_both, native_shared_hands = validate_and_split_report(
        ours_native_shared,
        clips,
        OURS_NATIVE_C0_SHARED_METHOD,
    )
    native_all_gt_aggregates = {
        "both": native_all_gt_both,
        "left": native_all_gt_hands["left"],
        "right": native_all_gt_hands["right"],
    }
    native_shared_aggregates = {
        "both": native_shared_both,
        "left": native_shared_hands["left"],
        "right": native_shared_hands["right"],
    }
    if handflow.get("schema") != "handflow_hot3d_common70_aggregate_v1":
        raise ValueError(f"Unexpected HandFlow schema: {handflow.get('schema')!r}")
    if int(handflow.get("expected_clips", -1)) != EXPECTED_CLIPS:
        raise ValueError("HandFlow aggregate is not the expected 70-clip evaluation")
    if int(handflow.get("completed_clips", -1)) != EXPECTED_CLIPS:
        raise ValueError(
            f"HandFlow aggregate is incomplete: {handflow.get('completed_clips')}/70"
        )
    if handflow.get("missing_clips"):
        raise ValueError(f"HandFlow aggregate has missing clips: {handflow['missing_clips']}")
    if handflow.get("selection_sha256") != expected_hash:
        raise ValueError(
            "Ours and HandFlow common70 selections differ: "
            f"ours={expected_hash}, handflow={handflow.get('selection_sha256')}"
        )

    handflow_camera = handflow.get("metrics", {}).get("camera")
    if not isinstance(handflow_camera, dict):
        raise ValueError("HandFlow aggregate has no camera metrics")
    handflow_all_gt = handflow_shared_yolo.get("all_gt_valid")
    if not isinstance(handflow_all_gt, dict):
        raise ValueError("HandFlow coordinate report has no all_gt_valid block")
    all_gt_both, all_gt_hands = validate_and_split_report(
        handflow_all_gt, clips, "HandFlow-AllGT"
    )
    shared_both, shared_hands = validate_and_split_report(
        handflow_shared_yolo, clips, "HandFlow-SharedYOLO"
    )
    all_gt_aggregates = {
        "both": all_gt_both,
        "left": all_gt_hands["left"],
        "right": all_gt_hands["right"],
    }
    shared_aggregates = {
        "both": shared_both,
        "left": shared_hands["left"],
        "right": shared_hands["right"],
    }
    legacy_metric_pairs = (
        ("mpjpe_mm", "mpjpe_mm"),
        ("pa_mpjpe_mm", "pa_mpjpe_mm"),
        ("accel_error_mps2", "accel_error_mps2"),
        ("rte_percent", "rte_percent"),
        ("detection_recall", "detection_recall"),
    )
    scopes: dict[str, Any] = {}
    for scope in ("both", "left", "right"):
        ours = summary["metrics"]["all_gt_oracle_bbox"][scope]
        ours_detected = summary["metrics"]["detected_only"][scope]
        handflow_scope = handflow_camera.get(scope)
        if not isinstance(handflow_scope, dict):
            raise ValueError(f"HandFlow aggregate has no camera/{scope} metrics")
        ours_values = {
            "valid_frames": int(ours["valid_hand_frames"]),
            "coordinates": ours["coordinates"],
            **{
                output_key: ours.get(ours_key)
                for output_key, ours_key in legacy_metric_pairs
            },
        }
        handflow_all_gt_scope = scope_metrics(
            all_gt_aggregates[scope],
            int(ours["gt_valid_hand_frames"]),
            int(handflow_scope.get("detected_gt_frames", 0) or 0),
        )
        handflow_values = {
            "valid_frames": int(handflow_all_gt_scope["valid_hand_frames"]),
            "coordinates": handflow_all_gt_scope["coordinates"],
            **{
                output_key: handflow_all_gt_scope.get(output_key)
                for output_key, _ in legacy_metric_pairs
            },
        }
        handflow_values["detection_recall"] = handflow_scope.get(
            "detection_recall"
        )
        ours_detected_values = {
            "valid_frames": int(ours_detected["valid_hand_frames"]),
            "coordinates": ours_detected["coordinates"],
            **{
                output_key: ours_detected.get(ours_key)
                for output_key, ours_key in legacy_metric_pairs
            },
        }
        shared_gt_frames = int(ours_detected["gt_valid_hand_frames"])
        shared_detected_frames = int(ours_detected["valid_hand_frames"])
        handflow_shared_scope = scope_metrics(
            shared_aggregates[scope],
            shared_gt_frames,
            shared_detected_frames,
        )
        handflow_shared_values = {
            "valid_frames": int(handflow_shared_scope["valid_hand_frames"]),
            "coordinates": handflow_shared_scope["coordinates"],
            **{
                output_key: handflow_shared_scope.get(ours_key)
                for output_key, ours_key in legacy_metric_pairs
            },
        }
        if handflow_shared_values["valid_frames"] != ours_detected_values["valid_frames"]:
            raise ValueError(
                f"Shared-YOLO {scope} mask mismatch: "
                f"ours={ours_detected_values['valid_frames']}, "
                f"handflow={handflow_shared_values['valid_frames']}"
            )
        ours_native_all_gt_values = world_grounded_scope_metrics(
            native_all_gt_aggregates[scope]
        )
        ours_native_shared_values = world_grounded_scope_metrics(
            native_shared_aggregates[scope]
        )
        handflow_native_all_gt_values = {
            **handflow_values["coordinates"]["native_world"],
            "valid_hand_frames": handflow_values["valid_frames"],
        }
        handflow_native_shared_values = {
            **handflow_shared_values["coordinates"]["native_world"],
            "valid_hand_frames": handflow_shared_values["valid_frames"],
        }
        if (
            ours_native_shared_values["valid_hand_frames"]
            != handflow_native_shared_values["valid_hand_frames"]
        ):
            raise ValueError(
                f"World-grounded shared-YOLO {scope} mask mismatch: "
                f"ours={ours_native_shared_values['valid_hand_frames']}, "
                f"handflow={handflow_native_shared_values['valid_hand_frames']}"
            )
        world_grounded_all_gt_delta = {
            key: float(ours_native_all_gt_values[key])
            - float(handflow_native_all_gt_values[key])
            for key in WORLD_GROUNDED_METRIC_KEYS
            if finite_number(ours_native_all_gt_values.get(key))
            and finite_number(handflow_native_all_gt_values.get(key))
        }
        world_grounded_shared_delta = {
            key: float(ours_native_shared_values[key])
            - float(handflow_native_shared_values[key])
            for key in WORLD_GROUNDED_METRIC_KEYS
            if finite_number(ours_native_shared_values.get(key))
            and finite_number(handflow_native_shared_values.get(key))
        }
        deltas = {
            key: float(ours_values[key]) - float(handflow_values[key])
            for key, _ in legacy_metric_pairs
            if finite_number(ours_values.get(key))
            and finite_number(handflow_values.get(key))
        }
        shared_deltas = {
            key: float(ours_detected_values[key]) - float(handflow_shared_values[key])
            for key, _ in legacy_metric_pairs
            if finite_number(ours_detected_values.get(key))
            and finite_number(handflow_shared_values.get(key))
        }
        coordinate_deltas = {
            coordinate: {
                key: float(ours_values["coordinates"][coordinate][key])
                - float(handflow_values["coordinates"][coordinate][key])
                for key in COORDINATE_METRIC_OUTPUT_KEYS
                if finite_number(ours_values["coordinates"][coordinate].get(key))
                and finite_number(handflow_values["coordinates"][coordinate].get(key))
            }
            for coordinate in CONTROLLED_COORDINATES
        }
        shared_coordinate_deltas = {
            coordinate: {
                key: float(ours_detected_values["coordinates"][coordinate][key])
                - float(handflow_shared_values["coordinates"][coordinate][key])
                for key in COORDINATE_METRIC_OUTPUT_KEYS
                if finite_number(
                    ours_detected_values["coordinates"][coordinate].get(key)
                )
                and finite_number(
                    handflow_shared_values["coordinates"][coordinate].get(key)
                )
            }
            for coordinate in CONTROLLED_COORDINATES
        }
        scopes[scope] = {
            "ours": ours_values,
            "ours_detected_only": ours_detected_values,
            "handflow": handflow_values,
            "handflow_shared_yolo": handflow_shared_values,
            "ours_minus_handflow": deltas,
            "ours_minus_handflow_shared_yolo": shared_deltas,
            "ours_minus_handflow_by_coordinate": coordinate_deltas,
            "ours_minus_handflow_shared_yolo_by_coordinate": shared_coordinate_deltas,
            "world_grounded_all_gt": {
                "ours_native_c0": ours_native_all_gt_values,
                "handflow_native_vipe_world": handflow_native_all_gt_values,
                "ours_minus_handflow": world_grounded_all_gt_delta,
            },
            "world_grounded_shared_yolo": {
                "ours_native_c0": ours_native_shared_values,
                "handflow_native_vipe_world": handflow_native_shared_values,
                "ours_minus_handflow": world_grounded_shared_delta,
            },
        }

    handflow_detector = handflow.get("detector")
    if not isinstance(handflow_detector, dict):
        handflow_detector = {}
    if handflow_detector.get("source") == "shared_external":
        detector_note = (
            "HandFlow was rerun downstream of the same external detector boxes "
            "and detection mask used by Ours."
        )
    else:
        detector_note = "Detection recall comes from each method's own detector pipeline."

    summary["schema"] = "ours_vs_handflow_hot3d_common70_v7"
    summary["comparison"] = {
        "ours_native_c0_source": str(ours_native_c0_path),
        "handflow_source": str(handflow_path),
        "handflow_shared_yolo_source": str(handflow_shared_yolo_path),
        "handflow_detector": handflow_detector,
        "selection_sha256": expected_hash,
        "ours_protocol": "all_gt_oracle_bbox",
        "handflow_protocol": (
            "all_gt_and_shared_yolo_camera_plus_gt_c0_plus_native_vipe_world"
        ),
        "coordinate_frames": {
            "camera": "moving_raw_camera_ct",
            "gt_extrinsic_c0": "gt_camera_trajectory_to_first_raw_camera_c0_fixed",
            "ours_native_c0": "model_predicted_fixed_first_camera_c0",
            "native_world": "handflow_predicted_ViPE_c2w_world",
        },
        "ours_model_camera_conditioning": ours_native_c0.get(
            "model_camera_conditioning", {}
        ),
        "delta_definition": "ours_minus_handflow_within_each_matching_mask",
        "scopes": scopes,
        "notes": [
            "All-GT compares both methods on every GT-valid hand frame.",
            "Shared-YOLO compares both methods on the exact same HaWoR-YOLO mask.",
            "Ours uses GT bbox for full-camera decoding on detector-missed frames.",
            "All coordinate blocks use the same joint metric implementation.",
            detector_note,
            "GT-extrinsic c0 is an oracle-camera hand-reconstruction diagnostic, not the primary world-grounded comparison.",
            "The fixed-frame comparison is Ours native-c0 versus HandFlow camera-hand plus predicted ViPE c2w.",
            "Ours uses HOT3D T_w2c_raw as relative_c0_pose model input for this checkpoint; HandFlow uses predicted ViPE c2w, so camera-motion source is not controlled.",
            "The evaluator does not post-transform Ours native-c0 prediction with GT extrinsics; GT extrinsics also construct the GT target.",
        ],
    }
    return summary


def render_markdown(summary: dict[str, Any]) -> str:
    camera_diagnostic_fields = (
        ("MPJPE (mm)", "mpjpe_mm"),
        ("Root-MPJPE (mm)", "root_relative_mpjpe_mm"),
        ("PA-MPJPE (mm)", "pa_mpjpe_mm"),
        ("Accel (m/s^2)", "accel_error_mps2"),
        ("RTE (%)", "rte_percent"),
        ("PA-AUC", "pa_auc_0_50"),
    )
    gt_extrinsic_c0_fields = (
        ("MPJPE (mm)", "mpjpe_mm"),
        ("Root-MPJPE (mm)", "root_relative_mpjpe_mm"),
        ("PA-MPJPE (mm)", "pa_mpjpe_mm"),
        ("W-MPJPE (mm)", "w_mpjpe_mm"),
        ("WA-MPJPE (mm)", "wa_mpjpe_mm"),
        ("Accel (m/s^2)", "accel_error_mps2"),
        ("RTE (%)", "rte_percent"),
        ("PA-AUC", "pa_auc_0_50"),
    )

    def show(value: Any, key: str) -> str:
        if not finite_number(value):
            return "—"
        if key == "detection_recall":
            return f"{100.0 * float(value):.2f}%"
        return f"{float(value):.4f}"

    comparison = summary.get("comparison")
    lines = [
        "# HOT3D common70: Ours vs HandFlow",
        "",
        f"Checkpoint: `{summary['checkpoint']}`",
        "",
        f"Selection SHA256: `{summary['selection']['sha256']}`",
        "",
        "## Definitions and prediction provenance",
        "",
        "**Fixed-frame / world-grounded output** means that the predicted hand "
        "trajectory is expressed in one fixed coordinate system. It does not by "
        "itself imply GT-camera-independent inference; model-input camera provenance "
        "is listed explicitly below.",
        "",
        "| Report name | Predicted trajectory | GT-extrinsic role | Intended use |",
        "|---|---|---|---|",
        "| Per-frame Camera Reconstruction | Ours/HandFlow per-frame `joints_cam(t)` | No coordinate transform in the evaluator | Camera-space hand reconstruction diagnostics; W/WA intentionally omitted |",
        "| GT-Extrinsic C0 Diagnostic | `joints_cam(t)` transformed by `T_w2c_raw(0) @ inv(T_w2c_raw(t))` | **Time-varying GT extrinsics construct the predicted c0 trajectory** | Oracle-camera diagnostic only; not a native world result |",
        "| Ours Native-C0 Head (GT-camera-conditioned) | Ours `decode_dict` c0 root/motion plus pose/shape | **Model input uses `camera_relative_c0_condition(T_w2c_raw)`**; evaluator does not post-transform the prediction; GT extrinsics also construct the GT c0 target | Native-head W/WA; not camera-source-controlled against HandFlow |",
        "| HandFlow ViPE-World World-Grounded | HandFlow `joints_cam(t)` transformed by its own `vipe.npz[c2w(t)]` | GT extrinsics construct the GT world target only | Primary HandFlow W/WA |",
        "",
        "C0 and HandFlow's arbitrary-gauge world differ only by a fixed global "
        "coordinate choice for W/WA; the per-hand sequence Sim(3) alignment makes "
        "the two native prediction routes comparable.",
    ]

    def append_coordinate_table(
        title: str,
        coordinate: str,
        rows: list[tuple[str, str, dict[str, Any]]],
        recall_header: str,
    ) -> None:
        coordinate_title = {
            "camera": "Per-frame Camera Reconstruction (not world-grounded)",
            "c0": "GT-Extrinsic C0 Diagnostic (oracle camera; not native C0)",
        }[coordinate]
        fields = (
            camera_diagnostic_fields
            if coordinate == "camera"
            else gt_extrinsic_c0_fields
        )
        lines.extend(
            [
                "",
                f"### {title} — {coordinate_title}",
                "",
                "| Scope | Method | Valid | "
                + " | ".join(name for name, _ in fields)
                + f" | {recall_header} |",
                "|---|---|---:|"
                + "---:|" * len(fields)
                + "---:|",
            ]
        )
        for scope, label, row in rows:
            coordinate_row = row.get("coordinates", {}).get(coordinate, {})
            values = " | ".join(
                show(coordinate_row.get(key), key)
                for _, key in fields
            )
            lines.append(
                f"| {scope} | {label} | {row['valid_frames']} | {values} | "
                f"{show(row.get('detection_recall'), 'detection_recall')} |"
            )

    def append_world_grounded_table(title: str, block_key: str) -> None:
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                "| Scope | Method / native prediction route | Mask frames | "
                "W-valid | WA-valid | W-MPJPE (mm) | WA-MPJPE (mm) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for scope in ("both", "left", "right"):
            block = comparison["scopes"][scope][block_key]
            for method_key, label in (
                (
                    "ours_native_c0",
                    "Ours — Native C0 head (GT-camera-conditioned)",
                ),
                (
                    "handflow_native_vipe_world",
                    "HandFlow — `joints_cam` + predicted ViPE `c2w`",
                ),
            ):
                row = block[method_key]
                lines.append(
                    f"| {scope} | {label} | {row['valid_hand_frames']} | "
                    f"{row.get('w_valid_hand_frames', 0)} | "
                    f"{row.get('wa_valid_hand_frames', 0)} | "
                    f"{show(row.get('w_mpjpe_mm'), 'w_mpjpe_mm')} | "
                    f"{show(row.get('wa_mpjpe_mm'), 'wa_mpjpe_mm')} |"
                )

    if isinstance(comparison, dict):
        handflow_detector = comparison.get("handflow_detector", {})
        shared_external_detector = (
            isinstance(handflow_detector, dict)
            and handflow_detector.get("source") == "shared_external"
        )
        if shared_external_detector:
            detector_sentence = (
                "HandFlow was rerun end-to-end after detection using the same external "
                "boxes and mask as Ours."
            )
        else:
            detector_sentence = (
                "In the all-GT block, detection recall comes from each method's own "
                "detector pipeline."
            )
        lines.extend(
            [
                "",
                "## Fixed-frame W/WA: same hand-frame mask",
                "",
                "Use this section to compare fixed-frame hand trajectories on the "
                "same frames. Camera-motion source is **not** controlled: Ours consumes "
                "GT `T_w2c_raw` as `relative_c0_pose`, while HandFlow uses predicted "
                "ViPE `c2w`.",
            ]
        )
        append_world_grounded_table(
            "Shared HaWoR-YOLO mask (primary fair comparison)",
            "world_grounded_shared_yolo",
        )
        append_world_grounded_table(
            "All GT-valid frames (oracle-bbox/infill supplement)",
            "world_grounded_all_gt",
        )
        lines.extend(
            [
                "",
                "World-grounded deltas (`Ours - HandFlow`) are stored in JSON inside "
                "each `world_grounded_*` block.",
                "",
                "## Diagnostics: camera output and GT-extrinsic transforms",
                "",
                "The following tables do **not** evaluate Ours' native C0 head. "
                "The GT-Extrinsic C0 tables use the full time-varying GT camera "
                "trajectory and must not be reported as world-grounded performance.",
            ]
        )
        shared_rows: list[tuple[str, str, dict[str, Any]]] = []
        for scope in ("both", "left", "right"):
            block = comparison["scopes"][scope]
            for method, label in (
                ("ours_detected_only", "Ours"),
                ("handflow_shared_yolo", "HandFlow"),
            ):
                shared_rows.append((scope, label, block[method]))
        for coordinate in CONTROLLED_COORDINATES:
            append_coordinate_table(
                "Shared HaWoR-YOLO mask",
                coordinate,
                shared_rows,
                "Shared recall",
            )

        all_gt_rows: list[tuple[str, str, dict[str, Any]]] = []
        for scope in ("both", "left", "right"):
            block = comparison["scopes"][scope]
            for method, label in (
                ("ours", "Ours (all GT, oracle bbox)"),
                ("handflow", "HandFlow (all GT)"),
            ):
                all_gt_rows.append((scope, label, block[method]))
        for coordinate in CONTROLLED_COORDINATES:
            append_coordinate_table(
                "All GT-valid frames",
                coordinate,
                all_gt_rows,
                "Detection recall",
            )
        lines.extend(
            [
                "",
                "Controlled diagnostic deltas remain available in JSON as "
                "`ours_minus_handflow_by_coordinate` and "
                "`ours_minus_handflow_shared_yolo_by_coordinate`.",
            ]
        )
        lines.extend(["", detector_sentence])
    lines.extend(
        [
            "",
            "The shared-mask table is the primary fair comparison. The all-GT "
            "supplement evaluates every GT-valid hand frame; on detector misses, "
            "Ours needs the GT box to decode weak camera to full camera, so that "
            "block is explicitly labeled oracle-bbox/infill.",
            "",
            "Per-frame camera metrics retain every frame in its moving Ct coordinate "
            "system and are not a fixed-world trajectory evaluation. GT-Extrinsic C0 "
            "metrics transform both prediction and GT into the fixed first raw-camera "
            "frame using HOT3D T_w2c_raw; they are oracle-camera diagnostics.",
            "",
            "The Ours native-C0 route reads the model's c0 root/motion fields, but "
            "this checkpoint conditions those fields on relative camera pose computed "
            "from GT T_w2c_raw. "
            "The primary HandFlow route transforms its camera-space hand with its own "
            "ViPE c2w trajectory and therefore includes predicted camera-motion error.",
            "",
            "W/WA use an independent sequence-level Sim(3) per hand inside the named "
            "coordinate frame (W: first two valid frames; WA: all valid frames).",
            "",
        ]
    )
    from script.eval_metrics.offimage_native_c0 import markdown as offimage_markdown

    offimage_section = offimage_markdown(summary)
    if offimage_section:
        lines.extend([offimage_section, ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Ours shared-detector evaluator on the fixed 70 HOT3D clips "
            "held out by Ours/HaWoR and HandFlow."
        )
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--hot3d-root", type=Path, default=DEFAULT_HOT3D_ROOT)
    parser.add_argument("--hamer-gt-rescale-factor", type=float, default=4.0 / 3.0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--gpu-ids", default="auto")
    parser.add_argument("--max-gpu-workers", type=int)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--handflow-aggregate",
        type=Path,
        default=DEFAULT_HANDFLOW_AGGREGATE,
    )
    parser.add_argument("--run-tag")
    parser.add_argument(
        "--ours-vipe-c2w-root",
        type=Path,
        help=(
            "Optional seq_N/vipe.npz root used only for Ours' camera-condition "
            "input. Metrics continue to use the HOT3D GT camera geometry."
        ),
    )
    parser.add_argument(
        "--ours-disable-kp2d",
        action="store_true",
        help=(
            "Disable Ours' kp2d condition during reconstruction inference "
            "without changing the shared detector protocol."
        ),
    )
    parser.add_argument(
        "--ours-kp2d-source",
        choices=["package", "hamer", "hamer_native"],
        default="package",
        help=(
            "Use package keypoints, projected cached HaMeR joints (hamer), or "
            "native HaMeR crop predictions (hamer_native) as the 2D condition."
        ),
    )
    parser.add_argument(
        "--ours-kp2d-frame-stride",
        type=int,
        help="Keep Ours' kp2d only at frames 0, N, 2N, ... for sparse-control eval.",
    )
    parser.add_argument(
        "--ours-disable-f-imgseq",
        action="store_true",
        help=(
            "Disable Ours' f_imgseq condition while preserving kp2d, "
            "detector bbox/CLIFF, and camera conditions."
        ),
    )
    parser.add_argument(
        "--ours-disable-scene",
        action="store_true",
        help="Also disable Ours' RGB+XYZ scene condition.",
    )
    parser.add_argument(
        "--ours-inference-mode",
        choices=["regression", "diffusion"],
        default="regression",
    )
    parser.add_argument("--diffusion-steps", type=int)
    parser.add_argument("--force-frontend", action="store_true")
    parser.add_argument("--force-predictions", action="store_true")
    parser.add_argument("--force-metrics", action="store_true")
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Skip inference/evaluation and merge existing Ours reports with HandFlow.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.ckpt = args.ckpt.expanduser().resolve()
    if not args.ckpt.is_file():
        raise FileNotFoundError(args.ckpt)
    args.hot3d_root = normalize_hot3d_root(args.hot3d_root)
    args.output_root = args.output_root.expanduser().resolve()
    args.handflow_aggregate = args.handflow_aggregate.expanduser().resolve()
    if args.ours_vipe_c2w_root is not None:
        args.ours_vipe_c2w_root = args.ours_vipe_c2w_root.expanduser().resolve()
        if not args.ours_vipe_c2w_root.is_dir():
            raise NotADirectoryError(args.ours_vipe_c2w_root)
    if args.summarize_only and args.dry_run:
        raise ValueError("--summarize-only and --dry-run cannot be used together")
    if args.ours_inference_mode == "regression" and args.diffusion_steps is not None:
        raise ValueError("--diffusion-steps requires --ours-inference-mode=diffusion")
    if args.ours_disable_kp2d and args.ours_kp2d_source != "package":
        raise ValueError(
            "--ours-disable-kp2d cannot be combined with --ours-kp2d-source=hamer"
        )
    if args.ours_kp2d_frame_stride is not None and args.ours_kp2d_frame_stride <= 0:
        raise ValueError("--ours-kp2d-frame-stride must be positive")
    if args.ours_inference_mode == "diffusion" and (
        args.diffusion_steps is None or args.diffusion_steps <= 0
    ):
        raise ValueError("Diffusion inference requires a positive --diffusion-steps")

    clips = discover_common_clips(args.hot3d_root)
    run_tag = sanitize(args.run_tag or default_run_tag(args.ckpt))
    condition_suffixes = []
    if args.ours_disable_kp2d:
        condition_suffixes.append("disable_kp2d")
    if args.ours_disable_f_imgseq:
        condition_suffixes.append("disable_f_imgseq")
    if args.ours_disable_scene:
        condition_suffixes.append("disable_scene")
    for suffix in condition_suffixes:
        if not run_tag.endswith(f"__{suffix}") and f"__{suffix}__" not in run_tag:
            run_tag = sanitize(f"{run_tag}__{suffix}")
    if args.ours_kp2d_source != "package":
        suffix = f"ours_kp2d_{args.ours_kp2d_source}"
        if not run_tag.endswith(f"__{suffix}"):
            run_tag = sanitize(f"{run_tag}__{suffix}")
    if args.ours_kp2d_frame_stride is not None:
        suffix = f"ours_kp2d_stride{args.ours_kp2d_frame_stride}"
        if not run_tag.endswith(f"__{suffix}"):
            run_tag = sanitize(f"{run_tag}__{suffix}")
    report_tag = inference_report_tag(run_tag, args)
    command = build_shared_eval_command(args, clips, run_tag, report_tag)
    print(
        json.dumps(
            {
                "protocol": "hot3d_common70",
                "clips": len(clips),
                "frames": sum(clip.length for clip in clips),
                "recordings": dict(COMMON_RECORDING_CLIP_COUNTS),
                "selection_sha256": selection_sha256(clips),
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"[common70] command: {shlex.join(command)}", flush=True)
    if not args.summarize_only:
        subprocess.run(command, cwd=ROOT_DIR, check=True)
    if args.dry_run:
        return

    detector_report = (
        args.output_root
        / "reports"
        / f"{report_tag}_hot3d_test_ours_detector.json"
    )
    all_gt_report = (
        args.output_root
        / "reports"
        / f"{report_tag}_hot3d_test_ours_infill_oraclebbox.json"
    )
    missing_reports = [
        path for path in (detector_report, all_gt_report) if not path.is_file()
    ]
    if missing_reports:
        raise FileNotFoundError(f"Ours reports were not produced: {missing_reports}")
    detector_payload = json.loads(detector_report.read_text(encoding="utf-8"))
    all_gt_payload = json.loads(all_gt_report.read_text(encoding="utf-8"))
    summary = summarize_ours_reports(
        detector_payload,
        all_gt_payload,
        clips,
        args.ckpt,
        detector_report,
        all_gt_report,
    )
    summary["protocol"]["ours_inference"] = inference_tag(args)
    summary["protocol"]["ours_kp2d_condition"] = (
        "disabled" if args.ours_disable_kp2d else "checkpoint_config"
    )
    summary["protocol"]["ours_kp2d_source"] = args.ours_kp2d_source
    summary["protocol"]["ours_f_imgseq_condition"] = (
        "disabled" if args.ours_disable_f_imgseq else "checkpoint_config"
    )
    summary["protocol"]["ours_scene_condition"] = (
        "disabled" if args.ours_disable_scene else "checkpoint_config"
    )
    if args.ours_vipe_c2w_root is not None:
        summary["protocol"]["ours_camera_condition_input"] = {
            "source": "predicted_vipe_c2w_inverse",
            "vipe_c2w_root": str(args.ours_vipe_c2w_root),
            "evaluation_target_camera": "hot3d_gt_T_w2c_raw",
        }
    native_c0_path = ours_native_c0_report_path(args.output_root, report_tag)
    native_c0_payload = compute_ours_native_c0_report(
        detector_payload,
        detector_report,
        all_gt_payload,
        all_gt_report,
        clips,
        native_c0_path,
        args.device,
        args.ckpt,
        force=args.force_metrics,
    )
    shared_table_path = (
        args.output_root / "reports" / f"{report_tag}_shared_detector_tables.md"
    )
    if update_shared_detector_markdown_with_native_c0(
        shared_table_path,
        native_c0_payload,
        native_c0_path,
    ):
        print(
            f"[common70] added native-c0 section to: {shared_table_path}",
            flush=True,
        )
    if not args.handflow_aggregate.is_file():
        raise FileNotFoundError(
            f"HandFlow aggregate was not produced: {args.handflow_aggregate}"
        )
    handflow_payload = json.loads(args.handflow_aggregate.read_text(encoding="utf-8"))
    handflow_shared_path = handflow_shared_yolo_report_path(
        args.output_root, report_tag
    )
    handflow_shared_payload = compute_handflow_shared_yolo_report(
        detector_payload,
        detector_report,
        clips,
        args.handflow_aggregate.parent,
        handflow_shared_path,
        args.device,
        force=args.force_metrics,
    )
    summary = add_handflow_comparison(
        summary,
        native_c0_payload,
        native_c0_path,
        handflow_payload,
        args.handflow_aggregate,
        handflow_shared_payload,
        handflow_shared_path,
        clips,
    )
    json_path = args.output_root / "reports" / f"{report_tag}_ours_vs_handflow.json"
    md_path = args.output_root / "reports" / f"{report_tag}_ours_vs_handflow.md"
    # Run-local opt-in is read by each new evaluator process. Existing watchers
    # need no restart and their standard common70 fields remain unchanged.
    from script.eval_metrics.offimage_native_c0 import maybe_evaluate as evaluate_offimage

    evaluate_offimage(summary, json_path, force=args.force_metrics)
    json_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_markdown(summary), encoding="utf-8")
    shared_table_json_path = shared_table_path.with_suffix(".json")
    if update_shared_detector_markdown_with_joint_comparison(
        shared_table_path,
        shared_table_json_path,
        summary,
        handflow_shared_path,
    ):
        print(
            f"[common70] added HandFlow joint comparison to: {shared_table_path}",
            flush=True,
        )
    print(f"[common70] Ours vs HandFlow JSON: {json_path}", flush=True)
    print(f"[common70] Ours vs HandFlow MD:   {md_path}", flush=True)


if __name__ == "__main__":
    main()
