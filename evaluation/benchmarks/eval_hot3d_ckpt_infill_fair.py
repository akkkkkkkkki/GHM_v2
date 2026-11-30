#!/usr/bin/env python3
"""Fair right-hand HOT3D-test shared-YOLO off-image infill evaluation.

The scored right-hand off-image mask is frozen from raw MANO projection and
never depends on a checkpoint's predictions.  The observation mask is
independently frozen from the shared YOLO bbox + shared HaMeR crop cache.  GT
MANO, GT wrist/kp2d, and GT bbox are not inference conditions.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.eval_metrics.eval_hot3d_ckpt_infill import (  # noqa: E402
    checkpoint_config,
    file_identity,
    latest_checkpoint,
)
from script.eval_metrics.offimage_native_c0 import (  # noqa: E402
    REFERENCE_SCHEMA,
    reference_mask,
)
from script.eval_metrics.replay_hot3d_legacy_infill import (  # noqa: E402
    check_checkpoint_keys,
    sha256,
)


SCHEMA = "hot3d_test_right_shared_yolo_fair_infill_v4"
MANIFEST_SCHEMA = "hot3d_test_right_shared_yolo_fair_infill_manifest_v3"
ALL_HANDS_MANIFEST_SCHEMA = "hot3d_test_shared_yolo_fair_infill_manifest_v2"
GT_BBOX_MANIFEST_SCHEMA = "hot3d_test_right_gt_bbox_offimage_infill_manifest_v1"
SUPPORTED_MANIFEST_SCHEMAS = (
    MANIFEST_SCHEMA,
    ALL_HANDS_MANIFEST_SCHEMA,
    GT_BBOX_MANIFEST_SCHEMA,
)
PREDICTION_SCHEMA = "hot3d_test_right_shared_yolo_fair_infill_prediction_v3"
SUPPORTED_ENCODINGS = ("cam0_prev_go_abs_transl", "cam0_abs_go_abs_transl")
DEFAULT_HOT3D_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world"
)
DEFAULT_REFERENCE = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/"
    "protocols/hot3d_offimage_reference_v1.json"
)
DEFAULT_FRONTEND = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/eval_out/"
    "shared_detector_frontend/shared_hawor_yolo_v2_direct_rgb/hot3d/test"
)
DEFAULT_OUTPUT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill"
)
DEFAULT_MANIFEST = DEFAULT_OUTPUT / "protocols/hot3d_test_right_shared_yolo_offimage_v3.json"
DEFAULT_GT_BBOX_MANIFEST = (
    DEFAULT_OUTPUT / "protocols/hot3d_test_right_gt_bbox_offimage_v1.json"
)
GT_BBOX_FRONTEND_NAME = "hamer_gt_rescale_1p3333333.pt"
MANO_ASSETS = ROOT / "assets/mano_v1_2"
METHODS = ("regression", "interpolation", "ddim")
LENGTH_SCOPES = (
    ("short_1_15", "1–15"),
    ("medium_16_30", "16–30"),
    ("long_31_60", "31–60"),
    ("extra_long_61_plus", "61+"),
)
METRIC_WEIGHTS = {
    "mpjpe_abs_mm": "valid_hand_frames",
    "wrist_l2_mm": "valid_hand_frames",
    "mpjpe_root_relative_mm": "valid_hand_frames",
    "pa_mpjpe_mm": "valid_hand_frames",
    "gap_w_mpjpe_mm": "gap_w_valid_hand_frames",
    "gap_wa_mpjpe_mm": "gap_wa_valid_hand_frames",
    "gap_macro_mpjpe_abs_mm": "valid_gaps",
    "gap_macro_wrist_l2_mm": "valid_gaps",
    "gap_macro_mpjpe_root_relative_mm": "valid_gaps",
    "gap_macro_pa_mpjpe_mm": "valid_gaps",
    "gap_macro_w_mpjpe_mm": "gap_w_valid_gaps",
    "gap_macro_wa_mpjpe_mm": "gap_wa_valid_gaps",
    "boundary_velocity_error_mm": "boundary_pairs",
}
COUNT_KEYS = (
    "requested_hand_frames",
    "valid_hand_frames",
    "invalid_prediction_hand_frames",
    "gap_w_valid_hand_frames",
    "gap_wa_valid_hand_frames",
    "requested_gaps",
    "valid_gaps",
    "gap_w_valid_gaps",
    "gap_wa_valid_gaps",
    "boundary_pairs",
)


@lru_cache(maxsize=1)
def fair_inference_code_fingerprint() -> dict[str, object]:
    from script.eval_metrics.inference_cache import inference_code_fingerprint

    return inference_code_fingerprint(
        "script/eval_metrics/eval_hot3d_ckpt_infill_fair.py",
        extra_relative_paths=(
            "script/eval_metrics/run_hot3d_diffusion_inpaint_model.py",
            "script/eval_metrics/shared_detector_protocol.py",
            "script/eval_metrics/h5_sample.py",
            "script/eval_metrics/model_metrics.py",
        ),
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_torch_save(path: Path, payload: Any) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def mask_sha256(mask: Any) -> str:
    import torch

    value = torch.as_tensor(mask, dtype=torch.bool).contiguous().cpu().numpy()
    return hashlib.sha256(value.tobytes()).hexdigest()


def path_identity(path: Path) -> dict[str, Any]:
    value = file_identity(path)
    value["path"] = str(path.resolve())
    return value


def content_identity(path: Path) -> dict[str, Any]:
    return {**path_identity(path), "sha256": sha256(path)}


def sequence_segments(mask: Any) -> list[tuple[int, int, int]]:
    import torch

    value = torch.as_tensor(mask, dtype=torch.bool)
    if value.ndim != 2 or value.shape[1] != 2:
        raise ValueError(f"Expected (L,2) mask, got {tuple(value.shape)}")
    result: list[tuple[int, int, int]] = []
    for side in range(2):
        start = None
        for frame in range(int(value.shape[0]) + 1):
            selected = frame < value.shape[0] and bool(value[frame, side])
            if selected and start is None:
                start = frame
            if start is not None and not selected:
                result.append((start, frame, side))
                start = None
    return result


def gap_bin(length: int) -> str:
    if length <= 15:
        return "short_1_15"
    if length <= 30:
        return "medium_16_30"
    if length <= 60:
        return "long_31_60"
    return "extra_long_61_plus"


def nearest_observation(observed: Any, start: int, end: int, side: int):
    left = next(
        (frame for frame in range(start - 1, -1, -1) if bool(observed[frame, side])),
        None,
    )
    right = next(
        (
            frame
            for frame in range(end, int(observed.shape[0]))
            if bool(observed[frame, side])
        ),
        None,
    )
    context = (
        "two_sided"
        if left is not None and right is not None
        else "left_only"
        if left is not None
        else "right_only"
        if right is not None
        else "no_anchor"
    )
    return left, right, context


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    from collections import Counter

    import h5py
    import numpy as np
    import torch

    from script.eval_metrics.eval_hot3d_common70 import (
        COMMON_RECORDING_CLIP_COUNTS,
        CommonClip,
        decode_h5_scalar,
        normalize_hot3d_root,
        selection_sha256,
        sequence_number,
    )

    reference = read_json(args.reference)
    if reference.get("schema") != REFERENCE_SCHEMA:
        raise ValueError(f"Unsupported reference schema: {reference.get('schema')}")
    filled_root = Path(reference["filled_gt_root"]).resolve()
    if args.filled_gt_root is not None and args.filled_gt_root.resolve() != filled_root:
        raise ValueError("--filled-gt-root differs from the frozen reference")
    split_root = normalize_hot3d_root(args.hot3d_root) / "hot3d/test"
    source_paths = sorted(split_root.glob("seq_*.h5"), key=sequence_number)
    reference_ids = set(reference["sequences"])
    source_ids = {path.stem.removeprefix("seq_") for path in source_paths}
    if source_ids != reference_ids:
        raise RuntimeError(
            "HOT3D test/reference coverage mismatch: "
            f"source_only={sorted(source_ids-reference_ids, key=int)}, "
            f"reference_only={sorted(reference_ids-source_ids, key=int)}"
        )
    clips = []
    for path in source_paths:
        with h5py.File(path, "r") as handle:
            recording = str(
                decode_h5_scalar(handle["meta"].attrs["hot3d_sequence_id"])
            )
            length = int(handle.attrs["length"])
            valid = np.asarray(handle["mask/hand_valid_mask"], dtype=bool)
        if valid.shape != (length, 2):
            raise ValueError(f"{path}: invalid hand_valid_mask shape {valid.shape}")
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
    common70_clips = [
        clip for clip in clips if clip.recording in COMMON_RECORDING_CLIP_COUNTS
    ]
    common70_counts = Counter(clip.recording for clip in common70_clips)
    if common70_counts != Counter(COMMON_RECORDING_CLIP_COUNTS):
        raise RuntimeError(
            "HOT3D common70 membership drift inside the complete test split: "
            f"observed={dict(sorted(common70_counts.items()))}"
        )
    common70_ids = {clip.seq for clip in common70_clips}
    rows = []
    counts = {
        "sequence_count": len(clips),
        "target_sequence_count": 0,
        "selected_segments": 0,
        "selected_frames": 0,
        "observed_hand_frames": 0,
        "raw_detector_target_overlaps_cleared": 0,
        "short_observation_hand_frames_removed": 0,
        "common70_sequence_count": len(common70_clips),
        "common70_target_sequence_count": 0,
        "common70_selected_segments": 0,
        "common70_selected_frames": 0,
    }
    context_counts: dict[str, int] = {}
    bin_counts: dict[str, int] = {}
    source_records = []
    for clip in clips:
        seq = str(clip.seq)
        ref = reference["sequences"][seq]
        gt_path = filled_root / f"seq_{seq}.h5"
        if args.observation_source == "shared_yolo":
            frontend_path = args.frontend_root / f"seq_{seq}" / "hamer_detector.pt"
            bbox_path = args.frontend_root / f"seq_{seq}" / "bbox_overlay.h5"
        else:
            frontend_path = (
                args.frontend_root / f"seq_{seq}" / GT_BBOX_FRONTEND_NAME
            )
            # The canonical source package stores the GT MANO-21 tight square
            # bbox used to produce the bbox-matched HaMeR feature above.
            bbox_path = clip.path
        for path in (clip.path, gt_path, frontend_path, bbox_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        with h5py.File(gt_path, "r") as handle:
            if not bool(handle.attrs.get("hot3d_offimage_fill_complete", False)):
                raise ValueError(f"Incomplete off-image GT: {gt_path}")
            length = int(handle.attrs["length"])
            sequence_id = str(handle["meta"].attrs["sequence_id"])
            filled_valid = torch.from_numpy(handle["mask/hand_valid_mask"][...]).bool()
            finite_gt = torch.ones(length, 2, dtype=torch.bool)
            for key in ("pose", "shape", "global_orient", "transl"):
                value = np.asarray(handle[f"mano_params_c/{key}"])
                finite_gt &= torch.from_numpy(np.isfinite(value).reshape(length, 2, -1).all(-1))
        if length != clip.length or sequence_id != str(ref["sequence_id"]):
            raise ValueError(f"Reference/GT mapping mismatch for seq_{seq}")
        target = reference_mask(ref, length) & filled_valid & finite_gt
        # The benchmark target is right-hand only. The left hand remains an
        # ordinary jointly-modelled context stream and is never scored.
        target[:, 0] = False
        frontend = torch.load(frontend_path, map_location="cpu", weights_only=False)
        bbox = torch.as_tensor(frontend["has_bbx_mask"]).bool()
        crop = torch.as_tensor(frontend["has_f_imgseq_mask"]).bool()
        if bbox.shape != target.shape or crop.shape != target.shape:
            raise ValueError(f"Frontend mask shape mismatch for seq_{seq}")
        raw_observed = bbox & crop
        if args.observation_source == "gt_bbox":
            with h5py.File(clip.path, "r") as handle:
                source_valid = torch.from_numpy(
                    handle["mask/hand_valid_mask"][...]
                ).bool()
            # Apply HaWoR's GT-frustum visibility rule to both hands. The
            # right-hand subset is scored; left remains unscored context, but
            # must not receive an amodal GT box while it is outside the image.
            offimage = reference_mask(ref, length)
            observed = raw_observed & source_valid & ~offimage
        else:
            observed = raw_observed & ~target
        removed_short_observations = torch.zeros_like(observed)
        if args.min_observation_run > 1:
            # A one/two-frame detector hit between missing spans causes the
            # conditioning regime to toggle twice and produces conspicuous
            # world-space flashes.  Debounce independently per hand, before
            # anchors and unobserved spans are derived.  If a hand has no
            # stable run at all, retain its short runs: deleting every world-
            # orientation anchor would turn an evaluable sequence into an
            # artificial coverage failure.
            for side in range(observed.shape[1]):
                frame = 0
                short_runs = []
                has_stable_run = False
                while frame < length:
                    if not bool(observed[frame, side]):
                        frame += 1
                        continue
                    end = frame + 1
                    while end < length and bool(observed[end, side]):
                        end += 1
                    if end - frame < args.min_observation_run:
                        short_runs.append((frame, end))
                    else:
                        has_stable_run = True
                    frame = end
                if has_stable_run:
                    for start, end in short_runs:
                        removed_short_observations[start:end, side] = True
                        observed[start:end, side] = False
        segments = []
        for start, end, side in sequence_segments(target):
            left, right, context = nearest_observation(observed, start, end, side)
            unavailable = ~observed[:, side]
            span_start = start
            while span_start > 0 and bool(unavailable[span_start - 1]):
                span_start -= 1
            span_end = end
            while span_end < length and bool(unavailable[span_end]):
                span_end += 1
            segment = {
                "side": ("left", "right")[side],
                "side_index": side,
                "start": start,
                "end_exclusive": end,
                "length": end - start,
                "length_bin": gap_bin(end - start),
                "left_observation": left,
                "right_observation": right,
                "left_observation_distance": None if left is None else start - left,
                "right_observation_distance": None if right is None else right - end + 1,
                "context": context,
                "unobserved_span_start": span_start,
                "unobserved_span_end_exclusive": span_end,
                "unobserved_span_length": span_end - span_start,
            }
            segments.append(segment)
            context_counts[context] = context_counts.get(context, 0) + 1
            key = segment["length_bin"]
            bin_counts[key] = bin_counts.get(key, 0) + 1
        target_count = int(target.sum())
        in_common70 = seq in common70_ids
        counts["target_sequence_count"] += int(target_count > 0)
        counts["selected_segments"] += len(segments)
        counts["selected_frames"] += target_count
        counts["observed_hand_frames"] += int(observed.sum())
        counts["raw_detector_target_overlaps_cleared"] += int((raw_observed & target).sum())
        counts["short_observation_hand_frames_removed"] += int(
            removed_short_observations.sum()
        )
        if in_common70:
            counts["common70_target_sequence_count"] += int(target_count > 0)
            counts["common70_selected_segments"] += len(segments)
            counts["common70_selected_frames"] += target_count
        rows.append(
            {
                "seq": seq,
                "observation_source": args.observation_source,
                "length": length,
                "sequence_id": sequence_id,
                "hot3d_sequence_id": clip.recording,
                "in_common70": in_common70,
                "source_h5": str(clip.path.resolve()),
                "filled_gt_h5": str(gt_path),
                "frontend": str(frontend_path.resolve()),
                "bbox_overlay": str(bbox_path.resolve()),
                "target_indices": {
                    hand: target[:, side].nonzero().flatten().tolist()
                    for side, hand in enumerate(("left", "right"))
                },
                "observed_indices": {
                    hand: observed[:, side].nonzero().flatten().tolist()
                    for side, hand in enumerate(("left", "right"))
                },
                "short_observation_indices_removed": {
                    hand: removed_short_observations[:, side].nonzero().flatten().tolist()
                    for side, hand in enumerate(("left", "right"))
                },
                "target_mask_sha256": mask_sha256(target),
                "observed_mask_sha256": mask_sha256(observed),
                "target_frames": target_count,
                "observed_hand_frames": int(observed.sum()),
                "segments": segments,
            }
        )
        source_records.extend(path_identity(path) for path in (clip.path, gt_path))
        source_records.extend(content_identity(path) for path in (frontend_path, bbox_path))
    payload = {
        "schema": (
            MANIFEST_SCHEMA
            if args.observation_source == "shared_yolo"
            else GT_BBOX_MANIFEST_SCHEMA
        ),
        "observation_source": args.observation_source,
        "min_observation_run": args.min_observation_run,
        "selection": "complete HOT3D test split; no prediction-success intersection",
        "selection_sha256": selection_sha256(clips),
        "common70_selection_sha256": selection_sha256(common70_clips),
        "reference": str(args.reference.resolve()),
        "reference_sha256": sha256(args.reference),
        "hot3d_root": str(args.hot3d_root.resolve()),
        "filled_gt_root": str(filled_root),
        "frontend_root": str(args.frontend_root.resolve()),
        "target_definition": (
            "right hand only: frozen raw-MANO GT exists and fewer than two joints "
            "project inside; filled GT valid and finite; no bbox or prediction requirement"
        ),
        "observation_definition": (
            "shared-YOLO has_bbx_mask AND shared-HaMeR has_f_imgseq_mask, "
            "with every target slot forcibly removed; no GT hand-valid requirement; "
            f"observation runs shorter than {args.min_observation_run} frame(s) removed "
            "only when that hand retains at least one stable run"
            if args.observation_source == "shared_yolo"
            else "GT MANO-21 bbox AND bbox-matched HaMeR crop feature on GT-frustum "
            "visible frames; every off-image slot is removed for both hands"
        ),
        "protocol": {
            "input": (
                "shared YOLO bbox + corresponding shared HaMeR crop token"
                if args.observation_source == "shared_yolo"
                else "GT bbox + bbox-matched HaMeR crop token on GT-frustum visible frames"
            ),
            "target_hand": "right only; left hand is unscored context",
            "target_local_visual": "bbox, crop token, kp2d and wrist unavailable",
            "gt_conditioning": "disabled, including MANO-at-frame-0",
            "allowed_shared_conditions": "camera trajectory and checkpoint-native scene/full-frame sensor context",
            "anchor": "nearest actual observation; prefer left when both exist; never GT",
            "delta_clamp": "adjacent GO delta clamped only if both endpoints are observed",
            "coverage": "failures/no-anchor are counted, never filtered by predictions",
            "reporting": "all-test is primary; common70 is a frozen HandFlow-comparison subset",
        },
        **counts,
        "context_segment_counts": context_counts,
        "length_bin_segment_counts": bin_counts,
        "source_fingerprint": hashlib.sha256(
            json.dumps(source_records, sort_keys=True).encode()
        ).hexdigest(),
        "source_identities": source_records,
        "sequences": rows,
    }
    return payload


def validate_frozen_manifest(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    if manifest.get("schema") not in SUPPORTED_MANIFEST_SCHEMAS:
        raise ValueError(f"Unsupported fair manifest schema: {manifest.get('schema')}")
    if manifest.get("observation_source", "shared_yolo") != args.observation_source:
        raise RuntimeError(
            "Frozen manifest observation source differs from CLI: "
            f"{manifest.get('observation_source')} != {args.observation_source}"
        )
    if int(manifest.get("min_observation_run", 1)) != args.min_observation_run:
        raise RuntimeError(
            "Frozen manifest min observation run differs from CLI: "
            f"{manifest.get('min_observation_run', 1)} != {args.min_observation_run}"
        )
    target_hand = manifest.get("protocol", {}).get("target_hand")
    if manifest.get("schema") == MANIFEST_SCHEMA:
        if target_hand != "right only; left hand is unscored context":
            raise RuntimeError("Frozen right-hand manifest has an unexpected target_hand")
    elif manifest.get("schema") == ALL_HANDS_MANIFEST_SCHEMA:
        if target_hand not in (None, "both hands"):
            raise RuntimeError("Frozen all-hands manifest has an unexpected target_hand")
    expected_paths = {
        "reference": args.reference,
        "hot3d_root": args.hot3d_root,
        "frontend_root": args.frontend_root,
    }
    for key, expected in expected_paths.items():
        if Path(manifest[key]).resolve() != expected.resolve():
            raise RuntimeError(
                f"Frozen manifest {key} differs from CLI: "
                f"{manifest[key]} != {expected}"
            )
    if manifest.get("reference_sha256") != sha256(args.reference):
        raise RuntimeError("Frozen off-image reference content changed")
    records = manifest.get("source_identities")
    if not isinstance(records, list) or not records:
        raise RuntimeError("Frozen manifest has no source identity records")
    for record in records:
        path = Path(record["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        current = path_identity(path)
        for key in ("path", "size", "mtime_ns"):
            if current[key] != record[key]:
                raise RuntimeError(
                    f"Frozen source identity changed for {path}: {key} "
                    f"{record[key]} -> {current[key]}"
                )


def ensure_manifest(args: argparse.Namespace) -> dict[str, Any]:
    if args.manifest.is_file() and not args.force_protocol:
        existing = read_json(args.manifest)
        validate_frozen_manifest(args, existing)
        return existing
    built = build_manifest(args)
    if not args.check_only:
        atomic_json(args.manifest, built)
    return built


def row_target_mask(row: dict[str, Any]):
    import torch

    target = torch.zeros(int(row["length"]), 2, dtype=torch.bool)
    for side, hand in enumerate(("left", "right")):
        indices = torch.as_tensor(row["target_indices"][hand], dtype=torch.long)
        if indices.numel():
            target[indices, side] = True
    if mask_sha256(target) != row["target_mask_sha256"]:
        raise ValueError(f"Target mask hash mismatch: seq_{row['seq']}")
    return target


def row_observed_mask(row: dict[str, Any]):
    import torch

    observed = torch.zeros(int(row["length"]), 2, dtype=torch.bool)
    for side, hand in enumerate(("left", "right")):
        indices = torch.as_tensor(row["observed_indices"][hand], dtype=torch.long)
        if indices.numel():
            observed[indices, side] = True
    if mask_sha256(observed) != row["observed_mask_sha256"]:
        raise ValueError(f"Observed mask hash mismatch: seq_{row['seq']}")
    return observed


def selected_target_hands(selected: dict[str, Any]) -> list[str]:
    present = {
        ("left", "right")[int(segment["side_index"])]
        for row in selected["sequences"]
        for segment in row["segments"]
    }
    return [side for side in ("left", "right") if side in present]


def audit_controlled_sample(sample: dict[str, Any], row: dict[str, Any]) -> None:
    """Reject target-local visual or annotation leakage before serialization."""
    import torch

    length = int(row["length"])
    if int(sample["length"]) != length:
        raise ValueError(f"Controlled sample length mismatch: seq_{row['seq']}")
    target = row_target_mask(row)
    mask = sample.get("mask", {})
    bbox_mask = torch.as_tensor(mask["has_bbx_mask"]).bool()
    crop_mask = torch.as_tensor(mask["has_f_imgseq_mask"]).bool()
    if bool(bbox_mask[target].any()) or bool(crop_mask[target].any()):
        raise RuntimeError(f"Target visual mask leaked: seq_{row['seq']}")
    if bool(torch.as_tensor(sample["bbx_xys"])[target].ne(0).any()):
        raise RuntimeError(f"Target bbox value leaked: seq_{row['seq']}")
    if bool(torch.as_tensor(sample["f_imgseq"])[target].ne(0).any()):
        raise RuntimeError(f"Target crop feature leaked: seq_{row['seq']}")
    if mask_sha256(bbox_mask & crop_mask) != row["observed_mask_sha256"]:
        raise RuntimeError(f"Controlled observation mask drift: seq_{row['seq']}")
    if bool(torch.as_tensor(sample["kp2d"]).ne(0).any()):
        raise RuntimeError(f"GT-derived kp2d leaked: seq_{row['seq']}")
    if bool(torch.isfinite(torch.as_tensor(sample["wrist"])).any()):
        raise RuntimeError(f"Derived wrist leaked: seq_{row['seq']}")
    if bool(torch.as_tensor(mask["has_wrist_mask"]).any()):
        raise RuntimeError(f"Wrist availability leaked: seq_{row['seq']}")
    if bool(torch.as_tensor(mask["has_mano"])):
        raise RuntimeError(f"MANO availability leaked: seq_{row['seq']}")
    for key in ("has_mano0_mask", "mano0_valid_mask"):
        if bool(torch.as_tensor(mask[key]).any()):
            raise RuntimeError(f"Initial MANO availability leaked via {key}: seq_{row['seq']}")
    for group in ("mano_params_c", "mano_params_w"):
        if isinstance(sample.get(group), dict):
            for key, value in sample[group].items():
                if bool(torch.as_tensor(value).ne(0).any()):
                    raise RuntimeError(f"GT motion leaked via {group}.{key}: seq_{row['seq']}")
    for key in ("joints_3d_c", "joints_3d_w"):
        if key in sample and bool(torch.as_tensor(sample[key]).ne(0).any()):
            raise RuntimeError(f"GT geometry leaked via {key}: seq_{row['seq']}")


def prepare_controlled_input(
    row: dict[str, Any],
    output: Path,
    manifest_hash: str,
    *,
    force: bool,
) -> None:
    import torch

    from dataset.hand_dataset import load_data
    from demo.common import normalize_sample_inplace
    from script.eval_metrics.shared_detector_protocol import load_overlay

    sample_path = output / "sample.pt"
    audit_path = output / "input_audit.json"
    sources = [Path(row[k]) for k in ("source_h5", "frontend", "bbox_overlay")]
    identity = {
        "schema": SCHEMA,
        "manifest_sha256": manifest_hash,
        "seq": row["seq"],
        "sources": [path_identity(path) for path in sources],
        "target_mask_sha256": row["target_mask_sha256"],
        "observed_mask_sha256": row["observed_mask_sha256"],
    }
    if not force and sample_path.is_file() and audit_path.is_file():
        try:
            if read_json(audit_path) == identity:
                return
        except (OSError, json.JSONDecodeError):
            pass

    sample = load_data(Path(row["source_h5"]))
    normalize_sample_inplace(sample)
    length = int(sample["length"])
    if length != int(row["length"]):
        raise ValueError(f"Input length mismatch: seq_{row['seq']}")
    target = row_target_mask(row)
    observed = row_observed_mask(row)
    bbox, bbox_mask = load_overlay(Path(row["bbox_overlay"]))
    frontend = torch.load(Path(row["frontend"]), map_location="cpu", weights_only=False)
    crop = torch.as_tensor(frontend["f_imgseq"]).float()[:length].clone()
    crop_mask = torch.as_tensor(frontend["has_f_imgseq_mask"]).bool()[:length].clone()
    bbox = bbox[:length].float().clone()
    bbox_mask = bbox_mask[:length].bool().clone()
    if bbox.shape[:2] != target.shape or crop.shape[:2] != target.shape:
        raise ValueError(f"Shared frontend shape mismatch: seq_{row['seq']}")

    # Materialize exactly the frozen observation support. In shared-YOLO mode
    # this removes target detector overlaps; in GT-bbox mode it additionally
    # removes every left/right GT-frustum off-image slot.
    if bool((observed & ~(bbox_mask & crop_mask)).any()):
        raise RuntimeError(f"Frozen observation lacks frontend support: seq_{row['seq']}")
    bbox[~observed] = 0
    crop[~observed] = 0
    bbox_mask = observed.clone()
    crop_mask = observed.clone()
    sample["bbx_xys"] = bbox
    sample["f_imgseq"] = crop
    mask = sample.setdefault("mask", {})
    mask["has_bbx_mask"] = bbox_mask
    mask["has_f_imgseq_mask"] = crop_mask

    # The packaged kp2d is GT-derived, not part of the shared detector stream.
    # Disable it and its derived wrist condition globally.  Explicit NaNs make
    # _prepare_wrist_condition mark every wrist unavailable before zero filling.
    joints = int(torch.as_tensor(sample.get("kp2d", torch.zeros(length, 2, 21, 2))).shape[-2])
    sample["kp2d"] = torch.zeros(length, 2, joints, 3, dtype=torch.float32)
    sample["wrist"] = torch.full((length, 2, 2), float("nan"), dtype=torch.float32)
    mask["has_wrist_mask"] = torch.zeros(length, 2, dtype=torch.bool)

    # Remove all GT motion values from the object passed to the model.  They are
    # retained only in the separate filled-GT H5 used by the scorer.
    for group in ("mano_params_c", "mano_params_w"):
        if isinstance(sample.get(group), dict):
            sample[group] = {
                key: torch.zeros_like(torch.as_tensor(value))
                for key, value in sample[group].items()
            }
    for key in ("joints_3d_c", "joints_3d_w"):
        if key in sample:
            sample[key] = torch.zeros_like(torch.as_tensor(sample[key]))
    mask["hand_valid_mask"] = torch.ones(length, 2, dtype=torch.bool)
    mask["has_mano"] = False
    mask["has_mano0_mask"] = torch.zeros(2, dtype=torch.bool)
    mask["mano0_valid_mask"] = torch.zeros(2, dtype=torch.bool)
    sample["caption"] = [""]
    sample["has_text"] = torch.tensor(False)
    mask["has_text"] = False
    sample["mode"] = "reconstruction"
    sample["fair_input_schema"] = row.get("observation_source", "shared_yolo")

    audit_controlled_sample(sample, row)
    atomic_torch_save(sample_path, sample)
    atomic_json(audit_path, identity)


def selected_manifest(
    manifest: dict[str, Any],
    seqs: list[str] | None,
    limit: int | None,
    split: str,
) -> dict[str, Any]:
    rows = list(manifest["sequences"])
    if split == "common70":
        rows = [row for row in rows if bool(row["in_common70"])]
    elif split != "all_test":
        raise ValueError(f"Unsupported split: {split}")
    if seqs:
        wanted = {str(value).removeprefix("seq_") for value in seqs}
        present = {str(row["seq"]) for row in rows}
        if wanted - present:
            raise ValueError(f"Selected sequences absent from common70: {sorted(wanted-present)}")
        rows = [row for row in rows if str(row["seq"]) in wanted]
    # Only clips with targets require inference. The full protocol manifest
    # still records all 70 clips, including zero-target clips.
    rows = [row for row in rows if int(row["target_frames"]) > 0]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No target sequences selected")
    subset_sha256 = hashlib.sha256(
        json.dumps(
            {
                "split": split,
                "rows": [
                    (
                        row["seq"],
                        row["target_mask_sha256"],
                        row["observed_mask_sha256"],
                    )
                    for row in rows
                ],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return {
        **{key: value for key, value in manifest.items() if key != "sequences"},
        "sequences": rows,
        "sequence_count": len(rows),
        "selected_segments": sum(len(row["segments"]) for row in rows),
        "selected_frames": sum(int(row["target_frames"]) for row in rows),
        "subset_sha256": subset_sha256,
        "split": split,
    }


def squeeze_cpu(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value[0] if value.ndim and value.shape[0] == 1 else value
    if isinstance(value, dict):
        return {key: squeeze_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [squeeze_cpu(item) for item in value]
    return value


def inference_identity(
    checkpoint: Path,
    config_info: dict[str, Any],
    manifest_hash: str,
    sample_path: Path,
    steps: int,
    seed: int,
    ddim_init: str,
    warm_start_timestep: int | None,
    guidance_scale: float | None = None,
) -> dict[str, Any]:
    identity = {
        "schema": PREDICTION_SCHEMA,
        "checkpoint": path_identity(checkpoint),
        **config_info,
        "manifest_sha256": manifest_hash,
        "sample_sha256": sha256(sample_path),
        "inference_code_fingerprint": fair_inference_code_fingerprint(),
        "steps": steps,
        "seed": seed,
        "ddim_init": ddim_init,
        "warm_start_timestep": warm_start_timestep,
    }
    if guidance_scale is not None:
        identity["guidance_scale_override"] = float(guidance_scale)
    return identity


def ddim_original_timesteps(steps: int) -> list[int]:
    """Return the original training timesteps traversed by full-noise DDIM."""
    from model.diffusion_utils.respace import space_timesteps

    if int(steps) <= 0:
        raise ValueError(f"Diffusion steps must be positive, got {steps}")
    return sorted(space_timesteps(1000, str(int(steps))), reverse=True)


def guidance_tag(value: float) -> str:
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def run_sequence_seeds(
    model: Any,
    sample_path: Path,
    row: dict[str, Any],
    destinations: dict[int, Path],
    identities: dict[int, dict[str, Any]],
    device: Any,
    steps: int,
    ddim_init: str,
    warm_start_timestep: int | None,
) -> None:
    import torch

    from demo.common import load_pt, move_to_device, normalize_sample_inplace, prepare_demo_sample
    from script.eval_metrics.run_hot3d_diffusion_inpaint_model import (
        build_observed_hand_mask,
        build_representation_fair_known_motion_mask,
        sample_regression_clamped_diffusion,
    )

    raw = load_pt(sample_path)
    normalize_sample_inplace(raw)
    batch = move_to_device(prepare_demo_sample(raw, text="", mode="reconstruction"), device)
    with torch.no_grad():
        model.prepare_batch(batch, mode=None)
        batch = model.create_condition_mask(
            batch,
            cond_mask_cfg=model.model_cfg.get("condition_mask", {}),
            mode=None,
            train=False,
        )
        observed = build_observed_hand_mask(batch)
        if mask_sha256(observed[0]) != row["observed_mask_sha256"]:
            raise RuntimeError(f"Model observation mask differs from manifest: seq_{row['seq']}")
        encoding = str(model.endecoder.encode_type)
        known_motion = build_representation_fair_known_motion_mask(
            observed, model.endecoder, encoding
        )
        regression_output = model.pipeline.diffusion.forward_regression_test(batch)
        regression_decode = model.endecoder.decode(regression_output["pred_x_start"])
        for seed, destination in destinations.items():
            torch.manual_seed(seed + int(row["seq"]))
            diffusion_output, audit = sample_regression_clamped_diffusion(
                model,
                batch,
                regression_output["pred_x_start"],
                observed,
                known_motion_mask=known_motion,
                init_mode=ddim_init,
                warm_start_timestep=warm_start_timestep,
            )
            diffusion_decode = model.endecoder.decode(diffusion_output["pred_x_start"])
            payload = {
                "schema": PREDICTION_SCHEMA,
                "encode_type": encoding,
                "regression_decode_dict": squeeze_cpu(regression_decode),
                "diffusion_decode_dict": squeeze_cpu(diffusion_decode),
                "observed_hand_mask": squeeze_cpu(observed),
                "known_motion_mask": squeeze_cpu(known_motion),
                "audit": audit,
            }
            destination.mkdir(parents=True, exist_ok=True)
            atomic_torch_save(destination / "predict_output.pt", payload)
            atomic_json(destination / "inference_audit.json", identities[seed])
            print(
                f"[fair-infill] seq_{row['seq']} seed={seed} "
                f"observed={int(observed.sum())} clamp_error={audit['known_x0_max_abs_error']}",
                flush=True,
            )


def camera_go_to_c0(global_orient_c: Any, extrinsics: Any):
    from script.eval_metrics.build_hot3d_c0_abs_single_anchor import (
        camera_global_orient_to_c0,
    )

    return camera_global_orient_to_c0(global_orient_c, extrinsics)


def rollout_target_orientations(
    delta: Any,
    direct_c0: Any,
    row: dict[str, Any],
    target: Any,
):
    import torch

    from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle

    output = torch.full_like(direct_c0, float("nan"))
    valid = torch.zeros_like(target)
    for segment in row["segments"]:
        start, end, side = (
            int(segment["start"]),
            int(segment["end_exclusive"]),
            int(segment["side_index"]),
        )
        left, right = segment["left_observation"], segment["right_observation"]
        anchor = left if left is not None else right
        if anchor is None:
            continue
        anchor = int(anchor)
        current = axis_angle_to_matrix(direct_c0[anchor, side].float())
        if not torch.isfinite(current).all():
            continue
        rotations: dict[int, Any] = {}
        if left is not None:
            for frame in range(anchor + 1, end):
                current = current @ axis_angle_to_matrix(delta[frame, side].float())
                if frame >= start:
                    rotations[frame] = current
        else:
            for frame in range(anchor, start, -1):
                current = current @ axis_angle_to_matrix(delta[frame, side].float()).transpose(-1, -2)
                if frame - 1 < end:
                    rotations[frame - 1] = current
        if len(rotations) != end - start:
            continue
        values = torch.stack([rotations[frame] for frame in range(start, end)])
        output[start:end, side] = matrix_to_axis_angle(values).to(output)
        valid[start:end, side] = torch.isfinite(output[start:end, side]).all(-1)
    return output, valid


def rotation_interpolate(first: Any, second: Any, weight: float):
    import torch

    from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle

    shape = first.shape
    r0 = axis_angle_to_matrix(first.reshape(-1, 3).float())
    r1 = axis_angle_to_matrix(second.reshape(-1, 3).float())
    relative = r0.transpose(-1, -2) @ r1
    step = matrix_to_axis_angle(relative) * float(weight)
    return matrix_to_axis_angle(r0 @ axis_angle_to_matrix(step)).reshape(shape).to(first)


def interpolation_params(direct: dict[str, Any], row: dict[str, Any], target: Any):
    import torch

    values = {
        key: torch.full_like(value, float("nan"))
        for key, value in direct.items()
    }
    valid = torch.zeros_like(target)
    for segment in row["segments"]:
        start, end, side = (
            int(segment["start"]),
            int(segment["end_exclusive"]),
            int(segment["side_index"]),
        )
        left, right = segment["left_observation"], segment["right_observation"]
        if left is None and right is None:
            continue
        for frame in range(start, end):
            if left is not None and right is not None:
                alpha = (frame - int(left)) / float(int(right) - int(left))
                for key in ("transl_c0", "betas"):
                    values[key][frame, side] = (
                        direct[key][int(left), side] * (1.0 - alpha)
                        + direct[key][int(right), side] * alpha
                    )
                values["global_orient_c0"][frame, side] = rotation_interpolate(
                    direct["global_orient_c0"][int(left), side],
                    direct["global_orient_c0"][int(right), side],
                    alpha,
                )
                values["hand_pose"][frame, side] = rotation_interpolate(
                    direct["hand_pose"][int(left), side].reshape(-1, 3),
                    direct["hand_pose"][int(right), side].reshape(-1, 3),
                    alpha,
                ).reshape(-1)
            else:
                anchor = int(left if left is not None else right)
                for key in values:
                    values[key][frame, side] = direct[key][anchor, side]
        finite = torch.ones(end - start, dtype=torch.bool)
        for value in values.values():
            finite &= torch.isfinite(value[start:end, side]).reshape(end - start, -1).all(-1)
        valid[start:end, side] = finite
    return values, valid


def prediction_params(
    prediction: dict[str, Any],
    sample: dict[str, Any],
    row: dict[str, Any],
    method: str,
):
    import torch

    target = row_target_mask(row)
    regression = {
        key: torch.as_tensor(value).float()
        for key, value in prediction["regression_decode_dict"].items()
    }
    diffusion = {
        key: torch.as_tensor(value).float()
        for key, value in prediction["diffusion_decode_dict"].items()
    }
    extrinsics = torch.as_tensor(sample["T_w2c_raw"]).float()
    direct = {
        "hand_pose": regression["hand_pose"],
        "betas": regression["betas"],
        "transl_c0": regression["transl_c0"],
        "global_orient_c0": camera_go_to_c0(regression["global_orient_c"], extrinsics),
    }
    if method == "interpolation":
        values, valid = interpolation_params(direct, row, target)
    else:
        decoded = regression if method == "regression" else diffusion
        values = {
            "hand_pose": decoded["hand_pose"],
            "betas": decoded["betas"],
            "transl_c0": decoded["transl_c0"],
        }
        if prediction["encode_type"] == "cam0_abs_go_abs_transl":
            values["global_orient_c0"] = decoded["global_orient_c0"]
            valid = target.clone()
        else:
            go, valid = rollout_target_orientations(
                decoded["delta_global_orient_prev"],
                direct["global_orient_c0"],
                row,
                target,
            )
            values["global_orient_c0"] = go
        for value in values.values():
            valid &= torch.isfinite(value).reshape(*target.shape, -1).all(-1)

    # Observed boundary geometry always comes from the same direct regression
    # estimate for every method and representation.
    observed = torch.as_tensor(prediction["observed_hand_mask"]).bool()
    for key, value in values.items():
        value[observed] = direct[key][observed]
    direct_finite = torch.ones_like(observed)
    for value in direct.values():
        direct_finite &= torch.isfinite(value).reshape(*observed.shape, -1).all(-1)
    valid = valid | (observed & direct_finite)
    return values, valid, target, observed


def params_to_joints(endecoder: Any, params: dict[str, Any], valid: Any):
    import torch

    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints

    safe = {}
    for key, value in params.items():
        tensor = torch.as_tensor(value).float()
        safe[key] = torch.where(valid[..., None], tensor, torch.zeros_like(tensor))[None]
    with torch.no_grad():
        geometry = endecoder.mano_forward(
            hand_pose=safe["hand_pose"],
            betas=safe["betas"],
            global_orient=safe["global_orient_c0"],
            transl=safe["transl_c0"],
        )
    joints = canonicalize_mano21_joints(
        geometry["joints"][0].cpu(), geometry["verts"][0].cpu()
    )
    joints[~valid] = float("nan")
    return joints


def gt_joints_c0(row: dict[str, Any], endecoder: Any):
    import torch

    from script.eval_metrics.c0_rollout_metrics import batch_extrinsics, camera_points_to_c0
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
    from script.eval_metrics.h5_sample import load_eval_sample
    from script.eval_metrics.model_metrics import load_mano_params

    sample = load_eval_sample(Path(row["filled_gt_h5"]))
    params = load_mano_params(sample["mano_params_c"], torch.device("cpu"))
    with torch.no_grad():
        geometry = endecoder.mano_forward(**params)
    camera = canonicalize_mano21_joints(geometry["joints"][0], geometry["verts"][0])
    c0 = camera_points_to_c0(
        camera[None], batch_extrinsics(sample["T_w2c_raw"], torch.device("cpu"))
    )[0].cpu()
    return c0


def scope_mask(row: dict[str, Any], scope: str):
    import torch

    target = row_target_mask(row)
    selected = torch.zeros_like(target)
    if scope.startswith("common70_"):
        if not bool(row["in_common70"]):
            return selected
        scope = scope.removeprefix("common70_")
    if scope == "all_targets":
        return target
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
                int(segment["start"]):int(segment["end_exclusive"]),
                int(segment["side_index"]),
            ] = True
    return selected


def score_one(pred: Any, gt: Any, requested: Any, observed: Any, row: dict[str, Any]):
    import torch

    from script.eval_metrics.model_metrics import (
        masked_mean_l2_mm,
        masked_pa_mpjpe_mm,
        masked_world_mpjpe_metrics_mm,
        root_relative,
    )

    finite = torch.isfinite(pred).flatten(-2).all(-1) & torch.isfinite(gt).flatten(-2).all(-1)
    evaluated = requested & finite
    result = {
        "requested_hand_frames": int(requested.sum()),
        "valid_hand_frames": int(evaluated.sum()),
        "invalid_prediction_hand_frames": int((requested & ~finite).sum()),
        "gap_w_valid_hand_frames": 0,
        "gap_wa_valid_hand_frames": 0,
        "requested_gaps": 0,
        "valid_gaps": 0,
        "gap_w_valid_gaps": 0,
        "gap_wa_valid_gaps": 0,
        "boundary_pairs": 0,
        "mpjpe_abs_mm": masked_mean_l2_mm(pred, gt, evaluated),
        "wrist_l2_mm": masked_mean_l2_mm(pred[..., :1, :], gt[..., :1, :], evaluated),
        "mpjpe_root_relative_mm": masked_mean_l2_mm(
            root_relative(pred), root_relative(gt), evaluated
        ),
        "pa_mpjpe_mm": masked_pa_mpjpe_mm(pred, gt, evaluated),
    }
    w_pairs, wa_pairs, boundary_pairs = [], [], []
    gap_macro_values = {
        "gap_macro_mpjpe_abs_mm": [],
        "gap_macro_wrist_l2_mm": [],
        "gap_macro_mpjpe_root_relative_mm": [],
        "gap_macro_pa_mpjpe_mm": [],
        "gap_macro_w_mpjpe_mm": [],
        "gap_macro_wa_mpjpe_mm": [],
    }
    for segment in row["segments"]:
        start, end, side = (
            int(segment["start"]), int(segment["end_exclusive"]), int(segment["side_index"])
        )
        gap_mask = torch.zeros_like(requested)
        gap_mask[start:end, side] = requested[start:end, side]
        if int(gap_mask.sum()) == 0:
            continue
        result["requested_gaps"] += 1
        gap_eval = gap_mask & finite
        count = int(gap_eval.sum())
        if count:
            result["valid_gaps"] += 1
            per_gap = {
                "gap_macro_mpjpe_abs_mm": masked_mean_l2_mm(pred, gt, gap_eval),
                "gap_macro_wrist_l2_mm": masked_mean_l2_mm(
                    pred[..., :1, :], gt[..., :1, :], gap_eval
                ),
                "gap_macro_mpjpe_root_relative_mm": masked_mean_l2_mm(
                    root_relative(pred), root_relative(gt), gap_eval
                ),
                "gap_macro_pa_mpjpe_mm": masked_pa_mpjpe_mm(pred, gt, gap_eval),
            }
            for name, value in per_gap.items():
                if value is not None and math.isfinite(float(value)):
                    gap_macro_values[name].append(float(value))
            metrics = masked_world_mpjpe_metrics_mm(pred, gt, gap_eval)
            if metrics.get("w_mpjpe_mm") is not None:
                value = float(metrics["w_mpjpe_mm"])
                w_pairs.append((value, count))
                gap_macro_values["gap_macro_w_mpjpe_mm"].append(value)
                result["gap_w_valid_gaps"] += 1
            if metrics.get("wa_mpjpe_mm") is not None:
                value = float(metrics["wa_mpjpe_mm"])
                wa_pairs.append((value, count))
                gap_macro_values["gap_macro_wa_mpjpe_mm"].append(value)
                result["gap_wa_valid_gaps"] += 1
        for before, after in ((start - 1, start), (end - 1, end)):
            if not (0 <= before < pred.shape[0] and 0 <= after < pred.shape[0]):
                continue
            target_frame = after if after < end else before
            neighbor = before if after < end else after
            if not bool(requested[target_frame, side]) or not bool(observed[neighbor, side]):
                continue
            if not bool(finite[before, side] and finite[after, side]):
                continue
            error = torch.linalg.vector_norm(
                (pred[after, side] - pred[before, side])
                - (gt[after, side] - gt[before, side]),
                dim=-1,
            ).mean() * 1000.0
            boundary_pairs.append(float(error))
    for name, pairs in (("gap_w_mpjpe_mm", w_pairs), ("gap_wa_mpjpe_mm", wa_pairs)):
        denominator = sum(weight for _, weight in pairs)
        result[name] = (
            sum(value * weight for value, weight in pairs) / denominator
            if denominator
            else None
        )
        result[name.replace("mpjpe_mm", "valid_hand_frames")] = denominator
    for name, values in gap_macro_values.items():
        result[name] = sum(values) / len(values) if values else None
    result["boundary_pairs"] = len(boundary_pairs)
    result["boundary_velocity_error_mm"] = (
        sum(boundary_pairs) / len(boundary_pairs) if boundary_pairs else None
    )
    requested_count = result["requested_hand_frames"]
    result["prediction_coverage"] = (
        result["valid_hand_frames"] / requested_count if requested_count else None
    )
    return result


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {key: sum(int(row.get(key, 0) or 0) for row in rows) for key in COUNT_KEYS}
    for metric, weight_key in METRIC_WEIGHTS.items():
        pairs = [
            (float(row[metric]), int(row[weight_key]))
            for row in rows
            if row.get(metric) is not None
            and math.isfinite(float(row[metric]))
            and int(row.get(weight_key, 0) or 0) > 0
        ]
        denominator = sum(weight for _, weight in pairs)
        result[metric] = (
            sum(value * weight for value, weight in pairs) / denominator
            if denominator
            else None
        )
    requested = result["requested_hand_frames"]
    result["prediction_coverage"] = result["valid_hand_frames"] / requested if requested else None
    return result


SCOPES = (
    "primary_anchored",
    "all_targets",
    "common70_primary_anchored",
    "common70_all_targets",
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


def score_checkpoint(
    output: Path,
    selected: dict[str, Any],
    seeds: list[int],
    checkpoint: Path,
    config_info: dict[str, Any],
) -> dict[str, Any]:
    import torch

    from demo.common import load_pt
    from model.mano_endecoder import MANOEnDecoder

    endecoder = MANOEnDecoder(mano_assets_root=MANO_ASSETS).eval()
    per_seed: dict[str, Any] = {}
    regression_rows = {scope: [] for scope in SCOPES}
    interpolation_rows = {scope: [] for scope in SCOPES}
    per_sequence: dict[str, Any] = {}
    for seed in seeds:
        ddim_rows = {scope: [] for scope in SCOPES}
        seed_sequences = []
        for row in selected["sequences"]:
            seq = str(row["seq"])
            prediction_path = output / "predictions" / f"seed_{seed}" / f"seq_{seq}" / "predict_output.pt"
            if not prediction_path.is_file():
                raise FileNotFoundError(prediction_path)
            prediction = load_pt(prediction_path)
            sample = load_pt(output / "inputs" / f"seq_{seq}" / "sample.pt")
            gt = gt_joints_c0(row, endecoder)
            method_scores = {}
            for method in METHODS:
                params, valid, _target, observed = prediction_params(
                    prediction, sample, row, method
                )
                joints = params_to_joints(endecoder, params, valid)
                scores = {}
                for scope in SCOPES:
                    value = score_one(joints, gt, scope_mask(row, scope), observed, row)
                    scores[scope] = value
                    if method == "ddim":
                        ddim_rows[scope].append(value)
                    elif seed == seeds[0] and method == "regression":
                        regression_rows[scope].append(value)
                    elif seed == seeds[0] and method == "interpolation":
                        interpolation_rows[scope].append(value)
                method_scores[method] = scores
            seed_sequences.append({"seq": seq, "methods": method_scores})
        per_seed[str(seed)] = {
            "scopes": {scope: aggregate(ddim_rows[scope]) for scope in SCOPES},
            "per_sequence": seed_sequences,
        }
        if seed == seeds[0]:
            per_sequence = {row["seq"]: row for row in seed_sequences}
    method_scopes = {
        "regression": {scope: aggregate(regression_rows[scope]) for scope in SCOPES},
        "interpolation": {scope: aggregate(interpolation_rows[scope]) for scope in SCOPES},
    }
    ddim_summary = {}
    for scope in SCOPES:
        rows = [per_seed[str(seed)]["scopes"][scope] for seed in seeds]
        summary = dict(rows[0])
        for metric in (*METRIC_WEIGHTS, "prediction_coverage"):
            values = [float(row[metric]) for row in rows if row.get(metric) is not None]
            summary[metric] = statistics.fmean(values) if values else None
            summary[f"{metric}_seed_std"] = statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None
        ddim_summary[scope] = summary
    method_scopes["ddim"] = ddim_summary
    gap_length_population = {}
    for scope, label in LENGTH_SCOPES:
        segments = [
            segment
            for row in selected["sequences"]
            for segment in row["segments"]
            if segment["length_bin"] == scope
        ]
        gap_length_population[scope] = {
            "label": label,
            "gap_count": len(segments),
            "target_hand_frames": sum(int(segment["length"]) for segment in segments),
        }
    return {
        "schema": SCHEMA,
        "target_hands": selected_target_hands(selected),
        "checkpoint": str(checkpoint.resolve()),
        "config": config_info,
        "seeds": seeds,
        "selection": {
            key: selected[key]
            for key in (
                "selection_sha256",
                "common70_selection_sha256",
                "subset_sha256",
                "split",
                "sequence_count",
                "selected_segments",
                "selected_frames",
            )
        },
        "protocol": selected["protocol"],
        "aggregation": {
            "frame_weighted": "Each valid target hand-frame has equal weight; longer gaps contribute proportionally more.",
            "equal_gap_macro": "Score each contiguous target gap over its valid frames, then give every evaluable gap equal weight.",
        },
        "primary_scope": (
            "common70_primary_anchored"
            if selected["split"] == "common70"
            else "primary_anchored"
        ),
        "primary_metrics": ["mpjpe_abs_mm", "wrist_l2_mm"],
        "diagnostic_aligned_metrics": ["mpjpe_root_relative_mm", "pa_mpjpe_mm", "gap_w_mpjpe_mm", "gap_wa_mpjpe_mm"],
        "equal_gap_macro_metrics": [
            "gap_macro_mpjpe_abs_mm",
            "gap_macro_wrist_l2_mm",
            "gap_macro_mpjpe_root_relative_mm",
            "gap_macro_pa_mpjpe_mm",
            "gap_macro_w_mpjpe_mm",
            "gap_macro_wa_mpjpe_mm",
        ],
        "gap_length_population": gap_length_population,
        "methods": method_scopes,
        "ddim_seeds": per_seed,
        "first_seed_per_sequence": per_sequence,
    }


def render_markdown(result: dict[str, Any], steps: int) -> str:
    def show(value: Any) -> str:
        return "—" if value is None else f"{float(value):.3f}"

    observation_source = result.get("observation_source", "shared_yolo")
    input_label = "shared-YOLO" if observation_source == "shared_yolo" else "GT-bbox"
    target_label = "+".join(result.get("target_hands", ["right"]))
    lines = [
        f"# HOT3D-test {target_label} {input_label} off-image infill",
        "",
        f"Checkpoint: `{result['checkpoint']}`",
        "",
        f"Evaluation split: `{result['selection']['split']}`. Primary scope excludes only predeclared no-observation gaps; those remain in All and No-anchor coverage. Primary metrics are unaligned C0 errors.",
        "",
        f"| Method | Requested | Valid | Coverage | MPJPE mm ↓ | Wrist mm ↓ | Root-rel mm ↓ | PA mm ↓ | Boundary vel. mm ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sampling = result.get("ddim_sampling", {})
    if result.get("ddim_init") == "regression":
        ddim_label = (
            "Regression-initialized DDIM "
            f"(t={sampling.get('warm_start_actual_original_timestep')}, "
            f"{sampling.get('effective_denoise_steps')} steps)"
        )
    else:
        cfg_label = (
            f", CFG={result['guidance_scale']:g}"
            if result.get("guidance_enabled")
            else ""
        )
        ddim_label = f"Regression-clamped DDIM-{steps} (full noise{cfg_label})"
    labels = {
        "regression": "Regression",
        "interpolation": "Regression interpolation/hold",
        "ddim": ddim_label,
    }
    for method in METHODS:
        row = result["methods"][method][result["primary_scope"]]
        lines.append(
            f"| {labels[method]} | {row['requested_hand_frames']} | {row['valid_hand_frames']} | "
            f"{show(row['prediction_coverage'])} | {show(row['mpjpe_abs_mm'])} | "
            f"{show(row['wrist_l2_mm'])} | {show(row['mpjpe_root_relative_mm'])} | "
            f"{show(row['pa_mpjpe_mm'])} | {show(row['boundary_velocity_error_mm'])} |"
        )
    lines.extend([
        "",
        "DDIM is reported as the mean across fixed seeds; `*_seed_std` is stored in JSON. W/WA are diagnostic per-gap GT alignments and are not primary metrics.",
        "",
        "## Equal-gap macro metrics",
        "",
        "Every contiguous gap has equal weight, regardless of its length. W requires at least two valid frames; WA requires at least one.",
        "",
        "| Method | Valid/Requested gaps | C0 MPJPE mm ↓ | Wrist mm ↓ | Root-rel mm ↓ | PA mm ↓ | W mm ↓ | WA mm ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for method in METHODS:
        row = result["methods"][method][result["primary_scope"]]
        lines.append(
            f"| {labels[method]} | {row['valid_gaps']}/{row['requested_gaps']} | "
            f"{show(row['gap_macro_mpjpe_abs_mm'])} | "
            f"{show(row['gap_macro_wrist_l2_mm'])} | "
            f"{show(row['gap_macro_mpjpe_root_relative_mm'])} | "
            f"{show(row['gap_macro_pa_mpjpe_mm'])} | "
            f"{show(row['gap_macro_w_mpjpe_mm'])} | "
            f"{show(row['gap_macro_wa_mpjpe_mm'])} |"
        )
    lines.extend([
        "",
        "## Metrics by gap length",
        "",
        "| Gap length | Gaps | Method | Requested | Valid | Coverage | MPJPE mm ↓ | Wrist mm ↓ | Root-rel mm ↓ | PA mm ↓ | W mm ↓ | WA mm ↓ |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    population = result["gap_length_population"]
    for scope, length_label in LENGTH_SCOPES:
        for method in METHODS:
            row = result["methods"][method][scope]
            lines.append(
                f"| {length_label} | {population[scope]['gap_count']} | {labels[method]} | "
                f"{row['requested_hand_frames']} | {row['valid_hand_frames']} | "
                f"{show(row['prediction_coverage'])} | {show(row['mpjpe_abs_mm'])} | "
                f"{show(row['wrist_l2_mm'])} | {show(row['mpjpe_root_relative_mm'])} | "
                f"{show(row['pa_mpjpe_mm'])} | {show(row['gap_w_mpjpe_mm'])} | "
                f"{show(row['gap_wa_mpjpe_mm'])} |"
            )
    lines.extend([
        "",
        "## Coverage by evaluation scope",
        "",
        "| Scope | Targets | Regression coverage | Interpolation coverage | DDIM coverage |",
        "|---|---:|---:|---:|---:|",
    ])
    for scope in SCOPES:
        rows = result["methods"]
        lines.append(
            f"| {scope} | {rows['regression'][scope]['requested_hand_frames']} | "
            f"{show(rows['regression'][scope]['prediction_coverage'])} | "
            f"{show(rows['interpolation'][scope]['prediction_coverage'])} | "
            f"{show(rows['ddim'][scope]['prediction_coverage'])} |"
        )
    return "\n".join(lines) + "\n"


def checkpoint_output_tag(
    checkpoint: Path,
    config_info: dict[str, Any],
    selection_hash: str,
    steps: int,
    seeds: list[int],
    ddim_init: str,
    warm_start_timestep: int | None,
    observation_source: str,
    guidance_scale: float | None = None,
) -> str:
    run = Path(config_info["config_path"]).parent.name
    digest_payload = {
        "checkpoint": path_identity(checkpoint),
        "config": config_info,
        "selection": selection_hash,
        "steps": steps,
        "seeds": seeds,
        "ddim_init": ddim_init,
        "warm_start_timestep": warm_start_timestep,
        "inference_code": fair_inference_code_fingerprint()["digest"],
    }
    if guidance_scale is not None:
        digest_payload["guidance_scale_override"] = float(guidance_scale)
    digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True).encode()
    ).hexdigest()[:12]
    init_tag = (
        "noise"
        if ddim_init == "noise"
        else f"reginit_t{warm_start_timestep}"
    )
    protocol_tag = "fair" if observation_source == "shared_yolo" else "gtbbox"
    cfg_tag = (
        "" if guidance_scale is None else f"_cfg{guidance_tag(guidance_scale)}"
    )
    return (
        f"{run[:100]}__{checkpoint.stem[:60]}__{protocol_tag}_ddim{steps}{cfg_tag}_"
        f"{init_tag}__{digest}"
    )


def evaluate_checkpoint(
    args: argparse.Namespace,
    checkpoint: Path,
    selected: dict[str, Any],
    manifest_hash: str,
) -> dict[str, Any]:
    import torch

    from demo.common import instantiate_model
    from script.eval_metrics.diffusion_steps import configure_model_diffusion_steps

    config, config_info = checkpoint_config(checkpoint)
    if config_info["encode_type"] not in SUPPORTED_ENCODINGS:
        raise ValueError(f"Unsupported encoding: {config_info['encode_type']}")
    diffusion_module_cfg = config.model.pipeline
    guidance_enabled = bool(
        diffusion_module_cfg.args.get("use_cfg_sampler_for_gen", False)
    )
    checkpoint_guidance_scale = float(
        diffusion_module_cfg.model_cfg.diffusion.guidance_param
    )
    if args.guidance_scale is not None:
        if not guidance_enabled:
            raise ValueError(
                "--guidance-scale was provided, but this checkpoint disables "
                "use_cfg_sampler_for_gen"
            )
        diffusion_module_cfg.model_cfg.diffusion.guidance_param = float(
            args.guidance_scale
        )
    effective_guidance_scale = float(
        diffusion_module_cfg.model_cfg.diffusion.guidance_param
    )
    tag = checkpoint_output_tag(
        checkpoint,
        config_info,
        selected["subset_sha256"],
        args.steps,
        args.seeds,
        args.ddim_init,
        args.warm_start_timestep,
        selected.get("observation_source", "shared_yolo"),
        args.guidance_scale,
    )
    output = args.output_root / "runs" / tag
    sampling = (
        "full-noise"
        if args.ddim_init == "noise"
        else f"regression-init requested_t={args.warm_start_timestep}"
    )
    print(
        f"[fair-preflight] {checkpoint}\n  encoding={config_info['encode_type']} "
        f"split={selected['split']} clips={selected['sequence_count']} "
        f"gaps={selected['selected_segments']} "
        f"targets={selected['selected_frames']} sampling={sampling} "
        f"cfg={'on' if guidance_enabled else 'off'} "
        f"guidance={effective_guidance_scale:g} "
        f"shard={args.shard_index}/{args.shard_count}\n  output={output}",
        flush=True,
    )
    work_rows = [
        row
        for index, row in enumerate(selected["sequences"])
        if index % args.shard_count == args.shard_index
    ]
    for row in work_rows:
        source = output / "inputs" / f"seq_{row['seq']}"
        if not args.check_only:
            prepare_controlled_input(row, source, manifest_hash, force=args.force)
    if args.phase == "prepare" and not args.check_only:
        return {
            "checkpoint": str(checkpoint),
            "output": str(output),
            "status": "inputs_prepared",
        }
    pending: dict[str, list[int]] = {}
    pending_rows = selected["sequences"] if args.phase == "score" else work_rows
    for row in pending_rows:
        sample_path = output / "inputs" / f"seq_{row['seq']}" / "sample.pt"
        if args.check_only:
            pending[str(row["seq"])] = list(args.seeds)
            continue
        for seed in args.seeds:
            destination = output / "predictions" / f"seed_{seed}" / f"seq_{row['seq']}"
            identity = inference_identity(
                checkpoint,
                config_info,
                manifest_hash,
                sample_path,
                args.steps,
                seed,
                args.ddim_init,
                args.warm_start_timestep,
                args.guidance_scale,
            )
            current = False
            if not args.force and (destination / "predict_output.pt").is_file() and (destination / "inference_audit.json").is_file():
                try:
                    current = read_json(destination / "inference_audit.json") == identity
                except (OSError, json.JSONDecodeError):
                    current = False
            if not current:
                pending.setdefault(str(row["seq"]), []).append(seed)
    if args.check_only:
        print(f"[fair-preflight] inputs/config OK; {sum(map(len, pending.values()))} pending predictions", flush=True)
        return {"checkpoint": str(checkpoint), "output": str(output), "pending": pending}
    if args.phase in ("infer", "all") and pending:
        device = torch.device(args.device)
        model, incompatible = instantiate_model(config, checkpoint, device)
        check_checkpoint_keys(model, incompatible)
        configure_model_diffusion_steps(model, args.steps)
        atomic_json(output / "checkpoint_load.json", {**config_info, **incompatible})
        for row in work_rows:
            seq = str(row["seq"])
            seeds = pending.get(seq, [])
            if not seeds:
                continue
            destinations = {
                seed: output / "predictions" / f"seed_{seed}" / f"seq_{seq}"
                for seed in seeds
            }
            identities = {
                seed: inference_identity(
                    checkpoint,
                    config_info,
                    manifest_hash,
                    output / "inputs" / f"seq_{seq}" / "sample.pt",
                    args.steps,
                    seed,
                    args.ddim_init,
                    args.warm_start_timestep,
                    args.guidance_scale,
                )
                for seed in seeds
            }
            run_sequence_seeds(
                model,
                output / "inputs" / f"seq_{seq}" / "sample.pt",
                row,
                destinations,
                identities,
                device,
                args.steps,
                args.ddim_init,
                args.warm_start_timestep,
            )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elif args.phase == "score" and pending:
        raise RuntimeError("Missing/stale fair inference outputs; run --phase infer or all")
    if args.phase == "infer":
        return {"checkpoint": str(checkpoint), "output": str(output), "status": "inferred"}
    result = score_checkpoint(output, selected, args.seeds, checkpoint, config_info)
    result["diffusion_steps"] = args.steps
    result["ddim_init"] = args.ddim_init
    result["warm_start_timestep"] = args.warm_start_timestep
    result["guidance_enabled"] = guidance_enabled
    result["checkpoint_guidance_scale"] = checkpoint_guidance_scale
    result["guidance_scale"] = effective_guidance_scale
    result["guidance_scale_overridden"] = args.guidance_scale is not None
    first_prediction = (
        output
        / "predictions"
        / f"seed_{args.seeds[0]}"
        / f"seq_{selected['sequences'][0]['seq']}"
        / "predict_output.pt"
    )
    first_audit = torch.load(
        first_prediction,
        map_location="cpu",
        weights_only=False,
    )["audit"]
    result["ddim_sampling"] = {
        key: first_audit[key]
        for key in (
            "ddim_init_mode",
            "warm_start_requested_original_timestep",
            "warm_start_actual_original_timestep",
            "warm_start_active_index",
            "skipped_active_timesteps",
            "effective_denoise_steps",
            "ddim_eta",
        )
    }
    result["ddim_sampling"]["original_timesteps"] = ddim_original_timesteps(
        args.steps
    )
    result["manifest"] = str(args.manifest.resolve())
    result["manifest_sha256"] = manifest_hash
    result["observation_source"] = selected.get(
        "observation_source", "shared_yolo"
    )
    atomic_json(output / "metrics.json", result)
    (output / "metrics.md").write_text(render_markdown(result, args.steps), encoding="utf-8")
    print(f"[fair-score] {output / 'metrics.json'}", flush=True)
    return {"checkpoint": str(checkpoint), "output": str(output), "metrics": str(output / "metrics.json")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, action="append", default=[])
    parser.add_argument("--run-dir", type=Path, action="append", default=[])
    parser.add_argument("--hot3d-root", type=Path, default=DEFAULT_HOT3D_ROOT)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--filled-gt-root", type=Path)
    parser.add_argument("--frontend-root", type=Path, default=DEFAULT_FRONTEND)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--observation-source",
        choices=("shared_yolo", "gt_bbox"),
        default="shared_yolo",
        help=(
            "shared_yolo is the primary fair protocol; gt_bbox is a controlled "
            "detector-oracle ablation and still clears every off-image slot"
        ),
    )
    parser.add_argument(
        "--min-observation-run",
        type=int,
        default=1,
        help=(
            "Debounce shared-detector conditioning by removing per-hand observed "
            "runs shorter than this many consecutive frames (default: 1, disabled)"
        ),
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument(
        "--guidance-scale",
        type=float,
        help=(
            "Override model.pipeline.model_cfg.diffusion.guidance_param. "
            "CFG=1 is exactly the conditional branch; omitted preserves the "
            "checkpoint value."
        ),
    )
    parser.add_argument(
        "--ddim-init",
        choices=("noise", "regression"),
        default="noise",
        help=(
            "noise uses the historical full-noise missing initialization; "
            "regression starts from q(x_reg, t) and requires --warm-start-timestep"
        ),
    )
    parser.add_argument(
        "--warm-start-timestep",
        type=int,
        help="Requested original training timestep (0..999) for regression initialization",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234, 2345, 3456])
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--split", choices=("all_test", "common70"), default="all_test")
    parser.add_argument("--phase", choices=("prepare", "infer", "score", "all"), default="all")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-protocol", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0 or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--steps must be positive and --seeds must be unique")
    if args.guidance_scale is not None and (
        not math.isfinite(args.guidance_scale) or args.guidance_scale < 0
    ):
        parser.error("--guidance-scale must be finite and nonnegative")
    if args.ddim_init == "regression" and args.warm_start_timestep is None:
        parser.error("--ddim-init regression requires --warm-start-timestep")
    if args.ddim_init == "noise" and args.warm_start_timestep is not None:
        parser.error("--warm-start-timestep requires --ddim-init regression")
    if (
        args.warm_start_timestep is not None
        and not 0 <= args.warm_start_timestep <= 999
    ):
        parser.error("--warm-start-timestep must be in [0, 999]")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.min_observation_run <= 0:
        parser.error("--min-observation-run must be positive")
    if args.observation_source != "shared_yolo" and args.min_observation_run != 1:
        parser.error("--min-observation-run > 1 is only defined for shared_yolo")
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, --shard-count)")
    if args.phase in ("score", "all") and args.shard_count != 1:
        parser.error("--phase score/all requires --shard-count 1")
    if not args.ckpt and not args.run_dir and args.phase != "prepare":
        parser.error("Provide at least one --ckpt or --run-dir")
    if args.manifest is None:
        if args.observation_source == "shared_yolo":
            args.manifest = (
                DEFAULT_MANIFEST
                if args.min_observation_run == 1
                else DEFAULT_OUTPUT
                / "protocols"
                / f"hot3d_test_right_shared_yolo_offimage_v3_minrun{args.min_observation_run}.json"
            )
        else:
            args.manifest = DEFAULT_GT_BBOX_MANIFEST
    for key in ("hot3d_root", "reference", "frontend_root", "manifest", "output_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.filled_gt_root is not None:
        args.filled_gt_root = args.filled_gt_root.expanduser().resolve()
    return args


def main() -> None:
    args = parse_args()
    manifest = ensure_manifest(args)
    selected = selected_manifest(manifest, args.seq, args.limit, args.split)
    manifest_hash = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    if args.phase == "prepare" and not args.ckpt and not args.run_dir:
        print(
            f"[fair-protocol] {args.manifest}: {manifest['sequence_count']} test clips, "
            f"{manifest['target_sequence_count']} target clips, "
            f"{manifest['selected_segments']} gaps, {manifest['selected_frames']} hand-frames; "
            f"common70={manifest['common70_sequence_count']} clips/"
            f"{manifest['common70_selected_frames']} targets",
            flush=True,
        )
        return
    checkpoints = [path.expanduser().resolve() for path in args.ckpt]
    checkpoints.extend(latest_checkpoint(path.expanduser().resolve()) for path in args.run_dir)
    checkpoints = list(dict.fromkeys(checkpoints))
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    results = [
        evaluate_checkpoint(args, checkpoint, selected, manifest_hash)
        for checkpoint in checkpoints
    ]
    if not args.check_only:
        atomic_json(args.output_root / "last_batch.json", {"schema": SCHEMA, "results": results})


if __name__ == "__main__":
    main()
