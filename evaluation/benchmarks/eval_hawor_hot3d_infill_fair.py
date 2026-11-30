#!/usr/bin/env python3
"""Evaluate HaWoR's released infiller on the fair shared-YOLO HOT3D protocol.

This adapter intentionally shares only detector observations and cameras with
the checkpoint evaluation:

* targets, gaps, GT, and scopes come from the frozen fair-v3 manifest;
* HaWoR's image regressor receives the exact shared YOLO boxes on observed
  slots and RGB images, never GT boxes or GT hand-valid masks;
* all target boxes are removed before image-regressor inference;
* the released 120-frame HaWoR infiller consumes only HaWoR-regressed MANO;
* only frozen right-hand target frames are scored, with missing predictions
  retained in the coverage denominator.

HaWoR's infiller is a two-hand model.  Left-hand shared detections are therefore
retained as unscored context, matching the fair-v3 protocol.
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
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (  # noqa: E402
    MANIFEST_SCHEMA,
    SUPPORTED_MANIFEST_SCHEMAS,
    MANO_ASSETS,
    METRIC_WEIGHTS,
    SCOPES,
    aggregate,
    atomic_json,
    atomic_torch_save,
    gt_joints_c0,
    path_identity,
    read_json,
    row_observed_mask,
    row_target_mask,
    score_one,
    selected_manifest,
    sha256,
)
from script.eval_metrics.h5_sample import (  # noqa: E402
    load_eval_sample,
    override_bbox_from_sample,
    prepare_image_paths,
)
from script.eval_metrics.hawor_hot3d_sample import (  # noqa: E402
    HAND_TO_INDEX,
    fill_prediction_tensors,
    load_hawor_model,
    run_hand_chunks,
)
from script.eval_metrics.probe_hot3d_invisible_masks import RawManoRuntime  # noqa: E402
from script.eval_metrics.rgb_overlay import (  # noqa: E402
    configure_rgb_overlay,
    sequence_overlay_signature,
)
from script.eval_metrics.run_hawor_infiller_anchored import seed_first_frame  # noqa: E402
from script.eval_metrics.run_hawor_infiller_from_base import (  # noqa: E402
    camera_to_world_parameters,
    select_max_coverage_window,
)


SCHEMA = "hawor_hot3d_test_right_shared_yolo_fair_infill_v1"
BASE_SCHEMA = f"{SCHEMA}_image_regressor"
PREDICTION_SCHEMA = f"{SCHEMA}_prediction"
DEFAULT_MANIFEST = Path(
    "/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill/protocols/"
    "hot3d_test_right_shared_yolo_offimage_v3.json"
)
DEFAULT_OUTPUT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill/"
    "hawor_shared_yolo_v1"
)
DEFAULT_HAWOR_ROOT = Path("/inspire/hdd/project/robot-dna/ky26130/HaWoR")
DEFAULT_IMAGE_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed"
)
DEFAULT_RGB_OVERLAY = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/rgb_repairs"
)


def code_fingerprint() -> str:
    paths = (
        Path(__file__).resolve(),
        ROOT / "script/eval_metrics/hawor_hot3d_sample.py",
        ROOT / "script/eval_metrics/run_hawor_infiller_from_base.py",
        ROOT / "script/eval_metrics/eval_hot3d_ckpt_infill_fair.py",
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path).encode())
        digest.update(sha256(path).encode())
    return digest.hexdigest()


def cache_is_current(path: Path, audit_path: Path, identity: dict[str, Any]) -> bool:
    if not path.is_file() or not audit_path.is_file():
        return False
    try:
        return read_json(audit_path) == identity
    except (OSError, json.JSONDecodeError):
        return False


def assert_manifest_row(row: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate frozen support against the selected frontend artifacts."""
    target = row_target_mask(row)
    observed = row_observed_mask(row)
    frontend = torch.load(
        Path(row["frontend"]), map_location="cpu", weights_only=False
    )
    bbox_mask = torch.as_tensor(frontend["has_bbx_mask"]).bool()[: int(row["length"])]
    crop_mask = torch.as_tensor(frontend["has_f_imgseq_mask"]).bool()[
        : int(row["length"])
    ]
    if not torch.equal(bbox_mask, crop_mask):
        mismatch = int((bbox_mask != crop_mask).sum())
        raise RuntimeError(
            f"seq_{row['seq']} shared bbox/crop support differs at {mismatch} slots"
        )
    raw_support = bbox_mask & crop_mask
    observation_source = row.get("observation_source", "shared_yolo")
    if observation_source == "shared_yolo":
        expected = raw_support & ~target
        if not torch.equal(observed, expected):
            raise RuntimeError(f"seq_{row['seq']} observation support drift")
    elif observation_source == "gt_bbox":
        # GT-bbox manifests additionally remove all GT-frustum off-image slots
        # for the unscored left-hand context, so observed may be a strict
        # subset of the cached GT frontend support.
        if bool((observed & ~raw_support).any()):
            raise RuntimeError(f"seq_{row['seq']} GT-bbox support drift")
    else:
        raise ValueError(f"Unsupported observation source: {observation_source}")
    if bool((observed & target).any()):
        raise RuntimeError(f"seq_{row['seq']} target observation leaked")
    return target, observed


def base_paths(output_root: Path, seq: str) -> tuple[Path, Path]:
    root = output_root / "frontend" / f"seq_{seq}"
    return root / "hawor_base_prediction.pt", root / "audit.json"


def prediction_paths(output_root: Path, seq: str) -> tuple[Path, Path]:
    root = output_root / "predictions" / f"seq_{seq}"
    return root / "predict_output.pt", root / "audit.json"


def base_identity(
    args: argparse.Namespace,
    row: dict[str, Any],
    manifest_hash: str,
    fingerprint: str,
) -> dict[str, Any]:
    return {
        "schema": BASE_SCHEMA,
        "seq": str(row["seq"]),
        "manifest_sha256": manifest_hash,
        "target_mask_sha256": row["target_mask_sha256"],
        "observed_mask_sha256": row["observed_mask_sha256"],
        "source_h5": path_identity(Path(row["source_h5"])),
        "bbox_overlay": {**path_identity(Path(row["bbox_overlay"])), "sha256": sha256(Path(row["bbox_overlay"]))},
        "shared_frontend": {**path_identity(Path(row["frontend"])), "sha256": sha256(Path(row["frontend"]))},
        "checkpoint": path_identity(args.checkpoint),
        "min_chunk_len": args.min_chunk_len,
        "rgb_overlay_signature": (
            sequence_overlay_signature("hot3d", "test", str(row["seq"]))
            if row.get("dataset", "hot3d") == "hot3d"
            else None
        ),
        "code_fingerprint": fingerprint,
    }


def prediction_identity(
    args: argparse.Namespace,
    row: dict[str, Any],
    manifest_hash: str,
    fingerprint: str,
    base_path: Path,
) -> dict[str, Any]:
    return {
        "schema": PREDICTION_SCHEMA,
        "seq": str(row["seq"]),
        "manifest_sha256": manifest_hash,
        "target_mask_sha256": row["target_mask_sha256"],
        "observed_mask_sha256": row["observed_mask_sha256"],
        "base_prediction": {**path_identity(base_path), "sha256": sha256(base_path)},
        "infiller_weight": path_identity(args.weight),
        "window_policy": "released_120_maximum_observed_coverage",
        "code_fingerprint": fingerprint,
    }


def run_frontend(
    args: argparse.Namespace,
    selected: dict[str, Any],
    manifest_hash: str,
    fingerprint: str,
) -> None:
    rows = [
        row
        for index, row in enumerate(selected["sequences"])
        if index % args.shard_count == args.shard_index
    ]
    pending = []
    for row in rows:
        path, audit = base_paths(args.output_root, str(row["seq"]))
        identity = base_identity(args, row, manifest_hash, fingerprint)
        if args.force or not cache_is_current(path, audit, identity):
            pending.append((row, path, audit, identity))
    if not pending:
        print(f"[hawor-shared-frontend] shard {args.shard_index}: all current", flush=True)
        return

    device = torch.device(args.device)
    model = load_hawor_model(args.checkpoint, args.hawor_root, device)
    from model.mano_endecoder import MANOEnDecoder

    endecoder = MANOEnDecoder(mano_assets_root=MANO_ASSETS).to(device).eval()
    for item_index, (row, path, audit, identity) in enumerate(pending, 1):
        seq = str(row["seq"])
        _target, observed = assert_manifest_row(row)
        sample = load_eval_sample(Path(row["source_h5"]))
        sample = override_bbox_from_sample(sample, Path(row["bbox_overlay"]))
        prepare_image_paths(sample, args.image_root, None, length=int(row["length"]))
        from script.eval_metrics.shared_detector_frontend import image_signature

        resolved_paths = [
            Path(str(value))
            for value in sample["meta"]["img_paths"][: int(row["length"])]
        ]
        current_image_signature = image_signature(resolved_paths)
        detector_manifest = read_json(Path(row["frontend"]).parent / "manifest.json")
        if current_image_signature != detector_manifest.get("image_signature"):
            raise RuntimeError(
                f"seq_{seq} RGB input differs from the shared detector cache: "
                f"{current_image_signature} != {detector_manifest.get('image_signature')}"
            )
        boxes = torch.as_tensor(sample["bbx_xys"]).float()[: int(row["length"])]
        # The explicit mask, rather than packaged GT validity, is the complete
        # inference eligibility rule.  Target detections are not passed through.
        boxes = boxes.clone()
        boxes[~observed] = 0.0
        per_hand: dict[str, dict[str, torch.Tensor]] = {}
        stats: dict[str, Any] = {}
        for hand in ("left", "right"):
            prediction, hand_stats = run_hand_chunks(
                model=model,
                endecoder=endecoder,
                sample=sample,
                image_root=args.image_root,
                bbx_xys=boxes,
                hand_valid=observed,
                hand=hand,
                hand_idx=HAND_TO_INDEX[hand],
                device=device,
                min_chunk_len=args.min_chunk_len,
            )
            per_hand[hand] = prediction
            stats[hand] = hand_stats
        dummy_gt = {
            "joints": torch.zeros(int(row["length"]), 2, 21, 3, dtype=torch.float32)
        }
        values, valid = fill_prediction_tensors(
            gt_geom=dummy_gt,
            length=int(row["length"]),
            hands=["left", "right"],
            per_hand_predictions=per_hand,
        )
        if bool((valid & ~observed).any()):
            raise RuntimeError(f"seq_{seq} HaWoR regressor emitted a hidden slot")
        payload = {
            "schema": BASE_SCHEMA,
            "pred_mano_params_c": {
                "global_orient": values["global_orient"],
                "hand_pose": values["hand_pose"],
                "betas": values["betas"],
                "transl": values["transl"],
            },
            "valid": valid,
            "observed_mask": observed,
            "per_hand_stats": stats,
            "source": (
                "shared YOLO boxes + RGB; HaWoR released image regressor"
                if row.get("observation_source", "shared_yolo") == "shared_yolo"
                else "GT boxes on GT-frustum visible frames + RGB; HaWoR released image regressor"
            ),
            "hand": "both (right target, left unscored infiller context)",
        }
        atomic_torch_save(path, payload)
        atomic_json(audit, identity)
        print(
            f"[hawor-shared-frontend {item_index}/{len(pending)}] seq_{seq}: "
            f"observed={int(observed.sum())} regressed={int(valid.sum())}",
            flush=True,
        )
    del model, endecoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_infiller(args: argparse.Namespace):
    # HaWoR resolves its bundled MANO data relative to the current directory.
    os.chdir(args.hawor_root)
    root = str(args.hawor_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from infiller.lib.model.network import TransformerModel

    model = TransformerModel(
        seq_len=120,
        input_dim=218,
        d_model=384,
        nhead=8,
        d_hid=2048,
        nlayers=8,
        dropout=0.05,
        out_dim=218,
        masked_attention_stage=True,
    ).to(torch.device(args.device))
    checkpoint = torch.load(args.weight, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint["transformer_encoder_state_dict"])
    model.eval()
    return model


def world_points_to_c0(points: torch.Tensor, sample: dict[str, Any]) -> torch.Tensor:
    key = "T_w2c_raw" if "T_w2c_raw" in sample else "T_w2c"
    transform = torch.as_tensor(sample[key]).float()[0]
    return torch.einsum("ij,...j->...i", transform[:3, :3], points) + transform[:3, 3]


def geometry_from_world_parameters(
    runtime: RawManoRuntime,
    parameters: dict[str, np.ndarray],
    valid: np.ndarray,
    sample: dict[str, Any],
) -> torch.Tensor:
    """Decode all direct observations to canonical MANO21 in camera-0."""
    length = valid.shape[1]
    output = torch.full((length, 2, 21, 3), float("nan"), dtype=torch.float32)
    for side_index, side in enumerate(("left", "right")):
        joints, verts = runtime.geometry(
            side,
            torch.from_numpy(parameters["rot"][side_index]).float(),
            torch.from_numpy(parameters["hand_pose"][side_index]).float(),
            torch.from_numpy(parameters["betas"][side_index]).float(),
            corrected_left=side == "left",
        )
        translation = torch.from_numpy(parameters["trans"][side_index]).float()
        canonical = canonicalize_mano21_joints(
            joints + translation[:, None], verts + translation[:, None]
        )
        canonical = world_points_to_c0(canonical, sample)
        side_valid = torch.from_numpy(valid[side_index]).bool()
        output[side_valid, side_index] = canonical[side_valid]
    return output


def run_infiller(
    args: argparse.Namespace,
    selected: dict[str, Any],
    manifest_hash: str,
    fingerprint: str,
) -> None:
    rows = [
        row
        for index, row in enumerate(selected["sequences"])
        if index % args.shard_count == args.shard_index
    ]
    pending = []
    for row in rows:
        seq = str(row["seq"])
        base_path, _base_audit = base_paths(args.output_root, seq)
        if not base_path.is_file():
            raise FileNotFoundError(
                f"Missing HaWoR frontend cache for seq_{seq}: {base_path}"
            )
        path, audit = prediction_paths(args.output_root, seq)
        identity = prediction_identity(
            args, row, manifest_hash, fingerprint, base_path
        )
        if args.force or not cache_is_current(path, audit, identity):
            pending.append((row, base_path, path, audit, identity))
    if not pending:
        print(f"[hawor-shared-infill] shard {args.shard_index}: all current", flush=True)
        return

    # Imports below intentionally happen after changing to HaWoR's root.
    model = load_infiller(args)
    from hawor.utils.rotation import angle_axis_to_rotation_matrix
    from lib.eval_utils.custom_utils import cam2world_convert
    from lib.eval_utils.filling_utils import filling_postprocess, filling_preprocess

    device = torch.device(args.device)
    runtime = RawManoRuntime(MANO_ASSETS)
    with torch.inference_mode():
        for item_index, (row, base_path, path, audit, identity) in enumerate(
            pending, 1
        ):
            seq = str(row["seq"])
            target, observed = assert_manifest_row(row)
            sample = load_eval_sample(Path(row["source_h5"]))
            base = torch.load(base_path, map_location="cpu", weights_only=False)
            base_observed = torch.as_tensor(base["observed_mask"]).bool()
            if not torch.equal(base_observed, observed):
                raise RuntimeError(f"seq_{seq} cached observation mask drift")
            parameters, valid = camera_to_world_parameters(
                sample,
                base,
                angle_axis_to_rotation_matrix=angle_axis_to_rotation_matrix,
                cam2world_convert=cam2world_convert,
            )
            if bool((torch.from_numpy(valid.T) & ~observed).any()):
                raise RuntimeError(f"seq_{seq} cached frontend used a hidden slot")
            pred_joints_c0 = geometry_from_world_parameters(
                runtime, parameters, valid, sample
            )
            skipped: list[dict[str, Any]] = []
            windows: list[dict[str, Any]] = []
            length = int(row["length"])
            for segment in row["segments"]:
                start = int(segment["start"])
                end = int(segment["end_exclusive"])
                side_index = int(segment["side_index"])
                segment_valid = valid.copy()
                segment_valid[side_index, start:end] = False
                selected_window, metadata = select_max_coverage_window(
                    segment_valid,
                    start=start,
                    end=end,
                    side_index=side_index,
                    max_len=120,
                )
                if selected_window is None:
                    skipped.append(
                        {
                            "start": start,
                            "end_exclusive": end,
                            "side_index": side_index,
                            "target_frames": end - start,
                            **metadata,
                        }
                    )
                    continue
                window_start, window_end = selected_window
                seq_valid = segment_valid[:, window_start:window_end].copy()
                filling_seq = {
                    key: value[:, window_start:window_end].copy()
                    for key, value in parameters.items()
                }
                seed_first_frame(filling_seq, seq_valid)
                filling_seq["valid"] = seq_valid
                filling_input, transform = filling_preprocess(filling_seq)
                original_length = len(filling_input)
                filling_tensor = (
                    torch.from_numpy(filling_input).float().unsqueeze(1).to(device)
                )
                if original_length < 120:
                    pad = 120 - original_length
                    filling_tensor = torch.cat(
                        (filling_tensor, filling_tensor[-1:].repeat(pad, 1, 1)),
                        dim=0,
                    )
                    valid_padding = np.concatenate(
                        (seq_valid, np.ones((2, pad), dtype=bool)), axis=1
                    )
                else:
                    valid_padding = seq_valid
                common_valid = torch.from_numpy(valid_padding.all(axis=0)).to(device)
                data_mask = torch.zeros(
                    (120, 1, 1), dtype=filling_tensor.dtype, device=device
                )
                data_mask[common_valid, 0, 0] = 1
                attention_mask = (~common_valid[None, None, None, :]).expand(
                    1, 1, 120, 120
                )
                output = model(
                    filling_tensor,
                    torch.zeros((120, 120), dtype=torch.bool, device=device),
                    data_mask,
                    attention_mask,
                )
                output = (
                    output.permute(1, 0, 2)
                    .reshape(120, 2, -1)
                    .cpu()[:original_length]
                )
                filled = filling_postprocess(output, transform)
                local_start = start - window_start
                local_end = end - window_start
                side = ("left", "right")[side_index]
                joints, verts = runtime.geometry(
                    side,
                    torch.from_numpy(
                        filled["rot"][side_index, local_start:local_end]
                    ).float(),
                    torch.from_numpy(
                        filled["hand_pose"][side_index, local_start:local_end]
                    ).float(),
                    torch.from_numpy(
                        filled["betas"][side_index, local_start:local_end]
                    ).float(),
                    corrected_left=side == "left",
                )
                translation = torch.from_numpy(
                    filled["trans"][side_index, local_start:local_end]
                ).float()
                canonical = canonicalize_mano21_joints(
                    joints + translation[:, None], verts + translation[:, None]
                )
                pred_joints_c0[start:end, side_index] = world_points_to_c0(
                    canonical, sample
                )
                windows.append(
                    {
                        "start": start,
                        "end_exclusive": end,
                        "side_index": side_index,
                        "target_frames": end - start,
                        "window_start": window_start,
                        "window_end_exclusive": window_end,
                        **metadata,
                    }
                )

            finite = torch.isfinite(pred_joints_c0).reshape(length, 2, -1).all(-1)
            payload = {
                "schema": PREDICTION_SCHEMA,
                "pred_joints_c0": pred_joints_c0,
                "valid": finite,
                "observed_mask": observed,
                "target_mask": target,
                "segment_windows": windows,
                "skipped_segments": skipped,
                "protocol": (
                    f"{row.get('observation_source', 'shared_yolo')} -> HaWoR RGB "
                    "regressor -> released 120-frame two-hand infiller; manifest targets"
                ),
            }
            atomic_torch_save(path, payload)
            atomic_json(audit, identity)
            print(
                f"[hawor-shared-infill {item_index}/{len(pending)}] seq_{seq}: "
                f"gaps={len(windows)} skipped={len(skipped)} "
                f"target_valid={int((finite & target).sum())}/{int(target.sum())}",
                flush=True,
            )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def score(args: argparse.Namespace, selected: dict[str, Any], manifest_hash: str) -> dict[str, Any]:
    from model.mano_endecoder import MANOEnDecoder

    endecoder = MANOEnDecoder(mano_assets_root=MANO_ASSETS).eval()
    scope_rows: dict[str, list[dict[str, Any]]] = {scope: [] for scope in SCOPES}
    per_sequence: list[dict[str, Any]] = []
    total_skipped = 0
    for row in selected["sequences"]:
        seq = str(row["seq"])
        path, _audit = prediction_paths(args.output_root, seq)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing completed HaWoR infill output for seq_{seq}: {path}"
            )
        prediction = torch.load(path, map_location="cpu", weights_only=False)
        if prediction.get("schema") != PREDICTION_SCHEMA:
            raise ValueError(f"Unsupported prediction schema in {path}")
        pred = torch.as_tensor(prediction["pred_joints_c0"]).float()
        observed = row_observed_mask(row)
        if not torch.equal(torch.as_tensor(prediction["observed_mask"]).bool(), observed):
            raise RuntimeError(f"seq_{seq} prediction observation support drift")
        gt = gt_joints_c0(row, endecoder)
        scores = {}
        for scope in SCOPES:
            from script.eval_metrics.eval_hot3d_ckpt_infill_fair import scope_mask

            value = score_one(pred, gt, scope_mask(row, scope), observed, row)
            scores[scope] = value
            scope_rows[scope].append(value)
        skipped = list(prediction.get("skipped_segments", []))
        total_skipped += len(skipped)
        per_sequence.append(
            {
                "seq": seq,
                "scopes": scores,
                "completed_segments": len(prediction.get("segment_windows", [])),
                "skipped_segments": skipped,
            }
        )

    scopes = {scope: aggregate(rows) for scope, rows in scope_rows.items()}
    primary_scope = (
        "common70_primary_anchored"
        if selected["split"] == "common70"
        else "primary_anchored"
    )
    result = {
        "schema": SCHEMA,
        "dataset": selected.get("dataset", "hot3d"),
        "target_hands": sorted(
            {
                ("left", "right")[int(segment["side_index"])]
                for row in selected["sequences"]
                for segment in row["segments"]
            }
        ),
        "manifest": str(args.manifest),
        "manifest_sha256": manifest_hash,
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
        "method": "HaWoR released image regressor + released infiller",
        "observation_source": selected.get("observation_source", "shared_yolo"),
        "shared_detector": (
            "frozen shared YOLO detector observations"
            if selected.get("observation_source", "shared_yolo") == "shared_yolo"
            else None
        ),
        "checkpoint": str(args.checkpoint),
        "infiller_weight": str(args.weight),
        "min_chunk_len": args.min_chunk_len,
        "primary_scope": primary_scope,
        "primary_metrics": ["mpjpe_abs_mm", "wrist_l2_mm"],
        "diagnostic_aligned_metrics": [
            "mpjpe_root_relative_mm",
            "pa_mpjpe_mm",
            "gap_w_mpjpe_mm",
            "gap_wa_mpjpe_mm",
        ],
        "completed_segments": selected["selected_segments"] - total_skipped,
        "skipped_segments": total_skipped,
        "scopes": scopes,
        "per_sequence": per_sequence,
    }
    return result


def score_legacy_gt_bbox_predictions(
    args: argparse.Namespace,
    selected: dict[str, Any],
    manifest_hash: str,
) -> dict[str, Any]:
    """Rescore the existing official GT-bbox HaWoR run on frozen all-test gaps."""
    from model.mano_endecoder import MANOEnDecoder

    if selected.get("observation_source") != "gt_bbox":
        raise ValueError("Legacy GT-bbox predictions require a gt_bbox manifest")
    endecoder = MANOEnDecoder(mano_assets_root=MANO_ASSETS).eval()
    scope_rows: dict[str, list[dict[str, Any]]] = {scope: [] for scope in SCOPES}
    per_sequence: list[dict[str, Any]] = []
    completed_segments = 0
    skipped_segments = 0
    for row in selected["sequences"]:
        seq = str(row["seq"])
        path = (
            args.legacy_prediction_root
            / "hot3d/test"
            / f"seq_{seq}"
            / "predictions/hawor_infiller_extended/predict_output.pt"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        prediction = torch.load(path, map_location="cpu", weights_only=False)
        pred_world = torch.as_tensor(prediction["pred_joints_w"]).float()[
            : int(row["length"])
        ]
        sample = load_eval_sample(Path(row["source_h5"]))
        pred = world_points_to_c0(pred_world, sample)
        observed = row_observed_mask(row)
        gt = gt_joints_c0(row, endecoder)
        scores = {}
        finite = torch.isfinite(pred).reshape(int(row["length"]), 2, -1).all(-1)
        for scope in SCOPES:
            from script.eval_metrics.eval_hot3d_ckpt_infill_fair import scope_mask

            value = score_one(pred, gt, scope_mask(row, scope), observed, row)
            scores[scope] = value
            scope_rows[scope].append(value)
        sequence_completed = 0
        sequence_skipped = 0
        for segment in row["segments"]:
            start = int(segment["start"])
            end = int(segment["end_exclusive"])
            side = int(segment["side_index"])
            if bool(finite[start:end, side].all()):
                sequence_completed += 1
            else:
                sequence_skipped += 1
        completed_segments += sequence_completed
        skipped_segments += sequence_skipped
        per_sequence.append(
            {
                "seq": seq,
                "scopes": scores,
                "completed_segments": sequence_completed,
                "skipped_segments": sequence_skipped,
                "source_prediction": str(path),
            }
        )

    primary_scope = (
        "common70_primary_anchored"
        if selected["split"] == "common70"
        else "primary_anchored"
    )
    return {
        "schema": f"{SCHEMA}_legacy_gt_bbox_rescore",
        "manifest": str(args.manifest),
        "manifest_sha256": manifest_hash,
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
        "method": "HaWoR released image regressor + released infiller",
        "observation_source": "gt_bbox",
        "legacy_prediction_root": str(args.legacy_prediction_root),
        "frontend_cache_protocol": (
            "canonical GT bbox on GT-frustum visible frames; HaWoR RGB "
            "regressor contiguous chunks with legacy min_chunk_len=16"
        ),
        "min_chunk_len": 16,
        "checkpoint": str(args.checkpoint),
        "infiller_weight": str(args.weight),
        "primary_scope": primary_scope,
        "primary_metrics": ["mpjpe_abs_mm", "wrist_l2_mm"],
        "diagnostic_aligned_metrics": [
            "mpjpe_root_relative_mm",
            "pa_mpjpe_mm",
            "gap_w_mpjpe_mm",
            "gap_wa_mpjpe_mm",
        ],
        "completed_segments": completed_segments,
        "skipped_segments": skipped_segments,
        "scopes": {scope: aggregate(rows) for scope, rows in scope_rows.items()},
        "per_sequence": per_sequence,
    }


def render_markdown(result: dict[str, Any]) -> str:
    def show(value: Any) -> str:
        return "—" if value is None else f"{float(value):.3f}"

    primary = result["scopes"][result["primary_scope"]]
    observation_source = result.get("observation_source", "shared_yolo")
    input_label = "shared-YOLO" if observation_source == "shared_yolo" else "GT-bbox"
    target_label = "+".join(result.get("target_hands", ["right"]))
    dataset = str(result.get("dataset", "hot3d")).upper()
    lines = [
        f"# {dataset} HaWoR {target_label} {input_label} off-image infill",
        "",
        "The frozen all-test target/gap/GT support is identical to the checkpoint evaluation. HaWoR uses its own RGB regressor and released 120-frame two-hand infiller.",
        "",
        f"Split: `{result['selection']['split']}`; completed/skipped gaps: "
        f"{result['completed_segments']}/{result['skipped_segments']}.",
        "",
        "| Requested | Valid | Coverage | MPJPE mm ↓ | Wrist mm ↓ | Root-rel mm ↓ | PA mm ↓ | Gap W mm ↓ | Gap WA mm ↓ | Boundary vel. mm ↓ |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {primary['requested_hand_frames']} | {primary['valid_hand_frames']} | "
        f"{show(primary['prediction_coverage'])} | {show(primary['mpjpe_abs_mm'])} | "
        f"{show(primary['wrist_l2_mm'])} | {show(primary['mpjpe_root_relative_mm'])} | "
        f"{show(primary['pa_mpjpe_mm'])} | {show(primary['gap_w_mpjpe_mm'])} | "
        f"{show(primary['gap_wa_mpjpe_mm'])} | {show(primary['boundary_velocity_error_mm'])} |",
        "",
        "W/WA are diagnostic per-gap GT alignments. Missing/unsupported outputs remain in the requested-frame denominator and reduce coverage.",
        "",
        "| Scope | Requested | Valid | Coverage | MPJPE | W | WA |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scope in SCOPES:
        row = result["scopes"][scope]
        lines.append(
            f"| {scope} | {row['requested_hand_frames']} | {row['valid_hand_frames']} | "
            f"{show(row['prediction_coverage'])} | {show(row['mpjpe_abs_mm'])} | "
            f"{show(row['gap_w_mpjpe_mm'])} | {show(row['gap_wa_mpjpe_mm'])} |"
        )
    return "\n".join(lines) + "\n"


def metrics_stem(selected: dict[str, Any], full_manifest: dict[str, Any]) -> str:
    expected_sequences = (
        int(full_manifest["common70_target_sequence_count"])
        if selected["split"] == "common70"
        else int(full_manifest["target_sequence_count"])
    )
    expected_frames = (
        int(full_manifest["common70_selected_frames"])
        if selected["split"] == "common70"
        else int(full_manifest["selected_frames"])
    )
    if (
        selected["sequence_count"] == expected_sequences
        and selected["selected_frames"] == expected_frames
    ):
        return "metrics" if selected["split"] == "all_test" else "metrics_common70"
    return f"metrics_{selected['split']}_{selected['subset_sha256'][:12]}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--rgb-overlay-root", type=Path, default=DEFAULT_RGB_OVERLAY)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weight", type=Path)
    parser.add_argument(
        "--legacy-prediction-root",
        type=Path,
        help=(
            "Rescore an existing hawor_infiller_extended GT-bbox run on the "
            "selected frozen manifest; valid only with --phase score"
        ),
    )
    parser.add_argument(
        "--phase", choices=("frontend", "infill", "score", "all"), default="all"
    )
    parser.add_argument("--split", choices=("all_test", "common70"), default="all_test")
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--min-chunk-len",
        type=int,
        default=1,
        help="1 preserves every shared detection; larger values reduce condition coverage.",
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for key in (
        "manifest",
        "output_root",
        "hawor_root",
        "image_root",
        "rgb_overlay_root",
    ):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else args.hawor_root / "weights/hawor/checkpoints/hawor.ckpt"
    )
    args.weight = (
        args.weight.expanduser().resolve()
        if args.weight is not None
        else args.hawor_root / "weights/hawor/checkpoints/infiller.pt"
    )
    if args.legacy_prediction_root is not None:
        args.legacy_prediction_root = args.legacy_prediction_root.expanduser().resolve()
        if args.phase != "score":
            parser.error("--legacy-prediction-root requires --phase score")
    if args.min_chunk_len <= 0:
        parser.error("--min-chunk-len must be positive")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, shard-count)")
    if args.phase in ("score", "all") and args.shard_count != 1:
        parser.error("score/all require --shard-count 1; shard frontend/infill separately")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    return args


def main() -> None:
    args = parse_args()
    configure_rgb_overlay(args.rgb_overlay_root)
    for path in (args.manifest, args.checkpoint, args.weight):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = read_json(args.manifest)
    if manifest.get("schema") not in SUPPORTED_MANIFEST_SCHEMAS:
        raise ValueError(f"Unsupported manifest schema: {manifest.get('schema')}")
    selected = selected_manifest(manifest, args.seq, args.limit, args.split)
    manifest_hash = sha256(args.manifest)
    fingerprint = code_fingerprint()
    print(
        f"[hawor-shared-preflight] split={selected['split']} "
        f"clips={selected['sequence_count']} gaps={selected['selected_segments']} "
        f"targets={selected['selected_frames']} phase={args.phase}",
        flush=True,
    )
    if args.legacy_prediction_root is not None:
        result = score_legacy_gt_bbox_predictions(args, selected, manifest_hash)
        stem = metrics_stem(selected, manifest)
        json_path = args.output_root / f"{stem}.json"
        md_path = args.output_root / f"{stem}.md"
        atomic_json(json_path, result)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(result), encoding="utf-8")
        primary = result["scopes"][result["primary_scope"]]
        print(
            f"[hawor-gtbbox-rescore] {json_path}\n"
            f"  MPJPE={primary['mpjpe_abs_mm']} W={primary['gap_w_mpjpe_mm']} "
            f"WA={primary['gap_wa_mpjpe_mm']} coverage={primary['prediction_coverage']}",
            flush=True,
        )
        return
    if args.phase in ("frontend", "all"):
        run_frontend(args, selected, manifest_hash, fingerprint)
    if args.phase in ("infill", "all"):
        run_infiller(args, selected, manifest_hash, fingerprint)
    if args.phase in ("score", "all"):
        result = score(args, selected, manifest_hash)
        stem = metrics_stem(selected, manifest)
        json_path = args.output_root / f"{stem}.json"
        md_path = args.output_root / f"{stem}.md"
        atomic_json(json_path, result)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(result), encoding="utf-8")
        primary = result["scopes"][result["primary_scope"]]
        print(
            f"[hawor-shared-score] {json_path}\n"
            f"  MPJPE={primary['mpjpe_abs_mm']} W={primary['gap_w_mpjpe_mm']} "
            f"WA={primary['gap_wa_mpjpe_mm']} coverage={primary['prediction_coverage']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
