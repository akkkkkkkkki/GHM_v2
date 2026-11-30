#!/usr/bin/env python3
"""Score Ours on HaWoR-supported and HaWoR-unsupported HOT3D target frames.

This report separates conditional accuracy from coverage.  The common-valid
subset is frozen from HaWoR's finite prediction mask, while the complementary
subset contains target frames for which HaWoR emitted no prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (  # noqa: E402
    MANO_ASSETS,
    METHODS,
    METRIC_WEIGHTS,
    aggregate,
    atomic_json,
    params_to_joints,
    prediction_params,
    read_json,
    row_observed_mask,
    scope_mask,
    score_one,
    selected_manifest,
)


SCHEMA = "hot3d_test_right_hawor_matched_support_v1"
COUNT_AND_METRIC_KEYS = (
    "requested_hand_frames",
    "valid_hand_frames",
    "invalid_prediction_hand_frames",
    "prediction_coverage",
    *METRIC_WEIGHTS,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_identity(args: argparse.Namespace) -> dict[str, Any]:
    code_paths = (
        Path(__file__).resolve(),
        ROOT / "script/eval_metrics/eval_hot3d_ckpt_infill_fair.py",
        ROOT / "script/eval_metrics/model_metrics.py",
        ROOT / "script/eval_metrics/cam_metrics.py",
        ROOT / "model/mano_endecoder.py",
    )
    digest = hashlib.sha256()
    for path in code_paths:
        digest.update(str(path).encode())
        digest.update(file_sha256(path).encode())
    return {
        "schema": SCHEMA,
        "code_fingerprint": digest.hexdigest(),
        "ours_metrics": {
            "path": str(args.ours_metrics),
            "sha256": file_sha256(args.ours_metrics),
        },
        "hawor_metrics": {
            "path": str(args.hawor_metrics),
            "sha256": file_sha256(args.hawor_metrics),
        },
    }


def observation_source(report: dict[str, Any]) -> str:
    explicit = report.get("observation_source")
    if explicit is not None:
        return str(explicit)
    schema = str(report.get("schema", ""))
    return "gt_bbox" if "gt_bbox" in schema or "gtbbox" in schema else "shared_yolo"


def validate_reports(
    ours: dict[str, Any], hawor: dict[str, Any]
) -> tuple[Path, dict[str, Any]]:
    for name, report in (("ours", ours), ("hawor", hawor)):
        if observation_source(report) != "shared_yolo":
            raise ValueError(f"{name} report must use shared_yolo observations")
        if report.get("selection", {}).get("split") != "all_test":
            raise ValueError(f"{name} report must use split=all_test")
    ours_selection = ours["selection"]
    hawor_selection = hawor["selection"]
    for key in (
        "selection_sha256",
        "subset_sha256",
        "selected_segments",
        "selected_frames",
    ):
        if ours_selection.get(key) != hawor_selection.get(key):
            raise ValueError(
                f"Selection mismatch for {key}: "
                f"{ours_selection.get(key)!r} != {hawor_selection.get(key)!r}"
            )
    ours_manifest = Path(str(ours["manifest"])).expanduser().resolve()
    hawor_manifest = Path(str(hawor["manifest"])).expanduser().resolve()
    if ours_manifest != hawor_manifest:
        raise ValueError(f"Manifest mismatch: {ours_manifest} != {hawor_manifest}")
    return ours_manifest, {
        key: ours_selection[key]
        for key in (
            "selection_sha256",
            "subset_sha256",
            "split",
            "sequence_count",
            "selected_segments",
            "selected_frames",
        )
    }


def prediction_paths(
    ours_metrics: Path,
    hawor_metrics: Path,
    seed: int,
    seq: str,
) -> tuple[Path, Path, Path]:
    ours_root = ours_metrics.parent
    return (
        ours_root / "predictions" / f"seed_{seed}" / f"seq_{seq}" / "predict_output.pt",
        ours_root / "inputs" / f"seq_{seq}" / "sample.pt",
        hawor_metrics.parent / "predictions" / f"seq_{seq}" / "predict_output.pt",
    )


def selected_keys(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in COUNT_AND_METRIC_KEYS}


def average_ddim_seed_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = dict(rows[0])
    for metric in (*METRIC_WEIGHTS, "prediction_coverage"):
        values = [
            float(row[metric])
            for row in rows
            if row.get(metric) is not None and math.isfinite(float(row[metric]))
        ]
        summary[metric] = statistics.fmean(values) if values else None
        summary[f"{metric}_seed_std"] = (
            statistics.pstdev(values)
            if len(values) > 1
            else 0.0
            if values
            else None
        )
    return summary


def gap_macro_average(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average gap-level metrics with one equal vote per non-empty gap."""
    nonempty = [row for row in rows if int(row.get("requested_hand_frames", 0)) > 0]
    result: dict[str, Any] = {
        "gap_count": len(nonempty),
        "target_hand_frames": sum(int(row["requested_hand_frames"]) for row in nonempty),
        "valid_hand_frames": sum(int(row["valid_hand_frames"]) for row in nonempty),
    }
    for metric in METRIC_WEIGHTS:
        values = [
            float(row[metric])
            for row in nonempty
            if row.get(metric) is not None and math.isfinite(float(row[metric]))
        ]
        result[metric] = statistics.fmean(values) if values else None
        result[f"{metric}_valid_gaps"] = len(values)
    return result


def average_ddim_gap_macro(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = dict(rows[0])
    for metric in METRIC_WEIGHTS:
        values = [
            float(row[metric])
            for row in rows
            if row.get(metric) is not None and math.isfinite(float(row[metric]))
        ]
        summary[metric] = statistics.fmean(values) if values else None
        summary[f"{metric}_seed_std"] = (
            statistics.pstdev(values)
            if len(values) > 1
            else 0.0
            if values
            else None
        )
    return summary


def score_subsets(
    ours_metrics: Path,
    hawor_metrics: Path,
    ours_report: dict[str, Any],
    hawor_report: dict[str, Any],
    selected: dict[str, Any],
) -> dict[str, Any]:
    import torch

    from demo.common import load_pt
    from model.mano_endecoder import MANOEnDecoder
    from script.eval_metrics.c0_rollout_metrics import batch_extrinsics
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
    from script.eval_metrics.h5_sample import load_eval_sample
    from script.eval_metrics.model_metrics import load_mano_params

    seeds = [int(seed) for seed in ours_report["seeds"]]
    if not seeds:
        raise ValueError("Ours report has no DDIM seeds")
    subset_names = ("common_hawor_valid", "ours_only_hawor_unsupported")
    rows = {
        subset: {method: [] for method in METHODS}
        for subset in subset_names
    }
    ddim_seed_rows = {
        subset: {seed: [] for seed in seeds}
        for subset in subset_names
    }
    macro_subset_names = (*subset_names, "full_population")
    macro_rows = {
        subset: {method: [] for method in METHODS}
        for subset in macro_subset_names
    }
    macro_ddim_seed_rows = {
        subset: {seed: [] for seed in seeds}
        for subset in macro_subset_names
    }
    hawor_macro_rows: list[dict[str, Any]] = []
    endecoder = MANOEnDecoder(mano_assets_root=MANO_ASSETS).eval()
    entries: list[dict[str, Any]] = []
    gt_parameter_parts: dict[str, list[Any]] = {
        key: [] for key in ("hand_pose", "betas", "global_orient", "transl")
    }
    gt_transform_parts = []
    parameter_parts: dict[tuple[str, int], dict[str, list[Any]]] = {}
    valid_parts: dict[tuple[str, int], list[Any]] = {}

    selected_rows = list(selected["sequences"])
    for row_index, row in enumerate(selected_rows, 1):
        seq = str(row["seq"])
        _ours_path, _sample_path, hawor_path = prediction_paths(
            ours_metrics, hawor_metrics, seeds[0], seq
        )
        if not hawor_path.is_file():
            raise FileNotFoundError(hawor_path)
        hawor_prediction = load_pt(hawor_path)
        hawor_joints = torch.as_tensor(hawor_prediction["pred_joints_c0"]).float()
        primary = scope_mask(row, str(hawor_report["primary_scope"]))
        hawor_finite = torch.isfinite(hawor_joints).flatten(-2).all(-1)
        common = primary & hawor_finite
        unsupported = primary & ~hawor_finite
        observed = row_observed_mask(row)

        gt_sample = load_eval_sample(Path(row["filled_gt_h5"]))
        gt_params = load_mano_params(gt_sample["mano_params_c"], torch.device("cpu"))
        for key, value in gt_params.items():
            gt_parameter_parts[key].append(value)
        extrinsics = batch_extrinsics(gt_sample["T_w2c_raw"], torch.device("cpu"))[0]
        gt_transform_parts.append(extrinsics[:1] @ torch.linalg.inv(extrinsics))

        entry = {
            "row": row,
            "length": int(row["length"]),
            "hawor_joints": hawor_joints,
            "common": common,
            "unsupported": unsupported,
            "observed": observed,
        }
        entries.append(entry)

        for seed_index, seed in enumerate(seeds):
            ours_path, sample_path, _ = prediction_paths(
                ours_metrics, hawor_metrics, seed, seq
            )
            if not ours_path.is_file():
                raise FileNotFoundError(ours_path)
            if not sample_path.is_file():
                raise FileNotFoundError(sample_path)
            prediction = load_pt(ours_path)
            sample = load_pt(sample_path)
            methods = METHODS if seed_index == 0 else ("ddim",)
            for method in methods:
                params, valid, _target, ours_observed = prediction_params(
                    prediction, sample, row, method
                )
                if not torch.equal(ours_observed, observed):
                    raise RuntimeError(f"seq_{seq} Ours observation mask differs from manifest")
                group = (method, seed)
                if group not in parameter_parts:
                    parameter_parts[group] = {key: [] for key in params}
                    valid_parts[group] = []
                for key, value in params.items():
                    parameter_parts[group][key].append(value)
                valid_parts[group].append(valid)
        if row_index % 10 == 0 or row_index == len(selected_rows):
            print(
                f"[hawor-matched-load] {row_index}/{len(selected_rows)} sequences",
                flush=True,
            )

    # MANO forward has substantial fixed overhead.  Concatenating sequence
    # time axes reduces 5*85 small forwards to five batched forwards.
    gt_params_all = {
        key: torch.cat(parts, dim=1) for key, parts in gt_parameter_parts.items()
    }
    with torch.no_grad():
        gt_geometry = endecoder.mano_forward(**gt_params_all)
    gt_camera = canonicalize_mano21_joints(
        gt_geometry["joints"][0], gt_geometry["verts"][0]
    )
    gt_transforms = torch.cat(gt_transform_parts, dim=0)
    gt_all = (
        torch.einsum("tij,thkj->thki", gt_transforms[:, :3, :3], gt_camera)
        + gt_transforms[:, :3, 3][:, None, None, :]
    )
    print(f"[hawor-matched-decode] GT frames={gt_all.shape[0]}", flush=True)

    decoded: dict[tuple[str, int], Any] = {}
    for group, parts in parameter_parts.items():
        params_all = {key: torch.cat(values, dim=0) for key, values in parts.items()}
        valid_all = torch.cat(valid_parts[group], dim=0)
        decoded[group] = params_to_joints(endecoder, params_all, valid_all)
        print(
            f"[hawor-matched-decode] method={group[0]} seed={group[1]} "
            f"frames={valid_all.shape[0]}",
            flush=True,
        )

    hawor_rows: list[dict[str, Any]] = []
    offset = 0
    for entry in entries:
        length = int(entry["length"])
        end = offset + length
        row = entry["row"]
        gt = gt_all[offset:end]
        hawor_rows.append(
            score_one(
                entry["hawor_joints"], gt, entry["common"], entry["observed"], row
            )
        )
        segment_masks = []
        for segment in row["segments"]:
            start = int(segment["start"])
            stop = int(segment["end_exclusive"])
            side = int(segment["side_index"])
            gap = torch.zeros_like(entry["common"])
            gap[start:stop, side] = True
            segment_masks.append(gap)
            common_gap = gap & entry["common"]
            if bool(common_gap.any()):
                hawor_macro_rows.append(
                    score_one(
                        entry["hawor_joints"],
                        gt,
                        common_gap,
                        entry["observed"],
                        row,
                    )
                )
        for seed_index, seed in enumerate(seeds):
            methods = METHODS if seed_index == 0 else ("ddim",)
            for method in methods:
                joints = decoded[(method, seed)][offset:end]
                for subset, mask in (
                    ("common_hawor_valid", entry["common"]),
                    ("ours_only_hawor_unsupported", entry["unsupported"]),
                ):
                    value = score_one(joints, gt, mask, entry["observed"], row)
                    if method == "ddim":
                        ddim_seed_rows[subset][seed].append(value)
                    elif seed_index == 0:
                        rows[subset][method].append(value)
                for gap in segment_masks:
                    for subset, mask in (
                        ("common_hawor_valid", gap & entry["common"]),
                        (
                            "ours_only_hawor_unsupported",
                            gap & entry["unsupported"],
                        ),
                        ("full_population", gap & (entry["common"] | entry["unsupported"])),
                    ):
                        if not bool(mask.any()):
                            continue
                        value = score_one(joints, gt, mask, entry["observed"], row)
                        if method == "ddim":
                            macro_ddim_seed_rows[subset][seed].append(value)
                        elif seed_index == 0:
                            macro_rows[subset][method].append(value)
        offset = end
    if offset != int(gt_all.shape[0]):
        raise RuntimeError("Concatenated sequence lengths do not match decoded tensors")

    output: dict[str, Any] = {}
    for subset in subset_names:
        methods = {
            method: selected_keys(aggregate(rows[subset][method]))
            for method in ("regression", "interpolation")
        }
        per_seed = {
            str(seed): aggregate(ddim_seed_rows[subset][seed]) for seed in seeds
        }
        ddim_average = average_ddim_seed_rows(list(per_seed.values()))
        methods["ddim"] = selected_keys(ddim_average)
        for metric in (*METRIC_WEIGHTS, "prediction_coverage"):
            methods["ddim"][f"{metric}_seed_std"] = ddim_average.get(
                f"{metric}_seed_std"
            )
        output[subset] = {
            "ours": methods,
            "ddim_per_seed": {
                seed: selected_keys(value) for seed, value in per_seed.items()
            },
        }
    output["common_hawor_valid"]["hawor"] = selected_keys(aggregate(hawor_rows))
    gap_macro: dict[str, Any] = {}
    for subset in macro_subset_names:
        methods = {
            method: gap_macro_average(macro_rows[subset][method])
            for method in ("regression", "interpolation")
        }
        per_seed = {
            str(seed): gap_macro_average(macro_ddim_seed_rows[subset][seed])
            for seed in seeds
        }
        methods["ddim"] = average_ddim_gap_macro(list(per_seed.values()))
        gap_macro[subset] = {"ours": methods, "ddim_per_seed": per_seed}
    gap_macro["common_hawor_valid"]["hawor"] = gap_macro_average(
        hawor_macro_rows
    )
    output["gap_macro"] = gap_macro
    return output


def validate_population(
    scored: dict[str, Any],
    gap_macro: dict[str, Any],
    selection: dict[str, Any],
    ours_report: dict[str, Any],
    hawor_report: dict[str, Any],
) -> None:
    common = scored["common_hawor_valid"]["hawor"]
    unsupported = scored["ours_only_hawor_unsupported"]["ours"]["regression"]
    total = int(selection["selected_frames"])
    if int(common["requested_hand_frames"]) + int(unsupported["requested_hand_frames"]) != total:
        raise RuntimeError("Matched and unsupported masks do not partition the target population")
    reported_hawor = hawor_report["scopes"][hawor_report["primary_scope"]]
    if int(common["requested_hand_frames"]) != int(reported_hawor["valid_hand_frames"]):
        raise RuntimeError("Reconstructed HaWoR valid population differs from its report")
    for metric in METRIC_WEIGHTS:
        rescored = common.get(metric)
        reported = reported_hawor.get(metric)
        if rescored is None or reported is None:
            continue
        if not math.isclose(float(rescored), float(reported), rel_tol=1e-6, abs_tol=1e-5):
            raise RuntimeError(
                f"HaWoR {metric} rescore mismatch: {rescored} != {reported}"
            )
    for method in METHODS:
        full = ours_report["methods"][method][ours_report["primary_scope"]]
        if int(full["valid_hand_frames"]) != total:
            raise RuntimeError(f"Ours {method} does not have full target coverage")
    common_gaps = int(gap_macro["common_hawor_valid"]["hawor"]["gap_count"])
    unsupported_gaps = int(
        gap_macro["ours_only_hawor_unsupported"]["ours"]["regression"]["gap_count"]
    )
    total_gaps = int(gap_macro["full_population"]["ours"]["regression"]["gap_count"])
    if common_gaps != int(hawor_report["completed_segments"]):
        raise RuntimeError("Gap-macro HaWoR support differs from completed_segments")
    if total_gaps != int(selection["selected_segments"]):
        raise RuntimeError("Gap-macro full population differs from selected_segments")
    if common_gaps + unsupported_gaps != total_gaps:
        raise RuntimeError("Supported and unsupported gaps do not partition all gaps")


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    ours_report = read_json(args.ours_metrics)
    hawor_report = read_json(args.hawor_metrics)
    manifest_path, selection = validate_reports(ours_report, hawor_report)
    manifest = read_json(manifest_path)
    selected = selected_manifest(manifest, None, None, "all_test")
    scored = score_subsets(
        args.ours_metrics,
        args.hawor_metrics,
        ours_report,
        hawor_report,
        selected,
    )
    gap_macro = scored.pop("gap_macro")
    validate_population(scored, gap_macro, selection, ours_report, hawor_report)
    primary_scope = str(ours_report["primary_scope"])
    total = int(selection["selected_frames"])
    common = int(
        scored["common_hawor_valid"]["hawor"]["requested_hand_frames"]
    )
    unsupported = total - common
    common_gaps = int(gap_macro["common_hawor_valid"]["hawor"]["gap_count"])
    total_gaps = int(selection["selected_segments"])
    return {
        "schema": SCHEMA,
        "selection": selection,
        "population": {
            "total_target_frames": total,
            "common_hawor_valid_frames": common,
            "ours_only_hawor_unsupported_frames": unsupported,
            "hawor_full_population_coverage": common / total,
            "ours_full_population_coverage": 1.0,
            "total_target_gaps": total_gaps,
            "common_hawor_valid_gaps": common_gaps,
            "ours_only_hawor_unsupported_gaps": total_gaps - common_gaps,
            "hawor_gap_coverage": common_gaps / total_gaps,
        },
        "subsets": scored,
        "gap_macro": gap_macro,
        "full_population": {
            "ours": {
                method: selected_keys(ours_report["methods"][method][primary_scope])
                for method in METHODS
            },
            "hawor": selected_keys(
                hawor_report["scopes"][str(hawor_report["primary_scope"])]
            ),
        },
        "sources": {
            "ours_metrics": str(args.ours_metrics),
            "hawor_metrics": str(args.hawor_metrics),
            "manifest": str(manifest_path),
        },
        "notes": [
            "Common-valid is defined only by finite HaWoR predictions on the fixed target mask.",
            "Ours is rescored on exactly the same common-valid frames.",
            "The complementary subset contains fixed target frames where HaWoR emitted no prediction.",
            "Accuracy on the full-population HaWoR row is conditional on its valid predictions; coverage must be reported beside it.",
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours-metrics", type=Path, required=True)
    parser.add_argument("--hawor-metrics", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    for key in ("ours_metrics", "hawor_metrics", "out_json"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    return args


def main() -> None:
    args = parse_args()
    for path in (args.ours_metrics, args.hawor_metrics):
        if not path.is_file():
            raise FileNotFoundError(path)
    identity = cache_identity(args)
    if args.out_json.is_file():
        try:
            existing = read_json(args.out_json)
        except (OSError, json.JSONDecodeError):
            existing = {}
        if existing.get("cache_identity") == identity:
            print(f"[hawor-matched-support] reused {args.out_json}")
            return
    payload = build_payload(args)
    payload["cache_identity"] = identity
    atomic_json(args.out_json, payload)
    print(f"[hawor-matched-support] {args.out_json}")


if __name__ == "__main__":
    main()
