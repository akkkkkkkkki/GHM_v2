"""Opt-in common70 off-image evaluation of *existing native-C0 predictions*.

This is a natural shared-YOLO-input diagnostic, not the historical DDIM infiller:
no prediction, conditioning, anchor, or GT bbox is injected or rewritten. Filled
MANO is evaluation-only. The released projected-inside-joints < 2 reference mask
is frozen separately from checkpoint outputs and from detector misses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "hot3d_common70_offimage_native_c0_v1"
REFERENCE_SCHEMA = "hot3d_offimage_reference_v1"
CONFIG_SCHEMA = "hot3d_offimage_eval_config_v1"
BEGIN = "<!-- offimage-native-c0:begin -->"
END = "<!-- offimage-native-c0:end -->"
COUNT_KEYS = (
    "requested_hand_frames", "valid_hand_frames", "invalid_prediction_hand_frames",
    "reference_offimage_hand_frames", "unavailable_gt_hand_frames",
    "newly_filled_gt_hand_frames", "with_detector_bbox_hand_frames",
    "with_crop_feature_hand_frames", "w_valid_hand_frames", "wa_valid_hand_frames",
)
METRIC_WEIGHTS = {
    "mpjpe_mm": "valid_hand_frames", "pa_mpjpe_mm": "valid_hand_frames",
    "w_mpjpe_mm": "w_valid_hand_frames", "wa_mpjpe_mm": "wa_valid_hand_frames",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        temp.write_text(content)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_text(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def configured(checkpoint: Path) -> dict[str, Any] | None:
    """Read on each evaluator launch; existing watcher processes need no restart."""
    for parent in checkpoint.expanduser().resolve().parents:
        path = parent / "auto_eval/offimage_eval.json"
        if path.is_file():
            value = read_json(path)
            if value.get("schema") != CONFIG_SCHEMA:
                raise ValueError(f"Unsupported off-image configuration: {path}")
            if not value.get("enabled", False):
                return None
            for key in ("reference_manifest", "filled_gt_root"):
                if not Path(value[key]).is_absolute():
                    raise ValueError(f"{key} must be an absolute path in {path}")
            if value.get("device", "cpu") not in {"cpu", "cuda"}:
                raise ValueError(f"Unsupported off-image device in {path}")
            return value
    return None


def prepare_reference(source: Path, output: Path) -> dict[str, Any]:
    """Freeze complete split coverage, including sequences with zero missing frames."""
    import h5py

    original = read_json(source)
    if original.get("protocol") != "gt_mano_exists_and_projected_inside_joints_lt_2":
        raise ValueError("Expected the raw-MANO GT projection (<2 inside joints) manifest")
    split_root = Path(original["h5_root"]).resolve()
    paths = sorted(split_root.glob("seq_*.h5"), key=lambda p: int(p.stem[4:]))
    if len(paths) != original["available_sequence_count"]:
        raise ValueError("Reference split coverage no longer matches the source manifest")
    missing = {str(row["seq"]): row for row in original["sequences"]}
    if len(missing) != len(original["sequences"]):
        raise ValueError("Duplicate sequence in source manifest")
    if not set(missing).issubset({p.stem[4:] for p in paths}):
        raise ValueError("Source manifest contains a sequence outside its declared GT split")
    rows = {}
    for path in paths:
        seq = path.stem[4:]
        with h5py.File(path) as f:
            meta = f["meta"]
            row = {
                "seq": seq, "length": int(f.attrs["length"]),
                "sequence_id": str(meta.attrs["sequence_id"]),
                "raw_frame_ids": meta["raw_frame_ids"][...].tolist(),
                "raw_timestamp_ns": meta["raw_timestamp_ns"][...].tolist(),
                "frames": missing.get(seq, {}).get("frames", []),
            }
        if seq in missing:
            previous = missing[seq]
            if previous["length"] != row["length"] or previous["sequence_id"] != row["sequence_id"]:
                raise ValueError(f"Reference frame mapping changed: seq_{seq}")
        rows[seq] = row
    result = {
        "schema": REFERENCE_SCHEMA, "protocol": original["protocol"],
        "source_manifest": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "filled_gt_root": str(split_root), "sequences": rows,
    }
    if output.exists() and read_json(output) != result:
        raise FileExistsError(f"Refusing to replace a different frozen reference: {output}")
    if not output.exists():
        atomic_json(output, result)
    return result


def reference_mask(row: dict[str, Any], length: int):
    import torch

    if row["length"] != length:
        raise ValueError("Reference length mismatch")
    mask = torch.zeros(length, 2, dtype=torch.bool)
    for frame in row["frames"]:
        index, side = int(frame["frame_offset"]), int(frame["side_index"])
        if not 0 <= index < length or side not in (0, 1):
            raise ValueError("Invalid reference frame/hand index")
        if int(frame["projected_inside_joints"]) not in (0, 1):
            raise ValueError("Reference off-image slot has >=2 visible joints")
        if mask[index, side]:
            raise ValueError("Duplicate reference off-image slot")
        mask[index, side] = True
    return mask


def validate_mapping(sample: dict[str, Any], gt: dict[str, Any], ref: dict[str, Any]) -> None:
    import torch

    for source in (sample, gt):
        if int(source["length"]) != ref["length"]:
            raise ValueError("Sample/reference lengths differ")
        meta = source["meta"]
        if str(meta["sequence_id"]) != ref["sequence_id"]:
            raise ValueError("Sample/reference clip identities differ")
        for key in ("raw_frame_ids", "raw_timestamp_ns"):
            if torch.as_tensor(meta[key]).reshape(-1).tolist() != ref[key]:
                raise ValueError(f"Sample/reference {key} differ")
    if not torch.allclose(torch.as_tensor(sample["T_w2c_raw"]),
                          torch.as_tensor(gt["T_w2c_raw"]), atol=1e-6, rtol=0):
        raise ValueError("Filled GT and prediction input use different camera trajectories")
    original_valid = torch.as_tensor(sample["mask"]["hand_valid_mask"]).bool()
    filled_valid = torch.as_tensor(gt["mask"]["hand_valid_mask"]).bool()
    if (original_valid & ~filled_valid).any():
        raise ValueError("Filled package invalidates existing GT")
    # Filling must not change already-valid reference poses/shapes.
    for key in ("pose", "shape", "global_orient", "transl"):
        a = torch.as_tensor(sample["mano_params_c"][key])[original_valid]
        b = torch.as_tensor(gt["mano_params_c"][key])[original_valid]
        if not torch.allclose(a, b, atol=1e-5, rtol=1e-5):
            raise ValueError(f"Filled package changes existing valid GT {key}")


def native_joints(prediction: dict[str, Any], endecoder: Any, device: Any):
    """Decode both absolute GO and delta-GO+t=0 without consulting GT parameters."""
    import torch
    from script.eval_metrics.c0_rollout_metrics import prediction_rollout_features
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints

    features, sources = prediction_rollout_features(prediction, {}, device, "pred")
    if "transl_c0" not in features:
        raise ValueError("Off-image native-C0 v1 requires the absolute transl_c0 head")
    with torch.no_grad():
        geometry = endecoder.mano_forward(
            hand_pose=features["hand_pose"], betas=features["betas"],
            global_orient=features["global_orient_c0"], transl=features["transl_c0"],
        )
    joints = canonicalize_mano21_joints(geometry["joints"][0].cpu(), geometry["verts"][0].cpu())
    return joints, sources


def score_scope(pred, gt, requested, reference, original_valid, bbox, crop):
    import torch
    from script.eval_metrics.model_metrics import (
        masked_mean_l2_mm, masked_pa_mpjpe_mm, masked_world_mpjpe_metrics_mm,
    )

    finite = torch.isfinite(pred).flatten(-2).all(-1) & torch.isfinite(gt).flatten(-2).all(-1)
    evaluated = requested & finite
    count = int(requested.sum())
    return {
        "requested_hand_frames": count,
        "valid_hand_frames": int(evaluated.sum()),
        "invalid_prediction_hand_frames": int((requested & ~finite).sum()),
        "prediction_coverage": float(evaluated.sum()) / count if count else None,
        "reference_offimage_hand_frames": int(reference.sum()),
        "unavailable_gt_hand_frames": int((reference & ~requested).sum()),
        "newly_filled_gt_hand_frames": int((requested & ~original_valid).sum()),
        "with_detector_bbox_hand_frames": int((requested & bbox).sum()),
        "with_crop_feature_hand_frames": int((requested & crop).sum()),
        "mpjpe_mm": masked_mean_l2_mm(pred, gt, evaluated),
        "pa_mpjpe_mm": masked_pa_mpjpe_mm(pred, gt, evaluated),
        **masked_world_mpjpe_metrics_mm(pred, gt, evaluated),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {key: sum(int(row.get(key, 0) or 0) for row in rows) for key in COUNT_KEYS}
    for metric, weight in METRIC_WEIGHTS.items():
        pairs = [(float(r[metric]), int(r[weight])) for r in rows
                 if r.get(metric) is not None and math.isfinite(float(r[metric])) and r.get(weight, 0) > 0]
        denominator = sum(w for _, w in pairs)
        result[metric] = sum(v * w for v, w in pairs) / denominator if denominator else None
    count = result["requested_hand_frames"]
    result["prediction_coverage"] = result["valid_hand_frames"] / count if count else None
    return result


def fingerprint(paths: list[Path]) -> str:
    records = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def evaluate(summary: dict[str, Any], report_path: Path, config: dict[str, Any], *, force=False):
    import torch
    import h5py
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
    from script.eval_metrics.c0_rollout_metrics import batch_extrinsics, camera_points_to_c0
    from script.eval_metrics.model_metrics import _get_mano_endecoder, load_mano_params, load_pt

    reference_path = Path(config["reference_manifest"])
    gt_root = Path(config["filled_gt_root"])
    reference = read_json(reference_path)
    if reference.get("schema") != REFERENCE_SCHEMA:
        raise ValueError("Unsupported off-image reference schema")
    if Path(reference["filled_gt_root"]).resolve() != gt_root.resolve():
        raise ValueError("Filled GT root differs from frozen visibility reference")
    detector_path = Path(summary["source_reports"]["detected_only"])
    detector = read_json(detector_path)
    seqs = summary["selection"]["seqs"]
    if [str(r["seq"]) for r in detector["per_seq"]] != seqs:
        raise ValueError("Detector report selection does not match common70")
    source_paths = [reference_path, detector_path, Path(__file__)]
    source_paths += [ROOT / p for p in (
        "script/eval_metrics/c0_rollout_metrics.py", "script/eval_metrics/model_metrics.py",
        "script/eval_metrics/cam_metrics.py", "model/mano_endecoder.py",
    )]
    for row in detector["per_seq"]:
        source_paths.extend((Path(row["sample"]), Path(row["prediction"]), gt_root / f"seq_{row['seq']}.h5"))
    signature = fingerprint(source_paths)
    if report_path.exists() and not force:
        cached = read_json(report_path)
        if (cached.get("schema") == SCHEMA and cached.get("source_fingerprint") == signature
                and cached.get("selection_sha256") == summary["selection"]["sha256"]):
            print(f"[offimage] reuse {report_path}", flush=True)
            return cached

    # Run on CPU by default; no extra model, GPU worker, or checkpoint is loaded.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        device = torch.device(config.get("device", "cpu"))
        endecoder = _get_mano_endecoder(ROOT / "assets/mano_v1_2", device)
        rows = []
        masks_digest = hashlib.sha256()
        for index, source in enumerate(detector["per_seq"], 1):
            seq = str(source["seq"])
            ref = reference["sequences"][seq]
            gt_path = gt_root / f"seq_{seq}.h5"
            sample = load_pt(Path(source["sample"]))
            with h5py.File(gt_path) as f:
                if not bool(f.attrs.get("hot3d_offimage_fill_complete", False)):
                    raise ValueError(f"Incomplete invisible-filled GT: {gt_path}")
                gt = {
                    "length": int(f.attrs["length"]),
                    "meta": {"sequence_id": str(f["meta"].attrs["sequence_id"]),
                             **{k: f[f"meta/{k}"][...] for k in ("raw_frame_ids", "raw_timestamp_ns")}},
                    "mask": {"hand_valid_mask": f["mask/hand_valid_mask"][...]},
                    "mano_params_c": {k: f[f"mano_params_c/{k}"][...] for k in ("pose", "shape", "global_orient", "transl")},
                    "T_w2c_raw": f["T_w2c_raw"][...],
                }
            validate_mapping(sample, gt, ref)
            length = gt["length"]
            missing = reference_mask(ref, length)
            filled_valid = torch.as_tensor(gt["mask"]["hand_valid_mask"]).bool()
            params = load_mano_params(gt["mano_params_c"], device)
            with torch.no_grad():
                geom = endecoder.mano_forward(**params)
            gt_cam = canonicalize_mano21_joints(geom["joints"][0].cpu(), geom["verts"][0].cpu())
            gt_joints = camera_points_to_c0(gt_cam[None].to(device), batch_extrinsics(gt["T_w2c_raw"], device))[0].cpu()
            gt_finite = torch.isfinite(gt_joints).flatten(-2).all(-1)
            requested = missing & filled_valid & gt_finite
            masks_digest.update(seq.encode() + requested.numpy().tobytes())
            prediction = load_pt(Path(source["prediction"]))
            pred_joints, feature_sources = native_joints(prediction, endecoder, device)
            if pred_joints.shape != gt_joints.shape:
                raise ValueError(f"Prediction/GT shape mismatch in seq_{seq}")
            original_valid = torch.as_tensor(sample["mask"]["hand_valid_mask"]).bool()
            bbox = torch.as_tensor(sample["mask"]["has_bbx_mask"]).bool()
            crop = torch.as_tensor(sample["mask"]["has_f_imgseq_mask"]).bool()
            scopes = {}
            for scope, side in (("both", None), ("left", 0), ("right", 1)):
                side_mask = torch.ones_like(requested) if side is None else torch.zeros_like(requested)
                if side is not None:
                    side_mask[:, side] = True
                scopes[scope] = score_scope(pred_joints, gt_joints, requested & side_mask,
                                            missing & side_mask, original_valid, bbox, crop)
            rows.append({"seq": seq, "sample": source["sample"], "prediction": source["prediction"],
                         "filled_gt": str(gt_path), "feature_sources": feature_sources, "scopes": scopes,
                         "offimage_frame_indices": {h: requested[:, i].nonzero().flatten().tolist()
                                                    for i, h in enumerate(("left", "right"))}})
            if index % 10 == 0 or index == len(seqs):
                print(f"[offimage] {index}/{len(seqs)} native-C0 clips", flush=True)
    finally:
        torch.set_num_threads(previous_threads)
    result = {
        "schema": SCHEMA, "source_fingerprint": signature,
        "checkpoint": summary["checkpoint"], "selection_sha256": summary["selection"]["sha256"],
        "mask_sha256": masks_digest.hexdigest(), "seqs": seqs,
        "protocol": {
            "reference": str(reference_path), "visibility": reference["protocol"],
            "mask": "reference_offimage & invisible_filled_hand_valid & finite_gt; no bbox requirement",
            "input": "unchanged common70 shared-YOLO input; no forced visual-condition clearing",
            "prediction": "original native transl_c0 and predicted absolute/delta GO; no GT anchor or oracle bbox",
            "gt": str(gt_root), "coordinate_frame": "fixed first raw camera C0",
            "w_alignment": "per-hand sequence Sim3 fitted on first two evaluable offimage frames",
            "wa_alignment": "per-hand sequence Sim3 fitted on all evaluable offimage frames",
            "pa_alignment": "per-hand per-frame Sim3",
            "comparison_warning": "natural native-C0 offimage diagnostic; not the historical DDIM bidirectional infiller or common70 all-GT/shared-YOLO metric",
        },
        "scopes": {h: aggregate([r["scopes"][h] for r in rows]) for h in ("both", "left", "right")},
        "per_seq": rows,
    }
    if fingerprint(source_paths) != signature:
        raise RuntimeError("Off-image source files changed during evaluation; retry")
    atomic_json(report_path, result)
    return result


def attach(summary: dict[str, Any], result: dict[str, Any], report_path: Path) -> None:
    summary["metrics"]["offimage_native_c0"] = result["scopes"]
    summary["offimage_evaluation"] = {
        "schema": SCHEMA, "report": str(report_path), "mask_sha256": result["mask_sha256"],
        "protocol": result["protocol"],
    }


def markdown(summary: dict[str, Any]) -> str:
    scopes = summary.get("metrics", {}).get("offimage_native_c0")
    if not scopes:
        return ""
    def show(value):
        return "—" if value is None else f"{value:.4f}"
    lines = [BEGIN, "## Native C0: reference off-image frames (separate protocol)", "",
             "Natural shared-YOLO predictions; filled GT is evaluation-only. No forced input clearing, GT anchor, oracle bbox, or bidirectional postprocessing.", "",
             "| Scope | Requested | Evaluable | Coverage | MPJPE mm | PA mm | W mm | WA mm |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scope in ("both", "left", "right"):
        r = scopes[scope]
        lines.append(f"| {scope} | {r['requested_hand_frames']} | {r['valid_hand_frames']} | {show(r['prediction_coverage'])} | "
                     + " | ".join(show(r[k]) for k in METRIC_WEIGHTS) + " |")
    lines.extend(["", "W fits the first two evaluable off-image frames per hand/sequence; WA fits all off-image frames. These are not directly comparable with shared-YOLO/all-GT W/WA.",
                  "", f"Source: `{summary['offimage_evaluation']['report']}`", END])
    return "\n".join(lines)


def maybe_evaluate(summary: dict[str, Any], common_report: Path, *, force=False) -> bool:
    config = configured(Path(summary["checkpoint"]))
    if config is None:
        return False
    path = common_report.with_name(common_report.name.replace("_ours_vs_handflow.json", "_offimage_native_c0.json"))
    if path == common_report:
        raise ValueError("Unexpected common70 report filename")
    result = evaluate(summary, path, config, force=force)
    attach(summary, result, path)
    return True


def backfill(report: Path, *, force=False) -> None:
    before = report.read_text()
    summary = json.loads(before)
    if not maybe_evaluate(summary, report, force=force):
        raise ValueError(f"Off-image evaluation is not enabled for {report}")
    if report.read_text() != before:
        raise RuntimeError("Common70 report changed during backfill; retry")
    backup = report.with_suffix(".json.pre_offimage_v1")
    if not backup.exists():
        atomic_text(backup, before)
    md = report.with_suffix(".md")
    if md.exists():
        content = md.read_text()
        section = markdown(summary)
        if BEGIN in content:
            start = content.index(BEGIN)
            end = content.index(END, start) + len(END)
            content = content[:start] + section + content[end:]
        else:
            content = content.rstrip() + "\n\n" + section + "\n"
        atomic_text(md, content)
    atomic_json(report, summary)
    print(f"[offimage] attached {report}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-reference")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    fill = sub.add_parser("backfill")
    fill.add_argument("--report", type=Path, action="append", default=[])
    fill.add_argument("--run-dir", type=Path, action="append", default=[])
    fill.add_argument("--all-completed", action="store_true")
    fill.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare-reference":
        prepare_reference(args.source, args.out)
        print(args.out)
        return
    reports = list(args.report)
    for run in args.run_dir:
        state = read_json(run / "auto_eval/state.json")
        completed = sorted((t for t in state["tasks"].values() if t["status"] == "complete"), key=lambda t: t["step"])
        reports.extend(Path(t["report"]) for t in (completed if args.all_completed else completed[-1:]))
    if not reports:
        parser.error("No completed reports selected")
    for report in dict.fromkeys(reports):
        backfill(report, force=args.force)


if __name__ == "__main__":
    main()
