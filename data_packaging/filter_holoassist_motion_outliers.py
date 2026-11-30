#!/usr/bin/env python3
"""Promote the complete HoloAssist motion audit to reversible training exclusions.

Reads existing per-sequence/per-frame evidence, checks the complete file inventory
and modification times, and remeasures a deterministic sample of HDF5 trajectories.
No model inference, RGB/depth decoding, source rewriting or training is performed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "genhand-package-exclusions-v1"
STEP_LIMIT_M = 1.0
Z_LIMIT = 100.0


def reasons(step: float, z: float) -> list[str]:
    result = []
    if step > STEP_LIMIT_M:
        result.append("valid_pair_step_gt_1m")
    if z > Z_LIMIT:
        result.append("valid_pair_component_gt_100sigma")
    return result


def event_reasons(event: dict) -> list[str]:
    # A lost/reappearing hand must not be mistaken for measured hand motion.
    if not (event["frame"] > 0 and event["previous_valid"] and event["current_valid"]):
        return []
    return reasons(float(event["delta_m"]), max(event["abs_z"]))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def verify_inventory(rows: list[dict], data_root: Path, audit_path: Path) -> None:
    data_root = data_root.resolve()
    expected = {f"seq_{int(row['seq_idx'])}.h5" for row in rows}
    with os.scandir(data_root) as stream:
        entries = {entry.name: entry for entry in stream if entry.name.endswith(".h5")}
    actual = set(entries)
    if len(expected) != len(rows) or expected != actual:
        raise ValueError("Audit inventory differs from current packages; rerun the full audit")
    cutoff = audit_path.stat().st_mtime_ns
    for row in rows:
        path = data_root / f"seq_{int(row['seq_idx'])}.h5"
        # Audit paths are already absolute. Avoid resolving all ancestor
        # directories twice per sample on the shared filesystem.
        recorded = Path(row["path"])
        if recorded != path and recorded.resolve() != path.resolve():
            raise ValueError(f"Audit path mismatch: {path}")
        if entries[path.name].stat().st_mtime_ns > cutoff:
            raise ValueError(f"Package changed after audit: {path}; rerun the full audit")


def recheck(row: dict, mean: np.ndarray, std: np.ndarray) -> dict:
    path = Path(row["path"])
    with h5py.File(path, "r") as handle:
        world = handle["mano_params_w/transl"][:].astype(np.float64)
        transform = handle["T_w2c_raw"][:].astype(np.float64)
        valid = handle["mask/hand_valid_mask"][:].astype(bool)
        c0 = np.einsum("ij,fhj->fhi", transform[0, :3, :3], world) + transform[0, :3, 3]
        delta = np.diff(c0, axis=0)
        pairs = valid[1:] & valid[:-1]
        norms = np.linalg.norm(delta, axis=-1)
        z = np.abs((delta - mean) / std)
        max_step = float(norms[pairs].max()) if pairs.any() else 0.0
        max_z = float(z[pairs].max()) if pairs.any() else 0.0
        np.testing.assert_allclose(
            [max_step, max_z],
            [float(row["max_delta_m_valid_pair"]), float(row["max_abs_z_valid_pair"])],
            rtol=1e-5, atol=1e-7, err_msg=str(path),
        )
        result = {
            "file": path.name, "video": str(handle["meta"].attrs["video_name"]),
            "caption": str(handle.attrs["caption"]), "max_valid_pair_step_m": max_step,
            "max_valid_pair_component_sigma": max_z,
        }
        if pairs.any():
            previous, side = np.unravel_index(np.argmax(np.where(pairs, norms, -1)), norms.shape)
            frame = int(previous + 1)
            frames = handle["meta/source_frame_indices"][:]
            jw = handle["joints_3d_w"][previous:frame + 1, side, 0, :]
            jc = handle["joints_3d_c"][previous:frame + 1, side, 0, :]
            poses = transform[previous:frame + 1]
            centers = -np.einsum("tji,tj->ti", poses[:, :3, :3], poses[:, :3, 3])
            rotation = poses[1, :3, :3] @ poses[0, :3, :3].T
            result.update({
                "previous_frame_0based": int(previous), "frame_0based": frame,
                "side": ("left", "right")[side],
                "source_previous_frame_0based": int(frames[previous]),
                "source_frame_0based": int(frames[frame]),
                "world_wrist_step_m": float(np.linalg.norm(jw[1] - jw[0])),
                "camera_wrist_step_m": float(np.linalg.norm(jc[1] - jc[0])),
                "camera_center_step_m": float(np.linalg.norm(centers[1] - centers[0])),
                "camera_rotation_step_deg": float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))),
                "camera_pose_valid_pair": bool(handle["meta/camera_pose_valid"][previous:frame + 1].all()),
            })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-prefix", type=Path, default=ROOT / "tmp/holoassist_motion_audit_20260813")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Install the checked exclusions in the training data directory")
    args = parser.parse_args()
    summary_path = args.audit_prefix.with_suffix(".summary.json")
    rows_path = args.audit_prefix.with_suffix(".sequences.tsv")
    events_path = args.audit_prefix.with_suffix(".events.jsonl")
    historical = json.loads(summary_path.read_text())
    data_root = Path(historical["root"]).resolve()
    if data_root.name != "train" or data_root.parent.name != "holoassist":
        raise ValueError("This filter is scoped to the audited HoloAssist training split")
    with rows_path.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != historical["files"]:
        raise ValueError("Sequence count differs from the audit summary")
    verify_inventory(rows, data_root, rows_path)
    by_id = {int(row["seq_idx"]): row for row in rows}
    rejected = {}
    for index, row in by_id.items():
        why = reasons(float(row["max_delta_m_valid_pair"]), float(row["max_abs_z_valid_pair"]))
        if row["structural_dirty"] == "True":
            why.append("structural_error")
        if why:
            rejected[index] = why
    evidence = []
    by_sequence = defaultdict(list)
    with events_path.open() as stream:
        for line in stream:
            event = json.loads(line)
            why = event_reasons(event)
            if not why:
                continue
            index = int(event["seq_idx"])
            if index not in rejected:
                raise ValueError(f"Per-frame/per-sequence audit disagreement: {index}")
            item = {
                "file": f"seq_{index}.h5", "caption": by_id[index]["caption"],
                "previous_frame_0based": event["frame"] - 1, "frame_0based": event["frame"],
                "side": event["side"], "step_m": event["delta_m"],
                "max_component_sigma": max(event["abs_z"]), "reasons": ";".join(why),
            }
            evidence.append(item)
            by_sequence[index].append(item)
    for index in rejected:
        if not by_sequence[index] and "structural_error" not in rejected[index]:
            raise ValueError(f"Excluded sequence has no offending-frame evidence: {index}")
    # Include extremes, near-threshold outliers, sigma-only cases, and retained
    # sequences with mask transitions so sample validation does not only test extremes.
    bad = [by_id[i] for i in sorted(rejected)]
    ordered = sorted(bad, key=lambda r: float(r["max_delta_m_valid_pair"]))
    sigma_only = [r for r in ordered if float(r["max_delta_m_valid_pair"]) <= STEP_LIMIT_M]
    clean = [r for r in rows if int(r["seq_idx"]) not in rejected]
    transition = [r for r in clean if r["has_high_risk_transition"] == "True"]
    candidates = ordered[:6] + ordered[-8:] + sigma_only[:6] + clean[:4] + transition[:6]
    samples = {int(row["seq_idx"]): row for row in candidates}
    stats_path = Path(historical["stats"])
    if stats_path.stat().st_mtime_ns > rows_path.stat().st_mtime_ns:
        raise ValueError("Normalization statistics changed after the audit")
    stats = json.loads(stats_path.read_text())[historical["stats_key"]]
    mean, std = np.asarray(stats["mean"]), np.maximum(np.asarray(stats["std"]), 1e-6)
    velocity_mean = np.stack([mean[112:115], mean[227:230]])
    velocity_std = np.stack([std[112:115], std[227:230]])
    checked = [recheck(row, velocity_mean, velocity_std) for row in samples.values()]
    report_rows = []
    for index, why in sorted(rejected.items()):
        row = by_id[index]
        worst = max(by_sequence[index], key=lambda e: e["step_m"], default={})
        report_rows.append({
            "file": f"seq_{index}.h5", "seq_idx": index, "caption": row["caption"],
            "length": int(row["length"]), "reasons": ";".join(why),
            "offending_hand_frame_pairs": len(by_sequence[index]),
            "max_valid_pair_step_m": float(row["max_delta_m_valid_pair"]),
            "max_valid_pair_component_sigma": float(row["max_abs_z_valid_pair"]),
            "worst_step_frame_0based": worst.get("frame_0based", ""),
            "worst_step_side": worst.get("side", ""), "source_path": row["path"],
        })
    args.output.mkdir(parents=True, exist_ok=True)
    write_tsv(args.output / "excluded_sequences.tsv", report_rows)
    write_tsv(args.output / "offending_frames.tsv", evidence)
    write_json(args.output / "remeasured_samples.json", {"samples": checked})
    manifest_path = data_root / ".excluded_packages.json"
    original_bytes = manifest_path.read_bytes() if manifest_path.exists() else None
    previous = json.loads(original_bytes) if original_bytes is not None else {"schema": SCHEMA, "files": []}
    if previous.get("schema") != SCHEMA or not isinstance(previous.get("files"), list):
        raise ValueError("Unexpected existing exclusion manifest")
    excluded = sorted(set(previous["files"]) | {row["file"] for row in report_rows})
    report = {
        "schema": "holoassist-motion-filter-v1", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root), "audit_prefix": str(args.audit_prefix.resolve()),
        "audit_sha256": {p.name: sha256(p) for p in (summary_path, rows_path, events_path, stats_path)},
        "thresholds": {"valid_pair_step_m_gt": STEP_LIMIT_M, "valid_pair_component_sigma_gt": Z_LIMIT},
        "checked_packages": len(rows), "packages_modified_after_audit": 0,
        "remeasured_packages": len(checked), "new_motion_rejections": len(rejected),
        "reason_counts": dict(Counter(reason for why in rejected.values() for reason in why)),
        "offending_hand_frame_pairs": len(evidence), "total_excluded": len(excluded),
        "remaining_packages": len(rows) - len(excluded),
        "retained_with_transition_only_numeric_risk": len(transition),
        "scope": "train only; validation/test and existing in-memory datasets are unchanged",
        "limits": "Reuses the full historical audit after inventory/mtime checks; HDF5 numerical reread is sampled. Remaining data passes only these severe-motion criteria. The 100-sigma statistic uses the historical velocity normalization, not the current absolute-position representation.",
        "manifest_path": str(manifest_path), "applied": False,
    }
    write_json(args.output / "summary.json", report)
    if args.apply:
        # Recheck freshness immediately before the only dataset-directory write.
        verify_inventory(rows, data_root, rows_path)
        now = manifest_path.read_bytes() if manifest_path.exists() else None
        if now != original_bytes:
            raise ValueError("Exclusion manifest changed during audit; retry to preserve its updates")
        if original_bytes is not None:
            (args.output / "previous_exclusions.json").write_bytes(original_bytes)
        payload = dict(previous)
        payload.update({"files": excluded, "holoassist_motion_filter": {
            "report": str((args.output / "summary.json").resolve()),
            "criteria": report["thresholds"], "checked_at_utc": report["checked_at_utc"],
        }})
        write_json(manifest_path, payload)
        report["applied"] = True
        write_json(args.output / "summary.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in {"audit_sha256", "limits"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
