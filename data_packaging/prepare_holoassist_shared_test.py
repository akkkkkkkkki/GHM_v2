#!/usr/bin/env python3
"""Prepare one shared 30-native-frame window per LatentAct tasks/test record.

The released test records define the timeline and right-hand pseudo-GT. No
intersection with old GenHand H5 start frames or 61-frame packaging is used.
`extract` is CPU/data I/O only; `pack` needs first-frame DA3 depth beforehand.
All artifacts are isolated from the training views and previous evaluations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE = ROOT.parent
DATA = BASE / "gen_hand_offline_data/gen_hand"
VIEW = DATA / "staging/holoassist_lt120_clean_no_latentact_tasks_test_20260915"
DEFAULT_OUT = BASE / "gen_hand_eval_data/holoassist_latentact_shared_native30_20261107"
SCHEMA = "holoassist_shared_native30_v1"
WINDOW = 30


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def action_key(row):
    return (row["video_name"], row["action_start_source_frame"],
            row["action_end_source_frame"], row["verb"], row["noun"])


def overlap_rows(row, train_by_video, length=WINDOW):
    # Conservative inclusive endpoint audit, including neighbouring actions.
    start, end = int(row["contact_start"]), int(row["contact_start"]) + length - 1
    return [r["rel_file"] for r in train_by_video.get(row["video_name"], ())
            if max(start, r.get("training_first_source_frame", r["action_start_source_frame"])) <=
            min(end, r.get("training_last_source_frame", r["action_end_source_frame"]))]


def camera_filter(cam_t, mean, std):
    return bool(not np.any(np.abs(np.asarray(cam_t, dtype=np.float64) - mean) > std))


def finite_contact(value):
    points = np.asarray(value, dtype=np.float32).reshape(-1, 3)
    if not points.size or not np.isfinite(points).all():
        return None
    return points.mean(axis=0)


def inputs(args):
    settings = read_json(args.settings)
    memberships = [int(i) for split in ("train", "val", "test")
                   for i in settings["tasks"][split]]
    if len(set(memberships)) != len(memberships):
        raise ValueError("LatentAct task split IDs overlap")
    test = read_jsonl(args.training_view / "reports/latentact_tasks_test_identities.jsonl")
    if {r["latentact_global_id"] for r in test} != set(settings["tasks"]["test"]):
        raise ValueError("Cached test identities disagree with settings")
    all_train = read_jsonl(args.training_view / "reports/actions.jsonl")
    train = [r for r in all_train if r["status"] == "accepted"]
    train_manifest = read_jsonl(args.training_view / "manifests/train.jsonl")
    expected = {str(Path(r["source_path"]).resolve()) for r in train_manifest}
    actual = {str(Path(r["source_h5"]).resolve()) for r in train}
    if expected != actual or len(train) != len(train_manifest):
        raise ValueError("Training action audit does not match actual training manifest")
    canonical_train_path = args.manifest_root / "train.json"
    selection = read_json(args.training_view / "selection.json")
    if digest(canonical_train_path) != selection["sha256"]["canonical_manifest"]:
        raise ValueError("Canonical training frames changed since training-view creation")
    canonical_train = {f"seq_{r['seq_idx']}.h5": r
                       for r in read_json(canonical_train_path)["records"]}
    by_video = defaultdict(list)
    for row in train:
        canonical = canonical_train[row["rel_file"]]
        # Include actual resampled frame endpoints, which can extend one frame
        # beyond annotation boundaries. This is deliberately conservative.
        row["training_first_source_frame"] = min(row["action_start_source_frame"], canonical["first_source_frame"])
        row["training_last_source_frame"] = max(row["action_end_source_frame"], canonical["last_source_frame"])
        by_video[row["video_name"]].append(row)
    sources, old_depth = {}, {}
    for split in ("train", "val"):
        manifest = read_json(args.manifest_root / f"{split}.json")
        sources.update(manifest["video_sources"])
        for r in manifest["records"]:
            old_depth[(r["video_name"], int(r["first_source_frame"]))] = (
                args.existing_depth_root / r["depth_rel_path"])
    annotation = read_json(args.annotation)
    video_fps = {r["video_name"]: float(r["videoMetadata"]["video"]["fps"])
                 for r in annotation}
    fingerprints = {str(p.resolve()): digest(p) for p in (
        args.settings, args.annotation,
        args.training_view / "reports/latentact_tasks_test_identities.jsonl",
        args.training_view / "reports/actions.jsonl",
        args.training_view / "manifests/train.jsonl",
        args.contact_root / "load_order.json")}
    return test, train, by_video, sources, old_depth, video_fps, fingerprints


def extract(args):
    from dataset.holoassist import parse_intrinsics

    test, train, by_video, sources, old_depth, fps_by_video, fingerprints = inputs(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    source_stamp = []
    filenames = read_json(args.contact_root / "load_order.json")["holo"]
    for name in filenames:
        stat = (args.contact_root / name).stat()
        source_stamp.append({"name": name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    provenance = {"schema": SCHEMA, "inputs_sha256": fingerprints,
                  "contact_files": source_stamp, "window_frames": WINDOW}
    stamp = args.output_root / "provenance.json"
    if stamp.exists() and read_json(stamp) != provenance:
        raise ValueError("Inputs changed: choose a new output directory")
    atomic_json(stamp, provenance)
    train_keys = {action_key(r) for r in train}
    by_file = defaultdict(list)
    for r in test:
        by_file[r["contact_file"]].append(r)
    records, rejected, cam_arrays = [], [], {}
    total_count, camera_count = 0, 0
    camera_sum, camera_sumsq = np.zeros(3), np.zeros(3)
    for file_number, name in enumerate(filenames, 1):
        print(f"[extract {file_number}/{len(filenames)}] {name}", flush=True)
        with (args.contact_root / name).open("rb") as stream:
            payload = pickle.load(stream)
        count = len(payload["names"])
        for row in by_file.get(name, ()):
            index, gid = row["contact_index"], row["latentact_global_id"]
            if total_count + index != gid:
                raise ValueError(f"Contact load order changed for {gid}")
            if (str(payload["names"][index]) != row["video_name"] or
                    str(payload["tasks"][index]) != row["caption"] or
                    list(map(int, payload["ranges"][index])) !=
                    [row["contact_start"], row["contact_end"]]):
                raise ValueError(f"Cached contact identity changed for {gid}")
            cam = np.asarray(payload["cam_t"][index], dtype=np.float64).reshape(-1, 3)
            if not len(cam) or not np.isfinite(cam).all():
                raise ValueError(f"Invalid released camera translations for {gid}")
            camera_count += len(cam)
            camera_sum += cam.sum(0)
            camera_sumsq += np.square(cam).sum(0)
            native_length = len(payload["thetas"][index])
            reasons = []
            if native_length < WINDOW:
                reasons.append("native_length_below_30")
            if action_key(row) in train_keys:
                reasons.append("action_present_in_ghm_training")
            overlaps = overlap_rows(row, by_video, min(WINDOW, native_length))
            if overlaps:
                reasons.append("source_frames_overlap_ghm_training")
            video = row["video_name"]
            video_path = args.dataset_root / "video_pitch_shifted" / video / "Export_py/Video_pitchshift.mp4"
            intrinsics = args.dataset_root / "cam_info" / video / "Export_py/Video/Intrinsics.txt"
            if not video_path.is_file() or not intrinsics.is_file():
                reasons.append("missing_video_or_intrinsics")
            centroid = finite_contact(payload["contacts"][index][0]) if len(payload["contacts"][index]) else None
            if centroid is None:
                reasons.append("invalid_first_frame_contact")
            if reasons:
                rejected.append({**row, "native_length": native_length, "reasons": reasons,
                                 "overlapping_train_files": overlaps})
                continue
            K, image_size = parse_intrinsics(intrinsics)
            uvh = K @ centroid
            uv = uvh[:2] / uvh[2] if uvh[2] > 0 else np.array([np.nan, np.nan])
            if not np.isfinite(uv).all() or not (0 <= uv[0] < image_size[0] and 0 <= uv[1] < image_size[1]):
                rejected.append({**row, "reasons": ["contact_outside_image"]})
                continue
            arrays = {k: np.asarray(payload[k][index][:WINDOW], dtype=np.float32)
                      for k in ("thetas", "betas", "joints_cam", "joints_ref", "rel_c2c", "cam_t")}
            if any(len(a) != WINDOW or not np.isfinite(a).all() for a in arrays.values()):
                rejected.append({**row, "reasons": ["incomplete_or_nonfinite_native_gt"]})
                continue
            rel = arrays["rel_c2c"]
            if rel.shape != (WINDOW, 4, 4) or not np.allclose(rel[0], np.eye(4), atol=1e-4):
                rejected.append({**row, "reasons": ["invalid_released_camera_reference"]})
                continue
            fps = fps_by_video[video]
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid source FPS: {video}")
            frame_ids = int(row["contact_start"]) + np.arange(WINDOW, dtype=np.int64)
            native_path = args.output_root / "native" / f"seq_{gid}.npz"
            native_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = native_path.with_name(f".{native_path.name}.{os.getpid()}.tmp")
            try:
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, **arrays, source_frame_indices=frame_ids,
                                        contact_centroid=centroid, K_fullimg=K)
                os.replace(temporary, native_path)
            finally:
                temporary.unlink(missing_ok=True)
            depth_rel = f"test/{video}/{int(frame_ids[0]):06d}.npy"
            depth_path = args.output_root / "depth" / depth_rel
            cached = old_depth.get((video, int(frame_ids[0])))
            if cached is not None and cached.is_file() and not depth_path.exists():
                depth_path.parent.mkdir(parents=True, exist_ok=True)
                depth_path.symlink_to(cached.resolve())
            record = {**row, "seq_id": gid, "condition_id": f"seq_{gid}",
                      "latentact_split": "tasks/test", "latentact_motion_length": native_length,
                      "contact_file": str((args.contact_root / name).resolve()),
                      "length": WINDOW, "fps": fps, "source_fps": fps,
                      "source_frame_indices": frame_ids.tolist(), "native_npz": str(native_path),
                      "video_path": str(video_path), "intrinsics_path": str(intrinsics),
                      "K_fullimg": K.tolist(), "image_width": image_size[0], "image_height": image_size[1],
                      "depth_rel_path": depth_rel, "depth_available": depth_path.is_file(),
                      "latentact_contact_centroid_m": centroid.tolist(), "contact_pixel": uv.tolist(),
                      "genhand_train_video_overlap": video in by_video,
                      "training_action_overlap": False, "training_frame_overlap": False,
                      "gt_source": "released_latentact_holoassist_right_hand",
                      "gt_left_hand_available": False,
                      "source_video_group": video,
                      "source_action_group": f"{video}:{row['action_start_source_frame']}-{row['action_end_source_frame']}:{row['caption']}",
                      "latentact_text": row["caption"], "genhand_text": row["caption"]}
            records.append(record)
            cam_arrays[gid] = cam.copy()
        total_count += count
        del payload
        gc.collect()
    settings = read_json(args.settings)
    if set(i for s in ("train", "val", "test") for i in settings["tasks"][s]) != set(range(total_count)):
        raise ValueError("Released records do not match split membership")
    mean = camera_sum / camera_count
    std = np.sqrt(np.maximum(camera_sumsq / camera_count - mean ** 2, 0))
    for row in records:
        row["latentact_official_cam_filter_pass"] = camera_filter(cam_arrays[row["seq_id"]], mean, std)
    records.sort(key=lambda r: r["seq_id"])
    strict = [r for r in records if r["latentact_official_cam_filter_pass"]]
    manifest = {"schema": SCHEMA, "protocol": "one_native_30_frame_window_at_released_test_start",
                "is_official_latentact_benchmark": False,
                "sampling_note": "one action-start window per test record; not stride-1 enumeration",
                "status": "native_inputs_ready_h5_preprocessing_pending",
                "training_manifest": str(args.training_view / "manifests/train.jsonl"),
                "records": strict, "selected_count": len(strict)}
    atomic_json(args.output_root / "candidates.json", {**manifest, "records": records, "selected_count": len(records)})
    atomic_json(args.output_root / "selected_native.json", manifest)
    atomic_json(args.output_root / "rejected.json", rejected)
    depth_files = [{"rel_path": r["depth_rel_path"], "video_path": r["video_path"],
                    "source_frame_index": r["source_frame_indices"][0], "cam_in": r["K_fullimg"],
                    "image_width": r["image_width"], "image_height": r["image_height"],
                    "join_keys": [r["condition_id"]]} for r in strict]
    # Several released records can share a starting frame; infer it only once.
    depth_files = list({r["rel_path"]: r for r in depth_files}.values())
    atomic_json(args.output_root / "da3_manifest.json", {
        "schema_version": "holoassist_fine_hamer_pseudogt_v1", "stage": "fine_clip_manifest",
        "da3_files": depth_files})
    summary = {"schema": SCHEMA, "test_records": len(test), "ghm_training_clips": len(train),
               "eligible_before_camera_filter": len(records), "selected_native30": len(strict),
               "selected_unique_actions": len({r['source_action_group'] for r in strict}),
               "selected_unique_videos": len({r['video_name'] for r in strict}),
               "seen_video_records": sum(r["genhand_train_video_overlap"] for r in strict),
               "unseen_video_records": sum(not r["genhand_train_video_overlap"] for r in strict),
               "reused_exact_frame_depths": sum(r["depth_available"] for r in depth_files_to_records(strict)),
               "unique_depth_frames": len(depth_files),
               "rejection_reasons": dict(Counter(reason for r in rejected for reason in r["reasons"])),
               "camera_filter_rejections": len(records) - len(strict),
               "official_cam_t_mean_m": mean.tolist(), "official_cam_t_std_m": std.tolist(),
               "materialized_h5": 0, "status": manifest["status"]}
    atomic_json(args.output_root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def depth_files_to_records(records):
    return list({r["depth_rel_path"]: r for r in records}.values())


def check(args):
    _, train, by_video, _, _, _, fingerprints = inputs(args)
    provenance = read_json(args.output_root / "provenance.json")
    if provenance["inputs_sha256"] != fingerprints:
        raise ValueError("Frozen source/training manifests changed")
    for item in provenance["contact_files"]:
        stat = (args.contact_root / item["name"]).stat()
        if stat.st_size != item["bytes"] or stat.st_mtime_ns != item["mtime_ns"]:
            raise ValueError(f"Released contact input changed: {item['name']}")
    selected = read_json(args.output_root / "selected_native.json")
    train_keys = {action_key(r) for r in train}
    if not selected["records"]:
        raise ValueError("No selected shared windows")
    for row in selected["records"]:
        if action_key(row) in train_keys or overlap_rows(row, by_video):
            raise ValueError(f"Training overlap: {row['seq_id']}")
        with np.load(row["native_npz"], allow_pickle=False) as native:
            expected = np.arange(row["contact_start"], row["contact_start"] + WINDOW)
            if not np.array_equal(native["source_frame_indices"], expected):
                raise ValueError(f"Native window changed: {row['seq_id']}")
            for key in ("thetas", "betas", "joints_cam", "joints_ref", "cam_t", "rel_c2c"):
                if len(native[key]) != WINDOW or not np.isfinite(native[key]).all():
                    raise ValueError(f"Invalid {key}: {row['seq_id']}")
    print(f"[checked] {len(selected['records'])} native shared windows; train action/frame overlap=0", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("extract", "check", "pack", "validate"))
    for name, default in (
        ("output-root", DEFAULT_OUT), ("training-view", VIEW),
        ("settings", DATA / "source_metadata/latentact/settings.json"),
        ("contact-root", DATA / "source_metadata/latentact/holo_contact_dir"),
        ("annotation", DATA / "source_metadata/holoassist/data-annotation-trainval-v1_1.json"),
        ("manifest-root", ROOT / ".cache/holoassist/manifests"),
        ("existing-depth-root", DATA / "da3/holoassist"),
        ("dataset-root", Path("/inspire/dataset/holoassist/v1/HoloAssit")),
        ("mano-root", ROOT / "assets/mano_v1_2"),
    ):
        p.add_argument(f"--{name}", type=Path, default=default)
    p.add_argument("--limit", type=int, default=None, help="Pack smoke test only; never changes the frozen selection")
    return p.parse_args()


def main():
    args = parse_args()
    if args.stage == "extract":
        extract(args)
    elif args.stage == "check":
        check(args)
    else:
        from script.pack_holoassist_shared_test import pack, validate
        (pack if args.stage == "pack" else validate)(args)


if __name__ == "__main__":
    main()
