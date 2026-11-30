#!/usr/bin/env python3
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


SIDES = ("left", "right")
PARAM_GROUPS = ("mano_params_c", "mano_params_w")
PARAM_KEYS = ("pose", "shape", "global_orient", "transl")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--h5-root", type=Path, required=True)
    p.add_argument("--processed-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def all_zero_slots(f):
    frame_count = f["mano_params_c/pose"].shape[0]
    result = np.ones((frame_count, len(SIDES)), dtype=bool)
    for group in PARAM_GROUPS:
        for key in PARAM_KEYS:
            value = np.asarray(f[f"{group}/{key}"])
            result &= np.all(value == 0, axis=-1)
    return result


def raw_mano_status(hand):
    if not isinstance(hand, dict):
        return False, "raw_side_absent"
    mano = hand.get("mano_pose")
    if not isinstance(mano, dict):
        return False, "raw_mano_pose_absent"
    wrist = mano.get("wrist_xform")
    theta = mano.get("thetas")
    if not isinstance(wrist, list) or len(wrist) < 6:
        return False, "raw_wrist_xform_invalid"
    if not isinstance(theta, list) or len(theta) == 0:
        return False, "raw_thetas_invalid"
    try:
        finite = np.isfinite(np.asarray(wrist[:6], np.float64)).all()
        finite &= np.isfinite(np.asarray(theta, np.float64)).all()
    except (TypeError, ValueError):
        finite = False
    return (True, "raw_mano_valid") if finite else (False, "raw_mano_nonfinite")


def load_manifest(processed_root, sequence_id):
    path = processed_root / sequence_id / "frame_manifest.json"
    with path.open() as fp:
        manifest = json.load(fp)
    return path, manifest, {int(x["frame_idx"]): x for x in manifest["frames"]}


def resolve_hands_path(processed_root, sequence_id, frame):
    original = Path(frame.get("hands_json", ""))
    if original.exists():
        return original
    candidate = processed_root / sequence_id / "processed_hands" / original.name
    if candidate.exists():
        return candidate
    return candidate


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    summary = Counter()
    by_split = defaultdict(Counter)
    h5_paths = sorted(args.h5_root.glob("*/*.h5"))

    for file_num, h5_path in enumerate(h5_paths, 1):
        split = h5_path.parent.name
        with h5py.File(h5_path, "r") as f:
            sequence_id = str(f["meta"].attrs["sequence_id"])
            raw_frame_ids = np.asarray(f["meta/raw_frame_ids"])
            timestamps = np.asarray(f["meta/raw_timestamp_ns"])
            valid_mask = np.asarray(f["mask/hand_valid_mask"])
            zero_slots = all_zero_slots(f)
            manifest_path, manifest, frame_map = load_manifest(args.processed_root, sequence_id)
            for local_idx, raw_frame_id in enumerate(raw_frame_ids.tolist()):
                frame = frame_map.get(int(raw_frame_id))
                if frame is None:
                    summary["manifest_frame_missing"] += 2
                    continue
                hands_path = None
                hands = None
                for side_idx, side in enumerate(SIDES):
                    is_zero = bool(zero_slots[local_idx, side_idx])
                    if not is_zero:
                        summary["h5_slot_nonzero"] += 1
                        by_split[split]["h5_slot_nonzero"] += 1
                        continue
                    summary["h5_slot_zero"] += 1
                    by_split[split]["h5_slot_zero"] += 1
                    if hands is None:
                        hands_path = resolve_hands_path(args.processed_root, sequence_id, frame)
                        if hands_path.exists():
                            with hands_path.open() as fp:
                                hands = json.load(fp)
                        else:
                            hands = {}
                    hand = hands.get(side)
                    raw_valid, raw_reason = raw_mano_status(hand)
                    box = hand.get("boxes_amodal", {}).get("214-1") if isinstance(hand, dict) else None
                    vis = hand.get("visibilities_modeled", {}).get("214-1") if isinstance(hand, dict) else None
                    other_box_cameras = []
                    if isinstance(hand, dict):
                        other_box_cameras = sorted(
                            str(k) for k, v in hand.get("boxes_amodal", {}).items()
                            if k != "214-1" and v is not None
                        )
                    if raw_valid and box is None:
                        category = "TARGET_raw_mano_valid_bbox214_missing_h5_zero"
                    elif raw_valid:
                        category = "ANOMALY_raw_mano_valid_bbox214_present_h5_zero"
                    else:
                        category = raw_reason
                    summary[category] += 1
                    by_split[split][category] += 1
                    records.append({
                        "category": category,
                        "split": split,
                        "seq_idx": int(f["meta"].attrs["seq_idx"]),
                        "h5_path": str(h5_path),
                        "sequence_id": sequence_id,
                        "hot3d_sequence_id": str(f["meta"].attrs.get("hot3d_sequence_id", "")),
                        "local_frame_idx": local_idx,
                        "raw_frame_id": int(raw_frame_id),
                        "raw_timestamp_ns_h5": int(timestamps[local_idx]),
                        "raw_timestamp_ns_manifest": int(frame["timestamp_ns"]),
                        "side": side,
                        "side_idx": side_idx,
                        "h5_hand_valid": bool(valid_mask[local_idx, side_idx]),
                        "bbox_214": box,
                        "visibility_214": vis,
                        "other_box_cameras": other_box_cameras,
                        "manifest_path": str(manifest_path),
                        "hands_json": str(hands_path),
                        "cameras_json_manifest_value": str(frame.get("cameras_json", "")),
                        "undistort_image_manifest_value": str(frame.get("undistort_image", "")),
                    })
        if file_num % 100 == 0:
            print(f"scanned {file_num}/{len(h5_paths)} h5 files", flush=True)

    records.sort(key=lambda x: (x["split"], x["seq_idx"], x["local_frame_idx"], x["side_idx"]))
    target = [x for x in records if x["category"].startswith("TARGET_")]
    csv_path = args.output_dir / "all_zero_slots_with_raw_metadata.csv"
    if records:
        with csv_path.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    target_path = args.output_dir / "target_offimage_raw_mano.jsonl"
    with target_path.open("w") as fp:
        for record in target:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")

    target_sequences = Counter((x["split"], x["seq_idx"], x["sequence_id"]) for x in target)
    report = {
        "h5_root": str(args.h5_root),
        "processed_root": str(args.processed_root),
        "h5_file_count": len(h5_paths),
        "summary": dict(summary),
        "by_split": {k: dict(v) for k, v in sorted(by_split.items())},
        "target_record_count": len(target),
        "target_sequence_count": len(target_sequences),
        "target_by_side": dict(Counter(x["side"] for x in target)),
        "largest_target_sequences": [
            {"split": k[0], "seq_idx": k[1], "sequence_id": k[2], "count": v}
            for k, v in target_sequences.most_common(30)
        ],
        "outputs": {"all_zero_slots_csv": str(csv_path), "target_jsonl": str(target_path)},
    }
    report_path = args.output_dir / "summary.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
