#!/usr/bin/env python3
"""Merge and validate a complete set of HoloAssist manifest shards."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "holoassist_fine_hamer_pseudogt_v1"
MATCH_KEYS = (
    "schema_version",
    "stage",
    "split",
    "target_fps",
    "min_frames",
    "correct_only",
    "max_beta_norm",
    "dataset_root",
    "annotation_path",
    "split_root",
    "hamer_root",
    "left_rotation_conversion",
    "left_beta_conversion",
    "side_order",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge one complete set of HoloAssist manifest shards."
    )
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-empty-hand-frames",
        action="store_true",
        help=(
            "Keep clips containing internal frames with neither hand valid. "
            "By default merged manifests require at least one HaMeR hand per frame."
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Manifest root must be a dict: {path}")
    return value


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def merge_manifests(
    paths: list[Path],
    *,
    require_any_hand_every_frame: bool = True,
) -> dict[str, Any]:
    manifests = [load_json(path) for path in paths]
    if not manifests:
        raise ValueError("No manifests supplied")
    first = manifests[0]
    if first.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported manifest schema: {paths[0]}")
    for path, manifest in zip(paths[1:], manifests[1:]):
        for key in MATCH_KEYS:
            if manifest.get(key) != first.get(key):
                raise ValueError(
                    f"{path}: {key} differs from the first manifest: "
                    f"{manifest.get(key)!r} != {first.get(key)!r}"
                )
    source_strict_modes = {
        bool(manifest.get("require_any_hand_every_frame", False))
        for manifest in manifests
    }
    if len(source_strict_modes) != 1:
        raise ValueError("Manifest shards disagree on strict per-frame HaMeR mode")
    if not require_any_hand_every_frame and True in source_strict_modes:
        raise ValueError(
            "Cannot restore clips with empty-hand frames from already-strict shards"
        )

    expected_shards = int(first["num_shards"])
    if any(int(value["num_shards"]) != expected_shards for value in manifests):
        raise ValueError("Manifests disagree on num_shards")
    shard_ids = [int(value["shard_id"]) for value in manifests]
    if sorted(shard_ids) != list(range(expected_shards)):
        raise ValueError(
            f"Expected shard ids {list(range(expected_shards))}, got {sorted(shard_ids)}"
        )
    ordered = [
        manifest
        for _, manifest in sorted(
            zip(shard_ids, manifests),
            key=lambda pair: pair[0],
        )
    ]

    records_by_seq: dict[int, dict[str, Any]] = {}
    joins: set[str] = set()
    video_sources: dict[str, Any] = {}
    da3_by_path: dict[str, dict[str, Any]] = {}
    scan_errors: list[dict[str, Any]] = []
    filtered_internal_hamer_gaps = 0
    for manifest in ordered:
        scan_errors.extend(manifest.get("scan_errors", []))
        for name, source in manifest.get("video_sources", {}).items():
            if name in video_sources and video_sources[name] != source:
                raise ValueError(f"Conflicting video source metadata: {name}")
            video_sources[name] = source
        for record in manifest.get("records", []):
            seq_idx = int(record["seq_idx"])
            join_key = str(record["join_key"])
            if seq_idx in records_by_seq:
                raise ValueError(f"Duplicate seq_idx={seq_idx}")
            if join_key in joins:
                raise ValueError(f"Duplicate join_key={join_key}")
            if int(record["length"]) < int(first["min_frames"]):
                raise ValueError(f"{join_key}: clip is too short")
            all_frames_have_any_hand = int(record.get("any_valid_frames", -1)) == int(
                record["length"]
            )
            if require_any_hand_every_frame and not all_frames_have_any_hand:
                filtered_internal_hamer_gaps += 1
                continue
            record = dict(record)
            record["all_frames_have_any_hand"] = all_frames_have_any_hand
            records_by_seq[seq_idx] = record
            joins.add(join_key)
        for item in manifest.get("da3_files", []):
            rel_path = str(item["rel_path"])
            if rel_path in da3_by_path:
                previous = da3_by_path[rel_path]
                comparable_keys = (
                    "rgb_uri",
                    "video_path",
                    "video_name",
                    "source_frame_index",
                    "cam_in",
                    "image_width",
                    "image_height",
                )
                if any(previous.get(key) != item.get(key) for key in comparable_keys):
                    raise ValueError(f"Conflicting DA3 entry: {rel_path}")
                previous["join_keys"] = sorted(
                    set(previous.get("join_keys", [])) | set(item.get("join_keys", []))
                )
            else:
                da3_by_path[rel_path] = dict(item)

    records = [records_by_seq[key] for key in sorted(records_by_seq)]
    selected_video_names = {str(record["video_name"]) for record in records}
    video_sources = {
        key: value
        for key, value in video_sources.items()
        if key in selected_video_names
    }
    da3_files = []
    for key in sorted(da3_by_path):
        item = dict(da3_by_path[key])
        item["join_keys"] = sorted(
            str(join_key)
            for join_key in item.get("join_keys", [])
            if str(join_key) in joins
        )
        if item["join_keys"]:
            da3_files.append(item)
    referenced_joins = {
        str(join_key) for item in da3_files for join_key in item.get("join_keys", [])
    }
    if referenced_joins != joins:
        missing = sorted(joins - referenced_joins)
        extra = sorted(referenced_joins - joins)
        raise ValueError(
            f"DA3/clip join inventory mismatch: missing={missing[:10]}, extra={extra[:10]}"
        )

    first_summary = first.get("summary", {})
    global_summary_keys = (
        "split_videos_in_annotation",
        "fine_events",
        "fine_events_too_short_before_hamer",
        "incorrect_fine_events",
        "videos_missing_resources",
        "fine_events_missing_resources",
        "eligible_before_hamer",
    )
    for key in global_summary_keys:
        values = {manifest.get("summary", {}).get(key, 0) for manifest in ordered}
        if len(values) != 1:
            raise ValueError(f"Shard summaries disagree on {key}: {values}")
    summary = {key: first_summary.get(key, 0) for key in global_summary_keys}
    summary.update(
        {
            "fine_events_too_short_after_hamer": sum(
                int(
                    value.get("summary", {}).get("fine_events_too_short_after_hamer", 0)
                )
                for value in ordered
            ),
            "fine_events_without_hamer": sum(
                int(value.get("summary", {}).get("fine_events_without_hamer", 0))
                for value in ordered
            ),
            "fine_events_with_internal_hamer_gaps": sum(
                int(
                    value.get("summary", {}).get(
                        "fine_events_with_internal_hamer_gaps", 0
                    )
                )
                for value in ordered
            )
            + filtered_internal_hamer_gaps,
            "selected_videos": len(video_sources),
            "accepted_clips": len(records),
            "packed_frames": sum(int(value["length"]) for value in records),
            "left_valid_frames": sum(
                int(value["left_valid_frames"]) for value in records
            ),
            "right_valid_frames": sum(
                int(value["right_valid_frames"]) for value in records
            ),
            "any_valid_frames": sum(
                int(value["any_valid_frames"]) for value in records
            ),
            "both_valid_frames": sum(
                int(value["both_valid_frames"]) for value in records
            ),
            "unique_da3_frames": len(da3_files),
            "scan_error_videos": len(scan_errors),
        }
    )
    if (
        summary["eligible_before_hamer"]
        - summary["fine_events_too_short_after_hamer"]
        - summary["fine_events_without_hamer"]
        - summary["fine_events_with_internal_hamer_gaps"]
        != summary["accepted_clips"]
    ):
        raise ValueError("Merged accepted-clip accounting does not close")

    payload = dict(first)
    payload.update(
        {
            "num_shards": 1,
            "shard_id": 0,
            "require_any_hand_every_frame": require_any_hand_every_frame,
            "source_manifest_shards": [str(path.resolve()) for path in paths],
            "summary": summary,
            "scan_errors": scan_errors,
            "video_sources": {key: video_sources[key] for key in sorted(video_sources)},
            "records": records,
            "da3_files": da3_files,
        }
    )
    return payload


def main() -> int:
    args = parse_args()
    payload = merge_manifests(
        args.inputs,
        require_any_hand_every_frame=not args.allow_empty_hand_frames,
    )
    atomic_write_json(args.output, payload)
    print(json.dumps(payload["summary"], indent=2))
    print(f"Merged manifest: {args.output.resolve()}")
    return 1 if payload["summary"]["scan_error_videos"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
