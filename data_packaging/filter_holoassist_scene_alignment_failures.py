#!/usr/bin/env python3
"""Remove explicitly approved DA3 scene-alignment failures from manifests."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_DIR = ROOT / ".cache/holoassist/manifests"
DEFAULT_REPORT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6/holoassist"
)
SCHEMA_VERSION = "holoassist_fine_hamer_pseudogt_v1"
FILTER_SCHEMA = "holoassist_scene_alignment_filter_v1"
ALLOWED_ERROR_MARKERS = (
    "DA3 alignment failed: Insufficient valid joints:",
    "first-frame joints for DA3 alignment",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter HoloAssist clips rejected only because their first-frame "
            "HaMeR points cannot provide at least three DA3 scale anchors."
        )
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=DEFAULT_MANIFEST_DIR,
    )
    parser.add_argument(
        "--report-root",
        type=Path,
        default=DEFAULT_REPORT_ROOT,
    )
    parser.add_argument(
        "--split",
        action="append",
        choices=("train", "val"),
        dest="splits",
        help="Split to process; repeat as needed. Defaults to train and val.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write filtered manifests. Without this flag, only audit.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def collect_failures(
    report_root: Path,
    split: str,
) -> tuple[list[Path], dict[str, dict[str, Any]]]:
    paths = sorted(
        report_root.glob(f"_holoassist_build_{split}_shard_*.json")
    )
    if not paths:
        raise FileNotFoundError(
            f"No HoloAssist build reports for split={split} under {report_root}"
        )
    failures: dict[str, dict[str, Any]] = {}
    for path in paths:
        report = load_json(path)
        if str(report.get("split")) != split:
            raise ValueError(f"{path}: split mismatch")
        for failure in report.get("failures", []):
            join_key = str(failure["join_key"])
            error = str(failure["error"])
            if not any(marker in error for marker in ALLOWED_ERROR_MARKERS):
                raise ValueError(
                    f"{path}: refusal to auto-filter non-alignment failure "
                    f"{join_key}: {error}"
                )
            if join_key in failures:
                raise ValueError(f"Duplicate failed join_key={join_key}")
            failures[join_key] = {
                "seq_idx": int(failure["seq_idx"]),
                "join_key": join_key,
                "error": error,
                "source_report": str(path.resolve()),
            }
    return paths, failures


def recompute_summary(
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    da3_files: list[dict[str, Any]],
    rejected_count: int,
) -> dict[str, Any]:
    result = copy.deepcopy(summary)
    result.update(
        {
            "accepted_clips": len(records),
            "packed_frames": sum(int(record["length"]) for record in records),
            "left_valid_frames": sum(
                int(record["left_valid_frames"]) for record in records
            ),
            "right_valid_frames": sum(
                int(record["right_valid_frames"]) for record in records
            ),
            "any_valid_frames": sum(
                int(record["any_valid_frames"]) for record in records
            ),
            "both_valid_frames": sum(
                int(record["both_valid_frames"]) for record in records
            ),
            "selected_videos": len(
                {str(record["video_name"]) for record in records}
            ),
            "unique_da3_frames": len(da3_files),
            "scene_alignment_rejected_clips": rejected_count,
        }
    )
    return result


def filter_manifest(
    manifest: dict[str, Any],
    *,
    manifest_path: Path,
    report_paths: list[Path],
    failures: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{manifest_path}: unsupported schema")
    split = str(manifest["split"])
    records = list(manifest.get("records", []))
    records_by_key = {str(record["join_key"]): record for record in records}
    if len(records_by_key) != len(records):
        raise ValueError(f"{manifest_path}: duplicate record join keys")

    existing_filter = manifest.get("scene_alignment_filter")
    if existing_filter is not None:
        existing_keys = {
            str(item["join_key"])
            for item in existing_filter.get("rejected_records", [])
        }
        if existing_keys != set(failures):
            raise ValueError(
                f"{manifest_path}: existing scene filter does not match reports"
            )
        if existing_keys.intersection(records_by_key):
            raise ValueError(
                f"{manifest_path}: rejected records still remain in manifest"
            )
        return manifest, {
            "split": split,
            "status": "already_filtered",
            "rejected_clips": len(existing_keys),
            "retained_clips": len(records),
            "retained_frames": sum(int(record["length"]) for record in records),
        }

    missing = set(failures).difference(records_by_key)
    if missing:
        raise ValueError(
            f"{manifest_path}: failed keys are absent before filtering: "
            f"{sorted(missing)[:10]}"
        )
    for key, failure in failures.items():
        if int(records_by_key[key]["seq_idx"]) != int(failure["seq_idx"]):
            raise ValueError(f"{manifest_path}: seq_idx mismatch for {key}")

    retained_records = [
        record for record in records if str(record["join_key"]) not in failures
    ]
    retained_keys = {str(record["join_key"]) for record in retained_records}
    retained_videos = {
        str(record["video_name"]) for record in retained_records
    }

    retained_da3: list[dict[str, Any]] = []
    for item in manifest.get("da3_files", []):
        join_keys = [
            str(key)
            for key in item.get("join_keys", [])
            if str(key) in retained_keys
        ]
        if not join_keys:
            continue
        copied = copy.deepcopy(item)
        copied["join_keys"] = sorted(join_keys)
        retained_da3.append(copied)

    da3_join_keys = {
        str(key)
        for item in retained_da3
        for key in item.get("join_keys", [])
    }
    if da3_join_keys != retained_keys:
        raise ValueError(
            f"{manifest_path}: DA3 join mismatch after filtering "
            f"missing={len(retained_keys - da3_join_keys)} "
            f"extra={len(da3_join_keys - retained_keys)}"
        )

    retained_sources = {
        name: copy.deepcopy(source)
        for name, source in manifest.get("video_sources", {}).items()
        if str(name) in retained_videos
    }
    if set(retained_sources) != retained_videos:
        raise ValueError(f"{manifest_path}: missing retained video source")

    rejected_records = []
    for key in sorted(failures, key=lambda value: int(failures[value]["seq_idx"])):
        record = records_by_key[key]
        failure = failures[key]
        rejected_records.append(
            {
                "seq_idx": int(record["seq_idx"]),
                "join_key": key,
                "video_name": str(record["video_name"]),
                "length": int(record["length"]),
                "depth_rel_path": str(record["depth_rel_path"]),
                "error": str(failure["error"]),
                "source_report": str(failure["source_report"]),
            }
        )

    output = copy.deepcopy(manifest)
    output["records"] = retained_records
    output["da3_files"] = retained_da3
    output["video_sources"] = retained_sources
    output["summary"] = recompute_summary(
        output.get("summary", {}),
        retained_records,
        retained_da3,
        len(rejected_records),
    )
    output["scene_alignment_filter"] = {
        "schema_version": FILTER_SCHEMA,
        "criterion": (
            "exclude clips whose first-frame HaMeR projection supplies fewer "
            "than 3 valid DA3 scale anchors"
        ),
        "preserve_seq_idx_and_join_key": True,
        "source_build_reports": [
            str(path.resolve()) for path in report_paths
        ],
        "rejected_count": len(rejected_records),
        "rejected_frames": sum(
            int(record["length"]) for record in rejected_records
        ),
        "rejected_records": rejected_records,
    }

    return output, {
        "split": split,
        "status": "filtered",
        "rejected_clips": len(rejected_records),
        "rejected_frames": sum(
            int(record["length"]) for record in rejected_records
        ),
        "retained_clips": len(retained_records),
        "retained_frames": sum(
            int(record["length"]) for record in retained_records
        ),
        "retained_da3_frames": len(retained_da3),
    }


def main() -> int:
    args = parse_args()
    splits = args.splits or ["train", "val"]
    reports: list[dict[str, Any]] = []
    pending_writes: list[tuple[Path, dict[str, Any]]] = []
    for split in splits:
        manifest_path = args.manifest_dir / f"{split}.json"
        manifest = load_json(manifest_path)
        report_paths, failures = collect_failures(args.report_root, split)
        filtered, audit = filter_manifest(
            manifest,
            manifest_path=manifest_path,
            report_paths=report_paths,
            failures=failures,
        )
        reports.append(audit)
        if audit["status"] == "filtered":
            pending_writes.append((manifest_path, filtered))

    print(json.dumps(reports, indent=2))
    if not args.write:
        print("Dry run only; pass --write to update canonical manifests.")
        return 0

    for manifest_path, filtered in pending_writes:
        backup = manifest_path.with_name(
            f"{manifest_path.stem}.before_scene_alignment_filter.json"
        )
        if backup.exists():
            raise FileExistsError(
                f"Refusing to replace existing manifest backup: {backup}"
            )
        shutil.copy2(manifest_path, backup)
        atomic_write_json(manifest_path, filtered)
        print(f"Wrote {manifest_path}; backup={backup}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
