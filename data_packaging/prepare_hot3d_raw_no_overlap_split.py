#!/usr/bin/env python3
"""Build a recording-level HOT3D raw split compatible with the current run.

The reconstructed HOT3D Aria package stores every sequence under ``train``.
The current GENHAND validation set, however, is the legacy HOT3D ``test``
split.  This utility assigns an entire Aria recording to test whenever any of
its raw timestamps occurs in that legacy test set.  Recordings matching the
legacy train set, plus recordings absent from both legacy splits, go to train.

No HDF5 payload is copied or modified.  ``--materialize`` creates a split tree
of relative symlinks for main, YOLO, GT-aug, and DA3 HDF5 files, together with
machine-readable manifests.  A dry run is the default.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Iterable

import h5py
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hot3d_v3_io import parse_hot3d_vrs_uri


DEFAULT_HOT3D_ROOT = Path("/inspire/hdd/global_user/ky26130/hot3d_raw")
DEFAULT_REFERENCE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/"
    "hot3d"
)
DEFAULT_OUTPUT_ROOT = DEFAULT_HOT3D_ROOT / "splits/current_no_overlap_v1"
SIDECAR_KINDS = ("yolo", "gt_aug", "da3")


@dataclass(frozen=True)
class SampleSpec:
    source_h5: Path
    join_key: str
    recording: str
    timestamps_ns: tuple[int, ...]


@dataclass(frozen=True)
class RecordingAssignment:
    recording: str
    split: str
    reason: str
    legacy_train_hits: int
    legacy_test_hits: int
    samples: tuple[SampleSpec, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a recording-disjoint split index for reconstructed HOT3D "
            "Aria main and sidecar HDF5 files."
        )
    )
    parser.add_argument("--hot3d-root", type=Path, default=DEFAULT_HOT3D_ROOT)
    parser.add_argument(
        "--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--materialize",
        action="store_true",
        help="Create the verified symlink tree and manifests. Default: dry run.",
    )
    return parser.parse_args()


def _decode_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def load_reference_sequences(split_dir: Path) -> list[tuple[Path, tuple[int, ...]]]:
    files = sorted(split_dir.glob("*.h5"))
    if not files:
        raise RuntimeError(f"No reference HDF5 files found in {split_dir}")
    sequences: list[tuple[Path, tuple[int, ...]]] = []
    for path in files:
        with h5py.File(path, "r") as h5_file:
            if "meta/raw_timestamp_ns" not in h5_file:
                raise KeyError(f"Missing meta/raw_timestamp_ns in {path}")
            values = np.asarray(
                h5_file["meta/raw_timestamp_ns"], dtype=np.int64
            ).reshape(-1)
        sequences.append((path, tuple(int(value) for value in values)))
    return sequences


def flattened_timestamps(
    sequences: Iterable[tuple[Path, tuple[int, ...]]],
) -> set[int]:
    return {
        timestamp
        for _, timestamps in sequences
        for timestamp in timestamps
    }


def load_main_samples(main_dir: Path) -> list[SampleSpec]:
    files = sorted(main_dir.glob("seq_*.h5"))
    if not files:
        raise RuntimeError(f"No reconstructed HOT3D HDF5 files found in {main_dir}")
    samples: list[SampleSpec] = []
    seen_join_keys: set[str] = set()
    for path in files:
        with h5py.File(path, "r") as h5_file:
            status = _decode_text(h5_file.attrs.get("status", ""))
            dataset_id = _decode_text(h5_file.attrs.get("dataset_id", ""))
            if status != "complete" or dataset_id != "hot3d":
                raise RuntimeError(
                    f"Invalid main package metadata in {path}: "
                    f"status={status!r} dataset_id={dataset_id!r}"
                )
            join_key = _decode_text(h5_file.attrs.get("join_key", ""))
            if not join_key or join_key in seen_join_keys:
                raise RuntimeError(f"Invalid or duplicate join_key={join_key!r} in {path}")
            seen_join_keys.add(join_key)
            if "image_paths" not in h5_file or len(h5_file["image_paths"]) == 0:
                raise KeyError(f"Missing image_paths in {path}")
            locator = _decode_text(h5_file["image_paths"][0])
            frame_spec = parse_hot3d_vrs_uri(locator)
            if frame_spec is None:
                raise ValueError(f"Not a HOT3D VRS locator in {path}: {locator!r}")
            recording = frame_spec.vrs_path.parent.name
            timestamps = tuple(
                int(value)
                for value in np.asarray(
                    h5_file["meta/raw_timestamp_ns"], dtype=np.int64
                ).reshape(-1)
            )
            expected_length = int(h5_file.attrs.get("length", -1))
            if len(timestamps) != expected_length:
                raise RuntimeError(
                    f"Timestamp length mismatch in {path}: "
                    f"timestamps={len(timestamps)} length={expected_length}"
                )
        samples.append(
            SampleSpec(
                source_h5=path.resolve(),
                join_key=join_key,
                recording=recording,
                timestamps_ns=timestamps,
            )
        )
    return samples


def assign_recordings(
    samples: Iterable[SampleSpec],
    legacy_train_recordings: set[str],
    legacy_test_recordings: set[str],
    legacy_train_timestamps: set[int],
    legacy_test_timestamps: set[int],
) -> list[RecordingAssignment]:
    recording_overlap = legacy_train_recordings & legacy_test_recordings
    if recording_overlap:
        raise RuntimeError(
            "Legacy HOT3D train/test map to the same reconstructed recordings: "
            f"{sorted(recording_overlap)}"
        )

    grouped: dict[str, list[SampleSpec]] = defaultdict(list)
    for sample in samples:
        grouped[sample.recording].append(sample)

    assignments: list[RecordingAssignment] = []
    for recording, recording_samples in sorted(grouped.items()):
        unique_timestamps = {
            timestamp
            for sample in recording_samples
            for timestamp in sample.timestamps_ns
        }
        train_hits = len(unique_timestamps & legacy_train_timestamps)
        test_hits = len(unique_timestamps & legacy_test_timestamps)
        if recording in legacy_test_recordings:
            split = "test"
            reason = "overlaps_legacy_test"
        elif recording in legacy_train_recordings:
            split = "train"
            reason = "overlaps_legacy_train"
        else:
            split = "train"
            reason = "unseen_in_legacy_split"
        assignments.append(
            RecordingAssignment(
                recording=recording,
                split=split,
                reason=reason,
                legacy_train_hits=train_hits,
                legacy_test_hits=test_hits,
                samples=tuple(sorted(recording_samples, key=lambda item: item.source_h5.name)),
            )
        )
    return assignments


def infer_reference_recordings(
    samples: Iterable[SampleSpec],
    reference_sequences: Iterable[tuple[Path, tuple[int, ...]]],
    *,
    split_name: str,
) -> set[str]:
    """Map each legacy clip to one new recording using its whole timestamp run."""
    timestamp_recordings: dict[int, set[str]] = defaultdict(set)
    for sample in samples:
        for timestamp in sample.timestamps_ns:
            timestamp_recordings[timestamp].add(sample.recording)

    matched_recordings: set[str] = set()
    for path, timestamps in reference_sequences:
        votes: Counter[str] = Counter()
        for timestamp in set(timestamps):
            for recording in timestamp_recordings.get(timestamp, ()):
                votes[recording] += 1
        if not votes:
            raise RuntimeError(
                f"Legacy {split_name} clip has no reconstructed timestamp match: {path}"
            )
        ranked = votes.most_common()
        best_recording, best_votes = ranked[0]
        second_votes = ranked[1][1] if len(ranked) > 1 else 0
        minimum_votes = 3
        minimum_lead = 3
        if best_votes < minimum_votes or best_votes - second_votes < minimum_lead:
            raise RuntimeError(
                f"Ambiguous legacy {split_name} recording match for {path}: "
                f"best={best_recording}:{best_votes} second={second_votes} "
                f"required_votes={minimum_votes} required_lead={minimum_lead}"
            )
        matched_recordings.add(best_recording)
    return matched_recordings


def validate_sidecars(hot3d_root: Path, assignments: Iterable[RecordingAssignment]) -> None:
    missing: list[Path] = []
    for assignment in assignments:
        for sample in assignment.samples:
            for kind in SIDECAR_KINDS:
                sidecar = (
                    hot3d_root
                    / "sidecars"
                    / kind
                    / "hot3d"
                    / "train"
                    / f"{sample.join_key}.h5"
                )
                if not sidecar.is_file():
                    missing.append(sidecar)
    if missing:
        preview = "\n".join(str(path) for path in missing[:20])
        raise RuntimeError(
            f"Missing {len(missing)} required sidecars. First entries:\n{preview}"
        )


def _ensure_symlink(source: Path, destination: Path) -> None:
    source = source.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() != source:
            raise RuntimeError(
                f"Existing symlink points to the wrong source: {destination} -> "
                f"{destination.resolve()} (expected {source})"
            )
        return
    if destination.exists():
        raise RuntimeError(f"Refusing to replace non-symlink output: {destination}")
    relative_source = os.path.relpath(source, start=destination.parent.resolve())
    destination.symlink_to(relative_source)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def materialize(
    hot3d_root: Path,
    output_root: Path,
    assignments: list[RecordingAssignment],
    summary: dict[str, object],
) -> None:
    expected: dict[Path, set[str]] = defaultdict(set)
    sequence_rows: list[dict[str, object]] = []
    for assignment in assignments:
        for sample in assignment.samples:
            main_destination = output_root / "main" / assignment.split / sample.source_h5.name
            _ensure_symlink(sample.source_h5, main_destination)
            expected[main_destination.parent].add(main_destination.name)

            for kind in SIDECAR_KINDS:
                source = (
                    hot3d_root
                    / "sidecars"
                    / kind
                    / "hot3d"
                    / "train"
                    / f"{sample.join_key}.h5"
                )
                destination = (
                    output_root
                    / "sidecars"
                    / kind
                    / "hot3d"
                    / assignment.split
                    / source.name
                )
                _ensure_symlink(source, destination)
                expected[destination.parent].add(destination.name)

            sequence_rows.append(
                {
                    "join_key": sample.join_key,
                    "main_h5": sample.source_h5.name,
                    "recording": assignment.recording,
                    "split": assignment.split,
                    "reason": assignment.reason,
                }
            )

    for directory, expected_names in expected.items():
        actual_names = {path.name for path in directory.glob("*.h5")}
        if actual_names != expected_names:
            raise RuntimeError(
                f"Unexpected split inventory in {directory}: "
                f"missing={len(expected_names - actual_names)} "
                f"extra={len(actual_names - expected_names)}"
            )

    rows_text = "".join(
        json.dumps(row, sort_keys=True) + "\n"
        for row in sorted(sequence_rows, key=lambda item: int(str(item["join_key"])))
    )
    _atomic_write_text(output_root / "sequence_split.jsonl", rows_text)
    _atomic_write_text(
        output_root / "split_manifest.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )


def build_summary(
    hot3d_root: Path,
    reference_root: Path,
    output_root: Path,
    assignments: list[RecordingAssignment],
    *,
    reference_timestamp_collision_count: int,
    legacy_train_recordings: set[str],
    legacy_test_recordings: set[str],
) -> dict[str, object]:
    recording_counts = {
        split: sum(assignment.split == split for assignment in assignments)
        for split in ("train", "test")
    }
    sequence_counts = {
        split: sum(
            len(assignment.samples)
            for assignment in assignments
            if assignment.split == split
        )
        for split in ("train", "test")
    }
    reason_counts: dict[str, int] = defaultdict(int)
    for assignment in assignments:
        reason_counts[assignment.reason] += 1
    return {
        "schema_version": "hot3d_recording_no_overlap_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hot3d_root": str(hot3d_root.resolve()),
        "reference_root": str(reference_root.resolve()),
        "output_root": str(output_root.resolve()),
        "assignment_unit": "recording",
        "unseen_recording_policy": "train",
        "recording_counts": recording_counts,
        "sequence_counts": sequence_counts,
        "reason_recording_counts": dict(sorted(reason_counts.items())),
        "total_recordings": len(assignments),
        "total_sequences": sum(sequence_counts.values()),
        "train_test_recording_overlap": 0,
        "train_test_sequence_overlap": 0,
        "legacy_train_recordings": len(legacy_train_recordings),
        "legacy_test_recordings": len(legacy_test_recordings),
        "legacy_train_test_timestamp_collisions": reference_timestamp_collision_count,
        "sidecars": list(SIDECAR_KINDS),
    }


def main() -> None:
    args = parse_args()
    hot3d_root = args.hot3d_root.expanduser().resolve()
    reference_root = args.reference_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    legacy_train_sequences = load_reference_sequences(reference_root / "train")
    legacy_test_sequences = load_reference_sequences(reference_root / "test")
    legacy_train_timestamps = flattened_timestamps(legacy_train_sequences)
    legacy_test_timestamps = flattened_timestamps(legacy_test_sequences)
    samples = load_main_samples(hot3d_root / "main" / "train")
    legacy_train_recordings = infer_reference_recordings(
        samples,
        legacy_train_sequences,
        split_name="train",
    )
    legacy_test_recordings = infer_reference_recordings(
        samples,
        legacy_test_sequences,
        split_name="test",
    )
    assignments = assign_recordings(
        samples,
        legacy_train_recordings,
        legacy_test_recordings,
        legacy_train_timestamps,
        legacy_test_timestamps,
    )
    validate_sidecars(hot3d_root, assignments)
    summary = build_summary(
        hot3d_root,
        reference_root,
        output_root,
        assignments,
        reference_timestamp_collision_count=len(
            legacy_train_timestamps & legacy_test_timestamps
        ),
        legacy_train_recordings=legacy_train_recordings,
        legacy_test_recordings=legacy_test_recordings,
    )

    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    if not args.materialize:
        print("DRY_RUN complete; no split links or manifests were written.", flush=True)
        return
    materialize(hot3d_root, output_root, assignments, summary)
    print(f"MATERIALIZE complete: {output_root}", flush=True)


if __name__ == "__main__":
    main()
