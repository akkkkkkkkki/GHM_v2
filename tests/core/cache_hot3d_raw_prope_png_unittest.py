#!/usr/bin/env python3
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
import unittest

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from script.cache_hot3d_raw_prope_png import (  # noqa: E402
    LEGACY_INDEX_SCHEMA,
    load_legacy_timestamp_index,
    shard_sample_files,
)


class LegacyRecordingTimestampIndexTest(unittest.TestCase):
    @staticmethod
    def _write_legacy_sample(
        root: Path,
        split: str,
        sequence: int,
        recording: str,
        timestamp: int,
        locator: str,
        *,
        source_size: int | None = 1,
    ) -> None:
        sample_path = root / split / f"seq_{sequence}.h5"
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        string_dtype = h5py.string_dtype(encoding="utf-8")
        with h5py.File(sample_path, "w") as h5_file:
            meta = h5_file.create_group("meta")
            meta.attrs["hot3d_sequence_id"] = recording
            meta.create_dataset(
                "raw_timestamp_ns",
                data=np.asarray([timestamp], dtype=np.int64),
            )
            h5_file.create_dataset(
                "image_paths",
                data=np.asarray([locator], dtype=object),
                dtype=string_dtype,
            )
        if source_size is not None:
            source_path = Path(locator)
            source_path.parent.mkdir(parents=True, exist_ok=True)
            source_path.write_bytes(b"x" * source_size)

    def test_same_timestamp_in_two_recordings_stays_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir) / "legacy"
            cache_path = Path(temporary_dir) / "index.h5"
            image_root = Path(temporary_dir) / "images"
            self._write_legacy_sample(
                root,
                "train",
                0,
                "recording_a",
                123,
                str(image_root / "a.png"),
            )
            self._write_legacy_sample(
                root,
                "test",
                0,
                "recording_b",
                123,
                str(image_root / "b.png"),
            )

            built = load_legacy_timestamp_index(root, cache_path)
            self.assertEqual(
                built[("recording_a", 123)],
                str(image_root / "a.png"),
            )
            self.assertEqual(
                built[("recording_b", 123)],
                str(image_root / "b.png"),
            )
            self.assertEqual(len(built), 2)

            with h5py.File(cache_path, "r") as h5_file:
                self.assertEqual(h5_file.attrs["schema_version"], LEGACY_INDEX_SCHEMA)
                self.assertEqual(h5_file.attrs["collisions"], 0)
                self.assertEqual(len(h5_file["recordings"]), 2)

            loaded = load_legacy_timestamp_index(root, cache_path)
            self.assertEqual(loaded, built)

    def test_missing_and_zero_byte_sources_are_not_indexed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir) / "legacy"
            image_root = Path(temporary_dir) / "images"
            self._write_legacy_sample(
                root,
                "train",
                0,
                "recording_a",
                123,
                str(image_root / "zero.png"),
                source_size=0,
            )
            self._write_legacy_sample(
                root,
                "test",
                0,
                "recording_b",
                124,
                str(image_root / "missing.png"),
                source_size=None,
            )

            index = load_legacy_timestamp_index(root)
            self.assertEqual(index, {})


class RecordingAffineShardingTest(unittest.TestCase):
    def test_recording_is_not_split_and_loads_are_balanced(self) -> None:
        files = []
        recording_sizes = {"a": 8, "b": 7, "c": 4, "d": 3, "e": 2}
        sequence = 0
        for recording, count in recording_sizes.items():
            for _ in range(count):
                files.append(
                    ("train", Path(f"seq_{sequence:06d}.h5"), recording)
                )
                sequence += 1

        shards = [shard_sample_files(files, 3, index) for index in range(3)]
        seen: dict[str, int] = {}
        for shard_index, shard in enumerate(shards):
            for _split, _path, recording in shard:
                previous = seen.setdefault(recording, shard_index)
                self.assertEqual(previous, shard_index)
        self.assertEqual(sum(len(shard) for shard in shards), len(files))
        self.assertEqual(set(seen), set(recording_sizes))
        loads = [len(shard) for shard in shards]
        self.assertLessEqual(max(loads) - min(loads), max(recording_sizes.values()))


if __name__ == "__main__":
    unittest.main()
