import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset.hand_dataset import _package_files_cached
from dataset.batching import _read_sequence_length_cache


class PackageExclusionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "taco" / "train"
        self.data.mkdir(parents=True)
        for name in ["seq_7046.h5", "seq_70460.h5", "seq_7.h5"]:
            (self.data / name).touch()
        self.env = patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("GENHAND_DATASET_INDEX_CACHE_DIR", None)
        self.addCleanup(self.env.stop)
        _package_files_cached.cache_clear()
        self.addCleanup(_package_files_cached.cache_clear)

    def manifest(self, files):
        (self.data / ".excluded_packages.json").write_text(json.dumps({
            "schema": "genhand-package-exclusions-v1", "files": files,
        }))

    def names(self):
        return [p.name for p in _package_files_cached(str(self.data))]

    def test_exact_exclusion_and_original_preserved(self):
        self.manifest(["seq_7046.h5"])
        self.assertEqual(self.names(), ["seq_7.h5", "seq_70460.h5"])
        self.assertTrue((self.data / "seq_7046.h5").is_file())

    def test_persistent_cache_invalidated_and_reversible(self):
        os.environ["GENHAND_DATASET_INDEX_CACHE_DIR"] = str(self.root / "indices")
        self.assertEqual(len(self.names()), 3)
        self.manifest(["seq_7046.h5"])
        _package_files_cached.cache_clear()
        self.assertEqual(len(self.names()), 2)
        self.manifest(["seq_7046.h5", "seq_7.h5"])
        _package_files_cached.cache_clear()
        self.assertEqual(self.names(), ["seq_70460.h5"])
        self.manifest([])
        _package_files_cached.cache_clear()
        self.assertEqual(len(self.names()), 3)

    def test_existing_process_snapshot_unchanged(self):
        before = self.names()
        self.manifest(["seq_7046.h5"])
        self.assertEqual(self.names(), before)
        _package_files_cached.cache_clear()
        self.assertNotIn("seq_7046.h5", self.names())

    def test_invalid_manifest_fails_closed(self):
        for files in [["../seq_7046.h5"], ["seq_7046.h5", "seq_7046.h5"], "seq_7046.h5", [3]]:
            self.manifest(files)
            _package_files_cached.cache_clear()
            with self.assertRaises(ValueError):
                self.names()
        (self.data / ".excluded_packages.json").write_text("{")
        with self.assertRaises(ValueError):
            self.names()

    def test_all_h5_excluded_does_not_switch_to_pt(self):
        (self.data / "other.pt").touch()
        self.manifest([p.name for p in self.data.glob("*.h5")])
        self.assertEqual(self.names(), [])

    def test_old_length_cache_is_not_reused(self):
        from types import SimpleNamespace
        cache = self.root / "lengths.jsonl"
        original = list(_package_files_cached(str(self.data)))
        cache.write_text("".join(json.dumps({"idx": i, "rel_file": p.name, "length": 120}) + "\n" for i, p in enumerate(original)))
        self.manifest(["seq_7046.h5"])
        _package_files_cached.cache_clear()
        dataset = SimpleNamespace(files=list(_package_files_cached(str(self.data))))
        self.assertIsNone(_read_sequence_length_cache(cache, dataset))


if __name__ == "__main__":
    unittest.main()
