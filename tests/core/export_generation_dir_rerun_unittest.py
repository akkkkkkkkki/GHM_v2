from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from script.export_generation_dir_rerun import (
    discover_cache_dirs,
    relative_scene_name,
    requested_sequence_ids,
    selected_caches,
    sequence_id,
)


class ExportGenerationDirRerunTest(unittest.TestCase):
    def make_cache(self, root: Path, seq: str, task: str = "generation") -> Path:
        cache = root / f"seq_{seq}" / ".work" / task
        cache.mkdir(parents=True)
        for name in ("sample.pt", "predict_output.pt"):
            (cache / name).touch()
        return cache

    def test_discovers_generation_caches_in_natural_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache10 = self.make_cache(root, "10")
            cache2 = self.make_cache(root, "2")
            self.make_cache(root, "3", task="generation_wrist")

            self.assertEqual(
                discover_cache_dirs(root, "generation"),
                [cache2.resolve(), cache10.resolve()],
            )

    def test_accepts_sequence_or_cache_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = self.make_cache(root, "57")

            self.assertEqual(
                discover_cache_dirs(root / "seq_57", "generation"),
                [cache.resolve()],
            )
            self.assertEqual(
                discover_cache_dirs(cache, "generation"),
                [cache.resolve()],
            )

    def test_filters_requested_sequences(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_cache(root, "1")
            cache57 = self.make_cache(root, "57")

            scenes = selected_caches(root, "generation", {"57"})

            self.assertEqual(scenes, [("seq_57", cache57.resolve())])

    def test_sequence_helpers(self) -> None:
        cache = Path("/eval/seq_270/.work/generation")
        self.assertEqual(sequence_id(cache, "generation"), "270")
        self.assertEqual(
            relative_scene_name(cache, Path("/eval"), "generation"),
            "seq_270",
        )
        self.assertEqual(
            requested_sequence_ids(["1,57", "seq_270"]),
            {"1", "57", "270"},
        )


if __name__ == "__main__":
    unittest.main()
