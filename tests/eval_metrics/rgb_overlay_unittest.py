from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import h5py
import numpy as np

from script.eval_metrics.h5_sample import load_eval_sample, prepare_image_paths
from script.eval_metrics.rgb_overlay import (
    RGB_OVERLAY_ENV,
    configure_rgb_overlay,
    sequence_overlay_signature,
)
from script.eval_metrics.shared_detector_frontend import (
    image_paths_from_h5,
    image_signature,
)
from script.eval_metrics.hawor_hot3d_sample import image_path_for_frame as hawor_path
from script.eval_metrics.wilor_hot3d_sample import image_path_for_frame as wilor_path
from script.eval_metrics.eval_ckpt_shared_detector import isolated_python


class RGBOverlayTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.overlay = self.root / "repairs"
        self.overlay.mkdir()
        self.env = patch.dict(os.environ)
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop(RGB_OVERLAY_ENV, None)
        self.h5 = self.root / "package/hot3d/test/seq_24.h5"
        self.h5.parent.mkdir(parents=True)
        self.rgb = self.root / "readonly"
        self.originals = self.rgb / "hot3d/test/seq_24"
        self.originals.mkdir(parents=True)
        for i in range(3):
            cv2.imwrite(
                str(self.originals / f"{i:06d}.png"), np.full((8, 8, 3), i, np.uint8)
            )
        with h5py.File(self.h5, "w") as h:
            h.attrs["length"] = 3
            h.create_group("meta").attrs["dataset_id"] = "hot3dclip"
            h.create_dataset(
                "image_paths",
                data=[str(self.originals / f"{i:06d}.png") for i in range(3)],
            )

    def repair(self, name: str = "000001.png") -> Path:
        path = self.overlay / "hot3d/test/seq_24" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.full((8, 8, 3), 80, np.uint8))
        return path

    def paths(self) -> list[Path]:
        return image_paths_from_h5(self.h5, Path("/"), direct_rgb_root=self.rgb)

    def test_sparse_overlay_is_opt_in_and_shared_by_readers(self) -> None:
        original = self.paths()
        repair = self.repair()
        self.assertEqual(original, self.paths())
        configure_rgb_overlay(self.overlay)
        expected = [original[0], repair, original[2]]
        self.assertEqual(expected, self.paths())
        sample = load_eval_sample(self.h5)
        prepare_image_paths(sample, Path("/"), None, direct_rgb_root=self.rgb)
        for reader in (hawor_path, wilor_path):
            self.assertEqual([reader(sample, Path("/"), i) for i in range(3)], expected)
        self.assertEqual(sample["meta"]["rgb_overlay_frames"], 1)
        self.assertNotEqual(image_signature(original), image_signature(expected))
        self.assertEqual(cv2.imread(str(original[1]))[0, 0, 0], 1)

    def test_unaffected_sequence_and_empty_root_keep_old_signature(self) -> None:
        original = self.paths()
        configure_rgb_overlay(self.overlay)
        self.assertEqual(original, self.paths())
        self.assertIsNone(sequence_overlay_signature("hot3d", "test", "24"))
        repair = self.repair()
        first = sequence_overlay_signature("hot3d", "test", "24")
        self.assertIsNotNone(first)
        self.assertIsNone(sequence_overlay_signature("hot3d", "test", "25"))
        stat = repair.stat()
        os.utime(repair, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
        self.assertNotEqual(first, sequence_overlay_signature("hot3d", "test", "24"))

    def test_window_uses_original_frame_number(self) -> None:
        repair = self.repair()
        configure_rgb_overlay(self.overlay)
        sample = {
            "sample_path": str(self.h5.with_name("seq_24_w1.pt")),
            "length": 2,
            "window_start": 1,
            "window_end": 3,
            "meta": {},
        }
        prepare_image_paths(sample, Path("/"), None, direct_rgb_root=self.rgb)
        self.assertEqual(
            sample["meta"]["img_paths"],
            [str(repair), str(self.originals / "000002.png")],
        )

    def test_empty_repair_is_rejected(self) -> None:
        self.repair().write_bytes(b"")
        configure_rgb_overlay(self.overlay)
        with self.assertRaisesRegex(ValueError, "empty"):
            self.paths()

    def test_missing_root_is_rejected_and_env_is_forwarded(self) -> None:
        with self.assertRaises(NotADirectoryError):
            configure_rgb_overlay(self.overlay / "typo")
        configure_rgb_overlay(self.overlay)
        cmd = isolated_python(
            "test", self.root, ["-c", "pass"], python_override=Path(sys.executable)
        )
        self.assertIn(f"{RGB_OVERLAY_ENV}={self.overlay}", cmd)


if __name__ == "__main__":
    unittest.main()
