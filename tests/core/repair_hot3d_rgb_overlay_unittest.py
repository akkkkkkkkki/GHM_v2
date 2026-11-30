from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from pathlib import Path

import cv2
import h5py
import numpy as np

from script.repair_hot3d_rgb_overlay import recover_sequence


class RepairHOT3DRGBTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.h5 = root / "package/hot3d/test/seq_24.h5"
        self.h5.parent.mkdir(parents=True)
        self.rgb = root / "readonly"
        self.originals = self.rgb / "hot3d/test/seq_24"
        self.originals.mkdir(parents=True)
        self.export = root / "export"
        self.recording = self.export / "P0001_test"
        images = self.recording / "extracted_images"
        images.mkdir(parents=True)
        self.overlay = root / "repairs"
        self.target = self.overlay / "hot3d/test/seq_24"
        for i in range(7):
            pixels = np.full((8, 8, 3), i * 20, np.uint8)
            cv2.imwrite(str(images / f"{i:04d}.jpg"), pixels)
            if 1 <= i <= 5:
                path = self.originals / f"{i - 1:06d}.png"
                if i == 3:
                    path.write_bytes(b"")
                else:
                    cv2.imwrite(str(path), pixels)
        (self.recording / "tt_list.pkl").write_bytes(
            pickle.dumps(list(range(100, 107)))
        )
        with h5py.File(self.h5, "w") as h:
            meta = h.create_group("meta")
            meta.attrs["hot3d_sequence_id"] = "P0001_test"
            meta.attrs["length"] = 5
            meta.create_dataset("raw_timestamp_ns", data=list(range(101, 106)))
            h.create_dataset(
                "image_paths",
                data=[str(self.originals / f"{i:06d}.png") for i in range(5)],
            )

    def run_repair(self):
        return recover_sequence(self.h5, self.rgb, self.export, self.overlay)

    def test_exact_timestamp_repair_is_idempotent_and_preserves_original(self) -> None:
        result = self.run_repair()
        self.assertEqual(result["repaired_frames"], 1)
        frame = self.target / "000002.png"
        self.assertEqual(cv2.imread(str(frame))[0, 0, 0], 60)
        self.assertEqual((self.originals / "000002.png").stat().st_size, 0)
        before = frame.stat().st_mtime_ns
        self.assertEqual(self.run_repair(), result)
        self.assertEqual(frame.stat().st_mtime_ns, before)
        manifest = json.loads((self.target / "repair_manifest.json").read_text())
        self.assertTrue(manifest["lossy_recovery"])
        self.assertEqual(manifest["repairs"][0]["export_index"], 3)
        frame.write_bytes(b"user-edit")
        with self.assertRaises(FileExistsError):
            self.run_repair()
        self.assertEqual(frame.read_bytes(), b"user-edit")

    def test_misaligned_export_is_rejected_without_publishing(self) -> None:
        cv2.imwrite(
            str(self.recording / "extracted_images/0001.jpg"),
            np.full((8, 8, 3), 250, np.uint8),
        )
        with self.assertRaisesRegex(ValueError, "alignment"):
            self.run_repair()
        self.assertFalse(self.target.exists())

    def test_ambiguous_timestamp_is_rejected(self) -> None:
        (self.recording / "tt_list.pkl").write_bytes(
            pickle.dumps([101, 101, 102, 103, 104, 105])
        )
        with self.assertRaisesRegex(ValueError, "duplicate timestamps"):
            self.run_repair()
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
