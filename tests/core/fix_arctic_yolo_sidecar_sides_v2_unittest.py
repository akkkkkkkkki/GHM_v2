from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.fix_arctic_yolo_sidecar_sides_v2 import SCHEMA, _scan_file


class ArcticYoloSidecarSidesV2Test(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.anchor_path = root / "seq_0.h5"
        self.source_path = root / "p2_0.h5"
        self.output_path = root / "p2_0_fixed.h5"
        self._write_anchor(self.anchor_path)
        self._write_sidecar(self.source_path)
        shutil.copy2(self.source_path, self.output_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    @staticmethod
    def _write_anchor(path: Path) -> None:
        gt = np.asarray(
            [
                [[10, 10, 10], [30, 10, 10]],
                [[10, 10, 10], [30, 10, 10]],
                [[10, 10, 10], [30, 10, 10]],
                [[10, 10, 10], [0, 0, 0]],
            ],
            dtype=np.float32,
        )
        valid = np.asarray(
            [[True, True], [True, True], [True, True], [True, False]],
            dtype=np.bool_,
        )
        with h5py.File(path, "w") as handle:
            handle.attrs["join_key"] = "p2_0"
            handle.create_dataset("bbx_xys", data=gt)
            masks = handle.create_group("mask")
            masks.create_dataset("hand_valid_mask", data=valid)
            masks.create_dataset("has_bbx_mask", data=valid)

    @staticmethod
    def _write_sidecar(path: Path) -> None:
        bbox = np.asarray(
            [
                [[10, 10, 10], [30, 10, 10]],
                [[30, 10, 10], [0, 0, 0]],
                [[30, 10, 10], [10, 10, 10]],
                [[10, 10, 10], [11, 10, 10]],
            ],
            dtype=np.float32,
        )
        present = bbox[..., 2] > 0
        feature = np.zeros((4, 2, 1024), dtype=np.float32)
        feature[:, 0] = np.asarray([100, 110, 120, 130], dtype=np.float32)[:, None]
        feature[:, 1] = np.asarray([200, 210, 220, 230], dtype=np.float32)[:, None]
        feature[~present] = 0
        raw_boxes = np.zeros((4, 2, 4), dtype=np.float32)
        scores = np.zeros((4, 2), dtype=np.float32)
        tracks = np.full((4, 2), -1, dtype=np.int64)
        for frame in range(4):
            for hand in range(2):
                if present[frame, hand]:
                    raw_boxes[frame, hand] = 1000 + frame * 100 + hand
                    scores[frame, hand] = 0.5 + frame * 0.1 + hand * 0.01
                    tracks[frame, hand] = frame * 10 + hand
        with h5py.File(path, "w") as handle:
            handle.attrs["cache_key"] = "p2_0"
            handle.attrs["dataset"] = "arctic"
            handle.attrs["visual_frontend_mode"] = "yolo"
            handle.attrs["hand_order"] = json.dumps(["left", "right"])
            handle.create_dataset("bbx_xys", data=bbox)
            handle.create_dataset("f_imgseq", data=feature)
            masks = handle.create_group("mask")
            masks.create_dataset("has_bbx_mask", data=present)
            masks.create_dataset("has_f_imgseq_mask", data=present)
            detector = handle.create_group("detector_meta")
            detector.create_dataset("boxes_xyxy", data=raw_boxes)
            detector.create_dataset("scores", data=scores)
            detector.create_dataset("track_ids", data=tracks)

    @staticmethod
    def _snapshot(path: Path) -> dict[str, np.ndarray]:
        keys = (
            "bbx_xys",
            "f_imgseq",
            "mask/has_bbx_mask",
            "mask/has_f_imgseq_mask",
            "detector_meta/boxes_xyxy",
            "detector_meta/scores",
            "detector_meta/track_ids",
        )
        with h5py.File(path, "r") as handle:
            return {key: np.asarray(handle[key]) for key in keys}

    def test_dry_run_reports_without_mutating(self) -> None:
        before = self._snapshot(self.output_path)
        records, counts = _scan_file(
            self.anchor_path,
            self.output_path,
            seq=0,
            min_iou=0.1,
            max_center_distance=0.5,
            apply=False,
        )
        after = self._snapshot(self.output_path)
        self.assertEqual(len(records), 3)
        self.assertEqual(counts["changed_frames"], 3)
        for key in before:
            np.testing.assert_array_equal(after[key], before[key])

    def test_moves_complete_payload_and_clears_collision(self) -> None:
        source_before = self._snapshot(self.source_path)
        records, counts = _scan_file(
            self.anchor_path,
            self.output_path,
            seq=0,
            min_iou=0.1,
            max_center_distance=0.5,
            apply=True,
        )
        self.assertEqual(len(records), 3)
        self.assertEqual(counts["changed_frames"], 3)
        self.assertEqual(counts["moved_slots"], 3)
        self.assertEqual(counts["cleared_unmatched_slots"], 1)
        self.assertEqual(counts["swapped_frames"], 1)
        self.assertEqual(counts["collision_frames"], 1)

        with h5py.File(self.output_path, "r") as fixed:
            self.assertFalse(fixed["mask/has_bbx_mask"][1, 0])
            self.assertTrue(fixed["mask/has_bbx_mask"][1, 1])
            self.assertEqual(float(fixed["f_imgseq"][1, 1, 0]), 110.0)
            self.assertEqual(int(fixed["detector_meta/track_ids"][1, 1]), 10)

            self.assertEqual(float(fixed["f_imgseq"][2, 0, 0]), 220.0)
            self.assertEqual(float(fixed["f_imgseq"][2, 1, 0]), 120.0)
            self.assertEqual(int(fixed["detector_meta/track_ids"][2, 0]), 21)
            self.assertEqual(int(fixed["detector_meta/track_ids"][2, 1]), 20)

            self.assertTrue(fixed["mask/has_bbx_mask"][3, 0])
            self.assertFalse(fixed["mask/has_bbx_mask"][3, 1])
            self.assertEqual(float(fixed["f_imgseq"][3, 0, 0]), 130.0)
            self.assertEqual(int(fixed["detector_meta/track_ids"][3, 1]), -1)
            self.assertEqual(fixed.attrs["arctic_yolo_side_fix_schema"], SCHEMA)

        source_after = self._snapshot(self.source_path)
        for key in source_before:
            np.testing.assert_array_equal(source_after[key], source_before[key])


if __name__ == "__main__":
    unittest.main()
