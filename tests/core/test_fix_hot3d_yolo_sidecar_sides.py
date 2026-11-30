import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.fix_hot3d_yolo_sidecar_sides import _scan_file


class Hot3dYoloSideFixTest(unittest.TestCase):
    def _make_fixture(self, root: Path, *, collision: bool) -> tuple[Path, Path]:
        anchor_path = root / "seq_1.h5"
        sidecar_path = root / "hot3dclip_1.h5"
        with h5py.File(anchor_path, "w") as f:
            f.create_dataset("mask/hand_valid_mask", data=np.array([[False, True]]))
            f.create_dataset("bbx_xys", data=np.array([[[0, 0, 0], [100, 100, 40]]], np.float32))
        with h5py.File(sidecar_path, "w") as f:
            f.create_dataset("bbx_xys", data=np.array([[[101, 99, 42], [100, 100, 40] if collision else [0, 0, 0]]], np.float32))
            features = np.zeros((1, 2, 4), np.float32)
            features[0, 0] = 7
            if collision:
                features[0, 1] = 9
            f.create_dataset("f_imgseq", data=features)
            boxes = np.zeros((1, 2, 4), np.float32)
            boxes[0, 0] = [80, 80, 122, 122]
            if collision:
                boxes[0, 1] = [80, 80, 120, 120]
            f.create_dataset("detector_meta/boxes_xyxy", data=boxes)
            f.create_dataset("detector_meta/scores", data=np.array([[0.8, 0.9 if collision else 0]], np.float32))
            f.create_dataset("detector_meta/track_ids", data=np.array([[3, 4 if collision else -1]], np.int64))
            f.create_dataset("mask/has_bbx_mask", data=np.array([[True, collision]]))
            f.create_dataset("mask/has_f_imgseq_mask", data=np.array([[True, collision]]))
        return anchor_path, sidecar_path

    def test_moves_all_payload_to_empty_opposite_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            anchor, sidecar = self._make_fixture(Path(tmp), collision=False)
            _, counts = _scan_file(anchor, sidecar, min_iou=0.1, max_center_distance=0.5, apply=True)
            self.assertEqual(counts["moved"], 1)
            with h5py.File(sidecar, "r") as f:
                self.assertFalse(f["mask/has_bbx_mask"][0, 0])
                self.assertTrue(f["mask/has_bbx_mask"][0, 1])
                np.testing.assert_array_equal(f["f_imgseq"][0, 1], np.full(4, 7, np.float32))
                self.assertEqual(f["detector_meta/track_ids"][0, 0], -1)
                self.assertEqual(f["detector_meta/track_ids"][0, 1], 3)

    def test_deduplicates_collision_and_keeps_better_existing_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            anchor, sidecar = self._make_fixture(Path(tmp), collision=True)
            _, counts = _scan_file(anchor, sidecar, min_iou=0.1, max_center_distance=0.5, apply=True)
            self.assertEqual(counts["kept_dst"], 1)
            with h5py.File(sidecar, "r") as f:
                self.assertFalse(f["mask/has_f_imgseq_mask"][0, 0])
                np.testing.assert_array_equal(f["f_imgseq"][0, 1], np.full(4, 9, np.float32))
                self.assertEqual(f["detector_meta/track_ids"][0, 1], 4)


if __name__ == "__main__":
    unittest.main()
