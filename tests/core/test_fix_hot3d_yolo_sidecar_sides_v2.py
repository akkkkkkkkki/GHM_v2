import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.fix_hot3d_yolo_sidecar_sides_v2 import _scan_file


class Hot3dYoloSideFixV2Test(unittest.TestCase):
    def _fixture(self, root: Path, det_bboxes, gt_bboxes, present=None):
        anchor = root / "seq_1.h5"
        sidecar = root / "hot3dclip_1.h5"
        det_bboxes = np.asarray(det_bboxes, np.float32).reshape(1, 2, 3)
        gt_bboxes = np.asarray(gt_bboxes, np.float32).reshape(1, 2, 3)
        if present is None:
            present = det_bboxes[0, :, 2] > 0
        present = np.asarray(present, bool).reshape(1, 2)
        with h5py.File(anchor, "w") as f:
            # Both amodal hands are valid: this is the v1 blind spot.
            f.create_dataset("mask/hand_valid_mask", data=np.array([[True, True]]))
            f.create_dataset("bbx_xys", data=gt_bboxes)
        with h5py.File(sidecar, "w") as f:
            f.create_dataset("bbx_xys", data=det_bboxes)
            features = np.zeros((1, 2, 4), np.float32)
            features[0, 0] = 7
            features[0, 1] = 9
            f.create_dataset("f_imgseq", data=features)
            f.create_dataset("detector_meta/boxes_xyxy", data=np.zeros((1, 2, 4), np.float32))
            f.create_dataset("detector_meta/scores", data=np.array([[0.7, 0.9]], np.float32))
            f.create_dataset("detector_meta/track_ids", data=np.array([[3, 4]], np.int64))
            f.create_dataset("mask/has_bbx_mask", data=present)
            f.create_dataset("mask/has_f_imgseq_mask", data=present)
        return anchor, sidecar

    def _run(self, anchor, sidecar):
        return _scan_file(anchor, sidecar, min_iou=0.1, max_center_distance=0.5, apply=True)

    def test_reassigns_single_detection_when_both_gt_hands_are_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            anchor, sidecar = self._fixture(
                Path(tmp),
                det_bboxes=[[100, 100, 40], [0, 0, 0]],
                gt_bboxes=[[500, 500, 40], [101, 99, 42]],
            )
            _, counts = self._run(anchor, sidecar)
            self.assertEqual(counts["moved_slots"], 1)
            with h5py.File(sidecar, "r") as f:
                self.assertFalse(f["mask/has_f_imgseq_mask"][0, 0])
                self.assertTrue(f["mask/has_f_imgseq_mask"][0, 1])
                np.testing.assert_array_equal(f["f_imgseq"][0, 1], np.full(4, 7, np.float32))

    def test_swaps_two_crossed_detections_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            anchor, sidecar = self._fixture(
                Path(tmp),
                det_bboxes=[[500, 500, 40], [100, 100, 40]],
                gt_bboxes=[[100, 100, 42], [500, 500, 42]],
            )
            _, counts = self._run(anchor, sidecar)
            self.assertEqual(counts["swapped_frames"], 1)
            with h5py.File(sidecar, "r") as f:
                np.testing.assert_array_equal(f["f_imgseq"][0, 0], np.full(4, 9, np.float32))
                np.testing.assert_array_equal(f["f_imgseq"][0, 1], np.full(4, 7, np.float32))

    def test_clears_detection_matching_neither_hand(self):
        with tempfile.TemporaryDirectory() as tmp:
            anchor, sidecar = self._fixture(
                Path(tmp),
                det_bboxes=[[900, 900, 20], [0, 0, 0]],
                gt_bboxes=[[100, 100, 40], [500, 500, 40]],
            )
            _, counts = self._run(anchor, sidecar)
            self.assertEqual(counts["cleared_unmatched_slots"], 1)
            with h5py.File(sidecar, "r") as f:
                self.assertFalse(f["mask/has_bbx_mask"][0, 0])
                self.assertEqual(f["detector_meta/track_ids"][0, 0], -1)

    def test_keeps_only_better_duplicate_for_one_gt_hand(self):
        with tempfile.TemporaryDirectory() as tmp:
            anchor, sidecar = self._fixture(
                Path(tmp),
                det_bboxes=[[105, 100, 40], [101, 100, 40]],
                gt_bboxes=[[500, 500, 40], [100, 100, 40]],
            )
            _, counts = self._run(anchor, sidecar)
            self.assertEqual(counts["collision_frames"], 1)
            with h5py.File(sidecar, "r") as f:
                self.assertFalse(f["mask/has_f_imgseq_mask"][0, 0])
                np.testing.assert_array_equal(f["f_imgseq"][0, 1], np.full(4, 9, np.float32))


if __name__ == "__main__":
    unittest.main()
