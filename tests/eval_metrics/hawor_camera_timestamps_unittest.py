import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from script.eval_metrics.hawor_camera_timestamps import sample_camera, timestamp_join


class TimestampJoinTest(unittest.TestCase):
    def test_export_missing_frame_does_not_shift_remaining_clip(self):
        result = timestamp_join([100, 110, 120, 130, 140], [100, 110, 130, 140])
        self.assertEqual(result["lower_frame_ids"], [0, 1, 1, 2, 3])
        self.assertEqual(result["upper_frame_ids"], [0, 1, 2, 2, 3])
        self.assertEqual(result["alpha"], [0., 0., .5, 0., 0.])

    def test_interpolation_uses_predicted_translation_and_slerp(self):
        r = torch.tensor(Rotation.from_euler("z", [0., 90.], degrees=True).as_matrix())
        t = torch.tensor([[0., 0., 0.], [2., 4., 6.]])
        rotation, translation = sample_camera(r, t, timestamp_join([0, 5, 10], [0, 10]))
        self.assertTrue(torch.equal(translation[1], torch.tensor([1., 2., 3.])))
        np.testing.assert_allclose(rotation[1], Rotation.from_euler("z", 45., degrees=True).as_matrix(), atol=1e-10)
        self.assertTrue(torch.equal(rotation[0], r[0]))
        self.assertTrue(torch.equal(rotation[-1], r[-1]))

    def test_cross_chunk_interpolation_rejected(self):
        with self.assertRaisesRegex(ValueError, "independent SLAM chunks"):
            timestamp_join([15], [0, 10, 20, 30], chunk_size=2)

    def test_exact_frames_across_chunks_allowed(self):
        self.assertEqual(timestamp_join([10, 20], [0, 10, 20, 30], chunk_size=2)["exact"], [True, True])

    def test_extrapolation_rejected(self):
        for query in ([-1], [21]):
            with self.assertRaisesRegex(ValueError, "extrapolation"):
                timestamp_join(query, [0, 10, 20])

    def test_long_gap_rejected(self):
        with self.assertRaisesRegex(ValueError, "maximum interpolation gap"):
            timestamp_join([15], [0, 30], max_gap_ns=20)

    def test_duplicate_and_unordered_timestamps_rejected(self):
        for clip, full in (([0, 0], [0, 1]), ([0], [0, 0]), ([1, 0], [0, 1])):
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                timestamp_join(clip, full)


if __name__ == "__main__":
    unittest.main()
