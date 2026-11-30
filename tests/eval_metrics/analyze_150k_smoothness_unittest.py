"""Scientific protocol checks: gaps, support, derivative units and score parity."""
import unittest
import numpy as np
import torch

from script.eval_metrics.analyze_150k_smoothness import (
    common_metrics, derivative_mask, differences, erode, smooth,
)
from script.eval_metrics.cam_metrics import masked_acceleration_error_mps2


class TemporalProtocolTest(unittest.TestCase):
    def test_filter_does_not_cross_gap_or_pad(self):
        x = np.zeros((25, 2, 21, 3), np.float32)
        x[13:] = 100
        mask = np.ones((25, 2), bool)
        mask[12, 0] = False
        y, support = smooth(x, mask, 7)
        self.assertFalse(support[9:16, 0].any())
        self.assertFalse(support[:3].any())
        self.assertFalse(support[-3:].any())
        np.testing.assert_array_equal(y[3:9, 0], 0)
        np.testing.assert_array_equal(y[16:22, 0], 100)
        self.assertTrue(np.isnan(y[~support]).all())
        self.assertTrue(support[12, 1])  # other hand stays independent

    def test_quadratic_units_and_shared_centers(self):
        t = np.arange(30, dtype=np.float32)/30
        x = np.zeros((30, 2, 21, 3), np.float32)
        x[..., 0] = t[:, None, None]**2
        mask = np.ones((30, 2), bool)
        mask[15, 0] = False
        centers = erode(mask, 4)
        np.testing.assert_allclose(differences(x, 2)[..., 0], 2, atol=2e-4)
        for w in (1, 3, 5, 7):
            y, support = smooth(x, mask, w)
            self.assertTrue(support[centers].all())
            acc = differences(y, 2)[centers[1:-1]]
            self.assertTrue(np.isfinite(acc).all())
            np.testing.assert_allclose(acc[..., 0], 2, atol=3e-4)

    def test_acceleration_matches_original_evaluator(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(35, 2, 21, 3)).astype(np.float32)
        gt = rng.normal(size=x.shape).astype(np.float32)
        mask = np.ones((35, 2), bool)
        mask[[0, 9, 10, 20], 0] = False
        mask[[6, 28], 1] = False
        m = derivative_mask(mask, 2)
        self.assertFalse(m[0].any())
        self.assertFalse(m[-1].any())
        expected, count = masked_acceleration_error_mps2(torch.from_numpy(x), torch.from_numpy(gt), torch.from_numpy(mask), 30)
        actual = np.linalg.norm(differences(x, 2)-differences(gt, 2), axis=-1)[m].mean()
        self.assertEqual(count, int(m.sum()))
        np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_identical_predictions_zero_error_on_common_support(self):
        rng = np.random.default_rng(9)
        gt = rng.normal(size=(25, 2, 21, 3)).astype(np.float32)
        mask = np.ones((25, 2), bool)
        mask[8, 0] = False
        centers = erode(mask, 4)
        x, _ = smooth(gt, mask, 1)
        result = common_metrics(x, gt, centers)
        self.assertEqual(result['n_position'], result['n_accel'])
        self.assertEqual(result['n_position'], int(centers.sum()))
        for name in ('mpjpe_mm', 'pa_mpjpe_mm', 'accel_mps2'):
            self.assertAlmostEqual(result[name], 0, places=4)


if __name__ == '__main__':
    unittest.main()
