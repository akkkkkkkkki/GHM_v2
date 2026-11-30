import unittest

import torch

from model.hand_pipeline import _metric_depth_loss_terms


class DirectDepthCLossTest(unittest.TestCase):
    def test_uses_metric_z_and_reports_millimeters(self):
        pred = torch.tensor([[[[1.0, 2.0, 0.62]]]], requires_grad=True)
        target = torch.tensor([[[[9.0, 8.0, 0.60]]]])

        squared_m2, absolute_mm = _metric_depth_loss_terms(pred, target)

        torch.testing.assert_close(squared_m2, torch.tensor([[[0.0004]]]))
        torch.testing.assert_close(absolute_mm, torch.tensor([[[20.0]]]))
        squared_m2.sum().backward()
        torch.testing.assert_close(pred.grad[..., :2], torch.zeros_like(pred.grad[..., :2]))
        self.assertGreater(float(pred.grad[..., 2].abs().item()), 0.0)

    def test_nonfinite_errors_are_safe_for_masked_reduction(self):
        pred = torch.tensor([[[[0.0, 0.0, float("nan")]]]])
        target = torch.tensor([[[[0.0, 0.0, 0.60]]]])

        squared_m2, absolute_mm = _metric_depth_loss_terms(pred, target)

        torch.testing.assert_close(squared_m2, torch.zeros_like(squared_m2))
        torch.testing.assert_close(absolute_mm, torch.zeros_like(absolute_mm))

    def test_rejects_incompatible_translation_shapes(self):
        with self.assertRaisesRegex(ValueError, "matching camera-translation shapes"):
            _metric_depth_loss_terms(torch.zeros(1, 3), torch.zeros(2, 3))
        with self.assertRaisesRegex(ValueError, "ending in xyz"):
            _metric_depth_loss_terms(torch.zeros(1, 2), torch.zeros(1, 2))


if __name__ == "__main__":
    unittest.main()
