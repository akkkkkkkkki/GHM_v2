from __future__ import annotations

import unittest

import torch

from script.eval_metrics.eval_hot3d_translation_bridge import (
    endpoint_corrected_rollout,
)


class EndpointCorrectedRolloutTest(unittest.TestCase):
    def test_bridge_hits_both_anchors_and_preserves_velocity_shape(self) -> None:
        velocity = torch.zeros(5, 2, 3)
        velocity[1:, 0, 0] = torch.tensor([1.0, 2.0, -1.0, 1.0])
        anchors = torch.zeros_like(velocity)
        anchors[0, 0, 0] = 10.0
        anchors[4, 0, 0] = 18.0
        valid = torch.zeros(5, 2, dtype=torch.bool)
        valid[0, 0] = True
        valid[4, 0] = True
        segments = [
            {
                "start": 1,
                "end_exclusive": 4,
                "side_index": 0,
            }
        ]

        output, filled, skipped = endpoint_corrected_rollout(
            velocity, anchors, valid, segments
        )

        self.assertEqual(skipped, [])
        self.assertTrue(torch.equal(filled[:, 0], torch.tensor([False, True, True, True, False])))
        self.assertAlmostEqual(float(output[0, 0, 0]), 10.0)
        self.assertAlmostEqual(float(output[4, 0, 0]), 18.0)
        # Raw endpoint is 13, so the +5 drift is distributed as 0,1.25,...,5.
        expected = torch.tensor([10.0, 12.25, 15.50, 15.75, 18.0])
        self.assertTrue(torch.allclose(output[:, 0, 0], expected))

    def test_missing_anchor_skips_only_that_segment(self) -> None:
        velocity = torch.zeros(4, 2, 3)
        anchors = torch.zeros_like(velocity)
        valid = torch.zeros(4, 2, dtype=torch.bool)
        valid[0, 1] = True

        output, filled, skipped = endpoint_corrected_rollout(
            velocity,
            anchors,
            valid,
            [{"start": 1, "end_exclusive": 3, "side_index": 1}],
        )

        self.assertFalse(filled.any())
        self.assertTrue(torch.isnan(output).all())
        self.assertEqual(skipped[0]["reason"], "missing_finite_pred_cam_anchor")

    def test_velocity_index_t_is_delta_from_t_minus_one(self) -> None:
        velocity = torch.zeros(3, 2, 3)
        velocity[1, 0, 2] = 2.0
        velocity[2, 0, 2] = 3.0
        anchors = torch.zeros_like(velocity)
        anchors[0, 0, 2] = 4.0
        anchors[2, 0, 2] = 9.0
        valid = torch.zeros(3, 2, dtype=torch.bool)
        valid[0, 0] = valid[2, 0] = True

        output, _, _ = endpoint_corrected_rollout(
            velocity,
            anchors,
            valid,
            [{"start": 1, "end_exclusive": 2, "side_index": 0}],
        )

        self.assertTrue(torch.allclose(output[:, 0, 2], torch.tensor([4.0, 6.0, 9.0])))


if __name__ == "__main__":
    unittest.main()
