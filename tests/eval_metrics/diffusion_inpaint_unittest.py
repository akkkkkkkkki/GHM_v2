from __future__ import annotations

import unittest

import torch

from script.eval_metrics.run_hot3d_diffusion_inpaint_model import (
    clamp_clean_prediction,
    expand_hand_mask_to_motion,
)


class DiffusionInpaintMaskTest(unittest.TestCase):
    def test_expands_each_hand_into_its_contiguous_latent_block(self) -> None:
        hand_mask = torch.tensor([[[True, False], [False, True]]])
        actual = expand_hand_mask_to_motion(hand_mask, motion_dim_per_hand=3)
        expected = torch.tensor(
            [
                [
                    [True, True, True, False, False, False],
                    [False, False, False, True, True, True],
                ]
            ]
        )
        torch.testing.assert_close(actual, expected)

    def test_clean_clamp_keeps_known_and_generated_unknown_values(self) -> None:
        predicted = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6)
        regression = -torch.ones_like(predicted)
        hand_mask = torch.tensor([[[True, False], [False, True]]])
        motion_mask = expand_hand_mask_to_motion(hand_mask, motion_dim_per_hand=3)
        actual = clamp_clean_prediction(predicted, regression, motion_mask)
        expected = predicted.clone()
        expected[0, 0, :3] = -1
        expected[0, 1, 3:] = -1
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
