"""Checks for exact-support reuse and per-hand metric alignment."""
import unittest

import torch

from script.eval_metrics.rescore_common70_world_matched import check_metrics, require_same_mask, score


class MatchedWorldTest(unittest.TestCase):
    def test_equal_counts_different_frames_cannot_reuse_hawor(self):
        a = torch.tensor([[True, False], [False, True]])
        b = torch.tensor([[False, True], [True, False]])
        self.assertEqual(int(a.sum()), int(b.sum()))
        with self.assertRaisesRegex(ValueError, "mask changed"):
            require_same_mask(a, b)

    def test_identical_mask_can_reuse_hawor(self):
        a = torch.tensor([[True, False], [False, True]])
        require_same_mask(a.clone(), a)

    def test_reproduction_checks_values_and_counts(self):
        a = {"w_mpjpe_mm": 10., "wa_mpjpe_mm": 5., "w_valid_hand_frames": 10, "wa_valid_hand_frames": 10}
        check_metrics(a, dict(a), "test")
        with self.assertRaisesRegex(ValueError, "support mismatch"):
            check_metrics({**a, "w_valid_hand_frames": 9}, a, "test")
        with self.assertRaisesRegex(ValueError, "failed reproduction"):
            check_metrics({**a, "w_mpjpe_mm": 11.}, a, "test")

    def test_mask_change_refits_w_not_just_reweights(self):
        generator = torch.Generator().manual_seed(12)
        gt = torch.randn(5, 2, 21, 3, generator=generator) * .03
        pred = gt.clone()
        pred[:2] += .1
        full = torch.ones(5, 2, dtype=torch.bool)
        common = full.clone()
        common[:2] = False
        before, after = score(pred, gt, full), score(pred, gt, common)
        self.assertEqual(after["both"]["w_valid_hand_frames"], 6)
        self.assertEqual(after["left"]["w_valid_hand_frames"], 3)
        self.assertLess(after["both"]["w_mpjpe_mm"], .001)
        self.assertGreater(before["both"]["w_mpjpe_mm"], 1.)


if __name__ == "__main__":
    unittest.main()
