import unittest
from unittest.mock import patch

import torch

from script.eval_metrics.run_fullbig450k_all333_world import selected_seqs
from script.eval_metrics.score_fullbig450k_all333_world import (
    METHODS, SCOPES, coverage, metric_deltas, score, summarize,
)


def metrics(w, wa, count, w_count=None):
    return dict(w_mpjpe_mm=w, wa_mpjpe_mm=wa, valid_hand_frames=count,
                w_valid_hand_frames=count if w_count is None else w_count,
                wa_valid_hand_frames=count)


class WorldProtocolTests(unittest.TestCase):
    def test_manifest_preserves_explicit_noncontiguous_order(self):
        values = [str(i * 3 + 7) for i in range(333)][::-1]
        with patch("script.eval_metrics.run_fullbig450k_all333_world.read", return_value={"seqs": values}):
            self.assertEqual(selected_seqs("unused"), values)

    def test_manifest_rejects_duplicate_and_wrong_count(self):
        for values in (["7"] * 333, list(range(70))):
            with patch("script.eval_metrics.run_fullbig450k_all333_world.read", return_value={"seqs": values}):
                with self.assertRaises(ValueError):
                    selected_seqs("unused")

    def test_hand_frame_weighting_not_sequence_mean(self):
        rows = []
        for count, value in ((2, 10.), (8, 20.)):
            rows.append(dict(gt_counts={s: count * 2 for s in SCOPES},
                             protocol_counts={s: count for s in SCOPES},
                             matched={m: {s: metrics(value, value / 2, count) for s in SCOPES}
                                      for m in METHODS}))
        x = summarize(rows, "matched")["both"]["ghm_gt"]
        self.assertEqual(x["w_mpjpe_mm"], 18.)
        self.assertEqual(x["wa_mpjpe_mm"], 9.)
        self.assertEqual(x["valid_hand_frames"], 10)
        self.assertEqual(x["coverage_of_gt"], .5)

    def test_mask_support_separate_from_w_evaluable_support(self):
        x = coverage(metrics(None, 2., 1, w_count=0), 2, 1)
        self.assertEqual(x["coverage_of_protocol"], 1.)
        self.assertEqual(x["w_coverage_of_protocol"], 0.)
        self.assertEqual(x["wa_coverage_of_protocol"], 1.)

    def test_reproduction_checks_counts_not_just_values(self):
        self.assertFalse(metric_deltas(metrics(1., 2., 3), metrics(1., 2., 4))["passed"])
        self.assertTrue(metric_deltas(metrics(1.001, 2., 4), metrics(1., 2., 4))["passed"])
        self.assertFalse(metric_deltas(metrics(1.1, 2., 4), metrics(1., 2., 4))["passed"])

    def test_missing_metric_comparison(self):
        self.assertTrue(metric_deltas(metrics(None, None, 0), metrics(None, None, 0))["passed"])

    def test_no_silent_frame_truncation(self):
        with self.assertRaises(ValueError):
            score(torch.zeros(3, 2, 21, 3), torch.zeros(2, 2, 21, 3), torch.ones(2, 2, dtype=torch.bool))

    def test_nonfinite_selected_prediction_fails(self):
        with self.assertRaises(ValueError):
            score(torch.full((2, 2, 21, 3), float("nan")), torch.zeros(2, 2, 21, 3), torch.ones(2, 2, dtype=torch.bool))

    def test_per_hand_sim3_and_sparse_reference_frames(self):
        torch.manual_seed(12)
        gt = torch.randn(6, 2, 21, 3)
        pred = gt * 2.5 + torch.tensor([10., -2., 3.])
        mask = torch.zeros(6, 2, dtype=torch.bool)
        mask[[2, 4, 5], 0] = True
        mask[[1, 3, 5], 1] = True
        result = score(pred, gt, mask)
        self.assertEqual(result["both"]["w_valid_hand_frames"], 6)
        self.assertEqual(result["left"]["wa_valid_hand_frames"], 3)
        self.assertLess(result["both"]["w_mpjpe_mm"], .01)
        self.assertLess(result["both"]["wa_mpjpe_mm"], .01)


if __name__ == "__main__":
    unittest.main()
