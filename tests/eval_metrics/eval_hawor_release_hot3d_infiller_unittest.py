from __future__ import annotations

import unittest

import numpy as np
import torch

from script.eval_metrics.eval_hawor_release_hot3d_infiller import (
    add_aligned_metrics,
    contiguous_segments,
    empty_metric_accumulator,
    select_release_window,
    summarize_accumulator,
)


def identity_align(
    target: torch.Tensor,
    prediction: torch.Tensor,
    *,
    fixed_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del prediction, fixed_scale
    batch_shape = target.shape[:-2]
    return (
        torch.ones(*batch_shape, 1),
        torch.eye(3).reshape(*(1,) * len(batch_shape), 3, 3).repeat(
            *batch_shape, 1, 1
        ),
        torch.zeros(*batch_shape, 3),
    )


class HaworReleaseInfillerHelpersTest(unittest.TestCase):
    def test_contiguous_segments(self) -> None:
        mask = np.array([False, True, True, False, True, False])
        self.assertEqual(contiguous_segments(mask), [(1, 3), (4, 5)])

    def test_release_window_contains_two_sided_anchors(self) -> None:
        visible = np.ones((2, 30), dtype=bool)
        visible[1, 10:15] = False
        selected = select_release_window(
            visible=visible,
            side_index=1,
            start=10,
            end=15,
            horizon=20,
        )
        self.assertEqual(selected, (9, 29, 9, 15))

    def test_release_window_rejects_unbounded_gap(self) -> None:
        visible = np.ones((2, 20), dtype=bool)
        visible[1, 10:] = False
        self.assertIsNone(
            select_release_window(
                visible=visible,
                side_index=1,
                start=10,
                end=20,
                horizon=20,
            )
        )

    def test_identical_motion_metrics_are_zero(self) -> None:
        gt = torch.arange(5 * 21 * 3, dtype=torch.float32).reshape(5, 21, 3)
        mask = torch.ones(5, dtype=torch.bool)
        accumulator = empty_metric_accumulator()
        runtime = {
            "align_pcl": identity_align,
            "batch_compute_similarity_transform_torch": lambda pred, target: pred,
        }
        self.assertTrue(
            add_aligned_metrics(
                accumulator=accumulator,
                gt=gt,
                pred=gt.clone(),
                gt_trans=gt[:, 0],
                pred_trans=gt[:, 0].clone(),
                fit_mask=mask,
                score_mask=mask,
                runtime=runtime,
            )
        )
        result = summarize_accumulator(accumulator, windows=1)
        self.assertEqual(result["windows"], 1)
        self.assertAlmostEqual(float(result["w_mpjpe_mm"]), 0.0)
        self.assertAlmostEqual(float(result["wa_mpjpe_mm"]), 0.0)
        self.assertAlmostEqual(float(result["pa_mpjpe_mm"]), 0.0)
        self.assertAlmostEqual(float(result["rte_percent"]), 0.0)


    def test_rte_uses_global_mano_translation(self) -> None:
        joints = torch.zeros((4, 21, 3), dtype=torch.float32)
        gt_trans = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
             [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
        )
        pred_trans = gt_trans.clone()
        pred_trans[-1, 0] = 5.0
        mask = torch.ones(4, dtype=torch.bool)
        accumulator = empty_metric_accumulator()
        runtime = {
            "align_pcl": identity_align,
            "batch_compute_similarity_transform_torch": lambda pred, target: pred,
        }
        add_aligned_metrics(
            accumulator=accumulator,
            gt=joints,
            pred=joints.clone(),
            gt_trans=gt_trans,
            pred_trans=pred_trans,
            fit_mask=mask,
            score_mask=mask,
            runtime=runtime,
        )
        result = summarize_accumulator(accumulator, windows=1)
        self.assertAlmostEqual(float(result["w_mpjpe_mm"]), 0.0)
        self.assertGreater(float(result["rte_percent"]), 0.0)


if __name__ == "__main__":
    unittest.main()
