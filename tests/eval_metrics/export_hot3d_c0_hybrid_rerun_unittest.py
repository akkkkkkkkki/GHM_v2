from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from script.eval_metrics.export_hot3d_c0_hybrid_rerun import (
    finite_focus_points,
    prediction_mode,
    transform_world_to_c0,
)


class TransformWorldToC0Test(unittest.TestCase):
    def test_matches_homogeneous_transform_for_batched_points(self) -> None:
        angle = np.deg2rad(37.0)
        transform = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0, 0.4],
                [np.sin(angle), np.cos(angle), 0.0, -0.2],
                [0.0, 0.0, 1.0, 1.3],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        points = np.array(
            [
                [[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]],
                [[[-1.0, 0.5, 2.0], [4.0, -3.0, 0.1]]],
            ],
            dtype=np.float32,
        )
        homogeneous = np.concatenate(
            (points, np.ones((*points.shape[:-1], 1), dtype=np.float32)), axis=-1
        )
        expected = np.einsum("ij,...j->...i", transform, homogeneous)[..., :3]
        actual = transform_world_to_c0(points, transform)
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_rejects_non_xyz_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "ending in xyz"):
            transform_world_to_c0(np.zeros((2, 4)), np.eye(4))


class HybridMaskTest(unittest.TestCase):
    def test_prediction_mode_distinguishes_visible_infill_and_context(self) -> None:
        scene = SimpleNamespace(
            regression_mask=np.array([[True, False], [False, False]]),
            rollout_mask=np.array([[False, True], [True, False]]),
            rollout_target_mask=np.array([[False, True], [False, False]]),
        )
        self.assertEqual(prediction_mode(scene, 0, 0), "visible_regression")
        self.assertEqual(prediction_mode(scene, 0, 1), "infill")
        self.assertEqual(prediction_mode(scene, 1, 0), "rollout_context")
        self.assertEqual(prediction_mode(scene, 1, 1), "none")

    def test_focus_points_use_only_masked_finite_meshes(self) -> None:
        gt = np.full((2, 2, 1, 3), np.nan, dtype=np.float32)
        pred = np.full_like(gt, np.nan)
        gt[0, 0, 0] = [1.0, 2.0, 3.0]
        pred[1, 1, 0] = [4.0, 5.0, 6.0]
        points = finite_focus_points(
            gt,
            pred,
            np.array([[True, False], [False, False]]),
            np.array([[False, False], [False, True]]),
        )
        np.testing.assert_array_equal(
            points,
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        )


if __name__ == "__main__":
    unittest.main()
