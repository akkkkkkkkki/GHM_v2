from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from script.eval_metrics.hawor_hot3d_sample import corrected_hawor_left_mano_layer


class _FakeManoLayer:
    def __init__(self) -> None:
        self.th_shapedirs = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
        self.eval_calls = 0

    def eval(self):
        self.eval_calls += 1
        return self


class CorrectedHaWoRLeftManoLayerTest(unittest.TestCase):
    def test_flips_only_first_shape_direction_and_caches_layer(self) -> None:
        original = _FakeManoLayer()
        original_values = original.th_shapedirs.clone()
        endecoder = SimpleNamespace(mano_layer_left=original)

        corrected = corrected_hawor_left_mano_layer(endecoder)

        torch.testing.assert_close(original.th_shapedirs, original_values)
        torch.testing.assert_close(
            corrected.th_shapedirs[:, 0, :], -original_values[:, 0, :]
        )
        torch.testing.assert_close(
            corrected.th_shapedirs[:, 1:, :], original_values[:, 1:, :]
        )
        self.assertEqual(corrected.eval_calls, 1)
        self.assertIs(corrected_hawor_left_mano_layer(endecoder), corrected)
        self.assertEqual(corrected.eval_calls, 1)


if __name__ == "__main__":
    unittest.main()
