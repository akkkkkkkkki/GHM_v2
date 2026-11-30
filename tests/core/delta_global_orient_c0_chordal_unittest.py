from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import torch

from model.hand_pipeline import (
    _delta_global_orient_c0_chordal_terms,
    _global_orient_c0_rollout_chordal_terms,
    compute_extra_global_loss,
)


class DeltaGlobalOrientC0ChordalTest(unittest.TestCase):
    def test_predicted_rollout_anchor_receives_gradient(self) -> None:
        gt_c0 = torch.zeros(1, 3, 2, 3)
        pred_delta = torch.zeros_like(gt_c0, requires_grad=True)
        pred_anchor = torch.tensor(
            [[[0.0, 0.0, 0.4], [0.0, 0.0, -0.3]]],
            requires_grad=True,
        )

        chordal, _ = _global_orient_c0_rollout_chordal_terms(
            pred_delta,
            gt_c0,
            pred_anchor,
        )
        chordal[:, 1:].mean().backward()

        self.assertIsNotNone(pred_anchor.grad)
        self.assertGreater(float(pred_anchor.grad.abs().sum()), 0.0)
        self.assertIsNotNone(pred_delta.grad)

    def test_identity_prediction_has_zero_loss(self) -> None:
        gt_c0 = torch.zeros(1, 3, 2, 3)
        pred_delta = torch.zeros_like(gt_c0)

        chordal, geodesic_deg = _delta_global_orient_c0_chordal_terms(
            pred_delta,
            gt_c0,
        )

        torch.testing.assert_close(chordal, torch.zeros_like(chordal))
        torch.testing.assert_close(geodesic_deg, torch.zeros_like(geodesic_deg))

    def test_quarter_turn_has_unit_scaled_squared_chordal(self) -> None:
        gt_c0 = torch.zeros(1, 2, 1, 3)
        gt_c0[:, 1, :, 2] = math.pi / 2
        pred_delta = torch.zeros_like(gt_c0)

        chordal, geodesic_deg = _delta_global_orient_c0_chordal_terms(
            pred_delta,
            gt_c0,
        )

        self.assertAlmostEqual(float(chordal[0, 0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(chordal[0, 1, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(geodesic_deg[0, 1, 0]), 90.0, places=5)

    def test_target_is_relative_to_first_frame_not_world_identity(self) -> None:
        gt_c0 = torch.zeros(1, 2, 1, 3)
        gt_c0[:, 0, :, 2] = math.pi / 3
        gt_c0[:, 1, :, 2] = math.pi / 2
        pred_delta = torch.zeros_like(gt_c0)
        pred_delta[:, 1, :, 2] = math.pi / 6

        chordal, geodesic_deg = _delta_global_orient_c0_chordal_terms(
            pred_delta,
            gt_c0,
        )

        torch.testing.assert_close(chordal, torch.zeros_like(chordal), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            geodesic_deg,
            torch.zeros_like(geodesic_deg),
            atol=1e-3,
            rtol=0.0,
        )

    def test_loss_backpropagates_to_prediction(self) -> None:
        gt_c0 = torch.zeros(1, 2, 1, 3)
        gt_c0[:, 1, :, 1] = 0.7
        pred_delta = torch.zeros_like(gt_c0, requires_grad=True)

        chordal, _ = _delta_global_orient_c0_chordal_terms(pred_delta, gt_c0)
        chordal.mean().backward()

        self.assertIsNotNone(pred_delta.grad)
        self.assertGreater(float(pred_delta.grad[:, 1].abs().sum()), 0.0)

    def test_global_loss_wires_weight_mask_target_and_gradient(self) -> None:
        batch_size, length, hands = 1, 2, 2
        gt_c0 = torch.zeros(batch_size, length, hands, 3)
        gt_c0[:, 1, :, 1] = 0.5
        pred_delta = torch.zeros_like(gt_c0, requires_grad=True)
        identity_extrinsics = torch.eye(4).reshape(1, 1, 4, 4).expand(
            batch_size,
            length,
            4,
            4,
        )
        inputs = {
            "mask": {
                "hand_valid_mask": torch.ones(
                    batch_size,
                    length,
                    hands,
                    dtype=torch.bool,
                ),
            },
            "T_w2c_raw": identity_extrinsics,
            "mano_params_w": {
                "global_orient": gt_c0,
                "transl": torch.zeros(batch_size, length, hands, 3),
                "pose": torch.zeros(batch_size, length, hands, 45),
                "shape": torch.zeros(batch_size, length, hands, 10),
            },
            "mano_params_c": {
                "global_orient": gt_c0,
            },
        }
        outputs = {
            "decode_dict": {
                "hand_pose": torch.zeros(batch_size, length, hands, 45),
                "betas": torch.zeros(batch_size, length, hands, 10),
                "delta_global_orient_c0": pred_delta,
                "transl_vel_c0": torch.zeros(batch_size, length, hands, 3),
            },
        }
        pipeline = SimpleNamespace(
            weights={"delta_global_orient_c0_chordal": 10.0},
            endecoder=None,
        )

        weighted_loss, loss_dict = compute_extra_global_loss(
            inputs,
            outputs,
            pipeline,
            mode="regression",
        )

        expected_raw = (1.0 - math.cos(0.5)) / 2.0
        self.assertAlmostEqual(
            float(loss_dict["delta_global_orient_c0_chordal_loss"]),
            expected_raw,
            places=6,
        )
        self.assertAlmostEqual(float(weighted_loss), expected_raw * 10.0, places=5)
        self.assertAlmostEqual(
            float(loss_dict["delta_global_orient_c0_error_deg"]),
            math.degrees(0.5) / 2.0,
            places=4,
        )

        weighted_loss.backward()
        self.assertGreater(float(pred_delta.grad[:, 1].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
