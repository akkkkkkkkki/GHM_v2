from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from model.hand_pipeline import (
    _absolute_go_c0_to_ci_consistency_terms,
    _global_orient_c0_chordal_terms,
    compute_extra_global_loss,
)
from model.mano_endecoder import MANOEnDecoder
from model.utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    matrix_to_rotation_6d,
)
from script.compute_mano_stats_hdf5 import feature_metadata_for_encode_type


class Cam0AbsGoAbsTranslTest(unittest.TestCase):
    def _encoder(self) -> MANOEnDecoder:
        encoder = MANOEnDecoder.__new__(MANOEnDecoder)
        torch.nn.Module.__init__(encoder)
        encoder.encode_type = "cam0_abs_go_abs_transl"
        encoder.num_hand_joints = 15
        encoder.FEATURE_DIMS_PER_HAND = {
            "hand_pose_r6d": 90,
            "betas": 10,
            "global_orient_c_r6d": 6,
            "global_orient_c0_r6d": 6,
            "transl_c0": 3,
        }
        encoder.motion_dim_per_hand = 115
        encoder.motion_dim_total = 230
        encoder._setup_indices()
        encoder.register_buffer("mean", torch.zeros(230, dtype=torch.float32))
        encoder.register_buffer("std", torch.ones(230, dtype=torch.float32))
        return encoder

    def test_encode_decode_uses_absolute_c0_root_fields(self) -> None:
        encoder = self._encoder()
        batch, length, hands = 1, 3, 2
        global_orient_c0 = torch.tensor(
            [[
                [[0.10, -0.05, 0.20], [-0.15, 0.08, -0.05]],
                [[0.14, -0.01, 0.28], [-0.10, 0.12, 0.02]],
                [[0.20, 0.03, 0.35], [-0.04, 0.18, 0.08]],
            ]],
            dtype=torch.float32,
        )
        transl_c0 = torch.tensor(
            [[
                [[0.20, -0.10, 0.70], [-0.15, 0.05, 0.80]],
                [[0.24, -0.08, 0.73], [-0.12, 0.07, 0.82]],
                [[0.29, -0.04, 0.77], [-0.08, 0.10, 0.85]],
            ]],
            dtype=torch.float32,
        )
        encoder.get_offset_aware_mano_params_c0 = (
            lambda *args, **kwargs: (global_orient_c0, transl_c0)
        )
        inputs = {
            "mano_params_c": {
                "pose": torch.zeros(batch, length, hands, 45),
                "shape": torch.zeros(batch, length, hands, 10),
                "global_orient": torch.zeros(batch, length, hands, 3),
            },
            "mano_params_w": {
                "global_orient": global_orient_c0,
                "transl": transl_c0,
            },
            "T_w2c_raw": torch.eye(4).reshape(1, 1, 4, 4).expand(
                batch, length, 4, 4
            ),
        }

        latent = encoder.encode(inputs, normalize=False)
        expected_r6d = matrix_to_rotation_6d(
            axis_angle_to_matrix(global_orient_c0)
        )
        for hand in range(hands):
            offset = hand * encoder.motion_dim_per_hand
            torch.testing.assert_close(
                latent[:, :, offset + 106 : offset + 112],
                expected_r6d[:, :, hand],
            )
            torch.testing.assert_close(
                latent[:, :, offset + 112 : offset + 115],
                transl_c0[:, :, hand],
            )

        decoded = encoder.decode(latent)
        self.assertIn("global_orient_c0", decoded)
        self.assertIn("transl_c0", decoded)
        self.assertNotIn("delta_global_orient_prev", decoded)
        torch.testing.assert_close(
            axis_angle_to_matrix(decoded["global_orient_c0"]),
            axis_angle_to_matrix(global_orient_c0),
            atol=2e-6,
            rtol=0,
        )
        torch.testing.assert_close(decoded["transl_c0"], transl_c0)

    def test_absolute_go_consistency_uses_each_frame_without_rollout(self) -> None:
        student_go_c0 = torch.tensor(
            [[
                [[0.1, 0.0, 0.2], [-0.1, 0.1, 0.0]],
                [[0.2, 0.1, 0.3], [0.0, 0.2, 0.1]],
            ]],
            dtype=torch.float32,
            requires_grad=True,
        )
        camera_go = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.05, -0.03, 0.08]]],
            dtype=torch.float32,
        )
        camera_rot = axis_angle_to_matrix(camera_go)
        extrinsics = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 2, 1, 1)
        extrinsics[:, :, :3, :3] = camera_rot
        teacher_go_ci = matrix_to_axis_angle(
            camera_rot[:, :, None] @ axis_angle_to_matrix(student_go_c0.detach())
        ).requires_grad_()

        chordal, _, valid, _ = _absolute_go_c0_to_ci_consistency_terms(
            student_go_c0,
            teacher_go_ci,
            extrinsics,
        )
        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(
            chordal,
            torch.zeros_like(chordal),
            atol=3e-6,
            rtol=0,
        )
        perturbed = student_go_c0.detach().clone().requires_grad_()
        with torch.no_grad():
            perturbed[:, 1, :, 1] += 0.1
        loss = _absolute_go_c0_to_ci_consistency_terms(
            perturbed,
            teacher_go_ci,
            extrinsics,
        )[0].sum()
        loss.backward()
        self.assertGreater(float(perturbed.grad.abs().sum()), 0.0)
        self.assertIsNone(teacher_go_ci.grad)

    def test_absolute_chordal_and_stats_metadata(self) -> None:
        gt = torch.tensor([[[[0.1, -0.2, 0.3], [0.0, 0.2, -0.1]]]])
        chordal, geodesic = _global_orient_c0_chordal_terms(gt, gt)
        torch.testing.assert_close(chordal, torch.zeros_like(chordal), atol=1e-6, rtol=0)
        torch.testing.assert_close(geodesic, torch.zeros_like(geodesic), atol=0.1, rtol=0)
        self.assertEqual(
            feature_metadata_for_encode_type("cam0_abs_go_abs_transl"),
            {
                "translation_feature_name": "transl_c0",
                "root_orientation_feature_name": "global_orient_c0_r6d",
                "aux_orientation_feature_name": "global_orient_c_r6d",
            },
        )

    def test_absolute_c0_chordal_replaces_rollout_loss_in_regression(self) -> None:
        batch, length, hands = 1, 2, 2
        gt_go = torch.tensor(
            [[
                [[0.1, 0.0, 0.2], [-0.1, 0.1, 0.0]],
                [[0.2, 0.1, 0.3], [0.0, 0.2, 0.1]],
            ]],
            dtype=torch.float32,
        )
        pred_go = gt_go.clone().requires_grad_()
        with torch.no_grad():
            pred_go[:, 1, :, 1] += 0.1
        transl = torch.zeros(batch, length, hands, 3)
        pose = torch.zeros(batch, length, hands, 45)
        betas = torch.zeros(batch, length, hands, 10)
        extrinsics = torch.eye(4).reshape(1, 1, 4, 4).expand(
            batch, length, 4, 4
        )
        inputs = {
            "mask": {
                "hand_valid_mask": torch.ones(
                    batch, length, hands, dtype=torch.bool
                )
            },
            "T_w2c_raw": extrinsics,
            "mano_params_w": {
                "global_orient": gt_go,
                "transl": transl,
                "pose": pose,
                "shape": betas,
            },
        }
        outputs = {
            "decode_dict": {
                "hand_pose": pose,
                "betas": betas,
                "global_orient_c0": pred_go,
                "transl_c0": transl,
            }
        }
        endecoder = SimpleNamespace(
            get_offset_aware_mano_params_c0=(
                lambda *args, **kwargs: (gt_go, transl)
            )
        )
        pipeline = SimpleNamespace(
            weights={"global_orient_c0_chordal": 1.0},
            args={"go_c0_chordal_modes": ["regression"]},
            endecoder=endecoder,
        )

        regression_loss, regression_terms = compute_extra_global_loss(
            inputs, outputs, pipeline, mode="regression"
        )
        diffusion_loss, diffusion_terms = compute_extra_global_loss(
            inputs, outputs, pipeline, mode="diffusion"
        )
        self.assertGreater(float(regression_loss), 0.0)
        self.assertIn("global_orient_c0_chordal_loss", regression_terms)
        self.assertEqual(float(diffusion_loss), 0.0)
        self.assertNotIn("global_orient_c0_chordal_loss", diffusion_terms)
        regression_loss.backward()
        self.assertGreater(float(pred_go.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
