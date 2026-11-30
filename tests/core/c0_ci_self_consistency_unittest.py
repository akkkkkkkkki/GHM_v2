import unittest

import torch
import torch.nn as nn

from model.hand_diffusion import (
    _ema_update_module_,
    _resolve_go_consistency_teacher_config,
)

from model.hand_pipeline import (
    _consistency_enabled_for_mode,
    _consistency_timestep_sample_mask,
    _go_c0_to_ci_consistency_terms,
    _wrist_c0_to_ci_consistency_terms,
)
from model.utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)


def _make_extrinsics(rotations, translations):
    batch, length = rotations.shape[:2]
    output = torch.eye(4).reshape(1, 1, 4, 4).repeat(batch, length, 1, 1)
    output[:, :, :3, :3] = rotations
    output[:, :, :3, 3] = translations
    return output


class ConsistencyModeGateTest(unittest.TestCase):
    def test_go_and_translation_can_be_gated_independently(self):
        args = {
            "consistency_modes": ["regression", "diffusion"],
            "go_consistency_modes": ["regression"],
            "transl_consistency_modes": ["regression", "diffusion"],
        }

        self.assertTrue(
            _consistency_enabled_for_mode(
                args, "regression", option_name="go_consistency_modes"
            )
        )
        self.assertFalse(
            _consistency_enabled_for_mode(
                args, "diffusion", option_name="go_consistency_modes"
            )
        )
        self.assertTrue(
            _consistency_enabled_for_mode(
                args, "diffusion", option_name="transl_consistency_modes"
            )
        )

    def test_null_override_falls_back_to_legacy_shared_modes(self):
        args = {
            "consistency_modes": ["regression"],
            "go_consistency_modes": None,
        }

        self.assertTrue(
            _consistency_enabled_for_mode(
                args, "regression", option_name="go_consistency_modes"
            )
        )
        self.assertFalse(
            _consistency_enabled_for_mode(
                args, "diffusion", option_name="go_consistency_modes"
            )
        )

    def test_invalid_family_override_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "go_consistency_modes"):
            _consistency_enabled_for_mode(
                {"go_consistency_modes": ["teacher"]},
                "regression",
                option_name="go_consistency_modes",
            )

    def test_diffusion_timestep_gate_is_applied_per_sample(self):
        mask = _consistency_timestep_sample_mask(
            {"model_output": {"t": torch.tensor([0, 500, 501, 999])}},
            "diffusion",
            {"go_consistency_diffusion_max_t": 500},
            batch_size=4,
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(
            mask,
            torch.tensor([True, True, False, False]),
        )

    def test_timestep_gate_does_not_change_regression(self):
        mask = _consistency_timestep_sample_mask(
            {"model_output": {}},
            "regression",
            {"go_consistency_diffusion_max_t": 500},
            batch_size=3,
            device=torch.device("cpu"),
        )
        self.assertTrue(bool(mask.all()))

    def test_timestep_gate_rejects_missing_or_invalid_t(self):
        with self.assertRaisesRegex(ValueError, "model_output\\['t'\\]"):
            _consistency_timestep_sample_mask(
                {"model_output": {}},
                "diffusion",
                {"go_consistency_diffusion_max_t": 500},
                batch_size=2,
                device=torch.device("cpu"),
            )
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            _consistency_timestep_sample_mask(
                {"model_output": {"t": torch.tensor([0, 1])}},
                "diffusion",
                {"go_consistency_diffusion_max_t": 0.5},
                batch_size=2,
                device=torch.device("cpu"),
            )


class DiffusionGoEmaTeacherTest(unittest.TestCase):
    def test_teacher_config_preserves_moving_default_and_resolves_ema(self):
        self.assertEqual(
            _resolve_go_consistency_teacher_config({})["mode"],
            "moving",
        )
        config = _resolve_go_consistency_teacher_config(
            {
                "go_consistency_diffusion_teacher": {
                    "mode": "ema",
                    "ema_decay": 0.9,
                    "match_student_rng": True,
                }
            }
        )
        self.assertEqual(config["mode"], "ema")
        self.assertEqual(config["ema_decay"], 0.9)
        self.assertTrue(config["match_student_rng"])

    def test_invalid_teacher_config_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "mode"):
            _resolve_go_consistency_teacher_config(
                {"go_consistency_diffusion_teacher": {"mode": "frozen-ish"}}
            )
        with self.assertRaisesRegex(ValueError, "ema_decay"):
            _resolve_go_consistency_teacher_config(
                {
                    "go_consistency_diffusion_teacher": {
                        "mode": "ema",
                        "ema_decay": 1.0,
                    }
                }
            )

    def test_ema_update_uses_source_parameters_and_copies_buffers(self):
        source = nn.BatchNorm1d(2)
        teacher = nn.BatchNorm1d(2)
        with torch.no_grad():
            source.weight.fill_(4.0)
            teacher.weight.fill_(2.0)
            source.bias.fill_(6.0)
            teacher.bias.fill_(2.0)
            source.running_mean.fill_(3.0)
            teacher.running_mean.zero_()

        _ema_update_module_(teacher, source, decay=0.75)

        torch.testing.assert_close(teacher.weight, torch.full_like(teacher.weight, 2.5))
        torch.testing.assert_close(teacher.bias, torch.full_like(teacher.bias, 3.0))
        torch.testing.assert_close(teacher.running_mean, source.running_mean)


class C0CiSelfConsistencyTest(unittest.TestCase):
    def test_go_c0_to_ci_is_zero_for_consistent_predictions(self):
        camera_aa = torch.tensor(
            [[[0.20, -0.10, 0.05], [0.25, -0.08, 0.02], [0.10, 0.05, -0.10]]],
            dtype=torch.float32,
        )
        hand_world_aa = torch.tensor(
            [
                [
                    [[0.10, 0.20, -0.10], [-0.20, 0.10, 0.05]],
                    [[0.15, 0.18, -0.05], [-0.10, 0.12, 0.08]],
                    [[0.20, 0.12, 0.02], [-0.05, 0.18, 0.02]],
                ]
            ],
            dtype=torch.float32,
        )
        R_w2ci = axis_angle_to_matrix(camera_aa)
        R_world_hand = axis_angle_to_matrix(hand_world_aa)
        R_ci_hand = R_w2ci[:, :, None] @ R_world_hand
        R_c0_hand = R_w2ci[:, :1, None] @ R_world_hand
        delta_c0 = R_c0_hand[:, :1].transpose(-1, -2) @ R_c0_hand
        T_w2c = _make_extrinsics(R_w2ci, torch.zeros(1, 3, 3))

        chordal, degrees, valid, _ = _go_c0_to_ci_consistency_terms(
            matrix_to_axis_angle(delta_c0),
            matrix_to_axis_angle(R_ci_hand),
            T_w2c,
        )

        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(chordal, torch.zeros_like(chordal), atol=2e-6, rtol=0)
        torch.testing.assert_close(degrees, torch.zeros_like(degrees), atol=0.15, rtol=0)

    def test_go_ci_teacher_is_detached(self):
        delta = torch.zeros(1, 2, 2, 3, requires_grad=True)
        teacher = torch.zeros(1, 2, 2, 3, requires_grad=True)
        with torch.no_grad():
            delta[:, 1, :, 0] = 0.2
        T_w2c = _make_extrinsics(
            torch.eye(3).reshape(1, 1, 3, 3).repeat(1, 2, 1, 1),
            torch.zeros(1, 2, 3),
        )

        chordal, _, _, _ = _go_c0_to_ci_consistency_terms(delta, teacher, T_w2c)
        chordal.sum().backward()

        self.assertIsNotNone(delta.grad)
        self.assertGreater(float(delta.grad.abs().sum()), 0.0)
        self.assertIsNone(teacher.grad)

    def test_wrist_rollout_matches_pred_cam_teacher_and_detaches_it(self):
        R_w2ci = axis_angle_to_matrix(
            torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.2, 0.0], [0.1, 0.2, 0.0]]])
        )
        t_w2ci = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.05, -0.02, 0.01], [0.08, -0.01, 0.03]]]
        )
        T_w2c = _make_extrinsics(R_w2ci, t_w2ci)

        transl_vel_c0 = torch.tensor(
            [
                [
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    [[0.02, -0.01, 0.03], [-0.01, 0.01, 0.02]],
                    [[0.01, 0.02, 0.00], [0.02, -0.01, 0.01]],
                ]
            ],
            requires_grad=True,
        )
        teacher_transl_ci = torch.zeros(1, 3, 2, 3, requires_grad=True)
        teacher_transl_ci.data[:, 0] = torch.tensor(
            [[[0.20, -0.10, 0.70], [-0.15, 0.05, 0.80]]]
        )
        root_offset_c0 = torch.tensor(
            [[[[0.09, 0.01, 0.0], [-0.09, 0.01, 0.0]]] * 3]
        )

        increments = transl_vel_c0.detach().clone()
        increments[:, 0] = 0
        transl_c0 = teacher_transl_ci.detach()[:, :1] + increments.cumsum(dim=1)
        wrist_c0 = root_offset_c0 + transl_c0
        R_i0 = R_w2ci @ R_w2ci[:, :1].transpose(-1, -2)
        t_i0 = t_w2ci - torch.einsum(
            "blij,blj->bli",
            R_i0,
            t_w2ci[:, :1].expand(-1, 3, -1),
        )
        teacher_wrist_ci = (
            torch.einsum("blij,blhj->blhi", R_i0, wrist_c0)
            + t_i0[:, :, None]
        ).requires_grad_()

        l1, distance_cm, valid, _ = _wrist_c0_to_ci_consistency_terms(
            transl_vel_c0,
            teacher_transl_ci,
            root_offset_c0,
            teacher_wrist_ci,
            T_w2c,
        )

        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(l1, torch.zeros_like(l1), atol=1e-6, rtol=0)
        torch.testing.assert_close(
            distance_cm,
            torch.zeros_like(distance_cm),
            atol=1e-4,
            rtol=0,
        )

        perturbed_loss = _wrist_c0_to_ci_consistency_terms(
            transl_vel_c0,
            teacher_transl_ci,
            root_offset_c0,
            teacher_wrist_ci.detach() + 0.01,
            T_w2c,
        )[0].sum()
        perturbed_loss.backward()
        self.assertIsNotNone(transl_vel_c0.grad)
        self.assertGreater(float(transl_vel_c0.grad.abs().sum()), 0.0)
        self.assertIsNone(teacher_transl_ci.grad)
        self.assertIsNone(teacher_wrist_ci.grad)


if __name__ == "__main__":
    unittest.main()
