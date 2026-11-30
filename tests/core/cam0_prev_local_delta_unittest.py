from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from model.hand_pipeline import (
    _absolute_transl_c0_to_ci_wrist_consistency_terms,
    _adjacent_pair_mask,
    _delta_global_orient_prev_chordal_terms,
    _go_prev_pair_consistency_terms,
    _mask_previous_delta_motion_targets,
    _masked_timestep_weighted_mean,
    _transl_c0_diffusion_timestep_weights,
    _transl_prev_local_pair_consistency_terms,
    compute_extra_global_loss,
)
from model.mano_endecoder import (
    MANOEnDecoder,
    rollout_delta_global_orient_prev_rotmat,
    rollout_transl_delta_prev_local,
)
from model.utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    rotation_6d_to_matrix,
)


def _make_extrinsics(rotations: torch.Tensor, translations: torch.Tensor) -> torch.Tensor:
    batch, length = rotations.shape[:2]
    output = torch.eye(4).reshape(1, 1, 4, 4).repeat(batch, length, 1, 1)
    output[:, :, :3, :3] = rotations
    output[:, :, :3, 3] = translations
    return output


def _absolute_c0_motion() -> tuple[torch.Tensor, torch.Tensor]:
    global_orient_c0 = torch.tensor(
        [
            [
                [[0.10, -0.05, 0.20], [-0.15, 0.08, -0.05]],
                [[0.14, -0.01, 0.28], [-0.10, 0.12, 0.02]],
                [[0.20, 0.03, 0.35], [-0.04, 0.18, 0.08]],
                [[0.25, 0.08, 0.42], [0.02, 0.22, 0.14]],
            ]
        ],
        dtype=torch.float32,
    )
    transl_c0 = torch.tensor(
        [
            [
                [[0.20, -0.10, 0.70], [-0.15, 0.05, 0.80]],
                [[0.24, -0.08, 0.73], [-0.12, 0.07, 0.82]],
                [[0.29, -0.04, 0.77], [-0.08, 0.10, 0.85]],
                [[0.35, 0.01, 0.82], [-0.03, 0.14, 0.89]],
            ]
        ],
        dtype=torch.float32,
    )
    return global_orient_c0, transl_c0


def _previous_deltas(
    global_orient_c0: torch.Tensor,
    transl_c0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    delta_r6d = MANOEnDecoder.get_delta_global_orient_prev_r6d(
        None,
        global_orient_c0,
    )
    delta_go = matrix_to_axis_angle(rotation_6d_to_matrix(delta_r6d))
    delta_transl = MANOEnDecoder.get_transl_delta_prev_local(
        None,
        transl_c0,
        global_orient_c0,
    )
    return delta_go, delta_transl


class _ConstantRootOffsetMANO:
    def __init__(self, offset: torch.Tensor) -> None:
        self.offset = offset

    def mano_forward(self, **params: torch.Tensor) -> dict[str, torch.Tensor]:
        root = params["transl"] + self.offset.to(params["transl"])
        return {"joints": root[..., None, :], "verts": root[..., None, :]}


class Cam0PrevLocalDeltaTest(unittest.TestCase):
    def test_timestep_weighted_mean_preserves_legacy_global_denominator(self) -> None:
        loss = torch.tensor(
            [
                [[1.0], [3.0]],
                [[5.0], [100.0]],
            ]
        )
        mask = torch.tensor(
            [
                [[True], [True]],
                [[True], [False]],
            ]
        )
        legacy = (1.0 + 3.0 + 5.0) / 3.0
        weighted, weight_mean = _masked_timestep_weighted_mean(
            loss,
            mask,
            torch.tensor([1.0, 0.5]),
        )
        self.assertAlmostEqual(
            float(weighted),
            (1.0 + 3.0 + 2.5) / 3.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(weight_mean),
            (1.0 + 1.0 + 0.5) / 3.0,
            places=6,
        )

        all_one, all_one_mean = _masked_timestep_weighted_mean(
            loss,
            mask,
            torch.ones(2),
        )
        self.assertAlmostEqual(float(all_one), legacy)
        self.assertAlmostEqual(float(all_one_mean), 1.0)

    def test_diffusion_transl_timestep_weight_schedule(self) -> None:
        pipeline = SimpleNamespace(
            args={
                "transl_c0_diffusion_timestep_weight": {
                    "enabled": True,
                    "min_weight": 0.1,
                    "power": 2.0,
                }
            }
        )
        outputs = {
            "model_output": {"t_ratio": torch.tensor([0.0, 0.5, 1.0])}
        }
        weights = _transl_c0_diffusion_timestep_weights(
            outputs,
            pipeline,
            mode="diffusion",
            batch_size=3,
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(
            weights,
            torch.tensor([1.0, 0.325, 0.1]),
        )
        self.assertIsNone(
            _transl_c0_diffusion_timestep_weights(
                outputs,
                pipeline,
                mode="regression",
                batch_size=3,
                device=torch.device("cpu"),
            )
        )

    def test_encode_target_is_invariant_to_ambient_autocast(self) -> None:
        encoder = MANOEnDecoder.__new__(MANOEnDecoder)
        torch.nn.Module.__init__(encoder)
        encoder.encode_type = "cam0_prev_local_delta"
        encoder.num_hand_joints = 15
        encoder.motion_dim_per_hand = 115
        encoder.motion_dim_total = 230
        encoder.register_buffer("mean", torch.zeros(230, dtype=torch.float32))
        encoder.register_buffer("std", torch.ones(230, dtype=torch.float32))

        global_orient_c0, transl_c0 = _absolute_c0_motion()
        batch, length, hands = global_orient_c0.shape[:3]
        pose = torch.linspace(
            -0.2,
            0.2,
            steps=batch * length * hands * 45,
            dtype=torch.float32,
        ).reshape(batch, length, hands, 45)
        inputs = {
            "mano_params_c": {
                "pose": pose,
                "shape": torch.zeros(batch, length, hands, 10),
                "global_orient": global_orient_c0,
            },
            "mano_params_w": {
                "global_orient": global_orient_c0,
                "transl": transl_c0,
            },
            "T_w2c_raw": torch.eye(4).reshape(1, 1, 4, 4).expand(
                batch,
                length,
                4,
                4,
            ),
        }

        expected = encoder.encode(inputs)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = encoder.encode(inputs)

        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_encode_features_roll_out_exactly(self) -> None:
        global_orient_c0, transl_c0 = _absolute_c0_motion()
        delta_go, delta_transl = _previous_deltas(global_orient_c0, transl_c0)

        recovered_rot = rollout_delta_global_orient_prev_rotmat(
            delta_go,
            global_orient_c0[:, 0],
        )
        recovered_transl = rollout_transl_delta_prev_local(
            delta_transl,
            recovered_rot,
            transl_c0[:, 0],
        )

        torch.testing.assert_close(
            recovered_rot,
            axis_angle_to_matrix(global_orient_c0),
            atol=2e-5,
            rtol=2e-5,
        )
        torch.testing.assert_close(recovered_transl, transl_c0, atol=2e-6, rtol=0)
        torch.testing.assert_close(
            axis_angle_to_matrix(delta_go[:, 0]),
            torch.eye(3).reshape(1, 1, 3, 3).expand(1, 2, 3, 3),
            atol=2e-6,
            rtol=0,
        )
        torch.testing.assert_close(
            delta_transl[:, 0],
            torch.zeros_like(delta_transl[:, 0]),
        )

    def test_pair_consistency_detaches_teachers_and_trains_student_deltas(self) -> None:
        global_orient_c0, transl_c0 = _absolute_c0_motion()
        delta_go, delta_transl = _previous_deltas(global_orient_c0, transl_c0)
        length = global_orient_c0.shape[1]

        camera_aa = torch.tensor(
            [[[0.08, -0.03, 0.04], [0.11, 0.02, 0.01], [0.05, 0.08, -0.04], [0.0, 0.12, -0.08]]],
            dtype=torch.float32,
        )
        R_w2ci = axis_angle_to_matrix(camera_aa)
        t_w2ci = torch.tensor(
            [[[0.02, -0.01, 0.03], [0.05, 0.0, 0.02], [0.08, 0.02, 0.01], [0.12, 0.04, 0.0]]],
            dtype=torch.float32,
        )
        T_w2c = _make_extrinsics(R_w2ci, t_w2ci)
        R_c0_to_world = R_w2ci[:, 0].transpose(-1, -2)
        go_world_rot = (
            R_c0_to_world[:, None, None]
            @ axis_angle_to_matrix(global_orient_c0)
        )
        teacher_go = matrix_to_axis_angle(
            R_w2ci[:, :, None] @ go_world_rot
        )
        transl_world = torch.einsum(
            "bij,blhj->blhi",
            R_c0_to_world,
            transl_c0 - t_w2ci[:, :1, None],
        )
        root_offset = torch.tensor([0.035, -0.021, 0.014])
        teacher_wrist = (
            torch.einsum(
                "blij,blhj->blhi",
                R_w2ci,
                transl_world + root_offset.reshape(1, 1, 1, 3),
            )
            + t_w2ci[:, :, None]
        )
        teacher_hand_pose = torch.zeros(1, length, 2, 45)
        teacher_betas = torch.zeros(1, length, 2, 10)
        endecoder = _ConstantRootOffsetMANO(root_offset)

        chordal, _, valid, _ = _go_prev_pair_consistency_terms(
            delta_go,
            teacher_go,
            T_w2c,
        )
        l1, _, transl_valid, _ = _transl_prev_local_pair_consistency_terms(
            delta_transl,
            teacher_go,
            teacher_wrist,
            teacher_hand_pose,
            teacher_betas,
            T_w2c,
            endecoder,
        )
        self.assertFalse(bool(valid[:, 0].any()))
        self.assertTrue(bool(valid[:, 1:].all()))
        torch.testing.assert_close(transl_valid, valid)
        torch.testing.assert_close(chordal, torch.zeros_like(chordal), atol=3e-6, rtol=0)
        torch.testing.assert_close(l1, torch.zeros_like(l1), atol=3e-6, rtol=0)

        student_go = delta_go.detach().clone().requires_grad_()
        with torch.no_grad():
            student_go[:, 1, :, 2] += 0.07
        go_teacher = teacher_go.detach().clone().requires_grad_()
        go_loss = _go_prev_pair_consistency_terms(
            student_go,
            go_teacher,
            T_w2c,
        )[0].sum()
        go_loss.backward()
        self.assertGreater(float(student_go.grad.abs().sum()), 0.0)
        self.assertIsNone(go_teacher.grad)

        student_transl = delta_transl.detach().clone().requires_grad_()
        with torch.no_grad():
            student_transl[:, 2, :, 0] += 0.01
        go_teacher = teacher_go.detach().clone().requires_grad_()
        wrist_teacher = teacher_wrist.detach().clone().requires_grad_()
        pose_teacher = teacher_hand_pose.detach().clone().requires_grad_()
        betas_teacher = teacher_betas.detach().clone().requires_grad_()
        transl_loss = _transl_prev_local_pair_consistency_terms(
            student_transl,
            go_teacher,
            wrist_teacher,
            pose_teacher,
            betas_teacher,
            T_w2c,
            endecoder,
        )[0].sum()
        transl_loss.backward()
        self.assertGreater(float(student_transl.grad.abs().sum()), 0.0)
        self.assertIsNone(go_teacher.grad)
        self.assertIsNone(wrist_teacher.grad)
        self.assertIsNone(pose_teacher.grad)
        self.assertIsNone(betas_teacher.grad)

    def test_adjacent_pair_mask_recovers_after_invalid_frame(self) -> None:
        frame_valid = torch.tensor(
            [[False, True, True, False, True, True]],
            dtype=torch.bool,
        )

        pair_valid = _adjacent_pair_mask(frame_valid)

        torch.testing.assert_close(
            pair_valid,
            torch.tensor(
                [[False, False, True, False, False, True]],
                dtype=torch.bool,
            ),
        )

    def test_pair_consistency_does_not_require_window_frame_zero(self) -> None:
        global_orient_c0, transl_c0 = _absolute_c0_motion()
        delta_go, delta_transl = _previous_deltas(global_orient_c0, transl_c0)
        batch, length = global_orient_c0.shape[:2]
        T_w2c = torch.eye(4).reshape(1, 1, 4, 4).repeat(
            batch, length, 1, 1
        )
        T_w2c[:, 0] = 0
        teacher_go = global_orient_c0.clone()
        root_offset = torch.tensor([0.035, -0.021, 0.014])
        teacher_wrist = transl_c0 + root_offset.reshape(1, 1, 1, 3)
        teacher_hand_pose = torch.zeros(batch, length, 2, 45)
        teacher_betas = torch.zeros(batch, length, 2, 10)
        endecoder = _ConstantRootOffsetMANO(root_offset)
        teacher_go[:, 0] = torch.nan
        teacher_wrist[:, 0] = torch.nan

        chordal, _, go_pair_valid, _ = _go_prev_pair_consistency_terms(
            delta_go,
            teacher_go,
            T_w2c,
        )
        l1, _, transl_pair_valid, _ = _transl_prev_local_pair_consistency_terms(
            delta_transl,
            teacher_go,
            teacher_wrist,
            teacher_hand_pose,
            teacher_betas,
            T_w2c,
            endecoder,
        )

        expected_valid = torch.tensor(
            [[False, False, True, True]],
            dtype=torch.bool,
        )
        torch.testing.assert_close(go_pair_valid, expected_valid)
        torch.testing.assert_close(transl_pair_valid, expected_valid)
        torch.testing.assert_close(
            chordal[:, 2:],
            torch.zeros_like(chordal[:, 2:]),
            atol=3e-6,
            rtol=0,
        )
        torch.testing.assert_close(
            l1[:, 2:],
            torch.zeros_like(l1[:, 2:]),
            atol=3e-6,
            rtol=0,
        )

    def test_adjacent_simple_targets_require_previous_valid_frame(self) -> None:
        target_mask = torch.ones(1, 3, 230, dtype=torch.bool)
        hand_valid = torch.tensor(
            [[[True, True], [False, True], [True, False]]]
        )
        endecoder = SimpleNamespace(
            encode_type="cam0_prev_local_delta",
            motion_dim_per_hand=115,
            indices_per_hand={
                "delta_global_orient_prev_r6d": torch.arange(106, 112),
                "transl_delta_prev_local": torch.arange(112, 115),
            },
        )

        result = _mask_previous_delta_motion_targets(
            target_mask,
            hand_valid,
            endecoder,
        )

        self.assertTrue(bool(result[0, 0, 106:115].all()))
        self.assertFalse(bool(result[0, 1, 106:115].any()))
        self.assertFalse(bool(result[0, 2, 106:115].any()))
        self.assertTrue(bool(result[0, 1, 115 + 106 : 115 + 115].all()))
        self.assertFalse(bool(result[0, 2, 115 + 106 : 115 + 115].any()))
        self.assertTrue(bool(result[0, 2, :100].all()))

    def test_previous_rotation_chordal_target_is_adjacent(self) -> None:
        global_orient_c0, transl_c0 = _absolute_c0_motion()
        delta_go, _ = _previous_deltas(global_orient_c0, transl_c0)

        chordal, geodesic = _delta_global_orient_prev_chordal_terms(
            delta_go,
            global_orient_c0,
        )

        torch.testing.assert_close(chordal, torch.zeros_like(chordal), atol=3e-6, rtol=0)
        torch.testing.assert_close(geodesic, torch.zeros_like(geodesic), atol=0.15, rtol=0)

    def test_transl_c0_loss_keeps_rotation_and_translation_gradients(self) -> None:
        global_orient_c0, transl_c0 = _absolute_c0_motion()
        delta_go, delta_transl = _previous_deltas(global_orient_c0, transl_c0)
        pred_delta_go = delta_go.detach().clone().requires_grad_()
        pred_delta_transl = delta_transl.detach().clone().requires_grad_()
        with torch.no_grad():
            pred_delta_go[:, 1, :, 1] += 0.08
            pred_delta_transl[:, 2, :, 0] += 0.015

        batch, length, hands = transl_c0.shape[:3]
        identity_extrinsics = torch.eye(4).reshape(1, 1, 4, 4).expand(
            batch,
            length,
            4,
            4,
        )
        inputs = {
            "mask": {
                "hand_valid_mask": torch.ones(batch, length, hands, dtype=torch.bool),
            },
            "T_w2c_raw": identity_extrinsics,
            "mano_params_w": {
                "global_orient": global_orient_c0,
                "transl": transl_c0,
                "pose": torch.zeros(batch, length, hands, 45),
                "shape": torch.zeros(batch, length, hands, 10),
            },
            "mano_params_c": {
                "global_orient": global_orient_c0,
            },
        }
        outputs = {
            "decode_dict": {
                "hand_pose": torch.zeros(batch, length, hands, 45),
                "betas": torch.zeros(batch, length, hands, 10),
                "delta_global_orient_prev": pred_delta_go,
                "transl_delta_prev_local": pred_delta_transl,
            },
        }
        pipeline = SimpleNamespace(
            weights={"transl_c0": 1.0},
            endecoder=None,
        )

        loss, loss_dict = compute_extra_global_loss(
            inputs,
            outputs,
            pipeline,
            mode="regression",
        )
        self.assertGreater(float(loss_dict["transl_c0_loss"]), 0.0)
        loss.backward()
        self.assertGreater(float(pred_delta_go.grad.abs().sum()), 0.0)
        self.assertGreater(float(pred_delta_transl.grad.abs().sum()), 0.0)

    def test_rollout_loss_can_be_limited_to_regression(self) -> None:
        global_orient_c0, transl_c0 = _absolute_c0_motion()
        pred_delta_go = torch.zeros_like(global_orient_c0, requires_grad=True)
        batch, length, hands = transl_c0.shape[:3]
        identity_extrinsics = torch.eye(4).reshape(1, 1, 4, 4).expand(
            batch, length, 4, 4
        )
        inputs = {
            "mask": {
                "hand_valid_mask": torch.ones(
                    batch, length, hands, dtype=torch.bool
                ),
            },
            "T_w2c_raw": identity_extrinsics,
            "mano_params_w": {
                "global_orient": global_orient_c0,
                "transl": transl_c0,
                "pose": torch.zeros(batch, length, hands, 45),
                "shape": torch.zeros(batch, length, hands, 10),
            },
            "mano_params_c": {"global_orient": global_orient_c0},
        }
        outputs = {
            "decode_dict": {
                "hand_pose": torch.zeros(batch, length, hands, 45),
                "betas": torch.zeros(batch, length, hands, 10),
                "delta_global_orient_prev": pred_delta_go,
                "transl_delta_prev_local": torch.zeros_like(transl_c0),
            },
        }
        pipeline = SimpleNamespace(
            weights={"global_orient_c0_rollout_chordal": 1.0},
            args={"go_c0_rollout_modes": ["regression"]},
            endecoder=None,
        )

        regression_loss, regression_terms = compute_extra_global_loss(
            inputs, outputs, pipeline, mode="regression"
        )
        diffusion_loss, diffusion_terms = compute_extra_global_loss(
            inputs, outputs, pipeline, mode="diffusion"
        )

        self.assertGreater(float(regression_loss), 0.0)
        self.assertIn("global_orient_c0_rollout_chordal_loss", regression_terms)
        self.assertEqual(float(diffusion_loss), 0.0)
        self.assertNotIn("global_orient_c0_rollout_chordal_loss", diffusion_terms)

    def test_null_rollout_modes_preserves_legacy_both_mode_behavior(self) -> None:
        global_orient_c0, transl_c0 = _absolute_c0_motion()
        pred_delta_go = torch.zeros_like(global_orient_c0, requires_grad=True)
        batch, length, hands = transl_c0.shape[:3]
        identity_extrinsics = torch.eye(4).reshape(1, 1, 4, 4).expand(
            batch, length, 4, 4
        )
        inputs = {
            "mask": {
                "hand_valid_mask": torch.ones(
                    batch, length, hands, dtype=torch.bool
                ),
            },
            "T_w2c_raw": identity_extrinsics,
            "mano_params_w": {
                "global_orient": global_orient_c0,
                "transl": transl_c0,
                "pose": torch.zeros(batch, length, hands, 45),
                "shape": torch.zeros(batch, length, hands, 10),
            },
            "mano_params_c": {"global_orient": global_orient_c0},
        }
        outputs = {
            "decode_dict": {
                "hand_pose": torch.zeros(batch, length, hands, 45),
                "betas": torch.zeros(batch, length, hands, 10),
                "delta_global_orient_prev": pred_delta_go,
                "transl_delta_prev_local": torch.zeros_like(transl_c0),
            },
        }
        pipeline = SimpleNamespace(
            weights={"global_orient_c0_rollout_chordal": 1.0},
            args={
                "consistency_modes": ["regression"],
                "go_c0_rollout_modes": None,
            },
            endecoder=None,
        )

        diffusion_loss, diffusion_terms = compute_extra_global_loss(
            inputs, outputs, pipeline, mode="diffusion"
        )

        self.assertGreater(float(diffusion_loss), 0.0)
        self.assertIn("global_orient_c0_rollout_chordal_loss", diffusion_terms)

    def test_low_noise_diffusion_transl_extra_can_detach_rollout_rotation(self) -> None:
        global_orient_c0, transl_c0 = _absolute_c0_motion()
        global_orient_c0 = global_orient_c0.repeat(2, 1, 1, 1)
        transl_c0 = transl_c0.repeat(2, 1, 1, 1)
        delta_go, delta_transl = _previous_deltas(global_orient_c0, transl_c0)
        pred_delta_go = delta_go.detach().clone().requires_grad_()
        pred_delta_transl = delta_transl.detach().clone().requires_grad_()
        with torch.no_grad():
            pred_delta_transl[:, 2, :, 0] += 0.02

        batch, length, hands = transl_c0.shape[:3]
        identity_extrinsics = torch.eye(4).reshape(1, 1, 4, 4).expand(
            batch,
            length,
            4,
            4,
        )
        inputs = {
            "mask": {
                "hand_valid_mask": torch.ones(
                    batch,
                    length,
                    hands,
                    dtype=torch.bool,
                ),
            },
            "T_w2c_raw": identity_extrinsics,
            "mano_params_w": {
                "global_orient": global_orient_c0,
                "transl": transl_c0,
                "pose": torch.zeros(batch, length, hands, 45),
                "shape": torch.zeros(batch, length, hands, 10),
            },
            "mano_params_c": {"global_orient": global_orient_c0},
        }
        outputs = {
            "decode_dict": {
                "hand_pose": torch.zeros(batch, length, hands, 45),
                "betas": torch.zeros(batch, length, hands, 10),
                "delta_global_orient_prev": pred_delta_go,
                "transl_delta_prev_local": pred_delta_transl,
            },
            "model_output": {"t_ratio": torch.tensor([0.2, 0.8])},
        }
        pipeline = SimpleNamespace(
            weights={
                "transl_c0": 0.0,
                "pred_gv_go_transl_c0": 0.0,
                "transl_w": 0.0,
            },
            args={
                "transl_c0_diffusion_low_noise": {
                    "enabled": True,
                    "max_t_ratio": 0.3,
                    "extra_weight": 4.0,
                    "detach_rollout_orientation": True,
                }
            },
            endecoder=None,
        )

        loss, loss_dict = compute_extra_global_loss(
            inputs,
            outputs,
            pipeline,
            mode="diffusion",
        )
        self.assertAlmostEqual(
            float(loss_dict["transl_c0_diffusion_low_noise_selected_ratio"]),
            0.5,
        )
        self.assertGreater(
            float(loss_dict["transl_c0_diffusion_low_noise_extra_loss"]),
            0.0,
        )
        loss.backward()
        self.assertGreater(float(pred_delta_transl.grad[0].abs().sum()), 0.0)
        self.assertEqual(float(pred_delta_transl.grad[1].abs().sum()), 0.0)
        self.assertTrue(
            pred_delta_go.grad is None
            or float(pred_delta_go.grad.abs().sum()) == 0.0
        )


    def test_offset_aware_absolute_c0_target_transforms_wrist(self) -> None:
        batch, length, hands = 1, 2, 2
        root_offset = torch.tensor([0.035, -0.021, 0.014])
        runtime = _ConstantRootOffsetMANO(root_offset)
        transl_w = torch.tensor(
            [[
                [[0.20, -0.10, 0.70], [-0.15, 0.05, 0.80]],
                [[0.24, -0.08, 0.73], [-0.12, 0.07, 0.82]],
            ]],
            dtype=torch.float32,
        )
        global_orient_w = torch.zeros_like(transl_w)
        camera_rotation = axis_angle_to_matrix(
            torch.tensor([[0.0, 0.0, 0.7]], dtype=torch.float32)
        )[0]
        camera_translation = torch.tensor([0.12, -0.04, 0.08])
        extrinsics = torch.eye(4).reshape(1, 1, 4, 4).repeat(
            batch, length, 1, 1
        )
        extrinsics[:, :, :3, :3] = camera_rotation
        extrinsics[:, :, :3, 3] = camera_translation
        params_w = {
            "pose": torch.zeros(batch, length, hands, 45),
            "shape": torch.zeros(batch, length, hands, 10),
            "global_orient": global_orient_w,
            "transl": transl_w,
        }

        _, transl_c0 = MANOEnDecoder.get_offset_aware_mano_params_c0(
            runtime,
            params_w,
            extrinsics,
            ref_tensor=transl_w,
        )

        expected = (
            torch.einsum(
                "ij,blhj->blhi",
                camera_rotation,
                transl_w + root_offset.reshape(1, 1, 1, 3),
            )
            + camera_translation.reshape(1, 1, 1, 3)
            - root_offset.reshape(1, 1, 1, 3)
        )
        torch.testing.assert_close(transl_c0, expected, atol=1e-6, rtol=0)
        affine_only = (
            torch.einsum("ij,blhj->blhi", camera_rotation, transl_w)
            + camera_translation.reshape(1, 1, 1, 3)
        )
        self.assertGreater(float((transl_c0 - affine_only).abs().max()), 1e-4)

    def test_absolute_translation_consistency_transforms_wrist_not_transl(self) -> None:
        global_orient_c0, transl_c0 = _absolute_c0_motion()
        root_offset = torch.tensor([0.035, -0.021, 0.014])
        runtime = _ConstantRootOffsetMANO(root_offset)
        length = transl_c0.shape[1]
        camera_rotation = axis_angle_to_matrix(
            torch.tensor(
                [[[0.0, 0.0, 0.0], [0.0, 0.2, 0.0], [0.1, 0.2, 0.0], [0.1, 0.1, 0.2]]],
                dtype=torch.float32,
            )
        )
        camera_translation = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.05, -0.02, 0.01], [0.08, -0.01, 0.03], [0.1, 0.0, 0.04]]],
            dtype=torch.float32,
        )
        extrinsics = _make_extrinsics(camera_rotation, camera_translation)
        transform_i0_rotation = camera_rotation @ camera_rotation[:, :1].transpose(-1, -2)
        transform_i0_translation = camera_translation - torch.einsum(
            "blij,blj->bli",
            transform_i0_rotation,
            camera_translation[:, :1].expand(-1, length, -1),
        )
        teacher_go_ci = matrix_to_axis_angle(
            transform_i0_rotation[:, :, None]
            @ axis_angle_to_matrix(global_orient_c0)
        ).requires_grad_()
        wrist_c0 = transl_c0 + root_offset.reshape(1, 1, 1, 3)
        teacher_wrist_ci = (
            torch.einsum(
                "blij,blhj->blhi", transform_i0_rotation, wrist_c0
            )
            + transform_i0_translation[:, :, None]
        ).requires_grad_()
        student_transl_c0 = transl_c0.detach().clone().requires_grad_()
        pose = torch.zeros(1, length, 2, 45, requires_grad=True)
        betas = torch.zeros(1, length, 2, 10, requires_grad=True)

        l1, distance_cm, valid, _ = (
            _absolute_transl_c0_to_ci_wrist_consistency_terms(
                student_transl_c0,
                teacher_go_ci,
                teacher_wrist_ci,
                pose,
                betas,
                extrinsics,
                runtime,
            )
        )
        self.assertTrue(bool(valid.all()))
        torch.testing.assert_close(l1, torch.zeros_like(l1), atol=1e-6, rtol=0)
        torch.testing.assert_close(
            distance_cm, torch.zeros_like(distance_cm), atol=1e-4, rtol=0
        )
        perturbed_loss = (
            _absolute_transl_c0_to_ci_wrist_consistency_terms(
                student_transl_c0,
                teacher_go_ci,
                teacher_wrist_ci.detach() + 0.01,
                pose,
                betas,
                extrinsics,
                runtime,
            )[0].sum()
        )
        perturbed_loss.backward()
        self.assertGreater(float(student_transl_c0.grad.abs().sum()), 0.0)
        self.assertIsNone(teacher_go_ci.grad)
        self.assertIsNone(teacher_wrist_ci.grad)
        self.assertIsNone(pose.grad)
        self.assertIsNone(betas.grad)

    def test_absolute_translation_keeps_per_frame_mask(self) -> None:
        endecoder = SimpleNamespace(
            encode_type="cam0_prev_go_abs_transl",
            motion_dim_per_hand=115,
            indices_per_hand={
                "delta_global_orient_prev_r6d": torch.arange(106, 112),
                "transl_c0": torch.arange(112, 115),
            },
        )
        target_mask = torch.ones(1, 3, 230, dtype=torch.bool)
        hand_valid = torch.tensor(
            [[[True, True], [False, True], [True, True]]], dtype=torch.bool
        )
        result = _mask_previous_delta_motion_targets(
            target_mask, hand_valid, endecoder
        )
        self.assertFalse(bool(result[0, 1, 106:112].any()))
        self.assertFalse(bool(result[0, 2, 106:112].any()))
        self.assertTrue(bool(result[0, :, 112:115].all()))


if __name__ == "__main__":
    unittest.main()
