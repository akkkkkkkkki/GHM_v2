from __future__ import annotations

import unittest

import torch

from model.utils.rotation_conversions import axis_angle_to_matrix
from script.eval_metrics.build_hot3d_c0_infill_no_post import (
    PREV_GO_ABS_TRANSL_REPRESENTATION,
    PREV_LOCAL_REPRESENTATION,
    c0_mano_params_to_world,
    c0_points_to_world,
    camera_pose_to_c0,
    integrate_transl_vel_no_post,
    nearest_left_condition_anchor,
    nearest_right_condition_anchor,
    regression_missing_segments,
    rebase_delta_orient_no_post,
    rebase_delta_orient_from_right_no_post,
    resolve_motion_representation,
    reverse_integrate_transl_vel_no_post,
    rollout_prev_local_from_left_no_post,
    rollout_prev_local_from_right_no_post,
    rollout_prev_go_abs_transl_from_left_no_post,
    rollout_prev_go_abs_transl_from_right_no_post,
    world_mano_params_to_c0,
)


class C0InfillNoPostTest(unittest.TestCase):
    def test_regression_missing_segments_cover_every_false_run(self) -> None:
        condition_mask = torch.tensor(
            [
                [False, True],
                [False, False],
                [True, True],
                [False, True],
                [False, True],
                [True, True],
                [False, True],
            ],
            dtype=torch.bool,
        )

        segments = regression_missing_segments(condition_mask)

        self.assertEqual(
            [
                (row["start"], row["end_exclusive"], row["side_index"])
                for row in segments
            ],
            [(0, 2, 0), (3, 5, 0), (6, 7, 0), (1, 2, 1)],
        )

    def test_nearest_anchor_absorbs_detector_missed_frames_into_rollout(self) -> None:
        condition_mask = torch.zeros(8, 2, dtype=torch.bool)
        condition_mask[2, 0] = True
        condition_mask[3, 0] = False
        condition_mask[4, 0] = False

        anchor = nearest_left_condition_anchor(
            condition_mask,
            start=5,
            side_index=0,
        )

        self.assertEqual(anchor, 2)
        self.assertEqual(anchor + 1, 3)

    def test_nearest_anchor_returns_none_without_previous_detection(self) -> None:
        condition_mask = torch.zeros(4, 2, dtype=torch.bool)
        self.assertIsNone(nearest_left_condition_anchor(condition_mask, 3, 1))

    def test_nearest_right_anchor_finds_first_later_detection(self) -> None:
        condition_mask = torch.zeros(8, 2, dtype=torch.bool)
        condition_mask[5, 1] = True
        condition_mask[7, 1] = True

        self.assertEqual(
            nearest_right_condition_anchor(condition_mask, end=2, side_index=1),
            5,
        )
        self.assertIsNone(
            nearest_right_condition_anchor(condition_mask, end=6, side_index=0)
        )

    def test_delta_orientation_is_rebased_to_left_anchor_without_right_repair(
        self,
    ) -> None:
        delta = torch.zeros(5, 2, 3)
        delta[:, 0, 2] = torch.tensor([0.0, 0.1, 0.2, 0.3, 0.4])
        anchor = torch.tensor([0.0, 0.0, 1.0])

        output = rebase_delta_orient_no_post(
            delta,
            anchor_index=1,
            start=2,
            end=4,
            side_index=0,
            anchor_global_orient_c0=anchor,
        )

        expected = torch.tensor([[0.0, 0.0, 1.1], [0.0, 0.0, 1.2]])
        torch.testing.assert_close(
            axis_angle_to_matrix(output),
            axis_angle_to_matrix(expected),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_translation_integrates_only_from_left_anchor(self) -> None:
        velocity = torch.zeros(6, 2, 3)
        velocity[2, 1] = torch.tensor([1.0, 0.0, 0.0])
        velocity[3, 1] = torch.tensor([2.0, 0.0, 0.0])
        anchor = torch.tensor([10.0, 4.0, -2.0])

        output = integrate_transl_vel_no_post(
            velocity,
            start=2,
            end=4,
            side_index=1,
            anchor_transl_c0=anchor,
        )

        expected = torch.tensor([[11.0, 4.0, -2.0], [13.0, 4.0, -2.0]])
        torch.testing.assert_close(output, expected)

    def test_delta_orientation_is_rebased_from_right_anchor(self) -> None:
        delta = torch.zeros(5, 2, 3)
        delta[:, 0, 2] = torch.tensor([0.0, 0.1, 0.2, 0.3, 0.4])
        anchor = torch.tensor([0.0, 0.0, 1.0])

        output = rebase_delta_orient_from_right_no_post(
            delta,
            anchor_index=4,
            start=1,
            end=4,
            side_index=0,
            anchor_global_orient_c0=anchor,
        )

        expected = torch.tensor([[0.0, 0.0, 0.7], [0.0, 0.0, 0.8], [0.0, 0.0, 0.9]])
        torch.testing.assert_close(
            axis_angle_to_matrix(output),
            axis_angle_to_matrix(expected),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_translation_integrates_backwards_from_right_anchor(self) -> None:
        velocity = torch.zeros(5, 2, 3)
        velocity[2, 1] = torch.tensor([2.0, 0.0, 0.0])
        velocity[3, 1] = torch.tensor([3.0, 0.0, 0.0])
        anchor = torch.tensor([10.0, 4.0, -2.0])

        output = reverse_integrate_transl_vel_no_post(
            velocity,
            anchor_index=3,
            start=1,
            end=3,
            side_index=1,
            anchor_transl_c0=anchor,
        )

        expected = torch.tensor([[5.0, 4.0, -2.0], [7.0, 4.0, -2.0]])
        torch.testing.assert_close(output, expected)

    def test_resolves_previous_local_motion_fields(self) -> None:
        actual = resolve_motion_representation(
            {
                "delta_global_orient_prev": torch.zeros(1),
                "transl_delta_prev_local": torch.zeros(1),
            }
        )
        self.assertEqual(
            actual,
            (
                PREV_LOCAL_REPRESENTATION,
                "delta_global_orient_prev",
                "transl_delta_prev_local",
            ),
        )

    def test_resolves_previous_go_absolute_translation_with_convenience_go(
        self,
    ) -> None:
        actual = resolve_motion_representation(
            {
                "delta_global_orient_prev": torch.zeros(1),
                "global_orient_c0": torch.zeros(1),
                "transl_c0": torch.zeros(1),
            }
        )
        self.assertEqual(
            actual,
            (
                PREV_GO_ABS_TRANSL_REPRESENTATION,
                "delta_global_orient_prev",
                "transl_c0",
            ),
        )

    def test_previous_go_absolute_translation_rolls_from_either_anchor(self) -> None:
        delta = torch.zeros(4, 2, 3)
        delta[1, 0, 2] = torch.pi / 2
        delta[3, 0, 2] = -torch.pi / 2
        transl_c0 = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)

        left_go, left_transl = rollout_prev_go_abs_transl_from_left_no_post(
            delta,
            transl_c0,
            anchor_index=0,
            start=1,
            end=4,
            side_index=0,
            anchor_global_orient_c0=torch.zeros(3),
        )
        right_go, right_transl = rollout_prev_go_abs_transl_from_right_no_post(
            delta,
            transl_c0,
            anchor_index=3,
            start=0,
            end=3,
            side_index=0,
            anchor_global_orient_c0=torch.zeros(3),
        )

        torch.testing.assert_close(left_transl, transl_c0[1:4, 0])
        torch.testing.assert_close(right_transl, transl_c0[0:3, 0])
        torch.testing.assert_close(
            axis_angle_to_matrix(left_go),
            axis_angle_to_matrix(
                torch.tensor(
                    [
                        [0.0, 0.0, torch.pi / 2],
                        [0.0, 0.0, torch.pi / 2],
                        [0.0, 0.0, 0.0],
                    ]
                )
            ),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            axis_angle_to_matrix(right_go),
            axis_angle_to_matrix(
                torch.tensor(
                    [
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, torch.pi / 2],
                        [0.0, 0.0, torch.pi / 2],
                    ]
                )
            ),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_previous_local_motion_rolls_forward_from_left_anchor(self) -> None:
        delta = torch.zeros(4, 2, 3)
        delta[1, 0, 2] = torch.pi / 2
        delta[3, 0, 2] = -torch.pi / 2
        local_translation = torch.zeros_like(delta)
        local_translation[1:4, 0, 0] = torch.tensor([1.0, 1.0, 2.0])

        go_c0, transl_c0 = rollout_prev_local_from_left_no_post(
            delta,
            local_translation,
            anchor_index=0,
            start=1,
            end=4,
            side_index=0,
            anchor_global_orient_c0=torch.zeros(3),
            anchor_transl_c0=torch.tensor([10.0, 0.0, 0.0]),
        )

        expected_go = torch.tensor(
            [
                [0.0, 0.0, torch.pi / 2],
                [0.0, 0.0, torch.pi / 2],
                [0.0, 0.0, 0.0],
            ]
        )
        expected_transl = torch.tensor(
            [[11.0, 0.0, 0.0], [11.0, 1.0, 0.0], [11.0, 3.0, 0.0]]
        )
        torch.testing.assert_close(
            axis_angle_to_matrix(go_c0),
            axis_angle_to_matrix(expected_go),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(transl_c0, expected_transl, atol=1e-5, rtol=1e-5)

    def test_previous_local_motion_rolls_backward_from_right_anchor(self) -> None:
        delta = torch.zeros(4, 2, 3)
        delta[1, 0, 2] = torch.pi / 2
        delta[3, 0, 2] = -torch.pi / 2
        local_translation = torch.zeros_like(delta)
        local_translation[1:4, 0, 0] = torch.tensor([1.0, 1.0, 2.0])

        go_c0, transl_c0 = rollout_prev_local_from_right_no_post(
            delta,
            local_translation,
            anchor_index=3,
            start=0,
            end=3,
            side_index=0,
            anchor_global_orient_c0=torch.zeros(3),
            anchor_transl_c0=torch.tensor([11.0, 3.0, 0.0]),
        )

        expected_go = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, torch.pi / 2],
                [0.0, 0.0, torch.pi / 2],
            ]
        )
        expected_transl = torch.tensor(
            [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [11.0, 1.0, 0.0]]
        )
        torch.testing.assert_close(
            axis_angle_to_matrix(go_c0),
            axis_angle_to_matrix(expected_go),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(transl_c0, expected_transl, atol=1e-5, rtol=1e-5)

    def test_camera_pose_to_c0_removes_camera_translation(self) -> None:
        orientations = torch.zeros(3, 2, 3)
        translations = torch.zeros(3, 2, 3)
        translations[:, :, 2] = 1.0
        t_w2c = torch.eye(4).repeat(3, 1, 1)
        t_w2c[1, 0, 3] = -1.0
        translations[1, :, 0] = -1.0

        go_c0, transl_c0 = camera_pose_to_c0(orientations, translations, t_w2c)

        torch.testing.assert_close(go_c0, torch.zeros_like(go_c0))
        torch.testing.assert_close(
            transl_c0,
            torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 3).expand(3, 2, 3),
        )

    def test_c0_translation_is_exported_as_world_point(self) -> None:
        translations_c0 = torch.tensor([[1.0, 2.0, 3.0], [2.0, 2.0, 3.0]])
        t_w2c0 = torch.eye(4)
        t_w2c0[:3, 3] = torch.tensor([-10.0, 0.0, 0.0])

        translations_w = c0_points_to_world(translations_c0[:, None, :], t_w2c0)[:, 0]

        torch.testing.assert_close(
            translations_w,
            torch.tensor([[11.0, 2.0, 3.0], [12.0, 2.0, 3.0]]),
        )

    def test_world_c0_mano_parameter_roundtrip(self) -> None:
        go_w = torch.tensor([[[0.1, -0.2, 0.3], [0.2, 0.1, -0.1]]], dtype=torch.float32)
        transl_w = torch.tensor(
            [[[0.4, -0.1, 0.8], [-0.2, 0.3, 1.1]]], dtype=torch.float32
        )
        t_w2c0 = torch.eye(4)
        t_w2c0[:3, :3] = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        t_w2c0[:3, 3] = torch.tensor([0.2, -0.3, 0.1])

        go_c0, transl_c0 = world_mano_params_to_c0(go_w, transl_w, t_w2c0)
        recovered_go_w, recovered_transl_w = c0_mano_params_to_world(
            go_c0, transl_c0, t_w2c0
        )

        torch.testing.assert_close(
            axis_angle_to_matrix(recovered_go_w),
            axis_angle_to_matrix(go_w),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(recovered_transl_w, transl_w)


if __name__ == "__main__":
    unittest.main()
