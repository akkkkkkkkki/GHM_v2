from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from script.eval_metrics.c0_rollout_metrics import (
    c0_points_to_camera,
    camera_anchored_gt_c0_pose,
    camera_pose_to_c0,
    camera_points_to_c0,
    compare_pose_parameter_errors,
    find_seq_dirs,
    pose_parameter_errors,
    prediction_rollout_features,
    recover_global_orient_c0_from_delta,
    rollout_c0_geometry,
    rotation_geodesic_deg,
    weighted_average,
    world_mano_params_to_affine_c0,
    world_mano_params_to_offset_aware_c0,
    world_points_to_camera,
)
from script.eval_metrics.cam_metrics import masked_acceleration_error_mps2
from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle


class _ConstantRootOffsetEndecoder:
    """Small MANO stand-in whose transl is deliberately not the wrist point."""

    def __init__(self, root_offset: torch.Tensor):
        self.root_offset = root_offset

    def mano_forward(
        self,
        *,
        hand_pose,
        betas,
        global_orient,
        transl,
    ):
        del hand_pose, betas, global_orient
        root = transl + self.root_offset.to(transl)
        points = root.unsqueeze(-2)
        return {"joints": points, "verts": points.clone()}

    @staticmethod
    def get_transl_vel_c0(transl):
        velocity = torch.zeros_like(transl)
        velocity[:, 1:] = transl[:, 1:] - transl[:, :-1]
        return velocity

    @staticmethod
    def rollout_transl_vel_c0(velocity, anchor):
        increments = velocity.clone()
        increments[:, 0] = 0
        return anchor[:, None] + increments.cumsum(dim=1)

    def get_offset_aware_mano_params_c0(
        self,
        mano_params_w,
        t_w2c_raw,
        ref_tensor=None,
    ):
        ref_tensor = ref_tensor if ref_tensor is not None else mano_params_w["transl"]
        global_orient_w = mano_params_w["global_orient"].to(ref_tensor)
        transl_w = mano_params_w["transl"].to(ref_tensor)
        rotation_w2c0 = t_w2c_raw[:, 0, :3, :3].to(ref_tensor)
        translation_w2c0 = t_w2c_raw[:, 0, :3, 3].to(ref_tensor)
        rotation_c0 = torch.einsum(
            "bij,blhjk->blhik",
            rotation_w2c0,
            axis_angle_to_matrix(global_orient_w),
        )
        global_orient_c0 = matrix_to_axis_angle(rotation_c0)
        wrist_w = transl_w + self.root_offset.to(transl_w)
        wrist_c0 = (
            torch.einsum("bij,blhj->blhi", rotation_w2c0, wrist_w)
            + translation_w2c0[:, None, None]
        )
        transl_c0 = wrist_c0 - self.root_offset.to(wrist_c0)
        return global_orient_c0, transl_c0




class C0SequenceDiscoveryTest(unittest.TestCase):
    def test_automatic_discovery_skips_other_or_incomplete_task_caches(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "seq_0" / ".work" / "generation").mkdir(parents=True)
            complete = root / "seq_1" / ".work" / "reconstruction"
            complete.mkdir(parents=True)
            (complete / "sample.pt").touch()
            (complete / "predict_output.pt").touch()
            incomplete = root / "seq_2" / ".work" / "reconstruction"
            incomplete.mkdir(parents=True)
            (incomplete / "sample.pt").touch()

            selected, skipped = find_seq_dirs(
                root,
                None,
                "reconstruction",
                require_prediction=True,
            )

            self.assertEqual([path.name for path in selected], ["seq_1"])
            self.assertEqual([path.name for path in skipped], ["seq_0", "seq_2"])

    def test_explicit_missing_cache_still_fails(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "seq_0").mkdir()

            with self.assertRaises(FileNotFoundError):
                find_seq_dirs(
                    root,
                    ["0"],
                    "reconstruction",
                    require_prediction=True,
                )


class C0GroundTruthAnchorTest(unittest.TestCase):
    def test_world_motion_is_reanchored_to_camera_frame_zero(self) -> None:
        raw_orient = torch.tensor(
            [[[[0.0, 0.0, 0.5]], [[0.0, 0.0, 0.7]]]]
        )
        raw_transl = torch.tensor(
            [[[[1.0, 2.0, 3.0]], [[1.1, 2.2, 3.3]]]]
        )

        class DummyEndecoder(_ConstantRootOffsetEndecoder):
            def get_mano_params_c0(self, *_args, **_kwargs):
                return raw_orient, raw_transl

        endecoder = DummyEndecoder(torch.tensor([0.04, -0.02, 0.01]))
        params_c = {
            "hand_pose": torch.zeros(1, 2, 1, 45),
            "betas": torch.zeros(1, 2, 1, 10),
            "global_orient": torch.tensor(
                [[[[0.0, 0.0, 0.1]], [[0.0, 0.0, 0.3]]]]
            ),
            "transl": torch.tensor(
                [[[[0.0, 0.0, 0.0]], [[0.1, 0.2, 0.3]]]]
            ),
        }
        t_w2c = torch.eye(4).repeat(1, 2, 1, 1)
        orient, transl, returned_raw_orient, returned_raw_transl = (
            camera_anchored_gt_c0_pose(
                endecoder,
                params_c,
                {},
                t_w2c,
            )
        )

        torch.testing.assert_close(transl, params_c["transl"])
        torch.testing.assert_close(
            axis_angle_to_matrix(orient),
            axis_angle_to_matrix(params_c["global_orient"]),
        )
        torch.testing.assert_close(returned_raw_orient, raw_orient)
        torch.testing.assert_close(returned_raw_transl, raw_transl)


class C0TransformTest(unittest.TestCase):
    def test_absolute_translation_target_keeps_nonzero_root_offset(self) -> None:
        root_offset = torch.tensor([0.05, -0.03, 0.02])
        endecoder = _ConstantRootOffsetEndecoder(root_offset)
        t_w2c = torch.eye(4).repeat(1, 2, 1, 1)
        t_w2c[0, 0, :3, :3] = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        t_w2c[0, 0, :3, 3] = torch.tensor([0.4, -0.2, 0.1])
        params_w = {
            "hand_pose": torch.zeros(1, 2, 1, 45),
            "betas": torch.zeros(1, 2, 1, 10),
            "global_orient": torch.zeros(1, 2, 1, 3),
            "transl": torch.tensor(
                [[[[0.2, 0.3, 2.0]], [[0.4, 0.1, 2.2]]]]
            ),
        }

        _, offset_aware = world_mano_params_to_offset_aware_c0(
            endecoder,
            params_w,
            t_w2c,
        )
        _, affine = world_mano_params_to_affine_c0(
            params_w["global_orient"],
            params_w["transl"],
            t_w2c,
        )

        expected_shift = (
            t_w2c[0, 0, :3, :3] @ root_offset - root_offset
        )
        torch.testing.assert_close(
            offset_aware - affine,
            expected_shift.reshape(1, 1, 1, 3).expand_as(offset_aware),
        )
        self.assertGreater(torch.linalg.norm(offset_aware - affine), 0.01)

    def test_moving_camera_points_are_mapped_to_first_camera(self) -> None:
        t_w2c = torch.eye(4).repeat(1, 3, 1, 1)
        t_w2c[0, 0, :3, :3] = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        t_w2c[0, 0, :3, 3] = torch.tensor([0.4, -0.2, 0.1])
        t_w2c[0, 1, 0, 3] = -1.0
        t_w2c[0, 2, :3, :3] = torch.tensor(
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
        )
        t_w2c[0, 2, 1, 3] = 2.0
        point_world = torch.tensor([0.2, 0.3, 2.0])
        points_c = []
        for frame in range(3):
            point_h = torch.cat([point_world, torch.ones(1)])
            points_c.append((t_w2c[0, frame] @ point_h)[:3])
        points_c = torch.stack(points_c).reshape(1, 3, 1, 1, 3)

        points_c0 = camera_points_to_c0(points_c, t_w2c)

        point_world_h = torch.cat([point_world, torch.ones(1)])
        point_c0 = (t_w2c[0, 0] @ point_world_h)[:3]
        expected = point_c0.reshape(1, 1, 1, 1, 3).expand_as(points_c0)
        torch.testing.assert_close(points_c0, expected)

        recovered_points_c = c0_points_to_camera(points_c0, t_w2c)
        torch.testing.assert_close(recovered_points_c, points_c)
        torch.testing.assert_close(recovered_points_c[:, 0], points_c0[:, 0])

    def test_camera_root_pose_is_mapped_via_wrist_to_affine_c0(self) -> None:
        t_w2c = torch.eye(4).repeat(1, 2, 1, 1)
        t_w2c[0, 0, :3, :3] = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        t_w2c[0, 0, :3, 3] = torch.tensor([0.4, -0.2, 0.1])
        t_w2c[0, 1, 0, 3] = -1.0
        root_offset = torch.tensor([0.05, -0.03, 0.02])
        endecoder = _ConstantRootOffsetEndecoder(root_offset)
        transl_w = torch.tensor([0.2, 0.3, 2.0])
        wrist_w = transl_w + root_offset
        rotation_w = axis_angle_to_matrix(torch.tensor([0.1, -0.2, 0.3]))
        transl_c = []
        orient_c = []
        for frame in range(2):
            rotation_c = torch.einsum(
                "ij,jk->ik", t_w2c[0, frame, :3, :3], rotation_w
            )
            orient_c.append(matrix_to_axis_angle(rotation_c))
            wrist_c = (
                torch.einsum(
                    "ij,j->i",
                    t_w2c[0, frame, :3, :3],
                    wrist_w,
                )
                + t_w2c[0, frame, :3, 3]
            )
            transl_c.append(wrist_c - root_offset)
        params_c = {
            "hand_pose": torch.zeros(1, 2, 1, 45),
            "betas": torch.zeros(1, 2, 1, 10),
            "global_orient": torch.stack(orient_c).reshape(1, 2, 1, 3),
            "transl": torch.stack(transl_c).reshape(1, 2, 1, 3),
        }

        orient_c0, transl_c0 = camera_pose_to_c0(
            endecoder,
            params_c,
            t_w2c,
        )

        expected_transl_one = (
            t_w2c[0, 0, :3, :3] @ transl_w + t_w2c[0, 0, :3, 3]
        )
        expected_transl = expected_transl_one.reshape(1, 1, 1, 3).expand_as(
            transl_c0
        )
        expected_orient = (
            torch.einsum("ij,jk->ik", t_w2c[0, 0, :3, :3], rotation_w)
            .reshape(1, 1, 1, 3, 3)
            .expand(1, 2, 1, 3, 3)
        )
        self.assertGreater(
            torch.linalg.norm(params_c["transl"][:, :1] - expected_transl[:, :1]),
            0.01,
        )
        torch.testing.assert_close(transl_c0, expected_transl)
        torch.testing.assert_close(
            axis_angle_to_matrix(orient_c0),
            expected_orient,
        )

    def test_affine_c0_rollout_decodes_mano_in_world_before_camera_transform(
        self,
    ) -> None:
        t_w2c = torch.eye(4).repeat(1, 3, 1, 1)
        t_w2c[0, 0, :3, :3] = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        t_w2c[0, 0, :3, 3] = torch.tensor([0.4, -0.2, 0.1])
        t_w2c[0, 1, 0, 3] = -1.0
        t_w2c[0, 2, 1, 3] = 0.7
        root_offset = torch.tensor([0.05, -0.03, 0.02])
        endecoder = _ConstantRootOffsetEndecoder(root_offset)
        transl_w = torch.tensor(
            [[[[0.2, 0.3, 2.0]], [[0.4, 0.1, 2.2]], [[0.1, -0.2, 1.8]]]]
        )
        global_orient_w = torch.zeros_like(transl_w)
        global_orient_c0, transl_c0 = world_mano_params_to_affine_c0(
            global_orient_w,
            transl_w,
            t_w2c,
        )
        transl_vel_c0 = endecoder.get_transl_vel_c0(transl_c0)
        features = {
            "hand_pose": torch.zeros(1, 3, 1, 45),
            "betas": torch.zeros(1, 3, 1, 10),
            "global_orient_c0": global_orient_c0,
            "transl_vel_c0": transl_vel_c0,
        }

        geometry_w = rollout_c0_geometry(
            endecoder,
            features,
            transl_c0[:, 0],
            t_w2c,
        )

        expected_joints_w = (transl_w + root_offset).unsqueeze(-2)
        torch.testing.assert_close(geometry_w["joints"], expected_joints_w)
        actual_joints_c = world_points_to_camera(geometry_w["joints"], t_w2c)
        expected_joints_c = world_points_to_camera(expected_joints_w, t_w2c)
        torch.testing.assert_close(actual_joints_c, expected_joints_c)

    def test_framewise_distances_are_invariant_but_acceleration_is_not(self) -> None:
        t_w2c = torch.eye(4).repeat(1, 5, 1, 1)
        t_w2c[0, 1, :3, :3] = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        t_w2c[0, 2, :3, :3] = torch.tensor(
            [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        gt_c0 = torch.zeros(1, 5, 1, 1, 3)
        pred_c0 = gt_c0.clone()
        t_w2c[0, 3, :3, :3] = torch.tensor(
            [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        pred_c0[..., 0] = 1.0
        pred_c = c0_points_to_camera(pred_c0, t_w2c)
        gt_c = c0_points_to_camera(gt_c0, t_w2c)

        torch.testing.assert_close(
            torch.linalg.norm(pred_c - gt_c, dim=-1),
            torch.linalg.norm(pred_c0 - gt_c0, dim=-1),
        )
        mask = torch.ones(5, 1, dtype=torch.bool)
        accel_c0, _ = masked_acceleration_error_mps2(pred_c0[0], gt_c0[0], mask, 1.0)
        accel_c, _ = masked_acceleration_error_mps2(pred_c[0], gt_c[0], mask, 1.0)
        self.assertAlmostEqual(accel_c0, 0.0)
        self.assertGreater(accel_c, 1.0)

    def test_relative_orientation_uses_first_frame_anchor(self) -> None:
        anchor = torch.tensor([[[0.0, 0.0, 0.5], [0.0, 0.2, 0.0]]])
        delta = torch.tensor(
            [[[[0.0, 0.1, 0.0], [0.2, 0.0, 0.0]], [[0.0, 0.0, 0.3], [0.0, -0.1, 0.0]]]]
        )

        recovered = recover_global_orient_c0_from_delta(delta, anchor)

        expected = axis_angle_to_matrix(anchor)[:, None] @ axis_angle_to_matrix(delta)
        torch.testing.assert_close(
            axis_angle_to_matrix(recovered),
            expected,
        )


class C0PoseParameterMetricTest(unittest.TestCase):
    def test_translation_and_rotation_errors_use_shared_mask(self) -> None:
        gt_transl = torch.zeros(2, 2, 3)
        pred_transl = gt_transl.clone()
        pred_transl[0, 0, 0] = 0.010
        pred_transl[1, 1, 0] = 99.0

        gt_orient = torch.zeros(2, 2, 3)
        pred_orient = gt_orient.clone()
        pred_orient[0, 0, 2] = torch.pi / 2
        pred_orient[1, 1, 2] = torch.pi
        mask = torch.tensor([[True, False], [False, False]])

        result = pose_parameter_errors(
            pred_transl,
            gt_transl,
            pred_orient,
            gt_orient,
            mask,
        )

        self.assertAlmostEqual(result["transl_l2_mm"], 10.0, places=5)
        self.assertAlmostEqual(result["global_orient_geodesic_deg"], 90.0, places=4)
        self.assertEqual(result["valid_hand_frames"], 1)

    def test_geodesic_handles_identity_and_half_turn(self) -> None:
        pred = torch.tensor([[0.0, 0.0, 0.0], [torch.pi, 0.0, 0.0]])
        gt = torch.zeros_like(pred)

        result = rotation_geodesic_deg(pred, gt)

        torch.testing.assert_close(result, torch.tensor([0.0, 180.0]))

    def test_comparison_reports_delta_and_ratio(self) -> None:
        comparison = compare_pose_parameter_errors(
            {"transl_l2_mm": 10.0, "global_orient_geodesic_deg": 20.0},
            {"transl_l2_mm": 25.0, "global_orient_geodesic_deg": 30.0},
        )

        self.assertEqual(comparison["rollout_minus_direct"]["transl_l2_mm"], 15.0)
        self.assertEqual(comparison["rollout_over_direct"]["transl_l2_mm"], 2.5)
        self.assertEqual(
            comparison["rollout_minus_direct"]["global_orient_geodesic_deg"],
            10.0,
        )
        self.assertEqual(
            comparison["rollout_over_direct"]["global_orient_geodesic_deg"],
            1.5,
        )


class C0AggregateTest(unittest.TestCase):
    def test_temporal_metrics_use_their_own_valid_counts(self) -> None:
        rows = [
            {
                "mpjpe_abs_mm": 10.0,
                "cam_rte_percent": 2.0,
                "cam_accel_error_mps2": 4.0,
                "w_mpjpe_mm": 10.0,
                "wa_mpjpe_mm": 4.0,
                "valid_hand_frames": 1,
                "valid_rte_frames": 2,
                "valid_accel_triplets": 3,
                "w_valid_hand_frames": 1,
                "wa_valid_hand_frames": 3,
            },
            {
                "mpjpe_abs_mm": 30.0,
                "cam_rte_percent": 6.0,
                "cam_accel_error_mps2": 10.0,
                "w_mpjpe_mm": 30.0,
                "wa_mpjpe_mm": 8.0,
                "valid_hand_frames": 3,
                "valid_rte_frames": 1,
                "valid_accel_triplets": 1,
                "w_valid_hand_frames": 3,
                "wa_valid_hand_frames": 1,
            },
        ]

        result = weighted_average(rows)

        self.assertEqual(result["mpjpe_abs_mm"], 25.0)
        self.assertAlmostEqual(result["cam_rte_percent"], 10.0 / 3.0)
        self.assertEqual(result["cam_accel_error_mps2"], 5.5)
        self.assertEqual(result["w_mpjpe_mm"], 25.0)
        self.assertEqual(result["wa_mpjpe_mm"], 5.0)
        self.assertEqual(result["valid_hand_frames"], 4)
        self.assertEqual(result["w_valid_hand_frames"], 4)
        self.assertEqual(result["wa_valid_hand_frames"], 4)


class C0PredictionFeatureTest(unittest.TestCase):
    def test_relative_orientation_uses_predicted_frame_zero_anchor(self) -> None:
        anchor = torch.tensor([[[0.0, 0.0, 0.4], [0.0, 0.2, 0.0]]])
        prediction = {
            "decode_dict": {
                "hand_pose": torch.zeros(2, 2, 45),
                "betas": torch.zeros(2, 2, 10),
                "transl_vel_c0": torch.zeros(2, 2, 3),
                "delta_global_orient_c0": torch.zeros(2, 2, 3),
                "global_orient_c": anchor.expand(2, -1, -1),
                # The cached GT-anchored convenience field must not be used.
                "global_orient_c0": torch.full((2, 2, 3), 1.0),
            }
        }
        params_c = {"global_orient": torch.full((1, 2, 2, 3), 2.0)}

        features, sources = prediction_rollout_features(
            prediction,
            params_c,
            torch.device("cpu"),
            "pred",
        )

        expected = anchor[:, None].expand_as(features["global_orient_c0"])
        torch.testing.assert_close(
            axis_angle_to_matrix(features["global_orient_c0"]),
            axis_angle_to_matrix(expected),
        )
        self.assertIn("prediction global_orient_c", sources["orientation"])

    def test_previous_root_delta_is_composed_and_translation_key_is_preserved(self) -> None:
        anchor = torch.tensor(
            [
                [[0.0, 0.0, 0.4], [0.0, 0.2, 0.0]],
                [[9.0, 9.0, 9.0], [9.0, 9.0, 9.0]],
                [[9.0, 9.0, 9.0], [9.0, 9.0, 9.0]],
            ]
        )
        delta = torch.zeros(3, 2, 3)
        delta[1, :, 2] = 0.2
        delta[2, :, 2] = 0.3
        prediction = {
            "decode_dict": {
                "hand_pose": torch.zeros(3, 2, 45),
                "betas": torch.zeros(3, 2, 10),
                "transl_delta_prev_local": torch.zeros(3, 2, 3),
                "delta_global_orient_prev": delta,
                "global_orient_c": anchor,
            }
        }
        params_c = {"global_orient": torch.zeros(1, 3, 2, 3)}

        features, sources = prediction_rollout_features(
            prediction,
            params_c,
            torch.device("cpu"),
            "pred",
        )

        expected_rotations = [axis_angle_to_matrix(anchor[0])]
        delta_rotations = axis_angle_to_matrix(delta)
        for frame_idx in range(1, 3):
            expected_rotations.append(
                expected_rotations[-1] @ delta_rotations[frame_idx]
            )
        expected = torch.stack(expected_rotations, dim=0).unsqueeze(0)
        torch.testing.assert_close(
            axis_angle_to_matrix(features["global_orient_c0"]),
            expected,
        )
        self.assertIn("transl_delta_prev_local", features)
        self.assertIn("delta_global_orient_prev", sources["orientation"])

    def test_absolute_c0_orientation_is_accepted(self) -> None:
        orient = torch.tensor(
            [
                [[0.0, 0.1, 0.0], [0.0, 0.0, 0.2]],
                [[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]],
            ]
        )
        prediction = {
            "decode_dict": {
                "hand_pose": torch.zeros(2, 2, 45),
                "betas": torch.zeros(2, 2, 10),
                "transl_vel_c0": torch.zeros(2, 2, 3),
                "global_orient_c0": orient,
            }
        }
        params_c = {"global_orient": torch.zeros(1, 2, 2, 3)}

        features, sources = prediction_rollout_features(
            prediction,
            params_c,
            torch.device("cpu"),
            "pred",
        )

        torch.testing.assert_close(features["global_orient_c0"], orient.unsqueeze(0))
        self.assertIn("absolute prediction", sources["orientation"])


if __name__ == "__main__":
    unittest.main()
