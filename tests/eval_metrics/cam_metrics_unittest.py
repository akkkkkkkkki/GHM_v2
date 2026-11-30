from __future__ import annotations

import unittest

import torch

from script.eval_metrics.aggregate import weighted_average
from script.eval_metrics.cam_metrics import (
    MANO21_JOINT_DEFINITION,
    MANO21_TIP_JOINT_IDS,
    MANO21_TIP_VERTEX_IDS,
    cam_metric_metadata,
    canonicalize_mano21_joints,
    compute_cam_metrics,
    has_current_cam_metric_schema,
    masked_acceleration_error_mps2,
    masked_cam_rte_percent,
    resolve_eval_fps,
)
from script.eval_metrics.make_ours_hawor_wilor_table import metric_ranks


def synthetic_geometry(frames: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    joints = torch.zeros(frames, 1, 21, 3)
    joints[..., 0] = torch.arange(21, dtype=torch.float32) * 0.02
    verts = torch.zeros(frames, 1, 778, 3)
    verts[..., 0] = torch.arange(778, dtype=torch.float32) * 0.02
    motion = torch.arange(frames, dtype=torch.float32)[:, None, None] * 0.01
    joints[..., 1] += motion
    verts[..., 1] += motion
    return joints, verts


class Mano21CanonicalizationTest(unittest.TestCase):
    def test_only_tip_joints_are_replaced_from_shared_vertices(self) -> None:
        joints, verts = synthetic_geometry(1)
        canonical = canonicalize_mano21_joints(joints, verts)

        for joint_id, vertex_id in zip(MANO21_TIP_JOINT_IDS, MANO21_TIP_VERTEX_IDS):
            self.assertTrue(torch.equal(canonical[..., joint_id, :], verts[..., vertex_id, :]))
        self.assertTrue(torch.equal(canonical[..., 0, :], joints[..., 0, :]))
        self.assertTrue(torch.equal(canonical[..., 3, :], joints[..., 3, :]))

    def test_shape_contract_rejects_non_mano_geometry(self) -> None:
        with self.assertRaisesRegex(ValueError, "21"):
            canonicalize_mano21_joints(torch.zeros(1, 1, 20, 3), torch.zeros(1, 1, 778, 3))
        with self.assertRaisesRegex(ValueError, "778"):
            canonicalize_mano21_joints(torch.zeros(1, 1, 21, 3), torch.zeros(1, 1, 777, 3))


class CamMetricTest(unittest.TestCase):
    def test_perfect_prediction(self) -> None:
        joints, verts = synthetic_geometry(5)
        metrics = compute_cam_metrics(joints, joints, verts, verts, torch.ones(5, 1, dtype=torch.bool), 30.0)

        self.assertAlmostEqual(metrics["cam_rte_percent"], 0.0, places=6)
        self.assertEqual(metrics["valid_rte_frames"], 5)
        self.assertEqual(metrics["cam_accel_error_mps2"], 0.0)
        self.assertEqual(metrics["valid_accel_triplets"], 1)
        self.assertAlmostEqual(metrics["pa_joint_auc_0_50"], 1.0, places=5)

    def test_fixed_camera_translation_is_removed_by_rte_and_pa_auc(self) -> None:
        gt_joints, gt_verts = synthetic_geometry(3)
        offset = torch.tensor([0.0, 0.010, 0.0])
        pred_joints = gt_joints + offset
        pred_verts = gt_verts + offset
        metrics = compute_cam_metrics(
            pred_joints,
            gt_joints,
            pred_verts,
            gt_verts,
            torch.ones(3, 1, dtype=torch.bool),
            30.0,
        )

        self.assertAlmostEqual(metrics["cam_rte_percent"], 0.0, places=5)
        self.assertAlmostEqual(metrics["pa_joint_auc_0_50"], 1.0, places=5)

    def test_cam_rte_uses_one_fixed_scale_rigid_trajectory_alignment(self) -> None:
        gt, _ = synthetic_geometry(4)
        angle = torch.tensor(0.4)
        rotation = torch.tensor(
            [[torch.cos(angle), -torch.sin(angle), 0.0],
             [torch.sin(angle), torch.cos(angle), 0.0],
             [0.0, 0.0, 1.0]]
        )
        pred = gt @ rotation.T + torch.tensor([0.3, -0.2, 0.1])
        rte, count = masked_cam_rte_percent(pred, gt, torch.ones(4, 1, dtype=torch.bool))
        self.assertEqual(count, 4)
        self.assertAlmostEqual(rte, 0.0, places=4)

    def test_quadratic_motion_and_invalid_triplets(self) -> None:
        gt = torch.zeros(5, 1, 21, 3)
        pred = gt.clone()
        time_index = torch.arange(5, dtype=torch.float32)
        pred[..., 0] = (0.001 * time_index.square())[:, None, None]
        error, count = masked_acceleration_error_mps2(
            pred,
            gt,
            torch.ones(5, 1, dtype=torch.bool),
            30.0,
        )
        self.assertEqual(count, 1)
        self.assertAlmostEqual(error, 1.8, places=4)

        mask = torch.tensor([[True], [True], [False], [True], [True]])
        error, count = masked_acceleration_error_mps2(pred, gt, mask, 30.0)
        self.assertIsNone(error)
        self.assertEqual(count, 0)


class FpsAndAggregationTest(unittest.TestCase):
    def test_dataset_default_override_and_cache_invalidation(self) -> None:
        dataset, fps, source = resolve_eval_fps("oakink2clip", None)
        self.assertEqual((dataset, fps, source), ("oakink2clip", 30.0, "dataset_default"))
        _, overridden, override_source = resolve_eval_fps("oakink2clip", 25.0)
        self.assertEqual((overridden, override_source), (25.0, "cli_override"))

        metrics = {
            **cam_metric_metadata(dataset, fps, source),
            "cam_rte_percent": 0.0,
            "valid_rte_frames": 3,
            "cam_accel_error_mps2": 0.0,
            "valid_accel_triplets": 1,
            "pa_joint_auc_0_50": 1.0,
        }
        self.assertEqual(metrics["joint_definition"], MANO21_JOINT_DEFINITION)
        self.assertTrue(has_current_cam_metric_schema(metrics, 30.0))
        self.assertFalse(has_current_cam_metric_schema(metrics, 25.0))

    def test_acceleration_uses_triplet_weights_and_scores_rank_high_to_low(self) -> None:
        rows = [
            {"valid_hand_frames": 100, "valid_accel_triplets": 1, "cam_accel_error_mps2": 10.0},
            {"valid_hand_frames": 1, "valid_accel_triplets": 3, "cam_accel_error_mps2": 30.0},
        ]
        aggregate = weighted_average(rows, ("cam_accel_error_mps2",))
        self.assertEqual(aggregate["cam_accel_error_mps2"], 25.0)
        self.assertEqual(aggregate["valid_accel_triplets"], 4.0)

        ranks = metric_ranks(
            [
                {"method": "A", "pa_joint_auc_0_50": 0.4},
                {"method": "B", "pa_joint_auc_0_50": 0.8},
            ],
            "pa_joint_auc_0_50",
        )
        self.assertEqual(ranks, {"B": 1, "A": 2})


if __name__ == "__main__":
    unittest.main()
