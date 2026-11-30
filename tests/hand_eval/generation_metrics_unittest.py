from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from hand_eval.generation.metrics import (
    EvaluationConfig,
    acceleration_magnitude_mps2,
    closest_object_orientation_metrics,
    diversity_metrics,
    evaluate_condition,
    pose_metrics,
    trajectory_metrics,
)
from hand_eval.generation.rotations import axis_angle_to_matrix
from hand_eval.generation.schema import MotionSequence


def make_sequence(
    *,
    condition: str = "seq_0",
    method: str = "method",
    rollout: str = "0",
    frames: int = 9,
    fps: float = 10.0,
    wrist_x: np.ndarray | None = None,
    orient_deg: float = 0.0,
    right_only: bool = False,
    with_object: bool = True,
    metadata: dict[str, object] | None = None,
) -> MotionSequence:
    if wrist_x is None:
        wrist_x = np.linspace(0.0, 0.08, frames)
    joints = np.zeros((frames, 2, 21, 3), dtype=np.float64)
    joints[:, :, :, 0] = np.asarray(wrist_x)[:, None, None]
    joints[:, :, 1:, 1] = np.linspace(0.0, 0.02, 20)[None, None]
    aa = np.zeros((frames, 2, 3), dtype=np.float64)
    aa[..., 2] = np.radians(orient_deg)
    orient = axis_angle_to_matrix(aa)
    valid = np.ones((frames, 2), dtype=bool)
    if right_only:
        valid[:, 0] = False
    return MotionSequence(
        condition_id=condition,
        method=method,
        rollout_id=rollout,
        fps=fps,
        joints_m=joints,
        global_orient=orient,
        hand_valid=valid,
        object_point_m=(np.asarray([0.1, 0.0, 0.0]) if with_object else None),
        metadata=metadata or {},
    )


def with_orientation_degrees(
    sequence: MotionSequence,
    degrees: np.ndarray,
) -> MotionSequence:
    values = np.asarray(degrees, dtype=np.float64)
    if values.shape != (sequence.num_frames,):
        raise ValueError(values.shape)
    axis_angle = np.zeros((sequence.num_frames, 2, 3), dtype=np.float64)
    axis_angle[..., 2] = np.radians(values)[:, None]
    return MotionSequence(
        condition_id=sequence.condition_id,
        method=sequence.method,
        rollout_id=sequence.rollout_id,
        fps=sequence.fps,
        joints_m=sequence.joints_m,
        global_orient=axis_angle_to_matrix(axis_angle),
        hand_valid=sequence.hand_valid,
        object_point_m=sequence.object_point_m,
        source_path=sequence.source_path,
        metadata=sequence.metadata,
    )


class GenerationMetricsTest(unittest.TestCase):
    def test_constant_velocity_has_zero_acceleration(self) -> None:
        sequence = make_sequence()
        acceleration = acceleration_magnitude_mps2(sequence)
        self.assertLess(float(np.nanmax(acceleration)), 1e-12)

    def test_physical_acceleration_uses_fps_squared(self) -> None:
        fps = 10.0
        time = np.arange(9) / fps
        sequence = make_sequence(wrist_x=0.5 * 2.0 * time**2, fps=fps)
        acceleration = acceleration_magnitude_mps2(sequence)
        np.testing.assert_allclose(acceleration[..., 0], 2.0, atol=1e-10)

    def test_latentact_30step_uses_native_holoassist_timestamps(self) -> None:
        h5_fps = 30.0
        native_fps = 15.0
        frames = 60
        positions = np.arange(frames) / h5_fps * 0.1
        gt = make_sequence(
            method="ground_truth",
            rollout="gt",
            frames=frames,
            fps=h5_fps,
            wrist_x=positions,
            metadata={"source_fps": native_fps},
        )
        prediction = make_sequence(
            frames=frames,
            fps=h5_fps,
            wrist_x=positions,
        )
        report = evaluate_condition(
            [prediction],
            gt,
            EvaluationConfig(
                best_of=1,
                protocol="latentact_30step",
                latentact_window_steps=30,
            ),
        )
        self.assertEqual(report["ground_truth"]["num_frames"], 30)
        self.assertAlmostEqual(report["ground_truth"]["fps"], native_fps)
        self.assertAlmostEqual(
            report["protocol"]["evaluation_duration_s"], 29 / native_fps
        )
        self.assertAlmostEqual(
            report["best_rollout"]["pose"]["aggregate"]["mpjpe_mm"],
            0.0,
            places=9,
        )

    def test_global_pa_uses_one_transform_over_full_trajectory(self) -> None:
        gt = make_sequence(
            method="ground_truth",
            rollout="gt",
            frames=30,
            fps=30.0,
            metadata={"source_fps": 30.0},
        )
        shifted = make_sequence(
            frames=30,
            fps=30.0,
            wrist_x=np.linspace(0.1, 0.18, 30),
            right_only=True,
        )
        report = evaluate_condition(
            [shifted],
            gt,
            EvaluationConfig(best_of=1, protocol="latentact_30step"),
        )
        pose = report["best_rollout"]["pose"]["aggregate"]
        self.assertAlmostEqual(pose["mpjpe_mm"], 100.0, places=7)
        self.assertAlmostEqual(pose["mpjpe_ra_mm"], 0.0, places=7)
        self.assertAlmostEqual(pose["pa_mpjpe_frame_mm"], 0.0, places=7)
        self.assertAlmostEqual(pose["pa_mpjpe_global_mm"], 0.0, places=7)
        self.assertAlmostEqual(pose["pa_mpjpe_first_frame_mm"], 0.0, places=7)

    def test_paper_common_protocol_rejects_oracle_best_of(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires best_of=1"):
            EvaluationConfig(
                best_of=2,
                protocol="latentact_30step",
                latentact_paper_common=True,
            )
        with self.assertRaisesRegex(ValueError, "requires aggregate_hands=right"):
            EvaluationConfig(
                best_of=1,
                aggregate_hands="both",
                protocol="latentact_30step",
                latentact_paper_common=True,
            )

    def test_paper_common_protocol_requires_exactly_one_rollout(self) -> None:
        gt = make_sequence(
            method="ground_truth",
            rollout="gt",
            frames=30,
            fps=30.0,
            metadata={"source_fps": 30.0},
        )
        with self.assertRaisesRegex(ValueError, "exactly one rollout"):
            evaluate_condition(
                [make_sequence(frames=30, rollout="0"), make_sequence(frames=30, rollout="1")],
                gt,
                EvaluationConfig(
                    best_of=1,
                    protocol="latentact_30step",
                    latentact_paper_common=True,
                ),
            )

    def test_frame_and_first_frame_pa_use_different_alignment_scopes(self) -> None:
        gt = make_sequence(
            method="ground_truth",
            rollout="gt",
            frames=4,
            right_only=True,
        )
        joints = gt.joints_m.copy()
        quarter_turn = np.asarray(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        for frame in range(1, len(joints)):
            wrist = joints[frame, 1, :1]
            joints[frame, 1] = (joints[frame, 1] - wrist) @ quarter_turn.T + wrist
        prediction = MotionSequence(
            condition_id=gt.condition_id,
            method="method",
            rollout_id="0",
            fps=gt.fps,
            joints_m=joints,
            global_orient=gt.global_orient,
            hand_valid=gt.hand_valid,
            object_point_m=gt.object_point_m,
        )
        pose = pose_metrics(prediction, gt, hand_indices=(1,))["aggregate"]
        self.assertAlmostEqual(pose["pa_mpjpe_frame_mm"], 0.0, places=7)
        self.assertGreater(pose["pa_mpjpe_first_frame_mm"], 1.0)

    def test_identical_trajectory_is_zero(self) -> None:
        gt = make_sequence(method="ground_truth", rollout="gt", frames=17)
        pred = make_sequence(frames=7)
        result = trajectory_metrics(pred, gt, target_frames=31)
        self.assertAlmostEqual(result["aggregate"]["trajectory_dtw_mm"], 0.0, places=9)
        self.assertAlmostEqual(result["aggregate"]["trajectory_ade_mm"], 0.0, places=9)
        self.assertAlmostEqual(
            result["aggregate"]["object_distance_curve_mae_mm"], 0.0, places=9
        )

    def test_dtw_ignores_speed_but_preserves_order(self) -> None:
        gt = make_sequence(
            method="ground_truth",
            rollout="gt",
            frames=5,
            wrist_x=np.asarray([0.0, 0.0, 0.0, 0.01, 0.02]),
        )
        pred = make_sequence(
            frames=5,
            wrist_x=np.asarray([0.0, 0.01, 0.02, 0.02, 0.02]),
        )
        result = trajectory_metrics(pred, gt, target_frames=5)
        self.assertAlmostEqual(result["aggregate"]["trajectory_dtw_mm"], 0.0, places=9)
        self.assertGreater(result["aggregate"]["trajectory_ade_mm"], 0.0)

    def test_relative_dtw_removes_translation_only(self) -> None:
        gt_x = np.linspace(0.0, 0.08, 9)
        gt = make_sequence(
            method="ground_truth",
            rollout="gt",
            wrist_x=gt_x,
        )
        translated = make_sequence(wrist_x=gt_x + 0.2)
        translated_result = trajectory_metrics(translated, gt, target_frames=30)
        self.assertGreater(
            translated_result["aggregate"]["trajectory_dtw_mm"],
            100.0,
        )
        self.assertAlmostEqual(
            translated_result["aggregate"]["trajectory_relative_dtw_mm"],
            0.0,
            places=9,
        )

        scaled = make_sequence(wrist_x=0.2 + 2.0 * gt_x)
        scaled_result = trajectory_metrics(scaled, gt, target_frames=30)
        self.assertGreater(
            scaled_result["aggregate"]["trajectory_relative_dtw_mm"],
            0.0,
        )

    def test_absolute_dtw_alone_selects_best_and_relative_reuses_it(self) -> None:
        gt_x = np.linspace(0.0, 0.08, 9)
        gt = make_sequence(
            method="ground_truth",
            rollout="gt",
            wrist_x=gt_x,
        )
        relative_winner_only = make_sequence(
            rollout="0",
            wrist_x=gt_x + 0.1,
        )
        absolute_winner = make_sequence(
            rollout="1",
            wrist_x=gt_x + np.linspace(0.0, 0.02, 9),
        )
        report = evaluate_condition(
            [relative_winner_only, absolute_winner],
            gt,
            EvaluationConfig(best_of=2, resample_frames=30),
        )
        self.assertEqual(report["best_rollout"]["rollout_id"], "1")
        self.assertGreater(
            report["best_rollout"]["trajectory"]["aggregate"][
                "trajectory_relative_dtw_mm"
            ],
            0.0,
        )
        self.assertAlmostEqual(
            report["rollouts"][0]["trajectory"]["aggregate"][
                "trajectory_relative_dtw_mm"
            ],
            0.0,
            places=9,
        )
        rollout_absolute = [
            item["trajectory"]["aggregate"]["trajectory_dtw_mm"]
            for item in report["rollouts"]
        ]
        rollout_relative = [
            item["trajectory"]["aggregate"]["trajectory_relative_dtw_mm"]
            for item in report["rollouts"]
        ]
        self.assertAlmostEqual(
            report["rollout_distribution"]["trajectory_dtw_mm"]["mean"],
            float(np.mean(rollout_absolute)),
        )
        self.assertAlmostEqual(
            report["rollout_distribution"]["trajectory_relative_dtw_mm"]["mean"],
            float(np.mean(rollout_relative)),
        )

    def test_selection_metric_rejects_metric_cherry_picking(self) -> None:
        with self.assertRaisesRegex(ValueError, "fixed to trajectory_dtw_mm"):
            EvaluationConfig(selection_metric="trajectory_ade_mm")

    def test_missing_left_hand_is_masked(self) -> None:
        gt = make_sequence(method="ground_truth", rollout="gt")
        pred = make_sequence(right_only=True)
        result = trajectory_metrics(pred, gt, target_frames=20)
        self.assertIsNone(result["per_hand"]["left"]["trajectory_ade_mm"])
        self.assertEqual(result["aggregate"]["valid_resampled_points"], 20)

    def test_object_free_trajectory_keeps_dtw_and_skips_object_metrics(self) -> None:
        gt = make_sequence(method="ground_truth", rollout="gt", with_object=False)
        pred = make_sequence(with_object=False)
        result = trajectory_metrics(pred, gt, target_frames=20)
        self.assertAlmostEqual(result["aggregate"]["trajectory_dtw_mm"], 0.0)
        self.assertIsNone(result["aggregate"]["object_min_distance_error_mm"])
        orientation = closest_object_orientation_metrics(pred, gt, closest_frames=4)
        self.assertFalse(orientation["available"])
        self.assertEqual(orientation["aggregate"]["count"], 0)

    def test_default_condition_aggregate_uses_right_hand(self) -> None:
        gt = make_sequence(method="ground_truth", rollout="gt")
        base = make_sequence()
        joints = base.joints_m.copy()
        joints[:, 0, :, 0] += 0.2
        prediction = MotionSequence(
            condition_id=base.condition_id,
            method=base.method,
            rollout_id=base.rollout_id,
            fps=base.fps,
            joints_m=joints,
            global_orient=base.global_orient,
            hand_valid=base.hand_valid,
            object_point_m=base.object_point_m,
        )
        right_report = evaluate_condition(
            [prediction], gt, EvaluationConfig(best_of=1, resample_frames=20)
        )
        both_report = evaluate_condition(
            [prediction],
            gt,
            EvaluationConfig(
                best_of=1,
                resample_frames=20,
                aggregate_hands="both",
            ),
        )
        self.assertAlmostEqual(
            right_report["best_rollout"]["trajectory"]["aggregate"][
                "trajectory_ade_mm"
            ],
            0.0,
            places=9,
        )
        self.assertAlmostEqual(
            both_report["best_rollout"]["trajectory"]["aggregate"]["trajectory_ade_mm"],
            100.0,
            places=8,
        )

    def test_closest_orientation_is_geodesic_degrees(self) -> None:
        gt = make_sequence(method="ground_truth", rollout="gt", orient_deg=0.0)
        pred = make_sequence(orient_deg=30.0, right_only=True)
        result = closest_object_orientation_metrics(pred, gt, closest_frames=4)
        self.assertAlmostEqual(result["aggregate"]["mean_deg"], 30.0, places=6)
        self.assertEqual(result["aggregate"]["count"], 4)

    def test_contact_aligned_orientation_uses_independent_contiguous_windows(
        self,
    ) -> None:
        gt = make_sequence(
            method="ground_truth",
            rollout="gt",
            wrist_x=np.asarray([0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.23, 0.25, 0.27]),
            right_only=True,
        )
        pred = make_sequence(
            wrist_x=np.asarray([0.3, 0.28, 0.25, 0.2, 0.0, 0.04, 0.1, 0.16, 0.2]),
            right_only=True,
        )
        gt_degrees = np.asarray(
            [150.0, 0.0, 10.0, 20.0, 30.0, 40.0, 150.0, 150.0, 150.0]
        )
        pred_degrees = np.asarray(
            [-150.0, -150.0, -150.0, -150.0, 0.0, 10.0, 20.0, 30.0, 40.0]
        )
        gt = with_orientation_degrees(gt, gt_degrees)
        pred = with_orientation_degrees(pred, pred_degrees)

        result = closest_object_orientation_metrics(
            pred,
            gt,
            closest_frames=5,
            target_frames=9,
            hand_indices=(1,),
        )
        right = result["per_hand"]["right"]
        self.assertEqual(right["pred_contact_frame"], 6)
        self.assertEqual(right["gt_contact_frame"], 3)
        self.assertEqual(right["pred_window_frames"], [4, 5, 6, 7, 8])
        self.assertEqual(right["gt_window_frames"], [1, 2, 3, 4, 5])
        self.assertAlmostEqual(result["aggregate"]["mean_deg"], 0.0, places=7)

    def test_best_rollout_is_reused_for_orientation(self) -> None:
        gt = make_sequence(method="ground_truth", rollout="gt")
        bad_trajectory = make_sequence(
            rollout="0",
            wrist_x=np.linspace(0.2, 0.28, 9),
            orient_deg=0.0,
        )
        good_trajectory_bad_orient = make_sequence(rollout="1", orient_deg=45.0)
        report = evaluate_condition(
            [bad_trajectory, good_trajectory_bad_orient],
            gt,
            EvaluationConfig(best_of=2, closest_frames=3, resample_frames=20),
        )
        self.assertEqual(report["best_rollout"]["rollout_id"], "1")
        self.assertAlmostEqual(
            report["best_rollout"]["closest_object_global_orient"]["aggregate"][
                "mean_deg"
            ],
            45.0,
            places=6,
        )

    def test_smoothness_distribution_uses_all_candidate_rollouts(self) -> None:
        gt = make_sequence(method="ground_truth", rollout="gt")
        noisy = make_sequence(
            rollout="0",
            wrist_x=np.linspace(0.0, 0.08, 9)
            + np.asarray([0.0, 0.001, 0.0, -0.001, 0.0, 0.001, 0.0, -0.001, 0.0]),
        )
        shifted_smooth = make_sequence(rollout="1", wrist_x=np.linspace(0.2, 0.28, 9))
        report = evaluate_condition(
            [noisy, shifted_smooth],
            gt,
            EvaluationConfig(best_of=2, resample_frames=20),
        )
        rollout_means = [
            item["smoothness"]["acceleration_mps2"]["mean"]
            for item in report["rollouts"]
        ]
        self.assertAlmostEqual(
            report["rollout_distribution"]["acceleration_mean_mps2"]["mean"],
            float(np.mean(rollout_means)),
            places=10,
        )

    def test_diversity_is_within_condition_pairwise_distance(self) -> None:
        first = make_sequence(rollout="0")
        same = make_sequence(rollout="1")
        shifted = make_sequence(rollout="2", wrist_x=np.linspace(0.01, 0.09, 9))
        collapsed = diversity_metrics([first, same], target_frames=30)
        self.assertAlmostEqual(collapsed["trajectory_mean_mm"]["mean"], 0.0, places=9)
        varied = diversity_metrics([first, shifted], target_frames=30)
        self.assertAlmostEqual(varied["trajectory_mean_mm"]["mean"], 10.0, places=8)
        self.assertAlmostEqual(
            varied["pose_root_relative_mean_mm"]["mean"], 0.0, places=8
        )

    def test_canonical_npz_round_trip(self) -> None:
        sequence = make_sequence()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion.npz"
            sequence.save_npz(path)
            loaded = MotionSequence.load_npz(path)
        np.testing.assert_allclose(loaded.joints_m, sequence.joints_m, atol=1e-7)
        np.testing.assert_allclose(
            loaded.global_orient, sequence.global_orient, atol=1e-7
        )
        np.testing.assert_array_equal(loaded.hand_valid, sequence.hand_valid)

    def test_object_free_canonical_npz_round_trip(self) -> None:
        sequence = make_sequence(with_object=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion.npz"
            sequence.save_npz(path)
            loaded = MotionSequence.load_npz(path)
        self.assertIsNone(loaded.object_point_m)


if __name__ == "__main__":
    unittest.main()
