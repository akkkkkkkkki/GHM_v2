from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hand_eval.generation.adapters import ManifestEntry
from hand_eval.generation.metrics import EvaluationConfig
from hand_eval.generation.pipeline import evaluate_entries, write_report
from hand_eval.generation.schema import MotionSequence


def make_sequence(
    method: str,
    condition: str,
    rollout: str,
    *,
    with_object: bool = True,
    frames: int = 5,
    metadata: dict[str, object] | None = None,
) -> MotionSequence:
    joints = np.zeros((frames, 2, 21, 3), dtype=np.float64)
    joints[..., 2] = 1.0
    joints[..., 0] = np.linspace(0.0, 0.04, frames)[:, None, None]
    rotations = np.broadcast_to(np.eye(3), (frames, 2, 3, 3)).copy()
    return MotionSequence(
        condition_id=condition,
        method=method,
        rollout_id=rollout,
        fps=30.0,
        joints_m=joints,
        global_orient=rotations,
        hand_valid=np.ones((frames, 2), dtype=bool),
        object_point_m=(np.asarray([0.1, 0.0, 1.0]) if with_object else None),
        metadata=metadata or {},
    )


def canonical_entry(
    prediction: Path,
    ground_truth: Path,
    *,
    method: str,
    condition: str,
    rollout: str,
) -> ManifestEntry:
    return ManifestEntry.from_mapping(
        {
            "method": method,
            "condition_id": condition,
            "rollout_id": rollout,
            "adapter": "canonical_npz",
            "prediction_path": str(prediction),
            "fps": 30.0,
            "gt_fps": 30.0,
            "options": {"gt_npz": str(ground_truth)},
        }
    )


class GenerationPipelineTest(unittest.TestCase):
    def test_requires_matched_condition_sets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gt = root / "gt.npz"
            first = root / "first.npz"
            second = root / "second.npz"
            make_sequence("ground_truth", "unused", "gt").save_npz(gt)
            make_sequence("a", "seq_1", "0").save_npz(first)
            make_sequence("b", "seq_2", "0").save_npz(second)
            entries = [
                canonical_entry(first, gt, method="a", condition="seq_1", rollout="0"),
                canonical_entry(second, gt, method="b", condition="seq_2", rollout="0"),
            ]
            with self.assertRaisesRegex(ValueError, "same condition ids"):
                evaluate_entries(
                    entries,
                    decoder=object(),
                    config=EvaluationConfig(best_of=1),
                )

    def test_reuses_canonical_gt_for_multiple_rollouts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gt = root / "gt.npz"
            first = root / "first.npz"
            second = root / "second.npz"
            make_sequence("ground_truth", "seq_1", "gt").save_npz(gt)
            make_sequence("a", "seq_1", "0").save_npz(first)
            make_sequence("a", "seq_1", "1").save_npz(second)
            entries = [
                canonical_entry(first, gt, method="a", condition="seq_1", rollout="0"),
                canonical_entry(second, gt, method="a", condition="seq_1", rollout="1"),
            ]
            report, _ = evaluate_entries(
                entries,
                decoder=object(),
                config=EvaluationConfig(best_of=2),
            )
            self.assertEqual(report["conditions"][0]["evaluated_rollouts"], 2)
            self.assertTrue(report["conditions"][0]["diversity"]["available"])

    def test_writes_machine_readable_report_and_plots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gt = root / "gt.npz"
            prediction = root / "prediction.npz"
            make_sequence("ground_truth", "seq_1", "gt").save_npz(gt)
            make_sequence("a", "seq_1", "0").save_npz(prediction)
            entries = [
                canonical_entry(
                    prediction,
                    gt,
                    method="a",
                    condition="seq_1",
                    rollout="0",
                )
            ]
            report, loaded = evaluate_entries(
                entries,
                decoder=object(),
                config=EvaluationConfig(best_of=1),
            )
            output = root / "report"
            written = write_report(output, report, loaded, plots=True)
            self.assertTrue((output / "report.json").is_file())
            self.assertTrue((output / "summary.md").is_file())
            self.assertTrue((output / "summary.csv").is_file())
            self.assertTrue((output / "per_condition.csv").is_file())
            self.assertTrue((output / "paired_bootstrap.csv").is_file())
            markdown = (output / "summary.md").read_text(encoding="utf-8")
            self.assertIn("# Generation Metrics Summary", markdown)
            self.assertIn("## Per-condition best rollout", markdown)
            self.assertIn("Trajectory DTW mean", markdown)
            self.assertIn("Relative DTW @ best", markdown)
            self.assertIn("Contact-aligned global orientation", markdown)

            payload = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(
                payload["metric_version"],
                "geometric_generation_metrics_v7",
            )
            condition = payload["conditions"][0]
            self.assertIn(
                "trajectory_relative_dtw_mm",
                condition["best_rollout"]["trajectory"]["aggregate"],
            )
            self.assertIn(
                "trajectory_relative_dtw_mm",
                condition["rollout_distribution"],
            )
            for key in (
                "mpjpe_ra_mm",
                "pa_mpjpe_frame_mm",
                "pa_mpjpe_first_frame_mm",
            ):
                self.assertIn(key, condition["best_rollout"]["pose"]["aggregate"])
                self.assertIn(key, condition["rollout_distribution"])
            self.assertEqual(
                payload["protocol"]["best_selection_metric"],
                "trajectory_dtw_mm",
            )

            summary_header = (
                (output / "summary.csv").read_text(encoding="utf-8").splitlines()[0]
            )
            condition_header = (
                (output / "per_condition.csv")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            for header in (summary_header, condition_header):
                self.assertIn("trajectory_relative_dtw_mm", header)
                self.assertIn("trajectory_dtw_mean_rollouts_mm", header)
            self.assertGreaterEqual(len(written["artifacts"]["plots"]), 1)

    def test_paper_common_report_maps_table1_pose_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gt_path = root / "gt.npz"
            prediction_path = root / "prediction.npz"
            metadata = {"source_fps": 30.0}
            make_sequence(
                "ground_truth",
                "seq_1",
                "gt",
                frames=30,
                metadata=metadata,
            ).save_npz(gt_path)
            make_sequence(
                "a",
                "seq_1",
                "0",
                frames=30,
                metadata=metadata,
            ).save_npz(prediction_path)
            report, loaded = evaluate_entries(
                [
                    canonical_entry(
                        prediction_path,
                        gt_path,
                        method="a",
                        condition="seq_1",
                        rollout="0",
                    )
                ],
                decoder=object(),
                config=EvaluationConfig(
                    best_of=1,
                    protocol="latentact_30step",
                    latentact_paper_common=True,
                ),
            )
            paper_pose = report["by_method"]["a"]["latentact_table1_pose"]
            self.assertEqual(paper_pose["m_pe_cm"]["mean"], 0.0)
            self.assertAlmostEqual(paper_pose["m_pa_cm"]["mean"], 0.0)
            self.assertTrue(report["protocol"]["paper_compatible_common_subset"])
            output = root / "report"
            write_report(output, report, loaded, plots=False)
            markdown = (output / "summary.md").read_text(encoding="utf-8")
            self.assertIn("LatentAct paper-column mapping", markdown)
            self.assertIn("matched action-start common subset", markdown)

    def test_paired_bootstrap_reports_method_difference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gt_path = root / "gt.npz"
            a_path = root / "a.npz"
            b_path = root / "b.npz"
            gt = make_sequence("ground_truth", "seq_1", "gt")
            method_a = make_sequence("a", "seq_1", "0")
            base_b = make_sequence("b", "seq_1", "0")
            method_b = MotionSequence(
                condition_id=base_b.condition_id,
                method=base_b.method,
                rollout_id=base_b.rollout_id,
                fps=base_b.fps,
                joints_m=base_b.joints_m + np.asarray([0.1, 0.0, 0.0]),
                global_orient=base_b.global_orient,
                hand_valid=base_b.hand_valid,
                object_point_m=base_b.object_point_m,
            )
            gt.save_npz(gt_path)
            method_a.save_npz(a_path)
            method_b.save_npz(b_path)
            report, _ = evaluate_entries(
                [
                    canonical_entry(
                        a_path, gt_path, method="a", condition="seq_1", rollout="0"
                    ),
                    canonical_entry(
                        b_path, gt_path, method="b", condition="seq_1", rollout="0"
                    ),
                ],
                decoder=object(),
                config=EvaluationConfig(best_of=1),
            )
            comparison = report["paired_comparisons"][0]
            trajectory = comparison["metrics"]["trajectory_dtw_mm"]
            self.assertEqual(comparison["cluster_key"], "source_video_group")
            self.assertEqual(trajectory["paired_condition_count"], 1)
            self.assertEqual(trajectory["cluster_count"], 1)
            self.assertLess(trajectory["mean_difference"], -99.0)
            self.assertEqual(trajectory["ci95_low"], trajectory["ci95_high"])

    def test_object_free_report_omits_object_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gt = root / "gt.npz"
            prediction = root / "prediction.npz"
            make_sequence("ground_truth", "seq_1", "gt", with_object=False).save_npz(gt)
            make_sequence("a", "seq_1", "0", with_object=False).save_npz(prediction)
            entries = [
                canonical_entry(
                    prediction,
                    gt,
                    method="a",
                    condition="seq_1",
                    rollout="0",
                )
            ]
            report, loaded = evaluate_entries(
                entries,
                decoder=object(),
                config=EvaluationConfig(best_of=1),
            )
            output = root / "report"
            write_report(output, report, loaded, plots=True)
            markdown = (output / "summary.md").read_text(encoding="utf-8")
            self.assertNotIn("Closest object distance error", markdown)
            self.assertIn("Object-conditioned metrics: no conditions", markdown)
            self.assertEqual(
                report["by_method"]["a"]["metrics"]["object_min_distance_error_mm"][
                    "count"
                ],
                0,
            )


if __name__ == "__main__":
    unittest.main()
