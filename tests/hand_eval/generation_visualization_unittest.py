from __future__ import annotations

import unittest

from hand_eval.scripts.visualize_existing_generation_rollouts import (
    report_scores,
    select,
)


def rollout(rollout_id: str, absolute: float, relative: float) -> dict:
    return {
        "rollout_id": rollout_id,
        "trajectory": {
            "aggregate": {
                "trajectory_dtw_mm": absolute,
                "trajectory_relative_dtw_mm": relative,
            }
        },
    }


class ExistingGenerationVisualizationTest(unittest.TestCase):
    def test_best_and_median_use_absolute_dtw_only(self) -> None:
        report = {
            "method": "genhand",
            "condition_id": "seq_53",
            "rollouts": [
                rollout("seed_3", 40.0, 0.0),
                rollout("seed_1", 30.0, 0.0),
                rollout("seed_0", 10.0, 100.0),
                rollout("seed_2", 20.0, 100.0),
            ],
        }
        selected = select(report, best_of=4)
        self.assertEqual(selected["best"].rollout_id, "seed_0")
        self.assertEqual(selected["median"].rollout_id, "seed_2")
        self.assertEqual(selected["median"].dtw_mm, 20.0)

    def test_best_of_uses_natural_rollout_order(self) -> None:
        report = {
            "method": "latentact",
            "condition_id": "seq_619",
            "rollouts": [
                rollout("seed_10", 1.0, 1.0),
                rollout("seed_2", 20.0, 20.0),
                rollout("seed_1", 30.0, 30.0),
            ],
        }
        selected = select(report, best_of=2)
        self.assertEqual(selected["best"].rollout_id, "seed_2")
        self.assertNotEqual(selected["best"].rollout_id, "seed_10")

    def test_missing_absolute_scores_fail(self) -> None:
        report = {
            "method": "genhand",
            "condition_id": "seq_1",
            "rollouts": [rollout("seed_0", float("nan"), 0.0)],
        }
        with self.assertRaisesRegex(ValueError, "No valid DTW rollouts"):
            select(report, best_of=1)

    def test_report_scores_returns_selected_rollout_metrics(self) -> None:
        report = {
            "method": "genhand",
            "condition_id": "seq_53",
            "rollouts": [rollout("seed_0", 12.5, 8.0)],
        }
        scores = report_scores(report, "seed_0")
        self.assertEqual(scores["trajectory_dtw_mm"], 12.5)
        self.assertEqual(scores["trajectory_relative_dtw_mm"], 8.0)


if __name__ == "__main__":
    unittest.main()
