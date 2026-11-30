from __future__ import annotations

import unittest

from script.analyze_training_ablation_claim import (
    claim_verdict,
    oriented_gain,
    paired_bootstrap,
)


class TrainingAblationClaimTest(unittest.TestCase):
    def test_metric_direction(self) -> None:
        self.assertEqual(oriented_gain(8.0, 10.0, "mpjpe_abs_mm"), 2.0)
        self.assertAlmostEqual(
            oriented_gain(0.9, 0.8, "pa_joint_auc_0_50"), 0.1
        )

    def test_paired_bootstrap_favors_lower_mixed_error(self) -> None:
        mixed = [
            {"seq": str(index), "mpjpe_abs_mm": value, "valid_hand_frames": 10}
            for index, value in enumerate((8.0, 9.0, 10.0, 11.0))
        ]
        regression = [
            {"seq": str(index), "mpjpe_abs_mm": value, "valid_hand_frames": 10}
            for index, value in enumerate((10.0, 11.0, 12.0, 13.0))
        ]
        result = paired_bootstrap(
            mixed,
            regression,
            "mpjpe_abs_mm",
            samples=200,
            seed=7,
        )
        self.assertEqual(result["gain_mixed_over_regression_only"], 2.0)
        self.assertEqual(result["bootstrap_95_ci"], [2.0, 2.0])
        self.assertEqual(result["bootstrap_probability_mixed_better"], 1.0)

    def test_verdict_requires_positive_primary_intervals(self) -> None:
        rows = []
        for dataset in ("a", "b"):
            for metric in ("mpjpe_abs_mm", "mpvpe_abs_mm"):
                rows.append(
                    {
                        "dataset": dataset,
                        "protocol": "detected",
                        "metric": metric,
                        "gain_mixed_over_regression_only": 1.0,
                        "bootstrap_95_ci": [0.1, 1.9],
                    }
                )
        self.assertEqual(claim_verdict(rows), "single_seed_supportive")
        rows[0]["bootstrap_95_ci"] = [-0.1, 1.9]
        self.assertEqual(claim_verdict(rows), "directional_but_inconclusive")


if __name__ == "__main__":
    unittest.main()
