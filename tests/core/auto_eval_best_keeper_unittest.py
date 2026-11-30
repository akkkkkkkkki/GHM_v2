from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from script.auto_eval_best_keeper import BestKeeper, composite_score


def report(step: int, ratio: float) -> dict:
    detected = {}
    scopes = {}
    for hand in ("left", "right", "both"):
        detected[hand] = {
            "mpjpe_mm": 10.0 * ratio,
            "pa_mpjpe_mm": 10.0 * ratio,
            "accel_error_mps2": 10.0 * ratio,
        }
        scopes[hand] = {
            "handflow_shared_yolo": {
                "mpjpe_mm": 10.0,
                "pa_mpjpe_mm": 10.0,
                "accel_error_mps2": 10.0,
            },
            "world_grounded_shared_yolo": {
                "ours_native_c0": {
                    "w_mpjpe_mm": 10.0 * ratio,
                    "wa_mpjpe_mm": 10.0 * ratio,
                },
                "handflow_native_vipe_world": {
                    "w_mpjpe_mm": 10.0,
                    "wa_mpjpe_mm": 10.0,
                },
            },
        }
    return {
        "step": step,
        "metrics": {"detected_only": detected},
        "comparison_scopes": scopes,
    }


class CompositeScoreTest(unittest.TestCase):
    def test_lower_ratios_have_lower_stable_score(self) -> None:
        better = composite_score(report(10_000, 0.7))
        worse = composite_score(report(20_000, 1.2))
        self.assertIsNotNone(better)
        self.assertIsNotNone(worse)
        assert better is not None and worse is not None
        self.assertAlmostEqual(better[0], 0.7)
        self.assertAlmostEqual(worse[0], 1.2)
        self.assertLess(better[0], worse[0])

    def test_official_v7_metric_subset_does_not_require_acceleration(self) -> None:
        official_report = report(10_000, 0.7)
        for hand in official_report["metrics"]["detected_only"].values():
            hand.pop("accel_error_mps2")
        for scope in official_report["comparison_scopes"].values():
            scope["handflow_shared_yolo"].pop("accel_error_mps2")
        result = composite_score(
            official_report,
            metric_keys=("mpjpe", "pa_mpjpe", "w_mpjpe", "wa_mpjpe"),
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertAlmostEqual(result[0], 0.7)


class KeeperIntegrationTest(unittest.TestCase):
    def test_keeps_exactly_best_three_and_never_touches_training_or_manual(self) -> None:
        with tempfile.TemporaryDirectory(prefix="best_keeper_test_") as temporary:
            run = Path(temporary) / "run"
            recovery = run / "checkpoints/recovery"
            recovery.mkdir(parents=True)
            for step in (10_000, 20_000, 30_000, 40_000):
                (recovery / f"step{step:08d}.ckpt").write_bytes(
                    f"checkpoint-{step}".encode()
                )
            manual = run / "checkpoints/eval_keep/manual.ckpt"
            manual.parent.mkdir(parents=True)
            manual.write_bytes(b"manual")
            metrics = run / "auto_eval/metrics.json"
            metrics.parent.mkdir(parents=True)
            metrics.write_text(
                json.dumps(
                    {
                        "reports": [
                            report(10_000, 0.5),
                            report(20_000, 0.6),
                            report(30_000, 0.7),
                            report(40_000, 0.8),
                        ]
                    }
                ),
                encoding="utf-8",
            )
            args = argparse.Namespace(
                run_dir=run.resolve(),
                checkpoint_dir=None,
                max_kept=3,
                every_n_steps=10_000,
                step_offset=0,
                min_step=10_000,
                poll_seconds=0.01,
                stable_seconds=0.0,
                once=True,
            )
            self.assertEqual(BestKeeper(args).run(), 0)

            kept = run / "checkpoints/eval_keep/best3"
            self.assertEqual(
                sorted(path.name for path in kept.glob("step*.ckpt")),
                [
                    "step00010000.ckpt",
                    "step00020000.ckpt",
                    "step00030000.ckpt",
                ],
            )
            self.assertEqual(manual.read_bytes(), b"manual")
            self.assertEqual(len(list(recovery.glob("step*.ckpt"))), 4)
            self.assertFalse(
                (run / "auto_eval/best_keeper/candidates/step00040000.ckpt").exists()
            )

    def test_restart_prunes_owned_candidate_below_new_min_step(self) -> None:
        with tempfile.TemporaryDirectory(prefix="best_keeper_cutover_test_") as temporary:
            run = Path(temporary) / "run"
            recovery = run / "checkpoints/recovery"
            recovery.mkdir(parents=True)
            (recovery / "step00020000.ckpt").write_bytes(b"current")
            candidate = run / "auto_eval/best_keeper/candidates/step00010000.ckpt"
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(b"old-owned-hardlink")
            metrics = run / "auto_eval/metrics.json"
            metrics.parent.mkdir(parents=True, exist_ok=True)
            metrics.write_text(
                json.dumps({"reports": [report(20_000, 0.8)]}),
                encoding="utf-8",
            )
            args = argparse.Namespace(
                run_dir=run.resolve(),
                checkpoint_dir=None,
                max_kept=3,
                every_n_steps=10_000,
                step_offset=0,
                min_step=20_000,
                poll_seconds=0.01,
                stable_seconds=0.0,
                once=True,
            )

            self.assertEqual(BestKeeper(args).run(), 0)

            self.assertFalse(candidate.exists())
            self.assertTrue(
                (run / "checkpoints/eval_keep/best3/step00020000.ckpt").exists()
            )
            state = json.loads(
                (run / "auto_eval/best_keeper/state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(state["min_step"], 20_000)
            self.assertEqual(
                state["discarded"]["10000"]["reason"],
                "outside_selected_step_range",
            )


if __name__ == "__main__":
    unittest.main()
