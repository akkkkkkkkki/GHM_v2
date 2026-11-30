import tempfile
import unittest
from pathlib import Path

import torch

from script.eval_metrics.run_consistency_infill_common70 import checkpoint_step, config_differences, pair_spec, run_config_path
from script.eval_metrics.summarize_consistency_infill_common70 import LABELS, METRICS, paired_bootstrap


class ConsistencyInfillTests(unittest.TestCase):
    def test_mlp8_pair_uses_distinct_output_and_approved_run(self):
        pairs, steps, output = pair_spec("mlp8_500k")
        self.assertEqual(set(steps.values()), {500000})
        self.assertNotEqual(output, pair_spec("near440k500k")[2])
        self.assertIn("0912_xperience_holoassist_mlp8", str(run_config_path(pairs["with_consistency"], "with_consistency")))
        with self.assertRaises(ValueError):
            run_config_path(pairs["with_consistency"], "without_consistency")

    def test_near_pair_is_explicit_and_preserves_original_output(self):
        _, original_steps, original_output = pair_spec("matched416640")
        pairs, steps, output = pair_spec("near440k500k")
        self.assertEqual(set(original_steps.values()), {416640})
        self.assertEqual(steps, {"with_consistency": 440000, "without_consistency": 500000})
        self.assertNotEqual(output, original_output)
        for label, path in pairs.items():
            self.assertEqual(path.name, f"step{steps[label]:08d}.ckpt")
            self.assertEqual(run_config_path(path, label).name, "resolved_config.yaml")
        with self.assertRaises(ValueError):
            pair_spec("unknown")
        with self.assertRaises(ValueError):
            run_config_path(Path("/tmp/unrelated.ckpt"), "with_consistency")

    def test_checkpoint_step_reads_lightning_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.ckpt"
            torch.save({"epoch": 19, "global_step": 416640, "state_dict": {"w": torch.ones(2)}}, path)
            self.assertEqual(checkpoint_step(path), 416640)

    def test_missing_checkpoint_step_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.ckpt"
            torch.save({"epoch": 19}, path)
            with self.assertRaisesRegex(ValueError, "Missing checkpoint global_step"):
                checkpoint_step(path)

    def test_config_added_defaults_are_distinct_from_changed_fields(self):
        changes = config_differences({"model": {"loss": 1}}, {"model": {"loss": 0, "noise": False}})
        self.assertEqual(changes, [
            {"path": "model.loss", "with_value": 1, "without_value": 0},
            {"path": "model.noise", "with_value": None, "without_value": False, "missing_in": "with"},
        ])

    def test_bootstrap_preserves_gap_weights_and_pair_direction(self):
        rows = []
        for weight, delta in ((1, 1.), (3, 5.)):
            matched = {}
            for label, value in zip(LABELS, (10., 10.+delta)):
                matched[label] = {"primary_anchored": {"valid_gaps": weight, **{m: value for m in METRICS[:3]}}}
            rows.append({"matched": matched})
        result = paired_bootstrap(rows, n=200)
        self.assertEqual(result, paired_bootstrap(rows, n=200))
        for metric in METRICS[:3]:
            self.assertAlmostEqual(result[metric]["without_minus_with_mm"], 4.)
            self.assertEqual(result[metric]["clip_count"], 2)
            self.assertEqual(result[metric]["ci95_mm"], [1., 5.])

    def test_empty_bootstrap(self):
        self.assertEqual(paired_bootstrap([]), {m: None for m in METRICS[:3]})


if __name__ == "__main__":
    unittest.main()
