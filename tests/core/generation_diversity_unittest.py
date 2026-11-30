"""Small CPU-only checks for K-sample statistics and manifest integrity."""
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hand_eval.generation.metrics import diversity_metrics, evaluate_condition, EvaluationConfig
from hand_eval.tests.generation_metrics_unittest import make_sequence
from script.run_generation_diversity import (
    TASKS, LATENT, build_entries, genhand_artifact, matched_inputs, parse_args, validate_entries, pin_checkpoint,
)
from script.summarize_generation_diversity import condition_rows, aggregate, main as summary_main
from script.run_mdm_300k_diversity import prepare_entries, METHOD as MDM_METHOD


class DiversityTest(unittest.TestCase):
    def test_checkpoint_override_changes_label_and_output_directory(self):
        default = parse_args([])
        old = parse_args(["--checkpoint", str(default.checkpoint.with_name("step00350000.ckpt"))])
        self.assertEqual(default.step, 470000)
        self.assertIn("step00470000", str(default.output_dir))
        self.assertNotEqual(default.output_dir, old.output_dir)
        template = {"prediction_path": "/base/holoassist/val/old_run__step00350000/seq_0/.work/generation_wrist/predict_output.pt"}
        path = genhand_artifact(default, template, "ours_wrist_cfg1_ddim5", 0)
        self.assertIn("__step00470000/", str(path))
        self.assertNotIn("step00350000", str(path))

    def test_pin_survives_source_pruning_and_rejects_different_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, pinned = root / "source.ckpt", root / "pins/step00470000.ckpt"
            source.write_bytes(b"test checkpoint")
            pin_checkpoint(source, pinned)
            self.assertEqual(source.stat().st_ino, pinned.stat().st_ino)
            source.unlink()  # Simulate the keeper removing its own checkpoint link.
            pin_checkpoint(source, pinned)
            self.assertEqual(pinned.read_bytes(), b"test checkpoint")
            source.write_bytes(b"different checkpoint")
            with self.assertRaisesRegex(ValueError, "differs"):
                pin_checkpoint(source, pinned)

    def test_all_ten_pairs_and_mm_translation(self):
        rollouts = [make_sequence(rollout=f"seed_{s}", wrist_x=np.linspace(0, .08, 9) + .01*s) for s in range(5)]
        result = diversity_metrics(rollouts, target_frames=30, hand_indices=(1,))
        # Five offsets 0,10,20,30,40 mm: sum of ten pair distances = 200 mm.
        self.assertEqual(result["pair_count"], 10)
        self.assertAlmostEqual(result["trajectory_mean_mm"]["mean"], 20)
        self.assertAlmostEqual(result["pose_root_relative_mean_mm"]["mean"], 0)
        collapsed = diversity_metrics([make_sequence(rollout=str(s)) for s in range(5)], target_frames=30)
        self.assertEqual(collapsed["pair_count"], 10)
        self.assertAlmostEqual(collapsed["joint_global_mean_mm"]["mean"], 0)

    def test_best_metric_is_not_dtw_selected_and_diversity_keeps_every_sample(self):
        gt = make_sequence(method="ground_truth", right_only=True)
        rollouts = [make_sequence(rollout=f"seed_{s}", right_only=True,
                                 wrist_x=np.linspace(0, .08, 9) + .01*s) for s in range(5)]
        # Seed 0 has perfect wrist trajectory but a poor articulated hand.
        rollouts[0].joints_m[:, 1, 1:, 2] += .1
        condition = evaluate_condition(rollouts, gt, EvaluationConfig(best_of=5, resample_frames=12, aggregate_hands="right"))
        records = [{"condition_id": "seq_0", "source_video_group": "video", "genhand_source_split": "val", "genhand_train_video_overlap": False}]
        rows = condition_rows({"conditions": [condition]}, records, list(range(5)))
        row = rows[0]
        self.assertEqual(row["dtw_selected_rollout"], "seed_0")
        self.assertEqual(row["mpjpe_mm_oracle_rollout"], "seed_1")
        self.assertGreater(row["mpjpe_mm_at_dtw_best"], row["mpjpe_mm_oracle_min_k"])
        self.assertAlmostEqual(row["diversity_trajectory_mean_mm"], 20)
        self.assertEqual(row["pair_count"], 10)
        self.assertEqual(aggregate(rows)["ours_val"]["method"]["condition_count"], 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_path, selection_path = root / "report.json", root / "selection.json"
            report_path.write_text(json.dumps({"conditions": [condition]}))
            selection_path.write_text(json.dumps({"records": records}))
            with patch("sys.argv", ["summary", "--report", str(report_path), "--selection", str(selection_path), "--output-dir", str(root)]), contextlib.redirect_stdout(io.StringIO()):
                summary_main()
            self.assertIn("Oracle min K", (root / "summary.md").read_text())
            self.assertIn("Contact-aligned GO mean K", (root / "summary.md").read_text())
            self.assertAlmostEqual(row["contact_aligned_go_deg_at_dtw_best"], condition["best_rollout"]["closest_object_global_orient"]["aggregate"]["mean_deg"])
            self.assertIn("mpjpe_mm_oracle_rollout", (root / "diversity_bestof_per_condition.csv").read_text())
            self.assertEqual(json.loads((root / "diversity_bestof.json").read_text())["summary"]["all"]["method"]["condition_count"], 1)
        # An undefined sample must not quietly turn mean/best-of-5 into best-of-4.
        broken = copy.deepcopy(condition)
        broken["rollouts"][4]["pose"]["aggregate"]["mpjpe_mm"] = None
        invalid = condition_rows({"conditions": [broken]}, records, list(range(5)))[0]
        self.assertEqual(invalid["mpjpe_mm_valid_k"], 4)
        self.assertIsNone(invalid["mpjpe_mm_oracle_min_k"])
        broken["rollouts"].pop()
        with self.assertRaisesRegex(ValueError, "Missing/duplicate seeds"):
            condition_rows({"conditions": [broken]}, records, list(range(5)))
        enriched = copy.deepcopy(condition)
        self.assertIsNone(row['contact_aligned_go_deg_mean_k'])
        for rollout, value in zip(enriched['rollouts'], [10, 20, 30, 40, 50]):
            rollout['closest_object_global_orient'] = {'aggregate': {'mean_deg': value}}
        go_row = condition_rows({'conditions': [enriched]}, records, list(range(5)))[0]
        self.assertEqual(go_row['contact_aligned_go_deg_mean_k'], 30)
        self.assertEqual(go_row['contact_aligned_go_valid_k'], 5)
        enriched['rollouts'][0]['closest_object_global_orient']['aggregate']['mean_deg'] = None
        self.assertIsNone(condition_rows({'conditions': [enriched]}, records, list(range(5)))[0]['contact_aligned_go_deg_mean_k'])

    def test_missing_seed_and_aliased_files_are_rejected(self):
        entries = [{"method": m, "condition_id": "seq_0", "rollout_id": f"seed_{s}",
                    "prediction_path": f"/{m}/seed_{s}.npz"} for m in [*TASKS, LATENT] for s in range(5)]
        validate_entries(entries, ["seq_0"], list(range(5)))
        with self.assertRaises(ValueError):
            validate_entries(entries[:-1], ["seq_0"], list(range(5)))
        entries[1]["prediction_path"] = entries[0]["prediction_path"]
        with self.assertRaisesRegex(ValueError, "same prediction"):
            validate_entries(entries, ["seq_0"], list(range(5)))

    def test_real_manifest_plan_preserves_all_59_and_both_tasks(self):
        # Only tiny JSON files and path checks, no model/data decoding.
        args = parse_args(["--dry-run"])
        templates, records = matched_inputs(json.loads(args.base_manifest.read_text()), json.loads(args.selection.read_text()))
        self.assertEqual(len(records), 59)
        entry = templates["genhand_pt", records[0]["condition_id"]]
        wrist = genhand_artifact(args, entry, "ours_wrist_cfg1_ddim5", 0)
        free = genhand_artifact(args, entry, "ours_no_wrist_cfg1_ddim5", 1)
        self.assertIn("/seed_0/", str(wrist))
        self.assertIn("/.work/generation_wrist/", str(wrist))
        self.assertIn("/.work/generation/", str(free))
        # Build all 885 entries with artifact checks mocked, retaining real metadata mapping.
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "stat") as stat, patch("script.run_generation_diversity.metadata_matches", return_value=True):
            stat.return_value.st_size = 1
            entries = build_entries(args, templates, records)
        self.assertEqual(len(entries), 885)
        original = copy.deepcopy(entries)
        mdm = prepare_entries(entries, records, Path('/mdm_new'))
        self.assertEqual(entries, original)
        self.assertEqual(len(mdm), 295)
        self.assertEqual({e['rollout_id'] for e in mdm}, {f'seed_{s}' for s in range(5)})
        self.assertEqual(len({e['prediction_path'] for e in mdm}), 295)
        for entry in mdm:
            source = templates['genhand_pt', entry['condition_id']]
            self.assertEqual(entry['method'], MDM_METHOD)
            self.assertEqual(entry['adapter'], 'mdm_pt')
            self.assertEqual(entry['gt_h5'], source['gt_h5'])
            self.assertEqual(entry['options']['source_video_group'], source['options']['source_video_group'])
        with self.assertRaises(ValueError):
            prepare_entries(entries[:-1], records, Path('/mdm_new'))
        for entry in entries:
            if entry["method"] == LATENT:
                self.assertTrue(entry["options"]["use_predicted_camera_rotation"])
                self.assertEqual(Path(entry["options"]["metadata_path"]).parent, Path(entry["prediction_path"]).parent)


if __name__ == "__main__":
    unittest.main()
