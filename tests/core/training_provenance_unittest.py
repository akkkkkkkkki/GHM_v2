from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf

from script.train_minimal import (
    save_experiment_metadata,
    training_code_fingerprint,
)


class TrainingProvenanceTest(unittest.TestCase):
    def test_fingerprint_is_content_deterministic(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "a.py").write_text("first\n", encoding="utf-8")
            (root / "b.py").write_text("second\n", encoding="utf-8")

            first = training_code_fingerprint(
                repo_root=root,
                relative_paths=("a.py", "b.py"),
            )
            second = training_code_fingerprint(
                repo_root=root,
                relative_paths=("a.py", "b.py"),
            )
            self.assertEqual(first, second)

            (root / "b.py").write_text("changed\n", encoding="utf-8")
            changed = training_code_fingerprint(
                repo_root=root,
                relative_paths=("a.py", "b.py"),
            )
            self.assertNotEqual(first["digest"], changed["digest"])
            self.assertEqual(
                [item["path"] for item in changed["files"]],
                ["a.py", "b.py"],
            )

    def test_absolute_or_parent_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with self.assertRaisesRegex(ValueError, "repository-relative"):
                training_code_fingerprint(
                    repo_root=root,
                    relative_paths=("../outside.py",),
                )

    def test_experiment_metadata_records_code_and_config_hashes(self):
        config = OmegaConf.create(
            {
                "model": {"model_cfg": {"test_mode": "reconstruction"}},
                "runtime": {"precision": "bf16-mixed", "devices": 1},
                "train": {"batch_size": 1},
                "data": {"force_no_text": False},
            }
        )
        args = SimpleNamespace(
            run_name="provenance-test",
            exp="test_exp",
            note="test",
            batching_mode="length",
            text_stripped_prob_by_train_source={},
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            save_experiment_metadata(output_dir, config, args, [], [])

            provenance = json.loads(
                (output_dir / "training_provenance.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                provenance["schema"], "gen_hand_training_provenance_v1"
            )
            self.assertEqual(
                provenance["training_code_fingerprint"]["schema"],
                "gen_hand_training_code_v1",
            )
            self.assertTrue(provenance["resolved_config"]["sha256"])
            note = (output_dir / "experiment_note.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("training_code_fingerprint:", note)
            self.assertIn("resolved_config_sha256:", note)


if __name__ == "__main__":
    unittest.main()
