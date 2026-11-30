from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from script.eval_metrics.hot3d_c0_rollout import (
    c0_mode_markdown,
    clean_c0_report,
    discover_sequences,
    parse_modes,
)


class Hot3dC0RolloutTest(unittest.TestCase):
    def test_parse_modes_normalizes_and_preserves_order(self) -> None:
        self.assertEqual(
            parse_modes("reg,DDIM-1 ddim2,ddim5"),
            ["regression", "ddim1", "ddim2", "ddim5"],
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_modes("regression,direct")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            parse_modes("ddim0")

    def test_discover_sequences_is_numeric_and_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            test_root = root / "test"
            test_root.mkdir()
            for seq in (10, 2, 1):
                (test_root / f"seq_{seq}.h5").touch()
            self.assertEqual(discover_sequences(root), ["1", "2", "10"])
            self.assertEqual(discover_sequences(root, ["seq_10,2"]), ["10", "2"])

    def test_clean_report_and_markdown_exclude_direct_metrics(self) -> None:
        raw = {
            "dataset": "hot3d",
            "bbox_protocol": "gt_reference",
            "translation_anchor_source": "pred",
            "require_valid_first_frame": True,
            "c0_rollout_schema_version": 8,
            "coordinate_frame": "moving_raw_camera_c_t",
            "rollout_coordinate_frame": "c0",
            "num_seqs": 1,
            "seqs": ["90"],
            "aggregate": {
                "valid_hand_frames": 20,
                "w_mpjpe_mm": 12.0,
                "rollout_transl_l2_mm": 3.0,
                "direct_transl_l2_mm": 999.0,
            },
            "per_seq": [
                {
                    "seq": "90",
                    "valid_hand_frames": 20,
                    "w_mpjpe_mm": 12.0,
                    "rollout_transl_l2_mm": 3.0,
                    "direct_transl_l2_mm": 999.0,
                }
            ],
        }
        report = clean_c0_report(raw, "regression", Path("model.ckpt"))
        self.assertNotIn("direct_transl_l2_mm", report["aggregate"])
        self.assertNotIn("direct_transl_l2_mm", report["per_sequence"][0]["metrics"])
        markdown = c0_mode_markdown(report)
        self.assertIn("C0 rollout", markdown)
        self.assertNotIn("Direct transl", markdown)
        self.assertNotIn("999", markdown)


if __name__ == "__main__":
    unittest.main()
