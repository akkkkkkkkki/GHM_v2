from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from script.compare_c0_rollout_mode_metrics import (
    build_markdown,
    load_rows,
)
from script.compose_labeled_videos import compose_labeled_videos, parse_input


def metric_report(mp_jpe: float, pa_auc: float, *, seqs: list[str] | None = None) -> dict:
    aggregate = {
        "valid_hand_frames": 12,
        "mpvpe_abs_mm": mp_jpe + 2,
        "mpvpe_root_relative_mm": mp_jpe + 1,
        "mpjpe_abs_mm": mp_jpe,
        "mpjpe_root_relative_mm": mp_jpe - 1,
        "pa_mpjpe_mm": mp_jpe - 2,
        "w_mpjpe_mm": mp_jpe + 3,
        "wa_mpjpe_mm": mp_jpe + 4,
        "cam_rte_percent": mp_jpe / 10,
        "cam_accel_error_mps2": mp_jpe / 20,
        "pa_joint_auc_0_50": pa_auc,
        "direct_transl_l2_mm": mp_jpe + 5,
        "rollout_transl_l2_mm": mp_jpe + 6,
        "direct_global_orient_geodesic_deg": mp_jpe / 4,
        "rollout_global_orient_geodesic_deg": mp_jpe / 3,
    }
    return {
        "aggregate": aggregate,
        "seqs": seqs or ["10", "20"],
        "dataset": "hot3d",
        "bbox_protocol": "gt_reference",
        "translation_anchor_source": "pred",
        "require_valid_first_frame": True,
        "c0_rollout_schema_version": 8,
    }


class ModeMetricComparisonTest(unittest.TestCase):
    def test_comparison_bolds_lower_errors_and_higher_auc(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            regression = root / "regression.json"
            ddim1 = root / "ddim1.json"
            regression.write_text(json.dumps(metric_report(10.0, 0.7)))
            ddim1.write_text(json.dumps(metric_report(8.0, 0.8)))

            rows = load_rows((("Regression", regression), ("DDIM-1", ddim1)))
            identity = rows[0].pop("identity")
            rows[1].pop("identity")
            markdown = build_markdown(
                {
                    "checkpoint": "model.ckpt",
                    "identity": identity,
                    "rows": rows,
                }
            )

            ddim_row = next(line for line in markdown.splitlines() if line.startswith("| DDIM-1 |"))
            self.assertIn("**8.000**", ddim_row)
            self.assertIn("**0.800**", ddim_row)

    def test_comparison_rejects_different_sequence_sets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.json"
            second = root / "second.json"
            first.write_text(json.dumps(metric_report(10.0, 0.7, seqs=["1"])))
            second.write_text(json.dumps(metric_report(9.0, 0.8, seqs=["2"])))
            with self.assertRaisesRegex(ValueError, "Non-comparable"):
                load_rows((("Regression", first), ("DDIM-1", second)))


class LabeledVideoComparisonTest(unittest.TestCase):
    def test_parse_input_preserves_label_and_path(self) -> None:
        label, path = parse_input("DDIM-2=/tmp/video.mp4")
        self.assertEqual(label, "DDIM-2")
        self.assertEqual(path, Path("/tmp/video.mp4"))

    def test_compose_four_aligned_videos(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = []
            for index, label in enumerate(("Regression", "DDIM-1", "DDIM-2", "DDIM-5")):
                path = root / f"input_{index}.mp4"
                writer = cv2.VideoWriter(
                    str(path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    10.0,
                    (32, 24),
                )
                self.assertTrue(writer.isOpened())
                for frame_index in range(3):
                    frame = np.full(
                        (24, 32, 3),
                        (index * 40 + frame_index * 5) % 255,
                        dtype=np.uint8,
                    )
                    writer.write(frame)
                writer.release()
                inputs.append((label, path))

            output = root / "comparison.mp4"
            manifest = compose_labeled_videos(inputs, output, panel_height=24)

            self.assertTrue(output.is_file())
            self.assertTrue((root / "comparison_frame0.png").is_file())
            self.assertEqual(manifest["layout"], "1x4")
            self.assertEqual(manifest["frames"], 3)


if __name__ == "__main__":
    unittest.main()
