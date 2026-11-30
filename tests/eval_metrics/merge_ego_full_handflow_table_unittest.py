from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

from script.eval_metrics.merge_ego_full_handflow_table import (
    DATASET_LABELS,
    display_method,
    handflow_rows,
    ranked_cells,
)


class MergeEgoFullHandflowTableTest(unittest.TestCase):
    def test_arctic_label_is_frozen(self) -> None:
        self.assertEqual(DATASET_LABELS[("arctic", "test")], "ARCTIC/test")

    def test_display_method_prefers_explicit_label(self) -> None:
        self.assertEqual(
            display_method({"method": "Ours-Detector", "display_method": "Ours"}),
            "Ours",
        )

    def test_ranked_cells_marks_best_and_second(self) -> None:
        rows = [
            {"mpjpe_abs_mm": 20.0},
            {"mpjpe_abs_mm": 10.0},
            {"mpjpe_abs_mm": 15.0},
        ]
        cells = ranked_cells(rows, "mpjpe_abs_mm", higher=False)
        self.assertEqual(cells[1], "**10.00**")
        self.assertEqual(cells[2], "<u>15.00</u>")

    def test_handflow_world_metrics_use_gt_extrinsics_c0(self) -> None:
        camera_scope = {
            "mpvpe_abs_mm": 11.0,
            "mpvpe_root_relative_mm": 6.0,
            "mpjpe_mm": 10.0,
            "root_relative_mpjpe_mm": 5.0,
            "pa_mpjpe_mm": 3.0,
            "rte_percent": 2.0,
            "accel_error_mps2": 1.0,
            "pa_auc_0_50": 0.9,
            "valid_frames": 7,
        }
        payload = {
            "dataset": "arctic",
            "split": "test",
            "completed_clips": 37,
            "expected_clips": 37,
            "missing_clips": [],
            "metrics": {
                "camera_shared_detector": {
                    scope: camera_scope for scope in ("both", "left", "right")
                },
                "c0_shared_detector": {
                    scope: {"w_mpjpe_mm": 30.0, "wa_mpjpe_mm": 20.0}
                    for scope in ("both", "left", "right")
                },
                "world_vipe_shared_detector": {
                    scope: {"w_mpjpe_mm": 300.0, "wa_mpjpe_mm": 200.0}
                    for scope in ("both", "left", "right")
                },
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            aggregate = Path(directory) / "aggregate.json"
            aggregate.write_text(json.dumps(payload), encoding="utf-8")
            rows, _ = handflow_rows(aggregate)
        self.assertEqual(rows[0]["w_mpjpe_mm"], 30.0)
        self.assertEqual(rows[0]["wa_mpjpe_mm"], 20.0)
        self.assertEqual(rows[0]["mpvpe_abs_mm"], 11.0)
        self.assertEqual(rows[0]["mpvpe_root_relative_mm"], 6.0)


if __name__ == "__main__":
    unittest.main()
