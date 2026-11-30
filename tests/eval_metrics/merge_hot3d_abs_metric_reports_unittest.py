from __future__ import annotations

import unittest
from pathlib import Path

from script.eval_metrics.merge_hot3d_abs_metric_reports import (
    REPORT_MASKS,
    merge_reports,
)


def mask_row(frames: int, value: float, length: int) -> dict[str, object]:
    return {
        "hand_frames": frames,
        "evaluable_hand_frames": frames,
        "segments": 1,
        "segment_lengths": [length],
        "mpjpe_abs_mm": value + 1.0,
        "wrist_l2_mm": value + 2.0,
        "mpjpe_root_relative_mm": value + 3.0,
        "pa_mpjpe_mm": value,
        "c0_w_mpjpe_mm": value + 4.0,
        "c0_wa_mpjpe_mm": value + 5.0,
        "c0_w_se3_mpjpe_mm": value + 6.0,
        "c0_wa_se3_mpjpe_mm": value + 7.0,
        "c0_rte_percent": value + 8.0,
        "aligned_evaluable_hand_frames": frames,
        "rte_evaluable_hand_frames": frames,
        "aligned_segments": 1,
        "rte_segments": 1,
        "transl_l2_mm": value + 9.0,
        "translation_evaluable_hand_frames": frames,
    }


def sequence_row(seq: str, frames: int, value: float) -> dict[str, object]:
    return {
        "seq": seq,
        "sequence_id": f"clip-{seq}",
        "gt_sample_path": f"seq_{seq}.h5",
        "gt_geometry_schema": "synthetic",
        "pose_max_abs_diff_vs_packaged_gt": 0.0,
        "packaged_gt_validation": {
            "hand_frames": frames,
            "mpjpe_root_relative_mm": value,
            "pa_mpjpe_mm": value,
        },
        "masks": {mask: mask_row(frames, value, frames) for mask in REPORT_MASKS},
    }


class MergeMetricReportsTest(unittest.TestCase):
    def test_disjoint_rows_are_frame_weighted_and_keep_segment_lengths(self) -> None:
        reports = [
            {
                "paper_pa_mpjpe_mm": 6.22,
                "motion_metric_protocol": {"test": True},
                "per_sequence": [sequence_row("1", 2, 10.0)],
            },
            {
                "paper_pa_mpjpe_mm": 6.22,
                "motion_metric_protocol": {"test": True},
                "per_sequence": [sequence_row("1", 3, 20.0)],
            },
        ]
        merged = merge_reports(
            reports,
            sources=[Path("first.json"), Path("second.json")],
        )
        row = merged["aggregate"]["anchored_anchor_all"]
        self.assertEqual(row["evaluable_hand_frames"], 5)
        self.assertEqual(row["segments"], 2)
        self.assertEqual(row["segment_length_min"], 2)
        self.assertEqual(row["segment_length_max"], 3)
        self.assertAlmostEqual(row["pa_mpjpe_mm"], 16.0)
        self.assertAlmostEqual(row["c0_w_mpjpe_mm"], 20.0)


if __name__ == "__main__":
    unittest.main()
