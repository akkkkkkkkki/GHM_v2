from __future__ import annotations

import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from script.eval_metrics import build_hot3d_infill_common_manifest
from script.eval_metrics import make_hot3d_c0_infill_comparison


def write_prediction(
    run_root: Path,
    prediction_name: str,
    seq: str,
    joints: torch.Tensor,
) -> None:
    path = (
        run_root
        / "hot3d/test"
        / f"seq_{seq}"
        / "predictions"
        / prediction_name
        / "predict_output.pt"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"pred_joints_w": joints}, path)


class CommonManifestTest(unittest.TestCase):
    def test_keeps_only_complete_gaps_for_both_methods(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            output = root / "common.json"
            rows = [
                {
                    "seq": "1",
                    "length": 10,
                    "segments": [
                        {
                            "start": 1,
                            "end_exclusive": 3,
                            "side_index": 0,
                            "bin": "short_1_15",
                        },
                        {
                            "start": 4,
                            "end_exclusive": 8,
                            "side_index": 1,
                            "bin": "medium_16_30",
                        },
                    ],
                },
                {
                    "seq": "2",
                    "length": 10,
                    "segments": [
                        {
                            "start": 2,
                            "end_exclusive": 5,
                            "side_index": 0,
                            "bin": "short_1_15",
                        }
                    ],
                },
            ]
            source.write_text(
                json.dumps({"protocol": {}, "sequences": rows}), encoding="utf-8"
            )
            ours = torch.zeros(10, 2, 21, 3)
            hawor = ours.clone()
            hawor[4:8, 1] = float("nan")
            write_prediction(root / "ours", "ours", "1", ours)
            write_prediction(root / "ours", "ours", "2", ours)
            write_prediction(root / "hawor", "hawor", "1", hawor)

            argv = [
                "build",
                "--source",
                str(source),
                "--ours-run",
                str(root / "ours"),
                "--ours-prediction-name",
                "ours",
                "--hawor-run",
                str(root / "hawor"),
                "--hawor-prediction-name",
                "hawor",
                "--out-json",
                str(output),
            ]
            with mock.patch("sys.argv", argv), contextlib.redirect_stdout(None):
                build_hot3d_infill_common_manifest.main()

            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["sequence_count"], 1)
            self.assertEqual(payload["selected_segments"], 1)
            self.assertEqual(payload["selected_frames"], 2)
            self.assertEqual(payload["sequences"][0]["seq"], "1")
            self.assertEqual(payload["skip_reasons"]["nonfinite_hawor_gap"], 1)
            self.assertEqual(
                payload["skip_reasons"]["missing_hawor_sequence_prediction"], 1
            )

    def test_filters_to_requested_hand_before_coverage_checks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            output = root / "common.json"
            source.write_text(
                json.dumps(
                    {
                        "protocol": {},
                        "sequences": [
                            {
                                "seq": "1",
                                "length": 8,
                                "segments": [
                                    {
                                        "start": 1,
                                        "end_exclusive": 3,
                                        "side_index": 0,
                                        "bin": "short_1_15",
                                    },
                                    {
                                        "start": 4,
                                        "end_exclusive": 7,
                                        "side_index": 1,
                                        "bin": "short_1_15",
                                    },
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ours = torch.zeros(8, 2, 21, 3)
            hawor = ours.clone()
            hawor[1:3, 0] = float("nan")
            write_prediction(root / "ours", "ours", "1", ours)
            write_prediction(root / "hawor", "hawor", "1", hawor)
            argv = [
                "build",
                "--source",
                str(source),
                "--ours-run",
                str(root / "ours"),
                "--ours-prediction-name",
                "ours",
                "--hawor-run",
                str(root / "hawor"),
                "--hawor-prediction-name",
                "hawor",
                "--hand",
                "right",
                "--out-json",
                str(output),
            ]
            with mock.patch("sys.argv", argv), contextlib.redirect_stdout(None):
                build_hot3d_infill_common_manifest.main()

            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["protocol"]["hand"], "right")
            self.assertEqual(payload["selected_segments"], 1)
            self.assertEqual(payload["selected_frames"], 3)
            self.assertEqual(
                payload["sequences"][0]["segments"][0]["side_index"], 1
            )
            self.assertEqual(payload["hand_filter"]["excluded_segments"], 1)
            self.assertEqual(payload["hand_filter"]["excluded_frames"], 2)
            self.assertEqual(payload["skip_reasons"], {})


class ComparisonReportTest(unittest.TestCase):
    def test_writes_same_frame_two_method_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            ours = root / "ours.json"
            hawor = root / "hawor.json"
            output_json = root / "comparison.json"
            output_md = root / "comparison.md"
            manifest.write_text(
                json.dumps(
                    {
                        "source": "attempted.json",
                        "sequence_count": 1,
                        "selected_segments": 1,
                        "selected_frames": 2,
                        "skip_reasons": {"nonfinite_hawor_gap": 1},
                    }
                ),
                encoding="utf-8",
            )
            aggregate = {}
            for _, key, _ in make_hot3d_c0_infill_comparison.REPORT_ROWS:
                aggregate[key] = {
                    "hand_frames": 2,
                    "evaluable_hand_frames": 2,
                    "rte_evaluable_hand_frames": 2,
                    "mpjpe_abs_mm": 5.0,
                    "pa_mpjpe_mm": 1.0,
                    "c0_w_mpjpe_mm": 4.0,
                    "c0_wa_mpjpe_mm": 3.0,
                    "c0_w_se3_mpjpe_mm": 4.5,
                    "c0_wa_se3_mpjpe_mm": 3.5,
                    "c0_rte_percent": 2.0,
                }
            report = {
                "gt_h5_root": "same-gt",
                "motion_metric_protocol": {},
                "aggregate": aggregate,
            }
            ours.write_text(json.dumps(report), encoding="utf-8")
            hawor.write_text(json.dumps(report), encoding="utf-8")
            argv = [
                "compare",
                "--manifest",
                str(manifest),
                "--ours",
                str(ours),
                "--hawor",
                str(hawor),
                "--ours-checkpoint",
                "ours.ckpt",
                "--hawor-checkpoint",
                "hawor.ckpt",
                "--hawor-infiller-weight",
                "infiller.pt",
                "--out-json",
                str(output_json),
                "--out-md",
                str(output_md),
            ]
            with mock.patch("sys.argv", argv), contextlib.redirect_stdout(None):
                make_hot3d_c0_infill_comparison.main()

            payload = json.loads(output_json.read_text(encoding="utf-8"))
            ours_row = payload["methods"]["Ours C0 rollout (no post)"]["anchored_le60"]
            hawor_row = payload["methods"]["HaWoR official infiller"]["anchored_le60"]
            self.assertEqual(ours_row["evaluable_hand_frames"], 2)
            self.assertEqual(hawor_row["evaluable_hand_frames"], 2)
            markdown = output_md.read_text(encoding="utf-8")
            self.assertIn("Ours C0 rollout (no post)", markdown)
            self.assertIn("HaWoR official infiller", markdown)
            self.assertIn("By temporal-anchor availability", markdown)
            self.assertIn("Left-only", markdown)
            self.assertIn("C0-W-SE3-MPJPE", markdown)
            self.assertIn("C0-WA-SE3-MPJPE", markdown)
            self.assertIn("nonfinite_hawor_gap=1", markdown)


if __name__ == "__main__":
    unittest.main()
