from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.eval_metrics.eval_hot3d_common70 import (
    CommonClip,
    OURS_NATIVE_C0_ALL_GT_METHOD,
    OURS_NATIVE_C0_SCHEMA,
    OURS_NATIVE_C0_SHARED_METHOD,
    add_handflow_comparison,
    aggregate_rows,
    build_shared_eval_command,
    default_run_tag,
    render_common70_joint_comparison_section,
    discover_common_clips,
    render_markdown,
    summarize_ours_reports,
    update_shared_detector_markdown_with_native_c0,
)


def metric_row(value: float, valid: int) -> dict[str, float | int]:
    row = {
        "mpvpe_abs_mm": value,
        "mpvpe_root_relative_mm": value,
        "mpjpe_abs_mm": value,
        "mpjpe_root_relative_mm": value,
        "pa_mpjpe_mm": value,
        "w_mpjpe_mm": value,
        "wa_mpjpe_mm": value,
        "cam_accel_error_mps2": value,
        "cam_rte_percent": value,
        "pa_joint_auc_0_50": value / 100.0,
        "valid_hand_frames": valid,
        "valid_accel_triplets": valid - 2,
        "valid_rte_frames": valid,
        "w_valid_hand_frames": valid,
        "wa_valid_hand_frames": valid,
    }
    for coordinate in ("camera", "c0", "native_world"):
        row.update(
            {
                f"{coordinate}_mpjpe_abs_mm": value,
                f"{coordinate}_mpjpe_root_relative_mm": value,
                f"{coordinate}_pa_mpjpe_mm": value,
                f"{coordinate}_w_mpjpe_mm": value,
                f"{coordinate}_wa_mpjpe_mm": value,
                f"{coordinate}_accel_error_mps2": value,
                f"{coordinate}_rte_percent": value,
                f"{coordinate}_pa_joint_auc_0_50": value / 100.0,
                f"{coordinate}_valid_accel_triplets": valid - 2,
                f"{coordinate}_valid_rte_frames": valid,
                f"{coordinate}_w_valid_hand_frames": valid,
                f"{coordinate}_wa_valid_hand_frames": valid,
            }
        )
    return row


def coordinate_scope(value: float) -> dict[str, dict[str, float | int]]:
    return {
        coordinate: {
            "mpjpe_mm": value,
            "root_relative_mpjpe_mm": value,
            "pa_mpjpe_mm": value,
            "w_mpjpe_mm": value,
            "wa_mpjpe_mm": value,
            "accel_error_mps2": value,
            "rte_percent": value,
            "pa_auc_0_50": value / 100.0,
            "valid_hand_frames": 10,
            "valid_accel_triplets": 8,
            "valid_rte_frames": 10,
            "w_valid_hand_frames": 10,
            "wa_valid_hand_frames": 10,
        }
        for coordinate in ("camera", "c0", "native_world")
    }


class Common70SelectionTest(unittest.TestCase):
    def test_discovers_numeric_sequence_order_and_valid_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            split = root / "hot3d/test"
            split.mkdir(parents=True)
            for seq, recording, valid in (
                (10, "P0001_a", [[1, 0], [1, 1]]),
                (2, "P0001_a", [[0, 1], [1, 1]]),
                (7, "P9999_other", [[1, 1], [1, 1]]),
            ):
                with h5py.File(split / f"seq_{seq}.h5", "w") as handle:
                    handle.attrs["length"] = 2
                    meta = handle.create_group("meta")
                    meta.attrs["hot3d_sequence_id"] = recording
                    mask = handle.create_group("mask")
                    mask.create_dataset("hand_valid_mask", data=np.asarray(valid, bool))

            clips = discover_common_clips(
                root,
                expected_recording_counts={"P0001_a": 2},
                expected_frames_per_clip=2,
            )

            self.assertEqual([clip.seq for clip in clips], ["2", "10"])
            self.assertEqual(
                [(clip.gt_valid_left, clip.gt_valid_right) for clip in clips],
                [(1, 2), (2, 1)],
            )


class NativeC0MarkdownTest(unittest.TestCase):
    def test_injects_and_replaces_native_c0_section(self) -> None:
        native_report = {
            "shared_yolo": {
                "aggregate": {
                    "valid_hand_frames": 8,
                    "w_mpjpe_mm": 12.5,
                    "wa_mpjpe_mm": 7.5,
                },
                "per_seq": [
                    {
                        "per_hand": {
                            "left": {
                                "valid_hand_frames": 3,
                                "w_valid_hand_frames": 3,
                                "wa_valid_hand_frames": 3,
                                "w_mpjpe_mm": 10.0,
                                "wa_mpjpe_mm": 6.0,
                            },
                            "right": {
                                "valid_hand_frames": 5,
                                "w_valid_hand_frames": 5,
                                "wa_valid_hand_frames": 5,
                                "w_mpjpe_mm": 14.0,
                                "wa_mpjpe_mm": 8.0,
                            },
                        }
                    }
                ],
            },
            "all_gt_valid": {
                "aggregate": {
                    "valid_hand_frames": 10,
                    "w_mpjpe_mm": 15.0,
                    "wa_mpjpe_mm": 9.0,
                },
                "per_seq": [],
            },
        }
        with tempfile.TemporaryDirectory() as tempdir:
            table_path = Path(tempdir) / "table.md"
            table_path.write_text(
                "# Shared detector\n\n## Source Files\n\n- old\n",
                encoding="utf-8",
            )
            source_path = Path(tempdir) / "native.json"

            self.assertTrue(
                update_shared_detector_markdown_with_native_c0(
                    table_path,
                    native_report,
                    source_path,
                )
            )
            first = table_path.read_text(encoding="utf-8")
            self.assertIn("Native C0 head — direct model output", first)
            self.assertIn(
                "| Shared HaWoR-YOLO mask | both | 8 | 12.5000 | 7.5000 |",
                first,
            )
            self.assertLess(
                first.index("Native C0 head"), first.index("Source Files")
            )
            self.assertFalse(
                update_shared_detector_markdown_with_native_c0(
                    table_path,
                    native_report,
                    source_path,
                )
            )
            second = table_path.read_text(encoding="utf-8")
            self.assertEqual(second.count("Native C0 head"), 1)
            self.assertEqual(first, second)


class Common70CommandTest(unittest.TestCase):
    def test_default_tag_separates_nested_recovery_checkpoints_by_run(self) -> None:
        first = Path(
            "/tmp/outputs/runs/train_a/checkpoints/recovery/step00080000.ckpt"
        )
        second = Path(
            "/tmp/outputs/runs/train_b/checkpoints/recovery/step00080000.ckpt"
        )

        self.assertEqual(
            default_run_tag(first),
            "train_a__step00080000__hot3d_common70",
        )
        self.assertEqual(
            default_run_tag(second),
            "train_b__step00080000__hot3d_common70",
        )
        self.assertNotEqual(default_run_tag(first), default_run_tag(second))

    def test_default_tag_keeps_standard_checkpoint_layout(self) -> None:
        checkpoint = Path(
            "/tmp/outputs/runs/train_a/checkpoints/epoch09-val_loss_total1.2.ckpt"
        )
        self.assertEqual(
            default_run_tag(checkpoint),
            "train_a__epoch09__hot3d_common70",
        )

    def test_passes_fixed_sequences_and_disables_external_baselines(self) -> None:
        args = argparse.Namespace(
            ckpt=Path("/tmp/model.ckpt"),
            seed=3,
            hot3d_root=Path("/tmp/packages"),
            hamer_gt_rescale_factor=4.0 / 3.0,
            device="cuda",
            gpu_ids="0,1",
            output_root=Path("/tmp/out"),
            ours_inference_mode="regression",
            diffusion_steps=None,
            max_gpu_workers=None,
            ours_disable_f_imgseq=True,
            ours_disable_scene=True,
            force_frontend=False,
            force_predictions=False,
            force_metrics=False,
            metrics_only=False,
            dry_run=False,
        )
        clips = [
            CommonClip("2", Path("/tmp/seq_2.h5"), "P1", 150, 100, 90),
            CommonClip("10", Path("/tmp/seq_10.h5"), "P1", 150, 80, 70),
        ]

        command = build_shared_eval_command(args, clips, "fixed")

        seqs = [
            command[index + 1]
            for index, value in enumerate(command)
            if value == "--seq"
        ]
        self.assertEqual(seqs, ["2", "10"])
        self.assertIn("--skip-baselines", command)
        self.assertIn("--ours-disable-f-imgseq", command)
        self.assertIn("--ours-disable-scene", command)
        self.assertEqual(command[command.index("--datasets") + 1], "hot3d:test")


class Common70SummaryTest(unittest.TestCase):
    def test_writes_both_and_weighted_per_hand_metrics(self) -> None:
        left_a, right_a = metric_row(10.0, 10), metric_row(20.0, 20)
        left_b, right_b = metric_row(30.0, 30), metric_row(40.0, 40)
        all_rows = [left_a, right_a, left_b, right_b]
        detector_report = {
            "method": "Ours-Detector",
            "seqs": ["2", "10"],
            "aggregate": aggregate_rows(all_rows),
            "per_seq": [
                {"seq": "2", "per_hand": {"left": left_a, "right": right_a}},
                {"seq": "10", "per_hand": {"left": left_b, "right": right_b}},
            ],
        }
        all_gt_report = {
            **detector_report,
            "method": "Ours-Infill-OracleBBox",
        }
        clips = [
            CommonClip("2", Path("seq_2.h5"), "P1", 150, 20, 30),
            CommonClip("10", Path("seq_10.h5"), "P1", 150, 30, 50),
        ]

        summary = summarize_ours_reports(
            detector_report,
            all_gt_report,
            clips,
            Path("model.ckpt"),
            Path("detector.json"),
            Path("all_gt.json"),
        )

        self.assertEqual(
            set(summary["metrics"]), {"all_gt_oracle_bbox", "detected_only"}
        )
        primary = summary["metrics"]["all_gt_oracle_bbox"]
        self.assertEqual(set(primary), {"both", "left", "right"})
        self.assertAlmostEqual(primary["left"]["mpjpe_mm"], 25.0)
        self.assertAlmostEqual(primary["right"]["mpjpe_mm"], 100.0 / 3.0)
        self.assertAlmostEqual(primary["left"]["detection_recall"], 0.8)
        self.assertEqual(summary["selection"]["completed_clips"], 2)

    def test_adds_handflow_both_left_right_comparison(self) -> None:
        summary = {
            "schema": "ours_hot3d_common70_v2",
            "checkpoint": "model.ckpt",
            "selection": {"sha256": "same"},
            "metrics": {
                "all_gt_oracle_bbox": {
                    scope: {
                        "gt_valid_hand_frames": 10 if scope == "both" else 5,
                        "valid_hand_frames": 10,
                        "mpjpe_mm": 20.0,
                        "pa_mpjpe_mm": 5.0,
                        "accel_error_mps2": 3.0,
                        "rte_percent": 2.0,
                        "detection_recall": 0.8,
                        "w_mpjpe_mm": 30.0,
                        "wa_mpjpe_mm": 10.0,
                        "coordinates": coordinate_scope(20.0),
                    }
                    for scope in ("both", "left", "right")
                },
                "detected_only": {
                    scope: {
                        "gt_valid_hand_frames": 10 if scope == "both" else 5,
                        "valid_hand_frames": 8 if scope == "both" else 4,
                        "mpjpe_mm": 15.0,
                        "pa_mpjpe_mm": 4.0,
                        "accel_error_mps2": 2.0,
                        "rte_percent": 1.0,
                        "detection_recall": 0.8,
                        "w_mpjpe_mm": 25.0,
                        "wa_mpjpe_mm": 8.0,
                        "coordinates": coordinate_scope(15.0),
                    }
                    for scope in ("both", "left", "right")
                },
            },
        }
        handflow_scope = {
            "valid_frames": 10,
            "mpjpe_mm": 22.0,
            "pa_mpjpe_mm": 6.0,
            "accel_error_mps2": 4.0,
            "rte_percent": 3.0,
            "detection_recall": 0.9,
            "w_mpjpe_mm": 40.0,
            "wa_mpjpe_mm": 12.0,
        }
        handflow = {
            "schema": "handflow_hot3d_common70_aggregate_v1",
            "expected_clips": 70,
            "completed_clips": 70,
            "missing_clips": [],
            "selection_sha256": "same",
            "metrics": {
                "camera": {
                    scope: dict(handflow_scope)
                    for scope in ("both", "left", "right")
                }
            },
        }
        clips = [CommonClip("2", Path("seq_2.h5"), "P1", 5, 5, 5)]
        shared_hand_row = metric_row(18.0, 4)
        shared_report = {
            "schema": "handflow_hot3d_common70_shared_yolo_v3",
            "method": "HandFlow-SharedYOLO",
            "selection_sha256": "same",
            "seqs": ["2"],
            "aggregate": aggregate_rows([shared_hand_row, shared_hand_row]),
            "per_seq": [
                {
                    "seq": "2",
                    "per_hand": {
                        "left": shared_hand_row,
                        "right": shared_hand_row,
                    },
                }
            ],
            "all_gt_valid": {
                "method": "HandFlow-AllGT",
                "protocol_mask": "all_gt_valid",
                "seqs": ["2"],
                "aggregate": aggregate_rows(
                    [shared_hand_row, shared_hand_row]
                ),
                "per_seq": [
                    {
                        "seq": "2",
                        "per_hand": {
                            "left": shared_hand_row,
                            "right": shared_hand_row,
                        },
                    }
                ],
            },
        }
        native_all_gt_hand = metric_row(12.0, 5)
        native_shared_hand = metric_row(13.0, 4)
        native_c0_report = {
            "schema": OURS_NATIVE_C0_SCHEMA,
            "method": "Ours-NativeC0",
            "selection_sha256": "same",
            "seqs": ["2"],
            "all_gt_valid": {
                "method": OURS_NATIVE_C0_ALL_GT_METHOD,
                "seqs": ["2"],
                "aggregate": aggregate_rows(
                    [native_all_gt_hand, native_all_gt_hand]
                ),
                "per_seq": [
                    {
                        "seq": "2",
                        "per_hand": {
                            "left": native_all_gt_hand,
                            "right": native_all_gt_hand,
                        },
                    }
                ],
            },
            "shared_yolo": {
                "method": OURS_NATIVE_C0_SHARED_METHOD,
                "seqs": ["2"],
                "aggregate": aggregate_rows(
                    [native_shared_hand, native_shared_hand]
                ),
                "per_seq": [
                    {
                        "seq": "2",
                        "per_hand": {
                            "left": native_shared_hand,
                            "right": native_shared_hand,
                        },
                    }
                ],
            },
        }

        compared = add_handflow_comparison(
            summary,
            native_c0_report,
            Path("native_c0.json"),
            handflow,
            Path("aggregate.json"),
            shared_report,
            Path("shared.json"),
            clips,
        )

        self.assertEqual(
            set(compared["comparison"]["scopes"]), {"both", "left", "right"}
        )
        both = compared["comparison"]["scopes"]["both"]
        self.assertEqual(both["ours"]["mpjpe_mm"], 20.0)
        self.assertEqual(both["ours_detected_only"]["mpjpe_mm"], 15.0)
        self.assertEqual(both["ours_detected_only"]["valid_frames"], 8)
        self.assertEqual(both["handflow"]["mpjpe_mm"], 18.0)
        self.assertEqual(both["ours_minus_handflow"]["mpjpe_mm"], 2.0)
        self.assertEqual(both["handflow_shared_yolo"]["valid_frames"], 8)
        self.assertEqual(both["handflow_shared_yolo"]["mpjpe_mm"], 18.0)
        self.assertEqual(
            both["ours_minus_handflow_shared_yolo"]["mpjpe_mm"], -3.0
        )
        self.assertEqual(
            both["ours_minus_handflow_shared_yolo_by_coordinate"]["c0"][
                "mpjpe_mm"
            ],
            -3.0,
        )
        world_grounded = both["world_grounded_shared_yolo"]
        self.assertEqual(world_grounded["ours_native_c0"]["w_mpjpe_mm"], 13.0)
        self.assertEqual(
            world_grounded["handflow_native_vipe_world"]["w_mpjpe_mm"],
            18.0,
        )
        self.assertEqual(world_grounded["ours_minus_handflow"]["w_mpjpe_mm"], -5.0)

        markdown = render_markdown(compared)
        self.assertIn("Definitions and prediction provenance", markdown)
        self.assertIn("Fixed-frame W/WA: same hand-frame mask", markdown)
        self.assertIn("Ours — Native C0 head (GT-camera-conditioned)", markdown)
        self.assertIn("Camera-motion source is **not** controlled", markdown)
        self.assertIn("predicted ViPE `c2w`", markdown)
        self.assertIn("GT-Extrinsic C0 Diagnostic", markdown)
        self.assertIn("W/WA intentionally omitted", markdown)

        detector_rows = [
            {
                "dataset": "HOT3D/test",
                "method": "Ours-Detector",
                "display_method": "Ours",
                "valid_hand_frames": 8,
                "mpjpe_abs_mm": 15.0,
                "mpjpe_root_relative_mm": 15.0,
                "pa_mpjpe_mm": 15.0,
                "w_mpjpe_mm": 15.0,
                "wa_mpjpe_mm": 15.0,
                "cam_rte_percent": 15.0,
                "cam_accel_error_mps2": 15.0,
                "pa_joint_auc_0_50": 0.85,
            }
        ]
        joint_markdown = render_common70_joint_comparison_section(
            compared,
            detector_rows,
            [],
            Path("handflow_shared.json"),
        )
        self.assertIn("shared-detector joint comparison", joint_markdown)
        self.assertIn("### Both", joint_markdown)
        self.assertIn("### Left", joint_markdown)
        self.assertIn("### Right", joint_markdown)
        self.assertIn("| Ours | 8 |", joint_markdown)
        self.assertEqual(joint_markdown.count("| HandFlow |"), 3)
        self.assertIn("**15.00**", joint_markdown)
        self.assertIn("**0.1800**", joint_markdown)
        self.assertIn("<u>18.00</u>", joint_markdown)
        self.assertIn("<u>0.1800</u>", joint_markdown)
        self.assertLess(
            joint_markdown.index("| Ours | 8 |"),
            joint_markdown.index("| HandFlow |"),
        )


if __name__ == "__main__":
    unittest.main()
