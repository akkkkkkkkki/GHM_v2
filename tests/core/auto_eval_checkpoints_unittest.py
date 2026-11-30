from __future__ import annotations

import argparse
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

from script.auto_eval_checkpoints import (
    AutoEvalWorker,
    CheckpointStability,
    EvalTask,
    build_parser,
    build_eval_command,
    checkpoint_step,
    discover_source_checkpoints,
    load_complete_report,
    normalize_args,
    parse_step_set,
    render_summary_csv,
    report_summary,
    report_path_for_step,
    run_tag_for_step,
    snapshot_checkpoint,
    step_is_selected,
)


class CheckpointSelectionTest(unittest.TestCase):
    def test_parses_step_names_and_exact_set(self) -> None:
        self.assertEqual(checkpoint_step(Path("step00120000.ckpt")), 120000)
        self.assertIsNone(checkpoint_step(Path("last.ckpt")))
        self.assertEqual(
            parse_step_set("120000, 140000 170000"), {120000, 140000, 170000}
        )

    def test_interval_offset_and_bounds(self) -> None:
        selected = dict(
            exact_steps=None,
            every_n_steps=20_000,
            step_offset=0,
            min_step=120_000,
            max_step=170_000,
        )
        self.assertTrue(step_is_selected(120_000, **selected))
        self.assertTrue(step_is_selected(160_000, **selected))
        self.assertFalse(step_is_selected(130_000, **selected))
        self.assertFalse(step_is_selected(180_000, **selected))

    def test_discovers_regular_steps_but_not_last_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            checkpoint = root / "step00120000.ckpt"
            checkpoint.write_bytes(b"checkpoint")
            (root / "last.ckpt").symlink_to(checkpoint.name)
            (root / "step00140000.ckpt.tmp").write_bytes(b"partial")
            self.assertEqual(
                discover_source_checkpoints([root]), {120000: checkpoint.resolve()}
            )


class CheckpointCaptureTest(unittest.TestCase):
    def test_stability_requires_unchanged_observation_and_complete_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / "step00010000.ckpt"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("archive/data.pkl", b"payload")
            tracker = CheckpointStability(5.0)
            self.assertFalse(tracker.observe(path, now=10.0))
            self.assertFalse(tracker.observe(path, now=14.9))
            self.assertTrue(tracker.observe(path, now=15.0))

    def test_snapshot_prefers_hardlink_and_keeps_bytes_after_source_unlink(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            source = root / "step00010000.ckpt"
            destination = root / "snapshots/step00010000.ckpt"
            source.write_bytes(b"checkpoint bytes")
            method = snapshot_checkpoint(source, destination)
            self.assertEqual(method, "hardlink")
            self.assertEqual(os.stat(source).st_ino, os.stat(destination).st_ino)
            source.unlink()
            self.assertEqual(destination.read_bytes(), b"checkpoint bytes")


class EvalCommandTest(unittest.TestCase):
    def test_camera_noise_eval_arguments_are_normalized(self) -> None:
        args = normalize_args(
            build_parser().parse_args(
                [
                    "--run-dir",
                    "/tmp/run",
                    "--camera-noise-rot6d-std",
                    "0.03",
                    "--camera-noise-translation-std-m",
                    "0.02",
                    "--camera-noise-seed",
                    "17",
                ]
            )
        )
        self.assertEqual(args.camera_noise_rot6d_std, 0.03)
        self.assertEqual(args.camera_noise_translation_std_m, 0.02)
        self.assertEqual(args.camera_noise_seed, 17)

    def test_report_and_command_use_original_run_identity(self) -> None:
        output_root = Path("/tmp/eval")
        tag = run_tag_for_step("train run", 120000)
        self.assertEqual(tag, "train_run__step00120000__hot3d_common70")
        report = report_path_for_step(output_root, "train run", 120000)
        self.assertEqual(
            report.name,
            "train_run__step00120000__hot3d_common70_ours_vs_handflow.json",
        )
        diffusion_report = report_path_for_step(
            output_root,
            "train run",
            120000,
            inference_mode="diffusion",
            diffusion_steps=50,
        )
        self.assertEqual(
            diffusion_report.name,
            "train_run__step00120000__hot3d_common70__diffusion50_ours_vs_handflow.json",
        )
        task = EvalTask(120000, Path("/tmp/snapshot.ckpt"), tag, report)
        args = argparse.Namespace(
            python=Path("/tmp/python"),
            seed=3,
            hot3d_root=Path("/tmp/hot3d"),
            hamer_gt_rescale_factor=4.0 / 3.0,
            device="cuda",
            gpu_ids="2,3",
            output_root=output_root,
            ours_inference_mode="regression",
            max_gpu_workers=2,
            handflow_aggregate=None,
            diffusion_steps=None,
            eval_arg=[],
        )
        command = build_eval_command(args, task)
        self.assertEqual(command[command.index("--ckpt") + 1], "/tmp/snapshot.ckpt")
        self.assertEqual(command[command.index("--run-tag") + 1], tag)
        self.assertEqual(command[command.index("--gpu-ids") + 1], "2,3")
        self.assertEqual(command[command.index("--max-gpu-workers") + 1], "2")

    def test_report_summary_flattens_every_numeric_metric(self) -> None:
        report = Path("/tmp/report.json")
        payload = {
            "checkpoint": "/tmp/step.ckpt",
            "selection": {"sha256": "abc"},
            "metrics": {
                "detected_only": {
                    "both": {
                        "mpvpe_mm": 20.5,
                        "coordinates": {"c0": {"w_mpjpe_mm": 42.0}},
                    }
                }
            },
            "comparison": {
                "scopes": {
                    "both": {
                        "world_grounded_shared_yolo": {
                            "ours_native_c0": {"wa_mpjpe_mm": 23.0}
                        }
                    }
                }
            },
        }
        row = report_summary(120000, report, payload)
        self.assertEqual(row["metrics.detected_only.both.mpvpe_mm"], 20.5)
        self.assertEqual(
            row[
                "comparison.scopes.both.world_grounded_shared_yolo."
                "ours_native_c0.wa_mpjpe_mm"
            ],
            23.0,
        )
        csv_text = render_summary_csv([row])
        self.assertIn("metrics.detected_only.both.mpvpe_mm", csv_text)
        self.assertIn("20.5", csv_text)

    def test_empty_detector_report_is_not_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            report = Path(tempdir) / "report.json"
            report.write_text(
                json.dumps(
                    {
                        "selection": {"expected_clips": 70, "completed_clips": 70},
                        "metrics": {
                            "detected_only": {
                                "both": {
                                    "valid_hand_frames": 0,
                                    "mpjpe_mm": None,
                                    "mpvpe_mm": None,
                                    "pa_mpjpe_mm": None,
                                }
                            }
                        },
                        "comparison": {"scopes": {}},
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(load_complete_report(report))


class AutoEvalWorkerTest(unittest.TestCase):
    def test_capture_reconcile_cleanup_and_metric_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            run_dir = root / "runs/test_run"
            checkpoint_dir = run_dir / "checkpoints/recovery"
            checkpoint_dir.mkdir(parents=True)
            source = checkpoint_dir / "step00010000.ckpt"
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("archive/data.pkl", b"payload")
            output_root = root / "eval"
            args = normalize_args(
                build_parser().parse_args(
                    [
                        "--run-dir",
                        str(run_dir),
                        "--output-root",
                        str(output_root),
                        "--stable-seconds",
                        "0",
                        "--gpu-ids",
                        "auto",
                    ]
                )
            )
            worker = AutoEvalWorker(args)
            worker.scan_and_capture()
            task = worker.eval_task(10_000)
            self.assertTrue(task.snapshot.is_file())
            self.assertTrue(source.is_file())

            task.report.parent.mkdir(parents=True)
            task.report.write_text(
                json.dumps(
                    {
                        "checkpoint": str(task.snapshot),
                        "selection": {
                            "sha256": "same-selection",
                            "expected_clips": 70,
                            "completed_clips": 70,
                        },
                        "metrics": {
                            "detected_only": {
                                "both": {
                                    "valid_hand_frames": 10,
                                    "mpjpe_mm": 13.5,
                                    "mpvpe_mm": 12.5,
                                    "pa_mpjpe_mm": 5.5,
                                }
                            }
                        },
                        "comparison": {"scopes": {}},
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(worker.reconcile_report(10_000, task))
            self.assertFalse(task.snapshot.exists())
            self.assertTrue(source.is_file())
            worker.refresh_metrics_summary()
            summary = json.loads(worker.metrics_json_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["reports"][0]["step"], 10_000)
            self.assertIn("12.5", worker.metrics_csv_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
