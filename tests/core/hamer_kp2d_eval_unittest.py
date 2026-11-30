"""Verify native-input pairing, GT preservation and two-mode completion."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import torch

from script.eval_metrics.hamer_native_kp2d import native_kp2d
from script.eval_metrics.shared_detector_protocol import prepare_samples
from script.eval_metrics.direct_regression import apply_sparse_kp2d_condition
from script.eval_metrics.eval_common70_hamer_kp2d_pair import (
    combined_report, main, mode_command, parse_args,
)
from script.auto_eval_checkpoints import build_parser, build_eval_command, EvalTask, report_summary


class NativeInputTest(unittest.TestCase):
    def test_cache_invalidates_when_boxes_or_tokens_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "frontend.pt"
            source.write_bytes(b"tokens")
            sample = {"bbx_xys": torch.ones(2, 2, 3)}
            frontend = {"checkpoint": "/fake/hamer.ckpt", "rescale_factor": 1.6,
                        "f_imgseq": torch.ones(2, 2, 1024),
                        "has_f_imgseq_mask": torch.ones(2, 2, dtype=torch.bool)}
            cfg = argparse.Namespace(MODEL={"BBOX_SHAPE": [192, 256]})
            pixels = torch.full((2, 2, 21, 3), 100.0)
            with mock.patch("script.eval_metrics.hamer_native_kp2d.decoder", return_value=(None, cfg)), \
                 mock.patch("script.eval_metrics.hamer_native_kp2d.decode_keypoints", return_value=pixels) as decode:
                self.assertTrue(torch.equal(native_kp2d(sample, frontend, source, 2), pixels))
                native_kp2d(sample, frontend, source, 2)
                self.assertEqual(decode.call_count, 1)
                self.assertEqual(decode.call_args.kwargs["rescale_factor"], 1.6)
                sample["bbx_xys"][0, 0, 0] = 20
                native_kp2d(sample, frontend, source, 2)
                self.assertEqual(decode.call_count, 2)
                source.write_bytes(b"different tokens")
                native_kp2d(sample, frontend, source, 2)
                self.assertEqual(decode.call_count, 3)

    def test_prepared_native_condition_keeps_gt_and_reuses_matching_frontend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt = torch.full((2, 2, 21, 3), 99.)
            box = torch.ones(2, 2, 3)
            torch.save({"length": 2, "kp2d": gt, "bbx_xys": box}, root / "sample.pt")
            with h5py.File(root / "overlay.h5", "w") as h5:
                h5["bbx_xys"] = box.numpy()
                h5["mask/has_bbx_mask"] = torch.ones(2, 2, dtype=torch.bool).numpy()
            for name in ("detector", "gt"):
                torch.save({"f_imgseq": torch.ones(2, 2, 1024),
                            "has_f_imgseq_mask": torch.ones(2, 2, dtype=torch.bool),
                            "prediction": {}}, root / f"{name}.pt")
            native = torch.full((2, 2, 21, 3), 123.)
            with mock.patch("script.eval_metrics.hamer_native_kp2d.native_kp2d", return_value=native) as decode:
                prepare_samples(root / "sample.pt", root / "overlay.h5", root / "detector.pt",
                                root / "gt.pt", root / "out", ours_kp2d_source="hamer_native")
                self.assertEqual(decode.call_count, 2)
                self.assertEqual(decode.call_args_list[0].args[2], root / "detector.pt")
            out = torch.load(root / "out/detector/sample.pt", weights_only=False)
            self.assertTrue(torch.equal(out["kp2d"], gt))
            self.assertTrue(torch.equal(out["cond_kp2d"], native))
            self.assertEqual(out["kp2d_coordinate_space"], "full_image_pixels")

    def test_sparse_ablation_masks_conditional_input_and_keeps_gt(self):
        gt = torch.full((1, 4, 2, 21, 3), 99.)
        batch = {"kp2d": gt.clone(), "cond_kp2d": torch.ones_like(gt)}
        apply_sparse_kp2d_condition(batch, frame_stride=2)
        self.assertTrue(torch.equal(batch["kp2d"], gt))
        self.assertFalse(batch["cond_kp2d"][:, 1::2].any())


class PairEvaluationTest(unittest.TestCase):
    def args(self):
        return parse_args(["--ckpt", "/tmp/step00010000.ckpt", "--run-tag", "run__common70",
                           "--run-dir", "/tmp/run", "--output-root", "/tmp/out"])[0]

    def test_commands_share_ckpt_gpu_and_have_distinct_modes(self):
        args = self.args()
        native = mode_command(args, ["--gpu-ids", "7", "--max-gpu-workers", "1"], "hamer_native")
        disabled = mode_command(args, ["--gpu-ids", "7", "--max-gpu-workers", "1"], "disabled")
        self.assertIn("hamer_native", native)
        self.assertIn("--ours-disable-kp2d", disabled)
        self.assertNotIn("--ours-kp2d-source", disabled)
        self.assertEqual(native[native.index("--ckpt") + 1], disabled[disabled.index("--ckpt") + 1])
        self.assertEqual(native[native.index("--gpu-ids") + 1], "7")

    def test_combined_history_contains_both_modes_and_rejects_split_mismatch(self):
        report = {"selection": {"sha256": "same"}, "checkpoint": "same.ckpt",
                  "metrics": {"mpjpe": 10}, "comparison": {}}
        reports = {"hamer_native": report, "disabled": dict(report, metrics={"mpjpe": 20})}
        payload = combined_report(self.args(), reports)
        row = report_summary(10000, Path("/tmp/report.json"), payload)
        self.assertEqual(row["kp2d_ablation.hamer_native.metrics.mpjpe"], 10)
        self.assertEqual(row["kp2d_ablation.disabled.metrics.mpjpe"], 20)
        reports["disabled"] = dict(report, selection={"sha256": "different"})
        with self.assertRaises(ValueError):
            combined_report(self.args(), reports)

    def test_second_mode_failure_does_not_publish_completion(self):
        with mock.patch("script.eval_metrics.eval_common70_hamer_kp2d_pair.subprocess.run",
                        side_effect=[None, RuntimeError("evaluation failed")]), \
             mock.patch("script.eval_metrics.eval_common70_hamer_kp2d_pair.load_complete_report", return_value={"metrics": {}}), \
             mock.patch("script.eval_metrics.eval_common70_hamer_kp2d_pair.atomic_write_json") as publish:
            with self.assertRaises(RuntimeError):
                main(["--ckpt", "/tmp/step00010000.ckpt", "--run-tag", "run",
                      "--run-dir", "/tmp/run", "--output-root", "/tmp/out", "--no-official-v7-rescore"])
            publish.assert_not_called()

    def test_watcher_calls_pair_evaluator(self):
        args = build_parser().parse_args(["--run-dir", "/tmp/run", "--eval-script", "/tmp/pair.py"])
        task = EvalTask(10000, Path("/tmp/step00010000.ckpt"), "run", Path("/tmp/report.json"))
        self.assertEqual(build_eval_command(args, task)[1], "/tmp/pair.py")


if __name__ == "__main__":
    unittest.main()
