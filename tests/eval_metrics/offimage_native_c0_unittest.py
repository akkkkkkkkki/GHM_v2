from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from script.eval_metrics import offimage_native_c0 as off


class ReferenceTests(unittest.TestCase):
    def test_mask_uses_reference_projection_not_bbox(self):
        row = {"length": 3, "frames": [
            {"frame_offset": 0, "side_index": 1, "projected_inside_joints": 0},
            {"frame_offset": 2, "side_index": 0, "projected_inside_joints": 1},
        ]}
        self.assertEqual(off.reference_mask(row, 3).tolist(), [[False, True], [False, False], [True, False]])
        self.assertFalse(off.reference_mask({"length": 3, "frames": []}, 3).any())

    def test_bad_reference_is_rejected(self):
        for frame in [
            {"frame_offset": 0, "side_index": 0, "projected_inside_joints": 2},
            {"frame_offset": 3, "side_index": 0, "projected_inside_joints": 0},
        ]:
            with self.assertRaises(ValueError):
                off.reference_mask({"length": 3, "frames": [frame]}, 3)
        frame = {"frame_offset": 0, "side_index": 0, "projected_inside_joints": 0}
        with self.assertRaises(ValueError):
            off.reference_mask({"length": 3, "frames": [frame, frame]}, 3)

    def test_frame_mapping_and_existing_gt_are_protected(self):
        meta = {"sequence_id": "clip", "raw_frame_ids": [0, 1], "raw_timestamp_ns": [5, 8]}
        sample = {"length": 2, "meta": meta, "T_w2c_raw": torch.eye(4).repeat(2, 1, 1),
                  "mask": {"hand_valid_mask": torch.tensor([[True, False], [True, True]])},
                  "mano_params_c": {k: torch.zeros(2, 2, 3) for k in ("pose", "shape", "global_orient", "transl")}}
        gt = copy.deepcopy(sample)
        gt["mask"]["hand_valid_mask"][:] = True
        gt["mano_params_c"]["transl"][0, 1] = 1  # newly filled GT is allowed
        ref = {"length": 2, **meta}
        off.validate_mapping(sample, gt, ref)
        gt["mano_params_c"]["transl"][0, 0] = 1
        with self.assertRaisesRegex(ValueError, "existing valid GT"):
            off.validate_mapping(sample, gt, ref)
        gt = copy.deepcopy(sample)
        gt["meta"]["raw_frame_ids"] = [1, 0]
        with self.assertRaisesRegex(ValueError, "raw_frame_ids"):
            off.validate_mapping(sample, gt, ref)


class MetricTests(unittest.TestCase):
    def test_offimage_without_bbox_is_scored_and_failures_counted(self):
        torch.manual_seed(4)
        gt = torch.randn(4, 2, 21, 3) * 0.03
        pred = gt.clone()
        pred[2, 1] = float("nan")
        reference = torch.ones(4, 2, dtype=torch.bool)
        requested = reference.clone()
        requested[3, 1] = False
        no_bbox = torch.zeros_like(reference)
        result = off.score_scope(pred, gt, requested, reference, no_bbox, no_bbox, no_bbox)
        self.assertEqual(result["requested_hand_frames"], 7)
        self.assertEqual(result["valid_hand_frames"], 6)
        self.assertEqual(result["unavailable_gt_hand_frames"], 1)
        self.assertEqual(result["invalid_prediction_hand_frames"], 1)
        self.assertEqual(result["newly_filled_gt_hand_frames"], 7)
        self.assertEqual(result["with_detector_bbox_hand_frames"], 0)
        self.assertEqual(result["mpjpe_mm"], 0)
        self.assertAlmostEqual(result["prediction_coverage"], 6 / 7)

    def test_empty_and_one_frame_w_masks(self):
        gt = torch.randn(2, 2, 21, 3)
        empty = torch.zeros(2, 2, dtype=torch.bool)
        result = off.score_scope(gt, gt, empty, empty, empty, empty, empty)
        self.assertIsNone(result["pa_mpjpe_mm"])
        self.assertIsNone(result["prediction_coverage"])
        one = empty.clone()
        one[0, 0] = True
        result = off.score_scope(gt, gt, one, one, empty, empty, empty)
        self.assertEqual(result["w_valid_hand_frames"], 0)
        self.assertEqual(result["wa_valid_hand_frames"], 1)

    def test_aggregation_uses_metric_specific_denominators(self):
        rows = [
            {"requested_hand_frames": 2, "valid_hand_frames": 1, "mpjpe_mm": 10,
             "pa_mpjpe_mm": 2, "w_mpjpe_mm": None, "w_valid_hand_frames": 0,
             "wa_mpjpe_mm": 3, "wa_valid_hand_frames": 1},
            {"requested_hand_frames": 3, "valid_hand_frames": 3, "mpjpe_mm": 30,
             "pa_mpjpe_mm": 6, "w_mpjpe_mm": 9, "w_valid_hand_frames": 3,
             "wa_mpjpe_mm": 7, "wa_valid_hand_frames": 3},
        ]
        result = off.aggregate(rows)
        self.assertEqual(result["mpjpe_mm"], 25)
        self.assertEqual(result["pa_mpjpe_mm"], 5)
        self.assertEqual(result["w_mpjpe_mm"], 9)
        self.assertEqual(result["wa_mpjpe_mm"], 6)
        self.assertEqual(result["prediction_coverage"], 0.8)

    def test_native_absolute_and_delta_go_never_use_gt_anchor(self):
        from script.eval_metrics.c0_rollout_metrics import prediction_rollout_features
        decode = {"hand_pose": torch.zeros(3, 2, 45), "betas": torch.zeros(3, 2, 10),
                  "transl_c0": torch.zeros(3, 2, 3), "global_orient_c0": torch.zeros(3, 2, 3)}
        features, sources = prediction_rollout_features({"decode_dict": decode}, {}, torch.device("cpu"), "pred")
        self.assertEqual(features["global_orient_c0"].shape, (1, 3, 2, 3))
        self.assertIn("absolute prediction", sources["orientation"])
        del decode["global_orient_c0"]
        decode["global_orient_c"] = torch.zeros(3, 2, 3)
        decode["global_orient_c"][:, :, 2] = 0.3
        decode["delta_global_orient_prev"] = torch.zeros(3, 2, 3)
        features, sources = prediction_rollout_features({"decode_dict": decode}, {}, torch.device("cpu"), "pred")
        self.assertTrue(torch.allclose(features["global_orient_c0"][..., 2], torch.full((1, 3, 2), 0.3), atol=1e-6))
        self.assertIn("frame-0 anchor", sources["orientation"])


class IntegrationTests(unittest.TestCase):
    def test_opt_in_for_nested_or_rotated_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            checkpoint = run / "auto_eval/snapshots/step00010000.ckpt"
            self.assertIsNone(off.configured(checkpoint))
            config = {"schema": off.CONFIG_SCHEMA, "enabled": True,
                      "reference_manifest": "/reference.json", "filled_gt_root": "/gt"}
            off.atomic_json(run / "auto_eval/offimage_eval.json", config)
            self.assertEqual(off.configured(checkpoint), config)
            config["enabled"] = False
            off.atomic_json(run / "auto_eval/offimage_eval.json", config)
            self.assertIsNone(off.configured(checkpoint))

    def test_attach_preserves_standard_fields_and_watcher_flattens(self):
        from script.auto_eval_checkpoints import report_summary
        original = {"checkpoint": "/checkpoint", "selection": {"sha256": "selection"},
                    "metrics": {"detected_only": {"both": {"pa_mpjpe_mm": 6}}},
                    "comparison": {"scopes": {"both": {"untouched": 1}}}}
        summary = copy.deepcopy(original)
        result = {"scopes": {"both": {"pa_mpjpe_mm": 8}}, "mask_sha256": "mask", "protocol": {}}
        off.attach(summary, result, Path("/offimage.json"))
        self.assertEqual(summary["metrics"]["detected_only"], original["metrics"]["detected_only"])
        self.assertEqual(summary["comparison"], original["comparison"])
        flat = report_summary(10, Path("/report"), summary)
        self.assertEqual(flat["metrics.offimage_native_c0.both.pa_mpjpe_mm"], 8)

    def test_backfill_is_idempotent_and_keeps_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "run_ours_vs_handflow.json"
            original = {"metrics": {}, "checkpoint": "old"}
            off.atomic_json(report, original)
            report.with_suffix(".md").write_text("Original report\n")
            def fake(summary, path, **kwargs):
                metric = {"requested_hand_frames": 0, "valid_hand_frames": 0,
                          "prediction_coverage": None, **{k: None for k in off.METRIC_WEIGHTS}}
                off.attach(summary, {"scopes": {h: metric for h in ("both", "left", "right")},
                                     "mask_sha256": "mask", "protocol": {}}, Path("/offimage.json"))
                return True
            with patch.object(off, "maybe_evaluate", side_effect=fake):
                off.backfill(report)
                off.backfill(report)
            self.assertEqual(json.loads(report.with_suffix(".json.pre_offimage_v1").read_text()), original)
            content = report.with_suffix(".md").read_text()
            self.assertTrue(content.startswith("Original report"))
            self.assertEqual(content.count(off.BEGIN), 1)


if __name__ == "__main__":
    unittest.main()
