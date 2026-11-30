from __future__ import annotations

import unittest

import torch

from script.eval_metrics.hawor_raw_ours_bidirectional import (
    BBOX_MODE_HAWOR_CLIPPED,
    BBOX_MODE_OURS_AMODAL,
    HAWOR_TEST_VIDEOS,
    aggregate_metric_blocks,
    amodal_square_boxes,
    audit_sample,
    choose_window,
    contiguous_ranges,
    manifest_bbox_mode,
    pack_gap_rows,
    scene_cache_errors,
    target_boundary_metrics,
)


class HaWorRawOursBidirectionalTest(unittest.TestCase):
    def test_exact_hawor_test_set_has_27_unique_videos(self) -> None:
        self.assertEqual(len(HAWOR_TEST_VIDEOS), 27)
        self.assertEqual(len(set(HAWOR_TEST_VIDEOS)), 27)

    def test_window_contains_both_immediate_anchors(self) -> None:
        self.assertEqual(
            choose_window(
                length=3797,
                left_anchor=1000,
                right_anchor=1119,
                max_len=120,
            ),
            (1000, 1120),
        )
        self.assertIsNone(
            choose_window(
                length=3797,
                left_anchor=1000,
                right_anchor=1120,
                max_len=120,
            )
        )

    def test_contiguous_ranges_are_end_exclusive(self) -> None:
        mask = torch.tensor([False, True, True, False, True])
        self.assertEqual(contiguous_ranges(mask), [(1, 3), (4, 5)])

    def test_pack_gap_rows_uses_one_forward_for_multiple_gaps(self) -> None:
        def gap_row(raw_start: int, raw_end: int) -> dict:
            segment = {
                "start": 0,
                "end_exclusive": raw_end - raw_start,
                "side_index": 1,
                "side": "right",
                "length": raw_end - raw_start,
                "left_anchor": 0,
                "right_anchor": raw_end - raw_start + 1,
                "raw_start": raw_start,
                "raw_end_exclusive": raw_end,
                "raw_left_anchor": raw_start - 1,
                "raw_right_anchor": raw_end,
            }
            return {
                "video": "video",
                "source_length": 300,
                "segments": [segment],
            }

        packed = pack_gap_rows(
            [gap_row(10, 12), gap_row(20, 22), gap_row(200, 203)],
            max_len=120,
        )

        self.assertEqual(len(packed), 2)
        self.assertEqual([row["gap_count"] for row in packed], [2, 1])
        self.assertEqual(sum(len(row["segments"]) for row in packed), 3)
        self.assertEqual([row["seq"] for row in packed], ["0", "1"])
        for row in packed:
            self.assertLessEqual(row["length"], 120)
            for segment in row["segments"]:
                self.assertLess(segment["left_anchor"], segment["start"])
                self.assertLess(segment["end_exclusive"], segment["right_anchor"] + 1)

    def test_amodal_square_bbox_is_unclipped_and_expanded(self) -> None:
        points = torch.tensor(
            [[[-1.0, -2.0, 1.0], [3.0, 4.0, 1.0]]]
        )
        boxes, valid = amodal_square_boxes(
            points, torch.eye(3), expansion=1.5
        )
        torch.testing.assert_close(
            boxes[0], torch.tensor([1.0, 1.0, 9.0])
        )
        self.assertTrue(bool(valid[0]))
        points[..., 2] = -1.0
        boxes, valid = amodal_square_boxes(points, torch.eye(3))
        self.assertFalse(bool(valid[0]))
        self.assertTrue(bool(boxes.eq(0).all()))

    def test_manifest_bbox_mode_is_explicit_and_legacy_safe(self) -> None:
        self.assertEqual(
            manifest_bbox_mode({"bbox_mode": BBOX_MODE_OURS_AMODAL}),
            BBOX_MODE_OURS_AMODAL,
        )
        self.assertEqual(
            manifest_bbox_mode({}), BBOX_MODE_HAWOR_CLIPPED
        )

    def test_scene_cache_is_sequence_frame_zero(self) -> None:
        cache = {
            "video": "video",
            "scene_scope": "raw_sequence",
            "raw_frame": 0,
            "first_img": torch.zeros(4, 4, 3, dtype=torch.uint8),
            "xyzmap": torch.ones(4, 4, 3),
        }
        self.assertEqual(scene_cache_errors(cache, "video"), [])
        cache["raw_frame"] = 120
        self.assertTrue(
            any("expected 0" in error for error in scene_cache_errors(cache, "video"))
        )

    @staticmethod
    def sample_and_row() -> tuple[dict, dict]:
        length = 5
        active = torch.zeros(length, 2, dtype=torch.bool)
        active[0, 1] = True
        active[4, 1] = True
        sample = {
            "length": length,
            "mano_params_c": {
                "global_orient": torch.zeros(length, 2, 3),
                "pose": torch.zeros(length, 2, 45),
                "shape": torch.zeros(length, 2, 10),
                "transl": torch.zeros(length, 2, 3),
            },
            "mano_params_w": {
                "global_orient": torch.zeros(length, 2, 3),
                "pose": torch.zeros(length, 2, 45),
                "shape": torch.zeros(length, 2, 10),
                "transl": torch.zeros(length, 2, 3),
            },
            "f_imgseq": torch.zeros(length, 2, 4),
            "bbx_xys": torch.zeros(length, 2, 3),
            "mask": {
                "has_bbx_mask": active.clone(),
                "has_f_imgseq_mask": active.clone(),
                "reference_has_bbx_mask": active.clone(),
                "has_mano": torch.tensor(False),
                "has_mano0_mask": torch.zeros(2, dtype=torch.bool),
            },
            "first_img": torch.zeros(4, 4, 3, dtype=torch.uint8),
            "xyzmap": torch.ones(4, 4, 3),
            "condition_mask": {
                "has_scene_mask": torch.ones(length, dtype=torch.bool),
            },
            "raw_inference_protocol": {
                "gt_mano_in_model_input": False,
                "bbox_mode": BBOX_MODE_OURS_AMODAL,
                "bbox_source": "raw_gt_mano21_amodal_square_1p5",
                "scene_scope": "raw_sequence",
                "scene_raw_frame": 0,
                "scene_sequence_id": "video",
            },
        }
        sample["f_imgseq"][active] = 1
        sample["bbx_xys"][active] = 1
        row = {
            "video": "video",
            "length": length,
            "segments": [
                {
                    "side_index": 1,
                    "start": 1,
                    "end_exclusive": 4,
                    "left_anchor": 0,
                    "right_anchor": 4,
                }
            ],
        }
        return sample, row

    def test_protocol_audit_accepts_pred_visible_zero_target_sample(self) -> None:
        sample, row = self.sample_and_row()
        self.assertEqual(audit_sample(row, sample), [])

    def test_protocol_audit_rejects_gt_or_missing_visual_leakage(self) -> None:
        sample, row = self.sample_and_row()
        sample["mano_params_c"]["pose"][2, 1, 0] = 0.25
        sample["f_imgseq"][2, 1, 0] = 0.5
        errors = audit_sample(row, sample)
        self.assertTrue(any("zero placeholder" in error for error in errors))
        self.assertTrue(any("retains HaMeR features" in error for error in errors))

    def test_metric_aggregation_is_frame_weighted(self) -> None:
        result = aggregate_metric_blocks(
            [
                {"valid_hand_frames": 1, "mpjpe_abs_mm": 10.0},
                {"valid_hand_frames": 3, "mpjpe_abs_mm": 30.0},
            ]
        )
        self.assertEqual(result["valid_hand_frames"], 4)
        self.assertAlmostEqual(result["mpjpe_abs_mm"], 25.0)

    def test_target_boundary_metrics_selects_exact_gap(self) -> None:
        expected = {
            "right_boundary_wrist_step_before_mm": 12.0,
            "right_boundary_wrist_step_after_mm": 2.0,
            "right_boundary_root_rotation_step_before_deg": 8.0,
            "right_boundary_root_rotation_step_after_deg": 1.0,
        }
        prediction = {
            "segments": [
                {
                    "start": 1,
                    "end_exclusive": 4,
                    "side_index": 1,
                    "blend_status": "bidirectional",
                    **expected,
                }
            ]
        }
        target = {"start": 1, "end_exclusive": 4, "side_index": 1}
        self.assertEqual(target_boundary_metrics(prediction, target), expected)


if __name__ == "__main__":
    unittest.main()
