from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import h5py
import numpy as np
import torch

from dataset.hand_dataset import preserve_reference_visual_condition
from script.build_arctic_infill_windows import _window_specs
from script.demo import apply_visual_sidecar
from script.eval_metrics.reconstruction_infill import (
    evaluation_masks,
    plausible_hand_mask,
    resolve_image_paths,
)
from script.eval_metrics.arctic_bidirectional import choose_gpus, query_gpus
from script.eval_metrics.eval_arctic_regression_infill_metrics import (
    build_case_protocol,
    segments_from_masks,
)
from script.eval_metrics.make_arctic_allgap_infill_comparison import (
    EQUAL_GAP_KEYS,
    FRAME_WEIGHTED_KEYS,
    markdown as comparison_markdown,
    select_metrics,
    validate_scope,
)
from script.eval_metrics.run_arctic_regression_infill_model import stable_case_seed


class ArcticInfillProtocolTest(unittest.TestCase):
    def test_unified_comparison_renders_both_aggregation_weights(self) -> None:
        row = {
            "requested_hand_frames": 6,
            "valid_hand_frames": 5,
            "prediction_coverage": 5 / 6,
            "requested_gaps": 2,
            "valid_gaps": 2,
            "gap_w_valid_gaps": 1,
            "gap_wa_valid_gaps": 2,
            "mpjpe_abs_mm": 10.0,
            "wrist_l2_mm": 11.0,
            "mpjpe_root_relative_mm": 12.0,
            "pa_mpjpe_mm": 13.0,
            "gap_w_mpjpe_mm": 14.0,
            "gap_wa_mpjpe_mm": 15.0,
            "boundary_velocity_error_mm": 16.0,
            "gap_macro_mpjpe_abs_mm": 20.0,
            "gap_macro_wrist_l2_mm": 21.0,
            "gap_macro_mpjpe_root_relative_mm": 22.0,
            "gap_macro_pa_mpjpe_mm": 23.0,
            "gap_macro_w_mpjpe_mm": 24.0,
            "gap_macro_wa_mpjpe_mm": 25.0,
        }
        report = {
            "tables": {
                "all_targets": {"method": row},
                "two_sided": {"method": row},
            },
            "comparison_tables": {
                "frame_weighted": {
                    "all_targets": select_metrics(
                        {"method": row}, FRAME_WEIGHTED_KEYS
                    ),
                    "two_sided": select_metrics(
                        {"method": row}, FRAME_WEIGHTED_KEYS
                    ),
                },
                "equal_gap_macro": {
                    "all_targets": select_metrics(
                        {"method": row}, EQUAL_GAP_KEYS
                    ),
                    "two_sided": select_metrics(
                        {"method": row}, EQUAL_GAP_KEYS
                    ),
                },
            },
        }

        rendered = comparison_markdown(report)

        self.assertIn("Frame-weighted method comparison", rendered)
        self.assertIn("Equal-gap method comparison", rendered)
        self.assertEqual(rendered.count("### All target gaps"), 2)
        self.assertEqual(rendered.count("### Matched two-sided support"), 2)
        self.assertIn("Gap-W | Gap-WA", rendered)
        self.assertIn("method | 2/2 | 1 | 2 | 20.000", rendered)

    def test_unified_comparison_rejects_different_requested_support(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "requested support differs"):
            validate_scope(
                {
                    "ours": {"requested_hand_frames": 5},
                    "baseline": {"requested_hand_frames": 4},
                },
                "two_sided",
            )

    def test_regression_case_seed_is_stable_and_case_specific(self) -> None:
        self.assertEqual(
            stable_case_seed(1234, "case-a"),
            stable_case_seed(1234, "case-a"),
        )
        self.assertNotEqual(
            stable_case_seed(1234, "case-a"),
            stable_case_seed(1234, "case-b"),
        )

    def test_regression_protocol_builds_single_anchor_gap_without_blending(
        self,
    ) -> None:
        target = torch.tensor(
            [[False, False], [True, False], [True, False], [False, False]]
        )
        observed = ~target
        segments = segments_from_masks(target, observed)
        self.assertEqual(
            segments,
            [
                {
                    "start": 1,
                    "end_exclusive": 3,
                    "side_index": 0,
                    "length": 2,
                    "length_bin": "short_1_15",
                    "left_observation": 0,
                    "right_observation": 3,
                    "context": "two_sided",
                }
            ],
        )

    def test_regression_protocol_separates_offimage_and_detector_missing(self) -> None:
        sample = {
            "length": 3,
            "strict_missing_mask": torch.tensor(
                [[False, False], [True, False], [False, False]]
            ),
            "mask": {
                "hand_valid_mask": torch.ones(3, 2, dtype=torch.bool),
                "has_bbx_mask": torch.tensor(
                    [[True, True], [False, True], [False, True]]
                ),
                "has_f_imgseq_mask": torch.tensor(
                    [[True, True], [False, True], [False, True]]
                ),
            },
        }
        prediction = {
            "observed_hand_mask": torch.tensor(
                [[True, True], [False, True], [False, True]]
            )
        }
        _, masks = build_case_protocol(
            sample,
            prediction,
            gt_finite=torch.ones(3, 2, dtype=torch.bool),
        )
        self.assertEqual(int(masks["all_targets"].sum()), 2)
        self.assertTrue(bool(masks["true_offimage"][1, 0]))
        self.assertTrue(bool(masks["detector_missing"][2, 0]))

    @mock.patch("script.eval_metrics.arctic_bidirectional.subprocess.check_output")
    @mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-bbb,0"})
    def test_query_gpus_preserves_visible_selector_order(
        self, check_output: mock.Mock
    ) -> None:
        check_output.return_value = (
            "0, GPU-aaa, A100, 20480, 40960\n" "1, GPU-bbb, A100, 30720, 40960\n"
        )
        gpus = query_gpus()
        self.assertEqual([gpu.selector for gpu in gpus], ["GPU-bbb", "0"])
        self.assertEqual([gpu.index for gpu in gpus], ["1", "0"])

    @mock.patch("script.eval_metrics.arctic_bidirectional.query_gpus")
    def test_choose_gpus_auto_applies_memory_and_count(self, query: mock.Mock) -> None:
        from script.eval_metrics.arctic_bidirectional import Gpu

        query.return_value = [
            Gpu("0", "0", "GPU-a", "A100", 11.0, 40.0),
            Gpu("1", "1", "GPU-b", "A100", 30.0, 40.0),
            Gpu("2", "2", "GPU-c", "A100", 20.0, 40.0),
        ]
        args = SimpleNamespace(gpus="auto", min_free_gpu_gib=12.0, max_gpus=1)
        self.assertEqual([gpu.index for gpu in choose_gpus(args)], ["1"])

    def test_reference_visual_condition_is_preserved_once(self) -> None:
        original_mask = torch.tensor([[True, False], [False, True]])
        original_boxes = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
        sample = {
            "mask": {"has_bbx_mask": original_mask.clone()},
            "bbx_xys": original_boxes.clone(),
        }
        preserve_reference_visual_condition(sample)
        sample["mask"]["has_bbx_mask"].fill_(False)
        sample["bbx_xys"].fill_(-1)
        preserve_reference_visual_condition(sample)
        self.assertTrue(
            torch.equal(sample["mask"]["reference_has_bbx_mask"], original_mask)
        )
        self.assertTrue(torch.equal(sample["reference_bbx_xys"], original_boxes))

    def test_demo_sidecar_slices_materialized_window_and_keeps_reference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p2_0.h5"
            with h5py.File(path, "w") as h5_file:
                h5_file.attrs["length"] = 4
                h5_file.create_dataset(
                    "f_imgseq",
                    data=np.arange(4 * 2 * 1024, dtype=np.float32).reshape(4, 2, 1024),
                )
                boxes = np.ones((4, 2, 3), dtype=np.float32)
                boxes[..., 2] = 10.0
                h5_file.create_dataset("bbx_xys", data=boxes)
                mask = h5_file.create_group("mask")
                mask.create_dataset("has_bbx_mask", data=np.ones((4, 2), dtype=bool))
                feature = np.ones((4, 2), dtype=bool)
                feature[2, 1] = False
                mask.create_dataset("has_f_imgseq_mask", data=feature)

            reference = torch.tensor([[True, False], [False, True]])
            sample = {
                "length": 2,
                "source_length": 4,
                "window_start": 1,
                "window_end": 3,
                "bbx_xys": torch.full((2, 2, 3), 3.0),
                "mask": {
                    "hand_valid_mask": torch.ones(2, 2, dtype=torch.bool),
                    "has_bbx_mask": reference.clone(),
                },
            }
            apply_visual_sidecar(sample, path)
            self.assertEqual(tuple(sample["f_imgseq"].shape), (2, 2, 1024))
            self.assertEqual(float(sample["f_imgseq"][0, 0, 0]), 2048.0)
            self.assertFalse(bool(sample["mask"]["has_f_imgseq_mask"][1, 1]))
            self.assertTrue(
                torch.equal(sample["mask"]["reference_has_bbx_mask"], reference)
            )

    def test_masks_separate_true_infill_from_detector_missing(self) -> None:
        sample = {
            "mask": {
                "hand_valid_mask": torch.ones(3, 2, dtype=torch.bool),
                "reference_has_bbx_mask": torch.tensor(
                    [[True, True], [False, True], [True, True]]
                ),
                "has_bbx_mask": torch.tensor(
                    [[True, True], [False, True], [False, True]]
                ),
                "has_f_imgseq_mask": torch.tensor(
                    [[True, True], [False, True], [False, True]]
                ),
            }
        }
        masks, _ = evaluation_masks(
            sample,
            length=3,
            gt_finite=torch.ones(3, 2, dtype=torch.bool),
        )
        self.assertTrue(bool(masks["infill"][1, 0]))
        self.assertFalse(bool(masks["detector_missing"][1, 0]))
        self.assertTrue(bool(masks["detector_missing"][2, 0]))
        self.assertEqual(int(masks["condition_missing"].sum()), 2)
        self.assertEqual(int(masks["observed"].sum()), 4)
        self.assertFalse(bool(masks["observed"][1, 0]))

    def test_plausible_mask_rejects_nonfinite_and_sentinel_geometry(self) -> None:
        geometry = {
            "joints": torch.zeros(2, 2, 21, 3),
            "verts": torch.zeros(2, 2, 10, 3),
        }
        geometry["joints"][1, 0, 0, 0] = float("inf")
        geometry["verts"][0, 1, 0, 0] = 11.0
        expected = torch.tensor([[True, False], [False, True]])
        self.assertTrue(torch.equal(plausible_hand_mask(geometry), expected))

    def test_window_specs_are_nonoverlapping_and_require_anchors(self) -> None:
        length = 250
        valid = np.ones((length, 2), dtype=bool)
        reference = np.ones((length, 2), dtype=bool)
        reference[125:130, 0] = False
        condition = np.ones((length, 2), dtype=bool)
        condition[120:240, 1] = False
        rows = _window_specs(
            length=length,
            valid=valid,
            reference_visible=reference,
            condition_visible=condition,
            window_size=120,
        )
        self.assertEqual(
            [(row["start"], row["end"]) for row in rows],
            [(0, 120), (120, 240), (240, 250)],
        )
        self.assertTrue(rows[1]["has_infill"])
        self.assertEqual(int(rows[1]["target_counts"][0]), 5)
        self.assertFalse(rows[1]["has_all_required_anchors"])

    def test_image_paths_follow_materialized_window_metadata(self) -> None:
        paths = [f"{index}.jpg" for index in range(5)]
        sample = {
            "image_paths": json.dumps(paths),
            "source_length": 5,
            "window_start": 2,
            "window_end": 4,
        }
        self.assertEqual(resolve_image_paths(sample, 2), ["2.jpg", "3.jpg"])


if __name__ == "__main__":
    unittest.main()
