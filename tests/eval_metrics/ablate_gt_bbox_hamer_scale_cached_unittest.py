from __future__ import annotations

import unittest
from pathlib import Path

import torch

from script.eval_metrics.ablate_gt_bbox_hamer_scale_cached import (
    Case,
    GT_TRAIN_HAMER_RESCALE,
    LEGACY_HAMER_RESCALE,
    ScalePoint,
    aggregate_pred_cam_diagnostics,
    default_points,
    make_bound_sample,
    recorded_cache_rescale,
)


class CachedGtScaleAblationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.case = Case(
            seq="1",
            base_input_dir=Path("/tmp/input"),
            base_prediction_dir=Path("/tmp/prediction"),
            cache_4over3=Path("/tmp/hamer_4over3.pt"),
            cache_2=Path("/tmp/hamer_2.pt"),
        )
        bbox = torch.tensor(
            [
                [[10.0, 20.0, 40.0], [30.0, 50.0, 80.0]],
                [[0.0, 0.0, 0.0], [60.0, 70.0, 100.0]],
            ]
        )
        mask = torch.tensor([[True, True], [False, True]])
        self.sample = {
            "bbx_xys": bbox,
            "f_imgseq": torch.zeros(2, 2, 4),
            "mask": {
                "has_bbx_mask": mask,
                "has_f_imgseq_mask": mask.clone(),
            },
            "bbox_definition": "GT MANO-21 tight square * 1.5",
        }

    def payload(self, rescale: float | None) -> dict[str, object]:
        payload: dict[str, object] = {
            "stream": "gt",
            "f_imgseq": torch.ones(2, 2, 4),
            "has_bbx_mask": self.sample["mask"]["has_bbx_mask"].clone(),
            "has_f_imgseq_mask": (
                self.sample["mask"]["has_f_imgseq_mask"].clone()
            ),
        }
        if rescale is not None:
            payload["rescale_factor"] = rescale
        return payload

    def test_default_points_are_exact_crop_equivalences(self) -> None:
        points = default_points({"train", "centered", "legacy"})
        self.assertEqual(len(points), 6)
        for point in points:
            self.assertAlmostEqual(
                point.bbox_multiplier * point.hamer_rescale_factor,
                point.cache_rescale_factor,
            )

    def test_scales_only_valid_bbox_sides_and_merges_features(self) -> None:
        point = default_points({"train"})[1]
        result = make_bound_sample(
            point,
            self.case,
            self.sample,
            self.payload(LEGACY_HAMER_RESCALE),
        )
        expected_sides = torch.tensor(
            [[60.0, 120.0], [0.0, 150.0]]
        )
        torch.testing.assert_close(result["bbx_xys"][..., 2], expected_sides)
        torch.testing.assert_close(result["bbx_xys"][..., :2], self.sample["bbx_xys"][..., :2])
        torch.testing.assert_close(result["f_imgseq"], torch.ones(2, 2, 4))
        self.assertIsNot(result["mask"], self.sample["mask"])

    def test_legacy_cache_without_metadata_is_rescale_two(self) -> None:
        self.assertEqual(recorded_cache_rescale({}), LEGACY_HAMER_RESCALE)

    def test_rejects_non_equivalent_point(self) -> None:
        point = ScalePoint(
            tag="bad",
            protocol="bad",
            bbox_multiplier=1.2,
            hamer_rescale_factor=GT_TRAIN_HAMER_RESCALE,
            cache_rescale_factor=LEGACY_HAMER_RESCALE,
            cache_attr="cache_2",
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            point.validate()

    def test_rejects_mask_change(self) -> None:
        point = default_points({"train"})[0]
        payload = self.payload(GT_TRAIN_HAMER_RESCALE)
        payload["has_f_imgseq_mask"][0, 0] = False
        with self.assertRaisesRegex(RuntimeError, "has_f_imgseq_mask changed"):
            make_bound_sample(point, self.case, self.sample, payload)

    def test_pred_cam_rmse_is_pooled_by_squared_error(self) -> None:
        def row(weight: int, rmse: float, bias: float) -> dict[str, object]:
            comparison = {
                statistic: {
                    component: value
                    for component in ("s", "tx", "ty")
                }
                for statistic, value in (
                    ("bias", bias),
                    ("mae", abs(bias)),
                    ("rmse", rmse),
                )
            }
            stats = {"min": 1.0, "mean": 2.0, "max": 3.0}
            return {
                "valid_hand_frames": weight,
                "pred_cam_vs_gt": comparison,
                "pred_cam_s_stats": stats,
                "gt_pred_cam_s_stats": stats,
            }

        result = aggregate_pred_cam_diagnostics(
            [row(1, 1.0, -1.0), row(3, 3.0, 1.0)]
        )
        self.assertAlmostEqual(
            result["pred_cam_vs_gt"]["rmse"]["s"],
            (7.0**0.5),
        )
        self.assertAlmostEqual(
            result["pred_cam_vs_gt"]["bias"]["s"],
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
