from __future__ import annotations

import unittest

import torch

from script.eval_metrics.ablate_detector_bbox_hamer_scale import (
    merge_hamer_features,
    scale_detector_sample,
)


class DetectorBboxHamerScaleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sample = {
            "bbx_xys": torch.tensor(
                [
                    [[10.0, 20.0, 40.0], [30.0, 50.0, 0.0]],
                    [[11.0, 21.0, 60.0], [31.0, 51.0, 80.0]],
                ]
            ),
            "f_imgseq": torch.zeros(2, 2, 1024),
            "mask": {
                "has_bbx_mask": torch.tensor(
                    [[True, False], [True, True]]
                ),
                "has_f_imgseq_mask": torch.tensor(
                    [[True, False], [True, True]]
                ),
            },
        }

    def test_scale_changes_only_valid_sizes(self) -> None:
        scaled = scale_detector_sample(self.sample, 1.2)
        torch.testing.assert_close(
            scaled["bbx_xys"][..., :2],
            self.sample["bbx_xys"][..., :2],
        )
        torch.testing.assert_close(
            scaled["bbx_xys"][..., 2],
            torch.tensor([[48.0, 0.0], [72.0, 96.0]]),
        )
        self.assertTrue(
            torch.equal(
                scaled["mask"]["has_bbx_mask"],
                self.sample["mask"]["has_bbx_mask"],
            )
        )
        torch.testing.assert_close(
            self.sample["bbx_xys"][..., 2],
            torch.tensor([[40.0, 0.0], [60.0, 80.0]]),
        )

    def test_merge_preserves_masks_and_replaces_features(self) -> None:
        scaled = scale_detector_sample(self.sample, 0.8)
        features = torch.randn(2, 2, 1024)
        payload = {
            "f_imgseq": features,
            "has_bbx_mask": self.sample["mask"]["has_bbx_mask"].clone(),
            "has_f_imgseq_mask": self.sample["mask"][
                "has_f_imgseq_mask"
            ].clone(),
        }
        merged = merge_hamer_features(scaled, payload)
        torch.testing.assert_close(merged["f_imgseq"], features)
        self.assertTrue(
            torch.equal(
                merged["mask"]["has_bbx_mask"],
                self.sample["mask"]["has_bbx_mask"],
            )
        )
        self.assertTrue(
            torch.equal(
                merged["mask"]["has_f_imgseq_mask"],
                self.sample["mask"]["has_f_imgseq_mask"],
            )
        )

    def test_merge_rejects_feature_mask_drift(self) -> None:
        scaled = scale_detector_sample(self.sample, 1.2)
        changed_mask = self.sample["mask"]["has_f_imgseq_mask"].clone()
        changed_mask[0, 0] = False
        payload = {
            "f_imgseq": torch.zeros(2, 2, 1024),
            "has_bbx_mask": self.sample["mask"]["has_bbx_mask"].clone(),
            "has_f_imgseq_mask": changed_mask,
        }
        with self.assertRaisesRegex(RuntimeError, "unmatched comparison"):
            merge_hamer_features(scaled, payload)

    def test_invalid_multiplier_is_rejected(self) -> None:
        for multiplier in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(multiplier=multiplier):
                with self.assertRaises(ValueError):
                    scale_detector_sample(self.sample, multiplier)


if __name__ == "__main__":
    unittest.main()
