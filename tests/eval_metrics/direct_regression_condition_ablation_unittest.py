#!/usr/bin/env python
"""Tests for explicit reconstruction input ablations."""

from __future__ import annotations

import unittest

import torch

from script.eval_metrics.direct_regression import (
    apply_reconstruction_condition_ablation,
)


class ReconstructionConditionAblationTest(unittest.TestCase):
    def test_geometric_only_keeps_kp2d_bbox_and_camera(self) -> None:
        batch = {
            "f_imgseq": torch.ones(1, 3, 2, 4),
            "kp2d": torch.ones(1, 3, 2, 21, 2),
            "bbx_xys": torch.ones(1, 3, 2, 3),
            "cam_angvel": torch.ones(1, 3, 6),
            "cam_tvel": torch.ones(1, 3, 3),
            "first_img": torch.ones(1, 5, 7, 3),
            "xyzmap": torch.ones(1, 5, 7, 3),
            "mask": {
                "has_img_mask": torch.ones(1, 3, dtype=torch.bool),
                "has_bbx_mask": torch.ones(1, 3, 2, dtype=torch.bool),
                "has_f_imgseq_mask": torch.ones(1, 3, 2, dtype=torch.bool),
            },
        }

        contract = apply_reconstruction_condition_ablation(
            batch,
            disable_f_imgseq=True,
            disable_scene=True,
        )

        self.assertFalse(contract["f_imgseq"])
        self.assertFalse(contract["scene"])
        self.assertTrue(contract["kp2d"])
        self.assertTrue(contract["cliffcam"])
        self.assertTrue(contract["camera"])
        self.assertFalse(bool(batch["f_imgseq"].any()))
        self.assertFalse(bool(batch["mask"]["has_f_imgseq_mask"].any()))
        self.assertNotIn("first_img", batch)
        self.assertNotIn("xyzmap", batch)
        self.assertFalse(bool(batch["condition_mask"]["has_scene_mask"].any()))
        self.assertTrue(bool(batch["kp2d"].all()))
        self.assertTrue(bool(batch["bbx_xys"].all()))
        self.assertTrue(bool(batch["cam_angvel"].all()))
        self.assertTrue(bool(batch["cam_tvel"].all()))


if __name__ == "__main__":
    unittest.main()
