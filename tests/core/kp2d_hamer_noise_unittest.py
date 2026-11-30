"""CPU tests for structured HaMeR-like kp2d augmentation."""

from __future__ import annotations

import unittest

import torch
from hydra import compose, initialize_config_dir

from model.gen_hand import GENHAND
from script.config_utils import ROOT_DIR, maybe_merge_experiment_config


EXPERIMENT = "0919_sliding10_no_latentact_kp2d_hamer_noise_finetune"


class Kp2dHamerNoiseTest(unittest.TestCase):
    def inputs(self):
        x = torch.arange(1 * 4 * 2 * 21 * 2, dtype=torch.float32).reshape(
            1, 4, 2, 21, 2
        )
        visible = torch.ones(1, 4, 2, 21, dtype=torch.bool)
        bbox = torch.full((1, 4, 2), 100.0)
        return x, visible, bbox

    def test_empty_config_is_identity(self):
        x, visible, bbox = self.inputs()
        actual, actual_visible = GENHAND.augment_kp2d_observations(
            x, visible, bbox, {}
        )
        torch.testing.assert_close(actual, x)
        torch.testing.assert_close(actual_visible, visible)

    def test_hand_translation_is_shared_by_all_joints(self):
        torch.manual_seed(7)
        x, visible, bbox = self.inputs()
        actual, _ = GENHAND.augment_kp2d_observations(
            x,
            visible,
            bbox,
            {"kp2d_hand_translation_scale": 0.1, "kp2d_temporal_rho": 0.8},
        )
        offset = actual - x
        torch.testing.assert_close(
            offset,
            offset[..., :1, :].expand_as(offset),
            rtol=1e-5,
            atol=2e-5,
        )

    def test_scale_preserves_wrist_and_is_uniform_within_hand(self):
        torch.manual_seed(11)
        x, visible, bbox = self.inputs()
        actual, _ = GENHAND.augment_kp2d_observations(
            x,
            visible,
            bbox,
            {"kp2d_hand_scale_log_std": 0.2, "kp2d_temporal_rho": 0.5},
        )
        torch.testing.assert_close(actual[..., 0, :], x[..., 0, :])
        before = x[..., 1:, :] - x[..., :1, :]
        after = actual[..., 1:, :] - actual[..., :1, :]
        ratio = after / before
        torch.testing.assert_close(ratio, ratio[..., :1, :1].expand_as(ratio))

    def test_full_occlusion_hides_all_joints(self):
        x, visible, bbox = self.inputs()
        _, actual_visible = GENHAND.augment_kp2d_observations(
            x, visible, bbox, {"kp2d_occlusion_prob": 1.0}
        )
        self.assertFalse(bool(actual_visible.any()))

    def test_full_hand_dropout_hides_all_joints_for_each_hand(self):
        x, visible, bbox = self.inputs()
        _, actual_visible = GENHAND.augment_kp2d_observations(
            x, visible, bbox, {"kp2d_hand_dropout_prob": 1.0}
        )
        self.assertFalse(bool(actual_visible.any()))

    def test_recipe_enables_all_structured_corruptions(self):
        with initialize_config_dir(
            version_base="1.3", config_dir=str(ROOT_DIR / "conf")
        ):
            defaults = compose(config_name="config")
        cfg = maybe_merge_experiment_config(defaults, EXPERIMENT)
        condition = cfg.model.model_cfg.condition_mask
        self.assertGreater(float(condition.kp2d_noise_scale), 0.01)
        self.assertGreater(float(condition.kp2d_hand_translation_scale), 0.0)
        self.assertGreater(float(condition.kp2d_hand_scale_log_std), 0.0)
        self.assertGreater(float(condition.kp2d_outlier_prob), 0.0)
        self.assertGreater(float(condition.kp2d_outlier_scale), 0.0)
        self.assertGreater(float(condition.kp2d_occlusion_prob), 0.0)
        self.assertGreater(float(condition.kp2d_temporal_rho), 0.0)


if __name__ == "__main__":
    unittest.main()
