from __future__ import annotations

import math
import unittest

import torch

from model.gen_hand import maybe_augment_camera_condition_noise


class CameraConditionNoiseAugmentationTest(unittest.TestCase):
    def test_disabled_and_eval_batches_stay_clean(self):
        rotation = torch.zeros(2, 3, 6)
        translation = torch.zeros(2, 3, 3)
        batch = {
            "f_cam_angvel": rotation.clone(),
            "f_cam_tvel": translation.clone(),
        }

        self.assertFalse(
            maybe_augment_camera_condition_noise(
                batch,
                {"enabled": False},
                training=True,
            )
        )
        self.assertFalse(
            maybe_augment_camera_condition_noise(
                batch,
                {
                    "enabled": True,
                    "probability": 1.0,
                    "severity_distribution": "uniform",
                    "rotation_6d_std_range": [1.0, 1.0],
                    "translation_std_m_range": [1.0, 1.0],
                },
                training=False,
            )
        )
        torch.testing.assert_close(batch["f_cam_angvel"], rotation)
        torch.testing.assert_close(batch["f_cam_tvel"], translation)

    def test_add_noise_probability_is_sampled_per_sequence(self):
        torch.manual_seed(7)
        batch = {
            "f_cam_angvel": torch.zeros(512, 4, 6),
            "f_cam_tvel": torch.zeros(512, 4, 3),
        }
        cfg = {
            "enabled": True,
            "probability": 0.5,
            "severity_distribution": "uniform",
            "rotation_6d_std_range": [0.1, 0.2],
            "translation_std_m_range": [0.2, 0.4],
        }

        self.assertTrue(
            maybe_augment_camera_condition_noise(batch, cfg, training=True)
        )
        applied = batch["camera_condition_noise_applied"]
        self.assertTrue(bool((~applied).any()))
        self.assertTrue(bool(applied.any()))
        torch.testing.assert_close(
            batch["f_cam_angvel"][~applied],
            torch.zeros_like(batch["f_cam_angvel"][~applied]),
        )
        torch.testing.assert_close(
            batch["f_cam_tvel"][~applied],
            torch.zeros_like(batch["f_cam_tvel"][~applied]),
        )
        self.assertGreater(
            float(batch["f_cam_angvel"][applied].abs().sum()),
            0.0,
        )
        self.assertGreater(
            float(batch["f_cam_tvel"][applied].abs().sum()),
            0.0,
        )

    def test_log_uniform_severity_is_continuous_and_coupled(self):
        torch.manual_seed(17)
        batch = {
            "f_cam_angvel": torch.zeros(128, 2, 6),
            "f_cam_tvel": torch.zeros(128, 2, 3),
        }
        cfg = {
            "enabled": True,
            "probability": 1.0,
            "severity_distribution": "log_uniform",
            "rotation_6d_std_range": [0.01, 0.06],
            "translation_std_m_range": [0.005, 0.05],
        }
        maybe_augment_camera_condition_noise(batch, cfg, training=True)

        severity = batch["camera_condition_noise_severity"]
        rotation_std = batch["camera_condition_noise_rotation_6d_std"]
        translation_std = batch["camera_condition_noise_translation_std_m"]
        self.assertTrue(bool(((severity >= 0.0) & (severity < 1.0)).all()))
        self.assertGreater(int(torch.unique(rotation_std).numel()), 100)
        torch.testing.assert_close(
            rotation_std,
            torch.exp(
                math.log(0.01)
                + severity * (math.log(0.06) - math.log(0.01))
            ),
        )
        torch.testing.assert_close(
            translation_std,
            torch.exp(
                math.log(0.005)
                + severity * (math.log(0.05) - math.log(0.005))
            ),
        )

    def test_cached_noise_is_reused_across_branch_preparation(self):
        torch.manual_seed(11)
        clean_rotation = torch.ones(3, 2, 6)
        clean_translation = torch.ones(3, 2, 3)
        batch = {
            "f_cam_angvel": clean_rotation.clone(),
            "f_cam_tvel": clean_translation.clone(),
        }
        cfg = {
            "enabled": True,
            "probability": 1.0,
            "severity_distribution": "uniform",
            "rotation_6d_std_range": [0.1, 0.1],
            "translation_std_m_range": [0.2, 0.2],
        }

        maybe_augment_camera_condition_noise(batch, cfg, training=True)
        first_rotation_noise = batch["f_cam_angvel"] - clean_rotation
        first_translation_noise = batch["f_cam_tvel"] - clean_translation

        batch["f_cam_angvel"] = clean_rotation.clone()
        batch["f_cam_tvel"] = clean_translation.clone()
        maybe_augment_camera_condition_noise(batch, cfg, training=True)

        torch.testing.assert_close(
            batch["f_cam_angvel"] - clean_rotation,
            first_rotation_noise,
        )
        torch.testing.assert_close(
            batch["f_cam_tvel"] - clean_translation,
            first_translation_noise,
        )

    def test_invalid_mixture_is_rejected(self):
        batch = {
            "f_cam_angvel": torch.zeros(1, 2, 6),
            "f_cam_tvel": torch.zeros(1, 2, 3),
        }
        cfg = {
            "enabled": True,
            "probability": 1.5,
            "severity_distribution": "uniform",
            "rotation_6d_std_range": [0.0, 0.1],
            "translation_std_m_range": [0.0, 0.1],
        }
        with self.assertRaisesRegex(ValueError, "probability must be"):
            maybe_augment_camera_condition_noise(batch, cfg, training=True)


if __name__ == "__main__":
    unittest.main()
