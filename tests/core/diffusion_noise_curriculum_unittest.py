from __future__ import annotations

import unittest

import torch
from hydra import compose, initialize_config_dir

from model.hand_diffusion import (
    HandDiffusion,
    _resolve_training_noise_curriculum,
)
from script.config_utils import ROOT_DIR, maybe_merge_experiment_config


EXPERIMENT = "0919_xperience_holoassist_full_big_low_noise_warmup"
BASE_EXPERIMENT = "0918_xperience_holoassist_full_big_lowt_joint_cfg"


def experiment_config(name):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT_DIR / "conf")):
        defaults = compose(config_name="config")
    return maybe_merge_experiment_config(defaults, name)


class _SentinelSampler:
    def __init__(self):
        self.calls = 0

    def sample(self, batch_size, device):
        self.calls += 1
        return (
            torch.full((batch_size,), 777, dtype=torch.long, device=device),
            torch.full((batch_size,), 3.0, device=device),
        )


def diffusion_fixture(curriculum):
    model = HandDiffusion.__new__(HandDiffusion)
    torch.nn.Module.__init__(model)
    model.training_noise_curriculum = curriculum
    model.schedule_sampler = _SentinelSampler()
    return model


class DiffusionNoiseCurriculumTest(unittest.TestCase):
    def test_warmup_samples_only_configured_low_noise_prefix(self):
        model = diffusion_fixture(
            {"enabled": True, "warmup_steps": 10000, "max_timestep": 199}
        )
        torch.manual_seed(7)
        t, weights, active = model._sample_training_timesteps(
            4096, torch.device("cpu"), {"_global_step": 9999}
        )
        self.assertTrue(active)
        self.assertGreaterEqual(int(t.min()), 0)
        self.assertLessEqual(int(t.max()), 199)
        torch.testing.assert_close(weights, torch.ones_like(weights))
        self.assertEqual(model.schedule_sampler.calls, 0)

    def test_boundary_restores_existing_sampler_exactly(self):
        model = diffusion_fixture(
            {"enabled": True, "warmup_steps": 10000, "max_timestep": 199}
        )
        t, weights, active = model._sample_training_timesteps(
            3, torch.device("cpu"), {"_global_step": 10000}
        )
        self.assertFalse(active)
        self.assertEqual(t.tolist(), [777, 777, 777])
        self.assertEqual(weights.tolist(), [3.0, 3.0, 3.0])
        self.assertEqual(model.schedule_sampler.calls, 1)

    def test_disabled_curriculum_preserves_existing_sampler(self):
        model = diffusion_fixture(
            {"enabled": False, "warmup_steps": 0, "max_timestep": 999}
        )
        _, _, active = model._sample_training_timesteps(
            2, torch.device("cpu"), {"_global_step": 0}
        )
        self.assertFalse(active)
        self.assertEqual(model.schedule_sampler.calls, 1)

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            _resolve_training_noise_curriculum(
                {
                    "training_noise_curriculum": {
                        "enabled": True,
                        "warmup_steps": 0,
                        "max_timestep": 199,
                    }
                },
                1000,
            )
        with self.assertRaisesRegex(ValueError, "must be in"):
            _resolve_training_noise_curriculum(
                {
                    "training_noise_curriculum": {
                        "enabled": True,
                        "warmup_steps": 10,
                        "max_timestep": 1000,
                    }
                },
                1000,
            )

    def test_recipe_is_an_exact_one_block_override(self):
        base = experiment_config(BASE_EXPERIMENT)
        cfg = experiment_config(EXPERIMENT)
        curriculum = cfg.model.pipeline.model_cfg.diffusion.training_noise_curriculum
        self.assertTrue(curriculum.enabled)
        self.assertEqual(int(curriculum.warmup_steps), 10000)
        self.assertEqual(int(curriculum.max_timestep), 199)

        cfg.model.pipeline.model_cfg.diffusion.training_noise_curriculum = (
            base.model.pipeline.model_cfg.diffusion.training_noise_curriculum
        )
        self.assertEqual(cfg, base)


if __name__ == "__main__":
    unittest.main()
