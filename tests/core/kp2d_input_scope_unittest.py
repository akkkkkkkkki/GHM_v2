"""CPU tests for source/task-scoped kp2d conditioning."""

from __future__ import annotations

import unittest

import torch
from hydra import compose, initialize_config_dir

from model.gen_hand import GENHAND
from script.config_utils import ROOT_DIR, maybe_merge_experiment_config


EXPERIMENT = (
    "0917_sliding10_no_latentact_kp2d_reconstruction"
)


def make_model(*, disable_reconstruction=False):
    model = GENHAND.__new__(GENHAND)
    torch.nn.Module.__init__(model)
    model.model_cfg = {
        "disable_kp2d_in_reconstruction": disable_reconstruction,
    }
    return model


def make_batch(flags=(True, False, True)):
    return {
        "B": len(flags),
        "device": torch.device("cpu"),
        "is_reconstruction_source": torch.tensor(flags, dtype=torch.bool),
    }


class Kp2dInputScopePolicyTest(unittest.TestCase):
    def setUp(self):
        self.available = torch.ones(3, 4, dtype=torch.bool)
        self.batch = make_batch()

    def apply(self, scope, *, train=True, task_mode=None, model=None):
        model = model or make_model()
        return model._apply_kp2d_input_scope(
            self.available,
            self.batch,
            train=train,
            task_mode=task_mode,
            scope=scope,
        )

    def test_reconstruction_scope_selects_only_reconstruction_training_sources(self):
        result = self.apply("reconstruction")
        self.assertTrue(result[[0, 2]].all())
        self.assertFalse(result[1].any())

    def test_reconstruction_scope_requires_explicit_source_identity(self):
        del self.batch["is_reconstruction_source"]
        with self.assertRaisesRegex(KeyError, "is_reconstruction_source"):
            self.apply("reconstruction")

    def test_all_and_legacy_preserve_training_availability(self):
        for scope in ("all", "legacy"):
            with self.subTest(scope=scope):
                torch.testing.assert_close(self.apply(scope), self.available)

    def test_none_disables_every_training_sample(self):
        self.assertFalse(self.apply("none").any())

    def test_generation_inference_requires_all_scope(self):
        for scope in ("legacy", "reconstruction", "none"):
            with self.subTest(scope=scope):
                self.assertFalse(
                    self.apply(
                        scope,
                        train=False,
                        task_mode="generation",
                    ).any()
                )
        torch.testing.assert_close(
            self.apply("all", train=False, task_mode="generation"),
            self.available,
        )

    def test_reconstruction_inference_respects_legacy_disable_switch(self):
        enabled = self.apply(
            "reconstruction", train=False, task_mode="reconstruction"
        )
        torch.testing.assert_close(enabled, self.available)
        disabled = self.apply(
            "all",
            train=False,
            task_mode="reconstruction",
            model=make_model(disable_reconstruction=True),
        )
        self.assertFalse(disabled.any())

    def test_invalid_scope_fails(self):
        with self.assertRaisesRegex(ValueError, "kp2d_input_scope"):
            self.apply("sometimes")


class Kp2dInputScopeRecipeTest(unittest.TestCase):
    def test_recipe_is_non_routed_and_enables_noisy_reconstruction_kp2d(self):
        with initialize_config_dir(
            version_base="1.3", config_dir=str(ROOT_DIR / "conf")
        ):
            defaults = compose(config_name="config")
        cfg = maybe_merge_experiment_config(defaults, EXPERIMENT)

        self.assertFalse(cfg.model.model_cfg.generation_sources_diffusion_only)
        self.assertFalse(cfg.model.model_cfg.disable_kp2d_in_reconstruction)
        condition = cfg.model.model_cfg.condition_mask
        self.assertEqual(str(condition.kp2d_input_scope), "reconstruction")
        self.assertEqual(float(condition.mask_2d_prob.regression), 0.5)
        self.assertEqual(float(condition.mask_2d_prob.diffusion), 0.5)
        self.assertEqual(float(condition.kp2d_joint_mask_prob), 0.03)
        self.assertEqual(float(condition.kp2d_noise_scale), 0.01)
        self.assertEqual(
            float(cfg.model.pipeline.model_cfg.denoiser.mlp_ratio), 8.0
        )
        self.assertEqual(int(cfg.train.batch_size), 16)
        self.assertEqual(int(cfg.train.accumulate_grad_batches), 1)
        scheduler = cfg.scheduler.scheduler
        self.assertEqual(
            str(scheduler._target_),
            "model.utils.lr_scheduler.LinearWarmupClampedCosineAnnealingLR",
        )
        self.assertEqual(int(scheduler.T_max), 200000)
        self.assertEqual(float(scheduler.eta_min), 0.00005)
        # The scheduler class defaults match the referenced 0912 recipe.
        self.assertNotIn("warmup_steps", scheduler)
        self.assertNotIn("warmup_start_lr", scheduler)
        self.assertEqual(str(cfg.scheduler.interval), "step")
        source_names = [
            str(source.name) for source in cfg.data.train_sources
        ]
        self.assertNotIn("text120_ego_holoassist", source_names)
        self.assertIn(
            "text120_ego_holoassist_no_latentact_tasks_test",
            source_names,
        )


if __name__ == "__main__":
    unittest.main()
