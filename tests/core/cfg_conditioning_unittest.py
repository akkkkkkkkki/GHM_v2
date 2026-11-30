from __future__ import annotations

import unittest

import torch
from hydra import compose, initialize_config_dir

from model.gen_hand import (
    GENERATION_CFG_STATE_INELIGIBLE,
    GENERATION_CFG_STATE_SCENE_ONLY,
    GENERATION_CFG_STATE_TEXT_SCENE,
    GENERATION_CFG_STATE_TEXT_WRIST_SCENE,
    build_cfg_uncond_exists,
    sample_generation_cfg_state_ids,
)
from script.config_utils import ROOT_DIR, maybe_merge_experiment_config
from script.joint_infill_training_unittest import fixture
from script.relative_camera_regularization_unittest import _mask_config


EXPERIMENT = "0917_sliding10_no_latentact_cfg_joint_finetune"


def experiment_config(name=None):
    with initialize_config_dir(
        version_base="1.3", config_dir=str(ROOT_DIR / "conf")
    ):
        defaults = compose(config_name="config")
    return maybe_merge_experiment_config(defaults, name)


def structured_mask_config(state_name):
    cfg = _mask_config(no_text_regression=0.0, no_text_diffusion=0.0)
    probabilities = {
        "text_scene": 0.0,
        "text_wrist_scene": 0.0,
        "scene_only": 0.0,
    }
    probabilities[state_name] = 1.0
    cfg["generation_cfg_states"] = {
        "enabled": True,
        **probabilities,
    }
    return cfg


def run_structured_state(state_name, *, preserve=(), consistent=True):
    model, batch = fixture()
    batch["has_text"] = torch.tensor([True, False, True, False])
    batch["scene_tokens"] = torch.ones(4, 2, 2, 3)
    model.pipeline.args.cfg_consistent_uncond_features = consistent
    model.pipeline.args.cfg_preserve_in_uncond = list(preserve)
    model.prepare_batch(batch, mode="diffusion")
    return model.create_condition_mask(
        batch,
        structured_mask_config(state_name),
        "diffusion",
        train=True,
    )


class GenerationCfgStateSamplingTest(unittest.TestCase):
    def test_probability_boundaries_and_ineligible_samples(self):
        eligible = torch.tensor([True, True, True, False])
        state_ids = sample_generation_cfg_state_ids(
            eligible,
            {
                "text_scene": 0.55,
                "text_wrist_scene": 0.30,
                "scene_only": 0.15,
            },
            random_values=torch.tensor([0.0, 0.55, 0.85, 0.2]),
        )
        self.assertEqual(
            state_ids.tolist(),
            [
                GENERATION_CFG_STATE_TEXT_SCENE,
                GENERATION_CFG_STATE_TEXT_WRIST_SCENE,
                GENERATION_CFG_STATE_SCENE_ONLY,
                GENERATION_CFG_STATE_INELIGIBLE,
            ],
        )

    def test_invalid_probability_sum_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must sum to 1"):
            sample_generation_cfg_state_ids(
                torch.tensor([True]),
                {
                    "text_scene": 0.5,
                    "text_wrist_scene": 0.3,
                    "scene_only": 0.1,
                },
            )

    def test_uncond_existence_preserve_is_explicit(self):
        conditional = {
            "wrist": torch.ones(2, 3, 2, dtype=torch.bool),
            "f_imgseq": torch.ones(2, 3, 2, dtype=torch.bool),
        }
        joint = build_cfg_uncond_exists(
            conditional, consistent_features=True, preserve=[]
        )
        self.assertFalse(bool(joint["wrist"].any()))
        self.assertFalse(bool(joint["f_imgseq"].any()))
        text_only = build_cfg_uncond_exists(
            conditional, consistent_features=True, preserve=["wrist"]
        )
        torch.testing.assert_close(text_only["wrist"], conditional["wrist"])
        self.assertFalse(bool(text_only["f_imgseq"].any()))


class GenerationCfgIntegratedMaskTest(unittest.TestCase):
    def test_default_off_switch_preserves_legacy_uncond_features(self):
        legacy = run_structured_state(
            "text_wrist_scene", consistent=False
        )
        generation = torch.tensor([True, False, True, False])
        self.assertGreater(float(legacy["f_uncond"][generation].abs().sum()), 0.0)

    def test_text_scene_disables_visual_and_wrist_on_generation_only(self):
        output = run_structured_state("text_scene")
        generation = torch.tensor([True, False, True, False])
        masks = output["condition_mask"]
        self.assertEqual(
            masks["generation_cfg_state"].tolist(),
            [
                GENERATION_CFG_STATE_TEXT_SCENE,
                GENERATION_CFG_STATE_INELIGIBLE,
                GENERATION_CFG_STATE_TEXT_SCENE,
                GENERATION_CFG_STATE_INELIGIBLE,
            ],
        )
        self.assertFalse(bool(masks["has_f_imgseq_input_mask"][generation].any()))
        self.assertFalse(bool(masks["has_cliffcam_input_mask"][generation].any()))
        self.assertFalse(bool(masks["has_wrist_input_mask"][generation].any()))
        self.assertTrue(bool(output["has_text_sample"][generation].all()))
        self.assertTrue(bool(output["has_scene_sample"][generation].all()))
        self.assertTrue(bool(masks["has_f_imgseq_input_mask"][~generation].all()))
        torch.testing.assert_close(output["f_uncond"], torch.zeros_like(output["f_uncond"]))

    def test_text_wrist_state_and_optional_text_only_guidance(self):
        joint = run_structured_state("text_wrist_scene")
        generation = torch.tensor([True, False, True, False])
        self.assertTrue(bool(
            joint["condition_mask"]["has_wrist_input_mask"][generation].all()
        ))
        torch.testing.assert_close(joint["f_uncond"], torch.zeros_like(joint["f_uncond"]))

        preserve = run_structured_state(
            "text_wrist_scene", preserve=["wrist"]
        )
        self.assertGreater(float(preserve["f_uncond"][generation].abs().sum()), 0.0)

    def test_scene_only_is_the_generation_uncond_training_state(self):
        output = run_structured_state("scene_only")
        generation = torch.tensor([True, False, True, False])
        self.assertFalse(bool(output["has_text_sample"][generation].any()))
        self.assertTrue(bool(output["has_scene_sample"][generation].all()))
        self.assertFalse(bool(
            output["condition_mask"]["has_wrist_input_mask"][generation].any()
        ))


class GenerationCfgRecipeTest(unittest.TestCase):
    def test_defaults_are_legacy_and_new_recipe_is_opt_in(self):
        base = experiment_config()
        cfg = experiment_config(EXPERIMENT)
        self.assertFalse(
            base.model.model_cfg.condition_mask.generation_cfg_states.enabled
        )
        self.assertFalse(
            base.model.pipeline.args.cfg_consistent_uncond_features
        )
        self.assertFalse(base.model.pipeline.args.cfg_strict_text_uncond)

        state_cfg = cfg.model.model_cfg.condition_mask.generation_cfg_states
        self.assertTrue(state_cfg.enabled)
        self.assertAlmostEqual(
            float(state_cfg.text_scene)
            + float(state_cfg.text_wrist_scene)
            + float(state_cfg.scene_only),
            1.0,
        )
        self.assertTrue(cfg.model.pipeline.args.cfg_consistent_uncond_features)
        self.assertTrue(cfg.model.pipeline.args.cfg_strict_text_uncond)
        self.assertEqual(list(cfg.model.pipeline.args.cfg_preserve_in_uncond), [])
        self.assertTrue(cfg.model.model_cfg.generation_sources_diffusion_only)


if __name__ == "__main__":
    unittest.main()
