"""CPU tests for whole-sample f_imgseq dropout conditioned on kept kp2d."""

from __future__ import annotations

import unittest

import torch
from hydra import compose, initialize_config_dir

from model.gen_hand import GENHAND
from script.config_utils import ROOT_DIR, maybe_merge_experiment_config


EXPERIMENT = "0918_sliding10_no_latentact_kp2d_cond_imgdrop_p50"


class Kp2dConditionedImgseqDropoutTest(unittest.TestCase):
    def test_drops_imgseq_only_where_kp2d_is_kept(self):
        f_imgseq = torch.ones(4, 3, 2, dtype=torch.bool)
        kp2d = torch.tensor(
            [
                [False, False, False],
                [True, True, True],
                [False, True, False],
                [False, False, False],
            ],
            dtype=torch.bool,
        )
        result = GENHAND.apply_kp2d_conditioned_f_imgseq_dropout(
            f_imgseq, kp2d, 1.0
        )
        self.assertTrue(bool(result[[0, 3]].all()))
        self.assertFalse(bool(result[[1, 2]].any()))

    def test_zero_probability_preserves_original_mask(self):
        f_imgseq = torch.tensor(
            [[[True, False], [False, True]]], dtype=torch.bool
        )
        kp2d = torch.ones(1, 2, dtype=torch.bool)
        result = GENHAND.apply_kp2d_conditioned_f_imgseq_dropout(
            f_imgseq, kp2d, 0.0
        )
        torch.testing.assert_close(result, f_imgseq)

    def test_invalid_probability_fails(self):
        with self.assertRaisesRegex(ValueError, "must be in"):
            GENHAND.apply_kp2d_conditioned_f_imgseq_dropout(
                torch.ones(1, 2, dtype=torch.bool),
                torch.ones(1, 2, dtype=torch.bool),
                1.1,
            )

    def test_recipe_keeps_scene_and_uses_p50_in_both_training_modes(self):
        with initialize_config_dir(
            version_base="1.3", config_dir=str(ROOT_DIR / "conf")
        ):
            defaults = compose(config_name="config")
        cfg = maybe_merge_experiment_config(defaults, EXPERIMENT)
        condition = cfg.model.model_cfg.condition_mask

        self.assertEqual(str(condition.kp2d_input_scope), "reconstruction")
        for mode in ("regression", "diffusion"):
            self.assertEqual(float(condition.mask_2d_prob[mode]), 0.5)
            self.assertEqual(
                float(condition.mask_f_imgseq_when_kp2d_kept_prob[mode]), 0.5
            )
            self.assertEqual(float(condition.mask_scene_prob[mode]), 0.0)
            self.assertEqual(float(condition.mask_text_scene_prob[mode]), 0.0)
        self.assertEqual(int(cfg.train.batch_size), 16)
        self.assertEqual(int(cfg.train.accumulate_grad_batches), 1)


if __name__ == "__main__":
    unittest.main()
