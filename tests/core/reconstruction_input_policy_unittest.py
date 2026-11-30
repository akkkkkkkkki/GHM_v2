"""CPU tests for the reconstruction wrist/MANO0 input contract."""
import unittest
from pathlib import Path
import sys

import torch
from torch import nn
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.gen_hand import GENHAND
from script.config_utils import maybe_merge_experiment_config


def make_model(enabled=True):
    model = GENHAND.__new__(GENHAND)
    nn.Module.__init__(model)
    model.model_cfg = {"disable_wrist_in_reconstruction": enabled}
    return model


class ReconstructionWristPolicyTest(unittest.TestCase):
    def setUp(self):
        self.available = torch.ones(3, 4, 2, dtype=torch.bool)
        self.batch = {
            "B": 3,
            "device": torch.device("cpu"),
            "is_reconstruction_source": torch.tensor([True, False, True]),
        }

    def apply(self, model, *, train, task_mode):
        return model._apply_reconstruction_wrist_policy(
            self.available, self.batch, train=train, task_mode=task_mode
        )

    def test_training_masks_only_explicit_reconstruction_sources(self):
        result = self.apply(make_model(), train=True, task_mode=None)
        self.assertFalse(result[[0, 2]].any())
        self.assertTrue(result[1].all())

    def test_training_does_not_guess_when_source_marker_is_missing(self):
        del self.batch["is_reconstruction_source"]
        result = self.apply(make_model(), train=True, task_mode=None)
        torch.testing.assert_close(result, self.available)

    def test_reconstruction_inference_masks_every_sample(self):
        self.assertFalse(
            self.apply(make_model(), train=False, task_mode="reconstruction").any()
        )

    def test_generation_and_generation_wrist_are_unchanged(self):
        for task in ("generation", "generation_wrist"):
            with self.subTest(task=task):
                torch.testing.assert_close(
                    self.apply(make_model(), train=False, task_mode=task),
                    self.available,
                )

    def test_training_opt_out_preserves_legacy_behavior(self):
        torch.testing.assert_close(
            self.apply(make_model(False), train=True, task_mode=None),
            self.available,
        )

    def test_training_opt_out_does_not_change_reconstruction_eval_contract(self):
        self.assertFalse(
            self.apply(
                make_model(False), train=False, task_mode="reconstruction"
            ).any()
        )

    def test_bad_training_marker_shape_fails(self):
        self.batch["is_reconstruction_source"] = torch.ones(3, 1, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "is_reconstruction_source"):
            self.apply(make_model(), train=True, task_mode=None)

    def test_experiment_changes_only_reconstruction_input_switches_over_0906(self):
        with initialize_config_dir(
            version_base="1.3", config_dir=str(ROOT / "conf")
        ):
            root = compose(config_name="config")
        base = maybe_merge_experiment_config(
            root, "0906_xperience_no_show3d_sliding10_frame_scene"
        )
        experiment = maybe_merge_experiment_config(
            root,
            "0910_xperience_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0",
        )
        self.assertTrue(experiment.model.model_cfg.disable_wrist_in_reconstruction)
        self.assertTrue(experiment.model.model_cfg.disable_mano0_in_reconstruction)
        experiment.model.model_cfg.disable_wrist_in_reconstruction = (
            base.model.model_cfg.disable_wrist_in_reconstruction
        )
        experiment.model.model_cfg.disable_mano0_in_reconstruction = (
            base.model.model_cfg.disable_mano0_in_reconstruction
        )
        self.assertEqual(experiment, base)

    def test_xp_holoassist_and_neither_data_variants_are_exact(self):
        with initialize_config_dir(
            version_base="1.3", config_dir=str(ROOT / "conf")
        ):
            root = compose(config_name="config")
        experiment_names = {
            "xp": "0910_xperience_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0",
            "xp_holo": "0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0",
            "neither": "0910_no_xp_no_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0",
        }
        configs = {
            key: maybe_merge_experiment_config(root, name)
            for key, name in experiment_names.items()
        }

        for name, cfg in configs.items():
            with self.subTest(experiment=name):
                self.assertEqual(
                    cfg.model.pipeline.endecoder.encode_type,
                    "cam0_prev_go_abs_transl",
                )
                self.assertEqual(cfg.train.batch_size, 16)
                self.assertTrue(
                    cfg.model.model_cfg.disable_wrist_in_reconstruction
                )
                self.assertTrue(
                    cfg.model.model_cfg.disable_mano0_in_reconstruction
                )
                source_names = [str(source.name) for source in cfg.data.train_sources]
                self.assertFalse(any("show3d" in source for source in source_names))

        # Data is the only intended difference among these three recipes.
        reference = OmegaConf.to_container(configs["xp"], resolve=True)
        for name in ("xp_holo", "neither"):
            candidate = OmegaConf.to_container(configs[name], resolve=True)
            candidate.pop("data")
            expected = dict(reference)
            expected.pop("data")
            self.assertEqual(candidate, expected)

        xp_names = [str(source.name) for source in configs["xp"].data.train_sources]
        xp_holo_names = [
            str(source.name) for source in configs["xp_holo"].data.train_sources
        ]
        neither_names = [
            str(source.name) for source in configs["neither"].data.train_sources
        ]
        self.assertEqual(xp_holo_names, [*xp_names, "text120_ego_holoassist"])
        self.assertEqual(
            neither_names,
            [name for name in xp_names if name != "text120_ego_xperience"],
        )
        self.assertIn("text120_ego_xperience", xp_holo_names)
        self.assertNotIn("text120_ego_holoassist", neither_names)
        self.assertNotIn("text120_ego_xperience", neither_names)

        holo = configs["xp_holo"].data.train_sources[-1]
        self.assertEqual(holo.name, "text120_ego_holoassist")
        self.assertEqual(holo.max_frames, 120)
        self.assertEqual(holo.text_stripped_prob, 0.5)
        self.assertEqual(holo.epoch_sample_rate, 1.0)
        self.assertEqual(
            [
                (str(choice.name), choice.probability, choice.required)
                for choice in holo.visual_condition.choices
            ],
            [("yolo", 0.5, True), ("gt_aug", 0.5, True)],
        )
        self.assertEqual(
            configs["xp_holo"].data.sliding_scene.sources[
                "text120_ego_holoassist"
            ].backend,
            "existing_static",
        )
        self.assertNotIn("xp", configs["neither"].data.sliding_scene.roots)
        self.assertNotIn(
            "text120_ego_xperience",
            configs["neither"].data.sliding_scene.sources,
        )


class ReconstructionMano0PolicyTest(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.model.model_cfg["disable_mano0_in_reconstruction"] = True
        self.model.mano0_empty_token = nn.Parameter(
            torch.full((1, 2, 4), -7.0)
        )
        self.original = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
        self.batch = {
            "B": 3,
            "device": torch.device("cpu"),
            "is_reconstruction_source": torch.tensor([True, False, True]),
            "mano0_tokens": self.original.clone(),
            "mano0_input_mask": torch.ones(3, 2, dtype=torch.bool),
        }

    def apply(self, *, train, task_mode):
        self.model._apply_reconstruction_mano0_policy(
            self.batch, train=train, task_mode=task_mode
        )

    def test_training_masks_only_explicit_reconstruction_sources(self):
        self.apply(train=True, task_mode=None)
        torch.testing.assert_close(
            self.batch["mano0_tokens"][[0, 2]],
            torch.full((2, 2, 4), -7.0),
        )
        torch.testing.assert_close(self.batch["mano0_tokens"][1], self.original[1])
        self.assertFalse(self.batch["mano0_input_mask"][[0, 2]].any())
        self.assertTrue(self.batch["mano0_input_mask"][1].all())

    def test_reconstruction_inference_masks_all_samples_even_without_opt_in(self):
        self.model.model_cfg["disable_mano0_in_reconstruction"] = False
        self.apply(train=False, task_mode="reconstruction")
        torch.testing.assert_close(
            self.batch["mano0_tokens"], torch.full((3, 2, 4), -7.0)
        )
        self.assertFalse(self.batch["mano0_input_mask"].any())

    def test_generation_is_unchanged(self):
        self.apply(train=False, task_mode="generation")
        torch.testing.assert_close(self.batch["mano0_tokens"], self.original)
        self.assertTrue(self.batch["mano0_input_mask"].all())

    def test_training_without_marker_is_unchanged(self):
        del self.batch["is_reconstruction_source"]
        self.apply(train=True, task_mode=None)
        torch.testing.assert_close(self.batch["mano0_tokens"], self.original)
        self.assertTrue(self.batch["mano0_input_mask"].all())


if __name__ == "__main__":
    unittest.main()
