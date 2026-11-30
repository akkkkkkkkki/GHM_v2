from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from model.gen_hand import GENHAND
from script.config_utils import ROOT_DIR, maybe_merge_experiment_config


class _SyntheticEndecoder:
    motion_dim_per_hand = 1

    @staticmethod
    def encode(batch):
        return torch.zeros(batch["length"].shape[0], batch["T_w2c_raw"].shape[1], 2)


class _PadCameraFeature(nn.Module):
    def __init__(self, start: int, width: int, latent_dim: int = 9):
        super().__init__()
        self.start = start
        self.width = width
        self.latent_dim = latent_dim

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        output = values.new_zeros(*values.shape[:-1], self.latent_dim)
        output[..., self.start : self.start + self.width] = values
        return output


class _DropExistenceChannel(nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values[..., :-1]


def _make_model() -> GENHAND:
    model = GENHAND.__new__(GENHAND)
    nn.Module.__init__(model)
    model.train()
    model.timing = False
    model.model_cfg = {}
    model.camera_condition_mode = "relative_c0_pose"
    model.camera_condition_embedding_scale = 0.2
    model.normalizer_stats = {
        "f_cam_angvel": {
            "mean": torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            "std": torch.ones(6),
        },
        "f_cam_tvel": {
            "mean": torch.zeros(3),
            "std": torch.full((3,), 0.1),
        },
    }
    model.normalizer_clip = {
        "f_cam_angvel": 5.0,
        "f_cam_tvel": 5.0,
    }
    model.pipeline = SimpleNamespace(
        args=SimpleNamespace(
            in_attr=["f_cam_angvel", "f_cam_tvel", "f_imgseq"]
        )
    )
    model.endecoder = _SyntheticEndecoder()
    model.latent_dim = 9
    model.condition_source = {
        "image": ["f_imgseq"],
        "2d": [],
        "camera": ["f_cam_angvel", "f_cam_tvel"],
        "scene": [],
    }
    model.cam_angvel_embedder = _PadCameraFeature(0, 6)
    model.cam_tvel_embedder = _PadCameraFeature(6, 3)
    model.imgseq_embedder = nn.Identity()
    model.use_cond_exists_as_input = True
    model.cond_exists_embedder = nn.ModuleDict(
        {
            name: _DropExistenceChannel()
            for name in ("f_cam_angvel", "f_cam_tvel", "f_imgseq")
        }
    )
    model.full_image_condition_enabled = False
    model.scene_encoder = None
    model.use_text_encoder = False
    model.test_mode = "reconstruction"
    model.mano0_requires_no_f_imgseq = True

    # Keep this smoke focused on the real relative-camera prepare/mask/fusion
    # path without constructing the heavyweight image/scene/MANO frontends.
    model._maybe_refresh_online_hamer_features = lambda batch, mode: False
    model._maybe_refresh_full_image_features = lambda batch, mode: False
    model._maybe_refresh_online_da3_scene = lambda batch, mode: False
    model._apply_jointgt_target_overrides = lambda batch, target, mask: (target, mask)
    model._prepare_coordinate_fields = lambda batch: None
    model._prepare_mano0_condition = lambda batch: None
    model._prepare_kp2d_obs = lambda batch, train_like: None
    model._prepare_wrist_condition = lambda batch: None
    model._gate_mano0_condition_by_f_imgseq = lambda batch, mask: None
    return model


def _make_four_sequence_batch() -> dict:
    batch_size, length = 4, 4
    extrinsics = torch.eye(4).reshape(1, 1, 4, 4).repeat(
        batch_size, length, 1, 1
    )
    # With identity rotations and t0=0, Ci->C0 translation is exactly -ti.
    translations = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.8, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.2, 0.0], [0.0, 0.3, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, 0.2], [0.0, 0.0, 0.3]],
            [[0.0, 0.0, 0.0], [-0.1, 0.0, 0.0], [-0.2, 0.0, 0.0], [-0.3, 0.0, 0.0]],
        ]
    )
    extrinsics[..., :3, 3] = translations
    return {
        "length": torch.full((batch_size,), length, dtype=torch.long),
        "T_w2c_raw": extrinsics,
        "has_text": torch.tensor([True, False, False, False]),
        "mask": {
            "hand_valid_mask": torch.ones(
                batch_size, length, 2, dtype=torch.bool
            ),
            "has_img_mask": torch.ones(batch_size, length, dtype=torch.bool),
            "has_f_imgseq_mask": torch.ones(
                batch_size, length, 2, dtype=torch.bool
            ),
            "has_bbx_mask": torch.zeros(
                batch_size, length, 2, dtype=torch.bool
            ),
        },
        "f_imgseq": torch.zeros(batch_size, length, 2, 9),
    }


def _mask_config(*, no_text_regression: float, no_text_diffusion: float) -> dict:
    return {
        "mask_text_prob": {"regression": 0.0, "diffusion": 0.0},
        "mask_text_scene_prob": {"regression": 0.0, "diffusion": 0.0},
        "mask_2d_prob": {"regression": 0.0, "diffusion": 0.0},
        "mask_wrist_prob": {"regression": 0.0, "diffusion": 0.0},
        "mask_img_prob": 0.0,
        "mask_f_imgseq_prob": {"regression": 0.0, "diffusion": 0.0},
        "mask_scene_prob": 0.0,
        "mask_cam_prob": {"regression": 0.0, "diffusion": 0.0},
        "mask_cam_no_text_prob": {
            "regression": no_text_regression,
            "diffusion": no_text_diffusion,
        },
    }


class RelativeCameraRegularizationSmokeTest(unittest.TestCase):
    def test_hot3d_prope_loss_rebalanced_keeps_camera_condition_unchanged(self):
        with initialize_config_dir(
            version_base="1.3", config_dir=str(ROOT_DIR / "conf")
        ):
            defaults = compose(config_name="config")
        config = maybe_merge_experiment_config(
            defaults,
            "0902_rel_cam_hot3d_full_image_prope_loss_rebalanced_8gpu",
        )
        OmegaConf.resolve(config)

        model_config = config.model.model_cfg
        pipeline_args = config.model.pipeline.args
        self.assertEqual(model_config.camera_condition_mode, "relative_c0_pose")
        self.assertEqual(model_config.camera_condition_embedding_scale, 1.0)
        self.assertIsNone(
            OmegaConf.select(model_config, "norm_attr_stats.f_cam_angvel")
        )
        self.assertIsNone(
            OmegaConf.select(model_config, "norm_attr_stats.f_cam_tvel")
        )
        self.assertEqual(
            dict(model_config.condition_mask.mask_cam_no_text_prob),
            {"regression": 0.0, "diffusion": 0.0},
        )

        self.assertEqual(list(pipeline_args.go_c0_rollout_modes), ["regression"])
        self.assertEqual(
            dict(pipeline_args.transl_c0_diffusion_timestep_weight),
            {"enabled": True, "min_weight": 0.1, "power": 2.0},
        )
        self.assertEqual(
            pipeline_args.weights.delta_global_orient_prev_chordal, 1000.0
        )
        self.assertEqual(
            pipeline_args.weights.global_orient_c0_rollout_chordal, 10.0
        )
        self.assertEqual(pipeline_args.weights.transl_c0, 1000.0)

    def test_hot3d_prope_stabilized_experiment_resolves_expected_boundary(self):
        with initialize_config_dir(
            version_base="1.3", config_dir=str(ROOT_DIR / "conf")
        ):
            defaults = compose(config_name="config")
        config = maybe_merge_experiment_config(
            defaults,
            "0902_rel_cam_hot3d_full_image_prope_stabilized_8gpu",
        )
        OmegaConf.resolve(config)

        source_names = [source.name for source in config.data.train_sources]
        self.assertEqual(
            source_names,
            [
                "text120_ego_hot3d_hamer_v4",
                "recon120_ego_hot3d_hamer_v4",
            ],
        )
        self.assertEqual(len(config.data.val_sources), 1)
        model_config = config.model.model_cfg
        pipeline_args = config.model.pipeline.args
        self.assertTrue(model_config.full_image_condition.enabled)
        self.assertEqual(model_config.camera_condition_mode, "relative_c0_pose")
        self.assertEqual(model_config.camera_condition_embedding_scale, 0.1)
        self.assertEqual(
            list(model_config.norm_attr_stats.f_cam_angvel.mean),
            [
                0.9178798132,
                -0.0011606168,
                0.0070493209,
                0.0033467459,
                0.9466485142,
                0.0357757156,
            ],
        )
        self.assertEqual(
            dict(model_config.condition_mask.mask_cam_no_text_prob),
            {"regression": 0.3, "diffusion": 0.3},
        )
        self.assertEqual(list(pipeline_args.go_c0_rollout_modes), ["regression"])
        self.assertTrue(
            pipeline_args.transl_c0_diffusion_timestep_weight.enabled
        )

    def test_four_sequences_run_through_prepare_normalize_dropout_and_scale(self):
        model = _make_model()
        batch = _make_four_sequence_batch()

        model.prepare_batch(batch, mode="regression")
        # The 0.8 m offset is 8 std and must be clipped to 5 before embedding.
        self.assertEqual(float(batch["f_cam_tvel"][0, 3, 0]), -5.0)
        torch.testing.assert_close(
            batch["f_cam_angvel"], torch.zeros_like(batch["f_cam_angvel"])
        )
        regression = model.create_condition_mask(
            batch,
            _mask_config(no_text_regression=1.0, no_text_diffusion=0.0),
            mode="regression",
            train=True,
        )

        # Source-text sample remains conditioned, and scale=0.2 is applied to
        # both hand halves. All three true no-text samples are fully dropped.
        self.assertEqual(float(regression["f_cond"][0, 3, 6]), -1.0)
        self.assertEqual(float(regression["f_cond"][0, 3, 15]), -1.0)
        torch.testing.assert_close(
            regression["f_cond"][1:], torch.zeros_like(regression["f_cond"][1:])
        )

        # Reusing the same collated batch for the second training branch must
        # reconstruct raw camera features before normalization; it must neither
        # normalize twice nor inherit the regression camera dropout.
        model.prepare_batch(batch, mode="diffusion")
        self.assertEqual(float(batch["f_cam_tvel"][0, 3, 0]), -5.0)
        diffusion = model.create_condition_mask(
            batch,
            _mask_config(no_text_regression=1.0, no_text_diffusion=0.0),
            mode="diffusion",
            train=True,
        )
        self.assertAlmostEqual(float(diffusion["f_cond"][1, 1, 7]), -0.2)
        self.assertAlmostEqual(float(diffusion["f_cond"][2, 1, 8]), -0.2)
        self.assertAlmostEqual(float(diffusion["f_cond"][3, 1, 6]), 0.2)


if __name__ == "__main__":
    unittest.main()
