from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from hydra import compose, initialize_config_dir
import h5py
import numpy as np
from omegaconf import OmegaConf
import torch

from model.hand_pipeline import (
    _mask_hot3d_left_beta_simple_target,
    _override_hot3d_corrected_left_gt_geometry,
)
from model.mano_endecoder import MANOEnDecoder
from script.build_hot3d_v7_corrected_left_gt import (
    convert_one,
    corrected_left_geometry,
)
from script.config_utils import ROOT_DIR, maybe_merge_experiment_config
from script.fit_hot3d_left_shape_basis import make_layers
from script.validate_hot3d_v7_corrected_left_gt import validate_pair


MANO_ROOT = ROOT_DIR / "assets/mano_v1_2"


class _FakeEndecoder:
    motion_dim_per_hand = 115
    indices_per_hand = {"betas": torch.arange(90, 100)}

    def mano_forward_corrected_left_gt(
        self,
        *,
        hand_pose: torch.Tensor,
        betas: torch.Tensor,
        global_orient: torch.Tensor,
        transl: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        del betas, global_orient, transl
        batch_size, length = hand_pose.shape[:2]
        return {
            "joints": torch.full(
                (batch_size, length, 21, 3),
                7.0,
                device=hand_pose.device,
                dtype=hand_pose.dtype,
            ),
            "verts": torch.full(
                (batch_size, length, 778, 3),
                9.0,
                device=hand_pose.device,
                dtype=hand_pose.dtype,
            ),
        }


class Hot3dV7TrainingPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.args = {
            "hot3d_left_shape_supervision": {
                "mode": "corrected_geometry",
                "dataset_ids": ["hot3d", "hot3dclip"],
            }
        }

    def test_simple_loss_masks_only_hot3d_left_beta(self) -> None:
        endecoder = _FakeEndecoder()
        original = torch.ones(3, 2, 230, dtype=torch.bool)
        inputs = {
            "meta": [
                {"dataset_id": "hot3d"},
                {"dataset_id": "taco"},
                {"dataset_id": "hot3dclip"},
            ]
        }

        result = _mask_hot3d_left_beta_simple_target(
            original,
            inputs,
            endecoder,
            self.args,
        )

        left_beta = endecoder.indices_per_hand["betas"]
        right_beta = left_beta + endecoder.motion_dim_per_hand
        self.assertFalse(result[0, :, left_beta].any())
        self.assertTrue(result[1, :, left_beta].all())
        self.assertFalse(result[2, :, left_beta].any())
        self.assertTrue(result[:, :, right_beta].all())
        self.assertTrue(result[:, :, :90].all())
        self.assertTrue(original.all(), "The caller-owned target mask must not be mutated")

    def test_geometry_override_changes_only_hot3d_left(self) -> None:
        batch_size, length = 3, 2
        inputs = {
            "meta": [
                {"dataset_id": "hot3dclip"},
                {"dataset_id": "taco"},
                {"dataset_id": "hot3d"},
            ],
            "mano_params_c": {
                "pose": torch.zeros(batch_size, length, 2, 45),
                "shape": torch.zeros(batch_size, length, 2, 10),
                "global_orient": torch.zeros(batch_size, length, 2, 3),
                "transl": torch.zeros(batch_size, length, 2, 3),
            },
        }
        gt_geom = {
            "joints": torch.zeros(batch_size, length, 2, 21, 3),
            "verts": torch.zeros(batch_size, length, 2, 778, 3),
        }

        result = _override_hot3d_corrected_left_gt_geometry(
            inputs,
            gt_geom,
            _FakeEndecoder(),
            self.args,
        )

        torch.testing.assert_close(result["joints"][[0, 2], :, 0], torch.full((2, 2, 21, 3), 7.0))
        torch.testing.assert_close(result["verts"][[0, 2], :, 0], torch.full((2, 2, 778, 3), 9.0))
        torch.testing.assert_close(result["joints"][1], gt_geom["joints"][1])
        torch.testing.assert_close(result["verts"][1], gt_geom["verts"][1])
        torch.testing.assert_close(result["joints"][:, :, 1], gt_geom["joints"][:, :, 1])
        torch.testing.assert_close(result["verts"][:, :, 1], gt_geom["verts"][:, :, 1])
        self.assertFalse(gt_geom["joints"].any(), "The caller-owned geometry must not be mutated")

    def test_missing_per_sample_metadata_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "one entry per sample"):
            _mask_hot3d_left_beta_simple_target(
                torch.ones(2, 1, 230, dtype=torch.bool),
                {"meta": [{}]},
                _FakeEndecoder(),
                self.args,
            )

    def test_default_disabled_policy_is_a_noop(self) -> None:
        target_mask = torch.ones(1, 1, 230, dtype=torch.bool)
        gt_geom = {
            "joints": torch.zeros(1, 1, 2, 21, 3),
            "verts": torch.zeros(1, 1, 2, 778, 3),
        }
        inputs = {
            "meta": [{"dataset_id": "hot3dclip"}],
            "mano_params_c": {
                "pose": torch.zeros(1, 1, 2, 45),
                "shape": torch.zeros(1, 1, 2, 10),
                "global_orient": torch.zeros(1, 1, 2, 3),
                "transl": torch.zeros(1, 1, 2, 3),
            },
        }
        disabled = {"hot3d_left_shape_supervision": {"mode": "disabled"}}

        self.assertIs(
            _mask_hot3d_left_beta_simple_target(
                target_mask,
                inputs,
                _FakeEndecoder(),
                disabled,
            ),
            target_mask,
        )
        self.assertIs(
            _override_hot3d_corrected_left_gt_geometry(
                inputs,
                gt_geom,
                _FakeEndecoder(),
                disabled,
            ),
            gt_geom,
        )


@unittest.skipUnless(MANO_ROOT.is_dir(), "MANO assets are not available")
class Hot3dV7GeometryTest(unittest.TestCase):
    def test_offline_and_training_corrected_geometry_are_identical(self) -> None:
        endecoder = MANOEnDecoder(stats_path=None, mano_assets_root=str(MANO_ROOT))
        state_keys_before = set(endecoder.state_dict())
        _, corrected_left = make_layers(MANO_ROOT)
        hand_pose = torch.zeros(1, 1, 45)
        betas = torch.tensor(
            [[[0.8, -0.4, 0.3, -0.2, 0.1, 0.5, -0.6, 0.2, 0.4, -0.1]]]
        )
        global_orient = torch.zeros(1, 1, 3)
        transl = torch.tensor([[[0.03, -0.02, 0.7]]])

        online = endecoder.mano_forward_corrected_left_gt(
            hand_pose=hand_pose,
            betas=betas,
            global_orient=global_orient,
            transl=transl,
        )
        offline_verts, offline_joints = corrected_left_geometry(
            corrected_left,
            global_orient.reshape(1, 3),
            hand_pose.reshape(1, 45),
            betas.reshape(1, 10),
        )
        offline_verts = offline_verts.reshape(1, 1, 778, 3) + transl[:, :, None]
        offline_joints = offline_joints.reshape(1, 1, 21, 3) + transl[:, :, None]

        torch.testing.assert_close(online["verts"], offline_verts, rtol=0.0, atol=1e-7)
        torch.testing.assert_close(online["joints"], offline_joints, rtol=0.0, atol=1e-7)
        self.assertEqual(state_keys_before, set(endecoder.state_dict()))

    def test_builder_changes_only_declared_valid_left_fields(self) -> None:
        _, corrected_left = make_layers(MANO_ROOT)
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "source/test/seq_0.h5"
            target = root / "output/test/seq_0.h5"
            source.parent.mkdir(parents=True)
            frame_count = 2
            with h5py.File(source, "w") as h5_file:
                h5_file.attrs["length"] = frame_count
                h5_file.attrs["dataset_id"] = "hot3d"
                h5_file.create_dataset("K_fullimg", data=np.array([[900.0, 0.0, 512.0], [0.0, 900.0, 512.0], [0.0, 0.0, 1.0]], dtype=np.float32))
                h5_file.create_dataset("kp2d", data=np.zeros((frame_count, 2, 21, 2), dtype=np.float32))
                h5_file.create_dataset("bbx_tight_xys", data=np.zeros((frame_count, 2, 3), dtype=np.float32))
                h5_file.create_dataset("bbx_xys", data=np.zeros((frame_count, 2, 3), dtype=np.float32))
                mask = h5_file.create_group("mask")
                mask.create_dataset("hand_valid_mask", data=np.array([[True, True], [False, True]], dtype=bool))
                mask.create_dataset("has_bbx_mask", data=np.array([[True, True], [False, True]], dtype=bool))
                mano = h5_file.create_group("mano_params_c")
                mano.create_dataset("pose", data=np.zeros((frame_count, 2, 45), dtype=np.float32))
                shape = np.zeros((frame_count, 2, 10), dtype=np.float32)
                shape[0, 0, 0] = 1.0
                mano.create_dataset("shape", data=shape)
                mano.create_dataset("global_orient", data=np.zeros((frame_count, 2, 3), dtype=np.float32))
                transl = np.zeros((frame_count, 2, 3), dtype=np.float32)
                transl[..., 2] = 0.7
                mano.create_dataset("transl", data=transl)

            result = convert_one(
                source,
                target,
                split="test",
                corrected_left=corrected_left,
                require_reflink=False,
            )
            failures: list[dict[str, str]] = []
            counts = validate_pair(
                source,
                target,
                split="test",
                corrected_left=corrected_left,
                failures=failures,
            )

            self.assertEqual(result["valid_left_frames"], 1)
            self.assertEqual(counts["valid_left_frames"], 1)
            self.assertEqual(failures, [])
            with h5py.File(source, "r") as old, h5py.File(target, "r") as new:
                np.testing.assert_array_equal(old["mano_params_c/shape"], new["mano_params_c/shape"])
                np.testing.assert_array_equal(old["kp2d"][:, 1], new["kp2d"][:, 1])
                np.testing.assert_array_equal(old["kp2d"][1, 0], new["kp2d"][1, 0])
                self.assertGreater(float(np.abs(new["kp2d"][0, 0]).sum()), 0.0)


class Hot3dV7ConfigTest(unittest.TestCase):
    def test_v7_config_only_replaces_hot3d_data_policy(self) -> None:
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT_DIR / "conf")):
            defaults = compose(config_name="config")
        base = maybe_merge_experiment_config(defaults, "mix50_direct_mano0")
        v7 = maybe_merge_experiment_config(
            defaults,
            "mix50_direct_mano0_hot3d_v7_corrected_geom",
        )
        base_sources = {source.name: source for source in base.data.train_sources}
        v7_sources = {source.name: source for source in v7.data.train_sources}

        self.assertEqual(set(base_sources), set(v7_sources))
        for name in base_sources:
            if "hot3d" not in name:
                self.assertEqual(
                    OmegaConf.to_container(base_sources[name], resolve=True),
                    OmegaConf.to_container(v7_sources[name], resolve=True),
                )
        for name in ("text120_ego_hot3d_hamer_v4", "recon120_ego_hot3d_hamer_v4"):
            source = v7_sources[name]
            self.assertIn("mano_hand_transl_v7/hot3d/train", str(source.data_dir))
            self.assertNotIn("120h5_v7", str(source.data_dir))
            self.assertEqual(
                [choice.name for choice in source.visual_condition.choices],
                ["yolo", "gt_aug"],
            )
            self.assertIn(
                "hamer_gtaug_h5_hot3d_v7",
                str(source.visual_condition.choices[1].root),
            )
        text_source = v7_sources["text120_ego_hot3d_hamer_v4"]
        self.assertFalse(text_source.force_no_text)
        self.assertNotIn("sliding_window", text_source)

        reconstruction_source = v7_sources["recon120_ego_hot3d_hamer_v4"]
        self.assertTrue(reconstruction_source.force_no_text)
        self.assertIsNone(reconstruction_source.text_stripped_prob)
        self.assertTrue(reconstruction_source.sliding_window.enabled)
        self.assertEqual(reconstruction_source.sliding_window.window_size, 120)
        self.assertEqual(reconstruction_source.sliding_window.stride, 30)
        self.assertFalse(reconstruction_source.sliding_window.include_short)
        self.assertIn(
            "mano_hand_transl_v7/hot3d/test",
            str(v7.data.val_sources[0].data_dir),
        )
        self.assertEqual(
            str(base.model.pipeline.endecoder.stats_path),
            str(v7.model.pipeline.endecoder.stats_path),
        )
        self.assertNotIn("left_refit", str(v7.model.pipeline.endecoder.stats_path))
        self.assertEqual(
            OmegaConf.to_container(base.model.pipeline.args.weights, resolve=True),
            OmegaConf.to_container(v7.model.pipeline.args.weights, resolve=True),
            "The v7 policy must reuse the stable experiment's existing losses/weights",
        )
        self.assertTrue(v7.model.model_cfg.mano0_requires_no_f_imgseq)
        self.assertEqual(
            v7.model.pipeline.args.hot3d_left_shape_supervision.mode,
            "corrected_geometry",
        )

    def test_no_coord_token_ablation_changes_only_coord_token_mode(self) -> None:
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT_DIR / "conf")):
            defaults = compose(config_name="config")
        base = maybe_merge_experiment_config(
            defaults,
            "mix50_direct_mano0_hot3d_v7_corrected_geom",
        )
        no_coord = maybe_merge_experiment_config(
            defaults,
            "mix50_direct_mano0_hot3d_v7_corrected_geom_no_coord_token",
        )

        self.assertEqual(
            base.model.pipeline.model_cfg.denoiser.coord_token_mode,
            "append_text",
        )
        self.assertEqual(
            no_coord.model.pipeline.model_cfg.denoiser.coord_token_mode,
            "none",
        )

        base_container = OmegaConf.to_container(base, resolve=True)
        no_coord_container = OmegaConf.to_container(no_coord, resolve=True)
        base_container["model"]["pipeline"]["model_cfg"]["denoiser"]["coord_token_mode"] = "none"
        self.assertEqual(base_container, no_coord_container)


if __name__ == "__main__":
    unittest.main()
