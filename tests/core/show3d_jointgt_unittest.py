from __future__ import annotations

from types import SimpleNamespace
import unittest

from hydra import compose, initialize_config_dir
import torch

from dataset.hand_dataset import _dataset_imgseq_aliases
from model.gen_hand import GENHAND
from model.hand_pipeline import _get_j2d_supervision_sample_mask
from script.config_utils import ROOT_DIR, maybe_merge_experiment_config
from script.train_minimal import resolve_train_sources


class Show3dJointTargetTest(unittest.TestCase):
    def test_show3d_source_name_resolves_visual_sidecar_directory(self) -> None:
        self.assertIn("show3d", _dataset_imgseq_aliases("text120_ego_show3d"))

    def test_mix50_show3d_config_includes_visual_sidecars(self) -> None:
        with initialize_config_dir(
            version_base="1.3",
            config_dir=str(ROOT_DIR / "conf"),
        ):
            cfg = compose(config_name="config")
        cfg = maybe_merge_experiment_config(cfg, "mix50_direct_mano0_show3d")
        sources = {source.name: source for source in resolve_train_sources(cfg)}

        show3d = sources["text120_ego_show3d"]
        show3d_recon = sources["recon120_ego_show3d"]
        self.assertEqual(show3d.max_frames, 120)
        self.assertFalse(show3d.force_no_text)
        self.assertTrue(show3d_recon.force_no_text)
        self.assertNotEqual(show3d.data_dir, show3d_recon.data_dir)
        self.assertEqual(
            [choice["name"] for choice in show3d.visual_condition["choices"]],
            ["yolo", "gt_aug"],
        )
        self.assertIn(
            "mano_hand_transl_v6/show3d_rebuild_v3_staging/train",
            str(show3d.data_dir),
        )
        self.assertIn("120h5/ego/show3d/train", str(show3d_recon.data_dir))
        self.assertIn(
            "mano_hand_transl_v6/egodex/train",
            str(sources["text120_ego_egodex"].data_dir),
        )
        hot3d = sources["text120_ego_hot3d_hamer_v4"]
        hot3d_recon = sources["recon120_ego_hot3d_hamer_v4"]
        self.assertIn("mano_hand_transl_v7/hot3d/train", str(hot3d.data_dir))
        self.assertEqual(hot3d.data_dir, hot3d_recon.data_dir)
        self.assertIn(
            "hamer_gtaug_h5_hot3d_v7",
            str(hot3d.visual_condition["choices"][1]["root"]),
        )
        self.assertIn(
            "mano_hand_transl_v7/hot3d/test",
            str(cfg.data.val_sources[0].data_dir),
        )
        self.assertIn(
            "mano_latent_stats_cam0_rel_c0_vel_ego_no_egodex.json",
            str(cfg.model.pipeline.endecoder.stats_path),
        )
        self.assertEqual(
            cfg.model.pipeline.args.hot3d_left_shape_supervision.mode,
            "corrected_geometry",
        )

    def test_show3d_hot3d_refit_config_keeps_beta_supervision_ungated(self) -> None:
        with initialize_config_dir(
            version_base="1.3",
            config_dir=str(ROOT_DIR / "conf"),
        ):
            cfg = compose(config_name="config")
        cfg = maybe_merge_experiment_config(
            cfg,
            "mix50_direct_mano0_show3d_hot3d_left_refit",
        )
        sources = {source.name: source for source in resolve_train_sources(cfg)}

        self.assertEqual(cfg.runtime.devices, 2)
        self.assertEqual(cfg.train.batch_size, 64)
        hot3d = sources["text120_ego_hot3d_hamer_v4"]
        hot3d_recon = sources["recon120_ego_hot3d_hamer_v4"]
        self.assertIn("v6_hot3d_left_refit", str(hot3d.data_dir))
        self.assertEqual(hot3d.data_dir, hot3d_recon.data_dir)
        self.assertIn(
            "hamer_gtaug_h5_hot3d_left_refit",
            str(hot3d.visual_condition["choices"][1]["root"]),
        )
        self.assertIn("text120_ego_show3d", sources)
        self.assertIn("recon120_ego_show3d", sources)
        self.assertEqual(
            cfg.model.pipeline.args.hot3d_left_shape_supervision.mode,
            "disabled",
        )
        self.assertIn(
            "hot3d_left_refit",
            str(cfg.model.pipeline.endecoder.stats_path),
        )
        self.assertIn(
            "v6_hot3d_left_refit",
            str(cfg.data.val_sources[0].data_dir),
        )

    @staticmethod
    def _make_mano0_gate_model() -> GENHAND:
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        model.mano0_requires_no_f_imgseq = True
        model.mano0_empty_token = torch.nn.Parameter(torch.full((1, 2, 4), -1.0))
        return model

    def test_mano0_is_hidden_for_hands_with_f_imgseq(self) -> None:
        model = self._make_mano0_gate_model()
        batch = {
            "B": 2,
            "L": 3,
            "mano0_tokens": torch.arange(16, dtype=torch.float32).reshape(2, 2, 4),
            "mano0_valid": torch.ones(2, 2, dtype=torch.bool),
        }
        original = batch["mano0_tokens"].clone()
        f_imgseq_mask = torch.tensor(
            [
                [[True, False], [False, False], [False, False]],
                [[False, False], [False, True], [False, False]],
            ]
        )

        model._gate_mano0_condition_by_f_imgseq(batch, f_imgseq_mask)

        expected_input_mask = torch.tensor([[False, True], [True, False]])
        torch.testing.assert_close(batch["mano0_input_mask"], expected_input_mask)
        torch.testing.assert_close(batch["mano0_tokens"][0, 1], original[0, 1])
        torch.testing.assert_close(batch["mano0_tokens"][1, 0], original[1, 0])
        torch.testing.assert_close(
            batch["mano0_tokens"][0, 0],
            torch.full((4,), -1.0),
        )
        torch.testing.assert_close(
            batch["mano0_tokens"][1, 1],
            torch.full((4,), -1.0),
        )

    def test_mano0_is_kept_when_generation_has_no_f_imgseq(self) -> None:
        model = self._make_mano0_gate_model()
        original = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
        batch = {
            "B": 2,
            "L": 3,
            "mano0_tokens": original.clone(),
            "mano0_valid": torch.tensor([[True, False], [True, True]]),
        }

        model._gate_mano0_condition_by_f_imgseq(
            batch,
            torch.zeros(2, 3, 2, dtype=torch.bool),
        )

        torch.testing.assert_close(
            batch["mano0_input_mask"],
            batch["mano0_valid"],
        )
        torch.testing.assert_close(batch["mano0_tokens"][0, 0], original[0, 0])
        torch.testing.assert_close(batch["mano0_tokens"][1], original[1])
        torch.testing.assert_close(
            batch["mano0_tokens"][0, 1],
            torch.full((4,), -1.0),
        )

    def test_dummy_mano_is_never_used_as_mano0_condition(self) -> None:
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        batch_size, length = 2, 3
        batch = {
            "B": batch_size,
            "L": length,
            "device": torch.device("cpu"),
            "mask": {
                "has_mano": torch.tensor([False, True]),
                "hand_valid_mask": torch.ones(
                    batch_size, length, 2, dtype=torch.bool
                ),
            },
        }
        pose0 = torch.zeros(batch_size, 2, 45)
        betas0 = torch.zeros(batch_size, 2, 10)
        global_orient0 = torch.zeros(batch_size, 2, 3)
        transl0 = torch.zeros(batch_size, 2, 3)

        valid = model._infer_mano0_valid(
            batch, pose0, betas0, global_orient0, transl0
        )

        self.assertFalse(valid[0].any())
        self.assertTrue(valid[1].all())

    def test_incam_only_joint_data_does_not_supervise_c0_root_velocity(self) -> None:
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        model.endecoder = SimpleNamespace(
            motion_dim_per_hand=5,
            indices_per_hand={"transl_vel_c0": torch.tensor([2, 3, 4])},
            mean=torch.zeros(10),
            std=torch.ones(10),
        )
        batch_size, length = 2, 3
        joints_w = torch.zeros(batch_size, length, 2, 21, 3)
        joints_w[:, :, :, 0, 0] = torch.arange(length)[None, :, None]
        T_w2c_raw = torch.eye(4).repeat(batch_size, length, 1, 1)
        batch = {
            "joints_3d_w": joints_w,
            "T_w2c_raw": T_w2c_raw,
            "mask": {
                "has_joint3d": torch.tensor([True, True]),
                "has_mano": torch.tensor([False, False]),
                "spv_incam_only": torch.tensor([True, False]),
                "hand_valid_mask": torch.ones(batch_size, length, 2, dtype=torch.bool),
                "joint_valid_mask": torch.ones(
                    batch_size, length, 2, 21, dtype=torch.bool
                ),
            },
        }
        target = torch.zeros(batch_size, length, 10)
        target_mask = torch.ones_like(target, dtype=torch.bool)

        _, result_mask = model._apply_jointgt_target_overrides(
            batch, target, target_mask
        )

        self.assertFalse(result_mask[0].any())
        expected = torch.zeros(length, 10, dtype=torch.bool)
        expected[:, 2:5] = True
        expected[:, 7:10] = True
        torch.testing.assert_close(result_mask[1], expected)

    def test_prev_local_joint_data_has_no_latent_target(self) -> None:
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        model.endecoder = SimpleNamespace(encode_type="cam0_prev_local_delta")
        batch = {
            "mask": {
                "has_joint3d": torch.tensor([True, True]),
                "has_mano": torch.tensor([False, True]),
            },
        }
        target = torch.zeros(2, 3, 230)
        target_mask = torch.ones_like(target, dtype=torch.bool)

        _, result_mask = model._apply_jointgt_target_overrides(
            batch, target, target_mask
        )

        self.assertFalse(result_mask[0].any())
        self.assertTrue(result_mask[1].all())

    def test_egodex_and_show3d_do_not_supervise_j2d(self) -> None:
        inputs = {
            "meta": [
                {"dataset_id": "egodex"},
                {"dataset_id": "show3d"},
                {"dataset_id": "dexycb"},
            ]
        }

        result = _get_j2d_supervision_sample_mask(
            inputs,
            B=3,
            device=torch.device("cpu"),
        )

        torch.testing.assert_close(
            result,
            torch.tensor([False, False, True]),
        )

if __name__ == "__main__":
    unittest.main()
