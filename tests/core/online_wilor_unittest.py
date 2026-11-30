from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from yacs.config import CfgNode

from dataset.hand_dataset import HandDataset, _decode_h5_text_value
from model.gen_hand import GENHAND
from model.online_wilor import (
    WILOR_FEATURE_DIM,
    _forward_wilor_refinement_features,
)
from script.config_utils import maybe_merge_experiment_config


class _FakeRefineNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dec_pose = torch.nn.Linear(WILOR_FEATURE_DIM, 96)


class _FakeWiLoR(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.refine_net = _FakeRefineNet()

    def forward(self, batch):
        batch_size = int(batch["img"].shape[0])
        feature = torch.arange(
            batch_size * WILOR_FEATURE_DIM,
            device=batch["img"].device,
            dtype=batch["img"].dtype,
        ).reshape(batch_size, WILOR_FEATURE_DIM)
        self.refine_net.dec_pose(feature)
        return {}


class OnlineWiLoRTest(unittest.TestCase):
    def test_legacy_materialized_h5_bytes_literal_path_is_decoded(self) -> None:
        legacy_path = (
            "b'/inspire/dataset/show3d/v1copy/scenes/example/"
            "headset0.mp4#frame=000123'"
        )
        self.assertEqual(
            _decode_h5_text_value(legacy_path.encode("utf-8")),
            "/inspire/dataset/show3d/v1copy/scenes/example/"
            "headset0.mp4#frame=000123",
        )

    def test_refinement_feature_hook_returns_1120_float_features(self) -> None:
        runtime = {
            "model": _FakeWiLoR().eval(),
            "device": torch.device("cpu"),
            "dtype": torch.float32,
        }
        features = _forward_wilor_refinement_features(
            runtime,
            {"img": torch.zeros(2, 3, 256, 256)},
        )
        self.assertEqual(tuple(features.shape), (2, WILOR_FEATURE_DIM))
        self.assertEqual(features.dtype, torch.float32)
        self.assertEqual(float(features[1, 0]), float(WILOR_FEATURE_DIM))

    def test_shared_streaming_crop_path_accepts_1120_dim_encoder(self) -> None:
        from hamer import encode_imgseq

        runtime = {
            "device": torch.device("cpu"),
            "model_cfg": CfgNode(
                {
                    "MODEL": {
                        "IMAGE_SIZE": 8,
                        "IMAGE_MEAN": [0.485, 0.456, 0.406],
                        "IMAGE_STD": [0.229, 0.224, 0.225],
                        "BBOX_SHAPE": [6, 8],
                    }
                }
            ),
        }
        bbx_xys = torch.tensor(
            [[[[3.0, 3.0, 4.0], [5.0, 3.0, 4.0]]]],
            dtype=torch.float32,
        )
        encode_mask = torch.ones(1, 1, 2, dtype=torch.bool)

        def fake_preprocess(image_rgb, boxes, right, **kwargs):
            del image_rgb, right, kwargs
            return [torch.zeros(3, 8, 8) for _ in boxes]

        def fake_encode(active_runtime, batch):
            self.assertIs(active_runtime, runtime)
            return torch.ones(batch["img"].shape[0], WILOR_FEATURE_DIM)

        with patch.object(
            encode_imgseq,
            "_iter_optional_rgb_frames_from_paths",
            return_value=iter([np.zeros((8, 8, 3), dtype=np.uint8)]),
        ), patch.object(
            encode_imgseq,
            "_preprocess_hamer_crops_torch",
            side_effect=fake_preprocess,
        ):
            features, encoded_mask, stats = (
                encode_imgseq.encode_batch_from_bbx_paths(
                    [["unused.png"]],
                    bbx_xys,
                    encode_mask,
                    [1.0],
                    runtime=runtime,
                    batch_size=2,
                    preprocess_backend="torch",
                    gaussian_mode="off",
                    feature_dim=WILOR_FEATURE_DIM,
                    encode_batch_fn=fake_encode,
                )
            )

        self.assertEqual(
            tuple(features.shape),
            (1, 1, 2, WILOR_FEATURE_DIM),
        )
        self.assertTrue(bool(encoded_mask.all()))
        self.assertEqual(stats["encoded_hands"], 2)

    def test_dataset_placeholder_uses_online_feature_dimension(self) -> None:
        dataset = HandDataset.__new__(HandDataset)
        dataset.online_imgseq_dim = WILOR_FEATURE_DIM
        sample = {"length": 3}
        dataset._initialize_online_hamer_placeholder(sample)
        self.assertEqual(
            tuple(sample["f_imgseq"].shape),
            (3, 2, WILOR_FEATURE_DIM),
        )
        self.assertEqual(
            tuple(sample["mask"]["has_f_imgseq_mask"].shape),
            (3, 2),
        )

    def test_arctic_can_prefer_relocatable_ego_img_cache_paths(self) -> None:
        dataset = HandDataset.__new__(HandDataset)
        dataset.online_hamer_enabled = True
        dataset.online_image_paths_required = True
        dataset.dataset_name = "arctic"
        dataset.data_dir = Path("/packages/arctic/train")
        dataset.ego_img_root = Path("/indices/ego_img")
        dataset.egodex_train_video_root = Path("/videos/train")
        dataset.egodex_test_video_root = Path("/videos/test")
        dataset.prefer_ego_img_paths_for = frozenset({"arctic"})
        sample = {
            "length": 2,
            "meta": {"dataset_id": "arctic"},
            "image_paths": '["/obsolete/raw0.jpg", "/obsolete/raw1.jpg"]',
        }

        cache_paths = [
            "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/add_img/"
            "arctic/train/seq_0/000000.png",
            "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/add_img/"
            "arctic/train/seq_0/000001.png",
        ]
        with patch(
            "dataset.hand_dataset.resolve_sample_image_paths",
            return_value=(cache_paths, "arctic", Path("/indices/ego_img/arctic/train/seq_0.h5")),
        ) as resolve_paths:
            attached = dataset._attach_online_image_paths(
                sample,
                Path("/packages/arctic/train/seq_0.h5"),
            )

        self.assertTrue(attached)
        self.assertEqual(sample["image_paths"], cache_paths)
        self.assertEqual(
            sample["online_hamer_ego_h5"],
            "/indices/ego_img/arctic/train/seq_0.h5",
        )
        resolve_paths.assert_called_once()

    def test_model_dispatches_wilor_with_augmented_batch_bbox(self) -> None:
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        model.online_hamer_cfg = {"enabled": False}
        model.online_imgseq_encoder = "wilor"
        model.online_imgseq_cfg = {
            "enabled": True,
            "run_during_eval": True,
            "feature_dim": WILOR_FEATURE_DIM,
            "rescale_factor": 4.0 / 3.0,
            "batch_size": 8,
            "missing_image_policy": "error",
        }
        model._online_wilor_runtime = None
        model._get_online_wilor_runtime = lambda device: {"device": device}
        model.train()
        augmented_bbox = torch.tensor(
            [[[[110.0, 125.0, 75.0], [125.0, 135.0, 92.0]]]],
            dtype=torch.float32,
        )
        batch = {
            "bbx_xys": augmented_bbox.clone(),
            "length": torch.tensor([1]),
            "image_paths": [["frame0.png"]],
            "mask": {
                "has_img_mask": torch.ones(1, 1, dtype=torch.bool),
                "has_bbx_mask": torch.ones(1, 1, 2, dtype=torch.bool),
                "hand_valid_mask": torch.ones(1, 1, 2, dtype=torch.bool),
            },
        }
        captured = {}

        def fake_encode(image_paths, bbx_xys, encode_mask, factors, **kwargs):
            captured["bbox"] = bbx_xys.clone()
            captured["factors"] = torch.as_tensor(factors).clone()
            return (
                torch.ones((*encode_mask.shape, WILOR_FEATURE_DIM)),
                encode_mask.clone(),
                {
                    "requested_hands": 2,
                    "encoded_hands": 2,
                    "missing_frames": 0,
                    "read_frames": 1,
                },
            )

        with patch(
            "model.online_wilor.encode_batch_from_bbx_paths",
            side_effect=fake_encode,
        ):
            changed = model._maybe_refresh_online_hamer_features(
                batch,
                mode="regression",
            )

        self.assertTrue(changed)
        torch.testing.assert_close(captured["bbox"], augmented_bbox)
        torch.testing.assert_close(
            captured["factors"], torch.tensor([4.0 / 3.0])
        )
        self.assertEqual(
            tuple(batch["f_imgseq"].shape),
            (1, 1, 2, WILOR_FEATURE_DIM),
        )

    def test_visual_condition_selects_matching_crop_rescale(self) -> None:
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        cfg = {
            "rescale_factor": 4.0 / 3.0,
            "rescale_factor_by_visual_condition": {
                "yolo": 2.0,
                "gt_aug": 4.0 / 3.0,
            },
        }
        factors = model._online_hamer_rescale_factors(
            {
                "visual_condition_source": [
                    "yolo",
                    "gt_aug",
                    "unmapped_primary",
                ]
            },
            batch_size=3,
            cfg=cfg,
        )
        torch.testing.assert_close(
            factors,
            torch.tensor([2.0, 4.0 / 3.0, 4.0 / 3.0]),
        )

    def test_online_image_path_prefix_rewrite_preserves_video_frame_uri(self) -> None:
        rewritten = GENHAND._online_imgseq_image_paths(
            {
                "image_paths": [[
                    "/inspire/dataset/show3d/v1copy/scenes/example/headset0.mp4#frame=000123",
                    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
                    "add_img/arctic/train/seq_0/000000.png",
                    "/datasets/other/frame.jpg",
                ]]
            },
            {
                "image_path_prefix_rewrites": [{
                    "source": "/inspire/dataset/show3d",
                    "target": "/mounted/show3d",
                }, {
                    "source": "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/"
                    "gen_hand/add_img",
                    "target": "/inspire/dataset/mano-hand/rgb",
                }]
            },
        )
        self.assertEqual(
            rewritten[0][0],
            "/mounted/show3d/v1copy/scenes/example/headset0.mp4#frame=000123",
        )
        self.assertEqual(
            rewritten[0][1],
            "/inspire/dataset/mano-hand/rgb/arctic/train/seq_0/000000.png",
        )
        self.assertEqual(rewritten[0][2], "/datasets/other/frame.jpg")

    def test_prepare_batch_augments_bbox_before_online_encoding(self) -> None:
        class StopAfterCapture(RuntimeError):
            pass

        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        model.timing = False
        model.model_cfg = {
            "bbx_augmentation": {
                "enabled": True,
                "probability": 1.0,
                "scale_min": 0.5,
                "scale_max": 0.5,
                "center_shift_factor": 0.0,
            }
        }
        model.train()
        original = torch.tensor(
            [[[[100.0, 120.0, 80.0], [130.0, 140.0, 60.0]]]],
            dtype=torch.float32,
        )
        batch = {
            "bbx_xys": original.clone(),
            "mask": {"has_bbx_mask": torch.ones(1, 1, 2, dtype=torch.bool)},
        }
        captured = {}

        def capture_then_stop(active_batch, *, mode):
            del mode
            captured["bbox"] = active_batch["bbx_xys"].clone()
            raise StopAfterCapture

        model._maybe_refresh_online_hamer_features = capture_then_stop
        with self.assertRaises(StopAfterCapture):
            model.prepare_batch(batch, mode="regression")

        torch.testing.assert_close(captured["bbox"][..., :2], original[..., :2])
        torch.testing.assert_close(
            captured["bbox"][..., 2],
            original[..., 2] * 0.5,
        )

    def test_refit_show3d_experiment_selects_wilor_and_latest_data(self) -> None:
        config_dir = Path(__file__).resolve().parents[2] / "conf"
        with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
            base_cfg = compose(config_name="config")
        cfg = maybe_merge_experiment_config(
            base_cfg,
            "mix50_direct_mano0_show3d_hot3d_left_refit_online_wilor",
        )
        self.assertFalse(cfg.model.model_cfg.online_hamer.enabled)
        self.assertTrue(cfg.model.model_cfg.online_imgseq.enabled)
        self.assertEqual(cfg.model.model_cfg.online_imgseq.encoder, "wilor")
        self.assertEqual(
            cfg.model.model_cfg.online_imgseq.feature_dim,
            WILOR_FEATURE_DIM,
        )
        self.assertTrue(
            Path(cfg.model.model_cfg.online_imgseq.checkpoint).is_file()
        )
        self.assertEqual(cfg.train.batch_size, 16)
        self.assertEqual(cfg.runtime.devices, 8)
        self.assertFalse(cfg.model.model_cfg.bbx_augmentation.enabled)
        self.assertEqual(
            cfg.model.model_cfg.online_imgseq.rescale_factor_by_visual_condition.yolo,
            2.0,
        )
        self.assertTrue(
            Path(cfg.model.model_cfg.online_imgseq.ego_img_root).is_dir()
        )
        self.assertEqual(
            list(cfg.model.model_cfg.online_imgseq.prefer_ego_img_paths_for),
            [
                "arctic",
                "h2o",
                "hoi4d",
                "hot3d",
                "oakink2clip",
                "oakink2clip_validall",
                "taco",
            ],
        )
        self.assertNotIn(
            "egodex",
            cfg.model.model_cfg.online_imgseq.prefer_ego_img_paths_for,
        )
        self.assertNotIn(
            "show3d",
            cfg.model.model_cfg.online_imgseq.prefer_ego_img_paths_for,
        )

        train_sources = {
            str(source.name): source for source in cfg.data.train_sources
        }
        self.assertIn("text120_ego_show3d", train_sources)
        self.assertIn("recon120_ego_show3d", train_sources)
        self.assertIn("v6_hot3d_left_refit", str(
            train_sources["text120_ego_hot3d_hamer_v4"].data_dir
        ))
        self.assertIn(
            "hot3d_left_refit",
            str(cfg.model.pipeline.endecoder.stats_path),
        )

    def test_full_refit_show3d_experiment_has_complete_schedule(self) -> None:
        config_dir = Path(__file__).resolve().parents[2] / "conf"
        with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
            base_cfg = compose(config_name="config")
        cfg = maybe_merge_experiment_config(
            base_cfg,
            "mix50_direct_mano0_show3d_hot3d_left_refit_online_wilor_full",
        )

        self.assertEqual(cfg.train.batch_size, 16)
        self.assertEqual(cfg.train.num_epochs, 500)
        self.assertEqual(cfg.train.num_workers, 4)
        self.assertEqual(cfg.train.accumulate_grad_batches, 1)
        self.assertEqual(cfg.val.batch_size, 4)
        self.assertEqual(cfg.val.check_val_every_n_epoch, 5)
        self.assertEqual(cfg.logging.checkpoint_every_n_epochs, 5)
        self.assertEqual(cfg.logging.logger, "tensorboard")
        self.assertEqual(cfg.runtime.devices, 8)
        self.assertEqual(cfg.runtime.precision, "16-mixed")
        self.assertTrue(cfg.model.model_cfg.online_imgseq.enabled)
        self.assertTrue(cfg.model.model_cfg.online_imgseq.run_during_eval)
        self.assertEqual(cfg.model.model_cfg.online_imgseq.encoder, "wilor")


if __name__ == "__main__":
    unittest.main()
