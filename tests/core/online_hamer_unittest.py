from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from yacs.config import CfgNode

from dataset.hand_dataset import HandDataset
from model.gen_hand import GENHAND
from thirdparty.hamer.hamer.datasets.vitdet_dataset import ViTDetDataset


class OnlineHamerTest(unittest.TestCase):
    def test_temporal_anchor_sampling_and_linear_fill(self):
        if not hasattr(np, "float_"):
            np.float_ = np.float64  # type: ignore[attr-defined]
        if not hasattr(np, "complex_"):
            np.complex_ = np.complex128  # type: ignore[attr-defined]
        from hamer.encode_imgseq import (
            _build_temporal_anchor_mask,
            _interpolate_temporal_hamer_features,
        )

        target_mask = torch.zeros(1, 8, 2, dtype=torch.bool)
        target_mask[0, :, 0] = True
        target_mask[0, 1:7, 1] = True
        anchor_mask = _build_temporal_anchor_mask(target_mask, temporal_stride=3)
        expected_anchors = torch.zeros_like(target_mask)
        expected_anchors[0, [0, 3, 6, 7], 0] = True
        expected_anchors[0, [1, 4, 6], 1] = True
        torch.testing.assert_close(anchor_mask, expected_anchors)

        features = torch.zeros(1, 8, 2, 4, dtype=torch.float32)
        encoded_mask = anchor_mask.clone()
        for frame_idx in range(8):
            features[0, frame_idx, :, :] = float(frame_idx)
        features[~encoded_mask] = 0

        filled = _interpolate_temporal_hamer_features(
            features,
            encoded_mask,
            target_mask,
            anchor_mask,
        )

        self.assertEqual(filled, int(target_mask.sum() - anchor_mask.sum()))
        torch.testing.assert_close(encoded_mask, target_mask)
        for frame_idx in range(8):
            for hand_idx in range(2):
                if bool(target_mask[0, frame_idx, hand_idx]):
                    torch.testing.assert_close(
                        features[0, frame_idx, hand_idx],
                        torch.full((4,), float(frame_idx)),
                    )

    def test_cross_sequence_decoder_prefetch_preserves_slots(self):
        if not hasattr(np, "float_"):
            np.float_ = np.float64  # type: ignore[attr-defined]
        if not hasattr(np, "complex_"):
            np.complex_ = np.complex128  # type: ignore[attr-defined]
        from hamer import encode_imgseq

        def fake_reader(paths):
            for path in paths:
                yield np.full((2, 3, 3), int(path), dtype=np.uint8)

        jobs = [
            (0, [0, 2], ["10", "12"]),
            (1, [1, 3], ["21", "23"]),
        ]
        with patch.object(
            encode_imgseq,
            "_iter_optional_rgb_frames_from_paths",
            side_effect=fake_reader,
        ):
            decoded = list(
                encode_imgseq._iter_optional_rgb_frames_from_batch(
                    jobs,
                    workers=2,
                    buffer_size=1,
                )
            )

        decoded_by_slot = {
            (batch_idx, frame_idx): int(frame[0, 0, 0])
            for batch_idx, frame_idx, frame in decoded
        }
        self.assertEqual(
            decoded_by_slot,
            {(0, 0): 10, (0, 2): 12, (1, 1): 21, (1, 3): 23},
        )

    def test_batch_encoder_uses_torch_preprocess_backend(self):
        if not hasattr(np, "float_"):
            np.float_ = np.float64  # type: ignore[attr-defined]
        if not hasattr(np, "complex_"):
            np.complex_ = np.complex128  # type: ignore[attr-defined]
        from hamer import encode_imgseq

        cfg = CfgNode(
            {
                "MODEL": {
                    "IMAGE_SIZE": 32,
                    "IMAGE_MEAN": [0.485, 0.456, 0.406],
                    "IMAGE_STD": [0.229, 0.224, 0.225],
                    "BBOX_SHAPE": [24, 32],
                }
            }
        )
        image_rgb = np.random.default_rng(11).integers(
            0,
            256,
            size=(64, 80, 3),
            dtype=np.uint8,
        )
        bbx_xys = torch.tensor(
            [[[[28.0, 30.0, 36.0], [52.0, 31.0, 30.0]]]],
            dtype=torch.float32,
        )
        encode_mask = torch.ones((1, 1, 2), dtype=torch.bool)
        captured = {}

        def fake_model_encode(backbone, mano_head, batch, device):
            del backbone, mano_head
            captured["crops"] = batch["img"].clone()
            captured["device"] = torch.device(device)
            return torch.arange(
                batch["img"].shape[0] * 1024,
                dtype=torch.float32,
                device=device,
            ).reshape(batch["img"].shape[0], 1024)

        runtime = {
            "device": torch.device("cpu"),
            "backbone": object(),
            "mano_head": object(),
            "model_cfg": cfg,
        }
        with patch.object(
            encode_imgseq,
            "_iter_optional_rgb_frames_from_paths",
            return_value=iter([image_rgb]),
        ), patch.object(
            encode_imgseq,
            "_encode_batch_with_transformer",
            side_effect=fake_model_encode,
        ):
            features, encoded_mask, stats = encode_imgseq.encode_batch_from_bbx_paths(
                [["unused.png"]],
                bbx_xys,
                encode_mask,
                [1.2],
                runtime=runtime,
                batch_size=2,
                preprocess_backend="torch",
            )

        self.assertEqual(tuple(captured["crops"].shape), (2, 3, 32, 32))
        self.assertEqual(captured["crops"].dtype, torch.float32)
        self.assertEqual(captured["device"], torch.device("cpu"))
        self.assertEqual(tuple(features.shape), (1, 1, 2, 1024))
        self.assertEqual(float(features[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(features[0, 0, 1, 0]), 1024.0)
        self.assertTrue(bool(encoded_mask.all()))
        self.assertEqual(stats["requested_hands"], 2)
        self.assertEqual(stats["encoded_hands"], 2)
        self.assertEqual(stats["read_frames"], 1)

    def test_batch_encoder_temporal_stride_reads_anchors_and_fills_tokens(self):
        if not hasattr(np, "float_"):
            np.float_ = np.float64  # type: ignore[attr-defined]
        if not hasattr(np, "complex_"):
            np.complex_ = np.complex128  # type: ignore[attr-defined]
        from hamer import encode_imgseq

        def fake_reader(paths):
            for path in paths:
                yield np.full((4, 4, 3), int(path), dtype=np.uint8)

        def fake_preprocess(image_rgb, boxes, right, **kwargs):
            value = float(image_rgb[0, 0, 0])
            return [
                torch.full((3, 8, 8), value, dtype=torch.float32)
                for _ in range(len(boxes))
            ]

        def fake_model_encode(backbone, mano_head, batch, device):
            values = batch["img"][:, 0, 0, 0]
            return values[:, None].expand(-1, 1024).clone()

        bbx_xys = torch.tensor(
            [[[[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]] * 5],
            dtype=torch.float32,
        )
        encode_mask = torch.ones(1, 5, 2, dtype=torch.bool)
        runtime = {
            "device": torch.device("cpu"),
            "backbone": object(),
            "mano_head": object(),
            "model_cfg": CfgNode({"MODEL": {"IMAGE_SIZE": 8}}),
        }
        with patch.object(
            encode_imgseq,
            "_iter_optional_rgb_frames_from_paths",
            side_effect=fake_reader,
        ), patch.object(
            encode_imgseq,
            "_preprocess_hamer_crops_torch",
            side_effect=fake_preprocess,
        ), patch.object(
            encode_imgseq,
            "_encode_batch_with_transformer",
            side_effect=fake_model_encode,
        ):
            features, encoded_mask, stats = encode_imgseq.encode_batch_from_bbx_paths(
                [["0", "1", "2", "3", "4"]],
                bbx_xys,
                encode_mask,
                [1.0],
                runtime=runtime,
                batch_size=4,
                preprocess_backend="torch",
                gaussian_mode="off",
                temporal_stride=2,
            )

        self.assertTrue(bool(encoded_mask.all()))
        self.assertEqual(stats["read_frames"], 3)
        self.assertEqual(stats["sampled_hands"], 6)
        self.assertEqual(stats["encoded_hands"], 6)
        self.assertEqual(stats["interpolated_hands"], 4)
        for frame_idx in range(5):
            torch.testing.assert_close(
                features[0, frame_idx, :, 0],
                torch.full((2,), float(frame_idx)),
            )

    def test_torch_preprocess_matches_skimage_reference(self):
        # The local test environment combines NumPy 2 with an older W&B pulled
        # in by timm when encode_imgseq is imported.
        if not hasattr(np, "float_"):
            np.float_ = np.float64  # type: ignore[attr-defined]
        if not hasattr(np, "complex_"):
            np.complex_ = np.complex128  # type: ignore[attr-defined]
        from hamer.encode_imgseq import _preprocess_hamer_crops_torch

        cfg = CfgNode(
            {
                "MODEL": {
                    "IMAGE_SIZE": 64,
                    "IMAGE_MEAN": [0.485, 0.456, 0.406],
                    "IMAGE_STD": [0.229, 0.224, 0.225],
                    "BBOX_SHAPE": [48, 64],
                }
            }
        )
        image_rgb = np.random.default_rng(7).integers(
            0,
            256,
            size=(160, 192, 3),
            dtype=np.uint8,
        )
        # The first box triggers Gaussian antialiasing and the second does not;
        # left/right together also exercise the GPU-coordinate flip.
        boxes = np.asarray(
            [
                [30.0, 20.0, 150.0, 140.0],
                [105.0, 55.0, 145.0, 95.0],
            ],
            dtype=np.float32,
        )
        right = np.asarray([0.0, 1.0], dtype=np.float32)
        reference_dataset = ViTDetDataset(
            cfg,
            image_rgb[:, :, ::-1].copy(),
            boxes,
            right,
            rescale_factor=1.2,
            train=False,
        )
        reference = torch.stack(
            [
                torch.from_numpy(reference_dataset[index]["img"])
                for index in range(len(boxes))
            ]
        )
        actual = torch.stack(
            _preprocess_hamer_crops_torch(
                image_rgb,
                boxes,
                right,
                model_cfg=cfg,
                rescale_factor=1.2,
                device=torch.device("cpu"),
            )
        )
        no_gaussian = torch.stack(
            _preprocess_hamer_crops_torch(
                image_rgb,
                boxes,
                right,
                model_cfg=cfg,
                rescale_factor=1.2,
                device=torch.device("cpu"),
                gaussian_mode="off",
            )
        )

        difference = (actual - reference).abs()
        self.assertLess(float(difference.mean()), 0.002)
        self.assertLess(float(difference.max()), 0.08)
        cosine = torch.nn.functional.cosine_similarity(
            actual.flatten(1),
            reference.flatten(1),
        )
        self.assertTrue(bool((cosine > 0.999).all()), cosine.tolist())
        self.assertEqual(tuple(no_gaussian.shape), tuple(actual.shape))
        self.assertTrue(bool(torch.isfinite(no_gaussian).all()))

    def test_offline_dataset_ignores_legacy_serialized_image_paths(self):
        dataset = HandDataset.__new__(HandDataset)
        dataset.online_hamer_enabled = False
        serialized_paths = '["frame0.jpg", "frame1.jpg"]'
        sample = {
            "length": 2,
            "image_paths": serialized_paths,
        }

        attached = dataset._attach_online_image_paths(
            sample,
            Path("legacy_reconstruction.h5"),
        )

        self.assertFalse(attached)
        self.assertNotIn("image_paths", sample)

    def test_online_dataset_parses_serialized_image_paths(self):
        dataset = HandDataset.__new__(HandDataset)
        dataset.online_hamer_enabled = True
        dataset.dataset_name = "arctic"
        sample = {
            "length": 2,
            "image_paths": '["frame0.jpg", "frame1.jpg"]',
        }

        attached = dataset._attach_online_image_paths(
            sample,
            Path("legacy_reconstruction.h5"),
        )

        self.assertTrue(attached)
        self.assertEqual(sample["image_paths"], ["frame0.jpg", "frame1.jpg"])

    def test_online_dataset_slices_full_serialized_paths_for_materialized_window(self):
        dataset = HandDataset.__new__(HandDataset)
        dataset.online_hamer_enabled = True
        dataset.dataset_name = "arctic"
        sample = {
            "length": 2,
            "source_length": 5,
            "window_start": 2,
            "window_end": 4,
            "image_paths": json.dumps([
                "frame0.jpg",
                "frame1.jpg",
                "frame2.jpg",
                "frame3.jpg",
                "frame4.jpg",
            ]),
        }

        attached = dataset._attach_online_image_paths(
            sample,
            Path("legacy_materialized_window.h5"),
        )

        self.assertTrue(attached)
        self.assertEqual(sample["image_paths"], ["frame2.jpg", "frame3.jpg"])

    def test_v6_4_over_3_matches_v3_tight_box_times_2(self):
        cfg = CfgNode(
            {
                "MODEL": {
                    "IMAGE_SIZE": 256,
                    "IMAGE_MEAN": [0.485, 0.456, 0.406],
                    "IMAGE_STD": [0.229, 0.224, 0.225],
                    "BBOX_SHAPE": [192, 256],
                }
            }
        )
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        tight_box = np.asarray([[200.0, 200.0, 300.0, 300.0]], dtype=np.float32)
        v6_box = np.asarray([[175.0, 175.0, 325.0, 325.0]], dtype=np.float32)
        right = np.asarray([1.0], dtype=np.float32)

        old_item = ViTDetDataset(
            cfg,
            image,
            tight_box,
            right,
            rescale_factor=2.0,
        )[0]
        v6_item = ViTDetDataset(
            cfg,
            image,
            v6_box,
            right,
            rescale_factor=4.0 / 3.0,
        )[0]

        self.assertAlmostEqual(old_item["box_size"], v6_item["box_size"], places=4)
        # Both paths also receive HaMeR's common 4/3 aspect expansion.
        self.assertAlmostEqual(old_item["box_size"], 100.0 * 2.0 * 4.0 / 3.0, places=4)

    @staticmethod
    def make_model(*, training: bool = True) -> GENHAND:
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        model.online_hamer_cfg = {
            "enabled": True,
            "run_during_eval": True,
            "rescale_factor": 4.0 / 3.0,
            "missing_image_policy": "error",
            "batch_size": 8,
        }
        model._online_hamer_runtime = None
        model._get_online_hamer_runtime = lambda device: {"device": device}
        model.train(training)
        return model

    @staticmethod
    def make_batch() -> dict:
        return {
            "bbx_xys": torch.tensor(
                [[
                    [[100.0, 120.0, 90.0], [130.0, 140.0, 80.0]],
                    [[101.0, 121.0, 91.0], [131.0, 141.0, 81.0]],
                ]]
            ),
            "length": torch.tensor([2]),
            "image_paths": [["frame0.png", "frame1.png"]],
            "mask": {
                "has_img_mask": torch.tensor([[True, True]]),
                "has_bbx_mask": torch.tensor(
                    [[[True, True], [True, False]]]
                ),
                "hand_valid_mask": torch.tensor(
                    [[[True, True], [True, True]]]
                ),
            },
        }

    def test_full_online_encoding_without_offline_fallback(self):
        model = self.make_model(training=True)
        batch = self.make_batch()
        captured = {}

        def fake_encode(
            image_paths,
            bbx_xys,
            encode_mask,
            rescale_factors,
            *,
            runtime,
            batch_size,
            preprocess_backend,
            gaussian_mode,
            temporal_stride,
            amp_dtype,
            video_workers,
            video_prefetch_buffer,
        ):
            captured["encode_mask"] = encode_mask.clone()
            captured["factors"] = torch.as_tensor(rescale_factors).clone()
            captured["preprocess_backend"] = preprocess_backend
            captured["gaussian_mode"] = gaussian_mode
            captured["temporal_stride"] = temporal_stride
            captured["amp_dtype"] = amp_dtype
            captured["video_workers"] = video_workers
            captured["video_prefetch_buffer"] = video_prefetch_buffer
            features = torch.full(
                (*encode_mask.shape, 1024),
                3.0,
                device=bbx_xys.device,
            )
            return features, encode_mask.clone(), {
                "requested_hands": int(encode_mask.sum()),
                "encoded_hands": int(encode_mask.sum()),
                "missing_frames": 0,
                "read_frames": 2,
            }

        with patch(
            "hamer.encode_imgseq.encode_batch_from_bbx_paths",
            side_effect=fake_encode,
        ):
            changed = model._maybe_refresh_online_hamer_features(
                batch,
                mode="regression",
            )

        self.assertTrue(changed)
        expected_mask = torch.tensor(
            [[[True, True], [True, False]]]
        )
        torch.testing.assert_close(captured["encode_mask"], expected_mask)
        torch.testing.assert_close(
            captured["factors"], torch.tensor([4.0 / 3.0])
        )
        self.assertEqual(captured["preprocess_backend"], "skimage")
        self.assertEqual(captured["gaussian_mode"], "reference")
        self.assertEqual(captured["temporal_stride"], 1)
        self.assertEqual(captured["amp_dtype"], "inherit")
        self.assertEqual(captured["video_workers"], 1)
        self.assertEqual(captured["video_prefetch_buffer"], 2)
        self.assertEqual(batch["f_imgseq"].shape, (1, 2, 2, 1024))
        torch.testing.assert_close(
            batch["mask"]["has_f_imgseq_mask"], expected_mask
        )
        self.assertNotIn("_bbx_augmentation_params", batch)

    def test_unaugmented_validation_also_encodes(self):
        model = self.make_model(training=False)
        batch = self.make_batch()

        def fake_encode(*args, **kwargs):
            encode_mask = args[2]
            return (
                torch.ones((*encode_mask.shape, 1024)),
                encode_mask.clone(),
                {
                    "requested_hands": int(encode_mask.sum()),
                    "encoded_hands": int(encode_mask.sum()),
                    "missing_frames": 0,
                    "read_frames": 2,
                },
            )

        with patch(
            "hamer.encode_imgseq.encode_batch_from_bbx_paths",
            side_effect=fake_encode,
        ):
            changed = model._maybe_refresh_online_hamer_features(
                batch,
                mode="regression",
            )
        self.assertTrue(changed)
        self.assertTrue(batch["mask"]["has_f_imgseq_mask"].any())


if __name__ == "__main__":
    unittest.main()
