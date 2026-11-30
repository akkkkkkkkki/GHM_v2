import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.full_image_condition import _pool_patch_grid, encode_full_image_paths
from model.gen_hand import GENHAND
from demo.common import prepare_demo_sample
from model.network.projective_rope import (
    FullImagePRoPEConditioner,
    ProjectiveRoPEAttention,
    _invert_se3,
)


def make_cameras(batch_size: int, num_frames: int):
    viewmats = torch.eye(4).repeat(batch_size, num_frames, 1, 1)
    viewmats[:, :, 0, 3] = torch.linspace(0.0, 0.15, num_frames)
    viewmats[:, :, 2, 3] = torch.linspace(0.0, 0.05, num_frames)
    intrinsics = torch.tensor(
        [[420.0, 0.0, 320.0], [0.0, 415.0, 240.0], [0.0, 0.0, 1.0]]
    ).repeat(batch_size, 1, 1)
    image_sizes = torch.tensor([480.0, 640.0]).repeat(
        batch_size, num_frames, 1
    )
    return viewmats, intrinsics, image_sizes


class ProjectiveRoPEAttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.batch_size = 2
        self.num_frames = 3
        self.grid_shape = (2, 2)
        self.tokens = torch.randn(
            self.batch_size,
            self.num_frames,
            4,
            32,
        )
        self.viewmats, self.intrinsics, self.image_sizes = make_cameras(
            self.batch_size, self.num_frames
        )
        self.frame_mask = torch.tensor(
            [[True, True, True], [True, True, False]]
        )
        self.attention = ProjectiveRoPEAttention(
            embed_dim=32, num_heads=2, dropout=0.0
        ).eval()

    def run_attention(self, viewmats, intrinsics=None):
        return self.attention(
            self.tokens,
            viewmats=viewmats,
            intrinsics=(self.intrinsics if intrinsics is None else intrinsics),
            image_sizes=self.image_sizes,
            frame_mask=self.frame_mask,
            grid_shape=self.grid_shape,
        )

    def test_shape_finite_and_invalid_frames_zero(self):
        output = self.run_attention(self.viewmats)
        self.assertEqual(output.shape, self.tokens.shape)
        self.assertTrue(torch.isfinite(output).all())
        torch.testing.assert_close(
            output[1, 2], torch.zeros_like(output[1, 2])
        )

    def test_global_world_coordinate_change_is_invariant(self):
        angle = torch.tensor(0.37)
        cosine, sine = angle.cos(), angle.sin()
        world_change = torch.eye(4)
        world_change[:3, :3] = torch.tensor(
            [
                [cosine, 0.0, sine],
                [0.0, 1.0, 0.0],
                [-sine, 0.0, cosine],
            ]
        )
        world_change[:3, 3] = torch.tensor([0.3, -0.2, 0.1])
        changed_viewmats = self.viewmats @ _invert_se3(world_change)
        original = self.run_attention(self.viewmats)
        changed = self.run_attention(changed_viewmats)
        torch.testing.assert_close(original, changed, rtol=2e-4, atol=2e-5)

    def test_intrinsics_change_attention(self):
        changed_intrinsics = self.intrinsics.clone()
        changed_intrinsics[:, 0, 0] *= 1.4
        original = self.run_attention(self.viewmats)
        changed = self.run_attention(
            self.viewmats, intrinsics=changed_intrinsics
        )
        self.assertGreater((original - changed).abs().max().item(), 1e-5)


class FullImageConditionerTest(unittest.TestCase):
    def test_demo_sample_adds_batch_dimension_to_image_paths(self):
        raw_sample = {
            "length": 2,
            "image_paths": ["frame0.png", "frame1.png"],
            "mask": {"has_img_mask": torch.tensor([True, False])},
        }

        batch = prepare_demo_sample(
            raw_sample,
            text="",
            mode="reconstruction",
        )

        self.assertEqual(
            batch["image_paths"],
            [["frame0.png", "frame1.png"]],
        )
        self.assertEqual(batch["mask"]["has_img_mask"].shape, (1, 2))

    def test_missing_local_media_clears_has_img_mask(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / "valid.png"
            empty = root / "empty.png"
            valid.write_bytes(b"not-empty")
            empty.touch()
            result = GENHAND._mask_unavailable_image_paths(
                [[str(valid), str(empty), str(root / "missing.png")]],
                torch.ones(1, 3, dtype=torch.bool),
            )
        torch.testing.assert_close(
            result,
            torch.tensor([[True, False, False]]),
        )

    def test_zero_initialized_output_opens_gradient_path_after_one_step(self):
        torch.manual_seed(11)
        batch_size, num_frames = 1, 2
        conditioner = FullImagePRoPEConditioner(
            input_dim=8,
            output_dim=16,
            attention_dim=32,
            num_heads=2,
            num_layers=1,
            temporal_window=2,
            dropout=0.0,
        )
        optimizer = torch.optim.SGD(conditioner.parameters(), lr=0.1)
        patch_tokens = torch.randn(batch_size, num_frames, 4, 8)
        viewmats, intrinsics, image_sizes = make_cameras(
            batch_size, num_frames
        )
        frame_mask = torch.ones(batch_size, num_frames, dtype=torch.bool)

        def train_once():
            optimizer.zero_grad(set_to_none=True)
            output = conditioner(
                patch_tokens,
                viewmats=viewmats,
                intrinsics=intrinsics,
                image_sizes=image_sizes,
                frame_mask=frame_mask,
                grid_shape=(2, 2),
            )
            (output - 1.0).square().mean().backward()

        train_once()
        final_projection = conditioner.output_proj[-1]
        self.assertGreater(final_projection.weight.grad.abs().sum().item(), 0.0)
        first_qkv_grad = conditioner.blocks[0].attn.qkv.weight.grad
        self.assertTrue(
            first_qkv_grad is None or first_qkv_grad.abs().sum().item() == 0.0
        )
        optimizer.step()

        train_once()
        second_qkv_grad = conditioner.blocks[0].attn.qkv.weight.grad
        self.assertIsNotNone(second_qkv_grad)
        self.assertGreater(second_qkv_grad.abs().sum().item(), 0.0)

    def test_online_encoder_preserves_patch_sequence_and_availability(self):
        class FakeEncoder(nn.Module):
            patch_size = (2, 2)

            def forward_features(self, images):
                batch_size = images.shape[0]
                features = torch.arange(
                    batch_size * 4 * 3,
                    dtype=images.dtype,
                    device=images.device,
                ).reshape(batch_size, 4, 3)
                return {"x_norm_patchtokens": features}

        requested_mask = torch.tensor([[True, False], [True, True]])
        image_paths = [["a.png", ""], ["b.png", "c.png"]]
        fake_image = np.zeros((6, 8, 3), dtype=np.uint8)
        with patch(
            "model.full_image_condition.load_rgb_locator",
            return_value=fake_image,
        ) as load_mock:
            features, encoded_mask, image_sizes = encode_full_image_paths(
                image_paths,
                requested_mask,
                rgb_encoder=FakeEncoder(),
                feature_dim=3,
                input_size=(4, 4),
                output_grid=(2, 2),
                encoder_batch_size=2,
            )
        self.assertEqual(load_mock.call_count, 3)
        self.assertEqual(features.shape, (2, 2, 4, 3))
        torch.testing.assert_close(encoded_mask, requested_mask)
        torch.testing.assert_close(
            image_sizes[requested_mask],
            torch.tensor([[6.0, 8.0]]).repeat(3, 1),
        )
        torch.testing.assert_close(
            features[0, 1], torch.zeros_like(features[0, 1])
        )

    def test_online_encoder_groups_consecutive_video_frames(self):
        class FakeEncoder(nn.Module):
            patch_size = (2, 2)

            def forward_features(self, images):
                return {
                    "x_norm_patchtokens": torch.zeros(
                        images.shape[0], 4, 3, dtype=images.dtype
                    )
                }

        paths = [[f"clip.mp4#frame={frame}" for frame in range(10, 14)]]
        requested_mask = torch.ones(1, 4, dtype=torch.bool)
        fake_image = np.zeros((6, 8, 3), dtype=np.uint8)

        def decode_batch(_video_path, frame_indices, **_kwargs):
            return {frame_index: fake_image for frame_index in frame_indices}

        with patch(
            "model.full_image_condition.load_rgb_video_frames",
            side_effect=decode_batch,
        ) as batch_decode, patch(
            "model.full_image_condition.load_rgb_locator"
        ) as single_decode:
            _, encoded_mask, _ = encode_full_image_paths(
                paths,
                requested_mask,
                rgb_encoder=FakeEncoder(),
                feature_dim=3,
                input_size=(4, 4),
                output_grid=(2, 2),
                encoder_batch_size=4,
                decode_workers=2,
                video_decode_group_size=2,
            )

        self.assertEqual(batch_decode.call_count, 2)
        single_decode.assert_not_called()
        torch.testing.assert_close(encoded_mask, requested_mask)

    def test_pool_grid_and_zero_initialized_condition(self):
        patch_tokens = torch.arange(2 * 16 * 8, dtype=torch.float32).reshape(
            2, 16, 8
        )
        pooled = _pool_patch_grid(
            patch_tokens,
            source_grid=(4, 4),
            output_grid=(2, 2),
        )
        self.assertEqual(pooled.shape, (2, 4, 8))

        batch_size, num_frames = 2, 5
        viewmats, intrinsics, image_sizes = make_cameras(
            batch_size, num_frames
        )
        frame_mask = torch.ones(batch_size, num_frames, dtype=torch.bool)
        conditioner = FullImagePRoPEConditioner(
            input_dim=8,
            output_dim=16,
            attention_dim=32,
            num_heads=2,
            num_layers=1,
            temporal_window=3,
            dropout=0.0,
        ).eval()
        conditions = conditioner(
            torch.randn(batch_size, num_frames, 4, 8),
            viewmats=viewmats,
            intrinsics=intrinsics,
            image_sizes=image_sizes,
            frame_mask=frame_mask,
            grid_shape=(2, 2),
        )
        self.assertEqual(conditions.shape, (batch_size, num_frames, 16))
        torch.testing.assert_close(conditions, torch.zeros_like(conditions))


class FullImageConditionSumIntegrationTest(unittest.TestCase):
    def test_shared_condition_enters_both_512d_hands_and_stays_1024d(self):
        class ConstantConditioner(nn.Module):
            def forward(self, patch_tokens, *, frame_mask, **kwargs):
                del kwargs
                batch_size, num_frames = patch_tokens.shape[:2]
                values = torch.full(
                    (batch_size, num_frames, 512),
                    2.0,
                    device=patch_tokens.device,
                )
                return values * frame_mask[..., None]

        model = GENHAND.__new__(GENHAND)
        nn.Module.__init__(model)
        model.pipeline = SimpleNamespace(
            args=SimpleNamespace(in_attr=["f_imgseq"])
        )
        model.full_image_condition_enabled = True
        model.full_image_grid_shape = (2, 2)
        model.full_image_conditioner = ConstantConditioner()
        model.imgseq_embedder = nn.Identity()
        model.latent_dim = 512
        model.use_cond_exists_as_input = False
        model.test_mode = "reconstruction"
        model.model_cfg = {"disable_kp2d_in_reconstruction": True}
        model.mano0_requires_no_f_imgseq = True

        batch_size, num_frames = 1, 2
        batch = {
            "B": batch_size,
            "L": num_frames,
            "device": torch.device("cpu"),
            "length": torch.tensor([num_frames]),
            "mode": "reconstruction",
            "mask": {
                "hand_valid_mask": torch.ones(
                    batch_size, num_frames, 2, dtype=torch.bool
                ),
                "has_img_mask": torch.tensor([[True, False]]),
                "has_f_imgseq_mask": torch.ones(
                    batch_size, num_frames, 2, dtype=torch.bool
                ),
                "has_fullimg_mask": torch.ones(
                    batch_size, num_frames, dtype=torch.bool
                ),
                "has_bbx_mask": torch.zeros(
                    batch_size, num_frames, 2, dtype=torch.bool
                ),
            },
            "bbx_xys": torch.zeros(batch_size, num_frames, 2, 3),
            "f_imgseq": torch.zeros(batch_size, num_frames, 2, 512),
            "f_fullimg_patches": torch.randn(
                batch_size, num_frames, 4, 8
            ),
            "fullimg_image_sizes": torch.tensor(
                [[[480.0, 640.0], [480.0, 640.0]]]
            ),
            "T_w2c_raw": torch.eye(4).repeat(
                batch_size, num_frames, 1, 1
            ),
            "K_fullimg": torch.eye(3).repeat(batch_size, 1, 1),
            "target_x": torch.zeros(batch_size, num_frames, 4),
            "scene_tokens": None,
            "encoded_text": None,
        }
        result = model.create_condition_mask(
            batch,
            cond_mask_cfg={
                "mask_text_prob": {},
                "mask_text_scene_prob": {},
                "mask_img_prob": 0.0,
                "mask_scene_prob": 0.0,
                "mask_cam_prob": 0.0,
            },
            mode=None,
            train=False,
        )
        self.assertEqual(result["f_cond"].shape, (1, 2, 1024))
        expected = torch.zeros(1, 2, 512)
        expected[:, 0] = 2.0
        torch.testing.assert_close(result["f_cond"][..., :512], expected)
        torch.testing.assert_close(result["f_cond"][..., 512:], expected)


if __name__ == "__main__":
    unittest.main()
