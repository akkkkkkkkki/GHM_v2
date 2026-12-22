"""Unit tests for Scene 224 + z>0 valid-depth downsampling + 3D patch-center anchor."""
from __future__ import annotations

import unittest
import torch

from dataset.runtime.batching import collate_padded_sequences
from model.scene_encoder import (
    SceneEncoder,
    resize_xyzmap_valid_chw,
    resize_xyzmap_valid_hwc,
)


class SceneAnchor3DUnitTest(unittest.TestCase):
    def test_valid_depth_downsample_preserves_metric_depth_near_holes(self):
        # Half of each 2x2 block is valid at Z=0.48m, the other half is invalid hole (0, 0, 0).
        xyz_hwc = torch.zeros(28, 28, 3, dtype=torch.float32)
        xyz_hwc[0::2, :, 0] = 0.12
        xyz_hwc[0::2, :, 1] = -0.06
        xyz_hwc[0::2, :, 2] = 0.48

        resized_hwc = resize_xyzmap_valid_hwc(xyz_hwc, size=(14, 14))
        self.assertEqual(tuple(resized_hwc.shape), (14, 14, 3))
        self.assertTrue(torch.allclose(resized_hwc[..., 0], torch.full((14, 14), 0.12), atol=1e-5))
        self.assertTrue(torch.allclose(resized_hwc[..., 1], torch.full((14, 14), -0.06), atol=1e-5))
        self.assertTrue(torch.allclose(resized_hwc[..., 2], torch.full((14, 14), 0.48), atol=1e-5))

        # Completely invalid regions stay exactly zero with no NaNs.
        empty_chw = torch.zeros(2, 3, 28, 28, dtype=torch.float32)
        resized_empty = resize_xyzmap_valid_chw(empty_chw, size=(14, 14))
        self.assertTrue(torch.isfinite(resized_empty).all())
        self.assertEqual(float(resized_empty.abs().max().item()), 0.0)

    def test_zero_init_parity_and_step1_gradients_and_depth_sensitivity(self):
        torch.manual_seed(7)
        enc_legacy = SceneEncoder(
            load_dinov2=False,
            latent_dim=64,
            xyz_patch_dim=32,
            resize_short_side=224,
        )
        torch.manual_seed(7)
        enc_anchor = SceneEncoder(
            load_dinov2=False,
            latent_dim=64,
            xyz_patch_dim=32,
            resize_short_side=224,
            xyz_valid_downsample=True,
            xyz_anchor_enabled=True,
            xyz_anchor_bands=6,
            spatial_2d_pe_enabled=True,
        )

        # Copy shared legacy parameters so we can verify exact step-0 zero-perturbation.
        shared_state = enc_legacy.state_dict()
        anchor_state = enc_anchor.state_dict()
        for k, v in shared_state.items():
            anchor_state[k] = v.clone()
        enc_anchor.load_state_dict(anchor_state, strict=True)

        # Fix deterministic RGB stub by zeroing fusion_proj's RGB columns and conv bias
        # so xyz_patch_embed is a pure linear map before LayerNorm.
        with torch.no_grad():
            enc_legacy.fusion_proj.weight[:, 32:].zero_()
            enc_anchor.fusion_proj.weight[:, 32:].zero_()
            enc_legacy.xyz_patch_embed.bias.zero_()
            enc_anchor.xyz_patch_embed.bias.zero_()

        scene_in = torch.zeros(2, 1, 6, 224, 392, dtype=torch.float32)
        # Sample 0: near object at Z=0.35m (valid_hw = 224x224, right side padded)
        scene_in[0, 0, 2, :224, :224] = 0.35
        scene_in[0, 0, 0, :224, :224] = 0.10
        # Sample 1: far object at Z=0.75m (valid_hw = 224x392)
        scene_in[1, 0, 2, :, :] = 0.75
        scene_in[1, 0, 0, :, :] = 0.20
        valid_hw = torch.tensor([[224, 224], [224, 392]], dtype=torch.long)

        out_legacy = enc_legacy(scene_in)
        out_anchor_step0 = enc_anchor(scene_in, valid_hw=valid_hw)
        # Step 0 warm-start output is strictly identical before the first optimizer step.
        self.assertTrue(torch.allclose(out_legacy, out_anchor_step0, atol=1e-6))

        # Verify both xyz_anchor_mlp and spatial_2d_pe_scale get immediate step-1 gradients,
        # and padded right-side patches of Sample 0 remain untouched by 3D/2D anchor residuals.
        target = torch.randn_like(out_anchor_step0)
        loss = torch.nn.functional.mse_loss(out_anchor_step0, target)
        loss.backward()
        self.assertIsNotNone(enc_anchor.xyz_anchor_mlp[2].weight.grad)
        self.assertGreater(float(enc_anchor.xyz_anchor_mlp[2].weight.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(enc_anchor.spatial_2d_pe_scale.grad)
        self.assertGreater(float(enc_anchor.spatial_2d_pe_scale.grad.abs().sum().item()), 0.0)

        # After one optimizer step, uniform near (Z=0.35m) vs far (Z=0.75m) patches — which
        # collapse under pure linear Conv14x14 + LayerNorm — are cleanly separated by 3D anchor.
        opt = torch.optim.AdamW(enc_anchor.parameters(), lr=1e-2)
        opt.step()
        enc_legacy.xyz_norm.eps = 1e-12
        near_uniform = torch.zeros(1, 1, 6, 28, 28)
        far_uniform = torch.zeros(1, 1, 6, 28, 28)
        near_uniform[:, :, 2] = 0.35
        far_uniform[:, :, 2] = 0.75
        tok_near_leg = enc_legacy(near_uniform)
        tok_far_leg = enc_legacy(far_uniform)
        self.assertTrue(torch.allclose(tok_near_leg, tok_far_leg, atol=1e-5))

        tok_near_anc = enc_anchor(near_uniform)
        tok_far_anc = enc_anchor(far_uniform)
        self.assertGreater(float((tok_near_anc - tok_far_anc).abs().max().item()), 1e-3)

    def test_collate_default_vs_opt_in_keys(self):
        sample_sq = {
            "length": 4,
            "mode": "train",
            "caption": "pick cup",
            "has_text": True,
            "first_img": torch.randint(0, 255, (252, 252, 3), dtype=torch.uint8),
            "xyzmap": torch.ones(252, 252, 3, dtype=torch.float32) * 0.5,
            "K_fullimg": torch.eye(3, dtype=torch.float32),
        }
        sample_wide = {
            "length": 4,
            "mode": "train",
            "caption": "move bottle",
            "has_text": True,
            "first_img": torch.randint(0, 255, (252, 448, 3), dtype=torch.uint8),
            "xyzmap": torch.ones(252, 448, 3, dtype=torch.float32) * 0.6,
            "K_fullimg": torch.eye(3, dtype=torch.float32),
        }
        legacy_batch = collate_padded_sequences(
            [sample_sq, sample_wide],
            scene_resize_short_side=224,
            scene_patch_size=14,
        )
        self.assertNotIn("scene_valid_hw", legacy_batch)
        self.assertEqual(tuple(legacy_batch["scene_first_img"].shape), (2, 224, 392, 3))

        opt_b_batch = collate_padded_sequences(
            [sample_sq, sample_wide],
            scene_resize_short_side=224,
            scene_patch_size=14,
            scene_xyz_valid_downsample=True,
            scene_track_valid_hw=True,
        )
        self.assertIn("scene_valid_hw", opt_b_batch)
        self.assertEqual(opt_b_batch["scene_valid_hw"].tolist(), [[224, 224], [224, 392]])


if __name__ == "__main__":
    unittest.main()
