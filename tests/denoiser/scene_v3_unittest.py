"""Unit tests for Scene-Centric v3 Ablation (Variant 1: 224 No-LN Metric SceneEncoder;
Variant 2: + 3D Scene Contact Heatmap & Dynamic Verb Losses)."""
from __future__ import annotations

import sys
import unittest

import torch

from model.hand_denoiser import HandDenoiser
from model.network.cfg_sampler import ClassifierFreeSampleModel
from model.scene_encoder import SceneEncoder
from script.train_minimal import build_cfg, parse_args


class SceneV3AblationTest(unittest.TestCase):
    def test_scene_encoder_no_xyz_layernorm_preserves_metric_depth_difference(self):
        enc_legacy = SceneEncoder(
            load_dinov2=False,
            resize_short_side=224,
            latent_dim=512,
            use_xyz_layernorm=True,
            xyz_anchor_enabled=False,
        ).eval()
        enc_v3 = SceneEncoder(
            load_dinov2=False,
            resize_short_side=224,
            latent_dim=512,
            use_xyz_layernorm=False,
            xyz_anchor_enabled=True,
            xyz_anchor_zero_init=False,
            spatial_2d_pe_enabled=True,
        ).eval()

        # Constant patch along same ray direction at 0.35m vs 0.70m
        ray = torch.tensor([0.1, -0.05, 1.0], dtype=torch.float32).view(1, 3, 1, 1)
        xyz_near = (ray * 0.35).expand(1, 3, 224, 224).clone()
        xyz_far = (ray * 0.70).expand(1, 3, 224, 224).clone()
        # Add NaN/outlier corner to verify sanitization
        xyz_far[:, 2, :5, :5] = float("nan")
        rgb_zero = torch.zeros((1, 3, 224, 224), dtype=torch.float32)

        torch.manual_seed(123)
        out_near = enc_v3(torch.cat([xyz_near, rgb_zero], dim=1), return_dict=True)
        torch.manual_seed(123)
        out_far = enc_v3(torch.cat([xyz_far, rgb_zero], dim=1), return_dict=True)

        self.assertTrue(torch.isfinite(out_far["scene_tokens"]).all())
        xyz_diff = float((out_near["xyz_features"] - out_far["xyz_features"]).abs().mean().item())
        tok_diff = float((out_near["scene_tokens"] - out_far["scene_tokens"]).abs().mean().item())
        self.assertGreater(xyz_diff, 1e-2)
        self.assertGreater(tok_diff, 1e-2)

    def test_heatmap_head_gradients_and_cfg_uncond_zero_gate(self):
        B, L, H, W = 2, 16, 224, 224
        N_scene = (H // 14) * (W // 14)
        denoiser = HandDenoiser(
            num_layers=2,
            context_ca_strategy="split",
            coord_token_mode="none",
            mano0_token_mode="append_scene",
            pred_cam_parameterization="direct",
            pred_cam_stats_path=None,
            allow_empty_context_mask=True,
            interleaved_target_mode="visual_3d",
            scene_prompt_fusion_layers=2,
            injection_backend="sinkfree_gated",
            text_ca_use_rope=False,
            scene_ca_use_rope=False,
            scene_contact_heatmap_enabled=True,
        )
        # Unstick zero-init CA out_proj for 1-step upstream residual gradient check (matches step2_interleaved_unittest)
        with torch.no_grad():
            for name, p in denoiser.named_parameters():
                if "scene_ca_layers" in name and p.abs().max() == 0.0:
                    p.normal_(0.0, 0.01)
        x_t = torch.randn(B, L, 230, requires_grad=True)
        t = torch.tensor([15, 200], dtype=torch.long)
        xyz_resized = torch.full((B, 3, H, W), 0.55, dtype=torch.float32)
        y = {
            "f_cond": torch.randn(B, L, 1024),
            "encoded_text": torch.randn(B, 77, 1024),
            "scene_tokens": torch.randn(B, 1, N_scene, 512, requires_grad=True),
            "scene_xyz_resized": xyz_resized,
            "scene_spatial_size": (H, W),
            "has_text_sample": torch.tensor([True, False]),  # sample 1 is CFG uncond!
            "has_scene_sample": torch.tensor([True, True]),
            "mano0_tokens": torch.randn(B, 2, 1024),
            "mask": torch.ones(B, L, dtype=torch.bool),
            "length": torch.full((B,), L, dtype=torch.long),
        }
        out = denoiser(x_t, t, y)
        self.assertIn("scene_contact_logits", out)
        self.assertEqual(tuple(out["scene_contact_logits"].shape), (B, N_scene, 2))
        self.assertEqual(tuple(out["scene_patch_xyz"].shape), (B, N_scene, 3))
        self.assertEqual(tuple(out["scene_patch_valid"].shape), (B, N_scene))

        # Verify gradients flow through both pred_x_start (residual highlight) and heatmap BCE
        loss = out["pred_x_start"].pow(2).mean() + out["scene_contact_logits"][0].sigmoid().mean()
        loss.backward()
        self.assertIsNotNone(denoiser.scene_contact_head[1].weight.grad)
        self.assertGreater(float(denoiser.scene_contact_head[1].weight.grad.abs().max()), 0.0)
        self.assertIsNotNone(denoiser.scene_contact_inject[0].weight.grad)
        self.assertGreater(float(denoiser.scene_contact_inject[0].weight.grad.abs().max()), 0.0)

        # Also verify ClassifierFreeSampleModel handles bool scene_patch_valid cleanly during CFG sampling
        denoiser.eval()
        cfg_model = ClassifierFreeSampleModel(denoiser, strict_text_uncond=True)
        y_cfg = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in y.items()}
        y_cfg["scale"] = 3.0
        with torch.no_grad():
            cfg_out = cfg_model(x_t.detach(), t, y=y_cfg)
        self.assertEqual(cfg_out["scene_patch_valid"].dtype, torch.bool)
        self.assertTrue(torch.isfinite(cfg_out["pred_x_start"]).all())

    def test_v3a_and_v3b_configs_resolve_cleanly(self):
        old_argv = list(sys.argv)
        try:
            sys.argv = ["train_minimal.py", "--exp", "pilot_scene_v3a_hi224_noln", "--no-load-llm"]
            cfg_a = build_cfg(parse_args())
            self.assertEqual(int(cfg_a.model.pipeline.scene_encoder.resize_short_side), 224)
            self.assertFalse(bool(cfg_a.model.pipeline.scene_encoder.use_xyz_layernorm))
            self.assertTrue(bool(cfg_a.model.pipeline.scene_encoder.xyz_valid_downsample))
            self.assertTrue(bool(cfg_a.model.pipeline.scene_encoder.xyz_anchor_enabled))
            self.assertEqual(float(cfg_a.model.pipeline.args.weights.get("scene_contact_heatmap", 0.0)), 0.0)
            self.assertEqual(float(cfg_a.model.pipeline.args.weights.get("transl_c0_vel", 0.0)), 0.0)

            sys.argv = ["train_minimal.py", "--exp", "pilot_scene_v3b_hi224_noln_heatmap_dyn", "--no-load-llm"]
            cfg_b = build_cfg(parse_args())
            self.assertEqual(int(cfg_b.model.pipeline.scene_encoder.resize_short_side), 224)
            self.assertFalse(bool(cfg_b.model.pipeline.scene_encoder.use_xyz_layernorm))
            self.assertTrue(bool(cfg_b.model.pipeline.model_cfg.denoiser.scene_contact_heatmap_enabled))
            self.assertEqual(float(cfg_b.model.pipeline.args.weights.scene_contact_heatmap), 0.15)
            self.assertEqual(float(cfg_b.model.pipeline.args.weights.transl_c0_vel), 1.5)
            self.assertEqual(float(cfg_b.model.pipeline.args.weights.delta_global_orient_prev_chordal), 0.20)

            sys.argv = ["train_minimal.py", "--exp", "pilot_scene_v3c_hi224_noln_future_heatmap", "--no-load-llm"]
            cfg_c = build_cfg(parse_args())
            src_names_c = [str(s.get("name")) for s in cfg_c.data.train_sources]
            removed_c = set(cfg_c.data.get("_remove_train_sources", []))
            effective_c = [n for n in src_names_c if n not in removed_c]
            self.assertNotIn("text120_ego_egodex", effective_c)
            self.assertNotIn("recon120_ego_egodex", effective_c)
            self.assertNotIn("text120_ego_xperience", effective_c)
            self.assertEqual(len(effective_c), 13)
            self.assertEqual(float(cfg_c.data.train_epoch_sample_rate_by_source.text120_ego_arctic), 0.25)
            self.assertTrue(bool(cfg_c.model.pipeline.model_cfg.denoiser.scene_contact_heatmap_enabled))
            self.assertEqual(float(cfg_c.model.pipeline.args.weights.scene_contact_heatmap), 0.04)
            self.assertEqual(int(cfg_c.model.pipeline.args.scene_contact_start_frame), 24)
            self.assertAlmostEqual(float(cfg_c.model.pipeline.args.scene_contact_idle_hand_disp_m), 0.035)
            self.assertEqual(float(cfg_c.model.pipeline.args.weights.get("transl_c0_vel", 0.0)), 0.0)
            self.assertEqual(float(cfg_c.model.pipeline.args.weights.get("delta_global_orient_prev_chordal", 0.0)), 0.0)

            sys.argv = ["train_minimal.py", "--exp", "pilot_scene_v3d_hi224_noln_future_heatmap_ungated", "--no-load-llm"]
            cfg_d = build_cfg(parse_args())
            self.assertTrue(bool(cfg_d.model.model_cfg.no_weight_decay_on_1d_and_gates))
            self.assertFalse(bool(cfg_d.model.pipeline.model_cfg.denoiser.sinkfree_use_residual_gates))
            self.assertFalse(bool(cfg_d.model.pipeline.model_cfg.denoiser.scene_contact_3d_anchor_enabled))
            self.assertEqual(float(cfg_d.data.train_epoch_sample_rate_by_source.text120_ego_arctic), 0.25)

            sys.argv = ["train_minimal.py", "--exp", "pilot_scene_v3e_hi224_noln_future_heatmap_ungated_anchor3d", "--no-load-llm"]
            cfg_e = build_cfg(parse_args())
            self.assertTrue(bool(cfg_e.model.model_cfg.no_weight_decay_on_1d_and_gates))
            self.assertFalse(bool(cfg_e.model.pipeline.model_cfg.denoiser.sinkfree_use_residual_gates))
            self.assertTrue(bool(cfg_e.model.pipeline.model_cfg.denoiser.scene_contact_3d_anchor_enabled))
            self.assertEqual(int(cfg_e.model.pipeline.model_cfg.denoiser.scene_contact_3d_anchor_ramp_frames), 24)
        finally:
            sys.argv = old_argv

    def test_v3d_ungated_ca_and_v3e_3d_anchor_step0_gradients_and_cfg(self):
        B, L, H, W = 2, 32, 224, 224
        N_scene = (H // 14) * (W // 14)
        denoiser = HandDenoiser(
            num_layers=2,
            context_ca_strategy="split",
            coord_token_mode="none",
            mano0_token_mode="append_scene",
            pred_cam_parameterization="direct",
            pred_cam_stats_path=None,
            allow_empty_context_mask=True,
            interleaved_target_mode="visual_3d",
            scene_prompt_fusion_layers=2,
            injection_backend="sinkfree_gated",
            sinkfree_use_residual_gates=False,
            text_ca_use_rope=False,
            scene_ca_use_rope=False,
            scene_contact_heatmap_enabled=True,
            scene_contact_3d_anchor_enabled=True,
            scene_contact_3d_anchor_ramp_frames=24,
        )
        # Verify NO manual unsticking is needed at step 0 when sinkfree_use_residual_gates=False!
        x_t = torch.randn(B, L, 230, requires_grad=True)
        t = torch.tensor([15, 200], dtype=torch.long)
        xyz_resized = torch.zeros((B, 3, H, W), dtype=torch.float32)
        xyz_resized[:, 0] = 0.12
        xyz_resized[:, 1] = -0.18
        xyz_resized[:, 2] = 0.68
        y = {
            "f_cond": torch.randn(B, L, 1024),
            "encoded_text": torch.randn(B, 77, 1024),
            "scene_tokens": torch.randn(B, 1, N_scene, 512, requires_grad=True),
            "scene_xyz_resized": xyz_resized,
            "scene_spatial_size": (H, W),
            "has_text_sample": torch.tensor([True, False]),  # sample 1 is CFG uncond!
            "has_scene_sample": torch.tensor([True, True]),
            "mano0_tokens": torch.randn(B, 2, 1024),
            "mask": torch.ones(B, L, dtype=torch.bool),
            "length": torch.full((B,), L, dtype=torch.long),
        }
        out = denoiser(x_t, t, y)
        self.assertIn("scene_contact_anchor_xyz", out)
        self.assertEqual(tuple(out["scene_contact_anchor_xyz"].shape), (B, 2, 3))
        self.assertTrue(torch.allclose(out["scene_contact_anchor_xyz"][0, 1], torch.tensor([0.12, -0.18, 0.68]), atol=1e-3))

        # Pure pred_x_start loss at step 0 must already send non-zero gradients into text_ca, scene_ca, fusion, and 3D anchor!
        loss = out["pred_x_start"].pow(2).mean()
        loss.backward()
        self.assertGreater(float(denoiser.text_ca_layers["0"].cross_attn.v_proj.weight.grad.abs().max()), 0.0)
        self.assertGreater(float(denoiser.text_ca_layers["0"].target_cross_attn.v_proj.weight.grad.abs().max()), 0.0)
        self.assertGreater(float(denoiser.scene_ca_layers["0"].cross_attn.v_proj.weight.grad.abs().max()), 0.0)
        self.assertGreater(float(denoiser.scene_prompt_fusion.layers[0].prompt_from_scene_ca.v_proj.weight.grad.abs().max()), 0.0)
        self.assertGreater(float(denoiser.scene_contact_anchor_motion_mlp[0].weight.grad.abs().max()), 0.0)
        self.assertGreater(float(denoiser.scene_contact_anchor_token_mlp[0].weight.grad.abs().max()), 0.0)

        # Verify CFG sampling works cleanly with no NaNs when uncond masks out all anchor tokens
        denoiser.eval()
        cfg_model = ClassifierFreeSampleModel(denoiser, strict_text_uncond=True)
        y_cfg = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in y.items()}
        y_cfg["scale"] = 3.0
        with torch.no_grad():
            cfg_out = cfg_model(x_t.detach(), t, y=y_cfg)
        self.assertTrue(torch.isfinite(cfg_out["pred_x_start"]).all())
        self.assertTrue(torch.isfinite(cfg_out["scene_contact_anchor_xyz"]).all())

    def test_v3i_heatmap_attn_bias_cfg_invariance_gradients_and_config(self):
        B, L, H, W = 2, 16, 224, 224
        N_scene = (H // 14) * (W // 14)
        denoiser = HandDenoiser(
            num_layers=2,
            context_ca_strategy="split",
            coord_token_mode="none",
            mano0_token_mode="append_scene",
            pred_cam_parameterization="direct",
            pred_cam_stats_path=None,
            allow_empty_context_mask=True,
            interleaved_target_mode="visual_3d",
            scene_prompt_fusion_layers=2,
            injection_backend="sinkfree_gated",
            sinkfree_use_residual_gates=True,
            sinkfree_ungate_text_target_only=True,
            text_ca_use_rope=False,
            scene_ca_use_rope=False,
            scene_contact_heatmap_enabled=True,
            scene_contact_3d_anchor_enabled=True,
            scene_contact_3d_anchor_token_only=True,
            scene_contact_attn_bias_enabled=True,
            scene_contact_attn_bias_init=4.0,
        )
        # Verify 6 Left / 6 Right / 4 Unbiased head partition (for 16 scene_ca heads)
        self.assertIsNotNone(denoiser.scene_contact_attn_bias_scales)
        s0 = denoiser.scene_contact_attn_bias_scales["0"]
        self.assertEqual(tuple(s0.shape), (16, 2))
        self.assertTrue(torch.allclose(s0[:6, 0], torch.full((6,), 4.0)))
        self.assertTrue(torch.allclose(s0[:6, 1], torch.zeros(6)))
        self.assertTrue(torch.allclose(s0[6:12, 0], torch.zeros(6)))
        self.assertTrue(torch.allclose(s0[6:12, 1], torch.full((6,), 4.0)))
        self.assertTrue(torch.allclose(s0[12:, :], torch.zeros(4, 2)))

        # Open scene_ca residual gates slightly and bias contact head above 0.5 threshold so bias is active
        with torch.no_grad():
            for layer in denoiser.scene_ca_layers.values():
                layer.gate_cross_attn.fill_(0.15)
            denoiser.scene_contact_head[-1].bias.fill_(0.5)

        torch.manual_seed(7)
        x_t = torch.randn(B, L, 230, requires_grad=True)
        t = torch.tensor([15, 200], dtype=torch.long)
        xyz_resized = torch.full((B, 3, H, W), 0.55, dtype=torch.float32)
        y = {
            "f_cond": torch.randn(B, L, 1024),
            "encoded_text": torch.randn(B, 77, 1024),
            "scene_tokens": torch.randn(B, 1, N_scene, 512, requires_grad=True),
            "scene_xyz_resized": xyz_resized,
            "scene_spatial_size": (H, W),
            "has_text_sample": torch.tensor([True, False]),  # sample 1 is CFG uncond / recon!
            "has_scene_sample": torch.tensor([True, True]),
            "mano0_tokens": torch.randn(B, 2, 1024),
            "mask": torch.ones(B, L, dtype=torch.bool),
            "length": torch.full((B,), L, dtype=torch.long),
        }

        # Compare outputs with bias=4.0 vs bias=0.0 in eval mode (no dropout noise)
        denoiser.eval()
        with torch.no_grad():
            out_biased = denoiser(x_t.detach(), t, y)
            saved_scales = {k: p.detach().clone() for k, p in denoiser.scene_contact_attn_bias_scales.items()}
            for p in denoiser.scene_contact_attn_bias_scales.values():
                p.zero_()
            out_zero = denoiser(x_t.detach(), t, y)
            for k, p in denoiser.scene_contact_attn_bias_scales.items():
                p.copy_(saved_scales[k])

        # Conditional sample (index 0) MUST change; uncond/recon sample (index 1) MUST be exact zero-diff!
        cond_diff = float((out_biased["pred_x_start"][0] - out_zero["pred_x_start"][0]).abs().max().item())
        uncond_diff = float((out_biased["pred_x_start"][1] - out_zero["pred_x_start"][1]).abs().max().item())
        self.assertGreater(cond_diff, 1e-4)
        self.assertEqual(uncond_diff, 0.0)

        # Verify gradients flow from pure pred_x_start loss into scene_contact_attn_bias_scales and contact head
        denoiser.train()
        out_train = denoiser(x_t, t, y)
        loss = out_train["pred_x_start"].pow(2).mean()
        loss.backward()
        self.assertIsNotNone(denoiser.scene_contact_attn_bias_scales["0"].grad)
        self.assertGreater(float(denoiser.scene_contact_attn_bias_scales["0"].grad.abs().max()), 0.0)
        self.assertIsNotNone(denoiser.scene_contact_head[1].weight.grad)
        self.assertGreater(float(denoiser.scene_contact_head[1].weight.grad.abs().max()), 0.0)

        # Verify CFG sampling runs cleanly with finite outputs
        denoiser.eval()
        cfg_model = ClassifierFreeSampleModel(denoiser, strict_text_uncond=True)
        y_cfg = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in y.items()}
        y_cfg["scale"] = 3.0
        with torch.no_grad():
            cfg_out = cfg_model(x_t.detach(), t, y=y_cfg)
        self.assertTrue(torch.isfinite(cfg_out["pred_x_start"]).all())

        # Verify v3i YAML config resolves cleanly with zero extra auxiliary loss
        old_argv = list(sys.argv)
        try:
            sys.argv = ["train_minimal.py", "--exp", "pilot_scene_v3i_heatmap_attn_bias", "--no-load-llm"]
            cfg_i = build_cfg(parse_args())
            self.assertTrue(bool(cfg_i.model.pipeline.model_cfg.denoiser.scene_contact_attn_bias_enabled))
            self.assertAlmostEqual(float(cfg_i.model.pipeline.model_cfg.denoiser.scene_contact_attn_bias_init), 4.0)
            self.assertTrue(bool(cfg_i.model.pipeline.model_cfg.denoiser.scene_contact_3d_anchor_enabled))
            self.assertTrue(bool(cfg_i.model.pipeline.model_cfg.denoiser.scene_contact_3d_anchor_token_only))
            self.assertTrue(bool(cfg_i.model.model_cfg.no_weight_decay_on_1d_and_gates))
            self.assertEqual(int(cfg_i.scheduler.scheduler.T_max), 50000)
        finally:
            sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
