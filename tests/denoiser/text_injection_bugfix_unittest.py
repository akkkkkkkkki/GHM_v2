"""Unit tests for Attention-Sink removal and Cross-Attention RoPE fixes in HandDenoiser."""
import unittest

import torch

from model.hand_denoiser import HandDenoiser


def _make_denoiser(**overrides) -> HandDenoiser:
    kwargs = dict(
        output_dim=230,
        xt_dim=230,
        max_len=32,
        latent_dim=64,
        scene_token_dim=128,
        encoded_text_dim=128,
        max_text_len=16,
        num_layers=4,
        num_heads=4,
        mlp_ratio=2.0,
        dropout=0.0,
        context_ca_strategy="split",
        text_ca_mode="all",
        scene_ca_mode="every_2",
        coord_token_mode="append_text",
        coord_dim=2,
        mano0_token_mode="append_scene",
        mano0_dim=109,
        pred_cam_parameterization="direct",
        pred_cam_stats_path=None,
    )
    kwargs.update(overrides)
    return HandDenoiser(**kwargs)


def _base_y(batch_size: int = 2, seq_len: int = 12, latent_dim: int = 64, text_len: int = 16, text_dim: int = 128):
    encoded_text = torch.zeros(batch_size, text_len, text_dim)
    # Sample 0 has 5 valid text tokens; Sample 1 has 0 valid text tokens.
    encoded_text[0, :5] = torch.randn(5, text_dim)
    has_text_sample = torch.tensor([True, False])
    scene_tokens = torch.randn(batch_size, 1, 8, 128)
    has_scene_sample = torch.tensor([True, False])
    return {
        "f_cond": torch.randn(batch_size, seq_len, latent_dim * 2),
        "encoded_text": encoded_text,
        "has_text_sample": has_text_sample,
        "scene_tokens": scene_tokens,
        "has_scene_sample": has_scene_sample,
        "coord_ratio": torch.zeros(batch_size, 1, 2),
        "coord_mask": torch.zeros(batch_size, 1, dtype=torch.bool),
        "has_coord_sample": torch.tensor([False, False]),
        "mano0_tokens": None,
        "mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
        "length": torch.full((batch_size,), seq_len, dtype=torch.long),
    }


class TextInjectionBugfixTest(unittest.TestCase):
    def test_state_dict_keys_match_legacy_exactly(self):
        torch.manual_seed(123)
        legacy = _make_denoiser()
        torch.manual_seed(123)
        fixed = _make_denoiser(
            mask_null_coord_token=True,
            allow_empty_context_mask=True,
            text_ca_use_rope=False,
            scene_ca_use_rope=False,
            context_ca_use_rope=False,
        )
        self.assertEqual(list(legacy.state_dict().keys()), list(fixed.state_dict().keys()))
        fixed.load_state_dict(legacy.state_dict(), strict=True)

    def test_null_coord_sink_masked_and_empty_context_is_exact_zero_with_finite_grads(self):
        torch.manual_seed(42)
        denoiser = _make_denoiser(
            mask_null_coord_token=True,
            allow_empty_context_mask=True,
            text_ca_use_rope=False,
            scene_ca_use_rope=False,
        )
        # Activate cross-attention gates so cross-attention updates are nonzero when context exists.
        with torch.no_grad():
            for layer in denoiser.text_ca_layers.values():
                layer.gate_cross_attn.fill_(1.0)
            for layer in denoiser.scene_ca_layers.values():
                layer.gate_cross_attn.fill_(1.0)

        captured_masks = {}
        captured_ca_out = {}

        def mask_hook(module, args, kwargs):
            captured_masks["mask"] = kwargs["memory_key_padding_mask"].detach().clone()

        def ca_hook(module, args, result):
            captured_ca_out["out"] = result.detach().clone()

        h1 = denoiser.text_ca_layers["0"].register_forward_pre_hook(mask_hook, with_kwargs=True)
        h2 = denoiser.text_ca_layers["0"].cross_attn.register_forward_hook(ca_hook)
        try:
            x_t = torch.randn(2, 12, 230, requires_grad=True)
            timesteps = torch.tensor([10, 20], dtype=torch.long)
            y = _base_y()
            out = denoiser(x_t, timesteps, y)["pred_x_start"]
            self.assertTrue(torch.isfinite(out).all())

            # Sample 0 has 5 valid text tokens and no valid coord -> exactly 5 active tokens (not 6!).
            active_sample0 = (~captured_masks["mask"][0]).sum().item()
            self.assertEqual(active_sample0, 5)
            # Sample 1 has no text and no coord -> 0 active tokens and exact-zero cross-attention output!
            active_sample1 = (~captured_masks["mask"][1]).sum().item()
            self.assertEqual(active_sample1, 0)
            self.assertEqual(captured_ca_out["out"][1].abs().max().item(), 0.0)

            loss = out.square().mean()
            loss.backward()
            self.assertIsNotNone(x_t.grad)
            self.assertTrue(torch.isfinite(x_t.grad).all())
            for name, param in denoiser.named_parameters():
                if param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all(), f"Nonfinite grad in {name}")
        finally:
            h1.remove()
            h2.remove()

    def test_disabling_cross_attn_rope_removes_frame_to_token_position_coupling(self):
        torch.manual_seed(7)
        denoiser_no_rope = _make_denoiser(
            mask_null_coord_token=True,
            text_ca_use_rope=False,
            scene_ca_use_rope=False,
        ).eval()
        denoiser_with_rope = _make_denoiser(
            mask_null_coord_token=True,
            text_ca_use_rope=True,
            scene_ca_use_rope=False,
        ).eval()
        denoiser_with_rope.load_state_dict(denoiser_no_rope.state_dict(), strict=True)

        # Identical query vector repeated across all 12 motion frames; nontrivial text context.
        q = torch.randn(1, 1, 128).expand(1, 12, 128).clone()
        ctx = torch.randn(1, 6, 128)
        pad_mask = torch.zeros(1, 6, dtype=torch.bool)

        out_no_rope = denoiser_no_rope.text_ca_layers["0"].cross_attn(q, context=ctx, key_padding_mask=pad_mask)
        out_with_rope = denoiser_with_rope.text_ca_layers["0"].cross_attn(q, context=ctx, key_padding_mask=pad_mask)

        # Without cross-modal RoPE, frame 0 and frame 11 with identical query vectors receive identical text updates.
        self.assertLess((out_no_rope[:, 0] - out_no_rope[:, 11]).abs().max().item(), 1e-6)
        # With legacy cross-modal RoPE, frame 0 and frame 11 get rotated differently against word indices!
        self.assertGreater((out_with_rope[:, 0] - out_with_rope[:, 11]).abs().max().item(), 1e-3)

        # Meanwhile, motion self-attention block still retains temporal RoPE.
        self.assertTrue(denoiser_no_rope.blocks[0].attn.use_rope)

    def test_build_cfg_resolves_both_pilot_and_full_bugfix_experiments(self):
        import sys
        from script.train_minimal import build_cfg, parse_args, resolve_train_sources

        old_argv = list(sys.argv)
        try:
            for exp_name, expected_sources in (
                ("pilot_clean_text_bugfix", 13),
                ("full_big_text_bugfix", 16),
            ):
                sys.argv = ["train_minimal.py", "--exp", exp_name, "--no-load-llm"]
                args = parse_args()
                cfg = build_cfg(args)
                denoiser_cfg = cfg.model.pipeline.model_cfg.denoiser
                self.assertTrue(denoiser_cfg.mask_null_coord_token)
                self.assertTrue(denoiser_cfg.allow_empty_context_mask)
                self.assertFalse(denoiser_cfg.text_ca_use_rope)
                self.assertFalse(denoiser_cfg.scene_ca_use_rope)
                self.assertFalse(denoiser_cfg.context_ca_use_rope)
                self.assertEqual(len(resolve_train_sources(cfg)), expected_sources)
        finally:
            sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
