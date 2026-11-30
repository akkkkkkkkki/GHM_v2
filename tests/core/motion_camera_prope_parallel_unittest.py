"""Small CPU checks for the minWM-style parallel motion PRoPE path."""

import unittest

import torch

from model.hand_denoiser import HandDenoiser
from model.network.encoder_rope import RoPEAttention


class ParallelCameraTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        self.x = torch.randn(2, 5, 32)
        self.P = torch.eye(4).repeat(2, 5, 1, 1)
        self.P[:, :, 0, 0] = torch.linspace(.7, 1.3, 5)
        self.P[:, :, 0, 3] = torch.linspace(0., .8, 5)
        self.P[1, :, 1, 3] = -.3
        self.kwargs = dict(camera_projection=self.P,
                           camera_projection_inv=torch.linalg.inv(self.P))

    def attention(self, enabled=True, chunk_size=None):
        return RoPEAttention(32, 2, dropout=0., attn_chunk_size=chunk_size,
                             camera_prope=enabled, camera_prope_mode="parallel").eval()

    def activate(self, attention):
        with torch.no_grad():
            attention.prope_proj.weight.copy_(torch.eye(32))
            attention.prope_proj.bias.fill_(.1)

    def test_zero_init_preserves_baseline_and_projection_learns(self):
        baseline, parallel = self.attention(False), self.attention()
        result = parallel.load_state_dict(baseline.state_dict(), strict=False)
        self.assertEqual(set(result.missing_keys), {"prope_proj.weight", "prope_proj.bias"})
        self.assertFalse(result.unexpected_keys)
        output = parallel(self.x, **self.kwargs)
        torch.testing.assert_close(output, baseline(self.x), atol=0., rtol=0.)
        output.square().mean().backward()
        self.assertGreater(parallel.prope_proj.weight.grad.abs().sum().item(), 0.)
        self.assertTrue(torch.isfinite(parallel.prope_proj.weight.grad).all())

    def test_matches_pairwise_relative_projective_attention(self):
        parallel, baseline = self.attention(), self.attention(False)
        baseline.load_state_dict({k: v for k, v in parallel.state_dict().items()
                                 if not k.startswith("prope_proj.")}, strict=True)
        self.activate(parallel)
        q, k, v = [layer(self.x).reshape(2, 5, 2, 4, 4).permute(0, 2, 1, 3, 4)
                   for layer in (parallel.query, parallel.key, parallel.value)]
        # Independent oracle: explicitly form every P_i @ inverse(P_j),
        # then transport each key/value into the query frame.
        relative = self.P[:, :, None] @ torch.linalg.inv(self.P)[:, None, :]
        transported_k = torch.einsum("bijac,bhjgc->bhijga", relative, k)
        scores = torch.einsum("bhiga,bhijga->bhij", q, transported_k) / 4.
        transported_v = torch.einsum("bijac,bhjgc->bhijga", relative, v)
        output = torch.einsum("bhij,bhijga->bhiga", scores.softmax(-1), transported_v)
        output = output.permute(0, 2, 1, 3, 4).reshape(2, 5, 32)
        expected = baseline(self.x) + parallel.prope_proj(output)
        torch.testing.assert_close(parallel(self.x, **self.kwargs), expected)

    def test_camera_sensitivity_and_finite_gradients(self):
        parallel = self.attention()
        self.activate(parallel)
        x = self.x.requires_grad_()
        output = parallel(x, **self.kwargs)
        changed = self.P.clone()
        changed[:, -1, 0, 3] += 1.
        other = parallel(x, camera_projection=changed, camera_projection_inv=torch.linalg.inv(changed))
        self.assertGreater((output - other).abs().max().item(), 1e-5)
        output.square().mean().backward()
        for grad in (x.grad, *(p.grad for p in parallel.parameters())):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())

    def test_chunking_masks_and_mixed_precision(self):
        parallel = self.attention()
        self.activate(parallel)
        mask = torch.zeros(2, 5, 5, dtype=torch.bool)
        mask[:, 1] = True
        padding = torch.tensor([[False, False, False, True, True]]).expand(2, -1)
        kwargs = dict(self.kwargs, attn_mask=mask, key_padding_mask=padding)
        output = parallel(self.x, **kwargs)
        parallel.attn_chunk_size = 2
        torch.testing.assert_close(parallel(self.x, **kwargs), output)
        torch.testing.assert_close(output[:, 1], torch.zeros_like(output[:, 1]), atol=0., rtol=0.)
        changed_x = self.x.clone()
        changed_x[:, 3:] += 100.
        torch.testing.assert_close(parallel(changed_x, **kwargs)[:, :3], output[:, :3])
        # Exercise the 2-D mask broadcast as well as a 3-D per-sample mask.
        torch.testing.assert_close(parallel(self.x, **dict(kwargs, attn_mask=mask[0])), output)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = parallel(self.x, **kwargs)
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(result).all())
        result.float().square().mean().backward()
        self.assertTrue(torch.isfinite(parallel.prope_proj.weight.grad).all())

    def test_denoiser_masks_camera_even_with_trained_branch(self):
        model = HandDenoiser(xt_dim=10, output_dim=10, latent_dim=16, num_heads=2,
                             num_layers=2, dropout=0., pred_cam_dim=0,
                             mano0_token_mode="none", motion_camera_prope="parallel").eval()
        for block in model.blocks:
            block.gate_msa.data.fill_(.2)
            self.activate(block.attn)
        y = dict(self.kwargs, f_cond=torch.randn(2, 5, 32),
                 camera_valid=torch.zeros(2, 5, dtype=torch.bool))
        x, times = torch.randn(2, 5, 10), torch.ones(2, dtype=torch.long)
        before = model(x, times, y)["pred_x_start"]
        y["camera_projection"] = torch.full_like(self.P, float("nan"))
        y["camera_projection_inv"] = torch.full_like(self.P, float("nan"))
        after = model(x, times, y)["pred_x_start"]
        torch.testing.assert_close(before, after, atol=0., rtol=0.)

    def test_disabled_parallel_retains_legacy_state_and_rejects_bad_inputs(self):
        legacy = RoPEAttention(32, 2, dropout=0.).eval()
        disabled = self.attention(False)
        disabled.load_state_dict(legacy.state_dict(), strict=True)
        torch.testing.assert_close(disabled(self.x), legacy(self.x), atol=0., rtol=0.)
        with self.assertRaises(ValueError):
            self.attention()(self.x)
        with self.assertRaises(ValueError):
            self.attention()(self.x, context=self.x, **self.kwargs)
        with self.assertRaises(ValueError):
            RoPEAttention(32, 2, camera_prope_mode="typo")
        # Parallel projective groups only require divisibility by four.
        RoPEAttention(24, 2, camera_prope=True, camera_prope_mode="parallel")


if __name__ == "__main__":
    unittest.main()
