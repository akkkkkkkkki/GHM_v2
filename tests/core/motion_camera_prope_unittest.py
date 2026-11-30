import tempfile
from pathlib import Path
import unittest

import h5py
import numpy as np
import torch

from dataset.hand_dataset import load_h5
from dataset.batching import collate_padded_sequences
from dataset.camera_geometry import camera_image_hw
from model.gen_hand import camera_relative_c0_condition
from model.hand_denoiser import HandDenoiser
from model.network.cfg_sampler import ClassifierFreeSampleModel
from model.network.encoder_rope import RoPEAttention
from model.network.motion_camera import build_motion_camera_projection


def geometry(frames=4):
    views = torch.eye(4).repeat(1, frames, 1, 1)
    views[0, :, 0, 3] = torch.linspace(0., .3, frames)
    K = torch.tensor([[[500., 0., 320.], [0., 510., 240.], [0., 0., 1.]]])
    hw = torch.tensor([[480., 640.]])
    r, t, _ = camera_relative_c0_condition(views)
    return views, K, hw, build_motion_camera_projection(r, t, K, hw)


class MotionCameraTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)

    def test_projection_direction_inverse_and_world_invariance(self):
        views, K, hw, (P, inv, valid) = geometry()
        torch.testing.assert_close(P @ inv, torch.eye(4).expand_as(P))
        self.assertTrue(valid.all())
        # Known positive camera translation must have positive projected x.
        self.assertGreater(P[0, -1, 0, 3].item(), 0.)
        change = torch.eye(4)
        change[:3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        change[:3, 3] = torch.tensor([3., -2., 1.])
        r, t, _ = camera_relative_c0_condition(views @ torch.linalg.inv(change))
        changed = build_motion_camera_projection(r, t, K, hw)
        torch.testing.assert_close(changed[0], P, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(changed[1], inv, atol=2e-6, rtol=2e-6)

    def test_camera_and_intrinsics_change_attention_and_gradients(self):
        _, K, hw, (P, inv, _) = geometry()
        attn = RoPEAttention(32, 2, dropout=0., camera_prope=True)
        x = torch.randn(1, 4, 32, requires_grad=True)
        out = attn(x, camera_projection=P, camera_projection_inv=inv)
        _, _, _, (other_P, other_inv, _) = geometry()
        other_P = other_P.clone()
        other_P[:, -1, 0, 3] += .8
        other_inv = torch.linalg.inv(other_P)
        changed = attn(x, camera_projection=other_P, camera_projection_inv=other_inv)
        self.assertGreater((out-changed).abs().max().item(), 1e-5)
        views, _, _, _ = geometry()
        r, t, _ = camera_relative_c0_condition(views)
        K[:, 0, 0] *= 1.5
        p2, i2, _ = build_motion_camera_projection(r, t, K, hw)
        changed = attn(x, camera_projection=p2, camera_projection_inv=i2)
        self.assertGreater((out-changed).abs().max().item(), 1e-5)
        out.square().mean().backward()
        for value in (x.grad, *(p.grad for p in attn.parameters())):
            self.assertIsNotNone(value)
            self.assertTrue(torch.isfinite(value).all())

    def test_disabled_matches_legacy_formula_and_state_dict(self):
        attn = RoPEAttention(32, 2, dropout=0.).eval()
        explicit_off = RoPEAttention(32, 2, dropout=0., camera_prope=False).eval()
        explicit_off.load_state_dict(attn.state_dict(), strict=True)
        x = torch.randn(1, 4, 32)
        def heads(v):
            return v.reshape(1, 4, 2, 16).transpose(1, 2)
        q = attn.rope.rotate_queries_or_keys(heads(attn.query(x)))
        k = attn.rope.rotate_queries_or_keys(heads(attn.key(x)))
        weights = (q @ k.transpose(-1, -2) / 4.).softmax(-1)
        expected = attn.proj((weights @ heads(attn.value(x))).transpose(1, 2).reshape(1, 4, 32))
        torch.testing.assert_close(explicit_off(x, camera_projection=torch.tensor(float('nan'))), expected)

    def test_chunking_masks_and_bfloat16(self):
        _, _, _, (P, inv, _) = geometry()
        attn = RoPEAttention(32, 2, dropout=0., camera_prope=True).eval()
        x = torch.randn(1, 4, 32)
        mask = torch.zeros(1, 4, 4, dtype=torch.bool)
        mask[:, 1] = True
        pad = torch.tensor([[False, False, False, True]])
        out = attn(x, attn_mask=mask, key_padding_mask=pad, camera_projection=P, camera_projection_inv=inv)
        attn.attn_chunk_size = 2
        chunked = attn(x, attn_mask=mask, key_padding_mask=pad, camera_projection=P, camera_projection_inv=inv)
        torch.testing.assert_close(chunked, out)
        torch.testing.assert_close(out[:, 1], torch.zeros_like(out[:, 1]))
        with torch.autocast('cpu', dtype=torch.bfloat16):
            result = attn(x, camera_projection=P, camera_projection_inv=inv)
        self.assertTrue(torch.isfinite(result).all())

    def test_invalid_geometry_is_finite_identity(self):
        views, K, hw, _ = geometry()
        r, t, _ = camera_relative_c0_condition(views)
        r[:, 1] = float('nan')
        r[:, 2] = 0.
        K = K[:, None].repeat(1, 4, 1, 1)
        K[:, 3] = 0.
        P, inv, valid = build_motion_camera_projection(r, t, K, hw)
        self.assertEqual(valid.tolist(), [[True, False, False, False]])
        torch.testing.assert_close(P[:, 1:], torch.eye(4).expand_as(P[:, 1:]))
        self.assertTrue(torch.isfinite(inv).all())

    def test_denoiser_camera_mask_prevents_leakage(self):
        model = HandDenoiser(xt_dim=10, output_dim=10, latent_dim=16, num_heads=2,
                             num_layers=2, dropout=0., pred_cam_dim=0,
                             mano0_token_mode='none', motion_camera_prope=True).eval()
        for block in model.blocks:
            block.gate_msa.data.fill_(.2)
        _, _, _, (P, inv, valid) = geometry()
        y = {'f_cond': torch.randn(1, 4, 32), 'camera_projection': P,
             'camera_projection_inv': inv, 'camera_valid': torch.zeros_like(valid)}
        x = torch.randn(1, 4, 10)
        times = torch.ones(1, dtype=torch.long)
        before = model(x, times, y)['pred_x_start']
        y['camera_projection'] = torch.full_like(P, float('nan'))
        y['camera_projection_inv'] = torch.full_like(inv, float('nan'))
        after = model(x, times, y)['pred_x_start']
        torch.testing.assert_close(before, after, atol=0., rtol=0.)

    def test_cfg_uses_explicit_unconditional_camera_mask(self):
        calls = []
        def model(x, times, y):
            calls.append(y['camera_valid'].clone())
            return {'pred_x_start': x}
        cond = torch.ones(1, 4, dtype=torch.bool)
        uncond = torch.zeros_like(cond)
        ClassifierFreeSampleModel(model)(torch.zeros(1), torch.zeros(1),
            {'camera_valid': cond, 'camera_valid_uncond': uncond, 'scale': 2.})
        self.assertTrue(torch.equal(calls[0], cond))
        self.assertTrue(torch.equal(calls[1], uncond))

    def test_dimensions_survive_skipped_rgb_and_batch_resize(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.h5'
            with h5py.File(path, 'w') as f:
                f.create_dataset('first_img', shape=(48, 64, 3), dtype=np.uint8)
            sample = load_h5(path, skip_scene=True)
            self.assertNotIn('first_img', sample)
            torch.testing.assert_close(sample['camera_image_hw'], torch.tensor([48., 64.]))
            sample.update(length=2, mode='generation')
            batch = collate_padded_sequences([sample], keep_original_image_keys=False)
            torch.testing.assert_close(batch['camera_image_hw'], torch.tensor([[48., 64.]]))

    def test_dimensions_from_calibrated_depth_resize_not_principal_point(self):
        full = torch.tensor([[500., 0., 300.], [0., 510., 230.], [0., 0., 1.]])
        depth = full.clone()
        depth[0] *= .25
        depth[1] *= .5
        sample = {'K_fullimg': full, 'K_depth': depth, 'camera_image_hw': torch.zeros(2)}
        torch.testing.assert_close(camera_image_hw(sample, depth_hw=(240, 160)), torch.tensor([480., 640.]))
        depth[0, 2] += 10.  # Crop is not a resize; size cannot be recovered.
        torch.testing.assert_close(camera_image_hw(sample, depth_hw=(240, 160)), torch.zeros(2))

    def test_real_condition_mask_and_diffusion_kwargs_carry_camera(self):
        from script.joint_infill_training_unittest import fixture
        from script.cfg_conditioning_unittest import structured_mask_config
        from model.hand_diffusion import HandDiffusion
        model, batch = fixture()
        model.motion_camera_prope = True
        model.camera_condition_mode = 'relative_c0_pose'
        model.pipeline.args.cfg_consistent_uncond_features = True
        model.pipeline.args.cfg_preserve_in_uncond = []
        batch['camera_image_hw'] = torch.tensor([[480., 640.]]).repeat(4, 1)
        model.prepare_batch(batch, mode='diffusion')
        B, T = batch['B'], batch['L']
        # Fixture normalizes camera translation (std=.1). Projection must
        # still use physical, unnormalized extrinsics.
        r, t, _ = camera_relative_c0_condition(batch['T_w2c_raw'])
        expected, _, _ = build_motion_camera_projection(r, t, batch['K_fullimg'], batch['camera_image_hw'])
        torch.testing.assert_close(batch['camera_projection'], expected)
        batch['has_text'] = torch.tensor([True, False, True, False])
        result = model.create_condition_mask(batch, structured_mask_config('text_scene'), 'diffusion', train=True)
        self.assertFalse(result['camera_valid'][[0, 2]].any())
        self.assertTrue(result['camera_valid'][[1, 3]].any())
        self.assertFalse(result['camera_valid_uncond'].any())
        kwargs = HandDiffusion._build_denoiser_kwargs(None, result, B, T)
        self.assertIs(kwargs['y']['camera_projection'], result['camera_projection'])
        self.assertIs(kwargs['y']['camera_valid'], result['camera_valid'])

    def test_camera_noise_reaches_projective_branch_in_physical_units(self):
        from script.joint_infill_training_unittest import fixture
        from model.gen_hand import add_camera_condition_noise
        model, batch = fixture()
        model.eval()
        model.motion_camera_prope = True
        model.camera_condition_mode = 'relative_c0_pose'
        model.camera_condition_noise_rot6d_std = .02
        model.camera_condition_noise_translation_std = .01
        model.camera_condition_noise_seed = 23
        batch['camera_image_hw'] = torch.tensor([[480., 640.]]).repeat(4, 1)
        r, t, _ = camera_relative_c0_condition(batch['T_w2c_raw'])
        noisy = {'f_cam_angvel': r, 'f_cam_tvel': t, 'meta': batch.get('meta')}
        clean, _, _ = build_motion_camera_projection(r, t, batch['K_fullimg'], batch['camera_image_hw'])
        add_camera_condition_noise(noisy, .02, .01, 23)
        expected, _, _ = build_motion_camera_projection(noisy['f_cam_angvel'], noisy['f_cam_tvel'],
                                                       batch['K_fullimg'], batch['camera_image_hw'])
        model.prepare_batch(batch, mode=None)
        torch.testing.assert_close(batch['camera_projection'], expected)
        self.assertGreater((batch['camera_projection']-clean).abs().max().item(), 1e-5)


if __name__ == '__main__':
    unittest.main()
