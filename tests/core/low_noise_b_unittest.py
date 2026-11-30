import unittest
from types import SimpleNamespace

import torch

from model.hand_diffusion import HandDiffusion
from model.gen_hand import GENHAND
from model.utils.low_noise_supervision import settings, low_timesteps, add_low_noise_loss
from script.low_noise_b_eval import deduplicate, summarize


class LowNoiseBTest(unittest.TestCase):
    def fixture(self, enabled=True):
        dm = HandDiffusion.__new__(HandDiffusion)
        torch.nn.Module.__init__(dm)
        dm.args = {"low_noise_supervision": {"enabled": enabled}}
        dm.train_diffusion = SimpleNamespace(num_timesteps=1000)
        dm.training_noise_curriculum = {"enabled": False, "warmup_steps": 0}
        dm.schedule_sampler = SimpleNamespace(sample=lambda n, device: (torch.full((n,), 777), torch.ones(n)))
        return dm

    def test_original_sampler_is_preserved_even_when_b_enabled(self):
        dm = self.fixture()
        self.assertEqual(dm._sample_training_timesteps(3, "cpu", {})[0].tolist(), [777]*3)

    def test_low_noise_schedule_has_explicit_zero_mass(self):
        torch.manual_seed(42)
        t = low_timesteps(20000, "cpu", 99, .5)
        self.assertTrue(0.48 < float((t == 0).float().mean()) < .52)
        self.assertEqual(int(t.max()), 99)
        dm = self.fixture()
        sampled, _, _ = dm._sample_training_timesteps(len(t), "cpu", {"_low_noise_b_timesteps": t})
        torch.testing.assert_close(sampled, t)
        with self.assertRaises(ValueError):
            self.fixture(False)._sample_training_timesteps(1, "cpu", {"_low_noise_b_timesteps": torch.tensor([0])})

    def test_extra_anchor_is_gt_and_invalid_labels_rejected(self):
        dm = self.fixture()
        gt = torch.randn(2, 3, 230)
        inp = {"_low_noise_b_timesteps": torch.tensor([0, 2]),
               "mask": {"has_mano": torch.ones(2, dtype=torch.bool)},
               "regression_outputs": {"model_output": {"pred_x_start": gt + 100}}}
        anchor, mask = dm._build_xstart_anchor(inp, gt, inp["_low_noise_b_timesteps"], False)
        torch.testing.assert_close(anchor, gt)
        self.assertFalse(mask.any())
        inp["mask"]["has_mano"][0] = False
        with self.assertRaises(ValueError):
            dm._build_xstart_anchor(inp, gt, inp["_low_noise_b_timesteps"], False)

    def test_addition_keeps_masks_rng_and_scales_only_eligible_samples(self):
        dm = self.fixture()
        parameter = torch.tensor(2., requires_grad=True)
        def forward(batch, **kwargs):
            self.assertEqual(batch['B'], 1)
            self.assertNotIn('regression_outputs', batch)
            torch.rand(30)
            return {'loss': parameter.square(), 'model_output': {'xstart_reg_mask': torch.tensor([False])}}
        model = SimpleNamespace(pipeline=SimpleNamespace(diffusion=dm, args=dm.args, forward=forward),
            global_step=199, _index_training_batch=GENHAND._index_training_batch, log=lambda *a, **k: None)
        batch = {'B': 2, 'motion': torch.randn(2, 3, 230),
                 'target_x_mask': torch.ones(2, 3, 230, dtype=torch.bool),
                 'mask': {'has_mano': torch.tensor([True, True]), '2d_only': torch.tensor([False, True])}}
        rng = torch.get_rng_state().clone()
        loss = add_low_noise_loss(model, batch, parameter.square())
        self.assertEqual(float(loss), .5)
        loss.backward()
        self.assertEqual(float(parameter.grad), .5)
        self.assertEqual(batch['mask']['has_mano'].tolist(), [True, True])
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_padded_validation_samples_count_once(self):
        r = {'identity': 'clip', 'variant': 'ddim2', 'n': 10,
             'root_mm': 2., 'abs_mm': 3., 'pa_mm': 1., 'wrist_mm': 4.}
        s = summarize(deduplicate([r, dict(r)]))
        self.assertEqual(s['ddim2']['valid_hand_frames'], 10)
        self.assertEqual(s['ddim2']['root_mm'], 2.)
        with self.assertRaises(RuntimeError):
            deduplicate([r, {**r, 'root_mm': 9.}])


if __name__ == '__main__':
    unittest.main()
