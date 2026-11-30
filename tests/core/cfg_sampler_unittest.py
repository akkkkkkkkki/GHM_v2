from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model.network.cfg_sampler import ClassifierFreeSampleModel


class RecordingDenoiser:
    def __init__(self):
        self.branch = "unconditional"
        self.calls = []

    def set_attention_branch(self, branch):
        self.branch = branch

    def __call__(self, x, timesteps, y, **kwargs):
        self.calls.append((self.branch, y))
        value = x + y["f_cond"]
        return {"pred_x_start": value, "pred_cam": value * 2}


class CFGSamplerTest(unittest.TestCase):
    def test_unit_scale_returns_conditional_heads_in_one_call(self):
        for scale in (1, 1.0, torch.tensor(1.0), torch.ones(2, 1)):
            with self.subTest(scale=scale):
                model = RecordingDenoiser()
                # No unconditional camera mask is needed for this branch.
                y = {"scale": scale, "f_cond": torch.tensor([[2.0], [3.0]]),
                     "camera_valid": torch.ones(2, 1, dtype=torch.bool)}
                out = ClassifierFreeSampleModel(model)(torch.ones(2, 1), torch.zeros(2), y)
                torch.testing.assert_close(out["pred_x_start"], torch.tensor([[3.0], [4.0]]))
                torch.testing.assert_close(out["pred_cam"], torch.tensor([[6.0], [8.0]]))
                self.assertEqual(len(model.calls), 1)
                self.assertEqual(model.calls[0][0], "conditional")
                self.assertIs(model.calls[0][1], y)
                self.assertEqual(model.branch, "conditional")

    def test_nonunit_and_mixed_scales_keep_guidance_and_masks(self):
        for scale, expected in ((0.0, [0.0, 0.0]), (2.0, [4.0, 6.0]),
                                (torch.tensor([[1.0], [2.0]]), [2.0, 6.0])):
            with self.subTest(scale=scale):
                model = RecordingDenoiser()
                cond = torch.ones(2, 1, dtype=torch.bool)
                y = {"scale": scale, "f_cond": torch.tensor([[2.0], [3.0]]),
                     "f_uncond": torch.zeros(2, 1), "encoded_text": torch.ones(2, 3, 4),
                     "has_text_sample": torch.ones(2, dtype=torch.bool),
                     "camera_valid": cond, "camera_valid_uncond": torch.zeros_like(cond)}
                out = ClassifierFreeSampleModel(model, strict_text_uncond=True)(torch.zeros(2, 1), torch.zeros(2), y)
                torch.testing.assert_close(out["pred_x_start"], torch.tensor(expected).reshape(2, 1))
                self.assertEqual([call[0] for call in model.calls], ["conditional", "unconditional"])
                uncond = model.calls[1][1]
                self.assertFalse(uncond["camera_valid"].any())
                self.assertFalse(uncond["encoded_text"].any())
                self.assertFalse(uncond["has_text_sample"].any())
                self.assertTrue(y["encoded_text"].all())
                self.assertTrue(y["has_text_sample"].all())
                self.assertEqual(model.branch, "conditional")

    def test_learnable_scale_retains_its_gradient_at_one(self):
        model = RecordingDenoiser()
        scale = torch.tensor(1.0, requires_grad=True)
        out = ClassifierFreeSampleModel(model)(torch.zeros(1), torch.zeros(1),
            {"scale": scale, "f_cond": torch.tensor([3.0]), "f_uncond": torch.tensor([1.0])})
        out["pred_x_start"].sum().backward()
        torch.testing.assert_close(scale.grad, torch.tensor(2.0))
        self.assertEqual(len(model.calls), 2)

    def test_unit_scale_restores_attention_branch_after_error(self):
        class FailingDenoiser(RecordingDenoiser):
            def __call__(self, *args, **kwargs):
                self.branch = "unconditional"
                raise RuntimeError("forward failed")

        model = FailingDenoiser()
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            ClassifierFreeSampleModel(model)(torch.zeros(1), torch.zeros(1), {"scale": 1.0})
        self.assertEqual(model.branch, "conditional")


if __name__ == "__main__":
    unittest.main()
