from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from script.train_minimal import (
    GradientNormLoggingCallback,
    GroupedGradientClippingCallback,
)


class _TinyDenoiser(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Linear(1, 1, bias=False)]
        )
        self.final_layer = torch.nn.Linear(1, 1, bias=False)
        self.pred_cam_head = torch.nn.Linear(1, 1, bias=False)


def _fake_module(denoiser: torch.nn.Module):
    return SimpleNamespace(
        pipeline=SimpleNamespace(
            diffusion=SimpleNamespace(denoiser=denoiser)
        ),
        device=torch.device("cpu"),
    )


class GradientNormLoggingCallbackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.denoiser = _TinyDenoiser()
        self.optimizer = torch.optim.SGD(
            self.denoiser.parameters(),
            lr=0.1,
        )
        self.module = _fake_module(self.denoiser)
        self.trainer = SimpleNamespace(
            gradient_clip_val=1.0,
            gradient_clip_algorithm="norm",
        )
        self.callback = GradientNormLoggingCallback(
            every_n_steps=1,
            log_module_norms=True,
        )

    def test_measure_reports_preclip_and_expected_postclip_norms(self) -> None:
        self.denoiser.blocks[-1].weight.grad = torch.tensor([[3.0]])
        self.denoiser.final_layer.weight.grad = torch.tensor([[4.0]])
        self.denoiser.pred_cam_head.weight.grad = torch.tensor([[12.0]])
        gradients_before = [
            parameter.grad.clone()
            for parameter in self.denoiser.parameters()
        ]

        metrics = self.callback.measure(
            self.trainer,
            self.module,
            self.optimizer,
        )

        self.assertAlmostEqual(metrics["pre_clip_total"].item(), 13.0)
        self.assertAlmostEqual(metrics["pre_clip_denoiser"].item(), 13.0)
        self.assertAlmostEqual(metrics["pre_clip_last_block"].item(), 3.0)
        self.assertAlmostEqual(metrics["pre_clip_xstart_head"].item(), 4.0)
        self.assertAlmostEqual(metrics["pre_clip_pred_cam_head"].item(), 12.0)
        self.assertAlmostEqual(
            metrics["clip_scale"].item(),
            1.0 / (13.0 + 1.0e-6),
            places=7,
        )
        self.assertAlmostEqual(
            metrics["post_clip_total_expected"].item(),
            13.0 / (13.0 + 1.0e-6),
            places=6,
        )
        self.assertEqual(metrics["clip_triggered"].item(), 1.0)
        self.assertEqual(metrics["finite"].item(), 1.0)
        self.assertEqual(metrics["parameter_count"].item(), 3.0)

        for parameter, gradient_before in zip(
            self.denoiser.parameters(),
            gradients_before,
            strict=True,
        ):
            torch.testing.assert_close(parameter.grad, gradient_before)

    def test_measure_handles_no_gradients(self) -> None:
        metrics = self.callback.measure(
            self.trainer,
            self.module,
            self.optimizer,
        )

        self.assertEqual(metrics["pre_clip_total"].item(), 0.0)
        self.assertEqual(metrics["post_clip_total_expected"].item(), 0.0)
        self.assertEqual(metrics["clip_scale"].item(), 1.0)
        self.assertEqual(metrics["clip_triggered"].item(), 0.0)
        self.assertEqual(metrics["parameter_count"].item(), 0.0)

    def test_rejects_nonpositive_logging_interval(self) -> None:
        with self.assertRaisesRegex(ValueError, "every_n_steps"):
            GradientNormLoggingCallback(every_n_steps=0)


class GroupedGradientClippingCallbackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.denoiser = _TinyDenoiser()
        self.optimizer = torch.optim.SGD(self.denoiser.parameters(), lr=0.1)
        self.module = _fake_module(self.denoiser)
        self.callback = GroupedGradientClippingCallback(
            pred_cam_head_max_norm=0.5,
            other_max_norm=1.0,
        )

    def test_clip_uses_disjoint_camera_and_other_norms(self) -> None:
        self.denoiser.blocks[-1].weight.grad = torch.tensor([[3.0]])
        self.denoiser.final_layer.weight.grad = torch.tensor([[4.0]])
        self.denoiser.pred_cam_head.weight.grad = torch.tensor([[12.0]])

        metrics = self.callback.clip(self.module, self.optimizer)

        self.assertAlmostEqual(metrics["pred_cam_head/pre_norm"].item(), 12.0)
        self.assertAlmostEqual(metrics["pred_cam_head/post_norm"].item(), 0.5)
        self.assertAlmostEqual(metrics["other/pre_norm"].item(), 5.0)
        self.assertAlmostEqual(
            metrics["other/post_norm"].item(), 1.0, places=6
        )
        self.assertAlmostEqual(
            metrics["combined/pre_norm"].item(), 13.0
        )
        self.assertAlmostEqual(
            metrics["combined/post_norm"].item(), 5.0 ** 0.5 / 2.0,
            places=6,
        )
        self.assertEqual(metrics["pred_cam_head/clip_triggered"].item(), 1.0)
        self.assertEqual(metrics["other/clip_triggered"].item(), 1.0)
        self.assertAlmostEqual(
            self.denoiser.pred_cam_head.weight.grad.item(), 0.5, places=6
        )
        self.assertAlmostEqual(
            self.denoiser.blocks[-1].weight.grad.item(), 0.6, places=6
        )
        self.assertAlmostEqual(
            self.denoiser.final_layer.weight.grad.item(), 0.8, places=6
        )

    def test_rejects_nonpositive_group_norm(self) -> None:
        with self.assertRaisesRegex(ValueError, "max norms"):
            GroupedGradientClippingCallback(
                pred_cam_head_max_norm=0.0,
                other_max_norm=1.0,
            )


if __name__ == "__main__":
    unittest.main()
