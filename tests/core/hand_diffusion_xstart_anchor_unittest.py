from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from model.hand_diffusion import HandDiffusion


class HandDiffusionXStartAnchorTest(unittest.TestCase):
    @staticmethod
    def _make_model(*, mix_enabled: bool = False) -> HandDiffusion:
        model = HandDiffusion.__new__(HandDiffusion)
        torch.nn.Module.__init__(model)
        model.args = {
            "diffusion_xstart_mix": {
                "enabled": mix_enabled,
                "prob": 1.0,
                "min_t_ratio": 0.0,
                "warmup_steps": 0,
                "detach": True,
                "exclude_2d_only": True,
            }
        }
        model.train_diffusion = SimpleNamespace(num_timesteps=10)
        return model

    @staticmethod
    def _inputs(regression_x0: torch.Tensor) -> dict:
        return {
            "meta": [
                {"dataset_id": "egodex"},
                {"dataset_id": "show3d"},
                {"dataset_id": "egodex"},
                {"dataset_id": "another_joint_dataset"},
            ],
            "mask": {
                "has_joint3d": torch.tensor([True, True, True, True]),
                "has_mano": torch.tensor([False, False, True, False]),
            },
            "regression_outputs": {
                "model_output": {"pred_x_start": regression_x0}
            },
        }

    def test_joint_only_egodex_and_show3d_force_detached_regression_anchor(self) -> None:
        model = self._make_model(mix_enabled=False)
        motion = torch.arange(32, dtype=torch.float32).reshape(4, 2, 4)
        motion.requires_grad_()
        regression_x0 = torch.full_like(motion, 100.0, requires_grad=True)

        anchor, source_mask = model._build_xstart_anchor(
            self._inputs(regression_x0),
            motion,
            torch.zeros(4, dtype=torch.long),
            deterministic=True,
        )

        torch.testing.assert_close(anchor[:2], regression_x0[:2])
        torch.testing.assert_close(anchor[2:], motion[2:])
        torch.testing.assert_close(
            source_mask,
            torch.tensor([True, True, False, False]),
        )

        anchor.sum().backward()
        self.assertIsNone(regression_x0.grad)
        torch.testing.assert_close(motion.grad[:2], torch.zeros_like(motion.grad[:2]))
        torch.testing.assert_close(motion.grad[2:], torch.ones_like(motion.grad[2:]))

    def test_forced_anchor_requires_regression_output(self) -> None:
        model = self._make_model(mix_enabled=False)
        inputs = {
            "meta": [{"dataset_id": "show3d"}],
            "mask": {
                "has_joint3d": torch.tensor([True]),
                "has_mano": torch.tensor([False]),
            },
        }

        with self.assertRaisesRegex(RuntimeError, "requires a matching regression"):
            model._build_xstart_anchor(
                inputs,
                torch.zeros(1, 2, 4),
                torch.zeros(1, dtype=torch.long),
                deterministic=False,
            )

    def test_existing_probabilistic_mix_still_applies_to_other_datasets(self) -> None:
        model = self._make_model(mix_enabled=True)
        motion = torch.zeros(1, 2, 4)
        regression_x0 = torch.ones_like(motion)
        inputs = {
            "meta": [{"dataset_id": "dexycb"}],
            "mask": {
                "has_joint3d": torch.tensor([True]),
                "has_mano": torch.tensor([True]),
            },
            "regression_outputs": {
                "model_output": {"pred_x_start": regression_x0}
            },
        }

        anchor, source_mask = model._build_xstart_anchor(
            inputs,
            motion,
            torch.full((1,), 9, dtype=torch.long),
            deterministic=False,
        )

        torch.testing.assert_close(anchor, regression_x0)
        self.assertTrue(source_mask.item())


if __name__ == "__main__":
    unittest.main()
