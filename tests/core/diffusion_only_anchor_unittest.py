from __future__ import annotations

import inspect
from types import SimpleNamespace
import unittest

import torch

from model.gen_hand import GENHAND


class _FakeDiffusion:
    def __init__(self) -> None:
        self.train_calls: list[bool] = []
        self.val_calls: list[bool] = []

    @staticmethod
    def _forced_regression_xstart_mask(inputs, batch_size, device):
        matches = [
            item.get("dataset_id") == "egodex"
            and bool(inputs["mask"]["has_joint3d"][index])
            and not bool(inputs["mask"]["has_mano"][index])
            for index, item in enumerate(inputs["meta"])
        ]
        return torch.tensor(matches, dtype=torch.bool, device=device)

    @staticmethod
    def _output(inputs):
        return {"pred_x_start": torch.full_like(inputs["motion"], 7.0)}

    def __call__(self, inputs, *, train, mode):
        assert train and mode == "regression"
        self.train_calls.append(torch.is_grad_enabled())
        return self._output(inputs)

    def forward_val_loss(self, inputs, *, mode):
        assert mode == "regression"
        self.val_calls.append(torch.is_grad_enabled())
        return self._output(inputs)


def _model_and_batch(dataset_id="egodex", has_mano=False):
    model = GENHAND.__new__(GENHAND)
    torch.nn.Module.__init__(model)
    diffusion = _FakeDiffusion()
    model.train_modes = ["diffusion"]
    model.pipeline = SimpleNamespace(diffusion=diffusion)
    model.model_cfg = {"condition_mask": {}}

    def prepare_batch(batch, mode):
        del mode
        batch["B"] = len(batch["meta"])
        batch["L"] = 2
        batch["device"] = batch["length"].device
        batch["motion"] = torch.zeros(batch["B"], batch["L"], 3)

    def create_condition_mask(batch, cond_mask_cfg, mode, train):
        del cond_mask_cfg, mode, train
        return batch

    model.prepare_batch = prepare_batch
    model.create_condition_mask = create_condition_mask
    batch = {
        "meta": [{"dataset_id": dataset_id}],
        "length": torch.tensor([2]),
        "mask": {
            "has_joint3d": torch.tensor([True]),
            "has_mano": torch.tensor([has_mano]),
        },
    }
    return model, diffusion, batch


class DiffusionOnlyAnchorTest(unittest.TestCase):
    def test_training_anchor_is_no_grad_and_keeps_only_pred_x_start(self):
        model, diffusion, batch = _model_and_batch()

        result = model._prepare_detached_regression_xstart_anchor(
            batch,
            train=True,
        )

        self.assertEqual(diffusion.train_calls, [False])
        pred_x_start = result["regression_outputs"]["model_output"]["pred_x_start"]
        self.assertFalse(pred_x_start.requires_grad)
        torch.testing.assert_close(pred_x_start, torch.full_like(pred_x_start, 7.0))
        self.assertEqual(set(result["regression_outputs"]["model_output"]), {"pred_x_start"})

    def test_validation_anchor_is_no_grad(self):
        model, diffusion, batch = _model_and_batch()

        result = model._prepare_detached_regression_xstart_anchor(
            batch,
            train=False,
            task_mode="reconstruction",
        )

        self.assertEqual(diffusion.val_calls, [False])
        self.assertIn("regression_outputs", result)

    def test_mano_supervised_samples_do_not_run_auxiliary_forward(self):
        model, diffusion, batch = _model_and_batch(has_mano=True)

        result = model._prepare_detached_regression_xstart_anchor(
            batch,
            train=True,
        )

        self.assertIs(result, batch)
        self.assertEqual(diffusion.train_calls, [])
        self.assertNotIn("regression_outputs", result)

    def test_scene_sync_log_is_unconditional_and_follows_mask_creation(self):
        model, _, _ = _model_and_batch()
        model.register_parameter("test_parameter", torch.nn.Parameter(torch.zeros(())))
        model._scene_condition_status_announced = {"diffusion"}
        logged = []

        def record_log(name, value, **kwargs):
            logged.append((name, value, kwargs))

        model.log = record_log
        model._log_scene_condition_status(
            {
                "B": 1,
                "_scene_condition_expected": False,
                "_scene_condition_prepared": False,
            },
            "diffusion",
        )

        active_logs = [
            item
            for item in logged
            if item[0] == "train/diffusion/scene_condition_active_ratio"
        ]
        self.assertEqual(len(active_logs), 1)
        self.assertTrue(active_logs[0][2]["sync_dist"])
        self.assertEqual(float(active_logs[0][1]), 0.0)

        training_source = inspect.getsource(GENHAND._training_step_impl)
        self.assertLess(
            training_source.index("batch = self.create_condition_mask"),
            training_source.index("self._log_scene_condition_status"),
        )


if __name__ == "__main__":
    unittest.main()
