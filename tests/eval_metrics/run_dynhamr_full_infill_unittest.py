import math
import tempfile
import unittest
from pathlib import Path

import torch

from script.eval_metrics.run_dynhamr_full_infill import (
    NonfiniteOptimizerStep,
    install_in_place_checkpoint_loader,
    install_nonfinite_step_guard,
    run_optimizer_with_lr_fallbacks,
    stable_pcl_pcl_pairwise_distance,
)


class _Params:
    def __init__(self):
        self.value = torch.nn.Parameter(torch.tensor([1.0]))
        self.param_names = {"value"}

    def get_dict(self):
        return {"value": self.value}


class _Model:
    def __init__(self):
        self.params = _Params()


class _NonfiniteOnceOptimizer:
    name = "smooth_fit"
    attempts = 0
    learning_rates = []

    def __init__(self, model, stage_weights, **opts):
        del stage_weights
        self.model = model
        self.optim = torch.optim.LBFGS([model.params.value], lr=opts["lr"])
        self.cur_loss = 0.0
        self.cur_step = 0
        type(self).learning_rates.append(opts["lr"])

    def run(self, obs_data, num_iters, out_dir, vis, writer):
        del obs_data, num_iters, out_dir, vis, writer
        type(self).attempts += 1
        if type(self).attempts == 1:
            self.cur_loss = math.nan
            self.cur_step = 2
            raise ValueError
        self.cur_loss = 1.0
        self.cur_step = 7


class DynhamrOptimizerFallbackTest(unittest.TestCase):
    def setUp(self):
        _NonfiniteOnceOptimizer.attempts = 0
        _NonfiniteOnceOptimizer.learning_rates = []

    def test_retries_nonfinite_loss_with_smaller_lr(self):
        with tempfile.TemporaryDirectory() as directory:
            audit = run_optimizer_with_lr_fallbacks(
                _NonfiniteOnceOptimizer,
                _Model(),
                [],
                {},
                10,
                Path(directory),
                {"lr": 1.0},
                [0.1, 0.03],
                lambda _: None,
            )

        self.assertEqual(_NonfiniteOnceOptimizer.learning_rates, [0.1, 0.03])
        self.assertEqual(
            [attempt["status"] for attempt in audit["attempts"]],
            ["nonfinite_loss_rolled_back", "complete"],
        )
        self.assertEqual(audit["attempts"][0]["outer_step"], 2)
        self.assertEqual(audit["attempts"][1]["outer_step"], 7)

    def test_checkpoint_restore_preserves_parameter_reference_and_grad(self):
        model = _Model()
        optimizer = _NonfiniteOnceOptimizer(model, [], lr=0.1)
        original_parameter = model.params.value
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save(
                {"value": torch.tensor([5.0])},
                root / "smooth_fit_params.pth",
            )
            torch.save(
                {"optim": optimizer.optim.state_dict(), "cur_step": 3},
                root / "smooth_fit_optim.pth",
            )
            install_in_place_checkpoint_loader(optimizer, lambda _: None)
            optimizer.load_checkpoint(str(root), torch.device("cpu"))

        self.assertIs(model.params.value, original_parameter)
        self.assertTrue(model.params.value.requires_grad)
        self.assertEqual(model.params.value.item(), 5.0)
        self.assertEqual(optimizer.cur_step, 3)

    def test_step_guard_restores_params_corrupted_after_finite_loss(self):
        model = _Model()
        optimizer = _NonfiniteOnceOptimizer(model, [], lr=0.1)

        def corrupting_step(obs_data, step, writer=None):
            del obs_data, step, writer
            optimizer.cur_loss = 1.0
            with torch.no_grad():
                model.params.value.fill_(float("nan"))

        optimizer.optim_step = corrupting_step
        install_nonfinite_step_guard(optimizer)
        with self.assertRaises(NonfiniteOptimizerStep):
            optimizer.optim_step({}, 4)

        self.assertEqual(model.params.value.item(), 1.0)
        self.assertTrue(model.params.value.requires_grad)
        self.assertTrue(math.isnan(optimizer.cur_loss))

    def test_pairwise_distance_has_finite_gradient_at_zero(self):
        x = torch.tensor([[[0.0, 0.0, 0.0]]], requires_grad=True)
        y = torch.tensor([[[0.0, 0.0, 0.0]]], requires_grad=True)
        distance = stable_pcl_pcl_pairwise_distance(x, y)
        loss = (100.0 * distance).square().sum()
        loss.backward()

        self.assertTrue(torch.isfinite(distance).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(y.grad).all())


if __name__ == "__main__":
    unittest.main()
