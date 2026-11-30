from __future__ import annotations

import math
import os
import tempfile
import types
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from model.gen_hand import GENHAND
from model.utils.loss_parameter_gradient import (
    measure_weighted_loss_parameter_gradients,
)


def _ddp_diagnostic_worker(
    rank: int,
    world_size: int,
    init_file: str,
    result_queue,
) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(1)
        module = torch.nn.Linear(3, 2, bias=False)
        ddp_module = DistributedDataParallel(module)
        inputs = torch.tensor([[1.0, 2.0, 3.0]]) * (rank + 1)
        output = ddp_module(inputs)
        left_loss = output.square().mean()
        right_loss = output.sum()
        metrics = measure_weighted_loss_parameter_gradients(
            {"left_loss": left_loss, "right_loss": right_loss},
            {"module": tuple(module.parameters())},
        )
        diagnostic_norm = float(metrics.norms[("left_loss", "module")])

        (left_loss + right_loss).backward()
        result_queue.put(
            (rank, diagnostic_norm, module.weight.grad.detach().tolist())
        )
    finally:
        dist.destroy_process_group()


class LossParameterGradientTest(unittest.TestCase):
    def test_exact_norms_cosines_and_subsequent_backward(self) -> None:
        p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        q = torch.nn.Parameter(torch.tensor([3.0]))
        unused = torch.nn.Parameter(torch.tensor([4.0]))

        loss_left = p[0] + 2.0 * p[1] + 3.0 * q[0]
        loss_right = -2.0 * p[0] + p[1] + q[0]
        metrics = measure_weighted_loss_parameter_gradients(
            {
                "left_loss": 2.0 * loss_left,
                "right_loss": 0.5 * loss_right,
            },
            {
                "all": (p, q),
                "p_only": (p,),
                "unused": (unused,),
                # Exercise deduplication across overlapping groups.
                "all_reversed": (q, p),
            },
        )

        self.assertAlmostEqual(
            float(metrics.norms[("left_loss", "all")]),
            math.sqrt(56.0),
            places=6,
        )
        self.assertAlmostEqual(
            float(metrics.norms[("right_loss", "all")]),
            math.sqrt(1.5),
            places=6,
        )
        self.assertAlmostEqual(
            float(metrics.norms[("left_loss", "unused")]),
            0.0,
            places=6,
        )
        expected_all_cosine = 3.0 / math.sqrt(84.0)
        self.assertAlmostEqual(
            float(
                metrics.cosines[
                    ("left_loss", "right_loss", "all")
                ]
            ),
            expected_all_cosine,
            places=6,
        )
        self.assertAlmostEqual(
            float(
                metrics.cosines[
                    ("left_loss", "right_loss", "p_only")
                ]
            ),
            0.0,
            places=6,
        )
        self.assertNotIn(
            ("left_loss", "right_loss", "unused"),
            metrics.cosines,
        )
        self.assertIsNone(p.grad)
        self.assertIsNone(q.grad)
        self.assertIsNone(unused.grad)

        (loss_left + loss_right).backward()
        torch.testing.assert_close(p.grad, torch.tensor([-1.0, 3.0]))
        torch.testing.assert_close(q.grad, torch.tensor([4.0]))
        self.assertIsNone(unused.grad)

    def test_disabled_training_hook_is_a_noop(self) -> None:
        dummy = types.SimpleNamespace(
            loss_parameter_jacobian_enabled=False,
        )
        loss = torch.tensor(2.0, requires_grad=True)
        GENHAND._log_loss_parameter_jacobian(
            dummy,
            {"simple_loss": loss},
            "regression",
            {"B": 1},
        )
        self.assertIsNone(loss.grad)

    def test_timestep_weighted_translation_uses_base_loss_weight(self) -> None:
        dummy = types.SimpleNamespace(
            pipeline=types.SimpleNamespace(weights={"transl_c0": 10000.0}),
        )
        self.assertEqual(
            GENHAND._loss_jacobian_weight(
                dummy,
                "transl_c0_diffusion_timestep_weighted_loss",
            ),
            10000.0,
        )

    def test_parameter_groups_include_direct_camera_head(self) -> None:
        last_block = torch.nn.Linear(2, 2)
        xstart_head = torch.nn.Linear(2, 2)
        pred_cam_head = torch.nn.Linear(2, 2)
        camera_embedder = torch.nn.Linear(2, 2)
        dummy = types.SimpleNamespace(
            pipeline=types.SimpleNamespace(
                diffusion=types.SimpleNamespace(
                    denoiser=types.SimpleNamespace(
                        blocks=[last_block],
                        final_layer=xstart_head,
                        pred_cam_head=pred_cam_head,
                    )
                )
            ),
            cam_angvel_embedder=camera_embedder,
            cam_tvel_embedder=None,
            loss_parameter_jacobian_groups=(
                "last_block",
                "xstart_head",
                "pred_cam_head",
                "camera_embedder",
            ),
        )

        groups = GENHAND._loss_parameter_jacobian_parameter_groups(dummy)

        self.assertEqual(tuple(groups), dummy.loss_parameter_jacobian_groups)
        self.assertEqual(
            {id(parameter) for parameter in groups["pred_cam_head"]},
            {id(parameter) for parameter in pred_cam_head.parameters()},
        )

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(),
        "Gloo distributed backend is unavailable",
    )
    def test_all_ddp_ranks_preserve_the_ordinary_backward(self) -> None:
        context = mp.get_context("fork")
        result_queue = context.Queue()
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            init_file = handle.name
        processes = [
            context.Process(
                target=_ddp_diagnostic_worker,
                args=(rank, 2, init_file, result_queue),
            )
            for rank in range(2)
        ]
        try:
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=20)
            self.assertEqual([process.exitcode for process in processes], [0, 0])
            results = sorted(result_queue.get(timeout=2) for _ in processes)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
            try:
                os.unlink(init_file)
            except FileNotFoundError:
                pass

        # Each rank measures its local loss graph, while the subsequent normal
        # DDP backward still produces the same synchronized parameter gradient.
        self.assertNotEqual(results[0][1], results[1][1])
        torch.testing.assert_close(
            torch.tensor(results[0][2]),
            torch.tensor(results[1][2]),
        )


if __name__ == "__main__":
    unittest.main()
