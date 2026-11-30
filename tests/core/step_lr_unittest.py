from __future__ import annotations

import copy
import math
import unittest
from unittest.mock import patch

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from model.utils.lr_scheduler import ClampedCosineAnnealingLR
from script.train_minimal import build_cfg, parse_args, resolve_train_sources, resolve_val_sources


EXPERIMENT = "0905_xperience_no_show3d_env_scene_step_lr"


def build_experiment(name=EXPERIMENT, max_epochs=None):
    argv = ["train_minimal.py", "--exp", name]
    if max_epochs is not None:
        argv.extend(["--max-epochs", str(max_epochs)])
    with patch("sys.argv", argv), patch("script.train_minimal.validate_required_paths"):
        return build_cfg(parse_args())


class StepLearningRateTest(unittest.TestCase):
    @staticmethod
    def optimizer():
        return torch.optim.AdamW([
            {"params": [torch.nn.Parameter(torch.ones(1))]},
            {"params": [torch.nn.Parameter(torch.ones(1))], "weight_decay": 0.0},
        ], lr=1e-4)

    def test_cosine_milestones_and_floor(self):
        optimizer = self.optimizer()
        scheduler = ClampedCosineAnnealingLR(optimizer, T_max=200000, eta_min=1e-6)
        for step in (0, 50000, 100000, 150000, 200000, 250000, 400000):
            scheduler.last_epoch = step
            factor = (1 + math.cos(math.pi * min(step, 200000) / 200000)) / 2
            for lr in scheduler.get_lr():
                self.assertAlmostEqual(lr, 1e-6 + (1e-4 - 1e-6) * factor, places=14)
        self.assertEqual(scheduler.get_lr(), [1e-6, 1e-6])

    def test_each_optimizer_step_decays_and_holds(self):
        optimizer = self.optimizer()
        scheduler = ClampedCosineAnnealingLR(optimizer, T_max=8, eta_min=1e-6)
        values = [scheduler.get_last_lr()[0]]
        for _ in range(24):
            optimizer.step()
            scheduler.step()
            values.append(scheduler.get_last_lr()[0])
        self.assertEqual(values[0], 1e-4)
        self.assertTrue(all(b <= a for a, b in zip(values, values[1:])))
        self.assertTrue(all(value == 1e-6 for value in values[8:]))

    def test_checkpoint_resume_matches_uninterrupted_schedule(self):
        optimizer = self.optimizer()
        scheduler = ClampedCosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
        for _ in range(7):
            optimizer.step()
            scheduler.step()
        optimizer_state = copy.deepcopy(optimizer.state_dict())
        scheduler_state = copy.deepcopy(scheduler.state_dict())
        resumed_optimizer = self.optimizer()
        resumed = ClampedCosineAnnealingLR(resumed_optimizer, T_max=20, eta_min=1e-6)
        resumed_optimizer.load_state_dict(optimizer_state)
        resumed.load_state_dict(scheduler_state)
        for _ in range(20):
            optimizer.step()
            scheduler.step()
            resumed_optimizer.step()
            resumed.step()
            self.assertEqual(scheduler.get_last_lr(), resumed.get_last_lr())

    def test_old_epoch_checkpoint_cannot_silently_override_step_horizon(self):
        legacy = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer(), T_max=500)
        scheduler = ClampedCosineAnnealingLR(self.optimizer(), T_max=200000, eta_min=1e-6)
        with self.assertRaisesRegex(ValueError, "Cannot resume an epoch"):
            scheduler.load_state_dict(legacy.state_dict())
        incompatible = dict(scheduler.state_dict(), T_max=500)
        with self.assertRaisesRegex(ValueError, "T_max/eta_min differ"):
            scheduler.load_state_dict(incompatible)
        self.assertEqual(scheduler.T_max, 200000)

    def test_invalid_horizon_and_floor_rejected(self):
        for horizon in (0, -1, 1.5, True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                ClampedCosineAnnealingLR(self.optimizer(), T_max=horizon)
        for floor in (-1, float("nan"), 1.0):
            with self.assertRaises(ValueError):
                ClampedCosineAnnealingLR(self.optimizer(), T_max=10, eta_min=floor)

    def test_cli_does_not_replace_steps_with_epochs(self):
        for name in (EXPERIMENT, "0903_add_hot3d_raw_refit_sliding10_env_scene"):
            with self.subTest(experiment=name):
                cfg = build_experiment(name, max_epochs=1)
                self.assertEqual(cfg.scheduler.interval, "step")
                self.assertEqual(cfg.scheduler.scheduler.T_max, 200000)
                self.assertEqual(cfg.train.num_epochs, 1)
        old = build_experiment("0904_add_hot3d_raw_refit_sliding10_xperience_no_show3d", max_epochs=3)
        self.assertEqual(old.scheduler.interval, "epoch")
        self.assertEqual(old.scheduler.scheduler.T_max, 3)

    def test_new_experiment_only_changes_scene_policy_and_schedule(self):
        new = build_experiment()
        old = build_experiment("0904_add_hot3d_raw_refit_sliding10_xperience_no_show3d")
        for key in ("model", "optimizer", "train", "val", "runtime", "logging"):
            self.assertEqual(OmegaConf.to_container(new[key], resolve=True),
                             OmegaConf.to_container(old[key], resolve=True))
        old_data = OmegaConf.to_container(old.data, resolve=True)
        old_data["mask_scene_for_nonzero_window_start"] = False
        self.assertEqual(OmegaConf.to_container(new.data, resolve=True), old_data)
        sources = resolve_train_sources(new)
        self.assertEqual(len(sources), 15)
        self.assertTrue(all(not s.mask_scene_for_nonzero_window_start for s in sources))
        self.assertTrue(all(not s.mask_scene_for_nonzero_window_start for s in resolve_val_sources(new)))
        raw = [s for s in sources if "aria_v3_raw" in s.name]
        self.assertEqual([s.name for s in raw], ["recon120_ego_hot3d_aria_v3_raw_train"])
        self.assertTrue(raw[0].force_no_text)
        self.assertIsNone(raw[0].text_stripped_prob)

    def test_lightning_steps_scheduler_per_optimizer_update_with_accumulation(self):
        cfg = build_experiment()

        class ToyModel(pl.LightningModule):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

            def training_step(self, batch, batch_idx):
                return (self.weight * batch[0]).square().mean()

            def configure_optimizers(self):
                optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4)
                schedule = OmegaConf.to_container(cfg.scheduler, resolve=True)
                schedule["scheduler"] = instantiate(cfg.scheduler.scheduler, optimizer=optimizer)
                return [optimizer], [schedule]

        trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=2,
                             accumulate_grad_batches=2, logger=False,
                             enable_checkpointing=False, enable_progress_bar=False,
                             enable_model_summary=False)
        trainer.fit(ToyModel(), DataLoader(TensorDataset(torch.ones(4, 1)), batch_size=1))
        scheduler = trainer.lr_scheduler_configs[0].scheduler
        self.assertEqual(trainer.global_step, 4)
        self.assertEqual(scheduler.last_epoch, 4)
        self.assertEqual(scheduler.T_max, 200000)


if __name__ == "__main__":
    unittest.main()
