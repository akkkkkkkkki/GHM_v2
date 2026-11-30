"""Tests for source-specific regression/diffusion training routing."""

from __future__ import annotations

import unittest

import torch
from hydra import compose, initialize_config_dir

from model.gen_hand import GENHAND
from script.config_utils import ROOT_DIR, maybe_merge_experiment_config


EXPERIMENT = "0914_sliding10_text_sidecar"


def experiment_config(name: str):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT_DIR / "conf")):
        defaults = compose(config_name="config")
    return maybe_merge_experiment_config(defaults, name)


class _RoutingGENHAND(GENHAND):
    @property
    def global_step(self) -> int:
        return 0


def routing_model(enabled: bool = True) -> GENHAND:
    model = _RoutingGENHAND.__new__(_RoutingGENHAND)
    torch.nn.Module.__init__(model)
    model.generation_sources_diffusion_only = enabled
    return model


def mixed_batch(flags=(False, True, False, True)) -> dict:
    batch_size = len(flags)
    return {
        "length": torch.full((batch_size,), 3, dtype=torch.long),
        "is_reconstruction_source": torch.tensor(flags, dtype=torch.bool),
        "sample_value": torch.arange(batch_size),
        "nested": {"sample_value": torch.arange(batch_size) + 10},
        "meta": [{"index": index} for index in range(batch_size)],
        "static": torch.eye(3),
    }


class SourceModeRoutingTest(unittest.TestCase):
    def test_mixed_regression_batch_keeps_only_reconstruction_sources(self) -> None:
        model = routing_model()
        source = mixed_batch()
        routed, scale = model._route_training_batch_for_mode(source, "regression")

        self.assertIsNot(routed, source)
        self.assertEqual(scale, 0.5)
        self.assertEqual(routed["sample_value"].tolist(), [1, 3])
        self.assertEqual(routed["nested"]["sample_value"].tolist(), [11, 13])
        self.assertEqual(routed["meta"], [{"index": 1}, {"index": 3}])
        self.assertTrue(bool(routed["is_reconstruction_source"].all()))
        torch.testing.assert_close(routed["static"], source["static"])

    def test_generation_only_batch_skips_regression(self) -> None:
        routed, scale = routing_model()._route_training_batch_for_mode(
            mixed_batch((False, False)),
            "regression",
        )
        self.assertIsNone(routed)
        self.assertEqual(scale, 0.0)

    def test_reconstruction_and_diffusion_paths_remain_full_batch(self) -> None:
        model = routing_model()
        reconstruction = mixed_batch((True, True))
        routed, scale = model._route_training_batch_for_mode(
            reconstruction,
            "regression",
        )
        self.assertIs(routed, reconstruction)
        self.assertEqual(scale, 1.0)

        mixed = mixed_batch()
        routed, scale = model._route_training_batch_for_mode(mixed, "diffusion")
        self.assertIs(routed, mixed)
        self.assertEqual(scale, 1.0)

    def test_disabled_switch_preserves_legacy_regression_batch(self) -> None:
        source = mixed_batch()
        routed, scale = routing_model(False)._route_training_batch_for_mode(
            source,
            "regression",
        )
        self.assertIs(routed, source)
        self.assertEqual(scale, 1.0)

    def test_missing_source_identity_fails_closed(self) -> None:
        batch = mixed_batch()
        del batch["is_reconstruction_source"]
        with self.assertRaisesRegex(KeyError, "is_reconstruction_source"):
            routing_model()._route_training_batch_for_mode(batch, "regression")


class SourceModeTrainingLoopTest(unittest.TestCase):
    def test_mixed_batch_runs_regression_on_recon_and_diffusion_on_all(self) -> None:
        model = routing_model()
        model.train_modes = ["regression", "diffusion"]
        model.model_cfg = {"condition_mask": {}}
        model.timing = False
        calls: list[tuple[str, int]] = []

        class FakeDiffusion:
            @staticmethod
            def _forced_regression_xstart_mask(inputs, batch_size, device):
                del inputs
                return torch.zeros(batch_size, dtype=torch.bool, device=device)

        class FakePipeline:
            args = {}
            diffusion = FakeDiffusion()

            @staticmethod
            def forward(batch, *, train, mode):
                assert train
                calls.append((mode, int(batch["B"])))
                return {"loss": torch.tensor(float(batch["B"]))}

        model.pipeline = FakePipeline()

        def prepare_batch(batch, mode):
            del mode
            batch["B"] = int(batch["length"].shape[0])

        model.prepare_batch = prepare_batch
        model.create_condition_mask = lambda batch, *args, **kwargs: batch
        model._should_print_timing = lambda batch_idx: False
        model._log_scene_condition_status = lambda *args, **kwargs: None
        model._log_train_mode_losses = lambda *args, **kwargs: None
        model._log_grouped_loss_jacobian = lambda *args, **kwargs: None
        model._log_loss_parameter_jacobian = lambda *args, **kwargs: None
        model._monitor_loss_spikes = lambda *args, **kwargs: None
        model._log_touch_debug = lambda *args, **kwargs: None
        model._log_train_total_loss = lambda *args, **kwargs: None

        output = model._training_step_impl(mixed_batch(), batch_idx=0)

        self.assertEqual(calls, [("regression", 2), ("diffusion", 4)])
        # Regression mean is scaled by 2/4 so removed generation samples count
        # as zero contribution in the original full-batch objective.
        self.assertEqual(float(output["loss"]), 2.0 * 0.5 + 4.0)


class SourceModeRecipeTest(unittest.TestCase):
    def test_sidecar_recipe_inherits_joint_infill_and_enables_switch(self) -> None:
        base = experiment_config("0913_xperience_holoassist_delta_go_joint_infill")
        cfg = experiment_config(EXPERIMENT)

        self.assertFalse(base.model.model_cfg.generation_sources_diffusion_only)
        self.assertTrue(cfg.model.model_cfg.generation_sources_diffusion_only)
        self.assertEqual(
            list(cfg.model.pipeline.args.go_c0_rollout_modes),
            ["regression", "diffusion"],
        )
        for mode in ("regression", "diffusion"):
            span_cfg = cfg.model.model_cfg.condition_mask.f_imgseq_span_mask[mode]
            self.assertTrue(span_cfg.mask_cliffcam)
            self.assertTrue(span_cfg.mask_wrist)
        self.assertEqual(cfg.data.train_coordinate_text_mode, "aligned_coord_text")
        self.assertTrue(str(cfg.data.train_coordinate_text_sidecar_root).endswith(
            "sliding_coord_text_v1"
        ))


if __name__ == "__main__":
    unittest.main()
