from __future__ import annotations

import unittest
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset

from dataset.batching import (
    SequenceDiverseBatchSampler,
    _collect_sequence_sample_infos,
)
from dataset.hand_dataset import (
    HandDataset,
    SlidingWindow,
    SlidingWindowHandDataset,
)
from script.config_utils import maybe_merge_experiment_config, maybe_merge_local_config
from script.train_minimal import resolve_train_sources, resolve_val_sources


class SlidingWindowSamplingTest(unittest.TestCase):
    def test_0903_env_scene_keeps_data_and_matches_balanced_step_lr(self):
        root = Path(__file__).resolve().parents[2]
        with initialize_config_dir(version_base="1.3", config_dir=str(root / "conf")):
            base = maybe_merge_local_config(compose(config_name="config"))
        original = maybe_merge_experiment_config(
            base, "0903_add_hot3d_raw_refit_sliding10"
        )
        variant = maybe_merge_experiment_config(
            base, "0903_add_hot3d_raw_refit_sliding10_env_scene"
        )
        balanced = maybe_merge_experiment_config(
            base, "0905_xperience_no_show3d_env_scene_step_lr"
        )
        expected = OmegaConf.to_container(original, resolve=True)
        self.assertTrue(expected["data"]["mask_scene_for_nonzero_window_start"])
        expected["data"]["mask_scene_for_nonzero_window_start"] = False
        expected["model"] = OmegaConf.to_container(balanced.model, resolve=True)
        expected["scheduler"] = OmegaConf.to_container(balanced.scheduler, resolve=True)
        self.assertEqual(OmegaConf.to_container(variant, resolve=True), expected)
        self.assertTrue(original.data.mask_scene_for_nonzero_window_start)

        sources = resolve_train_sources(variant)
        val_sources = resolve_val_sources(variant)
        self.assertEqual(len(sources), 16)
        self.assertEqual(len(val_sources), 2)
        self.assertTrue(all(not s.mask_scene_for_nonzero_window_start
                            for s in sources + val_sources))
        names = {s.name for s in sources}
        self.assertIn("text120_ego_show3d", names)
        self.assertIn("recon120_ego_show3d", names)
        self.assertFalse(any("xperience" in name for name in names))
        self.assertEqual(variant.scheduler.interval, "step")
        self.assertEqual(variant.scheduler.scheduler.T_max, 200000)
        self.assertAlmostEqual(variant.model.pipeline.args.weights.simple, 1 / 12, places=9)
        self.assertEqual(list(variant.model.pipeline.args.go_c0_rollout_modes), ["regression"])
        self.assertTrue(variant.model.pipeline.args.transl_c0_diffusion_timestep_weight.enabled)
        self.assertTrue(all(float(v) == 0.0
                            for v in variant.model.model_cfg.condition_mask.mask_scene_prob.values()))
        self.assertTrue(all(float(v) == 0.0
                            for v in variant.model.model_cfg.condition_mask.mask_text_scene_prob.values()))

    @staticmethod
    def _virtual_dataset(
        name: str,
        *,
        sequence_count: int,
        windows_per_sequence: int,
        epoch_sample_rate: float,
    ) -> SlidingWindowHandDataset:
        dataset = SlidingWindowHandDataset.__new__(SlidingWindowHandDataset)
        dataset.dataset_name = name
        dataset.files = [
            Path(f"/{name}/seq_{index}.h5")
            for index in range(sequence_count)
        ]
        dataset.windows = [
            SlidingWindow(
                file_index=file_index,
                start=window_index * 10,
                end=window_index * 10 + 120,
                source_length=300,
            )
            for file_index in range(sequence_count)
            for window_index in range(windows_per_sequence)
        ]
        dataset._cached_sequence_lengths = [120] * len(dataset.windows)
        dataset.epoch_sample_rate = epoch_sample_rate
        return dataset

    def test_window_builder_keeps_short_and_covers_tail_without_downsampling(self):
        dataset = SlidingWindowHandDataset.__new__(SlidingWindowHandDataset)
        dataset.window_size = 120
        dataset.stride = 10
        dataset.include_short = True

        windows = dataset._build_windows([100, 150, 300])

        self.assertEqual(len(windows), 1 + 4 + 19)
        self.assertEqual((windows[0].start, windows[0].end), (0, 100))
        sequence_one = [window for window in windows if window.file_index == 1]
        self.assertEqual(
            [(window.start, window.end) for window in sequence_one],
            [(0, 120), (10, 130), (20, 140), (30, 150)],
        )

    def test_sequence_sampler_rotates_reduced_windows_and_avoids_collisions(self):
        reduced = self._virtual_dataset(
            "egodex",
            sequence_count=8,
            windows_per_sequence=10,
            epoch_sample_rate=0.4,
        )
        full = self._virtual_dataset(
            "show3d",
            sequence_count=8,
            windows_per_sequence=3,
            epoch_sample_rate=1.0,
        )
        combined = ConcatDataset([reduced, full])
        infos = {
            info.index: info
            for info in _collect_sequence_sample_infos(combined)
        }
        sampler = SequenceDiverseBatchSampler(
            combined,
            batch_size=8,
            shuffle=True,
            seed=17,
            num_replicas=1,
            rank=0,
        )

        first_epoch_batches = list(sampler)
        second_epoch_batches = list(sampler)
        first_indices = {
            index for batch in first_epoch_batches for index in batch
        }
        second_indices = {
            index for batch in second_epoch_batches for index in batch
        }

        self.assertEqual(len(first_indices), 8 * 4 + 8 * 3)
        self.assertEqual(len(second_indices), len(first_indices))
        self.assertNotEqual(first_indices, second_indices)
        for batch in first_epoch_batches + second_epoch_batches:
            sequence_ids = [infos[index].sequence_id for index in batch]
            self.assertEqual(len(sequence_ids), len(set(sequence_ids)))

    def test_sliding_text_option_is_stable_for_one_source_sequence(self):
        dataset = HandDataset.__new__(HandDataset)
        dataset.package_split = "train"
        dataset.text_stripped_prob = None
        dataset.consistent_text_per_source = True

        def sample():
            return {
                "source_file": "/dataset/sequence_7.h5",
                "text_embeds": torch.arange(24).reshape(3, 2, 4).float(),
                "text_options": ["first", "second", "third"],
                "mask": {},
            }

        first = sample()
        second = sample()
        dataset._select_assembled_text(first)
        dataset._select_assembled_text(second)

        self.assertEqual(first["text_option_index"], second["text_option_index"])
        self.assertEqual(first["caption"], second["caption"])
        torch.testing.assert_close(first["text_embed"], second["text_embed"])

    def test_0903_config_applies_one_window_policy_and_egodex_rate(self):
        root = Path(__file__).resolve().parents[2]
        cfg = maybe_merge_experiment_config(
            OmegaConf.load(root / "conf" / "config.yaml"),
            "0903_add_hot3d_raw_refit_sliding10",
        )
        sources = resolve_train_sources(cfg)

        self.assertEqual(len(sources), 16)
        full_image_condition = cfg.model.model_cfg.get("full_image_condition")
        self.assertTrue(
            full_image_condition is None or not full_image_condition.enabled
        )
        self.assertTrue(cfg.data.mask_scene_for_nonzero_window_start)
        self.assertEqual(
            cfg.logging.recovery_checkpoint_every_n_train_steps,
            10000,
        )
        self.assertEqual(cfg.logging.recovery_checkpoint_interval_minutes, 0)
        for source in sources:
            self.assertEqual(source.sliding_window["window_size"], 120)
            self.assertEqual(source.sliding_window["stride"], 10)
            self.assertTrue(source.sliding_window["include_short"])
            self.assertTrue(source.sliding_window["consistent_text"])

        rates = {source.name: source.epoch_sample_rate for source in sources}
        self.assertEqual(rates["text120_ego_egodex"], 0.37)
        self.assertTrue(
            all(
                rate == 1.0
                for name, rate in rates.items()
                if name != "text120_ego_egodex"
            )
        )


if __name__ == "__main__":
    unittest.main()
