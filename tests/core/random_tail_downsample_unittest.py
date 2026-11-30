from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import HandDataset
from dataset.batching import (
    DatasetLengthBucketBatchSampler,
    _collect_sample_infos,
)
from script.config_utils import maybe_merge_experiment_config
from script.train_minimal import (
    resolve_random_tail_before_downsample,
    resolve_random_tail_epoch_sampling,
)


class RandomTailDownsampleTest(unittest.TestCase):
    @staticmethod
    def _dataset(*, enabled: bool = True) -> HandDataset:
        dataset = HandDataset.__new__(HandDataset)
        dataset.max_frames = 4
        dataset.random_tail_before_downsample = enabled
        return dataset

    @staticmethod
    def _sample(length: int = 10) -> dict:
        frame_ids = torch.arange(length)
        return {
            "length": length,
            "image_paths": [f"frame_{idx}.jpg" for idx in range(length)],
            "joints_3d_c": frame_ids[:, None].float(),
            "f_imgseq": frame_ids[:, None].float(),
            "mano_params_c": {"pose": frame_ids[:, None].float()},
            "mano_params_w": {"transl": frame_ids[:, None].float()},
            "mask": {"has_img_mask": frame_ids.remainder(2).bool()},
            "condition_mask": {
                "has_2d_mask": frame_ids.remainder(2).bool(),
                "has_scene_mask": torch.ones(length, dtype=torch.bool),
            },
            "first_img": torch.full((2, 2, 3), 17, dtype=torch.uint8),
            "xyzmap": torch.full((2, 2, 3), 23.0),
        }

    def test_random_start_is_inclusive_and_latest_start_is_exact_window(self):
        with patch(
            "dataset.hand_dataset.torch.randint",
            return_value=torch.tensor(6),
        ) as randint:
            start, indices = HandDataset._random_tail_indices(10, 4)

        self.assertEqual(start, 6)
        self.assertEqual(indices.tolist(), [6, 7, 8, 9])
        randint.assert_called_once_with(7, ())

    def test_random_start_can_be_restricted_to_one_balanced_bin(self):
        with patch(
            "dataset.hand_dataset.torch.randint",
            return_value=torch.tensor(2),
        ) as randint:
            start, indices = HandDataset._random_tail_indices(
                10,
                4,
                start_bounds=(3, 5),
            )

        self.assertEqual(start, 5)
        self.assertEqual(indices.tolist(), [5, 6, 7, 9])
        randint.assert_called_once_with(3, ())

    def test_epoch_slots_scale_with_length_and_partition_every_start(self):
        dataset = HandDataset.__new__(HandDataset)
        dataset.files = [Path("short.h5"), Path("medium.h5"), Path("long.h5")]
        dataset.max_frames = 120
        dataset.random_tail_before_downsample = True
        dataset.random_tail_epoch_slots = None

        dataset.configure_random_tail_epoch_sampling(
            [60, 150, 300],
            stride_frames=120,
        )

        self.assertEqual(len(dataset), 6)
        self.assertEqual(
            [
                (slot.file_index, slot.start_min, slot.start_max)
                for slot in dataset.random_tail_epoch_slots
            ],
            [
                (0, 0, 0),
                (1, 0, 14),
                (1, 15, 30),
                (2, 0, 59),
                (2, 60, 119),
                (2, 120, 180),
            ],
        )
        self.assertEqual(
            dataset._cached_sequence_lengths,
            [60, 120, 120, 120, 120, 120],
        )
        self.assertEqual(
            _collect_sample_infos(dataset),
            [
                (0, 0, 60),
                (1, 0, 120),
                (2, 0, 120),
                (3, 0, 120),
                (4, 0, 120),
                (5, 0, 120),
            ],
        )

    def test_virtual_indices_are_sharded_once_across_ddp_ranks(self):
        text_dataset = HandDataset.__new__(HandDataset)
        text_dataset.files = [Path("text_a.h5"), Path("text_b.h5")]
        text_dataset.dataset_name = "text"
        text_dataset.max_frames = 120
        text_dataset.random_tail_before_downsample = True
        text_dataset.random_tail_epoch_slots = None
        text_dataset.configure_random_tail_epoch_sampling(
            [120, 360],
            stride_frames=120,
        )

        recon_dataset = HandDataset.__new__(HandDataset)
        recon_dataset.files = [Path("recon_a.h5"), Path("recon_b.h5")]
        recon_dataset.dataset_name = "recon"
        recon_dataset.random_tail_epoch_slots = None
        recon_dataset._cached_sequence_lengths = [120, 120]
        combined = ConcatDataset([text_dataset, recon_dataset])

        rank_indices = []
        for rank in (0, 1):
            sampler = DatasetLengthBucketBatchSampler(
                combined,
                batch_size=1,
                shuffle=False,
                num_replicas=2,
                rank=rank,
            )
            rank_indices.append([
                index for batch in sampler for index in batch
            ])

        self.assertEqual(len(combined), 6)
        self.assertEqual(set(rank_indices[0]).intersection(rank_indices[1]), set())
        self.assertEqual(
            set(rank_indices[0]).union(rank_indices[1]),
            set(range(6)),
        )

    def test_all_temporal_fields_follow_same_random_tail_indices(self):
        dataset = self._dataset()
        sample = self._sample()
        original_first_img = sample["first_img"].clone()
        original_xyzmap = sample["xyzmap"].clone()

        with patch(
            "dataset.hand_dataset.torch.randint",
            return_value=torch.tensor(0),
        ) as randint:
            dataset._maybe_downsample_sequence(
                sample,
                random_tail_start_bounds=(3, 5),
            )

        expected = [3, 4, 6, 9]
        self.assertEqual(sample["length"], 4)
        self.assertEqual(sample["random_tail_start"], 3)
        self.assertEqual(sample["random_tail_source_length"], 10)
        randint.assert_called_once_with(3, ())
        self.assertEqual(
            sample["image_paths"],
            [f"frame_{idx}.jpg" for idx in expected],
        )
        self.assertEqual(sample["joints_3d_c"][:, 0].tolist(), expected)
        self.assertEqual(sample["f_imgseq"][:, 0].tolist(), expected)
        self.assertEqual(
            sample["mano_params_c"]["pose"][:, 0].tolist(),
            expected,
        )
        self.assertEqual(
            sample["mano_params_w"]["transl"][:, 0].tolist(),
            expected,
        )
        self.assertEqual(
            sample["condition_mask"]["has_2d_mask"].tolist(),
            [True, False, False, True],
        )
        self.assertFalse(sample["condition_mask"]["has_scene_mask"].any())
        torch.testing.assert_close(sample["first_img"], original_first_img)
        torch.testing.assert_close(sample["xyzmap"], original_xyzmap)

    def test_disabled_policy_keeps_legacy_frame_zero_sampling(self):
        dataset = self._dataset(enabled=False)
        sample = self._sample()

        dataset._maybe_downsample_sequence(sample)

        self.assertEqual(sample["image_paths"], [
            "frame_0.jpg",
            "frame_1.jpg",
            "frame_5.jpg",
            "frame_9.jpg",
        ])
        self.assertNotIn("random_tail_start", sample)

    def test_policy_resolver_is_train_text_only(self):
        cfg = OmegaConf.create(
            {"data": {"train_random_tail_before_downsample_for_text": True}}
        )

        self.assertTrue(resolve_random_tail_before_downsample(
            cfg, {}, split="train", force_no_text=False
        ))
        self.assertFalse(resolve_random_tail_before_downsample(
            cfg, {}, split="train", force_no_text=True
        ))
        self.assertFalse(resolve_random_tail_before_downsample(
            cfg, {}, split="val", force_no_text=False
        ))
        self.assertFalse(resolve_random_tail_before_downsample(
            cfg,
            {"random_tail_before_downsample": False},
            split="train",
            force_no_text=False,
        ))

    def test_epoch_sampling_has_independent_switch_and_text_scope(self):
        cfg = OmegaConf.create({
            "data": {
                "train_random_tail_epoch_sampling_for_text": {
                    "enabled": True,
                    "stride_frames": 120,
                    "max_samples_per_sequence": 4,
                }
            }
        })

        resolved = resolve_random_tail_epoch_sampling(
            cfg,
            {},
            split="train",
            force_no_text=False,
            random_tail_enabled=True,
            max_frames=120,
        )

        self.assertEqual(resolved, {
            "stride_frames": 120,
            "max_samples_per_sequence": 4,
        })
        self.assertIsNone(resolve_random_tail_epoch_sampling(
            cfg,
            {},
            split="train",
            force_no_text=True,
            random_tail_enabled=True,
            max_frames=120,
        ))
        cfg.data.train_random_tail_epoch_sampling_for_text.enabled = False
        self.assertIsNone(resolve_random_tail_epoch_sampling(
            cfg,
            {},
            split="train",
            force_no_text=False,
            random_tail_enabled=True,
            max_frames=120,
        ))

    def test_combined_experiment_enables_da3_and_random_tail(self):
        cfg = OmegaConf.create({
            "model": {"model_cfg": {"online_da3": {"enabled": False}}},
            "data": {"train_random_tail_before_downsample_for_text": False},
        })

        merged = maybe_merge_experiment_config(
            cfg,
            "hot3d_filled_yolo_fixed_imgspan_prev_local_egodex_show3d_online_da3_random_tail_8gpu_b8",
        )

        self.assertTrue(merged.model.model_cfg.online_da3.enabled)
        self.assertTrue(
            merged.data.train_random_tail_before_downsample_for_text
        )
        self.assertTrue(
            merged.data.train_random_tail_epoch_sampling_for_text.enabled
        )


if __name__ == "__main__":
    unittest.main()
