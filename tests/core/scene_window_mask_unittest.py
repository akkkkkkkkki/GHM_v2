from __future__ import annotations

import unittest
from copy import deepcopy
from pathlib import Path

import torch

from dataset.hand_dataset import HandDataset, SlidingWindowHandDataset


class SceneWindowMaskTest(unittest.TestCase):
    @staticmethod
    def _dataset(enabled: bool) -> HandDataset:
        dataset = HandDataset.__new__(HandDataset)
        dataset.mask_scene_for_nonzero_window_start = enabled
        return dataset

    def test_nonzero_materialized_window_is_masked(self) -> None:
        sample = {
            "length": 3,
            "window_start": 120,
            "condition_mask": {
                "has_scene_mask": torch.ones(3, dtype=torch.bool),
            },
        }

        self._dataset(True)._apply_nonzero_window_scene_mask(sample)

        self.assertFalse(sample["condition_mask"]["has_scene_mask"].any())

    def test_frame_zero_window_keeps_scene(self) -> None:
        original = torch.ones(3, dtype=torch.bool)
        sample = {
            "length": 3,
            "meta": {"window_start": 0},
            "condition_mask": {"has_scene_mask": original.clone()},
        }

        self._dataset(True)._apply_nonzero_window_scene_mask(sample)

        torch.testing.assert_close(
            sample["condition_mask"]["has_scene_mask"],
            original,
        )

    def test_disabled_policy_preserves_later_window(self) -> None:
        original = torch.ones(3, dtype=torch.bool)
        sample = {
            "length": 3,
            "window_start": 120,
            "condition_mask": {"has_scene_mask": original.clone()},
        }

        self._dataset(False)._apply_nonzero_window_scene_mask(sample)

        torch.testing.assert_close(
            sample["condition_mask"]["has_scene_mask"],
            original,
        )

    def test_runtime_window_start_argument_is_masked(self) -> None:
        sample = {"length": 2, "condition_mask": {}}

        self._dataset(True)._apply_nonzero_window_scene_mask(
            sample,
            window_start=30,
        )

        torch.testing.assert_close(
            sample["condition_mask"]["has_scene_mask"],
            torch.zeros(2, dtype=torch.bool),
        )

    def test_environment_context_is_shared_across_actual_sliding_getitem(self):
        sample = {
            "length": 150,
            "first_img": torch.ones(14, 28, 3, dtype=torch.uint8),
            "xyzmap": torch.randn(14, 28, 3),
            "motion": torch.arange(150),
            "condition_mask": {"has_scene_mask": torch.ones(150, dtype=torch.bool)},
        }

        class BaseDataset(HandDataset):
            def __init__(self):
                self.mask_scene_for_nonzero_window_start = False

            def __getitem__(self, index):
                return deepcopy(sample)

        dataset = SlidingWindowHandDataset.__new__(SlidingWindowHandDataset)
        dataset.base_dataset = BaseDataset()
        dataset.files = [Path("/synthetic/scene.h5")]
        dataset.window_size = 120
        dataset.stride = 10
        dataset.include_short = True
        dataset.windows = dataset._build_windows([150])
        dataset.horizontal_flip_augmentation = lambda value: value
        first = dataset[0]
        later = dataset[1]
        self.assertEqual(later["meta"]["window_start"], 10)
        for window in (first, later):
            self.assertTrue(window["condition_mask"]["has_scene_mask"].all())
        torch.testing.assert_close(first["first_img"], later["first_img"])
        torch.testing.assert_close(first["xyzmap"], later["xyzmap"])
        torch.testing.assert_close(later["motion"], torch.arange(10, 130))

        # Disabling the start policy must not fabricate an unavailable scene.
        sample["condition_mask"]["has_scene_mask"].zero_()
        self.assertFalse(dataset[1]["condition_mask"]["has_scene_mask"].any())

    def test_static_scene_is_masked_after_actual_nonzero_sliding_cut(self):
        sample = {
            "length": 150,
            "first_img": torch.ones(14, 28, 3, dtype=torch.uint8),
            "xyzmap": torch.randn(14, 28, 3),
            "motion": torch.arange(150),
            "condition_mask": {
                "has_scene_mask": torch.ones(150, dtype=torch.bool),
            },
        }

        class BaseDataset(HandDataset):
            def __init__(self):
                self.mask_scene_for_nonzero_window_start = True

            def __getitem__(self, index):
                return deepcopy(sample)

        dataset = SlidingWindowHandDataset.__new__(SlidingWindowHandDataset)
        dataset.base_dataset = BaseDataset()
        dataset.files = [Path("/synthetic/scene.h5")]
        dataset.window_size = 120
        dataset.stride = 10
        dataset.include_short = True
        dataset.windows = dataset._build_windows([150])
        dataset.frame_scene_store = None
        dataset.coordinate_store = None
        dataset.coordinate_text_store = None
        dataset.horizontal_flip_augmentation = lambda value: value

        self.assertTrue(dataset[0]["condition_mask"]["has_scene_mask"].all())
        self.assertFalse(dataset[1]["condition_mask"]["has_scene_mask"].any())


if __name__ == "__main__":
    unittest.main()
