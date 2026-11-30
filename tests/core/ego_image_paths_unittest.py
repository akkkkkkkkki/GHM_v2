from __future__ import annotations

import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

import torch

from dataset.ego_image_paths import resolve_sample_image_paths
from dataset.hand_dataset import (
    HandDataset,
    _build_external_scene_index_cached,
    _package_files_cached,
    build_external_scene_index,
    load_image_path_metadata,
)


class EgoImagePathsTest(unittest.TestCase):
    def test_package_file_list_persists_without_a_second_glob(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            data_dir = root / "packages"
            data_dir.mkdir()
            (data_dir / "seq_1.h5").write_bytes(b"placeholder")
            cache_root = root / "indices"
            with patch.dict(
                os.environ,
                {"GENHAND_DATASET_INDEX_CACHE_DIR": str(cache_root)},
            ):
                _package_files_cached.cache_clear()
                first = _package_files_cached(str(data_dir))
                _package_files_cached.cache_clear()
                with patch.object(
                    Path,
                    "glob",
                    side_effect=AssertionError("unexpected package rescan"),
                ):
                    second = _package_files_cached(str(data_dir))
                self.assertEqual(second, first)
            _package_files_cached.cache_clear()

    def test_external_index_persists_without_a_second_directory_scan(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            scene_root = root / "scene"
            (scene_root / "train").mkdir(parents=True)
            (scene_root / "train" / "sample.h5").write_bytes(b"placeholder")
            cache_root = root / "indices"
            with patch.dict(
                os.environ,
                {"GENHAND_DATASET_INDEX_CACHE_DIR": str(cache_root)},
            ):
                _build_external_scene_index_cached.cache_clear()
                first = build_external_scene_index("hot3d", scene_root, "train")
                self.assertIn("sample", first)
                _build_external_scene_index_cached.cache_clear()
                with patch.object(
                    Path,
                    "glob",
                    side_effect=AssertionError("unexpected directory rescan"),
                ):
                    second = build_external_scene_index(
                        "hot3d", scene_root, "train"
                    )
                self.assertEqual(second, first)
            _build_external_scene_index_cached.cache_clear()

    def test_locator_metadata_reader_skips_large_training_tensors(self):
        import h5py
        import numpy as np

        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "seq_1.h5"
            with h5py.File(path, "w") as h5_file:
                h5_file.attrs["length"] = 2
                h5_file.attrs["dataset_id"] = "taco"
                h5_file.create_dataset(
                    "image_paths",
                    data=np.asarray(["a.png", "b.png"], dtype=h5py.string_dtype()),
                )
                h5_file.create_dataset(
                    "large_training_tensor",
                    data=np.ones((64, 64), dtype=np.float32),
                )

            metadata = load_image_path_metadata(path)

            self.assertEqual(metadata["length"], 2)
            self.assertEqual(metadata["image_paths"], ["a.png", "b.png"])
            self.assertNotIn("large_training_tensor", metadata)

    def test_missing_egodex_index_falls_back_to_sample_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            video = root / "videos" / "part5" / "wipe_screen" / "954.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"video-placeholder")
            sample_path = root / "packages" / "egodex" / "train" / (
                "seq_14534_w0002_s000180_e000300.h5"
            )
            sample = {
                "length": 120,
                "window_start": 180,
                "window_end": 300,
                "meta": {
                    "dataset_id": "egodex",
                    "sequence_id": "part5/wipe_screen/954.hdf5",
                    "first_frame_offset": 0,
                },
            }

            paths, dataset_dir, metadata_source = resolve_sample_image_paths(
                sample_path=sample_path,
                sample=sample,
                data_dir=sample_path.parent,
                ego_img_root=root / "missing-indices",
                egodex_train_video_root=root / "videos",
                egodex_test_video_root=root / "test-videos",
                direct_rgb_root=root / "missing-rgb",
            )

            self.assertEqual(dataset_dir, "egodex")
            self.assertEqual(metadata_source, sample_path)
            self.assertEqual(len(paths), 120)
            self.assertEqual(paths[0], f"{video.resolve()}#frame=000180")
            self.assertEqual(paths[-1], f"{video.resolve()}#frame=000299")

    def test_missing_non_egodex_index_remains_an_error(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            sample_path = root / "packages" / "taco" / "train" / "seq_1.h5"
            with self.assertRaisesRegex(FileNotFoundError, "Missing ego_img index"):
                resolve_sample_image_paths(
                    sample_path=sample_path,
                    sample={"length": 2, "meta": {"dataset_id": "taco"}},
                    data_dir=sample_path.parent,
                    ego_img_root=root / "missing-indices",
                    direct_rgb_root=root / "missing-rgb",
                )

    def test_missing_legacy_index_prefers_direct_rgb_window(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            sample_path = root / "packages" / "hoi4d" / "train" / (
                "seq_629_w0001_s000002_e000005.h5"
            )
            rgb_dir = root / "rgb" / "hoi4d" / "train" / "seq_629"
            rgb_dir.mkdir(parents=True)
            for frame_index in range(5):
                (rgb_dir / f"{frame_index:06d}.png").write_bytes(b"png")

            paths, dataset_dir, metadata_source = resolve_sample_image_paths(
                sample_path=sample_path,
                sample={
                    "length": 3,
                    "window_start": 2,
                    "window_end": 5,
                    "meta": {"dataset_id": "hoi4d"},
                },
                data_dir=sample_path.parent,
                ego_img_root=root / "missing-indices",
                direct_rgb_root=root / "rgb",
            )

            self.assertEqual(dataset_dir, "hoi4d")
            self.assertEqual(metadata_source, rgb_dir)
            self.assertEqual(
                paths,
                [str(rgb_dir / f"{frame_index:06d}.png") for frame_index in range(2, 5)],
            )

    def test_unresolved_paths_become_masked_placeholders_when_enabled(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            sample_path = root / "packages" / "taco" / "train" / "seq_999999.h5"
            dataset = HandDataset.__new__(HandDataset)
            dataset.online_image_paths_enabled = True
            dataset.online_hamer_enabled = False
            dataset.online_da3_enabled = False
            dataset.online_full_image_enabled = True
            dataset.dataset_name = "taco"
            dataset.data_dir = sample_path.parent
            dataset.prefer_ego_img_paths_for = frozenset()
            dataset.full_image_cache_source_root = None
            dataset.full_image_cache_root = None
            dataset.full_image_cache_required = False
            dataset.ego_img_root = root / "missing-indices"
            dataset.direct_rgb_root = root / "missing-rgb"
            dataset.egodex_train_video_root = root / "videos"
            dataset.egodex_test_video_root = root / "test-videos"
            dataset.online_image_paths_required = True
            dataset.mark_missing_image_paths_in_mask = True
            sample = {
                "length": 3,
                "meta": {"dataset_id": "taco"},
                "mask": {"has_img_mask": torch.ones(3, dtype=torch.bool)},
            }

            attached = dataset._attach_online_image_paths(sample, sample_path)

            self.assertTrue(attached)
            self.assertEqual(sample["image_paths"], ["", "", ""])
            self.assertFalse(bool(sample["mask"]["has_img_mask"].any()))
            self.assertIn("Missing ego_img index", sample["online_image_paths_missing_reason"])


if __name__ == "__main__":
    unittest.main()
