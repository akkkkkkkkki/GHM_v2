from copy import deepcopy
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from dataset.hand_dataset import HandDataset, SlidingWindowHandDataset, SlidingWindow, load_h5
from dataset.sliding_scene import (
    SCHEMAS, SceneSequence, SlidingSceneStore, _scene_index, _xp_depth_outliers,
    resolve_frame_scene_config,
)
from script.config_utils import maybe_merge_experiment_config, maybe_merge_local_config
from script.train_minimal import resolve_train_sources, resolve_val_sources


class SlidingSceneTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        _scene_index.cache_clear()
        self.addCleanup(_scene_index.cache_clear)

    def store(self, backend="hoi4d", offset=0, excluded=(), depth_outliers=()):
        relative = "scene.h5"
        starts = (offset, offset + 10, offset + 15)
        entry = SceneSequence(relative, starts, (0, 1, 2), (100, 110, 115),
                              frozenset(excluded), "7", frozenset(depth_outliers))
        with h5py.File(self.root / relative, "w") as f:
            f.attrs.update(schema_version=SCHEMAS[backend], status="complete",
                           depth_unit="m", coordinate_space="per_frame_camera", family="egodex")
            f["window_starts"] = starts
            f["frame_ids"] = [100, 110, 115]
            f["raw_frame_ids"] = [100, 110, 115]
            f["K_depth"] = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]], np.float32)
            depth = np.stack([np.full((4, 6), i + 1, np.float32) for i in range(3)])
            depth[:, 0, 0] = 0
            f["depth_m"] = depth
            f["valid_mask"] = depth > 0
            f["depth_valid"] = depth > 0
            f["scene_valid"] = [True, True, True]
            f["rgb"] = np.stack([np.full((4, 6, 3), i, np.uint8) for i in range(3)])
        family = "xperience" if backend == "xp" else "hoi4d" if backend == "hoi4d" else "egodex"
        name = "seq_7.h5" if not offset else f"seq_7_w0001_s{offset:06d}_e000255.h5"
        key = name if backend == "xp" else (family, 7)
        with patch("dataset.sliding_scene._scene_index", return_value={key: entry}):
            store = SlidingSceneStore({"backend": backend, "family": family,
                                       "root": str(self.root), "max_open_files": 1}, [self.root/name])
        self.addCleanup(store.close)
        return store

    def test_all_backends_return_metric_xyz_not_depth(self):
        for backend in ("xp", "hoi4d", "da3"):
            store = self.store(backend)
            sample = {"length": 120, "join_key": "7", "K_fullimg": torch.eye(3)}
            store.attach(sample, 0, 10)
            self.assertEqual(sample["first_img"].dtype, torch.uint8)
            self.assertEqual(sample["xyzmap"].dtype, torch.float32)
            torch.testing.assert_close(sample["xyzmap"][1, 2], torch.tensor([1., 0., 2.]))
            self.assertEqual(sample["xyzmap"][0, 0].count_nonzero(), 0)
            self.assertTrue(sample["condition_mask"]["has_scene_mask"].all())
            torch.testing.assert_close(sample["K_fullimg"], torch.eye(3))
            self.assertEqual(sample["meta"]["scene_source_start"], 10)
            store.close()

    def test_filter_removes_window_not_entire_sequence_and_keeps_tail(self):
        store = self.store("xp", excluded=(10,))
        windows = [SlidingWindow(0, s, s+120, 135) for s in (0, 10, 15)]
        filtered = store.filter_windows(windows, "xp")
        self.assertEqual([w.start for w in filtered], [0, 15])
        self.assertEqual(store.filter_summary["reasons"], {"invalid_native_depth": 1})
        with self.assertRaisesRegex(RuntimeError, "Excluded scene"):
            store.attach({"length": 120}, 0, 10)

    def test_filter_soft_deletes_xp_window_with_depth_over_100m(self):
        store = self.store("xp", depth_outliers=(10,))
        windows = [SlidingWindow(0, s, s + 120, 135) for s in (0, 10, 15)]
        filtered = store.filter_windows(windows, "xp")
        self.assertEqual([window.start for window in filtered], [0, 15])
        self.assertEqual(store.filter_summary["reasons"], {"depth_over_100m": 1})
        with self.assertRaisesRegex(RuntimeError, "depth_over_100m"):
            store.attach({"length": 120}, 0, 10)

    def test_xp_depth_outlier_report_is_hash_bound(self):
        import hashlib

        reports = self.root / "reports"
        manifests = self.root / "manifests"
        reports.mkdir()
        manifests.mkdir()
        complete = self.root / "COMPLETE.json"
        episodes = manifests / "episodes.train.jsonl"
        actions = manifests / "actions.train.jsonl"
        report = reports / "depth_over_100m_scenes.jsonl"
        complete.write_text(json.dumps({
            "status": "complete", "counts": {"episodes": 1, "frames": 3},
        }) + "\n")
        episodes.write_text("episode-index\n")
        actions.write_text("action-index\n")
        row = {
            "uuid": "capture",
            "episode": "ep1",
            "source_frame_ids": [110],
            "row_indices": [1],
            "pixel_counts_over_threshold": [3],
            "max_depth_m": [101.0],
        }
        raw = (json.dumps(row) + "\n").encode()
        report.write_bytes(raw)
        (reports / "depth_over_100m_summary.json").write_text(json.dumps({
            "schema_version": "xperience_depth_outlier_exclusions_v1",
            "status": "complete",
            "threshold_m": 100.0,
            "source_complete_sha256": hashlib.sha256(complete.read_bytes()).hexdigest(),
            "source_episodes_sha256": hashlib.sha256(episodes.read_bytes()).hexdigest(),
            "source_actions_sha256": hashlib.sha256(actions.read_bytes()).hexdigest(),
            "report_relpath": "reports/depth_over_100m_scenes.jsonl",
            "report_sha256": hashlib.sha256(raw).hexdigest(),
            "affected_episodes": 1,
            "outlier_scenes": 1,
            "episodes_scanned": 1,
            "scenes_scanned": 3,
            "limit_episodes": None,
        }))
        self.assertEqual(
            _xp_depth_outliers(self.root), {("capture", "ep1"): {110}}
        )
        report.write_text(json.dumps({**row, "source_frame_ids": [120]}) + "\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            _xp_depth_outliers(self.root)

    def test_hoi4d_outlier_matches_source_offset(self):
        store = self.store("hoi4d", offset=120, excluded=(130,))
        self.assertEqual(store.rejection(0, 10), "gt_depth_outlier")
        self.assertIsNone(store.rejection(0, 15))
        sample = {"length": 120, "meta": {"window_start": 120}}
        store.attach(sample, 0, 15)
        self.assertEqual(sample["meta"]["scene_source_start"], 135)
        self.assertEqual(sample["meta"]["scene_raw_frame_id"], 115)
        with self.assertRaisesRegex(ValueError, "offset"):
            store.attach({"length": 120, "meta": {"window_start": 0}}, 0, 15)

    def test_da3_incompatible_intrinsics_are_excluded_before_sampling(self):
        rows = [
            {
                "family": "egodex",
                "seq_id": 7,
                "ready": True,
                "window_starts": [0, 10],
                "output_relpath": "sequences/train/egodex/seq_7.h5",
                "K_fullimg": [[736.0, 0.0, 0.0], [0.0, 736.0, 0.0], [960.0, 540.0, 1.0]],
            },
            {
                "family": "egodex",
                "seq_id": 8,
                "ready": True,
                "window_starts": [0, 10],
                "output_relpath": "sequences/train/egodex/seq_8.h5",
                "K_fullimg": [[736.0, 0.0, 960.0], [0.0, 736.0, 540.0], [0.0, 0.0, 1.0]],
            },
        ]
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
        (self.root / "effective_sequences.jsonl").write_bytes(raw)
        import hashlib

        (self.root / "COMPLETE.json").write_text(json.dumps({
            "status": "complete",
            "effective_index_sha256": hashlib.sha256(raw).hexdigest(),
        }))
        index = _scene_index(str(self.root), "da3")
        self.assertEqual(index[("egodex", 7)].excluded, frozenset({0, 10}))
        self.assertEqual(index[("egodex", 8)].excluded, frozenset())

        store = self.store("da3", excluded=(10,))
        self.assertEqual(store.rejection(0, 10), "invalid_intrinsics")

    def test_actual_sliding_getitem_replaces_scene_after_cut_before_metadata(self):
        store = self.store("hoi4d", offset=120)
        original = {"length": 135, "meta": {"window_start": 120},
                    "motion": torch.arange(135), "first_img": torch.zeros(4, 6, 3),
                    "condition_mask": {"has_scene_mask": torch.zeros(135, dtype=torch.bool)}}

        class Base(HandDataset):
            def __init__(self):
                self.mask_scene_for_nonzero_window_start = False

            def __getitem__(self, i):
                return deepcopy(original)

        dataset = SlidingWindowHandDataset.__new__(SlidingWindowHandDataset)
        dataset.base_dataset = Base()
        dataset.files = store.files
        dataset.window_size, dataset.stride, dataset.include_short = 120, 10, True
        dataset.windows = dataset._build_windows([135])
        dataset.frame_scene_store = store
        dataset.horizontal_flip_augmentation = lambda value: value
        later = dataset[1]
        self.assertEqual(later["length"], 120)
        self.assertEqual(later["meta"]["window_start"], 10)
        self.assertEqual(later["meta"]["scene_source_start"], 130)
        self.assertEqual(int(later["first_img"][0, 0, 0]), 1)
        torch.testing.assert_close(later["motion"], torch.arange(10, 130))
        self.assertTrue(later["condition_mask"]["has_scene_mask"].all())

    def test_pickled_worker_reopens_handles(self):
        store = self.store()
        store.attach({"length": 1}, 0, 0)
        clone = pickle.loads(pickle.dumps(store))
        self.addCleanup(clone.close)
        self.assertEqual(len(clone._handles), 0)
        clone.attach({"length": 1}, 0, 10)
        self.assertEqual(len(clone._handles), 1)

    def test_constructor_filters_before_sampler_and_skips_old_sidecar(self):
        store = self.store("xp", excluded=(10,))
        base = SimpleNamespace(files=store.files, data_dir=self.root, mode="train",
                               dataset_name="xp", package_split="train")
        with patch("dataset.hand_dataset.HandDataset", return_value=base) as init, \
                patch("dataset.batching.load_lengths_for_hand_dataset", return_value=[135]), \
                patch("dataset.sliding_scene.SlidingSceneStore", return_value=store):
            dataset = SlidingWindowHandDataset(
                self.root, "train", window_size=120, stride=10, include_short=True,
                external_scene_root=self.root / "obsolete_missing_scene",
                frame_scene={"backend": "xp"},
            )
        self.assertEqual(len(dataset), 2)
        self.assertEqual([w.start for w in dataset.windows], [0, 15])
        self.assertEqual(dataset._cached_sequence_lengths, [120, 120])
        self.assertTrue(init.call_args.kwargs["skip_static_scene"])
        self.assertIsNone(init.call_args.kwargs["external_scene_root"])

    def test_existing_static_scene_can_be_masked_for_later_windows(self):
        source = self.root / "seq_7.h5"
        base = SimpleNamespace(
            files=[source],
            data_dir=self.root,
            mode="train",
            dataset_name="hot3d_train263",
            package_split="test",
        )
        with patch("dataset.hand_dataset.HandDataset", return_value=base) as init, \
                patch("dataset.batching.load_lengths_for_hand_dataset", return_value=[150]):
            dataset = SlidingWindowHandDataset(
                self.root,
                "train",
                dataset_name="hot3d_train263",
                window_size=120,
                stride=10,
                include_short=True,
                mask_scene_for_nonzero_window_start=True,
                frame_scene={"backend": "existing_static"},
            )

        self.assertEqual([window.start for window in dataset.windows], [0, 10, 20, 30])
        self.assertIsNone(dataset.frame_scene_store)
        self.assertFalse(init.call_args.kwargs["skip_static_scene"])
        self.assertTrue(
            init.call_args.kwargs["mask_scene_for_nonzero_window_start"]
        )

    def test_scene_must_match_sliced_motion_raw_frame(self):
        store = self.store()
        with self.assertRaisesRegex(ValueError, "first raw frame"):
            store.attach({"length": 120, "meta": {"raw_frame_ids": torch.tensor([100])}}, 0, 10)
        store.attach({"length": 120, "meta": {"raw_frame_ids": torch.tensor([110])}}, 0, 10)

    def test_incomplete_delivery_is_rejected(self):
        (self.root / "COMPLETE.json").write_text(json.dumps({"status": "RUNNING"}))
        with self.assertRaisesRegex(ValueError, "not passed delivery"):
            _scene_index(str(self.root), "hoi4d")

    def test_corruption_does_not_fall_back_or_return_none(self):
        store = self.store()
        with h5py.File(self.root / "scene.h5", "r+") as f:
            f["depth_m"][1] = 0
        with self.assertRaisesRegex(RuntimeError, "no static fallback"):
            store.attach({"length": 1}, 0, 10)

    def test_missing_cache_and_uncached_starts_are_not_sampled(self):
        store = self.store()
        self.assertEqual(store.rejection(0, 1), "uncached_start")
        store.bound[0] = (None, 0)
        self.assertEqual(store.filter_windows([SlidingWindow(0, 0, 120, 120)], "missing"), [])

    def test_skip_obsolete_scene_does_not_remove_intrinsics(self):
        path = self.root / "source.h5"
        with h5py.File(path, "w") as f:
            f["first_img"] = np.zeros((4, 6, 3), np.uint8)
            f["xyzmap"] = np.zeros((4, 6, 3), np.float32)
            f["K_fullimg"] = np.eye(3)
            f["K_depth"] = np.eye(3)
        sample = load_h5(path, skip_scene=True)
        self.assertEqual(set(sample), {"K_fullimg", "camera_image_hw"})
        torch.testing.assert_close(sample["camera_image_hw"], torch.tensor([4., 6.]))
        self.assertIn("xyzmap", load_h5(path))

    def test_config_routes_and_training_settings_unchanged(self):
        root = Path(__file__).resolve().parents[2]
        with initialize_config_dir(version_base="1.3", config_dir=str(root / "conf")):
            base = maybe_merge_local_config(compose(config_name="config"))
        for old, new in [
            ("0905_xperience_no_show3d_env_scene_step_lr", "0906_xperience_no_show3d_sliding10_frame_scene"),
            ("0903_add_hot3d_raw_refit_sliding10_env_scene", "0906_no_xp_sliding10_frame_scene"),
        ]:
            original = maybe_merge_experiment_config(base, old)
            cfg = maybe_merge_experiment_config(base, new)
            actual = OmegaConf.to_container(cfg, resolve=True)
            actual["data"]["sliding_scene"] = None
            if new == "0906_xperience_no_show3d_sliding10_frame_scene":
                self.assertEqual(actual["train"]["batch_size"], 16)
                actual["train"]["batch_size"] = original.train.batch_size
            self.assertEqual(actual, OmegaConf.to_container(original, resolve=True))
            for source in resolve_train_sources(cfg):
                self.assertIsNotNone(resolve_frame_scene_config(cfg.data.sliding_scene, source.name))
            for source in resolve_val_sources(cfg):
                self.assertIsNone(resolve_frame_scene_config(cfg.data.sliding_scene, source.name, training=False))
            self.assertIsNone(resolve_frame_scene_config(None, "anything"))
            with self.assertRaisesRegex(ValueError, "No sliding-scene route"):
                resolve_frame_scene_config(cfg.data.sliding_scene, "unregistered")


if __name__ == "__main__":
    unittest.main()
