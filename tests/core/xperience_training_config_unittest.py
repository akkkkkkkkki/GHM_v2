from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import h5py
from hydra import compose, initialize_config_dir

from dataset.hand_dataset import HandDataset
from script.config_utils import (
    maybe_merge_experiment_config,
    maybe_merge_local_config,
)
from script.train_minimal import resolve_train_sources


class XperienceTrainingConfigTest(unittest.TestCase):
    def test_experiment_appends_one_filtered_yolo_source(self) -> None:
        root = Path(__file__).resolve().parents[2]
        with initialize_config_dir(
            version_base="1.3",
            config_dir=str(root / "conf"),
        ):
            cfg = compose(config_name="config")
        cfg = maybe_merge_local_config(cfg)
        cfg = maybe_merge_experiment_config(
            cfg,
            "0903_add_hot3d_raw_refit_sliding10_xperience",
        )
        sources = resolve_train_sources(cfg)

        self.assertEqual(len(sources), 17)
        source = sources[-1]
        self.assertEqual(source.name, "text120_ego_xperience")
        self.assertEqual(source.min_frames, 60)
        self.assertEqual(source.max_frames, 120)
        self.assertFalse(source.force_no_text)
        self.assertEqual(source.sliding_window["window_size"], 120)
        self.assertEqual(source.sliding_window["stride"], 10)
        self.assertTrue(source.sliding_window["include_short"])
        self.assertEqual(len(source.visual_condition["choices"]), 1)
        self.assertEqual(source.visual_condition["choices"][0]["name"], "yolo")
        self.assertEqual(source.visual_condition["choices"][0]["probability"], 1.0)

    def test_no_show3d_experiment_keeps_xperience_and_removes_both_routes(self) -> None:
        root = Path(__file__).resolve().parents[2]
        with initialize_config_dir(
            version_base="1.3",
            config_dir=str(root / "conf"),
        ):
            cfg = compose(config_name="config")
        cfg = maybe_merge_local_config(cfg)
        cfg = maybe_merge_experiment_config(
            cfg,
            "0904_add_hot3d_raw_refit_sliding10_xperience_no_show3d",
        )
        sources = resolve_train_sources(cfg)
        names = [source.name for source in sources]

        self.assertEqual(len(sources), 15)
        self.assertNotIn("text120_ego_show3d", names)
        self.assertNotIn("recon120_ego_show3d", names)
        self.assertEqual(names[-1], "text120_ego_xperience")
        self.assertEqual(
            list(cfg.model.pipeline.args.go_c0_rollout_modes),
            ["regression"],
        )
        self.assertTrue(
            cfg.model.pipeline.args.transl_c0_diffusion_timestep_weight.enabled
        )
        self.assertAlmostEqual(
            float(cfg.model.pipeline.args.weights.simple),
            1.0 / 12.0,
            places=9,
        )
        self.assertAlmostEqual(
            float(cfg.model.pipeline.args.weights.transl_c0),
            0.25,
            places=9,
        )
        self.assertEqual(
            {source.name: source.epoch_sample_rate for source in sources}
            ["text120_ego_egodex"],
            0.37,
        )
        for source in sources:
            self.assertEqual(source.sliding_window["window_size"], 120)
            self.assertEqual(source.sliding_window["stride"], 10)
            self.assertTrue(source.sliding_window["include_short"])

    def test_jacobian_balanced_experiment_has_measured_loss_scale(self) -> None:
        root = Path(__file__).resolve().parents[2]
        with initialize_config_dir(
            version_base="1.3",
            config_dir=str(root / "conf"),
        ):
            cfg = compose(config_name="config")
        cfg = maybe_merge_local_config(cfg)
        cfg = maybe_merge_experiment_config(
            cfg,
            "0904_add_hot3d_raw_refit_sliding10_xperience_no_show3d_jacobian_balanced",
        )
        sources = resolve_train_sources(cfg)
        weights = cfg.model.pipeline.args.weights
        timestep_weight = (
            cfg.model.pipeline.args.transl_c0_diffusion_timestep_weight
        )

        self.assertEqual(len(sources), 15)
        self.assertFalse(any("show3d" in source.name for source in sources))
        self.assertEqual(sources[-1].name, "text120_ego_xperience")
        self.assertEqual(
            list(cfg.model.pipeline.args.go_c0_rollout_modes),
            ["regression"],
        )
        self.assertTrue(timestep_weight.enabled)
        self.assertEqual(float(timestep_weight.min_weight), 0.1)
        self.assertEqual(float(timestep_weight.power), 2.0)
        self.assertAlmostEqual(float(weights.simple), 1.0 / 12.0, places=9)
        self.assertAlmostEqual(float(weights.cr_j3d), 100.0 / 12.0, places=9)
        self.assertAlmostEqual(float(weights.j2d), 0.0125, places=9)
        self.assertAlmostEqual(float(weights.verts2d), 0.0125, places=9)
        self.assertAlmostEqual(float(weights.transl_c0), 0.25, places=9)

    def test_manifest_filter_drops_short_files_without_deleting_them(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "main" / "train"
            data_dir.mkdir(parents=True)
            rows = []
            for seq_idx, length in enumerate((59, 60, 121)):
                name = f"seq_{seq_idx:06d}.h5"
                with h5py.File(data_dir / name, "w") as h5_file:
                    h5_file.attrs["length"] = length
                rows.append(
                    {
                        "output_relpath": f"main/train/{name}",
                        "length": length,
                    }
                )
            manifest = root / "actions.jsonl"
            manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            dataset = HandDataset(
                data_dir=data_dir,
                mode="train",
                dataset_name="xperience",
                min_frames=60,
                sequence_length_manifest=manifest,
            )

            self.assertEqual(
                [path.name for path in dataset.files],
                ["seq_000001.h5", "seq_000002.h5"],
            )
            self.assertEqual(dataset._cached_sequence_lengths, [60, 121])
            self.assertTrue((data_dir / "seq_000000.h5").is_file())


if __name__ == "__main__":
    unittest.main()
