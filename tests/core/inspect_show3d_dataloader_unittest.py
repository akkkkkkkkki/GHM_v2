from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from script.inspect_show3d_dataloader import (
    flatten_field_summaries,
    dataset_index_cache_key,
    forced_visual_condition,
    load_raw_display_data,
    uniform_indices,
    unwrap_stringified_bytes,
)


class InspectShow3dDataloaderTest(unittest.TestCase):
    def test_unwrap_normal_h5_bytes(self) -> None:
        value, wrapped = unwrap_stringified_bytes(b"plain text")
        self.assertEqual(value, "plain text")
        self.assertFalse(wrapped)

    def test_unwrap_legacy_stringified_bytes(self) -> None:
        value, wrapped = unwrap_stringified_bytes(b"b'/tmp/video.mp4#frame=000012'")
        self.assertEqual(value, "/tmp/video.mp4#frame=000012")
        self.assertTrue(wrapped)

    def test_uniform_indices_cover_both_ends(self) -> None:
        self.assertEqual(uniform_indices(120, 4), [0, 40, 79, 119])
        self.assertEqual(uniform_indices(3, 8), [0, 1, 2])
        self.assertEqual(uniform_indices(3, -1), [0, 1, 2])

    def test_force_visual_condition_preserves_selected_choice(self) -> None:
        config = {
            "sampling": "per_sample",
            "choices": [
                {"name": "yolo", "type": "sidecar", "probability": 0.5},
                {"name": "gt_aug", "type": "sidecar", "probability": 0.5},
            ],
        }
        selected = forced_visual_condition(config, "gt_aug")
        self.assertEqual(len(selected["choices"]), 1)
        self.assertEqual(selected["choices"][0]["name"], "gt_aug")
        self.assertEqual(selected["choices"][0]["probability"], 1.0)
        self.assertEqual(len(config["choices"]), 2)

    def test_route_names_share_compatible_sidecar_index_key(self) -> None:
        visual_condition = {
            "sampling": "per_sample",
            "choices": [
                {
                    "name": "yolo",
                    "type": "sidecar",
                    "root": "/tmp/show3d-yolo",
                    "probability": 1.0,
                }
            ],
        }

        def source(name: str, force_no_text: bool) -> SimpleNamespace:
            return SimpleNamespace(
                name=name,
                data_dir=Path("/tmp/show3d-windows"),
                max_frames=120,
                force_no_text=force_no_text,
                sliding_window=None,
                external_imgseq_root=None,
                external_imgseq_mode="override",
                external_imgseq_required=True,
                visual_condition=visual_condition,
            )

        text_key = dataset_index_cache_key(source("text_show3d", False), "yolo")
        recon_key = dataset_index_cache_key(source("recon_show3d", True), "yolo")
        self.assertEqual(text_key, recon_key)

    def test_recursive_tensor_summary(self) -> None:
        rows = flatten_field_summaries(
            {
                "float": torch.tensor([0.0, 2.0]),
                "mask": torch.tensor([True, False, True]),
            },
            torch,
        )
        by_field = {row["field"]: row for row in rows}
        self.assertEqual(by_field["float"]["shape"], [2])
        self.assertEqual(by_field["float"]["finite_ratio"], 1.0)
        self.assertEqual(by_field["mask"]["true_count"], 2)

    def test_raw_display_loader_repairs_only_display_strings(self) -> None:
        import h5py

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "sample.h5"
            string_dtype = h5py.string_dtype(encoding="utf-8")
            with h5py.File(path, "w") as h5_file:
                h5_file.create_dataset(
                    "image_paths",
                    data=np.asarray(["b'/tmp/a.mp4#frame=000000'"], dtype=object),
                    dtype=string_dtype,
                )
                h5_file.create_dataset(
                    "text_options",
                    data=np.asarray(["b'caption'"], dtype=object),
                    dtype=string_dtype,
                )
                h5_file.create_dataset(
                    "text_option_coord_state",
                    data=np.asarray(["b'without_coord'"], dtype=object),
                    dtype=string_dtype,
                )
                h5_file.create_dataset(
                    "bbx_xys",
                    data=np.asarray([[[10.0, 20.0, 30.0], [0.0, 0.0, 0.0]]], dtype=np.float32),
                )
                mask = h5_file.create_group("mask")
                mask.create_dataset(
                    "has_bbx_mask",
                    data=np.asarray([[True, False]], dtype=bool),
                )

            raw = load_raw_display_data(path, h5py, np)
            self.assertEqual(raw.image_paths, ["/tmp/a.mp4#frame=000000"])
            self.assertEqual(raw.raw_text_options, ["caption"])
            self.assertEqual(raw.raw_coord_states, ["without_coord"])
            self.assertEqual(raw.wrapped_string_fields["image_paths"], 1)
            np.testing.assert_array_equal(
                raw.packaged_bbox_valid,
                np.asarray([[True, False]]),
            )


if __name__ == "__main__":
    unittest.main()
