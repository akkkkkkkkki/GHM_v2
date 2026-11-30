from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from script.materialize_120h5_reconstruction import (
    _window_starts,
    discover_source_files,
    process_source_file,
)


class Materialize120H5Test(unittest.TestCase):
    @staticmethod
    def _write_source(path: Path) -> None:
        path.parent.mkdir(parents=True)
        with h5py.File(path, "w") as h5_file:
            h5_file.attrs.update(
                {
                    "caption": "A caption kept for every local window.",
                    "dataset_id": "show3d",
                    "has_text": True,
                    "join_key": "show3d_0",
                    "length": 5,
                }
            )
            h5_file.create_dataset(
                "joints_3d_c",
                data=np.arange(30, dtype=np.float32).reshape(5, 2, 3),
            )
            h5_file.create_dataset(
                "image_paths",
                data=np.asarray(
                    [f"/images/frame_{index:03d}.png" for index in range(5)],
                    dtype=h5py.string_dtype(encoding="utf-8"),
                ),
            )
            # Its first dimension deliberately equals source_length; it must
            # still be treated as a static scene image rather than time-major.
            h5_file.create_dataset(
                "first_img",
                data=np.ones((5, 4, 3), dtype=np.uint8),
            )
            h5_file.create_dataset(
                "xyzmap",
                data=np.ones((3, 4, 3), dtype=np.float32),
            )
            h5_file.create_dataset(
                "text_embeds",
                data=np.ones((1, 2, 3), dtype=np.float32),
            )
            mask = h5_file.create_group("mask")
            mask.attrs["has_text"] = True
            condition = h5_file.create_group("condition_mask")
            condition.create_dataset(
                "has_scene_mask",
                data=np.ones(5, dtype=np.bool_),
            )
            meta = h5_file.create_group("meta")
            meta.attrs["dataset_id"] = "show3d"

    def test_egodex_style_tail_window(self) -> None:
        self.assertEqual(_window_starts(300, 120, 120), [0, 120, 180])

    def test_direct_dataset_root_can_materialize_text_windows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            source_root = temporary / "show3d_source"
            source_path = source_root / "train" / "seq_0.h5"
            output_root = temporary / "output"
            self._write_source(source_path)

            self.assertEqual(
                discover_source_files([source_root], "train"),
                [(source_path, source_root)],
            )
            results = process_source_file(
                source_path,
                source_root,
                output_root,
                split="train",
                window_size=3,
                stride=3,
                compression=None,
                overwrite=False,
                dry_run=False,
                write_zero_text_embed=False,
                keep_text=True,
                output_dataset_name="show3d",
            )

            self.assertEqual(len(results), 2)
            output_path = Path(results[0].output_path)
            self.assertEqual(output_path.parent, output_root / "show3d" / "train")
            with h5py.File(output_path, "r") as h5_file:
                self.assertEqual(h5_file.attrs["caption"], "A caption kept for every local window.")
                self.assertTrue(h5_file.attrs["has_text"])
                self.assertEqual(h5_file.attrs["train_task"], "text")
                self.assertEqual(h5_file.attrs["join_key"], "show3d_0__w0000_s000000_e000003")
                self.assertEqual(h5_file["joints_3d_c"].shape, (3, 2, 3))
                self.assertEqual(
                    h5_file["image_paths"].asstr()[...].tolist(),
                    [
                        "/images/frame_000.png",
                        "/images/frame_001.png",
                        "/images/frame_002.png",
                    ],
                )
                self.assertEqual(h5_file["condition_mask/has_scene_mask"].shape, (3,))
                self.assertEqual(h5_file["first_img"].shape, (5, 4, 3))
                self.assertEqual(h5_file["text_embeds"].shape, (1, 2, 3))
                self.assertEqual(h5_file["meta"].attrs["train_task"], "text")


if __name__ == "__main__":
    unittest.main()
