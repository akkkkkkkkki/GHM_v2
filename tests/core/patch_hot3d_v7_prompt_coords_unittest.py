from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.patch_hot3d_v7_prompt_coords import (
    PATCH_SCHEMA,
    patch_file,
    rewrite_coord_text,
    rewrite_options,
)


class RewriteHot3DCoordsTest(unittest.TestCase):
    def test_rotates_valid_coord(self) -> None:
        text, stats = rewrite_coord_text("object<0.7249,0.2552>", 4)
        self.assertEqual(text, "object<0.7448,0.7249>")
        self.assertEqual(stats.coords_kept, 1)
        self.assertEqual(stats.coords_dropped, 0)

    def test_drops_out_of_frame_coord(self) -> None:
        text, stats = rewrite_coord_text("keyboard<1.0880,0.3445>", 4)
        self.assertEqual(text, "keyboard")
        self.assertEqual(stats.coords_dropped, 1)

    def test_uses_existing_coordless_partner(self) -> None:
        texts, states, groups, stats = rewrite_options(
            ["keyboard<1.0880,0.3445>", "keyboard"],
            ["with_coord", "without_coord"],
            [7, 7],
            precision=4,
        )
        self.assertEqual(texts, ["keyboard"])
        self.assertEqual(states, ["without_coord"])
        self.assertEqual(groups, [7])
        self.assertEqual(stats.options_dropped, 1)

    def test_patch_file_removes_stale_embed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.h5"
            target = root / "target.h5"
            with h5py.File(source, "w") as h5_file:
                string_dtype = h5py.string_dtype("utf-8")
                h5_file.create_dataset(
                    "text_options",
                    data=np.asarray(["object<0.2,0.3>", "object"], dtype=object),
                    dtype=string_dtype,
                )
                h5_file.create_dataset(
                    "text_option_coord_state",
                    data=np.asarray(["with_coord", "without_coord"], dtype=object),
                    dtype=string_dtype,
                )
                h5_file.create_dataset("text_option_group_id", data=np.asarray([0, 0]))
                h5_file.create_dataset("text_embeds", data=np.zeros((2, 77, 4), dtype=np.float32))

            stats, _ = patch_file(
                source, target, precision=4, clone_mode="copy", require_reflink=False
            )
            self.assertEqual(stats.coords_kept, 1)
            with h5py.File(target, "r") as h5_file:
                self.assertNotIn("text_embeds", h5_file)
                self.assertTrue(bool(h5_file.attrs["text_embeds_stale"]))
                self.assertEqual(h5_file.attrs["hot3d_prompt_coord_patch_schema"], PATCH_SCHEMA)
                self.assertEqual(
                    h5_file["text_options"][0].decode("utf-8"),
                    "object<0.7000,0.2000>",
                )

            second_target = root / "second_target.h5"
            second_stats, _ = patch_file(
                target,
                second_target,
                precision=4,
                clone_mode="copy",
                require_reflink=False,
            )
            self.assertEqual(second_stats.options_changed, 0)
            with h5py.File(second_target, "r") as h5_file:
                self.assertEqual(
                    h5_file["text_options"][0].decode("utf-8"),
                    "object<0.7000,0.2000>",
                )


if __name__ == "__main__":
    unittest.main()
