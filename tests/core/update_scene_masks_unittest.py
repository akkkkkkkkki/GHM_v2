from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from script.update_scene_masks import enable_scene_mask, inspect_scene_mask


class UpdateSceneMasksTest(unittest.TestCase):
    @staticmethod
    def _write_package(path: Path, *, valid_xyz: bool, enabled: bool = False) -> None:
        with h5py.File(path, "w") as h5_file:
            h5_file.attrs["dataset_id"] = "egodex"
            h5_file.attrs["length"] = 2
            h5_file.create_dataset(
                "first_img", data=np.ones((4, 5, 3), dtype=np.uint8)
            )
            xyzmap = np.zeros((3, 4, 3), dtype=np.float32)
            if valid_xyz:
                xyzmap[..., 2] = 1.0
            h5_file.create_dataset("xyzmap", data=xyzmap)
            condition = h5_file.create_group("condition_mask")
            condition.create_dataset(
                "has_scene_mask",
                data=np.full(2, enabled, dtype=np.bool_),
            )

    def test_valid_content_is_enabled_in_stored_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "seq_0.h5"
            self._write_package(path, valid_xyz=True)

            self.assertEqual(inspect_scene_mask(path).status, "would_enable")
            self.assertEqual(enable_scene_mask(path).status, "enabled")
            self.assertEqual(inspect_scene_mask(path).status, "already_true")
            with h5py.File(path, "r") as h5_file:
                self.assertTrue(
                    np.asarray(
                        h5_file["condition_mask/has_scene_mask"],
                        dtype=np.bool_,
                    ).all()
                )

    def test_invalid_xyz_is_left_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "seq_0.h5"
            self._write_package(path, valid_xyz=False)

            result = inspect_scene_mask(path)

            self.assertEqual(result.status, "invalid_content")
            with h5py.File(path, "r") as h5_file:
                self.assertFalse(
                    np.asarray(
                        h5_file["condition_mask/has_scene_mask"],
                        dtype=np.bool_,
                    ).any()
                )


if __name__ == "__main__":
    unittest.main()
