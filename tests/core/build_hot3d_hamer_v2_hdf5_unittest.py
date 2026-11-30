from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from script.build_hot3d_hamer_v2_hdf5 import MANIFEST_NAME, build


def write_h5(path: Path, *, sequence_id: int, length: int = 3) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    old = np.full((length, 2, 1024), float(sequence_id + 1), dtype=np.float32)
    mask = np.ones((length, 2), dtype=bool)
    mask[0, 0] = False
    old[~mask] = 0.0
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs["length"] = length
        h5_file.attrs["join_key"] = f"hot3dclip_{sequence_id}"
        h5_file.create_dataset("f_imgseq", data=old)
        h5_file.create_dataset("sentinel", data=np.arange(length, dtype=np.int32))
        mask_group = h5_file.create_group("mask")
        mask_group.create_dataset("has_f_imgseq_mask", data=mask)
    return old


class BuildHot3dHamerV2Test(unittest.TestCase):
    def test_build_replaces_features_and_keeps_explicit_exception(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            v5_root = root / "v5" / "hot3d"
            hamer_root = root / "hamer"
            output_root = root / "v5_hamer_v2" / "hot3d"

            old0 = write_h5(v5_root / "train" / "seq_0.h5", sequence_id=0)
            old1 = write_h5(v5_root / "train" / "seq_1.h5", sequence_id=1)
            new0 = np.full((3, 2, 1024), 7.0, dtype=np.float32)
            new0[1, 1] = 0.0
            (hamer_root / "train" / "bbx").mkdir(parents=True)
            torch.save({"f_imgseq": torch.from_numpy(new0)}, hamer_root / "train" / "bbx" / "0.pt")
            (hamer_root / "train" / "bbx" / "1.pt").touch()

            args = argparse.Namespace(
                v5_root=v5_root,
                hamer_root=hamer_root,
                output_root=output_root,
                splits=["train"],
                keep_old_sequence_id=["1"],
                apply=True,
            )
            build(args)

            self.assertTrue(output_root.is_dir())
            self.assertFalse(output_root.with_name("hot3d.building").exists())
            with h5py.File(output_root / "train" / "seq_0.h5", "r") as h5_file:
                actual0 = np.asarray(h5_file["f_imgseq"])
                self.assertTrue(np.all(actual0[0, 0] == 0.0))
                self.assertTrue(np.all(actual0[0, 1] == 7.0))
                self.assertFalse(bool(h5_file["mask/has_f_imgseq_mask"][1, 1]))
                np.testing.assert_array_equal(h5_file["sentinel"], np.arange(3, dtype=np.int32))
            with h5py.File(output_root / "train" / "seq_1.h5", "r") as h5_file:
                np.testing.assert_array_equal(h5_file["f_imgseq"], old1)
            with h5py.File(v5_root / "train" / "seq_0.h5", "r") as h5_file:
                np.testing.assert_array_equal(h5_file["f_imgseq"], old0)

            manifest = json.loads((output_root / MANIFEST_NAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest["status_counts"], {"kept_old": 1, "replaced": 1})
            self.assertEqual(manifest["keep_old_sequence_ids"], [1])
            self.assertEqual(manifest["total_newly_invalid_slots"], 1)
            output_paths = {row["key"]: row["output_h5"] for row in manifest["results"]}
            self.assertEqual(output_paths["train/0"], str(output_root / "train" / "seq_0.h5"))

    def test_dry_run_rejects_empty_non_exception_feature(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            v5_root = root / "v5" / "hot3d"
            hamer_root = root / "hamer"
            write_h5(v5_root / "test" / "seq_2.h5", sequence_id=2)
            pt = hamer_root / "test" / "bbx" / "2.pt"
            pt.parent.mkdir(parents=True)
            pt.touch()
            args = argparse.Namespace(
                v5_root=v5_root,
                hamer_root=hamer_root,
                output_root=root / "output",
                splits=["test"],
                keep_old_sequence_id=[],
                apply=False,
            )
            with self.assertRaisesRegex(RuntimeError, "Inventory validation failed"):
                build(args)


if __name__ == "__main__":
    unittest.main()
