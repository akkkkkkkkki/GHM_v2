from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from script.build_hot3d_hamer_v3_hdf5 import MANIFEST_NAME, build


def write_h5(path: Path, *, sequence_id: int, length: int = 3) -> dict[str, np.ndarray]:
    path.parent.mkdir(parents=True, exist_ok=True)
    old_bbox = np.full((length, 2, 3), float(sequence_id + 10), dtype=np.float32)
    old_features = np.full((length, 2, 1024), float(sequence_id + 1), dtype=np.float32)
    hand_valid_mask = np.ones((length, 2), dtype=bool)
    hand_valid_mask[2, 0] = False
    feature_mask = np.ones((length, 2), dtype=bool)
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs["length"] = length
        h5_file.attrs["join_key"] = f"hot3dclip_{sequence_id}"
        h5_file.create_dataset("bbx_xys", data=old_bbox)
        h5_file.create_dataset("f_imgseq", data=old_features)
        h5_file.create_dataset("sentinel", data=np.arange(length, dtype=np.int32))
        mask_group = h5_file.create_group("mask")
        mask_group.create_dataset("hand_valid_mask", data=hand_valid_mask)
        mask_group.create_dataset("has_f_imgseq_mask", data=feature_mask)
    return {
        "bbox": old_bbox,
        "features": old_features,
        "hand_valid_mask": hand_valid_mask,
        "feature_mask": feature_mask,
    }


def write_bbox_package(path: Path, *, sequence_id: int, bbox: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "name": str(sequence_id),
            "length": int(bbox.shape[0]),
            "bbx_xys": torch.from_numpy(bbox),
        },
        path,
    )


def make_args(
    *,
    v2_root: Path,
    bbox_root: Path,
    output_root: Path,
    apply: bool,
    excluded: list[str] | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        v2_root=v2_root,
        bbox_root=bbox_root,
        output_root=output_root,
        splits=["train"],
        exclude_sequence_id=excluded or [],
        apply=apply,
    )


class BuildHot3dHamerV3Test(unittest.TestCase):
    def test_build_replaces_bbox_tightens_masks_and_excludes_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            v2_root = root / "v2" / "hot3d"
            bbox_root = root / "input"
            output_root = root / "v3" / "hot3d"

            old0 = write_h5(v2_root / "train" / "seq_0.h5", sequence_id=0)
            old1 = write_h5(v2_root / "train" / "seq_1.h5", sequence_id=1)
            new_bbox = np.array(
                [
                    [[10.0, 20.0, 30.0], [11.0, 21.0, 31.0]],
                    [[12.0, 22.0, 32.0], [0.0, 0.0, 0.0]],
                    [[14.0, 24.0, 34.0], [15.0, 25.0, 35.0]],
                ],
                dtype=np.float32,
            )
            write_bbox_package(bbox_root / "train" / "0.pt", sequence_id=0, bbox=new_bbox)

            build(
                make_args(
                    v2_root=v2_root,
                    bbox_root=bbox_root,
                    output_root=output_root,
                    excluded=["1"],
                    apply=True,
                )
            )

            output_h5 = output_root / "train" / "seq_0.h5"
            self.assertTrue(output_h5.is_file())
            self.assertFalse((output_root / "train" / "seq_1.h5").exists())
            self.assertFalse(output_root.with_name("hot3d.building").exists())
            with h5py.File(output_h5, "r") as h5_file:
                np.testing.assert_array_equal(h5_file["bbx_xys"], new_bbox)
                expected_bbox_mask = new_bbox[..., 2] > 0
                np.testing.assert_array_equal(
                    h5_file["mask/has_bbx_mask"], expected_bbox_mask
                )
                expected_feature_mask = expected_bbox_mask & old0["hand_valid_mask"]
                np.testing.assert_array_equal(
                    h5_file["mask/has_f_imgseq_mask"], expected_feature_mask
                )
                actual_features = np.asarray(h5_file["f_imgseq"])
                self.assertTrue(np.all(actual_features[1, 1] == 0.0))
                self.assertTrue(np.all(actual_features[2, 0] == 0.0))
                self.assertTrue(np.all(actual_features[0, 0] == old0["features"][0, 0]))
                np.testing.assert_array_equal(h5_file["sentinel"], np.arange(3))

            with h5py.File(v2_root / "train" / "seq_0.h5", "r") as h5_file:
                np.testing.assert_array_equal(h5_file["bbx_xys"], old0["bbox"])
                np.testing.assert_array_equal(h5_file["f_imgseq"], old0["features"])
                self.assertNotIn("has_bbx_mask", h5_file["mask"])
            with h5py.File(v2_root / "train" / "seq_1.h5", "r") as h5_file:
                np.testing.assert_array_equal(h5_file["bbx_xys"], old1["bbox"])

            manifest = json.loads((output_root / MANIFEST_NAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest["excluded_sequence_ids"], [1])
            self.assertEqual(manifest["source_file_count"], 2)
            self.assertEqual(manifest["published_file_count"], 1)
            self.assertEqual(manifest["split_counts"], {"train": 1})
            self.assertEqual(manifest["total_newly_invalid_feature_slots"], 2)
            self.assertEqual(manifest["results"][0]["output_h5"], str(output_h5))

    def test_dry_run_rejects_missing_bbox_package(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            v2_root = root / "v2" / "hot3d"
            write_h5(v2_root / "train" / "seq_2.h5", sequence_id=2)
            args = make_args(
                v2_root=v2_root,
                bbox_root=root / "input",
                output_root=root / "output",
                apply=False,
            )
            with self.assertRaisesRegex(RuntimeError, "Inventory validation failed"):
                build(args)

    def test_dry_run_rejects_nonfinite_bbox(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            v2_root = root / "v2" / "hot3d"
            bbox_root = root / "input"
            write_h5(v2_root / "train" / "seq_3.h5", sequence_id=3)
            bbox = np.ones((3, 2, 3), dtype=np.float32)
            bbox[0, 0, 0] = np.nan
            write_bbox_package(bbox_root / "train" / "3.pt", sequence_id=3, bbox=bbox)
            args = make_args(
                v2_root=v2_root,
                bbox_root=bbox_root,
                output_root=root / "output",
                apply=False,
            )
            with self.assertRaisesRegex(RuntimeError, "Inventory validation failed"):
                build(args)


if __name__ == "__main__":
    unittest.main()
