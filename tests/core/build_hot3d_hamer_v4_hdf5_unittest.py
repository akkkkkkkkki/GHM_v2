from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.build_hot3d_hamer_v4_hdf5 import MANIFEST_NAME, build


def make_kp2d(length: int) -> np.ndarray:
    kp2d = np.zeros((length, 2, 21, 2), dtype=np.float32)
    for frame_idx in range(length):
        for hand_idx in range(2):
            x0 = 10.0 + frame_idx + hand_idx
            y0 = 20.0 + frame_idx + hand_idx
            kp2d[frame_idx, hand_idx, :, 0] = np.linspace(x0, x0 + 20.0, 21)
            kp2d[frame_idx, hand_idx, :, 1] = np.linspace(y0, y0 + 30.0, 21)
    return kp2d


def write_v3(path: Path, *, length: int = 3) -> dict[str, np.ndarray]:
    path.parent.mkdir(parents=True, exist_ok=True)
    bbox = np.full((length, 2, 3), 30.0, dtype=np.float32)
    bbox[..., 0] = 20.0
    bbox[..., 1] = 35.0
    bbox_mask = np.ones((length, 2), dtype=bool)
    features = np.arange(length * 2 * 1024, dtype=np.float32).reshape(length, 2, 1024)
    feature_mask = np.ones((length, 2), dtype=bool)
    feature_mask[1, 1] = False
    features[~feature_mask] = 0.0
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs["length"] = length
        h5_file.create_dataset("bbx_xys", data=bbox)
        h5_file.create_dataset("f_imgseq", data=features)
        h5_file.create_dataset("sentinel", data=np.arange(length, dtype=np.int32))
        mask = h5_file.create_group("mask")
        mask.create_dataset("has_bbx_mask", data=bbox_mask)
        mask.create_dataset("has_f_imgseq_mask", data=feature_mask)
    return {
        "bbox": bbox,
        "bbox_mask": bbox_mask,
        "features": features,
        "feature_mask": feature_mask,
    }


def write_gt(path: Path, *, length: int = 3, wrong_scale: bool = False) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    kp2d = make_kp2d(length)
    lo = kp2d.min(axis=-2)
    hi = kp2d.max(axis=-2)
    tight = np.maximum(hi[..., 0] - lo[..., 0], hi[..., 1] - lo[..., 1])
    bbox = np.stack(
        [
            (lo[..., 0] + hi[..., 0]) * 0.5,
            (lo[..., 1] + hi[..., 1]) * 0.5,
            tight * (1.25 if wrong_scale else 1.5),
        ],
        axis=-1,
    ).astype(np.float32)
    bbox[1, 1] = 0.0
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs["length"] = length
        h5_file.create_dataset("bbx_xys", data=bbox)
        h5_file.create_dataset("kp2d", data=kp2d)
    return bbox


def make_args(
    *,
    v3_root: Path,
    gt_root: Path,
    output_root: Path,
    apply: bool,
) -> argparse.Namespace:
    return argparse.Namespace(
        v3_root=v3_root,
        gt_root=gt_root,
        output_root=output_root,
        splits=["train"],
        workers=1,
        apply=apply,
    )


class BuildHot3dHamerV4Test(unittest.TestCase):
    def test_build_replaces_only_bbox_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            v3_root = root / "v3" / "hot3d"
            gt_root = root / "v5" / "hot3d"
            output_root = root / "v4" / "hot3d"
            old = write_v3(v3_root / "train" / "seq_7.h5")
            gt_bbox = write_gt(gt_root / "train" / "seq_7.h5")

            build(
                make_args(
                    v3_root=v3_root,
                    gt_root=gt_root,
                    output_root=output_root,
                    apply=True,
                )
            )

            output_h5 = output_root / "train" / "seq_7.h5"
            self.assertTrue(output_h5.is_file())
            with h5py.File(output_h5, "r") as h5_file:
                np.testing.assert_array_equal(h5_file["bbx_xys"], gt_bbox)
                np.testing.assert_array_equal(
                    h5_file["mask/has_bbx_mask"], gt_bbox[..., 2] > 0
                )
                np.testing.assert_array_equal(h5_file["f_imgseq"], old["features"])
                np.testing.assert_array_equal(
                    h5_file["mask/has_f_imgseq_mask"], old["feature_mask"]
                )
                np.testing.assert_array_equal(h5_file["sentinel"], np.arange(3))
                self.assertEqual(h5_file.attrs["hot3d_hamer_variant"], "v4")
                self.assertEqual(
                    h5_file.attrs["bbox_definition"], "GT MANO-21 tight square * 1.5"
                )

            with h5py.File(v3_root / "train" / "seq_7.h5", "r") as h5_file:
                np.testing.assert_array_equal(h5_file["bbx_xys"], old["bbox"])
                np.testing.assert_array_equal(h5_file["f_imgseq"], old["features"])

            manifest = json.loads((output_root / MANIFEST_NAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest["source_file_count"], 1)
            self.assertEqual(manifest["published_file_count"], 1)
            self.assertEqual(manifest["bbox_definition"], "GT MANO-21 tight square * 1.5")
            self.assertEqual(manifest["total_newly_invalid_bbox_slots"], 1)

    def test_dry_run_rejects_missing_gt_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            v3_root = root / "v3" / "hot3d"
            gt_root = root / "v5" / "hot3d"
            (gt_root / "train").mkdir(parents=True)
            write_v3(v3_root / "train" / "seq_8.h5")
            with self.assertRaisesRegex(RuntimeError, "Inventory validation failed"):
                build(
                    make_args(
                        v3_root=v3_root,
                        gt_root=gt_root,
                        output_root=root / "v4" / "hot3d",
                        apply=False,
                    )
                )

    def test_build_rejects_bbox_that_is_not_tight_times_15(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            v3_root = root / "v3" / "hot3d"
            gt_root = root / "v5" / "hot3d"
            write_v3(v3_root / "train" / "seq_9.h5")
            write_gt(gt_root / "train" / "seq_9.h5", wrong_scale=True)
            with self.assertRaisesRegex(ValueError, "not GT-tight \* 1.5"):
                build(
                    make_args(
                        v3_root=v3_root,
                        gt_root=gt_root,
                        output_root=root / "v4" / "hot3d",
                        apply=True,
                    )
                )


if __name__ == "__main__":
    unittest.main()
