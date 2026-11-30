from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from dataset.batching import collate_padded_sequences
from dataset.show3d import SCHEMA_VERSION
from script.attach_show3d_da3 import (
    AlignmentRecord,
    DA3AttachmentError,
    PackagePair,
    align_pair,
    attach_pair_atomic,
    build_manifest,
    discover_pairs,
)


def _first_img_sha256(image: np.ndarray) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def _write_package(path: Path, split: str, seq_idx: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    joints = np.zeros((1, 2, 21, 3), dtype=np.float32)
    valid = np.zeros((1, 2, 21), dtype=np.bool_)
    points = (
        (-0.02, -0.02, 1.0),
        (0.00, -0.02, 1.0),
        (0.02, -0.02, 1.0),
        (-0.02, 0.00, 1.0),
        (0.00, 0.00, 1.0),
        (0.02, 0.00, 1.0),
    )
    joints[0, 0, : len(points)] = np.asarray(points, dtype=np.float32)
    valid[0, 0, : len(points)] = True
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs.update(
            {
                "dataset_schema_version": SCHEMA_VERSION,
                "complete": True,
                "first_frame_adjusted": True,
                "split": split,
                "seq_idx": seq_idx,
                "first_img_sha256": _first_img_sha256(image),
            }
        )
        h5_file.create_dataset("first_img", data=image)
        h5_file.create_dataset(
            "K_fullimg",
            data=np.asarray(
                [[100.0, 0.0, 4.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            ),
        )
        h5_file.create_dataset("joints_3d_c", data=joints)
        mask = h5_file.create_group("mask")
        mask.create_dataset("joint_valid_mask", data=valid)
        condition = h5_file.create_group("condition_mask")
        condition.create_dataset(
            "has_scene_mask",
            data=np.zeros(1, dtype=np.bool_),
        )


class AttachShow3DDA3Test(unittest.TestCase):
    def test_manifest_marks_scale_and_error_warnings(self) -> None:
        record = AlignmentRecord(
            split="train",
            seq_idx=9,
            h5_path="/h5/train/seq_9.h5",
            depth_path="/da3/train/seq_9.npy",
            status="aligned",
            depth_sha256="d" * 64,
            first_img_sha256="f" * 64,
            rgb_height=8,
            rgb_width=8,
            depth_height=4,
            depth_width=4,
            scale_x=0.5,
            scale_y=0.5,
            alignment_scale=4.0,
            num_valid_joints=4,
            mean_error_mm=130.0,
            median_error_mm=120.0,
        )
        manifest = build_manifest(
            [record],
            h5_root=Path("/h5"),
            da3_root=Path("/da3"),
            write=False,
        )
        self.assertEqual(manifest["warning_packages"], 1)
        self.assertEqual(
            manifest["records"][0]["warnings"],
            ["scale_high", "median_error_high", "few_joints"],
        )

    def test_k_depth_is_stacked_by_sequence_collate(self) -> None:
        K_depth = torch.eye(3, dtype=torch.float32)
        sample = {
            "length": 1,
            "mode": "3d_hp",
            "K_depth": K_depth,
            "mask": {},
            "condition_mask": {},
        }
        batch = collate_padded_sequences([sample])
        self.assertEqual(tuple(batch["K_depth"].shape), (1, 3, 3))
        torch.testing.assert_close(batch["K_depth"][0], K_depth)

    def test_inventory_requires_exact_split_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            h5_root = root / "h5"
            da3_root = root / "da3"
            _write_package(h5_root / "train" / "seq_1.h5", "train", 1)
            (da3_root / "train").mkdir(parents=True)
            np.save(
                da3_root / "train" / "seq_2.npy",
                np.ones((4, 4), dtype=np.float32),
            )
            with self.assertRaisesRegex(
                DA3AttachmentError,
                "inventory mismatch",
            ):
                discover_pairs(h5_root, da3_root, ("train",))

    def test_alignment_and_atomic_attachment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            h5_path = root / "h5" / "train" / "seq_3.h5"
            depth_path = root / "da3" / "train" / "seq_3.npy"
            _write_package(h5_path, "train", 3)
            depth_path.parent.mkdir(parents=True)
            np.save(depth_path, np.full((4, 4), 2.0, dtype=np.float32))
            pair = PackagePair("train", 3, h5_path, depth_path)

            record, xyzmap, K_depth = align_pair(
                pair,
                min_valid_joints=5,
                outlier_threshold=0.3,
            )
            self.assertAlmostEqual(record.alignment_scale, 0.5, places=5)
            self.assertEqual(xyzmap.shape, (4, 4, 3))
            np.testing.assert_allclose(
                K_depth,
                [[50.0, 0.0, 2.0], [0.0, 50.0, 2.0], [0.0, 0.0, 1.0]],
            )

            status = attach_pair_atomic(
                pair,
                record,
                min_valid_joints=5,
                outlier_threshold=0.3,
                overwrite=False,
            )
            self.assertEqual(status, "written")
            with h5py.File(h5_path, "r") as h5_file:
                self.assertEqual(h5_file["xyzmap"].shape, (4, 4, 3))
                np.testing.assert_allclose(h5_file["xyzmap"][..., 2], 1.0)
                np.testing.assert_allclose(h5_file["K_depth"], K_depth)
                self.assertTrue(
                    np.asarray(
                        h5_file["condition_mask/has_scene_mask"]
                    ).all()
                )
                self.assertTrue(h5_file.attrs["contains_xyzmap"])
                self.assertEqual(
                    h5_file["depth_alignment_info"].attrs["depth_source"],
                    "da3",
                )

            status = attach_pair_atomic(
                pair,
                record,
                min_valid_joints=5,
                outlier_threshold=0.3,
                overwrite=False,
            )
            self.assertEqual(status, "skipped_valid")


if __name__ == "__main__":
    unittest.main()
