from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.build_ego_v6_hdf5 import (
    SequenceSpec,
    canonical_bboxes,
    convert_one,
    validate_output,
)


class EgoV6BuilderTest(unittest.TestCase):
    def test_canonical_bbox_is_tight_square_then_exactly_1p5(self):
        kp2d = np.zeros((2, 2, 21, 2), dtype=np.float32)
        kp2d[0, 0, :, 0] = np.linspace(10.0, 50.0, 21)
        kp2d[0, 0, :, 1] = np.linspace(20.0, 40.0, 21)
        kp2d[0, 1, :, 0] = np.linspace(-5.0, 5.0, 21)
        kp2d[0, 1, :, 1] = np.linspace(100.0, 160.0, 21)
        hand_valid = np.array([[True, True], [True, False]])

        tight, expanded, valid = canonical_bboxes(kp2d, hand_valid)

        np.testing.assert_allclose(tight[0, 0], [30.0, 30.0, 40.0])
        np.testing.assert_allclose(tight[0, 1], [0.0, 130.0, 60.0])
        np.testing.assert_allclose(expanded[0, 0], [30.0, 30.0, 60.0])
        np.testing.assert_allclose(expanded[0, 1], [0.0, 130.0, 90.0])
        self.assertTrue(valid[0, 0])
        self.assertTrue(valid[0, 1])
        self.assertFalse(valid[1, 0])  # Degenerate all-zero joints.
        self.assertFalse(valid[1, 1])
        np.testing.assert_array_equal(expanded[1], 0.0)

    def test_conversion_strips_cached_frontend_and_embeds_paths(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source_path = root / "source.h5"
            output_path = root / "output.h5"
            frames = 3
            kp2d = np.zeros((frames, 2, 21, 2), dtype=np.float32)
            for frame_idx in range(frames):
                for hand_idx in range(2):
                    kp2d[frame_idx, hand_idx, :, 0] = np.linspace(
                        10 + frame_idx, 50 + frame_idx, 21
                    )
                    kp2d[frame_idx, hand_idx, :, 1] = np.linspace(
                        20 + hand_idx, 50 + hand_idx, 21
                    )
            tight, source_bbox, _ = canonical_bboxes(
                kp2d, np.ones((frames, 2), dtype=bool)
            )
            # Legacy datasets sometimes rounded only the center to integer
            # pixels.  V6 must accept that and publish the sub-pixel GT center.
            source_bbox[..., :2] = np.floor(source_bbox[..., :2])

            with h5py.File(source_path, "w") as h5_file:
                h5_file.attrs["length"] = frames
                h5_file.attrs["hamer_meta"] = "obsolete"
                h5_file.attrs["image_paths"] = "obsolete-json-list"
                h5_file.create_dataset("kp2d", data=kp2d)
                h5_file.create_dataset("bbx_xys", data=source_bbox)
                h5_file.create_dataset(
                    "f_imgseq", data=np.ones((frames, 2, 1024), dtype=np.float32)
                )
                h5_file.create_dataset(
                    "first_img", data=np.zeros((32, 48, 3), dtype=np.uint8)
                )
                mask = h5_file.create_group("mask")
                mask.create_dataset(
                    "hand_valid_mask", data=np.ones((frames, 2), dtype=bool)
                )
                mask.create_dataset(
                    "has_f_imgseq_mask", data=np.ones((frames, 2), dtype=bool)
                )
                meta = h5_file.create_group("meta")
                meta.create_dataset(
                    "img_paths",
                    data=np.asarray(
                        [f"/images/{frame_idx}.png" for frame_idx in range(frames)],
                        dtype=object,
                    ),
                    dtype=h5py.string_dtype("utf-8"),
                )

            result = convert_one(
                SequenceSpec("hot3d", "train", source_path, output_path),
                train_video_root=root,
                test_video_root=root,
                strict_source_bbox=True,
            )

            self.assertEqual(result.frames, frames)
            self.assertEqual(result.source_bbox_mismatch_slots, 0)
            self.assertTrue(validate_output(output_path, frames))
            with h5py.File(output_path, "r") as h5_file:
                self.assertNotIn("f_imgseq", h5_file)
                self.assertNotIn("has_f_imgseq_mask", h5_file["mask"])
                self.assertNotIn("hamer_meta", h5_file.attrs)
                self.assertNotIn("image_paths", h5_file.attrs)
                self.assertNotIn("img_paths", h5_file["meta"])
                self.assertEqual(len(h5_file["image_paths"]), frames)
                np.testing.assert_allclose(h5_file["bbx_tight_xys"], tight)
                np.testing.assert_allclose(
                    h5_file["bbx_xys"][..., 2], tight[..., 2] * 1.5
                )

    def test_empty_path_is_only_allowed_for_masked_image_frame(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source_path = root / "source.h5"
            output_path = root / "output.h5"
            frames = 2
            kp2d = np.zeros((frames, 2, 21, 2), dtype=np.float32)
            kp2d[..., 0] = np.linspace(10.0, 30.0, 21)
            kp2d[..., 1] = np.linspace(20.0, 40.0, 21)
            _, bbox, _ = canonical_bboxes(
                kp2d, np.ones((frames, 2), dtype=bool)
            )
            with h5py.File(source_path, "w") as h5_file:
                h5_file.attrs["length"] = frames
                h5_file.create_dataset("kp2d", data=kp2d)
                h5_file.create_dataset("bbx_xys", data=bbox)
                mask = h5_file.create_group("mask")
                mask.create_dataset(
                    "hand_valid_mask", data=np.ones((frames, 2), dtype=bool)
                )
                mask.create_dataset("has_img_mask", data=[True, False])
                meta = h5_file.create_group("meta")
                meta.create_dataset(
                    "img_paths",
                    data=np.asarray(["/images/0.png", ""], dtype=object),
                    dtype=h5py.string_dtype("utf-8"),
                )

            result = convert_one(
                SequenceSpec("taco", "train", source_path, output_path),
                train_video_root=root,
                test_video_root=root,
                strict_source_bbox=True,
            )
            self.assertEqual(result.missing_image_paths, 1)
            with h5py.File(output_path, "r") as h5_file:
                self.assertEqual(h5_file["image_paths"].asstr()[1], "")
                self.assertFalse(h5_file["mask/has_img_mask"][1])


if __name__ == "__main__":
    unittest.main()
