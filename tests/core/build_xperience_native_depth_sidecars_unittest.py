import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.build_xperience_native_depth_sidecars import (
    SCHEMA_VERSION,
    SourceSpec,
    depth_to_xyz,
    scaled_intrinsics,
    sidecar_is_complete,
    write_sidecar_atomic,
)


class NativeDepthSidecarTest(unittest.TestCase):
    def test_scaled_intrinsics_and_xyz(self) -> None:
        K = np.asarray([[200.0, 0.0, 256.0], [0.0, 200.0, 256.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        K_depth = scaled_intrinsics(K, source_hw=(512, 512), target_hw=(256, 256))
        np.testing.assert_array_equal(
            K_depth,
            np.asarray([[100.0, 0.0, 128.0], [0.0, 100.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        )
        depth = np.asarray([[0.0, 2.0], [2.0, 2.0]], dtype=np.float32)
        xyz, valid = depth_to_xyz(depth, np.eye(3, dtype=np.float32))
        self.assertFalse(bool(valid[0, 0]))
        np.testing.assert_array_equal(xyz[0, 0], np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(xyz[1, 1], np.asarray([2.0, 2.0, 2.0], dtype=np.float32))

    def test_atomic_native_sidecar_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_h5 = root / "seq_000000.h5"
            annotation = root / "annotation.hdf5"
            video = root / "stereo_left.mp4"
            source_h5.touch()
            annotation.touch()
            video.touch()
            output = root / "0.h5"
            K = np.eye(3, dtype=np.float32)
            spec = SourceSpec(
                source_h5=source_h5,
                output_h5=output,
                join_key="0",
                split="train",
                length=3,
                first_locator=f"{video}#frame=000000",
                video_path=video,
                annotation_path=annotation,
                source_frame=0,
                K_fullimg=K,
            )
            metadata = {
                "schema_version": SCHEMA_VERSION,
                "source_length": 3,
                "cache_key": "0",
            }
            image = np.zeros((2, 2, 3), dtype=np.uint8)
            depth = np.full((2, 2), 2.0, dtype=np.float32)
            confidence = np.full((2, 2), 100, dtype=np.uint8)
            write_sidecar_atomic(
                spec,
                metadata=metadata,
                first_img=image,
                native_depth=depth,
                confidence=confidence,
                K_depth=K,
                depth_scale=0.5,
            )
            complete, reason = sidecar_is_complete(output, metadata, full_audit=True)
            self.assertTrue(complete, reason)
            with h5py.File(output, "r") as handle:
                self.assertTrue(bool(handle.attrs["contains_native_depth"]))
                np.testing.assert_array_equal(handle["xyzmap"][..., 2], depth)

    def test_zero_native_depth_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_h5 = root / "seq_000001.h5"
            annotation = root / "annotation.hdf5"
            video = root / "stereo_left.mp4"
            source_h5.touch()
            annotation.touch()
            video.touch()
            spec = SourceSpec(
                source_h5=source_h5,
                output_h5=root / "1.h5",
                join_key="1",
                split="train",
                length=3,
                first_locator=f"{video}#frame=000000",
                video_path=video,
                annotation_path=annotation,
                source_frame=0,
                K_fullimg=np.eye(3, dtype=np.float32),
            )
            with self.assertRaisesRegex(
                ValueError, "Native first-frame depth has no positive pixels"
            ):
                write_sidecar_atomic(
                    spec,
                    metadata={
                        "schema_version": SCHEMA_VERSION,
                        "source_length": 3,
                        "cache_key": "1",
                    },
                    first_img=np.zeros((2, 2, 3), dtype=np.uint8),
                    native_depth=np.zeros((2, 2), dtype=np.float32),
                    confidence=np.zeros((2, 2), dtype=np.uint8),
                    K_depth=np.eye(3, dtype=np.float32),
                    depth_scale=0.5,
                )
            self.assertFalse(spec.output_h5.exists())


if __name__ == "__main__":
    unittest.main()
