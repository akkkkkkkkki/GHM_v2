from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from dataset.hand_dataset import load_external_scene_sidecar
from script.build_hot3d_da3_sidecars import (
    SCHEMA_VERSION,
    checkpoint_metadata,
    expected_metadata,
    read_source_spec,
    shard_items,
    sidecar_is_complete,
    write_sidecar_atomic,
)


def _write_source(path: Path, join_key: str = "7") -> None:
    string_dtype = h5py.string_dtype(encoding="utf-8")
    locator = (
        "hot3d-vrs:///recording.vrs?timestamp_ns=1&stream_id=214-1"
        "&calibration=online&rotate_cw=1&focal=600"
    )
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs.update(
            {
                "status": "complete",
                "dataset_id": "hot3d",
                "contains_xyzmap": False,
                "length": 120,
                "join_key": join_key,
            }
        )
        h5_file.create_dataset(
            "image_paths",
            data=np.asarray([locator] * 120, dtype=object),
            dtype=string_dtype,
        )
        h5_file.create_dataset(
            "K_fullimg",
            data=np.asarray(
                [[600.0, 0.0, 703.5], [0.0, 600.0, 703.5], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            ),
        )


class BuildHot3DDA3SidecarsTest(unittest.TestCase):
    def test_contiguous_sharding_covers_inventory(self) -> None:
        items = [Path(f"seq_{index:06d}.h5") for index in range(11)]
        shards = [
            shard_items(items, 4, shard_id, "contiguous")
            for shard_id in range(4)
        ]
        self.assertEqual([len(shard) for shard in shards], [2, 3, 3, 3])
        self.assertEqual([item for shard in shards for item in shard], items)

    def test_atomic_sidecar_write_and_resume_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "seq_000007.h5"
            output_dir = root / "sidecars"
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}", encoding="utf-8")
            (checkpoint / "model.safetensors").write_bytes(b"weights")
            _write_source(source_path)

            spec = read_source_spec(source_path, output_dir)
            self.assertEqual(spec.join_key, "7")
            self.assertEqual(spec.output_h5, output_dir / "7.h5")
            metadata = expected_metadata(
                spec,
                checkpoint_meta=checkpoint_metadata(checkpoint),
                process_res=504,
                process_res_method="upper_bound_resize",
            )
            self.assertEqual(metadata["schema_version"], SCHEMA_VERSION)

            first_img = np.full((4, 4, 3), 127, dtype=np.uint8)
            xyzmap = np.zeros((4, 4, 3), dtype=np.float32)
            xyzmap[..., 2] = 2.0
            K_depth = np.asarray(
                [[2.0, 0.0, 1.5], [0.0, 2.0, 1.5], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            write_sidecar_atomic(
                spec,
                metadata=metadata,
                first_img=first_img,
                xyzmap=xyzmap,
                K_depth=K_depth,
            )

            complete, reason = sidecar_is_complete(spec.output_h5, metadata)
            self.assertTrue(complete, reason)
            complete, reason = sidecar_is_complete(
                spec.output_h5,
                metadata,
                full_audit=True,
            )
            self.assertTrue(complete, reason)
            loaded = load_external_scene_sidecar(spec.output_h5)
            self.assertEqual(tuple(loaded["first_img"].shape), (4, 4, 3))
            self.assertEqual(tuple(loaded["xyzmap"].shape), (4, 4, 3))
            self.assertEqual(tuple(loaded["K_depth"].shape), (3, 3))
            self.assertEqual(tuple(loaded["has_scene_mask"].shape), (120,))
            self.assertEqual(loaded["length"], 120)
            mismatch, mismatch_reason = sidecar_is_complete(
                spec.output_h5,
                {**metadata, "da3_process_res": 518},
            )
            self.assertFalse(mismatch)
            self.assertEqual(
                mismatch_reason,
                "metadata mismatch: da3_process_res",
            )
            with h5py.File(spec.output_h5, "r") as h5_file:
                self.assertEqual(h5_file["first_img"].dtype, np.uint8)
                self.assertEqual(h5_file["xyzmap"].dtype, np.float32)
                self.assertEqual(
                    h5_file["condition_mask/has_scene_mask"].shape,
                    (120,),
                )
                self.assertTrue(h5_file.attrs["contains_xyzmap"])

            with h5py.File(spec.output_h5, "r+") as h5_file:
                h5_file["xyzmap"][0, 0, 0] = np.nan
            complete, reason = sidecar_is_complete(
                spec.output_h5,
                metadata,
                full_audit=True,
            )
            self.assertFalse(complete)
            self.assertEqual(reason, "xyzmap contains non-finite values")

    def test_source_rejects_embedded_xyzmap(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "seq_000000.h5"
            _write_source(source_path, join_key="0")
            with h5py.File(source_path, "r+") as h5_file:
                h5_file.attrs["contains_xyzmap"] = True
            with self.assertRaisesRegex(ValueError, "unexpectedly contains xyzmap"):
                read_source_spec(source_path, Path(temp_dir) / "out")


if __name__ == "__main__":
    unittest.main()
