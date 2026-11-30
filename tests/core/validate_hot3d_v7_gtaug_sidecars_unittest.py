import tempfile
import unittest
from pathlib import Path

import h5py

from script.validate_hot3d_v7_gtaug_sidecars import validate_sidecars


class Hot3dV7GtaugSidecarValidationTest(unittest.TestCase):
    def _write_source(self, path: Path, *, join_key: str, length: int) -> None:
        with h5py.File(path, "w") as h5_file:
            h5_file.attrs["hot3d_v7_complete"] = True
            h5_file.attrs["join_key"] = join_key
            h5_file.attrs["length"] = length

    def _write_sidecar(
        self,
        path: Path,
        *,
        join_key: str,
        length: int,
        source_path: Path,
    ) -> None:
        with h5py.File(path, "w") as h5_file:
            h5_file.attrs["cache_key"] = join_key
            h5_file.attrs["length"] = length
            h5_file.attrs["status"] = "complete"
            h5_file.attrs["visual_frontend_mode"] = "gt_aug"
            h5_file.attrs["gt_bbox_source_h5"] = str(source_path.resolve())
            h5_file.create_dataset("f_imgseq", shape=(length, 2, 1024), dtype="f4")
            h5_file.create_dataset("bbx_xys", shape=(length, 2, 3), dtype="f4")
            mask = h5_file.create_group("mask")
            mask.create_dataset("has_bbx_mask", shape=(length, 2), dtype="?")
            mask.create_dataset("has_f_imgseq_mask", shape=(length, 2), dtype="?")

    def test_complete_inventory_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data"
            sidecar_dir = root / "sidecars"
            data_dir.mkdir()
            sidecar_dir.mkdir()
            source = data_dir / "seq_1.h5"
            self._write_source(source, join_key="hot3dclip_1", length=3)
            self._write_sidecar(
                sidecar_dir / "hot3dclip_1.h5",
                join_key="hot3dclip_1",
                length=3,
                source_path=source,
            )

            report = validate_sidecars(data_dir, sidecar_dir)

            self.assertTrue(report["passed"])
            self.assertEqual(report["valid_count"], 1)
            self.assertEqual(report["missing_count"], 0)

    def test_missing_and_wrong_bbox_source_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data"
            sidecar_dir = root / "sidecars"
            data_dir.mkdir()
            sidecar_dir.mkdir()
            source_1 = data_dir / "seq_1.h5"
            source_2 = data_dir / "seq_2.h5"
            self._write_source(source_1, join_key="hot3dclip_1", length=3)
            self._write_source(source_2, join_key="hot3dclip_2", length=3)
            self._write_sidecar(
                sidecar_dir / "hot3dclip_1.h5",
                join_key="hot3dclip_1",
                length=3,
                source_path=source_2,
            )

            report = validate_sidecars(data_dir, sidecar_dir)

            self.assertFalse(report["passed"])
            self.assertEqual(report["missing_keys"], ["hot3dclip_2"])
            self.assertEqual(report["invalid_source_keys"], ["hot3dclip_1"])


if __name__ == "__main__":
    unittest.main()
