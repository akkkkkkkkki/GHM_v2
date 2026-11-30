from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.compare_arctic_generation_methods import (
    compose_side_by_side,
    latentact_contact_range_summary,
    parse_latentact_options,
    read_latentact_condition,
    select_samples,
)


class CompareArcticGenerationMethodsTest(unittest.TestCase):
    def make_package(self, root: Path, sequence_id: int, ratio=(0.5, 0.25)) -> Path:
        path = root / "arctic" / "test" / f"seq_{sequence_id}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        string_dtype = h5py.string_dtype(encoding="utf-8")
        with h5py.File(path, "w") as handle:
            handle.attrs["caption"] = "Both hands lift a box<0.5,0.25>."
            handle.attrs["length"] = 45 + sequence_id
            handle.create_dataset("first_img", data=np.zeros((10, 20, 3), dtype=np.uint8))
            xyzmap = np.zeros((5, 10, 3), dtype=np.float32)
            xyzmap[..., 2] = 2.0
            handle.create_dataset("xyzmap", data=xyzmap)
            handle.create_dataset("K_fullimg", data=np.eye(3, dtype=np.float32))
            handle.create_dataset("object_coord_ratio", data=np.asarray(ratio, dtype=np.float32))
            handle.create_dataset(
                "text_options",
                data=np.asarray(
                    ["Both hands lift a box<0.5,0.25>.", "Both hands lift a box."],
                    dtype=object,
                ),
                dtype=string_dtype,
            )
            handle.create_dataset(
                "text_option_coord_state",
                data=np.asarray(["with_coord", "without_coord"], dtype=object),
                dtype=string_dtype,
            )
        return path

    def make_sidecar(self, root: Path, package: Path, sequence_id: int) -> Path:
        path = root / "arctic" / "test" / f"p2_{sequence_id}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.attrs["source_h5"] = str(package)
            handle.attrs["cache_key"] = f"p2_{sequence_id}"
        return path

    def test_condition_is_recovered_without_manual_click(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = self.make_package(root / "packages", 7)
            sidecar = self.make_sidecar(root / "sidecars", package, 7)
            sample = read_latentact_condition(package, sidecar)
            self.assertEqual(sample.sequence_id, "7")
            self.assertEqual(
                sample.genhand_text,
                "Both hands lift a box<0.5,0.25>.",
            )
            self.assertEqual(sample.genhand_text_coord_state, "with_coord")
            self.assertEqual(sample.latentact_text, "Both hands lift a box.")
            self.assertEqual(sample.contact_pixel, (10, 2))
            self.assertEqual(sample.xyzmap_pixel, (5, 1))
            self.assertEqual(sample.contact_point_3d, (0.0, 0.0, 2.0))

    def test_selection_requires_both_method_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packages = root / "packages"
            sidecars = root / "sidecars"
            for sequence_id in range(4):
                package = self.make_package(packages, sequence_id)
                self.make_sidecar(sidecars, package, sequence_id)
            selected, manifest = select_samples(packages, sidecars, 3, 123)
            self.assertEqual(len(selected), 3)
            self.assertEqual(manifest["eligible"], 4)
            self.assertEqual(manifest["selected_count"], 3)
            self.assertEqual(
                [sample.sequence_id for sample in selected],
                sorted(
                    [sample.sequence_id for sample in selected],
                    key=int,
                ),
            )

    def test_selection_without_visual_sidecars_supports_base_condition(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            packages = Path(directory) / "packages"
            self.make_package(packages, 2)
            selected, manifest = select_samples(packages, None, 1, 123)
            self.assertEqual(len(selected), 1)
            self.assertIsNone(selected[0].visual_sidecar)
            self.assertIsNone(manifest["visual_sidecar_root"])

    def test_checkpoint_contact_range_reports_clipping(self) -> None:
        import pickle

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = self.make_package(root / "packages", 7)
            sample = read_latentact_condition(package, None)
            ranges_path = root / "ranges.pkl"
            with ranges_path.open("wb") as handle:
                pickle.dump(
                    {
                        "x_range": (-1.0, 1.0),
                        "y_range": (-1.0, 1.0),
                        "z_range": (0.0, 1.0),
                    },
                    handle,
                )
            result = latentact_contact_range_summary(ranges_path, [sample])
            self.assertEqual(result["outside_count"], 1)
            self.assertEqual(result["outside"][0]["outside_axes"], ["z"])

    def test_parse_latentact_options(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "opt.txt"
            path.write_text(
                "------------ Options -------------\n"
                "dataset_name: arctic\n"
                "window_size: 30\n"
                "-------------- End ----------------\n",
                encoding="utf-8",
            )
            options = parse_latentact_options(path)
            self.assertEqual(options["dataset_name"], "arctic")
            self.assertEqual(options["window_size"], "30")

    def test_side_by_side_video_uses_requested_frame_count(self) -> None:
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV is unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def make_video(path: Path, frames: int, color: tuple[int, int, int]) -> None:
                writer = cv2.VideoWriter(
                    str(path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    10.0,
                    (32, 24),
                )
                if not writer.isOpened():
                    self.skipTest("OpenCV mp4v encoder is unavailable")
                for index in range(frames):
                    frame = np.full((24, 32, 3), color, dtype=np.uint8)
                    frame[:, : index + 1] = 255
                    writer.write(frame)
                writer.release()

            left = root / "left.mp4"
            right = root / "right.mp4"
            output = root / "comparison.mp4"
            make_video(left, 5, (255, 0, 0))
            make_video(right, 9, (0, 255, 0))
            compose_side_by_side(
                left,
                right,
                output,
                target_frames=7,
                fps=12,
                panel_height=48,
                genhand_label="GenHand",
                latentact_label="LatentAct",
                timing_mode="normalized-progress",
            )
            capture = cv2.VideoCapture(str(output))
            self.assertTrue(capture.isOpened())
            self.assertEqual(int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT))), 7)
            fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
            fourcc_text = bytes(
                (fourcc >> (8 * index)) & 255 for index in range(4)
            ).decode("latin1")
            self.assertIn(fourcc_text.lower(), {"avc1", "h264"})
            capture.release()


if __name__ == "__main__":
    unittest.main()
