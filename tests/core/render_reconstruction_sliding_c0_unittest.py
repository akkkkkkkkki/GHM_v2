from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py

from script.render_reconstruction_sliding_c0 import source_length_and_windows


class RenderReconstructionSlidingC0Test(unittest.TestCase):
    def make_h5(self, directory: str, length: int) -> Path:
        path = Path(directory) / "seq.h5"
        with h5py.File(path, "w") as h5_file:
            h5_file.attrs["length"] = length
        return path

    def test_prefix_mode_starts_a_window_at_every_commit_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_h5(directory, length=7)
            length, bounds = source_length_and_windows(
                path,
                window_size=4,
                stride=3,
                keep_prefix=2,
            )
        self.assertEqual(length, 7)
        self.assertEqual(bounds, [(0, 4), (2, 6), (4, 7), (6, 7)])

    def test_two_four_and_eight_frame_prefixes_cover_the_tail(self) -> None:
        expected_starts = {
            2: list(range(0, 23, 2)),
            4: list(range(0, 23, 4)),
            8: [0, 8, 16],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_h5(directory, length=23)
            for keep_prefix, starts in expected_starts.items():
                with self.subTest(keep_prefix=keep_prefix):
                    _, bounds = source_length_and_windows(
                        path,
                        window_size=16,
                        stride=11,
                        keep_prefix=keep_prefix,
                    )
                    self.assertEqual([start for start, _ in bounds], starts)
                    self.assertEqual(bounds[-1][1], 23)

    def test_blend_mode_stops_at_the_first_window_reaching_the_tail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_h5(directory, length=7)
            _, bounds = source_length_and_windows(
                path,
                window_size=4,
                stride=2,
            )
        self.assertEqual(bounds, [(0, 4), (2, 6), (4, 7)])


if __name__ == "__main__":
    unittest.main()
