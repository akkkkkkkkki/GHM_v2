from __future__ import annotations

import unittest

import numpy as np

from script.fuse_sliding_rollout_videos import fuse_video_frames


def frames(count: int, value: int) -> list[np.ndarray]:
    return [np.full((2, 3, 3), value, dtype=np.uint8) for _ in range(count)]


class FuseSlidingRolloutVideosTest(unittest.TestCase):
    def test_cross_fades_overlap_on_source_timeline(self) -> None:
        fused, overlaps = fuse_video_frames(
            [(0, 4, frames(4, 0)), (2, 6, frames(4, 100))],
            source_length=6,
        )
        self.assertEqual([int(frame[0, 0, 0]) for frame in fused], [0, 0, 0, 100, 100, 100])
        self.assertEqual(overlaps, [{"start": 2, "end": 4}])

    def test_rejects_missing_source_frames(self) -> None:
        with self.assertRaisesRegex(ValueError, "Gap"):
            fuse_video_frames(
                [(0, 2, frames(2, 0)), (3, 5, frames(2, 100))],
                source_length=5,
            )


if __name__ == "__main__":
    unittest.main()
