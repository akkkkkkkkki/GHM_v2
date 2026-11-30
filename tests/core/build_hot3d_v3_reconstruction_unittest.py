from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataset.hot3d_v3_io import (
    Hot3DVrsFrameSpec,
    make_hot3d_vrs_uri,
    parse_hot3d_vrs_uri,
    rotate_k_cw,
)
from script.build_hot3d_v3_reconstruction import (
    R_ROTATED_CAMERA_FROM_ORIGINAL_CAMERA,
    exact_window_starts,
    normalize_T_w2c,
    valid_runs,
)


class Hot3DV3ReconstructionTest(unittest.TestCase):
    def test_cw_intrinsics_and_camera_rotation_preserve_projection(self) -> None:
        width, height = 1280, 1024
        K = np.asarray(
            [[503.0, 0.0, 639.0], [0.0, 501.0, 510.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        point = np.asarray([0.12, -0.08, 0.7], dtype=np.float32)
        uvw = K @ point
        uv = uvw[:2] / uvw[2]

        K_rotated = rotate_k_cw(K, height)
        rotated_point = R_ROTATED_CAMERA_FROM_ORIGINAL_CAMERA @ point
        rotated_uvw = K_rotated @ rotated_point
        rotated_uv = rotated_uvw[:2] / rotated_uvw[2]
        expected = np.asarray([height - 1 - uv[1], uv[0]], dtype=np.float32)

        np.testing.assert_allclose(rotated_uv, expected, atol=1e-4)
        self.assertEqual((height, width), (1024, 1280))

    def test_exact_windows_include_tail_but_drop_short_runs(self) -> None:
        self.assertEqual(exact_window_starts(119, 120, 120), [])
        self.assertEqual(exact_window_starts(120, 120, 120), [0])
        self.assertEqual(exact_window_starts(300, 120, 120), [0, 120, 180])

    def test_invalid_mask_and_timestamp_gap_split_runs(self) -> None:
        timestamps = [0, 10, 20, 30, 100, 110]
        first = {timestamp: True for timestamp in timestamps}
        second = dict(first)
        second[20] = False
        runs = valid_runs([first, second], max_gap_factor=1.8)
        self.assertEqual(
            runs,
            [
                [(0, 0), (1, 10)],
                [(3, 30)],
                [(4, 100), (5, 110)],
            ],
        )

    def test_normalized_camera_starts_at_identity(self) -> None:
        transforms = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
        transforms[:, 0, 3] = [1.0, 0.5, 0.0]
        normalized = normalize_T_w2c(transforms)
        np.testing.assert_allclose(normalized[0], np.eye(4), atol=1e-6)
        np.testing.assert_allclose(normalized[:, 0, 3], [0.0, -0.5, -1.0], atol=1e-6)

    def test_vrs_uri_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recording with spaces.vrs"
            path.touch()
            source = Hot3DVrsFrameSpec(
                vrs_path=path,
                timestamp_ns=123456789,
                stream_id="214-1",
                calibration="online",
                focal=608.125,
                rotate_cw=True,
            )
            parsed = parse_hot3d_vrs_uri(make_hot3d_vrs_uri(source))
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed.vrs_path, path.resolve())
            self.assertEqual(parsed.timestamp_ns, source.timestamp_ns)
            self.assertEqual(parsed.stream_id, source.stream_id)
            self.assertEqual(parsed.calibration, source.calibration)
            self.assertAlmostEqual(parsed.focal, source.focal)
            self.assertTrue(parsed.rotate_cw)


if __name__ == "__main__":
    unittest.main()
