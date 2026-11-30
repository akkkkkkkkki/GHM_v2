from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).with_name("vis_rerun_extrinsics_compare.py")
SPEC = importlib.util.spec_from_file_location("vis_rerun_extrinsics_compare", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ExtrinsicsCompareTest(unittest.TestCase):
    def test_cam0_from_cameras(self) -> None:
        T_w2c = np.repeat(np.eye(4)[None], 3, axis=0)
        # Camera 1 center is +1m on world X, so world->camera translation is -1.
        T_w2c[1, 0, 3] = -1.0
        # Camera 2 center is -2m on world Y, so world->camera translation is +2.
        T_w2c[2, 1, 3] = 2.0

        T_c0_ct = MODULE.cam0_from_cameras(T_w2c, np)

        np.testing.assert_allclose(T_c0_ct[0], np.eye(4), atol=1e-12)
        np.testing.assert_allclose(T_c0_ct[1, :3, 3], [1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(T_c0_ct[2, :3, 3], [0.0, -2.0, 0.0], atol=1e-12)

    def test_cam0_relation_with_rotated_reference(self) -> None:
        angle = np.pi / 2
        R = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        T_w2c = np.repeat(np.eye(4)[None], 2, axis=0)
        T_w2c[0, :3, :3] = R
        T_w2c[0, :3, 3] = [0.2, -0.3, 0.5]
        T_w2c[1, :3, 3] = [-1.0, 0.4, 0.2]

        T_c0_ct = MODULE.cam0_from_cameras(T_w2c, np)
        expected = T_w2c[0] @ np.linalg.inv(T_w2c[1])

        np.testing.assert_allclose(T_c0_ct[0], np.eye(4), atol=1e-12)
        np.testing.assert_allclose(T_c0_ct[1], expected, atol=1e-12)

    def test_transform_camera_roots_to_cam0(self) -> None:
        T_w2c = np.repeat(np.eye(4)[None], 2, axis=0)
        T_w2c[1, 0, 3] = -1.0
        roots_c = np.array([[[0.0, 0.0, 0.5]], [[0.0, 0.0, 0.5]]])

        roots_c0 = MODULE.transform_camera_roots_to_cam0(
            roots_c,
            MODULE.cam0_from_cameras(T_w2c, np),
            np,
        )

        np.testing.assert_allclose(roots_c0[0, 0], [0.0, 0.0, 0.5], atol=1e-12)
        np.testing.assert_allclose(roots_c0[1, 0], [1.0, 0.0, 0.5], atol=1e-12)

    def test_summary_keeps_metric_scale(self) -> None:
        T_w2c = np.repeat(np.eye(4)[None], 3, axis=0)
        T_w2c[1, 0, 3] = -0.25
        T_w2c[2, 0, 3] = -1.0
        sequence = MODULE.SequenceData(
            source=MODULE.Source("synthetic", Path(".")),
            sample_path=Path("synthetic.h5"),
            label="synthetic",
            extrinsics_key="T_w2c_raw",
            T_w2c=T_w2c,
            K=None,
            image_size=None,
            roots_c=None,
            roots_w=None,
            root_source=None,
        )

        summary = MODULE.sequence_summary(sequence, np)

        self.assertAlmostEqual(summary["trajectory_path_length"], 1.0)
        self.assertAlmostEqual(summary["max_displacement_from_cam0"], 1.0)
        self.assertEqual(summary["rotation_det"]["median"], 1.0)
        self.assertIn("source distance unit kept unchanged", summary["assumption"])


if __name__ == "__main__":
    unittest.main()
