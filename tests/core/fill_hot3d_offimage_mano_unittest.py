import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from script.fill_hot3d_offimage_mano import (
    camera_orientations,
    changed_mapping_hash,
    raw_mano_valid,
)


class FillHot3DOffimageManoTest(unittest.TestCase):
    def test_raw_mano_requires_finite_pose_and_wrist(self):
        hand = {
            "mano_pose": {
                "thetas": [0.1] * 15,
                "wrist_xform": [0.2] * 6,
            }
        }
        self.assertTrue(raw_mano_valid(hand))
        hand["mano_pose"]["wrist_xform"][2] = float("nan")
        self.assertFalse(raw_mano_valid(hand))
        self.assertFalse(raw_mano_valid({"mano_pose": {"thetas": [0.1]}}))

    def test_camera_orientation_is_world_to_camera_composition(self):
        go_w = np.asarray([[0.2, -0.3, 0.1]], dtype=np.float32)
        T = np.eye(4, dtype=np.float32)[None]
        T[0, :3, :3] = Rotation.from_rotvec([0.1, 0.2, -0.2]).as_matrix()
        go_c = camera_orientations(go_w, T)
        actual = Rotation.from_rotvec(go_c[0]).as_matrix()
        expected = T[0, :3, :3] @ Rotation.from_rotvec(go_w[0]).as_matrix()
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-7)

    def test_mapping_hash_depends_on_filled_slots(self):
        raw_ids = np.asarray([4, 5, 7], dtype=np.int64)
        first = np.zeros((3, 2), dtype=bool)
        second = first.copy()
        second[1, 0] = True
        self.assertNotEqual(
            changed_mapping_hash("test", 3, raw_ids, first),
            changed_mapping_hash("test", 3, raw_ids, second),
        )


if __name__ == "__main__":
    unittest.main()
