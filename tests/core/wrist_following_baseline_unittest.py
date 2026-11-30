import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np

from hand_eval.generation.schema import MotionSequence
from script.wrist_following_baseline import frozen_pose_wrist_baseline, lift_wrist_to_c0


class WristFollowingBaselineTest(unittest.TestCase):
    def test_camera_translation_and_fixed_depth(self):
        K = np.diag([100., 100., 1.])
        T = np.tile(np.eye(4), (3, 1, 1))
        T[1, 0, 3] = -0.2
        T[2, 2, 3] = -0.3
        root = lift_wrist_to_c0([[0, 0], [10, 0], [20, 0]], K, T, 2.)
        np.testing.assert_allclose(root, [[0, 0, 2], [.4, 0, 2], [.4, 0, 2.3]])

    def test_future_gt_hand_does_not_affect_baseline(self):
        joints = np.zeros((3, 2, 21, 3))
        joints[..., 2] = 2.
        joints[:, :, 1:, 0] = .02
        gt = MotionSequence('seq_1', 'gt', 'gt', 30., joints,
                            np.tile(np.eye(3), (3, 2, 1, 1)),
                            np.ones((3, 2), dtype=bool), None)
        changed_joints = joints.copy()
        changed_joints[1:] += 100.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.h5'
            with h5py.File(path, 'w') as f:
                kp = np.zeros((3, 2, 21, 2))
                kp[:, 1, 0, 0] = [0, 10, 20]
                f['kp2d'] = kp
                f['K_fullimg'] = np.diag([100., 100., 1.])
                f['T_w2c_raw'] = np.tile(np.eye(4), (3, 1, 1))
            original = frozen_pose_wrist_baseline(gt, path)
            changed = frozen_pose_wrist_baseline(replace(gt, joints_m=changed_joints), path)
        np.testing.assert_allclose(original.joints_m, changed.joints_m)
        np.testing.assert_allclose(original.wrist_m[:, 1], [[0, 0, 2], [.2, 0, 2], [.4, 0, 2]])
        np.testing.assert_allclose(original.joints_m[:, 1, 1] - original.wrist_m[:, 1],
                                   np.tile([.02, 0, 0], (3, 1)))


if __name__ == '__main__':
    unittest.main()
