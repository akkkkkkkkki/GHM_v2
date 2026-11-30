import unittest
import numpy as np
from script.evaluate_generation_joint_dynamics import joint_velocity_errors


class JointDynamicsTest(unittest.TestCase):
    def test_root_translation_is_removed_but_global_velocity_is_not(self):
        gt = np.zeros((31, 21, 3))
        gt[:, :, 0] = np.arange(31)[:, None] / 30
        result = joint_velocity_errors(np.zeros_like(gt), gt, 30, 100, 0)
        self.assertAlmostEqual(result['mpjve_mm_s'], 1000)
        self.assertAlmostEqual(result['root_relative_mpjve_mm_s'], 0)

    def test_finger_motion_is_not_removed_and_interval_units_are_correct(self):
        gt = np.zeros((31, 21, 3))
        gt[:, 1:, 0] = np.arange(31)[:, None] / 30
        for lag in [33.333, 100, 200]:
            result = joint_velocity_errors(np.zeros_like(gt), gt, 30, lag, 0)
            self.assertAlmostEqual(result['root_relative_mpjve_mm_s'], 1000)
            self.assertAlmostEqual(result['wrist_velocity_error_mm_s'], 0)
            perfect = joint_velocity_errors(gt, gt, 30, lag, 100)
            self.assertAlmostEqual(perfect['mpjve_mm_s'], 0)


if __name__ == '__main__':
    unittest.main()
