from __future__ import annotations

import unittest

import torch

from model.gen_hand import camera_relative_c0_condition
from model.utils.rotation_conversions import rotation_6d_to_matrix


class CameraRelativeC0ConditionTest(unittest.TestCase):
    def test_ci_to_c0_transform(self) -> None:
        transforms = torch.eye(4).repeat(1, 2, 1, 1)
        angle = torch.tensor(torch.pi / 2)
        rotation_i = torch.tensor(
            [
                [torch.cos(angle), -torch.sin(angle), 0.0],
                [torch.sin(angle), torch.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        transforms[0, 1, :3, :3] = rotation_i
        transforms[0, 1, :3, 3] = torch.tensor([1.0, 2.0, 3.0])

        rotation_6d, translation, valid = camera_relative_c0_condition(transforms)
        rotation = rotation_6d_to_matrix(rotation_6d)
        expected_rotation = rotation_i.T
        expected_translation = -(expected_rotation @ transforms[0, 1, :3, 3])

        self.assertTrue(valid.all())
        torch.testing.assert_close(rotation[0, 0], torch.eye(3), atol=1e-6, rtol=0)
        torch.testing.assert_close(translation[0, 0], torch.zeros(3), atol=1e-6, rtol=0)
        torch.testing.assert_close(rotation[0, 1], expected_rotation, atol=1e-6, rtol=0)
        torch.testing.assert_close(
            translation[0, 1], expected_translation, atol=1e-6, rtol=0
        )

    def test_invalid_extrinsic_is_masked_and_safe(self) -> None:
        transforms = torch.eye(4).repeat(1, 2, 1, 1)
        transforms[0, 1] = float("nan")
        rotation_6d, translation, valid = camera_relative_c0_condition(transforms)
        rotation = rotation_6d_to_matrix(rotation_6d)

        self.assertTrue(valid[0, 0])
        self.assertFalse(valid[0, 1])
        torch.testing.assert_close(rotation[0, 1], torch.eye(3), atol=1e-6, rtol=0)
        torch.testing.assert_close(translation[0, 1], torch.zeros(3), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
