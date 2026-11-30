#!/usr/bin/env python
"""Unit tests for the online hand-sample horizontal flip augmentation."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import torch
from pytorch3d.transforms import axis_angle_to_matrix

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.horizontal_flip import (
    RandomHorizontalFlipHandSample,
    horizontal_flip_hand_sample,
)
from dataset.utils import compute_cam_angvel, compute_cam_tvel


def make_sample() -> dict:
    length = 3
    width = 8
    height = 5
    depth_width = 4
    depth_height = 3

    angles = torch.tensor(
        [[0.00, 0.00, 0.00], [0.02, -0.03, 0.01], [0.04, -0.01, 0.03]],
        dtype=torch.float32,
    )
    camera = torch.eye(4).repeat(length, 1, 1)
    camera[:, :3, :3] = axis_angle_to_matrix(angles)
    camera[:, :3, 3] = torch.tensor(
        [[0.0, 0.0, 0.0], [0.1, 0.2, 0.3], [0.3, 0.1, 0.4]]
    )
    pose = torch.linspace(-0.2, 0.2, length * 2 * 45).reshape(length, 2, 45)
    global_orient = torch.tensor(
        [
            [[0.10, 0.20, -0.10], [-0.10, 0.05, 0.20]],
            [[0.12, 0.18, -0.08], [-0.08, 0.04, 0.18]],
            [[0.14, 0.16, -0.06], [-0.06, 0.03, 0.16]],
        ],
        dtype=torch.float32,
    )
    transl = torch.tensor(
        [
            [[-0.2, 0.1, 1.0], [0.3, 0.2, 1.1]],
            [[-0.1, 0.2, 1.2], [0.4, 0.1, 1.3]],
            [[-0.3, 0.0, 1.4], [0.2, 0.3, 1.5]],
        ],
        dtype=torch.float32,
    )
    kp2d = torch.zeros(length, 2, 21, 2)
    kp2d[:, 0, :, 0] = 1.0
    kp2d[:, 1, :, 0] = 6.0
    kp2d[..., 1] = 2.0
    xyzmap = torch.arange(
        depth_height * depth_width * 3,
        dtype=torch.float32,
    ).reshape(depth_height, depth_width, 3)

    return {
        "length": length,
        "image_width": width,
        "is_reconstruction_source": True,
        "handside": "left",
        "meta": {"handside": "left", "image_width": width},
        "f_imgseq": torch.stack(
            [torch.full((length, 4), 1.0), torch.full((length, 4), 2.0)],
            dim=1,
        ),
        "bbx_xys": torch.tensor(
            [[[1.0, 2.0, 2.0], [6.0, 2.0, 2.0]]] * length
        ),
        "bbx_tight_xys": torch.tensor(
            [[[1.5, 2.0, 1.0], [5.5, 2.0, 1.0]]] * length
        ),
        "kp2d": kp2d,
        "joints_3d_c": transl[:, :, None].expand(-1, -1, 21, -1).clone(),
        "joints_3d_w": (transl + 1.0)[:, :, None].expand(-1, -1, 21, -1).clone(),
        "mano_params_c": {
            "pose": pose.clone(),
            "shape": torch.arange(length * 2 * 10, dtype=torch.float32).reshape(length, 2, 10),
            "global_orient": global_orient.clone(),
            "transl": transl.clone(),
        },
        "mano_params_w": {
            "pose": pose.clone(),
            "shape": torch.arange(length * 2 * 10, dtype=torch.float32).reshape(length, 2, 10),
            "global_orient": global_orient.clone(),
            "transl": (transl + 1.0).clone(),
        },
        "mask": {
            "hand_valid_mask": torch.tensor([[True, False], [True, True], [False, True]]),
            "has_bbx_mask": torch.tensor([[True, False], [True, True], [False, True]]),
            "has_f_imgseq_mask": torch.tensor([[True, False], [True, True], [False, True]]),
            "joint_valid_mask": torch.ones(length, 2, 21, dtype=torch.bool),
        },
        "T_w2c": camera.clone(),
        "T_w2c_raw": camera.clone(),
        "R_c2gv": camera[:, :3, :3].clone(),
        "gravity_vec": torch.tensor([0.1, 0.0, -1.0]),
        "cam_angvel": compute_cam_angvel(camera[:, :3, :3]),
        "cam_tvel": compute_cam_tvel(camera[:, :3, 3]),
        "K_fullimg": torch.tensor(
            [[100.0, 0.0, 3.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]]
        ),
        "K_depth": torch.tensor(
            [[50.0, 0.0, 1.0], [0.0, 50.0, 1.0], [0.0, 0.0, 1.0]]
        ),
        "first_img": torch.arange(height * width * 3, dtype=torch.uint8).reshape(height, width, 3),
        "xyzmap": xyzmap,
    }


class HorizontalFlipTest(unittest.TestCase):
    def test_expected_slot_and_geometry_changes(self) -> None:
        original = make_sample()
        flipped = horizontal_flip_hand_sample(copy.deepcopy(original))

        torch.testing.assert_close(flipped["f_imgseq"][:, 0], original["f_imgseq"][:, 1])
        torch.testing.assert_close(flipped["f_imgseq"][:, 1], original["f_imgseq"][:, 0])
        self.assertEqual(flipped["handside"], "right")
        self.assertEqual(flipped["meta"]["handside"], "right")
        self.assertEqual(flipped["K_fullimg"][0, 2].item(), 4.0)
        self.assertEqual(flipped["K_depth"][0, 2].item(), 2.0)
        torch.testing.assert_close(
            flipped["bbx_xys"][0, :, 0],
            torch.tensor([1.0, 6.0]),
        )
        torch.testing.assert_close(
            flipped["mano_params_c"]["transl"][0, :, 0],
            torch.tensor([-0.3, 0.2]),
        )
        torch.testing.assert_close(
            flipped["first_img"],
            original["first_img"].flip(1),
        )
        expected_xyz = original["xyzmap"].flip(1).clone()
        expected_xyz[..., 0] *= -1
        torch.testing.assert_close(flipped["xyzmap"], expected_xyz)

    def test_double_flip_round_trip(self) -> None:
        original = make_sample()
        round_trip = horizontal_flip_hand_sample(
            horizontal_flip_hand_sample(copy.deepcopy(original))
        )

        exact_keys = (
            "f_imgseq",
            "bbx_xys",
            "bbx_tight_xys",
            "kp2d",
            "joints_3d_c",
            "joints_3d_w",
            "T_w2c",
            "T_w2c_raw",
            "R_c2gv",
            "gravity_vec",
            "K_fullimg",
            "K_depth",
            "first_img",
            "xyzmap",
            "cam_angvel",
            "cam_tvel",
        )
        for key in exact_keys:
            torch.testing.assert_close(round_trip[key], original[key], atol=1e-5, rtol=1e-5)
        for mano_key in ("mano_params_c", "mano_params_w"):
            torch.testing.assert_close(
                round_trip[mano_key]["shape"], original[mano_key]["shape"]
            )
            torch.testing.assert_close(
                round_trip[mano_key]["transl"], original[mano_key]["transl"]
            )
            for rotation_key in ("pose", "global_orient"):
                round_trip_rotation = axis_angle_to_matrix(
                    round_trip[mano_key][rotation_key].reshape(*round_trip[mano_key][rotation_key].shape[:-1], -1, 3)
                )
                original_rotation = axis_angle_to_matrix(
                    original[mano_key][rotation_key].reshape(*original[mano_key][rotation_key].shape[:-1], -1, 3)
                )
                torch.testing.assert_close(
                    round_trip_rotation,
                    original_rotation,
                    atol=1e-5,
                    rtol=1e-5,
                )

    def test_random_transform_scope_and_probability(self) -> None:
        transform = RandomHorizontalFlipHandSample(
            {"enabled": True, "probability": 1.0, "scope": "reconstruction"}
        )
        reconstruction = transform(make_sample())
        self.assertTrue(reconstruction["horizontal_flip_applied"])

        text_sample = make_sample()
        text_sample["is_reconstruction_source"] = False
        unchanged_features = text_sample["f_imgseq"].clone()
        text_sample = transform(text_sample)
        self.assertFalse(text_sample["horizontal_flip_applied"])
        torch.testing.assert_close(text_sample["f_imgseq"], unchanged_features)

        disabled = RandomHorizontalFlipHandSample(
            {"enabled": False, "probability": 1.0, "scope": "reconstruction"}
        )(make_sample())
        self.assertFalse(disabled["horizontal_flip_applied"])

    def test_zero_beta_eligibility_uses_only_valid_hands(self) -> None:
        transform = RandomHorizontalFlipHandSample(
            {
                "enabled": True,
                "probability": 1.0,
                "scope": "reconstruction",
                "eligible_beta_max_abs": 1.0e-6,
            }
        )

        nonzero = transform(make_sample())
        self.assertFalse(nonzero["horizontal_flip_eligible"])
        self.assertFalse(nonzero["horizontal_flip_applied"])

        zero = make_sample()
        zero["mano_params_c"]["shape"].zero_()
        zero["mano_params_w"]["shape"].zero_()
        zero = transform(zero)
        self.assertTrue(zero["horizontal_flip_eligible"])
        self.assertTrue(zero["horizontal_flip_applied"])

        invalid_nonzero = make_sample()
        invalid_nonzero["mano_params_c"]["shape"].zero_()
        invalid_nonzero["mano_params_w"]["shape"].zero_()
        invalid_nonzero["mano_params_c"]["shape"][0, 1, 0] = 10.0
        invalid_nonzero["mano_params_w"]["shape"][0, 1, 0] = 10.0
        invalid_nonzero["mask"]["hand_valid_mask"][0, 1] = False
        invalid_nonzero = transform(invalid_nonzero)
        self.assertTrue(invalid_nonzero["horizontal_flip_eligible"])
        self.assertTrue(invalid_nonzero["horizontal_flip_applied"])

    def test_flip_draw_does_not_advance_global_torch_rng(self) -> None:
        sample = make_sample()
        sample["mano_params_c"]["shape"].zero_()
        sample["mano_params_w"]["shape"].zero_()
        transform = RandomHorizontalFlipHandSample(
            {
                "enabled": True,
                "probability": 0.5,
                "scope": "reconstruction",
                "eligible_beta_max_abs": 1.0e-6,
            }
        )
        torch.manual_seed(1234)
        expected_next = torch.rand(())
        torch.manual_seed(1234)
        transform(sample)
        actual_next = torch.rand(())
        torch.testing.assert_close(actual_next, expected_next)

if __name__ == "__main__":
    unittest.main()
