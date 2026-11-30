from __future__ import annotations

import unittest

import torch

from model.utils.rotation_conversions import axis_angle_to_matrix
from script.fuse_c0_sliding_geometry import (
    blend_weights,
    fuse_mano_windows,
    relax_anchor_observation_masks,
)


def make_window(start: int, end: int, value: float) -> dict[str, object]:
    length = end - start
    pose = torch.zeros(length, 2, 45)
    pose[..., 2::3] = value
    global_orient = torch.zeros(length, 2, 3)
    global_orient[..., 2] = value
    return {
        "start": start,
        "end": end,
        "pose": pose,
        "betas": torch.full((length, 2, 10), value),
        "rotation_c0": axis_angle_to_matrix(global_orient),
        "wrist_c0": torch.full((length, 2, 3), value),
    }


class FuseC0SlidingGeometryTest(unittest.TestCase):
    def test_relaxed_anchor_masks_do_not_use_gt(self) -> None:
        sample = {
            "length": 2,
            "mask": {
                "hand_valid_mask": torch.zeros(2, 2, dtype=torch.bool),
                "has_bbx_mask": torch.zeros(2, 2, dtype=torch.bool),
            },
            "bbx_xys": torch.full((2, 2, 3), float("nan")),
            "mano_params_c": {"global_orient": torch.ones(2, 2, 3)},
        }
        relaxed = relax_anchor_observation_masks(sample)
        self.assertTrue(relaxed["mask"]["hand_valid_mask"].all())
        self.assertTrue(torch.isfinite(relaxed["bbx_xys"]).all())
        self.assertTrue(
            torch.equal(
                relaxed["mano_params_c"]["global_orient"],
                sample["mano_params_c"]["global_orient"],
            )
        )

    def test_smoothstep_has_fixed_overlap_endpoints(self) -> None:
        self.assertTrue(
            torch.allclose(
                blend_weights(4, "smoothstep"),
                torch.tensor([0.0, 7.0 / 27.0, 20.0 / 27.0, 1.0]),
            )
        )

    def test_hard_stitch_switches_to_new_window_at_start(self) -> None:
        fused, _ = fuse_mano_windows(
            [make_window(0, 4, 0.0), make_window(2, 6, 1.0)],
            source_length=6,
            blend_curve="hard",
        )
        self.assertTrue(
            torch.equal(
                fused["wrist_c0"][:, 0, 0],
                torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            )
        )

    def test_fuses_mano_trajectory_without_vertex_crossfade(self) -> None:
        fused, overlaps = fuse_mano_windows(
            [make_window(0, 4, 0.0), make_window(2, 6, 1.0)],
            source_length=6,
        )
        self.assertEqual(tuple(fused["pose"].shape), (6, 2, 45))
        self.assertTrue(
            torch.allclose(
                fused["wrist_c0"][:, 0, 0],
                torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            )
        )
        self.assertEqual(overlaps, [{"start": 2, "end": 4}])

    def test_rejects_gap(self) -> None:
        with self.assertRaisesRegex(ValueError, "Gap"):
            fuse_mano_windows(
                [make_window(0, 2, 0.0), make_window(3, 5, 1.0)],
                source_length=5,
            )


if __name__ == "__main__":
    unittest.main()
