from __future__ import annotations

import unittest

import torch

from model.mano_endecoder import rollout_delta_global_orient_prev_rotmat
from model.utils.rotation_conversions import axis_angle_to_matrix
from script.fuse_c0_sliding_predictions import (
    c0_orientations_to_camera,
    fuse_windows,
    stitch_window_prefixes,
    window_in_source_c0,
)


class ZeroRootEndecoder:
    def mano_forward(self, *, hand_pose, betas, global_orient, transl):
        batch, frames, hands = transl.shape[:3]
        return {
            "joints": torch.zeros(
                batch,
                frames,
                hands,
                1,
                3,
                dtype=transl.dtype,
                device=transl.device,
            )
        }


def make_window(start: int, end: int, value: float) -> dict:
    length = end - start
    pose = torch.full((length, 2, 45), value)
    betas = torch.full((length, 2, 10), value)
    wrist = torch.full((length, 2, 3), value)
    global_orient = torch.zeros(length, 2, 3)
    global_orient[..., 2] = value * 0.01
    rotation = axis_angle_to_matrix(global_orient)
    return {
        "start": start,
        "end": end,
        "pose": pose,
        "betas": betas,
        "wrist_c0": wrist,
        "rotation_c0": rotation,
    }


class FuseC0SlidingPredictionsTest(unittest.TestCase):
    def test_stitches_only_each_window_prefix_including_short_tail(self) -> None:
        stitched, commitments = stitch_window_prefixes(
            [
                make_window(0, 4, 0.0),
                make_window(2, 6, 10.0),
                make_window(4, 7, 20.0),
                make_window(6, 7, 30.0),
            ],
            source_length=7,
            keep_prefix=2,
            endecoder=ZeroRootEndecoder(),
        )
        self.assertTrue(
            torch.equal(
                stitched["hand_pose"][:, 0, 0],
                torch.tensor([0.0, 0.0, 10.0, 10.0, 20.0, 20.0, 30.0]),
            )
        )
        self.assertEqual(
            [(row["commit_start"], row["commit_end"]) for row in commitments],
            [(0, 2), (2, 4), (4, 6), (6, 7)],
        )

    def test_prefix_stitch_rejects_a_commit_gap(self) -> None:
        with self.assertRaisesRegex(ValueError, "next uncommitted frame"):
            stitch_window_prefixes(
                [make_window(0, 4, 0.0), make_window(3, 6, 1.0)],
                source_length=6,
                keep_prefix=2,
                endecoder=ZeroRootEndecoder(),
            )

    def test_prefix_stitch_rebuilds_adjacent_rotation_across_seams(self) -> None:
        stitched, _ = stitch_window_prefixes(
            [
                make_window(0, 4, 0.0),
                make_window(2, 5, 10.0),
                make_window(4, 5, 20.0),
            ],
            source_length=5,
            keep_prefix=2,
            endecoder=ZeroRootEndecoder(),
        )
        reconstructed = rollout_delta_global_orient_prev_rotmat(
            stitched["delta_global_orient_prev"].unsqueeze(0),
            stitched["global_orient_c0"][0].unsqueeze(0),
        )[0]
        self.assertTrue(
            torch.allclose(
                reconstructed,
                axis_angle_to_matrix(stitched["global_orient_c0"]),
                atol=1e-6,
            )
        )

    def test_fuses_any_number_of_ordered_overlapping_windows(self) -> None:
        fused = fuse_windows(
            [make_window(0, 4, 0.0), make_window(2, 6, 10.0), make_window(4, 8, 20.0)],
            source_length=8,
            endecoder=ZeroRootEndecoder(),
        )
        self.assertEqual(tuple(fused["hand_pose"].shape), (8, 2, 45))
        self.assertEqual(tuple(fused["transl_c0"].shape), (8, 2, 3))
        self.assertTrue(torch.allclose(fused["hand_pose"][:, 0, 0], torch.tensor(
            [0.0, 0.0, 0.0, 10.0, 10.0, 20.0, 20.0, 20.0]
        )))
        self.assertTrue(torch.allclose(fused["transl_c0"], fused["wrist_c0"]))

    def test_rejects_a_coverage_gap(self) -> None:
        with self.assertRaisesRegex(ValueError, "Gap"):
            fuse_windows(
                [make_window(0, 3, 0.0), make_window(4, 7, 1.0)],
                source_length=7,
                endecoder=ZeroRootEndecoder(),
            )

    def test_window_orientation_uses_predicted_anchor_without_gt_anchor(self) -> None:
        frames = 3
        delta = torch.zeros(frames, 2, 3)
        delta[1:, :, 2] = 0.1
        sample = {
            "window_start": 0,
            "window_end": frames,
            "T_w2c_raw": torch.eye(4).repeat(frames, 1, 1),
            "mask": {
                "hand_valid_mask": torch.ones(frames, 2, dtype=torch.bool),
                "has_bbx_mask": torch.ones(frames, 2, dtype=torch.bool),
                "has_f_imgseq_mask": torch.ones(frames, 2, dtype=torch.bool),
            },
            "bbx_xys": torch.ones(frames, 2, 3),
        }
        prediction = {
            "decode_dict": {
                "hand_pose": torch.zeros(frames, 2, 45),
                "betas": torch.zeros(frames, 2, 10),
                "transl_c0": torch.zeros(frames, 2, 3),
                "delta_global_orient_prev": delta,
                "global_orient_c": torch.zeros(frames, 2, 3),
            },
            "pred_mano_params_c": {
                "transl": torch.tensor([[[0.0, 0.0, 1.0]] * 2] * frames),
            },
        }
        result = window_in_source_c0(
            sample,
            prediction,
            sample["T_w2c_raw"],
            ZeroRootEndecoder(),
            anchor_source="pred",
        )
        self.assertEqual(tuple(result["rotation_c0"].shape), (frames, 2, 3, 3))
        self.assertTrue(torch.allclose(result["rotation_c0"][0], torch.eye(3).repeat(2, 1, 1)))

    def test_source_c0_orientation_is_transformed_to_each_camera(self) -> None:
        extrinsics = torch.eye(4).repeat(2, 1, 1)
        angle = torch.tensor(torch.pi / 2)
        camera_aa = torch.tensor([0.0, 0.0, angle])
        extrinsics[1, :3, :3] = axis_angle_to_matrix(camera_aa)
        c0 = torch.zeros(2, 2, 3)
        camera = c0_orientations_to_camera(c0, extrinsics)
        self.assertTrue(torch.allclose(camera[0], torch.zeros(2, 3), atol=1e-6))
        expected = camera_aa.repeat(2, 1)
        self.assertTrue(torch.allclose(camera[1], expected, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
