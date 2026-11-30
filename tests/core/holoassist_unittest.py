"""Focused regression tests for the HoloAssist packaging primitives."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.holoassist import (  # noqa: E402
    MIRROR_X,
    every_frame_has_valid_hand,
    is_correct_event,
    mirror_conjugate_rotations,
    output_pose_rows,
    source_frame_indices,
    valid_hamer_side,
)


def hamer_frame(beta_norm: float = 0.0) -> dict[str, object]:
    beta = np.zeros((1, 10), dtype=np.float32)
    beta[0, 0] = beta_norm
    payload = {
        "thetas": np.broadcast_to(
            np.eye(3, dtype=np.float32),
            (1, 16, 3, 3),
        ).copy(),
        "betas": beta,
        "cam_t": np.zeros((1, 3), dtype=np.float32),
        "joints": np.zeros((1, 21, 3), dtype=np.float32),
        "verts": np.zeros((1, 778, 3), dtype=np.float32),
    }
    return {"left": payload}


class HoloAssistPrimitiveTest(unittest.TestCase):
    def test_every_frame_requires_at_least_one_valid_side(self) -> None:
        self.assertTrue(
            every_frame_has_valid_hand(
                np.asarray([[True, False], [False, True], [True, True]])
            )
        )
        self.assertFalse(
            every_frame_has_valid_hand(
                np.asarray([[True, False], [False, False], [False, True]])
            )
        )

    def test_correct_action_does_not_accept_corrected_wrong_action(self) -> None:
        correct = {"attributes": {"Action Correctness": "Correct Action"}}
        corrected_wrong = {
            "attributes": {
                "Action Correctness": "Wrong Action, corrected by instructor verbally"
            }
        }
        self.assertTrue(is_correct_event(correct))
        self.assertFalse(is_correct_event(corrected_wrong))

    def test_fixed_30hz_timeline_and_source_mapping(self) -> None:
        rows = output_pose_rows(7.1, 4, 30.0)
        np.testing.assert_array_equal(rows, [213, 214, 215, 216])
        source = source_frame_indices(rows, source_fps=29.83)
        np.testing.assert_array_equal(source, [212, 213, 214, 215])

    def test_mirror_conjugation_is_a_proper_rotation(self) -> None:
        angle = np.deg2rad(37.0)
        rotation = np.asarray(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        rotations = np.broadcast_to(rotation, (16, 3, 3)).copy()
        mirrored = mirror_conjugate_rotations(rotations)
        np.testing.assert_allclose(
            mirrored,
            MIRROR_X @ rotations @ MIRROR_X,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            mirrored @ np.swapaxes(mirrored, -1, -2),
            np.broadcast_to(np.eye(3), mirrored.shape),
            atol=1e-6,
        )
        np.testing.assert_allclose(np.linalg.det(mirrored), 1.0, atol=1e-6)
        point = np.asarray([0.2, -0.4, 0.7], dtype=np.float32)
        np.testing.assert_allclose(
            mirrored[0] @ (MIRROR_X @ point),
            MIRROR_X @ (rotation @ point),
            atol=1e-7,
        )

    def test_independent_side_validity_and_beta_guard(self) -> None:
        frame = hamer_frame(beta_norm=0.49)
        self.assertTrue(valid_hamer_side(frame, "left", max_beta_norm=0.5))
        self.assertFalse(valid_hamer_side(frame, "right", max_beta_norm=0.5))
        frame = hamer_frame(beta_norm=0.51)
        self.assertFalse(valid_hamer_side(frame, "left", max_beta_norm=0.5))
        self.assertTrue(valid_hamer_side(frame, "left", max_beta_norm=None))


if __name__ == "__main__":
    unittest.main()
