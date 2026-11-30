"""Regression tests for the Xperience-10M action auditor."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.audit_xperience10m import (  # noqa: E402
    AuditOptions,
    _rotation_matrix_valid,
    audit_episode,
    resolve_frame_reference,
    summarize_audit,
)


def _dataset(handle: h5py.File, path: str, value) -> None:
    group_path, name = path.rsplit("/", 1)
    group = handle.require_group(group_path)
    group.create_dataset(name, data=value)


def make_episode(
    root: Path,
    *,
    include_slam: bool = True,
    valid_mano_frames: int = 10,
    hand_x: float = 0.0,
) -> Path:
    episode = root / "00000000-0000-0000-0000-000000000001" / "ep1"
    episode.mkdir(parents=True)
    (episode / "stereo_left.mp4").write_bytes(b"test")
    num_frames = 10
    timestamps = 10_000_000_000_000 + np.arange(num_frames, dtype=np.int64) * 50_000_000
    identity = np.eye(3, dtype=np.float32)
    caption = {
        "config": {"Main Task": "Test task", "total_frames": num_frames},
        "segments": [
            {
                "segment_id": 7,
                "Sub Task": "Test subtask",
                "Current Action": [
                    {
                        "label": "Move object",
                        "description": "Move the object.",
                        "start_frame": int(timestamps[2]),
                        "end_frame": int(timestamps[6]),
                    },
                    {
                        "label": "Index interval",
                        "start_frame": 0,
                        "end_frame": 1,
                    },
                ],
            }
        ],
    }
    with h5py.File(episode / "annotation.hdf5", "w") as handle:
        handle.create_dataset("caption", data=json.dumps(caption))
        _dataset(handle, "video/frame_number", np.arange(num_frames, dtype=np.int64))
        _dataset(handle, "video/device_timestamp", timestamps.astype("S14"))
        _dataset(handle, "video/length_sec", np.float64(num_frames / 20.0))
        _dataset(handle, "calibration/cam01/K", [200.0, 200.0, 256.0, 256.0])
        _dataset(handle, "calibration/cam01/T_c0_b", np.eye(4))
        _dataset(handle, "depth/depth", np.ones((num_frames, 256, 256), dtype=np.float32))
        _dataset(handle, "depth/scale", np.float64(0.5))
        if include_slam:
            quaternion = np.zeros((num_frames, 4), dtype=np.float64)
            quaternion[:, 0] = 1.0
            _dataset(handle, "slam/quat_wxyz", quaternion)
            _dataset(handle, "slam/trans_xyz", np.zeros((num_frames, 3)))
            _dataset(handle, "slam/frame_names", timestamps.astype("S14"))
        joints = np.zeros((num_frames, 21, 3), dtype=np.float32)
        joints[..., 0] = hand_x
        joints[..., 2] = 1.0
        translation = np.zeros((num_frames, 3), dtype=np.float32)
        translation[:valid_mano_frames, 2] = 1.0
        global_orient = np.broadcast_to(identity, (num_frames, 3, 3)).reshape(num_frames, 9)
        pose = np.broadcast_to(identity, (num_frames, 15, 3, 3)).reshape(num_frames, 135)
        for side in ("left", "right"):
            _dataset(handle, f"hand_mocap/{side}_joints_3d", joints)
            _dataset(handle, f"hand_mocap/{side}_mano_hand_betas", np.zeros((num_frames, 10)))
            _dataset(handle, f"hand_mocap/{side}_mano_hand_global_orient", global_orient)
            _dataset(handle, f"hand_mocap/{side}_mano_hand_pose", pose)
            _dataset(handle, f"hand_mocap/{side}_translation", translation)
    return episode


class XperienceAuditTest(unittest.TestCase):
    def test_timestamp_and_frame_index_actions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = make_episode(root)
            result = audit_episode(
                (str(episode), AuditOptions(root=str(root), numeric_mode="mano"))
            )
            record = result["episode"]
            self.assertTrue(record["rgbd_hand_core_complete"])
            self.assertTrue(record["motion_core_complete"])
            self.assertTrue(record["camera_intrinsics_complete"])
            self.assertTrue(record["camera_extrinsics_complete"])
            self.assertTrue(record["packaging_fields_complete"])
            self.assertFalse(record["full_schema_complete"])
            self.assertEqual(record["num_frames"], 10)
            self.assertAlmostEqual(record["fps"], 20.0)
            self.assertEqual(record["mapped_actions"], 2)
            self.assertEqual(record["union_action_frames"], 7)
            actions = result["actions"]
            self.assertEqual(actions[0]["num_frames"], 5)
            self.assertEqual(actions[0]["start_frame"], 2)
            self.assertEqual(actions[0]["end_frame_inclusive"], 6)
            self.assertEqual(actions[0]["mapping_mode"], "timestamp_nearest")
            self.assertEqual(actions[1]["num_frames"], 2)
            self.assertEqual(actions[1]["mapping_mode"], "frame_index")
            self.assertEqual(actions[0]["any_hand_valid_fraction"], 1.0)
            self.assertTrue(actions[0]["packable_mano_ge_0_50"])

    def test_missing_slam_is_rgbd_usable_but_has_no_motion_core(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = make_episode(root, include_slam=False)
            result = audit_episode(
                (str(episode), AuditOptions(root=str(root), numeric_mode="joints"))
            )
            self.assertTrue(result["episode"]["rgbd_hand_core_complete"])
            self.assertTrue(result["episode"]["scene_core_complete"])
            self.assertFalse(result["episode"]["motion_core_complete"])
            self.assertFalse(result["episode"]["camera_extrinsics_complete"])
            self.assertFalse(result["episode"]["packaging_fields_complete"])
            self.assertFalse(result["actions"][0]["packable_mano_ge_0_50"])
            summary = summarize_audit(
                root,
                [result["episode"]],
                result["actions"],
                "joints",
                (1, 5, 6),
                0.1,
            )
            self.assertEqual(
                summary["actions"]["candidate_counts_by_min_frames"]["5"][
                    "rgbd_hand_core_complete"
                ],
                1,
            )
            self.assertEqual(
                summary["actions"]["candidate_counts_by_min_frames"]["5"][
                    "motion_core_complete"
                ],
                0,
            )

    def test_rejects_action_below_half_valid_mano(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = make_episode(root, valid_mano_frames=4)
            result = audit_episode(
                (str(episode), AuditOptions(root=str(root), numeric_mode="mano"))
            )
            action = result["actions"][0]
            self.assertAlmostEqual(action["any_hand_valid_fraction"], 0.4)
            self.assertFalse(action["packable_mano_ge_0_50"])

    def test_hand_may_be_outside_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = make_episode(root, hand_x=1000.0)
            result = audit_episode(
                (str(episode), AuditOptions(root=str(root), numeric_mode="mano"))
            )
            action = result["actions"][0]
            self.assertEqual(action["any_hand_valid_fraction"], 1.0)
            self.assertTrue(action["packable_mano_ge_0_50"])

    def test_rejects_invalid_camera_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = make_episode(root)
            with h5py.File(episode / "annotation.hdf5", "r+") as handle:
                handle["calibration/cam01/K"][0] = 0.0
                handle["slam/quat_wxyz"][:] = 0.0
            result = audit_episode(
                (str(episode), AuditOptions(root=str(root), numeric_mode="mano"))
            )
            record = result["episode"]
            self.assertFalse(record["camera_intrinsics_complete"])
            self.assertFalse(record["camera_extrinsics_complete"])
            self.assertFalse(record["packaging_fields_complete"])

    def test_nearest_timestamp_tie_prefers_earlier_frame(self) -> None:
        timestamps = np.asarray([100, 200], dtype=np.int64)
        index, error, mode = resolve_frame_reference(150, timestamps, 2)
        self.assertEqual(index, 0)
        self.assertEqual(error, 50)
        self.assertEqual(mode, "timestamp_nearest")

    def test_rotation_validity(self) -> None:
        valid = np.stack([np.eye(3), np.eye(3)]).astype(np.float32)
        invalid = valid.copy()
        invalid[1, 0, 0] = 2.0
        np.testing.assert_array_equal(_rotation_matrix_valid(valid), [True, True])
        np.testing.assert_array_equal(_rotation_matrix_valid(invalid), [True, False])


if __name__ == "__main__":
    unittest.main()
