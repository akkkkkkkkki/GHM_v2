from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from hand_eval.generation.adapters import ManifestEntry, load_entry, load_h5_ground_truth
from hand_eval.generation.rotations import axis_angle_to_matrix


class FakeManoDecoder:
    @staticmethod
    def decode_local_dual(pose: np.ndarray, shape: np.ndarray) -> np.ndarray:
        return np.zeros((len(pose), 2, 21, 3), dtype=np.float64)

    @staticmethod
    def decode_local_right(pose: np.ndarray, shape: np.ndarray) -> np.ndarray:
        return np.zeros((len(pose), 21, 3), dtype=np.float64)


def make_h5(path: Path, frames: int = 5, *, with_object: bool = True) -> None:
    with h5py.File(path, "w") as handle:
        for group_name in ("mano_params_c", "mano_params_w"):
            group = handle.create_group(group_name)
            group.create_dataset(
                "pose", data=np.zeros((frames, 2, 45), dtype=np.float32)
            )
            group.create_dataset(
                "shape", data=np.zeros((frames, 2, 10), dtype=np.float32)
            )
            group.create_dataset(
                "global_orient", data=np.zeros((frames, 2, 3), dtype=np.float32)
            )
            transl = np.zeros((frames, 2, 3), dtype=np.float32)
            transl[..., 2] = 1.0
            group.create_dataset("transl", data=transl)
        handle.create_dataset(
            "T_w2c_raw", data=np.broadcast_to(np.eye(4), (frames, 4, 4)).copy()
        )
        mask = handle.create_group("mask")
        mask.create_dataset("hand_valid_mask", data=np.ones((frames, 2), dtype=bool))
        handle.create_dataset("first_img", data=np.zeros((10, 20, 3), dtype=np.uint8))
        xyzmap = np.zeros((5, 10, 3), dtype=np.float32)
        xyzmap[..., 2] = 1.0
        xyzmap[2, 5] = np.asarray([0.1, 0.0, 1.0])
        handle.create_dataset("xyzmap", data=xyzmap)
        if with_object:
            handle.create_dataset(
                "object_coord_ratio", data=np.asarray([0.5, 0.5], dtype=np.float32)
            )


def entry(**kwargs) -> ManifestEntry:
    return ManifestEntry.from_mapping(kwargs)


class GenerationAdaptersTest(unittest.TestCase):
    def test_gt_camera_transform_rotates_nonzero_mano_root(self) -> None:
        # MANO's local wrist is not the origin. Its hand-global rotation pivots
        # around that wrist, whereas a camera rotation acts around the origin.
        local = np.zeros((2, 21, 3), dtype=np.float64)
        local[0, :, 0] = -0.09
        local[1, :, 0] = 0.10
        local[:, 1:, 1] = np.linspace(0.005, 0.05, 20)

        class NonzeroRootDecoder:
            @staticmethod
            def decode_local_dual(pose, shape):
                return np.broadcast_to(local, (len(pose), *local.shape)).copy()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "moving_camera.h5"
            make_h5(path, frames=3)
            camera = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
            # Nonidentity first camera also checks the multiplication order.
            camera[:, :3, :3] = axis_angle_to_matrix(
                np.asarray([[0.0, 0.0, 0.3], [0.2, 0.0, 0.8], [0.0, -0.4, 1.0]])
            )
            camera[:, :3, 3] = [[1.0, 0.2, 0.0], [1.1, 0.1, 0.1], [1.2, 0.0, 0.2]]
            angles = np.zeros((3, 2, 3)); angles[..., 2] = 0.4
            translations = np.zeros((3, 2, 3)); translations[..., 2] = 0.7
            with h5py.File(path, "r+") as handle:
                handle["T_w2c_raw"][:] = camera
                handle["mano_params_c/global_orient"][:] = angles
                handle["mano_params_c/transl"][:] = translations
                angles = handle["mano_params_c/global_orient"][:]
                translations = handle["mano_params_c/transl"][:]
            hand_rotation = axis_angle_to_matrix(angles)
            expected = np.empty((3, 2, 21, 3))
            expected_orient = np.empty((3, 2, 3, 3))
            for frame in range(3):
                transform = camera[0] @ np.linalg.inv(camera[frame])
                for hand in range(2):
                    wrist = local[hand, 0]
                    camera_joints = (local[hand] - wrist) @ hand_rotation[frame, hand].T + wrist + translations[frame, hand]
                    expected[frame, hand] = camera_joints @ transform[:3, :3].T + transform[:3, 3]
                    expected_orient[frame, hand] = transform[:3, :3] @ hand_rotation[frame, hand]
            for start in (0, 1):
                with self.subTest(start_frame=start):
                    result = load_h5_ground_truth(path, condition_id="test", fps=30,
                        decoder=NonzeroRootDecoder(), start_frame=start)
                    np.testing.assert_allclose(result.joints_m, expected[start:], atol=1e-12)
                    np.testing.assert_allclose(result.global_orient, expected_orient[start:], atol=1e-12)

    def test_genhand_cam0_rollout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "seq_1.h5"
            output = root / "predict_output.pt"
            make_h5(h5_path)
            velocity = torch.zeros(5, 2, 3)
            velocity[1:, :, 0] = 0.01
            torch.save(
                {
                    "sample_path": str(h5_path),
                    "decode_dict": {
                        "hand_pose": torch.zeros(5, 2, 45),
                        "betas": torch.zeros(5, 2, 10),
                        "delta_global_orient_c0": torch.zeros(5, 2, 3),
                        "transl_vel_c0": velocity,
                    },
                },
                output,
            )
            manifest_entry = entry(
                method="genhand",
                condition_id="seq_1",
                rollout_id="0",
                adapter="genhand_pt",
                prediction_path=str(output),
                fps=30,
            )
            prediction, gt = load_entry(manifest_entry, FakeManoDecoder())
            np.testing.assert_allclose(
                prediction.wrist_m[:, 0, 0], np.arange(5) * 0.01, atol=1e-8
            )
            np.testing.assert_allclose(prediction.wrist_m[:, :, 2], 1.0)
            np.testing.assert_allclose(gt.wrist_m[:, :, 2], 1.0)

    def test_genhand_absolute_cam0_translation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "seq_1.h5"
            output = root / "predict_output.pt"
            make_h5(h5_path)
            translation = torch.zeros(5, 2, 3)
            translation[..., 0] = torch.arange(5)[:, None] * 0.02
            translation[..., 2] = 1.0
            torch.save(
                {
                    "sample_path": str(h5_path),
                    "decode_dict": {
                        "hand_pose": torch.zeros(5, 2, 45),
                        "betas": torch.zeros(5, 2, 10),
                        "global_orient_c0": torch.zeros(5, 2, 3),
                        "transl_c0": translation,
                    },
                },
                output,
            )
            manifest_entry = entry(
                method="genhand",
                condition_id="seq_1",
                rollout_id="0",
                adapter="genhand_pt",
                prediction_path=str(output),
                fps=30,
            )
            prediction, _ = load_entry(manifest_entry, FakeManoDecoder())
            np.testing.assert_allclose(
                prediction.wrist_m[:, 0, 0], np.arange(5) * 0.02, atol=1e-8
            )
            np.testing.assert_allclose(prediction.wrist_m[..., 2], 1.0)

    def test_genhand_allows_explicit_object_free_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "seq_1.h5"
            output = root / "predict_output.pt"
            make_h5(h5_path, with_object=False)
            torch.save(
                {
                    "sample_path": str(h5_path),
                    "decode_dict": {
                        "hand_pose": torch.zeros(5, 2, 45),
                        "betas": torch.zeros(5, 2, 10),
                        "delta_global_orient_c0": torch.zeros(5, 2, 3),
                        "transl_vel_c0": torch.zeros(5, 2, 3),
                    },
                },
                output,
            )
            manifest_entry = entry(
                method="genhand",
                condition_id="seq_1",
                rollout_id="0",
                adapter="genhand_pt",
                prediction_path=str(output),
                fps=30,
                allow_missing_object_point=True,
            )
            prediction, gt = load_entry(manifest_entry, FakeManoDecoder())
            self.assertIsNone(prediction.object_point_m)
            self.assertIsNone(gt.object_point_m)

    def test_mdm_fixed_camera_params(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "seq_2.h5"
            output = root / "mano_prediction_and_gt.pt"
            make_h5(h5_path)
            params = {
                "pose": torch.zeros(1, 5, 2, 45),
                "shape": torch.zeros(1, 5, 2, 10),
                "global_orient": torch.zeros(1, 5, 2, 3),
                "transl": torch.zeros(1, 5, 2, 3),
            }
            params["transl"][..., 2] = 1.0
            torch.save(
                {
                    "prediction_mano_c0": params,
                    "ground_truth_mano_c0": params,
                    "source_path": str(h5_path),
                },
                output,
            )
            manifest_entry = entry(
                method="mdm",
                condition_id="seq_2",
                rollout_id="seed_0",
                adapter="mdm_pt",
                prediction_path=str(output),
                fps=30,
                gt_source="artifact",
            )
            prediction, gt = load_entry(manifest_entry, FakeManoDecoder())
            np.testing.assert_allclose(prediction.wrist_m, gt.wrist_m)
            np.testing.assert_allclose(prediction.wrist_m[..., 2], 1.0)

    def test_latentact_is_right_only_and_uses_reference_translation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "seq_3.h5"
            output = root / "predicted_motion.npy"
            make_h5(h5_path)
            motion = np.zeros((1, 5, 70), dtype=np.float32)
            motion[..., 58:61] = np.asarray([0.0, 0.0, 1.0])
            motion[..., 61:67] = np.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            motion[..., 67:70] = np.asarray([0.1, 0.0, 0.0])
            np.save(output, motion)
            np.save(root / "contact_point_3d.npy", np.asarray([0.1, 0.0, 1.0]))
            (root / "metadata.json").write_text(
                json.dumps({"h5": str(h5_path)}), encoding="utf-8"
            )
            manifest_entry = entry(
                method="latentact",
                condition_id="seq_3",
                rollout_id="seed_0",
                adapter="latentact_npy",
                prediction_path=str(output),
                fps=5,
            )
            prediction, _ = load_entry(manifest_entry, FakeManoDecoder())
            self.assertFalse(prediction.hand_valid[:, 0].any())
            self.assertTrue(prediction.hand_valid[:, 1].all())
            np.testing.assert_allclose(
                prediction.wrist_m[:, 1],
                np.broadcast_to(np.asarray([0.1, 0.0, 1.0]), (5, 3)),
            )

    def test_latentact_rejects_silent_per_frame_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "seq_4.h5"
            output = root / "predicted_motion.npy"
            offset = root / "offset.npy"
            make_h5(h5_path)
            motion = np.zeros((1, 5, 70), dtype=np.float32)
            motion[..., 58:61] = np.asarray([0.0, 0.0, 1.0])
            motion[..., 61:67] = np.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            np.save(output, motion)
            np.save(offset, np.zeros((5, 3), dtype=np.float32))
            (root / "metadata.json").write_text(
                json.dumps({"h5": str(h5_path)}), encoding="utf-8"
            )
            manifest_entry = entry(
                method="latentact",
                condition_id="seq_4",
                rollout_id="seed_0",
                adapter="latentact_npy",
                prediction_path=str(output),
                fps=5,
                object_point_m=[0.1, 0.0, 1.0],
                translation_offset_path=str(offset),
            )
            with self.assertRaisesRegex(ValueError, "Per-frame alignment is rejected"):
                load_entry(manifest_entry, FakeManoDecoder())

    def test_latentact_chunk_concat_supports_overlapping_tail_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "seq_5.h5"
            output = root / "window_predicted_motion.npy"
            make_h5(h5_path, frames=5)
            motion = np.zeros((2, 3, 70), dtype=np.float32)
            motion[:, :, 58:61] = np.asarray([0.0, 0.0, 1.0])
            motion[:, :, 61:67] = np.asarray(
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            )
            motion[0, :, 67] = 0.1
            motion[1, :, 67] = 0.2
            np.save(output, motion)
            np.save(root / "window_starts.npy", np.asarray([0, 2]))
            np.save(root / "target_segments.npy", np.asarray([[0, 3], [3, 5]]))
            transforms = np.broadcast_to(np.eye(4), (5, 4, 4)).copy()
            transforms[2, 0, 3] = 1.0
            np.save(root / "camera_transforms.npy", transforms)
            (root / "metadata.json").write_text(
                json.dumps(
                    {
                        "protocol": "latentact_full_action_direct_chunk_v1",
                        "h5": str(h5_path),
                        "use_predicted_camera_rotation": True,
                    }
                ),
                encoding="utf-8",
            )
            manifest_entry = entry(
                method="latentact_chunk_concat",
                condition_id="seq_5",
                rollout_id="seed_0",
                adapter="latentact_chunk_npy",
                prediction_path=str(output),
                fps=30,
            )
            prediction, _ = load_entry(manifest_entry, FakeManoDecoder())
            self.assertEqual(prediction.num_frames, 5)
            self.assertFalse(prediction.hand_valid[:, 0].any())
            self.assertTrue(prediction.hand_valid[:, 1].all())
            np.testing.assert_allclose(
                prediction.wrist_m[:, 1, 0],
                np.asarray([0.1, 0.1, 0.1, -0.8, -0.8]),
                atol=1e-7,
            )
            np.testing.assert_allclose(prediction.wrist_m[:, 1, 2], 1.0)


if __name__ == "__main__":
    unittest.main()
