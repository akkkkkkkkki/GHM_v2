from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

from script.fix_hot3d_left_refit_world_camera import (
    CHANGED_DATASETS,
    OrientationConsistencyError,
    SCHEMA,
    convert_one,
    dataset_names,
    project_points,
    validate_output,
)


class FakeManoLayer:
    def __init__(self, shape_x_sign: float = 1.0) -> None:
        self.shape_x_sign = shape_x_sign
        joints = torch.linspace(-0.04, 0.06, 21 * 3).reshape(21, 3)
        verts = torch.linspace(-0.08, 0.09, 778 * 3).reshape(778, 3)
        self.joints = joints
        self.verts = verts

    def __call__(self, pose: torch.Tensor, beta: torch.Tensor) -> SimpleNamespace:
        rotation = axis_angle_to_matrix(pose[:, :3])
        pose_shift = pose[:, 3:6] * torch.tensor(
            [0.01, -0.02, 0.03], dtype=pose.dtype
        )
        shape_shift = beta[:, :3] * torch.tensor(
            [0.012 * self.shape_x_sign, -0.006, 0.003], dtype=beta.dtype
        )
        delta = pose_shift + shape_shift
        joints = torch.einsum(
            "fij,fkj->fki", rotation, self.joints[None] + delta[:, None]
        )
        verts = torch.einsum(
            "fij,fkj->fki", rotation, self.verts[None] + delta[:, None]
        )
        return SimpleNamespace(joints=joints, verts=verts)


def make_fixture(path: Path, layer: FakeManoLayer) -> None:
    frames = 3
    valid = np.asarray([[True, True], [False, True], [True, False]], dtype=bool)
    R_w2c = axis_angle_to_matrix(
        torch.tensor([[0.0, 0.1, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, -0.08]])
    )
    go_w = torch.tensor([[0.1, -0.2, 0.05], [0.0, 0.2, 0.0], [-0.1, 0.05, 0.2]])
    go_c = matrix_to_axis_angle(R_w2c @ axis_angle_to_matrix(go_w)).numpy()
    pose = np.linspace(-0.2, 0.2, frames * 45, dtype=np.float32).reshape(frames, 45)
    beta = np.linspace(-0.5, 0.4, 10, dtype=np.float32)
    transl_c = np.asarray(
        [[0.1, -0.2, 0.8], [0.0, 0.0, 0.9], [-0.15, 0.08, 1.1]],
        dtype=np.float32,
    )
    T = np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1))
    T[:, :3, :3] = R_w2c.numpy()
    T[:, :3, 3] = np.asarray(
        [[0.2, 0.0, 0.1], [-0.1, 0.02, 0.03], [0.04, -0.03, 0.2]],
        dtype=np.float32,
    )
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs["hot3d_left_beta_refit_schema"] = (
            "hot3d_left_beta_corrected_to_legacy_v1"
        )
        h5_file.attrs["hot3d_left_beta_refit_mapping_sha256"] = "a" * 64
        h5_file.create_dataset("T_w2c_raw", data=T)
        h5_file.create_dataset(
            "K_fullimg",
            data=np.asarray([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        )
        h5_file.create_dataset("kp2d", data=np.full((frames, 2, 21, 2), 7.0, dtype=np.float32))
        h5_file.create_dataset("bbx_tight_xys", data=np.full((frames, 2, 3), 8.0, dtype=np.float32))
        h5_file.create_dataset("bbx_xys", data=np.full((frames, 2, 3), 9.0, dtype=np.float32))
        h5_file.create_dataset("unrelated", data=np.arange(12, dtype=np.int16))
        masks = h5_file.create_group("mask")
        masks.create_dataset("hand_valid_mask", data=valid)
        masks.create_dataset("has_bbx_mask", data=np.ones((frames, 2), dtype=bool))
        meta = h5_file.create_group("meta")
        meta.create_dataset("raw_frame_ids", data=np.asarray([10, 20, 30], dtype=np.int64))
        meta.create_dataset("raw_timestamp_ns", data=np.asarray([100, 200, 300], dtype=np.int64))
        for coord in ("w", "c"):
            group = h5_file.create_group(f"mano_params_{coord}")
            global_values = np.zeros((frames, 2, 3), dtype=np.float32)
            global_values[:, 0] = go_w.numpy() if coord == "w" else go_c
            global_values[:, 1] = 0.17
            group.create_dataset("global_orient", data=global_values)
            pose_values = np.zeros((frames, 2, 45), dtype=np.float32)
            pose_values[:, 0] = pose
            pose_values[:, 1] = -0.13
            group.create_dataset("pose", data=pose_values)
            beta_values = np.zeros((frames, 2, 10), dtype=np.float32)
            beta_values[:, 0] = beta
            beta_values[:, 1] = 0.21
            group.create_dataset("shape", data=beta_values)
            transl_values = np.full((frames, 2, 3), -0.4, dtype=np.float32)
            transl_values[:, 0] = transl_c if coord == "c" else transl_c + 0.0307
            group.create_dataset("transl", data=transl_values)


class Hot3dLeftRefitWorldCameraTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.refit = self.root / "refit" / "train" / "seq_222.h5"
        self.original = self.root / "original" / "train" / "seq_222.h5"
        self.output = self.root / "output" / "train" / "seq_222.h5"
        self.refit.parent.mkdir(parents=True)
        self.original.parent.mkdir(parents=True)
        self.legacy_layer = FakeManoLayer(shape_x_sign=1.0)
        self.corrected_layer = FakeManoLayer(shape_x_sign=-1.0)
        make_fixture(self.refit, self.legacy_layer)
        shutil.copy2(self.refit, self.original)
        with h5py.File(self.original, "r+") as original:
            raw_beta = np.linspace(-0.2, 0.7, 10, dtype=np.float32)
            original["mano_params_w/shape"][:, 0] = raw_beta
            original["mano_params_c/shape"][:, 0] = raw_beta
            original["mano_params_w/transl"][:, 0] = np.asarray(
                [[0.03, -0.05, 0.4], [0.02, 0.01, 0.5], [-0.04, 0.06, 0.7]],
                dtype=np.float32,
            )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_repairs_all_and_only_valid_left_targets(self) -> None:
        result = convert_one(
            self.refit,
            self.original,
            self.output,
            split="train",
            legacy_layer=self.legacy_layer,
            corrected_layer=self.corrected_layer,
        )
        self.assertEqual(result["valid_left_frames"], 2)
        self.assertLess(result["validation"]["world_to_camera_wrist_max_m"], 1e-5)
        self.assertLess(result["validation"]["world_to_camera_joint_max_m"], 1e-5)
        self.assertLess(result["validation"]["world_to_camera_vertex_max_m"], 1e-5)
        self.assertLess(result["validation"]["world_wrist_anchor_max_m"], 1e-6)
        self.assertLess(result["validation"]["camera_wrist_anchor_max_m"], 1e-6)
        self.assertGreater(result["validation"]["camera_geometry_delta_max_m"], 1e-4)

        with h5py.File(self.refit, "r") as before, h5py.File(self.output, "r") as after:
            self.assertEqual(after.attrs["hot3d_left_refit_consistency_schema"], SCHEMA)
            valid = np.asarray(before["mask/hand_valid_mask"][:, 0], dtype=bool)
            for name in dataset_names(before):
                old = np.asarray(before[name])
                new = np.asarray(after[name])
                if name not in CHANGED_DATASETS:
                    np.testing.assert_array_equal(old, new)
                elif old.ndim >= 2 and old.shape[1] == 2:
                    np.testing.assert_array_equal(old[:, 1], new[:, 1])
                    np.testing.assert_array_equal(old[~valid, 0], new[~valid, 0])
            np.testing.assert_array_equal(
                before["mano_params_c/shape"], after["mano_params_c/shape"]
            )
            np.testing.assert_array_equal(
                before["mano_params_w/pose"], after["mano_params_w/pose"]
            )

    def test_reports_orientation_anomaly_without_output(self) -> None:
        with h5py.File(self.refit, "r+") as h5_file:
            h5_file["mano_params_c/global_orient"][0, 0] += np.asarray(
                [0.02, 0.0, 0.0], dtype=np.float32
            )
        with h5py.File(self.original, "r+") as h5_file:
            h5_file["mano_params_c/global_orient"][0, 0] += np.asarray(
                [0.02, 0.0, 0.0], dtype=np.float32
            )
        with self.assertRaisesRegex(OrientationConsistencyError, "orientations were not modified"):
            convert_one(
                self.refit,
                self.original,
                self.output,
                split="train",
                legacy_layer=self.legacy_layer,
                corrected_layer=self.corrected_layer,
            )
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
