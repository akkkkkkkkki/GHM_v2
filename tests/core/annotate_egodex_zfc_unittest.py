#!/usr/bin/env python3

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.annotate_egodex_zfc import (
    ApiWindow,
    FrameRef,
    ResizeInfo,
    SequenceInfo,
    build_window_plans,
    camera_to_world_mano,
    initialize_or_validate_sidecar,
    materialize_training_copy,
    parse_frame_uri,
    resize_and_pad_video,
    standardize_api_window,
    write_sidecar_window,
)
from script.zfc_infer_client import ZfcInferClient


def identity_stack(count: int) -> np.ndarray:
    return np.broadcast_to(np.eye(4, dtype=np.float32), (count, 4, 4)).copy()


class EgoDexZfcAnnotationTest(unittest.TestCase):
    def test_parse_frame_uri_and_tail_padding_plan(self) -> None:
        ref = parse_frame_uri(b"/tmp/a.mp4#frame=000123")
        self.assertEqual(ref.video_path, Path("/tmp/a.mp4"))
        self.assertEqual(ref.frame_index, 123)

        plans = build_window_plans(20)
        self.assertEqual([(plan.start, plan.stop) for plan in plans], [(0, 16), (16, 20)])
        self.assertEqual(len(plans[1].request_indices), 16)
        self.assertEqual(plans[1].request_indices[:4], (16, 17, 18, 19))
        self.assertEqual(plans[1].request_indices[4:], (19,) * 12)

    def test_resize_scales_egodex_intrinsics(self) -> None:
        frames = np.zeros((1, 1080, 1920, 3), dtype=np.uint8)
        K = np.asarray(
            [[736.6339, 0.0, 960.0], [0.0, 736.6339, 540.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        resized = resize_and_pad_video(frames, K)
        self.assertEqual(resized.video.shape, (1, 288, 512, 3))
        self.assertEqual((resized.pad_x, resized.pad_y), (0, 0))
        np.testing.assert_allclose(
            resized.intrinsics,
            [736.6339 * 512 / 1920, 736.6339 * 288 / 1080, 256.0, 144.0],
            rtol=1e-6,
        )

    def test_standardize_rotation_matrices_and_mask_empty_token(self) -> None:
        global_left = np.broadcast_to(
            Rotation.from_rotvec([0.0, 0.0, 0.2]).as_matrix().astype(np.float32),
            (16, 3, 3),
        ).copy()
        theta_left = np.broadcast_to(
            Rotation.from_rotvec([0.1, 0.0, 0.0]).as_matrix().astype(np.float32),
            (16, 15, 3, 3),
        ).copy()
        result = {
            "left_hand": {
                "valid": np.ones(16, dtype=bool),
                "detected": np.ones(16, dtype=bool),
                "empty_token": np.zeros(16, dtype=bool),
                "global_rot_matrix": global_left,
                "theta_matrix": theta_left,
                "beta": np.ones((16, 10), dtype=np.float32),
                "t_hand": np.ones((16, 3), dtype=np.float32),
                "observation_count": np.full(16, 3, dtype=np.int32),
            },
            "right_hand": {
                "valid": np.ones(16, dtype=bool),
                "detected": np.zeros(16, dtype=bool),
                "empty_token": np.ones(16, dtype=bool),
                # Invalid/empty slots may contain non-rotations; they are ignored.
                "global_rot_matrix": np.zeros((16, 3, 3), dtype=np.float32),
                "theta_matrix": np.zeros((16, 15, 3, 3), dtype=np.float32),
                "beta": np.full((16, 10), 7.0, dtype=np.float32),
                "t_hand": np.full((16, 3), 7.0, dtype=np.float32),
                "observation_count": np.zeros(16, dtype=np.int32),
            },
            "camera_extrinsics": identity_stack(16),
            "camera_extrinsics_inv": identity_stack(16),
            "bboxes": {
                "left": np.tile([10, 20, 30, 40, 0.9], (16, 1)).astype(np.float32),
                "right": np.zeros((16, 5), dtype=np.float32),
            },
            "intrinsics_native": np.eye(3, dtype=np.float32),
            "fps": 30.0,
            "camera_convention": "opencv",
        }
        resize = ResizeInfo(
            video=np.zeros((16, 256, 256, 3), dtype=np.float32),
            intrinsics=np.asarray([100, 100, 128, 128], dtype=np.float64),
            original_height=512,
            original_width=512,
            input_height=256,
            input_width=256,
            scale_x=0.5,
            scale_y=0.5,
            pad_x=0,
            pad_y=0,
        )
        window = standardize_api_window(result, resize)
        self.assertTrue(window.valid[:, 0].all())
        self.assertFalse(window.valid[:, 1].any())
        np.testing.assert_allclose(window.mano_c["global_orient"][:, 0, 2], 0.2)
        np.testing.assert_allclose(window.mano_c["pose"][:, 0, 0::3], 0.1)
        np.testing.assert_array_equal(window.mano_c["shape"][:, 1], 0.0)
        np.testing.assert_allclose(
            window.bboxes_fullimg[0, 0], [20, 40, 60, 80, 0.9]
        )

    def test_camera_to_world_translation_roundtrip_with_zero_offsets(self) -> None:
        frames = 2
        mano_c = {
            "pose": np.zeros((frames, 2, 45), dtype=np.float32),
            "shape": np.zeros((frames, 2, 10), dtype=np.float32),
            "global_orient": np.zeros((frames, 2, 3), dtype=np.float32),
            "transl": np.tile([1.0, 2.0, 3.0], (frames, 2, 1)).astype(np.float32),
        }
        T_w2c = identity_stack(frames)
        T_w2c[:, :3, 3] = [0.5, -0.25, 1.0]
        valid = np.ones((frames, 2), dtype=bool)

        def zero_offsets(params: dict[str, np.ndarray]) -> np.ndarray:
            return np.zeros((params["pose"].shape[0], 2, 3), dtype=np.float32)

        mano_w = camera_to_world_mano(mano_c, T_w2c, valid, zero_offsets)
        expected = np.asarray([0.5, 2.25, 2.0], dtype=np.float32)
        np.testing.assert_allclose(
            mano_w["transl"],
            np.broadcast_to(expected, (frames, 2, 3)),
            atol=1e-6,
        )

    def test_sidecar_checkpoint_and_materialized_copy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source = root / "seq_0.h5"
            sidecar = root / "sidecars" / "seq_0.h5"
            output = root / "materialized" / "seq_0.h5"
            length = 2
            with h5py.File(source, "w") as h5_file:
                h5_file.attrs["length"] = length
                h5_file.attrs["join_key"] = "0"
                h5_file.create_dataset("K_fullimg", data=np.eye(3, dtype=np.float32))
                h5_file.create_dataset("T_w2c_raw", data=identity_stack(length))
                for group_name in ("mano_params_c", "mano_params_w"):
                    group = h5_file.create_group(group_name)
                    group.create_dataset("pose", data=np.zeros((length, 2, 45), np.float32))
                    group.create_dataset("shape", data=np.zeros((length, 2, 10), np.float32))
                    group.create_dataset(
                        "global_orient", data=np.zeros((length, 2, 3), np.float32)
                    )
                    group.create_dataset("transl", data=np.zeros((length, 2, 3), np.float32))
                mask = h5_file.create_group("mask")
                mask.attrs["has_mano"] = False
                mask.create_dataset(
                    "hand_valid_mask", data=np.ones((length, 2), dtype=bool)
                )

            stat = source.stat()
            info = SequenceInfo(
                source_path=source,
                length=length,
                join_key="0",
                K_fullimg=np.eye(3, dtype=np.float32),
                T_w2c_raw=identity_stack(length),
                frame_refs=(FrameRef(root / "video.mp4", 0), FrameRef(root / "video.mp4", 1)),
                source_size=stat.st_size,
                source_mtime_ns=stat.st_mtime_ns,
            )
            initialize_or_validate_sidecar(sidecar, info, server_url="https://example.test")
            plan = build_window_plans(length)[0]
            pose = np.ones((16, 2, 45), dtype=np.float32)
            valid = np.asarray([[True, False]] * 16)
            api_window = ApiWindow(
                mano_c={
                    "pose": pose,
                    "shape": np.ones((16, 2, 10), dtype=np.float32),
                    "global_orient": np.ones((16, 2, 3), dtype=np.float32),
                    "transl": np.ones((16, 2, 3), dtype=np.float32),
                },
                valid=valid,
                detected=valid.copy(),
                empty_token=~valid,
                observation_count=np.ones((16, 2), dtype=np.int32),
                bboxes_api=np.ones((16, 2, 5), dtype=np.float32),
                bboxes_fullimg=np.ones((16, 2, 5), dtype=np.float32),
                T_cam_from_world=identity_stack(16),
                T_world_from_cam=identity_stack(16),
                intrinsics_native=np.eye(3, dtype=np.float32),
                fps=30.0,
                camera_convention="opencv",
            )
            mano_w = {name: value[:length].copy() for name, value in api_window.mano_c.items()}
            resize = ResizeInfo(
                video=np.zeros((16, 256, 256, 3), dtype=np.float32),
                intrinsics=np.asarray([1, 1, 0, 0], dtype=np.float64),
                original_height=256,
                original_width=256,
                input_height=256,
                input_width=256,
                scale_x=1.0,
                scale_y=1.0,
                pad_x=0,
                pad_y=0,
            )
            write_sidecar_window(
                sidecar,
                plan,
                api_window,
                mano_w,
                resize,
                np.asarray(plan.request_indices),
            )
            self.assertEqual(
                materialize_training_copy(source, sidecar, output, overwrite=False),
                "materialized",
            )
            with h5py.File(source, "r") as original:
                self.assertFalse(bool(original["mask"].attrs["has_mano"]))
                np.testing.assert_array_equal(original["mano_params_c/pose"], 0.0)
            with h5py.File(output, "r") as materialized:
                self.assertTrue(bool(materialized["mask"].attrs["has_mano"]))
                np.testing.assert_array_equal(materialized["mano_params_c/pose"], 1.0)
                np.testing.assert_array_equal(
                    materialized["mask/hand_valid_mask"], valid[:length]
                )


class ZfcInferClientUnpackTest(unittest.TestCase):
    def test_unpack_npz_protocol(self) -> None:
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            protocol_version=np.asarray(1, dtype=np.int64),
            hand_side_order=np.asarray([b"right", b"left"], dtype="S5"),
            hand_valid=np.ones((16, 2), dtype=bool),
            hand_detected=np.ones((16, 2), dtype=bool),
            hand_empty_token=np.zeros((16, 2), dtype=bool),
            hand_global_rotation_matrix=np.broadcast_to(
                np.eye(3), (16, 2, 3, 3)
            ),
            hand_theta_matrix=np.broadcast_to(np.eye(3), (16, 2, 15, 3, 3)),
            hand_beta=np.zeros((16, 2, 10), dtype=np.float32),
            hand_translation_camera=np.zeros((16, 2, 3), dtype=np.float32),
            hand_observation_count=np.zeros((16, 2), dtype=np.int32),
            boxes_xyxy_score=np.zeros((16, 2, 5), dtype=np.float32),
            T_cam_from_world=identity_stack(16),
            T_world_from_cam=identity_stack(16),
            intrinsics_native=np.eye(3, dtype=np.float32),
            source_fps=np.asarray(30.0),
            camera_convention=np.asarray(b"opencv"),
        )
        client = object.__new__(ZfcInferClient)
        result = client._unpack_response(buffer.getvalue())
        self.assertEqual(result["camera_convention"], "opencv")
        self.assertEqual(result["left_hand"]["theta_matrix"].shape, (16, 15, 3, 3))


if __name__ == "__main__":
    unittest.main()
