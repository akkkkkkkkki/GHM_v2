import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from demo.render_only import (
    _coerce_image_paths,
    _compute_pred_world_raw_cam_geom,
    _load_rgb_root_image_paths,
    _nearest_valid_pred_anchor_frame_indices,
    _offset_aware_c0_root_params_to_world,
    _recover_global_orient_c0_from_delta,
    _recover_global_orient_c0_from_prev,
    _rollout_transl_delta_prev_local_from_first_frame_anchor,
    _rollout_transl_vel_c0_from_first_frame_anchor,
    _slice_image_paths_for_sample,
)
from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle


class RenderOnlyImagePathsTest(unittest.TestCase):
    def test_json_serialized_path_list_is_expanded(self) -> None:
        paths = ["/tmp/frame0.jpg", "/tmp/frame1.jpg"]
        self.assertEqual(_coerce_image_paths(json.dumps(paths)), paths)

    def test_single_path_stays_single(self) -> None:
        self.assertEqual(_coerce_image_paths("/tmp/frame0.jpg"), ["/tmp/frame0.jpg"])

    def test_materialized_rgb_root_uses_package_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            seq_dir = Path(tmp_dir) / "taco" / "test" / "seq_7"
            seq_dir.mkdir(parents=True)
            expected = []
            for frame_idx in range(2):
                path = seq_dir / f"{frame_idx:06d}.png"
                path.touch()
                expected.append(str(path))

            paths, source = _load_rgb_root_image_paths(
                Path(tmp_dir) / "sample.pt",
                {"length": 2},
                Path(tmp_dir),
                sample_info={"sample_path": "/packages/taco/test/seq_7.h5"},
            )

        self.assertEqual(paths, expected)
        self.assertEqual(source["type"], "rgb_root")

    def test_materialized_window_rgb_root_uses_source_identity_and_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            seq_dir = Path(tmp_dir) / "hot3d" / "test" / "seq_270"
            seq_dir.mkdir(parents=True)
            all_paths = []
            for frame_idx in range(6):
                path = seq_dir / f"{frame_idx:06d}.png"
                path.touch()
                all_paths.append(str(path))

            sample = {
                "length": 2,
                "meta": {
                    "dataset_id": "hot3dclip",
                    "source_file": "/packages/hot3d/test/seq_270.h5",
                    "source_length": 6,
                    "window_start": 2,
                    "window_end": 4,
                },
            }
            paths, source = _load_rgb_root_image_paths(
                Path(tmp_dir) / "sample.pt",
                sample,
                Path(tmp_dir),
                sample_info={
                    "sample_path": (
                        "/outputs/epoch34/test/seq_270/.work/sliding_h5/hot3d/test/"
                        "seq_270_w0001_s000002_e000004.h5"
                    )
                },
            )

        self.assertEqual(paths, all_paths[2:4])
        self.assertEqual(source["sequence_dir"], str(seq_dir))
        self.assertEqual(source["offset"], 2)

    def test_materialized_window_slices_full_source_image_paths(self) -> None:
        paths = [f"/tmp/frame{index}.jpg" for index in range(6)]
        sample = {
            "length": 2,
            "source_length": 6,
            "window_start": 2,
            "window_end": 4,
            "meta": {"first_frame_offset": 0},
        }

        selected, offset = _slice_image_paths_for_sample(
            paths,
            sample,
            "arctic",
        )

        self.assertEqual(selected, paths[2:4])
        self.assertEqual(offset, 2)

    def test_materialized_window_adds_source_offset_for_longer_path_list(self) -> None:
        paths = [f"/tmp/frame{index}.jpg" for index in range(10)]
        sample = {
            "length": 2,
            "source_length": 6,
            "window_start": 2,
            "window_end": 4,
            "meta": {"first_frame_offset": 3},
        }

        selected, offset = _slice_image_paths_for_sample(
            paths,
            sample,
            "arctic",
        )

        self.assertEqual(selected, paths[5:7])
        self.assertEqual(offset, 5)

    def test_source_length_alone_keeps_legacy_first_frame_offset(self) -> None:
        paths = [f"/tmp/frame{index}.jpg" for index in range(5)]
        sample = {
            "length": 2,
            "source_length": 2,
            "meta": {"first_frame_offset": 1},
        }

        selected, offset = _slice_image_paths_for_sample(
            paths,
            sample,
            "arctic",
        )

        self.assertEqual(selected, paths[1:3])
        self.assertEqual(offset, 1)


class RenderOnlyPredictedC0AnchorTest(unittest.TestCase):
    def test_translation_rollout_uses_predicted_camera_frame_zero(self) -> None:
        velocity = torch.zeros(1, 3, 2, 3)
        velocity[:, 1:, :, 0] = 0.1
        pred_anchor = torch.tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]]).expand(
            1, 3, 2, 3
        )
        prediction = {"pred_mano_params_c": {"transl": pred_anchor}}
        sample_world = torch.zeros_like(velocity)
        sample = {"T_w2c_raw": torch.eye(4).repeat(3, 1, 1)}

        result = _rollout_transl_vel_c0_from_first_frame_anchor(
            velocity,
            sample_world,
            sample,
            prediction,
            "pred",
            pred_transl_c0=pred_anchor,
        )

        torch.testing.assert_close(result[:, 0], pred_anchor[:, 0])
        torch.testing.assert_close(
            result[:, 2, :, 0],
            pred_anchor[:, 0, :, 0] + 0.2,
        )

    def test_orientation_rollout_uses_predicted_camera_frame_zero(self) -> None:
        delta = torch.zeros(1, 3, 2, 3)
        pred_anchor = torch.tensor(
            [[
                [[0.0, 0.0, 0.4], [0.0, 0.2, 0.0]],
                [[9.0, 9.0, 9.0], [9.0, 9.0, 9.0]],
                [[9.0, 9.0, 9.0], [9.0, 9.0, 9.0]],
            ]]
        )
        pred_transl = torch.zeros_like(pred_anchor)
        pred_transl[..., 2] = 1.0
        prediction = {
            "decode_dict": {"global_orient_c": pred_anchor},
            "pred_mano_params_c": {"transl": pred_transl},
        }
        raw_sample = {"T_w2c_raw": torch.eye(4).repeat(3, 1, 1)}

        result = _recover_global_orient_c0_from_delta(
            delta,
            raw_sample,
            prediction,
            "pred",
        )

        torch.testing.assert_close(
            result,
            pred_anchor[:, :1].expand_as(result),
        )

    def test_nearest_valid_anchor_is_selected_and_rebases_c0_motion(self) -> None:
        frames = 4
        velocity = torch.zeros(1, frames, 2, 3)
        velocity[:, 1:, :, 0] = 0.1
        delta_go = torch.zeros_like(velocity)
        delta_go[:, :, :, 2] = torch.arange(frames).reshape(1, frames, 1) * 0.1

        pred_transl = torch.tensor(
            [
                [
                    [[1.0, 2.0, 3.0], [1.0e12, 1.0e12, 1.0e12]],
                    [[1.1, 2.0, 3.0], [1.0e12, 1.0e12, 1.0e12]],
                    [[1.2, 2.0, 3.0], [4.0, 5.0, 6.0]],
                    [[1.3, 2.0, 3.0], [4.1, 5.0, 6.0]],
                ]
            ]
        )
        pred_go = torch.zeros_like(pred_transl)
        pred_go[:, 0, 0, 2] = 0.4
        pred_go[:, 2, 1, 2] = 0.8
        valid = torch.tensor(
            [[[True, False], [True, False], [True, True], [True, True]]]
        )
        boxes = torch.ones(1, frames, 2, 3)
        boxes[..., 2] = 100.0
        boxes[:, :2, 1] = 0.0
        extrinsics = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, frames, 1, 1)
        extrinsics[0, :, 0, 3] = torch.arange(frames) * 0.25
        raw_sample = {
            "T_w2c_raw": extrinsics[0],
            "bbx_xys": boxes[0],
            "mask": {
                "hand_valid_mask": torch.ones_like(valid[0]),
                "has_bbx_mask": valid[0],
                "has_f_imgseq_mask": valid[0],
            },
        }
        prediction = {
            "decode_dict": {"global_orient_c": pred_go},
            "pred_mano_params_c": {"transl": pred_transl},
        }

        anchor_indices = _nearest_valid_pred_anchor_frame_indices(
            raw_sample,
            prediction,
        )
        torch.testing.assert_close(anchor_indices, torch.tensor([[0, 2]]))

        pred_transl_c0 = pred_transl.clone()
        pred_transl_c0[..., 0] -= (
            torch.arange(frames).reshape(1, frames, 1) * 0.25
        )
        transl_c0 = _rollout_transl_vel_c0_from_first_frame_anchor(
            velocity,
            torch.zeros_like(velocity),
            raw_sample,
            prediction,
            "pred",
            anchor_indices,
            pred_transl_c0,
        )
        torch.testing.assert_close(transl_c0[:, 0, 0], pred_transl[:, 0, 0])
        # Frame 2 camera is translated +0.5 m from camera 0, so its direct
        # camera-space anchor maps to x=3.5 in the fixed camera-0 frame.
        torch.testing.assert_close(
            transl_c0[:, 2, 1],
            torch.tensor([[3.5, 5.0, 6.0]]),
        )
        torch.testing.assert_close(
            transl_c0[:, 0, 1],
            torch.tensor([[3.3, 5.0, 6.0]]),
        )

        global_orient_c0 = _recover_global_orient_c0_from_delta(
            delta_go,
            raw_sample,
            prediction,
            "pred",
            anchor_indices,
        )
        torch.testing.assert_close(
            axis_angle_to_matrix(global_orient_c0[:, 2, 1]),
            axis_angle_to_matrix(pred_go[:, 2, 1]),
            atol=1e-6,
            rtol=0,
        )


    def test_previous_root_orientation_and_translation_rollout(self) -> None:
        delta_go = torch.zeros(1, 3, 2, 3)
        delta_go[:, 1, :, 2] = torch.pi / 2
        pred_anchor_go = torch.zeros(1, 3, 2, 3)
        prediction = {
            "decode_dict": {"global_orient_c": pred_anchor_go},
            "pred_mano_params_c": {
                "transl": torch.tensor(
                    [[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]] * 3]
                )
            },
        }
        raw_sample = {"T_w2c_raw": torch.eye(4).repeat(3, 1, 1)}
        global_orient_c0 = _recover_global_orient_c0_from_prev(
            delta_go,
            raw_sample,
            prediction,
            "pred",
        )

        delta_transl = torch.zeros(1, 3, 2, 3)
        delta_transl[:, 1:, :, 0] = 0.1
        transl_c0 = _rollout_transl_delta_prev_local_from_first_frame_anchor(
            delta_transl,
            global_orient_c0,
            torch.zeros_like(delta_transl),
            raw_sample,
            prediction,
            "pred",
            pred_transl_c0=prediction["pred_mano_params_c"]["transl"],
        )

        expected = prediction["pred_mano_params_c"]["transl"].clone()
        expected[:, 1, :, 0] += 0.1
        expected[:, 2, :, 0] += 0.1
        expected[:, 2, :, 1] += 0.1
        torch.testing.assert_close(transl_c0, expected, atol=1e-6, rtol=0)

    def test_c0_render_preserves_nonzero_mano_root_offset(self) -> None:
        frames, hands = 2, 2
        offset = torch.tensor([0.035, -0.021, 0.014])
        transl_w = torch.tensor(
            [[
                [[0.40, 0.10, 0.90], [0.45, -0.05, 1.00]],
                [[0.46, 0.13, 0.94], [0.41, 0.02, 1.08]],
            ]]
        )
        global_orient_w = torch.zeros(1, frames, hands, 3)

        camera_angles = torch.tensor(
            [[0.0, 0.0, torch.pi / 2], [0.0, 0.0, -torch.pi / 3]]
        )
        R_w2c = axis_angle_to_matrix(camera_angles)
        t_w2c = torch.tensor([[0.20, -0.10, 0.30], [-0.15, 0.08, 0.25]])
        extrinsics = torch.eye(4).repeat(frames, 1, 1)
        extrinsics[:, :3, :3] = R_w2c
        extrinsics[:, :3, 3] = t_w2c

        global_orient_c = matrix_to_axis_angle(
            R_w2c[:, None] @ axis_angle_to_matrix(global_orient_w[0])
        )
        transl_c = (
            torch.einsum(
                "fij,fhj->fhi",
                R_w2c,
                transl_w[0] + offset.reshape(1, 1, 3),
            )
            + t_w2c[:, None]
            - offset.reshape(1, 1, 3)
        )
        R_w2c0 = R_w2c[0]
        transl_affine_c0 = (
            torch.einsum("ij,bfhj->bfhi", R_w2c0, transl_w)
            + t_w2c[0].reshape(1, 1, 1, 3)
        )
        delta_transl = torch.zeros_like(transl_w)
        delta_transl[:, 1:] = torch.einsum(
            "bfhij,bfhj->bfhi",
            axis_angle_to_matrix(global_orient_c[None, :-1]).transpose(-1, -2),
            transl_affine_c0[:, 1:] - transl_affine_c0[:, :-1],
        )

        prediction = {
            "decode_dict": {
                "hand_pose": torch.zeros(frames, hands, 45),
                "betas": torch.zeros(frames, hands, 10),
                "global_orient_c": global_orient_c,
                "delta_global_orient_prev": torch.zeros(frames, hands, 3),
                "transl_delta_prev_local": delta_transl[0],
            },
            "pred_mano_params_c": {
                "global_orient": global_orient_c,
                "transl": transl_c,
            },
        }
        raw_sample = {
            "T_w2c_raw": extrinsics,
            "mano_params_w": {
                "global_orient": global_orient_w[0],
                "transl": transl_w[0],
            },
        }

        class OffsetMANOEnDecoder:
            def __init__(self, **_: object) -> None:
                pass

            def mano_forward(self, **params: torch.Tensor) -> dict[str, torch.Tensor]:
                root = params["transl"] + offset.to(params["transl"])
                root = root[..., None, :]
                return {"joints": root, "verts": root}

        with patch("demo.render_only.MANOEnDecoder", OffsetMANOEnDecoder):
            geom = _compute_pred_world_raw_cam_geom(
                prediction,
                raw_sample,
                mano_assets_root="unused-by-fake",
                orientation_source="pred_global_orient_gv",
                translation_rollout_source="sample_w",
                c0_anchor_source="pred",
                anchor_frame_idx=0,
                use_cam0_render=False,
            )

        expected_wrist_c = (
            torch.einsum(
                "fij,fhj->fhi",
                R_w2c,
                transl_w[0] + offset.reshape(1, 1, 3),
            )
            + t_w2c[:, None]
        )
        torch.testing.assert_close(
            geom["joints"][..., 0, :],
            expected_wrist_c,
            atol=1e-6,
            rtol=0,
        )

    def test_previous_local_representation_skips_legacy_local_velocity_path(self) -> None:
        frames = 3
        root_shape = (frames, 2, 3)
        direct_transl = torch.zeros(root_shape)
        direct_transl[..., 2] = 1.0
        transl_delta_prev_local = torch.zeros(root_shape)
        transl_delta_prev_local[1:, :, 0] = 0.1
        prediction = {
            "decode_dict": {
                "hand_pose": torch.zeros(frames, 2, 45),
                "betas": torch.zeros(frames, 2, 10),
                "global_orient_c": torch.zeros(root_shape),
                "global_orient_c0": torch.zeros(root_shape),
                "delta_global_orient_prev": torch.zeros(root_shape),
                "transl_delta_prev_local": transl_delta_prev_local,
            },
            "pred_mano_params_c": {"transl": direct_transl},
        }
        raw_sample = {
            "T_w2c_raw": torch.eye(4).repeat(frames, 1, 1),
            "mano_params_w": {
                "global_orient": torch.zeros(root_shape),
                "transl": torch.zeros(root_shape),
            },
        }

        class FakeMANOEnDecoder:
            def __init__(self, **_: object) -> None:
                pass

            def mano_forward(self, **params: torch.Tensor) -> dict[str, torch.Tensor]:
                root = params["transl"][..., None, :]
                return {"joints": root, "verts": root}

        with patch("demo.render_only.MANOEnDecoder", FakeMANOEnDecoder):
            geom = _compute_pred_world_raw_cam_geom(
                prediction,
                raw_sample,
                mano_assets_root="unused-by-fake",
                orientation_source="pred_global_orient_gv",
                translation_rollout_source="sample_w",
                c0_anchor_source="pred",
                anchor_frame_idx=0,
                use_cam0_render=True,
            )

        expected_transl = direct_transl.clone()
        expected_transl[1, :, 0] = 0.1
        expected_transl[2, :, 0] = 0.2
        torch.testing.assert_close(geom["joints"][..., 0, :], expected_transl)


    def test_absolute_c0_inverse_preserves_nonzero_root_offset(self) -> None:
        frames, hands = 2, 2
        offset = torch.tensor([0.035, -0.021, 0.014])
        global_orient_c0 = torch.zeros(1, frames, hands, 3)
        transl_c0 = torch.tensor(
            [[
                [[0.20, -0.10, 0.70], [-0.15, 0.05, 0.80]],
                [[0.24, -0.08, 0.73], [-0.12, 0.07, 0.82]],
            ]]
        )
        camera_rotation = axis_angle_to_matrix(
            torch.tensor([0.0, 0.0, 0.7])
        )
        camera_translation = torch.tensor([0.12, -0.04, 0.08])
        extrinsics = torch.eye(4).repeat(frames, 1, 1)
        extrinsics[:, :3, :3] = camera_rotation
        extrinsics[:, :3, 3] = camera_translation
        raw_sample = {"T_w2c_raw": extrinsics}
        hand_pose = torch.zeros(1, frames, hands, 45)
        betas = torch.zeros(1, frames, hands, 10)

        class OffsetMANOEnDecoder:
            def mano_forward(self, **params: torch.Tensor) -> dict[str, torch.Tensor]:
                root = params["transl"] + offset.to(params["transl"])
                return {
                    "joints": root[..., None, :],
                    "verts": root[..., None, :],
                }

        global_orient_w, transl_w = _offset_aware_c0_root_params_to_world(
            global_orient_c0,
            transl_c0,
            hand_pose,
            betas,
            raw_sample,
            OffsetMANOEnDecoder(),
        )
        wrist_w = transl_w + offset.reshape(1, 1, 1, 3)
        recovered_wrist_c0 = (
            torch.einsum("ij,bfhj->bfhi", camera_rotation, wrist_w)
            + camera_translation.reshape(1, 1, 1, 3)
        )
        torch.testing.assert_close(
            recovered_wrist_c0,
            transl_c0 + offset.reshape(1, 1, 1, 3),
            atol=1e-6,
            rtol=0,
        )
        self.assertEqual(global_orient_w.shape, global_orient_c0.shape)


if __name__ == "__main__":
    unittest.main()
