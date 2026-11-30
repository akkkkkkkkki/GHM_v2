from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import HandDataset
from model.gen_hand import GENHAND
from model.online_da3 import (
    _apply_depth_alignment_independent,
    _process_mono_sky_independent,
    depth_to_xyz_batch,
    first_image_locators,
    infer_scene_from_paths,
    load_rgb_locator,
    load_rgb_video_frames,
)


class OnlineDA3Test(unittest.TestCase):
    def test_empty_image_locator_is_rejected_before_opencv(self):
        with patch("cv2.imread") as imread_mock:
            with self.assertRaisesRegex(
                ValueError,
                "empty image locator",
            ):
                load_rgb_locator("   ")
        imread_mock.assert_not_called()

    def test_first_image_locator_skips_blank_frames(self):
        self.assertEqual(
            first_image_locators([["", " frame1.jpg "], ["frame2.jpg"]]),
            ["frame1.jpg", "frame2.jpg"],
        )
        with self.assertRaisesRegex(
            ValueError,
            r"batch item\(s\) \[0\]",
        ):
            first_image_locators([["", "   "]])

    def test_missing_image_reports_filesystem_status(self):
        missing_path = "/definitely-missing-online-da3-frame.jpg"
        with patch("cv2.imread", return_value=None):
            with self.assertRaisesRegex(
                FileNotFoundError,
                r"exists=False.*stat_error=",
            ):
                load_rgb_locator(missing_path)

    def test_hot3d_vrs_locator_uses_official_decoder(self):
        expected = np.full((2, 3, 3), 17, dtype=np.uint8)
        locator = (
            "hot3d-vrs:///recording.vrs?timestamp_ns=1&stream_id=214-1"
        )
        with patch(
            "dataset.hot3d_v3_io.load_hot3d_vrs_rgb",
            return_value=expected,
        ) as load_mock, patch("cv2.imread") as imread_mock:
            actual = load_rgb_locator(locator)

        load_mock.assert_called_once_with(locator)
        imread_mock.assert_not_called()
        np.testing.assert_array_equal(actual, expected)

    def test_video_decode_retries_with_one_ffmpeg_thread(self):
        import cv2

        class FakeCapture:
            def __init__(self, *, opened, image=None):
                self.opened = opened
                self.image = image
                self.released = False
                self.requested_frame = None

            def isOpened(self):
                return self.opened

            def set(self, _property, value):
                self.requested_frame = value
                return True

            def read(self):
                return self.image is not None, self.image

            def release(self):
                self.released = True

        failed = FakeCapture(opened=False)
        expected_bgr = np.zeros((2, 3, 3), dtype=np.uint8)
        expected_bgr[..., 0] = 7
        succeeded = FakeCapture(opened=True, image=expected_bgr)

        with patch(
            "cv2.VideoCapture",
            side_effect=[failed, succeeded],
        ) as capture_mock, patch("model.online_da3.time.sleep") as sleep_mock:
            rgb = load_rgb_locator(
                "clip.mp4#frame=17",
                video_decoder_threads=1,
                video_open_retries=1,
                video_retry_delay_seconds=0.01,
            )

        self.assertEqual(capture_mock.call_count, 2)
        for call in capture_mock.call_args_list:
            self.assertEqual(call.args[1], cv2.CAP_FFMPEG)
            self.assertEqual(call.args[2], [cv2.CAP_PROP_N_THREADS, 1])
        self.assertTrue(failed.released)
        self.assertTrue(succeeded.released)
        self.assertEqual(succeeded.requested_frame, 17)
        sleep_mock.assert_called_once_with(0.01)
        self.assertTrue(np.all(rgb[..., 2] == 7))

    def test_video_batch_reads_consecutive_frames_from_one_capture(self):
        import cv2

        class FakeCapture:
            def __init__(self):
                self.frame = 0
                self.set_calls = []
                self.released = False

            def isOpened(self):
                return True

            def set(self, _property, value):
                self.frame = int(value)
                self.set_calls.append(int(value))
                return True

            def read(self):
                image = np.full((2, 3, 3), self.frame, dtype=np.uint8)
                self.frame += 1
                return True, image

            def release(self):
                self.released = True

        capture = FakeCapture()
        with patch("cv2.VideoCapture", return_value=capture) as capture_mock:
            frames = load_rgb_video_frames("clip.mp4", [17, 18, 19])

        capture_mock.assert_called_once_with(
            "clip.mp4",
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_N_THREADS, 1],
        )
        self.assertEqual(capture.set_calls, [17])
        self.assertTrue(capture.released)
        self.assertEqual(sorted(frames), [17, 18, 19])
        self.assertTrue(np.all(frames[19] == 19))

    def test_depth_projection_uses_resized_intrinsics_and_zeros_invalid(self):
        depth = torch.tensor(
            [[[2.0, 2.0], [0.0, float("nan")]]],
            dtype=torch.float32,
        )
        intrinsics = torch.tensor(
            [[[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]]],
            dtype=torch.float32,
        )

        xyz = depth_to_xyz_batch(depth, intrinsics)

        expected = torch.tensor(
            [[
                [[0.0, 0.0, 2.0], [1.0, 0.0, 2.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ]],
            dtype=torch.float32,
        )
        torch.testing.assert_close(xyz, expected)

    def test_nested_metric_alignment_is_independent_per_batch_item(self):
        depth = torch.stack(
            [torch.ones(1, 4, 4), torch.full((1, 4, 4), 2.0)]
        )
        metric_depth = torch.stack(
            [torch.full((1, 4, 4), 2.0), torch.full((1, 4, 4), 10.0)]
        )
        extrinsics = torch.eye(4).reshape(1, 1, 4, 4).repeat(2, 1, 1, 1)
        extrinsics[0, 0, :3, 3] = 1.0
        extrinsics[1, 0, :3, 3] = 2.0
        output = SimpleNamespace(
            depth=depth,
            depth_conf=torch.ones_like(depth),
            extrinsics=extrinsics,
        )
        metric_output = SimpleNamespace(
            depth=metric_depth,
            sky=torch.zeros_like(metric_depth),
        )

        aligned = _apply_depth_alignment_independent(output, metric_output)

        torch.testing.assert_close(
            aligned.depth[0], torch.full((1, 4, 4), 2.0)
        )
        torch.testing.assert_close(
            aligned.depth[1], torch.full((1, 4, 4), 10.0)
        )
        torch.testing.assert_close(
            aligned.scale_factor, torch.tensor([2.0, 5.0])
        )
        torch.testing.assert_close(
            aligned.extrinsics[:, 0, :3, 3],
            torch.tensor([[2.0, 2.0, 2.0], [10.0, 10.0, 10.0]]),
        )

    def test_mono_sky_quantile_is_independent_per_batch_item(self):
        depth = torch.stack(
            [torch.ones(1, 5, 5), torch.full((1, 5, 5), 10.0)]
        )
        sky = torch.zeros_like(depth)
        sky.reshape(2, -1)[:, :12] = 1.0
        depth.reshape(2, -1)[0, :12] = 50.0
        depth.reshape(2, -1)[1, :12] = 100.0
        output = SimpleNamespace(depth=depth, sky=sky)

        processed = _process_mono_sky_independent(output)

        torch.testing.assert_close(
            processed.depth.reshape(2, -1)[0, :12], torch.ones(12)
        )
        torch.testing.assert_close(
            processed.depth.reshape(2, -1)[1, :12], torch.full((12,), 10.0)
        )

    def test_inference_chunks_independent_single_views(self):
        class FakeAPI:
            def __init__(self):
                self.forward_batch_sizes = []
                self.forward_kwargs = []

            @staticmethod
            def input_processor(frames, *, intrinsics, **_kwargs):
                height, width = frames[0].shape[:2]
                images = torch.zeros(1, 3, height, width)
                images[:, 0, 0, 0] = float(frames[0][0, 0, 0])
                return images, None, torch.from_numpy(intrinsics.copy())

            def __call__(self, images, **kwargs):
                self.forward_batch_sizes.append(int(images.shape[0]))
                self.forward_kwargs.append(kwargs)
                values = images[:, 0, 0, 0, 0] + 1.0
                return {
                    "depth": values[:, None, None, None].expand(
                        -1, 1, images.shape[-2], images.shape[-1]
                    )
                }

        api_model = FakeAPI()
        K_fullimg = torch.eye(3).repeat(3, 1, 1)
        K_fullimg[:, 0, 0] = 2.0
        K_fullimg[:, 1, 1] = 2.0
        fake_frames = [
            np.full((2, 2, 3), 0, dtype=np.uint8),
            np.full((2, 3, 3), 1, dtype=np.uint8),
            np.full((2, 2, 3), 2, dtype=np.uint8),
        ]

        with patch(
            "model.online_da3._load_rgb_batch",
            return_value=fake_frames,
        ):
            scene = infer_scene_from_paths(
                [["a0", "a1"], ["b0"], ["c0", "c1"]],
                K_fullimg,
                runtime={"api_model": api_model, "device": torch.device("cpu")},
                process_res=14,
                decode_workers=1,
                inference_batch_size=2,
            )

        self.assertEqual(api_model.forward_batch_sizes, [2, 1])
        self.assertTrue(
            all(kwargs["export_feat_layers"] == [] for kwargs in api_model.forward_kwargs)
        )
        self.assertEqual(scene["scene_image_locators"], ["a0", "b0", "c0"])
        self.assertEqual(tuple(scene["scene_xyzmap"].shape), (3, 2, 3, 3))
        torch.testing.assert_close(
            scene["scene_depth"][:, 0, 0], torch.tensor([1.0, 2.0, 3.0])
        )
        torch.testing.assert_close(
            scene["scene_depth"][[0, 2], :, 2], torch.zeros(2, 2)
        )

    def test_da3_only_dataset_keeps_embedded_image_paths(self):
        dataset = HandDataset.__new__(HandDataset)
        dataset.online_hamer_enabled = False
        dataset.online_da3_enabled = True
        dataset.dataset_name = "hot3d"
        sample = {
            "length": 2,
            "image_paths": '["frame0.jpg", "frame1.jpg"]',
        }

        attached = dataset._attach_online_image_paths(
            sample,
            Path("sample.h5"),
        )

        self.assertTrue(attached)
        self.assertEqual(sample["image_paths"], ["frame0.jpg", "frame1.jpg"])

    def test_training_dataset_builder_enables_da3_paths_without_online_hamer(self):
        from script.train_minimal import build_hand_dataset

        cfg = OmegaConf.create(
            {
                "model": {
                    "model_cfg": {
                        "test_mode": "generation",
                        "online_hamer": {"enabled": False},
                        "online_imgseq": None,
                        "online_da3": {
                            "enabled": True,
                            "image_paths_required": True,
                            "ego_img_root": "/rgb-index",
                            "prefer_ego_img_paths_for": ["hot3d"],
                        },
                    }
                }
            }
        )
        sentinel_dataset = object()

        with patch(
            "script.train_minimal.HandDataset",
            return_value=sentinel_dataset,
        ) as dataset_ctor:
            built = build_hand_dataset(
                data_dir=Path("unused"),
                dataset_name="hot3d",
                cfg=cfg,
            )

        self.assertIs(built, sentinel_dataset)
        kwargs = dataset_ctor.call_args.kwargs
        self.assertFalse(kwargs["online_hamer_enabled"])
        self.assertTrue(kwargs["online_da3_enabled"])
        self.assertEqual(str(kwargs["ego_img_root"]), "/rgb-index")
        self.assertEqual(kwargs["prefer_ego_img_paths_for"], ["hot3d"])

    def test_genhand_refreshes_scene_once_and_restores_scene_mask(self):
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        model.online_da3_cfg = {
            "enabled": True,
            "run_during_eval": True,
            "process_res": 28,
            "process_res_method": "upper_bound_resize",
            "decode_workers": 2,
            "inference_batch_size": 2,
        }
        model._online_da3_runtime = {"device": torch.device("cpu")}
        model._get_online_da3_runtime = lambda device: model._online_da3_runtime
        model.train(True)
        original_first_img = torch.full((2, 2, 2, 3), 7, dtype=torch.uint8)
        original_xyzmap = torch.full((2, 2, 2, 3), 9.0)
        batch = {
            "image_paths": [["a0", "a1", "a2"], ["b0"]],
            "K_fullimg": torch.eye(3).repeat(2, 1, 1),
            "length": torch.tensor([3, 1]),
            "bbx_xys": torch.ones(2, 3, 2, 3),
            "condition_mask": {
                "has_scene_mask": torch.zeros(2, 3, dtype=torch.bool)
            },
            "first_img": original_first_img,
            "xyzmap": original_xyzmap,
        }
        fake_scene = {
            "scene_first_img": torch.zeros(2, 4, 6, 3, dtype=torch.uint8),
            "scene_xyzmap": torch.ones(2, 4, 6, 3),
            "scene_K_depth": torch.eye(3).repeat(2, 1, 1),
            "scene_depth": torch.ones(2, 4, 6),
            "scene_image_locators": ["a0", "b0"],
        }

        with patch(
            "model.online_da3.infer_scene_from_paths",
            return_value=fake_scene,
        ) as infer_mock:
            changed = model._maybe_refresh_online_da3_scene(
                batch,
                mode="regression",
            )
            changed_again = model._maybe_refresh_online_da3_scene(
                batch,
                mode="diffusion",
            )

        self.assertTrue(changed)
        self.assertFalse(changed_again)
        infer_mock.assert_called_once()
        torch.testing.assert_close(batch["first_img"], original_first_img)
        torch.testing.assert_close(batch["xyzmap"], original_xyzmap)
        torch.testing.assert_close(
            batch["condition_mask"]["has_scene_mask"],
            torch.tensor([[True, True, True], [True, False, False]]),
        )
        self.assertIs(batch["scene_xyzmap"], fake_scene["scene_xyzmap"])
        self.assertTrue(batch["_online_da3_scene_applied"])

    def test_genhand_masks_only_item_without_rgb_locator(self):
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        model.online_da3_cfg = {
            "enabled": True,
            "run_during_eval": True,
            "missing_image_policy": "mask",
            "process_res": 28,
            "process_res_method": "upper_bound_resize",
            "decode_workers": 2,
            "inference_batch_size": 2,
        }
        model._online_da3_runtime = {"device": torch.device("cpu")}
        model._get_online_da3_runtime = lambda device: model._online_da3_runtime
        model.train(True)
        batch = {
            "image_paths": [["", "   "], ["b0", "b1"]],
            "K_fullimg": torch.eye(3).repeat(2, 1, 1),
            "length": torch.tensor([2, 2]),
            "bbx_xys": torch.ones(2, 2, 2, 3),
            "condition_mask": {
                "has_scene_mask": torch.ones(2, 2, dtype=torch.bool)
            },
            "source_file": ["empty.h5", "valid.h5"],
        }
        valid_scene = {
            "scene_first_img": torch.full(
                (1, 4, 6, 3), 5, dtype=torch.uint8
            ),
            "scene_xyzmap": torch.full((1, 4, 6, 3), 7.0),
            "scene_K_depth": torch.eye(3).unsqueeze(0),
            "scene_depth": torch.full((1, 4, 6), 9.0),
            "scene_image_locators": ["b0"],
        }

        with patch(
            "model.online_da3.infer_scene_from_paths",
            return_value=valid_scene,
        ) as infer_mock:
            changed = model._maybe_refresh_online_da3_scene(
                batch,
                mode="regression",
            )

        self.assertTrue(changed)
        infer_mock.assert_called_once()
        self.assertEqual(infer_mock.call_args.args[0], [["b0"]])
        self.assertEqual(
            tuple(infer_mock.call_args.args[1].shape),
            (1, 3, 3),
        )
        self.assertEqual(batch["scene_image_locators"], [None, "b0"])
        self.assertTrue(
            torch.equal(
                batch["condition_mask"]["has_scene_mask"],
                torch.tensor([[False, False], [True, True]]),
            )
        )
        self.assertEqual(int(batch["scene_first_img"][0].sum()), 0)
        self.assertGreater(int(batch["scene_first_img"][1].sum()), 0)
        self.assertEqual(batch["_online_da3_stats"]["valid_batch_size"], 1)
        self.assertEqual(batch["_online_da3_stats"]["missing_batch_size"], 1)

    def test_genhand_masks_all_missing_without_running_da3(self):
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        model.online_da3_cfg = {
            "enabled": True,
            "run_during_eval": True,
            "missing_image_policy": "mask",
        }
        model._online_da3_runtime = None
        model._get_online_da3_runtime = lambda device: (_ for _ in ()).throw(
            AssertionError("DA3 runtime should not load for an all-missing batch")
        )
        model.train(True)
        batch = {
            "image_paths": [[""], ["   "]],
            "K_fullimg": torch.eye(3).repeat(2, 1, 1),
            "length": torch.tensor([1, 1]),
            "bbx_xys": torch.ones(2, 1, 2, 3),
            "condition_mask": {
                "has_scene_mask": torch.ones(2, 1, dtype=torch.bool)
            },
            "scene_first_img": torch.ones(2, 4, 6, 3, dtype=torch.uint8),
            "scene_xyzmap": torch.ones(2, 4, 6, 3),
        }

        with patch("model.online_da3.infer_scene_from_paths") as infer_mock:
            changed = model._maybe_refresh_online_da3_scene(
                batch,
                mode="regression",
            )

        self.assertTrue(changed)
        infer_mock.assert_not_called()
        self.assertFalse(batch["condition_mask"]["has_scene_mask"].any())
        self.assertEqual(int(batch["scene_first_img"].sum()), 0)
        self.assertEqual(float(batch["scene_xyzmap"].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
