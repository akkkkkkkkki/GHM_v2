from __future__ import annotations

from dataclasses import replace
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from dataset.batching import collate_padded_sequences
from dataset.hand_dataset import HandDataset, SlidingWindowHandDataset
from dataset.show3d import (
    BuildOptions,
    FirstFrameVisibilityError,
    MANIFEST_SCHEMA_VERSION,
    MISSING_MANO_THUMB_PROXIMAL,
    SCHEMA_VERSION,
    SHOW3D,
    SceneSpec,
    _adjust_first_frame,
    build_camera_package,
    convert_scene,
    package_path,
    validate_package,
    validate_v2_source_projection,
    write_package,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _source_landmarks(frame_offset: float = 0.0) -> list[list[float]]:
    points = []
    for joint_idx in range(21):
        points.append(
            [
                80.0 + frame_offset + 4.0 * (joint_idx % 5),
                -30.0 + 5.0 * (joint_idx // 5),
                600.0 + 2.0 * joint_idx,
            ]
        )
    return points


def _source_landmarks_2d(frame_offset: float = 0.0) -> dict[str, list[list[float]]]:
    points = np.asarray(_source_landmarks(frame_offset), dtype=np.float64)
    points_c = points - np.asarray([50.0, 0.0, 0.0])
    projected = np.column_stack(
        [
            500.0 * points_c[:, 0] / points_c[:, 2] + 512.0,
            500.0 * points_c[:, 1] / points_c[:, 2] + 640.0,
        ]
    ).tolist()
    return {"headset0": projected, "headset1": projected}


def _camera_calibration(
    num_frames: int,
    *,
    synthesized_index: int | None,
    missing_transform_index: int | None = None,
    start_index: int = 0,
) -> dict:
    records = {}
    for video_index in range(num_frames):
        released_index = start_index + video_index
        agt_frame_id = video_index + 2
        T_rig_from_camera = np.eye(4, dtype=np.float64)
        T_rig_from_camera[:3, 3] = [50.0, 0.0, 0.0]
        records[str(released_index)] = {
            "index": released_index,
            "agt_frame_id": agt_frame_id,
            "timestamp": 10.0 + agt_frame_id / 60.0,
            "T_WorldFromCamera": (
                None
                if released_index == missing_transform_index
                else T_rig_from_camera.tolist()
            ),
            "is_synthesized": released_index == synthesized_index,
        }
    return {
        "ImageSizeX": 1024,
        "ImageSizeY": 1280,
        "fx": 500.0,
        "fy": 500.0,
        "cx": 512.0,
        "cy": 640.0,
        "DistortionModel": "PinholePlane",
        "T_WorldFromCamera_by_index": records,
    }


class Show3dHdf5BuilderTest(unittest.TestCase):
    def test_first_frame_search_uses_half_open_max_search_boundary(self) -> None:
        frames = [{"index": idx, "agt_frame_id": idx} for idx in range(200)]
        visibility = [0.0] * 199 + [0.3]
        kwargs = {
            "camera": "headset0",
            "pose_by_agt": {},
            "calibration_by_index": {},
            "K": np.eye(3, dtype=np.float32),
            "image_width": 1024,
            "image_height": 1280,
            "confidence_threshold": 0.5,
            "min_ratio": 0.3,
        }
        with patch(
            "dataset.show3d._frame_any_visibility",
            side_effect=visibility,
        ):
            offset, best = _adjust_first_frame(
                frames,
                max_search=200,
                **kwargs,
            )
        self.assertEqual(offset, 199)
        self.assertEqual(best, 0.3)
        with patch(
            "dataset.show3d._frame_any_visibility",
            side_effect=visibility[:199],
        ):
            offset, best = _adjust_first_frame(
                frames,
                max_search=199,
                **kwargs,
            )
        self.assertIsNone(offset)
        self.assertEqual(best, 0.0)

    def test_sliding_window_does_not_slice_static_first_img(self) -> None:
        source_length = 1280
        first_img = torch.zeros(source_length, 2, 3, dtype=torch.uint8)
        sample = {
            "first_img": first_img,
            "joints_3d_c": torch.zeros(source_length, 2, 21, 3),
        }
        sliced = SlidingWindowHandDataset._slice_time_major(
            sample,
            start=10,
            end=20,
            source_length=source_length,
        )
        self.assertIs(sliced["first_img"], first_img)
        self.assertEqual(tuple(sliced["joints_3d_c"].shape), (10, 2, 21, 3))

    def test_v2_source_projection_rejects_misaligned_geometry(self) -> None:
        source = {"landmarks_2d": {"headset0": [[10.0, 20.0]] * 21}}
        projected = np.asarray([[10.0, 20.0]] * 21, dtype=np.float32)
        self.assertEqual(
            validate_v2_source_projection(source, "headset0", projected),
            0.0,
        )
        projected[0, 0] += 1.0
        with self.assertRaisesRegex(ValueError, "source projection error"):
            validate_v2_source_projection(source, "headset0", projected)

    def test_missing_camera_transform_is_filled_but_not_supervised(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scene_dir = root / "scenes" / "SYN000" / "missing_camera"
            scene_dir.mkdir(parents=True)
            (scene_dir / "headset0.mp4").touch()
            frame_info = []
            pose_by_agt = {}
            for frame_idx in range(3):
                agt_frame_id = frame_idx + 2
                missing = ["headset0"] if frame_idx == 1 else []
                frame_info.append(
                    {
                        "index": frame_idx,
                        "agt_frame_id": agt_frame_id,
                        "timestamp": 10.0 + agt_frame_id / 60.0,
                        "missing_cameras": missing,
                    }
                )
                landmarks_2d: dict[str, object] = _source_landmarks_2d(agt_frame_id)
                if missing:
                    landmarks_2d["headset0"] = None
                pose_by_agt[agt_frame_id] = {
                    "index": frame_idx,
                    "agt_frame_id": agt_frame_id,
                    "timestamp": 10.0 + agt_frame_id / 60.0,
                    "missing_cameras": missing,
                    "hand_poses": {
                        "0": {
                            "confidence": 0.9,
                            "landmarks_3d_mm": _source_landmarks(agt_frame_id),
                            "landmarks_2d": landmarks_2d,
                        },
                        "1": {"confidence": 0.0, "landmarks_3d_mm": None},
                    },
                }

            package = build_camera_package(
                spec=SceneSpec(
                    subject_id="SYN000",
                    scene_id="missing_camera",
                    split="train",
                    pose_path=root / "unused_pose.json",
                    scene_dir=scene_dir,
                    caption_path=root / "unused_caption.json",
                    hand_pose_version="v2",
                ),
                camera="headset0",
                frame_info=frame_info,
                pose_by_agt=pose_by_agt,
                calibration=_camera_calibration(
                    3,
                    synthesized_index=None,
                    missing_transform_index=1,
                ),
                source_fps=60.0,
                timeline_source="frame_info+fps:timestamps",
                caption="A hand moves.",
                caption_record={},
                options=BuildOptions(root / "packed", ("headset0",), 1, 0.5, False),
            )

            np.testing.assert_array_equal(
                package["camera_pose_valid"], [True, False, True]
            )
            np.testing.assert_array_equal(package["has_img_mask"], [True, False, True])
            np.testing.assert_array_equal(
                package["hand_valid_mask"][:, 0], [True, False, True]
            )
            self.assertFalse(package["joint_valid_mask"][1].any())
            self.assertFalse(package["has_bbx_mask"][1].any())
            np.testing.assert_allclose(
                package["T_w2c_raw"][1],
                package["T_w2c_raw"][0],
            )

    def test_dataset_uses_official_scene_rows_and_fixed_camera_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            show3d_root = root / "show3d"
            dataset_root = show3d_root / "v1copy"
            hand_pose_root = show3d_root / "v2-handpose" / "v2"
            dataset_root.mkdir(parents=True)
            hand_pose_root.mkdir(parents=True)
            pd.DataFrame(
                [
                    {
                        "scene_id": "scene_b",
                        "subject_id": "SUB002",
                        "activity": "second",
                        "num_frames": 5,
                        "fps": 60.0,
                        "has_headset0": True,
                        "has_headset1": True,
                        "has_hand_pose": True,
                    },
                    {
                        "scene_id": "scene_a",
                        "subject_id": "SUB001",
                        "activity": "first",
                        "num_frames": 4,
                        "fps": 60.0,
                        "has_headset0": True,
                        "has_headset1": True,
                        "has_hand_pose": True,
                    },
                ]
            ).to_parquet(dataset_root / "dataset_index_train.parquet")
            output_base = root / "mano_hand_transl_v6"

            dataset = SHOW3D(
                {
                    "DATA_ROOT": show3d_root,
                    "DATA_SPLIT": "train",
                    "EXPORT_ROOT": output_base,
                    "FRAME_STEP": 2,
                    "CAMERAS": ["headset0", "headset1"],
                }
            )

            self.assertEqual(dataset.name, "SHOW3D")
            self.assertEqual(dataset.root, dataset_root.resolve())
            self.assertEqual(dataset.hand_pose_root, hand_pose_root.resolve())
            self.assertEqual(dataset.hand_pose_version, "v2")
            self.assertEqual([item["seq_idx"] for item in dataset.seq_info], [0, 1, 2, 3])
            self.assertEqual(
                [(item["scene_id"], item["camera_idx"]) for item in dataset.seq_info],
                [("scene_b", 0), ("scene_b", 1), ("scene_a", 0), ("scene_a", 1)],
            )
            self.assertEqual(dataset.seq_info[0]["join_key"], "show3d_0")
            self.assertEqual(dataset.export_root, output_base / "show3d" / "train")
            self.assertEqual(list(dataset.seq2idxs[0]), [0, 1, 2])
            self.assertTrue(dataset.get_image_path(0).endswith("#frame=000000"))

            headset1 = SHOW3D(
                {
                    "DATA_ROOT": show3d_root,
                    "DATA_SPLIT": "train",
                    "EXPORT_ROOT": output_base,
                    "CAMERAS": ["headset1"],
                }
            )
            self.assertEqual([item["seq_idx"] for item in headset1.seq_info], [1, 3])

            custom_train = SHOW3D(
                {
                    "DATA_ROOT": show3d_root,
                    "DATA_SPLIT": "train",
                    "SOURCE_SPLIT": "train",
                    "TEST_SUBJECTS": ["SUB002"],
                    "EXPORT_ROOT": output_base,
                }
            )
            custom_test = SHOW3D(
                {
                    "DATA_ROOT": show3d_root,
                    "DATA_SPLIT": "test",
                    "SOURCE_SPLIT": "train",
                    "TEST_SUBJECTS": ["SUB002"],
                    "EXPORT_ROOT": output_base,
                }
            )
            self.assertEqual(
                [item["seq_idx"] for item in custom_train.seq_info],
                [2, 3],
            )
            self.assertEqual(
                [item["seq_idx"] for item in custom_test.seq_info],
                [0, 1],
            )
            self.assertTrue(
                all(item["split"] == "train" for item in custom_train.seq_info)
            )
            self.assertTrue(
                all(item["split"] == "test" for item in custom_test.seq_info)
            )
            with self.assertRaisesRegex(
                FileNotFoundError,
                "packaged timeline manifest",
            ):
                SHOW3D(
                    {
                        "DATA_ROOT": show3d_root,
                        "DATA_SPLIT": "train",
                        "EXPORT_ROOT": output_base,
                        "USE_PACKAGED_TIMELINE": True,
                    }
                )

    def test_first_frame_adjustment_crops_all_fields_and_packs_rgb(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scene_dir = root / "scenes" / "SYN003" / "visible_later"
            scene_dir.mkdir(parents=True)
            (scene_dir / "headset0.mp4").touch()

            frame_info = []
            pose_by_agt = {}
            for frame_idx in range(4):
                released_index = frame_idx + 10
                agt_frame_id = frame_idx + 2
                frame_info.append(
                    {
                        "index": released_index,
                        "agt_frame_id": agt_frame_id,
                        "timestamp": 10.0 + agt_frame_id / 60.0,
                        "missing_cameras": [],
                    }
                )
                pose_by_agt[agt_frame_id] = {
                    "index": released_index,
                    "agt_frame_id": agt_frame_id,
                    "timestamp": 10.0 + agt_frame_id / 60.0,
                    "missing_cameras": [],
                    "hand_poses": {
                        "0": {
                            "confidence": 0.4 if frame_idx < 2 else 0.9,
                            "landmarks_3d_mm": _source_landmarks(frame_idx),
                            "landmarks_2d": _source_landmarks_2d(frame_idx),
                        },
                        "1": {"confidence": 0.0, "landmarks_3d_mm": None},
                    },
                }

            spec = SceneSpec(
                subject_id="SYN003",
                scene_id="visible_later",
                split="test",
                source_split="train",
                pose_path=(
                    root
                    / "hand_pose"
                    / "v2"
                    / "scenes"
                    / "SYN003"
                    / "visible_later"
                    / "hand_pose.json"
                ),
                scene_dir=scene_dir,
                caption_path=(
                    root
                    / "captions"
                    / "v1"
                    / "scenes"
                    / "SYN003"
                    / "visible_later"
                    / "caption.json"
                ),
                source_scene_idx=0,
                source_num_frames=4,
                declared_num_frames=4,
                available_cameras=("headset0",),
                hand_pose_version="v2",
            )
            options = BuildOptions(
                output_root=root / "packed",
                cameras=("headset0",),
                frame_step=2,
                confidence_threshold=0.5,
                overwrite=False,
                adjust_first_frame=True,
                first_frame_min_ratio=0.3,
                first_frame_max_search=2,
                include_first_img=True,
            )
            with self.assertRaises(FirstFrameVisibilityError):
                build_camera_package(
                    spec=spec,
                    camera="headset0",
                    frame_info=frame_info,
                    pose_by_agt=pose_by_agt,
                    calibration=_camera_calibration(
                        4,
                        synthesized_index=None,
                        start_index=10,
                    ),
                    source_fps=60.0,
                    timeline_source="frame_info+fps:timestamps",
                    caption="A hand appears.",
                    caption_record={},
                    options=replace(options, first_frame_max_search=1),
                )
            package = build_camera_package(
                spec=spec,
                camera="headset0",
                frame_info=frame_info,
                pose_by_agt=pose_by_agt,
                calibration=_camera_calibration(
                    4,
                    synthesized_index=None,
                    start_index=10,
                ),
                source_fps=60.0,
                timeline_source="frame_info+fps:timestamps",
                caption="A hand appears.",
                caption_record={},
                options=options,
            )

            self.assertEqual(package["length"], 1)
            self.assertEqual(package["first_frame_offset"], 1)
            self.assertEqual(package["first_frame_idx"], 12)
            self.assertTrue(package["first_frame_visibility"] >= 0.3)
            self.assertTrue(package["image_paths"][0].endswith("#frame=000012"))
            np.testing.assert_array_equal(package["raw_frame_ids"], [12])
            np.testing.assert_array_equal(package["video_frame_indices"], [12])
            np.testing.assert_allclose(package["T_w2c"][0], np.eye(4), atol=1e-6)

            expected_rgb = np.zeros((1280, 1024, 3), dtype=np.uint8)
            expected_rgb[..., 0] = 17
            output_path = package_path(options.output_root, spec, "headset0")
            with patch(
                "dataset.show3d._decode_video_frame_uri_rgb",
                return_value=expected_rgb,
            ):
                write_package(
                    output_path,
                    spec,
                    "headset0",
                    package,
                    options,
                )

            stats = validate_package(
                output_path,
                expected_length=1,
                expected_hand_pose_version="v2",
                expected_first_img=True,
                expected_spec=spec,
                expected_camera="headset0",
                expected_options=options,
                expected_caption="A hand appears.",
            )
            self.assertEqual(stats["first_frame_offset"], 1)
            self.assertEqual(stats["first_frame_idx"], 12)
            with self.assertRaisesRegex(ValueError, "build_config_sha256"):
                validate_package(
                    output_path,
                    expected_spec=spec,
                    expected_camera="headset0",
                    expected_options=replace(
                        options,
                        first_frame_min_ratio=0.4,
                    ),
                    expected_caption="A hand appears.",
                )
            with h5py.File(output_path, "r") as h5_file:
                np.testing.assert_array_equal(h5_file["first_img"], expected_rgb)
                self.assertEqual(h5_file.attrs["split"], "test")
                self.assertEqual(h5_file.attrs["source_official_split"], "train")
                self.assertEqual(h5_file["meta"].attrs["first_frame_offset"], 1)

            _write_json(
                spec.pose_path,
                {
                    str(record["index"]): record
                    for record in pose_by_agt.values()
                },
            )
            _write_json(spec.caption_path, {"overall_caption": "A hand appears."})
            _write_json(
                scene_dir / "metadata" / "frame_info.json",
                frame_info,
            )
            _write_json(
                scene_dir / "metadata" / "recording_info.json",
                {"fps": 60.0},
            )
            _write_json(
                scene_dir / "camera_calibration" / "headset0.json",
                _camera_calibration(
                    4,
                    synthesized_index=None,
                    start_index=10,
                ),
            )
            pd.DataFrame(
                [
                    {
                        "scene_id": "visible_later",
                        "subject_id": "SYN003",
                        "activity": "appears",
                        "num_frames": 4,
                        "fps": 60.0,
                        "has_headset0": True,
                        "has_headset1": False,
                        "has_hand_pose": True,
                    },
                    {
                        "scene_id": "train_only",
                        "subject_id": "SYN004",
                        "activity": "unused",
                        "num_frames": 2,
                        "fps": 60.0,
                        "has_headset0": True,
                        "has_headset1": False,
                        "has_hand_pose": True,
                    },
                ]
            ).to_parquet(root / "dataset_index_train.parquet")
            manifest = {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "dataset_schema_version": SCHEMA_VERSION,
                "split": "test",
                "source_official_split": "train",
                "test_subjects": ["SYN003"],
                "hand_pose_version": "v2",
                "cameras": ["headset0"],
                "frame_step": 2,
                "confidence_threshold": 0.5,
                "adjust_first_frame": True,
                "first_frame_min_ratio": 0.3,
                "first_frame_max_search": 2,
                "include_first_img": True,
                "num_shards": 1,
                "shard_id": 0,
                "errors": 0,
                "results": [
                    {
                        "subject_id": "SYN003",
                        "scene_id": "visible_later",
                        "split": "test",
                        "camera": "headset0",
                        "output": str(output_path),
                        "status": "converted",
                        "frames": 1,
                        "source_scene_idx": 0,
                        "first_frame_offset": 1,
                        "first_frame_idx": 12,
                        "source_sampled_frames": 2,
                        "seq_idx": 0,
                    }
                ],
            }
            _write_json(
                options.output_root
                / "_show3d_manifest_test_shard_000_of_001.json",
                manifest,
            )
            packaged_cfg = {
                "DATA_ROOT": root,
                "HAND_POSE_ROOT": root / "hand_pose" / "v2",
                "DATA_SPLIT": "test",
                "SOURCE_SPLIT": "train",
                "TEST_SUBJECTS": ["SYN003"],
                "EXPORT_ROOT": options.output_root,
                "CAMERAS": ["headset0"],
                "FRAME_STEP": 2,
                "CONFIDENCE_THRESHOLD": 0.5,
                "ADJUST_FIRST_FRAME": True,
                "FIRST_FRAME_MIN_RATIO": 0.3,
                "FIRST_FRAME_MAX_SEARCH": 2,
                "INCLUDE_FIRST_IMG": True,
                "USE_PACKAGED_TIMELINE": True,
            }
            packaged_dataset = SHOW3D(packaged_cfg)
            self.assertEqual(len(packaged_dataset.seq_info), 1)
            self.assertEqual(packaged_dataset.seq_info[0]["length"], 1)
            self.assertEqual(
                packaged_dataset.seq_info[0]["first_frame_offset"],
                1,
            )
            self.assertEqual(list(packaged_dataset.seq2idxs[0]), [0])
            self.assertTrue(
                packaged_dataset.get_image_path(0).endswith("#frame=000012")
            )
            self.assertIsNotNone(
                packaged_dataset._collect_hand_bbx_for_idx(0)["lh"]
            )
            extra_path = options.output_root / "test" / "seq_999.h5"
            with h5py.File(extra_path, "w"):
                pass
            with self.assertRaisesRegex(
                ValueError,
                "does not match its manifest",
            ):
                SHOW3D(packaged_cfg)

    def test_test_split_inventory_is_kept_but_supervised_export_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_root = root / "show3d"
            dataset_root.mkdir()
            pd.DataFrame(
                [
                    {
                        "scene_id": "test_scene",
                        "subject_id": "TEST001",
                        "activity": "test",
                        "num_frames": 4,
                        "fps": 60.0,
                        "has_headset0": True,
                        "has_headset1": True,
                        "has_hand_pose": False,
                    }
                ]
            ).to_parquet(dataset_root / "dataset_index_test.parquet")
            dataset = SHOW3D(
                {
                    "DATA_ROOT": dataset_root,
                    "DATA_SPLIT": "test",
                    "EXPORT_ROOT": root / "mano_hand_transl_v6",
                    "WORKERS": 1,
                },
                export_packages=True,
            )

            self.assertEqual([item["seq_idx"] for item in dataset.seq_info], [0, 1])
            with self.assertRaisesRegex(RuntimeError, "no joints supervision"):
                dataset.build_sequence()

    def test_conversion_recovers_timeline_and_writes_joint_only_v6(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_root = root / "show3d"
            output_root = root / "packed"
            subject_id = "SYN001"
            scene_id = "none_test_0001"
            scene_dir = dataset_root / "scenes" / subject_id / scene_id
            pose_path = (
                dataset_root
                / "hand_pose"
                / "v2"
                / "scenes"
                / subject_id
                / scene_id
                / "hand_pose.json"
            )
            caption_path = (
                dataset_root
                / "captions"
                / "v1"
                / "scenes"
                / subject_id
                / scene_id
                / "caption.json"
            )

            poses = {}
            for video_index in range(4):
                agt_frame_id = video_index + 2
                poses[str(video_index)] = {
                    "index": video_index,
                    "agt_frame_id": agt_frame_id,
                    "timestamp": 10.0 + agt_frame_id / 60.0,
                    "missing_cameras": [],
                    "hand_poses": {
                        "0": {
                            "confidence": 0.9,
                            "landmarks_3d_mm": _source_landmarks(agt_frame_id),
                            "landmarks_2d": _source_landmarks_2d(agt_frame_id),
                        },
                        "1": {
                            "confidence": 0.4,
                            "landmarks_3d_mm": _source_landmarks(-agt_frame_id),
                            "landmarks_2d": _source_landmarks_2d(-agt_frame_id),
                        },
                    },
                }
            _write_json(pose_path, poses)
            _write_json(caption_path, {"overall_caption": "A person moves both hands."})
            _write_json(
                scene_dir / "camera_calibration" / "headset0.json",
                _camera_calibration(4, synthesized_index=2),
            )
            scene_dir.mkdir(parents=True, exist_ok=True)
            (scene_dir / "headset0.mp4").touch()

            spec = SceneSpec(
                subject_id=subject_id,
                scene_id=scene_id,
                split="train",
                pose_path=pose_path,
                scene_dir=scene_dir,
                caption_path=caption_path,
                hand_pose_version="v2",
            )
            options = BuildOptions(
                output_root=output_root,
                cameras=("headset0",),
                frame_step=2,
                confidence_threshold=0.5,
                overwrite=False,
            )

            results = convert_scene(spec, options)

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].status, "converted")
            self.assertEqual(
                results[0].timeline_source,
                "camera_calibration_recovery+fps:timestamps",
            )
            output_path = package_path(output_root, spec, "headset0")
            stats = validate_package(
                output_path,
                expected_length=2,
                expected_hand_pose_version="v2",
            )
            self.assertEqual(stats["valid_left_frames"], 1)
            self.assertEqual(stats["valid_right_frames"], 0)

            with h5py.File(output_path, "r") as h5_file:
                self.assertEqual(h5_file.attrs["fps"], 30.0)
                self.assertEqual(h5_file.attrs["source_fps"], 60.0)
                self.assertEqual(h5_file.attrs["world_frame"], "show3d_rig_attached")
                self.assertFalse(h5_file.attrs["world_frame_is_physical"])
                self.assertTrue(h5_file["mask/spv_incam_only"][()])
                self.assertFalse(h5_file["mask/has_mano"][()])
                self.assertTrue(h5_file["mask/has_joint3d"][()])
                self.assertFalse(h5_file["condition_mask/has_cam_mask"][...].any())
                np.testing.assert_array_equal(
                    h5_file["meta/video_frame_indices"], [0, 2]
                )
                np.testing.assert_array_equal(h5_file["meta/raw_frame_ids"], [0, 2])
                np.testing.assert_array_equal(h5_file["meta/agt_frame_ids"], [2, 4])
                self.assertEqual(h5_file.attrs["dataset_id"], "show3d")
                self.assertEqual(h5_file.attrs["source_hand_pose_version"], "v2")
                self.assertEqual(h5_file.attrs["source_landmark_scale"], "corrected_v2")
                self.assertEqual(h5_file.attrs["join_key"], "show3d_0")
                self.assertEqual(h5_file["meta"].attrs["camera_idx"], 0)
                self.assertNotIn("egodex", h5_file.attrs["join_key"])
                self.assertNotIn("hot3d", h5_file.attrs["join_key"])
                joint_valid = h5_file["mask/joint_valid_mask"][...]
                self.assertEqual(int(joint_valid[0, 0].sum()), 20)
                self.assertFalse(joint_valid[..., MISSING_MANO_THUMB_PROXIMAL].any())
                np.testing.assert_allclose(
                    h5_file["joints_3d_w"][0, 0, 0],
                    np.asarray(_source_landmarks(2)[5]) / 1000.0,
                )
                np.testing.assert_allclose(
                    h5_file["joints_3d_w"][0, 0, 4],
                    np.asarray(_source_landmarks(2)[0]) / 1000.0,
                )

            dataset = HandDataset(
                output_root / "train",
                mode="train",
                dataset_name="show3d",
                online_hamer_enabled=True,
            )
            sample = dataset[0]
            batch = collate_padded_sequences([sample, sample])
            self.assertEqual(tuple(batch["joints_3d_c"].shape), (2, 2, 2, 21, 3))
            self.assertTrue(batch["mask"]["spv_incam_only"].all())
            self.assertFalse(batch["mask"]["has_mano"].any())
            self.assertFalse(batch["condition_mask"]["has_cam_mask"].any())

    def test_existing_frame_info_joins_pose_by_agt_not_video_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scene_dir = root / "scenes" / "SYN002" / "none_gap_0002"
            pose_path = root / "pose.json"
            caption_path = root / "caption.json"
            output_root = root / "packed"
            released_agt_ids = [20, 21, 23, 24]
            poses = {}
            for video_index, agt_frame_id in enumerate(released_agt_ids):
                poses[str(video_index)] = {
                    "index": video_index,
                    "agt_frame_id": agt_frame_id,
                    "timestamp": 20.0 + agt_frame_id / 60.0,
                    "missing_cameras": [],
                    "hand_poses": {
                        "0": {
                            "confidence": 0.9,
                            "landmarks_3d_mm": _source_landmarks(agt_frame_id),
                            "landmarks_2d": _source_landmarks_2d(agt_frame_id),
                        },
                        "1": {"confidence": 0.0, "landmarks_3d_mm": None},
                    },
                }
            calibration = _camera_calibration(4, synthesized_index=None)
            for video_index, agt_frame_id in enumerate(released_agt_ids):
                record = calibration["T_WorldFromCamera_by_index"][str(video_index)]
                record["agt_frame_id"] = agt_frame_id
                record["timestamp"] = 20.0 + agt_frame_id / 60.0
            frame_info = [
                {
                    "index": video_index,
                    "agt_frame_id": agt_frame_id,
                    "timestamp": 20.0 + agt_frame_id / 60.0,
                    "missing_cameras": [],
                }
                for video_index, agt_frame_id in enumerate(released_agt_ids)
            ]
            _write_json(pose_path, poses)
            _write_json(caption_path, {"overall_caption": "A hand moves."})
            _write_json(scene_dir / "metadata" / "frame_info.json", frame_info)
            _write_json(scene_dir / "metadata" / "recording_info.json", {"fps": 60})
            _write_json(scene_dir / "camera_calibration" / "headset0.json", calibration)
            (scene_dir / "headset0.mp4").touch()
            spec = SceneSpec(
                subject_id="SYN002",
                scene_id="none_gap_0002",
                split="train",
                pose_path=pose_path,
                scene_dir=scene_dir,
                caption_path=caption_path,
                hand_pose_version="v2",
            )
            options = BuildOptions(output_root, ("headset0",), 2, 0.5, False)

            convert_scene(spec, options)

            with h5py.File(package_path(output_root, spec, "headset0"), "r") as h5_file:
                np.testing.assert_array_equal(h5_file["meta/raw_frame_ids"], [0, 2])
                np.testing.assert_array_equal(h5_file["meta/agt_frame_ids"], [20, 23])
                expected_wrist = np.asarray(_source_landmarks(23)[5]) / 1000.0
                np.testing.assert_allclose(h5_file["joints_3d_w"][1, 0, 0], expected_wrist)


if __name__ == "__main__":
    unittest.main()
