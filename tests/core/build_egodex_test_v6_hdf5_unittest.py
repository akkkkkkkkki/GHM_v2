from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.build_ego_v6_hdf5 import SequenceSpec
from script.build_egodex_test_v6_hdf5 import (
    BBOX_EXPANSION,
    BBOX_SCHEMA,
    DEFAULT_CAMERA_ATOL,
    EGODEX_BBOX_POLICY_VERSION,
    MANIFEST_NAME,
    PLAN_NAME,
    PROGRESS_NAME,
    _build_plan,
    _normalize_t_w2c,
    _write_json_atomic,
    collect_specs,
    convert_egodex_test_one,
    main,
    validate_egodex_test_output,
)
from script.build_ego_v6_hdf5 import append_progress


class EgoDexTestV6BuilderTest(unittest.TestCase):
    def _write_fixture(
        self,
        root: Path,
        *,
        frames: int = 3,
        first_frame_offset: int = 2,
        pathological_slot: tuple[int, int] | None = (1, 1),
    ) -> tuple[Path, Path, Path, np.ndarray]:
        source_dir = root / "source"
        raw_root = root / "raw"
        source_dir.mkdir(parents=True)
        relative = Path("activity") / "clip.hdf5"
        raw_path = raw_root / relative
        raw_path.parent.mkdir(parents=True)
        video_path = raw_path.with_suffix(".mp4")
        video_path.write_bytes(b"synthetic-video-placeholder")

        raw_frames = first_frame_offset + frames + 1
        camera_to_world = np.broadcast_to(
            np.eye(4, dtype=np.float32), (raw_frames, 4, 4)
        ).copy()
        camera_to_world[:, 0, 3] = np.arange(raw_frames, dtype=np.float32) * 0.05
        with h5py.File(raw_path, "w") as raw:
            transforms = raw.create_group("transforms")
            transforms.create_dataset("camera", data=camera_to_world)

        raw_t_w2c = np.linalg.inv(
            camera_to_world[first_frame_offset : first_frame_offset + frames]
        ).astype(np.float32)
        normalized_t_w2c = _normalize_t_w2c(raw_t_w2c)

        joints = np.zeros((frames, 2, 21, 3), dtype=np.float32)
        for frame_idx in range(frames):
            for hand_idx in range(2):
                joints[frame_idx, hand_idx, :, 0] = np.linspace(
                    -0.10 + hand_idx * 0.03,
                    0.10 + hand_idx * 0.03,
                    21,
                )
                joints[frame_idx, hand_idx, :, 1] = np.linspace(-0.05, 0.05, 21)
                joints[frame_idx, hand_idx, :, 2] = 1.0
        if pathological_slot is not None:
            frame_idx, hand_idx = pathological_slot
            joints[frame_idx, hand_idx, :, 0] = np.linspace(-2.0, 2.0, 21)
            joints[frame_idx, hand_idx, :, 2] = 0.01

        intrinsics = np.asarray(
            [[120.0, 0.0, 64.0], [0.0, 120.0, 48.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        source_path = source_dir / "seq_1006.h5"
        with h5py.File(source_path, "w") as source:
            source.attrs["length"] = frames
            source.attrs["join_key"] = "1006"
            source.attrs["caption"] = "synthetic EgoDex test sequence"
            source.create_dataset("K_fullimg", data=intrinsics)
            source.create_dataset("T_w2c", data=normalized_t_w2c)
            source.create_dataset("joints_3d_c", data=joints)
            source.create_dataset(
                "joints_3d_w",
                data=np.zeros((frames, 2, 21, 3), dtype=np.float32),
            )
            source.create_dataset(
                "bbx_xys", data=np.zeros((frames, 2, 3), dtype=np.float32)
            )
            source.create_dataset(
                "f_imgseq", data=np.ones((frames, 2, 8), dtype=np.float32)
            )
            source.create_dataset(
                "first_img", data=np.zeros((96, 128, 3), dtype=np.uint8)
            )

            mask = source.create_group("mask")
            mask.attrs["has_2d"] = False
            mask.attrs["has_cam"] = True
            mask.attrs["has_joint3d"] = True
            mask.attrs["has_mano"] = False
            mask.create_dataset(
                "hand_valid_mask", data=np.ones((frames, 2), dtype=bool)
            )
            mask.create_dataset(
                "joint_valid_mask", data=np.ones((frames, 2, 21), dtype=bool)
            )
            mask.create_dataset(
                "has_f_imgseq_mask", data=np.ones((frames, 2), dtype=bool)
            )
            mask.create_dataset("has_img_mask", data=np.ones(frames, dtype=bool))

            condition = source.create_group("condition_mask")
            condition.create_dataset(
                "has_2d_mask", data=np.zeros(frames, dtype=bool)
            )
            condition.create_dataset(
                "has_cam_mask", data=np.ones(frames, dtype=bool)
            )
            condition.create_dataset(
                "has_scene_mask", data=np.ones(frames, dtype=bool)
            )

            meta = source.create_group("meta")
            meta.attrs["dataset_id"] = "egodex"
            meta.attrs["sequence_id"] = str(relative)
            meta.attrs["first_frame_offset"] = first_frame_offset
            meta.attrs["seq_idx"] = 1006
            meta.attrs["length"] = frames

        return source_path, raw_root, video_path.parent.parent, raw_t_w2c

    def test_conversion_adapts_legacy_fields_without_gt_2d_leak(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source_path, raw_root, video_root, expected_raw_t_w2c = (
                self._write_fixture(root)
            )
            output_path = root / "output" / source_path.name
            result = convert_egodex_test_one(
                SequenceSpec("egodex", "test", source_path, output_path),
                raw_root=raw_root,
                video_root=video_root,
                camera_atol=1e-4,
            )

            self.assertEqual(result.frames, 3)
            self.assertEqual(result.valid_bbox_slots, 5)
            self.assertTrue(
                validate_egodex_test_output(
                    output_path,
                    expected_frames=3,
                    source=source_path,
                    expected_bbox_digest=result.bbox_sha256,
                )
            )
            with h5py.File(output_path, "r") as output:
                self.assertNotIn("f_imgseq", output)
                self.assertNotIn("has_f_imgseq_mask", output["mask"])
                self.assertEqual(
                    output.attrs["bbox_schema_version"], BBOX_SCHEMA
                )
                self.assertEqual(
                    output.attrs["bbox_policy_version"],
                    EGODEX_BBOX_POLICY_VERSION,
                )
                self.assertTrue(output.attrs["has_T_w2c_raw"])
                np.testing.assert_allclose(
                    output["T_w2c_raw"], expected_raw_t_w2c, atol=1e-6
                )
                np.testing.assert_array_equal(output["kp2d"], 0.0)
                self.assertFalse(output["condition_mask/has_2d_mask"][...].any())
                self.assertFalse(output["mask"].attrs["has_2d"])

                bbox_valid = output["mask/has_bbx_mask"][...]
                model_bbox = output["bbx_xys"][...]
                tight_bbox = output["bbx_tight_xys"][...]
                self.assertFalse(bbox_valid[1, 1])
                np.testing.assert_array_equal(model_bbox[1, 1], 0.0)
                np.testing.assert_allclose(
                    model_bbox[bbox_valid, 2],
                    tight_bbox[bbox_valid, 2] * BBOX_EXPANSION,
                    atol=1e-5,
                )
                paths = output["image_paths"].asstr()[...].tolist()
                self.assertTrue(paths[0].endswith("#frame=000002"))
                self.assertTrue(paths[-1].endswith("#frame=000004"))

    def test_validator_rejects_nonzero_placeholder_kp2d(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source_path, raw_root, video_root, _ = self._write_fixture(
                root, pathological_slot=None
            )
            output_path = root / "output" / source_path.name
            convert_egodex_test_one(
                SequenceSpec("egodex", "test", source_path, output_path),
                raw_root=raw_root,
                video_root=video_root,
                camera_atol=1e-4,
            )
            with h5py.File(output_path, "r+") as output:
                output["kp2d"][0, 0, 0, 0] = 1.0
            self.assertFalse(
                validate_egodex_test_output(
                    output_path,
                    expected_frames=3,
                    source=source_path,
                )
            )

    def test_main_publishes_only_the_test_directory_and_relative_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source_path, raw_root, video_root, _ = self._write_fixture(
                root, first_frame_offset=0, pathological_slot=None
            )
            output_dir = root / "v6" / "egodex" / "test"
            exit_code = main(
                [
                    "--source-dir",
                    str(source_path.parent),
                    "--raw-root",
                    str(raw_root),
                    "--video-root",
                    str(video_root),
                    "--output-dir",
                    str(output_dir),
                    "--workers",
                    "1",
                ]
            )

            self.assertEqual(exit_code, 0)
            self.assertTrue((output_dir / source_path.name).is_file())
            self.assertTrue((output_dir / PLAN_NAME).is_file())
            self.assertFalse(
                output_dir.with_name(f"{output_dir.name}.building").exists()
            )
            manifest = json.loads(
                (output_dir / MANIFEST_NAME).read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["total_files"], 1)
            self.assertEqual(manifest["total_frames"], 3)
            self.assertEqual(
                manifest["files"][0]["output"],
                f"egodex/test/{source_path.name}",
            )

    def test_resume_revalidates_completed_staging_before_publish(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source_path, raw_root, video_root, _ = self._write_fixture(
                root, pathological_slot=None
            )
            output_dir = (root / "v6" / "egodex" / "test").resolve()
            staging_dir = output_dir.with_name(f"{output_dir.name}.building")
            staging_dir.mkdir(parents=True)
            specs = collect_specs(source_path.parent.resolve(), staging_dir)
            plan = _build_plan(
                specs,
                source_dir=source_path.parent.resolve(),
                raw_root=raw_root.resolve(),
                video_root=video_root.resolve(),
                output_dir=output_dir,
                max_files=None,
                camera_atol=DEFAULT_CAMERA_ATOL,
            )
            _write_json_atomic(staging_dir / PLAN_NAME, plan)
            result = convert_egodex_test_one(
                specs[0],
                raw_root=raw_root.resolve(),
                video_root=video_root.resolve(),
                camera_atol=DEFAULT_CAMERA_ATOL,
            )
            append_progress(staging_dir / PROGRESS_NAME, result)

            exit_code = main(
                [
                    "--source-dir",
                    str(source_path.parent),
                    "--raw-root",
                    str(raw_root),
                    "--video-root",
                    str(video_root),
                    "--output-dir",
                    str(output_dir),
                    "--workers",
                    "1",
                    "--resume",
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue((output_dir / source_path.name).is_file())
            self.assertFalse(staging_dir.exists())

    def test_main_refuses_to_overwrite_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            source_path, raw_root, video_root, _ = self._write_fixture(root)
            output_dir = root / "v6" / "egodex" / "test"
            output_dir.mkdir(parents=True)
            marker = output_dir / "belongs-to-user"
            marker.write_text("keep", encoding="utf-8")

            with self.assertRaises(SystemExit):
                main(
                    [
                        "--source-dir",
                        str(source_path.parent),
                        "--raw-root",
                        str(raw_root),
                        "--video-root",
                        str(video_root),
                        "--output-dir",
                        str(output_dir),
                        "--workers",
                        "1",
                    ]
                )
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
