from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import torch

from model.gen_hand import combine_image_bbox_masks
from script.eval_metrics.shared_detector_frontend import (
    IMAGE_RESOLVER_VERSION,
    SCHEMA_VERSION,
    cache_matches,
    expected_manifest,
    image_paths_from_h5,
    save_artifact,
    shared_detector_cache_current,
    xyxy_to_square,
)
from script.eval_metrics.cam_metrics import cam_metric_metadata
from script.eval_metrics.model_metrics import pseudo_world_metric_metadata
from script.eval_metrics.h5_sample import load_h5_sample, prepare_image_paths
from script.eval_metrics.hawor_hot3d_sample import image_path_for_frame
from script.eval_metrics.shared_detector_protocol import (
    METRIC_KEYS,
    hamer_kp2d_from_frontend,
    prepare_samples,
    reusable_metrics,
    weighted_average,
)


class SharedDetectorProtocolTest(unittest.TestCase):
    def test_hamer_kp2d_projects_camera_joints_and_masks_missing_hands(self) -> None:
        joints = torch.zeros(2, 2, 21, 3)
        joints[..., 0] = 0.1
        joints[..., 1] = 0.2
        joints[..., 2] = 2.0
        sample = {
            "K_fullimg": torch.tensor(
                [[100.0, 0.0, 10.0], [0.0, 200.0, 20.0], [0.0, 0.0, 1.0]]
            )
        }
        frontend = {
            "prediction_mask": torch.tensor([[True, False], [True, True]]),
            "prediction": {"pred_geom_c": {"joints": joints}},
        }

        kp2d = hamer_kp2d_from_frontend(sample, frontend, length=2)

        self.assertEqual(tuple(kp2d.shape), (2, 2, 21, 3))
        self.assertTrue(torch.allclose(kp2d[0, 0, 0], torch.tensor([15.0, 40.0, 1.0])))
        self.assertTrue(torch.equal(kp2d[0, 1], torch.zeros(21, 3)))

    def test_image_paths_from_root_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_h5 = root / "seq_63.h5"
            image_root = root / "images"
            image_root.mkdir()
            (image_root / "frame_000000.png").write_bytes(b"frame-0")
            (image_root / "frame_000001.png").write_bytes(b"frame-1")
            with h5py.File(source_h5, "w") as handle:
                handle.attrs["length"] = 2
                handle.create_dataset(
                    "image_paths",
                    data=np.asarray(
                        ["frame_000000.png", "frame_000001.png"],
                        dtype=h5py.string_dtype("utf-8"),
                    ),
                )

            self.assertEqual(
                image_paths_from_h5(source_h5, image_root),
                [image_root / "frame_000000.png", image_root / "frame_000001.png"],
            )

    def test_image_paths_prefer_relocatable_mano_hand_rgb_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_h5 = root / "packages/hot3d/test/seq_63.h5"
            source_h5.parent.mkdir(parents=True)
            direct_rgb_root = root / "mano-hand/rgb"
            sequence_dir = direct_rgb_root / "hot3d/test/seq_63"
            sequence_dir.mkdir(parents=True)
            expected_paths = [
                sequence_dir / "000000.png",
                sequence_dir / "000001.png",
            ]
            for index, image_path in enumerate(expected_paths):
                image_path.write_bytes(f"frame-{index}".encode("utf-8"))
            with h5py.File(source_h5, "w") as handle:
                handle.attrs["length"] = 2
                meta = handle.create_group("meta")
                meta.attrs["dataset_id"] = "hot3dclip"
                handle.create_dataset(
                    "image_paths",
                    data=np.asarray(
                        [
                            "/unmounted/legacy/seq_63/000000.png",
                            "/unmounted/legacy/seq_63/000001.png",
                        ],
                        dtype=h5py.string_dtype("utf-8"),
                    ),
                )

            self.assertEqual(
                image_paths_from_h5(
                    source_h5,
                    Path("/"),
                    direct_rgb_root=direct_rgb_root,
                ),
                expected_paths,
            )
            sample = load_h5_sample(source_h5)
            prepare_image_paths(
                sample,
                Path("/"),
                None,
                direct_rgb_root=direct_rgb_root,
            )
            self.assertEqual(
                image_path_for_frame(sample, Path("/"), 1),
                expected_paths[1],
            )

    def test_image_paths_fail_when_source_frames_are_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_h5 = root / "packages/hot3d/test/seq_63.h5"
            source_h5.parent.mkdir(parents=True)
            with h5py.File(source_h5, "w") as handle:
                handle.attrs["length"] = 1
                meta = handle.create_group("meta")
                meta.attrs["dataset_id"] = "hot3dclip"
                handle.create_dataset(
                    "image_paths",
                    data=np.asarray(
                        ["/unmounted/legacy/seq_63/000000.png"],
                        dtype=h5py.string_dtype("utf-8"),
                    ),
                )

            with self.assertRaisesRegex(
                FileNotFoundError, "source RGB frames are missing"
            ):
                image_paths_from_h5(
                    source_h5,
                    Path("/"),
                    direct_rgb_root=root / "missing-rgb",
                )

    def test_hamer_path_resolution_from_root_image_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_h5 = root / "seq_63.h5"
            image_root = root / "images"
            with h5py.File(source_h5, "w") as handle:
                handle.attrs["length"] = 2
                meta = handle.create_group("meta")
                meta.attrs["dataset_id"] = "hot3dclip"
                handle.create_dataset(
                    "image_paths",
                    data=np.asarray(
                        ["frame_000000.png", "frame_000001.png"],
                        dtype=h5py.string_dtype("utf-8"),
                    ),
                )

            sample = load_h5_sample(source_h5)
            self.assertEqual(
                sample["meta"]["img_paths"],
                ["frame_000000.png", "frame_000001.png"],
            )
            self.assertEqual(
                image_path_for_frame(sample, image_root, 1),
                image_root / "frame_000001.png",
            )

    def test_square_box_conversion(self) -> None:
        value = xyxy_to_square(torch.tensor([10.0, 20.0, 50.0, 40.0]).numpy())
        self.assertEqual(value.tolist(), [30.0, 30.0, 40.0])

    def test_manifest_cache_requires_all_identity_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            expected = {"schema_version": 1, "threshold": 0.2, "image_signature": "abc"}
            path.write_text(json.dumps(expected), encoding="utf-8")
            self.assertTrue(cache_matches(path, expected))
            self.assertFalse(cache_matches(path, {**expected, "threshold": 0.3}))

    def test_current_manifest_names_the_image_resolver(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.h5"
            weights = root / "weights.pt"
            image = root / "frame.png"
            source.touch()
            weights.write_bytes(b"weights")
            image.write_bytes(b"image")

            manifest = expected_manifest(source, weights, [image], 0.2)

            self.assertEqual(manifest["schema_version"], SCHEMA_VERSION)
            self.assertEqual(manifest["image_resolver_version"], IMAGE_RESOLVER_VERSION)

    def test_artifact_manifest_is_published_with_complete_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "seq_1"
            arrays = {
                "boxes_xyxy": np.zeros((1, 2, 4), dtype=np.float32),
                "bbx_xys": np.ones((1, 2, 3), dtype=np.float32),
                "scores": np.ones((1, 2), dtype=np.float32),
                "track_ids": np.zeros((1, 2), dtype=np.int64),
                "detection_mask": np.ones((1, 2), dtype=bool),
            }
            manifest = {"schema_version": SCHEMA_VERSION}

            save_artifact(out_dir, arrays, manifest)

            self.assertTrue((out_dir / "manifest.json").is_file())
            with np.load(out_dir / "detections.npz") as payload:
                np.testing.assert_array_equal(payload["bbx_xys"], arrays["bbx_xys"])
            with h5py.File(out_dir / "bbox_overlay.h5", "r") as handle:
                np.testing.assert_array_equal(handle["bbx_xys"][:], arrays["bbx_xys"])

    def test_shared_detector_cache_requires_current_artifacts_and_manifest(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_h5 = root / "seq_1.h5"
            image_root = root / "images"
            image_root.mkdir()
            image_path = image_root / "frame.jpg"
            image_path.write_bytes(b"frame")
            with h5py.File(source_h5, "w") as handle:
                handle.attrs["length"] = 1
                meta = handle.create_group("meta")
                meta.attrs["dataset_id"] = "hot3d"
                meta.create_dataset(
                    "img_paths",
                    data=np.asarray(["frame.jpg"], dtype=h5py.string_dtype("utf-8")),
                )
            weights = root / "detector.pt"
            weights.write_bytes(b"weights")
            out_dir = root / "cache"
            out_dir.mkdir()
            (out_dir / "detections.npz").write_bytes(b"detections")
            (out_dir / "bbox_overlay.h5").write_bytes(b"overlay")
            detector_sha256 = "precomputed-detector-sha"
            manifest = expected_manifest(
                source_h5,
                weights,
                [image_path],
                0.2,
                detector_sha256=detector_sha256,
            )
            (out_dir / "manifest.json").write_text(
                json.dumps({**manifest, "status": "ok"}),
                encoding="utf-8",
            )

            with mock.patch(
                "script.eval_metrics.shared_detector_frontend.sha256_file",
                side_effect=AssertionError("precomputed SHA should be reused"),
            ):
                self.assertTrue(
                    shared_detector_cache_current(
                        source_h5,
                        out_dir,
                        weights,
                        image_root,
                        threshold=0.2,
                        detector_sha256=detector_sha256,
                    )
                )
            (out_dir / "manifest.json").write_text(
                json.dumps({**manifest, "status": "publishing"}),
                encoding="utf-8",
            )
            self.assertFalse(
                shared_detector_cache_current(
                    source_h5,
                    out_dir,
                    weights,
                    image_root,
                    detector_sha256=detector_sha256,
                )
            )
            (out_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            self.assertFalse(
                shared_detector_cache_current(
                    source_h5,
                    out_dir,
                    weights,
                    image_root,
                    threshold=0.3,
                    detector_sha256=detector_sha256,
                )
            )
            self.assertFalse(
                shared_detector_cache_current(
                    source_h5,
                    out_dir,
                    weights,
                    image_root,
                    threshold=0.2,
                    force=True,
                    detector_sha256=detector_sha256,
                )
            )
            self.assertFalse(
                shared_detector_cache_current(
                    source_h5,
                    out_dir,
                    weights,
                    image_root,
                    detector_sha256="different-detector-sha",
                )
            )

            for artifact_name in (
                "detections.npz",
                "bbox_overlay.h5",
                "manifest.json",
            ):
                artifact_path = out_dir / artifact_name
                artifact_contents = artifact_path.read_bytes()
                artifact_path.unlink()
                with self.subTest(missing=artifact_name), mock.patch(
                    "script.eval_metrics.shared_detector_frontend.sha256_file",
                    side_effect=AssertionError(
                        "missing artifacts should short-circuit"
                    ),
                ):
                    self.assertFalse(
                        shared_detector_cache_current(
                            source_h5,
                            out_dir,
                            weights,
                            image_root,
                        )
                    )
                artifact_path.write_bytes(artifact_contents)

            image_path.write_bytes(b"changed-frame")
            self.assertFalse(
                shared_detector_cache_current(
                    source_h5,
                    out_dir,
                    weights,
                    image_root,
                    detector_sha256=detector_sha256,
                )
            )

    def test_bbox_mask_controls_cliffcam_per_hand(self) -> None:
        image = torch.tensor([[True, False]])
        bbox = torch.tensor([[[True, False], [True, True]]])
        actual = combine_image_bbox_masks(image, bbox, 1, 2)
        expected = torch.tensor([[[True, False], [False, False]]])
        self.assertTrue(torch.equal(actual, expected))

    def test_prepare_detector_and_gt_samples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = {
                "length": 2,
                "bbx_xys": torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]] * 2),
                "mask": {
                    "hand_valid_mask": torch.ones(2, 2, dtype=torch.bool),
                    "has_img_mask": torch.ones(2, dtype=torch.bool),
                },
            }
            torch.save(base, root / "sample.pt")
            detector_bbox = torch.tensor([[[10.0, 20.0, 30.0], [0.0, 0.0, 0.0]]] * 2)
            detector_mask = torch.tensor([[True, False], [True, False]])
            with h5py.File(root / "overlay.h5", "w") as handle:
                handle.create_dataset("bbx_xys", data=detector_bbox.numpy())
                group = handle.create_group("mask")
                group.create_dataset("has_bbx_mask", data=detector_mask.numpy())
            torch.save(
                {
                    "f_imgseq": torch.ones(2, 2, 1024),
                    "has_f_imgseq_mask": detector_mask,
                    "prediction": {},
                },
                root / "detector.pt",
            )
            torch.save(
                {
                    "f_imgseq": torch.full((2, 2, 1024), 2.0),
                    "has_f_imgseq_mask": torch.ones(2, 2, dtype=torch.bool),
                    "prediction": {},
                },
                root / "gt.pt",
            )
            prepare_samples(
                root / "sample.pt",
                root / "overlay.h5",
                root / "detector.pt",
                root / "gt.pt",
                root / "out",
            )
            detector = torch.load(
                root / "out/detector/sample.pt", map_location="cpu", weights_only=False
            )
            gt = torch.load(
                root / "out/gt/sample.pt", map_location="cpu", weights_only=False
            )
            self.assertTrue(
                torch.equal(detector["mask"]["has_bbx_mask"], detector_mask)
            )
            self.assertEqual(float(detector["f_imgseq"].mean()), 1.0)
            self.assertEqual(float(gt["f_imgseq"].mean()), 2.0)

    def test_prepare_samples_keeps_ours_refit_and_hamer_v7_gt_separate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ours_base = {
                "length": 1,
                "gt_tag": "ours_refit",
                "bbx_xys": torch.full((1, 2, 3), 3.0),
                "mask": {"hand_valid_mask": torch.ones(1, 2, dtype=torch.bool)},
            }
            hamer_base = {
                "length": 1,
                "gt_tag": "v7",
                "bbx_xys": torch.full((1, 2, 3), 9.0),
                "mask": {"hand_valid_mask": torch.ones(1, 2, dtype=torch.bool)},
            }
            torch.save(ours_base, root / "ours.pt")
            (root / "v7.h5").touch()
            detector_bbox = torch.full((1, 2, 3), 5.0)
            detector_mask = torch.ones(1, 2, dtype=torch.bool)
            with h5py.File(root / "overlay.h5", "w") as handle:
                handle.create_dataset("bbx_xys", data=detector_bbox.numpy())
                group = handle.create_group("mask")
                group.create_dataset("has_bbx_mask", data=detector_mask.numpy())

            def frontend(value: float) -> dict[str, object]:
                return {
                    "f_imgseq": torch.full((1, 2, 4), value),
                    "has_f_imgseq_mask": detector_mask,
                    "prediction": {},
                }

            torch.save(frontend(1.0), root / "detector.pt")
            torch.save(frontend(2.0), root / "ours_gt.pt")
            torch.save(frontend(3.0), root / "hamer_gt.pt")
            with mock.patch(
                "script.eval_metrics.shared_detector_protocol.load_eval_sample",
                return_value=hamer_base,
            ):
                prepare_samples(
                    root / "ours.pt",
                    root / "overlay.h5",
                    root / "detector.pt",
                    root / "ours_gt.pt",
                    root / "out",
                    hamer_base_h5=root / "v7.h5",
                    hamer_gt_frontend=root / "hamer_gt.pt",
                )

            ours = torch.load(root / "out/gt/sample.pt", weights_only=False)
            hamer = torch.load(
                root / "predictions/hamer_gt/sample.pt", weights_only=False
            )
            self.assertEqual(ours["gt_tag"], "ours_refit")
            self.assertEqual(hamer["gt_tag"], "v7")
            self.assertEqual(float(ours["bbx_xys"].mean()), 3.0)
            self.assertEqual(float(hamer["bbx_xys"].mean()), 9.0)
            self.assertEqual(float(ours["f_imgseq"].mean()), 2.0)
            self.assertEqual(float(hamer["f_imgseq"].mean()), 3.0)

    def test_prepare_samples_reuses_current_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = {
                "length": 1,
                "bbx_xys": torch.ones(1, 2, 3),
                "mask": {"hand_valid_mask": torch.ones(1, 2, dtype=torch.bool)},
            }
            torch.save(base, root / "sample.pt")
            with h5py.File(root / "overlay.h5", "w") as handle:
                handle.create_dataset("bbx_xys", data=torch.ones(1, 2, 3).numpy())
                group = handle.create_group("mask")
                group.create_dataset(
                    "has_bbx_mask",
                    data=torch.ones(1, 2, dtype=torch.bool).numpy(),
                )
            frontend = {
                "f_imgseq": torch.ones(1, 2, 4),
                "has_f_imgseq_mask": torch.ones(1, 2, dtype=torch.bool),
                "prediction": {},
            }
            torch.save(frontend, root / "detector.pt")
            torch.save(frontend, root / "gt.pt")
            out = root / "out"

            prepare_samples(
                root / "sample.pt",
                root / "overlay.h5",
                root / "detector.pt",
                root / "gt.pt",
                out,
            )
            target = out / "detector/sample.pt"
            first_mtime = target.stat().st_mtime_ns
            prepare_samples(
                root / "sample.pt",
                root / "overlay.h5",
                root / "detector.pt",
                root / "gt.pt",
                out,
            )

            self.assertEqual(target.stat().st_mtime_ns, first_mtime)

    def test_metric_cache_requires_current_inputs_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory) / "prediction"
            data_dir.mkdir()
            sample_path = data_dir / "sample.pt"
            prediction_path = data_dir / "predict_output.pt"
            torch.save({}, sample_path)
            torch.save({}, prediction_path)
            out_json = Path(directory) / "metrics.json"
            metrics = {
                **{key: None for key in METRIC_KEYS},
                **cam_metric_metadata("egodex", 30.0, "dataset_default"),
                **pseudo_world_metric_metadata("T_w2c_raw"),
                "sample": str(sample_path),
                "prediction": str(prediction_path),
                "protocol_mask": "gt_bbox",
                "gt_geometry_schema": "joints_3d_c_v1",
                "valid_accel_triplets": 0,
                "valid_rte_frames": 0,
                "w_valid_hand_frames": 0,
                "wa_valid_hand_frames": 0,
            }
            out_json.write_text(json.dumps(metrics), encoding="utf-8")

            self.assertIsNotNone(
                reusable_metrics(data_dir, out_json, "egodex", "gt_bbox")
            )

            newer = out_json.stat().st_mtime_ns + 1_000_000
            os.utime(sample_path, ns=(newer, newer))
            self.assertIsNone(reusable_metrics(data_dir, out_json, "egodex", "gt_bbox"))

    def test_acceleration_uses_triplet_weight(self) -> None:
        rows = [
            {
                "valid_hand_frames": 100,
                "valid_accel_triplets": 1,
                "cam_accel_error_mps2": 10.0,
            },
            {
                "valid_hand_frames": 1,
                "valid_accel_triplets": 3,
                "cam_accel_error_mps2": 2.0,
            },
        ]
        self.assertAlmostEqual(weighted_average(rows)["cam_accel_error_mps2"], 4.0)

    def test_w_and_wa_use_their_evaluable_hand_frame_counts(self) -> None:
        rows = [
            {
                "w_mpjpe_mm": 10.0,
                "wa_mpjpe_mm": 4.0,
                "w_valid_hand_frames": 1,
                "wa_valid_hand_frames": 3,
            },
            {
                "w_mpjpe_mm": 30.0,
                "wa_mpjpe_mm": 8.0,
                "w_valid_hand_frames": 3,
                "wa_valid_hand_frames": 1,
            },
        ]

        result = weighted_average(rows)

        self.assertEqual(result["w_mpjpe_mm"], 25.0)
        self.assertEqual(result["wa_mpjpe_mm"], 5.0)


if __name__ == "__main__":
    unittest.main()
