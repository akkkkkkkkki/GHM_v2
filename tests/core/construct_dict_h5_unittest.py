from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import torch
import hamer.encode_imgseq as encode_imgseq

from dataset.batching import collate_by_length
from dataset.hand_dataset import (
    HandDataset,
    VisualConditionChoice,
    build_external_imgseq_index,
    load_external_visual_sidecar,
)
from script.construct_dict import (
    DATASET_CHOICES,
    augment_gt_bbox_sequence,
    build_sidecar_metadata,
    build_visual_frontend_masks,
    detections_to_fixed_hand_slots,
    encode_ego_img_h5,
    get_ego_img_input_dir,
    get_gt_aug_output_dir,
    get_gt_output_dir,
    get_hamer_output_dir,
    get_rescale_factor,
    parse_resume_path_maps,
    read_ego_img_h5,
    read_gt_bbox_h5,
    resolve_hand_detector_class_ids,
    sidecar_is_complete,
    validate_canonical_gt_bbox_source,
    write_visual_frontend_h5,
    xyxy_to_square,
)


def fake_detections(length: int) -> dict[str, torch.Tensor]:
    return {
        "boxes_xyxy": torch.zeros(length, 2, 4, dtype=torch.float32),
        "bbx_xys": torch.zeros(length, 2, 3, dtype=torch.float32),
        "scores": torch.zeros(length, 2, dtype=torch.float32),
        "track_ids": torch.full((length, 2), -1, dtype=torch.int64),
        "detection_mask": torch.zeros(length, 2, dtype=torch.bool),
    }


class ConstructDictH5Test(unittest.TestCase):
    def test_arctic_is_registered(self) -> None:
        self.assertIn("arctic", DATASET_CHOICES)
        self.assertEqual(get_rescale_factor("arctic", None), 2.0)

    def test_yolo_box_has_no_implicit_expansion(self) -> None:
        box = torch.tensor([10.0, 20.0, 30.0, 60.0])
        self.assertTrue(torch.equal(xyxy_to_square(box), torch.tensor([20.0, 40.0, 40.0])))
        self.assertTrue(
            torch.equal(
                xyxy_to_square(box, bbox_scale=1.5),
                torch.tensor([20.0, 40.0, 60.0]),
            )
        )

    def test_gt_bbox_augmentation_is_deterministic_and_temporally_coherent(self) -> None:
        bbox = torch.tensor(
            [
                [[100.0, 200.0, 80.0], [300.0, 220.0, 60.0]],
                [[110.0, 205.0, 100.0], [305.0, 225.0, 75.0]],
                [[120.0, 210.0, 120.0], [310.0, 230.0, 90.0]],
            ]
        )
        mask = torch.ones(3, 2, dtype=torch.bool)
        kwargs = {
            "dataset_name": "egodex",
            "split": "train",
            "join_key": "42",
            "base_seed": 20260723,
            "probability": 1.0,
            "scale_min": 0.6,
            "scale_max": 1.3,
            "center_shift_factor": 0.12,
        }
        first, first_info = augment_gt_bbox_sequence(bbox, mask, **kwargs)
        second, second_info = augment_gt_bbox_sequence(bbox, mask, **kwargs)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first_info, second_info)

        scale_ratio = first[..., 2] / bbox[..., 2]
        normalized_shift = (first[..., :2] - bbox[..., :2]) / bbox[..., 2:3]
        torch.testing.assert_close(scale_ratio, scale_ratio[:1].expand_as(scale_ratio))
        torch.testing.assert_close(
            normalized_shift,
            normalized_shift[:1].expand_as(normalized_shift),
        )
        different, _ = augment_gt_bbox_sequence(
            bbox,
            mask,
            **{**kwargs, "join_key": "43"},
        )
        self.assertFalse(torch.equal(first, different))

    def test_fixed_slots_choose_highest_confidence_and_keep_missing_zero(self) -> None:
        selected = detections_to_fixed_hand_slots(
            boxes_xyxy=torch.tensor(
                [
                    [0.0, 0.0, 10.0, 20.0],
                    [10.0, 10.0, 40.0, 30.0],
                ]
            ),
            scores=torch.tensor([0.2, 0.9]),
            classes=torch.tensor([0, 0]),
            track_ids=torch.tensor([5, 8]),
        )
        self.assertTrue(torch.equal(selected["detection_mask"], torch.tensor([True, False])))
        self.assertTrue(torch.equal(selected["bbx_xys"][0], torch.tensor([25.0, 20.0, 30.0])))
        self.assertTrue(torch.equal(selected["bbx_xys"][1], torch.zeros(3)))
        self.assertEqual(int(selected["track_ids"][0]), 8)

    def test_detector_class_validation_rejects_coco(self) -> None:
        self.assertEqual(resolve_hand_detector_class_ids({0: "left", 1: "right"}), (0, 1))
        with self.assertRaisesRegex(RuntimeError, "not a hand detector"):
            resolve_hand_detector_class_ids({0: "person", 1: "bicycle"})

    def test_masks_zero_out_missing_detection(self) -> None:
        bbox = torch.tensor(
            [
                [[10.0, 20.0, 30.0], [0.0, 0.0, 0.0]],
                [[10.0, 20.0, 30.0], [40.0, 50.0, 20.0]],
            ]
        )
        features = torch.ones(2, 2, 1024)
        detector_mask = torch.tensor([[True, False], [False, True]])
        masks = build_visual_frontend_masks(bbox, features, bbox_mask=detector_mask)
        self.assertTrue(torch.equal(masks["has_bbx_mask"], detector_mask))
        self.assertTrue(torch.equal(masks["has_f_imgseq_mask"], detector_mask))

    def test_h5_write_resume_and_minimal_load(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.h5"
            length = 3
            bbox = torch.tensor(
                [
                    [[10.0, 20.0, 30.0], [40.0, 50.0, 20.0]],
                    [[10.0, 20.0, 30.0], [0.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0], [40.0, 50.0, 20.0]],
                ]
            )
            features = torch.ones(length, 2, 1024)
            detection_mask = bbox[..., 2] > 0
            detections = fake_detections(length)
            detections["detection_mask"] = detection_mask
            metadata = {
                "cache_key": "hot3dclip_0",
                "detector_threshold": 0.3,
                "visual_frontend_mode": "yolo",
            }
            write_visual_frontend_h5(
                path,
                bbx_xys=bbox,
                feats_seq=features,
                bbox_mask=detection_mask,
                detections=detections,
                metadata=metadata,
            )

            complete, reason = sidecar_is_complete(
                path,
                expected_length=length,
                expected_metadata=metadata,
            )
            self.assertTrue(complete, reason)
            source_stat_changed, reason = sidecar_is_complete(
                path,
                expected_length=length,
                expected_metadata={
                    **metadata,
                    "source_size": 999999,
                    "source_mtime_ns": 888888,
                },
            )
            self.assertTrue(source_stat_changed, reason)
            mismatch, _ = sidecar_is_complete(
                path,
                expected_length=length,
                expected_metadata={**metadata, "detector_threshold": 0.4},
            )
            self.assertFalse(mismatch)

            with h5py.File(path, "r") as handle:
                self.assertEqual(handle["f_imgseq"].compression, "gzip")
                self.assertEqual(handle.attrs["status"], "complete")
                self.assertTrue(np.all(handle["f_imgseq"][1, 1] == 0))
                self.assertIn("detector_meta", handle)

            loaded = load_external_visual_sidecar(path)
            self.assertEqual(tuple(loaded["f_imgseq"].shape), (length, 2, 1024))
            self.assertNotIn("detector_meta", loaded)
            self.assertTrue(
                torch.equal(loaded["mask"]["has_bbx_mask"], detection_mask)
            )

    def test_show3d_da3_resume_requires_identical_gt_aug_bbox(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "seq_1.h5"
            output_path = root / "show3d_1.h5"
            with h5py.File(source_path, "w") as source:
                source.attrs.update(
                    {
                        "dataset_id": "show3d",
                        "contains_xyzmap": True,
                        "depth_alignment_schema_version": (
                            "show3d_da3_joint_scale_v1"
                        ),
                    }
                )
                source.create_dataset(
                    "xyzmap",
                    data=np.zeros((2, 2, 3), dtype=np.float32),
                )
                source.create_dataset(
                    "K_depth",
                    data=np.eye(3, dtype=np.float32),
                )
                source.create_group("depth_alignment_info")

            bbox = torch.tensor(
                [
                    [[10.0, 20.0, 30.0], [40.0, 50.0, 20.0]],
                    [[12.0, 22.0, 32.0], [42.0, 52.0, 22.0]],
                ]
            )
            bbox_mask = torch.ones(2, 2, dtype=torch.bool)
            old_metadata = {
                "source_h5": str(source_path),
                "source_size": 100,
                "source_mtime_ns": 200,
                "gt_bbox_source_h5": str(source_path),
                "gt_bbox_source_size": 100,
                "gt_bbox_source_mtime_ns": 200,
                "cache_key": "show3d_1",
                "visual_frontend_mode": "gt_aug",
                "visual_bbox_source": "augmented_gt_bbox",
            }
            write_visual_frontend_h5(
                output_path,
                bbx_xys=bbox,
                feats_seq=torch.ones(2, 2, 1024),
                bbox_mask=bbox_mask,
                detections={},
                metadata=old_metadata,
            )
            current_metadata = {
                **old_metadata,
                "source_size": source_path.stat().st_size,
                "source_mtime_ns": source_path.stat().st_mtime_ns,
                "gt_bbox_source_size": source_path.stat().st_size,
                "gt_bbox_source_mtime_ns": source_path.stat().st_mtime_ns,
            }

            strict, _ = sidecar_is_complete(
                output_path,
                expected_length=2,
                expected_metadata=current_metadata,
                expected_bbx_xys=bbox,
                expected_bbox_mask=bbox_mask,
            )
            compatible, reason = sidecar_is_complete(
                output_path,
                expected_length=2,
                expected_metadata=current_metadata,
                allow_show3d_da3_stat_resume=True,
                expected_bbx_xys=bbox,
                expected_bbox_mask=bbox_mask,
            )
            changed_bbox, _ = sidecar_is_complete(
                output_path,
                expected_length=2,
                expected_metadata=current_metadata,
                allow_show3d_da3_stat_resume=True,
                expected_bbx_xys=bbox + 1.0,
                expected_bbox_mask=bbox_mask,
            )

            self.assertFalse(strict)
            self.assertTrue(compatible, reason)
            self.assertFalse(changed_bbox)

    def test_resume_accepts_legacy_yolo_visual_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "legacy_yolo.h5"
            length = 2
            bbox = torch.tensor(
                [
                    [[10.0, 20.0, 30.0], [40.0, 50.0, 20.0]],
                    [[12.0, 22.0, 32.0], [42.0, 52.0, 22.0]],
                ]
            )
            features = torch.ones(length, 2, 1024)
            legacy_metadata = {
                "cache_key": "legacy_0",
                "detector_weights": "/tmp/detector.pt",
                "detector_threshold": 0.3,
                "detector_bbox_scale": 1.0,
                "hamer_rescale_factor": 2.0,
                "left_class_id": 0,
                "right_class_id": 1,
            }
            write_visual_frontend_h5(
                path,
                bbx_xys=bbox,
                feats_seq=features,
                bbox_mask=torch.ones(length, 2, dtype=torch.bool),
                detections=fake_detections(length),
                metadata=legacy_metadata,
            )

            complete, reason = sidecar_is_complete(
                path,
                expected_length=length,
                expected_metadata={
                    **legacy_metadata,
                    "visual_frontend_mode": "yolo",
                    "visual_bbox_source": "yolo_left_right_detector",
                },
            )
            self.assertTrue(complete, reason)

            gt_complete, gt_reason = sidecar_is_complete(
                path,
                expected_length=length,
                expected_metadata={
                    **legacy_metadata,
                    "visual_frontend_mode": "gt_bbox",
                    "visual_bbox_source": "source_h5_bbx_xys",
                },
            )
            self.assertFalse(gt_complete)
            self.assertEqual(gt_reason, "missing metadata visual_frontend_mode")

    def test_resume_relocated_paths_are_explicit_and_stat_checked(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "relocated.h5"
            length = 2
            old_metadata = {
                "source_h5": "/old/public/hot3d_raw/main/train/seq_000001.h5",
                "source_size": 1234,
                "source_mtime_ns": 5678,
                "hamer_checkpoint": "/old/models/hamer.ckpt",
                "hamer_checkpoint_size": 9000,
                "hamer_checkpoint_mtime_ns": 100,
                "detector_weights": "/old/models/detector.pt",
                "detector_weights_size": 8000,
                "detector_weights_mtime_ns": 200,
                "cache_key": "1",
                "visual_frontend_mode": "yolo",
            }
            write_visual_frontend_h5(
                output_path,
                bbx_xys=torch.ones(length, 2, 3),
                feats_seq=torch.ones(length, 2, 1024),
                bbox_mask=torch.ones(length, 2, dtype=torch.bool),
                detections={},
                metadata=old_metadata,
            )
            current_metadata = {
                **old_metadata,
                "source_h5": "/new/public/hot3d_raw/main/train/seq_000001.h5",
                "hamer_checkpoint": "/repo/thirdparty/hamer.ckpt",
                "hamer_checkpoint_mtime_ns": 101,
                "detector_weights": "/repo/thirdparty/detector.pt",
            }
            path_maps = parse_resume_path_maps(
                [
                    "/old/public=/new/public",
                    "/old/models/hamer.ckpt=/repo/thirdparty/hamer.ckpt",
                    "/old/models/detector.pt=/repo/thirdparty/detector.pt",
                ]
            )

            strict, _ = sidecar_is_complete(
                output_path,
                expected_length=length,
                expected_metadata=current_metadata,
            )
            mapped_strict_mtime, _ = sidecar_is_complete(
                output_path,
                expected_length=length,
                expected_metadata=current_metadata,
                resume_path_maps=path_maps,
            )
            compatible, reason = sidecar_is_complete(
                output_path,
                expected_length=length,
                expected_metadata=current_metadata,
                resume_path_maps=path_maps,
                allow_relocated_model_mtime=True,
            )
            changed_source_stat, changed_reason = sidecar_is_complete(
                output_path,
                expected_length=length,
                expected_metadata={**current_metadata, "source_size": 1235},
                resume_path_maps=path_maps,
                allow_relocated_model_mtime=True,
            )
            changed_model_size, _ = sidecar_is_complete(
                output_path,
                expected_length=length,
                expected_metadata={
                    **current_metadata,
                    "hamer_checkpoint_size": 9001,
                },
                resume_path_maps=path_maps,
                allow_relocated_model_mtime=True,
            )

            self.assertFalse(strict)
            self.assertFalse(mapped_strict_mtime)
            self.assertTrue(compatible, reason)
            self.assertFalse(changed_source_stat)
            self.assertEqual(
                changed_reason,
                "relocated source stat mismatch: source_size",
            )
            self.assertFalse(changed_model_size)

    def test_ego_img_index_and_dataset_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ego_path = root / "ego.h5"
            string_dtype = h5py.string_dtype(encoding="utf-8")
            with h5py.File(ego_path, "w") as handle:
                handle.attrs["length"] = 2
                handle.attrs["join_key"] = "hot3dclip_9"
                meta = handle.create_group("meta")
                meta.create_dataset(
                    "img_paths",
                    data=np.asarray(["/tmp/a.png", "/tmp/b.png"], dtype=object),
                    dtype=string_dtype,
                )
            ego = read_ego_img_h5(ego_path)
            self.assertEqual(ego["join_key"], "hot3dclip_9")
            self.assertEqual(ego["image_paths"], ["/tmp/a.png", "/tmp/b.png"])

            sidecar_dir = root / "hot3d" / "train"
            sidecar_path = sidecar_dir / "hot3dclip_9.h5"
            bbox = torch.tensor(
                [
                    [[10.0, 20.0, 30.0], [0.0, 0.0, 0.0]],
                    [[12.0, 22.0, 32.0], [40.0, 50.0, 20.0]],
                ]
            )
            features = torch.ones(2, 2, 1024)
            detection_mask = bbox[..., 2] > 0
            write_visual_frontend_h5(
                sidecar_path,
                bbx_xys=bbox,
                feats_seq=features,
                bbox_mask=detection_mask,
                detections=fake_detections(2),
                metadata={"cache_key": "hot3dclip_9"},
            )
            index = build_external_imgseq_index("hot3dclip", root, "train")
            self.assertEqual(index["hot3dclip_9"].resolve(), sidecar_path.resolve())
            descriptive_index = build_external_imgseq_index(
                "text120_ego_hot3d_hamer_yolo",
                root,
                "train",
            )
            self.assertEqual(
                descriptive_index["hot3dclip_9"].resolve(),
                sidecar_path.resolve(),
            )

            dataset = object.__new__(HandDataset)
            dataset.external_imgseq_index = index
            dataset.external_imgseq_required = True
            dataset.dataset_name = "hot3dclip"
            dataset.external_imgseq_root = root
            sample = {
                "length": 2,
                "bbx_xys": torch.full((2, 2, 3), -1.0),
                "f_imgseq": torch.full((2, 2, 1024), -1.0),
                "meta": {"seq_idx": 9},
                "mask": {"hand_valid_mask": torch.ones(2, 2, dtype=torch.bool)},
            }
            attached = dataset._attach_external_imgseq_features(sample, "hot3dclip_9")
            self.assertTrue(attached)
            self.assertTrue(torch.equal(sample["bbx_xys"], bbox))
            self.assertTrue(torch.equal(sample["mask"]["has_bbx_mask"], detection_mask))
            self.assertTrue(
                torch.equal(sample["mask"]["has_f_imgseq_mask"], detection_mask)
            )

    def test_visual_condition_selects_primary_or_atomic_sidecar_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sidecar_path = root / "hot3d" / "train" / "hot3dclip_9.h5"
            yolo_bbox = torch.tensor(
                [
                    [[10.0, 20.0, 30.0], [0.0, 0.0, 0.0]],
                    [[12.0, 22.0, 32.0], [40.0, 50.0, 20.0]],
                ]
            )
            yolo_features = torch.full((2, 2, 1024), 7.0)
            yolo_mask = yolo_bbox[..., 2] > 0
            write_visual_frontend_h5(
                sidecar_path,
                bbx_xys=yolo_bbox,
                feats_seq=yolo_features,
                bbox_mask=yolo_mask,
                detections=fake_detections(2),
                metadata={"cache_key": "hot3dclip_9"},
            )

            dataset = object.__new__(HandDataset)
            dataset.dataset_name = "hot3d"
            dataset.package_split = "train"
            dataset.external_imgseq_root = root
            dataset.external_imgseq_required = True
            dataset.external_imgseq_index = build_external_imgseq_index(
                "hot3d",
                root,
                "train",
            )
            dataset.visual_condition_choices = (
                VisualConditionChoice(
                    name="gt",
                    source_type="primary",
                    probability=0.5,
                ),
                VisualConditionChoice(
                    name="yolo",
                    source_type="sidecar",
                    probability=0.5,
                    external_root=root,
                    external_required=True,
                    external_index=dataset.external_imgseq_index,
                ),
            )

            gt_bbox = torch.full((2, 2, 3), 101.0)
            gt_features = torch.full((2, 2, 1024), 3.0)

            def primary_sample() -> dict:
                return {
                    "length": 2,
                    "mode": "train",
                    "join_key": "hot3dclip_9",
                    "bbx_xys": gt_bbox.clone(),
                    "f_imgseq": gt_features.clone(),
                    "meta": {"seq_idx": 9},
                    "mask": {
                        "hand_valid_mask": torch.ones(2, 2, dtype=torch.bool),
                        "has_f_imgseq_mask": torch.ones(2, 2, dtype=torch.bool),
                    },
                }

            gt_sample = primary_sample()
            with patch(
                "dataset.hand_dataset.torch.rand",
                return_value=torch.tensor(0.49),
            ):
                dataset._apply_visual_condition_choice(
                    gt_sample,
                    gt_sample["join_key"],
                )
            dataset._normalize_bbx_mask(gt_sample)
            self.assertEqual(gt_sample["visual_condition_source"], "gt")
            self.assertTrue(torch.equal(gt_sample["bbx_xys"], gt_bbox))
            self.assertTrue(torch.equal(gt_sample["f_imgseq"], gt_features))
            self.assertTrue(
                torch.equal(
                    gt_sample["mask"]["has_bbx_mask"],
                    torch.ones(2, 2, dtype=torch.bool),
                )
            )

            yolo_sample = primary_sample()
            with patch(
                "dataset.hand_dataset.torch.rand",
                return_value=torch.tensor(0.50),
            ):
                dataset._apply_visual_condition_choice(
                    yolo_sample,
                    yolo_sample["join_key"],
                )
            self.assertEqual(yolo_sample["visual_condition_source"], "yolo")
            self.assertTrue(torch.equal(yolo_sample["bbx_xys"], yolo_bbox))
            expected_yolo_features = yolo_features.clone()
            expected_yolo_features[~yolo_mask] = 0
            self.assertTrue(
                torch.equal(
                    yolo_sample["f_imgseq"],
                    expected_yolo_features,
                )
            )
            self.assertTrue(
                torch.equal(yolo_sample["mask"]["has_bbx_mask"], yolo_mask)
            )
            self.assertTrue(
                torch.equal(
                    yolo_sample["mask"]["has_f_imgseq_mask"],
                    yolo_mask,
                )
            )
            mixed_batch = collate_by_length([gt_sample, yolo_sample])
            self.assertEqual(
                mixed_batch["visual_condition_source"],
                ["gt", "yolo"],
            )
            self.assertEqual(
                tuple(mixed_batch["mask"]["has_bbx_mask"].shape),
                (2, 2, 2),
            )

    def test_atomic_visual_sidecar_rejects_missing_masks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sidecar_dir = root / "hot3d" / "train"
            sidecar_dir.mkdir(parents=True)
            sidecar_path = sidecar_dir / "hot3dclip_9.h5"
            with h5py.File(sidecar_path, "w") as handle:
                handle.attrs["cache_key"] = "hot3dclip_9"
                handle.attrs["length"] = 2
                handle.create_dataset(
                    "bbx_xys",
                    data=np.ones((2, 2, 3), dtype=np.float32),
                )
                handle.create_dataset(
                    "f_imgseq",
                    data=np.ones((2, 2, 1024), dtype=np.float32),
                )

            dataset = object.__new__(HandDataset)
            dataset.dataset_name = "hot3d"
            dataset.external_imgseq_root = root
            dataset.external_imgseq_required = True
            dataset.external_imgseq_index = build_external_imgseq_index(
                "hot3d",
                root,
                "train",
            )
            sample = {
                "length": 2,
                "join_key": "hot3dclip_9",
                "bbx_xys": torch.full((2, 2, 3), 99.0),
                "f_imgseq": torch.full((2, 2, 1024), 99.0),
                "mask": {
                    "hand_valid_mask": torch.ones(2, 2, dtype=torch.bool),
                    "has_bbx_mask": torch.ones(2, 2, dtype=torch.bool),
                    "has_f_imgseq_mask": torch.ones(2, 2, dtype=torch.bool),
                },
            }
            with self.assertRaisesRegex(
                RuntimeError,
                "missing mask/has_bbx_mask",
            ):
                dataset._attach_external_imgseq_features(
                    sample,
                    sample["join_key"],
                    require_bbox=True,
                )

    def test_external_index_uses_h5_cache_key_alias(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sidecar_dir = root / "hoi4d" / "train"
            sidecar_path = sidecar_dir / "a_b_c_validclip_0.h5"
            bbox = torch.ones(2, 2, 3)
            features = torch.ones(2, 2, 1024)
            detection_mask = torch.ones(2, 2, dtype=torch.bool)
            write_visual_frontend_h5(
                sidecar_path,
                bbx_xys=bbox,
                feats_seq=features,
                bbox_mask=detection_mask,
                detections=fake_detections(2),
                metadata={"cache_key": "a/b/c_validclip_0"},
            )

            index = build_external_imgseq_index("hoi4d", root, "train")
            self.assertEqual(
                index["a/b/c_validclip_0"].resolve(),
                sidecar_path.resolve(),
            )

    def test_materialized_window_slices_full_external_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sidecar_dir = root / "h2o" / "train"
            sidecar_path = sidecar_dir / "h2o_7.h5"
            full_length = 5
            bbox = torch.arange(full_length * 2 * 3, dtype=torch.float32).reshape(
                full_length,
                2,
                3,
            )
            bbox[..., 2] += 1.0
            features = torch.arange(
                full_length * 2 * 1024,
                dtype=torch.float32,
            ).reshape(full_length, 2, 1024)
            detection_mask = torch.ones(full_length, 2, dtype=torch.bool)
            detection_mask[2, 1] = False
            bbox[2, 1] = 0
            features[2, 1] = 0
            write_visual_frontend_h5(
                sidecar_path,
                bbx_xys=bbox,
                feats_seq=features,
                bbox_mask=detection_mask,
                detections=fake_detections(full_length),
                metadata={"cache_key": "h2o_7"},
            )

            dataset = object.__new__(HandDataset)
            dataset.external_imgseq_index = build_external_imgseq_index(
                "h2o",
                root,
                "train",
            )
            dataset.external_imgseq_required = True
            dataset.dataset_name = "h2o"
            dataset.external_imgseq_root = root
            sample = {
                "length": 2,
                "join_key": "h2o_7__w0001_s000001_e000003",
                "window_start": 1,
                "window_end": 3,
                "source_length": full_length,
                "bbx_xys": torch.full((2, 2, 3), -1.0),
                "f_imgseq": torch.full((2, 2, 1024), -1.0),
                "meta": {"seq_idx": 7},
                "mask": {"hand_valid_mask": torch.ones(2, 2, dtype=torch.bool)},
            }
            attached = dataset._attach_external_imgseq_features(
                sample,
                sample["join_key"],
            )
            self.assertTrue(attached)
            self.assertTrue(torch.equal(sample["bbx_xys"], bbox[1:3]))
            self.assertTrue(torch.equal(sample["f_imgseq"], features[1:3]))
            self.assertTrue(
                torch.equal(
                    sample["mask"]["has_bbx_mask"],
                    detection_mask[1:3],
                )
            )
            # Missing YOLO detections stay missing; no GT value is filled.
            self.assertTrue(torch.equal(sample["bbx_xys"][1, 1], torch.zeros(3)))
            self.assertFalse(bool(sample["mask"]["has_f_imgseq_mask"][1, 1]))

    def test_show3d_root_paths_and_gt_boxes_are_read_without_detector(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "seq_12.h5"
            checkpoint = root / "hamer.ckpt"
            checkpoint.write_bytes(b"checkpoint")
            string_dtype = h5py.string_dtype(encoding="utf-8")
            bbox = np.asarray(
                [
                    [[10.0, 20.0, 30.0], [40.0, 50.0, 20.0]],
                    [[12.0, 22.0, 32.0], [0.0, 0.0, 0.0]],
                ],
                dtype=np.float32,
            )
            bbox_mask = bbox[..., 2] > 0
            with h5py.File(source_path, "w") as handle:
                handle.attrs["length"] = 2
                handle.attrs["join_key"] = "show3d_12"
                handle.attrs["bbox_source"] = "projected_umetrack21_amodal"
                handle.attrs["bbox_model_expansion"] = 1.5
                handle.create_dataset(
                    "image_paths",
                    data=np.asarray(
                        ["/tmp/show.mp4#frame=000000", "/tmp/show.mp4#frame=000002"],
                        dtype=object,
                    ),
                    dtype=string_dtype,
                )
                handle.create_dataset("bbx_xys", data=bbox)
                mask = handle.create_group("mask")
                mask.create_dataset("has_bbx_mask", data=bbox_mask)

            source = read_ego_img_h5(source_path, include_bbox=True)
            self.assertEqual(source["join_key"], "show3d_12")
            self.assertEqual(len(source["image_paths"]), 2)
            self.assertTrue(torch.equal(source["bbx_xys"], torch.from_numpy(bbox)))
            self.assertTrue(
                torch.equal(source["bbox_mask"], torch.from_numpy(bbox_mask))
            )
            self.assertEqual(
                source["sidecar_metadata"]["source_bbox_model_expansion"],
                "1.5",
            )

            metadata = build_sidecar_metadata(
                source_h5=source_path,
                dataset_name="show3d",
                split="train",
                join_key="show3d_12",
                checkpoint=checkpoint,
                detector_weights=None,
                detector_threshold=None,
                detector_bbox_scale=None,
                hamer_rescale_factor=1.0,
                extra_metadata={"visual_frontend_mode": "gt_bbox"},
            )
            self.assertEqual(metadata["hamer_rescale_factor"], 1.0)
            self.assertNotIn("detector_weights", metadata)

    def test_gt_and_yolo_default_output_dirs_do_not_overlap(self) -> None:
        gt_dir = get_hamer_output_dir("show3d", "train", False)
        yolo_dir = get_hamer_output_dir("show3d", "train", True)
        self.assertNotEqual(gt_dir, yolo_dir)
        self.assertEqual(gt_dir.name, "bbx")

    def test_show3d_gt_sidecar_encode_does_not_load_detector(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            source_path = input_dir / "seq_0.h5"
            checkpoint = root / "hamer.ckpt"
            detector = root / "detector.pt"
            checkpoint.write_bytes(b"checkpoint")
            detector.write_bytes(b"detector")
            string_dtype = h5py.string_dtype(encoding="utf-8")
            bbox = np.asarray(
                [
                    [[10.0, 20.0, 30.0], [40.0, 50.0, 20.0]],
                    [[12.0, 22.0, 32.0], [0.0, 0.0, 0.0]],
                ],
                dtype=np.float32,
            )
            with h5py.File(source_path, "w") as handle:
                handle.attrs["length"] = 2
                handle.attrs["join_key"] = "show3d_0"
                handle.attrs["bbox_model_expansion"] = 1.5
                handle.create_dataset(
                    "image_paths",
                    data=np.asarray(["frame0.png", "frame1.png"], dtype=object),
                    dtype=string_dtype,
                )
                handle.create_dataset("bbx_xys", data=bbox)
                mask = handle.create_group("mask")
                mask.create_dataset("has_bbx_mask", data=bbox[..., 2] > 0)

            observed: dict[str, object] = {}

            def fake_runtime(**_kwargs):
                return {"device": torch.device("cpu")}

            def fake_encode_paths(**kwargs):
                observed.update(kwargs)
                return torch.ones(2, 2, 1024), []

            args = SimpleNamespace(
                dataset="show3d",
                split="train",
                auto=False,
                rescale=1.0,
                egodex_video_root=None,
                input_dir=str(input_dir),
                output_dir=str(output_dir),
                all=True,
                index=0,
                num_shards=1,
                shard_id=0,
                checkpoint=checkpoint,
                detector_weights=detector,
                detector_threshold=0.3,
                detector_bbox_scale=1.0,
                hamer_batch_size=8,
                hamer_cache_dir=None,
                overwrite=False,
                dry_run=False,
            )
            with (
                patch(
                    "script.construct_dict.import_hamer_tools",
                    return_value=(fake_runtime, None, None, None, fake_encode_paths),
                ),
                patch("script.construct_dict.load_hand_detector") as load_detector,
            ):
                encode_ego_img_h5(args)

            load_detector.assert_not_called()
            self.assertEqual(observed["rescale_factor"], 1.0)
            self.assertTrue(
                torch.equal(observed["bbx_xys"], torch.from_numpy(bbox))
            )
            output_path = output_dir / "show3d_0.h5"
            with h5py.File(output_path, "r") as handle:
                self.assertEqual(handle.attrs["visual_frontend_mode"], "gt_bbox")
                self.assertEqual(handle.attrs["hamer_rescale_factor"], 1.0)
                self.assertNotIn("detector_meta", handle)
                self.assertTrue(np.array_equal(handle["bbx_xys"], bbox))

    def test_canonical_gt_sidecar_uses_v6_bbox_without_augmentation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "ego_img" / "arctic" / "train"
            bbox_dir = root / "mano_hand_transl_v6" / "arctic" / "train"
            output_dir = root / "hamer_gt_h5" / "arctic" / "train"
            input_dir.mkdir(parents=True)
            bbox_dir.mkdir(parents=True)
            source_path = input_dir / "seq_0.h5"
            bbox_path = bbox_dir / "seq_0.h5"
            checkpoint = root / "hamer.ckpt"
            checkpoint.write_bytes(b"checkpoint")
            string_dtype = h5py.string_dtype(encoding="utf-8")
            tight_bbox = np.asarray(
                [
                    [[100.0, 200.0, 40.0], [300.0, 220.0, 60.0]],
                    [[110.0, 205.0, 50.0], [305.0, 225.0, 75.0]],
                ],
                dtype=np.float32,
            )
            canonical_bbox = tight_bbox.copy()
            canonical_bbox[..., 2] *= 1.5
            bbox_mask = np.ones((2, 2), dtype=np.bool_)
            with h5py.File(source_path, "w") as handle:
                handle.attrs["length"] = 2
                handle.attrs["join_key"] = "p2_0"
                handle.create_dataset(
                    "image_paths",
                    data=np.asarray(["frame0.png", "frame1.png"], dtype=object),
                    dtype=string_dtype,
                )
            with h5py.File(bbox_path, "w") as handle:
                handle.attrs["length"] = 2
                handle.attrs["join_key"] = "p2_0"
                handle.attrs["dataset_schema_version"] = "genhand_ego_v6"
                handle.attrs["bbox_schema_version"] = "gt_mano21_square_v1"
                handle.attrs["bbox_tight_expansion"] = 1.0
                handle.attrs["bbox_model_expansion"] = 1.5
                handle.create_dataset("bbx_tight_xys", data=tight_bbox)
                handle.create_dataset("bbx_xys", data=canonical_bbox)
                mask_group = handle.create_group("mask")
                mask_group.create_dataset("has_bbx_mask", data=bbox_mask)

            canonical_source = read_gt_bbox_h5(bbox_path)
            validate_canonical_gt_bbox_source(canonical_source, bbox_path)
            observed: dict[str, object] = {}

            def fake_runtime(**_kwargs):
                return {"device": torch.device("cpu")}

            def fake_encode_paths(**kwargs):
                observed.update(kwargs)
                return torch.ones(2, 2, 1024), []

            args = SimpleNamespace(
                dataset="arctic",
                split="train",
                auto=False,
                gt_bbox_augmentation=False,
                canonical_gt_bbox=True,
                bbox_input_dir=bbox_dir,
                rescale=4.0 / 3.0,
                egodex_video_root=None,
                input_dir=str(input_dir),
                output_dir=str(output_dir),
                all=True,
                index=0,
                num_shards=1,
                shard_id=0,
                checkpoint=checkpoint,
                detector_weights=root / "unused_detector.pt",
                detector_threshold=0.3,
                detector_bbox_scale=1.0,
                hamer_batch_size=8,
                hamer_cache_dir=None,
                overwrite=False,
                dry_run=False,
            )
            with (
                patch(
                    "script.construct_dict.import_hamer_tools",
                    return_value=(fake_runtime, None, None, None, fake_encode_paths),
                ),
                patch("script.construct_dict.load_hand_detector") as load_detector,
                patch(
                    "script.construct_dict.augment_gt_bbox_sequence",
                    side_effect=AssertionError("canonical GT must not be augmented"),
                ),
            ):
                encode_ego_img_h5(args)

            load_detector.assert_not_called()
            self.assertEqual(observed["rescale_factor"], 4.0 / 3.0)
            torch.testing.assert_close(
                observed["bbx_xys"],
                torch.from_numpy(canonical_bbox),
            )
            output_path = output_dir / "p2_0.h5"
            with h5py.File(output_path, "r") as handle:
                self.assertEqual(
                    handle.attrs["visual_frontend_mode"],
                    "gt_canonical",
                )
                self.assertEqual(
                    handle.attrs["visual_bbox_source"],
                    "canonical_gt_mano21_tight_x1p5",
                )
                self.assertEqual(handle.attrs["gt_bbox_source_dataset"], "bbx_xys")
                self.assertEqual(handle.attrs["gt_bbox_transform"], "none")
                self.assertEqual(handle.attrs["hamer_rescale_factor"], 4.0 / 3.0)
                self.assertNotIn("gt_bbox_augmentation_probability", handle.attrs)
                np.testing.assert_array_equal(handle["bbx_xys"], canonical_bbox)

            self.assertEqual(get_gt_output_dir("arctic", "train").name, "train")

            canonical_source["bbox_attributes"][
                "dataset_schema_version"
            ] = "holoassist_fine_hamer_pseudogt_v1"
            validate_canonical_gt_bbox_source(canonical_source, bbox_path)

            canonical_source["bbox_attributes"]["bbox_model_expansion"] = 1.4
            with self.assertRaisesRegex(ValueError, "bbox_model_expansion=1.5"):
                validate_canonical_gt_bbox_source(canonical_source, bbox_path)

    def test_gt_aug_sidecar_uses_separate_v6_bbox_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "ego_img" / "arctic" / "train"
            bbox_dir = root / "mano_hand_transl_v6" / "arctic" / "train"
            output_dir = root / "hamer_gtaug_h5" / "arctic" / "train"
            input_dir.mkdir(parents=True)
            bbox_dir.mkdir(parents=True)
            source_path = input_dir / "seq_0.h5"
            bbox_path = bbox_dir / "seq_0.h5"
            checkpoint = root / "hamer.ckpt"
            checkpoint.write_bytes(b"checkpoint")
            string_dtype = h5py.string_dtype(encoding="utf-8")
            base_bbox = np.asarray(
                [
                    [[100.0, 200.0, 80.0], [300.0, 220.0, 60.0]],
                    [[110.0, 205.0, 100.0], [305.0, 225.0, 75.0]],
                ],
                dtype=np.float32,
            )
            bbox_mask = np.ones((2, 2), dtype=np.bool_)
            with h5py.File(source_path, "w") as handle:
                handle.attrs["length"] = 2
                handle.attrs["join_key"] = "p2_0"
                handle.create_dataset(
                    "image_paths",
                    data=np.asarray(["frame0.png", "frame1.png"], dtype=object),
                    dtype=string_dtype,
                )
            with h5py.File(bbox_path, "w") as handle:
                handle.attrs["length"] = 2
                handle.attrs["join_key"] = "p2_0"
                handle.attrs["bbox_schema_version"] = "gt_mano21_square_v1"
                handle.attrs["bbox_model_expansion"] = 1.5
                handle.create_dataset("bbx_xys", data=base_bbox)
                mask_group = handle.create_group("mask")
                mask_group.create_dataset("has_bbx_mask", data=bbox_mask)

            read_bbox = read_gt_bbox_h5(bbox_path)
            expected_bbox, _ = augment_gt_bbox_sequence(
                read_bbox["bbx_xys"],
                read_bbox["bbox_mask"],
                dataset_name="arctic",
                split="train",
                join_key="p2_0",
                base_seed=20260723,
                probability=1.0,
                scale_min=0.75,
                scale_max=0.75,
                center_shift_factor=0.1,
            )
            observed: dict[str, object] = {}

            def fake_runtime(**_kwargs):
                return {"device": torch.device("cpu")}

            def fake_encode_paths(**kwargs):
                observed.update(kwargs)
                return torch.ones(2, 2, 1024), []

            args = SimpleNamespace(
                dataset="arctic",
                split="train",
                auto=False,
                gt_bbox_augmentation=True,
                bbox_input_dir=bbox_dir,
                gt_aug_seed=20260723,
                gt_aug_probability=1.0,
                gt_aug_scale_min=0.75,
                gt_aug_scale_max=0.75,
                gt_aug_center_shift_factor=0.1,
                rescale=4.0 / 3.0,
                egodex_video_root=None,
                input_dir=str(input_dir),
                output_dir=str(output_dir),
                all=True,
                index=0,
                num_shards=1,
                shard_id=0,
                checkpoint=checkpoint,
                detector_weights=root / "unused_detector.pt",
                detector_threshold=0.3,
                detector_bbox_scale=1.0,
                hamer_batch_size=8,
                hamer_cache_dir=None,
                overwrite=False,
                dry_run=False,
            )
            with (
                patch(
                    "script.construct_dict.import_hamer_tools",
                    return_value=(fake_runtime, None, None, None, fake_encode_paths),
                ),
                patch("script.construct_dict.load_hand_detector") as load_detector,
            ):
                encode_ego_img_h5(args)

            load_detector.assert_not_called()
            self.assertTrue(torch.equal(observed["bbx_xys"], expected_bbox))
            self.assertEqual(observed["rescale_factor"], 4.0 / 3.0)
            output_path = output_dir / "p2_0.h5"
            with h5py.File(output_path, "r") as handle:
                self.assertEqual(handle.attrs["visual_frontend_mode"], "gt_aug")
                self.assertEqual(handle.attrs["visual_bbox_source"], "augmented_gt_bbox")
                self.assertEqual(
                    handle.attrs["gt_bbox_source_h5"],
                    str(bbox_path.resolve()),
                )
                self.assertEqual(handle.attrs["gt_bbox_augmentation_probability"], 1.0)
                np.testing.assert_array_equal(handle["bbx_xys"], expected_bbox.numpy())

            self.assertEqual(
                get_gt_aug_output_dir("arctic", "train").name,
                "train",
            )

    def test_egodex_index_builds_video_frame_uris(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_root = root / "egodex-clips"
            video_path = video_root / "part1" / "boil_serve_egg" / "1.mp4"
            video_path.parent.mkdir(parents=True)
            video_path.touch()
            ego_path = root / "seq_0.h5"
            with h5py.File(ego_path, "w") as handle:
                handle.attrs["length"] = 3
                handle.attrs["join_key"] = "0"
                meta = handle.create_group("meta")
                meta.attrs["dataset_id"] = "egodex"
                meta.attrs["sequence_id"] = "part1/boil_serve_egg/1.hdf5"
                meta.attrs["first_frame_offset"] = 7

            ego = read_ego_img_h5(
                ego_path,
                egodex_video_root=video_root,
            )
            self.assertEqual(
                ego["image_paths"],
                [
                    f"{video_path.resolve()}#frame=000007",
                    f"{video_path.resolve()}#frame=000008",
                    f"{video_path.resolve()}#frame=000009",
                ],
            )
            self.assertEqual(
                ego["sidecar_metadata"]["egodex_video_root"],
                str(video_root.resolve()),
            )
            self.assertEqual(
                ego["sidecar_metadata"]["egodex_first_frame_offset"],
                7,
            )

            flat_video_root = root / "test"
            flat_video_path = flat_video_root / "boil_serve_egg" / "1.mp4"
            flat_video_path.parent.mkdir(parents=True)
            flat_video_path.touch()
            flat_ego = read_ego_img_h5(
                ego_path,
                egodex_video_root=flat_video_root,
            )
            self.assertEqual(
                flat_ego["image_paths"][0],
                f"{flat_video_path.resolve()}#frame=000007",
            )

    def test_egodex_test_index_falls_back_to_packed_h5(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ego_img_root = root / "ego_img"
            fallback = root / "mano_hand_transl_v5" / "egodex" / "test"
            fallback.mkdir(parents=True)
            with (
                patch("script.construct_dict.DEFAULT_EGO_IMG_ROOT", ego_img_root),
                patch(
                    "script.construct_dict.DEFAULT_EGODEX_TEST_INDEX_DIR",
                    fallback,
                ),
            ):
                self.assertEqual(
                    get_ego_img_input_dir("egodex", "test"),
                    fallback,
                )
                preferred = ego_img_root / "egodex" / "test"
                preferred.mkdir(parents=True)
                self.assertEqual(
                    get_ego_img_input_dir("egodex", "test"),
                    preferred,
                )
                self.assertEqual(
                    get_ego_img_input_dir("egodex", "train"),
                    ego_img_root / "egodex" / "train",
                )

    def test_show3d_defaults_to_self_describing_package_root(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            package_root = Path(temp_dir) / "show3d_rebuild_v3_staging"
            train_dir = package_root / "train"
            train_dir.mkdir(parents=True)
            with patch(
                "script.construct_dict.DEFAULT_SHOW3D_PACKAGE_ROOT",
                package_root,
            ):
                self.assertEqual(
                    get_ego_img_input_dir("show3d", "train"),
                    train_dir,
                )

    def test_hamer_path_encoder_batches_valid_slots(self) -> None:
        class FakeCropDataset:
            def __init__(self, _cfg, _image, boxes, right, **_kwargs):
                self.value = float(boxes[0, 0] + 100.0 * right[0] + 1.0)

            def __getitem__(self, _index):
                return {"img": np.full((3, 4, 4), self.value, dtype=np.float32)}

        batch_sizes: list[int] = []

        def fake_encode(_backbone, _mano_head, batch, _device):
            batch_sizes.append(int(batch["img"].shape[0]))
            values = batch["img"].mean(dim=(1, 2, 3))
            return values[:, None].expand(-1, 1024).contiguous()

        bbox = torch.tensor(
            [
                [[10.0, 10.0, 10.0], [0.0, 0.0, 0.0]],
                [[20.0, 20.0, 10.0], [30.0, 30.0, 10.0]],
            ]
        )
        runtime = {
            "device": torch.device("cpu"),
            "backbone": object(),
            "mano_head": object(),
            "model_cfg": object(),
        }
        frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(2)]
        with (
            patch.object(encode_imgseq, "ViTDetDataset", FakeCropDataset),
            patch.object(
                encode_imgseq,
                "_iter_loaded_rgb_frames_from_paths_with_fallback",
                return_value=iter(frames),
            ),
            patch.object(encode_imgseq, "_encode_batch_with_transformer", fake_encode),
        ):
            features, metadata = encode_imgseq.encode_seq_from_bbx_paths(
                ["a.png", "b.png"],
                bbox,
                runtime=runtime,
                return_meta=False,
                batch_size=2,
            )
        self.assertEqual(batch_sizes, [2, 1])
        self.assertEqual(metadata, [])
        self.assertGreater(float(features[0, 0].abs().sum()), 0.0)
        self.assertEqual(float(features[0, 1].abs().sum()), 0.0)
        self.assertGreater(float(features[1, 0].abs().sum()), 0.0)
        self.assertGreater(float(features[1, 1].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
