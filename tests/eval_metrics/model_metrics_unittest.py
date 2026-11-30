from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import torch

from script.eval_metrics import model_metrics as model_metrics_module
from script.eval_metrics.aggregate import MODEL_METRIC_KEYS, weighted_average
from script.eval_metrics.compare_reports import METRICS as COMPARISON_METRICS, report_metric
from script.eval_metrics.make_ours_hawor_wilor_table import (
    METRICS as PAPER_TABLE_METRICS,
    aggregate_from_report,
)
from script.eval_metrics.model_metrics import (
    batch_similarity_transform,
    has_current_global_metric_schema,
    masked_first_two_frames_similarity_mpjpe_mm,
    masked_segment_motion_metrics,
    masked_world_mpjpe_metrics_mm,
    pseudo_world_metric_metadata,
)
from script.eval_metrics.h5_sample import (
    egodex_bbox_source,
    prepare_egodex_bboxes,
    prepare_egodex_missing_kp2d,
    prepare_egodex_t_w2c_raw,
)


class GlobalMpjpeTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.pred = torch.randn(5, 2, 21, 3)
        angle = torch.tensor(0.43)
        self.rotation = torch.tensor(
            [
                [torch.cos(angle), -torch.sin(angle), 0.0],
                [torch.sin(angle), torch.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        self.scale = 1.7
        self.translation = torch.tensor([0.3, -0.2, 1.1])
        self.gt = (
            self.scale * torch.einsum("ij,fhkj->fhki", self.rotation, self.pred)
            + self.translation
        )
        self.mask = torch.ones(5, 2, dtype=torch.bool)

    def test_w_and_wa_remove_per_hand_sequence_similarity_transforms(self) -> None:
        metrics = masked_world_mpjpe_metrics_mm(self.pred, self.gt, self.mask)

        self.assertLess(metrics["w_mpjpe_mm"], 1e-3)
        self.assertLess(metrics["wa_mpjpe_mm"], 1e-3)
        self.assertEqual(metrics["w_valid_hand_frames"], 10)
        self.assertEqual(metrics["wa_valid_hand_frames"], 10)
        self.assertNotIn("g_mpjpe_mm", metrics)
        self.assertNotIn("ga_mpjpe_mm", metrics)

    def test_w_fits_only_first_two_temporal_frames(self) -> None:
        pred = self.gt.clone()
        pred[2:, ..., 0] += 1.0

        metrics = masked_world_mpjpe_metrics_mm(pred, self.gt, self.mask)

        self.assertGreater(metrics["w_mpjpe_mm"], metrics["wa_mpjpe_mm"])
        self.assertGreater(metrics["w_mpjpe_mm"], 500.0)

    def test_w_uses_each_hands_first_two_valid_frames(self) -> None:
        mask = self.mask.clone()
        mask[0] = False

        metrics = masked_world_mpjpe_metrics_mm(self.pred, self.gt, mask)

        self.assertLess(metrics["w_mpjpe_mm"], 1e-3)
        self.assertEqual(metrics["w_valid_hand_frames"], 8)
        self.assertLess(metrics["wa_mpjpe_mm"], 1e-3)

    def test_left_and_right_hands_align_independently(self) -> None:
        gt = self.gt.clone()
        angle = torch.tensor(-0.31)
        right_rotation = torch.tensor(
            [
                [torch.cos(angle), 0.0, torch.sin(angle)],
                [0.0, 1.0, 0.0],
                [-torch.sin(angle), 0.0, torch.cos(angle)],
            ]
        )
        gt[:, 1] = (
            0.8 * torch.einsum("ij,fkj->fki", right_rotation, self.pred[:, 1])
            + torch.tensor([-0.4, 0.6, 0.2])
        )

        metrics = masked_world_mpjpe_metrics_mm(self.pred, gt, self.mask)

        self.assertLess(metrics["w_mpjpe_mm"], 1e-3)
        self.assertLess(metrics["wa_mpjpe_mm"], 1e-3)

    def test_missing_hand_does_not_borrow_the_other_hands_reference(self) -> None:
        mask = self.mask.clone()
        mask[:2, 0] = False

        metrics = masked_world_mpjpe_metrics_mm(self.pred, self.gt, mask)

        self.assertLess(metrics["w_mpjpe_mm"], 1e-3)
        self.assertEqual(metrics["w_valid_hand_frames"], 8)
        self.assertEqual(metrics["wa_valid_hand_frames"], 8)

    def test_similarity_transform_refactor_preserves_direct_alignment(self) -> None:
        pred_flat = self.pred.reshape(1, -1, 3)
        gt_flat = self.gt.reshape(1, -1, 3)

        aligned = batch_similarity_transform(pred_flat, gt_flat)

        self.assertTrue(torch.allclose(aligned, gt_flat, atol=1e-5, rtol=1e-5))

    def test_degenerate_reference_returns_none(self) -> None:
        pred = self.pred.clone()
        pred[:2] = 0.0

        value = masked_first_two_frames_similarity_mpjpe_mm(pred, self.gt, self.mask)

        self.assertIsNone(value)

    def test_segment_metrics_align_disjoint_gaps_independently(self) -> None:
        gt = self.gt[:, :1].clone()
        pred = gt.clone()
        pred[:2] += torch.tensor([0.5, -0.2, 0.1])
        pred[3:] += torch.tensor([-0.4, 0.3, -0.2])
        mask = torch.tensor([[True], [True], [False], [True], [True]])

        metrics = masked_segment_motion_metrics(pred, gt, mask)

        self.assertLess(metrics["w_mpjpe_mm"], 1e-3)
        self.assertLess(metrics["wa_mpjpe_mm"], 1e-3)
        self.assertLess(metrics["w_se3_mpjpe_mm"], 1e-3)
        self.assertLess(metrics["wa_se3_mpjpe_mm"], 1e-3)
        self.assertEqual(metrics["aligned_evaluable_hand_frames"], 4)
        self.assertEqual(metrics["aligned_segments"], 2)

    def test_segment_w_alignment_exposes_drift_after_reference_frames(self) -> None:
        gt = self.gt[:, :1].clone()
        pred = gt.clone()
        pred[2:, :, :, 0] += 0.5
        mask = torch.ones(5, 1, dtype=torch.bool)

        metrics = masked_segment_motion_metrics(pred, gt, mask)

        self.assertGreater(metrics["w_mpjpe_mm"], metrics["wa_mpjpe_mm"])
        self.assertGreater(metrics["w_mpjpe_mm"], 100.0)

    def test_segment_se3_alignment_does_not_remove_scale_error(self) -> None:
        gt = self.gt[:, :1].clone()
        pred = gt * 2.0
        mask = torch.ones(5, 1, dtype=torch.bool)

        metrics = masked_segment_motion_metrics(pred, gt, mask)

        self.assertLess(metrics["w_mpjpe_mm"], 1e-3)
        self.assertLess(metrics["wa_mpjpe_mm"], 1e-3)
        self.assertGreater(metrics["w_se3_mpjpe_mm"], 100.0)
        self.assertGreater(metrics["wa_se3_mpjpe_mm"], 100.0)


class EgoDexJointOnlyInputTest(unittest.TestCase):
    def test_placeholder_boxes_use_packaging_projection_without_confidence_filtering(self) -> None:
        joints = torch.zeros(2, 2, 21, 3)
        joints[..., 2] = 1.0
        joints[..., 0] = torch.linspace(-0.1, 0.1, 21)
        sample = {
            "meta": {"dataset_id": "egodex"},
            "joints_3d_c": joints,
            "joint_confidence": torch.zeros(2, 2, 21),
            "K_fullimg": torch.tensor([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]]),
            "bbx_xys": torch.zeros(2, 2, 3),
            "mask": {"joint_valid_mask": torch.ones(2, 2, 21, dtype=torch.bool)},
        }

        changed = prepare_egodex_bboxes(sample)

        self.assertTrue(changed)
        self.assertTrue(torch.allclose(sample["bbx_xys"][..., 0], torch.full((2, 2), 50.0)))
        self.assertTrue(torch.allclose(sample["bbx_xys"][..., 1], torch.full((2, 2), 40.0)))
        self.assertTrue(torch.allclose(sample["bbx_xys"][..., 2], torch.full((2, 2), 30.0)))
        self.assertTrue(sample["mask"]["has_bbx_mask"].all())
        self.assertEqual(sample["meta"]["bbox_source"], egodex_bbox_source())
        self.assertTrue(sample["mask"]["hand_valid_mask"].all())

    def test_huge_projected_bbox_is_removed_from_all_eval_masks(self) -> None:
        joints = torch.zeros(1, 2, 21, 3)
        joints[:, 0, :, 2] = 0.001
        joints[:, 0, :, 0] = torch.linspace(-0.1, 0.1, 21)
        joints[:, 1, :, 2] = 1.0
        joints[:, 1, :, 0] = torch.linspace(-0.1, 0.1, 21)
        old_materialized_boxes = torch.zeros(1, 2, 3)
        old_materialized_boxes[..., 2] = 9999.0
        sample = {
            "meta": {"dataset_id": "egodex"},
            "joints_3d_c": joints,
            "K_fullimg": torch.tensor(
                [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]]
            ),
            "bbx_xys": old_materialized_boxes,
            "mask": {
                "hand_valid_mask": torch.ones(1, 2, dtype=torch.bool),
                "joint_valid_mask": torch.ones(1, 2, 21, dtype=torch.bool),
            },
        }

        changed = prepare_egodex_bboxes(sample)

        self.assertTrue(changed)
        self.assertEqual(float(sample["bbx_xys"][0, 0, 2]), 0.0)
        self.assertFalse(bool(sample["mask"]["has_bbx_mask"][0, 0]))
        self.assertFalse(bool(sample["mask"]["hand_valid_mask"][0, 0]))
        self.assertGreater(float(sample["bbx_xys"][0, 1, 2]), 1.0)
        self.assertTrue(bool(sample["mask"]["has_bbx_mask"][0, 1]))
        self.assertTrue(bool(sample["mask"]["hand_valid_mask"][0, 1]))
        self.assertEqual(sample["meta"]["bbox_rejected_hand_frames"], 1)

    def test_raw_camera_is_sliced_and_inverted_from_source_hdf5(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_root = Path(tmp_dir)
            source = raw_root / "action" / "clip.hdf5"
            source.parent.mkdir(parents=True)
            camera_to_world = np.repeat(np.eye(4, dtype=np.float32)[None], 5, axis=0)
            camera_to_world[:, 0, 3] = np.arange(5, dtype=np.float32)
            with h5py.File(source, "w") as handle:
                handle.create_dataset("transforms/camera", data=camera_to_world)
            sample = {
                "meta": {
                    "dataset_id": "egodex",
                    "sequence_id": "action/clip.hdf5",
                    "first_frame_offset": 2,
                },
                "length": 2,
                "T_w2c": torch.eye(4).repeat(2, 1, 1),
            }

            changed = prepare_egodex_t_w2c_raw(sample, raw_root)

            self.assertTrue(changed)
            expected = torch.from_numpy(np.linalg.inv(camera_to_world[2:4]).astype(np.float32))
            torch.testing.assert_close(sample["T_w2c_raw"], expected)
            self.assertEqual(
                sample["meta"]["raw_camera_source"],
                "transforms/camera:c2w_inverted",
            )
            self.assertEqual(sample["meta"]["raw_h5_path"], str(source))

    def test_missing_kp2d_uses_zero_confidence_to_avoid_gt_condition_leak(self) -> None:
        sample = {
            "meta": {"dataset_id": "egodex"},
            "length": 3,
            "joints_3d_c": torch.randn(3, 2, 21, 3),
            "condition_mask": {"has_2d_mask": torch.ones(3, dtype=torch.bool)},
        }

        changed = prepare_egodex_missing_kp2d(sample)

        self.assertTrue(changed)
        self.assertEqual(sample["kp2d"].shape, (3, 2, 21, 3))
        self.assertFalse(sample["kp2d"][..., 2].bool().any())
        self.assertFalse(sample["condition_mask"]["has_2d_mask"].any())
        self.assertEqual(
            sample["meta"]["kp2d_source"],
            "missing_placeholder_zero_confidence",
        )


class Hot3dGtGeometryPolicyTest(unittest.TestCase):
    @staticmethod
    def _sample() -> dict[str, object]:
        return {
            "mano_params_c": {},
            "hot3d_left_gt_convention": "original_beta_corrected_left_shapedirs",
        }

    def test_v7_convention_is_enabled_only_for_hot3d(self) -> None:
        sample = self._sample()

        self.assertTrue(
            model_metrics_module.uses_hot3d_corrected_left_gt(sample, "hot3dclip")
        )
        self.assertEqual(
            model_metrics_module.gt_geometry_schema(sample, "hot3d"),
            model_metrics_module.HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA,
        )
        self.assertFalse(
            model_metrics_module.uses_hot3d_corrected_left_gt(sample, "taco")
        )
        self.assertEqual(
            model_metrics_module.gt_geometry_schema(sample, "taco"),
            model_metrics_module.DEFAULT_MANO_GT_GEOMETRY_SCHEMA,
        )

    def test_refit_beta_has_distinct_schema_but_uses_normal_decode(self) -> None:
        sample = {
            "mano_params_c": {},
            "hot3d_left_beta_refit_schema": (
                model_metrics_module.HOT3D_LEFT_BETA_REFIT_SCHEMA
            ),
            "hot3d_left_beta_refit_beta_field": "linear_initial_beta",
            "hot3d_left_beta_refit_complete": True,
        }

        self.assertTrue(
            model_metrics_module.uses_hot3d_refit_left_gt(sample, "hot3dclip")
        )
        self.assertFalse(
            model_metrics_module.uses_hot3d_corrected_left_gt(sample, "hot3d")
        )
        self.assertEqual(
            model_metrics_module.gt_geometry_schema(sample, "hot3d"),
            model_metrics_module.HOT3D_REFIT_LEFT_GT_GEOMETRY_SCHEMA,
        )
        self.assertFalse(
            model_metrics_module.uses_hot3d_refit_left_gt(sample, "taco")
        )
        sample["hot3d_left_beta_refit_complete"] = False
        self.assertEqual(
            model_metrics_module.gt_geometry_schema(sample, "hot3d"),
            model_metrics_module.DEFAULT_MANO_GT_GEOMETRY_SCHEMA,
        )

    def test_corrected_decode_replaces_only_left_gt_geometry(self) -> None:
        class FakeEndecoder:
            corrected_calls = 0

            def mano_forward(self, **params: torch.Tensor) -> dict[str, torch.Tensor]:
                batch, length = params["hand_pose"].shape[:2]
                return {
                    "joints": torch.zeros(batch, length, 2, 21, 3),
                    "verts": torch.zeros(batch, length, 2, 778, 3),
                }

            def mano_forward_corrected_left_gt(
                self,
                **params: torch.Tensor,
            ) -> dict[str, torch.Tensor]:
                type(self).corrected_calls += 1
                batch, length = params["hand_pose"].shape[:2]
                return {
                    "joints": torch.ones(batch, length, 21, 3),
                    "verts": torch.ones(batch, length, 778, 3),
                }

        params = {
            "hand_pose": torch.zeros(1, 2, 2, 45),
            "betas": torch.zeros(1, 2, 2, 10),
            "global_orient": torch.zeros(1, 2, 2, 3),
            "transl": torch.zeros(1, 2, 2, 3),
        }

        geom = model_metrics_module.geom_from_params(
            FakeEndecoder(),
            params,
            corrected_left=True,
        )

        self.assertEqual(FakeEndecoder.corrected_calls, 1)
        self.assertTrue(torch.equal(geom["joints"][:, 0], torch.ones(2, 21, 3)))
        self.assertTrue(torch.equal(geom["joints"][:, 1], torch.zeros(2, 21, 3)))
        self.assertTrue(torch.equal(geom["verts"][:, 0], torch.ones(2, 778, 3)))
        self.assertTrue(torch.equal(geom["verts"][:, 1], torch.zeros(2, 778, 3)))


class ManoEndecoderReuseTest(unittest.TestCase):
    def setUp(self) -> None:
        model_metrics_module._MANO_ENDECODER_CACHE.clear()

    def tearDown(self) -> None:
        model_metrics_module._MANO_ENDECODER_CACHE.clear()

    @staticmethod
    def _args(data_dir: Path, mano_assets_root: str = "assets/mano_v1_2") -> object:
        return mock.Mock(
            data_dir=data_dir,
            sample=None,
            prediction=None,
            device="cpu",
            mano_assets_root=mano_assets_root,
            dataset="egodex",
            fps=None,
            eval_world=False,
        )

    def test_joint_gt_with_complete_prediction_geometry_skips_mano(self) -> None:
        length = 3
        joints = torch.randn(length, 2, 21, 3)
        sample = {
            "length": length,
            "joints_3d_c": joints,
            "bbx_xys": torch.ones(length, 2, 3),
            "mask": {
                "has_mano": torch.tensor(False),
                "hand_valid_mask": torch.ones(length, 2, dtype=torch.bool),
                "joint_valid_mask": torch.ones(length, 2, 21, dtype=torch.bool),
            },
        }
        prediction = {
            "pred_geom_c": {
                "joints": joints.clone(),
                "verts": torch.randn(length, 2, 778, 3),
            },
            "pred_cam": torch.ones(length, 2, 3),
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            torch.save(sample, data_dir / "sample.pt")
            torch.save(prediction, data_dir / "predict_output.pt")
            with mock.patch.object(model_metrics_module, "MANOEnDecoder") as constructor:
                metrics = model_metrics_module.diagnose(self._args(data_dir))

        constructor.assert_not_called()
        self.assertEqual(metrics["gt_supervision"], "joints_3d_c")
        self.assertEqual(metrics["frames"], length)

    def test_diagnose_reuses_mano_for_the_same_assets_and_device(self) -> None:
        class FakeManoEndecoder:
            constructions = 0

            def __init__(self, mano_assets_root: str) -> None:
                del mano_assets_root
                type(self).constructions += 1

            def to(self, device: torch.device) -> FakeManoEndecoder:
                del device
                return self

            def eval(self) -> None:
                return None

            def mano_forward(self, **params: torch.Tensor) -> dict[str, torch.Tensor]:
                leading_shape = params["hand_pose"].shape[:-1]
                kwargs = {
                    "dtype": params["hand_pose"].dtype,
                    "device": params["hand_pose"].device,
                }
                return {
                    "joints": torch.zeros(*leading_shape, 21, 3, **kwargs),
                    "verts": torch.zeros(*leading_shape, 778, 3, **kwargs),
                }

            def get_a_pred_cam(
                self,
                transl: torch.Tensor,
                bbx_xys: torch.Tensor,
                intrinsics: torch.Tensor,
            ) -> torch.Tensor:
                del bbx_xys, intrinsics
                return torch.ones_like(transl)

            def compute_transl_full_cam(
                self,
                pred_cam: torch.Tensor,
                bbx_xys: torch.Tensor,
                intrinsics: torch.Tensor,
            ) -> torch.Tensor:
                del bbx_xys, intrinsics
                return torch.zeros_like(pred_cam)

        length = 3
        sample = {
            "length": length,
            "mano_params_c": {
                "hand_pose": torch.zeros(length, 2, 45),
                "betas": torch.zeros(length, 2, 10),
                "global_orient": torch.zeros(length, 2, 3),
                "transl": torch.zeros(length, 2, 3),
            },
            "K_fullimg": torch.eye(3),
            "bbx_xys": torch.ones(length, 2, 3),
            "mask": {"hand_valid_mask": torch.ones(length, 2, dtype=torch.bool)},
        }
        prediction = {
            "pred_geom_c": {
                "joints": torch.zeros(length, 2, 21, 3),
                "verts": torch.zeros(length, 2, 778, 3),
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            torch.save(sample, data_dir / "sample.pt")
            torch.save(prediction, data_dir / "predict_output.pt")
            with mock.patch.object(
                model_metrics_module,
                "MANOEnDecoder",
                FakeManoEndecoder,
            ):
                first = model_metrics_module.diagnose(self._args(data_dir))
                second = model_metrics_module.diagnose(self._args(data_dir))

        self.assertEqual(FakeManoEndecoder.constructions, 1)
        self.assertEqual(first["gt_supervision"], "mano")
        self.assertEqual(second["gt_supervision"], "mano")


class GlobalMetricReportingTest(unittest.TestCase):
    def test_report_loader_preserves_w_and_wa(self) -> None:
        self.assertEqual(report_metric({"wa_mpjpe_mm": 8.5}, "wa_mpjpe_mm"), 8.5)
        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "report.json"
            report_path.write_text(
                json.dumps(
                    {
                        "world_alignment_schema": pseudo_world_metric_metadata(
                            "T_w2c_raw"
                        )["world_alignment_schema"],
                        "aggregate": {
                            "w_mpjpe_mm": 12.0,
                            "wa_mpjpe_mm": 8.5,
                        },
                        "seqs": [],
                    }
                ),
                encoding="utf-8",
            )
            aggregate, _ = aggregate_from_report(report_path, "aggregate")
        self.assertEqual(aggregate["w_mpjpe_mm"], 12.0)
        self.assertEqual(aggregate["wa_mpjpe_mm"], 8.5)

    def test_comparison_outputs_include_pseudo_world_metrics(self) -> None:
        expected = {
            ("W (c0)", "w_mpjpe_mm"),
            ("WA (c0)", "wa_mpjpe_mm"),
            ("Cam RTE (%)", "cam_rte_percent"),
            ("Accel", "cam_accel_error_mps2"),
            ("PA-AUC", "pa_joint_auc_0_50"),
        }
        self.assertTrue(expected.issubset(set(COMPARISON_METRICS)))
        self.assertIn(("W-MPJPE (GT-ext C0) ↓", "w_mpjpe_mm"), PAPER_TABLE_METRICS)
        self.assertIn(("WA-MPJPE (GT-ext C0) ↓", "wa_mpjpe_mm"), PAPER_TABLE_METRICS)

    def test_aggregate_exposes_and_weights_w_and_wa(self) -> None:
        self.assertIn("w_mpjpe_mm", MODEL_METRIC_KEYS)
        self.assertIn("wa_mpjpe_mm", MODEL_METRIC_KEYS)
        self.assertNotIn("g_mpjpe_mm", MODEL_METRIC_KEYS)
        self.assertNotIn("ga_mpjpe_mm", MODEL_METRIC_KEYS)
        rows = [
            {
                "w_valid_hand_frames": 1,
                "wa_valid_hand_frames": 2,
                "w_mpjpe_mm": 10.0,
                "wa_mpjpe_mm": 4.0,
            },
            {
                "w_valid_hand_frames": 3,
                "wa_valid_hand_frames": 2,
                "w_mpjpe_mm": 30.0,
                "wa_mpjpe_mm": 8.0,
            },
        ]

        result = weighted_average(rows, ("w_mpjpe_mm", "wa_mpjpe_mm"))

        self.assertEqual(result["w_mpjpe_mm"], 25.0)
        self.assertEqual(result["wa_mpjpe_mm"], 6.0)

    def test_stale_world_cache_requires_recomputation(self) -> None:
        self.assertFalse(
            has_current_global_metric_schema(
                {"w_mpjpe_mm": 12.0, "wa_mpjpe_mm": 8.0}
            )
        )
        current = {
            "w_mpjpe_mm": 12.0,
            "wa_mpjpe_mm": 8.0,
            "w_valid_hand_frames": 3,
            "wa_valid_hand_frames": 3,
            **pseudo_world_metric_metadata("T_w2c_raw"),
        }
        self.assertTrue(has_current_global_metric_schema(current))
        self.assertTrue(has_current_global_metric_schema({"mpjpe_abs_mm": 3.0}))


if __name__ == "__main__":
    unittest.main()
