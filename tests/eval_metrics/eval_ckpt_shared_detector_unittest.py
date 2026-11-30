from __future__ import annotations

import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from script.eval_metrics.cam_metrics import cam_metric_metadata
from script.eval_metrics.eval_ckpt_vs_hamer import DEFAULT_HOT3D_ROOT
from script.eval_metrics import eval_ckpt_shared_detector as shared_eval
from script.eval_metrics.eval_ckpt_shared_detector import (
    METRIC_KEYS,
    bounded_report_prefix,
    baseline_cache_identity,
    baseline_command,
    baseline_gt_root_for_dataset,
    baseline_python,
    baseline_report_path,
    build_tables,
    frontend_current,
    hamer_stream_cache_path,
    image_h5_root_for_dataset,
    image_root_for_dataset,
    materialized_sample_current,
    method_gt_root_for_dataset,
    ours_gt_root_for_dataset,
    package_root_for_dataset,
    parse_shared_detector_dataset_specs,
    record_baseline_cache,
    reusable_baseline_report,
)
from script.eval_metrics.diffusion_steps import (
    prediction_current as diffusion_prediction_current,
)
from script.eval_metrics.direct_regression import prediction_current
from script.eval_metrics.h5_sample import (
    override_bbox_from_sample,
    override_gt_from_sample,
)
from script.eval_metrics.inference_cache import (
    CORE_INFERENCE_FILES,
    cache_fingerprint_matches,
    inference_code_fingerprint,
)
from script.eval_image_baseline_existing_samples import cache_sources_match


class ReportPrefixTest(unittest.TestCase):
    def test_materializer_runs_as_module_to_avoid_demo_shadowing(self) -> None:
        from script.eval_metrics.eval_ckpt_shared_detector import (
            materialize_command_prefix,
        )

        self.assertEqual(
            materialize_command_prefix()[1:],
            ["-m", "script.materialize_reconstruction_samples"],
        )

    def test_default_arctic_root_uses_current_abs40_staging_package(self) -> None:
        self.assertEqual(
            shared_eval.DEFAULT_ARCTIC_ROOT,
            Path(
                "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
                "staging/arctic_abs40_min60_20260807/ego"
            ),
        )

    def test_long_prefix_is_bounded_and_stable(self) -> None:
        value = "long_run_" * 40
        first = bounded_report_prefix(value)
        second = bounded_report_prefix(value)

        self.assertEqual(first, second)
        self.assertLessEqual(len(first), 180)
        self.assertNotEqual(first, value)

    def test_short_prefix_is_preserved(self) -> None:
        self.assertEqual(bounded_report_prefix("epoch114"), "epoch114")


class BaselinePythonResolutionTest(unittest.TestCase):
    def test_prefers_root_miniconda_then_checkout_local_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            system_envs = root / "root-miniconda-envs"
            local_envs = root / ".conda_envs"
            args = argparse.Namespace(
                conda_envs_root=system_envs,
                hawor_python=None,
            )

            fallback_python = local_envs / "hawor/bin/python"
            fallback_python.parent.mkdir(parents=True)
            fallback_python.touch()
            with (
                patch.object(shared_eval, "SYSTEM_CONDA_ENVS_ROOT", system_envs),
                patch.object(shared_eval, "DEFAULT_ENVS_ROOT", local_envs),
            ):
                self.assertEqual(baseline_python(args, "hawor"), fallback_python)

                primary_python = system_envs / "hawor/bin/python"
                primary_python.parent.mkdir(parents=True)
                primary_python.touch()
                self.assertEqual(baseline_python(args, "hawor"), primary_python)


class BaselineCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.args = argparse.Namespace(
            reports_dir=self.root / "reports",
            report_prefix="new_checkpoint",
            image_h5_root=self.root / "images",
            hawor_root=self.root / "HaWoR",
            wilor_root=self.root / "WiLoR",
            hawor_min_chunk_len=16,
            wilor_batch_size=32,
            manotorch_site_packages=self.root / "genmo-site-packages",
            mano_assets_root="assets/mano_v1_2",
            conda_envs_root=self.root / "envs",
            device="cuda",
            force_baselines=False,
            force_frontend=False,
            ego_root=self.root / "ego",
            arctic_root=self.root / "arctic",
            hot3d_root=self.root / "hot3d_v4",
            hot3d_ours_gt_root=None,
            hot3d_hawor_gt_root=None,
            hot3d_wilor_gt_root=None,
            egodex_root=self.root / "v5",
            egodex_raw_root=self.root / "egodex/test",
            frontend_root=self.root / "frontend",
        )
        self.args.reports_dir.mkdir(parents=True)
        (self.args.hawor_root / "weights/hawor/checkpoints").mkdir(parents=True)
        (self.args.hawor_root / "weights/hawor/checkpoints/hawor.ckpt").touch()
        (self.args.wilor_root / "pretrained_models").mkdir(parents=True)
        (self.args.wilor_root / "pretrained_models/wilor_final.ckpt").touch()
        (self.args.conda_envs_root / "hawor/bin").mkdir(parents=True)
        (self.args.conda_envs_root / "hawor/bin/python").touch()
        self.bbox_root = self.root / "detector"
        self.seqs = ["2", "10"]
        for seq in self.seqs:
            image = self.args.image_h5_root / "hot3d/test" / f"seq_{seq}.h5"
            gt = self.args.hot3d_root / "hot3d/test" / f"seq_{seq}.h5"
            overlay = self.bbox_root / "hot3d/test" / f"seq_{seq}" / "bbox_overlay.h5"
            image.parent.mkdir(parents=True, exist_ok=True)
            gt.parent.mkdir(parents=True, exist_ok=True)
            overlay.parent.mkdir(parents=True, exist_ok=True)
            image.touch()
            gt.touch()
            overlay.touch()

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def legacy_report(self, path: Path) -> None:
        metadata = cam_metric_metadata("hot3d", 30.0, "dataset_default")
        rows = []
        for seq in self.seqs:
            rows.append(
                {
                    "seq": seq,
                    "hand": "both",
                    "checkpoint": str(
                        self.args.hawor_root / "weights/hawor/checkpoints/hawor.ckpt"
                    ),
                    "hawor_root": str(self.args.hawor_root),
                    "valid_accel_triplets": 1,
                    "valid_rte_frames": 1,
                    **{key: 1.0 for key in METRIC_KEYS},
                    **metadata,
                }
            )
        aggregate = {
            **{key: 1.0 for key in METRIC_KEYS},
            "valid_hand_frames": 2,
            "valid_accel_triplets": 2,
        }
        payload = {
            "baseline": "hawor",
            "dataset": "hot3d",
            "split": "test",
            "seqs": list(self.seqs),
            "h5_root": str(self.args.image_h5_root),
            "bbox_h5_root": str(self.bbox_root),
            "eval_world": False,
            "aggregate": aggregate,
            "per_seq": rows,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def cached_world_report(
        self,
        path: Path,
        identity: dict[str, object],
        *,
        report_schema: str,
        row_schema: str,
    ) -> None:
        rows = [
            {
                "seq": seq,
                "w_mpjpe_mm": 1.0,
                "wa_mpjpe_mm": 1.0,
                "w_valid_hand_frames": 1,
                "wa_valid_hand_frames": 1,
                "world_alignment_schema": row_schema,
                "world_alignment_transform": "Sim(3)",
            }
            for seq in self.seqs
        ]
        payload = {
            "world_alignment_schema": report_schema,
            "per_seq": rows,
            "baseline_cache": {
                "identity": identity,
                "computed_report": str(path),
            },
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_does_not_reuse_legacy_report_without_explicit_gt_root(self) -> None:
        old = self.args.reports_dir / "old_checkpoint_hot3d_test_hawor_detector.json"
        self.legacy_report(old)
        identity = baseline_cache_identity(
            self.args, "hawor", "hot3d", "test", self.seqs, self.bbox_root, "detector"
        )
        target = baseline_report_path(self.args, "hawor", "hot3d", "test", "detector")

        cached = reusable_baseline_report(self.args, identity, target)

        self.assertIsNone(cached)

    def test_does_not_reuse_different_sequence_set(self) -> None:
        old = self.args.reports_dir / "old_checkpoint_hot3d_test_hawor_detector.json"
        self.legacy_report(old)
        identity = baseline_cache_identity(
            self.args, "hawor", "hot3d", "test", ["2"], self.bbox_root, "detector"
        )
        target = baseline_report_path(self.args, "hawor", "hot3d", "test", "detector")

        self.assertIsNone(reusable_baseline_report(self.args, identity, target))

    def test_world_schema_controls_baseline_cache_reuse(self) -> None:
        report = self.args.reports_dir / "old_checkpoint_hot3d_test_hawor_detector.json"
        identity = baseline_cache_identity(
            self.args, "hawor", "hot3d", "test", self.seqs, self.bbox_root, "detector"
        )
        target = baseline_report_path(self.args, "hawor", "hot3d", "test", "detector")
        current_schema = shared_eval.PSEUDO_WORLD_ALIGNMENT_SCHEMA

        self.cached_world_report(
            report,
            identity,
            report_schema="stale_shared_two_hand_schema",
            row_schema=current_schema,
        )
        self.assertIsNone(reusable_baseline_report(self.args, identity, target))

        self.cached_world_report(
            report,
            identity,
            report_schema=current_schema,
            row_schema="stale_shared_two_hand_schema",
        )
        self.assertIsNone(reusable_baseline_report(self.args, identity, target))

        self.cached_world_report(
            report,
            identity,
            report_schema=current_schema,
            row_schema=current_schema,
        )
        cached = reusable_baseline_report(self.args, identity, target)
        self.assertIsNotNone(cached)
        self.assertEqual(cached[0], report)

    def test_alias_records_original_computation(self) -> None:
        old = self.args.reports_dir / "old_checkpoint_hot3d_test_hawor_detector.json"
        self.legacy_report(old)
        payload = json.loads(old.read_text(encoding="utf-8"))
        identity = baseline_cache_identity(
            self.args, "hawor", "hot3d", "test", self.seqs, self.bbox_root, "detector"
        )
        target = baseline_report_path(self.args, "hawor", "hot3d", "test", "detector")

        record_baseline_cache(target, payload, identity, old, old)

        alias = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(alias["reused_from_report"], str(old))
        self.assertEqual(alias["baseline_cache"]["computed_report"], str(old))
        self.assertEqual(alias["baseline_cache"]["identity"], identity)

    def test_baseline_command_passes_explicit_sequences(self) -> None:
        command = baseline_command(
            self.args,
            "hawor",
            "hot3d",
            "test",
            self.seqs,
            self.root / "missing-eval-root",
            self.bbox_root,
            "detector",
        )

        seq_values = [
            command[index + 1]
            for index, value in enumerate(command)
            if value == "--seq"
        ]
        self.assertEqual(seq_values, self.seqs)
        self.assertIn("--eval-world", command)
        self.assertEqual(command[command.index("--protocol") + 1], "detector")
        self.assertEqual(
            Path(command[command.index("--sequence-cache-root") + 1]),
            self.args.reports_dir / "baseline_sequence_cache" / "v1",
        )
        gt_root_index = command.index("--gt-h5-root")
        self.assertEqual(Path(command[gt_root_index + 1]), self.args.hot3d_root)

    def test_hawor_can_use_an_independent_hot3d_gt_root(self) -> None:
        hawor_gt_root = self.root / "hot3d_v7"
        self.args.hot3d_hawor_gt_root = hawor_gt_root

        command = baseline_command(
            self.args,
            "hawor",
            "hot3d",
            "test",
            self.seqs,
            self.root / "missing-eval-root",
            self.bbox_root,
            "detector",
        )
        identity = baseline_cache_identity(
            self.args,
            "hawor",
            "hot3d",
            "test",
            self.seqs,
            self.bbox_root,
            "detector",
        )

        self.assertEqual(
            baseline_gt_root_for_dataset(self.args, "hawor", "hot3d"),
            hawor_gt_root,
        )
        self.assertEqual(
            baseline_gt_root_for_dataset(self.args, "wilor", "hot3d"),
            self.args.hot3d_root,
        )
        self.assertEqual(
            Path(command[command.index("--gt-h5-root") + 1]),
            hawor_gt_root,
        )
        self.assertEqual(Path(identity["gt_h5_root"]), hawor_gt_root.resolve())

    def test_force_baselines_reaches_the_sequence_cache(self) -> None:
        self.args.force_baselines = True

        command = baseline_command(
            self.args,
            "hawor",
            "hot3d",
            "test",
            self.seqs,
            self.root / "missing-eval-root",
            self.bbox_root,
            "detector",
        )

        self.assertIn("--force", command)
        self.assertNotIn("--reuse-existing", command)

    def test_baseline_identity_changes_with_reference_gt_root(self) -> None:
        first = baseline_cache_identity(
            self.args, "hawor", "hot3d", "test", self.seqs, self.bbox_root, "detector"
        )
        self.args.hot3d_root = self.root / "hot3d_refit"
        second = baseline_cache_identity(
            self.args, "hawor", "hot3d", "test", self.seqs, self.bbox_root, "detector"
        )

        self.assertNotEqual(first["gt_h5_root"], second["gt_h5_root"])
        self.assertEqual(first["schema_version"], 7)
        self.assertTrue(first["eval_world"])
        self.assertEqual(
            first["world_alignment_schema"],
            shared_eval.PSEUDO_WORLD_ALIGNMENT_SCHEMA,
        )
        self.assertEqual(
            first["gt_geometry_policy"],
            "hot3d_package_metadata_v2",
        )

    def test_egodex_is_a_default_shared_detector_dataset(self) -> None:
        self.assertIn(("egodex", "test"), parse_shared_detector_dataset_specs(None))

        self.assertIn(("arctic", "test"), parse_shared_detector_dataset_specs(None))
        self.assertNotIn(("arctic", "train"), parse_shared_detector_dataset_specs(None))

    def test_hot3d_defaults_and_routing_use_the_v4_reference_package(self) -> None:
        self.assertEqual(DEFAULT_HOT3D_ROOT.name, "mano_hand_transl_v5_hamer_v4")
        self.assertEqual(
            package_root_for_dataset(self.args, "hot3d"), self.args.hot3d_root
        )

    def test_ours_can_override_hot3d_gt_without_changing_hamer(self) -> None:
        refit_root = self.root / "hot3d_refit"
        self.args.hot3d_ours_gt_root = refit_root

        self.assertEqual(ours_gt_root_for_dataset(self.args, "hot3d"), refit_root)
        self.assertEqual(
            method_gt_root_for_dataset(self.args, "Ours-Detector", "hot3d"),
            refit_root,
        )
        self.assertEqual(
            method_gt_root_for_dataset(self.args, "HaMeR", "hot3d"),
            self.args.hot3d_root,
        )

    def test_nondefault_gt_rescale_uses_isolated_cache(self) -> None:
        detector_dir = self.root / "frontend/hot3d/test/seq_46"
        self.assertEqual(
            hamer_stream_cache_path(detector_dir, "gt", 2.0),
            detector_dir / "hamer_gt.pt",
        )
        self.assertEqual(
            hamer_stream_cache_path(detector_dir, "gt", 4.0 / 3.0),
            detector_dir / "hamer_gt_rescale_1p3333333.pt",
        )
        self.assertEqual(
            hamer_stream_cache_path(detector_dir, "ours_gt", 4.0 / 3.0),
            detector_dir / "hamer_ours_gt_rescale_1p3333333.pt",
        )
        self.assertEqual(
            hamer_stream_cache_path(detector_dir, "detector", 4.0 / 3.0),
            detector_dir / "hamer_detector.pt",
        )

    def test_frontend_cache_identity_includes_rescale(self) -> None:
        import torch

        out = self.root / "hamer_gt.pt"
        bbox = self.root / "bbox.h5"
        checkpoint = self.root / "hamer.ckpt"
        bbox.touch()
        checkpoint.touch()
        torch.save(
            {
                "stream": "gt",
                "bbox_sample_path": str(bbox),
                "checkpoint": str(checkpoint),
                "rescale_factor": 4.0 / 3.0,
                "bbox_policy_version": None,
            },
            out,
        )
        self.assertTrue(frontend_current(out, bbox, checkpoint, False, 4.0 / 3.0))
        self.assertFalse(frontend_current(out, bbox, checkpoint, False, 2.0))
        self.assertFalse(frontend_current(
            out, bbox, checkpoint, False, 4.0 / 3.0, rgb_overlay_signature="repair-v1"
        ))
        payload = torch.load(out, weights_only=False)
        payload["rgb_overlay_signature"] = "repair-v1"
        torch.save(payload, out)
        self.assertTrue(frontend_current(
            out, bbox, checkpoint, False, 4.0 / 3.0, rgb_overlay_signature="repair-v1"
        ))
        self.assertFalse(frontend_current(out, bbox, checkpoint, False, 4.0 / 3.0))

    def test_rgb_overlay_only_invalidates_affected_aggregate_reports(self) -> None:
        from script.eval_metrics.rgb_overlay import RGB_OVERLAY_ENV

        overlay = self.root / "repairs"
        frame = overlay / "hot3d/test/seq_24/000094.png"
        frame.parent.mkdir(parents=True)
        frame.write_bytes(b"repaired-pixels")
        for protocol in ("gt", "detector"):
            with patch.dict(os.environ, {RGB_OVERLAY_ENV: ""}):
                before = baseline_cache_identity(
                    self.args, "hawor", "hot3d", "test", ["24"], self.root, protocol
                )
                other = baseline_cache_identity(
                    self.args, "hawor", "hot3d", "test", ["25"], self.root, protocol
                )
            with patch.dict(os.environ, {RGB_OVERLAY_ENV: str(overlay)}):
                after = baseline_cache_identity(
                    self.args, "hawor", "hot3d", "test", ["24"], self.root, protocol
                )
                self.assertEqual(other, baseline_cache_identity(
                    self.args, "hawor", "hot3d", "test", ["25"], self.root, protocol
                ))
            self.assertNotEqual(before, after)
            self.assertEqual(set(after["rgb_overlay_signatures"]), {"24"})

    def test_materialized_sample_cache_invalidates_when_source_changes(self) -> None:
        source = self.root / "source.h5"
        output = self.root / "sample.pt"
        source.touch()
        output.touch()
        (output.parent / "input_sample.info.json").write_text(
            json.dumps({"sample_path": str(source)}),
            encoding="utf-8",
        )
        self.assertTrue(materialized_sample_current(output, source))

        newer = output.stat().st_mtime_ns + 1_000_000
        os.utime(source, ns=(newer, newer))
        self.assertFalse(materialized_sample_current(output, source))

    def test_gt_then_bbox_override_preserves_inference_inputs(self) -> None:
        gt_path = Path("/reference/seq_1.h5")
        bbox_path = Path("/detector/seq_1/bbox_overlay.h5")
        image_bbox = np.ones((2, 2, 3), dtype=np.float32)
        camera = np.eye(3, dtype=np.float32)
        sample = {
            "length": 2,
            "join_key": "hot3dclip_1",
            "bbx_xys": image_bbox.copy(),
            "K_fullimg": camera.copy(),
            "meta": {"img_paths": ["a.jpg", "b.jpg"]},
            "mano_params_c": {"shape": np.zeros((2, 2, 10), dtype=np.float32)},
            "hot3d_left_beta_refit_schema": "stale_refit_schema",
            "hot3d_left_beta_refit_complete": True,
            "mask": {
                "hand_valid_mask": np.zeros((2, 2), dtype=bool),
                "has_bbx_mask": np.ones((2, 2), dtype=bool),
            },
        }
        reference_shape = np.full((2, 2, 10), 7.0, dtype=np.float32)
        reference = {
            "length": 2,
            "join_key": "hot3dclip_1",
            "bbx_xys": np.full((2, 2, 3), 2.0, dtype=np.float32),
            "mano_params_c": {"shape": reference_shape},
            "mano_params_w": {"shape": reference_shape.copy()},
            "dataset_schema_version": "genhand_ego_v7",
            "hot3d_left_gt_convention": "original_beta_corrected_left_shapedirs",
            "hot3d_v7_schema": "genhand_hot3d_v7_corrected_left_gt_v1",
            "mask": {
                "hand_valid_mask": np.ones((2, 2), dtype=bool),
                "joint_valid_mask": np.ones((2, 2, 21), dtype=bool),
            },
        }
        detector_bbox = np.full((2, 2, 3), 3.0, dtype=np.float32)
        detector = {
            "length": 2,
            "join_key": "hot3dclip_1",
            "bbx_xys": detector_bbox,
            "mask": {"has_bbx_mask": np.asarray([[True, False], [True, True]])},
        }

        with patch(
            "script.eval_metrics.h5_sample.load_eval_sample",
            side_effect=lambda path: reference if path == gt_path else detector,
        ):
            merged = override_gt_from_sample(sample, gt_path)
            merged = override_bbox_from_sample(merged, bbox_path)

        np.testing.assert_array_equal(merged["K_fullimg"], camera)
        self.assertEqual(merged["meta"]["img_paths"], ["a.jpg", "b.jpg"])
        np.testing.assert_array_equal(merged["mano_params_c"]["shape"], reference_shape)
        np.testing.assert_array_equal(merged["bbx_xys"], detector_bbox)
        self.assertTrue(merged["mask"]["hand_valid_mask"].all())
        self.assertFalse(merged["mask"]["has_bbx_mask"][0, 1])
        self.assertEqual(merged["gt_sample_path"], str(gt_path))
        self.assertEqual(
            merged["hot3d_left_gt_convention"],
            "original_beta_corrected_left_shapedirs",
        )
        self.assertNotIn("hot3d_left_beta_refit_schema", merged)
        self.assertNotIn("hot3d_left_beta_refit_complete", merged)

    def test_per_sequence_cache_identity_includes_gt_path(self) -> None:
        image = Path("/images/seq_1.h5")
        bbox = Path("/boxes/seq_1.h5")
        gt = Path("/reference/seq_1.h5")
        cached = {
            "sample_path": str(image),
            "bbox_sample_path": str(bbox),
            "gt_sample_path": str(gt),
        }

        self.assertTrue(cache_sources_match(cached, image, bbox, gt))
        self.assertFalse(
            cache_sources_match(cached, image, bbox, Path("/old_reference/seq_1.h5"))
        )

    def test_direct_prediction_cache_tracks_sample_and_checkpoint(self) -> None:
        data_dir = self.root / "input"
        out_dir = self.root / "prediction"
        data_dir.mkdir()
        out_dir.mkdir()
        sample = data_dir / "sample.pt"
        checkpoint = self.root / "model.ckpt"
        sample.touch()
        checkpoint.touch()
        for name in ("sample.pt", "predict_output.pt"):
            (out_dir / name).touch()
        fingerprint = {
            "schema": "unit-test-v1",
            "algorithm": "sha256",
            "digest": "current",
            "files": [],
        }
        metadata = {
            "source_sample_path": str(sample),
            "checkpoint_path": str(checkpoint),
            "inference_code_fingerprint": fingerprint,
        }
        (out_dir / "regression_direct_meta.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )
        self.assertTrue(
            prediction_current(
                data_dir,
                out_dir,
                checkpoint,
                expected_code_fingerprint=fingerprint,
            )
        )

        missing_fingerprint = dict(metadata)
        missing_fingerprint.pop("inference_code_fingerprint")
        (out_dir / "regression_direct_meta.json").write_text(
            json.dumps(missing_fingerprint),
            encoding="utf-8",
        )
        self.assertFalse(
            prediction_current(
                data_dir,
                out_dir,
                checkpoint,
                allow_legacy_checkpoint=True,
                expected_code_fingerprint=fingerprint,
            )
        )

        stale_fingerprint = dict(metadata)
        stale_fingerprint["inference_code_fingerprint"] = {
            **fingerprint,
            "digest": "old-code",
        }
        (out_dir / "regression_direct_meta.json").write_text(
            json.dumps(stale_fingerprint),
            encoding="utf-8",
        )
        self.assertFalse(
            prediction_current(
                data_dir,
                out_dir,
                checkpoint,
                expected_code_fingerprint=fingerprint,
            )
        )

        metadata.pop("checkpoint_path")
        (out_dir / "regression_direct_meta.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )
        self.assertFalse(
            prediction_current(
                data_dir,
                out_dir,
                checkpoint,
                expected_code_fingerprint=fingerprint,
            )
        )
        self.assertTrue(
            prediction_current(
                data_dir,
                out_dir,
                checkpoint,
                allow_legacy_checkpoint=True,
                expected_code_fingerprint=fingerprint,
            )
        )

        newer = (out_dir / "predict_output.pt").stat().st_mtime_ns + 1_000_000
        os.utime(sample, ns=(newer, newer))
        self.assertFalse(
            prediction_current(
                data_dir,
                out_dir,
                checkpoint,
                expected_code_fingerprint=fingerprint,
            )
        )

    def test_diffusion_prediction_cache_requires_code_fingerprint(self) -> None:
        data_dir = self.root / "diffusion_input"
        out_dir = self.root / "diffusion_prediction"
        data_dir.mkdir()
        out_dir.mkdir()
        sample = data_dir / "sample.pt"
        checkpoint = self.root / "diffusion_model.ckpt"
        sample.touch()
        checkpoint.touch()
        for name in ("sample.pt", "predict_output.pt"):
            (out_dir / name).touch()
        fingerprint = {
            "schema": "unit-test-v1",
            "algorithm": "sha256",
            "digest": "diffusion-current",
            "files": [],
        }
        metadata = {
            "source_sample_path": str(sample),
            "checkpoint_path": str(checkpoint),
            "mode": "reconstruction",
            "reconstruction_inference_mode": "diffusion",
            "diffusion_steps": 10,
            "seed": 1234,
            "inference_code_fingerprint": fingerprint,
        }
        meta_path = out_dir / "diffusion_steps_meta.json"
        meta_path.write_text(json.dumps(metadata), encoding="utf-8")

        call_kwargs = {
            "mode": "reconstruction",
            "steps": 10,
            "seed": 1234,
            "expected_code_fingerprint": fingerprint,
        }
        self.assertTrue(
            diffusion_prediction_current(
                data_dir,
                out_dir,
                checkpoint,
                **call_kwargs,
            )
        )

        metadata.pop("inference_code_fingerprint")
        meta_path.write_text(json.dumps(metadata), encoding="utf-8")
        self.assertFalse(
            diffusion_prediction_current(
                data_dir,
                out_dir,
                checkpoint,
                **call_kwargs,
            )
        )

    def test_inference_fingerprint_is_content_deterministic(self) -> None:
        repo_root = self.root / "fingerprint_repo"
        runner = Path("script/eval_metrics/test_runner.py")
        for index, relative_name in enumerate((*CORE_INFERENCE_FILES, runner)):
            source_path = repo_root / relative_name
            source_path.parent.mkdir(parents=True, exist_ok=True)
            source_path.write_text(f"# source {index}\n", encoding="utf-8")

        first = inference_code_fingerprint(runner, repo_root=repo_root)
        second = inference_code_fingerprint(runner, repo_root=repo_root)
        self.assertEqual(first, second)
        self.assertTrue(
            cache_fingerprint_matches(
                {"inference_code_fingerprint": first},
                second,
            )
        )
        self.assertFalse(cache_fingerprint_matches({}, second))

        changed_source = repo_root / "model/gen_hand.py"
        changed_source.write_text("# changed inference behavior\n", encoding="utf-8")
        changed = inference_code_fingerprint(runner, repo_root=repo_root)
        self.assertNotEqual(first["digest"], changed["digest"])
        self.assertFalse(
            cache_fingerprint_matches(
                {"inference_code_fingerprint": first},
                changed,
            )
        )

    def test_arctic_routes_package_and_images_to_independent_root(self) -> None:
        self.assertEqual(
            package_root_for_dataset(self.args, "arctic"), self.args.arctic_root
        )
        self.assertEqual(
            image_h5_root_for_dataset(self.args, "arctic"), self.args.arctic_root
        )

    def test_egodex_routes_packages_images_and_frame_cache(self) -> None:
        self.assertEqual(
            package_root_for_dataset(self.args, "egodex"), self.args.egodex_root
        )
        self.assertEqual(
            image_h5_root_for_dataset(self.args, "egodex"), self.args.egodex_root
        )
        self.assertEqual(
            image_root_for_dataset(self.args, "egodex"), self.args.egodex_raw_root
        )

        command = baseline_command(
            self.args,
            "hawor",
            "egodex",
            "test",
            ["546"],
            self.root / "eval_out/egodex/test",
            self.root / "detector",
            "detector",
        )

        self.assertEqual(
            command[command.index("--h5-root") + 1], str(self.args.egodex_root)
        )
        self.assertEqual(
            command[command.index("--image-root") + 1], str(self.args.egodex_raw_root)
        )
        self.assertEqual(
            command[command.index("--frame-cache-root") + 1],
            str(self.args.frontend_root / "egodex/test/egodex_frames"),
        )

    def test_summary_combines_framewise_and_temporal_by_bbox_protocol(self) -> None:
        self.args.run_tag = "new_checkpoint"
        self.args.table_json = self.root / "table.json"
        self.args.table_md = self.root / "table.md"
        self.args.table_html = self.root / "table.html"

        def aggregate(value: float) -> dict[str, object]:
            return {
                **{key: value for key in METRIC_KEYS},
                "valid_hand_frames": 2,
                "valid_accel_triplets": 1,
                "valid_rte_frames": 2,
                "w_valid_hand_frames": 2,
                "wa_valid_hand_frames": 2,
                "detector_coverage": 0.5,
                "prediction_coverage": 0.75,
            }

        reports = {
            "new_checkpoint_hot3d_test_hamer.json": aggregate(1.0),
            "new_checkpoint_hot3d_test_hawor_detector.json": aggregate(2.0),
            "new_checkpoint_hot3d_test_wilor_gt.json": aggregate(2.0),
            "new_checkpoint_hot3d_test_ours_gtbox.json": aggregate(1.0),
            "new_checkpoint_hot3d_test_ours_infill_oraclebbox.json": aggregate(1.0),
        }
        for name, metrics in reports.items():
            (self.args.reports_dir / name).write_text(
                json.dumps(
                    {
                        "aggregate": metrics,
                        "per_seq": [
                            {
                                "per_hand": {
                                    "left": metrics,
                                    "right": metrics,
                                }
                            }
                        ],
                        "world_alignment_schema": shared_eval.PSEUDO_WORLD_ALIGNMENT_SCHEMA,
                        "gt_geometry_schema": "mano_default_shapedirs_v1",
                    }
                ),
                encoding="utf-8",
            )

        build_tables(self.args, [("hot3d", "test", self.seqs)])

        payload = json.loads(self.args.table_json.read_text(encoding="utf-8"))
        self.assertEqual(payload["table_schema_version"], 8)
        self.assertEqual(payload["gt_protocol"], "shared_reference")
        detector_methods = [
            row["method"] for row in payload["tables"]["detector"]["rows"]
        ]
        gt_methods = [row["method"] for row in payload["tables"]["gt_bbox"]["rows"]]
        missing_methods = [
            row["method"] for row in payload["tables"]["missing"]["rows"]
        ]
        self.assertEqual(detector_methods, ["HaMeR", "HaWoR"])
        self.assertEqual(gt_methods, ["Ours-GTBox", "WiLoR-GTBox"])
        self.assertEqual(missing_methods, ["Ours-Infill-OracleBBox"])
        detector_per_hand = payload["tables"]["detector"]["per_hand_rows"]
        self.assertEqual(len(detector_per_hand), 4)
        self.assertEqual({row["hand"] for row in detector_per_hand}, {"left", "right"})
        markdown = self.args.table_md.read_text(encoding="utf-8")
        self.assertIn("## Detector bbox", markdown)
        self.assertIn("## GT bbox", markdown)
        self.assertIn("## Missing-frame evaluation", markdown)
        self.assertIn("### Per-hand breakdown", markdown)
        self.assertIn("<td>Left</td>", markdown)
        self.assertIn("<td>Right</td>", markdown)
        self.assertIn('<td rowspan="2"><b>HOT3D/test</b></td>', markdown)
        self.assertIn("<b>1.00</b>", markdown)
        self.assertIn("<u>2.00</u>", markdown)
        self.assertNotIn("framewise", markdown.lower().split("## detector bbox", 1)[1])
        standalone_html = self.args.table_html.read_text(encoding="utf-8")
        self.assertIn("<h2>Detector bbox</h2>", standalone_html)
        self.assertIn("Detector bbox — Per-hand breakdown", standalone_html)
        self.assertNotIn("<pre>", standalone_html)

    def test_summary_rejects_mixed_gt_geometry_schemas(self) -> None:
        self.args.run_tag = "new_checkpoint"
        self.args.table_json = self.root / "table.json"
        self.args.table_md = self.root / "table.md"
        self.args.table_html = self.root / "table.html"
        metrics = {
            **{key: 1.0 for key in METRIC_KEYS},
            "valid_hand_frames": 2,
            "valid_accel_triplets": 1,
        }
        reports = {
            "new_checkpoint_hot3d_test_hamer.json": "mano_default_shapedirs_v1",
            "new_checkpoint_hot3d_test_hawor_detector.json": (
                "hot3d_original_beta_corrected_left_shapedirs_v1"
            ),
        }
        for name, geometry_schema in reports.items():
            (self.args.reports_dir / name).write_text(
                json.dumps(
                    {
                        "aggregate": metrics,
                        "world_alignment_schema": shared_eval.PSEUDO_WORLD_ALIGNMENT_SCHEMA,
                        "gt_geometry_schema": geometry_schema,
                    }
                ),
                encoding="utf-8",
            )

        with self.assertRaisesRegex(ValueError, "Mixed GT geometry schemas"):
            build_tables(self.args, [("hot3d", "test", self.seqs)])

    def test_method_specific_hot3d_gt_allows_but_does_not_rank_mixed_schemas(
        self,
    ) -> None:
        self.args.run_tag = "new_checkpoint"
        self.args.table_json = self.root / "table.json"
        self.args.table_md = self.root / "table.md"
        self.args.table_html = self.root / "table.html"
        self.args.method_specific_hot3d_gt = True
        refit_schema = "hot3d_left_beta_corrected_to_legacy_default_shapedirs_v1"
        corrected_schema = "hot3d_original_beta_corrected_left_shapedirs_v1"
        self.args.expected_gt_geometry_schemas = {
            "hot3d:test:ours": refit_schema,
            "hot3d:test:core": corrected_schema,
            "hot3d:test:hawor": corrected_schema,
            "hot3d:test:wilor": corrected_schema,
        }
        ours_root = self.root / "hot3d_refit"
        v7_root = self.root / "hot3d_v7"
        self.args.expected_gt_reference_roots = {
            "hot3d:test:ours": str(ours_root),
            "hot3d:test:core": str(v7_root),
            "hot3d:test:hawor": str(v7_root),
            "hot3d:test:wilor": str(v7_root),
        }
        metrics = {
            **{key: 1.0 for key in METRIC_KEYS},
            "valid_hand_frames": 2,
            "valid_accel_triplets": 1,
        }
        reports = {
            "new_checkpoint_hot3d_test_ours_detector.json": (
                1.0,
                refit_schema,
                ours_root,
            ),
            "new_checkpoint_hot3d_test_hamer.json": (
                2.0,
                corrected_schema,
                v7_root,
            ),
            "new_checkpoint_hot3d_test_hawor_detector.json": (
                3.0,
                corrected_schema,
                v7_root,
            ),
        }
        for name, (value, geometry_schema, reference_root) in reports.items():
            report_metrics = {**metrics, **{key: value for key in METRIC_KEYS}}
            (self.args.reports_dir / name).write_text(
                json.dumps(
                    {
                        "aggregate": report_metrics,
                        "world_alignment_schema": shared_eval.PSEUDO_WORLD_ALIGNMENT_SCHEMA,
                        "gt_geometry_schema": geometry_schema,
                        "gt_reference_root": str(reference_root),
                    }
                ),
                encoding="utf-8",
            )

        build_tables(self.args, [("hot3d", "test", self.seqs)])

        payload = json.loads(self.args.table_json.read_text(encoding="utf-8"))
        self.assertEqual(payload["gt_protocol"], "method_specific_native")
        markdown = self.args.table_md.read_text(encoding="utf-8")
        self.assertIn("Method-specific HOT3D GT protocol", markdown)
        self.assertNotIn("<b>1.00</b>", markdown)
        self.assertNotIn("<u>2.00</u>", markdown)
        self.assertNotIn("<u>3.00</u>", markdown)


if __name__ == "__main__":
    unittest.main()
