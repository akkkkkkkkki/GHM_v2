from __future__ import annotations

import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from script.eval_image_baseline_existing_samples import (
    evaluate_or_load_sequence,
    legacy_metric_is_current,
)
from script.eval_metrics.baseline_sequence_cache import file_identity


class BaselineSequenceCacheTest(unittest.TestCase):
    def test_rgb_repairs_invalidate_gt_cache_and_block_legacy_promotion(self) -> None:
        from script.eval_metrics.rgb_overlay import RGB_OVERLAY_ENV

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.make_args(root)
            args.protocol = "gt"
            args.reuse_existing = True
            spec = self.make_spec(root, output_name="legacy.json")
            spec["bbox_sample_path"] = spec["gt_sample_path"]
            spec["out_json"].write_text("{}", encoding="utf-8")
            overlay = root / "repairs"
            overlay.mkdir()
            with (
                patch.dict(os.environ, {RGB_OVERLAY_ENV: str(overlay)}),
                patch("script.eval_image_baseline_existing_samples.metric_schema_is_current", return_value=True),
                patch("script.eval_image_baseline_existing_samples.load_models"),
                patch("script.eval_image_baseline_existing_samples.evaluate_one", return_value={"valid_hand_frames": 3}) as evaluate,
                patch("script.eval_image_baseline_existing_samples.legacy_metric_is_current", return_value=True) as legacy,
            ):
                def run(allow_legacy: bool = False):
                    return evaluate_or_load_sequence(
                        args, spec, dataset="hot3d", split="test", expected_fps=30.0,
                        cache_root=root / "cache", allow_legacy_promotion=allow_legacy,
                    )

                before, status = run()
                self.assertEqual(status, "miss")
                other = overlay / "hot3d/test/seq_2/000094.png"
                other.parent.mkdir(parents=True)
                other.write_bytes(b"other-repair")
                self.assertEqual(run()[1], "hit")
                frame = overlay / "hot3d/test/seq_1/000094.png"
                frame.parent.mkdir(parents=True)
                frame.write_bytes(b"repair")
                repaired, status = run(allow_legacy=True)
                self.assertEqual(status, "miss")
                self.assertEqual(evaluate.call_count, 2)
                legacy.assert_not_called()
                self.assertNotEqual(before["sequence_cache"]["path"], repaired["sequence_cache"]["path"])
                self.assertEqual(run()[1], "hit")
                os.environ[RGB_OVERLAY_ENV] = ""
                self.assertEqual(run()[0]["sequence_cache"]["path"], before["sequence_cache"]["path"])

    def make_args(self, root: Path) -> argparse.Namespace:
        hawor_root = root / "HaWoR"
        checkpoint = hawor_root / "weights/hawor/checkpoints/hawor.ckpt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"checkpoint")
        return argparse.Namespace(
            baseline="hawor",
            protocol="detector",
            hand="both",
            eval_world=False,
            max_frames=None,
            mano_assets_root=root / "mano",
            image_root=root / "images",
            hawor_root=hawor_root,
            hawor_checkpoint=checkpoint,
            min_chunk_len=16,
            reuse_existing=False,
            preloaded_model=None,
        )

    def make_spec(self, root: Path, *, output_name: str) -> dict[str, object]:
        image_h5 = root / "image.h5"
        gt_h5 = root / "gt.h5"
        detector_dir = root / "frontend/hot3d/test/seq_1"
        bbox_h5 = detector_dir / "bbox_overlay.h5"
        detector_dir.mkdir(parents=True, exist_ok=True)
        image_h5.write_bytes(b"image-input")
        gt_h5.write_bytes(b"gt-input")
        bbox_h5.write_bytes(b"bbox-v1")
        (detector_dir / "manifest.json").write_text(
            '{"schema_version": 2}\n', encoding="utf-8"
        )
        return {
            "seq": "1",
            "h5_path": image_h5,
            "bbox_sample_path": bbox_h5,
            "gt_sample_path": gt_h5,
            "expected_gt_geometry_schema": "test-geometry-v1",
            "frame_cache_dir": root / "frames",
            "out_json": root / output_name,
        }

    def test_content_identity_ignores_touch_but_detects_content_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "overlay.h5"
            path.write_bytes(b"same-content")
            first = file_identity(path, content_hash=True)

            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
            self.assertEqual(first, file_identity(path, content_hash=True))

            path.write_bytes(b"changed-content")
            self.assertNotEqual(first, file_identity(path, content_hash=True))

    def test_cache_is_shared_across_run_outputs_and_invalidated_per_sequence(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.make_args(root)
            spec = self.make_spec(root, output_name="run-a/seq_1_both.json")
            cache_root = root / "sequence-cache"
            metrics = {"mpvpe_abs_mm": 12.0, "valid_hand_frames": 3}

            with (
                patch(
                    "script.eval_image_baseline_existing_samples.metric_schema_is_current",
                    return_value=True,
                ),
                patch(
                    "script.eval_image_baseline_existing_samples.load_models"
                ) as load_models,
                patch(
                    "script.eval_image_baseline_existing_samples.evaluate_one",
                    return_value=metrics,
                ) as evaluate,
            ):
                first, first_status = evaluate_or_load_sequence(
                    args,
                    spec,
                    dataset="hot3d",
                    split="test",
                    expected_fps=30.0,
                    cache_root=cache_root,
                    allow_legacy_promotion=False,
                )
                second_spec = dict(spec)
                second_spec["out_json"] = root / "run-b/seq_1_both.json"
                second, second_status = evaluate_or_load_sequence(
                    args,
                    second_spec,
                    dataset="hot3d",
                    split="test",
                    expected_fps=30.0,
                    cache_root=cache_root,
                    allow_legacy_promotion=False,
                )

                self.assertEqual(first_status, "miss")
                self.assertEqual(second_status, "hit")
                self.assertEqual(evaluate.call_count, 1)
                self.assertEqual(load_models.call_count, 1)
                self.assertEqual(
                    first["sequence_cache"]["path"],
                    second["sequence_cache"]["path"],
                )

                args.force = True
                _, forced_status = evaluate_or_load_sequence(
                    args,
                    second_spec,
                    dataset="hot3d",
                    split="test",
                    expected_fps=30.0,
                    cache_root=cache_root,
                    allow_legacy_promotion=False,
                )
                self.assertEqual(forced_status, "miss")
                self.assertEqual(evaluate.call_count, 2)

                args.force = False
                Path(spec["bbox_sample_path"]).write_bytes(b"bbox-v2")
                _, changed_status = evaluate_or_load_sequence(
                    args,
                    second_spec,
                    dataset="hot3d",
                    split="test",
                    expected_fps=30.0,
                    cache_root=cache_root,
                    allow_legacy_promotion=False,
                )
                self.assertEqual(changed_status, "miss")
                self.assertEqual(evaluate.call_count, 3)

    def test_identical_relocated_detector_overlay_can_promote_legacy_metric(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.make_args(root)
            old_bbox = root / "frontend-v1/hot3d/test/seq_1/bbox_overlay.h5"
            new_bbox = root / "frontend-v2/hot3d/test/seq_1/bbox_overlay.h5"
            image_h5 = root / "image.h5"
            gt_h5 = root / "gt.h5"
            metrics_json = root / "old-run/seq_1_both.json"
            for path in (old_bbox, new_bbox, image_h5, gt_h5, metrics_json):
                path.parent.mkdir(parents=True, exist_ok=True)
            old_bbox.write_bytes(b"identical-overlay")
            new_bbox.write_bytes(b"identical-overlay")
            image_h5.write_bytes(b"image")
            gt_h5.write_bytes(b"gt")
            metrics_json.write_text("{}\n", encoding="utf-8")
            cached = {
                "sample_path": str(image_h5),
                "bbox_sample_path": str(old_bbox),
                "gt_sample_path": str(gt_h5),
                "metrics_json": str(metrics_json),
                "hand": "both",
                "checkpoint": str(args.hawor_checkpoint),
                "hawor_root": str(args.hawor_root),
            }

            with patch(
                "script.eval_image_baseline_existing_samples.metric_schema_is_current",
                return_value=True,
            ):
                self.assertTrue(
                    legacy_metric_is_current(
                        args,
                        cached,
                        image_h5,
                        new_bbox,
                        gt_h5,
                        30.0,
                        "test-geometry-v1",
                        "hot3d",
                    )
                )

                new_bbox.write_bytes(b"different-overlay")
                self.assertFalse(
                    legacy_metric_is_current(
                        args,
                        cached,
                        image_h5,
                        new_bbox,
                        gt_h5,
                        30.0,
                        "test-geometry-v1",
                        "hot3d",
                    )
                )


if __name__ == "__main__":
    unittest.main()
