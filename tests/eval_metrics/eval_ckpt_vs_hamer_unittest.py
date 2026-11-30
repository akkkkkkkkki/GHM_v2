from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from script.eval_image_baseline_existing_samples import cache_sources_match
from script.eval_metrics.eval_ckpt_vs_hamer import (
    DEFAULT_BASELINE_BBOX_H5_ROOT,
    DEFAULT_DATASETS,
    DEFAULT_HOT3D_ROOT,
    baseline_paths_for_dataset,
    baseline_table_ready,
    candidate_seqs_for_dataset,
    core_reports_ready,
    image_baseline_command,
    parse_dataset_specs,
    resolve_baseline_bbox_h5_root,
    sample_cases,
)
from script.eval_metrics.make_ours_hawor_wilor_table import (
    aggregate_from_report,
    collect_rows,
    metric_ranks,
    parse_dataset_specs as parse_table_dataset_specs,
)


class DefaultEvaluationDatasetsTest(unittest.TestCase):
    def test_hot3d_defaults_use_one_v4_reference_protocol(self) -> None:
        self.assertEqual(DEFAULT_HOT3D_ROOT.name, "mano_hand_transl_v5_hamer_v4")
        self.assertEqual(DEFAULT_BASELINE_BBOX_H5_ROOT, DEFAULT_HOT3D_ROOT)
        self.assertEqual(
            resolve_baseline_bbox_h5_root(None, DEFAULT_HOT3D_ROOT),
            DEFAULT_HOT3D_ROOT,
        )

    def test_explicit_hot3d_root_is_inherited_by_image_baselines(self) -> None:
        custom_root = Path("/data/custom_hot3d")
        explicit_baseline_root = Path("/data/custom_baseline")
        self.assertEqual(resolve_baseline_bbox_h5_root(None, custom_root), custom_root)
        self.assertEqual(
            resolve_baseline_bbox_h5_root(explicit_baseline_root, custom_root),
            explicit_baseline_root,
        )

    def test_defaults_include_both_hot3d_splits(self) -> None:
        self.assertIn(("hot3d", "test"), DEFAULT_DATASETS)
        self.assertIn(("hot3d", "train"), DEFAULT_DATASETS)
        self.assertIn(("egodex", "test"), DEFAULT_DATASETS)
        self.assertEqual(parse_dataset_specs(None), list(DEFAULT_DATASETS))

    def test_egodex_uses_its_v5_package_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            egodex_root = root / "v5"
            (egodex_root / "egodex" / "test").mkdir(parents=True)
            (egodex_root / "egodex" / "test" / "seq_9.h5").touch()

            cases = sample_cases(
                root / "ego",
                seed=123,
                num_seqs=1,
                hot3d_filter=root / "unused.tsv",
                datasets=[("egodex", "test")],
                egodex_root=egodex_root,
            )

            self.assertEqual(cases, [("egodex", "test", ["9"])])
            self.assertEqual(
                parse_table_dataset_specs(["egodex"]),
                [("egodex", "test", "EgoDex/test")],
            )

    def test_bare_hot3d_keeps_historical_test_default(self) -> None:
        self.assertEqual(parse_dataset_specs(["hot3d"]), [("hot3d", "test")])
        self.assertEqual(
            parse_table_dataset_specs(["hot3d"]),
            [("hot3d", "test", "HOT3D/test")],
        )

    def test_hot3d_train_candidates_use_train_filter_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            train_root = root / "ego" / "hot3d" / "train"
            train_root.mkdir(parents=True)
            (train_root / "seq_3.h5").touch()
            (train_root / "seq_7.h5").touch()
            filter_path = root / "hot3d.tsv"
            filter_path.write_text(
                "clip-a\ttest\t2\tperson-a\n"
                "clip-b\ttrain\t7\tperson-b\n"
                "clip-c\ttrain\t3\tperson-c\n"
                "clip-d\ttrain\t11\tperson-d\n",
                encoding="utf-8",
            )

            seqs = candidate_seqs_for_dataset(root / "ego", "hot3d", "train", filter_path)

            self.assertEqual(seqs, [3, 7])

    def test_hot3d_filter_can_be_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            test_root = root / "ego" / "hot3d" / "test"
            test_root.mkdir(parents=True)
            for seq in (3, 7, 11):
                (test_root / f"seq_{seq}.h5").touch()

            seqs = candidate_seqs_for_dataset(
                root / "ego",
                "hot3d",
                "test",
                root / "missing-filter.tsv",
                skip_hot3d_filter=True,
            )

            self.assertEqual(seqs, [3, 7, 11])

    def test_subset_sampling_only_checks_selected_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            hot3d_root = root / "packages" / "hot3d"
            for split, seqs in (("test", (2, 5)), ("train", (3, 7))):
                split_root = hot3d_root / split
                split_root.mkdir(parents=True)
                for seq in seqs:
                    (split_root / f"seq_{seq}.h5").touch()

            filter_path = root / "hot3d.tsv"
            filter_path.write_text(
                "clip-a\ttest\t2\tperson-a\n"
                "clip-b\ttest\t5\tperson-b\n"
                "clip-c\ttrain\t3\tperson-c\n"
                "clip-d\ttrain\t7\tperson-d\n",
                encoding="utf-8",
            )

            cases = sample_cases(
                root / "packages",
                seed=123,
                num_seqs=1,
                hot3d_filter=filter_path,
                datasets=[("hot3d", "test"), ("hot3d", "train")],
            )

            self.assertEqual([(dataset, split) for dataset, split, _ in cases], [
                ("hot3d", "test"),
                ("hot3d", "train"),
            ])
            self.assertTrue(all(len(seqs) == 1 for _, _, seqs in cases))

    def test_hot3d_root_overrides_ego_root_only_for_hot3d(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ego_root = root / "ego"
            hot3d_root = root / "hot3d_v4"
            (hot3d_root / "hot3d" / "test").mkdir(parents=True)
            (hot3d_root / "hot3d" / "test" / "seq_2.h5").touch()
            filter_path = root / "hot3d.tsv"
            filter_path.write_text("clip-a\ttest\t2\tperson-a\n", encoding="utf-8")

            cases = sample_cases(
                ego_root,
                seed=123,
                num_seqs=1,
                hot3d_filter=filter_path,
                datasets=[("hot3d", "test")],
                hot3d_root=hot3d_root,
            )

            self.assertEqual(cases, [("hot3d", "test", ["2"])])

    def test_train_uses_split_specific_generic_baselines(self) -> None:
        reports = Path("/tmp/reports")
        train_paths = baseline_paths_for_dataset(reports, "baseline", "hot3d", "train")
        test_paths = baseline_paths_for_dataset(reports, "baseline", "hot3d", "test")

        self.assertEqual(
            train_paths,
            (
                reports / "baseline_hot3d_train_hawor_image_baseline.json",
                reports / "baseline_hot3d_train_wilor_image_baseline.json",
            ),
        )
        self.assertNotEqual(train_paths, test_paths)

    def test_hot3d_test_prefers_current_generic_baselines_when_both_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            reports = Path(tmp_dir)
            expected = (
                reports / "current_hot3d_test_hawor_image_baseline.json",
                reports / "current_hot3d_test_wilor_image_baseline.json",
            )
            for path in expected:
                path.touch()

            self.assertEqual(
                baseline_paths_for_dataset(reports, "current", "hot3d", "test"),
                expected,
            )

    def test_hot3d_test_never_silently_falls_back_to_legacy_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            reports = Path(tmp_dir)
            (reports / "wilor_hot3d_existing_ours_all12_vs_hawor.json").touch()
            (reports / "wilor_hot3d_existing_ours_all12_both.json").touch()

            self.assertEqual(
                baseline_paths_for_dataset(reports, "v4", "hot3d", "test"),
                (
                    reports / "v4_hot3d_test_hawor_image_baseline.json",
                    reports / "v4_hot3d_test_wilor_image_baseline.json",
                ),
            )

    def test_all_methods_builds_isolated_wilor_command_for_the_same_eval_root(self) -> None:
        command = image_baseline_command(
            baseline="wilor",
            dataset="hot3d",
            split="test",
            eval_root=Path("/work/eval_out/hot3d/test/auto_tag"),
            out_json=Path("/work/reports/auto_tag_hot3d_test_wilor_image_baseline.json"),
            device="cuda",
            h5_root=Path("/data/ego_img"),
            image_root=Path("/"),
            bbox_h5_root=Path("/data/bbox_v3"),
            conda_envs_root=Path("/envs"),
            manotorch_site_packages=Path("/envs/genmo/lib/python3.10/site-packages"),
            wilor_batch_size=16,
            fps=25.0,
            eval_world=False,
            reuse_existing=True,
        )

        self.assertEqual(command[:2], ["env", "-i"])
        self.assertIn("/envs/wilor/bin/python", command)
        self.assertIn("/work/eval_out/hot3d/test/auto_tag", command)
        self.assertIn("/work/reports/auto_tag_hot3d_test_wilor_image_baseline.json", command)
        self.assertIn("--bbox-h5-root", command)
        self.assertIn("--manotorch-site-packages", command)
        self.assertIn("--reuse-existing", command)
        self.assertEqual(command[command.index("--fps") + 1], "25.0")
        self.assertEqual(command[command.index("--batch-size") + 1], "16")

    def test_hawor_non_hot3d_command_does_not_receive_bbox_or_wilor_options(self) -> None:
        command = image_baseline_command(
            baseline="hawor",
            dataset="taco",
            split="test",
            eval_root=Path("/work/eval_out/taco/test/auto_tag"),
            out_json=Path("/work/reports/auto_tag_taco_test_hawor_image_baseline.json"),
            device="cuda",
            h5_root=Path("/data/ego_img"),
            image_root=Path("/"),
            bbox_h5_root=Path("/data/bbox_v3"),
            conda_envs_root=Path("/envs"),
            manotorch_site_packages=Path("/envs/genmo/lib/python3.10/site-packages"),
            wilor_batch_size=32,
            fps=None,
            eval_world=False,
            reuse_existing=False,
        )

        self.assertIn("/envs/hawor/bin/python", command)
        self.assertNotIn("--bbox-h5-root", command)
        self.assertNotIn("--manotorch-site-packages", command)
        self.assertNotIn("--reuse-existing", command)

    def test_egodex_image_command_uses_v5_h5_and_raw_video_roots(self) -> None:
        command = image_baseline_command(
            baseline="hawor",
            dataset="egodex",
            split="test",
            eval_root=Path("/work/eval_out/egodex/test/auto_tag"),
            out_json=Path("/work/reports/auto_tag_egodex_test_hawor_image_baseline.json"),
            device="cuda",
            h5_root=Path("/data/mano_hand_transl_v5"),
            image_root=Path("/data/egodex/test"),
            bbox_h5_root=Path("/data/bbox_v3"),
            conda_envs_root=Path("/envs"),
            manotorch_site_packages=Path("/envs/genmo/lib/python3.10/site-packages"),
            wilor_batch_size=32,
            fps=None,
            eval_world=False,
            reuse_existing=False,
        )

        self.assertEqual(command[command.index("--h5-root") + 1], "/data/mano_hand_transl_v5")
        self.assertEqual(command[command.index("--image-root") + 1], "/data/egodex/test")
        self.assertNotIn("--bbox-h5-root", command)

    def test_all_methods_can_resume_matching_core_reports_without_a_manual_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            reports = root / "reports"
            reports.mkdir()
            eval_out = root / "eval_out"
            for seq in ("3", "7"):
                (eval_out / "hot3d" / "train" / "auto_tag" / f"seq_{seq}").mkdir(parents=True)
            metric_keys = [
                "cam_rte_percent",
                "cam_accel_error_mps2",
                "pa_joint_auc_0_50",
            ]
            for kind in ("ours", "hamer"):
                (reports / f"auto_tag_hot3d_train_{kind}.json").write_text(
                    json.dumps({"seqs": ["3", "7"], "metric_keys": metric_keys}),
                    encoding="utf-8",
                )

            ready, reason = core_reports_ready(
                reports_dir=reports,
                report_prefix="auto_tag",
                run_tag="auto_tag",
                cases=[("hot3d", "train", ["3", "7"])],
                include_hamer=True,
                eval_out_dir=eval_out,
            )

            self.assertTrue(ready, reason)
            stale_path = reports / "auto_tag_hot3d_train_hamer.json"
            stale_path.write_text(json.dumps({"seqs": ["3", "7"], "metric_keys": []}), encoding="utf-8")
            ready, reason = core_reports_ready(
                reports_dir=reports,
                report_prefix="auto_tag",
                run_tag="auto_tag",
                cases=[("hot3d", "train", ["3", "7"])],
                include_hamer=True,
                eval_out_dir=eval_out,
            )
            self.assertFalse(ready)
            self.assertIn("stale metric schema", reason or "")

    def test_core_reports_do_not_reuse_a_v3_hot3d_materialization_for_v4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            reports = root / "reports"
            reports.mkdir()
            eval_out = root / "eval_out"
            seq_dir = eval_out / "hot3d" / "test" / "run" / "seq_46"
            seq_dir.mkdir(parents=True)
            metric_keys = sorted(
                {"cam_rte_percent", "cam_accel_error_mps2", "pa_joint_auc_0_50"}
            )
            for kind in ("ours", "hamer"):
                (reports / f"run_hot3d_test_{kind}.json").write_text(
                    json.dumps({"seqs": ["46"], "metric_keys": metric_keys}),
                    encoding="utf-8",
                )
            v4_root = root / "mano_hand_transl_v5_hamer_v4"
            expected_h5 = v4_root / "hot3d" / "test" / "seq_46.h5"
            (seq_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "h5_path": str(
                            root
                            / "mano_hand_transl_v5_hamer_v3"
                            / "hot3d"
                            / "test"
                            / "seq_46.h5"
                        )
                    }
                ),
                encoding="utf-8",
            )

            ready, reason = core_reports_ready(
                reports_dir=reports,
                report_prefix="run",
                run_tag="run",
                cases=[("hot3d", "test", ["46"])],
                include_hamer=True,
                eval_out_dir=eval_out,
                hot3d_root=v4_root,
            )

            self.assertFalse(ready)
            self.assertIn("HOT3D source mismatch", reason or "")
            (seq_dir / "manifest.json").write_text(
                json.dumps({"h5_path": str(expected_h5)}),
                encoding="utf-8",
            )
            ready, reason = core_reports_ready(
                reports_dir=reports,
                report_prefix="run",
                run_tag="run",
                cases=[("hot3d", "test", ["46"])],
                include_hamer=True,
                eval_out_dir=eval_out,
                hot3d_root=v4_root,
            )
            self.assertTrue(ready, reason)

    def test_image_baseline_cache_requires_the_exact_v4_bbox_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            image_h5 = root / "ego_img" / "hot3d" / "test" / "seq_46.h5"
            v3_bbox = root / "mano_hand_transl_v5_hamer_v3" / "hot3d" / "test" / "seq_46.h5"
            v4_bbox = root / "mano_hand_transl_v5_hamer_v4" / "hot3d" / "test" / "seq_46.h5"
            cached = {
                "sample_path": str(image_h5),
                "bbox_sample_path": str(v3_bbox),
            }

            self.assertFalse(cache_sources_match(cached, image_h5, v4_bbox))
            cached["bbox_sample_path"] = str(v4_bbox)
            self.assertTrue(cache_sources_match(cached, image_h5, v4_bbox))

    def test_unified_table_readiness_requires_matching_hamer_seqs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            reports = Path(tmp_dir)
            paths = [
                reports / "run_hot3d_train_ours.json",
                reports / "run_hot3d_train_hamer.json",
                reports / "run_hot3d_train_hawor_image_baseline.json",
                reports / "run_hot3d_train_wilor_image_baseline.json",
            ]
            for path in (paths[0], paths[2], paths[3]):
                path.write_text(json.dumps({"seqs": ["3", "7"], "aggregate": {}}), encoding="utf-8")

            ready, reason = baseline_table_ready(
                reports_dir=reports,
                report_prefix="run",
                baseline_prefix="run",
                cases=[("hot3d", "train", ["3", "7"])],
                require_ours_json=True,
                include_hamer=True,
            )

            self.assertFalse(ready)
            self.assertIn("missing HaMeR report", reason or "")
            paths[1].write_text(json.dumps({"seqs": ["3", "7"], "aggregate": {}}), encoding="utf-8")
            ready, reason = baseline_table_ready(
                reports_dir=reports,
                report_prefix="run",
                baseline_prefix="run",
                cases=[("hot3d", "train", ["3", "7"])],
                require_ours_json=True,
                include_hamer=True,
            )
            self.assertTrue(ready, reason)
            paths[1].write_text(json.dumps({"seqs": ["3", "8"], "aggregate": {}}), encoding="utf-8")
            ready, reason = baseline_table_ready(
                reports_dir=reports,
                report_prefix="run",
                baseline_prefix="run",
                cases=[("hot3d", "train", ["3", "7"])],
                require_ours_json=True,
                include_hamer=True,
            )
            self.assertFalse(ready)
            self.assertIn("hamer=['3', '8']", reason or "")

    def test_table_readiness_rejects_a_v3_hot3d_baseline_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            reports = Path(tmp_dir)
            v3_root = reports / "mano_hand_transl_v5_hamer_v3"
            v4_root = reports / "mano_hand_transl_v5_hamer_v4"
            for baseline in ("hawor", "wilor"):
                (reports / f"run_hot3d_test_{baseline}_image_baseline.json").write_text(
                    json.dumps({"seqs": ["46"], "bbox_h5_root": str(v3_root)}),
                    encoding="utf-8",
                )

            ready, reason = baseline_table_ready(
                reports_dir=reports,
                report_prefix="run",
                baseline_prefix="run",
                cases=[("hot3d", "test", ["46"])],
                require_ours_json=False,
                hot3d_bbox_h5_root=v4_root,
            )

            self.assertFalse(ready)
            self.assertIn("bbox-root mismatch", reason or "")

    def test_table_collects_four_methods_and_hamer_translation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            reports = Path(tmp_dir)
            aggregates = {
                "ours": {"cam_rte_percent": 10.0, "mpjpe_abs_mm": 4.0, "valid_hand_frames": 2},
                "hamer": {"cam_rte_percent": 20.0, "mpjpe_abs_mm": 3.0, "valid_hand_frames": 2},
                "hawor_image_baseline": {
                    "cam_rte_percent": 30.0,
                    "mpjpe_abs_mm": 2.0,
                    "valid_hand_frames": 2,
                },
                "wilor_image_baseline": {
                    "cam_rte_percent": 40.0,
                    "mpjpe_abs_mm": 1.0,
                    "valid_hand_frames": 2,
                },
            }
            for suffix, aggregate in aggregates.items():
                path = reports / f"run_hot3d_train_{suffix}.json"
                path.write_text(
                    json.dumps(
                        {
                            "world_alignment_schema": "per_hand_first_two_valid_w_wa_sim3_c0_v2",
                            "seqs": ["3", "7"],
                            "aggregate": aggregate,
                        }
                    ),
                    encoding="utf-8",
                )

            rows = collect_rows(
                argparse.Namespace(
                    reports_dir=reports,
                    ours_prefix="run",
                    hamer_prefix="run",
                    baseline_prefix="run",
                    dataset_specs=["hot3d:train"],
                    hot3d_hawor_json="legacy_hawor.json",
                    hot3d_wilor_json="legacy_wilor.json",
                    allow_seq_mismatch=False,
                )
            )["HOT3D/train"]

            self.assertEqual([row["method"] for row in rows], ["Ours", "HaMeR", "HaWoR", "WiLoR"])
            self.assertEqual(
                [row["cam_rte_percent"] for row in rows],
                [10.0, 20.0, 30.0, 40.0],
            )
            self.assertEqual(
                metric_ranks(rows, "mpjpe_abs_mm"),
                {"WiLoR": 1, "HaWoR": 2, "HaMeR": 3, "Ours": 4},
            )

            three_method_args = argparse.Namespace(
                reports_dir=reports,
                ours_prefix="run",
                hamer_prefix=None,
                baseline_prefix="run",
                dataset_specs=["hot3d:train"],
                hot3d_hawor_json="legacy_hawor.json",
                hot3d_wilor_json="legacy_wilor.json",
                allow_seq_mismatch=False,
            )
            three_method_rows = collect_rows(three_method_args)["HOT3D/train"]
            self.assertEqual([row["method"] for row in three_method_rows], ["Ours", "HaWoR", "WiLoR"])

    def test_baseline_superset_is_reaggregated_on_requested_seqs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "baseline.json"
            path.write_text(
                json.dumps(
                    {
                        "world_alignment_schema": "per_hand_first_two_valid_w_wa_sim3_c0_v2",
                        "seqs": ["1", "2", "3"],
                        "aggregate": {"mpjpe_abs_mm": 999.0, "valid_hand_frames": 6},
                        "per_seq": [
                            {"seq": "1", "mpjpe_abs_mm": 10.0, "valid_hand_frames": 1},
                            {"seq": "2", "mpjpe_abs_mm": 999.0, "valid_hand_frames": 3},
                            {"seq": "3", "mpjpe_abs_mm": 30.0, "valid_hand_frames": 2},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            aggregate, seqs = aggregate_from_report(path, "aggregate", selected_seqs=["1", "3"])

            self.assertEqual(seqs, ["1", "3"])
            self.assertEqual(aggregate["valid_hand_frames"], 3)
            self.assertEqual(aggregate["mpjpe_abs_mm"], 70.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
