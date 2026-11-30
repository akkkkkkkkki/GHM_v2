from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from omegaconf import OmegaConf
import torch

from script.eval_metrics.diffusion_steps import (
    attach_prediction_render_faces,
    configure_model_diffusion_steps,
    override_diffusion_steps,
    repair_cached_prediction_render_faces,
    sync_cache_companion_files,
)
from script.eval_metrics.eval_reconstruction_ablation import (
    CandidateCase,
    CheckpointSpec,
    build_candidate_cases,
    checkpoint_metadata,
    format_metric,
    markdown_report,
    metric_summary,
    parse_case,
    prediction_name,
    select_candidate_cases,
    stable_case_seed,
    validate_checkpoint_configs,
    validate_checkpoint_steps,
)


class DiffusionOverrideTest(unittest.TestCase):
    def test_prediction_payload_gets_render_topology(self) -> None:
        left_faces = torch.tensor([[0, 1, 2]])
        right_faces = torch.tensor([[3, 4, 5]])
        model = SimpleNamespace(
            endecoder=SimpleNamespace(
                mano_layer_left=SimpleNamespace(
                    get_mano_closed_faces=lambda: left_faces
                ),
                mano_layer_right=SimpleNamespace(
                    get_mano_closed_faces=lambda: right_faces
                ),
            )
        )

        prediction = attach_prediction_render_faces(model, {"value": 1})

        torch.testing.assert_close(prediction["left_faces"], left_faces)
        torch.testing.assert_close(prediction["right_faces"], right_faces)

    def test_old_diffusion_cache_is_repaired_from_regression_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir = root / "reconstruction"
            out_dir = root / "ddim1"
            source_dir.mkdir()
            out_dir.mkdir()
            torch.save(
                {
                    "left_faces": torch.tensor([[0, 1, 2]]),
                    "right_faces": torch.tensor([[3, 4, 5]]),
                },
                source_dir / "predict_output.pt",
            )
            torch.save({"decode_dict": {"kept": True}}, out_dir / "predict_output.pt")

            repaired = repair_cached_prediction_render_faces(source_dir, out_dir)
            prediction = torch.load(
                out_dir / "predict_output.pt",
                map_location="cpu",
                weights_only=False,
            )

            self.assertTrue(repaired)
            self.assertEqual(prediction["decode_dict"], {"kept": True})
            self.assertIn("left_faces", prediction)
            self.assertIn("right_faces", prediction)

    def test_render_provenance_is_copied_to_diffusion_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir = root / "reconstruction"
            out_dir = root / "ddim1"
            source_dir.mkdir()
            out_dir.mkdir()
            source_info = source_dir / "input_sample.info.json"
            source_info.write_text('{"split": "test"}\n', encoding="utf-8")

            copied = sync_cache_companion_files(source_dir, out_dir)

            destination = out_dir / "input_sample.info.json"
            self.assertEqual(copied, [destination])
            self.assertEqual(destination.read_text(encoding="utf-8"), '{"split": "test"}\n')

    def test_config_override_forces_diffusion_reconstruction(self) -> None:
        cfg = OmegaConf.create(
            {
                "model": {
                    "pipeline": {
                        "model_cfg": {
                            "diffusion": {
                                "test_timestep_respacing": "100",
                            }
                        }
                    },
                    "model_cfg": {
                        "reconstruction_inference_mode": "regression",
                    },
                }
            }
        )

        override_diffusion_steps(cfg, 5)

        self.assertEqual(
            cfg.model.pipeline.model_cfg.diffusion.test_timestep_respacing,
            "5",
        )
        self.assertEqual(
            cfg.model.model_cfg.reconstruction_inference_mode,
            "diffusion",
        )

    def test_instantiated_model_rebuilds_only_test_sampler(self) -> None:
        diffusion_module = SimpleNamespace(
            model_cfg=OmegaConf.create(
                {
                    "diffusion": {
                        "test_timestep_respacing": "100",
                        "noise_schedule": "cosine",
                        "sigma_small": True,
                    }
                }
            ),
            test_diffusion="old",
        )
        model = SimpleNamespace(
            pipeline=SimpleNamespace(diffusion=diffusion_module),
            model_cfg=OmegaConf.create(
                {"reconstruction_inference_mode": "regression"}
            ),
        )

        with mock.patch(
            "model.diffusion_utils.model_util.create_gaussian_diffusion",
            return_value="new",
        ) as create:
            configure_model_diffusion_steps(model, 2)

        self.assertEqual(diffusion_module.test_diffusion, "new")
        self.assertEqual(
            model.model_cfg.reconstruction_inference_mode,
            "diffusion",
        )
        passed_cfg = create.call_args.args[0]
        self.assertEqual(passed_cfg.test_timestep_respacing, "2")
        self.assertFalse(create.call_args.kwargs["training"])


class CaseSelectionTest(unittest.TestCase):
    def candidate(self, dataset: str, split: str, seq: str) -> CandidateCase:
        return CandidateCase(
            dataset=dataset,
            split=split,
            seq=seq,
            source_name=f"{dataset}_{split}",
            source_file=Path(f"/tmp/{dataset}/{split}/seq_{seq}.h5"),
            dataset_object=object(),
            dataset_index=int(seq),
        )

    def test_explicit_cases_preserve_requested_set_and_sort(self) -> None:
        candidates = [
            self.candidate("hot3d", "test", "2"),
            self.candidate("hot3d", "test", "1"),
        ]
        selected = select_candidate_cases(
            candidates,
            [parse_case("hot3d:test:2"), parse_case("hot3d:test:1")],
            all_val=False,
            num_seqs=None,
            sequence_seed=7,
        )
        self.assertEqual([row.seq for row in selected], ["1", "2"])

    def test_seed_is_paired_across_models_and_differs_by_case(self) -> None:
        first = stable_case_seed(1234, "hot3d", "test", "1")
        repeated = stable_case_seed(1234, "hot3d", "test", "1")
        second = stable_case_seed(1234, "hot3d", "test", "2")
        self.assertEqual(first, repeated)
        self.assertNotEqual(first, second)

    def test_all_val_can_be_restricted_to_one_dataset(self) -> None:
        candidates = [
            self.candidate("hot3d", "test", "1"),
            self.candidate("hot3d", "test", "2"),
            self.candidate("main", "test", "3"),
        ]
        selected = select_candidate_cases(
            candidates,
            [],
            all_val=True,
            num_seqs=None,
            sequence_seed=7,
            datasets={"hot3d"},
        )
        self.assertEqual(
            [(row.dataset, row.seq) for row in selected],
            [("hot3d", "1"), ("hot3d", "2")],
        )

    def test_validation_dataset_is_not_built_as_training_source(self) -> None:
        source = SimpleNamespace(
            name="val_recon_hot3d",
            data_dir=Path("/tmp/hot3d/test"),
            max_frames=120,
            text_stripped_prob=None,
            force_no_text=True,
            sliding_window=None,
            external_imgseq_root=None,
            external_imgseq_mode="override",
            external_imgseq_required=True,
            external_scene_root=Path("/tmp/scenes"),
            external_scene_required=True,
            visual_condition=None,
        )
        cfg = OmegaConf.create(
            {"model": {"model_cfg": {"online_hamer": {"run_during_eval": False}}}}
        )
        dataset = SimpleNamespace(files=[Path("/tmp/hot3d/test/seq_1.h5")])
        with mock.patch(
            "script.train_minimal.resolve_val_sources",
            return_value=[source],
        ), mock.patch(
            "script.train_minimal.build_hand_dataset",
            return_value=dataset,
        ) as build:
            candidates = build_candidate_cases(cfg)

        self.assertEqual(len(candidates), 1)
        self.assertFalse(build.call_args.kwargs["is_training_source"])
        self.assertEqual(
            build.call_args.kwargs["external_scene_root"],
            Path("/tmp/scenes"),
        )
        self.assertTrue(build.call_args.kwargs["external_scene_required"])


class ValidationTest(unittest.TestCase):
    def test_step_mismatch_is_rejected(self) -> None:
        rows = [
            {"label": "mixed", "global_step": 10},
            {"label": "reg", "global_step": 11},
        ]
        with self.assertRaisesRegex(ValueError, "global_step mismatch"):
            validate_checkpoint_steps(rows, allow_mismatch=False)

    def test_only_allowed_config_differences_share_hash(self) -> None:
        rows = [
            {"label": "mixed", "comparable_config_hash": "same"},
            {"label": "reg", "comparable_config_hash": "same"},
        ]
        validate_checkpoint_configs(rows, allow_mismatch=False)

        rows[1]["comparable_config_hash"] = "different"
        with self.assertRaisesRegex(ValueError, "resolved configs differ"):
            validate_checkpoint_configs(rows, allow_mismatch=False)

    def test_absent_false_defaults_compare_equal(self) -> None:
        old_config = OmegaConf.create(
            {
                "model": {
                    "model_cfg": {
                        "train_modes": ["regression", "diffusion"],
                        "condition_mask": {},
                    },
                    "pipeline": {"args": {}},
                }
            }
        )
        new_config = OmegaConf.create(
            {
                "model": {
                    "model_cfg": {
                        "train_modes": ["regression"],
                        "condition_mask": {
                            "visual_mask_uses_source_text": False,
                            "f_imgseq_span_mask": {
                                "regression": {
                                    "mask_cliffcam": False,
                                    "mask_wrist": False,
                                },
                                "diffusion": {
                                    "mask_cliffcam": False,
                                    "mask_wrist": False,
                                },
                            },
                        },
                    },
                    "pipeline": {
                        "args": {"cfg_strict_text_uncond": False}
                    },
                }
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoints = []
            for label, config in (("old", old_config), ("new", new_config)):
                config_path = Path(temp_dir) / label / "resolved_config.yaml"
                checkpoint_path = (
                    config_path.parent / "checkpoints" / "epoch.ckpt"
                )
                checkpoint_path.parent.mkdir(parents=True)
                OmegaConf.save(config, config_path)
                torch.save({"global_step": 10, "epoch": 1}, checkpoint_path)
                checkpoints.append(
                    checkpoint_metadata(
                        CheckpointSpec(label=label, path=checkpoint_path)
                    )
                )
            self.assertEqual(
                checkpoints[0]["comparable_config_hash"],
                checkpoints[1]["comparable_config_hash"],
            )


class ReportTest(unittest.TestCase):
    def evaluation(
        self,
        *,
        label: str,
        method: str,
        steps: int | None,
        value: float,
        protocol: str = "detected",
    ) -> dict:
        metrics = {
            key: metric_summary([value])
            for _, key in (
                ("MPJPE abs", "mpjpe_abs_mm"),
                ("MPJPE root", "mpjpe_root_relative_mm"),
                ("PA-MPJPE", "pa_mpjpe_mm"),
                ("MPVPE abs", "mpvpe_abs_mm"),
                ("MPVPE root", "mpvpe_root_relative_mm"),
                ("Pred transl", "pred_transl_l2_mm"),
                ("Cam RTE (%)", "cam_rte_percent"),
                ("Accel", "cam_accel_error_mps2"),
                ("PA-AUC", "pa_joint_auc_0_50"),
            )
        }
        return {
            "dataset": "hot3d",
            "split": "test",
            "checkpoint_label": label,
            "method": method,
            "diffusion_steps": steps,
            "protocol": protocol,
            "valid_hand_frames": 10,
            "metrics": metrics,
            "timing": {
                "seconds_per_sequence": metric_summary([0.1]),
            },
            "seqs": ["1"],
        }

    def test_markdown_keeps_regression_and_ddim_one_separate(self) -> None:
        payload = {
            "tag": "test",
            "protocol_exp": "protocol",
            "protocol_hash": "hash",
            "diffusion_steps": [1],
            "diffusion_seeds": [1234],
            "coverage": {
                "gt_evaluable_hand_frames": 12,
                "detected_hand_frames": 10,
                "missed_hand_frames": 2,
                "detector_coverage": 10 / 12,
            },
            "checkpoints": [
                {
                    "label": "mixed",
                    "global_step": 10,
                    "epoch": 1,
                    "checkpoint": {"path": "/tmp/mixed.ckpt"},
                }
            ],
            "evaluations": [
                self.evaluation(
                    label="mixed",
                    method="regression",
                    steps=None,
                    value=10.0,
                ),
                self.evaluation(
                    label="mixed",
                    method="diffusion",
                    steps=1,
                    value=20.0,
                ),
            ],
            "summary_json": "/tmp/summary.json",
            "manifest_json": "/tmp/manifest.json",
        }

        markdown = markdown_report(payload, baseline_label="mixed")

        self.assertIn("DDIM-1 is one-step diffusion", markdown)
        self.assertIn("| mixed | 10.00 | 20.00 |", markdown)
        self.assertIn("| Detected | mixed | regression |", markdown)
        self.assertIn("| Detected | mixed | DDIM-1 |", markdown)
        self.assertIn("Missed-only (OracleBBox)", markdown)
        self.assertIn("83.33%", markdown)

    def test_metric_summary_uses_sample_standard_deviation(self) -> None:
        summary = metric_summary([1.0, 3.0])
        self.assertAlmostEqual(summary["mean"], 2.0)
        self.assertAlmostEqual(summary["std"], 2**0.5)
        self.assertEqual(format_metric(summary), "2.00 ± 1.41")

    def test_prediction_names_are_unambiguous(self) -> None:
        self.assertEqual(
            prediction_name("mixed", "regression"),
            "mixed__regression",
        )
        self.assertEqual(
            prediction_name(
                "mixed",
                "diffusion",
                steps=1,
                base_seed=1234,
            ),
            "mixed__ddim_1__seed1234",
        )


if __name__ == "__main__":
    unittest.main()
