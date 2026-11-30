from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from script.render_reconstruction_direct_vs_c0 import (
    C0_LABEL,
    DIRECT_LABEL,
    build_inference_command,
    build_render_command,
    checkpoint_motion_representation,
    compose_comparison,
    detect_prediction_motion_representation,
    main,
    validate_prediction_motion_representation,
)


def make_args(root: Path) -> argparse.Namespace:
    return argparse.Namespace(
        python="python",
        ckpt_path=root / "model.ckpt",
        h5_path=root / "seq_0.h5",
        out_dir=root / "out",
        data_dir=None,
        device="cuda",
        render_device="cuda",
        config_name="config",
        exp=None,
        seed=1234,
        reconstruction_inference_mode="regression",
        visual_sidecar_root=root / "sidecars",
        rgb_root=root / "rgb",
        fps=30.0,
        render_scale=0.5,
        panel_height=540,
        motion_representation="auto",
        show_gt=True,
        c0_anchor_source="pred",
        reuse_inference=False,
        reuse_renders=False,
        skip_renders=False,
        dry_run=False,
    )


class ReconstructionDirectVsC0Test(unittest.TestCase):
    @mock.patch("script.render_reconstruction_direct_vs_c0.run_command")
    @mock.patch("script.render_reconstruction_direct_vs_c0.parse_args")
    def test_skip_renders_runs_inference_only(
        self,
        parse_args_mock: mock.Mock,
        run_command_mock: mock.Mock,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = make_args(root)
            args.ckpt_path.touch()
            args.h5_path.touch()
            args.skip_renders = True
            args.dry_run = True
            parse_args_mock.return_value = args

            main()

            self.assertEqual(run_command_mock.call_count, 1)
            self.assertEqual(run_command_mock.call_args.args[0], "reconstruction")

    def test_checkpoint_config_resolves_new_absolute_translation_representation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            checkpoint = run_dir / "checkpoints" / "epoch29.ckpt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            (run_dir / "resolved_config.yaml").write_text(
                "model:\n"
                "  pipeline:\n"
                "    endecoder:\n"
                "      encode_type: cam0_prev_go_abs_transl\n",
                encoding="utf-8",
            )
            representation, config_path = checkpoint_motion_representation(checkpoint)
            self.assertEqual(representation, "cam0_prev_go_abs_transl")
            self.assertEqual(config_path, run_dir / "resolved_config.yaml")

    def test_prediction_keys_distinguish_absolute_translation_from_local_delta(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            torch.save(
                {
                    "decode_dict": {
                        "delta_global_orient_prev": torch.zeros(2, 2, 3),
                        "global_orient_c0": torch.zeros(2, 2, 3),
                        "transl_c0": torch.zeros(2, 2, 3),
                    }
                },
                data_dir / "predict_output.pt",
            )
            self.assertEqual(
                detect_prediction_motion_representation(data_dir),
                "cam0_prev_go_abs_transl",
            )
            with self.assertRaisesRegex(ValueError, "produced a"):
                validate_prediction_motion_representation(
                    data_dir,
                    "cam0_prev_local_delta",
                )

    def test_prediction_keys_detect_absolute_go_and_translation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            torch.save(
                {
                    "decode_dict": {
                        "global_orient_c0": torch.zeros(2, 2, 3),
                        "transl_c0": torch.zeros(2, 2, 3),
                    }
                },
                data_dir / "predict_output.pt",
            )
            self.assertEqual(
                detect_prediction_motion_representation(data_dir),
                "cam0_abs_go_abs_transl",
            )

    def test_inference_is_reconstruction_and_uses_one_output_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = make_args(root)
            data_dir = root / "out" / ".work" / "reconstruction"
            command = build_inference_command(args, data_dir)
            self.assertIn("reconstruction", command)
            self.assertEqual(command[command.index("--out-dir") + 1], str(data_dir))
            self.assertEqual(
                command[command.index("--reconstruction-inference-mode") + 1],
                "regression",
            )
            self.assertIn(str(args.visual_sidecar_root), command)

    def test_component_renders_share_cache_and_only_c0_uses_pred_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = make_args(root)
            data_dir = root / "cache"
            direct = build_render_command(args, data_dir, root / "direct", "incam")
            rollout = build_render_command(
                args,
                data_dir,
                root / "rollout",
                "world_raw",
            )
            self.assertEqual(
                direct[direct.index("--data-dir") + 1],
                rollout[rollout.index("--data-dir") + 1],
            )
            self.assertEqual(
                direct[direct.index("--geometry-source") + 1],
                "incam",
            )
            self.assertEqual(
                rollout[rollout.index("--geometry-source") + 1],
                "world_raw",
            )
            self.assertNotIn("--c0-anchor-source", direct)
            self.assertEqual(
                rollout[rollout.index("--c0-anchor-source") + 1],
                "pred",
            )

    @mock.patch(
        "script.render_reconstruction_direct_vs_c0.compose_side_by_side"
    )
    @mock.patch("script.render_reconstruction_direct_vs_c0._video_timing")
    def test_comparison_preserves_exact_alignment(
        self,
        timing_mock: mock.Mock,
        compose_mock: mock.Mock,
    ) -> None:
        timing_mock.side_effect = [(120, 30.0), (120, 30.0)]
        compose_mock.return_value = {"comparison_frames": 120}
        result = compose_comparison(
            Path("direct.mp4"),
            Path("c0.mp4"),
            Path("comparison.mp4"),
            540,
        )
        self.assertEqual(result["source_frame_count"], 120)
        kwargs = compose_mock.call_args.kwargs
        self.assertEqual(kwargs["target_frames"], 120)
        self.assertEqual(kwargs["timing_mode"], "normalized-progress")
        self.assertEqual(kwargs["genhand_label"], DIRECT_LABEL)
        self.assertEqual(kwargs["latentact_label"], C0_LABEL)

    @mock.patch("script.render_reconstruction_direct_vs_c0._video_timing")
    def test_comparison_rejects_frame_mismatch(self, timing_mock: mock.Mock) -> None:
        timing_mock.side_effect = [(120, 30.0), (119, 30.0)]
        with self.assertRaisesRegex(ValueError, "not frame-aligned"):
            compose_comparison(
                Path("direct.mp4"),
                Path("c0.mp4"),
                Path("comparison.mp4"),
                540,
            )


if __name__ == "__main__":
    unittest.main()
