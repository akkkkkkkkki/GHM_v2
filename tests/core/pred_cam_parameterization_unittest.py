from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from model.hand_denoiser import HandDenoiser
from model.hand_pipeline import _get_safe_pred_cam
from model.pred_cam_checkpoint import (
    build_pred_cam_metadata,
    direct_pred_cam_output_biases,
    validate_pred_cam_checkpoint,
)


class PredCamParameterizationTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.stats_path = Path(self.tempdir.name) / "pred_cam_stats.json"
        self.mean = [2.0, 0.1, -0.2, 3.0, 0.3, -0.4]
        self.std = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        self.stats_path.write_text(
            json.dumps({"global": {"mean": self.mean, "std": self.std}}),
            encoding="utf-8",
        )
        self.run_dir = Path(self.tempdir.name) / "run"
        self.checkpoint_path = self.run_dir / "checkpoints" / "legacy.ckpt"
        self.checkpoint_path.parent.mkdir(parents=True)
        (self.run_dir / "resolved_config.yaml").write_text(
            "model:\n"
            "  pipeline:\n"
            "    model_cfg:\n"
            "      denoiser:\n"
            f"        pred_cam_stats_path: {self.stats_path}\n"
            "        pred_cam_stats_key: global\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def _model(self, mode: str) -> HandDenoiser:
        return HandDenoiser(
            latent_dim=8,
            num_layers=0,
            num_heads=1,
            max_len=4,
            scene_token_dim=8,
            encoded_text_dim=8,
            imgseq_dim=8,
            pred_cam_parameterization=mode,
            pred_cam_stats_path=(
                str(self.stats_path) if mode == "stats_affine" else None
            ),
            pred_cam_direct_init_s=10.0,
        )

    def test_stats_affine_keeps_legacy_state_and_values(self):
        stats_model = self._model("stats_affine")
        direct_model = self._model("direct")

        self.assertEqual(set(stats_model.state_dict()), set(direct_model.state_dict()))
        torch.testing.assert_close(
            stats_model.pred_cam_mean,
            torch.tensor(self.mean, dtype=torch.float32),
        )
        torch.testing.assert_close(
            stats_model.pred_cam_std,
            torch.tensor(self.std, dtype=torch.float32),
        )

    def test_direct_head_starts_at_physical_camera_bias(self):
        model = self._model("direct")
        self.assertEqual(direct_pred_cam_output_biases(model), [model.pred_cam_head.fc2.bias])
        self.assertTrue(torch.count_nonzero(model.pred_cam_head.fc2.weight) == 0)
        expected = torch.tensor([10.0, 0.0, 0.0, 10.0, 0.0, 0.0])
        torch.testing.assert_close(model.pred_cam_head.fc2.bias, expected)
        output = model.pred_cam_head(torch.randn(2, 3, 16))
        torch.testing.assert_close(output, expected.expand_as(output))

    def test_direct_rejects_stats_file(self):
        with self.assertRaisesRegex(ValueError, "requires pred_cam_stats_path=null"):
            HandDenoiser(
                latent_dim=8,
                num_layers=0,
                num_heads=1,
                pred_cam_parameterization="direct",
                pred_cam_stats_path=str(self.stats_path),
            )

    def test_safe_geometry_copy_does_not_replace_raw_supervision(self):
        raw = torch.tensor([[[[-2.0, 0.2, -0.3]]]], requires_grad=True)
        safe = _get_safe_pred_cam(raw)
        self.assertEqual(float(safe[..., 0].item()), 0.5)
        self.assertEqual(float(raw[..., 0].item()), -2.0)
        target = torch.tensor([[[[4.0, 0.2, -0.3]]]])
        loss = torch.nn.functional.mse_loss(raw, target)
        loss.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertNotEqual(float(raw.grad[..., 0].item()), 0.0)

    def test_checkpoint_modes_are_strict(self):
        stats_model = self._model("stats_affine")
        direct_model = self._model("direct")

        # Missing metadata is an old stats checkpoint, never a direct checkpoint.
        validate_pred_cam_checkpoint(
            stats_model,
            {"state_dict": {}},
            checkpoint_path=self.checkpoint_path,
        )
        with self.assertRaisesRegex(RuntimeError, "cannot be loaded as direct"):
            validate_pred_cam_checkpoint(direct_model, {"state_dict": {}})

        stats_checkpoint = {
            "genhand_meta": {"pred_cam": build_pred_cam_metadata(stats_model)}
        }
        direct_checkpoint = {
            "genhand_meta": {"pred_cam": build_pred_cam_metadata(direct_model)}
        }
        validate_pred_cam_checkpoint(stats_model, stats_checkpoint)
        validate_pred_cam_checkpoint(direct_model, direct_checkpoint)
        with self.assertRaisesRegex(RuntimeError, "parameterization mismatch"):
            validate_pred_cam_checkpoint(stats_model, direct_checkpoint)
        with self.assertRaisesRegex(RuntimeError, "parameterization mismatch"):
            validate_pred_cam_checkpoint(direct_model, stats_checkpoint)

    def test_checkpoint_detects_changed_stats(self):
        model = self._model("stats_affine")
        checkpoint = {
            "genhand_meta": {"pred_cam": build_pred_cam_metadata(model)}
        }
        self.stats_path.write_text(
            json.dumps({"global": {"mean": [0.0] * 6, "std": [1.0] * 6}}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RuntimeError, "stats file mismatch"):
            validate_pred_cam_checkpoint(model, checkpoint)


if __name__ == "__main__":
    unittest.main()
