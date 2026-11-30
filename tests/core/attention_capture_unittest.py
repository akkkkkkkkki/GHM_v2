from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.network.attention_capture import AttentionRecorder  # noqa: E402
from model.network.cfg_sampler import ClassifierFreeSampleModel  # noqa: E402
from model.network.encoder_rope import RoPEAttention  # noqa: E402
from model.hand_denoiser import HandDenoiser  # noqa: E402
from script.visualize_generation_attention import (  # noqa: E402
    normalize_heatmap,
    save_overlay,
    save_scene_grid,
    save_text_heatmap,
    save_token_bar,
    split_captured_attention,
)


class AttentionCaptureTest(unittest.TestCase):
    def test_rope_capture_is_reduced_and_output_neutral(self) -> None:
        torch.manual_seed(7)
        attention = RoPEAttention(
            embed_dim=16,
            num_heads=2,
            dropout=0.0,
            attn_chunk_size=2,
        ).eval()
        query = torch.randn(1, 3, 16)
        context = torch.randn(1, 5, 16)
        padding_mask = torch.tensor([[False, False, False, False, True]])

        recorder = AttentionRecorder(
            target_branch="conditional",
            target_timestep=0.0,
        )
        recorder.set_context(
            branch="conditional",
            timesteps=torch.tensor([0]),
        )
        attention.set_attention_recorder(recorder, name="scene.layer_0")
        captured_output = attention(
            query,
            context=context,
            key_padding_mask=padding_mask,
        )

        record = recorder.records["scene.layer_0"]
        captured = record["attention"]
        self.assertEqual(tuple(captured.shape), (1, 3, 5))
        torch.testing.assert_close(
            captured.sum(dim=-1),
            torch.ones(1, 3),
            atol=1e-6,
            rtol=0.0,
        )
        torch.testing.assert_close(
            captured[..., -1],
            torch.zeros(1, 3),
            atol=1e-7,
            rtol=0.0,
        )

        attention.set_attention_recorder(None)
        plain_output = attention(
            query,
            context=context,
            key_padding_mask=padding_mask,
        )
        torch.testing.assert_close(captured_output, plain_output)

    def test_rope_window_mask_zeroes_fully_masked_queries(self) -> None:
        torch.manual_seed(11)
        attention = RoPEAttention(
            embed_dim=16,
            num_heads=2,
            dropout=0.0,
            attn_chunk_size=2,
        ).eval()
        query = torch.randn(1, 3, 16)
        context = torch.randn(1, 4, 16)
        # True means blocked. Only the middle motion frame may see text.
        window_mask = torch.tensor(
            [[[True, True, True, True],
              [False, False, False, False],
              [True, True, True, True]]]
        )

        recorder = AttentionRecorder(target_timestep=0.0)
        recorder.set_context(branch="conditional", timesteps=torch.tensor([0]))
        attention.set_attention_recorder(recorder, name="text.layer_0")
        output = attention(query, context=context, attn_mask=window_mask)

        self.assertTrue(torch.isfinite(output).all())
        torch.testing.assert_close(output[:, 0], torch.zeros_like(output[:, 0]))
        torch.testing.assert_close(output[:, 2], torch.zeros_like(output[:, 2]))
        captured = recorder.records["text.layer_0"]["attention"]
        torch.testing.assert_close(captured[:, 0], torch.zeros_like(captured[:, 0]))
        torch.testing.assert_close(captured[:, 2], torch.zeros_like(captured[:, 2]))
        torch.testing.assert_close(
            captured[:, 1].sum(dim=-1),
            torch.ones(1),
            atol=1e-6,
            rtol=0.0,
        )

    def test_recorder_filters_branch_and_timestep(self) -> None:
        recorder = AttentionRecorder(
            target_branch="conditional",
            target_timestep=0.0,
        )
        recorder.set_context(branch="unconditional", timesteps=torch.tensor([0]))
        self.assertFalse(recorder.should_capture("text.layer_0"))
        recorder.set_context(branch="conditional", timesteps=torch.tensor([500]))
        self.assertFalse(recorder.should_capture("text.layer_0"))
        recorder.set_context(branch="conditional", timesteps=torch.tensor([0]))
        self.assertTrue(recorder.should_capture("text.layer_0"))

    def test_cfg_marks_conditional_then_unconditional(self) -> None:
        class DummyModel:
            def __init__(self) -> None:
                self.branch = None
                self.seen = []

            def set_attention_branch(self, branch: str) -> None:
                self.branch = branch

            def __call__(self, x, timesteps, y=None, **kwargs):
                self.seen.append(self.branch)
                return {"sample": x + 1}

        model = DummyModel()
        wrapper = ClassifierFreeSampleModel(model)
        x = torch.zeros(1, 2, 3)
        y = {
            "encoded_text": torch.ones(1, 4, 8),
            "f_uncond": torch.zeros(1, 2, 6),
            "scale": 2.0,
        }
        wrapper(x, torch.tensor([0]), y=y)
        self.assertEqual(model.seen, ["conditional", "unconditional"])
        self.assertEqual(model.branch, "conditional")

    def test_joint_attention_is_split_text_then_scene(self) -> None:
        recorder = AttentionRecorder()
        recorder.set_context(branch="conditional", timesteps=torch.tensor([0]))
        joint = torch.arange(14, dtype=torch.float32).reshape(1, 2, 7)
        recorder.record("context.layer_0", joint)
        denoiser = SimpleNamespace(context_ca_strategy="joint")

        text, _, scene, _, diagnostics = split_captured_attention(
            denoiser,
            recorder,
            text_context_count=3,
            scene_context_count=4,
        )
        torch.testing.assert_close(text, joint[0, :, :3].unsqueeze(0))
        torch.testing.assert_close(scene, joint[0, :, 3:].unsqueeze(0))
        self.assertIn("joint_full_row_sum", diagnostics)

    def test_denoiser_binds_only_cross_attention_layers(self) -> None:
        denoiser = HandDenoiser(
            output_dim=10,
            xt_dim=10,
            max_len=4,
            scene_token_dim=6,
            encoded_text_dim=7,
            latent_dim=8,
            num_layers=3,
            num_heads=2,
            context_ca_strategy="split",
            text_ca_mode="all",
            scene_ca_mode="every_2",
            coord_token_mode="none",
            mano0_token_mode="none",
            pred_cam_dim=0,
        )
        recorder = AttentionRecorder()
        denoiser.set_attention_recorder(recorder)
        self.assertEqual(
            denoiser.text_ca_layers["1"].cross_attn._attention_name,
            "text.layer_1",
        )
        self.assertEqual(
            denoiser.scene_ca_layers["2"].cross_attn._attention_name,
            "scene.layer_2",
        )
        self.assertIsNone(denoiser.blocks[0].attn._attention_recorder)

    def test_denoiser_applies_text_frame_mask_to_cross_attention(self) -> None:
        torch.manual_seed(13)
        denoiser = HandDenoiser(
            output_dim=4,
            xt_dim=4,
            max_len=4,
            scene_token_dim=6,
            encoded_text_dim=7,
            latent_dim=8,
            num_layers=1,
            num_heads=1,
            dropout=0.0,
            context_ca_strategy="split",
            text_ca_mode="all",
            scene_ca_mode="none",
            coord_token_mode="none",
            mano0_token_mode="none",
            pred_cam_dim=0,
        ).eval()
        recorder = AttentionRecorder(target_timestep=0.0)
        denoiser.set_attention_recorder(recorder)

        denoiser(
            torch.randn(1, 4, 4),
            torch.tensor([0]),
            y={
                "f_cond": torch.zeros(1, 4, 16),
                "encoded_text": torch.randn(1, 3, 7),
                "text_frame_mask": torch.tensor([[False, True, True, False]]),
                "has_text_sample": torch.tensor([True]),
                "mask": torch.ones(1, 4, dtype=torch.bool),
                "length": torch.tensor([4]),
            },
        )

        captured = recorder.records["text.layer_0"]["attention"]
        self.assertTrue(torch.isfinite(captured).all())
        torch.testing.assert_close(captured[:, 0], torch.zeros_like(captured[:, 0]))
        torch.testing.assert_close(captured[:, 3], torch.zeros_like(captured[:, 3]))
        torch.testing.assert_close(
            captured[:, 1:3].sum(dim=-1),
            torch.ones(1, 2),
            atol=1e-6,
            rtol=0.0,
        )

    def test_joint_context_masks_text_but_keeps_scene_visible(self) -> None:
        torch.manual_seed(19)
        denoiser = HandDenoiser(
            output_dim=4,
            xt_dim=4,
            max_len=2,
            scene_token_dim=6,
            encoded_text_dim=7,
            latent_dim=8,
            num_layers=1,
            num_heads=1,
            dropout=0.0,
            context_ca_strategy="joint",
            context_ca_mode="all",
            coord_token_mode="none",
            mano0_token_mode="none",
            pred_cam_dim=0,
        ).eval()
        recorder = AttentionRecorder(target_timestep=0.0)
        denoiser.set_attention_recorder(recorder)
        denoiser(
            torch.randn(1, 2, 4),
            torch.tensor([0]),
            y={
                "f_cond": torch.zeros(1, 2, 16),
                "encoded_text": torch.randn(1, 3, 7),
                "text_frame_mask": torch.tensor([[False, True]]),
                "has_text_sample": torch.tensor([True]),
                "scene_tokens": torch.randn(1, 1, 2, 6),
                "has_scene_sample": torch.tensor([True]),
                "mask": torch.ones(1, 2, dtype=torch.bool),
                "length": torch.tensor([2]),
            },
        )

        captured = recorder.records["context.layer_0"]["attention"]
        torch.testing.assert_close(
            captured[:, 0, :3],
            torch.zeros_like(captured[:, 0, :3]),
        )
        torch.testing.assert_close(
            captured[:, 0, 3:].sum(dim=-1),
            torch.ones(1),
            atol=1e-6,
            rtol=0.0,
        )
        self.assertGreater(float(captured[:, 1, :3].sum()), 0.0)

    def test_training_motion_attention_ignores_padded_keys(self) -> None:
        torch.manual_seed(17)
        denoiser = HandDenoiser(
            output_dim=4,
            xt_dim=4,
            max_len=5,
            scene_token_dim=6,
            encoded_text_dim=7,
            latent_dim=8,
            num_layers=1,
            num_heads=1,
            dropout=0.0,
            context_ca_strategy="split",
            text_ca_mode="none",
            scene_ca_mode="none",
            coord_token_mode="none",
            mano0_token_mode="none",
            pred_cam_dim=0,
        ).train()
        denoiser.blocks[0].gate_msa.data.fill_(1.0)

        valid_length = 3
        sequence_length = 5
        x_t = torch.randn(1, sequence_length, 4)
        changed_padding = x_t.clone()
        changed_padding[:, valid_length:] += 1000.0
        valid_mask = torch.tensor([[True, True, True, False, False]])
        common_y = {
            "f_cond": torch.zeros(1, sequence_length, 16),
            "mask": valid_mask,
            "length": torch.tensor([valid_length]),
        }

        first = denoiser(x_t, torch.tensor([1]), y=common_y)["pred_x_start"]
        second = denoiser(
            changed_padding,
            torch.tensor([1]),
            y=common_y,
        )["pred_x_start"]
        torch.testing.assert_close(
            first[:, :valid_length],
            second[:, :valid_length],
            atol=1e-6,
            rtol=1e-6,
        )

    def test_constant_heatmap_normalizes_to_zero(self) -> None:
        normalized = normalize_heatmap(torch.ones(2, 3))
        self.assertTrue((normalized == 0).all())

    def test_visualization_writers_create_outputs(self) -> None:
        image = torch.zeros(24, 32, 3, dtype=torch.uint8).numpy()
        scene = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        text = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        labels = ["a", "b", "c"]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            save_overlay(root / "overlay.png", image, scene, alpha=0.4)
            save_scene_grid(root / "grid.png", scene, "test")
            save_text_heatmap(root / "text.png", text, labels, "test")
            save_token_bar(root / "bar.png", text.mean(dim=0), labels)
            for filename in ("overlay.png", "grid.png", "text.png", "bar.png"):
                self.assertGreater((root / filename).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
