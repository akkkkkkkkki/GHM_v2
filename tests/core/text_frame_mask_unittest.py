from __future__ import annotations

import unittest

import torch

from dataset.batching import collate_padded_sequences
from model.hand_diffusion import HandDiffusion
from script.joint_infill_training_unittest import fixture
from script.relative_camera_regularization_unittest import _mask_config


class TextFrameMaskTest(unittest.TestCase):
    def test_diffusion_forwards_text_frame_mask_to_denoiser(self) -> None:
        text_frame_mask = torch.tensor([[False, True, True]])
        inputs = {
            "length": torch.tensor([3]),
            "f_cond": torch.zeros(1, 3, 8),
            "text_frame_mask": text_frame_mask,
        }
        kwargs = HandDiffusion._build_denoiser_kwargs(
            object(),
            inputs,
            B=1,
            L=3,
        )
        self.assertIs(kwargs["y"]["text_frame_mask"], text_frame_mask)

    def test_collate_pads_text_frame_masks_as_boolean_sequences(self) -> None:
        def sample(length: int, values: list[bool]) -> dict:
            return {
                "length": length,
                "mode": "generation",
                "caption": "move",
                "has_text": True,
                "text_frame_mask": torch.tensor(values, dtype=torch.bool),
                "mask": {},
                "condition_mask": {},
            }

        batch = collate_padded_sequences(
            [
                sample(3, [False, True, True]),
                sample(2, [True, False]),
            ]
        )
        self.assertEqual(batch["text_frame_mask"].dtype, torch.bool)
        self.assertEqual(
            batch["text_frame_mask"].tolist(),
            [[False, True, True], [True, False, False]],
        )

    def test_text_windows_preserve_visual_masks_at_inference(self) -> None:
        model, batch = fixture()
        model.prepare_batch(batch, mode="diffusion")
        model.eval()
        batch["mode"] = "generation"
        batch["text_frame_mask"] = torch.tensor(
            [[False, False, True, True]] * 4,
            dtype=torch.bool,
        )
        original_imgseq_mask = batch["mask"]["has_f_imgseq_mask"].clone()

        output = model.create_condition_mask(
            batch,
            _mask_config(no_text_regression=0.0, no_text_diffusion=0.0),
            mode=None,
            train=False,
        )

        torch.testing.assert_close(
            output["condition_mask"]["has_f_imgseq_input_mask"],
            original_imgseq_mask,
        )
        self.assertGreater(float(output["f_cond"].abs().sum()), 0.0)

    def test_no_text_windows_keeps_legacy_generation_visual_dropout(self) -> None:
        model, batch = fixture()
        model.prepare_batch(batch, mode="diffusion")
        model.eval()
        batch["mode"] = "generation"

        output = model.create_condition_mask(
            batch,
            _mask_config(no_text_regression=0.0, no_text_diffusion=0.0),
            mode=None,
            train=False,
        )
        self.assertFalse(
            bool(output["condition_mask"]["has_f_imgseq_input_mask"].any())
        )


if __name__ == "__main__":
    unittest.main()
