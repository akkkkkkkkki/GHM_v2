import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch

from dataset.batching import collate_padded_sequences
from model.gen_hand import GENHAND
from model.hand_pipeline import _gate_go_c_motion_mask_by_f_imgseq


class FImgseqSupervisionMaskTest(unittest.TestCase):
    def test_training_retains_hidden_supervision_only_for_reconstruction(self) -> None:
        available = torch.ones(2, 3, 2, dtype=torch.bool)
        input_mask = torch.zeros_like(available)

        supervision = GENHAND.resolve_f_imgseq_supervision_mask(
            available,
            input_mask,
            torch.tensor([False, True]),
            train=True,
        )

        self.assertFalse(bool(supervision[0].any()))
        self.assertTrue(bool(supervision[1].all()))

    def test_evaluation_always_follows_actual_input_mask(self) -> None:
        available = torch.ones(2, 3, 2, dtype=torch.bool)
        input_mask = torch.zeros_like(available)

        supervision = GENHAND.resolve_f_imgseq_supervision_mask(
            available,
            input_mask,
            torch.tensor([False, True]),
            train=False,
        )

        self.assertTrue(torch.equal(supervision, input_mask))

    def test_input_policy_follows_actual_input_mask_during_training(self) -> None:
        available = torch.ones(2, 3, 2, dtype=torch.bool)
        input_mask = torch.zeros_like(available)
        input_mask[0, 1, 0] = True
        supervision = GENHAND.resolve_f_imgseq_supervision_mask(
            available,
            input_mask,
            torch.tensor([True, True]),
            train=True,
            policy="input",
        )
        self.assertTrue(torch.equal(supervision, input_mask))

    def test_unavailable_image_data_is_never_supervised(self) -> None:
        available = torch.tensor(
            [[[True, False], [False, True]]],
            dtype=torch.bool,
        )
        input_mask = torch.zeros_like(available)

        supervision = GENHAND.resolve_f_imgseq_supervision_mask(
            available,
            input_mask,
            torch.tensor([True]),
            train=True,
        )

        self.assertTrue(torch.equal(supervision, available))

    def test_go_c_gate_uses_resolved_supervision(self) -> None:
        dim_per_hand = 115
        target_mask = torch.ones(2, 1, 2 * dim_per_hand, dtype=torch.bool)
        supervision = torch.zeros(2, 1, 2, dtype=torch.bool)
        supervision[1] = True
        inputs = {
            "condition_mask": {
                "has_f_imgseq_supervision_mask": supervision,
            },
            "mask": {
                "hand_valid_mask": torch.ones(2, 1, 2, dtype=torch.bool),
            },
        }

        gated = _gate_go_c_motion_mask_by_f_imgseq(
            target_mask,
            inputs,
            dim_per_hand,
        )

        self.assertFalse(bool(gated[0, :, 100:106].any()))
        self.assertFalse(bool(gated[0, :, 215:221].any()))
        self.assertTrue(bool(gated[1, :, 100:106].all()))
        self.assertTrue(bool(gated[1, :, 215:221].all()))
        self.assertTrue(bool(gated[:, :, :100].all()))

    def test_source_flag_survives_collation(self) -> None:
        samples = [
            {
                "length": 1,
                "mode": "diffusion",
                "caption": "text prompt",
                "has_text": True,
                "meta": {},
                "is_reconstruction_source": False,
            },
            {
                "length": 1,
                "mode": "diffusion",
                "caption": "",
                "has_text": False,
                "meta": {},
                "is_reconstruction_source": True,
            },
        ]

        batch = collate_padded_sequences(samples)

        self.assertTrue(
            torch.equal(
                batch["is_reconstruction_source"],
                torch.tensor([False, True]),
            )
        )


if __name__ == "__main__":
    unittest.main()
