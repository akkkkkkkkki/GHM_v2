"""CPU regression tests for per-hand, window-first MANO conditioning."""
import sys
import unittest
from pathlib import Path

import torch
from torch import nn


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.gen_hand import GENHAND


class Mano0ConditionTest(unittest.TestCase):
    def setUp(self):
        self.model = GENHAND.__new__(GENHAND)
        nn.Module.__init__(self.model)
        self.batch = {
            "B": 2,
            "L": 3,
            "device": torch.device("cpu"),
            "mask": {"has_mano": torch.ones(2, dtype=torch.bool)},
        }
        self.fields = {
            "pose0": torch.zeros(2, 2, 45),
            "betas0": torch.zeros(2, 2, 10),
            "global_orient0": torch.zeros(2, 2, 3),
            "transl0": torch.zeros(2, 2, 3),
        }

    def infer(self):
        return self.model._infer_mano0_valid(self.batch, **self.fields)

    def test_later_valid_hands_do_not_enable_zero_first_frame(self):
        hand_valid = torch.ones(2, 3, 2, dtype=torch.bool)
        hand_valid[:, 0] = False
        self.batch["mask"]["hand_valid_mask"] = hand_valid
        self.assertFalse(self.infer().any())

    def test_nonzero_filled_mano_still_requires_first_frame_hand_valid(self):
        self.fields["transl0"][..., 2] = 0.5
        first_valid = torch.tensor([[False, True], [True, False]])
        hand_valid = torch.ones(2, 3, 2, dtype=torch.bool)
        hand_valid[:, 0] = first_valid
        self.batch["mask"]["hand_valid_mask"] = hand_valid
        torch.testing.assert_close(self.infer(), first_valid)

    def test_later_frames_do_not_change_first_frame_validity(self):
        self.fields["transl0"][..., 2] = 0.5
        hand_valid = torch.zeros(2, 3, 2, dtype=torch.bool)
        hand_valid[:, 0] = torch.tensor([[True, False], [False, True]])
        self.batch["mask"]["hand_valid_mask"] = hand_valid
        before = self.infer()
        hand_valid[:, 1:] = True
        torch.testing.assert_close(self.infer(), before)

    def test_explicit_masks_cannot_override_first_frame_hand_valid(self):
        self.fields["transl0"][..., 2] = 0.5
        first_valid = torch.tensor([[False, True], [True, False]])
        self.batch["mask"]["hand_valid_mask"] = first_valid[:, None].expand(-1, 3, -1)
        explicit = torch.tensor([[True, False], [True, True]])
        for key in ("has_mano0_mask", "mano0_valid_mask"):
            with self.subTest(key=key):
                self.batch["mask"][key] = explicit
                torch.testing.assert_close(self.infer(), explicit & first_valid)
                del self.batch["mask"][key]

    def test_has_mano_remains_required_for_inferred_and_explicit_masks(self):
        self.fields["transl0"][..., 2] = 0.5
        self.batch["mask"]["hand_valid_mask"] = torch.ones(2, 3, 2, dtype=torch.bool)
        self.batch["mask"]["has_mano"] = torch.tensor([False, True])
        expected = torch.tensor([[False, False], [True, True]])
        torch.testing.assert_close(self.infer(), expected)
        self.batch["mask"]["has_mano0_mask"] = torch.ones(2, 2, dtype=torch.bool)
        torch.testing.assert_close(self.infer(), expected)

    def test_missing_hand_valid_preserves_finite_nonzero_fallback(self):
        self.fields["transl0"][0, 1, 2] = 0.5
        self.fields["transl0"][1, 0, 2] = float("inf")
        self.fields["pose0"][1, 1, 0] = float("nan")
        torch.testing.assert_close(
            self.infer(), torch.tensor([[False, True], [False, False]])
        )

    def test_missing_hand_valid_preserves_explicit_mask(self):
        explicit = torch.tensor([[True, False], [False, True]])
        self.batch["mask"]["has_mano0_mask"] = explicit
        torch.testing.assert_close(self.infer(), explicit)

    def test_first_frame_annotation_allows_zero_parameters_but_not_nonfinite(self):
        self.batch["mask"]["hand_valid_mask"] = torch.ones(2, 3, 2, dtype=torch.bool)
        self.fields["transl0"][0, 1, 2] = 0.5
        self.fields["transl0"][1, 0, 2] = float("inf")
        self.fields["pose0"][1, 1, 0] = float("nan")
        torch.testing.assert_close(
            self.infer(), torch.tensor([[True, True], [False, False]])
        )

    def test_hand_valid_shape_is_checked_even_with_explicit_mask(self):
        for shape in ((2, 2), (2, 4, 2), (2, 3, 1)):
            for explicit in (False, True):
                with self.subTest(shape=shape, explicit=explicit):
                    self.batch["mask"]["hand_valid_mask"] = torch.ones(shape, dtype=torch.bool)
                    if explicit:
                        self.batch["mask"]["has_mano0_mask"] = torch.ones(2, 2, dtype=torch.bool)
                    else:
                        self.batch["mask"].pop("has_mano0_mask", None)
                    with self.assertRaisesRegex(ValueError, "hand_valid_mask shape"):
                        self.infer()

    def test_prepare_uses_empty_tokens_without_changing_scene_or_frame_masks(self):
        self.model.mano0_token_mode = "append_scene"
        self.model.mano0_dim = 109
        self.model.mano0_proj = nn.Linear(109, 4, bias=False)
        self.model.mano0_proj.weight.data.fill_(1.0)
        self.model.mano0_empty_token = nn.Parameter(torch.full((1, 2, 4), -7.0))
        hand_valid = torch.ones(2, 3, 2, dtype=torch.bool)
        hand_valid[:, 0] = torch.tensor([[False, True], [True, False]])
        self.batch["mask"]["hand_valid_mask"] = hand_valid.clone()
        scene_mask = torch.ones(2, 3, dtype=torch.bool)
        self.batch["condition_mask"] = {"has_scene_mask": scene_mask.clone()}
        self.batch["mano_params_c"] = {
            key: torch.zeros(2, 3, 2, dim)
            for key, dim in (("pose", 45), ("shape", 10), ("global_orient", 3), ("transl", 3))
        }
        self.batch["mano_params_c"]["transl"][..., 2] = 0.5

        self.model._prepare_mano0_condition(self.batch)

        expected_valid = hand_valid[:, 0]
        torch.testing.assert_close(self.batch["mano0_valid"], expected_valid)
        tokens = self.batch["mano0_tokens"]
        torch.testing.assert_close(tokens[~expected_valid], torch.full((2, 4), -7.0))
        self.assertTrue((tokens[expected_valid] > 0).all())
        torch.testing.assert_close(self.batch["mask"]["hand_valid_mask"], hand_valid)
        torch.testing.assert_close(self.batch["condition_mask"]["has_scene_mask"], scene_mask)


if __name__ == "__main__":
    unittest.main()
