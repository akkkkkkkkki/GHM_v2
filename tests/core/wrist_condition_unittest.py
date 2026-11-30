import unittest

import torch

from model.gen_hand import GENHAND


class WristConditionTest(unittest.TestCase):
    def test_bbox_mask_disables_derived_wrist_before_embedding(self) -> None:
        model = GENHAND.__new__(GENHAND)
        raw_kp2d = torch.zeros(1, 2, 2, 21, 2, dtype=torch.float32)
        raw_kp2d[0, 0, 0, 0] = torch.tensor([float("inf"), 1.0e9])
        raw_kp2d[0, 0, 1, 0] = torch.tensor([420.0, 300.0])
        raw_kp2d[0, 1, 0, 0] = torch.tensor([84.0, 60.0])

        batch = {
            "B": 1,
            "L": 2,
            "device": torch.device("cpu"),
            "length": torch.tensor([2]),
            "raw_kp2d": raw_kp2d,
            "K_fullimg": torch.tensor(
                [[[500.0, 0.0, 420.0], [0.0, 500.0, 300.0], [0.0, 0.0, 1.0]]]
            ),
            "mask": {
                "hand_valid_mask": torch.ones(1, 2, 2, dtype=torch.bool),
                "has_bbx_mask": torch.tensor(
                    [[[False, True], [True, False]]], dtype=torch.bool
                ),
            },
        }

        model._prepare_wrist_condition(batch)

        expected_mask = batch["mask"]["hand_valid_mask"] & batch["mask"]["has_bbx_mask"]
        self.assertTrue(torch.equal(batch["mask"]["has_wrist_mask"], expected_mask))
        self.assertTrue(torch.isfinite(batch["wrist"]).all())
        self.assertTrue(torch.equal(batch["wrist"][~expected_mask], torch.zeros(2, 2)))
        torch.testing.assert_close(
            batch["wrist"][0, 0, 1], torch.tensor([0.5, 0.5])
        )
        torch.testing.assert_close(
            batch["wrist"][0, 1, 0], torch.tensor([0.1, 0.1])
        )


if __name__ == "__main__":
    unittest.main()
