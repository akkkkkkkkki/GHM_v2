import copy
import unittest

import torch

from script.eval_metrics.replay_hot3d_legacy_infill import audit_input, check_checkpoint_keys


class LegacyInputAuditTest(unittest.TestCase):
    def setUp(self):
        missing = torch.zeros(6, 2, dtype=torch.bool)
        missing[2:4, 1] = True
        self.sample = {
            "length": 6, "meta": {"sequence_id": "test-clip"},
            "strict_missing_mask": missing,
            "f_imgseq": torch.zeros(6, 2, 4),
            "bbx_xys": torch.zeros(6, 2, 3),
            "kp2d": torch.zeros(6, 2, 21, 3),
            "mask": {"has_bbx_mask": ~missing, "has_f_imgseq_mask": ~missing},
        }
        self.row = {
            "length": 6, "sequence_id": "test-clip",
            "segments": [{"start": 2, "end_exclusive": 4, "side_index": 1,
                          "length": 2, "left_anchor": 1, "right_anchor": 4}],
        }

    def test_cleared_input_is_accepted_without_mutation(self):
        before = copy.deepcopy(self.sample)
        self.assertEqual(audit_input(self.sample, self.row), 2)
        self.assertTrue(torch.equal(before["strict_missing_mask"], self.sample["strict_missing_mask"]))

    def test_nonzero_missing_visual_condition_is_rejected(self):
        for key in ("f_imgseq", "bbx_xys", "kp2d"):
            with self.subTest(key=key):
                changed = copy.deepcopy(self.sample)
                changed[key][2, 1] = 1
                with self.assertRaises(AssertionError):
                    audit_input(changed, self.row)

    def test_left_hand_target_is_rejected(self):
        self.row["segments"][0]["side_index"] = 0
        with self.assertRaises(AssertionError):
            audit_input(self.sample, self.row)

    def test_missing_anchor_is_rejected(self):
        self.row["segments"][0]["left_anchor"] = 2
        with self.assertRaises(AssertionError):
            audit_input(self.sample, self.row)

    def test_wrong_clip_is_rejected(self):
        self.row["sequence_id"] = "wrong-clip"
        with self.assertRaises(AssertionError):
            audit_input(self.sample, self.row)


class CheckpointKeysTest(unittest.TestCase):
    def test_frozen_assets_can_be_loaded_externally(self):
        check_checkpoint_keys(torch.nn.Linear(2, 2), {
            "missing_keys": ["pipeline.endecoder.mano_layer_left.th_betas",
                             "pipeline.scene_encoder.rgb_encoder.cls_token"],
            "unexpected_keys": [],
        })

    def test_missing_trainable_or_unexpected_keys_fail(self):
        for missing, unexpected in ((["weight"], []), ([], ["unexpected"])):
            with self.assertRaises(RuntimeError):
                check_checkpoint_keys(torch.nn.Linear(2, 2), {
                    "missing_keys": missing, "unexpected_keys": unexpected,
                })


if __name__ == "__main__":
    unittest.main()
