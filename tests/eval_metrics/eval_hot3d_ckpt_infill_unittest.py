from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import torch

from script.eval_metrics.eval_hot3d_ckpt_infill import (
    audit_sample, gap_orientation, latest_checkpoint, selected_manifest,
)


class InfillProtocolTests(unittest.TestCase):
    def setUp(self):
        self.gap = {"start": 1, "end_exclusive": 3, "side_index": 1,
                    "left_anchor": 0, "right_anchor": 3, "length": 2}
        missing = torch.zeros(4, 2, dtype=torch.bool)
        missing[1:3, 1] = True
        self.sample = {"length": 4, "meta": {"sequence_id": "clip"},
                       "strict_missing_mask": missing,
                       "f_imgseq": torch.zeros(4, 2, 3), "bbx_xys": torch.zeros(4, 2, 3),
                       "kp2d": torch.zeros(4, 2, 21, 3),
                       "mask": {"has_f_imgseq_mask": ~missing, "has_bbx_mask": ~missing},
                       "T_w2c_raw": torch.eye(4).repeat(4, 1, 1)}
        self.row = {"seq": "0", "sequence_id": "clip", "length": 4, "segments": [self.gap]}
        self.prediction = {
            "decode_dict": {"delta_global_orient_prev": torch.zeros(4, 2, 3)},
            "pred_mano_params_c": {"global_orient": torch.zeros(4, 2, 3)},
            "diffusion_inpaint": {"known_hand_mask": ~missing},
        }

    def test_missing_conditions_and_overlapping_targets_are_rejected(self):
        self.assertEqual(int(audit_sample(self.sample, self.row).sum()), 2)
        changed = copy.deepcopy(self.sample)
        changed["f_imgseq"][1, 1] = 1
        with self.assertRaisesRegex(ValueError, "still contain f_imgseq"):
            audit_sample(changed, self.row)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            audit_sample(self.sample, {**self.row, "segments": [self.gap, self.gap]})

    def test_absolute_go_does_not_use_regression_or_gt_anchor(self):
        absolute = torch.randn(4, 2, 3)
        prediction = {"decode_dict": {"global_orient_c0": absolute}}
        go, audit = gap_orientation(prediction, {}, self.gap, "cam0_abs_go_abs_transl")
        torch.testing.assert_close(go, absolute[1:3, 1])
        self.assertIsNone(audit["anchor"])

    def test_delta_prefers_left_and_ignores_decoded_gt_anchored_go(self):
        self.prediction["decode_dict"]["global_orient_c0"] = torch.full((4, 2, 3), 100.)
        self.prediction["pred_mano_params_c"]["global_orient"][0, 1, 2] = 0.2
        self.prediction["pred_mano_params_c"]["global_orient"][3, 1, 2] = 0.9
        self.prediction["decode_dict"]["delta_global_orient_prev"][:, 1, 2] = 0.1
        go, audit = gap_orientation(self.prediction, self.sample, self.gap, "cam0_prev_go_abs_transl")
        torch.testing.assert_close(go[:, 2], torch.tensor([0.3, 0.4]))
        self.assertEqual(audit["anchor"], 0)
        gap = {**self.gap, "left_anchor": None}
        go, audit = gap_orientation(self.prediction, self.sample, gap, "cam0_prev_go_abs_transl")
        torch.testing.assert_close(go[:, 2], torch.tensor([0.7, 0.8]))
        self.assertEqual(audit["anchor"], 3)

    def test_unobserved_anchor_does_not_silently_reduce_coverage(self):
        self.prediction["diffusion_inpaint"]["known_hand_mask"][0, 1] = False
        with self.assertRaisesRegex(ValueError, "no visible regression condition"):
            gap_orientation(self.prediction, self.sample, self.gap, "cam0_prev_go_abs_transl")

    def test_smoke_selection_recomputes_counts(self):
        manifest = {"sequences": [self.row, {**self.row, "seq": "1"}], "selected_frames": 999}
        subset = selected_manifest(manifest, limit=1)
        self.assertEqual(subset["sequence_count"], 1)
        self.assertEqual(subset["selected_frames"], 2)
        self.assertEqual(subset["selected_segments"], 1)
        with self.assertRaisesRegex(ValueError, "absent"):
            selected_manifest(manifest, seqs=["90"])

    def test_latest_checkpoint_uses_numeric_step_and_handles_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            recovery = run / "checkpoints/recovery"
            recovery.mkdir(parents=True)
            (recovery / "step100.ckpt").touch()
            (run / "checkpoints/step99.ckpt").touch()
            (run / "checkpoints/last.ckpt").symlink_to(recovery / "step100.ckpt")
            self.assertEqual(latest_checkpoint(run), recovery / "step100.ckpt")


if __name__ == "__main__":
    unittest.main()
