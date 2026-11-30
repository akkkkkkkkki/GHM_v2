import unittest
import torch

from script.run_holoassist_shared_native30 import (
    parse_args, mask_generation_inputs, attach_predicted_anchor,
)


class SharedInferenceTests(unittest.TestCase):
    def test_default_keeps_mano0_and_ablation_has_distinct_output(self):
        base = parse_args([])
        ablation = parse_args(["--no-gt-mano0"])
        self.assertTrue(base.gt_mano0)
        self.assertFalse(ablation.gt_mano0)
        self.assertNotEqual(base.output_dir, ablation.output_dir)

    def test_no_mano0_removes_both_token_and_decode_sources(self):
        batch = {"length": torch.tensor([30]), "text_frame_mask": torch.ones(1, 30),
                 "mano_params_c": {"pose": torch.ones(1, 30, 2, 45), "global_orient": torch.ones(1, 30, 2, 3)},
                 "mano_params_w": {"pose": torch.ones(1, 30, 2, 45)}}
        mask_generation_inputs(batch, gt_mano0=False)
        self.assertFalse(batch["mask"]["has_mano0_mask"].any())
        self.assertFalse(batch["mano_params_c"]["global_orient"].any())
        self.assertFalse(batch["mano_params_w"]["pose"].any())
        self.assertNotIn("text_frame_mask", batch)
        self.assertFalse(batch["condition_mask"]["has_cam_mask"].any())

    def test_orientation_rollout_uses_prediction_not_stale_gt_anchor(self):
        decode = {"transl_c0": torch.zeros(1, 30, 2, 3),
                  "global_orient_c": torch.zeros(1, 30, 2, 3),
                  "delta_global_orient_prev": torch.zeros(1, 30, 2, 3),
                  "global_orient_c0": torch.full((1, 30, 2, 3), 2.)}
        decode["global_orient_c"][..., 2] = 0.3
        attach_predicted_anchor(decode)
        torch.testing.assert_close(decode["global_orient_c0"], decode["global_orient_c"], atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
