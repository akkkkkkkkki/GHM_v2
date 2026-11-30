import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.run_fullbig_epoch24_camera_pair import CKPT, STEP, validate_meta, guard_kp2d_scope


class PairContractTest(unittest.TestCase):
    def setUp(self):
        self.manifest = dict(detector_root="/test/detector", vipe_root="/test/vipe",
                             inference_code_fingerprint={"digest": "fixed"})
        self.meta = dict(checkpoint_path=str(CKPT), mode="reconstruction_regression_direct",
                         source_sample_path="/test/detector/seq_10/inputs/detector/sample.pt",
                         inference_code_fingerprint={"digest": "fixed"}, camera_trajectory_override=None)

    def test_exact_approved_step(self):
        self.assertEqual(STEP, 520750)
        self.assertEqual(CKPT.name, "epoch24-val_loss_total0.0392.ckpt")

    def test_scope_guard_uses_actual_returned_mask(self):
        import torch
        mask = torch.zeros(1, 150, dtype=torch.bool)
        guarded = guard_kp2d_scope(lambda *a, **kw: mask)
        self.assertIs(guarded({}, train=False), mask)
        mask[0, 0] = True
        with self.assertRaises(ValueError):
            guarded({}, train=False)

    def test_gt_contract(self):
        validate_meta(self.meta, "ghm_gt", "10", self.manifest)

    def test_vipe_contract(self):
        self.meta["camera_trajectory_override"] = dict(source="vipe_c2w_inverse", path="/test/vipe/seq_10/vipe.npz")
        validate_meta(self.meta, "ghm_vipe", "10", self.manifest)

    def test_gt_cache_cannot_be_relabelled_vipe(self):
        with self.assertRaises(ValueError):
            validate_meta(self.meta, "ghm_vipe", "10", self.manifest)

    def test_vipe_cache_cannot_be_relabelled_gt(self):
        self.meta["camera_trajectory_override"] = dict(source="vipe_c2w_inverse", path="/test/vipe/seq_10/vipe.npz")
        with self.assertRaises(ValueError):
            validate_meta(self.meta, "ghm_gt", "10", self.manifest)

    def test_reject_wrong_sources(self):
        for key, bad in [("checkpoint_path", "/wrong/last.ckpt"), ("mode", "diffusion"),
                         ("source_sample_path", "/test/detector/seq_11/inputs/detector/sample.pt"),
                         ("inference_code_fingerprint", {"digest": "changed"})]:
            meta = copy.deepcopy(self.meta)
            meta[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_meta(meta, "ghm_gt", "10", self.manifest)

    def test_reject_other_clip_vipe(self):
        self.meta["camera_trajectory_override"] = dict(source="vipe_c2w_inverse", path="/test/vipe/seq_11/vipe.npz")
        with self.assertRaises(ValueError):
            validate_meta(self.meta, "ghm_vipe", "10", self.manifest)


if __name__ == "__main__":
    unittest.main()
