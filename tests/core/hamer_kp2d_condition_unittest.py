"""Check that predicted kp2d changes the condition while retaining GT targets."""

import unittest
import tempfile
from pathlib import Path

import h5py
import torch

from dataset.batching import collate_padded_sequences
from dataset.hand_dataset import HandDataset, SlidingWindowHandDataset, VisualConditionChoice
from model.gen_hand import GENHAND


class HamerKp2dConditionTest(unittest.TestCase):
    def model(self):
        model = GENHAND.__new__(GENHAND)
        torch.nn.Module.__init__(model)
        model.model_cfg = {}
        return model

    def sample(self, length=3):
        gt = torch.full((length, 2, 21, 2), 50.0)
        cond = torch.cat((gt.clone(), torch.ones(length, 2, 21, 1)), dim=-1)
        cond[..., 0] += 10
        return {"length": length, "mode": "reconstruction",
                "camera_image_hw": torch.tensor([100, 100]),
                "kp2d": gt, "cond_kp2d": cond,
                "bbx_xys": torch.tensor([50., 50., 100.]).expand(length, 2, 3).clone()}

    def test_native_prediction_is_input_and_gt_remains_target(self):
        sample = self.sample()
        batch = collate_padded_sequences([sample])
        self.model()._prepare_kp2d_obs(batch, train_like=False)
        torch.testing.assert_close(batch["raw_kp2d"][0], sample["kp2d"])
        torch.testing.assert_close(batch["kp2d"][..., 0], torch.full((1, 3, 2, 21), .2))
        self.assertTrue(batch["condition_mask"]["j2d_visible_mask"].all())

    def test_missing_prediction_is_masked_and_does_not_fill_from_gt(self):
        sample = self.sample()
        sample["cond_kp2d"][:, 0] = 0
        batch = collate_padded_sequences([sample])
        self.model()._prepare_kp2d_obs(batch, train_like=False)
        self.assertFalse(batch["condition_mask"]["j2d_visible_mask"][:, :, 0].any())
        self.assertTrue(batch["condition_mask"]["j2d_visible_mask"][:, :, 1].all())
        torch.testing.assert_close(batch["raw_kp2d"][0], sample["kp2d"])

    def test_window_then_mixed_batch_keeps_condition_aligned(self):
        sample = self.sample(length=5)
        sample["cond_kp2d"][:, :, :, 0] = torch.arange(5)[:, None, None]
        window = SlidingWindowHandDataset._slice_time_major(sample, 2, 4, 5)
        window["length"] = 2
        generation = self.sample(length=1)
        del generation["cond_kp2d"]
        batch = collate_padded_sequences([window, generation])
        self.assertEqual(tuple(batch["cond_kp2d"].shape), (2, 2, 2, 21, 3))
        torch.testing.assert_close(batch["cond_kp2d"][0, :, 0, 0, 0], torch.tensor([2., 3.]))
        self.assertFalse(batch["cond_kp2d"][1].any())

    def test_paired_sidecars_slice_window_and_reject_other_visual_branch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            visual = root / "yolo" / "9.h5"
            prediction = root / "kp2d" / "9.h5"
            visual.parent.mkdir()
            prediction.parent.mkdir()
            kp2d = self.sample(length=5)["cond_kp2d"]
            kp2d[..., 0] = torch.arange(5)[:, None, None]
            with h5py.File(visual, "w") as handle:
                handle["f_imgseq"] = torch.ones(5, 2, 1024).numpy()
                handle["bbx_xys"] = torch.full((5, 2, 3), 50.).numpy()
                handle["mask/has_bbx_mask"] = torch.ones(5, 2, dtype=torch.bool).numpy()
                handle["mask/has_f_imgseq_mask"] = torch.ones(5, 2, dtype=torch.bool).numpy()
            with h5py.File(prediction, "w") as handle:
                handle["kp2d"] = kp2d.numpy()
                handle.attrs["status"] = "complete"
                handle.attrs["kp2d_source"] = "hamer_pred_keypoints_2d"
                handle.attrs["source_visual_h5"] = str(visual)
            dataset = object.__new__(HandDataset)
            dataset.visual_condition_choices = (VisualConditionChoice(
                name="yolo", source_type="sidecar", probability=1.,
                external_root=visual.parent, external_index={"9": visual},
                kp2d_root=prediction.parent, kp2d_index={"9": prediction},
            ),)
            sample = self.sample(length=2)
            del sample["cond_kp2d"]
            sample.update(window_start=2, window_end=4, source_length=5)
            gt = sample["kp2d"].clone()
            dataset._apply_visual_condition_choice(sample, "9")
            torch.testing.assert_close(sample["cond_kp2d"], kp2d[2:4])
            torch.testing.assert_close(sample["kp2d"], gt)
            self.assertEqual(tuple(sample["f_imgseq"].shape), (2, 2, 1024))

            # Identical filenames in different visual branches must not pair.
            with h5py.File(prediction, "r+") as handle:
                handle.attrs["source_visual_h5"] = str(root / "gt_aug" / "9.h5")
            with self.assertRaisesRegex(RuntimeError, "sidecar mismatch"):
                dataset._apply_visual_condition_choice(sample, "9")


if __name__ == "__main__":
    unittest.main()
