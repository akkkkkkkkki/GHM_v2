from __future__ import annotations

import unittest

import torch

from model.mano_endecoder import MANOEnDecoder
from model.utils.bbx_augmentation import augment_bbx_xys, maybe_augment_bbx_batch


class BbxAugmentationTest(unittest.TestCase):
    def test_parameters_are_temporally_consistent(self):
        sizes = torch.tensor([80.0, 100.0, 120.0, 140.0])
        bbx = torch.zeros(1, 4, 2, 3)
        bbx[..., 0] = torch.tensor([100.0, 110.0])
        bbx[..., 1] = torch.tensor([200.0, 210.0])
        bbx[..., 2] = sizes[:, None]

        augmented, _ = augment_bbx_xys(
            bbx,
            probability=1.0,
            scale_min=0.7,
            scale_max=1.4,
            center_shift_factor=0.15,
            generator=torch.Generator().manual_seed(1234),
        )

        scale_ratio = augmented[..., 2] / bbx[..., 2]
        normalized_shift = (augmented[..., :2] - bbx[..., :2]) / bbx[..., 2:3]
        torch.testing.assert_close(scale_ratio, scale_ratio[:, :1].expand_as(scale_ratio))
        torch.testing.assert_close(
            normalized_shift,
            normalized_shift[:, :1].expand_as(normalized_shift),
        )
        self.assertTrue(bool(((scale_ratio >= 0.7) & (scale_ratio <= 1.4)).all()))
        self.assertTrue(bool((normalized_shift.abs() <= 0.15).all()))

    def test_invalid_and_masked_boxes_are_unchanged(self):
        bbx = torch.tensor(
            [[[[10.0, 20.0, 100.0], [30.0, 40.0, 80.0]],
              [[50.0, 60.0, 0.0], [float("nan"), 70.0, 90.0]],
              [[80.0, 90.0, 70.0], [100.0, 110.0, 60.0]]]]
        )
        valid_mask = torch.tensor([[True, True, False]])

        augmented, _ = augment_bbx_xys(
            bbx,
            valid_mask=valid_mask,
            probability=1.0,
            scale_min=0.75,
            scale_max=0.75,
            center_shift_factor=0.0,
        )

        torch.testing.assert_close(augmented[:, 0, :, 2], bbx[:, 0, :, 2] * 0.75)
        torch.testing.assert_close(augmented[:, 1, 0], bbx[:, 1, 0])
        self.assertTrue(torch.isnan(augmented[:, 1, 1, 0]).all())
        torch.testing.assert_close(augmented[:, 2], bbx[:, 2])

    def test_batch_is_augmented_only_once_and_only_in_training(self):
        cfg = {
            "enabled": True,
            "probability": 1.0,
            "scale_min": 0.75,
            "scale_max": 0.75,
            "center_shift_factor": 0.0,
        }
        original = torch.tensor([[[[10.0, 20.0, 100.0], [30.0, 40.0, 80.0]]]])
        batch = {
            "bbx_xys": original.clone(),
            "mask": {"has_bbx_mask": torch.ones(1, 1, 2, dtype=torch.bool)},
        }

        self.assertTrue(maybe_augment_bbx_batch(batch, cfg, training=True))
        torch.testing.assert_close(batch["bbx_xys"][..., 2], original[..., 2] * 0.75)
        torch.testing.assert_close(batch["_bbx_xys_before_augmentation"], original)
        first_result = batch["bbx_xys"].clone()
        self.assertFalse(maybe_augment_bbx_batch(batch, cfg, training=True))
        torch.testing.assert_close(batch["bbx_xys"], first_result)

        eval_batch = {"bbx_xys": original.clone(), "mask": {}}
        self.assertFalse(maybe_augment_bbx_batch(eval_batch, cfg, training=False))
        torch.testing.assert_close(eval_batch["bbx_xys"], original)

    def test_augmented_bbox_camera_target_and_inverse_round_trip(self):
        encoder = MANOEnDecoder.__new__(MANOEnDecoder)
        original = torch.tensor(
            [[[[300.0, 220.0, 200.0], [400.0, 240.0, 180.0]]]]
        )
        augmented, _ = augment_bbx_xys(
            original,
            probability=1.0,
            scale_min=0.75,
            scale_max=0.75,
            center_shift_factor=0.1,
            generator=torch.Generator().manual_seed(7),
        )
        intrinsics = torch.tensor(
            [[[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]]
        )
        translation = torch.tensor(
            [[[[0.10, 0.02, 0.60], [-0.10, 0.03, 0.70]]]]
        )

        pred_cam = encoder.get_a_pred_cam(translation, augmented, intrinsics)
        reconstructed = encoder.compute_transl_full_cam(pred_cam, augmented, intrinsics)
        torch.testing.assert_close(reconstructed, translation, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
