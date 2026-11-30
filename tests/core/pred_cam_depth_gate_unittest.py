import unittest

import torch

from model.hand_pipeline import _mano_pred_cam_target_valid_mask


class ManoPredCamDepthGateTest(unittest.TestCase):
    def test_rejects_near_and_behind_camera_targets_even_with_bbox(self):
        transl_c = torch.tensor(
            [[[[0.0, 0.0, 0.06], [0.0, 0.0, 0.05]],
              [[0.0, 0.0, 0.00], [0.0, 0.0, -0.01]]]]
        )
        bbx_xys = torch.ones(1, 2, 2, 3)
        gt_pred_cam = torch.zeros(1, 2, 2, 3)

        valid = _mano_pred_cam_target_valid_mask(
            transl_c,
            bbx_xys,
            gt_pred_cam,
        )

        torch.testing.assert_close(
            valid,
            torch.tensor([[[True, False], [False, False]]]),
        )

    def test_rejects_missing_bbox_and_nonfinite_targets(self):
        transl_c = torch.tensor([[[[0.0, 0.0, 0.20], [0.0, 0.0, 0.20]]]])
        bbx_xys = torch.ones(1, 1, 2, 3)
        bbx_xys[..., 0, 2] = 0.0
        gt_pred_cam = torch.zeros(1, 1, 2, 3)
        gt_pred_cam[..., 1, 0] = torch.inf

        valid = _mano_pred_cam_target_valid_mask(
            transl_c,
            bbx_xys,
            gt_pred_cam,
        )

        self.assertFalse(bool(valid.any()))


if __name__ == "__main__":
    unittest.main()
