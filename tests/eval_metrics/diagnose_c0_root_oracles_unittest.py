from __future__ import annotations

import unittest
from pathlib import Path

import torch

from model.utils.rotation_conversions import axis_angle_to_matrix
from script.eval_metrics.diagnose_c0_root_oracles import (
    build_oracles, canonical, metric_row, offset_aware_camera_gt,
)
from script.eval_metrics.model_metrics import _get_mano_endecoder


class RootOracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.encoder = _get_mano_endecoder(
            Path(__file__).resolve().parents[2] / "assets/mano_v1_2", torch.device("cpu"),
        )

    def fixture(self):
        generator = torch.Generator().manual_seed(81)
        params = {
            "hand_pose": torch.randn(1, 4, 2, 45, generator=generator)*0.1,
            "betas": torch.randn(1, 4, 2, 10, generator=generator)*0.2,
            "global_orient": torch.randn(1, 4, 2, 3, generator=generator)*0.2,
            "transl": torch.randn(1, 4, 2, 3, generator=generator)*0.1,
        }
        extrinsics = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 4, 1, 1)
        extrinsics[:, :, :3, :3] = axis_angle_to_matrix(
            torch.randn(1, 4, 3, generator=generator)*0.5,
        )
        extrinsics[:, :, :3, 3] = torch.randn(1, 4, 3, generator=generator)*0.3
        return params, extrinsics

    @torch.inference_mode()
    def test_gt_round_trip_and_naive_translation_is_wrong(self):
        params, extrinsics = self.fixture()
        go, transl, target = offset_aware_camera_gt(self.encoder, params, extrinsics)
        decoded = self.encoder.mano_forward(**{**params, "global_orient": go, "transl": transl})
        for key in ("joints", "verts"):
            torch.testing.assert_close(decoded[key], target[key], atol=2e-6, rtol=0)
        transform = extrinsics[:, :1] @ torch.linalg.inv(extrinsics)
        naive = torch.einsum("blij,blhj->blhi", transform[:, :, :3, :3], params["transl"])
        naive += transform[:, :, None, :3, 3]
        self.assertGreater(float((naive-transl).abs().max()), 1e-4)

    @torch.inference_mode()
    def test_swaps_preserve_untouched_fields_and_control_wrist(self):
        params, extrinsics = self.fixture()
        go, transl, target = offset_aware_camera_gt(self.encoder, params, extrinsics)
        features = {"hand_pose": params["hand_pose"]+0.02, "betas": params["betas"]+0.1,
                    "global_orient_c0": go+0.2, "transl_c0": transl+0.03}
        before = {key: value.clone() for key, value in features.items()}
        variants = build_oracles(self.encoder, features, go, transl, target, params)
        for key in before:
            torch.testing.assert_close(features[key], before[key], atol=0, rtol=0)
        torch.testing.assert_close(
            variants["gt_go_keep_pred_wrist"]["joints"][..., 0, :],
            variants["prediction"]["joints"][..., 0, :], atol=1e-6, rtol=0,
        )
        for name in ("gt_wrist_keep_pred_go", "gt_go_and_wrist"):
            torch.testing.assert_close(variants[name]["joints"][..., 0, :],
                                       target["joints"][..., 0, :], atol=1e-6, rtol=0)
        expected = variants["prediction"]["joints"] - 0.03
        torch.testing.assert_close(variants["gt_transl_only"]["joints"], expected, atol=1e-6, rtol=0)
        torch.testing.assert_close(canonical(variants["all_gt_sanity"]), canonical(target), atol=2e-6, rtol=0)

    @torch.inference_mode()
    def test_metrics_ignore_invalid_prefix_frames(self):
        params, extrinsics = self.fixture()
        _, _, target = offset_aware_camera_gt(self.encoder, params, extrinsics)
        joints = canonical(target)
        mask = torch.ones(4, 2, dtype=torch.bool)
        mask[0] = False
        pred = joints.clone()
        pred[0] += 100
        row = metric_row(pred, joints, mask)
        self.assertEqual(row["valid_hand_frames"], 6)
        self.assertLess(row["w_mpjpe_mm"], 0.01)
        self.assertLess(row["wa_mpjpe_mm"], 0.01)


if __name__ == "__main__":
    unittest.main()
