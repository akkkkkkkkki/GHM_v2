from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn

from model.losses.common import (
    EGODEX_KNUCKLE_JOINTS,
    EGODEX_PALM_JOINTS,
    EGODEX_PIP_ANCHOR_JOINTS,
    _resolve_egodex_cr_j3d_mode,
)
from model.losses.incam import compute_extra_incam_loss
from model.mano_endecoder import MANOEnDecoder


class _OffsetMockDecoder(nn.Module):
    """Asset-free decoder matching MANO's ~9.6 cm template-origin wrist offset."""

    _expand_K_to_hands = MANOEnDecoder._expand_K_to_hands
    compute_transl_full_cam = MANOEnDecoder.compute_transl_full_cam
    get_a_pred_cam = MANOEnDecoder.get_a_pred_cam
    get_mano_params_incam = MANOEnDecoder.get_mano_params_incam

    def __init__(self) -> None:
        super().__init__()
        # Realistic left/right MANO zero-transl wrist offset (meters)
        wrist_offset = torch.tensor(
            [
                [-0.09567, 0.00638, 0.00619],
                [0.09567, 0.00638, 0.00619],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("wrist_offset", wrist_offset)
        rel_template = (
            torch.arange(21 * 3, dtype=torch.float32).reshape(21, 3) * 0.003
        )
        rel_template[0] = 0.0
        self.register_buffer("rel_template", rel_template)

    def mano_forward(
        self,
        hand_pose=None,
        betas=None,
        global_orient=None,
        transl=None,
        pose=None,
        shape=None,
    ):
        if hand_pose is None:
            hand_pose = pose
        if betas is None:
            betas = shape
        B, L = hand_pose.shape[:2]
        if transl is None:
            transl = torch.zeros(
                B, L, 2, 3, device=hand_pose.device, dtype=hand_pose.dtype
            )
        # Include beta dependence in root offset so detaching is tested
        beta_root_shift = 0.01 * betas[..., :3]
        wrist = (
            self.wrist_offset.to(hand_pose)[None, None, :, :]
            + beta_root_shift
            + transl
        )
        pose_term = hand_pose.reshape(B, L, 2, 15, 3)
        rel = self.rel_template.to(hand_pose)[None, None, None, :, :].expand(
            B, L, 2, 21, 3
        ).clone()
        rel[..., 1:16, :] = rel[..., 1:16, :] + 0.05 * pose_term
        rel[..., 16:21, :] = rel[..., 16:21, :] + 0.02 * global_orient[..., None, :]
        joints = wrist[..., None, :] + rel
        verts = wrist[..., None, :].expand(B, L, 2, 16, 3)
        return {"joints": joints, "verts": verts}


class EgodexIncamLossTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.decoder = _OffsetMockDecoder()
        self.K = torch.tensor(
            [[[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]]
        )
        self.bbx = torch.tensor([320.0, 240.0, 200.0]).view(1, 1, 1, 3)

    def _make_jointgt_fixture(
        self,
        dataset_ids: list[str],
        weights: dict[str, float],
        args: dict | None = None,
    ):
        B = len(dataset_ids)
        L = 2
        K = self.K.expand(B, 3, 3).clone()
        bbx = self.bbx.expand(B, L, 2, 3).clone()

        hand_pose = torch.randn(B, L, 2, 45, requires_grad=True)
        betas = torch.randn(B, L, 2, 10, requires_grad=True)
        global_orient = torch.randn(B, L, 2, 3, requires_grad=True)

        desired_transl = torch.tensor([0.05, -0.03, 0.65]).view(1, 1, 1, 3).expand(
            B, L, 2, 3
        ).clone()
        pred_cam = (
            self.decoder.get_a_pred_cam(desired_transl, bbx, K)
            .detach()
            .clone()
            .requires_grad_(True)
        )
        decode_dict = {
            "hand_pose": hand_pose,
            "betas": betas,
            "global_orient": global_orient,
            "global_orient_c": global_orient,
        }
        with torch.no_grad():
            gt_geom = self.decoder.mano_forward(
                hand_pose=hand_pose.detach(),
                betas=betas.detach(),
                global_orient=global_orient.detach(),
                transl=self.decoder.compute_transl_full_cam(pred_cam.detach(), bbx, K),
            )
            gt_joints = gt_geom["joints"].clone()

        inputs = {
            "joints_3d_c": gt_joints,
            "bbx_xys": bbx,
            "K_fullimg": K,
            "meta": [{"dataset_id": ds} for ds in dataset_ids],
            "mask": {
                "hand_valid_mask": torch.ones(B, L, 2, dtype=torch.bool),
                "has_bbx_mask": torch.ones(B, L, 2, dtype=torch.bool),
                "has_img_mask": torch.ones(B, L, dtype=torch.bool),
                "has_mano": torch.zeros(B, dtype=torch.bool),
                "has_joint3d": torch.ones(B, dtype=torch.bool),
                "joint_valid_mask": torch.ones(B, L, 2, 21, dtype=torch.bool),
            },
            "condition_mask": {
                "has_f_imgseq_input_mask": torch.ones(B, L, 2, dtype=torch.bool),
            },
        }
        outputs = {
            "model_output": {"pred_cam": pred_cam},
            "decode_dict": decode_dict,
        }
        ppl = SimpleNamespace(
            weights=weights,
            endecoder=self.decoder,
            args=args if args is not None else {},
        )
        return inputs, outputs, ppl

    def test_resolve_egodex_cr_j3d_mode_defaults_and_validates(self) -> None:
        self.assertEqual(
            _resolve_egodex_cr_j3d_mode({}),
            "mask_palm_6_pip_center",
        )
        self.assertEqual(
            _resolve_egodex_cr_j3d_mode(None),
            "mask_palm_6_pip_center",
        )
        self.assertEqual(
            _resolve_egodex_cr_j3d_mode({"egodex_cr_j3d_mode": "all_21"}),
            "all_21",
        )
        self.assertEqual(
            _resolve_egodex_cr_j3d_mode(
                {"egodex_cr_j3d_mode": "mask_knuckles_5"}
            ),
            "mask_knuckles_5",
        )
        self.assertEqual(
            _resolve_egodex_cr_j3d_mode(
                {"egodex_cr_j3d_mode": "mask_palm_6_pip_center"}
            ),
            "mask_palm_6_pip_center",
        )
        with self.assertRaises(ValueError):
            _resolve_egodex_cr_j3d_mode({"egodex_cr_j3d_mode": "invalid_mode"})

    def test_jointgt_transl_c_and_direct_depth_c_align_physical_wrist(self) -> None:
        inputs, outputs, ppl = self._make_jointgt_fixture(
            dataset_ids=["egodex", "show3d"],
            weights={"transl_c": 1.0, "direct_depth_c": 1.0},
        )
        loss, loss_dict = compute_extra_incam_loss(inputs, outputs, ppl, "regression")
        torch.testing.assert_close(
            loss_dict["transl_c_loss"],
            torch.tensor(0.0),
            atol=1e-10,
            rtol=0.0,
        )
        torch.testing.assert_close(
            loss_dict["direct_depth_c_loss"],
            torch.tensor(0.0),
            atol=1e-10,
            rtol=0.0,
        )
        torch.testing.assert_close(
            loss_dict["direct_depth_c_error_mm"],
            torch.tensor(0.0),
            atol=1e-5,
            rtol=0.0,
        )

        # Shift GT physical wrist by +4 cm in Z: pred_cam gets gradient, betas do NOT
        inputs["joints_3d_c"] = inputs["joints_3d_c"].clone()
        inputs["joints_3d_c"][..., 0, 2] += 0.04
        outputs.pop("pred_mano_params_c", None)
        loss_shifted, shifted_dict = compute_extra_incam_loss(
            inputs, outputs, ppl, "regression"
        )
        self.assertGreater(float(shifted_dict["transl_c_loss"]), 1e-4)
        torch.testing.assert_close(
            shifted_dict["direct_depth_c_error_mm"],
            torch.tensor(40.0),
            atol=1e-3,
            rtol=1e-4,
        )
        loss_shifted.backward()
        self.assertIsNotNone(outputs["model_output"]["pred_cam"].grad)
        self.assertGreater(
            float(outputs["model_output"]["pred_cam"].grad.abs().sum()),
            0.0,
        )
        betas_grad = outputs["decode_dict"]["betas"].grad
        self.assertTrue(
            betas_grad is None or float(betas_grad.abs().max()) == 0.0
        )

    def test_mask_knuckles_5_masks_only_egodex_knuckles(self) -> None:
        # Perturb the 5 knuckles on EgoDex only: loss must remain identically 0
        inputs, outputs, ppl = self._make_jointgt_fixture(
            dataset_ids=["egodex", "show3d"],
            weights={"cr_j3d": 1.0},
            args={"egodex_cr_j3d_mode": "mask_knuckles_5"},
        )
        inputs["joints_3d_c"][0, :, :, list(EGODEX_KNUCKLE_JOINTS), :] += 0.25
        _, loss_dict = compute_extra_incam_loss(inputs, outputs, ppl, "regression")
        torch.testing.assert_close(
            loss_dict["cr_j3d_loss"],
            torch.tensor(0.0),
            atol=1e-12,
            rtol=0.0,
        )

        # Perturbing wrist 0 on EgoDex under mask_knuckles_5 shifts anchor -> positive loss
        inputs_w0, outputs_w0, ppl_w0 = self._make_jointgt_fixture(
            dataset_ids=["egodex"],
            weights={"cr_j3d": 1.0},
            args={"egodex_cr_j3d_mode": "mask_knuckles_5"},
        )
        inputs_w0["joints_3d_c"][0, :, :, 0, :] += 0.05
        _, w0_dict = compute_extra_incam_loss(
            inputs_w0, outputs_w0, ppl_w0, "regression"
        )
        self.assertGreater(float(w0_dict["cr_j3d_loss"]), 1e-4)

        # Perturbing the same 5 knuckles on SHOW3D IS supervised -> positive loss
        inputs_show, outputs_show, ppl_show = self._make_jointgt_fixture(
            dataset_ids=["egodex", "show3d"],
            weights={"cr_j3d": 1.0},
        )
        inputs_show["joints_3d_c"][1, :, :, list(EGODEX_KNUCKLE_JOINTS), :] += 0.25
        _, show_dict = compute_extra_incam_loss(
            inputs_show, outputs_show, ppl_show, "regression"
        )
        self.assertGreater(float(show_dict["cr_j3d_loss"]), 1e-3)

        # Under all_21, EgoDex knuckle perturbation produces positive loss
        inputs_all, outputs_all, ppl_all = self._make_jointgt_fixture(
            dataset_ids=["egodex"],
            weights={"cr_j3d": 1.0},
            args={"egodex_cr_j3d_mode": "all_21"},
        )
        inputs_all["joints_3d_c"][0, :, :, list(EGODEX_KNUCKLE_JOINTS), :] += 0.25
        _, all_dict = compute_extra_incam_loss(
            inputs_all, outputs_all, ppl_all, "regression"
        )
        self.assertGreater(float(all_dict["cr_j3d_loss"]), 1e-3)

    def test_mask_palm_6_pip_center_ignores_wrist_and_knuckles_on_egodex(self) -> None:
        inputs, outputs, ppl = self._make_jointgt_fixture(
            dataset_ids=["egodex", "show3d"],
            weights={"cr_j3d": 1.0},
            args={"egodex_cr_j3d_mode": "mask_palm_6_pip_center"},
        )
        # Corrupt all 6 palm joints (including wrist 0) on EgoDex, even setting NaN
        inputs["joints_3d_c"][0, :, :, list(EGODEX_PALM_JOINTS), :] = float("nan")
        inputs["mask"]["joint_valid_mask"][0, :, :, list(EGODEX_PALM_JOINTS)] = False
        loss, loss_dict = compute_extra_incam_loss(inputs, outputs, ppl, "regression")
        torch.testing.assert_close(
            loss_dict["cr_j3d_loss"],
            torch.tensor(0.0),
            atol=1e-12,
            rtol=0.0,
        )

        # Perturb a distal fingertip (joint 8) on EgoDex: loss > 0 and finite grads
        inputs2, outputs2, ppl2 = self._make_jointgt_fixture(
            dataset_ids=["egodex"],
            weights={"cr_j3d": 1.0},
            args={"egodex_cr_j3d_mode": "mask_palm_6_pip_center"},
        )
        inputs2["joints_3d_c"][0, :, :, list(EGODEX_PALM_JOINTS), :] += 0.5
        inputs2["joints_3d_c"][0, :, :, 8, :] += 0.06
        loss2, loss_dict2 = compute_extra_incam_loss(
            inputs2, outputs2, ppl2, "regression"
        )
        self.assertEqual(len(EGODEX_PIP_ANCHOR_JOINTS), 4)
        self.assertGreater(float(loss_dict2["cr_j3d_loss"]), 1e-5)
        loss2.backward()
        self.assertTrue(
            torch.isfinite(outputs2["decode_dict"]["hand_pose"].grad).all()
        )

    def test_mixed_mano_and_egodex_batch_preserves_mano_supervision(self) -> None:
        inputs, outputs, ppl = self._make_jointgt_fixture(
            dataset_ids=["dexycb", "egodex"],
            weights={"cr_j3d": 1.0, "transl_c": 1.0, "direct_depth_c": 1.0},
        )
        B, L = 2, 2
        inputs["mask"]["has_mano"] = torch.tensor([True, False])
        inputs["mask"]["has_joint3d"] = torch.tensor([False, True])
        mano_transl = self.decoder.compute_transl_full_cam(
            outputs["model_output"]["pred_cam"].detach(),
            inputs["bbx_xys"],
            inputs["K_fullimg"],
        )
        inputs["mano_params_c"] = {
            "pose": outputs["decode_dict"]["hand_pose"].detach().clone(),
            "shape": outputs["decode_dict"]["betas"].detach().clone(),
            "global_orient": outputs["decode_dict"]["global_orient"].detach().clone(),
            "transl": mano_transl.clone(),
        }
        # Perturb EgoDex knuckles on sample 1 -> still 0 total loss across mixed batch
        inputs["joints_3d_c"][1, :, :, list(EGODEX_KNUCKLE_JOINTS), :] += 0.3
        _, loss_dict = compute_extra_incam_loss(inputs, outputs, ppl, "regression")
        for key in ("cr_j3d_loss", "transl_c_loss", "direct_depth_c_loss"):
            torch.testing.assert_close(
                loss_dict[key],
                torch.tensor(0.0),
                atol=1e-10,
                rtol=0.0,
            )

    def test_betas_prior_applies_only_to_non_mano_samples_by_default(self) -> None:
        inputs, outputs, ppl = self._make_jointgt_fixture(
            dataset_ids=["hot3d", "egodex"],
            weights={"betas_prior": 0.5},
        )
        inputs["mask"]["has_mano"] = torch.tensor([True, False])
        inputs["mask"]["has_joint3d"] = torch.tensor([False, True])
        outputs["decode_dict"]["betas"].data[0].fill_(10.0)
        outputs["decode_dict"]["betas"].data[1].fill_(2.0)

        loss, loss_dict = compute_extra_incam_loss(inputs, outputs, ppl, "diffusion")
        torch.testing.assert_close(
            loss_dict["betas_prior_loss"],
            torch.tensor(4.0),
            atol=1e-6,
            rtol=1e-6,
        )
        loss.backward()
        betas_grad = outputs["decode_dict"]["betas"].grad
        self.assertIsNotNone(betas_grad)
        torch.testing.assert_close(
            betas_grad[0],
            torch.zeros_like(betas_grad[0]),
            atol=1e-12,
            rtol=0.0,
        )
        self.assertGreater(float(betas_grad[1].abs().sum()), 0.0)

    def test_finger_bone_losses_ignore_palm_joints_and_supervise_distal_tips(self) -> None:
        inputs, outputs, ppl = self._make_jointgt_fixture(
            dataset_ids=["egodex"],
            weights={"finger_bone_j3d": 1.0, "finger_bone_dir": 1.0},
        )
        # Corrupt all 6 palm/knuckle joints with NaN: distal bone losses stay 0
        inputs["joints_3d_c"][0, :, :, list(EGODEX_PALM_JOINTS), :] = float("nan")
        inputs["mask"]["joint_valid_mask"][0, :, :, list(EGODEX_PALM_JOINTS)] = False
        _, zero_dict = compute_extra_incam_loss(inputs, outputs, ppl, "regression")
        torch.testing.assert_close(
            zero_dict["finger_bone_j3d_loss"],
            torch.tensor(0.0),
            atol=1e-12,
            rtol=0.0,
        )
        torch.testing.assert_close(
            zero_dict["finger_bone_dir_loss"],
            torch.tensor(0.0),
            atol=1e-6,
            rtol=0.0,
        )

        # Bend distal index fingertip (joint 8): both losses > 0 and grads finite
        inputs2, outputs2, ppl2 = self._make_jointgt_fixture(
            dataset_ids=["egodex"],
            weights={"finger_bone_j3d": 1.0, "finger_bone_dir": 1.0},
        )
        inputs2["joints_3d_c"][0, :, :, 8, 1] += 0.025
        loss2, dict2 = compute_extra_incam_loss(inputs2, outputs2, ppl2, "regression")
        self.assertGreater(float(dict2["finger_bone_j3d_loss"]), 1e-6)
        self.assertGreater(float(dict2["finger_bone_dir_loss"]), 1e-4)
        self.assertGreater(float(dict2["finger_bone_angle_deg"]), 1.0)
        loss2.backward()
        self.assertTrue(
            torch.isfinite(outputs2["decode_dict"]["hand_pose"].grad).all()
        )


if __name__ == "__main__":
    unittest.main()
