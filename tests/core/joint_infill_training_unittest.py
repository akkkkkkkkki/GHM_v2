from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from model.hand_pipeline import (
    _transl_c0_diffusion_timestep_weights,
    compute_extra_global_loss,
)
from script.config_utils import ROOT_DIR, maybe_merge_experiment_config
from script.relative_camera_regularization_unittest import (
    _DropExistenceChannel,
    _PadCameraFeature,
    _make_four_sequence_batch,
    _make_model,
    _mask_config,
)

BASE_EXPERIMENT = "0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0"
EXPERIMENT = "0913_xperience_holoassist_delta_go_joint_infill"


def experiment_config(name=EXPERIMENT):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT_DIR / "conf")):
        defaults = compose(config_name="config")
    return maybe_merge_experiment_config(defaults, name)


def fixture():
    # Exercise real prepare -> bbox features -> input masking -> condition fusion,
    # with small embedders instead of loading MANO/image/scene models.
    model = _make_model()
    model.pipeline.args.in_attr.extend(["f_cliffcam", "wrist"])
    model.condition_source["image"].append("f_cliffcam")
    model.condition_source["2d"].append("wrist")
    model.cliffcam_embedder = _PadCameraFeature(0, 3)
    model.wrist_embedder = _PadCameraFeature(3, 2)
    for key in ("f_cliffcam", "wrist"):
        model.cond_exists_embedder[key] = _DropExistenceChannel()
    batch = _make_four_sequence_batch()
    batch["is_reconstruction_source"] = torch.tensor([False, True, False, True])
    batch["f_imgseq"].fill_(1.0)
    batch["bbx_xys"] = torch.tensor([320.0, 240.0, 100.0]).repeat(4, 4, 2, 1)
    batch["K_fullimg"] = torch.tensor(
        [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
    ).repeat(4, 1, 1)
    batch["wrist"] = torch.ones(4, 4, 2, 2)
    batch["mask"]["has_wrist_mask"] = torch.ones(4, 4, 2, dtype=torch.bool)
    batch["mask"]["has_bbx_mask"].fill_(True)
    # One naturally unavailable detection outside the artificial gaps.
    batch["mask"]["has_bbx_mask"][2, 0, 0] = False
    batch["mask"]["has_f_imgseq_mask"][2, 0, 0] = False
    return model, batch


def mask_config(joint=True):
    cfg = _mask_config(no_text_regression=0.0, no_text_diffusion=0.0)
    cfg["f_imgseq_span_mask"] = {
        mode: {
            "drop_prob": 1.0,
            "hand_mode": "random_hand",
            "sample_scope": "no_text",
            **({"mask_cliffcam": True, "mask_wrist": True} if joint else {}),
        }
        for mode in ("regression", "diffusion")
    }
    return cfg


def fixed_span(cfg, original, length, eligible_mask=None):
    assert eligible_mask.tolist() == [False, True, True, True]
    keep = torch.ones_like(original)
    keep[1:3, 1:3, 1] = False
    keep[3, :2, 0] = False
    return keep


class JointInfillMaskTest(unittest.TestCase):
    def test_joint_masks_preserve_gt_availability_camera_and_other_hand(self):
        for mode in ("regression", "diffusion"):
            with self.subTest(mode=mode):
                model, batch = fixture()
                original = copy.deepcopy(batch)
                model.generate_f_imgseq_span_mask = fixed_span
                model.prepare_batch(batch, mode=mode)
                target = batch["target_x"].clone()
                camera = batch["f_cam_tvel"].clone()
                batch["scene_tokens"] = torch.ones(4, 2, 2, 3)
                output = model.create_condition_mask(batch, mask_config(), mode, train=True)
                masks = output["condition_mask"]
                keep = fixed_span(None, torch.ones(4, 4, 2, dtype=torch.bool), None,
                                  torch.tensor([False, True, True, True]))
                torch.testing.assert_close(masks["has_f_imgseq_input_mask"],
                                           original["mask"]["has_f_imgseq_mask"] & keep)
                torch.testing.assert_close(masks["has_cliffcam_input_mask"],
                                           original["mask"]["has_bbx_mask"] & keep)
                torch.testing.assert_close(masks["has_wrist_input_mask"], keep)
                # Recon sample keeps hidden supervision; stripped-text generation
                # follows its existing input-gated camera supervision policy.
                self.assertTrue(bool(masks["has_f_imgseq_supervision_mask"][1].all()))
                self.assertFalse(bool(masks["has_f_imgseq_supervision_mask"][2, 1:3, 1].any()))
                for key, value in original["mask"].items():
                    torch.testing.assert_close(output["mask"][key], value)
                torch.testing.assert_close(output["bbx_xys"], original["bbx_xys"])
                torch.testing.assert_close(output["target_x"], target)
                torch.testing.assert_close(output["motion"], target)
                torch.testing.assert_close(output["f_cam_tvel"], camera)
                self.assertTrue(bool(output["scene_tokens"].eq(1).all()))

    def test_hidden_raw_inputs_cannot_change_fused_condition_but_visible_inputs_can(self):
        for mode in ("regression", "diffusion"):
            for joint in (False, True):
                for key in ("bbx_xys", "f_imgseq", "wrist"):
                    with self.subTest(mode=mode, joint=joint, key=key):
                        def run(perturb_at=None):
                            model, batch = fixture()
                            model.generate_f_imgseq_span_mask = fixed_span
                            if perturb_at is not None:
                                batch[key][perturb_at] += 20.0
                            model.prepare_batch(batch, mode=mode)
                            return model.create_condition_mask(
                                batch, mask_config(joint), mode, train=True
                            )["f_cond"]
                        reference = run()
                        hidden = run((1, 1, 1))
                        if joint or key == "f_imgseq":
                            torch.testing.assert_close(hidden, reference)
                        else:
                            self.assertFalse(torch.equal(hidden, reference))
                        self.assertFalse(torch.equal(run((1, 0, 1)), reference))

    def test_both_hand_spans_broadcast_from_frame_masks_and_respect_lengths(self):
        model, batch = fixture()
        batch["mask"]["has_f_imgseq_mask"] = torch.ones(4, 4, dtype=torch.bool)
        batch["length"] = torch.tensor([4, 2, 0, 3])
        model.prepare_batch(batch, mode="regression")
        cfg = mask_config()
        cfg["f_imgseq_span_mask"]["regression"].update(
            hand_mode="both", min_drop_nframes=10, max_drop_nframes=10
        )
        output = model.create_condition_mask(batch, cfg, "regression", train=True)
        keep = torch.ones(4, 4, 2, dtype=torch.bool)
        keep[1, :2] = False
        keep[3, :3] = False
        torch.testing.assert_close(output["condition_mask"]["has_f_imgseq_input_mask"], keep)
        torch.testing.assert_close(output["condition_mask"]["has_cliffcam_input_mask"],
                                   batch["mask"]["has_bbx_mask"] & keep)

    def test_regression_gap_does_not_persist_in_diffusion_or_inference(self):
        model, batch = fixture()
        model.generate_f_imgseq_span_mask = fixed_span
        model.prepare_batch(batch, mode="regression")
        model.create_condition_mask(batch, mask_config(), "regression", train=True)
        del model.generate_f_imgseq_span_mask
        cfg = mask_config()
        cfg["f_imgseq_span_mask"]["diffusion"]["drop_prob"] = 0.0
        model.prepare_batch(batch, mode="diffusion")
        output = model.create_condition_mask(batch, cfg, "diffusion", train=True)
        torch.testing.assert_close(output["condition_mask"]["has_cliffcam_input_mask"],
                                   batch["mask"]["has_bbx_mask"])
        output = model.create_condition_mask(batch, mask_config(), "diffusion", train=False)
        torch.testing.assert_close(output["condition_mask"]["has_f_imgseq_input_mask"],
                                   batch["mask"]["has_f_imgseq_mask"])


class JointInfillRecipeTest(unittest.TestCase):
    def test_only_intended_changes_over_0910_delta_go(self):
        base = experiment_config(BASE_EXPERIMENT)
        cfg = experiment_config()
        self.assertEqual(cfg.model.pipeline.endecoder.encode_type, "cam0_prev_go_abs_transl")
        self.assertEqual(cfg.model.pipeline.args.weights.global_orient_c0_chordal, 0)
        self.assertEqual(cfg.model.pipeline.args.weights.global_orient_c0_rollout_chordal,
                         0.0083333333)
        self.assertEqual(list(cfg.model.pipeline.args.go_c0_rollout_modes),
                         ["regression", "diffusion"])
        self.assertTrue(cfg.model.model_cfg.disable_wrist_in_reconstruction)
        self.assertTrue(cfg.model.model_cfg.disable_mano0_in_reconstruction)
        changes = {
            "model.pipeline.args.go_c0_rollout_modes": ["regression", "diffusion"],
            "model.pipeline.args.transl_c0_diffusion_timestep_weight.enabled": False,
        }
        for mode in ("regression", "diffusion"):
            for key in ("mask_cliffcam", "mask_wrist"):
                changes[f"model.model_cfg.condition_mask.f_imgseq_span_mask.{mode}.{key}"] = True
                self.assertTrue(cfg.model.model_cfg.condition_mask.f_imgseq_span_mask[mode][key])
        for path, value in changes.items():
            self.assertEqual(OmegaConf.select(cfg, path), value)
            OmegaConf.update(cfg, path, OmegaConf.select(base, path), merge=False)
        self.assertEqual(cfg, base)

    def test_delta_go_rollout_and_absolute_transl_have_gradients_in_hidden_frames(self):
        cfg = experiment_config()
        gt_go = torch.zeros(2, 3, 2, 3)
        gt_transl = torch.zeros_like(gt_go)
        pose = torch.zeros(2, 3, 2, 45)
        betas = torch.zeros(2, 3, 2, 10)
        inputs = {
            "mask": {"hand_valid_mask": torch.ones(2, 3, 2, dtype=torch.bool)},
            "condition_mask": {
                "has_f_imgseq_input_mask": torch.zeros(2, 3, 2, dtype=torch.bool),
                "has_f_imgseq_supervision_mask": torch.zeros(2, 3, 2, dtype=torch.bool),
            },
            "T_w2c_raw": torch.eye(4).repeat(2, 3, 1, 1),
            "mano_params_w": {"global_orient": gt_go, "transl": gt_transl,
                              "pose": pose, "shape": betas},
            "mano_params_c": {"global_orient": gt_go},
        }
        pipeline = SimpleNamespace(
            args=cfg.model.pipeline.args,
            # Isolate the two real root loss branches with the recipe's weights.
            weights={key: cfg.model.pipeline.args.weights[key] for key in (
                "global_orient_c0_chordal", "global_orient_c0_rollout_chordal", "transl_c0"
            )},
            endecoder=SimpleNamespace(
                get_offset_aware_mano_params_c0=lambda *a, **kw: (gt_go, gt_transl)
            ),
        )
        for mode in ("regression", "diffusion"):
            pred_go = torch.full_like(gt_go, 0.1, requires_grad=True)
            pred_transl = torch.full_like(gt_transl, 0.1, requires_grad=True)
            output = {"decode_dict": {
                "hand_pose": pose, "betas": betas,
                "delta_global_orient_prev": pred_go, "transl_c0": pred_transl,
            }, "model_output": {"t_ratio": torch.tensor([0.0, 1.0])}}
            loss, terms = compute_extra_global_loss(inputs, output, pipeline, mode=mode)
            self.assertGreater(float(terms["global_orient_c0_rollout_chordal_loss"]), 0)
            self.assertGreater(float(terms["transl_c0_loss"]), 0)
            self.assertIsNone(_transl_c0_diffusion_timestep_weights(
                output, pipeline, mode, 2, torch.device("cpu")
            ))
            loss.backward()
            for pred in (pred_go, pred_transl):
                self.assertTrue(bool(torch.isfinite(pred.grad).all()))
                # The first delta rotation is unused: rollout starts at an
                # anchor, whereas translation is absolute at every frame.
                valid_grad = pred.grad[:, 1:] if pred is pred_go else pred.grad
                self.assertTrue(bool(valid_grad.abs().sum(-1).gt(0).all()))
                torch.testing.assert_close(pred.grad[0], pred.grad[1])


if __name__ == "__main__":
    unittest.main()
