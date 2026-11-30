"""AMP regression checks for camera inputs and the pipeline geometry boundary.

Uses real geometry functions with a small decoder/zero wrist offset, without
loading model weights or MANO assets. Set GEOMETRY_TEST_DEVICE=cuda:4 for CUDA.
"""
import os
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch
import torch.nn as nn

from model.gen_hand import camera_relative_c0_condition
from model.hand_pipeline import (
    HandPipeline,
    _absolute_transl_c0_to_ci_wrist_consistency_terms,
    _camera_c0_to_ci_transform,
    _go_prev_pair_consistency_terms,
)
from model.network.motion_camera import build_motion_camera_projection
from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle


class _SmallDecoder(nn.Module):
    def decode(self, x):
        motion = x.reshape(*x.shape[:2], 2, 6)
        return {
            'global_orient_c0': motion[..., :3],
            'delta_global_orient_prev': motion[..., :3],
            'transl_c0': motion[..., 3:],
        }

    def get_mano_params_incam(self, decoded, camera, bbox, K):
        # A differentiable camera-head geometry operation also used on the
        # inference-only path. The real MANO implementation is not needed here.
        return {'transl': torch.einsum('bij,blhj->blhi', K, camera)}

    def mano_forward(self, hand_pose, betas, global_orient, transl):
        return {'joints': transl[..., None, :].expand(*transl.shape[:-1], 21, 3)}


def _geometry_loss(inputs, outputs, ppl, mode):
    decoded = outputs['decode_dict']
    chordal, _, _, _ = _go_prev_pair_consistency_terms(
        decoded['delta_global_orient_prev'], inputs['teacher_go'], inputs['T_w2c_raw']
    )
    _, distance_cm, _, wrist = _absolute_transl_c0_to_ci_wrist_consistency_terms(
        decoded['transl_c0'], inputs['teacher_go'], inputs['teacher_wrist'],
        inputs['pose'], inputs['betas'], inputs['T_w2c_raw'], ppl.endecoder,
    )
    wrist_loss = (wrist - inputs['teacher_wrist']).square().mean()
    # Include the camera-head path to verify its BF16 -> FP32 cast preserves
    # gradients, separately from the intentionally detached consistency teacher.
    camera_loss = (outputs['pred_mano_params_c']['transl'] - inputs['camera_target']).square().mean()
    return chordal.mean() + wrist_loss + camera_loss, {
        'geometry_chordal': chordal,
        'geometry_wrist_mm': distance_cm * 10,
    }


def _zero_loss(inputs, outputs, ppl, mode):
    return outputs['model_output']['pred_x_start'].new_zeros(()), {}


class GeometryPrecisionTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = torch.device(os.environ.get('GEOMETRY_TEST_DEVICE', 'cpu'))
        self.old_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('highest')
        aa = torch.tensor([[[.2, -.1, .05], [.25, -.08, .02], [.1, .05, -.1], [.15, .08, .04]]], device=self.device)
        self.T = torch.eye(4, device=self.device).repeat(1, 4, 1, 1)
        self.T[..., :3, :3] = axis_angle_to_matrix(aa)
        self.T[..., :3, 3] = torch.tensor([[[2.3, -1.7, .9], [2.31, -1.68, .91], [2.28, -1.65, .88], [2.32, -1.63, .86]]], device=self.device)
        self.K = torch.tensor([[[500., 0., 320.], [0., 510., 240.], [0., 0., 1.]]], device=self.device)
        self.hw = torch.tensor([[480., 640.]], device=self.device)

    def tearDown(self):
        torch.set_float32_matmul_precision(self.old_precision)

    def amp(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16)

    def test_camera_and_pairwise_projection_match_fp32_under_amp(self):
        r, t, valid = camera_relative_c0_condition(self.T)
        P, I, _ = build_motion_camera_projection(r, t, self.K, self.hw)
        with self.amp():
            rb, tb, vb = camera_relative_c0_condition(self.T)
            Pb, Ib, _ = build_motion_camera_projection(rb, tb, self.K, self.hw)
        for actual, expected in [(rb,r), (tb,t), (vb,valid), (Pb,P), (Ib,I)]:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(tb[:,0], torch.zeros_like(tb[:,0]), rtol=0, atol=1e-6)
        torch.testing.assert_close(Pb[:,1:] @ Ib[:,:-1], P[:,1:] @ I[:,:-1], rtol=0, atol=0)

    def test_invalid_camera_mask_is_preserved(self):
        T = self.T.clone()
        T[:,2] = float('nan')
        with self.amp():
            r,t,v = camera_relative_c0_condition(T)
        self.assertEqual(v.tolist(), [[True, True, False, True]])
        self.assertTrue(torch.isfinite(r).all() and torch.isfinite(t).all())
        torch.testing.assert_close(t[:,2], torch.zeros_like(t[:,2]))

    def fixture(self, perturb=False, dtype=torch.float32):
        ppl = HandPipeline.__new__(HandPipeline)
        nn.Module.__init__(ppl)
        ppl.weights = {'simple': 0.0}
        ppl.endecoder = _SmallDecoder()
        teacher_go = matrix_to_axis_angle(self.T[...,:3,:3])[:,:,None].expand(-1,-1,2,-1).contiguous()
        motion = torch.zeros(1,4,2,6,device=self.device)
        motion[...,3:] = torch.tensor([.25,-.125,.75],device=self.device)
        R,t,_ = _camera_c0_to_ci_transform(self.T,motion)
        wrist = torch.einsum('blij,blhj->blhi',R,motion[...,3:])+t[:,:,None]
        if perturb:
            motion[...,0] = .03125
            motion[...,4] += .03125
        x = motion.reshape(1,4,12).to(dtype).detach().requires_grad_()
        cam = torch.tensor([1.,.125,.25],device=self.device).expand(1,4,2,3).clone().to(dtype).requires_grad_()
        inputs = dict(T_w2c_raw=self.T, teacher_go=teacher_go, teacher_wrist=wrist,
                      mask={'hand_valid_mask':torch.ones(1,4,2,device=self.device,dtype=torch.bool)},
                      pose=torch.zeros(1,4,2,45,device=self.device), betas=torch.zeros(1,4,2,10,device=self.device),
                      K_fullimg=self.K, bbx_xys=torch.tensor([320.,240.,100.],device=self.device).expand(1,4,2,3),
                      camera_target=torch.zeros(1,4,2,3,device=self.device))
        output = {'pred_x_start':x, 'pred_cam':cam, 't':torch.tensor([999],device=self.device)}
        return ppl,inputs,output

    def run_pipeline(self, amp, perturb=False, dtype=torch.float32, compute_loss=True):
        ppl,inputs,raw = self.fixture(perturb=perturb,dtype=dtype)
        with patch('model.hand_pipeline.compute_extra_incam_loss', _geometry_loss), \
             patch('model.hand_pipeline.compute_extra_global_loss', _zero_loss), \
             patch('model.hand_pipeline.compute_extra_anatomy_loss', _zero_loss):
            with self.amp() if amp else nullcontext():
                result = ppl._decode_and_compute_losses(inputs,raw,'diffusion',compute_loss)
        return result,raw

    def test_exact_consistency_does_not_acquire_amp_residuals(self):
        reference,_ = self.run_pipeline(False)
        actual,_ = self.run_pipeline(True)
        for key in ['geometry_chordal','geometry_wrist_mm','loss']:
            torch.testing.assert_close(actual[key],reference[key],rtol=0,atol=0)
        self.assertLess(float(actual['geometry_wrist_mm'].max()),1e-4)
        self.assertLess(float(actual['geometry_chordal'].max()),1e-6)

    def test_geometry_gradients_match_fp32(self):
        reference,ref_raw = self.run_pipeline(False,perturb=True)
        actual,raw = self.run_pipeline(True,perturb=True)
        reference['loss'].backward()
        actual['loss'].backward()
        for key in ['pred_x_start','pred_cam']:
            self.assertTrue(torch.isfinite(raw[key].grad).all())
            self.assertGreater(float(raw[key].grad.abs().max()),0)
            torch.testing.assert_close(raw[key].grad,ref_raw[key].grad,rtol=0,atol=0)

    def test_bf16_predictions_preserve_gradients_and_caller_mapping(self):
        actual,raw = self.run_pipeline(True,perturb=True,dtype=torch.bfloat16)
        reference,ref_raw = self.run_pipeline(False,perturb=True)
        actual['loss'].backward()
        reference['loss'].backward()
        torch.testing.assert_close(actual['loss'],reference['loss'],rtol=0,atol=0)
        for key in ['pred_x_start','pred_cam']:
            self.assertEqual(raw[key].dtype,torch.bfloat16)
            self.assertEqual(actual['model_output'][key].dtype,torch.float32)
            torch.testing.assert_close(raw[key].grad,ref_raw[key].grad.to(torch.bfloat16),rtol=0,atol=0)
        self.assertIs(actual['model_output']['t'],raw['t'])

    def test_inference_decode_has_same_precision_boundary(self):
        actual,_ = self.run_pipeline(True,dtype=torch.bfloat16,compute_loss=False)
        reference,_ = self.run_pipeline(False,compute_loss=False)
        self.assertNotIn('loss',actual)
        torch.testing.assert_close(actual['pred_mano_params_c']['transl'],reference['pred_mano_params_c']['transl'],rtol=0,atol=0)

    def test_fullbig_opt_out_preserves_original_amp_decode_and_gradients(self):
        ppl, inputs, raw = self.fixture(dtype=torch.bfloat16)
        ppl.args = {'geometry_loss_fp32': False}
        with self.amp():
            expected = ppl._decode_and_compute_losses_impl(inputs, raw, 'regression', False)
            actual = ppl._decode_and_compute_losses(inputs, raw, 'regression', False)
        self.assertIs(actual['model_output'], raw)
        camera = actual['pred_mano_params_c']['transl']
        self.assertEqual(camera.dtype, torch.bfloat16)
        torch.testing.assert_close(camera, expected['pred_mano_params_c']['transl'], rtol=0, atol=0)
        camera.float().square().mean().backward()
        self.assertTrue(torch.isfinite(raw['pred_cam'].grad).all())
        self.assertGreater(float(raw['pred_cam'].grad.abs().max()), 0)

    def test_fullbig_camera_condition_uses_original_autocast_context(self):
        from model.gen_hand import _camera_relative_c0_condition_impl
        with self.amp():
            expected = _camera_relative_c0_condition_impl(self.T)
            actual = camera_relative_c0_condition(self.T, force_fp32=False)
            protected = camera_relative_c0_condition(self.T)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        self.assertGreater(float((actual[1] - protected[1]).abs().max()), 0)


if __name__ == '__main__':
    unittest.main()
