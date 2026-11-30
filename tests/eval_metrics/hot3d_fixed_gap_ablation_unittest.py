"""CPU protocol/geometry/leakage checks. No networks or training are loaded."""
import copy
from types import SimpleNamespace
import unittest

import torch

from script.eval_metrics.eval_hot3d_fixed_gap_ablation import (
    aggregate, choose_segments, controlled_sample, c0_translation_to_camera,
    infer_joints, protocol_masks, score,
)


def raw_sample(length=80):
    return {'length': length, 'bbx_xys': torch.ones(length, 2, 3),
            'kp2d': torch.ones(length, 2, 21, 3),
            'mano_params_c': {'hand_pose': torch.ones(length, 2, 45), 'betas': torch.ones(length, 2, 10),
                              'global_orient': torch.ones(length, 2, 3), 'transl': torch.ones(length, 2, 3)},
            'mano_params_w': {'hand_pose': torch.ones(length, 2, 45), 'betas': torch.ones(length, 2, 10),
                              'global_orient': torch.ones(length, 2, 3), 'transl': torch.ones(length, 2, 3)},
            'joints_3d_c': torch.ones(length, 2, 21, 3),
            'mask': {'hand_valid_mask': torch.ones(length, 2, dtype=torch.bool), 'has_mano': True},
            'T_w2c_raw': torch.eye(4).repeat(length, 1, 1), 'first_img': torch.ones(2, 2, 3),
            'encoded_text': torch.ones(5, 4)}


class FixedGapTests(unittest.TestCase):
    def test_nested_lengths_deterministic_independent_of_model(self):
        eligible = torch.ones(150, 2, dtype=torch.bool)
        first, excluded = choose_segments(eligible, '10', 22)
        self.assertEqual(first, choose_segments(eligible, '10', 22)[0])
        self.assertEqual(excluded, [])
        for family in first:
            masks = []
            for segment in family['segments']:
                missing, scopes = protocol_masks(eligible, family, segment)
                self.assertEqual(int(missing.sum()), segment['gap'])
                self.assertFalse(bool((scopes['missing'] & scopes['visible']).any()))
                self.assertTrue(torch.equal(scopes['missing'] | scopes['visible'], scopes['all']))
                self.assertFalse(bool(missing[:, 1-family['hand']].any()))
                masks.append(missing)
            self.assertFalse(bool((masks[0] & ~masks[1]).any()))
            self.assertFalse(bool((masks[1] & ~masks[2]).any()))

    def test_short_or_naturally_missing_hands_excluded_for_all_lengths(self):
        eligible = torch.ones(150, 2, dtype=torch.bool)
        eligible[::40, 1] = False
        families, excluded = choose_segments(eligible, '11', 22)
        self.assertEqual([x['hand'] for x in families], [0])
        self.assertEqual(excluded[0]['hand'], 1)
        self.assertEqual(choose_segments(torch.ones(69, 2), '12', 22)[0], [])

    def test_gap_must_be_fully_observed_and_valid(self):
        eligible = torch.ones(80, 2, dtype=torch.bool)
        eligible[12, 0] = False
        with self.assertRaisesRegex(ValueError, 'Invalid frozen gap'):
            protocol_masks(eligible, {'hand': 0}, {'gap': 15, 'start': 10, 'end': 25})

    def test_clear_values_flags_and_gt_without_mutating_raw(self):
        raw = raw_sample(); original = copy.deepcopy(raw)
        observed = torch.ones(80, 2, dtype=torch.bool); observed[0, 1] = False
        missing = torch.zeros_like(observed); missing[10:25, 0] = True
        result = controlled_sample(raw, torch.ones(80, 2, 3), torch.ones(80, 2, 8), observed, missing)
        hidden = missing | ~observed
        self.assertFalse(bool(result['f_imgseq'][hidden].any()))
        self.assertFalse(bool(result['bbx_xys'][hidden].any()))
        self.assertTrue(bool(result['f_imgseq'][~hidden].eq(1).all()))
        for k in ('has_bbx_mask', 'has_f_imgseq_mask'):
            self.assertTrue(torch.equal(result['mask'][k], ~hidden))
        self.assertFalse(bool(result['kp2d'].any()))
        self.assertTrue(bool(torch.isnan(result['wrist']).all()))
        self.assertFalse(result['mask']['has_mano'])
        self.assertFalse(bool(result['mask']['has_mano0_mask'].any()))
        self.assertFalse(bool(result['mano_params_c']['transl'].any()))
        self.assertNotIn('encoded_text', result)
        torch.testing.assert_close(result['T_w2c_raw'], original['T_w2c_raw'])
        torch.testing.assert_close(result['first_img'], original['first_img'])
        torch.testing.assert_close(raw['mano_params_c']['transl'], original['mano_params_c']['transl'])

    def test_c0_translation_uses_relative_camera_not_world_origin(self):
        ext = torch.eye(4).repeat(2, 1, 1)
        ext[0, 0, 3] = 8
        ext[1, 0, 3] = 10
        xyz = torch.ones(2, 2, 3)
        out = c0_translation_to_camera(xyz, ext)
        torch.testing.assert_close(out[0], xyz[0])
        torch.testing.assert_close(out[1], xyz[1] + torch.tensor([2., 0., 0.]))

    def test_score_counts_mask_not_prediction_visibility(self):
        gt = torch.randn(80, 2, 21, 3)*.02
        pred = gt + torch.tensor([.01, 0., 0.])
        mask = torch.zeros(80, 2, dtype=torch.bool); mask[10:25, 0] = True
        metrics = score(pred, gt, mask)
        self.assertEqual(metrics['hand_frames'], 15)
        self.assertAlmostEqual(metrics['mpjpe_abs_mm'], 10, places=4)
        self.assertLess(metrics['pa_mpjpe_mm'], 1e-3)
        pred[0, 1] = float('nan')  # Outside fixed scope does not change it.
        self.assertAlmostEqual(score(pred, gt, mask)['mpjpe_abs_mm'], 10, places=4)
        pred[10, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'refusing to drop'):
            score(pred, gt, mask)

    def test_aggregate_is_frame_weighted(self):
        a = {k: 2. for k in ('mpjpe_abs_mm', 'pa_mpjpe_mm', 'mpjpe_root_relative_mm', 'wrist_l2_mm')}
        b = {k: 6. for k in a}
        result = aggregate([{**a, 'hand_frames': 3}, {**b, 'hand_frames': 1}])
        self.assertEqual(result['mpjpe_abs_mm'], 3)
        self.assertEqual(result['hand_frames'], 4)

    def test_regression_adapter_uses_native_translation_without_crop_decode(self):
        length = 80
        observed = torch.ones(length, 2, dtype=torch.bool); observed[10:25, 0] = False
        sample = controlled_sample(raw_sample(), torch.ones(length, 2, 3), torch.ones(length, 2, 8), observed, torch.zeros_like(observed))
        def prepare(batch, mode):
            batch['mano0_valid'] = torch.zeros(1, 2, dtype=torch.bool)
        def masks(batch, **_):
            batch['condition_mask'] = {'has_f_imgseq_input_mask': batch['mask']['has_f_imgseq_mask'],
                'has_cliffcam_input_mask': batch['mask']['has_bbx_mask'], 'has_wrist_input_mask': batch['mask']['has_wrist_mask']}
            return batch
        def decode(_):
            return {'transl_c0': torch.ones(1, length, 2, 3), 'global_orient_c': torch.zeros(1, length, 2, 3),
                    'hand_pose': torch.zeros(1, length, 2, 45), 'betas': torch.zeros(1, length, 2, 10)}
        def geometry(**kw):
            return {'joints': kw['transl'][..., None, :].expand(-1, -1, -1, 21, -1),
                    'verts': kw['transl'][..., None, :].expand(-1, -1, -1, 778, -1)}
        model = SimpleNamespace(model_cfg={}, prepare_batch=prepare, create_condition_mask=masks,
            endecoder=SimpleNamespace(decode=decode, mano_forward=geometry),
            pipeline=SimpleNamespace(diffusion=SimpleNamespace(forward_regression_test=lambda _: {'pred_x_start': None})))
        joints = infer_joints(model, sample, observed, torch.device('cpu'))
        torch.testing.assert_close(joints, torch.ones(length, 2, 21, 3))

    def test_real_condition_builder_keeps_hidden_hand_out(self):
        from script.joint_infill_training_unittest import fixture, mask_config
        model, batch = fixture()
        model.eval()
        model.camera_condition_noise_rot6d_std = 0.0
        model.camera_condition_noise_translation_std = 0.0
        model.camera_condition_noise_seed = 0
        model.model_cfg.update(disable_mano0_in_reconstruction=True, disable_wrist_in_reconstruction=True,
                               disable_kp2d_in_reconstruction=True)
        batch['mode'] = 'reconstruction'
        batch['mask']['has_f_imgseq_mask'][:, 1:3, 0] = False
        batch['mask']['has_bbx_mask'][:, 1:3, 0] = False
        batch['f_imgseq'][:, 1:3, 0] = 0
        batch['bbx_xys'][:, 1:3, 0] = 0
        model.prepare_batch(batch, mode=None)
        batch = model.create_condition_mask(batch, mask_config(), mode=None, train=False)
        self.assertFalse(bool(batch['condition_mask']['has_f_imgseq_input_mask'][:, 1:3, 0].any()))
        self.assertFalse(bool(batch['condition_mask']['has_cliffcam_input_mask'][:, 1:3, 0].any()))
        self.assertFalse(bool(batch['condition_mask']['has_wrist_input_mask'].any()))


if __name__ == '__main__':
    unittest.main()
