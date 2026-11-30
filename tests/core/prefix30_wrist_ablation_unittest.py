import copy
import unittest
import numpy as np
from hand_eval.generation.schema import MotionSequence
from hand_eval.generation.metrics import _latentact_30step_view
from script.evaluate_prefix30_wrist_ablation import paired_entries


class Prefix30Test(unittest.TestCase):
    def test_physical_time_not_normalized_progress(self):
        def seq(frames, fps, native):
            joints = np.zeros((frames, 2, 21, 3))
            joints[:, :, :, 0] = (np.arange(frames)/fps)[:, None, None]
            return MotionSequence(condition_id='x', method='x', rollout_id='seed_0', fps=fps,
                                  joints_m=joints, global_orient=np.tile(np.eye(3), (frames, 2, 1, 1)),
                                  hand_valid=np.ones((frames, 2), dtype=bool),
                                  object_point_m=None,
                                  metadata={'source_fps': native})
        pred, gt, times, fps = _latentact_30step_view(seq(150, 30, 24), seq(90, 30, 24), window_steps=30)
        self.assertAlmostEqual(times[-1], 29/24)
        np.testing.assert_allclose(pred.joints_m[:, 1, 0, 0], times)
        np.testing.assert_allclose(pred.joints_m, gt.joints_m)
        self.assertEqual(fps, 24)

    def test_no_silent_missing_conditions_or_checkpoint_mix(self):
        base = {'entries': [dict(adapter=a, condition_id='seq_1', method=a,
                                 gt_h5='/tmp/seq_1.h5', rollout_id='seed_0', options={})
                            for a in ['genhand_pt', 'latentact_chunk_npy']]}
        source = {'entries': [dict(adapter='genhand_pt', condition_id='seq_1', gt_h5='/tmp/seq_1.h5',
                                   method=m, rollout_id='seed_0', prediction_path='/tmp/step00380000/a.pt')
                              for m in ['ours_wrist_cfg1_ddim5', 'ours_no_wrist_cfg1_ddim5']]}
        result = paired_entries(base, [(380000, source)])
        self.assertEqual(len(result), 4)
        with self.assertRaises(ValueError):
            paired_entries(base, [(470000, source)])
        missing = copy.deepcopy(source)
        missing['entries'].pop()
        with self.assertRaises(ValueError):
            paired_entries(base, [(380000, missing)])


if __name__ == '__main__':
    unittest.main()
