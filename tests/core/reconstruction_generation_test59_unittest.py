"""Check mean-sample conclusions and fail-closed sampling support."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from script.run_reconstruction_generation_test59 import summarize


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.records = [dict(condition_id=f'seq_{i}', source_video_group='same_video',
                             in_old_training_manifest=False, old_runs_video_holdout=True) for i in range(2)]
        self.audit = {'counts': {'all59_diagnostic': 2, 'video_holdout8': 2}, 'limitations': []}
        self.report = {'conditions': []}
        keys = ['trajectory_mean_mm', 'joint_global_mean_mm', 'pose_root_relative_mean_mm', 'global_orient_mean_deg']
        for method, vals in [('diffusion_only', [0., 20.]), ('mixed', [6., 6.])]:
            for record in self.records:
                self.report['conditions'].append(dict(method=method, condition_id=record['condition_id'],
                    rollouts=[dict(rollout_id=f'seed_{s}', trajectory={'aggregate': {'trajectory_dtw_mm': v}})
                              for s, v in enumerate(vals)],
                    diversity={'available': True, 'pair_count': 1,
                               **{key: {'count': 1, 'mean': 3.} for key in keys}}))

    def test_mean_not_best_and_source_video_cluster(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            summarize(self.report, self.records, [0, 1], self.audit, out)
            rows = json.loads((out / 'paired_mean_sample_summary.json').read_text())['comparisons']
            row = next(r for r in rows if r['metric'] == 'trajectory_dtw_mm')
            self.assertEqual(row['diffusion_only'], 10.)
            self.assertEqual(row['mixed'], 6.)
            self.assertEqual(row['gain'], 4.)
            self.assertEqual(row['ci95'], [4., 4.])
            self.assertEqual(row['videos'], 1)
            self.assertEqual(row['n'], 2)

    def test_missing_seed_rejected(self):
        report = copy.deepcopy(self.report)
        report['conditions'][0]['rollouts'].pop()
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, 'seed'):
            summarize(report, self.records, [0, 1], self.audit, Path(directory))

    def test_incomplete_diversity_rejected(self):
        report = copy.deepcopy(self.report)
        report['conditions'][0]['diversity']['pair_count'] = 0
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, 'diversity'):
            summarize(report, self.records, [0, 1], self.audit, Path(directory))


if __name__ == '__main__':
    unittest.main()
