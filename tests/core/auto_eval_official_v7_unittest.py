"""Regression tests for oracle/native separation and safe keeper migration."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from script.auto_eval_official_v7 import accessible_handflow_report, keeper_row, update_metrics, METRICS_SCHEMA
from script.auto_eval_best_keeper import composite_score


class NativeWorldTest(unittest.TestCase):
    def test_global_reference_only_replaces_missing_default_not_custom_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            default = root / 'project/report.json'
            global_copy = root / 'global/report.json'
            global_copy.parent.mkdir()
            global_copy.write_text('{}')
            with patch('script.auto_eval_official_v7.DEFAULT_HANDFLOW_REPORT', default), \
                 patch('script.auto_eval_official_v7.GLOBAL_HANDFLOW_REPORT', global_copy):
                self.assertEqual(accessible_handflow_report(default), global_copy)
                custom = root / 'custom.json'
                self.assertEqual(accessible_handflow_report(custom), custom)
                default.parent.mkdir()
                default.write_text('{}')
                self.assertEqual(accessible_handflow_report(default), default)

    def setUp(self):
        self.camera = dict(mpjpe_abs_mm=20.0, mpjpe_root_relative_mm=12.0,
                           pa_mpjpe_mm=6.0, cam_accel_error_mps2=5.0,
                           w_mpjpe_mm=3.0, wa_mpjpe_mm=2.0, valid_hand_frames=10)
        self.official = dict(seqs=[str(i) for i in range(70)], aggregate=self.camera,
                             per_hand={h: self.camera for h in ('left', 'right')})
        world = dict(w_mpjpe_mm=40.0, wa_mpjpe_mm=18.0,
                     valid_hand_frames=10, w_valid_hand_frames=10, wa_valid_hand_frames=10)
        self.native = dict(schema='common70_official_v7_native_world_v1',
                           completed_sequences=70, seqs=self.official['seqs'],
                           prediction_uses_time_varying_gt_extrinsics=False,
                           metric_target='hot3d_official_v7_joints',
                           scopes={h:{n:dict(world) for n in ('ours_native_c0','handflow_native_vipe_world')}
                                   for h in ('both','left','right')})

    def row(self):
        return keeper_row(10000, Path('camera.json'), self.official, self.official,
                          Path('source.json'), {}, self.native, Path('native.json'))

    def test_keeper_uses_native_not_smaller_oracle_numbers(self):
        row = self.row()
        world = row['comparison_scopes']['both']['world_grounded_shared_yolo']
        self.assertEqual(world['ours_native_c0']['w_mpjpe_mm'], 40)
        self.assertEqual(world['handflow_native_vipe_world']['w_mpjpe_mm'], 40)
        self.assertEqual(world['ours_gt_extrinsic_projected_c0']['w_mpjpe_mm'], 3)
        self.assertEqual(world['handflow_gt_extrinsic_projected_c0']['w_mpjpe_mm'], 3)
        result = composite_score(row, metric_keys=('mpjpe','pa_mpjpe','w_mpjpe','wa_mpjpe'))
        self.assertAlmostEqual(result[0], 1.0)

    def test_rejects_different_support_or_oracle_route(self):
        self.native['scopes']['left']['ours_native_c0']['w_valid_hand_frames'] = 9
        with self.assertRaises(ValueError):
            self.row()
        self.setUp()
        self.native['prediction_uses_time_varying_gt_extrinsics'] = True
        with self.assertRaises(ValueError):
            self.row()

    def test_migration_never_promotes_old_oracle_rows_to_native(self):
        new = self.row()
        for schema in ('genhand_auto_eval_official_v7_metrics_v1', 'genhand_auto_eval_official_v7_metrics_v2'):
            with self.subTest(schema=schema), tempfile.TemporaryDirectory() as d:
                old = copy.deepcopy(new)
                old['step'] = 5000
                old.pop('native_world_validated')
                for scope in old['comparison_scopes'].values():
                    world = scope['world_grounded_shared_yolo']
                    world.pop('handflow_gt_extrinsic_projected_c0')
                    if schema.endswith('_v1'):
                        world.pop('ours_gt_extrinsic_projected_c0')
                    else:
                        world.pop('ours_native_c0')
                self.assertIsNone(composite_score(old, metric_keys=('w_mpjpe','wa_mpjpe')))
                path = Path(d)/'metrics.json'
                path.write_text(json.dumps(dict(schema=schema,reports=[old])))
                update_metrics(path,Path(d),'test',new)
                payload = json.loads(path.read_text())
                self.assertEqual(payload['schema'], METRICS_SCHEMA)
                migrated = payload['reports'][0]
                self.assertFalse(migrated['native_world_validated'])
                world = migrated['comparison_scopes']['both']['world_grounded_shared_yolo']
                self.assertNotIn('ours_native_c0',world)
                self.assertNotIn('handflow_native_vipe_world',world)
                self.assertIn('handflow_gt_extrinsic_projected_c0',world)
                self.assertIsNone(composite_score(migrated, metric_keys=('w_mpjpe','wa_mpjpe')))
                self.assertTrue(payload['reports'][1]['native_world_validated'])


if __name__ == '__main__':
    unittest.main()
