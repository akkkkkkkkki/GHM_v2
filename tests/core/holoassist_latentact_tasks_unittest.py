import argparse
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from script.prepare_holoassist_latentact_tasks import (
    action_memberships, contact_memberships, map_contact, materialize,
    select_packages, verify_view, write_json, write_jsonl,
)


class TasksSplitTest(unittest.TestCase):
    def test_duplicate_membership_and_action_leakage_rejected(self):
        with self.assertRaises(ValueError):
            contact_memberships({'tasks': {'train': [0], 'val': [0], 'test': []}})
        base = dict(video_name='v', action_start_source_frame=0,
                    action_end_source_frame=100, verb='hold', noun='cup', latentact_global_id=0)
        with self.assertRaises(ValueError):
            action_memberships([{**base, 'split': 'train'}, {**base, 'split': 'test'}])

    def test_contact_matches_containing_action_and_caption(self):
        actions = {'v': [dict(start=0, end=100, verb='hold', noun='cup', caption='hold cup')]}
        contact = dict(video_name='v', contact_start=10, contact_end=50, caption='hold cup')
        row = map_contact(contact, actions)
        self.assertEqual(row['action_start_source_frame'], 0)
        with self.assertRaises(ValueError):
            map_contact({**contact, 'caption': 'drop cup'}, actions)

    def test_materialized_view_preserves_original_package_split_and_verifies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = argparse.Namespace(output_view=root/'view', settings=root/'settings.json',
                annotation=root/'annotation.json', contact_root=root/'contacts',
                source_view=root/'clean', canonical_root=root/'canonical',
                package_root=root/'packages', yolo_root=root/'yolo', gtaug_root=root/'gtaug')
            write_json(args.settings, {'tasks': {'train':[0,3], 'val':[1,4], 'test':[2,5]}})
            write_json(args.annotation, {})
            write_json(args.contact_root/'load_order.json', {'holo': []})
            contacts = []
            for origin_index, original in enumerate(('train', 'val')):
                records = []
                for index, split in enumerate(('train', 'val', 'test')):
                    video = f'{original}_{index}'
                    join_key = f'holoassist_{original}_{index}'
                    contacts.append(dict(video_name=video, action_start_source_frame=0,
                        action_end_source_frame=90, verb='hold', noun='cup',
                        split=split, latentact_global_id=origin_index*3+index))
                    records.append(dict(seq_idx=index, video_name=video, source_fps=30,
                        fine_start_seconds=0, fine_end_seconds=3, length=90,
                        verb='hold', noun='cup', join_key=join_key, caption='hold cup'))
                    for base, filename in ((args.package_root, f'seq_{index}.h5'),
                                            (args.yolo_root, f'{join_key}.h5'),
                                            (args.gtaug_root, f'{join_key}.h5')):
                        path = base/'holoassist'/original/filename
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                write_json(args.canonical_root/f'{original}.json', {'records': records})
            write_jsonl(args.source_view/'manifests/train.jsonl',
                        [{'rel_file':f'seq_{i}.h5'} for i in range(3)])
            with patch('script.prepare_holoassist_latentact_tasks.load_contacts', return_value=contacts):
                result = materialize(args)
            self.assertEqual(result['package_counts'], {
                f'{s}_from_{o}':1 for s in ('train','val','test') for o in ('train','val')})
            path = args.output_view/'train/holoassist/val/seq_0.h5'
            self.assertEqual(path.resolve(), args.package_root/'holoassist/val/seq_0.h5')
            # Relaunch verifies the view, without loading the ~11 GB release.
            with patch('script.prepare_holoassist_latentact_tasks.load_contacts', side_effect=AssertionError):
                materialize(args)
            args.settings.write_text('{}')
            with self.assertRaises(ValueError):
                verify_view(args.output_view)

    def test_unreleased_actions_do_not_enter_train(self):
        record = dict(seq_idx=0, video_name='v', source_fps=30, fine_start_seconds=0,
                      fine_end_seconds=3, length=90, verb='hold', noun='cup',
                      join_key='holoassist_train_0', caption='hold cup')
        selected, excluded = select_packages([record], {}, {}, 'train', Path('/tmp'))
        self.assertEqual(selected, [])
        self.assertEqual(excluded[0]['reason'], 'not_in_released_tasks_actions')


if __name__ == '__main__':
    unittest.main()
