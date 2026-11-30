import fcntl
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dataset.batching import load_lengths_for_hand_dataset
from dataset.hand_dataset import _package_files_cached
from script.reuse_sequence_lengths import reuse_sequence_lengths


class LengthReuseTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source, self.target, self.data = root/'old', root/'new', root/'data/train'
        self.source.mkdir()
        self.data.mkdir(parents=True)
        self.files = [self.data/'seq_0.h5', self.data/'seq_1.h5']
        for p in self.files:
            p.touch()
        self.name = 'fixture_train.jsonl'
        self.old = self.source/self.name
        self.old.write_text(''.join(json.dumps({'idx': i, 'rel_file': p.name, 'length': n})+'\n' for i, (p,n) in enumerate(zip(self.files,[300,125]))))
        self.sources = [{'name': 'fixture', 'data_dir': str(self.data)}]
        _package_files_cached.cache_clear()
        self.addCleanup(_package_files_cached.cache_clear)

    def reuse(self, sources=None):
        return reuse_sequence_lengths(self.target, sources or self.sources, source=self.source, reference_sources=self.sources)

    def test_real_loader_uses_reused_lengths_without_reading_hdf5(self):
        self.assertEqual(self.reuse()['counts']['copied'], 1)
        dataset = SimpleNamespace(files=self.files, dataset_name='fixture', package_split='train', mode='train')
        with patch('dataset.batching.SEQUENCE_LENGTH_CACHE_DIR', self.target), patch('dataset.batching.read_sample_length', side_effect=AssertionError('Reopened HDF5')):
            self.assertEqual(load_lengths_for_hand_dataset(dataset), [300,125])

    def test_newer_package_and_changed_file_list_are_rejected(self):
        stat = self.files[0].stat()
        os.utime(self.files[0], ns=(stat.st_atime_ns,self.old.stat().st_mtime_ns+1000000000))
        self.assertEqual(self.reuse()['counts']['changed'], 1)
        self.files[1].unlink()
        _package_files_cached.cache_clear()
        self.assertEqual(self.reuse()['counts']['incompatible'], 1)

    def test_same_names_from_another_data_root_are_not_reused(self):
        other = self.data.parent/'other/train'
        other.mkdir(parents=True)
        for p in self.files:
            (other/p.name).touch()
        self.assertEqual(self.reuse([{'name': 'fixture', 'data_dir': str(other)}])['counts']['incompatible'], 1)

    def test_running_builder_and_existing_cache_are_left_intact(self):
        self.target.mkdir()
        target = self.target/self.name
        with target.with_suffix('.jsonl.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.reuse()['counts']['busy'], 1)
            self.assertFalse(target.exists())
        target.write_bytes(b'current builder owns this')
        self.assertEqual(self.reuse()['counts']['existing'], 1)
        self.assertEqual(target.read_bytes(),b'current builder owns this')


if __name__ == '__main__':
    unittest.main()
