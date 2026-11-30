"""Check exact cache hits and non-disruptive reuse alongside running builders."""
import fcntl
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dataset.hand_dataset import _persistent_sidecar_index
from script.reuse_sidecar_indices import reuse_sidecar_indices


class IndexReuseTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.source, self.destination, self.features = root/'old', root/'new', root/'features'
        self.features.mkdir()
        self.h5 = self.features/'1.h5'
        self.h5.touch()
        self.mapping = {'1': self.h5, 'seq_1': self.h5}
        self.kwargs = dict(kind='imgseq', dataset_name='egodex', root=self.features, split='train', candidate_dirs=[self.features])
        with patch.dict(os.environ, {'GENHAND_DATASET_INDEX_CACHE_DIR': str(self.source)}):
            _persistent_sidecar_index(**self.kwargs, builder=lambda: self.mapping)
        self.saved = next(self.source.glob('*.json'))

    def test_reused_index_is_an_exact_hit_without_opening_feature_files(self):
        report = reuse_sidecar_indices(self.destination, self.source)
        self.assertEqual(report['counts']['copied'], 1)
        self.assertEqual((self.destination/self.saved.name).read_bytes(), self.saved.read_bytes())
        def must_not_build():
            self.fail('Reused cache missed: would rescan all HDF5 files')
        with patch.dict(os.environ, {'GENHAND_DATASET_INDEX_CACHE_DIR': str(self.destination)}):
            actual = _persistent_sidecar_index(**self.kwargs, builder=must_not_build)
        self.assertEqual(actual, self.mapping)

    def test_changed_directory_is_not_reused(self):
        stat = self.features.stat()
        os.utime(self.features, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
        self.assertEqual(reuse_sidecar_indices(self.destination, self.source)['counts']['stale'], 1)
        self.assertFalse((self.destination/self.saved.name).exists())

    def test_does_not_wait_for_running_builder_or_overwrite_existing_cache(self):
        self.destination.mkdir()
        target = self.destination/self.saved.name
        with target.with_suffix('.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(reuse_sidecar_indices(self.destination, self.source)['counts']['busy'], 1)
            self.assertFalse(target.exists())
        target.write_bytes(b'owned by the running experiment')
        self.assertEqual(reuse_sidecar_indices(self.destination, self.source)['counts']['existing'], 1)
        self.assertEqual(target.read_bytes(), b'owned by the running experiment')

    def test_invalid_cache_and_missing_source_do_not_block_training(self):
        self.saved.write_text('{broken json')
        self.assertEqual(reuse_sidecar_indices(self.destination, self.source)['counts']['invalid'], 1)
        self.assertFalse((self.destination/self.saved.name).exists())
        self.assertEqual(reuse_sidecar_indices(self.destination, self.source/'missing')['counts']['copied'], 0)


if __name__ == '__main__':
    unittest.main()
