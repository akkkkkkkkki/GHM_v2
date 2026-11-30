import json
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import h5py
import numpy as np

from script.eval_metrics.shared_detector_frontend import (
    detector_device, expected_manifest, reuse_reference_detector_cache, run_detector,
    save_artifact, sha256_file,
)


class ReferenceDetectorTest(unittest.TestCase):
    def test_legacy_hopper_uses_cpu_but_modern_cuda_stays_on_gpu(self):
        runtime = Mock()
        runtime.cuda.is_available.return_value = True
        runtime.cuda.get_device_capability.return_value = (9, 0)
        runtime.__version__ = '1.13.0+cu117'
        self.assertEqual(detector_device('auto', runtime), 'cpu')
        runtime.__version__ = '2.3.0+cu121'
        self.assertEqual(detector_device('auto', runtime), 'cuda:0')
        self.assertEqual(detector_device('cpu', runtime), 'cpu')

    def test_cpu_device_is_forwarded_without_changing_tracking_settings(self):
        model = Mock()
        model.predictor = None
        result = Mock()
        result.boxes = None
        model.track.return_value = [result]
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        with patch('script.eval_metrics.shared_detector_frontend.cv2.imread', return_value=image):
            run_detector(model, [Path('frame.png')], 0.2, device='cpu')
        model.track.assert_called_once_with(image, conf=0.2, persist=True, verbose=False, device='cpu')

    def test_exact_arrays_replace_recomputed_boxes_only_for_matching_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'seq_10.h5'
            image = root / 'image.png'
            image.write_bytes(b'image identity')
            weights = root / 'detector.pt'
            weights.write_bytes(b'detector identity')
            with h5py.File(source, 'w') as handle:
                handle.attrs['length'] = 1
                handle.create_dataset('image_paths', data=np.asarray([str(image)], dtype=h5py.string_dtype()))
            arrays = {
                'boxes_xyxy': np.ones((1, 2, 4), dtype=np.float32),
                'bbx_xys': np.ones((1, 2, 3), dtype=np.float32),
                'scores': np.ones((1, 2), dtype=np.float32),
                'track_ids': np.array([[4, 8]], dtype=np.int64),
                'detection_mask': np.array([[True, False]]),
            }
            manifest = expected_manifest(source, weights, [image], 0.2)
            reference = root / 'reference'
            destination = root / 'destination'
            save_artifact(reference, arrays, manifest)
            original_sha = sha256_file(reference / 'detections.npz')
            save_artifact(destination, {**arrays, 'boxes_xyxy': arrays['boxes_xyxy'] * 20}, manifest)
            self.assertTrue(reuse_reference_detector_cache(source, destination, reference, weights))
            with np.load(destination / 'detections.npz') as actual:
                for key, value in arrays.items():
                    np.testing.assert_array_equal(actual[key], value)
            self.assertEqual(sha256_file(reference / 'detections.npz'), original_sha)
            self.assertEqual(json.loads((destination / 'manifest.json').read_text())['detector_reference_sha256'], original_sha)
            self.assertTrue(reuse_reference_detector_cache(source, destination, reference, weights))
            unchanged_sha = sha256_file(destination / 'detections.npz')
            weights.write_bytes(b'different model')
            self.assertFalse(reuse_reference_detector_cache(source, destination, reference, weights))
            self.assertEqual(sha256_file(destination / 'detections.npz'), unchanged_sha)

    def test_same_directory_is_not_copied_or_locked_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(reuse_reference_detector_cache(root/'source', root, root, root/'weights'))


if __name__ == '__main__':
    unittest.main()
