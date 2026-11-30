from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from script.export_generation_contact_viewer import (
    BinaryWriter,
    camera_metadata,
    contact_distances,
    exclude_initial_hand_points,
    scene_text,
    validate_args,
)


class ExportGenerationContactViewerTest(unittest.TestCase):
    def test_rejects_nonpositive_fps(self) -> None:
        args = Namespace(
            max_display_points=1,
            fps=0,
            exclude_gt_hand_radius_mm=0,
            max_camera_z=1,
        )
        with self.assertRaisesRegex(ValueError, '--fps must be positive'):
            validate_args(args)

    def test_binary_writer_aligns_and_roundtrips_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'scene.bin'
            writer = BinaryWriter(path)
            writer.add('colors', np.asarray([[1, 2, 3]], dtype=np.uint8), np.uint8)
            writer.add('points', np.asarray([[1.5, 2.5, 3.5]], dtype=np.float32), np.float32)
            writer.write()

            payload = path.read_bytes()
            spec = writer.arrays['points']
            self.assertEqual(spec['offset'] % 4, 0)
            result = np.frombuffer(
                payload,
                dtype=np.float32,
                count=3,
                offset=spec['offset'],
            )
            np.testing.assert_allclose(result, [1.5, 2.5, 3.5])

    def test_scene_text_prefers_prediction_and_unwraps_caption(self) -> None:
        result = scene_text(
            {'caption': ['sample caption'], 'text_options': ['a', 'b']},
            {'text': 'prediction text'},
        )
        self.assertEqual(result['primary'], 'prediction text')
        self.assertEqual(result['sample_caption'], 'sample caption')
        self.assertEqual(result['options'], ['a', 'b'])

    def test_excludes_points_near_initial_gt_hand(self) -> None:
        points = np.asarray([[0, 0, 0], [0.1, 0, 0]], dtype=np.float32)
        colors = np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        gt = np.zeros((1, 2, 1, 3), dtype=np.float32)
        valid = np.asarray([[True, False]])
        filtered, filtered_colors, removed = exclude_initial_hand_points(
            points, colors, gt, valid, radius_m=0.01
        )
        self.assertEqual(removed, 1)
        np.testing.assert_allclose(filtered, [[0.1, 0, 0]])
        np.testing.assert_allclose(filtered_colors, [[0, 1, 0]])

    def test_contact_distances_respect_valid_mask(self) -> None:
        scene = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float32)
        verts = np.zeros((1, 2, 2, 3), dtype=np.float32)
        verts[0, 0, 0] = [0.01, 0, 0]
        verts[0, 0, 1] = [0.8, 0, 0]
        valid = np.asarray([[True, False]])
        distance = contact_distances(scene, verts, valid)
        np.testing.assert_allclose(distance[0, 0], [0.01, 0.2], atol=1e-6)
        self.assertTrue(np.isnan(distance[0, 1]).all())

    def test_camera_metadata_uses_raw_first_image_intrinsics(self) -> None:
        sample = {
            'K_fullimg': np.asarray(
                [[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            ),
            'first_img': np.zeros((1080, 1920, 3), dtype=np.uint8),
        }
        camera = camera_metadata(sample)
        self.assertEqual(camera['position'], [0.0, 0.0, 0.0])
        self.assertEqual(camera['look_direction'], [0.0, 0.0, 1.0])
        self.assertEqual(camera['up'], [0.0, -1.0, 0.0])
        self.assertAlmostEqual(camera['vertical_fov_deg'], 56.738, places=3)


if __name__ == '__main__':
    unittest.main()
