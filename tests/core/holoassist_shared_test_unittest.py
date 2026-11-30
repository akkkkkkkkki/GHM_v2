"""Checks that prevent temporal leakage or changed pseudo-GT in the shared set."""
import unittest
import json
import tempfile
from pathlib import Path
import h5py
import numpy as np

from script.prepare_holoassist_shared_test import overlap_rows, camera_filter
from script.pack_holoassist_shared_test import validate_text_cache


class SharedTestSelectionTests(unittest.TestCase):
    def test_same_video_disjoint_frames_allowed(self):
        train = {"v": [{"rel_file": "train.h5", "action_start_source_frame": 10,
                        "action_end_source_frame": 20}]}
        self.assertEqual(overlap_rows({"video_name": "v", "contact_start": 40}, train), [])

    def test_shared_boundary_and_partial_overlap_are_rejected(self):
        train = {"v": [{"rel_file": "train.h5", "action_start_source_frame": 60,
                        "action_end_source_frame": 80}]}
        for start in (31, 50, 80):
            self.assertEqual(overlap_rows({"video_name": "v", "contact_start": start}, train), ["train.h5"])
        self.assertEqual(overlap_rows({"video_name": "v", "contact_start": 30}, train), [])

    def test_same_frame_numbers_in_another_video_do_not_overlap(self):
        train = {"other": [{"rel_file": "train.h5", "action_start_source_frame": 0,
                            "action_end_source_frame": 100}]}
        self.assertEqual(overlap_rows({"video_name": "v", "contact_start": 20}, train), [])

    def test_resampling_frame_outside_annotation_is_also_protected(self):
        train = {"v": [{"rel_file": "train.h5", "action_start_source_frame": 60,
                        "action_end_source_frame": 80, "training_first_source_frame": 59,
                        "training_last_source_frame": 81}]}
        self.assertEqual(overlap_rows({"video_name": "v", "contact_start": 30}, train), ["train.h5"])

    def test_camera_filter_uses_whole_released_action(self):
        camera = np.zeros((50, 3))
        camera[40, 2] = 2
        self.assertFalse(camera_filter(camera, np.zeros(3), np.ones(3)))
        self.assertTrue(camera_filter(camera[:30], np.zeros(3), np.ones(3)))

    def test_completed_text_encoding_removes_stale_flag(self):
        with tempfile.TemporaryDirectory() as folder, h5py.File(Path(folder) / "sample.h5", "w") as handle:
            handle.create_dataset("text_options", data=["open lid"], dtype=h5py.string_dtype())
            handle.create_dataset("text_embeds", data=np.zeros((1, 77, 1024), np.float32))
            handle.attrs["text_embed_metadata"] = json.dumps({
                "source_kind": "recomputed_from_h5_text_options", "source_texts": ["open lid"]})
            validate_text_cache(handle)
            handle.attrs["text_embeds_stale"] = True
            with self.assertRaisesRegex(ValueError, "pending"):
                validate_text_cache(handle)
            del handle.attrs["text_embeds_stale"]
            handle["text_options"][0] = "close lid"
            with self.assertRaisesRegex(ValueError, "provenance"):
                validate_text_cache(handle)


if __name__ == "__main__":
    unittest.main()
