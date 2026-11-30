from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from script.build_holoassist_latentact_action_start import (
    ContactEntry,
    _evaluate_candidate,
    _exact_genhand_index,
    _finite_contacts,
    _parse_splits,
)


class ActionStartBuilderTest(unittest.TestCase):
    def test_split_and_exact_key_validation(self) -> None:
        self.assertEqual(_parse_splits("val,test"), ("val", "test"))
        self.assertEqual(_parse_splits("train"), ("train",))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            _parse_splits("val,val")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            _parse_splits("dev")
        records = [
            {"video_name": "video", "caption": "grab cup", "first_source_frame": 9}
        ]
        self.assertEqual(
            _exact_genhand_index(records)[("video", "grab cup", 9)], records
        )

    def test_invalid_contacts_become_empty(self) -> None:
        self.assertEqual(_finite_contacts([]).shape, (0, 3))
        self.assertEqual(_finite_contacts([[np.nan, 0.0, 1.0]]).shape, (0, 3))
        np.testing.assert_allclose(
            _finite_contacts([[0.0, 0.0, 1.0]]), [[0.0, 0.0, 1.0]]
        )

    def test_candidate_is_staged_with_shared_contact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_root = root / "source"
            source_path = source_root / "val/seq_7.h5"
            source_path.parent.mkdir(parents=True)
            with h5py.File(source_path, "w") as handle:
                handle.attrs["length"] = 60
                handle.attrs["fps"] = 30.0
                handle.attrs["source_fps"] = 30.0
                handle.attrs["caption"] = "grab cup"
                handle.create_dataset(
                    "first_img", data=np.zeros((10, 20, 3), dtype=np.uint8)
                )
                xyzmap = np.zeros((5, 10, 3), dtype=np.float32)
                xyzmap[..., 2] = 1.0
                handle.create_dataset("xyzmap", data=xyzmap)
                handle.create_dataset(
                    "K_fullimg",
                    data=np.asarray(
                        [[1.0, 0.0, 10.0], [0.0, 1.0, 5.0], [0.0, 0.0, 1.0]],
                        dtype=np.float32,
                    ),
                )
                mask = handle.create_group("mask")
                mask.create_dataset(
                    "hand_valid_mask", data=np.ones((60, 2), dtype=bool)
                )
                handle.create_dataset(
                    "text_options",
                    data=np.asarray(["grab cup"], dtype=object),
                    dtype=h5py.string_dtype("utf-8"),
                )

            manifest = {
                "seq_idx": 7,
                "video_name": "video",
                "caption": "grab cup",
                "verb": "grab",
                "noun": "cup",
                "source_event_index": 2,
                "event_id": 3,
            }
            entry = ContactEntry(
                global_id=11,
                split="val",
                contact_file="contact.pkl",
                contact_index=4,
                video_name="video",
                task="grab cup",
                contact_range=(9, 68),
                native_length=60,
                cam_t=np.zeros((60, 3), dtype=np.float32),
                first_contacts_m=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
                genhand_record=manifest,
                official_cam_filter_pass=True,
            )
            record, rejection = _evaluate_candidate(
                entry=entry,
                source_root=source_root,
                staging_root=root / "staging",
                train_videos=set(),
                dry_run=False,
            )
            self.assertEqual(rejection["reasons"], [])
            self.assertIsNotNone(record)
            assert record is not None
            self.assertEqual(record["contact_pixel"], [10, 5])
            self.assertEqual(record["latentact_window_start"], 0)
            self.assertEqual(record["latentact_window_stop"], 30)
            with h5py.File(record["h5"], "r") as handle:
                np.testing.assert_allclose(
                    handle["object_coord_ratio"][:], [0.5, 0.5]
                )
                self.assertTrue(bool(handle.attrs["text_embeds_stale"]))
                self.assertEqual(int(handle.attrs["latentact_window_start"]), 0)

    def test_strict_common_subset_rejects_official_camera_filter_failure(self) -> None:
        entry = ContactEntry(
            global_id=11,
            split="test",
            contact_file="contact.pkl",
            contact_index=4,
            video_name="video",
            task="grab cup",
            contact_range=(9, 68),
            native_length=60,
            cam_t=np.zeros((60, 3), dtype=np.float32),
            first_contacts_m=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
            genhand_record={"seq_idx": 7},
            official_cam_filter_pass=False,
        )
        record, rejection = _evaluate_candidate(
            entry=entry,
            source_root=Path("/path/that/is/not/read"),
            staging_root=Path("/path/that/is/not/written"),
            train_videos=set(),
            dry_run=True,
            require_official_cam_filter=True,
        )
        self.assertIsNone(record)
        self.assertIn(
            "latentact_official_cam_filter_fail", rejection["reasons"]
        )

    def test_checkpoint_training_path_is_rejected_before_staging(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / "source/train/seq_9.h5"
            source_path.parent.mkdir(parents=True)
            source_path.touch()
            entry = ContactEntry(
                global_id=123,
                split="test",
                contact_file="contact.pkl",
                contact_index=0,
                video_name="train-video",
                task="grab cup",
                contact_range=(10, 50),
                native_length=40,
                cam_t=np.zeros((40, 3), dtype=np.float32),
                first_contacts_m=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
                genhand_record={"seq_idx": 9, "split": "train"},
                official_cam_filter_pass=True,
            )
            record, rejection = _evaluate_candidate(
                entry=entry,
                source_root=root / "source",
                staging_root=root / "staging",
                train_videos={"train-video"},
                dry_run=True,
                allow_train_video_overlap=True,
                checkpoint_training_paths={source_path.resolve()},
                eval_seq_id=123,
                min_h5_frames=30,
            )
            self.assertIsNone(record)
            self.assertIn(
                "exact_h5_in_checkpoint_training_view", rejection["reasons"]
            )


if __name__ == "__main__":
    unittest.main()
