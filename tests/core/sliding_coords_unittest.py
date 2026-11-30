"""Unit tests for the sliding-window coordinate sidecar reader."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dataset.hand_dataset import SlidingCoordinateStore, SlidingCoordinateTextStore


class SlidingCoordinateStoreTest(unittest.TestCase):
    def _make_root(self) -> tuple[tempfile.TemporaryDirectory, Path]:
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        directory = root / "sources" / "oakink2clip" / "train"
        directory.mkdir(parents=True)
        coords = np.asarray(
            [
                [[0.1, 0.2], [0.3, 0.4]],
                [[0.2, 0.3], [0.4, 0.5]],
                [[0.3, 0.4], [0.5, 0.6]],
            ],
            dtype=np.float32,
        )
        valid = np.ones((3, 2), dtype=bool)
        np.savez_compressed(
            directory / "seq_7.npz",
            source_frame_ids=np.asarray([10, 20, 30], dtype=np.int64),
            coord_ratio=coords,
            coord_valid=valid,
            instance_ids=np.asarray(["target", "tool"]),
            coordinate_kind=np.asarray(["object_origin", "object_origin"]),
            meta_json=json.dumps({"schema": "test"}),
        )
        return temporary, root

    def test_attach_uses_window_start_row_and_frame_ids(self) -> None:
        temporary, root = self._make_root()
        self.addCleanup(temporary.cleanup)
        store = SlidingCoordinateStore(root, "oakink2clip", "train")
        sample = {"meta": {"raw_frame_ids": torch.tensor([20, 30])}}
        self.assertTrue(
            store.attach_window(
                sample,
                "/tmp/seq_7.h5",
                window_start=1,
                window_end=3,
                source_length=3,
            )
        )
        self.assertTrue(sample["has_coord"])
        self.assertEqual(sample["coord_ratio"].shape, (2, 2))
        self.assertTrue(torch.allclose(sample["coord_ratio"], torch.tensor([[0.2, 0.3], [0.4, 0.5]])))
        self.assertEqual(sample["coordinate_instance_ids"], ["target", "tool"])

    def test_frame_mismatch_fails_closed(self) -> None:
        temporary, root = self._make_root()
        self.addCleanup(temporary.cleanup)
        store = SlidingCoordinateStore(root, "oakink2clip", "train")
        sample = {"meta": {"raw_frame_ids": torch.tensor([999])}}
        with self.assertRaises(RuntimeError):
            store.attach_window(
                sample,
                "seq_7.h5",
                window_start=1,
                window_end=2,
                source_length=3,
            )

    def test_missing_sidecar_disables_coordinate(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        store = SlidingCoordinateStore(root, "oakink2clip", "train")
        sample = {}
        self.assertFalse(
            store.attach_window(
                sample,
                "seq_404.h5",
                window_start=0,
                window_end=1,
                source_length=1,
            )
        )
        self.assertFalse(sample["has_coord"])
        self.assertEqual(tuple(sample["coord_ratio"].shape), (0, 2))

    def test_prefixed_training_source_name_uses_canonical_sidecar_tree(self) -> None:
        temporary, root = self._make_root()
        self.addCleanup(temporary.cleanup)
        store = SlidingCoordinateStore(root, "text120_ego_oakink2clip", "train")
        self.assertIn("seq_7", store.index)


class SlidingCoordinateTextStoreTest(unittest.TestCase):
    def _make_root(self) -> tuple[tempfile.TemporaryDirectory, Path]:
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        directory = root / "sources" / "oakink2clip" / "train"
        directory.mkdir(parents=True)
        rewritten = np.asarray(
            [
                "Move to <0.1000,0.2000> and use <0.3000,0.4000>.",
                "Move to <0.2000,0.3000> and use <0.4000,0.5000>.",
            ]
        )
        embeddings = np.zeros((2, 77, 1024), dtype=np.float32)
        embeddings[0].fill(7.0)
        embeddings[1].fill(9.0)
        np.save(directory / "seq_7.embeddings.npy", embeddings)
        np.savez_compressed(
            directory / "seq_7.meta.npz",
            window_starts=np.asarray([0, 1, 2], dtype=np.int64),
            window_frame_ids=np.asarray([10, 20, 30], dtype=np.int64),
            option_indices=np.asarray([0], dtype=np.int16),
            fallback_option_indices=np.asarray([1], dtype=np.int16),
            option_slot_mask=np.asarray([[True, True]]),
            embedding_rows=np.asarray([[0], [1], [-1]], dtype=np.int32),
            rewritten_texts=rewritten,
            record_window_indices=np.asarray([0, 1], dtype=np.int32),
            record_option_columns=np.asarray([0, 0], dtype=np.int16),
            original_option_texts=np.asarray(
                ["Move to <0.1000,0.2000> and use <0.3000,0.4000>."]
            ),
            meta_json=json.dumps(
                {
                    "embedding_file": "seq_7.embeddings.npy",
                    "embedding_shape": [2, 77, 1024],
                }
            ),
        )
        return temporary, root

    @staticmethod
    def _sample(selected_index: int = 0) -> dict[str, object]:
        text_options = [
            "Move to <0.1000,0.2000> and use <0.3000,0.4000>.",
            "Move to the objects and use them.",
        ]
        text_embeds = torch.zeros(2, 77, 1024)
        text_embeds[0].fill_(1.0)
        text_embeds[1].fill_(3.0)
        states = ["with_coord", "without_coord"]
        return {
            "caption": text_options[selected_index],
            "has_text": True,
            "mask": {"has_text": True},
            "text_option_index": selected_index,
            "text_option_coord_state": states[selected_index],
            "text_options": text_options,
            "text_embeds": text_embeds,
            "text_embed": text_embeds[selected_index].clone(),
            "_coordinate_text_all_states": states,
            "_coordinate_text_all_groups": [0, 0],
            "coord_ratio": torch.tensor([[0.2, 0.3], [0.4, 0.5]]),
            "coord_mask": torch.tensor([True, True]),
            "has_coord": True,
        }

    def test_attach_rewrites_text_and_loads_matching_embedding(self) -> None:
        temporary, root = self._make_root()
        self.addCleanup(temporary.cleanup)
        store = SlidingCoordinateTextStore(
            root, "text120_ego_oakink2clip", "train"
        )
        sample = self._sample()
        self.assertTrue(store.attach_window(sample, "seq_7.h5", window_start=1))
        self.assertIn("<0.2000,0.3000>", sample["caption"])
        self.assertTrue(torch.all(sample["text_embed"] == 9.0))
        self.assertTrue(sample["has_coord"])
        self.assertEqual(sample["coordinate_text_sidecar_status"], "aligned_with_coord")

    def test_selected_without_coordinate_gates_token_off(self) -> None:
        temporary, root = self._make_root()
        self.addCleanup(temporary.cleanup)
        store = SlidingCoordinateTextStore(root, "oakink2clip", "train")
        sample = self._sample(selected_index=1)
        self.assertFalse(store.attach_window(sample, "seq_7.h5", window_start=1))
        self.assertEqual(sample["caption"], "Move to the objects and use them.")
        self.assertTrue(torch.all(sample["text_embed"] == 3.0))
        self.assertFalse(sample["has_coord"])
        self.assertFalse(sample["coord_mask"].any())
        self.assertEqual(sample["coordinate_text_sidecar_status"], "selected_without_coord")

    def test_invalid_coordinate_row_uses_paired_without_option(self) -> None:
        temporary, root = self._make_root()
        self.addCleanup(temporary.cleanup)
        store = SlidingCoordinateTextStore(root, "oakink2clip", "train")
        sample = self._sample()
        self.assertFalse(store.attach_window(sample, "seq_7.h5", window_start=2))
        self.assertEqual(sample["caption"], "Move to the objects and use them.")
        self.assertEqual(sample["text_option_index"], 1)
        self.assertTrue(torch.all(sample["text_embed"] == 3.0))
        self.assertFalse(sample["has_coord"])
        self.assertEqual(
            sample["coordinate_text_sidecar_status"],
            "fallback_without_coord:invalid_coordinate_row",
        )

    def test_text_sidecar_frame_mismatch_fails_closed(self) -> None:
        temporary, root = self._make_root()
        self.addCleanup(temporary.cleanup)
        store = SlidingCoordinateTextStore(root, "oakink2clip", "train")
        sample = self._sample()
        sample["meta"] = {"raw_frame_ids": torch.tensor([999])}
        with self.assertRaises(RuntimeError):
            store.attach_window(sample, "seq_7.h5", window_start=1)


if __name__ == "__main__":
    unittest.main()
