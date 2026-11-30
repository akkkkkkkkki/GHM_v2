#!/usr/bin/env python3
"""Synthetic tests for SHOW3D T5 embedding reuse."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from script.reuse_show3d_text_embeds import (
    EXPECTED_EMBED_SHAPE,
    EXPECTED_MODEL_SNAPSHOT,
    EXPECTED_TARGET_SCHEMA,
    ReuseValidationError,
    reuse_show3d_text_embeds,
)


def _identity(seq_idx: int) -> dict[str, object]:
    scene_idx = seq_idx // 2
    camera_idx = seq_idx % 2
    camera = f"headset{camera_idx}"
    subject = f"SUB{scene_idx:03d}"
    scene = f"object_action_{scene_idx:04d}"
    sequence_id = f"{subject}/{scene}/{camera}"
    return {
        "seq_idx": seq_idx,
        "source_scene_idx": scene_idx,
        "sequence_id": sequence_id,
        "join_key": f"show3d_{seq_idx}",
        "source_hand_pose_version": "v2",
        "subject_id": subject,
        "scene_id": scene,
        "camera": camera,
        "camera_idx": camera_idx,
    }


def _write_package(
    path: Path,
    *,
    seq_idx: int,
    split: str,
    source: bool,
    caption: str | None = None,
    embedding: np.ndarray | None = None,
    embedding_compression: str | None = "gzip",
    metadata_updates: dict[str, object] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = _identity(seq_idx)
    text = caption or f"The subject performs overall action {seq_idx}."
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs.update(
            {
                "dataset_id": "show3d",
                "complete": True,
                "seq_idx": identity["seq_idx"],
                "source_scene_idx": identity["source_scene_idx"],
                "sequence_id": identity["sequence_id"],
                "join_key": identity["join_key"],
                "source_hand_pose_version": "v2",
                "source_camera": identity["camera"],
                "split": split,
                "caption": text,
            }
        )
        if not source:
            h5_file.attrs["source_official_split"] = "train"
            h5_file.attrs["dataset_schema_version"] = EXPECTED_TARGET_SCHEMA
            h5_file.attrs["contains_first_img"] = True
            h5_file.attrs["first_frame_adjusted"] = True
            h5_file.create_dataset(
                "first_img",
                data=np.zeros((2, 2, 3), dtype=np.uint8),
            )
        meta = h5_file.create_group("meta")
        meta.attrs.update(
            {
                "seq_idx": identity["seq_idx"],
                "source_scene_idx": identity["source_scene_idx"],
                "sequence_id": identity["sequence_id"],
                "subject_id": identity["subject_id"],
                "scene_id": identity["scene_id"],
                "camera": identity["camera"],
                "camera_idx": identity["camera_idx"],
                "split": split,
            }
        )
        if not source:
            meta.attrs["source_official_split"] = "train"
        text_dtype = h5py.string_dtype(encoding="utf-8")
        h5_file.create_dataset(
            "text_options",
            data=np.asarray([text], dtype=object),
            dtype=text_dtype,
            compression="gzip",
        )

        if source or embedding is not None:
            if embedding is None:
                embedding = (
                    np.arange(np.prod(EXPECTED_EMBED_SHAPE), dtype=np.float32)
                    .reshape(EXPECTED_EMBED_SHAPE)
                    + np.float32(seq_idx)
                )
            h5_file.create_dataset(
                "text_embeds",
                data=embedding,
                compression=embedding_compression,
                chunks=tuple(embedding.shape) if embedding.ndim == 3 else None,
            )
            metadata: dict[str, object] = {
                "dtype": "float32",
                "generated_at": "2026-07-27T00:00:00+00:00",
                "max_text_len": 77,
                "source_kind": "recomputed_from_h5_text_options",
                "source_texts": [text],
                "text_model": "t5-3b",
                "model_path": f"synthetic/{EXPECTED_MODEL_SNAPSHOT}",
            }
            if metadata_updates:
                metadata.update(metadata_updates)
            h5_file.attrs["text_embed_source"] = (
                "recomputed_from_h5_text_options"
            )
            h5_file.attrs["text_embed_metadata"] = json.dumps(
                metadata,
                ensure_ascii=True,
            )


class ReuseShow3DTextEmbedsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source_root = self.root / "canonical"
        self.target_root = self.root / "staging"
        for root in (self.source_root, self.target_root):
            for split in ("train", "test"):
                (root / split).mkdir(parents=True)
        for seq_idx, split in ((0, "train"), (1, "test")):
            _write_package(
                self.source_root / split / f"seq_{seq_idx}.h5",
                seq_idx=seq_idx,
                split=split,
                source=True,
            )
            _write_package(
                self.target_root / split / f"seq_{seq_idx}.h5",
                seq_idx=seq_idx,
                split=split,
                source=False,
            )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_dry_run_audits_without_writing_h5(self) -> None:
        manifest_path = self.root / "dry_run.json"
        manifest = reuse_show3d_text_embeds(
            self.source_root,
            self.target_root,
            manifest_path=manifest_path,
            expected_target_count=2,
            progress_every=0,
        )

        self.assertTrue(manifest_path.is_file())
        self.assertEqual(manifest["mode"], "dry_run")
        self.assertEqual(manifest["counts"]["source_file_count"], 2)
        self.assertEqual(manifest["counts"]["actual_target_file_count"], 2)
        self.assertEqual(
            manifest["counts"]["validated_reusable_file_count"], 2
        )
        self.assertEqual(manifest["counts"]["would_reuse_file_count"], 2)
        self.assertEqual(manifest["counts"]["reused_file_count"], 0)
        self.assertEqual(manifest["counts"]["error_count"], 0)
        self.assertEqual(len(manifest["hashes"]["embedding_set_sha256"]), 64)
        for seq_idx, split in ((0, "train"), (1, "test")):
            with h5py.File(
                self.target_root / split / f"seq_{seq_idx}.h5", "r"
            ) as h5_file:
                self.assertNotIn("text_embeds", h5_file)
                self.assertNotIn("text_embed_source", h5_file.attrs)
                self.assertNotIn("text_embed_metadata", h5_file.attrs)

    def test_write_is_exact_and_idempotent(self) -> None:
        before: dict[tuple[int, str], tuple[set[str], set[str]]] = {}
        for seq_idx, split in ((0, "train"), (1, "test")):
            with h5py.File(
                self.target_root / split / f"seq_{seq_idx}.h5", "r"
            ) as h5_file:
                before[(seq_idx, split)] = (
                    set(h5_file.keys()),
                    set(h5_file.attrs.keys()),
                )
        manifest = reuse_show3d_text_embeds(
            self.source_root,
            self.target_root,
            write=True,
            manifest_path=self.root / "write.json",
            progress_every=0,
        )
        self.assertEqual(manifest["counts"]["newly_reused_file_count"], 2)
        self.assertEqual(manifest["counts"]["reused_file_count"], 2)

        for seq_idx, split in ((0, "train"), (1, "test")):
            source_path = self.source_root / split / f"seq_{seq_idx}.h5"
            target_path = self.target_root / split / f"seq_{seq_idx}.h5"
            with h5py.File(source_path, "r") as source_h5, h5py.File(
                target_path, "r"
            ) as target_h5:
                before_keys, before_attrs = before[(seq_idx, split)]
                self.assertEqual(
                    set(target_h5.keys()),
                    before_keys | {"text_embeds"},
                )
                self.assertEqual(
                    set(target_h5.attrs.keys()),
                    before_attrs
                    | {"text_embed_source", "text_embed_metadata"},
                )
                np.testing.assert_array_equal(
                    source_h5["text_embeds"][...],
                    target_h5["text_embeds"][...],
                )
                self.assertEqual(target_h5["text_embeds"].compression, "gzip")
                self.assertEqual(
                    target_h5.attrs["text_embed_source"],
                    source_h5.attrs["text_embed_source"],
                )
                self.assertEqual(
                    target_h5.attrs["text_embed_metadata"],
                    source_h5.attrs["text_embed_metadata"],
                )

        second = reuse_show3d_text_embeds(
            self.source_root,
            self.target_root,
            write=True,
            manifest_path=self.root / "second.json",
            progress_every=0,
        )
        self.assertEqual(second["counts"]["newly_reused_file_count"], 0)
        self.assertEqual(second["counts"]["already_reused_file_count"], 2)
        self.assertEqual(second["counts"]["reused_file_count"], 2)

    def test_pair_mismatch_blocks_all_writes(self) -> None:
        target = self.target_root / "test" / "seq_1.h5"
        with h5py.File(target, "r+") as h5_file:
            h5_file.attrs["caption"] = "This is not the overall text."

        with self.assertRaises(ReuseValidationError) as context:
            reuse_show3d_text_embeds(
                self.source_root,
                self.target_root,
                write=True,
                manifest_path=self.root / "mismatch.json",
                progress_every=0,
            )
        self.assertGreater(context.exception.manifest["counts"]["error_count"], 0)
        self.assertEqual(
            context.exception.manifest["counts"]["newly_reused_file_count"], 0
        )
        for seq_idx, split in ((0, "train"), (1, "test")):
            with h5py.File(
                self.target_root / split / f"seq_{seq_idx}.h5", "r"
            ) as h5_file:
                self.assertNotIn("text_embeds", h5_file)

    def test_duplicate_source_seq_idx_fails_inventory(self) -> None:
        duplicate = self.source_root / "test" / "seq_0.h5"
        _write_package(
            duplicate,
            seq_idx=0,
            split="test",
            source=True,
        )
        with self.assertRaises(ReuseValidationError) as context:
            reuse_show3d_text_embeds(
                self.source_root,
                self.target_root,
                manifest_path=self.root / "duplicate.json",
                progress_every=0,
            )
        self.assertEqual(
            context.exception.manifest["counts"]["validated_reusable_file_count"],
            0,
        )
        self.assertIn(
            "duplicate seq_idx",
            context.exception.manifest["errors"][0]["message"],
        )

    def test_invalid_source_embedding_contract_fails(self) -> None:
        cases = (
            (
                "shape",
                np.zeros((1, 76, 1024), dtype=np.float32),
                "gzip",
                None,
            ),
            (
                "dtype",
                np.zeros(EXPECTED_EMBED_SHAPE, dtype=np.float64),
                "gzip",
                None,
            ),
            (
                "compression",
                np.zeros(EXPECTED_EMBED_SHAPE, dtype=np.float32),
                None,
                None,
            ),
            (
                "finite",
                np.full(EXPECTED_EMBED_SHAPE, np.nan, dtype=np.float32),
                "gzip",
                None,
            ),
            (
                "model",
                np.zeros(EXPECTED_EMBED_SHAPE, dtype=np.float32),
                "gzip",
                {"text_model": "not-t5-3b"},
            ),
            (
                "maxlen",
                np.zeros(EXPECTED_EMBED_SHAPE, dtype=np.float32),
                "gzip",
                {"max_text_len": 76},
            ),
            (
                "source_texts",
                np.zeros(EXPECTED_EMBED_SHAPE, dtype=np.float32),
                "gzip",
                {"source_texts": ["different"]},
            ),
            (
                "model_snapshot",
                np.zeros(EXPECTED_EMBED_SHAPE, dtype=np.float32),
                "gzip",
                {"model_path": "different/snapshot"},
            ),
        )
        for name, embedding, compression, metadata in cases:
            with self.subTest(name=name):
                source = self.source_root / "train" / "seq_0.h5"
                source.unlink()
                _write_package(
                    source,
                    seq_idx=0,
                    split="train",
                    source=True,
                    embedding=embedding,
                    embedding_compression=compression,
                    metadata_updates=metadata,
                )
                with self.assertRaises(ReuseValidationError):
                    reuse_show3d_text_embeds(
                        self.source_root,
                        self.target_root,
                        manifest_path=self.root / f"{name}.json",
                        progress_every=0,
                    )

    def test_target_official_split_is_required(self) -> None:
        target = self.target_root / "train" / "seq_0.h5"
        with h5py.File(target, "r+") as h5_file:
            del h5_file.attrs["source_official_split"]
        with self.assertRaises(ReuseValidationError) as context:
            reuse_show3d_text_embeds(
                self.source_root,
                self.target_root,
                manifest_path=self.root / "source_split.json",
                progress_every=0,
            )
        self.assertIn(
            "source_official_split",
            context.exception.manifest["errors"][0]["message"],
        )


if __name__ == "__main__":
    unittest.main()
