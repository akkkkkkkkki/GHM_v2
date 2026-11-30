from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from script.precompute_full_image_dino import (
    SortedKeyIndex,
    ensure_base_key_snapshot,
    ensure_shard_plan,
    finalize_shard_success,
    load_shard_done,
    load_shard_merge_progress,
    load_shard_progress,
    open_sidecar,
    rank_locator_ranges,
    shard_done_path,
    shard_merge_identity,
    shard_progress_identity,
    shard_sidecar_path,
    write_json_atomic,
)


class PrecomputeFullImageDinoTest(unittest.TestCase):
    def test_round_robin_ranges_cover_every_locator_once(self):
        owned = [
            list(rank_locator_ranges(101, rank, 8, 10))
            for rank in range(8)
        ]
        locator_ids = [
            locator_id
            for ranges in owned
            for start, end in ranges
            for locator_id in range(start, end)
        ]
        self.assertEqual(sorted(locator_ids), list(range(1, 102)))
        self.assertEqual(len(locator_ids), len(set(locator_ids)))

    def test_shard_plan_is_idempotent_and_rejects_drift(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir) / "shards"
            plan = {"schema": "test", "world_size": 2}
            ensure_shard_plan(root, plan)
            ensure_shard_plan(root, plan)
            self.assertEqual(json.loads((root / "plan.json").read_text()), plan)
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                ensure_shard_plan(root, {**plan, "world_size": 4})

    def test_shard_progress_is_bound_to_plan_and_rank(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "progress.json"
            plan = {
                "manifest_fingerprint": "abc",
                "locator_count": 100,
                "base_entries": 25,
                "feature_namespace": "unit-test",
                "world_size": 2,
                "locator_batch_size": 10,
                "assignment": "round_robin_contiguous_blocks_v1",
            }
            identity = shard_progress_identity(plan, rank=0)
            record = {
                "identity": identity,
                "completed_batches": 3,
                "processed": 30,
                "shard_entries": 20,
            }
            write_json_atomic(path, record)
            self.assertEqual(
                load_shard_progress(path, identity=identity),
                record,
            )
            with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
                load_shard_progress(
                    path,
                    identity=shard_progress_identity(plan, rank=1),
                )

    def test_global_success_uses_independent_rank_completion_files(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            plan = {
                "schema": "test-plan",
                "manifest_fingerprint": "abc",
                "locator_count": 100,
                "base_entries": 25,
                "feature_namespace": "unit-test",
                "world_size": 2,
                "locator_batch_size": 10,
                "assignment": "round_robin_contiguous_blocks_v1",
            }
            records = []
            for rank, entries in enumerate((30, 45)):
                record = {
                    "schema": "genhand-full-image-dino-shard-done-v1",
                    "identity": shard_progress_identity(plan, rank),
                    "shard_entries": entries,
                    "shard_bytes": entries * 100,
                }
                records.append(record)

            first_path = shard_done_path(root, 0, 2)
            write_json_atomic(first_path, records[0])
            self.assertEqual(
                load_shard_done(
                    first_path,
                    identity=shard_progress_identity(plan, 0),
                ),
                records[0],
            )
            self.assertIsNone(finalize_shard_success(root, plan))

            write_json_atomic(shard_done_path(root, 1, 2), records[1])
            success_path = finalize_shard_success(root, plan)
            self.assertIsNotNone(success_path)
            success = json.loads(success_path.read_text())
            self.assertEqual(success["shard_entries"], [30, 45])
            self.assertEqual(success["combined_entries"], 100)

    def test_shard_merge_progress_is_bound_to_source_count(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "merge.json"
            plan = {
                "manifest_fingerprint": "abc",
                "locator_count": 100,
                "base_sidecar": "/tmp/base.lmdb",
                "base_entries": 25,
                "feature_namespace": "unit-test",
                "world_size": 2,
            }
            identity = shard_merge_identity(plan, rank=1, source_entries=45)
            record = {
                "identity": identity,
                "copied_entries": 10,
                "last_key_hex": (b"x" * 32).hex(),
            }
            write_json_atomic(path, record)
            self.assertEqual(
                load_shard_merge_progress(path, identity=identity),
                record,
            )
            with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
                load_shard_merge_progress(
                    path,
                    identity=shard_merge_identity(
                        plan, rank=1, source_entries=46
                    ),
                )

    def test_independent_shards_reuse_base_key_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            settings = {
                "output_grid": (1, 1),
                "feature_dim": 2,
                "dtype": torch.bfloat16,
                "namespace": "shard-unit-test",
                "map_size_bytes": 1024**2,
            }
            base_path = root / "base.lmdb"
            base = open_sidecar(settings, base_path, readonly=False)
            feature = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
            base.put("base-frame", feature, (10.0, 20.0))
            base_keys = base.snapshot_known_keys()
            snapshot_path = ensure_base_key_snapshot(
                base,
                root / "shards",
                base_path=base_path,
                base_entries=1,
                feature_namespace=settings["namespace"],
            )
            index = SortedKeyIndex(snapshot_path, 1)
            self.assertEqual(
                index.contains_many(
                    [base.key_bytes("base-frame"), base.key_bytes("unknown")]
                ),
                [True, False],
            )
            base.close()

            shard_root = root / "shards"
            shards = []
            for rank in range(2):
                path = shard_sidecar_path(shard_root, rank, 2)
                shard = open_sidecar(settings, path, readonly=False)
                shard.put(f"shard-{rank}", feature + rank, (10.0, 20.0))
                shards.append(shard)

            self.assertIn(shards[0].key_bytes("base-frame"), base_keys)
            self.assertNotIn(shards[0].key_bytes("shard-0"), base_keys)
            self.assertEqual(len(shards[0]), 1)
            self.assertEqual(len(shards[1]), 1)
            for shard in shards:
                shard.close()


if __name__ == "__main__":
    unittest.main()
