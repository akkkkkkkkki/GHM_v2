from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from model.full_image_feature_prefetch import (
    FullImageFeatureLRU,
    FullImageFeatureSidecar,
    FullImagePrefetchLoader,
    build_full_image_request,
    load_full_image_request_from_sidecar,
    socket_path_for_local_rank,
)
from script.full_image_dino_worker import encode_request


def make_batch(image_paths: list[list[str]]) -> dict:
    batch_size = len(image_paths)
    seq_len = max(len(sequence) for sequence in image_paths)
    viewmats = torch.eye(4).view(1, 1, 4, 4).repeat(batch_size, seq_len, 1, 1)
    intrinsics = torch.tensor(
        [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]
    ).repeat(batch_size, 1, 1)
    return {
        "image_paths": image_paths,
        "length": torch.full((batch_size,), seq_len, dtype=torch.long),
        "T_w2c_raw": viewmats,
        "K_fullimg": intrinsics,
        "mask": {"has_img_mask": torch.ones(batch_size, seq_len, dtype=torch.bool)},
    }


class FullImageRequestTest(unittest.TestCase):
    def test_rewrite_missing_and_invalid_geometry_share_one_mask(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            present = root / "present.png"
            empty = root / "empty.png"
            present.write_bytes(b"not-empty")
            empty.write_bytes(b"")
            batch = make_batch(
                [[
                    "/old/present.png",
                    "/old/empty.png",
                    "/old/missing.png",
                ]]
            )
            batch["T_w2c_raw"][0, 0, :3, :3] = 0
            cfg = {
                "image_path_prefix_rewrites": [
                    {"source": "/old", "target": str(root)}
                ],
                "mark_missing_image_paths_in_mask": True,
            }
            request = build_full_image_request(batch, cfg)
            self.assertEqual(request["image_paths"][0][0], str(present))
            self.assertEqual(
                request["sanitized_has_img_mask"].tolist(),
                [[True, False, False]],
            )
            # The only readable frame has invalid camera geometry.
            self.assertEqual(request["requested_mask"].tolist(), [[False, False, False]])

    def test_socket_pattern_requires_rank_placeholder(self):
        self.assertEqual(
            socket_path_for_local_rank("/tmp/dino_{local_rank}.sock", 1),
            "/tmp/dino_1.sock",
        )
        with self.assertRaises(ValueError):
            socket_path_for_local_rank("/tmp/dino.sock", 0)


class FullImageFeatureLRUTest(unittest.TestCase):
    def test_lru_bound_and_recency(self):
        cache = FullImageFeatureLRU(max_bytes=32)
        feature = torch.tensor([[1.0, 2.0]])
        self.assertTrue(cache.put("a", feature, (100.0, 200.0)))
        self.assertTrue(cache.put("b", feature + 1, (100.0, 200.0)))
        self.assertIsNotNone(cache.get("a"))
        self.assertTrue(cache.put("c", feature + 2, (100.0, 200.0)))
        self.assertIsNone(cache.get("b"))
        self.assertIsNotNone(cache.get("a"))
        self.assertIsNotNone(cache.get("c"))
        self.assertLessEqual(cache.current_bytes, cache.max_bytes)

    def test_encode_request_deduplicates_then_hits_cache(self):
        cache = FullImageFeatureLRU(max_bytes=1024)
        request = {
            "image_paths": [["frame-a", "frame-a", "frame-b"]],
            "requested_mask": torch.ones(1, 3, dtype=torch.bool),
            "source_image_sizes": torch.tensor(
                [[[1408.0, 1408.0], [1408.0, 1408.0], [720.0, 1280.0]]]
            ),
        }
        fake_tokens = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])
        fake_mask = torch.ones(1, 2, dtype=torch.bool)
        fake_sizes = torch.tensor([[[224.0, 224.0], [224.0, 224.0]]])

        with patch(
            "script.full_image_dino_worker.encode_full_image_paths",
            return_value=(fake_tokens, fake_mask, fake_sizes),
        ) as encoder:
            first = encode_request(
                request,
                rgb_encoder=object(),
                feature_dim=2,
                cfg={"spatial_grid": [1, 1]},
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
                feature_cache=cache,
            )
            second = encode_request(
                request,
                rgb_encoder=object(),
                feature_dim=2,
                cfg={"spatial_grid": [1, 1]},
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
                feature_cache=cache,
            )

        encoder.assert_called_once()
        self.assertEqual(first["request_unique_locators"], 2)
        self.assertEqual(first["request_deduplicated_frames"], 1)
        self.assertEqual(first["cache_hit_unique"], 0)
        self.assertEqual(second["cache_hit_unique"], 2)
        self.assertEqual(second["cache_hit_frames"], 3)
        self.assertTrue(torch.equal(second["patch_tokens"][:, 0], second["patch_tokens"][:, 1]))
        self.assertEqual(second["image_sizes"].tolist()[0][2], [720.0, 1280.0])

    def test_lmdb_sidecar_survives_reopen_and_preserves_bfloat16(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "features.lmdb"
            feature = torch.tensor([[1.25, -2.5]], dtype=torch.bfloat16)
            cache = FullImageFeatureSidecar(
                path,
                feature_shape=(1, 2),
                dtype=torch.bfloat16,
                namespace="unit-test-v1",
                map_size_bytes=1024**2,
            )
            self.assertEqual(cache.put_many([("frame-a", feature, (224.0, 320.0))]), 1)
            cache.close()

            reopened = FullImageFeatureSidecar(
                path,
                feature_shape=(1, 2),
                dtype=torch.bfloat16,
                namespace="unit-test-v1",
                map_size_bytes=1024**2,
            )
            cached_feature, cached_size = reopened.get("frame-a")
            self.assertTrue(torch.equal(cached_feature, feature))
            self.assertEqual(cached_size, (224.0, 320.0))
            self.assertEqual(len(reopened), 1)
            # Existing keys are immutable within a cache namespace.
            self.assertEqual(
                reopened.put_many([("frame-a", feature + 1, (1.0, 1.0))]),
                0,
            )
            reopened.close()

    def test_readonly_sidecar_serves_features_and_unavailable_tombstones(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "features.lmdb"
            feature = torch.tensor([[1.25, -2.5]], dtype=torch.bfloat16)
            writer = FullImageFeatureSidecar(
                path,
                feature_shape=(1, 2),
                dtype=torch.bfloat16,
                namespace="unit-test-v2",
                map_size_bytes=1024**2,
            )
            writer.put("frame-a", feature, (224.0, 320.0))
            writer.put_unavailable_many(["frame-missing"])
            self.assertEqual(
                writer.known_many(["frame-a", "frame-missing", "unknown"]),
                ({"frame-a"}, {"frame-missing"}),
            )
            self.assertEqual(
                writer.snapshot_known_keys(),
                {
                    writer.key_bytes("frame-a"),
                    writer.key_bytes("frame-missing"),
                },
            )
            self.assertNotIn(
                writer.key_bytes("unknown"),
                writer.snapshot_known_keys(),
            )
            writer.close()

            reader = FullImageFeatureSidecar(
                path,
                feature_shape=(1, 2),
                dtype=torch.bfloat16,
                namespace="unit-test-v2",
                map_size_bytes=1024**2,
                readonly=True,
            )
            request = build_full_image_request(
                make_batch([["frame-a", "frame-missing"]]),
                {"mark_missing_image_paths_in_mask": True},
                check_image_paths=False,
            )
            response = load_full_image_request_from_sidecar(
                request,
                feature_cache=reader,
                cfg={"mark_missing_image_paths_in_mask": True},
                pin_memory=False,
            )
            self.assertTrue(torch.equal(response["patch_tokens"][0, 0], feature))
            self.assertEqual(response["encoded_mask"].tolist(), [[True, False]])
            self.assertEqual(
                request["sanitized_has_img_mask"].tolist(), [[True, False]]
            )
            with self.assertRaises(RuntimeError):
                reader.put("frame-b", feature, (1.0, 1.0))
            reader.close()

    def test_readonly_sidecar_rejects_unknown_locator(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "features.lmdb"
            writer = FullImageFeatureSidecar(
                path,
                feature_shape=(1, 2),
                dtype=torch.bfloat16,
                namespace="unit-test-v2",
                map_size_bytes=1024**2,
            )
            writer.close()
            reader = FullImageFeatureSidecar(
                path,
                feature_shape=(1, 2),
                dtype=torch.bfloat16,
                namespace="unit-test-v2",
                map_size_bytes=1024**2,
                readonly=True,
            )
            request = build_full_image_request(
                make_batch([["unknown-frame"]]),
                {"mark_missing_image_paths_in_mask": True},
                check_image_paths=False,
            )
            with self.assertRaisesRegex(RuntimeError, "sidecar is incomplete"):
                load_full_image_request_from_sidecar(
                    request,
                    feature_cache=reader,
                    cfg={"mark_missing_image_paths_in_mask": True},
                    pin_memory=False,
                )
            reader.close()

    def test_raw_sidecar_copy_is_resumable_and_preserves_tombstones(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            feature = torch.tensor([[1.25, -2.5]], dtype=torch.bfloat16)
            source = FullImageFeatureSidecar(
                root / "source.lmdb",
                feature_shape=(1, 2),
                dtype=torch.bfloat16,
                namespace="raw-copy-v1",
                map_size_bytes=1024**2,
            )
            source.put("frame-a", feature, (224.0, 320.0))
            source.put("frame-b", feature + 1, (100.0, 200.0))
            source.put_unavailable_many(["frame-missing"])
            raw_items = list(source.iter_raw_items())
            self.assertEqual(len(raw_items), 3)

            target = FullImageFeatureSidecar(
                root / "target.lmdb",
                feature_shape=(1, 2),
                dtype=torch.bfloat16,
                namespace="raw-copy-v1",
                map_size_bytes=1024**2,
            )
            self.assertEqual(target.put_raw_many(raw_items[:2]), 2)
            remaining = list(source.iter_raw_items(start_after=raw_items[1][0]))
            self.assertEqual(target.put_raw_many(remaining), 1)
            self.assertEqual(target.put_raw_many(raw_items), 0)
            self.assertEqual(len(target), 3)
            cached, unavailable = target.known_many(
                ["frame-a", "frame-b", "frame-missing"]
            )
            self.assertEqual(cached, {"frame-a", "frame-b"})
            self.assertEqual(unavailable, {"frame-missing"})
            target.close()
            source.close()


class FullImagePrefetchLoaderTest(unittest.TestCase):
    def test_second_request_starts_before_first_batch_is_consumed(self):
        batches = [
            make_batch([["memory://frame0"]]),
            make_batch([["memory://frame1"]]),
        ]
        second_started = threading.Event()
        release_second = threading.Event()
        calls = 0

        def encode(batch):
            nonlocal calls
            calls += 1
            if calls == 2:
                second_started.set()
                self.assertTrue(release_second.wait(timeout=2.0))
            request = build_full_image_request(batch, {})
            response = {
                "patch_tokens": torch.zeros(1, 1, 16, 8),
                "encoded_mask": torch.ones(1, 1, dtype=torch.bool),
                "image_sizes": torch.tensor([[[100.0, 100.0]]]),
                "worker_seconds": 0.01,
            }
            return request, response

        iterator = iter(FullImagePrefetchLoader(batches, encode))
        first = next(iterator)
        self.assertTrue(second_started.wait(timeout=2.0))
        self.assertTrue(first["_full_image_features_applied"])
        release_second.set()
        second = next(iterator)
        self.assertTrue(second["_full_image_features_applied"])
        with self.assertRaises(StopIteration):
            next(iterator)


if __name__ == "__main__":
    unittest.main()
