from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from script.eval_metrics.full_image_eval import (
    EvaluationFullImageFrontend,
    resolve_full_image_batch_paths,
)
from script.eval_metrics.h5_sample import prepare_image_paths
from script.eval_metrics.rgb_overlay import RGB_OVERLAY_ENV
from demo.common import prepare_demo_sample


def make_batch(paths: list[str]) -> dict:
    length = len(paths)
    return {
        "image_paths": [paths],
        "length": torch.tensor([length]),
        "K_fullimg": torch.eye(3)[None],
        "T_w2c_raw": torch.eye(4)[None, None].repeat(1, length, 1, 1),
        "mask": {"has_img_mask": torch.ones(1, length, dtype=torch.bool)},
    }


class EvaluationFullImageFrontendTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = [str(self.root / "a.png"), str(self.root / "b.png")]
        for path in self.paths:
            Path(path).write_bytes(b"pixels")
        self.cfg = {
            "enabled": True,
            "feature_backend": "sidecar",
            "sidecar_path": "readonly",
            "input_size": [28, 28],
            "spatial_grid": [2, 2],
            "amp_dtype": "bf16",
            "encoder_batch_size": 256,
            "mark_missing_image_paths_in_mask": True,
        }
        self.cache = SimpleNamespace(
            namespace="test-namespace",
            dtype=torch.bfloat16,
            feature_shape=(4, 8),
            get_many_with_status=Mock(
                return_value=(
                    {self.paths[0]: (torch.full((4, 8), 3.0), (8, 8))},
                    {self.paths[1]},
                )
            ),
        )
        self.model = SimpleNamespace(
            training=False,
            scene_encoder=SimpleNamespace(
                rgb_encoder=torch.nn.Linear(1, 1),
                dinov2_dim=8,
            ),
        )

    def encode(self, paths, mask, **kwargs):
        self.assertEqual(paths, [[self.paths[1]]])
        self.assertEqual(kwargs["encoder_batch_size"], 16)
        return (
            torch.full((1, 1, 4, 8), 7.0),
            torch.ones(1, 1, dtype=torch.bool),
            torch.full((1, 1, 2), 8.0),
        )

    def test_reuses_readonly_sidecar_and_caches_only_missing_frames_across_protocols(
        self,
    ) -> None:
        with (
            patch(
                "script.eval_metrics.full_image_eval.SidecarFullImageEncoder",
                return_value=SimpleNamespace(feature_cache=self.cache, close=Mock()),
            ),
            patch(
                "script.eval_metrics.full_image_eval.encode_full_image_paths",
                side_effect=self.encode,
            ) as encode,
        ):
            frontend = EvaluationFullImageFrontend(
                self.cfg, {}, self.root / "eval-cache"
            )
            batch = make_batch(self.paths)
            frontend(self.model, batch, self.root / "detector")
            self.assertTrue(batch["_full_image_features_applied"])
            self.assertEqual(batch["mask"]["has_fullimg_mask"].sum().item(), 2)
            torch.testing.assert_close(
                batch["f_fullimg_patches"][0, 0],
                torch.full((4, 8), 3.0, dtype=torch.float32),
            )
            self.assertEqual(batch["_full_image_stats"]["eval_encoded_missing"], 1)
            self.assertEqual(self.cfg["feature_backend"], "sidecar")
            second = make_batch(self.paths)
            frontend(self.model, second, self.root / "gt")
            self.assertEqual(encode.call_count, 1)
            self.assertEqual(second["_full_image_stats"]["eval_cache_hits"], 1)
            files = list((self.root / "eval-cache").rglob("*.pt"))
            payload = torch.load(files[0], weights_only=True)
            self.assertEqual(payload["identity"]["locators"], [self.paths[1]])
            self.assertEqual(payload["features"].shape, (1, 4, 8))
            Path(self.paths[1]).write_bytes(b"changed repair pixels")
            frontend(self.model, make_batch(self.paths), self.root / "gt")
            self.assertEqual(encode.call_count, 2)
            frontend.close()

    def test_disabled_condition_does_not_open_sidecar_or_touch_batch(self) -> None:
        with patch(
            "script.eval_metrics.full_image_eval.SidecarFullImageEncoder"
        ) as reader:
            frontend = EvaluationFullImageFrontend(
                {**self.cfg, "enabled": False}, {}, self.root
            )
            batch = {}
            frontend(self.model, batch, self.root)
            reader.assert_not_called()
            self.assertEqual(batch, {})

    def test_paths_use_the_same_sparse_overlay_as_detector(self) -> None:
        rgb = self.root / "rgb"
        original = rgb / "hot3d/test/seq_24"
        original.mkdir(parents=True)
        for i in range(2):
            (original / f"{i:06d}.png").write_bytes(b"original")
        overlay = self.root / "overlay"
        replacement = overlay / "hot3d/test/seq_24/000001.png"
        replacement.parent.mkdir(parents=True)
        replacement.write_bytes(b"repaired")
        batch = make_batch(
            [f"/old/add_img/hot3d/test/seq_24/{i:06d}.png" for i in range(2)]
        )
        batch["meta"] = [{"dataset_id": "hot3dclip"}]

        def resolve(sample, image_root, frame_cache_dir):
            prepare_image_paths(
                sample, image_root, frame_cache_dir, direct_rgb_root=rgb
            )

        with (
            patch.dict(os.environ, {RGB_OVERLAY_ENV: str(overlay)}),
            patch(
                "script.eval_metrics.full_image_eval.prepare_image_paths",
                side_effect=resolve,
            ),
        ):
            resolve_full_image_batch_paths(
                batch, self.root / "run/hot3d/test/seq_24/inputs/detector"
            )
        self.assertEqual(
            batch["image_paths"], [[str(original / "000000.png"), str(replacement)]]
        )
        self.assertIsNotNone(batch["rgb_overlay_signature"])

    def test_egodex_video_paths_are_not_rewritten_as_hot3d(self) -> None:
        batch = make_batch(["/egodex/test/clip.mp4#frame=52"])
        batch["meta"] = [
            {
                "dataset_id": "egodex",
                "sequence_id": "assemble_disassemble_furniture_bench_chair/52",
            }
        ]
        with patch(
            "script.eval_metrics.full_image_eval.prepare_image_paths",
            side_effect=AssertionError("must not resolve HOT3D"),
        ):
            resolve_full_image_batch_paths(
                batch, self.root / "run/egodex/test/seq_1032/inputs/detector"
            )
        self.assertEqual(batch["image_paths"], [["/egodex/test/clip.mp4#frame=52"]])

    def test_egodex_without_materialized_paths_uses_configured_video_root(self) -> None:
        batch = make_batch([])
        batch["length"] = torch.tensor([1])
        batch["meta"] = [{"dataset_id": "egodex", "sequence_id": "clip/52"}]
        with patch(
            "script.eval_metrics.full_image_eval.prepare_image_paths"
        ) as prepare:

            def fill(sample, image_root, frame_cache_dir, **kwargs):
                self.assertEqual(image_root, Path("/videos/test"))
                sample["meta"]["img_paths"] = ["/videos/test/clip/52.mp4#frame=0"]

            prepare.side_effect = fill
            resolve_full_image_batch_paths(
                batch,
                self.root / "run/egodex/test/seq_1032/inputs/detector",
                {"egodex_test_video_root": "/videos/test"},
            )
        self.assertEqual(batch["image_paths"], [["/videos/test/clip/52.mp4#frame=0"]])

    def test_frame_based_non_hot3d_dataset_uses_direct_rgb_resolver(self) -> None:
        batch = make_batch([])
        batch["length"] = torch.tensor([1])
        batch["meta"] = [{"dataset_id": "taco", "seq_idx": 45}]
        with patch(
            "script.eval_metrics.full_image_eval.prepare_image_paths"
        ) as prepare:

            def fill(sample, image_root, frame_cache_dir, **kwargs):
                self.assertEqual(image_root, Path("/"))
                sample["meta"]["img_paths"] = [
                    "/inspire/dataset/mano-hand/rgb/taco/test/seq_45/000000.png"
                ]

            prepare.side_effect = fill
            resolve_full_image_batch_paths(
                batch,
                self.root / "run/taco/test/seq_45/inputs/detector",
            )
        self.assertEqual(
            batch["image_paths"],
            [["/inspire/dataset/mano-hand/rgb/taco/test/seq_45/000000.png"]],
        )

    def test_json_encoded_image_paths_are_batched_as_a_list(self) -> None:
        batch = prepare_demo_sample(
            {"length": 2, "image_paths": '["a.jpg", "b.jpg"]'},
            text="",
            mode="reconstruction",
        )
        self.assertEqual(batch["image_paths"], [["a.jpg", "b.jpg"]])


if __name__ == "__main__":
    unittest.main()
