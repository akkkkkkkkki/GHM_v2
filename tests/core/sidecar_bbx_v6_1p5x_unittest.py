"""Unit tests for V6 1.5x sidecar bbox scale unification (yolo 2.0 -> 1.5x, gt_aug 4/3 -> 1.0x)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from dataset.runtime.batching import collate_by_length
from dataset.runtime.h5_io import load_external_visual_sidecar
from dataset.runtime.sidecars import (
    resolve_sidecar_bbx_scale_to_v6_1p5x,
    scale_valid_bbx_xys_size,
)
from model.frontends.online_mixin import OnlineFrontendMixin


class _DummyOnlineFrontend(OnlineFrontendMixin):
    def __init__(self) -> None:
        self.online_imgseq_encoder = "hamer"
        self.online_imgseq_cfg = {
            "rescale_factor": 4.0 / 3.0,
            "rescale_factor_by_visual_condition": {
                "yolo": 2.0,
                "gt_aug": 4.0 / 3.0,
            },
        }


class SidecarBbxV61p5xTest(unittest.TestCase):
    def test_resolve_scale_and_valid_size_scaling(self) -> None:
        yolo_meta = {"hamer_rescale_factor": 2.0}
        gtaug_meta = {"hamer_rescale_factor": 4.0 / 3.0}

        self.assertAlmostEqual(
            resolve_sidecar_bbx_scale_to_v6_1p5x(yolo_meta, normalize_to_v6_1p5x=False),
            1.0,
        )
        self.assertAlmostEqual(
            resolve_sidecar_bbx_scale_to_v6_1p5x(yolo_meta, normalize_to_v6_1p5x=True),
            1.5,
        )
        self.assertAlmostEqual(
            resolve_sidecar_bbx_scale_to_v6_1p5x(gtaug_meta, normalize_to_v6_1p5x=True),
            1.0,
        )
        with self.assertRaises(ValueError):
            resolve_sidecar_bbx_scale_to_v6_1p5x({}, normalize_to_v6_1p5x=True)

        bbx = torch.tensor(
            [
                [[100.0, 200.0, 300.0], [50.0, 60.0, 0.0]],
                [[120.0, 220.0, 400.0], [0.0, 0.0, -1.0]],
            ],
            dtype=torch.float32,
        )
        scaled = scale_valid_bbx_xys_size(bbx, 1.5)
        self.assertTrue(torch.allclose(scaled[..., :2], bbx[..., :2]))
        self.assertAlmostEqual(float(scaled[0, 0, 2]), 450.0)
        self.assertAlmostEqual(float(scaled[1, 0, 2]), 600.0)
        self.assertAlmostEqual(float(scaled[0, 1, 2]), 0.0)
        self.assertAlmostEqual(float(scaled[1, 1, 2]), -1.0)

    def test_h5_sidecar_attr_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "seq_0.h5"
            with h5py.File(p, "w") as f:
                f.attrs["hamer_rescale_factor"] = 2.0
                f.attrs["detector_bbox_scale"] = 1.0
                f.attrs["visual_bbox_source"] = "yolo_left_right_detector"
                f.create_dataset("f_imgseq", data=np.ones((4, 2, 1024), dtype=np.float32))
                f.create_dataset("bbx_xys", data=np.full((4, 2, 3), 200.0, dtype=np.float32))
                f.create_dataset("mask/has_bbx_mask", data=np.ones((4, 2), dtype=bool))
                f.create_dataset("mask/has_f_imgseq_mask", data=np.ones((4, 2), dtype=bool))

            loaded = load_external_visual_sidecar(p)
            self.assertAlmostEqual(loaded["hamer_rescale_factor"], 2.0)
            self.assertAlmostEqual(loaded["detector_bbox_scale"], 1.0)
            self.assertEqual(loaded["visual_bbox_source"], "yolo_left_right_detector")
            scale = resolve_sidecar_bbx_scale_to_v6_1p5x(loaded, normalize_to_v6_1p5x=True)
            self.assertAlmostEqual(scale, 1.5)

    def test_online_frontend_no_double_scaling_and_batch_collation(self) -> None:
        frontend = _DummyOnlineFrontend()
        unnorm_batch = {"visual_condition_source": ["yolo", "gt_aug"]}
        factors_unnorm = frontend._online_hamer_rescale_factors(unnorm_batch, 2)
        self.assertTrue(
            torch.allclose(factors_unnorm, torch.tensor([2.0, 4.0 / 3.0], dtype=torch.float32))
        )

        s0 = {
            "mode": "reconstruction",
            "caption": "",
            "has_text": False,
            "length": 4,
            "bbx_xys": torch.ones(4, 2, 3),
            "visual_condition_source": "yolo",
            "bbx_xys_v6_1p5x_normalized": True,
            "sidecar_bbx_applied_scale": 1.5,
            "mask": {"valid": True},
        }
        s1 = {
            "mode": "reconstruction",
            "caption": "",
            "has_text": False,
            "length": 4,
            "bbx_xys": torch.ones(4, 2, 3),
            "visual_condition_source": "gt_aug",
            "bbx_xys_v6_1p5x_normalized": True,
            "sidecar_bbx_applied_scale": 1.0,
            "mask": {"valid": True},
        }
        collated = collate_by_length([s0, s1])
        factors_norm = frontend._online_hamer_rescale_factors(collated, 2)
        self.assertTrue(
            torch.allclose(factors_norm, torch.tensor([4.0 / 3.0, 4.0 / 3.0], dtype=torch.float32))
        )


if __name__ == "__main__":
    unittest.main()
