from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from script.eval_metrics.run_hot3d_hawor_missing_model import (
    attach_visual_sidecar,
    resolve_hot3d_visual_sidecar,
    strict_clear_missing_conditions,
)


class Hot3dMissingVisualConditionTest(unittest.TestCase):
    def test_attach_sidecar_then_clear_only_selected_hand_frame(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_path = root / "sample.pt"
            sidecar_path = root / "visual.pt"
            torch.save(
                {
                    "length": 3,
                    "bbx_xys": torch.zeros(3, 2, 3),
                    "kp2d": torch.full((3, 2, 21, 2), 5.0),
                    "mask": {},
                },
                sample_path,
            )
            torch.save(
                {
                    "f_imgseq": torch.ones(3, 2, 4),
                    "bbx_xys": torch.full((3, 2, 3), 2.0),
                    "mask": {
                        "has_f_imgseq_mask": torch.ones(3, 2, dtype=torch.bool),
                        "has_bbx_mask": torch.ones(3, 2, dtype=torch.bool),
                    },
                },
                sidecar_path,
            )

            attached = attach_visual_sidecar(sample_path, sidecar_path)
            stats = strict_clear_missing_conditions(
                sample_path,
                [{"frame_offset": 1, "side_index": 0}],
            )
            sample = torch.load(sample_path, map_location="cpu", weights_only=False)

            self.assertEqual(attached, {"f_imgseq_valid": 6, "bbx_valid": 6})
            self.assertEqual(stats["missing"], 1)
            self.assertTrue(torch.equal(sample["f_imgseq"][1, 0], torch.zeros(4)))
            self.assertTrue(torch.equal(sample["bbx_xys"][1, 0], torch.zeros(3)))
            self.assertFalse(bool(sample["mask"]["has_f_imgseq_mask"][1, 0]))
            self.assertFalse(bool(sample["mask"]["has_bbx_mask"][1, 0]))
            self.assertEqual(float(sample["kp2d"][1, 0, :, 2].sum()), 0.0)
            self.assertGreater(float(sample["f_imgseq"][0, 0].abs().sum()), 0.0)
            self.assertTrue(bool(sample["mask"]["has_f_imgseq_mask"][0, 0]))

    def test_strict_clear_explains_missing_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sample_path = Path(directory) / "sample.pt"
            torch.save(
                {
                    "length": 1,
                    "bbx_xys": torch.zeros(1, 2, 3),
                    "kp2d": torch.zeros(1, 2, 21, 2),
                    "mask": {"has_bbx_mask": torch.ones(1, 2, dtype=torch.bool)},
                },
                sample_path,
            )
            with self.assertRaisesRegex(RuntimeError, "--visual-sidecar-root"):
                strict_clear_missing_conditions(
                    sample_path,
                    [{"frame_offset": 0, "side_index": 0}],
                )

    def test_resolve_standard_hot3d_sidecar_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = root / "hot3d" / "test" / "hot3dclip_7.h5"
            expected.parent.mkdir(parents=True)
            expected.touch()
            self.assertEqual(resolve_hot3d_visual_sidecar(root, "test", "7"), expected)


if __name__ == "__main__":
    unittest.main()
