from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import torch

from script.eval_metrics.sequence_hybrid import resolve_prediction_faces


class ResolvePredictionFacesTest(unittest.TestCase):
    def test_uses_prediction_faces_without_loading_assets(self) -> None:
        prediction = {
            "left_faces": torch.tensor([[0, 1, 2]]),
            "right_faces": torch.tensor([[3, 4, 5]]),
        }
        with mock.patch(
            "script.eval_metrics.sequence_hybrid._mano_faces_from_assets"
        ) as fallback:
            faces, sources = resolve_prediction_faces(prediction, Path("assets"))

        fallback.assert_not_called()
        torch.testing.assert_close(faces["left"], prediction["left_faces"])
        torch.testing.assert_close(faces["right"], prediction["right_faces"])
        self.assertEqual(sources["left"], "source_prediction:left_faces")
        self.assertEqual(sources["right"], "source_prediction:right_faces")

    def test_recovers_only_missing_side_from_mano_assets(self) -> None:
        prediction = {"left_faces": torch.tensor([[0, 1, 2]])}
        fallback_faces = torch.tensor([[6, 7, 8]])
        with mock.patch(
            "script.eval_metrics.sequence_hybrid._mano_faces_from_assets",
            return_value=fallback_faces,
        ) as fallback:
            faces, sources = resolve_prediction_faces(prediction, Path("assets"))

        fallback.assert_called_once_with(str(Path("assets").resolve()), "right")
        torch.testing.assert_close(faces["left"], prediction["left_faces"])
        torch.testing.assert_close(faces["right"], fallback_faces)
        self.assertEqual(sources["left"], "source_prediction:left_faces")
        self.assertEqual(
            sources["right"],
            f"mano_assets:{Path('assets').resolve()}",
        )

    def test_rejects_invalid_faces_from_either_source(self) -> None:
        prediction = {
            "left_faces": torch.tensor([0, 1, 2]),
            "right_faces": torch.tensor([[3, 4, 5]]),
        }
        with self.assertRaisesRegex(ValueError, "left MANO faces"):
            resolve_prediction_faces(prediction, Path("assets"))


if __name__ == "__main__":
    unittest.main()
