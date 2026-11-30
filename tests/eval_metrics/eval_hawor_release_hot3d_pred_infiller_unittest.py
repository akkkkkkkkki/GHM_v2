from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from script.eval_metrics.eval_hawor_release_hot3d_pred_infiller import (
    read_prediction_cache,
    split_track_chunks,
    write_prediction_cache,
)


def track_row(frame: int, detected: bool) -> dict[str, object]:
    return {
        "frame": frame,
        "det": detected,
        "det_box": np.asarray([[frame, 0, frame + 1, 1, 1]], dtype=np.float32),
    }


class HaworPredInfillerTest(unittest.TestCase):
    def test_split_track_chunks_matches_contiguous_minimum(self) -> None:
        track = [
            track_row(index, index in {0, 1, 3, 4, 5, 7})
            for index in range(8)
        ]
        frames, boxes, valid = split_track_chunks(
            track,
            exists=np.ones(8, dtype=bool),
            length=8,
            min_chunk_len=2,
        )
        self.assertEqual([value.tolist() for value in frames], [[0, 1], [3, 4, 5]])
        self.assertEqual([len(value) for value in boxes], [2, 3])
        self.assertEqual(int(valid.sum()), 6)

    def test_prediction_cache_rejects_changed_identity(self) -> None:
        length = 4
        parameters = {
            "trans": np.zeros((2, length, 3), dtype=np.float32),
            "rot": np.zeros((2, length, 3), dtype=np.float32),
            "hand_pose": np.zeros((2, length, 45), dtype=np.float32),
            "betas": np.zeros((2, length, 10), dtype=np.float32),
        }
        valid = np.ones((2, length), dtype=bool)
        meta = {"video": "test", "length": length, "min_chunk_len": 16}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.npz"
            write_prediction_cache(path, parameters=parameters, valid=valid, meta=meta)
            loaded = read_prediction_cache(path, meta)
            self.assertIsNotNone(loaded)
            changed = dict(meta)
            changed["min_chunk_len"] = 1
            self.assertIsNone(read_prediction_cache(path, changed))


if __name__ == "__main__":
    unittest.main()
