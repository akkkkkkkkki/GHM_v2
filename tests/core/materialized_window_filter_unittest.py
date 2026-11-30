import unittest
from pathlib import Path

from dataset.hand_dataset import HandDataset


class MaterializedWindowFilterTest(unittest.TestCase):
    def test_drops_last_window_per_sequence_but_preserves_singletons(self) -> None:
        files = [
            Path("seq_0_w0000_s000000_e000120.h5"),
            Path("seq_0_w0001_s000120_e000240.h5"),
            Path("seq_0_w0002_s000200_e000320.h5"),
            Path("seq_1_w0000_s000000_e000120.h5"),
            Path("ordinary_sequence.h5"),
        ]

        filtered = HandDataset._without_last_materialized_windows(files)

        self.assertEqual(
            filtered,
            [
                Path("seq_0_w0000_s000000_e000120.h5"),
                Path("seq_0_w0001_s000120_e000240.h5"),
                Path("seq_1_w0000_s000000_e000120.h5"),
                Path("ordinary_sequence.h5"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
