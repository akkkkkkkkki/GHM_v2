from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import h5py

from hand_eval.scripts.build_generation_manifest import build_manifest


class GenerationManifestBuilderTest(unittest.TestCase):
    def test_public_builder_discovers_rollout_and_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "seq_5.h5"
            h5_path.touch()
            artifact_dir = (
                root / "outputs" / "rollout_2" / "seq_5" / ".work" / "generation"
            )
            artifact_dir.mkdir(parents=True)
            (artifact_dir / "predict_output.pt").touch()
            (artifact_dir / "input_sample.info.json").write_text(
                json.dumps({"sample_path": str(h5_path), "fps": 30.0}),
                encoding="utf-8",
            )
            manifest_path = root / "metrics" / "manifest.json"

            payload = build_manifest(
                output=manifest_path,
                genhand_roots=[root / "outputs"],
            )

            self.assertTrue(manifest_path.is_file())
            self.assertEqual(len(payload["entries"]), 1)
            entry = payload["entries"][0]
            self.assertEqual(entry["condition_id"], "seq_5")
            self.assertEqual(entry["rollout_id"], "rollout_2")
            self.assertEqual(entry["gt_h5"], str(h5_path.resolve()))

    def test_latentact_protocol_reads_per_sample_fps_and_camera_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "seq_7.h5"
            with h5py.File(h5_path, "w") as handle:
                handle.attrs["fps"] = 30.0
                handle.attrs["source_fps"] = 24.46
            artifact_dir = root / "rollout_0" / "seq_7"
            artifact_dir.mkdir(parents=True)
            (artifact_dir / "predicted_motion.npy").touch()
            (artifact_dir / "metadata.json").write_text(
                json.dumps({"h5": str(h5_path), "seed": 0}),
                encoding="utf-8",
            )

            payload = build_manifest(
                output=root / "manifest.json",
                latentact_roots=[root / "rollout_0"],
                protocol="latentact_30step",
            )

            entry = payload["entries"][0]
            self.assertAlmostEqual(entry["fps"], 24.46)
            self.assertEqual(entry["gt_fps"], 30.0)
            self.assertTrue(entry["options"]["use_predicted_camera_rotation"])
            self.assertEqual(
                entry["options"]["evaluation_protocol"], "latentact_30step"
            )


if __name__ == "__main__":
    unittest.main()
