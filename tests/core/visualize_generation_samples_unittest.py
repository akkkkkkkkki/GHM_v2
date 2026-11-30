"""Exercise dataset routing through the real generation launcher without inference."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import h5py


ROOT = Path(__file__).resolve().parents[2]


class GenerationSampleLauncherTest(unittest.TestCase):
    def test_recovery_checkpoint_paths_and_viewer_outputs_agree(self):
        with tempfile.TemporaryDirectory(prefix="recovery visual ") as tmp:
            root = Path(tmp)
            # No /runs/ marker, and an epoch in the run name: neither should
            # turn a step checkpoint into recovery__epoch99 in the exporter.
            run = root / "training" / "fixture_epoch99"
            recovery = run / "checkpoints" / "recovery"
            recovery.mkdir(parents=True)
            (run / "resolved_config.yaml").write_text("logging:\n  checkpoint_dir: null\n")
            checkpoints = [recovery / f"step{step:08d}.ckpt" for step in (140000, 150000)]
            for checkpoint in checkpoints:
                checkpoint.touch()
            package = root / "packages" / "hot3d" / "test" / "seq_1.h5"
            package.parent.mkdir(parents=True)
            package.touch()
            env = os.environ.copy()
            env.update({"PYTHON": sys.executable, "EXP": "", "RUN_BBX_CONDITION": "0"})
            cases = [
                ("absolute", checkpoints[0], ["--ckpt", str(checkpoints[0])]),
                ("relative", checkpoints[1], ["--ckpt-path", str(checkpoints[1].relative_to(root))]),
                ("legacy", checkpoints[0], [
                    "--run-name", run.name, "--runs-root", str(run.parent),
                    "--checkpoints", "recovery/step00140000.ckpt",
                ]),
            ]
            for name, checkpoint, selection_args in cases:
                with self.subTest(name=name):
                    output = root / name
                    cmd = [
                        "bash", str(ROOT / "visualize_generation_samples.sh"),
                        *selection_args,
                        "--packages-root", str(root / "packages"),
                        "--hot3d-root", str(root / "packages" / "hot3d"),
                        "--datasets", "hot3d:test", "--samples-per-dataset", "1",
                        "--visual-condition", "base", "--visualization", "web",
                        "--tasks", "generation,generation_wrist",
                        "--gpus", "0", "--parallel", "1",
                        "--out-root", str(output), "--dry-run",
                    ]
                    result = subprocess.run(
                        cmd, cwd=root, env=env, capture_output=True, text=True, timeout=90,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    expected = output / "hot3d" / "test" / f"{run.name}__{checkpoint.stem}"
                    demos = [shlex.split(line) for line in result.stdout.splitlines()
                             if "script/demo.py" in line]
                    exporters = [shlex.split(line) for line in result.stdout.splitlines()
                                 if "script/export_generation_contact_viewer.py" in line]
                    self.assertEqual(len(demos), 2)
                    self.assertEqual(len(exporters), 2)
                    for command in demos:
                        task = command[command.index("--mode") + 1]
                        self.assertEqual(command[command.index("--ckpt-path") + 1], str(checkpoint))
                        self.assertNotIn("--exp", command)
                        self.assertEqual(
                            command[command.index("--out-dir") + 1],
                            str(expected / "seq_1" / ".work" / task),
                        )
                    for command in exporters:
                        index = command.index("script/export_generation_contact_viewer.py")
                        self.assertEqual(command[index + 1], str(expected))
                    self.assertTrue(list((output / "selections").glob(f"{run.name}__*.json")))

    def test_direct_checkpoint_rejects_missing_file_and_conflicting_selectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "step00140000.ckpt"
            for extra, message in [
                ([], "Checkpoint not found"),
                (["--epochs", "24"], "cannot be combined"),
                (["--run-name", "another_run"], "cannot be combined"),
                (["--checkpoints", "last.ckpt"], "cannot be combined"),
            ]:
                with self.subTest(extra=extra):
                    result = subprocess.run(
                        ["bash", str(ROOT / "visualize_generation_samples.sh"),
                         "--ckpt", str(checkpoint), *extra, "--dry-run"],
                        capture_output=True, text=True, timeout=10,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertNotIn("Selecting samples", result.stdout)

    def test_sidecar_overrides_reach_selection_and_both_inference_tasks(self):
        # Spaces also exercise quoting across the nested Bash/Python launchers.
        with tempfile.TemporaryDirectory(prefix="generation visual ") as tmp:
            root = Path(tmp)
            checkpoint_dir = root / "runs" / "fixture" / "checkpoints"
            checkpoint_dir.mkdir(parents=True)
            (checkpoint_dir / "epoch24-loss.ckpt").touch()
            shared = root / "shared sidecars"
            hot3d = root / "hot3d sidecars"
            arctic = root / "arctic sidecars"
            splits = {"hot3d": "test", "oakink2clip": "val", "arctic": "test"}
            for dataset, split in splits.items():
                package = root / "packages" / dataset / split / "seq_1.h5"
                package.parent.mkdir(parents=True)
                package.touch()
                # Put a HOT3D sidecar in both roots, so an ignored override
                # would select a plausible but incorrect detector revision.
                roots = [shared, hot3d] if dataset == "hot3d" else [
                    arctic if dataset == "arctic" else shared
                ]
                for sidecar_root in roots:
                    path = sidecar_root / dataset / split / "detector_1.h5"
                    path.parent.mkdir(parents=True)
                    with h5py.File(path, "w") as handle:
                        handle.attrs["source_h5"] = str(package)

            for mode in ("environment", "cli", "shared_default"):
                with self.subTest(mode=mode):
                    output = root / mode
                    env = os.environ.copy()
                    env.pop("HOT3D_YOLO_VISUAL_SIDECAR_ROOT", None)
                    env.update({
                        "PYTHON": sys.executable,
                        "EXP": "",
                        "RUN_BBX_CONDITION": "0",
                        "GENHAND_DATASET_INDEX_CACHE_DIR": str(output / "indices"),
                    })
                    cmd = [
                        "bash", str(ROOT / "visualize_generation_samples.sh"),
                        "--run-name", "fixture", "--epochs", "24",
                        "--runs-root", str(root / "runs"),
                        "--packages-root", str(root / "packages"),
                        "--hot3d-root", str(root / "packages" / "hot3d"),
                        "--arctic-root", str(root / "packages" / "arctic"),
                        "--yolo-sidecar-root", str(shared),
                        "--arctic-yolo-sidecar-root", str(arctic),
                        "--datasets", ",".join(f"{d}:{s}" for d, s in splits.items()),
                        "--samples-per-dataset", "1",
                        "--tasks", "generation,generation_wrist",
                        "--visual-condition", "yolo", "--visualization", "web",
                        "--gpus", "0", "--parallel", "1",
                        "--out-root", str(output), "--dry-run",
                    ]
                    if mode == "environment":
                        env["HOT3D_YOLO_VISUAL_SIDECAR_ROOT"] = str(hot3d)
                    elif mode == "cli":
                        env["HOT3D_YOLO_VISUAL_SIDECAR_ROOT"] = str(root / "unused")
                        cmd += ["--hot3d-yolo-sidecar-root", str(hot3d)]
                    result = subprocess.run(
                        cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                        timeout=90,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    expected = {
                        "hot3d": shared if mode == "shared_default" else hot3d,
                        "oakink2clip": shared,
                        "arctic": arctic,
                    }
                    selection = next((output / "selections").glob("*.json"))
                    rows = json.loads(selection.read_text())["selections"]
                    self.assertEqual(len(rows), 3)
                    for row in rows:
                        self.assertEqual(row["sequence_ids"], ["1"])
                        self.assertEqual(row["visual_sidecar_root"], str(expected[row["dataset"]]))
                    # A cold persistent-index diagnostic used to enter this TSV
                    # and get interpreted as an extra dataset by the shell.
                    self.assertIn("[dataset-index] cache built", result.stderr)
                    self.assertEqual(len(selection.with_suffix(".tsv").read_text().splitlines()), 3)
                    self.assertNotIn("[dataset-index]", selection.with_suffix(".tsv").read_text())

                    demo_commands = []
                    for line in result.stdout.splitlines():
                        if "script/demo.py" in line:
                            demo_commands.append(shlex.split(line))
                    self.assertEqual(len(demo_commands), 6)
                    seen = set()
                    for command in demo_commands:
                        package = Path(command[command.index("--h5-path") + 1])
                        dataset = package.parent.parent.name
                        task = command[command.index("--mode") + 1]
                        seen.add((dataset, task))
                        self.assertEqual(command[command.index("script/demo.py") - 1], sys.executable)
                        self.assertEqual(
                            command[command.index("--visual-sidecar-root") + 1],
                            str(expected[dataset]),
                        )
                    self.assertEqual(seen, {
                        (dataset, task) for dataset in splits
                        for task in ("generation", "generation_wrist")
                    })


if __name__ == "__main__":
    unittest.main()
