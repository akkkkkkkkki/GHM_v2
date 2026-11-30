"""Exercise the real launch shell with stub training and tmux processes."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "train_sh/1008_full_big_hamer_kp2d_reconstruction.sh"

PYTHON_STUB = '''#!/usr/bin/python3
import json, os, shlex, sys
from pathlib import Path
def record(kind, **values):
    with open(os.environ['TEST_EVENTS'], 'a') as f:
        f.write(json.dumps(dict(kind=kind, **values)) + '\\n')
if sys.argv[1] == '-':
    code = sys.stdin.read()
    if 'build_cfg' in code:
        run, ckpt = os.environ['TEST_RUN'], os.environ['TEST_CHECKPOINTS']
        Path(os.environ['LAUNCH_PATHS_FILE']).write_text(
            'LAUNCH_RUN_DIR=' + shlex.quote(run) + '\\n' +
            'LAUNCH_CHECKPOINT_DIR=' + shlex.quote(ckpt) + '\\n')
        record('preflight', timestamp=os.environ['GENHAND_RUN_TIMESTAMP'])
    else:
        record('readiness')
        sys.argv = sys.argv[1:]
        exec(compile(code, '<readiness>', 'exec'))
elif sys.argv[1].endswith('auto_eval_checkpoints.py'):
    run = Path(sys.argv[sys.argv.index('--run-dir') + 1])
    record('watcher', args=sys.argv[1:], run_dir=str(run))
    (run / 'auto_eval/state.json').write_text(json.dumps(
        dict(pid=int(os.environ['TEST_LIVE_PID']), run_dir=str(run), status='watching')))
elif sys.argv[1:3] == ['-m', 'torch.distributed.run']:
    record('training', args=sys.argv[1:], timestamp=os.environ['GENHAND_RUN_TIMESTAMP'])
    raise SystemExit(int(os.environ.get('TEST_TRAIN_EXIT', '0')))
else:
    raise SystemExit('unexpected python invocation: ' + repr(sys.argv))
'''

TMUX_STUB = '''#!/usr/bin/python3
import os, subprocess, sys
if sys.argv[1] == 'has-session':
    raise SystemExit(1)
if sys.argv[1] == 'new-session':
    if os.environ.get('TEST_FAIL_WATCHER') == '1':
        raise SystemExit(2)
    raise SystemExit(subprocess.run(sys.argv[-1], shell=True).returncode)
raise SystemExit('unexpected tmux invocation: ' + repr(sys.argv))
'''


class HamerLauncherTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hamer launcher ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        for name, code in (("python", PYTHON_STUB), ("tmux", TMUX_STUB)):
            path = bin_dir / name
            path.write_text(code)
            path.chmod(0o755)
        self.run = self.root / "runs/training_20261012_120000"
        self.checkpoints = self.root / "custom checkpoints"
        self.events = self.root / "events.jsonl"
        self.env = dict(os.environ, PYTHON=str(bin_dir / "python"),
                        GENMO_PYTHON=str(bin_dir / "python"),
                        PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                        AUTO_EVAL="1", DRY_RUN="0", PREFLIGHT_ONLY="0",
                        GENHAND_RUN_TIMESTAMP="20261012_120000",
                        TEST_RUN=str(self.run), TEST_CHECKPOINTS=str(self.checkpoints),
                        TEST_EVENTS=str(self.events), TEST_LIVE_PID=str(os.getpid()))

    def launch(self, **overrides):
        return subprocess.run(["bash", str(LAUNCHER)], cwd=ROOT,
                              env=dict(self.env, **overrides), capture_output=True,
                              text=True, timeout=30)

    def read_events(self):
        return [json.loads(line) for line in self.events.read_text().splitlines()]

    def test_one_command_starts_watcher_before_training_and_uses_actual_paths(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        events = self.read_events()
        self.assertEqual([e["kind"] for e in events],
                         ["preflight", "watcher", "readiness", "training"])
        watcher = events[1]
        args = watcher["args"]
        self.assertEqual(watcher["run_dir"], str(self.run))
        self.assertEqual(args[args.index("--checkpoint-dir") + 1],
                         str(self.checkpoints / "recovery"))
        self.assertIn("eval_common70_hamer_kp2d_pair.py", " ".join(args))
        self.assertEqual(events[0]["timestamp"], events[-1]["timestamp"])

    def test_dry_run_starts_no_processes_or_run_directory(self):
        result = self.launch(DRY_RUN="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([e["kind"] for e in self.read_events()], ["preflight"])
        self.assertFalse(self.run.exists())
        self.assertIn("training and watcher not started", result.stdout)

    def test_failed_watcher_does_not_start_training(self):
        result = self.launch(TEST_FAIL_WATCHER="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([e["kind"] for e in self.read_events()], ["preflight"])
        self.assertIn("training was not started", result.stderr)

    def test_existing_run_is_not_reused(self):
        self.run.mkdir(parents=True)
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Run directory already exists", result.stderr)
        self.assertEqual([e["kind"] for e in self.read_events()], ["preflight"])

    def test_training_exit_code_is_preserved_and_watcher_state_remains(self):
        result = self.launch(TEST_TRAIN_EXIT="9")
        self.assertEqual(result.returncode, 9, result.stderr)
        self.assertTrue((self.run / "auto_eval/state.json").is_file())

    def test_training_only_opt_out(self):
        result = self.launch(AUTO_EVAL="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([e["kind"] for e in self.read_events()], ["preflight", "training"])


if __name__ == "__main__":
    unittest.main()
