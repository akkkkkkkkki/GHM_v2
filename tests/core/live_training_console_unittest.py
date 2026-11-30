import os
import select
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from script.live_training_console import classify, console_ancestor, ROOT


class ConsoleRelayTest(unittest.TestCase):
    def test_progress_coalesces_but_traceback_survives(self):
        text = 'Epoch 0: 1/20 train/loss=0.4\rEpoch 0: 2/20 train/loss=0.3\rTraceback (most recent call last):\nRuntimeError: broken\n'
        progress, errors = classify(text)
        self.assertIn('2/20', progress)
        self.assertEqual(errors, ['Traceback (most recent call last):', 'RuntimeError: broken'])

    def test_attach_to_existing_pipe_without_restarting_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run/'train.log').write_text('Epoch 0: 2/20 train/loss=0.3\r')
            (run/'watcher.log').write_text('RuntimeError: synthetic failure\n')
            owner = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdout=subprocess.PIPE)
            relay = None
            try:
                self.assertEqual(console_ancestor(owner.pid), owner.pid)
                relay = subprocess.Popen([sys.executable, '-m', 'script.live_training_console', '--run-dir', str(run), '--owner-pid', str(owner.pid)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                deadline = time.monotonic() + 10
                captured = b''
                while time.monotonic() < deadline and (b'synthetic failure' not in captured or b'train/loss' not in captured):
                    ready, _, _ = select.select([owner.stdout], [], [], 0.1)
                    if ready:
                        captured += os.read(owner.stdout.fileno(), 65536)
                self.assertIn(b'synthetic failure', captured)
                self.assertIn(b'train/loss', captured)
                self.assertIsNone(owner.poll())
            finally:
                if relay is not None:
                    relay.terminate(); relay.communicate(timeout=5)
                owner.terminate(); owner.communicate(timeout=5)


if __name__ == '__main__':
    unittest.main()
