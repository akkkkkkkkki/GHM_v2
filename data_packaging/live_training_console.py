"""Mirror training progress and diagnostic logs into a job's existing console."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ERROR = re.compile(r"Traceback|Error|Exception|SIG[A-Z]+|failed|non.?finite|\bnan\b", re.I)


def process_identity(pid):
    try:
        # Start time disambiguates a recycled PID. comm can contain spaces.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def console_ancestor(pid):
    seen = set()
    while pid > 0 and pid not in seen:
        seen.add(pid)
        try:
            target = str(Path(f"/proc/{pid}/fd/1").readlink())
            if target.startswith("pipe:[") or target.startswith("/dev/pts/"):
                return pid
            status = Path(f"/proc/{pid}/status").read_text()
            pid = int(re.search(r"^PPid:\s*(\d+)", status, re.M)[1])
        except (OSError, TypeError):
            break
    raise RuntimeError("No ancestor with a console pipe/terminal; refusing to write back into a log file")


def classify(text, *, initial=False):
    progress = None
    messages = []
    for line in ANSI.sub("", text).replace("\r", "\n").splitlines():
        line = line.strip()
        if not line:
            continue
        if "Epoch " in line and "train/loss" in line and "Traceback" not in line:
            progress = line
        elif not line.startswith("[cmd]") and (not initial or ERROR.search(line)):
            messages.append(line)
    return progress, messages[-50:]


def print_log_tail(path, lines=50):
    """Expose child-launcher errors even when training never reached relay startup."""
    try:
        with path.open("rb") as source:
            source.seek(max(0, path.stat().st_size - 32768))
            text = source.read().decode(errors="replace")
        print(f"failure details from {path}:\n" + "\n".join(text.splitlines()[-lines:]), flush=True)
    except OSError as exc:
        print(f"Could not read failure log {path}: {exc}", flush=True)


def mirror(run_dir, owner_pid, console_pid, progress_seconds=15):
    owner_start = process_identity(owner_pid)
    console_start = process_identity(console_pid)
    if owner_start is None or console_start is None:
        raise RuntimeError("Training supervisor/console process no longer exists")
    target = str(Path(f"/proc/{console_pid}/fd/1").readlink())
    if not (target.startswith("pipe:[") or target.startswith("/dev/pts/")):
        raise RuntimeError("Console destination is a file, refusing a recursive log mirror")
    label = run_dir.name.split("_2026")[0].removeprefix("1106_rebuttal_").removeprefix("1106_full_big_")
    stop = False

    def interrupted(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with (run_dir / "console_relay.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd = os.open(f"/proc/{console_pid}/fd/1", os.O_WRONLY | os.O_NONBLOCK)
        positions = {}
        pending_progress = None
        last_progress = 0.0
        last_status = 0.0

        def emit(source, line):
            data = f"[console:{label}][{source}] {line}\n".encode()
            if len(data) > 3800:
                data = data[:1800].decode(errors="ignore").encode() + b" ... " + data[-1800:].decode(errors="ignore").encode()
            try:
                os.write(fd, data)
            except BlockingIOError:
                # Console backpressure must never slow the actual training.
                pass

        try:
            emit("relay", "attached; progress every 15s; training/evaluation errors forwarded; full logs preserved")
            while True:
                paths = [run_dir / name for name in ("train.log", "watcher.log", "keeper.log")]
                paths += list((run_dir / "auto_eval/logs").glob("*.log"))
                paths += list((run_dir / "auto_eval/official_v7/logs").glob("*.log"))
                for path in paths:
                    try:
                        size = path.stat().st_size
                        initial = path not in positions
                        offset = positions.get(path, max(0, size - 16384))
                        if size < offset:
                            offset = 0
                        if size == offset:
                            continue
                        with path.open("rb") as source:
                            source.seek(max(offset, size - 65536))
                            text = source.read().decode(errors="replace")
                            positions[path] = source.tell()
                        progress, messages = classify(text, initial=initial)
                        if progress:
                            pending_progress = progress
                        for line in messages:
                            emit(str(path.relative_to(run_dir)) + (":recent" if initial else ""), line)
                    except FileNotFoundError:
                        continue
                now = time.monotonic()
                finished = stop or process_identity(owner_pid) != owner_start or process_identity(console_pid) != console_start
                if pending_progress and (finished or now - last_progress >= progress_seconds):
                    emit("train", pending_progress)
                    pending_progress = None
                    last_progress = now
                if finished or now - last_status >= 15:
                    (run_dir / "console_relay.status.json").write_text(json.dumps({
                        "pid": os.getpid(), "owner_pid": owner_pid, "console_pid": console_pid,
                        "status": "stopped" if finished else "running", "updated_epoch": time.time(),
                    }) + "\n")
                    last_status = now
                if finished:
                    break
                time.sleep(2)
        finally:
            os.close(fd)


def start_console_relay(run_dir):
    """Attach future launcher runs, also walking past parallel-child log files."""
    try:
        owner = os.getpid()
        console = console_ancestor(owner)
        handle = (run_dir / "console_relay.log").open("a", buffering=1)
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "script.live_training_console", "--run-dir", str(run_dir),
             "--owner-pid", str(owner), "--console-pid", str(console)],
            cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
        )
        return process, handle
    except OSError as exc:
        print(f"[console-relay] unavailable: {exc}; original file logs remain available", flush=True)
    except RuntimeError as exc:
        print(f"[console-relay] {exc}; original file logs remain available", flush=True)
    return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--owner-pid", type=int, required=True)
    parser.add_argument("--console-pid", type=int)
    args = parser.parse_args()
    mirror(args.run_dir, args.owner_pid, args.console_pid or console_ancestor(args.owner_pid))


if __name__ == "__main__":
    main()
