#!/usr/bin/env python3
"""Run one LatentAct rollout over a prepared HoloAssist comparison set."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import subprocess
from typing import Any


DEFAULT_LATENTACT_ROOT = Path("/inspire/hdd/project/robot-dna/ky26130/latentact")
DEFAULT_PYTHON = Path("/root/miniconda3/envs/genmo/bin/python")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--parallel", type=int, default=None)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--latentact-root", type=Path, default=DEFAULT_LATENTACT_ROOT)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--mano-path", type=Path, required=True)
    # demo_headless.py declares --fps as an integer, so preserve that type when
    # forwarding the value ("5.0" is rejected by argparse there).
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def quote(command: list[str]) -> str:
    return " ".join(shlex.quote(value) for value in command)


def expected_paths(output_dir: Path, seq_id: int) -> tuple[Path, Path]:
    sample_dir = output_dir / f"seq_{seq_id}"
    return sample_dir / "predicted_motion.npy", sample_dir / "metadata.json"


def is_complete(
    output_dir: Path,
    record: dict[str, Any],
    seed: int,
    *,
    stochastic: bool,
) -> bool:
    prediction, metadata_path = expected_paths(output_dir, int(record["seq_id"]))
    if not prediction.is_file() or prediction.stat().st_size == 0:
        return False
    if not metadata_path.is_file():
        return False
    try:
        metadata = read_json(metadata_path)
        metadata_h5 = Path(str(metadata.get("h5", ""))).resolve()
        expected_h5 = Path(str(record["h5"])).resolve()
        return bool(
            int(metadata.get("seed", -1)) == seed
            and bool(metadata.get("stochastic")) == stochastic
            and metadata_h5 == expected_h5
            and str(metadata.get("text", "")) == str(record["latentact_text"])
            and [int(value) for value in metadata.get("contact_pixel", [])]
            == [int(value) for value in record["contact_pixel"]]
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def command_for(args: argparse.Namespace, record: dict[str, Any]) -> list[str]:
    seq_id = int(record["seq_id"])
    contact_x, contact_y = (int(value) for value in record["contact_pixel"])
    command = [
        str(args.python),
        str(args.latentact_root / "demo_headless.py"),
        "--h5",
        str(Path(record["h5"]).resolve()),
        "--h5-frame",
        "0",
        "--text",
        str(record["latentact_text"]),
        "--contact-x",
        str(contact_x),
        "--contact-y",
        str(contact_y),
        "--checkpoint-dir",
        str(args.checkpoint_dir),
        "--output-dir",
        str(args.output_dir),
        "--name",
        f"seq_{seq_id}",
        "--geometry-source",
        "h5",
        "--renderer",
        "none",
        "--fps",
        str(args.fps),
        "--seed",
        str(args.seed),
        "--mano-path",
        str(args.mano_path),
        "--skip-render",
    ]
    if not args.deterministic:
        command.append("--stochastic")
    return command


def tail(path: Path, lines: int = 40) -> str:
    if not path.is_file():
        return ""
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    )


def run_gpu_queue(
    args: argparse.Namespace,
    gpu_id: str,
    records: list[dict[str, Any]],
) -> list[tuple[int, str]]:
    statuses: list[tuple[int, str]] = []
    logs_root = args.output_dir / "logs"
    logs_root.mkdir(parents=True, exist_ok=True)
    for record in records:
        seq_id = int(record["seq_id"])
        if is_complete(
            args.output_dir,
            record,
            args.seed,
            stochastic=not args.deterministic,
        ):
            statuses.append((seq_id, "reused"))
            print(f"[LatentAct seq_{seq_id}] reused", flush=True)
            continue
        command = command_for(args, record)
        log_path = logs_root / f"seq_{seq_id}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        with log_path.open("w", encoding="utf-8") as log_file:
            result = subprocess.run(
                command,
                cwd=args.latentact_root,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"LatentAct seq_{seq_id} failed on GPU {gpu_id}; log={log_path}\n"
                f"{tail(log_path)}"
            )
        if not is_complete(
            args.output_dir,
            record,
            args.seed,
            stochastic=not args.deterministic,
        ):
            raise RuntimeError(
                f"LatentAct seq_{seq_id} exited successfully but its artifact or "
                f"metadata is incomplete; log={log_path}\n{tail(log_path)}"
            )
        statuses.append((seq_id, f"gpu={gpu_id}"))
        print(f"[LatentAct seq_{seq_id}] completed (gpu={gpu_id})", flush=True)
    return statuses


def main() -> int:
    args = parse_args()
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.parallel is not None and args.parallel <= 0:
        raise ValueError("--parallel must be positive")
    args.selection = args.selection.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.python = args.python.expanduser().resolve()
    args.latentact_root = args.latentact_root.expanduser().resolve()
    args.checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    args.mano_path = args.mano_path.expanduser().resolve()

    required = [
        args.selection,
        args.python,
        args.latentact_root / "demo_headless.py",
        args.mano_path,
    ]
    required.extend(
        args.checkpoint_dir / name
        for name in ("indexer.tar", "interpred.tar", "opt.txt", "ranges.pkl")
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing LatentAct inputs: {missing}")

    selection = read_json(args.selection)
    records = selection.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"No records in {args.selection}")
    allowed_benchmark_splits = {"tasks/val", "tasks/test"}
    record_splits = {str(record.get("latentact_split", "")) for record in records}
    is_benchmark_selection = bool(
        len(record_splits) == 1
        and record_splits <= allowed_benchmark_splits
    )
    is_asymmetric_train_diagnostic = bool(
        record_splits == {"tasks/train"}
        and selection.get("latentact_setting") == "tasks"
        and selection.get("latentact_split") == "train"
        and selection.get("genhand_split") == "val"
        and selection.get("diagnostic_subset") is True
        and selection.get("asymmetric_split_note")
        and all(
            record.get("genhand_train_video_overlap") is False
            for record in records
        )
    )
    nonzero_starts = [
        record
        for record in records
        if int(record.get("latentact_window_start", 0)) != 0
    ]
    if (
        selection.get("dataset") != "holoassist"
        or not (is_benchmark_selection or is_asymmetric_train_diagnostic)
        or nonzero_starts
    ):
        raise ValueError(
            "Selection must be an audited HoloAssist LatentAct action-start "
            "protocol: tasks/{val,test}, or an explicitly marked tasks/train "
            "intersect GenHand-val diagnostic"
        )
    for record in records:
        h5_path = Path(str(record.get("h5", ""))).resolve()
        if not h5_path.is_file():
            raise FileNotFoundError(h5_path)

    gpu_ids = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpu_ids or any(not value.isdigit() for value in gpu_ids):
        raise ValueError(f"Invalid --gpus value: {args.gpus!r}")
    worker_count = min(args.parallel or len(gpu_ids), len(gpu_ids), len(records))
    if worker_count <= 0:
        raise ValueError("--parallel must be positive")
    gpu_ids = gpu_ids[:worker_count]

    for index, record in enumerate(records):
        command = command_for(args, record)
        status = (
            "reuse"
            if is_complete(
                args.output_dir,
                record,
                args.seed,
                stochastic=not args.deterministic,
            )
            else "run"
        )
        print(
            f"[LatentAct seq_{record['seq_id']}] {status} gpu="
            f"{gpu_ids[index % worker_count]}\n  {quote(command)}",
            flush=True,
        )
    if args.dry_run:
        print("LatentAct dry run complete; no rollout was launched")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    queues = [records[index::worker_count] for index in range(worker_count)]
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(run_gpu_queue, args, gpu_id, queue)
            for gpu_id, queue in zip(gpu_ids, queues)
        ]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as error:  # keep other GPU logs before reporting
                failures.append(str(error))
    if failures:
        raise RuntimeError("LatentAct rollout failures:\n\n" + "\n\n".join(failures))
    print(f"LatentAct rollout seed {args.seed}: {len(records)} samples complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
