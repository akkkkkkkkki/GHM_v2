#!/usr/bin/env python3
"""Export cached generation results below a directory to one Rerun recording.

The input may be an evaluation run containing ``seq_*`` directories, a single
sequence directory, or the ``.work/generation`` cache itself. Every discovered
cache is forwarded to the existing first-pointcloud Rerun exporter.
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
EXPORTER = ROOT_DIR / "script/export_c0_rollout_first_pointcloud_rerun.py"
REQUIRED_FILES = ("sample.pt", "predict_output.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find generation caches below INPUT_DIR and combine them into one "
            "first-frame-pointcloud Rerun .rrd."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help=(
            "Evaluation run, seq directory, or .work/generation cache. The "
            "directory is searched recursively when it is not a single cache."
        ),
    )
    parser.add_argument(
        "--task",
        choices=("generation", "generation_wrist"),
        default="generation",
        help="Cache name below .work; default: generation.",
    )
    parser.add_argument(
        "--seq",
        nargs="+",
        default=None,
        help=(
            "Optional sequence ids to retain, e.g. --seq 1 57 seq_270. "
            "Comma-separated values are also accepted."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .rrd; default: INPUT_DIR/TASK_first_pointcloud.rrd.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Optional JSON summary path; defaults next to the .rrd.",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Uniformly retain at most N frames per sequence; 0 keeps all.",
    )
    parser.add_argument("--max-points", type=int, default=100000)
    parser.add_argument("--point-radius", type=float, default=0.0015)
    parser.add_argument("--trajectory-radius", type=float, default=0.003)
    parser.add_argument(
        "--scene-crop-margin",
        type=float,
        default=0.25,
        help="Point-cloud crop margin in meters; negative disables cropping.",
    )
    parser.add_argument(
        "--c0-anchor-source",
        choices=("gt", "pred"),
        default="gt",
        help=(
            "Absolute C0 anchor. Generation should normally use the default GT "
            "frame-0 anchor; pred is mainly for reconstruction/infill inspection."
        ),
    )
    parser.add_argument(
        "--show-gt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overlay GT MANO meshes; enabled by default.",
    )
    parser.add_argument(
        "--mano-assets-root",
        type=Path,
        default=ROOT_DIR / "assets/mano_v1_2",
    )
    parser.add_argument(
        "--spawn",
        action="store_true",
        help="Open the Rerun viewer while also saving the recording.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved exporter command without writing output.",
    )
    return parser.parse_args()


def is_cache_dir(path: Path) -> bool:
    return path.is_dir() and all((path / name).is_file() for name in REQUIRED_FILES)


def natural_key(value: str) -> list[tuple[int, object]]:
    return [
        (1, int(token)) if token.isdigit() else (0, token.lower())
        for token in re.split(r"(\d+)", value)
    ]


def sequence_id(path: Path, task: str) -> str | None:
    """Return the nearest seq_* ancestor id for a generation cache."""

    current = path
    if current.name == task and current.parent.name == ".work":
        current = current.parent.parent
    for candidate in (current, *current.parents):
        if candidate.name.startswith("seq_"):
            return candidate.name.removeprefix("seq_")
    return None


def requested_sequence_ids(values: list[str] | None) -> set[str] | None:
    if values is None:
        return None
    selected: set[str] = set()
    for value in values:
        for token in value.split(","):
            token = token.strip()
            if token:
                selected.add(token.removeprefix("seq_"))
    if not selected:
        raise ValueError("--seq did not contain any sequence ids")
    return selected


def discover_cache_dirs(input_dir: Path, task: str) -> list[Path]:
    root = input_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    candidates: list[Path] = []
    if is_cache_dir(root):
        candidates.append(root)
    task_cache = root / ".work" / task
    if is_cache_dir(task_cache):
        candidates.append(task_cache)
    if not candidates:
        candidates.extend(
            path.parent
            for path in root.rglob(f".work/{task}/sample.pt")
            if is_cache_dir(path.parent)
        )

    unique = {path.resolve(): path.resolve() for path in candidates}
    return sorted(unique.values(), key=lambda path: natural_key(str(path)))


def relative_scene_name(cache_dir: Path, input_dir: Path, task: str) -> str:
    root = input_dir.expanduser().resolve()
    seq = sequence_id(cache_dir, task)
    try:
        relative = cache_dir.relative_to(root)
    except ValueError:
        relative = cache_dir

    parts = list(relative.parts)
    if len(parts) >= 2 and parts[-2:] == [".work", task]:
        parts = parts[:-2]
    elif parts and parts[-1] == task:
        parts = parts[:-1]
    if not parts or parts == ["."]:
        parts = [f"seq_{seq}" if seq is not None else cache_dir.parent.name, task]
    name = "__".join(parts)
    name = re.sub(r"[^A-Za-z0-9_.+-]+", "_", name).strip("_")
    return name or f"{task}_sequence"


def selected_caches(
    input_dir: Path,
    task: str,
    requested: set[str] | None,
) -> list[tuple[str, Path]]:
    caches = discover_cache_dirs(input_dir, task)
    if requested is not None:
        caches = [path for path in caches if sequence_id(path, task) in requested]
        found = {
            seq
            for path in caches
            if (seq := sequence_id(path, task)) is not None
        }
        missing = sorted(requested - found, key=natural_key)
        if missing:
            raise FileNotFoundError(
                f"Requested sequences have no .work/{task} cache below "
                f"{input_dir}: {missing}"
            )
    if not caches:
        raise FileNotFoundError(
            f"No complete .work/{task} cache found below {input_dir}"
        )

    scenes = [
        (relative_scene_name(path, input_dir, task), path) for path in caches
    ]
    names = [name for name, _ in scenes]
    if len(names) != len(set(names)):
        duplicates = sorted(
            {name for name in names if names.count(name) > 1}, key=natural_key
        )
        raise ValueError(
            "Discovered duplicate Rerun scene names; pass a narrower input "
            f"directory: {duplicates}"
        )
    return scenes


def exporter_command(
    args: argparse.Namespace,
    scenes: list[tuple[str, Path]],
    output: Path,
) -> list[str]:
    command = [sys.executable, str(EXPORTER)]
    for name, cache_dir in scenes:
        command.extend(("--sequence", f"{name}={cache_dir}"))
    command.extend(
        (
            "--output",
            str(output),
            "--fps",
            str(args.fps),
            "--frame-stride",
            str(args.frame_stride),
            "--max-frames",
            str(args.max_frames),
            "--max-points",
            str(args.max_points),
            "--point-radius",
            str(args.point_radius),
            "--trajectory-radius",
            str(args.trajectory_radius),
            "--scene-crop-margin",
            str(args.scene_crop_margin),
            "--c0-anchor-source",
            args.c0_anchor_source,
            "--mano-assets-root",
            str(args.mano_assets_root.expanduser().resolve()),
        )
    )
    command.append("--show-gt" if args.show_gt else "--no-show-gt")
    if args.summary is not None:
        command.extend(("--summary", str(args.summary.expanduser().resolve())))
    if args.spawn:
        command.append("--spawn")
    return command


def validate_numeric_args(args: argparse.Namespace) -> None:
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    if args.max_frames < 0:
        raise ValueError("--max-frames cannot be negative")
    if args.max_points < 0:
        raise ValueError("--max-points cannot be negative")
    if args.point_radius <= 0 or args.trajectory_radius <= 0:
        raise ValueError("Rerun point/trajectory radii must be positive")


def main() -> None:
    args = parse_args()
    validate_numeric_args(args)
    input_dir = args.input_dir.expanduser().resolve()
    requested = requested_sequence_ids(args.seq)
    scenes = selected_caches(input_dir, args.task, requested)
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else input_dir / f"{args.task}_first_pointcloud.rrd"
    )
    command = exporter_command(args, scenes, output)

    print(
        f"[generation-rerun] task={args.task} sequences={len(scenes)}",
        flush=True,
    )
    for name, cache_dir in scenes:
        print(f"  {name}: {cache_dir}", flush=True)
    print(
        "[generation-rerun] command: "
        + " ".join(shlex.quote(value) for value in command),
        flush=True,
    )
    if args.dry_run:
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, cwd=ROOT_DIR, check=True)
    print(f"[generation-rerun] completed: {output}", flush=True)


if __name__ == "__main__":
    main()
