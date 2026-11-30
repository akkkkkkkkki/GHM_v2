#!/usr/bin/env python3
"""Count egocentric samples in a MANO-hand HDF5 dataset tree."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable


DEFAULT_ROOT = Path("/inspire/dataset/mano-hand/v1")

# HOI4D is captured from a head-mounted first-person camera, but the current
# exported HDF5 files do not contain meta.is_ego.
EGO_DATASET_FALLBACKS = {"hoi4d": True}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect meta.is_ego in .h5 files and count ego samples."
    )
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"dataset root (default: {DEFAULT_ROOT})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="number of metadata-reading processes (default: 8; use 1 for serial)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write ego HDF5 paths to this text file",
    )
    parser.add_argument(
        "--unknown-output",
        type=Path,
        help="write unknown/error HDF5 paths and reasons to this TSV file",
    )
    parser.add_argument(
        "--no-dataset-fallback",
        action="store_true",
        help="do not classify HOI4D as ego when meta.is_ego is absent",
    )
    return parser.parse_args()


def normalize_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "ego", "egocentric"}:
            return True
        if normalized in {"false", "0", "no", "n", "allo", "allocentric"}:
            return False
    return None


def dataset_and_split(path: Path, root: Path) -> tuple[str, str]:
    relative = path.relative_to(root)
    dataset = relative.parts[0] if len(relative.parts) >= 1 else "unknown"
    split = relative.parts[1] if len(relative.parts) >= 2 else "unknown"
    return dataset, split


def inspect_file(task: tuple[str, str, bool]) -> tuple[str, str, str]:
    path_text, dataset, use_fallback = task
    try:
        import h5py

        with h5py.File(path_text, "r") as h5_file:
            value = None
            if "meta" in h5_file:
                value = h5_file["meta"].attrs.get("is_ego")
            if value is None:
                value = h5_file.attrs.get("is_ego")

        is_ego = normalize_bool(value)
        if is_ego is not None:
            return path_text, "ego" if is_ego else "non_ego", "meta.is_ego"
        if use_fallback and dataset in EGO_DATASET_FALLBACKS:
            fallback = EGO_DATASET_FALLBACKS[dataset]
            return path_text, "ego" if fallback else "non_ego", "dataset_fallback"
        reason = "missing meta.is_ego" if value is None else f"invalid is_ego={value!r}"
        return path_text, "unknown", reason
    except Exception as exc:
        return path_text, "error", f"{type(exc).__name__}: {exc}"


def inspect_all(
    tasks: list[tuple[str, str, bool]], workers: int
) -> Iterable[tuple[str, str, str]]:
    if workers == 1:
        return map(inspect_file, tasks)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(inspect_file, tasks, chunksize=32))


def write_lines(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for line in lines:
            file.write(f"{line}\n")


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset root does not exist or is not a directory: {root}")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")

    files = sorted(root.glob("*/*/*.h5"))
    use_fallback = not args.no_dataset_fallback
    tasks = [
        (str(path), dataset_and_split(path, root)[0], use_fallback)
        for path in files
    ]

    totals: Counter[str] = Counter()
    grouped: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    ego_paths: list[str] = []
    unknown_rows: list[str] = []

    for path_text, status, reason in inspect_all(tasks, args.workers):
        path = Path(path_text)
        dataset, split = dataset_and_split(path, root)
        totals[status] += 1
        grouped[(dataset, split)][status] += 1
        if status == "ego":
            ego_paths.append(path_text)
        elif status in {"unknown", "error"}:
            unknown_rows.append(f"{status}\t{reason}\t{path_text}")

    print(f"Root: {root}")
    print(f"HDF5 files: {len(files)}")
    print()
    header = f"{'dataset/split':<24} {'total':>8} {'ego':>8} {'non-ego':>8} {'unknown':>8} {'error':>8}"
    print(header)
    print("-" * len(header))
    for (dataset, split), counts in sorted(grouped.items()):
        total = sum(counts.values())
        print(
            f"{dataset + '/' + split:<24} {total:>8} {counts['ego']:>8} "
            f"{counts['non_ego']:>8} {counts['unknown']:>8} {counts['error']:>8}"
        )
    print("-" * len(header))
    print(
        f"{'TOTAL':<24} {sum(totals.values()):>8} {totals['ego']:>8} "
        f"{totals['non_ego']:>8} {totals['unknown']:>8} {totals['error']:>8}"
    )

    if use_fallback:
        print("\nFallback: files under hoi4d without meta.is_ego are counted as ego.")
    if args.output:
        write_lines(args.output, ego_paths)
        print(f"Ego file list: {args.output} ({len(ego_paths)} paths)")
    if args.unknown_output:
        write_lines(args.unknown_output, unknown_rows)
        print(f"Unknown/error list: {args.unknown_output} ({len(unknown_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
