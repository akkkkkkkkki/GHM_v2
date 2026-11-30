#!/usr/bin/env python3
"""Copy ego HDF5 files, excluding EgoDex, into a separate tree."""

from __future__ import annotations

import argparse
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable


DEFAULT_SOURCE_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v5"
)
DEFAULT_DEST_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego"
)
EGO_DATASET_FALLBACKS = {"hoi4d": True}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find ego .h5 files under a MANO hand tree, exclude selected datasets, "
            "and copy them while preserving dataset/split relative paths."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help=f"source dataset root (default: {DEFAULT_SOURCE_ROOT})",
    )
    parser.add_argument(
        "--dest-root",
        type=Path,
        default=DEFAULT_DEST_ROOT,
        help=f"destination root (default: {DEFAULT_DEST_ROOT})",
    )
    parser.add_argument(
        "--paths-file",
        type=Path,
        help=(
            "optional precomputed ego path list, one .h5 path per line; "
            "paths are still filtered by --exclude-dataset"
        ),
    )
    parser.add_argument(
        "--exclude-dataset",
        action="append",
        default=["egodex"],
        help=(
            "dataset directory name to exclude; can be passed multiple times "
            "(default: egodex)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="metadata-reading worker count when --paths-file is not used (default: 8)",
    )
    parser.add_argument(
        "--copy-workers",
        type=int,
        default=4,
        help="copy worker count (default: 4)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be copied without writing files",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite existing destination files with different sizes",
    )
    parser.add_argument(
        "--no-dataset-fallback",
        action="store_true",
        help="do not classify HOI4D as ego when meta.is_ego is absent",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        help="write selected source paths to this text file",
    )
    parser.add_argument(
        "--unknown-output",
        type=Path,
        help="write unknown/error paths and reasons to this TSV file",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="print copy progress every N files (default: 100)",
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


def dataset_and_split(path: Path, source_root: Path) -> tuple[str, str]:
    relative = path.relative_to(source_root)
    dataset = relative.parts[0] if len(relative.parts) >= 1 else "unknown"
    split = relative.parts[1] if len(relative.parts) >= 2 else "unknown"
    return dataset, split


def human_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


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


def read_paths_file(paths_file: Path, source_root: Path) -> list[Path]:
    paths: list[Path] = []
    with paths_file.open("r", encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line)
            if not path.is_absolute():
                path = source_root / path
            try:
                path.resolve().relative_to(source_root)
            except ValueError as exc:
                raise SystemExit(
                    f"{paths_file}:{line_number}: path is outside source root: {path}"
                ) from exc
            paths.append(path.resolve())
    return sorted(paths)


def selected_ego_files(
    source_root: Path,
    paths_file: Path | None,
    exclude_datasets: set[str],
    workers: int,
    use_fallback: bool,
) -> tuple[list[Path], Counter[str], dict[tuple[str, str], Counter[str]], list[str]]:
    totals: Counter[str] = Counter()
    grouped: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    selected: list[Path] = []
    unknown_rows: list[str] = []

    if paths_file:
        candidates = read_paths_file(paths_file.expanduser().resolve(), source_root)
        for path in candidates:
            dataset, split = dataset_and_split(path, source_root)
            status = "excluded" if dataset in exclude_datasets else "ego"
            totals[status] += 1
            grouped[(dataset, split)][status] += 1
            if status == "ego":
                selected.append(path)
        return selected, totals, grouped, unknown_rows

    candidates = sorted(source_root.glob("*/*/*.h5"))
    tasks = [
        (str(path), dataset_and_split(path, source_root)[0], use_fallback)
        for path in candidates
    ]
    for path_text, status, reason in inspect_all(tasks, workers):
        path = Path(path_text)
        dataset, split = dataset_and_split(path, source_root)
        if dataset in exclude_datasets and status == "ego":
            status = "excluded"
            reason = "excluded dataset"
        totals[status] += 1
        grouped[(dataset, split)][status] += 1
        if status == "ego":
            selected.append(path)
        elif status in {"unknown", "error"}:
            unknown_rows.append(f"{status}\t{reason}\t{path_text}")
    return selected, totals, grouped, unknown_rows


def copy_one(task: tuple[str, str, bool]) -> tuple[str, str, int]:
    source_text, dest_text, overwrite = task
    source = Path(source_text)
    dest = Path(dest_text)
    source_size = source.stat().st_size
    if dest.exists():
        dest_size = dest.stat().st_size
        if dest_size == source_size and not overwrite:
            return str(dest), "skipped_existing_same_size", 0
        if not overwrite:
            return str(dest), "conflict_existing_different_size", 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_name(f".{dest.name}.tmp-{os.getpid()}")
    try:
        shutil.copy2(source, tmp_dest)
        os.replace(tmp_dest, dest)
    finally:
        if tmp_dest.exists():
            tmp_dest.unlink()
    return str(dest), "copied", source_size


def print_summary(
    source_root: Path,
    dest_root: Path,
    totals: Counter[str],
    grouped: dict[tuple[str, str], Counter[str]],
    selected: list[Path],
) -> None:
    selected_bytes = sum(path.stat().st_size for path in selected)
    print(f"Source: {source_root}")
    print(f"Destination: {dest_root}")
    print(f"Selected ego files excluding configured datasets: {len(selected)}")
    print(f"Selected size: {human_bytes(selected_bytes)}")
    print()

    header = (
        f"{'dataset/split':<24} {'total':>8} {'ego':>8} {'excluded':>9} "
        f"{'non-ego':>8} {'unknown':>8} {'error':>8}"
    )
    print(header)
    print("-" * len(header))
    for (dataset, split), counts in sorted(grouped.items()):
        total = sum(counts.values())
        print(
            f"{dataset + '/' + split:<24} {total:>8} {counts['ego']:>8} "
            f"{counts['excluded']:>9} {counts['non_ego']:>8} "
            f"{counts['unknown']:>8} {counts['error']:>8}"
        )
    print("-" * len(header))
    print(
        f"{'TOTAL':<24} {sum(totals.values()):>8} {totals['ego']:>8} "
        f"{totals['excluded']:>9} {totals['non_ego']:>8} "
        f"{totals['unknown']:>8} {totals['error']:>8}"
    )


def main() -> int:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    dest_root = args.dest_root.expanduser().resolve()
    exclude_datasets = {name.strip() for name in args.exclude_dataset if name.strip()}

    if not source_root.is_dir():
        raise SystemExit(f"Source root does not exist or is not a directory: {source_root}")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    if args.copy_workers < 1:
        raise SystemExit("--copy-workers must be at least 1")
    if args.progress_every < 1:
        raise SystemExit("--progress-every must be at least 1")

    selected, totals, grouped, unknown_rows = selected_ego_files(
        source_root=source_root,
        paths_file=args.paths_file,
        exclude_datasets=exclude_datasets,
        workers=args.workers,
        use_fallback=not args.no_dataset_fallback,
    )
    print_summary(source_root, dest_root, totals, grouped, selected)

    if not args.no_dataset_fallback:
        print("\nFallback: files under hoi4d without meta.is_ego are counted as ego.")
    if args.manifest_output:
        write_lines(args.manifest_output, (str(path) for path in selected))
        print(f"Manifest: {args.manifest_output} ({len(selected)} paths)")
    if args.unknown_output:
        write_lines(args.unknown_output, unknown_rows)
        print(f"Unknown/error list: {args.unknown_output} ({len(unknown_rows)} rows)")

    copy_tasks: list[tuple[str, str, bool]] = []
    preflight_counts: Counter[str] = Counter()
    for source in selected:
        relative = source.relative_to(source_root)
        dest = dest_root / relative
        if dest.exists() and not args.overwrite:
            if dest.stat().st_size == source.stat().st_size:
                preflight_counts["skipped_existing_same_size"] += 1
                continue
            preflight_counts["conflict_existing_different_size"] += 1
            continue
        copy_tasks.append((str(source), str(dest), args.overwrite))

    planned_bytes = sum(Path(source).stat().st_size for source, _, _ in copy_tasks)
    print()
    print(f"Files to copy: {len(copy_tasks)} ({human_bytes(planned_bytes)})")
    print(
        "Preflight skipped existing same-size files: "
        f"{preflight_counts['skipped_existing_same_size']}"
    )
    print(
        "Preflight conflicts existing different-size files: "
        f"{preflight_counts['conflict_existing_different_size']}"
    )

    if preflight_counts["conflict_existing_different_size"] and not args.overwrite:
        raise SystemExit("Found destination conflicts; rerun with --overwrite to replace them.")
    if args.dry_run:
        print("Dry run: no files copied.")
        return 0
    if not copy_tasks:
        print("Nothing to copy.")
        return 0

    copy_counts: Counter[str] = Counter()
    copied_bytes = 0
    completed = 0
    with ThreadPoolExecutor(max_workers=args.copy_workers) as executor:
        futures = [executor.submit(copy_one, task) for task in copy_tasks]
        for future in as_completed(futures):
            _, status, num_bytes = future.result()
            copy_counts[status] += 1
            copied_bytes += num_bytes
            completed += 1
            if completed % args.progress_every == 0 or completed == len(copy_tasks):
                print(
                    f"Copied progress: {completed}/{len(copy_tasks)} "
                    f"({human_bytes(copied_bytes)})"
                )

    print()
    print(f"Copied files: {copy_counts['copied']} ({human_bytes(copied_bytes)})")
    print(f"Skipped existing same-size files: {copy_counts['skipped_existing_same_size']}")
    print(
        "Conflicts existing different-size files: "
        f"{copy_counts['conflict_existing_different_size']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
