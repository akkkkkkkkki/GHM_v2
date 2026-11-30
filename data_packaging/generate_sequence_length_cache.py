#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.batching import _sequence_length_cache_path, _write_sequence_length_cache  # noqa: E402
from dataset.hand_dataset import (  # noqa: E402
    DEFAULT_HAMER_ROOT,
    DEFAULT_PACKAGES_ROOT,
    DEFAULT_TEXT_ROOT,
    HandDataset,
    PACKAGE_SPLIT_NAMES,
    load_data,
)


DEFAULT_DATASETS = ["hoi4d", "oakink1", "oakink2", "oakink2clip", "taco"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute sequence length JSONL caches for HandDataset package directories."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DEFAULT_DATASETS,
        default=None,
        help="Packaged datasets to scan under the package root.",
    )
    parser.add_argument(
        "--data-dirs",
        nargs="+",
        default=None,
        help="Optional explicit package directories to scan. Overrides --datasets.",
    )
    parser.add_argument(
        "--packages-root",
        type=Path,
        default=DEFAULT_PACKAGES_ROOT,
        help="Root directory containing packaged dataset directories.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=sorted(PACKAGE_SPLIT_NAMES),
        help="Package split directory to scan when present.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        help="Dataset mode passed into HandDataset for cache naming fallback.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional per-dataset file limit for debugging. 0 means all files.",
    )
    parser.add_argument(
        "--use-hamer",
        action="store_true",
        help="Load HaMeR indexes while building the dataset.",
    )
    parser.add_argument(
        "--use-text",
        action="store_true",
        help="Load text indexes while building the dataset.",
    )
    parser.add_argument(
        "--hamer-root",
        type=Path,
        default=DEFAULT_HAMER_ROOT,
        help="Root directory containing HaMeR feature directories.",
    )
    parser.add_argument(
        "--text-root",
        type=Path,
        default=DEFAULT_TEXT_ROOT,
        help="Root directory containing text annotation files.",
    )
    return parser.parse_args()


def infer_dataset_name(data_dir: Path) -> str:
    if data_dir.name in PACKAGE_SPLIT_NAMES:
        return data_dir.parent.name
    return data_dir.name


def resolve_data_sources(args: argparse.Namespace) -> list[tuple[str, Path]]:
    if args.data_dirs:
        return [(infer_dataset_name(Path(path)), Path(path)) for path in args.data_dirs]

    dataset_names = args.datasets or DEFAULT_DATASETS
    sources: list[tuple[str, Path]] = []
    for dataset_name in dataset_names:
        dataset_root = args.packages_root / dataset_name
        split_dir = dataset_root / args.split
        data_dir = split_dir if split_dir.is_dir() else dataset_root
        sources.append((dataset_name, data_dir))
    return sources


def maybe_limit_files(dataset: HandDataset, limit: int) -> None:
    if limit <= 0:
        return
    dataset.files = dataset.files[:limit]


def compute_lengths(dataset: HandDataset) -> list[int]:
    lengths: list[int] = []
    for path in dataset.files:
        sample = load_data(Path(path))
        lengths.append(int(sample["length"]))
    return lengths


def main() -> None:
    args = parse_args()
    sources = resolve_data_sources(args)

    for dataset_name, data_dir in sources:
        dataset = HandDataset(
            data_dir=data_dir,
            mode=args.mode,
            dataset_name=dataset_name,
            hamer_root=args.hamer_root,
            text_root=args.text_root,
            use_hamer=args.use_hamer,
            use_text=args.use_text,
            require_hamer=False,
        )
        maybe_limit_files(dataset, args.limit)
        lengths = compute_lengths(dataset)
        cache_path = _sequence_length_cache_path(dataset)
        _write_sequence_length_cache(cache_path, dataset, lengths)
        print(
            f"wrote {len(lengths)} sequence lengths for dataset={dataset.dataset_name} "
            f"data_dir={dataset.data_dir} cache={cache_path}"
        )


if __name__ == "__main__":
    main()
