#!/usr/bin/env python3
"""Deterministically select sequence packages for generation visualization."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import build_external_imgseq_index


DEFAULT_DATASETS = (
    "hot3d:test",
    "oakink2clip:train",
    "taco:train",
    "h2o:train",
    "hoi4d:train",
    "arctic:train",
)
SEQ_PATTERN = re.compile(r"^seq_(.+)\.h5$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packages-root", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        action="append",
        default=[],
        metavar="DATASET=DIR",
        help="Override one dataset directory (the directory containing train/val/test).",
    )
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help="Comma/space separated dataset:split entries.",
    )
    parser.add_argument("--samples-per-dataset", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument(
        "--visual-sidecar-root",
        type=Path,
        help="When set, sample only packages with a matching visual sidecar.",
    )
    parser.add_argument(
        "--visual-sidecar-override",
        action="append",
        default=[],
        metavar="DATASET=DIR",
        help="Override the visual sidecar root for one dataset.",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    return parser.parse_args()


def parse_specs(value: str) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
    for item in value.replace(",", " ").split():
        if ":" not in item:
            raise ValueError(f"Expected dataset:split, got {item!r}")
        dataset, split = item.split(":", 1)
        if not dataset or split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid dataset split specification: {item!r}")
        specs.append((dataset, split))
    if not specs:
        raise ValueError("No datasets selected")
    return specs


def sequence_id(path: Path) -> str:
    match = SEQ_PATTERN.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected package filename: {path}")
    return match.group(1)


def natural_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", value)
    )


def parse_root_overrides(values: list[str], option: str) -> dict[str, Path]:
    overrides: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{option} expects DATASET=DIR, got {value!r}")
        dataset, root = value.split("=", 1)
        if not dataset or not root:
            raise ValueError(f"{option} expects DATASET=DIR, got {value!r}")
        overrides[dataset] = Path(root)
    return overrides


def main() -> None:
    args = parse_args()
    if args.samples_per_dataset <= 0:
        raise ValueError("--samples-per-dataset must be positive")

    dataset_roots = parse_root_overrides(args.dataset_root, "--dataset-root")
    sidecar_roots = parse_root_overrides(
        args.visual_sidecar_override,
        "--visual-sidecar-override",
    )
    selections = []
    for dataset, split in parse_specs(args.datasets):
        dataset_root = dataset_roots.get(dataset, args.packages_root / dataset)
        split_dir = dataset_root / split
        if (
            not split_dir.is_dir()
            and dataset not in dataset_roots
            and (dataset, split) == ("arctic", "test")
        ):
            split_dir = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/arctic/test")
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")
        package_candidates = sorted(
            split_dir.glob("seq_*.h5"),
            key=lambda path: natural_key(sequence_id(path)),
        )
        if not package_candidates:
            raise FileNotFoundError(f"No seq_*.h5 packages under {split_dir}")

        candidates = package_candidates
        sidecars_by_source = None
        visual_sidecar_root = sidecar_roots.get(dataset, args.visual_sidecar_root)
        if visual_sidecar_root is not None:
            # stdout is the TSV protocol consumed by the shell launcher. Index
            # cache diagnostics must not become bogus dataset/split rows.
            with redirect_stdout(sys.stderr):
                sidecars_by_source = build_external_imgseq_index(
                    dataset,
                    visual_sidecar_root,
                    split,
                )
            candidates = [
                path for path in candidates if path.stem in sidecars_by_source
            ]
            if not candidates:
                raise FileNotFoundError(
                    f"No packages under {split_dir} have matching sidecars under "
                    f"{visual_sidecar_root}"
                )

        rng = random.Random(f"{args.seed}:{dataset}:{split}")
        selected = rng.sample(candidates, min(args.samples_per_dataset, len(candidates)))
        selected = sorted(selected, key=lambda path: natural_key(sequence_id(path)))
        ids = [sequence_id(path) for path in selected]
        selections.append(
            {
                "dataset": dataset,
                "split": split,
                "package_available": len(package_candidates),
                "available": len(candidates),
                "requested": args.samples_per_dataset,
                "selected_count": len(selected),
                "sequence_ids": ids,
                "paths": [str(path.resolve()) for path in selected],
                "dataset_root": str(dataset_root.resolve()),
                "visual_sidecar_root": (
                    str(visual_sidecar_root.resolve())
                    if visual_sidecar_root is not None
                    else None
                ),
                "visual_sidecars": (
                    [str(sidecars_by_source[path.stem].resolve()) for path in selected]
                    if sidecars_by_source is not None
                    else None
                ),
            }
        )

    payload = {
        "kind": "generation_visualization_sample_selection",
        "seed": args.seed,
        "samples_per_dataset": args.samples_per_dataset,
        "packages_root": str(args.packages_root.resolve()),
        "dataset_root_overrides": {
            dataset: str(path.resolve())
            for dataset, path in dataset_roots.items()
        },
        "visual_sidecar_root": (
            str(args.visual_sidecar_root.resolve())
            if args.visual_sidecar_root is not None
            else None
        ),
        "visual_sidecar_overrides": {
            dataset: str(path.resolve())
            for dataset, path in sidecar_roots.items()
        },
        "selections": selections,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")

    for row in selections:
        print(
            "\t".join(
                (
                    row["dataset"],
                    row["split"],
                    ",".join(row["sequence_ids"]),
                )
            )
        )


if __name__ == "__main__":
    main()
