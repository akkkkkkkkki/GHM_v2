#!/usr/bin/env python3
"""Materialize the recording-disjoint split for refit HOT3D raw packages.

Main HDF5 links point at the independently rebuilt legacy-beta packages.
Existing YOLO, GT-aug, and DA3 sidecars are reused as immutable visual/scene
conditioning.  In particular, GT-aug ``bbx_xys`` and ``f_imgseq`` remain an
internally matched crop-feature pair; changing only its bbox would be invalid.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py


DEFAULT_SOURCE_SPLIT = Path(
    "/inspire/hdd/global_user/ky26130/hot3d_raw/splits/current_no_overlap_v1"
)
DEFAULT_REFIT_MAIN = Path(
    "/inspire/hdd/global_user/ky26130/hot3d_raw/main_legacy_beta_refit_v1/train"
)
DEFAULT_OUTPUT = Path(
    "/inspire/hdd/global_user/ky26130/hot3d_raw/splits/"
    "current_no_overlap_legacy_beta_refit_v1"
)
REFIT_SCHEMA = "hot3d_raw_left_beta_match_legacy_refit_v1"
SIDECARS = ("yolo", "gt_aug", "da3")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def relative_symlink(target: Path, link: Path) -> None:
    expected = os.path.relpath(target.resolve(), start=link.parent.resolve())
    if link.is_symlink():
        if os.readlink(link) != expected:
            raise RuntimeError(
                f"Existing symlink has wrong target: {link} -> {os.readlink(link)}; "
                f"expected {expected}"
            )
        return
    if link.exists():
        raise FileExistsError(f"Refusing to replace existing path: {link}")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(expected)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-split", type=Path, default=DEFAULT_SOURCE_SPLIT)
    parser.add_argument("--refit-main", type=Path, default=DEFAULT_REFIT_MAIN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_split = args.source_split.resolve()
    refit_main = args.refit_main.resolve()
    output_root = args.output_root.resolve()
    if output_root == source_split or output_root == refit_main:
        raise ValueError("Output root must be independent from source roots")

    source_manifest_path = source_split / "split_manifest.json"
    sequence_index_path = source_split / "sequence_split.jsonl"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in sequence_index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != int(source_manifest["total_sequences"]):
        raise RuntimeError(
            f"Sequence index has {len(rows)} rows, expected "
            f"{source_manifest['total_sequences']}"
        )

    split_counts = Counter(str(row["split"]) for row in rows)
    if dict(split_counts) != source_manifest["sequence_counts"]:
        raise RuntimeError(
            f"Sequence index split counts {dict(split_counts)} differ from manifest "
            f"{source_manifest['sequence_counts']}"
        )

    refit_files = sorted(refit_main.glob("seq_*.h5"))
    if len(refit_files) != len(rows):
        raise RuntimeError(
            f"Refit main has {len(refit_files)} files, expected {len(rows)}"
        )

    shape_keys: Counter[str] = Counter()
    for index, row in enumerate(rows):
        path = refit_main / str(row["main_h5"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing refit main HDF5: {path}")
        # Validate every file's completion metadata while materializing.  The
        # payload-level numerical audit remains in the rebuild progress manifest.
        with h5py.File(path, "r") as h5_file:
            if h5_file.attrs.get("hot3d_raw_left_beta_refit_schema") != REFIT_SCHEMA:
                raise RuntimeError(f"Unexpected refit schema in {path}")
            if not bool(
                h5_file.attrs.get("hot3d_raw_left_beta_refit_complete", False)
            ):
                raise RuntimeError(f"Incomplete refit output: {path}")
            shape_keys[str(h5_file.attrs["hot3d_raw_left_beta_refit_shape_key"])] += 1
        relative_symlink(path, output_root / "main" / str(row["split"]) / path.name)
        if (index + 1) % 500 == 0:
            print(f"[hot3d-refit-split] main {index + 1}/{len(rows)}", flush=True)

    for kind in SIDECARS:
        target = source_split / "sidecars" / kind
        if not target.is_dir():
            raise FileNotFoundError(f"Missing source sidecar tree: {target}")
        relative_symlink(target, output_root / "sidecars" / kind)

    output_root.mkdir(parents=True, exist_ok=True)
    output_index = output_root / "sequence_split.jsonl"
    if output_index.exists():
        existing_rows = [
            json.loads(line)
            for line in output_index.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if existing_rows != rows:
            raise RuntimeError(f"Existing sequence index differs: {output_index}")
    else:
        output_index.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )

    manifest = dict(source_manifest)
    manifest.update(
        {
            "schema_version": "hot3d_recording_no_overlap_legacy_beta_refit_v1",
            "generated_at": utc_now(),
            "source_split_root": str(source_split),
            "output_root": str(output_root),
            "main_source_root": str(refit_main),
            "main_refit_schema": REFIT_SCHEMA,
            "main_refit_files": len(refit_files),
            "main_refit_shape_key_counts": dict(sorted(shape_keys.items())),
            "sidecar_source_root": str(source_split / "sidecars"),
            "sidecar_reuse_policy": (
                "reuse immutable YOLO and DA3; reuse complete GT-aug bbox+f_imgseq "
                "pairs because source HOT3D VRS is not mounted; never replace only "
                "the GT-aug bbox"
            ),
        }
    )
    manifest_path = output_root / "split_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for volatile in ("generated_at",):
            existing.pop(volatile, None)
            manifest.pop(volatile, None)
        if existing != manifest:
            raise RuntimeError(f"Existing split manifest differs: {manifest_path}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[hot3d-refit-split] complete main={len(rows)} "
        f"train={split_counts['train']} test={split_counts['test']} "
        f"shape_keys={len(shape_keys)} output={output_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
