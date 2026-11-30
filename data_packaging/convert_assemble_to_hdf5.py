#!/usr/bin/env python3
"""
Convert assembled .pt files to HDF5 format with compression.
Usage:
    python script/convert_assemble_to_hdf5.py --dataset oakink2clip --split train
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


DEFAULT_ASSEMBLE_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble")
DEFAULT_OUTPUT_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble_hdf5")
DEFAULT_COMPRESSION = "gzip"  # "lz4" (fast) or "zstd" (higher compression)


def load_pt(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def convert_sample_to_hdf5(
    sample: dict[str, Any],
    h5_path: Path,
    compression: str = "lz4",
    skip_existing: bool = True,
) -> dict[str, float]:
    """Convert a single sample dict to HDF5 file."""

    # Skip if already converted
    if skip_existing and h5_path.exists():
        return {
            "path": str(h5_path),
            "total_bytes": 0,
            "status": "skipped",
            "input_size_mb": 0,
            "output_size_mb": h5_path.stat().st_size / 1024**2,
        }

    import h5py

    h5_path.parent.mkdir(parents=True, exist_ok=True)

    # Compression filter options
    if compression == "lz4":
        # lz4 is fast but moderate compression
        comp = "lz4"
        chunk_kwargs = {"chunks": True}
    elif compression == "zstd":
        # zstd has higher compression ratio
        comp = "zstd"
        chunk_kwargs = {"chunks": True}
    elif compression == "gzip":
        comp = "gzip"
        chunk_kwargs = {"chunks": True}
    else:
        comp = None
        chunk_kwargs = {"chunks": True}

    with h5py.File(h5_path, "w", libver="latest") as f:
        # Store metadata as attributes
        metadata_keys = {"length", "caption", "has_text", "join_key"}
        for key in metadata_keys:
            if key in sample:
                value = sample[key]
                if isinstance(value, (int, float, str, bool)):
                    f.attrs[key] = value

        # Store tensors as datasets
        total_bytes = 0
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                # Convert torch.Tensor to numpy
                np_value = value.numpy()
                np_bytes = np_value.nbytes
                total_bytes += np_bytes

                # Determine chunks for good compression
                shape = np_value.shape
                dtype = np_value.dtype

                # For large first-img/xyzmap, use chunking by frame
                if key in ("first_img", "xyzmap") and len(shape) == 3:
                    # Chunk by frame for better random access
                    # Handle empty arrays (shape[0] == 0)
                    chunks = (1, shape[1], shape[2]) if shape[0] > 0 else True
                elif key == "f_imgseq" and len(shape) == 3:
                    # Chunk by sequence
                    # Handle empty arrays
                    chunks = (min(10, shape[0]), shape[1], shape[2]) if shape[0] > 0 else True
                elif key == "text_embeds" and len(shape) == 3:
                    # Chunk by option
                    # Handle empty arrays
                    chunks = (1, shape[1], shape[2]) if shape[0] > 0 else True
                else:
                    chunks = True  # Auto-chunk

                if comp:
                    f.create_dataset(
                        key,
                        data=np_value,
                        compression=comp,
                        chunks=chunks,
                    )
                else:
                    f.create_dataset(key, data=np_value, chunks=chunks)

            elif isinstance(value, dict):
                # Store dict fields separately
                grp = f.create_group(key)
                for subkey, subvalue in value.items():
                    if isinstance(subvalue, torch.Tensor):
                        np_value = subvalue.numpy()
                        if comp:
                            grp.create_dataset(
                                subkey,
                                data=np_value,
                                compression=comp,
                                chunks=True,
                            )
                        else:
                            grp.create_dataset(subkey, data=np_value, chunks=True)
                    elif isinstance(subvalue, (int, float, str, bool, list)):
                        grp.attrs[subkey] = subvalue

            elif isinstance(value, (list, tuple)):
                # Store list length and items
                if len(value) > 0 and isinstance(value[0], dict):
                    # List of dicts (like hamer_meta)
                    grp = f.create_group(key)
                    for i, item in enumerate(value):
                        if isinstance(item, dict):
                            subgrp = grp.create_group(str(i))
                            for subkey, subvalue in item.items():
                                if isinstance(subvalue, (int, float, str, bool)):
                                    subgrp.attrs[subkey] = subvalue
                                elif isinstance(subvalue, torch.Tensor):
                                    np_value = subvalue.numpy()
                                    if comp:
                                        subgrp.create_dataset(
                                            subkey,
                                            data=np_value,
                                            compression=comp,
                                        )
                                    else:
                                        subgrp.create_dataset(subkey, data=np_value)
                        else:
                            grp.attrs[str(i)] = item
                else:
                    f.attrs[key] = str(list(value))

            elif isinstance(value, (int, float, str, bool)):
                f.attrs[key] = value

    return {
        "path": str(h5_path),
        "total_bytes": total_bytes,
    }


def convert_dataset(
    dataset_name: str,
    split: str,
    assemble_root: Path,
    output_root: Path,
    compression: str,
    dry_run: bool = False,
) -> None:
    """Convert all .pt files for a dataset/split to HDF5."""
    input_dir = assemble_root / dataset_name / split
    output_dir = output_root / dataset_name / split

    if not input_dir.exists():
        raise RuntimeError(f"Input directory does not exist: {input_dir}")

    pt_files = sorted(input_dir.glob("*.pt"))
    if not pt_files:
        print(f"No .pt files found in {input_dir}")
        return

    print(f"Found {len(pt_files)} .pt files to convert")
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Compression: {compression}")
    print()

    results = []
    for i, pt_path in enumerate(pt_files):
        if (i + 1) % 10 == 0:
            print(f"Progress: {i + 1}/{len(pt_files)} | Current: {pt_path.name}")

        try:
            sample = load_pt(pt_path)
            h5_path = output_dir / f"{pt_path.stem}.h5"

            if dry_run:
                # Just report size without creating
                result = convert_sample_to_hdf5(sample, Path("/tmp/dry_run.h5"), compression)
                result["status"] = "dry_run"
                result["input_size_mb"] = pt_path.stat().st_size / 1024**2
            else:
                result = convert_sample_to_hdf5(sample, h5_path, compression)
                result["input_size_mb"] = pt_path.stat().st_size / 1024**2
                result["output_size_mb"] = h5_path.stat().st_size / 1024**2 if h5_path.exists() else 0
                if result.get("status") != "skipped":
                    result["status"] = "saved"

            result["name"] = pt_path.stem
            results.append(result)

        except Exception as e:
            print(f"Error processing {pt_path}: {e}")
            results.append({
                "name": pt_path.stem,
                "status": "error",
                "error": str(e),
            })

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    successful = [r for r in results if r["status"] in ("saved", "skipped")]
    errors = [r for r in results if r["status"] == "error"]

    if successful:
        total_input = sum(r["input_size_mb"] for r in successful)
        total_output = sum(r.get("output_size_mb", 0) for r in successful)
        print(f"Successfully converted: {len(successful)}")
        print(f"Total input size:  {total_input:.1f} MB")
        print(f"Total output size: {total_output:.1f} MB")
        print(f"Compression ratio:  {total_input / total_output:.1f}x" if total_output > 0 else "N/A")
    else:
        print("No files successfully converted")

    if errors:
        print(f"\nErrors: {len(errors)}")
        for r in errors[:10]:
            print(f"  - {r['name']}: {r.get('error', 'unknown')}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")

    # Save results log
    log_path = output_root / f"convert_{dataset_name}_{split}_log.json"
    with open(log_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nLog saved to: {log_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert assembled .pt files to HDF5 format with compression."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["oakink1", "oakink2clip", "taco", "hoi4d", "oakink2"],
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "val", "test"],
    )
    parser.add_argument(
        "--assemble-root",
        type=Path,
        default=DEFAULT_ASSEMBLE_ROOT,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--compression",
        default=DEFAULT_COMPRESSION,
        choices=["lz4", "zstd", "gzip", "none"],
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Just report sizes without creating files",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert_dataset(
        dataset_name=args.dataset,
        split=args.split,
        assemble_root=args.assemble_root,
        output_root=args.output_root,
        compression=args.compression if args.compression != "none" else "",
        dry_run=args.dry_run,
    )