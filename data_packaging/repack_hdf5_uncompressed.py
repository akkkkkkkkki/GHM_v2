#!/usr/bin/env python3
"""
Repack existing HDF5 files into uncompressed HDF5 files.

Examples:
    conda run -n genmo python script/repack_hdf5_uncompressed.py \
        --input /inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble_hdf5 \
        --output /inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble_hdf5_uncompressed \
        --workers 8

    conda run -n genmo python script/repack_hdf5_uncompressed.py \
        --input /path/to/seq_0.h5 \
        --output /path/to/seq_0.uncompressed.h5
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class RepackResult:
    input_path: str
    output_path: str
    status: str
    input_size_mb: float = 0.0
    output_size_mb: float = 0.0
    datasets: int = 0
    compressed_datasets: int = 0
    error: str = ""


def _copy_attrs(src: Any, dst: Any) -> None:
    for key, value in src.attrs.items():
        dst.attrs[key] = value


def _dataset_create_kwargs(src_dataset: Any, *, keep_chunks: bool) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}

    if src_dataset.shape is not None and len(src_dataset.shape) > 0:
        maxshape = src_dataset.maxshape
        if maxshape != src_dataset.shape:
            kwargs["maxshape"] = maxshape

    if keep_chunks and src_dataset.chunks is not None:
        kwargs["chunks"] = src_dataset.chunks

    if src_dataset.dtype.metadata is not None:
        kwargs["dtype"] = src_dataset.dtype

    return kwargs


def _copy_node(src_node: Any, dst_parent: Any, name: str, *, keep_chunks: bool) -> tuple[int, int]:
    import h5py

    if isinstance(src_node, h5py.Group):
        dst_group = dst_parent.create_group(name)
        _copy_attrs(src_node, dst_group)

        datasets = 0
        compressed = 0
        for child_name, child_node in src_node.items():
            child_datasets, child_compressed = _copy_node(
                child_node,
                dst_group,
                child_name,
                keep_chunks=keep_chunks,
            )
            datasets += child_datasets
            compressed += child_compressed
        return datasets, compressed

    if isinstance(src_node, h5py.Dataset):
        data = src_node[()]
        kwargs = _dataset_create_kwargs(src_node, keep_chunks=keep_chunks)
        dst_dataset = dst_parent.create_dataset(name, data=data, **kwargs)
        _copy_attrs(src_node, dst_dataset)
        return 1, int(src_node.compression is not None)

    raise TypeError(f"Unsupported HDF5 node type for {name}: {type(src_node)!r}")


def repack_one(
    input_path: Path,
    output_path: Path,
    *,
    keep_chunks: bool,
    overwrite: bool,
) -> RepackResult:
    import h5py

    input_path = input_path.resolve()
    output_path = output_path.resolve()

    if input_path == output_path:
        return RepackResult(
            input_path=str(input_path),
            output_path=str(output_path),
            status="error",
            error="input and output paths are the same",
        )

    if output_path.exists() and not overwrite:
        return RepackResult(
            input_path=str(input_path),
            output_path=str(output_path),
            status="skipped_existing",
            input_size_mb=input_path.stat().st_size / 1024**2,
            output_size_mb=output_path.stat().st_size / 1024**2,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        datasets = 0
        compressed = 0
        with h5py.File(input_path, "r") as src, h5py.File(tmp_path, "w", libver="latest") as dst:
            _copy_attrs(src, dst)
            for name, node in src.items():
                node_datasets, node_compressed = _copy_node(
                    node,
                    dst,
                    name,
                    keep_chunks=keep_chunks,
                )
                datasets += node_datasets
                compressed += node_compressed

        os.replace(tmp_path, output_path)
        return RepackResult(
            input_path=str(input_path),
            output_path=str(output_path),
            status="saved",
            input_size_mb=input_path.stat().st_size / 1024**2,
            output_size_mb=output_path.stat().st_size / 1024**2,
            datasets=datasets,
            compressed_datasets=compressed,
        )
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        return RepackResult(
            input_path=str(input_path),
            output_path=str(output_path),
            status="error",
            input_size_mb=input_path.stat().st_size / 1024**2 if input_path.exists() else 0.0,
            error=str(exc),
        )


def discover_jobs(input_path: Path, output_path: Path) -> list[tuple[Path, Path]]:
    if input_path.is_file():
        if input_path.suffix.lower() not in {".h5", ".hdf5"}:
            raise RuntimeError(f"Input file is not .h5/.hdf5: {input_path}")
        return [(input_path, output_path)]

    if not input_path.is_dir():
        raise RuntimeError(f"Input path does not exist: {input_path}")

    files = sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}
    )
    if not files:
        raise RuntimeError(f"No .h5/.hdf5 files found under: {input_path}")

    return [(path, output_path / path.relative_to(input_path)) for path in files]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read existing compressed HDF5 files and write uncompressed HDF5 copies."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input .h5/.hdf5 file or directory.")
    parser.add_argument("--output", required=True, type=Path, help="Output .h5/.hdf5 file or directory.")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel worker processes.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    parser.add_argument(
        "--keep-chunks",
        action="store_true",
        help="Preserve dataset chunk shapes while removing compression. Default writes contiguous datasets.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional JSONL manifest path. Defaults to <output>/repack_uncompressed_manifest.jsonl for directory output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jobs = discover_jobs(args.input, args.output)
    workers = max(1, int(args.workers))

    manifest_path = args.manifest
    if manifest_path is None and args.output.suffix.lower() not in {".h5", ".hdf5"}:
        manifest_path = args.output / "repack_uncompressed_manifest.jsonl"

    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Files: {len(jobs)}")
    print(f"Workers: {workers}")
    print(f"Keep chunks: {args.keep_chunks}")
    print(f"Overwrite: {args.overwrite}")

    results: list[RepackResult] = []
    if workers == 1:
        for idx, (input_path, output_path) in enumerate(jobs, start=1):
            result = repack_one(
                input_path,
                output_path,
                keep_chunks=args.keep_chunks,
                overwrite=args.overwrite,
            )
            results.append(result)
            print(f"[{idx}/{len(jobs)}] {result.status}: {input_path}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    repack_one,
                    input_path,
                    output_path,
                    keep_chunks=args.keep_chunks,
                    overwrite=args.overwrite,
                )
                for input_path, output_path in jobs
            ]
            for idx, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                results.append(result)
                print(f"[{idx}/{len(jobs)}] {result.status}: {result.input_path}", flush=True)

    if manifest_path is not None:
        with manifest_path.open("w", encoding="utf-8") as f:
            for result in sorted(results, key=lambda item: item.input_path):
                f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
        print(f"Manifest: {manifest_path}")

    saved = [result for result in results if result.status == "saved"]
    skipped = [result for result in results if result.status == "skipped_existing"]
    errors = [result for result in results if result.status == "error"]
    total_in = sum(result.input_size_mb for result in saved)
    total_out = sum(result.output_size_mb for result in saved)

    print("\nSUMMARY")
    print(f"Saved: {len(saved)}")
    print(f"Skipped existing: {len(skipped)}")
    print(f"Errors: {len(errors)}")
    if saved:
        print(f"Input size saved files: {total_in:.1f} MB")
        print(f"Output size saved files: {total_out:.1f} MB")
        print(f"Output/input ratio: {total_out / total_in:.2f}x" if total_in > 0 else "Output/input ratio: n/a")
    if errors:
        print("First errors:")
        for result in errors[:10]:
            print(f"  {result.input_path}: {result.error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
