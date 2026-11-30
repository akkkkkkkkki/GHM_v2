#!/usr/bin/env python3
"""Replace ARCTIC HaMeR image tensors in HDF5 files with image path strings."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_INPUT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego/arctic/train"
)
DEFAULT_SPLIT_NPY = Path(
    "/inspire/dataset/arctic/v1/data/arctic_data/data/splits/p2_train.npy"
)
DEFAULT_MISC_JSON = Path(
    "/inspire/dataset/arctic/v1/data/arctic_data/data/meta/misc.json"
)
DEFAULT_CANONICAL_IMAGE_ROOT = Path("/inspire/dataset/arctic/v1/arctic/images")


@dataclass
class RewriteResult:
    path: str
    status: str
    input_size_mb: float
    output_size_mb: float = 0.0
    removed_img_datasets: int = 0
    added_img_path_datasets: int = 0
    error: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rewrite ARCTIC .h5 files so hamer_meta/<frame>/<hand>/img is removed "
            "and hamer_meta/<frame>/<hand>/img_path is stored instead."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"input .h5 file or directory (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--split-npy",
        type=Path,
        default=DEFAULT_SPLIT_NPY,
        help=f"ARCTIC split npy used to recover image names (default: {DEFAULT_SPLIT_NPY})",
    )
    parser.add_argument(
        "--misc-json",
        type=Path,
        default=DEFAULT_MISC_JSON,
        help=f"ARCTIC misc.json used for frame offsets and validity (default: {DEFAULT_MISC_JSON})",
    )
    parser.add_argument(
        "--canonical-image-root",
        type=Path,
        default=DEFAULT_CANONICAL_IMAGE_ROOT,
        help=(
            "root to write into img_path datasets "
            f"(default: {DEFAULT_CANONICAL_IMAGE_ROOT})"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of rewrite processes (default: 1)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="inspect files and report expected size savings without rewriting",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="keep temporary file on error",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="print progress every N files (default: 10)",
    )
    return parser.parse_args()


def discover_files(input_path: Path) -> list[Path]:
    input_path = input_path.expanduser().resolve()
    if input_path.is_file():
        if input_path.suffix.lower() not in {".h5", ".hdf5"}:
            raise SystemExit(f"Input file is not .h5/.hdf5: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise SystemExit(f"Input path does not exist: {input_path}")
    files = sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}
    )
    if not files:
        raise SystemExit(f"No .h5/.hdf5 files found under: {input_path}")
    return files


def canonicalize_arctic_image_path(raw_imgname: str, canonical_image_root: Path) -> str:
    normalized = raw_imgname.replace("\\", "/")
    marker = "/images/"
    if marker in normalized:
        relative = normalized.split(marker, 1)[1]
    elif normalized.startswith("images/"):
        relative = normalized[len("images/") :]
    else:
        raise ValueError(f"Cannot find ARCTIC images component in path: {raw_imgname}")
    return str(canonical_image_root / relative)


def build_valid_image_paths_by_sequence(
    split_npy: Path,
    misc_json: Path,
    canonical_image_root: Path,
) -> dict[tuple[str, str, int], list[str]]:
    import numpy as np

    raw = np.load(split_npy, allow_pickle=True).item()
    misc = json.loads(misc_json.read_text())
    result: dict[tuple[str, str, int], list[str]] = defaultdict(list)

    for imgname in raw["imgnames"]:
        subject, sequence_name, view_text, image_name = imgname.split("/")[-4:]
        view_idx = int(view_text)
        frame_number = int(image_name.split(".")[0])
        vidx = frame_number - int(misc[subject]["ioi_offset"])
        cam_coord = raw["data_dict"][f"{subject}/{sequence_name}"]["cam_coord"]

        is_valid = bool(cam_coord["is_valid"][vidx, view_idx])
        right_valid = bool(cam_coord["right_valid"][vidx, view_idx])
        left_valid = bool(cam_coord["left_valid"][vidx, view_idx])
        if is_valid and right_valid and left_valid:
            result[(subject, sequence_name, view_idx)].append(
                canonicalize_arctic_image_path(imgname, canonical_image_root)
            )

    return dict(result)


def _copy_attrs(src: Any, dst: Any) -> None:
    for key, value in src.attrs.items():
        dst.attrs[key] = value


def _is_hamer_img_dataset(name: str) -> bool:
    parts = name.split("/")
    return len(parts) == 4 and parts[0] == "hamer_meta" and parts[3] == "img"


def _is_hamer_img_path_dataset(name: str) -> bool:
    parts = name.split("/")
    return len(parts) == 4 and parts[0] == "hamer_meta" and parts[3] == "img_path"


def inspect_one(path: Path) -> tuple[dict[str, Any], int, int]:
    import h5py

    img_count = 0
    img_storage = 0
    with h5py.File(path, "r") as src:
        meta = dict(src["meta"].attrs) if "meta" in src else {}

        def visit(name: str, obj: Any) -> None:
            nonlocal img_count, img_storage
            if isinstance(obj, h5py.Dataset) and _is_hamer_img_dataset(name):
                img_count += 1
                img_storage += obj.id.get_storage_size()

        src.visititems(visit)
    return meta, img_count, img_storage


def _copy_node(
    src_file: Any,
    src_node: Any,
    dst_parent: Any,
    name: str,
    full_name: str,
    image_paths: list[str],
    string_dtype: Any,
) -> tuple[int, int]:
    import h5py

    if isinstance(src_node, h5py.Group):
        dst_group = dst_parent.create_group(name)
        _copy_attrs(src_node, dst_group)
        removed = 0
        added = 0
        for child_name, child_node in src_node.items():
            child_full_name = f"{full_name}/{child_name}" if full_name else child_name
            child_removed, child_added = _copy_node(
                src_file,
                child_node,
                dst_group,
                child_name,
                child_full_name,
                image_paths,
                string_dtype,
            )
            removed += child_removed
            added += child_added
        return removed, added

    if isinstance(src_node, h5py.Dataset):
        if _is_hamer_img_dataset(full_name):
            frame_idx = int(full_name.split("/")[1])
            if frame_idx < 0 or frame_idx >= len(image_paths):
                raise IndexError(
                    f"Frame index {frame_idx} is outside recovered image_paths "
                    f"length {len(image_paths)} for {full_name}"
                )
            dst_dataset = dst_parent.create_dataset(
                "img_path",
                data=image_paths[frame_idx],
                dtype=string_dtype,
            )
            dst_dataset.attrs["replaces"] = "img"
            return 1, 1

        if _is_hamer_img_path_dataset(full_name):
            return 0, 0

        src_file.copy(src_node, dst_parent, name=name)
        return 0, 0

    raise TypeError(f"Unsupported HDF5 node for {full_name}: {type(src_node)!r}")


def rewrite_one(
    path_text: str,
    sequence_paths: dict[tuple[str, str, int], list[str]],
    keep_tmp: bool,
    dry_run: bool,
) -> RewriteResult:
    import h5py

    path = Path(path_text)
    input_size = path.stat().st_size

    try:
        meta, img_count, img_storage = inspect_one(path)
        if img_count == 0:
            return RewriteResult(
                path=str(path),
                status="skipped_no_hamer_img",
                input_size_mb=input_size / 1024**2,
                removed_img_datasets=0,
            )

        key = (
            str(meta["subject"]),
            str(meta["sequence_name"]),
            int(meta["view_idx"]),
        )
        valid_paths = sequence_paths.get(key)
        if valid_paths is None:
            raise KeyError(f"No recovered image path list for sequence {key}")

        offset = int(meta.get("first_frame_offset", 0))
        length = int(meta.get("length", 0))
        image_paths = valid_paths[offset : offset + length]
        if len(image_paths) != length:
            raise ValueError(
                f"Recovered {len(image_paths)} paths for {key} offset={offset}, "
                f"expected length={length}"
            )

        if dry_run:
            return RewriteResult(
                path=str(path),
                status="would_rewrite",
                input_size_mb=input_size / 1024**2,
                output_size_mb=(input_size - img_storage) / 1024**2,
                removed_img_datasets=img_count,
                added_img_path_datasets=img_count,
            )

        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.strip-img.tmp")
        if tmp_path.exists():
            tmp_path.unlink()

        string_dtype = h5py.string_dtype(encoding="utf-8")
        try:
            with h5py.File(path, "r") as src, h5py.File(tmp_path, "w", libver="latest") as dst:
                _copy_attrs(src, dst)
                removed = 0
                added = 0
                for child_name, child_node in src.items():
                    child_removed, child_added = _copy_node(
                        src,
                        child_node,
                        dst,
                        child_name,
                        child_name,
                        image_paths,
                        string_dtype,
                    )
                    removed += child_removed
                    added += child_added
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists() and not keep_tmp:
                tmp_path.unlink()
            raise

        return RewriteResult(
            path=str(path),
            status="rewritten",
            input_size_mb=input_size / 1024**2,
            output_size_mb=path.stat().st_size / 1024**2,
            removed_img_datasets=removed,
            added_img_path_datasets=added,
        )
    except Exception as exc:
        return RewriteResult(
            path=str(path),
            status="error",
            input_size_mb=input_size / 1024**2 if path.exists() else 0.0,
            error=f"{type(exc).__name__}: {exc}",
        )


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    if args.progress_every < 1:
        raise SystemExit("--progress-every must be at least 1")

    files = discover_files(args.input)
    sequence_paths = build_valid_image_paths_by_sequence(
        args.split_npy.expanduser().resolve(),
        args.misc_json.expanduser().resolve(),
        args.canonical_image_root,
    )

    print(f"Files: {len(files)}")
    print(f"Canonical image root: {args.canonical_image_root}")
    print(f"Recovered ARCTIC sequence path lists: {len(sequence_paths)}")
    if args.dry_run:
        print("Dry run: no files will be rewritten.")

    results: list[RewriteResult] = []
    if args.workers == 1:
        for idx, path in enumerate(files, start=1):
            result = rewrite_one(str(path), sequence_paths, args.keep_tmp, args.dry_run)
            results.append(result)
            if idx % args.progress_every == 0 or idx == len(files):
                print(f"Progress: {idx}/{len(files)}")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(
                    rewrite_one,
                    str(path),
                    sequence_paths,
                    args.keep_tmp,
                    args.dry_run,
                )
                for path in files
            ]
            for idx, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                if idx % args.progress_every == 0 or idx == len(futures):
                    print(f"Progress: {idx}/{len(futures)}")

    counts = Counter(result.status for result in results)
    input_size = sum(result.input_size_mb for result in results)
    output_size = sum(result.output_size_mb for result in results if result.output_size_mb)
    removed = sum(result.removed_img_datasets for result in results)
    added = sum(result.added_img_path_datasets for result in results)

    print()
    print("Status counts:")
    for status, count in sorted(counts.items()):
        print(f"  {status}: {count}")
    print(f"Input size: {input_size / 1024:.2f} GiB")
    if output_size:
        print(f"Output size: {output_size / 1024:.2f} GiB")
    print(f"Removed hamer img datasets: {removed}")
    print(f"Added img_path datasets: {added}")

    errors = [result for result in results if result.status == "error"]
    if errors:
        print()
        print("Errors:")
        for result in errors[:20]:
            print(f"  {result.path}: {result.error}")
        if len(errors) > 20:
            print(f"  ... {len(errors) - 20} more")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
