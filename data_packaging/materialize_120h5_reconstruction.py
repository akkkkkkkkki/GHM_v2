#!/usr/bin/env python3
"""Materialize fixed-length HDF5 windows for reconstruction or text training.

The source datasets stay untouched. This script copies train HDF5 samples into a
new root, slices time-major datasets into fixed windows, optionally forces text
conditions off, and records a manifest for reproducibility.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


DEFAULT_SOURCE_ROOTS = [
    Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v5"),
    Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego"),
]
DEFAULT_OUTPUT_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/120h5")
DEFAULT_TEXT_EMBED_SHAPE = (77, 1024)

TEXT_OR_HEAVY_NAMES = {
    "caption",
    "coord_mask",
    "coord_ratio",
    "encoded_text",
    "hamer_meta",
    "has_coord",
    "text_embed",
    "text_embed_metadata",
    "text_embed_source",
    "text_embeds",
    "text_embedding",
    "text_option_coord_state",
    "text_option_group_id",
    "text_options",
    "text_row",
}
ALWAYS_SKIP_NAMES = {"hamer_meta"}
CAM_MOTION_NAMES = {"cam_angvel", "cam_tvel"}
STATIC_DATASET_NAMES = {
    "first_img",
    "gravity_vec",
    "K_depth",
    "K_fullimg",
    "xyzmap",
}


@dataclass
class ConvertResult:
    source_path: str
    output_path: str
    status: str
    source_root: str
    dataset: str
    split: str
    source_length: int
    length: int
    window_index: int
    window_start: int
    window_end: int
    error: str = ""


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _copy_attrs(src: Any, dst: Any, *, strip_text: bool) -> None:
    for key, value in src.attrs.items():
        if key in ALWAYS_SKIP_NAMES or (
            strip_text and key in TEXT_OR_HEAVY_NAMES
        ):
            continue
        dst.attrs[key] = value


def _read_length(src_file: Any) -> int:
    if "length" in src_file.attrs:
        return int(src_file.attrs["length"])
    if "length" in src_file:
        return int(src_file["length"][()])
    raise KeyError("HDF5 sample has no length attr or dataset")


def _window_starts(length: int, window_size: int, stride: int) -> list[int]:
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    if length <= window_size:
        return [0]

    starts = list(range(0, length - window_size + 1, stride))
    tail_start = length - window_size
    if not starts or starts[-1] != tail_start:
        starts.append(tail_start)
    return sorted(set(int(start) for start in starts))


def _relative_output_path(
    source_path: Path,
    source_root: Path,
    output_root: Path,
    window_index: int,
    start: int,
    end: int,
    output_dataset_name: str | None = None,
) -> Path:
    rel = source_path.relative_to(source_root)
    stem = source_path.stem
    filename = f"{stem}_w{window_index:04d}_s{start:06d}_e{end:06d}.h5"
    output_namespace = output_dataset_name or source_root.name
    return output_root / output_namespace / rel.parent / filename


def _is_time_major_dataset(dataset: Any, source_length: int) -> bool:
    shape = dataset.shape
    return shape is not None and len(shape) > 0 and int(shape[0]) == source_length


def _read_dataset_data(
    dataset: Any,
    source_length: int,
    start: int,
    end: int,
    full_name: str,
) -> Any:
    if dataset.shape is None:
        return dataset[()]
    if (
        Path(full_name).name not in STATIC_DATASET_NAMES
        and _is_time_major_dataset(dataset, source_length)
    ):
        return dataset[start:end]
    return dataset[()]


def _normalize_object_array(data: Any) -> Any:
    if not isinstance(data, np.ndarray) or data.dtype.kind != "O":
        return data

    def normalize_item(item: Any) -> str:
        if isinstance(item, (bytes, np.bytes_)):
            return bytes(item).decode("utf-8")
        return str(item)

    flat = [normalize_item(item) for item in data.reshape(-1).tolist()]
    return np.asarray(flat, dtype=h5_string_dtype()).reshape(data.shape)


def h5_string_dtype():
    import h5py

    return h5py.string_dtype(encoding="utf-8")


def _create_dataset(dst_parent: Any, name: str, data: Any, compression: str | None) -> Any:
    data = _normalize_object_array(data)
    if isinstance(data, str):
        return dst_parent.create_dataset(name, data=data, dtype=h5_string_dtype())
    if isinstance(data, bytes):
        return dst_parent.create_dataset(name, data=data)

    shape = getattr(data, "shape", None)
    if shape is None or len(shape) == 0:
        return dst_parent.create_dataset(name, data=data)

    kwargs: dict[str, Any] = {}
    if compression is not None:
        kwargs["compression"] = compression
        kwargs["chunks"] = True
    return dst_parent.create_dataset(name, data=data, **kwargs)


def _copy_node(
    src_node: Any,
    dst_parent: Any,
    name: str,
    *,
    full_name: str,
    source_length: int,
    start: int,
    end: int,
    compression: str | None,
    recompute_cam_motion: bool,
    strip_text: bool,
) -> None:
    import h5py

    base_name = Path(full_name).name
    if base_name in ALWAYS_SKIP_NAMES or (
        strip_text and base_name in TEXT_OR_HEAVY_NAMES
    ):
        return
    if recompute_cam_motion and base_name in CAM_MOTION_NAMES and "/" not in full_name:
        return

    if isinstance(src_node, h5py.Group):
        dst_group = dst_parent.create_group(name)
        _copy_attrs(src_node, dst_group, strip_text=strip_text)
        for child_name, child_node in src_node.items():
            child_full_name = f"{full_name}/{child_name}" if full_name else child_name
            _copy_node(
                child_node,
                dst_group,
                child_name,
                full_name=child_full_name,
                source_length=source_length,
                start=start,
                end=end,
                compression=compression,
                recompute_cam_motion=recompute_cam_motion,
                strip_text=strip_text,
            )
        return

    if isinstance(src_node, h5py.Dataset):
        data = _read_dataset_data(
            src_node,
            source_length,
            start,
            end,
            full_name,
        )
        dst_dataset = _create_dataset(dst_parent, name, data, compression)
        _copy_attrs(src_node, dst_dataset, strip_text=strip_text)
        return

    raise TypeError(f"Unsupported HDF5 node type for {full_name}: {type(src_node)!r}")


def _compute_cam_motion(T_w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    length = int(T_w2c.shape[0])
    if length <= 0:
        raise ValueError("Cannot compute camera motion for empty T_w2c")

    if length == 1:
        cam_angvel = np.asarray([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
        cam_tvel = np.zeros((1, 3), dtype=np.float32)
        return cam_angvel, cam_tvel

    R = T_w2c[:, :3, :3]
    t = T_w2c[:, :3, 3]
    rel_R = R[1:] @ np.swapaxes(R[:-1], -1, -2)
    cam_angvel = rel_R[:, :2, :].reshape(length - 1, 6).astype(np.float32)
    cam_angvel = np.concatenate([cam_angvel, cam_angvel[-1:]], axis=0)
    cam_tvel = (t[1:] - t[:-1]).astype(np.float32)
    cam_tvel = np.concatenate([cam_tvel, cam_tvel[-1:]], axis=0)
    return cam_angvel, cam_tvel


def _set_no_text_fields(dst_file: Any, compression: str | None, write_zero_text_embed: bool) -> None:
    dst_file.attrs["caption"] = ""
    dst_file.attrs["has_text"] = False
    dst_file.attrs["train_task"] = "reconstruction"

    if "mask" in dst_file:
        dst_file["mask"].attrs["has_text"] = False

    if "assembled_info" in dst_file and "text_count" in dst_file["assembled_info"].attrs:
        dst_file["assembled_info"].attrs["text_count"] = 0

    if write_zero_text_embed:
        zeros = np.zeros(DEFAULT_TEXT_EMBED_SHAPE, dtype=np.float32)
        _create_dataset(dst_file, "text_embed", zeros, compression)


def _update_window_metadata(
    dst_file: Any,
    source_path: Path,
    output_path: Path,
    *,
    source_length: int,
    start: int,
    end: int,
    window_index: int,
    train_task: str,
) -> None:
    window_len = end - start
    original_join_key = str(dst_file.attrs.get("join_key", source_path.stem))
    suffix = f"w{window_index:04d}_s{start:06d}_e{end:06d}"

    dst_file.attrs["length"] = int(window_len)
    dst_file.attrs["join_key"] = f"{original_join_key}__{suffix}"
    dst_file.attrs["source_file"] = str(source_path)
    dst_file.attrs["source_length"] = int(source_length)
    dst_file.attrs["window_start"] = int(start)
    dst_file.attrs["window_end"] = int(end)
    dst_file.attrs["window_index"] = int(window_index)
    dst_file.attrs["train_task"] = train_task

    if "meta" not in dst_file:
        return

    meta = dst_file["meta"]
    meta.attrs["length"] = int(window_len)
    meta.attrs["source_file"] = str(source_path)
    meta.attrs["materialized_file"] = str(output_path)
    meta.attrs["source_length"] = int(source_length)
    meta.attrs["window_start"] = int(start)
    meta.attrs["window_end"] = int(end)
    meta.attrs["window_index"] = int(window_index)
    meta.attrs["train_task"] = train_task

    if "raw_frame_ids" in meta and meta["raw_frame_ids"].shape[0] > 0:
        raw_frame_ids = meta["raw_frame_ids"][()]
        meta.attrs["raw_frame_start"] = int(raw_frame_ids[0])
        meta.attrs["raw_frame_end"] = int(raw_frame_ids[-1])
    if "raw_dataset_idxs" in meta and meta["raw_dataset_idxs"].shape[0] > 0:
        raw_dataset_idxs = meta["raw_dataset_idxs"][()]
        meta.attrs["raw_dataset_start"] = int(raw_dataset_idxs[0])
        meta.attrs["raw_dataset_end"] = int(raw_dataset_idxs[-1])


def _write_one_window(
    source_path: Path,
    output_path: Path,
    *,
    source_length: int,
    start: int,
    end: int,
    window_index: int,
    compression: str | None,
    overwrite: bool,
    write_zero_text_embed: bool,
    keep_text: bool,
) -> None:
    import h5py

    if output_path.exists() and not overwrite:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        with h5py.File(source_path, "r") as src, h5py.File(tmp_path, "w", libver="latest") as dst:
            recompute_cam_motion = (
                "T_w2c" in src
                and getattr(src["T_w2c"], "shape", None) is not None
                and int(src["T_w2c"].shape[0]) == source_length
            )

            strip_text = not keep_text
            _copy_attrs(src, dst, strip_text=strip_text)
            for name, node in src.items():
                _copy_node(
                    node,
                    dst,
                    name,
                    full_name=name,
                    source_length=source_length,
                    start=start,
                    end=end,
                    compression=compression,
                    recompute_cam_motion=recompute_cam_motion,
                    strip_text=strip_text,
                )

            if recompute_cam_motion:
                T_w2c = dst["T_w2c"][()]
                cam_angvel, cam_tvel = _compute_cam_motion(T_w2c)
                _create_dataset(dst, "cam_angvel", cam_angvel, compression)
                _create_dataset(dst, "cam_tvel", cam_tvel, compression)

            if not keep_text:
                _set_no_text_fields(
                    dst,
                    compression=compression,
                    write_zero_text_embed=write_zero_text_embed,
                )
            _update_window_metadata(
                dst,
                source_path,
                output_path,
                source_length=source_length,
                start=start,
                end=end,
                window_index=window_index,
                train_task="text" if keep_text else "reconstruction",
            )

        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def process_source_file(
    source_path: Path,
    source_root: Path,
    output_root: Path,
    *,
    split: str,
    window_size: int,
    stride: int,
    compression: str | None,
    overwrite: bool,
    dry_run: bool,
    write_zero_text_embed: bool,
    keep_text: bool = False,
    output_dataset_name: str | None = None,
) -> list[ConvertResult]:
    import h5py

    rel = source_path.relative_to(source_root)
    if output_dataset_name is not None:
        dataset_name = output_dataset_name
    elif rel.parts and rel.parts[0] == split:
        dataset_name = source_root.name
    else:
        dataset_name = rel.parts[0] if rel.parts else "unknown"

    try:
        with h5py.File(source_path, "r") as src:
            source_length = _read_length(src)
        starts = _window_starts(source_length, window_size, stride)

        results: list[ConvertResult] = []
        for window_index, start in enumerate(starts):
            end = min(start + window_size, source_length)
            output_path = _relative_output_path(
                source_path,
                source_root,
                output_root,
                window_index,
                start,
                end,
                output_dataset_name,
            )
            status = "dry_run"
            if output_path.exists() and not overwrite:
                status = "skipped_existing"
            elif not dry_run:
                _write_one_window(
                    source_path,
                    output_path,
                    source_length=source_length,
                    start=start,
                    end=end,
                    window_index=window_index,
                    compression=compression,
                    overwrite=overwrite,
                    write_zero_text_embed=write_zero_text_embed,
                    keep_text=keep_text,
                )
                status = "saved"

            results.append(
                ConvertResult(
                    source_path=str(source_path),
                    output_path=str(output_path),
                    status=status,
                    source_root=source_root.name,
                    dataset=dataset_name,
                    split=split,
                    source_length=source_length,
                    length=end - start,
                    window_index=window_index,
                    window_start=start,
                    window_end=end,
                )
            )
        return results
    except Exception as exc:
        return [
            ConvertResult(
                source_path=str(source_path),
                output_path="",
                status="error",
                source_root=source_root.name,
                dataset=dataset_name,
                split=split,
                source_length=0,
                length=0,
                window_index=-1,
                window_start=-1,
                window_end=-1,
                error=str(exc),
            )
        ]


def discover_source_files(source_roots: list[Path], split: str) -> list[tuple[Path, Path]]:
    jobs: list[tuple[Path, Path]] = []
    for source_root in source_roots:
        source_root = source_root.expanduser()
        if not source_root.is_dir():
            raise RuntimeError(f"Source root does not exist: {source_root}")
        files = sorted(
            set(source_root.glob(f"{split}/*.h5"))
            | set(source_root.glob(f"*/{split}/*.h5"))
        )
        if not files:
            print(
                f"[warn] no .h5 files found under {source_root}/{split} "
                f"or {source_root}/*/{split}",
                flush=True,
            )
        jobs.extend((path, source_root) for path in files)
    return jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create fixed-length reconstruction or text HDF5 windows."
    )
    parser.add_argument(
        "--source-root",
        action="append",
        type=Path,
        default=None,
        help="Source root. Can be repeated. Defaults to mano_hand_transl_v5 and ego.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--output-dataset-name",
        type=str,
        default=None,
        help=(
            "Optional output namespace for a single direct dataset root, e.g. "
            "--source-root .../show3d --output-dataset-name show3d."
        ),
    )
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--window-size", type=int, default=120)
    parser.add_argument("--stride", type=int, default=120)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Optional input-file limit for smoke runs.")
    parser.add_argument(
        "--compression",
        choices=["none", "gzip", "lzf"],
        default="lzf",
        help="HDF5 compression for output datasets.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan conversion without writing files.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output windows.")
    parser.add_argument(
        "--no-zero-text-embed",
        action="store_true",
        help="Do not write a zero text_embed dataset. By default a zero (77,1024) text_embed is written.",
    )
    parser.add_argument(
        "--keep-text",
        action="store_true",
        help=(
            "Preserve caption/text embeddings in every window instead of "
            "materializing reconstruction-only samples."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Manifest JSONL path. Defaults to <output-root>/materialize_120h5_manifest.jsonl.",
    )
    return parser.parse_args()


def _run_job(job_args: tuple[Any, ...]) -> list[ConvertResult]:
    return process_source_file(*job_args[0], **job_args[1])


def main() -> None:
    args = parse_args()
    if args.window_size <= 0:
        raise ValueError("--window-size must be positive")
    if args.stride <= 0:
        raise ValueError("--stride must be positive")
    if args.workers <= 0:
        raise ValueError("--workers must be positive")

    source_roots = args.source_root or DEFAULT_SOURCE_ROOTS
    if args.output_dataset_name is not None:
        if len(source_roots) != 1:
            raise ValueError("--output-dataset-name requires exactly one --source-root")
        output_dataset_name = args.output_dataset_name.strip()
        if (
            not output_dataset_name
            or output_dataset_name in {".", ".."}
            or Path(output_dataset_name).name != output_dataset_name
        ):
            raise ValueError(
                "--output-dataset-name must be one non-empty path component"
            )
    else:
        output_dataset_name = None
    output_root = args.output_root.expanduser()
    compression = None if args.compression == "none" else args.compression
    manifest_path = args.manifest or (output_root / "materialize_120h5_manifest.jsonl")

    jobs = discover_source_files(source_roots, args.split)
    if args.limit is not None:
        jobs = jobs[: max(0, int(args.limit))]

    print(f"Source roots: {[str(path) for path in source_roots]}", flush=True)
    print(f"Output root: {output_root}", flush=True)
    print(f"Output dataset name: {output_dataset_name}", flush=True)
    print(f"Split: {args.split}", flush=True)
    print(f"Input files: {len(jobs)}", flush=True)
    print(f"Window size / stride: {args.window_size} / {args.stride}", flush=True)
    print(f"Compression: {args.compression}", flush=True)
    print(f"Dry run: {args.dry_run}", flush=True)
    print(f"Overwrite: {args.overwrite}", flush=True)
    print(f"Keep text: {args.keep_text}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)

    if not args.dry_run:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

    common_kwargs = {
        "split": args.split,
        "window_size": args.window_size,
        "stride": args.stride,
        "compression": compression,
        "overwrite": bool(args.overwrite),
        "dry_run": bool(args.dry_run),
        "write_zero_text_embed": (
            not bool(args.no_zero_text_embed) and not bool(args.keep_text)
        ),
        "keep_text": bool(args.keep_text),
        "output_dataset_name": output_dataset_name,
    }

    status_counts: dict[str, int] = {}
    window_count = 0
    source_file_count = 0
    manifest_f = None if args.dry_run else manifest_path.open("w", encoding="utf-8")
    try:
        if args.workers == 1:
            result_iter = (
                process_source_file(
                    source_path,
                    source_root,
                    output_root,
                    **common_kwargs,
                )
                for source_path, source_root in jobs
            )
            for results in result_iter:
                source_file_count += 1
                for result in results:
                    row = asdict(result)
                    status_counts[result.status] = status_counts.get(result.status, 0) + 1
                    window_count += int(result.status != "error")
                    if manifest_f is not None:
                        manifest_f.write(json.dumps(row, ensure_ascii=True, default=_json_default) + "\n")
                if source_file_count % 100 == 0:
                    print(
                        f"[progress] files={source_file_count}/{len(jobs)} windows={window_count} status={status_counts}",
                        flush=True,
                    )
        else:
            worker_args = [
                (
                    (source_path, source_root, output_root),
                    dict(common_kwargs),
                )
                for source_path, source_root in jobs
            ]
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(_run_job, item) for item in worker_args]
                for future in as_completed(futures):
                    source_file_count += 1
                    for result in future.result():
                        row = asdict(result)
                        status_counts[result.status] = status_counts.get(result.status, 0) + 1
                        window_count += int(result.status != "error")
                        if manifest_f is not None:
                            manifest_f.write(json.dumps(row, ensure_ascii=True, default=_json_default) + "\n")
                    if source_file_count % 100 == 0:
                        print(
                            f"[progress] files={source_file_count}/{len(jobs)} windows={window_count} status={status_counts}",
                            flush=True,
                        )
    finally:
        if manifest_f is not None:
            manifest_f.close()

    print("[summary]", flush=True)
    print(f"  source_files={source_file_count}", flush=True)
    print(f"  windows={window_count}", flush=True)
    print(f"  status={status_counts}", flush=True)


if __name__ == "__main__":
    main()
