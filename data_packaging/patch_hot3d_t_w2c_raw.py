"""Patch HOT3D HDF5 packages with raw world-to-camera extrinsics.

The existing HOT3D packages store ``T_w2c`` after ``normalize_T_w2c``.  This
script reconstructs the raw per-frame HOT3D camera extrinsics from the
processed metadata, validates that normalizing them reproduces the stored
``T_w2c``, and optionally writes ``T_w2c_raw`` into existing HDF5 files.

Example:
    python script/patch_hot3d_t_w2c_raw.py \
        --h5-root /inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble_hdf5_uncompressed/hot3d/train \
        --split train \
        --max-files 20
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
HANDINFRA_DIR = ROOT_DIR / "third_party" / "HandInfra"
if str(HANDINFRA_DIR) not in sys.path:
    sys.path.insert(0, str(HANDINFRA_DIR))

from dataset.config_helpers import build_hot3dclip_cfg  # noqa: E402
from dataset.hot3d_clip import HOT3DCLIP  # noqa: E402
from dataset.utils import normalize_T_w2c  # noqa: E402


DEFAULT_H5_ROOT = Path(
    "/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble_hdf5_uncompressed/hot3d"
)
DEFAULT_DATA_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/dataset/hot3d_processed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patch existing HOT3D HDF5 packages with raw world-to-camera extrinsics.",
    )
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT, help="HDF5 file, split dir, or hot3d root.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split", choices=["train", "test"], default=None)
    parser.add_argument("--commit", action="store_true", help="Write T_w2c_raw. Default is dry-run.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing T_w2c_raw dataset.")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Maximum allowed abs delta between normalize_T_w2c(raw) and stored T_w2c.",
    )
    return parser.parse_args()


def decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def read_meta_attrs(h5_file: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if "meta" in h5_file:
        for key, value in h5_file["meta"].attrs.items():
            meta[key] = decode_attr(value)
    for key, value in h5_file.attrs.items():
        if key not in meta:
            meta[key] = decode_attr(value)
    return meta


def parse_seq_idx(path: Path) -> int | None:
    match = re.fullmatch(r"seq_(\d+)", path.stem)
    if match is None:
        return None
    return int(match.group(1))


def infer_split(path: Path) -> str | None:
    parts = set(path.parts)
    if "train" in parts:
        return "train"
    if "test" in parts:
        return "test"
    return None


def iter_h5_jobs(path: Path, split: str | None, max_files: int | None) -> list[tuple[str, Path]]:
    path = path.expanduser()
    jobs: list[tuple[str, Path]] = []
    if path.is_file():
        file_split = split or infer_split(path)
        if file_split is None:
            raise RuntimeError(f"Cannot infer split for file. Pass --split: {path}")
        jobs = [(file_split, path)]
    elif split is not None:
        split_dir = path if path.name == split else path / split
        jobs = [(split, file_path) for file_path in sorted(split_dir.glob("*.h5"))]
    elif path.name in {"train", "test"}:
        jobs = [(path.name, file_path) for file_path in sorted(path.glob("*.h5"))]
    else:
        for split_name in ("train", "test"):
            split_dir = path / split_name
            jobs.extend((split_name, file_path) for file_path in sorted(split_dir.glob("*.h5")))

    if max_files is not None:
        jobs = jobs[: max(0, int(max_files))]
    return jobs


def build_dataset(split: str, data_root: Path) -> HOT3DCLIP:
    cfg = build_hot3dclip_cfg(
        split=split,
        data_root=str(data_root),
        depth_source="da3",
        use_annotation_cache=True,
    )

    original_first_frame_mark = HOT3DCLIP._first_frame_mark

    def _skip_first_frame_mark(self: HOT3DCLIP) -> None:
        self.points = {}

    HOT3DCLIP._first_frame_mark = _skip_first_frame_mark
    try:
        dataset = HOT3DCLIP(cfg, export_packages=False)
    finally:
        HOT3DCLIP._first_frame_mark = original_first_frame_mark
    dataset.light_weight_init = False
    return dataset


def compute_raw_extrinsics(dataset: HOT3DCLIP, seq_meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seq_idx = int(seq_meta["seq_idx"])
    dataset_idxs = dataset.seq2idxs[seq_idx]
    raw = np.empty((len(dataset_idxs), 4, 4), dtype=np.float32)
    frame_ids = np.empty((len(dataset_idxs),), dtype=np.int64)
    timestamp_ns = np.empty((len(dataset_idxs),), dtype=np.int64)

    for frame_i, dataset_idx in enumerate(dataset_idxs):
        annot = dataset.annotations[dataset_idx]
        T_w2c = torch.as_tensor(annot["cam_extr"], dtype=torch.float32)
        if annot.get("rotation_applied", "cw90") == "cw90":
            T_w2c = dataset._rotate_T_w2c_ccw90(T_w2c)
        raw[frame_i] = T_w2c.detach().cpu().numpy().astype(np.float32)
        frame_ids[frame_i] = int(annot["frame_idx"])
        timestamp_ns[frame_i] = int(annot["timestamp_ns"])

    return raw, frame_ids, timestamp_ns


def normalized_delta(raw: np.ndarray, existing_t_w2c: np.ndarray) -> tuple[float, float]:
    raw_t = torch.as_tensor(raw, dtype=torch.float32)
    normed = normalize_T_w2c(raw_t).detach().cpu().numpy().astype(np.float32)
    delta = np.abs(normed - existing_t_w2c.astype(np.float32))
    return float(delta.mean()), float(delta.max())


def write_vector_dataset(group: Any, key: str, value: np.ndarray, *, overwrite: bool) -> str:
    if key in group:
        if overwrite:
            del group[key]
            status = f"{key} overwritten"
        else:
            return f"{key} exists"
    else:
        status = f"{key} written"
    group.create_dataset(key, data=value, chunks=True)
    return status


def write_metadata(
    h5_file: Any,
    frame_ids: np.ndarray,
    timestamp_ns: np.ndarray,
    *,
    overwrite: bool,
) -> str:
    meta_group = h5_file.require_group("meta")
    statuses = [
        write_vector_dataset(meta_group, "raw_frame_ids", frame_ids, overwrite=overwrite),
        write_vector_dataset(meta_group, "raw_timestamp_ns", timestamp_ns, overwrite=overwrite),
    ]

    frame_start = int(frame_ids[0]) if frame_ids.size else 0
    frame_end = int(frame_ids[-1]) if frame_ids.size else -1
    meta_group.attrs["raw_frame_start"] = frame_start
    meta_group.attrs["raw_frame_end"] = frame_end
    meta_group.attrs["raw_frame_count"] = int(frame_ids.size)
    h5_file.attrs["has_raw_frame_ids"] = True
    return f"frame_ids={frame_start}..{frame_end} {'; '.join(statuses)}"


def validate_match(path: Path, meta: dict[str, Any], seq_meta: dict[str, Any], expected_len: int) -> list[str]:
    errors: list[str] = []
    file_seq_idx = parse_seq_idx(path)
    seq_idx = int(seq_meta["seq_idx"])
    if file_seq_idx is not None and file_seq_idx != seq_idx:
        errors.append(f"filename seq_idx={file_seq_idx} != dataset seq_idx={seq_idx}")

    meta_seq_idx = meta.get("seq_idx")
    if meta_seq_idx not in (None, "") and int(meta_seq_idx) != seq_idx:
        errors.append(f"meta.seq_idx={meta_seq_idx} != dataset seq_idx={seq_idx}")

    meta_sequence_id = str(meta.get("sequence_id", ""))
    if meta_sequence_id and meta_sequence_id != str(seq_meta.get("sequence_id", "")):
        errors.append(f"sequence_id mismatch h5={meta_sequence_id} dataset={seq_meta.get('sequence_id')}")

    meta_first_frame = meta.get("first_frame_idx")
    if meta_first_frame not in (None, "") and int(meta_first_frame) != int(seq_meta.get("first_frame_idx", -1)):
        errors.append(
            f"first_frame_idx mismatch h5={meta_first_frame} dataset={seq_meta.get('first_frame_idx')}"
        )

    meta_first_ts = meta.get("first_timestamp_ns")
    if meta_first_ts not in (None, "") and int(meta_first_ts) != int(seq_meta.get("first_timestamp_ns", -1)):
        errors.append(
            f"first_timestamp_ns mismatch h5={meta_first_ts} dataset={seq_meta.get('first_timestamp_ns')}"
        )

    if expected_len != int(seq_meta.get("length", -1)):
        errors.append(f"length mismatch h5={expected_len} dataset={seq_meta.get('length')}")
    return errors


def patch_one(
    path: Path,
    *,
    dataset: HOT3DCLIP,
    commit: bool,
    overwrite: bool,
    atol: float,
) -> tuple[str, str]:
    import h5py

    mode = "r+" if commit else "r"
    with h5py.File(path, mode) as f:
        if "T_w2c_raw" in f and not overwrite:
            return "skip", "T_w2c_raw already exists"

        meta = read_meta_attrs(f)
        seq_idx_value = meta.get("seq_idx", parse_seq_idx(path))
        if seq_idx_value in (None, ""):
            return "skip", "missing seq_idx in meta and filename"
        seq_idx = int(seq_idx_value)
        if seq_idx < 0 or seq_idx >= len(dataset.seq_info):
            return "skip", f"seq_idx out of range: {seq_idx}"

        seq_meta = dataset.seq_info[seq_idx]
        expected_len = int(f.attrs.get("length", meta.get("length", 0)))
        match_errors = validate_match(path, meta, seq_meta, expected_len)
        if match_errors:
            return "skip", "; ".join(match_errors)

        raw, frame_ids, timestamp_ns = compute_raw_extrinsics(dataset, seq_meta)
        if expected_len != int(raw.shape[0]):
            return "skip", f"length mismatch h5={expected_len}, raw={raw.shape[0]}"

        diff_parts = []
        if "T_w2c" not in f:
            return "skip", "missing T_w2c; cannot validate raw extrinsics"
        existing_t_w2c = np.asarray(f["T_w2c"][...], dtype=np.float32)
        if existing_t_w2c.shape != raw.shape:
            return "skip", f"T_w2c shape {existing_t_w2c.shape} != raw {raw.shape}"

        norm_mean, norm_max = normalized_delta(raw, existing_t_w2c)
        diff_parts.append(f"norm_delta_mean={norm_mean:.6g} max={norm_max:.6g}")
        if norm_max > atol:
            return "skip", f"normalized raw does not match stored T_w2c ({'; '.join(diff_parts)}, atol={atol:g})"

        if "T_w2c_raw" in f:
            existing_raw = np.asarray(f["T_w2c_raw"][...], dtype=np.float32)
            if existing_raw.shape == raw.shape:
                raw_delta = np.abs(existing_raw - raw)
                diff_parts.append(
                    f"T_w2c_raw_delta_mean={float(raw_delta.mean()):.6g} "
                    f"max={float(raw_delta.max()):.6g}"
                )
            else:
                diff_parts.append(f"T_w2c_raw shape {existing_raw.shape} != raw {raw.shape}")
        else:
            diff_parts.append("no T_w2c_raw")

        if commit:
            if "T_w2c_raw" in f:
                del f["T_w2c_raw"]
            f.create_dataset("T_w2c_raw", data=raw, chunks=True)
            f.attrs["has_T_w2c_raw"] = True
            frame_summary = write_metadata(f, frame_ids, timestamp_ns, overwrite=overwrite)
        else:
            frame_start = int(frame_ids[0]) if frame_ids.size else 0
            frame_end = int(frame_ids[-1]) if frame_ids.size else -1
            frame_summary = f"frame_ids={frame_start}..{frame_end}"

        status = "patched" if commit else "dry-run"
        detail = (
            f"seq_idx={seq_idx} sequence_id={seq_meta.get('sequence_id')} "
            f"shape={tuple(raw.shape)} {frame_summary} {'; '.join(diff_parts)}"
        )
        return status, detail


def main() -> None:
    args = parse_args()
    jobs = iter_h5_jobs(args.h5_root, args.split, args.max_files)
    if not jobs:
        raise RuntimeError(f"No .h5 files found under {args.h5_root}")

    datasets: dict[str, HOT3DCLIP] = {}
    counts: dict[str, int] = {}
    for idx, (split, path) in enumerate(jobs, start=1):
        if split not in datasets:
            datasets[split] = build_dataset(split, args.data_root)
            print(f"[patch] loaded HOT3D split={split} clips={len(datasets[split].seq_info)}", flush=True)

        try:
            status, detail = patch_one(
                path,
                dataset=datasets[split],
                commit=args.commit,
                overwrite=args.overwrite,
                atol=args.atol,
            )
        except Exception as exc:
            status, detail = "error", str(exc)
        counts[status] = counts.get(status, 0) + 1
        print(f"[{idx}/{len(jobs)}] [{status}] {path} | {detail}", flush=True)

    print(f"summary: {counts}", flush=True)
    if not args.commit:
        print("Dry run only. Re-run with --commit to write T_w2c_raw.", flush=True)
    if counts.get("error", 0) > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
