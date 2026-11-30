"""Patch HDF5 packages with raw camera extrinsics from sidecar NPZ files.

The sidecar root is expected to contain directories named
``{dataset}_{split}``, each with ``seq_N.npz`` files.  Each sidecar file must
contain ``T_w2c_raw`` plus frame metadata.  Before writing, this script checks
that ``normalize_T_w2c(T_w2c_raw)`` reproduces the existing HDF5 ``T_w2c``.

Example dry run:
    python script/patch_sidecar_t_w2c_raw.py \
        --dataset oakink2clip \
        --split train \
        --max-files 20
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.utils import normalize_T_w2c  # noqa: E402


DEFAULT_SIDECAR_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/extrinsics_sidecar")
DEFAULT_H5_ROOT = Path(
    "/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble_hdf5_uncompressed_textmix"
)
DATASETS = ("hoi4d", "taco", "oakink1", "oakink2clip")
SPLITS = ("train", "test", "val")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patch existing HDF5 packages with sidecar T_w2c_raw extrinsics.",
    )
    parser.add_argument("--sidecar-root", type=Path, default=DEFAULT_SIDECAR_ROOT)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--dataset", choices=DATASETS, default=None)
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--commit", action="store_true", help="Write T_w2c_raw. Default is dry-run.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing T_w2c_raw dataset.")
    parser.add_argument("--max-files", type=int, default=None, help="Limit files per dataset/split pair.")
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


def scalar(value: Any) -> Any:
    arr = np.asarray(value)
    if arr.shape == ():
        return arr.item()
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


def parse_sidecar_dir_name(name: str) -> tuple[str, str] | None:
    for dataset in DATASETS:
        prefix = f"{dataset}_"
        if name.startswith(prefix):
            split = name[len(prefix) :]
            if split in SPLITS:
                return dataset, split
    return None


def discover_pairs(sidecar_root: Path, dataset: str | None, split: str | None) -> list[tuple[str, str]]:
    if dataset is not None and split is not None:
        return [(dataset, split)]

    pairs = []
    for path in sorted(sidecar_root.expanduser().iterdir()):
        if not path.is_dir():
            continue
        parsed = parse_sidecar_dir_name(path.name)
        if parsed is None:
            continue
        found_dataset, found_split = parsed
        if dataset is not None and found_dataset != dataset:
            continue
        if split is not None and found_split != split:
            continue
        pairs.append((found_dataset, found_split))
    return pairs


def load_sidecar(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as npz:
        data = {key: npz[key] for key in npz.files}
    required = {"T_w2c_raw", "raw_frame_ids", "dataset_idxs", "length", "dataset", "split", "seq_idx"}
    missing = sorted(required - data.keys())
    if missing:
        raise KeyError(f"sidecar missing keys: {missing}")
    return data


def read_meta_json(sidecar: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if "meta_json" not in sidecar:
        return "", {}
    text = str(scalar(sidecar["meta_json"]))
    try:
        return text, json.loads(text)
    except json.JSONDecodeError:
        return text, {}


def normalized_delta(raw: np.ndarray, existing_t_w2c: np.ndarray) -> tuple[float, float]:
    normed = normalize_T_w2c(torch.as_tensor(raw, dtype=torch.float32))
    delta = np.abs(normed.detach().cpu().numpy().astype(np.float32) - existing_t_w2c.astype(np.float32))
    return float(delta.mean()), float(delta.max())


def comparable(value: Any) -> Any:
    value = decode_attr(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def validate_package_meta(h5_meta: dict[str, Any], meta_json: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    package_meta = meta_json.get("package_meta")
    if not isinstance(package_meta, dict):
        return errors

    for key in ("dataset_id", "seq_idx", "seq_id", "handside", "is_ego", "length", "seq_token"):
        if key not in h5_meta or key not in package_meta:
            continue
        h5_value = comparable(h5_meta[key])
        package_value = comparable(package_meta[key])
        if h5_value != package_value:
            errors.append(f"meta.{key} mismatch h5={h5_value!r} sidecar={package_value!r}")
    return errors


def validate_sidecar_and_h5(
    h5_path: Path,
    h5_file: Any,
    sidecar_path: Path,
    sidecar: dict[str, Any],
    dataset: str,
    split: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, list[str]]:
    errors: list[str] = []
    raw = np.asarray(sidecar["T_w2c_raw"], dtype=np.float32)
    frame_ids = np.asarray(sidecar["raw_frame_ids"], dtype=np.int64)
    dataset_idxs = np.asarray(sidecar["dataset_idxs"], dtype=np.int64)
    meta_json_text, meta_json = read_meta_json(sidecar)

    side_dataset = str(scalar(sidecar["dataset"]))
    side_split = str(scalar(sidecar["split"]))
    side_seq_idx = int(scalar(sidecar["seq_idx"]))
    side_length = int(scalar(sidecar["length"]))
    file_seq_idx = parse_seq_idx(h5_path)
    h5_meta = read_meta_attrs(h5_file)
    h5_length = int(h5_file.attrs.get("length", h5_meta.get("length", 0)))

    if side_dataset != dataset:
        errors.append(f"sidecar dataset={side_dataset!r} != expected {dataset!r}")
    if side_split != split:
        errors.append(f"sidecar split={side_split!r} != expected {split!r}")
    if file_seq_idx is None:
        errors.append(f"cannot parse seq idx from h5 filename: {h5_path.name}")
    elif side_seq_idx != file_seq_idx:
        errors.append(f"seq_idx mismatch filename={file_seq_idx} sidecar={side_seq_idx}")
    if sidecar_path.stem != h5_path.stem:
        errors.append(f"filename mismatch h5={h5_path.name} sidecar={sidecar_path.name}")
    if side_length != h5_length:
        errors.append(f"length mismatch h5={h5_length} sidecar={side_length}")
    if raw.shape != (side_length, 4, 4):
        errors.append(f"T_w2c_raw shape {raw.shape} != ({side_length}, 4, 4)")
    if frame_ids.shape != (side_length,):
        errors.append(f"raw_frame_ids shape {frame_ids.shape} != ({side_length},)")
    if dataset_idxs.shape != (side_length,):
        errors.append(f"dataset_idxs shape {dataset_idxs.shape} != ({side_length},)")

    h5_dataset = h5_meta.get("dataset_id")
    if h5_dataset not in (None, "") and str(h5_dataset) != dataset:
        errors.append(f"h5 dataset_id={h5_dataset!r} != expected {dataset!r}")

    h5_seq_value = h5_meta.get("seq_idx", h5_meta.get("seq_id"))
    if h5_seq_value not in (None, "") and int(h5_seq_value) != side_seq_idx:
        errors.append(f"h5 seq id={h5_seq_value} != sidecar seq_idx={side_seq_idx}")

    errors.extend(validate_package_meta(h5_meta, meta_json))
    return raw, frame_ids, dataset_idxs, meta_json_text, errors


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
    dataset_idxs: np.ndarray,
    meta_json_text: str,
    *,
    overwrite: bool,
) -> str:
    meta_group = h5_file.require_group("meta")
    statuses = [
        write_vector_dataset(meta_group, "raw_frame_ids", frame_ids, overwrite=overwrite),
        write_vector_dataset(meta_group, "raw_dataset_idxs", dataset_idxs, overwrite=overwrite),
    ]

    frame_start = int(frame_ids[0]) if frame_ids.size else 0
    frame_end = int(frame_ids[-1]) if frame_ids.size else -1
    meta_group.attrs["raw_frame_start"] = frame_start
    meta_group.attrs["raw_frame_end"] = frame_end
    meta_group.attrs["raw_frame_count"] = int(frame_ids.size)
    if meta_json_text:
        meta_group.attrs["extrinsics_sidecar_meta_json"] = meta_json_text
    h5_file.attrs["has_raw_frame_ids"] = True
    return f"frame_ids={frame_start}..{frame_end} {'; '.join(statuses)}"


def patch_one(
    h5_path: Path,
    sidecar_path: Path,
    *,
    dataset: str,
    split: str,
    commit: bool,
    overwrite: bool,
    atol: float,
) -> tuple[str, str]:
    import h5py

    if not sidecar_path.exists():
        return "skip", f"missing sidecar: {sidecar_path}"

    sidecar = load_sidecar(sidecar_path)
    mode = "r+" if commit else "r"
    with h5py.File(h5_path, mode) as f:
        if "T_w2c_raw" in f and not overwrite:
            return "skip", "T_w2c_raw already exists"

        raw, frame_ids, dataset_idxs, meta_json_text, errors = validate_sidecar_and_h5(
            h5_path,
            f,
            sidecar_path,
            sidecar,
            dataset,
            split,
        )
        if errors:
            return "skip", "; ".join(errors)

        if "T_w2c" not in f:
            return "skip", "missing T_w2c; cannot validate raw extrinsics"
        existing_t_w2c = np.asarray(f["T_w2c"][...], dtype=np.float32)
        if existing_t_w2c.shape != raw.shape:
            return "skip", f"T_w2c shape {existing_t_w2c.shape} != raw {raw.shape}"

        if commit:
            diff_parts = ["norm_delta_skipped_on_commit"]
        else:
            norm_mean, norm_max = normalized_delta(raw, existing_t_w2c)
            diff_parts = [f"norm_delta_mean={norm_mean:.6g} max={norm_max:.6g}"]
            if norm_max > atol:
                return "skip", f"normalized raw does not match stored T_w2c ({'; '.join(diff_parts)}, atol={atol:g})"

        raw_status = "T_w2c_raw_missing"
        if "T_w2c_raw" in f:
            existing_raw = np.asarray(f["T_w2c_raw"][...], dtype=np.float32)
            if existing_raw.shape == raw.shape:
                raw_delta = np.abs(existing_raw - raw)
                raw_status = (
                    f"T_w2c_raw_exists delta_mean={float(raw_delta.mean()):.6g} "
                    f"max={float(raw_delta.max()):.6g}"
                )
            else:
                raw_status = f"T_w2c_raw_exists shape {existing_raw.shape} != raw {raw.shape}"
        diff_parts.append(raw_status)

        if commit:
            if "T_w2c_raw" in f:
                del f["T_w2c_raw"]
            f.create_dataset("T_w2c_raw", data=raw, chunks=True)
            f.attrs["has_T_w2c_raw"] = True
            frame_summary = write_metadata(f, frame_ids, dataset_idxs, meta_json_text, overwrite=overwrite)
            diff_parts.append("T_w2c_raw_written")
        else:
            frame_start = int(frame_ids[0]) if frame_ids.size else 0
            frame_end = int(frame_ids[-1]) if frame_ids.size else -1
            frame_summary = f"frame_ids={frame_start}..{frame_end}"

        status = "patched" if commit else "dry-run"
        detail = f"{dataset}/{split} {h5_path.name} shape={tuple(raw.shape)} {frame_summary} {'; '.join(diff_parts)}"
        return status, detail


def iter_h5_files(h5_root: Path, dataset: str, split: str, max_files: int | None) -> list[Path]:
    h5_dir = h5_root.expanduser() / dataset / split
    files = sorted(h5_dir.glob("*.h5"))
    if max_files is not None:
        files = files[: max(0, int(max_files))]
    return files


def progress_text(idx: int, total: int, start_time: float) -> str:
    elapsed = max(0.0, time.time() - start_time)
    percent = 100.0 * idx / total if total else 100.0
    rate = idx / elapsed if elapsed > 0 else 0.0
    if rate > 0 and idx < total:
        eta = (total - idx) / rate
        eta_text = f"eta={eta:.1f}s"
    else:
        eta_text = "eta=0.0s"
    return f"{idx}/{total} {percent:.1f}% elapsed={elapsed:.1f}s {eta_text}"


def main() -> None:
    args = parse_args()
    sidecar_root = args.sidecar_root.expanduser()
    h5_root = args.h5_root.expanduser()
    pairs = discover_pairs(sidecar_root, args.dataset, args.split)
    if not pairs:
        raise RuntimeError(f"No sidecar dataset/split directories found under {sidecar_root}")

    total_counts: dict[str, int] = {}
    for dataset, split in pairs:
        files = iter_h5_files(h5_root, dataset, split, args.max_files)
        sidecar_dir = sidecar_root / f"{dataset}_{split}"
        if not files:
            print(f"[patch] skip {dataset}/{split}: no .h5 files under {h5_root / dataset / split}", flush=True)
            continue

        print(
            f"[patch] {dataset}/{split}: h5_files={len(files)} sidecar_dir={sidecar_dir}",
            flush=True,
        )
        counts: dict[str, int] = {}
        split_start = time.time()
        for idx, h5_path in enumerate(files, start=1):
            sidecar_path = sidecar_dir / f"{h5_path.stem}.npz"
            try:
                status, detail = patch_one(
                    h5_path,
                    sidecar_path,
                    dataset=dataset,
                    split=split,
                    commit=args.commit,
                    overwrite=args.overwrite,
                    atol=args.atol,
                )
            except Exception as exc:
                status, detail = "error", str(exc)
            counts[status] = counts.get(status, 0) + 1
            total_counts[status] = total_counts.get(status, 0) + 1
            print(f"[{progress_text(idx, len(files), split_start)}] [{status}] {h5_path} | {detail}", flush=True)

        print(f"[patch] {dataset}/{split} summary: {counts}", flush=True)

    print(f"summary: {total_counts}", flush=True)
    if not args.commit:
        print("Dry run only. Re-run with --commit to write T_w2c_raw.", flush=True)
    if total_counts.get("error", 0) > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
