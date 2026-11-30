#!/usr/bin/env python3
"""Build HOT3D v3 HDF5 files with bbox-consistent HaMeR-v2 inputs.

The v2 HDF5 tree supplies all fields, including the HaMeR-v2 ``f_imgseq``.
For every published sequence, ``bbx_xys`` is replaced by the exact raw bbox
stored in ``hot3d_hamer_v2/input/{split}/{sequence_id}.pt``. The source tree is
never modified. A staging directory, atomic per-file writes, and a JSONL
progress log make an interrupted build resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import torch


DEFAULT_V2_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5_hamer_v2/hot3d"
)
DEFAULT_BBOX_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_hamer_v2/input"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5_hamer_v3/hot3d"
)
DEFAULT_EXCLUDED_SEQUENCE_IDS = [1166]
PROGRESS_NAME = "_bbox_build_progress.jsonl"
MANIFEST_NAME = "_bbox_manifest.json"


@dataclass(frozen=True)
class SequenceSpec:
    split: str
    sequence_id: int
    source_h5: Path
    source_pt: Path

    @property
    def key(self) -> str:
        return f"{self.split}/{self.sequence_id}"


@dataclass
class SequenceResult:
    key: str
    split: str
    sequence_id: int
    status: str
    source_h5: str
    source_pt: str
    output_h5: str
    frames: int
    bbox_shape: list[int]
    valid_bbox_slots: int
    feature_valid_slots: int
    changed_bbox_slots: int
    newly_invalid_feature_slots: int
    bbox_sha256: str
    feature_sha256: str
    source_pt_size: int


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_sequence_ids(values: Iterable[str]) -> set[int]:
    result: set[int] = set()
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                result.add(int(item))
    return result


def sequence_id_from_h5(path: Path) -> int:
    stem = path.stem
    if not stem.startswith("seq_"):
        raise ValueError(f"Unexpected HOT3D filename: {path.name}")
    return int(stem.removeprefix("seq_"))


def collect_specs(v2_root: Path, bbox_root: Path, splits: list[str]) -> list[SequenceSpec]:
    specs: list[SequenceSpec] = []
    for split in splits:
        split_dir = v2_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing v2 split directory: {split_dir}")
        h5_files = sorted(split_dir.glob("seq_*.h5"), key=sequence_id_from_h5)
        if not h5_files:
            raise FileNotFoundError(f"No HOT3D HDF5 files found under {split_dir}")
        for h5_path in h5_files:
            sequence_id = sequence_id_from_h5(h5_path)
            specs.append(
                SequenceSpec(
                    split=split,
                    sequence_id=sequence_id,
                    source_h5=h5_path,
                    source_pt=bbox_root / split / f"{sequence_id}.pt",
                )
            )
    return specs


def tensor_digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def load_bbox_package(path: Path, *, sequence_id: int) -> tuple[np.ndarray, int]:
    try:
        package = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        package = torch.load(path, map_location="cpu")
    if not isinstance(package, dict):
        raise TypeError(f"Expected dict in {path}, got {type(package)!r}")

    package_name = package.get("name")
    if package_name is not None and str(package_name) != str(sequence_id):
        raise ValueError(f"{path}: package name {package_name!r} does not match {sequence_id}")
    bbox = package.get("bbx_xys")
    if not torch.is_tensor(bbox):
        raise TypeError(f"Missing tensor bbx_xys in {path}")
    bbox_np = bbox.detach().cpu().to(dtype=torch.float32).contiguous().numpy()
    if bbox_np.ndim != 3 or tuple(bbox_np.shape[1:]) != (2, 3):
        raise ValueError(f"{path}: expected bbx_xys (F, 2, 3), got {bbox_np.shape}")
    if not np.isfinite(bbox_np).all():
        bad_count = int((~np.isfinite(bbox_np)).sum())
        raise ValueError(f"{path}: bbx_xys contains {bad_count} non-finite values")
    if (bbox_np[..., 2] < 0).any():
        bad_count = int((bbox_np[..., 2] < 0).sum())
        raise ValueError(f"{path}: bbx_xys contains {bad_count} negative sizes")

    length = int(package.get("length", bbox_np.shape[0]))
    if length != bbox_np.shape[0]:
        raise ValueError(f"{path}: package length={length}, bbox frames={bbox_np.shape[0]}")
    return bbox_np, length


def inspect_source_h5(
    path: Path,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5_file:
        required = {
            "bbx_xys",
            "f_imgseq",
            "mask/hand_valid_mask",
            "mask/has_f_imgseq_mask",
        }
        missing = sorted(key for key in required if key not in h5_file)
        if missing:
            raise KeyError(f"{path}: missing datasets {missing}")
        old_bbox = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
        features = np.asarray(h5_file["f_imgseq"], dtype=np.float32)
        hand_valid_mask = np.asarray(h5_file["mask/hand_valid_mask"], dtype=bool)
        feature_mask = np.asarray(h5_file["mask/has_f_imgseq_mask"], dtype=bool)
        length = int(h5_file.attrs.get("length", old_bbox.shape[0]))

    if old_bbox.shape != (length, 2, 3):
        raise ValueError(f"{path}: expected bbox {(length, 2, 3)}, got {old_bbox.shape}")
    if features.shape != (length, 2, 1024):
        raise ValueError(f"{path}: expected f_imgseq {(length, 2, 1024)}, got {features.shape}")
    if hand_valid_mask.shape != (length, 2):
        raise ValueError(f"{path}: invalid hand_valid_mask shape {hand_valid_mask.shape}")
    if feature_mask.shape != (length, 2):
        raise ValueError(f"{path}: invalid has_f_imgseq_mask shape {feature_mask.shape}")
    if not np.isfinite(features).all():
        raise ValueError(f"{path}: f_imgseq contains non-finite values")
    return length, old_bbox, features, hand_valid_mask, feature_mask


def validate_inventory(specs: list[SequenceSpec], excluded_ids: set[int]) -> list[str]:
    errors: list[str] = []
    for spec in specs:
        if spec.sequence_id in excluded_ids:
            continue
        if not spec.source_pt.is_file():
            errors.append(f"{spec.key}: missing {spec.source_pt}")
            continue
        if spec.source_pt.stat().st_size == 0:
            errors.append(f"{spec.key}: empty {spec.source_pt}")
            continue
        try:
            bbox, package_length = load_bbox_package(
                spec.source_pt,
                sequence_id=spec.sequence_id,
            )
            with h5py.File(spec.source_h5, "r") as h5_file:
                h5_length = int(h5_file.attrs.get("length", h5_file["bbx_xys"].shape[0]))
            if bbox.shape != (h5_length, 2, 3) or package_length != h5_length:
                errors.append(
                    f"{spec.key}: bbox/package length does not match H5 length {h5_length}"
                )
        except Exception as exc:
            errors.append(f"{spec.key}: {exc}")
    return errors


def replace_or_create_mask(h5_file: h5py.File, name: str, values: np.ndarray) -> None:
    mask_group = h5_file.require_group("mask")
    if name in mask_group:
        dataset = mask_group[name]
        if tuple(dataset.shape) != tuple(values.shape):
            raise ValueError(
                f"mask/{name} shape {tuple(dataset.shape)} does not match {tuple(values.shape)}"
            )
        dataset[...] = values
    else:
        mask_group.create_dataset(name, data=values, dtype=np.bool_)


def copy_with_bbox(
    source: Path,
    output: Path,
    *,
    bbox: np.ndarray,
    bbox_mask: np.ndarray,
    features: np.ndarray,
    feature_mask: np.ndarray,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    try:
        shutil.copy2(source, temporary)
        with h5py.File(temporary, "r+") as h5_file:
            bbox_dataset = h5_file["bbx_xys"]
            if tuple(bbox_dataset.shape) != tuple(bbox.shape):
                raise ValueError(
                    f"Copied bbox shape {tuple(bbox_dataset.shape)} does not match {tuple(bbox.shape)}"
                )
            bbox_dataset[...] = bbox
            feature_dataset = h5_file["f_imgseq"]
            if tuple(feature_dataset.shape) != tuple(features.shape):
                raise ValueError(
                    f"Copied feature shape {tuple(feature_dataset.shape)} does not match "
                    f"{tuple(features.shape)}"
                )
            feature_dataset[...] = features
            replace_or_create_mask(h5_file, "has_bbx_mask", bbox_mask)
            replace_or_create_mask(h5_file, "has_f_imgseq_mask", feature_mask)
            h5_file.flush()
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def verify_output(
    path: Path,
    *,
    bbox: np.ndarray,
    bbox_mask: np.ndarray,
    features: np.ndarray,
    feature_mask: np.ndarray,
) -> None:
    with h5py.File(path, "r") as h5_file:
        actual_bbox = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
        actual_bbox_mask = np.asarray(h5_file["mask/has_bbx_mask"], dtype=bool)
        actual_features = np.asarray(h5_file["f_imgseq"], dtype=np.float32)
        actual_feature_mask = np.asarray(h5_file["mask/has_f_imgseq_mask"], dtype=bool)
    if not np.array_equal(actual_bbox, bbox):
        raise ValueError(f"{path}: written bbx_xys does not match source PT")
    if not np.array_equal(actual_bbox_mask, bbox_mask):
        raise ValueError(f"{path}: written has_bbx_mask does not match bbox validity")
    if not np.array_equal(actual_features, features):
        raise ValueError(f"{path}: written f_imgseq does not match expected features")
    if not np.array_equal(actual_feature_mask, feature_mask):
        raise ValueError(f"{path}: written has_f_imgseq_mask does not match expected mask")


def process_sequence(
    spec: SequenceSpec,
    output_h5: Path,
    *,
    published_h5: Path | None = None,
) -> SequenceResult:
    length, old_bbox, features, hand_valid_mask, old_feature_mask = inspect_source_h5(
        spec.source_h5
    )
    bbox, package_length = load_bbox_package(spec.source_pt, sequence_id=spec.sequence_id)
    if package_length != length or bbox.shape != old_bbox.shape:
        raise ValueError(
            f"{spec.source_pt}: expected bbox {old_bbox.shape}, got {bbox.shape}, "
            f"package length={package_length}"
        )

    bbox_mask = np.isfinite(bbox).all(axis=-1) & (bbox[..., 2] > 0)
    feature_nonzero_mask = np.isfinite(features).all(axis=-1) & (
        np.abs(features).sum(axis=-1) > 1e-6
    )
    feature_mask = old_feature_mask & bbox_mask & hand_valid_mask & feature_nonzero_mask
    newly_invalid_feature_slots = int((old_feature_mask & ~feature_mask).sum())
    output_features = np.array(features, dtype=np.float32, copy=True, order="C")
    output_features[~feature_mask] = 0.0

    copy_with_bbox(
        spec.source_h5,
        output_h5,
        bbox=bbox,
        bbox_mask=bbox_mask,
        features=output_features,
        feature_mask=feature_mask,
    )
    verify_output(
        output_h5,
        bbox=bbox,
        bbox_mask=bbox_mask,
        features=output_features,
        feature_mask=feature_mask,
    )

    return SequenceResult(
        key=spec.key,
        split=spec.split,
        sequence_id=spec.sequence_id,
        status="patched",
        source_h5=str(spec.source_h5),
        source_pt=str(spec.source_pt),
        output_h5=str(published_h5 or output_h5),
        frames=length,
        bbox_shape=list(bbox.shape),
        valid_bbox_slots=int(bbox_mask.sum()),
        feature_valid_slots=int(feature_mask.sum()),
        changed_bbox_slots=int(np.any(old_bbox != bbox, axis=-1).sum()),
        newly_invalid_feature_slots=newly_invalid_feature_slots,
        bbox_sha256=tensor_digest(bbox),
        feature_sha256=tensor_digest(output_features),
        source_pt_size=spec.source_pt.stat().st_size,
    )


def load_progress(path: Path) -> dict[str, SequenceResult]:
    completed: dict[str, SequenceResult] = {}
    if not path.exists():
        return completed
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            result = SequenceResult(**json.loads(line))
        except Exception as exc:
            raise ValueError(f"Invalid progress record {path}:{line_number}: {exc}") from exc
        completed[result.key] = result
    return completed


def append_progress(path: Path, result: SequenceResult) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(asdict(result), ensure_ascii=False, sort_keys=True) + "\n")
        file.flush()
        os.fsync(file.fileno())


def progress_record_is_usable(result: SequenceResult, output_h5: Path) -> bool:
    if result.status != "patched" or not output_h5.is_file():
        return False
    try:
        with h5py.File(output_h5, "r") as h5_file:
            bbox = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
            features = np.asarray(h5_file["f_imgseq"], dtype=np.float32)
        return (
            list(bbox.shape) == result.bbox_shape
            and tensor_digest(bbox) == result.bbox_sha256
            and tensor_digest(features) == result.feature_sha256
        )
    except Exception:
        return False


def write_manifest(
    path: Path,
    *,
    v2_root: Path,
    bbox_root: Path,
    output_root: Path,
    excluded_ids: set[int],
    source_file_count: int,
    results: list[SequenceResult],
) -> None:
    payload: dict[str, Any] = {
        "created_at": utc_now(),
        "source_v2_root": str(v2_root),
        "source_bbox_root": str(bbox_root),
        "output_root": str(output_root),
        "excluded_sequence_ids": sorted(excluded_ids),
        "source_file_count": source_file_count,
        "published_file_count": len(results),
        "status_counts": dict(sorted(Counter(row.status for row in results).items())),
        "split_counts": dict(sorted(Counter(row.split for row in results).items())),
        "total_frames": sum(row.frames for row in results),
        "total_valid_bbox_slots": sum(row.valid_bbox_slots for row in results),
        "total_feature_valid_slots": sum(row.feature_valid_slots for row in results),
        "total_changed_bbox_slots": sum(row.changed_bbox_slots for row in results),
        "total_newly_invalid_feature_slots": sum(
            row.newly_invalid_feature_slots for row in results
        ),
        "results": [asdict(row) for row in results],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def build(args: argparse.Namespace) -> None:
    v2_root = args.v2_root.expanduser().resolve()
    bbox_root = args.bbox_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    staging_root = output_root.with_name(output_root.name + ".building")
    excluded_ids = parse_sequence_ids(args.exclude_sequence_id)
    specs = collect_specs(v2_root, bbox_root, args.splits)

    inventory_ids = {spec.sequence_id for spec in specs}
    unknown_excluded_ids = excluded_ids - inventory_ids
    if unknown_excluded_ids:
        raise ValueError(f"Excluded IDs are not in v2: {sorted(unknown_excluded_ids)}")
    inventory_errors = validate_inventory(specs, excluded_ids)
    included_specs = [spec for spec in specs if spec.sequence_id not in excluded_ids]
    print(
        "INVENTORY "
        f"source_files={len(specs)} publish_files={len(included_specs)} "
        f"splits={dict(sorted(Counter(spec.split for spec in included_specs).items()))} "
        f"excluded={sorted(excluded_ids)} errors={len(inventory_errors)}",
        flush=True,
    )
    for error in inventory_errors[:20]:
        print(f"ERROR {error}", flush=True)
    if inventory_errors:
        raise RuntimeError(f"Inventory validation failed with {len(inventory_errors)} error(s)")
    if not args.apply:
        print("DRY_RUN complete; no files were written. Pass --apply to build.", flush=True)
        return

    if output_root.exists():
        raise FileExistsError(f"Refusing to replace published output: {output_root}")
    staging_root.mkdir(parents=True, exist_ok=True)
    progress_path = staging_root / PROGRESS_NAME
    completed = load_progress(progress_path)
    results: dict[str, SequenceResult] = {}

    for index, spec in enumerate(included_specs, start=1):
        output_h5 = staging_root / spec.split / spec.source_h5.name
        previous = completed.get(spec.key)
        if previous is not None and progress_record_is_usable(previous, output_h5):
            results[spec.key] = previous
            print(
                f"[{index}/{len(included_specs)}] resume {spec.key} status={previous.status}",
                flush=True,
            )
            continue

        result = process_sequence(
            spec,
            output_h5,
            published_h5=output_root / spec.split / spec.source_h5.name,
        )
        append_progress(progress_path, result)
        results[spec.key] = result
        print(
            f"[{index}/{len(included_specs)}] patched {spec.key} "
            f"changed_bbox_slots={result.changed_bbox_slots} "
            f"valid_bbox_slots={result.valid_bbox_slots} "
            f"feature_valid_slots={result.feature_valid_slots}",
            flush=True,
        )

    ordered_results = [results[spec.key] for spec in included_specs]
    write_manifest(
        staging_root / MANIFEST_NAME,
        v2_root=v2_root,
        bbox_root=bbox_root,
        output_root=output_root,
        excluded_ids=excluded_ids,
        source_file_count=len(specs),
        results=ordered_results,
    )
    progress_path.unlink(missing_ok=True)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging_root, output_root)
    print(
        f"PUBLISHED output={output_root} files={len(ordered_results)} "
        f"splits={dict(sorted(Counter(row.split for row in ordered_results).items()))}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-root", type=Path, default=DEFAULT_V2_ROOT)
    parser.add_argument("--bbox-root", type=Path, default=DEFAULT_BBOX_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument(
        "--exclude-sequence-id",
        action="append",
        default=[str(value) for value in DEFAULT_EXCLUDED_SEQUENCE_IDS],
        metavar="ID",
        help="Exclude this sequence ID; repeat or use comma-separated IDs. Default: 1166.",
    )
    parser.add_argument("--apply", action="store_true", help="Build and publish; default is dry-run.")
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
