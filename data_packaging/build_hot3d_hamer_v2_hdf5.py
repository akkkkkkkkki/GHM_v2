#!/usr/bin/env python3
"""Build a HOT3D HDF5 copy with per-sequence ``f_imgseq`` replacements.

The original HDF5 tree is never modified. Files are copied into a sibling
``.building`` directory, patched one at a time through a temporary file, and
the completed directory is atomically published only after every sequence has
been processed. The feature-validity mask is tightened wherever v2 emits an
all-zero hand slot. A JSONL progress log makes interrupted builds resumable.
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


DEFAULT_V5_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5/hot3d"
)
DEFAULT_HAMER_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/"
    "hot3d_hamer_v2/hamer"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5_hamer_v2/hot3d"
)
PROGRESS_NAME = "_f_imgseq_build_progress.jsonl"
MANIFEST_NAME = "_f_imgseq_manifest.json"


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
    feature_shape: list[int]
    masked_slots: int
    valid_zero_slots: int
    changed_slots: int
    feature_sha256: str
    source_pt_size: int | None
    newly_invalid_slots: int = 0
    note: str = ""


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


def collect_specs(v5_root: Path, hamer_root: Path, splits: list[str]) -> list[SequenceSpec]:
    specs: list[SequenceSpec] = []
    for split in splits:
        split_dir = v5_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing v5 split directory: {split_dir}")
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
                    source_pt=hamer_root / split / "bbx" / f"{sequence_id}.pt",
                )
            )
    return specs


def validate_inventory(specs: list[SequenceSpec], keep_old_ids: set[int]) -> list[str]:
    errors: list[str] = []
    for spec in specs:
        if spec.sequence_id in keep_old_ids:
            continue
        if not spec.source_pt.is_file():
            errors.append(f"{spec.key}: missing {spec.source_pt}")
        elif spec.source_pt.stat().st_size == 0:
            errors.append(f"{spec.key}: empty {spec.source_pt}")
    return errors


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


def feature_digest(features: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(features).view(np.uint8)).hexdigest()


def load_new_features(path: Path) -> np.ndarray:
    try:
        package = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        package = torch.load(path, map_location="cpu")
    if not isinstance(package, dict):
        raise TypeError(f"Expected dict in {path}, got {type(package)!r}")
    features = package.get("f_imgseq")
    if not torch.is_tensor(features):
        raise TypeError(f"Missing tensor f_imgseq in {path}")
    return features.detach().cpu().to(dtype=torch.float32).contiguous().numpy()


def inspect_source_h5(path: Path) -> tuple[int, tuple[int, ...], np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5_file:
        if "f_imgseq" not in h5_file:
            raise KeyError(f"{path} has no root f_imgseq dataset")
        if "mask/has_f_imgseq_mask" not in h5_file:
            raise KeyError(f"{path} has no mask/has_f_imgseq_mask dataset")
        old_features = np.asarray(h5_file["f_imgseq"], dtype=np.float32)
        feature_shape = tuple(int(value) for value in old_features.shape)
        length = int(h5_file.attrs.get("length", feature_shape[0]))
        valid_mask = np.asarray(h5_file["mask/has_f_imgseq_mask"], dtype=bool)
    if feature_shape != (length, 2, 1024):
        raise ValueError(f"{path}: expected {(length, 2, 1024)}, got {feature_shape}")
    if valid_mask.shape != (length, 2):
        raise ValueError(f"{path}: expected mask {(length, 2)}, got {valid_mask.shape}")
    return length, feature_shape, valid_mask, old_features


def verify_finite_features(features: np.ndarray, path: Path) -> None:
    if not np.isfinite(features).all():
        bad_count = int((~np.isfinite(features)).sum())
        raise ValueError(f"{path}: f_imgseq contains {bad_count} non-finite values")


def copy_with_features(
    source: Path,
    output: Path,
    features: np.ndarray,
    valid_mask: np.ndarray,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    try:
        shutil.copy2(source, temporary)
        with h5py.File(temporary, "r+") as h5_file:
            dataset = h5_file["f_imgseq"]
            if tuple(dataset.shape) != tuple(features.shape):
                raise ValueError(
                    f"Copied dataset shape {tuple(dataset.shape)} does not match {tuple(features.shape)}"
                )
            dataset[...] = features
            mask_dataset = h5_file["mask/has_f_imgseq_mask"]
            if tuple(mask_dataset.shape) != tuple(valid_mask.shape):
                raise ValueError(
                    f"Copied mask shape {tuple(mask_dataset.shape)} does not match {tuple(valid_mask.shape)}"
                )
            mask_dataset[...] = valid_mask
            h5_file.flush()
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def verify_output(path: Path, expected_features: np.ndarray, valid_mask: np.ndarray) -> None:
    with h5py.File(path, "r") as h5_file:
        actual = np.asarray(h5_file["f_imgseq"], dtype=np.float32)
        actual_mask = np.asarray(h5_file["mask/has_f_imgseq_mask"], dtype=bool)
    if not np.array_equal(actual_mask, valid_mask):
        raise ValueError(f"{path}: mask changed while copying")
    if not np.array_equal(actual, expected_features):
        raise ValueError(f"{path}: written f_imgseq does not match expected values")


def process_sequence(
    spec: SequenceSpec,
    output_h5: Path,
    *,
    keep_old: bool,
    published_h5: Path | None = None,
) -> SequenceResult:
    length, feature_shape, valid_mask, old_features = inspect_source_h5(spec.source_h5)
    if keep_old:
        features = old_features
        output_mask = valid_mask
        status = "kept_old"
        note = "Explicit exception: retained the v5 f_imgseq feature."
        source_pt_size = spec.source_pt.stat().st_size if spec.source_pt.exists() else None
        newly_invalid_slots = 0
    else:
        features = load_new_features(spec.source_pt)
        if tuple(features.shape) != feature_shape:
            raise ValueError(
                f"{spec.source_pt}: expected f_imgseq {feature_shape}, got {tuple(features.shape)}"
            )
        features = np.array(features, dtype=np.float32, copy=True, order="C")
        verify_finite_features(features, spec.source_pt)
        nonzero_mask = np.abs(features).sum(axis=-1) > 1e-6
        output_mask = valid_mask & nonzero_mask
        newly_invalid_slots = int((valid_mask & ~nonzero_mask).sum())
        features[~output_mask] = 0.0
        status = "replaced"
        note = ""
        source_pt_size = spec.source_pt.stat().st_size

    verify_finite_features(features, spec.source_pt)
    valid_zero_slots = int(((np.abs(features).sum(axis=-1) <= 1e-6) & output_mask).sum())
    if valid_zero_slots:
        raise ValueError(f"{spec.source_pt}: {valid_zero_slots} output-valid slots are all zero")
    changed_slots = int(np.any(old_features != features, axis=-1).sum())
    copy_with_features(spec.source_h5, output_h5, features, output_mask)
    verify_output(output_h5, features, output_mask)

    return SequenceResult(
        key=spec.key,
        split=spec.split,
        sequence_id=spec.sequence_id,
        status=status,
        source_h5=str(spec.source_h5),
        source_pt=str(spec.source_pt),
        output_h5=str(published_h5 or output_h5),
        frames=length,
        feature_shape=list(feature_shape),
        masked_slots=int((~output_mask).sum()),
        valid_zero_slots=valid_zero_slots,
        changed_slots=changed_slots,
        feature_sha256=feature_digest(features),
        source_pt_size=source_pt_size,
        newly_invalid_slots=newly_invalid_slots,
        note=note,
    )


def progress_record_is_usable(result: SequenceResult, output_h5: Path) -> bool:
    if result.status not in {"replaced", "kept_old"} or not output_h5.is_file():
        return False
    try:
        with h5py.File(output_h5, "r") as h5_file:
            features = np.asarray(h5_file["f_imgseq"], dtype=np.float32)
        return list(features.shape) == result.feature_shape and feature_digest(features) == result.feature_sha256
    except Exception:
        return False


def write_manifest(
    path: Path,
    *,
    v5_root: Path,
    hamer_root: Path,
    output_root: Path,
    keep_old_ids: set[int],
    results: list[SequenceResult],
) -> None:
    status_counts = Counter(result.status for result in results)
    split_counts = Counter(result.split for result in results)
    payload: dict[str, Any] = {
        "created_at": utc_now(),
        "source_v5_root": str(v5_root),
        "source_hamer_root": str(hamer_root),
        "output_root": str(output_root),
        "keep_old_sequence_ids": sorted(keep_old_ids),
        "total_files": len(results),
        "status_counts": dict(sorted(status_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "total_frames": sum(result.frames for result in results),
        "total_masked_slots": sum(result.masked_slots for result in results),
        "total_newly_invalid_slots": sum(result.newly_invalid_slots for result in results),
        "total_changed_slots": sum(result.changed_slots for result in results),
        "results": [asdict(result) for result in results],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def build(args: argparse.Namespace) -> None:
    v5_root = args.v5_root.expanduser().resolve()
    hamer_root = args.hamer_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    staging_root = output_root.with_name(output_root.name + ".building")
    keep_old_ids = parse_sequence_ids(args.keep_old_sequence_id)
    specs = collect_specs(v5_root, hamer_root, args.splits)

    unknown_keep_ids = keep_old_ids - {spec.sequence_id for spec in specs}
    if unknown_keep_ids:
        raise ValueError(f"Requested keep-old IDs are not in v5: {sorted(unknown_keep_ids)}")
    inventory_errors = validate_inventory(specs, keep_old_ids)
    split_counts = Counter(spec.split for spec in specs)
    print(
        "INVENTORY "
        f"files={len(specs)} splits={dict(sorted(split_counts.items()))} "
        f"keep_old={sorted(keep_old_ids)} errors={len(inventory_errors)}",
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

    for index, spec in enumerate(specs, start=1):
        output_h5 = staging_root / spec.split / spec.source_h5.name
        previous = completed.get(spec.key)
        if previous is not None and progress_record_is_usable(previous, output_h5):
            results[spec.key] = previous
            print(f"[{index}/{len(specs)}] resume {spec.key} status={previous.status}", flush=True)
            continue

        result = process_sequence(
            spec,
            output_h5,
            keep_old=spec.sequence_id in keep_old_ids,
            published_h5=output_root / spec.split / spec.source_h5.name,
        )
        append_progress(progress_path, result)
        results[spec.key] = result
        print(
            f"[{index}/{len(specs)}] {result.status} {spec.key} "
            f"frames={result.frames} changed_slots={result.changed_slots} "
            f"masked_slots={result.masked_slots}",
            flush=True,
        )

    ordered_results = [results[spec.key] for spec in specs]
    write_manifest(
        staging_root / MANIFEST_NAME,
        v5_root=v5_root,
        hamer_root=hamer_root,
        output_root=output_root,
        keep_old_ids=keep_old_ids,
        results=ordered_results,
    )
    progress_path.unlink(missing_ok=True)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging_root, output_root)
    counts = Counter(result.status for result in ordered_results)
    print(
        f"PUBLISHED output={output_root} files={len(ordered_results)} "
        f"status_counts={dict(sorted(counts.items()))}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-root", type=Path, default=DEFAULT_V5_ROOT)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument(
        "--keep-old-sequence-id",
        action="append",
        default=[],
        metavar="ID",
        help="Retain v5 f_imgseq for this numeric sequence ID; repeat or use comma-separated IDs.",
    )
    parser.add_argument("--apply", action="store_true", help="Build and publish. Default only validates inventory.")
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
