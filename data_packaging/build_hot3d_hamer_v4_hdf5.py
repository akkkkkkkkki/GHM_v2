#!/usr/bin/env python3
"""Build HOT3D v4 HDF5 files with GT-tight * 1.5 model bboxes.

The v3 HDF5 tree remains the source of every field, including the cached
HaMeR-v2 ``f_imgseq`` features and their validity mask.  Only ``bbx_xys`` and
``mask/has_bbx_mask`` are replaced, using the bbox stored in the original v5
HOT3D package.  Those v5 boxes are validated against the saved 21 GT joints
before publication and must have a square side equal to GT-tight * 1.5.

The source trees are never modified.  A staging directory, atomic per-file
writes, and a JSONL progress log make an interrupted build resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_V3_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5_hamer_v3/hot3d"
)
DEFAULT_GT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5/hot3d"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5_hamer_v4/hot3d"
)
PROGRESS_NAME = "_bbox_build_progress.jsonl"
MANIFEST_NAME = "_bbox_manifest.json"
BBOX_DEFINITION = "GT MANO-21 tight square * 1.5"


@dataclass(frozen=True)
class SequenceSpec:
    split: str
    sequence_id: int
    source_v3: Path
    source_gt: Path

    @property
    def key(self) -> str:
        return f"{self.split}/{self.sequence_id}"


@dataclass
class SequenceResult:
    key: str
    split: str
    sequence_id: int
    status: str
    source_v3: str
    source_gt: str
    output_h5: str
    frames: int
    bbox_shape: list[int]
    valid_bbox_slots: int
    feature_valid_slots: int
    changed_bbox_slots: int
    newly_valid_bbox_slots: int
    newly_invalid_bbox_slots: int
    bbox_sha256: str
    feature_sha256: str
    feature_mask_sha256: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sequence_id_from_h5(path: Path) -> int:
    stem = path.stem
    if not stem.startswith("seq_"):
        raise ValueError(f"Unexpected HOT3D filename: {path.name}")
    return int(stem.removeprefix("seq_"))


def tensor_digest(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def collect_specs(v3_root: Path, gt_root: Path, splits: list[str]) -> list[SequenceSpec]:
    specs: list[SequenceSpec] = []
    for split in splits:
        v3_split = v3_root / split
        gt_split = gt_root / split
        if not v3_split.is_dir():
            raise FileNotFoundError(f"Missing v3 split directory: {v3_split}")
        if not gt_split.is_dir():
            raise FileNotFoundError(f"Missing GT split directory: {gt_split}")
        v3_files = sorted(v3_split.glob("seq_*.h5"), key=sequence_id_from_h5)
        if not v3_files:
            raise FileNotFoundError(f"No HOT3D v3 HDF5 files found under {v3_split}")
        for v3_path in v3_files:
            sequence_id = sequence_id_from_h5(v3_path)
            specs.append(
                SequenceSpec(
                    split=split,
                    sequence_id=sequence_id,
                    source_v3=v3_path,
                    source_gt=gt_split / v3_path.name,
                )
            )
    return specs


def validate_gt_tight_15(
    bbox: np.ndarray,
    kp2d: np.ndarray,
    *,
    path: Path,
) -> int:
    """Require every positive source bbox to have side GT-tight * 1.5."""
    finite_bbox = np.isfinite(bbox).all(axis=-1)
    positive = finite_bbox & (bbox[..., 2] > 0)
    finite_kp = np.isfinite(kp2d).all(axis=(-1, -2))
    span = kp2d.max(axis=-2) - kp2d.min(axis=-2)
    tight_side = np.maximum(span[..., 0], span[..., 1])
    check_mask = positive & finite_kp & (tight_side > 0)

    unchecked = positive & ~check_mask
    if unchecked.any():
        raise ValueError(
            f"{path}: {int(unchecked.sum())} positive bboxes have invalid GT joints"
        )
    if not check_mask.any():
        raise ValueError(f"{path}: no positive GT bbox slots")

    expected = tight_side[check_mask] * 1.5
    actual = bbox[..., 2][check_mask]
    if not np.allclose(actual, expected, rtol=1e-5, atol=1e-3):
        error = np.abs(actual - expected)
        ratio = actual / expected
        raise ValueError(
            f"{path}: bbox is not GT-tight * 1.5; "
            f"max_abs_error={float(error.max()):.6g}, "
            f"ratio_range=({float(ratio.min()):.6g}, {float(ratio.max()):.6g})"
        )
    return int(check_mask.sum())


def inspect_v3(
    path: Path,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5_file:
        required = {
            "bbx_xys",
            "f_imgseq",
            "mask/has_bbx_mask",
            "mask/has_f_imgseq_mask",
        }
        missing = sorted(name for name in required if name not in h5_file)
        if missing:
            raise KeyError(f"{path}: missing datasets {missing}")
        old_bbox = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
        old_bbox_mask = np.asarray(h5_file["mask/has_bbx_mask"], dtype=bool)
        features = np.asarray(h5_file["f_imgseq"], dtype=np.float32)
        feature_mask = np.asarray(h5_file["mask/has_f_imgseq_mask"], dtype=bool)
        length = int(h5_file.attrs.get("length", old_bbox.shape[0]))

    expected_bbox_shape = (length, 2, 3)
    expected_mask_shape = (length, 2)
    if old_bbox.shape != expected_bbox_shape:
        raise ValueError(f"{path}: expected bbox {expected_bbox_shape}, got {old_bbox.shape}")
    if old_bbox_mask.shape != expected_mask_shape:
        raise ValueError(
            f"{path}: expected has_bbx_mask {expected_mask_shape}, got {old_bbox_mask.shape}"
        )
    if features.shape != (length, 2, 1024):
        raise ValueError(
            f"{path}: expected f_imgseq {(length, 2, 1024)}, got {features.shape}"
        )
    if feature_mask.shape != expected_mask_shape:
        raise ValueError(
            f"{path}: expected has_f_imgseq_mask {expected_mask_shape}, "
            f"got {feature_mask.shape}"
        )
    if not np.isfinite(features).all():
        raise ValueError(f"{path}: f_imgseq contains non-finite values")
    return length, old_bbox, old_bbox_mask, features, feature_mask


def load_gt_bbox(path: Path, *, expected_length: int) -> np.ndarray:
    with h5py.File(path, "r") as h5_file:
        if "bbx_xys" not in h5_file or "kp2d" not in h5_file:
            raise KeyError(f"{path}: GT source requires bbx_xys and kp2d")
        bbox = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
        kp2d = np.asarray(h5_file["kp2d"], dtype=np.float32)
        length = int(h5_file.attrs.get("length", bbox.shape[0]))

    if length != expected_length or bbox.shape != (expected_length, 2, 3):
        raise ValueError(
            f"{path}: expected bbox {(expected_length, 2, 3)}, got {bbox.shape}, "
            f"length={length}"
        )
    if kp2d.shape != (expected_length, 2, 21, 2):
        raise ValueError(
            f"{path}: expected kp2d {(expected_length, 2, 21, 2)}, got {kp2d.shape}"
        )
    if not np.isfinite(bbox).all():
        raise ValueError(f"{path}: bbx_xys contains non-finite values")
    if (bbox[..., 2] < 0).any():
        raise ValueError(f"{path}: bbx_xys contains negative sizes")
    validate_gt_tight_15(bbox, kp2d, path=path)
    return bbox


def validate_inventory(specs: list[SequenceSpec]) -> list[str]:
    errors: list[str] = []
    for spec in specs:
        if not spec.source_gt.is_file():
            errors.append(f"{spec.key}: missing {spec.source_gt}")
            continue
        try:
            with h5py.File(spec.source_v3, "r") as v3_file:
                v3_shape = tuple(v3_file["bbx_xys"].shape)
            with h5py.File(spec.source_gt, "r") as gt_file:
                gt_shape = tuple(gt_file["bbx_xys"].shape)
            if v3_shape != gt_shape:
                errors.append(
                    f"{spec.key}: v3 bbox shape {v3_shape} != GT bbox shape {gt_shape}"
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
                    f"Copied bbox shape {tuple(bbox_dataset.shape)} does not match "
                    f"{tuple(bbox.shape)}"
                )
            bbox_dataset[...] = bbox
            replace_or_create_mask(h5_file, "has_bbx_mask", bbox_mask)
            h5_file.attrs["hot3d_hamer_variant"] = "v4"
            h5_file.attrs["bbox_definition"] = BBOX_DEFINITION
            h5_file.attrs["f_imgseq_source_variant"] = "v3"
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
    feature_sha256: str,
    feature_mask_sha256: str,
) -> None:
    with h5py.File(path, "r") as h5_file:
        actual_bbox = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
        actual_bbox_mask = np.asarray(h5_file["mask/has_bbx_mask"], dtype=bool)
        actual_features = np.asarray(h5_file["f_imgseq"], dtype=np.float32)
        actual_feature_mask = np.asarray(h5_file["mask/has_f_imgseq_mask"], dtype=bool)
    if not np.array_equal(actual_bbox, bbox):
        raise ValueError(f"{path}: written bbx_xys does not match GT source")
    if not np.array_equal(actual_bbox_mask, bbox_mask):
        raise ValueError(f"{path}: written has_bbx_mask does not match bbox validity")
    if tensor_digest(actual_features) != feature_sha256:
        raise ValueError(f"{path}: f_imgseq changed while building v4")
    if tensor_digest(actual_feature_mask) != feature_mask_sha256:
        raise ValueError(f"{path}: has_f_imgseq_mask changed while building v4")


def process_sequence(
    spec: SequenceSpec,
    output_h5: Path,
    *,
    published_h5: Path | None = None,
) -> SequenceResult:
    length, old_bbox, old_bbox_mask, features, feature_mask = inspect_v3(spec.source_v3)
    bbox = load_gt_bbox(spec.source_gt, expected_length=length)
    bbox_mask = np.isfinite(bbox).all(axis=-1) & (bbox[..., 2] > 0)
    incompatible_feature_slots = feature_mask & ~bbox_mask
    if incompatible_feature_slots.any():
        raise ValueError(
            f"{spec.key}: {int(incompatible_feature_slots.sum())} cached feature slots "
            "lack a valid v4 bbox"
        )

    feature_sha256 = tensor_digest(features)
    feature_mask_sha256 = tensor_digest(feature_mask)
    copy_with_bbox(
        spec.source_v3,
        output_h5,
        bbox=bbox,
        bbox_mask=bbox_mask,
    )
    verify_output(
        output_h5,
        bbox=bbox,
        bbox_mask=bbox_mask,
        feature_sha256=feature_sha256,
        feature_mask_sha256=feature_mask_sha256,
    )

    return SequenceResult(
        key=spec.key,
        split=spec.split,
        sequence_id=spec.sequence_id,
        status="patched",
        source_v3=str(spec.source_v3),
        source_gt=str(spec.source_gt),
        output_h5=str(published_h5 or output_h5),
        frames=length,
        bbox_shape=list(bbox.shape),
        valid_bbox_slots=int(bbox_mask.sum()),
        feature_valid_slots=int(feature_mask.sum()),
        changed_bbox_slots=int(np.any(old_bbox != bbox, axis=-1).sum()),
        newly_valid_bbox_slots=int((bbox_mask & ~old_bbox_mask).sum()),
        newly_invalid_bbox_slots=int((old_bbox_mask & ~bbox_mask).sum()),
        bbox_sha256=tensor_digest(bbox),
        feature_sha256=feature_sha256,
        feature_mask_sha256=feature_mask_sha256,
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
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(asdict(result), ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def progress_record_is_usable(result: SequenceResult, output_h5: Path) -> bool:
    if result.status != "patched" or not output_h5.is_file():
        return False
    try:
        with h5py.File(output_h5, "r") as h5_file:
            bbox = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
            features = np.asarray(h5_file["f_imgseq"], dtype=np.float32)
            feature_mask = np.asarray(h5_file["mask/has_f_imgseq_mask"], dtype=bool)
        return (
            list(bbox.shape) == result.bbox_shape
            and tensor_digest(bbox) == result.bbox_sha256
            and tensor_digest(features) == result.feature_sha256
            and tensor_digest(feature_mask) == result.feature_mask_sha256
        )
    except Exception:
        return False


def write_manifest(
    path: Path,
    *,
    v3_root: Path,
    gt_root: Path,
    output_root: Path,
    results: list[SequenceResult],
) -> None:
    payload: dict[str, Any] = {
        "created_at": utc_now(),
        "source_v3_root": str(v3_root),
        "source_gt_root": str(gt_root),
        "output_root": str(output_root),
        "bbox_definition": BBOX_DEFINITION,
        "f_imgseq_policy": "byte-identical tensor values and unchanged validity mask from v3",
        "source_file_count": len(results),
        "published_file_count": len(results),
        "status_counts": dict(sorted(Counter(row.status for row in results).items())),
        "split_counts": dict(sorted(Counter(row.split for row in results).items())),
        "total_frames": sum(row.frames for row in results),
        "total_valid_bbox_slots": sum(row.valid_bbox_slots for row in results),
        "total_feature_valid_slots": sum(row.feature_valid_slots for row in results),
        "total_changed_bbox_slots": sum(row.changed_bbox_slots for row in results),
        "total_newly_valid_bbox_slots": sum(row.newly_valid_bbox_slots for row in results),
        "total_newly_invalid_bbox_slots": sum(row.newly_invalid_bbox_slots for row in results),
        "results": [asdict(row) for row in results],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def build(args: argparse.Namespace) -> None:
    v3_root = args.v3_root.expanduser().resolve()
    gt_root = args.gt_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    staging_root = output_root.with_name(output_root.name + ".building")
    workers = int(getattr(args, "workers", 8))
    if workers < 1:
        raise ValueError(f"--workers must be >= 1, got {workers}")
    specs = collect_specs(v3_root, gt_root, args.splits)

    inventory_errors = validate_inventory(specs)
    split_counts = Counter(spec.split for spec in specs)
    print(
        "INVENTORY "
        f"files={len(specs)} splits={dict(sorted(split_counts.items()))} "
        f"errors={len(inventory_errors)}",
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

    pending: list[tuple[SequenceSpec, Path]] = []
    for index, spec in enumerate(specs, start=1):
        output_h5 = staging_root / spec.split / spec.source_v3.name
        previous = completed.get(spec.key)
        if previous is not None and progress_record_is_usable(previous, output_h5):
            results[spec.key] = previous
            print(f"[{index}/{len(specs)}] resume {spec.key}", flush=True)
            continue
        pending.append((spec, output_h5))

    def record_result(result: SequenceResult) -> None:
        append_progress(progress_path, result)
        results[result.key] = result
        print(
            f"[{len(results)}/{len(specs)}] patched {result.key} frames={result.frames} "
            f"changed_bbox_slots={result.changed_bbox_slots} "
            f"feature_valid_slots={result.feature_valid_slots}",
            flush=True,
        )

    if workers == 1:
        for spec, output_h5 in pending:
            record_result(
                process_sequence(
                    spec,
                    output_h5,
                    published_h5=output_root / spec.split / spec.source_v3.name,
                )
            )
    else:
        print(
            f"BUILD pending={len(pending)} resumed={len(results)} workers={workers}",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    process_sequence,
                    spec,
                    output_h5,
                    published_h5=output_root / spec.split / spec.source_v3.name,
                ): spec
                for spec, output_h5 in pending
            }
            for future in as_completed(futures):
                record_result(future.result())

    ordered_results = [results[spec.key] for spec in specs]
    write_manifest(
        staging_root / MANIFEST_NAME,
        v3_root=v3_root,
        gt_root=gt_root,
        output_root=output_root,
        results=ordered_results,
    )
    progress_path.unlink(missing_ok=True)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging_root, output_root)
    print(
        f"PUBLISHED output={output_root} files={len(ordered_results)} "
        f"bbox_definition={BBOX_DEFINITION!r}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-root", type=Path, default=DEFAULT_V3_ROOT)
    parser.add_argument("--gt-root", type=Path, default=DEFAULT_GT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of concurrent file-copy workers used by --apply.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Build and publish. Default only validates inventory.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
