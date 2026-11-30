#!/usr/bin/env python3
"""Mask unsafe SHOW3D hand/frame slots in already-exported HDF5 data.

The source packages remain authoritative: unsafe slots are detected from their
camera-space joints and intrinsics, then the same global frame/hand mask is
propagated to materialized windows and visual sidecars.  Dry-run is the default;
``--apply`` rewrites only files that contain at least one affected slot, using a
temporary sibling followed by ``os.replace``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Iterable

import h5py
import numpy as np


DEFAULT_MIN_DEPTH_M = 0.02
DEFAULT_MAX_IMAGE_MULTIPLE = 4.0
PATCH_SCHEMA = "show3d_projection_outlier_mask_v1"
SEQ_PATTERN = re.compile(r"(?:seq_|show3d_)(?P<seq>\d+)")
WINDOW_PATTERN = re.compile(r"_s(?P<start>\d+)_e(?P<end>\d+)")


@dataclass(frozen=True)
class SequenceOutliers:
    seq_idx: int
    source_path: Path
    mask: np.ndarray
    near_plane_count: int
    projection_range_count: int


@dataclass(frozen=True)
class PatchTarget:
    path: Path
    seq_idx: int
    start: int
    invalid: np.ndarray
    kind: str


def _decode(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _seq_idx(path: Path, attrs: h5py.AttributeManager) -> int:
    if "seq_idx" in attrs:
        return int(attrs["seq_idx"])
    for key in ("cache_key", "join_key"):
        if key in attrs:
            match = SEQ_PATTERN.search(_decode(attrs[key]))
            if match is not None:
                return int(match.group("seq"))
    match = SEQ_PATTERN.search(path.stem)
    if match is None:
        raise ValueError(f"Cannot determine SHOW3D seq_idx for {path}")
    return int(match.group("seq"))


def _window_start(path: Path, attrs: h5py.AttributeManager, length: int) -> int:
    if "window_start" in attrs:
        return int(attrs["window_start"])
    for key in ("cache_key", "join_key"):
        if key in attrs:
            match = WINDOW_PATTERN.search(_decode(attrs[key]))
            if match is not None:
                start = int(match.group("start"))
                end = int(match.group("end"))
                if end - start != length:
                    raise ValueError(
                        f"Window metadata length mismatch in {path}: "
                        f"[{start},{end}) vs {length}"
                    )
                return start
    match = WINDOW_PATTERN.search(path.stem)
    return 0 if match is None else int(match.group("start"))


def _iter_h5(roots: Iterable[Path]) -> Iterable[Path]:
    seen: set[Path] = set()
    for root in roots:
        root = root.expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"HDF5 root does not exist: {root}")
        for path in sorted(root.rglob("*.h5")):
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                yield resolved


def _candidate_hand_mask(h5_file: h5py.File, length: int) -> np.ndarray:
    hand_valid = np.asarray(
        h5_file["mask/hand_valid_mask"], dtype=np.bool_
    )
    if hand_valid.shape != (length, 2):
        raise ValueError(
            f"{h5_file.filename}: hand_valid_mask has shape {hand_valid.shape}"
        )
    candidate = hand_valid.copy()
    if "joint_confidence" in h5_file:
        confidence = np.asarray(h5_file["joint_confidence"], dtype=np.float32)
        if confidence.shape[:2] == (length, 2):
            candidate |= np.isfinite(confidence).all(axis=-1) & (
                confidence.max(axis=-1) > 0.5
            )
    return candidate


def _detect_source_outliers(
    path: Path,
    *,
    min_depth_m: float,
    max_image_multiple: float,
) -> SequenceOutliers:
    with h5py.File(path, "r") as h5_file:
        if _decode(h5_file.attrs.get("dataset_id", "")) != "show3d":
            raise ValueError(f"Not a SHOW3D package: {path}")
        seq_idx = _seq_idx(path, h5_file.attrs)
        length = int(h5_file.attrs.get("length", h5_file["joints_3d_c"].shape[0]))
        joints_c = np.asarray(h5_file["joints_3d_c"], dtype=np.float32)
        if joints_c.shape != (length, 2, 21, 3):
            raise ValueError(f"{path}: unexpected joints_3d_c shape {joints_c.shape}")
        candidate = _candidate_hand_mask(h5_file, length)
        K = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
        image_width = float(h5_file.attrs.get("image_width", 0.0))
        image_height = float(h5_file.attrs.get("image_height", 0.0))

    finite = np.isfinite(joints_c).all(axis=(-1, -2))
    depth_safe = finite & (joints_c[..., 2] > min_depth_m).all(axis=-1)
    near_plane = candidate & ~depth_safe

    if K.shape == (3, 3):
        fx = np.full((length, 1, 1), K[0, 0], dtype=np.float32)
        fy = np.full((length, 1, 1), K[1, 1], dtype=np.float32)
        cx = np.full((length, 1, 1), K[0, 2], dtype=np.float32)
        cy = np.full((length, 1, 1), K[1, 2], dtype=np.float32)
    elif K.shape == (length, 3, 3):
        fx = K[:, None, None, 0, 0]
        fy = K[:, None, None, 1, 1]
        cx = K[:, None, None, 0, 2]
        cy = K[:, None, None, 1, 2]
    else:
        raise ValueError(f"{path}: unexpected K_fullimg shape {K.shape}")

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = fx * joints_c[..., 0] / joints_c[..., 2] + cx
        v = fy * joints_c[..., 1] / joints_c[..., 2] + cy
    projected = np.stack([u, v], axis=-1)
    projection_safe = np.isfinite(projected).all(axis=(-1, -2))
    image_extent = max(image_width, image_height)
    if image_extent <= 0.0:
        if K.shape == (3, 3):
            image_extent = max(float(2.0 * K[0, 2]), float(2.0 * K[1, 2]))
        else:
            image_extent = max(
                float(2.0 * np.median(K[:, 0, 2])),
                float(2.0 * np.median(K[:, 1, 2])),
            )
    projection_safe &= np.abs(projected).max(axis=(-1, -2)) <= (
        max_image_multiple * image_extent
    )
    projection_range = candidate & depth_safe & ~projection_safe
    invalid = near_plane | projection_range
    return SequenceOutliers(
        seq_idx=seq_idx,
        source_path=path,
        mask=invalid,
        near_plane_count=int(near_plane.sum()),
        projection_range_count=int(projection_range.sum()),
    )


def _scan_sources(
    source_root: Path,
    *,
    min_depth_m: float,
    max_image_multiple: float,
    only_seq: set[int],
) -> tuple[dict[int, SequenceOutliers], int]:
    outliers: dict[int, SequenceOutliers] = {}
    scanned = 0
    for path in _iter_h5([source_root]):
        filename_match = SEQ_PATTERN.search(path.stem)
        if (
            only_seq
            and filename_match is not None
            and int(filename_match.group("seq")) not in only_seq
        ):
            continue
        with h5py.File(path, "r") as h5_file:
            seq_idx = _seq_idx(path, h5_file.attrs)
        if only_seq and seq_idx not in only_seq:
            continue
        scanned += 1
        result = _detect_source_outliers(
            path,
            min_depth_m=min_depth_m,
            max_image_multiple=max_image_multiple,
        )
        if result.mask.any():
            if result.seq_idx in outliers:
                raise ValueError(f"Duplicate source seq_idx={result.seq_idx}")
            outliers[result.seq_idx] = result
    return outliers, scanned


def _collect_targets(
    roots: Iterable[Path],
    outliers: dict[int, SequenceOutliers],
    *,
    kind: str,
) -> list[PatchTarget]:
    targets: list[PatchTarget] = []
    for path in _iter_h5(roots):
        filename_match = SEQ_PATTERN.search(path.stem)
        if (
            filename_match is not None
            and int(filename_match.group("seq")) not in outliers
        ):
            continue
        with h5py.File(path, "r") as h5_file:
            seq_idx = _seq_idx(path, h5_file.attrs)
            result = outliers.get(seq_idx)
            if result is None:
                continue
            length = int(h5_file.attrs.get("length", h5_file["bbx_xys"].shape[0]))
            start = _window_start(path, h5_file.attrs, length)
        end = start + length
        if start < 0 or end > result.mask.shape[0]:
            raise ValueError(
                f"{path}: slice [{start},{end}) exceeds source length "
                f"{result.mask.shape[0]}"
            )
        invalid = result.mask[start:end]
        if invalid.any():
            targets.append(PatchTarget(path, seq_idx, start, invalid, kind))
    return targets


def _set_false(h5_file: h5py.File, name: str, invalid: np.ndarray) -> None:
    if name not in h5_file:
        return
    value = np.asarray(h5_file[name], dtype=np.bool_)
    if value.shape[:2] != invalid.shape:
        raise ValueError(f"{h5_file.filename}: {name} shape {value.shape}")
    value[invalid] = False
    h5_file[name][...] = value


def _set_zero(h5_file: h5py.File, name: str, invalid: np.ndarray) -> None:
    if name not in h5_file:
        return
    value = h5_file[name][...]
    if value.shape[:2] != invalid.shape:
        raise ValueError(f"{h5_file.filename}: {name} shape {value.shape}")
    value[invalid] = 0
    h5_file[name][...] = value


def _patch_file(
    path: Path,
    invalid: np.ndarray,
    *,
    kind: str,
    min_depth_m: float,
    max_image_multiple: float,
) -> None:
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.projection_patch.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copy2(path, temporary)
        with h5py.File(temporary, "r+") as h5_file:
            if kind == "package":
                for name in (
                    "mask/hand_valid_mask",
                    "mask/joint_valid_mask",
                    "mask/has_bbx_mask",
                    "mask/has_f_imgseq_mask",
                ):
                    _set_false(h5_file, name, invalid)
                for name in (
                    "kp2d",
                    "bbx_tight_xys",
                    "bbx_xys",
                    "f_imgseq",
                ):
                    _set_zero(h5_file, name, invalid)
            elif kind == "sidecar":
                for name in ("mask/has_bbx_mask", "mask/has_f_imgseq_mask"):
                    _set_false(h5_file, name, invalid)
                for name in ("bbx_xys", "f_imgseq"):
                    _set_zero(h5_file, name, invalid)
                source_value = h5_file.attrs.get("source_h5")
                if source_value:
                    source_path = Path(_decode(source_value))
                    if source_path.is_file():
                        source_stat = source_path.stat()
                        h5_file.attrs["source_mtime_ns"] = source_stat.st_mtime_ns
                        h5_file.attrs["source_size"] = source_stat.st_size
                        if "gt_bbox_source_h5" in h5_file.attrs:
                            h5_file.attrs["gt_bbox_source_mtime_ns"] = source_stat.st_mtime_ns
                            h5_file.attrs["gt_bbox_source_size"] = source_stat.st_size
            else:
                raise ValueError(f"Unknown patch kind: {kind}")

            h5_file.attrs["projection_outlier_patch_schema"] = PATCH_SCHEMA
            h5_file.attrs["projection_outlier_min_depth_m"] = min_depth_m
            h5_file.attrs["projection_outlier_max_image_multiple"] = (
                max_image_multiple
            )
            h5_file.attrs["projection_outlier_masked_slots"] = int(invalid.sum())
            h5_file.flush()
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _report(
    *,
    args: argparse.Namespace,
    scanned_sources: int,
    outliers: dict[int, SequenceOutliers],
    package_targets: list[PatchTarget],
    sidecar_targets: list[PatchTarget],
) -> dict[str, object]:
    sequences = []
    for seq_idx, result in sorted(outliers.items()):
        slots = np.argwhere(result.mask)
        sequences.append(
            {
                "seq_idx": seq_idx,
                "source": str(result.source_path),
                "near_plane_slots": result.near_plane_count,
                "projection_range_slots": result.projection_range_count,
                "slots": [
                    {"frame": int(frame), "hand": "left" if hand == 0 else "right"}
                    for frame, hand in slots
                ],
            }
        )
    return {
        "schema": PATCH_SCHEMA,
        "mode": "apply" if args.apply else "dry-run",
        "min_depth_m": args.min_depth_m,
        "max_image_multiple": args.max_image_multiple,
        "scanned_source_files": scanned_sources,
        "affected_sequences": len(outliers),
        "affected_source_slots": int(sum(item.mask.sum() for item in outliers.values())),
        "near_plane_source_slots": int(
            sum(item.near_plane_count for item in outliers.values())
        ),
        "projection_range_source_slots": int(
            sum(item.projection_range_count for item in outliers.values())
        ),
        "package_files_to_patch": len(package_targets),
        "sidecar_files_to_patch": len(sidecar_targets),
        "sequences": sequences,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Full-sequence SHOW3D H5 root used to detect authoritative bad slots.",
    )
    parser.add_argument(
        "--package-root",
        type=Path,
        action="append",
        default=[],
        help="Package/window root to patch; repeat for multiple roots.",
    )
    parser.add_argument(
        "--sidecar-root",
        type=Path,
        action="append",
        default=[],
        help="YOLO or GT-Aug visual-sidecar root to patch; repeat as needed.",
    )
    parser.add_argument("--min-depth-m", type=float, default=DEFAULT_MIN_DEPTH_M)
    parser.add_argument(
        "--max-image-multiple",
        type=float,
        default=DEFAULT_MAX_IMAGE_MULTIPLE,
    )
    parser.add_argument("--only-seq", type=int, action="append", default=[])
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply per-file atomic replacements. Without this flag, only report.",
    )
    args = parser.parse_args()
    if args.min_depth_m <= 1e-6:
        parser.error("--min-depth-m must be greater than 1e-6")
    if args.max_image_multiple <= 0:
        parser.error("--max-image-multiple must be positive")
    return args


def main() -> None:
    args = parse_args()
    outliers, scanned_sources = _scan_sources(
        args.source_root,
        min_depth_m=args.min_depth_m,
        max_image_multiple=args.max_image_multiple,
        only_seq=set(args.only_seq),
    )
    package_roots = [args.source_root, *args.package_root]
    package_targets = _collect_targets(package_roots, outliers, kind="package")
    sidecar_targets = _collect_targets(
        args.sidecar_root,
        outliers,
        kind="sidecar",
    )
    report = _report(
        args=args,
        scanned_sources=scanned_sources,
        outliers=outliers,
        package_targets=package_targets,
        sidecar_targets=sidecar_targets,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "sequences"}, indent=2))
    for sequence in report["sequences"][:20]:
        print(json.dumps(sequence, ensure_ascii=False))

    if args.apply:
        for target in package_targets:
            _patch_file(
                target.path,
                target.invalid,
                kind=target.kind,
                min_depth_m=args.min_depth_m,
                max_image_multiple=args.max_image_multiple,
            )
        for target in sidecar_targets:
            _patch_file(
                target.path,
                target.invalid,
                kind=target.kind,
                min_depth_m=args.min_depth_m,
                max_image_multiple=args.max_image_multiple,
            )

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
