"""Align SHOW3D first-frame DA3 depth and attach static scene tensors to HDF5."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Iterable

import h5py
import numpy as np

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from dataset.align_utils import align_depth_to_joints
from dataset.show3d import SCHEMA_VERSION


DEFAULT_H5_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6/show3d_rebuild_v3_staging"
)
DEFAULT_DA3_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/da3/show3d"
)
SPLITS = ("train", "test")
ALIGNMENT_SCHEMA_VERSION = "show3d_da3_joint_scale_v1"
SPATIAL_MAPPING = "direct_resize_no_crop"


class DA3AttachmentError(RuntimeError):
    """Raised when DA3 inputs cannot be attached without ambiguity."""


@dataclass(frozen=True)
class PackagePair:
    split: str
    seq_idx: int
    h5_path: Path
    depth_path: Path


@dataclass(frozen=True)
class AlignmentRecord:
    split: str
    seq_idx: int
    h5_path: str
    depth_path: str
    status: str
    depth_sha256: str
    first_img_sha256: str
    rgb_height: int
    rgb_width: int
    depth_height: int
    depth_width: int
    scale_x: float
    scale_y: float
    alignment_scale: float
    num_valid_joints: int
    mean_error_mm: float
    median_error_mm: float


def _seq_idx(path: Path) -> int:
    if not path.stem.startswith("seq_"):
        raise DA3AttachmentError(f"Unexpected package name: {path}")
    try:
        return int(path.stem.removeprefix("seq_"))
    except ValueError as exc:
        raise DA3AttachmentError(f"Invalid sequence index in {path.name}") from exc


def _unique_seq_files(root: Path, split: str, suffix: str) -> dict[int, Path]:
    split_root = root / split
    if not split_root.is_dir():
        raise FileNotFoundError(f"Missing {split} directory: {split_root}")
    result: dict[int, Path] = {}
    for path in split_root.glob(f"seq_*{suffix}"):
        seq_idx = _seq_idx(path)
        if seq_idx in result:
            raise DA3AttachmentError(
                f"Duplicate seq_idx={seq_idx} under {split_root}"
            )
        result[seq_idx] = path
    return result


def discover_pairs(
    h5_root: Path,
    da3_root: Path,
    splits: Iterable[str] = SPLITS,
) -> list[PackagePair]:
    pairs: list[PackagePair] = []
    seen_seq_indices: dict[int, str] = {}
    for split in splits:
        h5_files = _unique_seq_files(h5_root, split, ".h5")
        depth_files = _unique_seq_files(da3_root, split, ".npy")
        missing = sorted(set(h5_files).difference(depth_files))
        extra = sorted(set(depth_files).difference(h5_files))
        if missing or extra:
            raise DA3AttachmentError(
                f"{split} H5/DA3 inventory mismatch: "
                f"missing_depth={missing[:10]} extra_depth={extra[:10]}"
            )
        for seq_idx in sorted(h5_files):
            previous_split = seen_seq_indices.get(seq_idx)
            if previous_split is not None:
                raise DA3AttachmentError(
                    f"seq_idx={seq_idx} appears in both {previous_split} and {split}"
                )
            seen_seq_indices[seq_idx] = split
            pairs.append(
                PackagePair(
                    split=split,
                    seq_idx=seq_idx,
                    h5_path=h5_files[seq_idx],
                    depth_path=depth_files[seq_idx],
                )
            )
    if not pairs:
        raise DA3AttachmentError("No SHOW3D H5/DA3 package pairs were found")
    return pairs


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.tobytes())
    return digest.hexdigest()


def scale_intrinsics_to_depth(
    K_fullimg: np.ndarray,
    rgb_shape: tuple[int, int],
    depth_shape: tuple[int, int],
) -> tuple[np.ndarray, float, float]:
    K = np.asarray(K_fullimg, dtype=np.float32)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise DA3AttachmentError(f"Invalid K_fullimg: shape={K.shape}")
    rgb_h, rgb_w = (int(value) for value in rgb_shape)
    depth_h, depth_w = (int(value) for value in depth_shape)
    if min(rgb_h, rgb_w, depth_h, depth_w) <= 0:
        raise DA3AttachmentError(
            f"Invalid RGB/depth shapes: rgb={rgb_shape}, depth={depth_shape}"
        )
    scale_x = depth_w / float(rgb_w)
    scale_y = depth_h / float(rgb_h)
    K_depth = K.copy()
    K_depth[0, :] *= scale_x
    K_depth[1, :] *= scale_y
    return K_depth, scale_x, scale_y


def _depth_to_xyz(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    height, width = depth.shape
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise DA3AttachmentError(f"Invalid depth intrinsics fx={fx}, fy={fy}")
    ys, xs = np.indices((height, width), dtype=np.float32)
    xyz = np.empty((height, width, 3), dtype=np.float32)
    xyz[..., 2] = depth
    xyz[..., 0] = (xs - cx) * depth / fx
    xyz[..., 1] = (ys - cy) * depth / fy
    valid = np.isfinite(depth) & (depth > 0.0)
    xyz[~valid] = 0.0
    return xyz


def _require_h5_inputs(
    h5_file: h5py.File,
    pair: PackagePair,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int], str]:
    if str(h5_file.attrs.get("dataset_schema_version", "")) != SCHEMA_VERSION:
        raise DA3AttachmentError(
            f"{pair.h5_path}: expected schema {SCHEMA_VERSION}"
        )
    if not bool(h5_file.attrs.get("complete", False)):
        raise DA3AttachmentError(f"{pair.h5_path}: package is not complete")
    if not bool(h5_file.attrs.get("first_frame_adjusted", False)):
        raise DA3AttachmentError(
            f"{pair.h5_path}: first-frame adjustment is not enabled"
        )
    if str(h5_file.attrs.get("split", "")) != pair.split:
        raise DA3AttachmentError(f"{pair.h5_path}: split attribute mismatch")
    if int(h5_file.attrs.get("seq_idx", -1)) != pair.seq_idx:
        raise DA3AttachmentError(f"{pair.h5_path}: seq_idx attribute mismatch")
    for key in (
        "first_img",
        "K_fullimg",
        "joints_3d_c",
        "mask/joint_valid_mask",
    ):
        if key not in h5_file:
            raise DA3AttachmentError(f"{pair.h5_path}: missing {key}")

    first_img = h5_file["first_img"]
    if first_img.ndim != 3 or first_img.shape[2] != 3 or first_img.dtype != np.uint8:
        raise DA3AttachmentError(
            f"{pair.h5_path}: invalid first_img {first_img.shape}/{first_img.dtype}"
        )
    rgb_shape = (int(first_img.shape[0]), int(first_img.shape[1]))
    first_img_sha256 = str(h5_file.attrs.get("first_img_sha256", ""))
    if len(first_img_sha256) != 64:
        raise DA3AttachmentError(
            f"{pair.h5_path}: missing first_img_sha256 provenance"
        )

    K_fullimg = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
    joints = np.asarray(h5_file["joints_3d_c"][0], dtype=np.float32)
    joint_valid = np.asarray(
        h5_file["mask/joint_valid_mask"][0], dtype=np.bool_
    )
    if joints.shape != (2, 21, 3) or joint_valid.shape != (2, 21):
        raise DA3AttachmentError(
            f"{pair.h5_path}: invalid first-frame joint layout "
            f"{joints.shape}/{joint_valid.shape}"
        )
    joint_valid &= np.isfinite(joints).all(axis=-1)
    return K_fullimg, joints, joint_valid, rgb_shape, first_img_sha256


def _load_depth(path: Path) -> tuple[np.ndarray, str]:
    depth = np.load(path, allow_pickle=False)
    if depth.ndim != 2 or depth.dtype != np.float32:
        raise DA3AttachmentError(
            f"{path}: expected float32 (H,W) depth, got {depth.shape}/{depth.dtype}"
        )
    if not np.isfinite(depth).all():
        raise DA3AttachmentError(f"{path}: depth contains non-finite values")
    if not bool((depth > 0.0).any()):
        raise DA3AttachmentError(f"{path}: depth has no positive values")
    return depth, _array_sha256(depth)


def align_pair(
    pair: PackagePair,
    *,
    min_valid_joints: int,
    outlier_threshold: float,
    build_xyzmap: bool = True,
) -> tuple[AlignmentRecord, np.ndarray | None, np.ndarray]:
    depth, depth_sha256 = _load_depth(pair.depth_path)
    with h5py.File(pair.h5_path, "r") as h5_file:
        K_fullimg, joints, joint_valid, rgb_shape, first_img_sha256 = (
            _require_h5_inputs(h5_file, pair)
        )

    K_depth, scale_x, scale_y = scale_intrinsics_to_depth(
        K_fullimg,
        rgb_shape,
        depth.shape,
    )
    valid_joints = joints[joint_valid]
    if len(valid_joints) < min_valid_joints:
        raise DA3AttachmentError(
            f"{pair.h5_path}: only {len(valid_joints)} valid first-frame joints"
        )
    result = align_depth_to_joints(
        metric_depth=depth,
        joints_3d_c=valid_joints,
        K=K_depth,
        H=depth.shape[0],
        W=depth.shape[1],
        min_valid_joints=min_valid_joints,
        outlier_threshold=outlier_threshold,
        use_robust_estimation=True,
    )
    if not bool(result["success"]):
        raise DA3AttachmentError(
            f"{pair.h5_path}: depth alignment failed: {result.get('error')}"
        )
    alignment_scale = float(result["scale"])
    if not np.isfinite(alignment_scale) or alignment_scale <= 0.0:
        raise DA3AttachmentError(
            f"{pair.h5_path}: invalid alignment scale {alignment_scale}"
        )
    aligned_depth = np.asarray(result["aligned_depth"], dtype=np.float32)
    xyzmap = _depth_to_xyz(aligned_depth, K_depth) if build_xyzmap else None
    if xyzmap is not None and not np.isfinite(xyzmap).all():
        raise DA3AttachmentError(f"{pair.h5_path}: aligned xyzmap is non-finite")

    record = AlignmentRecord(
        split=pair.split,
        seq_idx=pair.seq_idx,
        h5_path=str(pair.h5_path.resolve()),
        depth_path=str(pair.depth_path.resolve()),
        status="aligned",
        depth_sha256=depth_sha256,
        first_img_sha256=first_img_sha256,
        rgb_height=rgb_shape[0],
        rgb_width=rgb_shape[1],
        depth_height=int(depth.shape[0]),
        depth_width=int(depth.shape[1]),
        scale_x=float(scale_x),
        scale_y=float(scale_y),
        alignment_scale=alignment_scale,
        num_valid_joints=int(result["num_valid_joints"]),
        mean_error_mm=float(result.get("mean_error_mm", np.nan)),
        median_error_mm=float(result.get("median_error_mm", np.nan)),
    )
    return record, xyzmap, K_depth


def _validate_existing_attachment(
    pair: PackagePair,
    expected: AlignmentRecord,
) -> None:
    with h5py.File(pair.h5_path, "r") as h5_file:
        for key in ("xyzmap", "K_depth", "depth_alignment_info"):
            if key not in h5_file:
                raise DA3AttachmentError(
                    f"{pair.h5_path}: incomplete existing DA3 attachment"
                )
        xyzmap = h5_file["xyzmap"]
        if xyzmap.shape != (
            expected.depth_height,
            expected.depth_width,
            3,
        ) or xyzmap.dtype != np.float32:
            raise DA3AttachmentError(
                f"{pair.h5_path}: invalid existing xyzmap "
                f"{xyzmap.shape}/{xyzmap.dtype}"
            )
        K_depth = np.asarray(h5_file["K_depth"], dtype=np.float32)
        if K_depth.shape != (3, 3) or not np.isfinite(K_depth).all():
            raise DA3AttachmentError(f"{pair.h5_path}: invalid existing K_depth")
        expected_K_depth = np.asarray(
            h5_file["K_fullimg"], dtype=np.float32
        ).copy()
        expected_K_depth[0, :] *= expected.scale_x
        expected_K_depth[1, :] *= expected.scale_y
        if not np.allclose(
            K_depth,
            expected_K_depth,
            atol=1e-5,
            rtol=0.0,
        ):
            raise DA3AttachmentError(
                f"{pair.h5_path}: existing K_depth does not match RGB resize"
            )
        info = h5_file["depth_alignment_info"].attrs
        if str(info.get("schema_version", "")) != ALIGNMENT_SCHEMA_VERSION:
            raise DA3AttachmentError(
                f"{pair.h5_path}: existing alignment schema mismatch"
            )
        if str(info.get("depth_sha256", "")) != expected.depth_sha256:
            raise DA3AttachmentError(
                f"{pair.h5_path}: existing DA3 content hash mismatch"
            )
        if str(info.get("first_img_sha256", "")) != expected.first_img_sha256:
            raise DA3AttachmentError(
                f"{pair.h5_path}: existing first_img provenance mismatch"
            )
        if not np.isclose(
            float(info.get("alignment_scale", np.nan)),
            expected.alignment_scale,
            atol=1e-7,
            rtol=0.0,
        ):
            raise DA3AttachmentError(
                f"{pair.h5_path}: existing alignment scale mismatch"
            )
        if not bool(h5_file.attrs.get("contains_xyzmap", False)):
            raise DA3AttachmentError(
                f"{pair.h5_path}: contains_xyzmap is not enabled"
            )
        if not np.asarray(
            h5_file["condition_mask/has_scene_mask"], dtype=np.bool_
        ).all():
            raise DA3AttachmentError(
                f"{pair.h5_path}: has_scene_mask is not enabled"
            )


def _write_attachment_to_open_h5(
    h5_file: h5py.File,
    record: AlignmentRecord,
    xyzmap: np.ndarray,
    K_depth: np.ndarray,
    *,
    overwrite: bool,
) -> None:
    existing = [
        key
        for key in ("xyzmap", "K_depth", "depth_alignment_info")
        if key in h5_file
    ]
    if existing and not overwrite:
        raise DA3AttachmentError(
            f"Existing DA3 attachment fields require --overwrite: {existing}"
        )
    for key in existing:
        del h5_file[key]

    height, width = xyzmap.shape[:2]
    h5_file.create_dataset(
        "xyzmap",
        data=xyzmap,
        dtype=np.float32,
        chunks=(min(128, height), min(128, width), 3),
        compression="gzip",
        compression_opts=4,
        shuffle=True,
        fletcher32=True,
    )
    h5_file.create_dataset(
        "K_depth",
        data=K_depth,
        dtype=np.float32,
        chunks=True,
        compression="gzip",
        compression_opts=4,
        shuffle=True,
        fletcher32=True,
    )
    info = h5_file.create_group("depth_alignment_info")
    info.attrs.update(
        {
            "schema_version": ALIGNMENT_SCHEMA_VERSION,
            "depth_source": "da3",
            "spatial_mapping": SPATIAL_MAPPING,
            "depth_path": record.depth_path,
            "depth_sha256": record.depth_sha256,
            "first_img_sha256": record.first_img_sha256,
            "rgb_height": record.rgb_height,
            "rgb_width": record.rgb_width,
            "depth_height": record.depth_height,
            "depth_width": record.depth_width,
            "scale_x": record.scale_x,
            "scale_y": record.scale_y,
            "alignment_scale": record.alignment_scale,
            "num_valid_joints": record.num_valid_joints,
            "mean_error_mm": record.mean_error_mm,
            "median_error_mm": record.median_error_mm,
        }
    )
    h5_file.attrs.update(
        {
            "contains_xyzmap": True,
            "depth_source": "da3",
            "depth_alignment_schema_version": ALIGNMENT_SCHEMA_VERSION,
            "depth_alignment_success": True,
        }
    )
    if "condition_mask/has_scene_mask" not in h5_file:
        raise DA3AttachmentError(
            "H5 package has no condition_mask/has_scene_mask"
        )
    h5_file["condition_mask/has_scene_mask"][...] = True


def attach_pair_atomic(
    pair: PackagePair,
    expected: AlignmentRecord,
    *,
    min_valid_joints: int,
    outlier_threshold: float,
    overwrite: bool,
) -> str:
    with h5py.File(pair.h5_path, "r") as h5_file:
        has_attachment = any(
            key in h5_file
            for key in ("xyzmap", "K_depth", "depth_alignment_info")
        )
    if has_attachment and not overwrite:
        _validate_existing_attachment(pair, expected)
        return "skipped_valid"

    record, xyzmap, K_depth = align_pair(
        pair,
        min_valid_joints=min_valid_joints,
        outlier_threshold=outlier_threshold,
        build_xyzmap=True,
    )
    if xyzmap is None:
        raise AssertionError("write pass did not build xyzmap")
    if record != expected:
        raise DA3AttachmentError(
            f"{pair.h5_path}: inputs changed between preflight and write"
        )

    temporary = pair.h5_path.with_name(
        f".{pair.h5_path.name}.da3-tmp-{os.getpid()}"
    )
    if temporary.exists():
        raise DA3AttachmentError(f"Temporary output already exists: {temporary}")
    try:
        shutil.copy2(pair.h5_path, temporary)
        with h5py.File(temporary, "r+") as h5_file:
            _write_attachment_to_open_h5(
                h5_file,
                record,
                xyzmap,
                K_depth,
                overwrite=overwrite,
            )
            h5_file.flush()
        temporary_pair = PackagePair(
            split=pair.split,
            seq_idx=pair.seq_idx,
            h5_path=temporary,
            depth_path=pair.depth_path,
        )
        _validate_existing_attachment(temporary_pair, expected)
        os.replace(temporary, pair.h5_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return "written"


def _finite_percentiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {}
    quantiles = np.percentile(array, [0, 1, 50, 95, 99, 100])
    return {
        name: float(value)
        for name, value in zip(
            ("min", "p01", "median", "p95", "p99", "max"),
            quantiles,
        )
    }


def _alignment_warnings(
    record: AlignmentRecord,
    *,
    scale_warning_min: float,
    scale_warning_max: float,
    median_error_warning_mm: float,
) -> tuple[str, ...]:
    warnings = []
    if record.alignment_scale < scale_warning_min:
        warnings.append("scale_low")
    if record.alignment_scale > scale_warning_max:
        warnings.append("scale_high")
    if record.median_error_mm > median_error_warning_mm:
        warnings.append("median_error_high")
    if record.num_valid_joints <= 4:
        warnings.append("few_joints")
    return tuple(warnings)


def log_alignment_records(
    records: list[AlignmentRecord],
    *,
    scale_warning_min: float,
    scale_warning_max: float,
    median_error_warning_mm: float,
) -> int:
    warning_count = 0
    for record in records:
        warnings = _alignment_warnings(
            record,
            scale_warning_min=scale_warning_min,
            scale_warning_max=scale_warning_max,
            median_error_warning_mm=median_error_warning_mm,
        )
        warning_count += bool(warnings)
        warning_text = ",".join(warnings) if warnings else "none"
        print(
            f"[scale] split={record.split} seq_idx={record.seq_idx} "
            f"scale={record.alignment_scale:.8g} "
            f"valid_joints={record.num_valid_joints} "
            f"median_error_mm={record.median_error_mm:.4f} "
            f"mean_error_mm={record.mean_error_mm:.4f} "
            f"warnings={warning_text}",
            flush=True,
        )
    print(
        f"[scale-summary] packages={len(records)} "
        f"warning_packages={warning_count} "
        f"scale_warning_range=[{scale_warning_min},{scale_warning_max}] "
        f"median_error_warning_mm={median_error_warning_mm}",
        flush=True,
    )
    return warning_count


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def build_manifest(
    records: list[AlignmentRecord],
    *,
    h5_root: Path,
    da3_root: Path,
    write: bool,
    statuses: dict[int, str] | None = None,
    scale_warning_min: float = 0.1,
    scale_warning_max: float = 3.0,
    median_error_warning_mm: float = 100.0,
) -> dict[str, Any]:
    statuses = statuses or {}
    record_warnings = {
        record.seq_idx: _alignment_warnings(
            record,
            scale_warning_min=scale_warning_min,
            scale_warning_max=scale_warning_max,
            median_error_warning_mm=median_error_warning_mm,
        )
        for record in records
    }
    return {
        "schema_version": ALIGNMENT_SCHEMA_VERSION,
        "h5_root": str(h5_root.resolve()),
        "da3_root": str(da3_root.resolve()),
        "spatial_mapping": SPATIAL_MAPPING,
        "write": bool(write),
        "packages": len(records),
        "split_counts": {
            split: sum(record.split == split for record in records)
            for split in SPLITS
        },
        "status_counts": {
            status: sum(value == status for value in statuses.values())
            for status in sorted(set(statuses.values()))
        },
        "alignment_scale": _finite_percentiles(
            [record.alignment_scale for record in records]
        ),
        "median_error_mm": _finite_percentiles(
            [record.median_error_mm for record in records]
        ),
        "mean_error_mm": _finite_percentiles(
            [record.mean_error_mm for record in records]
        ),
        "warning_policy": {
            "scale_min": scale_warning_min,
            "scale_max": scale_warning_max,
            "median_error_mm": median_error_warning_mm,
            "few_joints_max": 4,
        },
        "warning_packages": sum(
            bool(warnings) for warnings in record_warnings.values()
        ),
        "records": [
            {
                **asdict(record),
                "write_status": statuses.get(record.seq_idx, "preflight"),
                "warnings": list(record_warnings[record.seq_idx]),
            }
            for record in records
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Align one DA3 first-frame depth map per SHOW3D sequence to v2 "
            "camera-space joints and attach xyzmap/K_depth to existing H5 files."
        )
    )
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--da3-root", type=Path, default=DEFAULT_DA3_ROOT)
    parser.add_argument(
        "--split",
        choices=("all", *SPLITS),
        default="all",
    )
    parser.add_argument(
        "--min-valid-joints",
        type=int,
        default=3,
        help=(
            "Minimum projected first-frame joints. Three is required for the "
            "two valid SHOW3D edge-of-frame sequences."
        ),
    )
    parser.add_argument("--outlier-threshold", type=float, default=0.3)
    parser.add_argument(
        "--scale-warning-min",
        type=float,
        default=0.1,
        help="Log scale_low below this value; warning only.",
    )
    parser.add_argument(
        "--scale-warning-max",
        type=float,
        default=3.0,
        help="Log scale_high above this value; warning only.",
    )
    parser.add_argument(
        "--median-error-warning-mm",
        type=float,
        default=100.0,
        help="Log median_error_high above this value; warning only.",
    )
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Preflight only the first N pairs. Not allowed with --write.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="After a complete preflight, atomically attach tensors to every H5.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing validated or partial DA3 attachment.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Write manifest here. Defaults to <h5-root>/_show3d_da3_manifest.json.",
    )
    args = parser.parse_args()
    if args.min_valid_joints < 1:
        parser.error("--min-valid-joints must be >= 1")
    if args.outlier_threshold <= 0.0:
        parser.error("--outlier-threshold must be > 0")
    if args.scale_warning_min <= 0.0:
        parser.error("--scale-warning-min must be > 0")
    if args.scale_warning_max <= args.scale_warning_min:
        parser.error("--scale-warning-max must be greater than --scale-warning-min")
    if args.median_error_warning_mm <= 0.0:
        parser.error("--median-error-warning-mm must be > 0")
    if args.progress_every < 1:
        parser.error("--progress-every must be >= 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.write and args.limit is not None:
        parser.error("--limit cannot be combined with --write")
    if args.overwrite and not args.write:
        parser.error("--overwrite requires --write")
    return args


def main() -> None:
    args = parse_args()
    splits = SPLITS if args.split == "all" else (args.split,)
    pairs = discover_pairs(args.h5_root, args.da3_root, splits)
    if args.limit is not None:
        pairs = pairs[: args.limit]
    print(
        f"[inventory] packages={len(pairs)} "
        f"h5_root={args.h5_root.resolve()} da3_root={args.da3_root.resolve()}",
        flush=True,
    )

    records: list[AlignmentRecord] = []
    errors: list[str] = []
    for index, pair in enumerate(pairs, start=1):
        try:
            record, _, _ = align_pair(
                pair,
                min_valid_joints=args.min_valid_joints,
                outlier_threshold=args.outlier_threshold,
                build_xyzmap=False,
            )
            records.append(record)
        except Exception as exc:
            error = (
                f"{pair.split}/seq_{pair.seq_idx}: "
                f"{type(exc).__name__}: {exc}"
            )
            errors.append(error)
            print(f"[preflight-error] {error}", flush=True)
        if index % args.progress_every == 0 or index == len(pairs):
            print(
                f"[preflight] packages={index}/{len(pairs)} errors={len(errors)}",
                flush=True,
            )
    if errors:
        raise DA3AttachmentError(
            f"DA3 preflight failed for {len(errors)} packages: "
            + "; ".join(errors[:20])
        )

    preflight_manifest = build_manifest(
        records,
        h5_root=args.h5_root,
        da3_root=args.da3_root,
        write=False,
        scale_warning_min=args.scale_warning_min,
        scale_warning_max=args.scale_warning_max,
        median_error_warning_mm=args.median_error_warning_mm,
    )
    log_alignment_records(
        records,
        scale_warning_min=args.scale_warning_min,
        scale_warning_max=args.scale_warning_max,
        median_error_warning_mm=args.median_error_warning_mm,
    )
    print(
        "[preflight] alignment_scale="
        f"{preflight_manifest['alignment_scale']} "
        f"median_error_mm={preflight_manifest['median_error_mm']}",
        flush=True,
    )
    if not args.write:
        print("[result] dry run complete; no H5 files were modified.", flush=True)
        return

    statuses: dict[int, str] = {}
    record_by_seq = {record.seq_idx: record for record in records}
    for index, pair in enumerate(pairs, start=1):
        statuses[pair.seq_idx] = attach_pair_atomic(
            pair,
            record_by_seq[pair.seq_idx],
            min_valid_joints=args.min_valid_joints,
            outlier_threshold=args.outlier_threshold,
            overwrite=args.overwrite,
        )
        if index % args.progress_every == 0 or index == len(pairs):
            print(
                f"[write] packages={index}/{len(pairs)} "
                f"written={sum(value == 'written' for value in statuses.values())} "
                f"existing={sum(value == 'skipped_valid' for value in statuses.values())}",
                flush=True,
            )

    manifest = build_manifest(
        records,
        h5_root=args.h5_root,
        da3_root=args.da3_root,
        write=True,
        statuses=statuses,
        scale_warning_min=args.scale_warning_min,
        scale_warning_max=args.scale_warning_max,
        median_error_warning_mm=args.median_error_warning_mm,
    )
    manifest_path = (
        args.manifest
        if args.manifest is not None
        else args.h5_root / "_show3d_da3_manifest.json"
    )
    _write_json_atomic(manifest_path, manifest)
    print(f"[result] manifest={manifest_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
