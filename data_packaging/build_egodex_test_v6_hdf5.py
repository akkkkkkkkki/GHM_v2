#!/usr/bin/env python3
"""Build the canonical GENHAND v6 package for the legacy EgoDex test split.

The generic v6 builder cannot consume the legacy EgoDex test package because
that package has no ``kp2d`` or raw camera trajectory and its stored bounding
boxes are all-zero placeholders.  This exporter keeps the generic builder's
copy/path/progress conventions while adapting those three EgoDex-specific
fields.

Only the selected ``egodex/test`` directory is staged and published.  The
existing v6 root and its root manifest are never replaced or edited.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from script.build_ego_v6_hdf5 import (
    BBOX_EXPANSION,
    V6_SCHEMA,
    SequenceResult,
    SequenceSpec,
    append_progress,
    bbox_digest,
    copy_filtered_group,
    dataset_kwargs,
    load_image_paths,
    load_progress,
    string_dataset_kwargs,
    utc_now,
    validate_output,
)
from script.eval_metrics.h5_sample import (
    EGODEX_BBOX_MAX_SIZE_TO_IMAGE_RATIO,
    EGODEX_BBOX_POLICY_VERSION,
    decode_value,
    egodex_bbox_source,
    prepare_egodex_bboxes,
    prepare_egodex_missing_kp2d,
    prepare_egodex_t_w2c_raw,
)


DEFAULT_SOURCE_DIR = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5/egodex/test"
)
DEFAULT_RAW_ROOT = Path("/inspire/hdd/global_user/ky26130/egodex/test")
DEFAULT_VIDEO_ROOT = DEFAULT_RAW_ROOT
DEFAULT_OUTPUT_DIR = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6/egodex/test"
)

DATASET_ID = "egodex"
SPLIT = "test"
BBOX_SCHEMA = "egodex_projected_mano21_square_v2"
PROGRESS_NAME = "_egodex_test_v6_progress.jsonl"
PLAN_NAME = "_egodex_test_v6_plan.json"
MANIFEST_NAME = "_egodex_test_v6_manifest.json"
DEFAULT_CAMERA_ATOL = 1e-4


def _frame_dataset_kwargs(
    frames: int,
    tail_shape: tuple[int, ...],
    *,
    max_chunk_frames: int = 256,
) -> dict[str, Any]:
    if frames <= 0:
        return {}
    return {
        "compression": "gzip",
        "compression_opts": 4,
        "shuffle": True,
        "chunks": (min(frames, max_chunk_frames), *tail_shape),
    }


def _bool_dataset_kwargs(frames: int) -> dict[str, Any]:
    if frames <= 0:
        return {}
    return {
        "compression": "gzip",
        "compression_opts": 4,
        "shuffle": True,
        "chunks": (min(frames, 1024),),
    }


def _replace_dataset(
    output: h5py.File,
    key: str,
    data: np.ndarray,
    *,
    dtype: Any,
    kwargs: dict[str, Any],
) -> h5py.Dataset:
    if key in output:
        del output[key]
    parent, _, name = key.rpartition("/")
    group = output.require_group(parent) if parent else output
    return group.create_dataset(name, data=data, dtype=dtype, **kwargs)


def _meta_attributes(meta: h5py.Group) -> dict[str, Any]:
    return {str(key): decode_value(value) for key, value in meta.attrs.items()}


def _normalize_t_w2c(t_w2c: np.ndarray) -> np.ndarray:
    """NumPy equivalent of ``dataset.utils.normalize_T_w2c``."""
    t_w2c = np.asarray(t_w2c, dtype=np.float64)
    if t_w2c.ndim != 3 or t_w2c.shape[1:] != (4, 4) or len(t_w2c) == 0:
        raise ValueError(f"Expected non-empty T_w2c (F,4,4), got {t_w2c.shape}")
    if not np.isfinite(t_w2c).all():
        raise ValueError("T_w2c contains a non-finite value")

    t_c2w = np.linalg.inv(t_w2c)
    r0 = t_c2w[0, :3, :3]
    t0 = t_c2w[0, :3, 3]
    normalized_c2w = np.broadcast_to(
        np.eye(4, dtype=np.float64), t_c2w.shape
    ).copy()
    normalized_c2w[:, :3, :3] = np.einsum(
        "ij,fjk->fik", r0.T, t_c2w[:, :3, :3]
    )
    normalized_c2w[:, :3, 3] = np.einsum(
        "ij,fj->fi", r0.T, t_c2w[:, :3, 3] - t0
    )
    return np.linalg.inv(normalized_c2w).astype(np.float32)


def _validate_legacy_source(source: h5py.File, source_path: Path) -> int:
    required = {
        "K_fullimg",
        "T_w2c",
        "bbx_xys",
        "joints_3d_c",
        "mask/hand_valid_mask",
        "meta",
    }
    missing = sorted(key for key in required if key not in source)
    if missing:
        raise KeyError(f"{source_path}: missing legacy EgoDex fields {missing}")
    if "kp2d" in source:
        raise ValueError(
            f"{source_path}: already has kp2d; this exporter only accepts "
            "the legacy EgoDex test package"
        )
    if "mask/has_bbx_mask" in source:
        raise ValueError(
            f"{source_path}: already has mask/has_bbx_mask; source is not the "
            "expected legacy EgoDex test package"
        )

    meta = _meta_attributes(source["meta"])
    dataset_id = str(meta.get("dataset_id", "")).lower()
    if dataset_id != DATASET_ID:
        raise ValueError(
            f"{source_path}: expected meta.dataset_id={DATASET_ID!r}, "
            f"got {dataset_id!r}"
        )

    joints = source["joints_3d_c"]
    frames = int(source.attrs.get("length", joints.shape[0]))
    if frames <= 0:
        raise ValueError(f"{source_path}: invalid length={frames}")
    expected_shapes = {
        "joints_3d_c": (frames, 2, 21, 3),
        "T_w2c": (frames, 4, 4),
        "bbx_xys": (frames, 2, 3),
        "mask/hand_valid_mask": (frames, 2),
    }
    for key, shape in expected_shapes.items():
        if tuple(source[key].shape) != shape:
            raise ValueError(
                f"{source_path}: expected {key} shape {shape}, "
                f"got {source[key].shape}"
            )
    if tuple(source["K_fullimg"].shape) not in {(3, 3), (frames, 3, 3)}:
        raise ValueError(
            f"{source_path}: expected K_fullimg (3,3) or {(frames, 3, 3)}, "
            f"got {source['K_fullimg'].shape}"
        )
    if np.any(np.asarray(source["bbx_xys"], dtype=np.float32) != 0):
        raise ValueError(
            f"{source_path}: legacy source bbox is not an all-zero placeholder"
        )
    return frames


def _prepare_adapted_fields(
    source: h5py.File,
    *,
    frames: int,
    raw_root: Path,
) -> dict[str, Any]:
    meta = _meta_attributes(source["meta"])
    mask: dict[str, Any] = {
        "hand_valid_mask": np.asarray(
            source["mask/hand_valid_mask"], dtype=bool
        )
    }
    if "mask/joint_valid_mask" in source:
        mask["joint_valid_mask"] = np.asarray(
            source["mask/joint_valid_mask"], dtype=bool
        )

    sample: dict[str, Any] = {
        "length": frames,
        "meta": meta,
        "mask": mask,
        "joints_3d_c": np.asarray(source["joints_3d_c"], dtype=np.float32),
        "K_fullimg": np.asarray(source["K_fullimg"], dtype=np.float32),
        "T_w2c": np.asarray(source["T_w2c"], dtype=np.float32),
    }
    original_hand_valid = mask["hand_valid_mask"].copy()
    prepare_egodex_bboxes(
        sample,
        scale_factor=BBOX_EXPANSION,
        max_size_to_image_ratio=EGODEX_BBOX_MAX_SIZE_TO_IMAGE_RATIO,
    )
    prepare_egodex_t_w2c_raw(sample, raw_root)
    prepare_egodex_missing_kp2d(sample)

    model_bbox = np.asarray(sample["bbx_xys"], dtype=np.float32)
    bbox_valid = np.asarray(sample["mask"]["has_bbx_mask"], dtype=bool)
    filtered_hand_valid = np.asarray(
        sample["mask"]["hand_valid_mask"], dtype=bool
    )
    tight_bbox = model_bbox.copy()
    tight_bbox[..., 2] /= np.float32(BBOX_EXPANSION)
    tight_bbox[~bbox_valid] = 0.0

    raw_t_w2c = np.asarray(sample["T_w2c_raw"], dtype=np.float32)
    normalized = _normalize_t_w2c(raw_t_w2c)
    stored_t_w2c = np.asarray(source["T_w2c"], dtype=np.float32)
    camera_max_abs_delta = float(np.max(np.abs(normalized - stored_t_w2c)))

    return {
        "tight_bbox": tight_bbox,
        "model_bbox": model_bbox,
        "bbox_valid": bbox_valid,
        "original_hand_valid": original_hand_valid,
        "filtered_hand_valid": filtered_hand_valid,
        "kp2d": np.asarray(sample["kp2d"], dtype=np.float32),
        "has_2d_mask": np.asarray(
            sample["condition_mask"]["has_2d_mask"], dtype=bool
        ),
        "T_w2c_raw": raw_t_w2c,
        "camera_max_abs_delta": camera_max_abs_delta,
        "meta": sample["meta"],
    }


def _validate_egodex_test_output_or_raise(
    path: Path,
    *,
    expected_frames: int | None = None,
    source: Path | None = None,
    expected_bbox_digest: str | None = None,
    camera_atol: float = DEFAULT_CAMERA_ATOL,
) -> None:
    if not validate_output(path, expected_frames):
        raise ValueError(f"{path}: failed base v6 validation")

    with h5py.File(path, "r") as output:
        frames = int(output.attrs["length"])
        if output.attrs.get("dataset_id") != DATASET_ID:
            raise ValueError(f"{path}: wrong dataset_id")
        if output.attrs.get("split") != SPLIT:
            raise ValueError(f"{path}: wrong split")
        if output.attrs.get("bbox_policy_version") != EGODEX_BBOX_POLICY_VERSION:
            raise ValueError(f"{path}: wrong bbox policy")
        if not bool(output.attrs.get("has_T_w2c_raw", False)):
            raise ValueError(f"{path}: has_T_w2c_raw is not true")
        if output.attrs.get("raw_extrinsic_name") != "T_w2c_raw":
            raise ValueError(f"{path}: wrong raw_extrinsic_name")

        required = {
            "kp2d": (frames, 2, 21, 3),
            "T_w2c": (frames, 4, 4),
            "T_w2c_raw": (frames, 4, 4),
            "mask/hand_valid_mask": (frames, 2),
            "condition_mask/has_2d_mask": (frames,),
        }
        for key, shape in required.items():
            if key not in output or tuple(output[key].shape) != shape:
                actual = None if key not in output else tuple(output[key].shape)
                raise ValueError(
                    f"{path}: expected {key} shape {shape}, got {actual}"
                )

        tight = np.asarray(output["bbx_tight_xys"], dtype=np.float32)
        model = np.asarray(output["bbx_xys"], dtype=np.float32)
        bbox_valid = np.asarray(output["mask/has_bbx_mask"], dtype=bool)
        if not np.isfinite(tight).all() or not np.isfinite(model).all():
            raise ValueError(f"{path}: bbox contains non-finite values")
        if np.any(tight[~bbox_valid] != 0) or np.any(model[~bbox_valid] != 0):
            raise ValueError(f"{path}: invalid bbox slots are not zero")
        if bbox_valid.any():
            if not np.allclose(
                tight[bbox_valid, :2],
                model[bbox_valid, :2],
                atol=1e-5,
                rtol=0.0,
            ):
                raise ValueError(f"{path}: tight/model bbox centers differ")
            if not np.allclose(
                tight[bbox_valid, 2] * BBOX_EXPANSION,
                model[bbox_valid, 2],
                atol=1e-4,
                rtol=1e-6,
            ):
                raise ValueError(f"{path}: model bbox is not tight bbox * 1.5")
        if expected_bbox_digest is not None:
            digest = bbox_digest(model)
            if digest != expected_bbox_digest:
                raise ValueError(
                    f"{path}: bbox digest changed; expected "
                    f"{expected_bbox_digest}, got {digest}"
                )

        kp2d = np.asarray(output["kp2d"], dtype=np.float32)
        if np.any(kp2d != 0):
            raise ValueError(f"{path}: kp2d is not a zero-confidence placeholder")
        has_2d = np.asarray(
            output["condition_mask/has_2d_mask"], dtype=bool
        )
        if has_2d.any() or bool(output["mask"].attrs.get("has_2d", True)):
            raise ValueError(f"{path}: legacy EgoDex test must keep has_2d=false")

        raw_t_w2c = np.asarray(output["T_w2c_raw"], dtype=np.float32)
        stored_t_w2c = np.asarray(output["T_w2c"], dtype=np.float32)
        if not np.isfinite(raw_t_w2c).all():
            raise ValueError(f"{path}: T_w2c_raw contains non-finite values")
        camera_delta = float(
            np.max(np.abs(_normalize_t_w2c(raw_t_w2c) - stored_t_w2c))
        )
        if camera_delta > camera_atol:
            raise ValueError(
                f"{path}: normalized raw camera differs from T_w2c by "
                f"{camera_delta:.6g} > {camera_atol:.6g}"
            )

        meta = output["meta"]
        first_frame_offset = int(meta.attrs.get("first_frame_offset", 0))
        paths = output["image_paths"].asstr()[...].tolist()
        for frame_idx, uri in enumerate(paths):
            video, marker, raw_frame = uri.rpartition("#frame=")
            if not marker or not video or not Path(video).is_file():
                raise ValueError(f"{path}: invalid image URI at frame {frame_idx}")
            if int(raw_frame) != first_frame_offset + frame_idx:
                raise ValueError(
                    f"{path}: image URI offset mismatch at frame {frame_idx}"
                )

        if source is not None:
            source_stat = source.stat()
            if int(output.attrs.get("v6_source_size", -1)) != source_stat.st_size:
                raise ValueError(f"{path}: source size changed")
            if (
                int(output.attrs.get("v6_source_mtime_ns", -1))
                != source_stat.st_mtime_ns
            ):
                raise ValueError(f"{path}: source mtime changed")
            with h5py.File(source, "r") as source_file:
                original_hand_valid = np.asarray(
                    source_file["mask/hand_valid_mask"], dtype=bool
                )
            filtered_hand_valid = np.asarray(
                output["mask/hand_valid_mask"], dtype=bool
            )
            expected_hand_valid = original_hand_valid & bbox_valid
            if not np.array_equal(filtered_hand_valid, expected_hand_valid):
                raise ValueError(f"{path}: filtered hand_valid_mask is inconsistent")


def validate_egodex_test_output(
    path: Path,
    *,
    expected_frames: int | None = None,
    source: Path | None = None,
    expected_bbox_digest: str | None = None,
    camera_atol: float = DEFAULT_CAMERA_ATOL,
) -> bool:
    try:
        _validate_egodex_test_output_or_raise(
            path,
            expected_frames=expected_frames,
            source=source,
            expected_bbox_digest=expected_bbox_digest,
            camera_atol=camera_atol,
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def convert_egodex_test_one(
    spec: SequenceSpec,
    *,
    raw_root: Path,
    video_root: Path,
    camera_atol: float,
) -> SequenceResult:
    spec.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = spec.output.with_name(f".{spec.output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()

    try:
        with h5py.File(spec.source, "r") as source:
            frames = _validate_legacy_source(source, spec.source)
            adapted = _prepare_adapted_fields(
                source,
                frames=frames,
                raw_root=raw_root,
            )
            if adapted["camera_max_abs_delta"] > camera_atol:
                raise ValueError(
                    f"{spec.source}: normalized raw camera differs from T_w2c by "
                    f"{adapted['camera_max_abs_delta']:.6g} > {camera_atol:.6g}"
                )
            image_paths = load_image_paths(
                source,
                dataset=DATASET_ID,
                split=SPLIT,
                frames=frames,
                train_video_root=video_root,
                test_video_root=video_root,
            )

            with h5py.File(temporary, "w") as output:
                copy_filtered_group(source, source, output)
                _replace_dataset(
                    output,
                    "bbx_tight_xys",
                    adapted["tight_bbox"],
                    dtype=np.float32,
                    kwargs=dataset_kwargs(frames),
                )
                _replace_dataset(
                    output,
                    "bbx_xys",
                    adapted["model_bbox"],
                    dtype=np.float32,
                    kwargs=dataset_kwargs(frames),
                )
                _replace_dataset(
                    output,
                    "image_paths",
                    np.asarray(image_paths, dtype=object),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                    kwargs=string_dataset_kwargs(frames),
                )
                _replace_dataset(
                    output,
                    "mask/has_bbx_mask",
                    adapted["bbox_valid"],
                    dtype=np.bool_,
                    kwargs=_frame_dataset_kwargs(frames, (2,)),
                )
                _replace_dataset(
                    output,
                    "mask/hand_valid_mask",
                    adapted["filtered_hand_valid"],
                    dtype=np.bool_,
                    kwargs=_frame_dataset_kwargs(frames, (2,)),
                )
                _replace_dataset(
                    output,
                    "kp2d",
                    adapted["kp2d"],
                    dtype=np.float32,
                    kwargs=_frame_dataset_kwargs(frames, (2, 21, 3), max_chunk_frames=64),
                )
                _replace_dataset(
                    output,
                    "condition_mask/has_2d_mask",
                    adapted["has_2d_mask"],
                    dtype=np.bool_,
                    kwargs=_bool_dataset_kwargs(frames),
                )
                _replace_dataset(
                    output,
                    "T_w2c_raw",
                    adapted["T_w2c_raw"],
                    dtype=np.float32,
                    kwargs=_frame_dataset_kwargs(frames, (4, 4)),
                )

                output["mask"].attrs["has_2d"] = False
                meta_group = output.require_group("meta")
                for key in (
                    "bbox_source",
                    "bbox_policy_version",
                    "bbox_rejected_hand_frames",
                    "raw_h5_path",
                    "raw_camera_source",
                    "kp2d_source",
                ):
                    if key in adapted["meta"]:
                        meta_group.attrs[key] = adapted["meta"][key]

                source_stat = spec.source.stat()
                output.attrs["length"] = frames
                output.attrs["dataset_id"] = DATASET_ID
                output.attrs["split"] = SPLIT
                output.attrs["dataset_schema_version"] = V6_SCHEMA
                output.attrs["bbox_schema_version"] = BBOX_SCHEMA
                output.attrs["bbox_source"] = egodex_bbox_source()
                output.attrs["bbox_policy_version"] = EGODEX_BBOX_POLICY_VERSION
                output.attrs["bbox_tight_expansion"] = 1.0
                output.attrs["bbox_model_expansion"] = BBOX_EXPANSION
                output.attrs["bbox_coordinate_space"] = "full_image_pixels"
                output.attrs["bbox_max_size_to_image_ratio"] = (
                    EGODEX_BBOX_MAX_SIZE_TO_IMAGE_RATIO
                )
                output.attrs["contains_f_imgseq"] = False
                output.attrs["contains_imgseq"] = False
                output.attrs["image_path_format"] = "video_frame_uri"
                output.attrs["has_T_w2c_raw"] = True
                output.attrs["raw_extrinsic_name"] = "T_w2c_raw"
                output.attrs["raw_camera_source"] = (
                    "transforms/camera:c2w_sliced_and_inverted"
                )
                output.attrs["kp2d_source"] = (
                    "missing_placeholder_zero_xy_zero_confidence"
                )
                output.attrs["v6_source_h5"] = str(spec.source.resolve())
                output.attrs["v6_source_size"] = int(source_stat.st_size)
                output.attrs["v6_source_mtime_ns"] = int(source_stat.st_mtime_ns)
                output.attrs["camera_normalization_max_abs_delta"] = adapted[
                    "camera_max_abs_delta"
                ]
                if "first_img" in output and output["first_img"].ndim >= 2:
                    output.attrs["image_height"] = int(output["first_img"].shape[0])
                    output.attrs["image_width"] = int(output["first_img"].shape[1])
                output.attrs["v6_complete"] = True
                output.flush()

        os.replace(temporary, spec.output)
    finally:
        if temporary.exists():
            temporary.unlink()

    _validate_egodex_test_output_or_raise(
        spec.output,
        expected_frames=frames,
        source=spec.source,
        camera_atol=camera_atol,
    )
    model_bbox = np.asarray(adapted["model_bbox"], dtype=np.float32)
    bbox_valid = np.asarray(adapted["bbox_valid"], dtype=bool)
    filtered_hand_valid = np.asarray(
        adapted["filtered_hand_valid"], dtype=bool
    )
    return SequenceResult(
        key=spec.key,
        dataset=DATASET_ID,
        split=SPLIT,
        source=str(spec.source),
        output=str(spec.output),
        status="converted",
        frames=frames,
        valid_bbox_slots=int(bbox_valid.sum()),
        invalid_hand_slots=int(
            filtered_hand_valid.size - filtered_hand_valid.sum()
        ),
        source_bbox_mismatch_slots=0,
        image_paths=len(image_paths),
        source_bytes=int(spec.source.stat().st_size),
        output_bytes=int(spec.output.stat().st_size),
        bbox_sha256=bbox_digest(model_bbox),
        missing_image_paths=int(sum(not path for path in image_paths)),
    )


def collect_specs(
    source_dir: Path,
    staging_dir: Path,
    max_files: int | None = None,
) -> list[SequenceSpec]:
    files = sorted(source_dir.glob("*.h5"))
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No HDF5 files found under {source_dir}")
    return [
        SequenceSpec(
            dataset=DATASET_ID,
            split=SPLIT,
            source=source,
            output=staging_dir / source.name,
        )
        for source in files
    ]


def _build_plan(
    specs: Iterable[SequenceSpec],
    *,
    source_dir: Path,
    raw_root: Path,
    video_root: Path,
    output_dir: Path,
    max_files: int | None,
    camera_atol: float,
) -> dict[str, Any]:
    return {
        "schema": "egodex_test_v6_build_plan_v1",
        "dataset_schema": V6_SCHEMA,
        "bbox_schema": BBOX_SCHEMA,
        "bbox_policy_version": EGODEX_BBOX_POLICY_VERSION,
        "source_dir": str(source_dir),
        "raw_root": str(raw_root),
        "video_root": str(video_root),
        "output_dir": str(output_dir),
        "selection": "full" if max_files is None else "limited_smoke",
        "max_files": max_files,
        "camera_atol": camera_atol,
        "files": [
            {
                "name": spec.source.name,
                "size": int(spec.source.stat().st_size),
                "mtime_ns": int(spec.source.stat().st_mtime_ns),
            }
            for spec in specs
        ],
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--camera-atol", type=float, default=DEFAULT_CAMERA_ATOL)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing matching test.building directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print the selected inventory; do not create staging data.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.max_files is not None and args.max_files < 1:
        raise SystemExit("--max-files must be >= 1")
    if not np.isfinite(args.camera_atol) or args.camera_atol <= 0:
        raise SystemExit("--camera-atol must be finite and positive")

    source_dir = args.source_dir.expanduser().resolve()
    raw_root = args.raw_root.expanduser().resolve()
    video_root = args.video_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    staging_dir = output_dir.with_name(f"{output_dir.name}.building")
    for label, path in (
        ("source dir", source_dir),
        ("raw root", raw_root),
        ("video root", video_root),
    ):
        if not path.is_dir():
            raise SystemExit(f"EgoDex {label} does not exist: {path}")

    specs = collect_specs(source_dir, staging_dir, args.max_files)
    total_source_bytes = sum(spec.source.stat().st_size for spec in specs)
    print(f"Source: {source_dir}")
    print(f"Raw/video root: {raw_root} / {video_root}")
    print(f"Output: {output_dir}")
    print(f"Selected files: {len(specs)}")
    print(f"Selected source bytes: {total_source_bytes}")
    if output_dir.exists():
        print("Final output already exists and would not be overwritten.")
    if args.dry_run:
        return 0

    if output_dir.exists():
        raise SystemExit(
            f"Output already exists and will not be overwritten: {output_dir}"
        )
    if (
        args.max_files is not None
        and output_dir == DEFAULT_OUTPUT_DIR.expanduser().resolve()
    ):
        raise SystemExit(
            "--max-files cannot publish to the canonical output; use a separate "
            "--output-dir for smoke tests"
        )

    plan = _build_plan(
        specs,
        source_dir=source_dir,
        raw_root=raw_root,
        video_root=video_root,
        output_dir=output_dir,
        max_files=args.max_files,
        camera_atol=args.camera_atol,
    )
    plan_path = staging_dir / PLAN_NAME
    if staging_dir.exists():
        if not args.resume:
            raise SystemExit(
                f"Staging already exists; pass --resume after inspection: {staging_dir}"
            )
        if not plan_path.is_file():
            raise SystemExit(f"Resume staging has no build plan: {plan_path}")
        existing_plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing_plan != plan:
            raise SystemExit(
                "Resume refused because inputs or build policy differ from the "
                "frozen staging plan"
            )
    else:
        staging_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir.mkdir()
        _write_json_atomic(plan_path, plan)

    progress_path = staging_dir / PROGRESS_NAME
    previous = load_progress(progress_path)
    completed: dict[str, SequenceResult] = {}
    pending: list[SequenceSpec] = []
    for spec in specs:
        old = previous.get(spec.key)
        if old is not None and validate_egodex_test_output(
            spec.output,
            expected_frames=old.frames,
            source=spec.source,
            expected_bbox_digest=old.bbox_sha256,
            camera_atol=args.camera_atol,
        ):
            completed[spec.key] = old
        else:
            pending.append(spec)
    if completed:
        print(
            f"Resuming with {len(completed)} validated files; "
            f"pending={len(pending)}"
        )

    failures: list[str] = []

    def record_result(result: SequenceResult, done_count: int) -> None:
        completed[result.key] = result
        append_progress(progress_path, result)
        if done_count == 1 or done_count % 100 == 0 or done_count == len(pending):
            print(
                f"[{done_count}/{len(pending)}] {result.key}: "
                f"frames={result.frames}, valid_boxes={result.valid_bbox_slots}",
                flush=True,
            )

    convert_kwargs = {
        "raw_root": raw_root,
        "video_root": video_root,
        "camera_atol": args.camera_atol,
    }
    if args.workers == 1:
        for done_count, spec in enumerate(pending, start=1):
            try:
                result = convert_egodex_test_one(spec, **convert_kwargs)
            except Exception as exc:
                failure = f"{spec.key}: {type(exc).__name__}: {exc}"
                failures.append(failure)
                print(f"[ERROR] {failure}", flush=True)
                continue
            record_result(result, done_count)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            future_to_spec = {
                executor.submit(
                    convert_egodex_test_one, spec, **convert_kwargs
                ): spec
                for spec in pending
            }
            for done_count, future in enumerate(
                as_completed(future_to_spec), start=1
            ):
                spec = future_to_spec[future]
                try:
                    result = future.result()
                except Exception as exc:
                    failure = f"{spec.key}: {type(exc).__name__}: {exc}"
                    failures.append(failure)
                    print(f"[ERROR] {failure}", flush=True)
                    continue
                record_result(result, done_count)

    missing = [spec.key for spec in specs if spec.key not in completed]
    if failures or missing:
        print("EgoDex test v6 build is incomplete; staging was preserved.")
        for failure in failures[:20]:
            print(f"  {failure}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more failures")
        return 1

    ordered = [completed[spec.key] for spec in specs]
    inventory = Counter((result.dataset, result.split) for result in ordered)
    manifest_rows = []
    for result in ordered:
        row = asdict(result)
        row["output"] = str(Path(DATASET_ID) / SPLIT / Path(result.output).name)
        manifest_rows.append(row)
    manifest = {
        "schema": "egodex_test_v6_manifest_v1",
        "dataset_schema": V6_SCHEMA,
        "bbox_schema": BBOX_SCHEMA,
        "bbox_policy_version": EGODEX_BBOX_POLICY_VERSION,
        "bbox_model_expansion": BBOX_EXPANSION,
        "created_at": utc_now(),
        "source_dir": str(source_dir),
        "raw_root": str(raw_root),
        "video_root": str(video_root),
        "output_dir": str(output_dir),
        "selection": plan["selection"],
        "max_files": args.max_files,
        "counts": {
            f"{dataset}/{split}": count
            for (dataset, split), count in sorted(inventory.items())
        },
        "total_files": len(ordered),
        "total_frames": int(sum(result.frames for result in ordered)),
        "total_valid_bbox_slots": int(
            sum(result.valid_bbox_slots for result in ordered)
        ),
        "total_missing_image_paths": int(
            sum(result.missing_image_paths for result in ordered)
        ),
        "total_source_bytes": int(sum(result.source_bytes for result in ordered)),
        "total_output_bytes": int(sum(result.output_bytes for result in ordered)),
        "files": manifest_rows,
    }
    _write_json_atomic(staging_dir / MANIFEST_NAME, manifest)

    # Revalidate every result immediately before publishing the split directory.
    for spec, result in zip(specs, ordered, strict=True):
        _validate_egodex_test_output_or_raise(
            spec.output,
            expected_frames=result.frames,
            source=spec.source,
            expected_bbox_digest=result.bbox_sha256,
            camera_atol=args.camera_atol,
        )
    if output_dir.exists():
        raise SystemExit(
            f"Output appeared during the build and will not be overwritten: {output_dir}"
        )
    os.rename(staging_dir, output_dir)
    print(
        f"Published {len(ordered)} files / {manifest['total_frames']} frames "
        f"to {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
