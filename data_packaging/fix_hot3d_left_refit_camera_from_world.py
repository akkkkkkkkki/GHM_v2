#!/usr/bin/env python3
"""Rebuild valid-left HOT3D refit camera translations from world geometry.

The refit world geometry is authoritative. Fitted beta, pose, world translation,
both global orientations, right hands, and invalid slots are preserved exactly.
Only valid-left camera translation and its derived 2D annotations are regenerated.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.fit_hot3d_left_shape_basis import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    canonical_joints,
    make_layers,
)


DEFAULT_REFIT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit/hot3d"
)
DEFAULT_ORIGINAL_V6_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6/hot3d"
)
SCHEMA = "hot3d_left_beta_refit_camera_from_world_v1"
UPSTREAM_SCHEMA = "hot3d_left_beta_corrected_to_legacy_v1"
STRATEGY = (
    "refit_world_geometry_authoritative; target_camera_geometry_equals_"
    "T_w2c_raw_times_refit_world_geometry; valid_left_transl_c_equals_"
    "target_camera_wrist_minus_refit_legacy_zero_translation_camera_wrist; "
    "preserve_transl_w_fitted_beta_pose_and_orientations; regenerate_left_"
    "camera_kp2d_bboxes_and_bbox_mask"
)

HAND_LEFT = 0
HAND_RIGHT = 1
FICLONE = 0x40049409
CHANGED_DATASETS = {
    "mano_params_c/transl",
    "kp2d",
    "bbx_tight_xys",
    "bbx_xys",
    "mask/has_bbx_mask",
}


class OrientationConsistencyError(RuntimeError):
    """Stored world/camera orientations do not agree through T_w2c_raw."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def numeric_sequence_key(path: Path) -> int:
    return int(path.stem.removeprefix("seq_"))


def array_equal(left: np.ndarray, right: np.ndarray) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if left.dtype.kind in "fc":
        return bool(np.array_equal(left, right, equal_nan=True))
    return bool(np.array_equal(left, right))


def dataset_names(h5_file: h5py.File) -> list[str]:
    names: list[str] = []

    def collect(name: str, item: h5py.Dataset | h5py.Group) -> None:
        if isinstance(item, h5py.Dataset):
            names.append(name)

    h5_file.visititems(collect)
    return sorted(names)


def clone_or_copy(source: Path, target: Path, require_reflink: bool) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as source_handle, target.open("xb") as target_handle:
        try:
            fcntl.ioctl(target_handle.fileno(), FICLONE, source_handle.fileno())
            method = "reflink"
        except OSError:
            if require_reflink:
                raise
            source_handle.seek(0)
            shutil.copyfileobj(source_handle, target_handle, length=16 * 1024 * 1024)
            method = "copy"
    shutil.copystat(source, target)
    return method


def decode_geometry(
    layer: Any,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    beta: np.ndarray,
    transl: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    full_pose = np.concatenate([global_orient, hand_pose], axis=-1).astype(np.float32)
    with torch.no_grad():
        output = layer(
            torch.from_numpy(full_pose),
            torch.from_numpy(np.asarray(beta, dtype=np.float32)),
        )
        verts = output.verts
        joints = canonical_joints(output.joints, output.verts)
        if transl is not None:
            offset = torch.from_numpy(np.asarray(transl, dtype=np.float32))[:, None]
            verts = verts + offset
            joints = joints + offset
    return (
        verts.detach().cpu().numpy().astype(np.float32),
        joints.detach().cpu().numpy().astype(np.float32),
    )


def transform_points(T_w2c: np.ndarray, points_w: np.ndarray) -> np.ndarray:
    return (
        np.einsum("fij,fkj->fki", T_w2c[:, :3, :3], points_w)
        + T_w2c[:, None, :3, 3]
    ).astype(np.float32)


def project_points(joints_c: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    if intrinsics.ndim == 2:
        homogeneous = np.einsum("ij,fkj->fki", intrinsics, joints_c)
    elif intrinsics.ndim == 3:
        homogeneous = np.einsum("fij,fkj->fki", intrinsics, joints_c)
    else:
        raise ValueError(f"Unexpected K_fullimg shape: {intrinsics.shape}")
    with np.errstate(divide="ignore", invalid="ignore"):
        return (homogeneous[..., :2] / homogeneous[..., 2:3]).astype(np.float32)


def bboxes_from_projection(
    kp2d: np.ndarray,
    joints_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    finite = np.isfinite(kp2d).all(axis=(-1, -2))
    positive_depth = np.all(joints_c[..., 2] > np.float32(1e-8), axis=-1)
    mins = np.where(np.isfinite(kp2d), kp2d, np.inf).min(axis=1)
    maxs = np.where(np.isfinite(kp2d), kp2d, -np.inf).max(axis=1)
    size = np.max(maxs - mins, axis=-1)
    valid = finite & positive_depth & np.isfinite(size) & (size > 1e-4)
    tight = np.zeros((kp2d.shape[0], 3), dtype=np.float32)
    tight[:, :2] = (mins + maxs) * np.float32(0.5)
    tight[:, 2] = size
    tight[~valid] = 0.0
    model = tight.copy()
    model[:, 2] *= np.float32(1.5)
    return tight, model, valid


def orientation_errors(
    global_orient_w: np.ndarray,
    global_orient_c: np.ndarray,
    T_w2c_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    R_w = Rotation.from_rotvec(np.asarray(global_orient_w, dtype=np.float64)).as_matrix()
    R_c = Rotation.from_rotvec(np.asarray(global_orient_c, dtype=np.float64)).as_matrix()
    expected = np.asarray(T_w2c_raw[:, :3, :3], dtype=np.float64) @ R_w
    relative = np.swapaxes(R_c, -1, -2) @ expected
    angle = Rotation.from_matrix(relative).magnitude()
    matrix_max = np.max(np.abs(R_c - expected), axis=(-1, -2))
    return angle, matrix_max


def max_point_error(left: np.ndarray, right: np.ndarray) -> float:
    if not left.size:
        return 0.0
    return float(np.linalg.norm(left.astype(np.float64) - right, axis=-1).max())


def summarize(values: np.ndarray) -> dict[str, float | int | None]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if not flat.size:
        return {"count": 0, "mean": None, "p95": None, "max": None}
    return {
        "count": int(flat.size),
        "mean": float(flat.mean()),
        "p95": float(np.quantile(flat, 0.95)),
        "max": float(flat.max()),
    }


def frame_mapping_hash(
    split: str,
    sequence: int,
    raw_frame_ids: np.ndarray,
    raw_timestamp_ns: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(SCHEMA.encode("utf-8"))
    digest.update(split.encode("utf-8"))
    digest.update(np.asarray([sequence], dtype="<i8").tobytes())
    digest.update(np.asarray(raw_frame_ids, dtype="<i8").tobytes())
    digest.update(np.asarray(raw_timestamp_ns, dtype="<i8").tobytes())
    return digest.hexdigest()


def validate_source_pair(
    refit: h5py.File,
    original: h5py.File,
    *,
    split: str,
    sequence: int,
) -> tuple[str, str]:
    upstream_schema = str(refit.attrs.get("hot3d_left_beta_refit_schema", ""))
    if upstream_schema != UPSTREAM_SCHEMA:
        raise ValueError(
            f"Expected refit schema {UPSTREAM_SCHEMA!r}, got {upstream_schema!r}"
        )
    beta_mapping_sha256 = str(
        refit.attrs.get("hot3d_left_beta_refit_mapping_sha256", "")
    )
    if len(beta_mapping_sha256) != 64:
        raise ValueError("Refit source has no valid beta mapping SHA-256 attribute")
    for name in (
        "meta/raw_frame_ids",
        "meta/raw_timestamp_ns",
        "T_w2c_raw",
        "mano_params_w/global_orient",
        "mano_params_w/pose",
        "mano_params_c/global_orient",
        "mano_params_c/pose",
    ):
        if not array_equal(np.asarray(refit[name]), np.asarray(original[name])):
            raise ValueError(f"Refit/original-v6 mapping or pose differs: {name}")
    frame_hash = frame_mapping_hash(
        split,
        sequence,
        np.asarray(refit["meta/raw_frame_ids"], dtype=np.int64),
        np.asarray(refit["meta/raw_timestamp_ns"], dtype=np.int64),
    )
    return beta_mapping_sha256, frame_hash


def compute_repair(
    refit: h5py.File,
    original: h5py.File,
    indices: np.ndarray,
    *,
    legacy_layer: Any,
    corrected_layer: Any,
    orientation_tolerance_rad: float,
    world_anchor_tolerance_m: float,
) -> dict[str, Any]:
    T = np.asarray(refit["T_w2c_raw"][indices], dtype=np.float32)
    group_w = refit["mano_params_w"]
    group_c = refit["mano_params_c"]
    go_w = np.asarray(group_w["global_orient"][indices, HAND_LEFT], dtype=np.float32)
    go_c = np.asarray(group_c["global_orient"][indices, HAND_LEFT], dtype=np.float32)
    angle, matrix_error = orientation_errors(go_w, go_c, T)
    if float(angle.max(initial=0.0)) > orientation_tolerance_rad:
        worst = int(np.argmax(angle))
        raise OrientationConsistencyError(
            f"orientation mismatch at frame {int(indices[worst])}: "
            f"{float(angle[worst]):.9g} rad > {orientation_tolerance_rad:.9g} rad"
        )

    verts_w, joints_w = decode_geometry(
        legacy_layer,
        go_w,
        np.asarray(group_w["pose"][indices, HAND_LEFT]),
        np.asarray(group_w["shape"][indices, HAND_LEFT]),
        np.asarray(group_w["transl"][indices, HAND_LEFT]),
    )
    _, original_corrected_joints_w = decode_geometry(
        corrected_layer,
        np.asarray(original["mano_params_w/global_orient"][indices, HAND_LEFT]),
        np.asarray(original["mano_params_w/pose"][indices, HAND_LEFT]),
        np.asarray(original["mano_params_w/shape"][indices, HAND_LEFT]),
        np.asarray(original["mano_params_w/transl"][indices, HAND_LEFT]),
    )
    world_anchor_error = np.linalg.norm(
        joints_w[:, 0].astype(np.float64) - original_corrected_joints_w[:, 0],
        axis=-1,
    )
    if float(world_anchor_error.max(initial=0.0)) >= world_anchor_tolerance_m:
        raise AssertionError(
            "refit world wrist does not preserve corrected original-v6 anchor: "
            f"max={float(world_anchor_error.max()):.9g} m"
        )

    target_verts_c = transform_points(T, verts_w)
    target_joints_c = transform_points(T, joints_w)
    _, zero_joints_c = decode_geometry(
        legacy_layer,
        go_c,
        np.asarray(group_c["pose"][indices, HAND_LEFT]),
        np.asarray(group_c["shape"][indices, HAND_LEFT]),
        None,
    )
    new_transl_c = (target_joints_c[:, 0] - zero_joints_c[:, 0]).astype(np.float32)
    verts_c, joints_c = decode_geometry(
        legacy_layer,
        go_c,
        np.asarray(group_c["pose"][indices, HAND_LEFT]),
        np.asarray(group_c["shape"][indices, HAND_LEFT]),
        new_transl_c,
    )
    old_transl_c = np.asarray(group_c["transl"][indices, HAND_LEFT], dtype=np.float32)
    old_translation_delta = np.linalg.norm(
        new_transl_c.astype(np.float64) - old_transl_c, axis=-1
    )
    kp2d = project_points(joints_c, np.asarray(refit["K_fullimg"], dtype=np.float32))
    tight, model, bbox_valid = bboxes_from_projection(kp2d, joints_c)
    return {
        "new_transl_c": new_transl_c,
        "kp2d": kp2d,
        "tight": tight,
        "model": model,
        "bbox_valid": bbox_valid,
        "target_verts_c": target_verts_c,
        "target_joints_c": target_joints_c,
        "verts_c": verts_c,
        "joints_c": joints_c,
        "orientation_angle": angle,
        "orientation_matrix_error": matrix_error,
        "world_anchor_error": world_anchor_error,
        "old_translation_delta": old_translation_delta,
    }


def validate_output(
    refit_path: Path,
    output_path: Path,
    *,
    indices: np.ndarray,
    repair: dict[str, Any],
) -> dict[str, Any]:
    with h5py.File(refit_path, "r") as refit, h5py.File(output_path, "r") as output:
        if dataset_names(refit) != dataset_names(output):
            raise AssertionError("Dataset key set changed")
        valid = np.asarray(refit["mask/hand_valid_mask"][:, HAND_LEFT], dtype=bool)
        for name in dataset_names(refit):
            before = np.asarray(refit[name])
            after = np.asarray(output[name])
            if name not in CHANGED_DATASETS:
                if not array_equal(before, after):
                    raise AssertionError(f"Non-target dataset changed: {name}")
            elif before.ndim >= 2 and before.shape[1] == 2:
                if not array_equal(before[:, HAND_RIGHT], after[:, HAND_RIGHT]):
                    raise AssertionError(f"Right hand changed: {name}")
                if not array_equal(before[~valid, HAND_LEFT], after[~valid, HAND_LEFT]):
                    raise AssertionError(f"Invalid-left slots changed: {name}")

        kp_actual = np.asarray(output["kp2d"][indices, HAND_LEFT, :, :2])
        kp_error = float(
            np.max(np.abs(kp_actual.astype(np.float64) - repair["kp2d"]), initial=0.0)
        )
        if not np.array_equal(
            np.asarray(output["mask/has_bbx_mask"][indices, HAND_LEFT], dtype=bool),
            repair["bbox_valid"],
        ):
            raise AssertionError("has_bbx_mask differs from final camera geometry")
        if not np.allclose(
            output["bbx_tight_xys"][indices, HAND_LEFT],
            repair["tight"],
            rtol=0.0,
            atol=2e-4,
        ):
            raise AssertionError("bbx_tight_xys differs from final camera geometry")
        if not np.allclose(
            output["bbx_xys"][indices, HAND_LEFT],
            repair["model"],
            rtol=0.0,
            atol=2e-4,
        ):
            raise AssertionError("bbx_xys differs from final camera geometry")
        metrics = {
            "world_to_camera_wrist_max_m": max_point_error(
                repair["target_joints_c"][:, :1], repair["joints_c"][:, :1]
            ),
            "world_to_camera_joint_max_m": max_point_error(
                repair["target_joints_c"], repair["joints_c"]
            ),
            "world_to_camera_vertex_max_m": max_point_error(
                repair["target_verts_c"], repair["verts_c"]
            ),
            "corrected_original_world_wrist_anchor_max_m": float(
                repair["world_anchor_error"].max(initial=0.0)
            ),
            "kp2d_projection_max_px": kp_error,
        }
        limits = {
            "world_to_camera_wrist_max_m": 1e-5,
            "world_to_camera_joint_max_m": 1e-5,
            "world_to_camera_vertex_max_m": 1e-5,
            "corrected_original_world_wrist_anchor_max_m": 1e-6,
            "kp2d_projection_max_px": 1e-5,
        }
        for name, limit in limits.items():
            if metrics[name] >= limit:
                raise AssertionError(
                    f"{name}={metrics[name]:.9g} does not satisfy < {limit:.9g}"
                )
        return metrics


def convert_one(
    refit_path: Path,
    original_v6_path: Path,
    target_path: Path,
    *,
    split: str,
    legacy_layer: Any,
    corrected_layer: Any,
    orientation_tolerance_rad: float = 1e-5,
    world_anchor_tolerance_m: float = 1e-6,
    require_reflink: bool = False,
) -> dict[str, Any]:
    if target_path.exists():
        raise FileExistsError(f"Refusing to overwrite output: {target_path}")
    sequence = numeric_sequence_key(refit_path)
    temporary = target_path.with_name(f".{target_path.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    clone_method: str | None = None
    try:
        with h5py.File(refit_path, "r") as refit, h5py.File(
            original_v6_path, "r"
        ) as original:
            beta_hash, frame_hash = validate_source_pair(
                refit, original, split=split, sequence=sequence
            )
            valid = np.asarray(refit["mask/hand_valid_mask"][:, HAND_LEFT], dtype=bool)
            indices = np.flatnonzero(valid)
            repair = None
            if indices.size:
                repair = compute_repair(
                    refit,
                    original,
                    indices,
                    legacy_layer=legacy_layer,
                    corrected_layer=corrected_layer,
                    orientation_tolerance_rad=orientation_tolerance_rad,
                    world_anchor_tolerance_m=world_anchor_tolerance_m,
                )

        clone_method = clone_or_copy(
            refit_path, temporary, require_reflink=require_reflink
        )
        with h5py.File(temporary, "r+") as output:
            if indices.size and repair is not None:
                output["mano_params_c/transl"][indices, HAND_LEFT] = repair[
                    "new_transl_c"
                ]
                output["kp2d"][indices, HAND_LEFT, :, :2] = repair["kp2d"]
                output["bbx_tight_xys"][indices, HAND_LEFT] = repair["tight"]
                output["bbx_xys"][indices, HAND_LEFT] = repair["model"]
                output["mask/has_bbx_mask"][indices, HAND_LEFT] = repair[
                    "bbox_valid"
                ]
            output.attrs["hot3d_left_camera_fix_schema"] = SCHEMA
            output.attrs["hot3d_left_camera_fix_strategy"] = STRATEGY
            output.attrs["hot3d_left_camera_fix_refit_source_h5"] = str(
                refit_path.resolve()
            )
            output.attrs["hot3d_left_camera_fix_original_v6_source_h5"] = str(
                original_v6_path.resolve()
            )
            output.attrs["hot3d_left_camera_fix_beta_mapping_sha256"] = beta_hash
            output.attrs["hot3d_left_camera_fix_frame_mapping_sha256"] = frame_hash
            output.attrs["hot3d_left_camera_fix_valid_left_frames"] = int(indices.size)
            output.attrs["hot3d_left_camera_fix_generated_at"] = utc_now()
            output.attrs["hot3d_left_camera_fix_complete"] = True
            output.flush()

        if indices.size and repair is not None:
            validation = validate_output(
                refit_path, temporary, indices=indices, repair=repair
            )
        else:
            validation = {
                "world_to_camera_wrist_max_m": 0.0,
                "world_to_camera_joint_max_m": 0.0,
                "world_to_camera_vertex_max_m": 0.0,
                "corrected_original_world_wrist_anchor_max_m": 0.0,
                "kp2d_projection_max_px": 0.0,
            }
        target_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, target_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    return {
        "split": split,
        "sequence": sequence,
        "refit_source": str(refit_path.resolve()),
        "original_v6_source": str(original_v6_path.resolve()),
        "output": str(target_path.resolve()),
        "clone_method": clone_method,
        "beta_mapping_sha256": beta_hash,
        "frame_mapping_sha256": frame_hash,
        "valid_left_frames": int(indices.size),
        "existing_orientation_error_rad": (
            summarize(repair["orientation_angle"]) if repair is not None else summarize([])
        ),
        "old_to_new_transl_c_delta_m": (
            summarize(repair["old_translation_delta"])
            if repair is not None
            else summarize([])
        ),
        "validation": validation,
    }


def parse_items(tokens: list[str]) -> list[tuple[str, int]]:
    items: list[tuple[str, int]] = []
    for token in tokens:
        try:
            split, raw_sequence = token.split(":", 1)
            sequence = int(raw_sequence)
        except ValueError as error:
            raise ValueError(f"Invalid item {token!r}; expected SPLIT:SEQUENCE") from error
        if split not in {"train", "test"} or sequence < 0:
            raise ValueError(f"Invalid item {token!r}; expected train:N or test:N")
        items.append((split, sequence))
    return items


def selected_sources(
    refit_root: Path,
    splits: list[str],
    items: list[str] | None,
    limit: int | None,
) -> list[tuple[str, Path]]:
    if items:
        selected = [
            (split, refit_root / split / f"seq_{sequence}.h5")
            for split, sequence in parse_items(items)
        ]
    else:
        selected = []
        for split in splits:
            selected.extend(
                (split, path)
                for path in sorted(
                    (refit_root / split).glob("seq_*.h5"), key=numeric_sequence_key
                )
            )
    if limit is not None:
        selected = selected[:limit]
    for _, path in selected:
        if not path.is_file():
            raise FileNotFoundError(path)
    return selected


def safe_output_root(path: Path, allow_outside_tmp: bool) -> Path:
    resolved = path.expanduser().resolve()
    if not allow_outside_tmp and not resolved.is_relative_to(Path("/tmp")):
        raise ValueError(
            "Output must be under /tmp unless --allow-output-outside-tmp is explicit"
        )
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit-root", type=Path, default=DEFAULT_REFIT_ROOT)
    parser.add_argument(
        "--original-v6-root", type=Path, default=DEFAULT_ORIGINAL_V6_ROOT
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "test"), default=["train", "test"]
    )
    parser.add_argument("--items", nargs="+", help="Exact items, e.g. test:222")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--orientation-tolerance-rad", type=float, default=1e-5)
    parser.add_argument("--world-anchor-tolerance-m", type=float, default=1e-6)
    parser.add_argument("--require-reflink", action="store_true")
    parser.add_argument("--allow-output-outside-tmp", action="store_true")
    args = parser.parse_args()

    refit_root = args.refit_root.expanduser().resolve()
    original_root = args.original_v6_root.expanduser().resolve()
    output_root = safe_output_root(args.output_root, args.allow_output_outside_tmp)
    if output_root in {refit_root, original_root}:
        raise ValueError("Output root must not overwrite an input root")
    if output_root.is_relative_to(refit_root) or output_root.is_relative_to(
        original_root
    ):
        raise ValueError("Output root must be independent of both input roots")
    sources = selected_sources(refit_root, args.splits, args.items, args.limit)
    if not sources:
        raise RuntimeError("No HDF5 sources selected")

    legacy_layer, corrected_layer = make_layers(args.mano_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for position, (split, refit_path) in enumerate(sources, start=1):
        original_path = original_root / split / refit_path.name
        target_path = output_root / split / refit_path.name
        try:
            if not original_path.is_file():
                raise FileNotFoundError(original_path)
            row = convert_one(
                refit_path,
                original_path,
                target_path,
                split=split,
                legacy_layer=legacy_layer,
                corrected_layer=corrected_layer,
                orientation_tolerance_rad=args.orientation_tolerance_rad,
                world_anchor_tolerance_m=args.world_anchor_tolerance_m,
                require_reflink=args.require_reflink,
            )
            rows.append(row)
            metrics = row["validation"]
            print(
                f"[hot3d-left-camera-fix] {position}/{len(sources)} "
                f"{split}/{refit_path.name} valid_left={row['valid_left_frames']} "
                f"wrist={metrics['world_to_camera_wrist_max_m']:.3g}m "
                f"joints={metrics['world_to_camera_joint_max_m']:.3g}m "
                f"verts={metrics['world_to_camera_vertex_max_m']:.3g}m",
                flush=True,
            )
        except Exception as error:
            failures.append(
                {
                    "split": split,
                    "sequence": numeric_sequence_key(refit_path),
                    "refit_source": str(refit_path),
                    "original_v6_source": str(original_path),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            print(
                f"[hot3d-left-camera-fix] FAILED {split}/{refit_path.name}: "
                f"{type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )

    manifest = {
        "schema": SCHEMA,
        "generated_at": utc_now(),
        "passed": not failures and len(rows) == len(sources),
        "strategy": STRATEGY,
        "refit_source_root": str(refit_root),
        "original_v6_source_root": str(original_root),
        "output_root": str(output_root),
        "upstream_schema": UPSTREAM_SCHEMA,
        "changed_datasets": sorted(CHANGED_DATASETS),
        "mapping_hash_kind": (
            "sha256(schema,split,sequence,meta/raw_frame_ids,meta/raw_timestamp_ns)"
        ),
        "orientation_policy": (
            "verify R_c == R_w2c_raw @ R_w; fail and never modify orientations"
        ),
        "acceptance_limits": {
            "world_to_camera_wrist_max_m": "<1e-5",
            "world_to_camera_joint_max_m": "<1e-5",
            "world_to_camera_vertex_max_m": "<1e-5",
            "corrected_original_world_wrist_anchor_max_m": "<1e-6",
            "kp2d_projection_max_px": "<1e-5",
        },
        "selected_files": len(sources),
        "completed_files": len(rows),
        "failure_count": len(failures),
        "results": rows,
        "failures": failures,
    }
    manifest_path = output_root / "_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[hot3d-left-camera-fix] wrote {manifest_path}")
    if failures:
        raise SystemExit(f"Camera fix failed for {len(failures)} file(s)")


if __name__ == "__main__":
    main()
