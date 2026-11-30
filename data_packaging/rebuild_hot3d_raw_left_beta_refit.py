#!/usr/bin/env python3
"""Rebuild HOT3D raw packages with the legacy/common70 left-hand refit betas.

The HOT3D raw builder currently stores a newly derived linear left-beta
conversion.  Earlier training/evaluation packages used a different set of
left-hand refit betas.  The original mapping JSON is no longer present, but its
nine outputs are recoverable without ambiguity from the completed legacy HDF5
packages.  This script recovers that mapping and applies it to an independent
copy of the raw packages.

Changing MANO beta also changes the beta-dependent root pivot.  Merely replacing
``shape`` would therefore move the physical hand.  For each valid left hand we
preserve the source raw world-space wrist, recompute ``transl_w``, derive the
camera-space wrist through ``T_w2c_raw``, and recompute ``transl_c``.  Camera
keypoints and GT bboxes are regenerated only for slots that were already marked
visually valid; off-image/invalid visual slots stay zero and stay invalid.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.fit_hot3d_left_shape_basis import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    beta_key,
    canonical_joints,
    make_layers,
)


DEFAULT_SOURCE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/hot3d_raw/main/train"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/hot3d_raw/main_legacy_beta_refit_v1/train"
)
DEFAULT_REFERENCE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/"
    "hot3d"
)
DEFAULT_MAPPING_CACHE = Path(
    "/inspire/hdd/global_user/ky26130/hot3d_raw/manifests/"
    "legacy_common70_left_beta_mapping_v1.json"
)
SCHEMA = "hot3d_raw_left_beta_match_legacy_refit_v1"
REFERENCE_SCHEMA = "hot3d_left_beta_corrected_to_legacy_v1"
HAND_LEFT = 0
FICLONE = 0x40049409


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def decode_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def numeric_sequence_key(path: Path) -> int:
    return int(path.stem.removeprefix("seq_"))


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


def recover_reference_mapping(
    reference_root: Path,
) -> tuple[dict[str, np.ndarray], str, str, dict[str, int]]:
    """Recover shape_key -> stored refit beta from completed legacy HDF5 files."""
    mapping: dict[str, np.ndarray] = {}
    counts: Counter[str] = Counter()
    upstream_hashes: set[str] = set()
    files = [
        path
        for split in ("train", "test")
        for path in sorted((reference_root / split).glob("seq_*.h5"))
    ]
    if not files:
        raise RuntimeError(f"No legacy reference HDF5 files found in {reference_root}")

    for path in files:
        with h5py.File(path, "r") as h5_file:
            schema = decode_text(
                h5_file.attrs.get("hot3d_left_beta_refit_schema", "")
            )
            complete = bool(
                h5_file.attrs.get("hot3d_left_beta_refit_complete", False)
            )
            if schema != REFERENCE_SCHEMA or not complete:
                raise RuntimeError(
                    f"{path}: incomplete/unexpected reference refit metadata: "
                    f"schema={schema!r} complete={complete}"
                )
            upstream_hashes.add(
                decode_text(
                    h5_file.attrs.get(
                        "hot3d_left_beta_refit_mapping_sha256", ""
                    )
                )
            )
            key = decode_text(
                h5_file.attrs.get("hot3d_left_beta_refit_shape_key", "")
            )
            if key == "no_valid_left_hand":
                continue
            valid = np.asarray(
                h5_file["mask/hand_valid_mask"][:, HAND_LEFT], dtype=bool
            )
            indices = np.flatnonzero(valid)
            if not indices.size:
                raise RuntimeError(f"{path}: refit shape key exists but left hand is invalid")
            shapes = np.asarray(
                h5_file["mano_params_w/shape"][indices, HAND_LEFT],
                dtype=np.float32,
            )
            beta = shapes[0]
            if not np.allclose(shapes, beta[None], rtol=0.0, atol=2e-5):
                raise RuntimeError(f"{path}: reference left beta varies within sequence")
            if key in mapping and not np.allclose(
                mapping[key], beta, rtol=0.0, atol=2e-5
            ):
                raise RuntimeError(f"{path}: conflicting recovered beta for {key}")
            mapping[key] = beta.copy()
            counts[key] += 1

    upstream_hashes.discard("")
    if len(mapping) != 9:
        raise RuntimeError(
            f"Expected 9 recovered HOT3D left beta mappings, got {len(mapping)}"
        )
    if len(upstream_hashes) != 1:
        raise RuntimeError(
            f"Expected one upstream beta mapping hash, got {sorted(upstream_hashes)}"
        )

    digest = hashlib.sha256()
    for key in sorted(mapping):
        digest.update(key.encode("ascii"))
        digest.update(np.asarray(mapping[key], dtype="<f4").tobytes())
    return mapping, next(iter(upstream_hashes)), digest.hexdigest(), dict(counts)


def load_or_recover_reference_mapping(
    reference_root: Path,
    cache_path: Path,
) -> tuple[dict[str, np.ndarray], str, str, dict[str, int]]:
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("schema") != "legacy_common70_left_beta_mapping_cache_v1":
            raise RuntimeError(f"Unexpected mapping cache schema in {cache_path}")
        if Path(payload["reference_root"]).resolve() != reference_root.resolve():
            raise RuntimeError(
                f"Mapping cache reference root differs from requested root: {cache_path}"
            )
        mapping = {
            key: np.asarray(beta, dtype=np.float32)
            for key, beta in payload["mapping"].items()
        }
        if len(mapping) != 9 or any(beta.shape != (10,) for beta in mapping.values()):
            raise RuntimeError(f"Invalid mapping payload in {cache_path}")
        digest = hashlib.sha256()
        for key in sorted(mapping):
            digest.update(key.encode("ascii"))
            digest.update(np.asarray(mapping[key], dtype="<f4").tobytes())
        recovered_sha = digest.hexdigest()
        if recovered_sha != payload["recovered_mapping_sha256"]:
            raise RuntimeError(f"Mapping cache hash mismatch in {cache_path}")
        return (
            mapping,
            str(payload["upstream_mapping_sha256"]),
            recovered_sha,
            {str(key): int(value) for key, value in payload["reference_shape_counts"].items()},
        )

    mapping, upstream_sha, recovered_sha, counts = recover_reference_mapping(
        reference_root
    )
    payload = {
        "schema": "legacy_common70_left_beta_mapping_cache_v1",
        "generated_at": utc_now(),
        "reference_root": str(reference_root.resolve()),
        "upstream_mapping_sha256": upstream_sha,
        "recovered_mapping_sha256": recovered_sha,
        "reference_shape_counts": counts,
        "mapping": {
            key: [float(value) for value in mapping[key]] for key in sorted(mapping)
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(f".{cache_path.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if cache_path.exists():
            raise FileExistsError(f"Refusing to overwrite mapping cache: {cache_path}")
        os.replace(temporary, cache_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return mapping, upstream_sha, recovered_sha, counts


def decode_geometry(
    layer: Any,
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    beta: np.ndarray,
    transl: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    device = layer.th_v_template.device
    theta = torch.from_numpy(
        np.concatenate([global_orient, hand_pose], axis=-1).astype(np.float32)
    ).to(device)
    betas = torch.from_numpy(np.asarray(beta, dtype=np.float32)).to(device)
    with torch.no_grad():
        output = layer(theta, betas)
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


def project_points(points_c: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    if intrinsics.ndim == 2:
        uvw = np.einsum("ij,fkj->fki", intrinsics, points_c)
    elif intrinsics.ndim == 3:
        uvw = np.einsum("fij,fkj->fki", intrinsics, points_c)
    else:
        raise ValueError(f"Unexpected K_fullimg shape: {intrinsics.shape}")
    with np.errstate(divide="ignore", invalid="ignore"):
        return (uvw[..., :2] / uvw[..., 2:3]).astype(np.float32)


def bboxes_from_projection(
    kp2d: np.ndarray,
    joints_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    finite = np.isfinite(kp2d).all(axis=(-1, -2))
    positive_depth = np.all(joints_c[..., 2] > np.float32(1e-8), axis=-1)
    mins = np.where(np.isfinite(kp2d), kp2d, np.inf).min(axis=1)
    maxs = np.where(np.isfinite(kp2d), kp2d, -np.inf).max(axis=1)
    side = np.max(maxs - mins, axis=-1)
    valid = finite & positive_depth & np.isfinite(side) & (side > 1e-4)
    tight = np.zeros((kp2d.shape[0], 3), dtype=np.float32)
    tight[:, :2] = (mins + maxs) * np.float32(0.5)
    tight[:, 2] = side
    tight[~valid] = 0.0
    model = tight.copy()
    model[:, 2] *= np.float32(1.5)
    return tight, model, valid


def max_point_error(left: np.ndarray, right: np.ndarray) -> float:
    if not left.size:
        return 0.0
    return float(np.linalg.norm(left - right, axis=-1).max())


def validate_raw_source(h5_file: h5py.File, source: Path) -> None:
    required = (
        "K_fullimg",
        "T_w2c_raw",
        "kp2d",
        "bbx_tight_xys",
        "bbx_xys",
        "mask/hand_valid_mask",
        "mask/has_bbx_mask",
        "meta/official_mano_shape",
        "mano_params_w/global_orient",
        "mano_params_w/pose",
        "mano_params_w/shape",
        "mano_params_w/transl",
        "mano_params_c/global_orient",
        "mano_params_c/pose",
        "mano_params_c/shape",
        "mano_params_c/transl",
    )
    missing = [name for name in required if name not in h5_file]
    if missing:
        raise KeyError(f"{source}: missing datasets {missing}")
    if decode_text(h5_file.attrs.get("dataset_id", "")) != "hot3d":
        raise RuntimeError(f"{source}: dataset_id is not hot3d")
    if decode_text(h5_file.attrs.get("hot3d_left_beta_schema", "")) != (
        "corrected_to_legacy_linear_v1"
    ):
        raise RuntimeError(
            f"{source}: unexpected source hot3d_left_beta_schema="
            f"{h5_file.attrs.get('hot3d_left_beta_schema')!r}"
        )


def convert_one(
    source: Path,
    target: Path,
    *,
    mapping: dict[str, np.ndarray],
    upstream_mapping_sha256: str,
    recovered_mapping_sha256: str,
    reference_root: Path,
    legacy_layer: Any,
    require_reflink: bool,
) -> dict[str, Any]:
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()

    with h5py.File(source, "r") as source_file:
        validate_raw_source(source_file, source)
        valid = np.asarray(
            source_file["mask/hand_valid_mask"][:, HAND_LEFT], dtype=bool
        )
        visual_valid = valid & np.asarray(
            source_file["mask/has_bbx_mask"][:, HAND_LEFT], dtype=bool
        )
        indices = np.flatnonzero(valid)
        visual_indices = np.flatnonzero(visual_valid)
        invisible_indices = np.flatnonzero(valid & ~visual_valid)

        if indices.size:
            official_shapes = np.asarray(
                source_file["meta/official_mano_shape"][indices, HAND_LEFT],
                dtype=np.float32,
            )
            official_beta = official_shapes[0]
            if not np.allclose(
                official_shapes, official_beta[None], rtol=0.0, atol=2e-5
            ):
                raise RuntimeError(f"{source}: official left beta varies within sequence")
            key = beta_key(official_beta)
            if key not in mapping:
                raise KeyError(f"{source}: no recovered legacy refit beta for {key}")
            target_beta = mapping[key]

            current_shapes = np.asarray(
                source_file["mano_params_w/shape"][indices, HAND_LEFT],
                dtype=np.float32,
            )
            current_beta = current_shapes[0]
            if not np.allclose(
                current_shapes, current_beta[None], rtol=0.0, atol=2e-5
            ):
                raise RuntimeError(f"{source}: current left beta varies within sequence")
            target_betas = np.repeat(target_beta[None], indices.size, axis=0)

            go_w = np.asarray(
                source_file["mano_params_w/global_orient"][indices, HAND_LEFT],
                dtype=np.float32,
            )
            go_c = np.asarray(
                source_file["mano_params_c/global_orient"][indices, HAND_LEFT],
                dtype=np.float32,
            )
            pose_w = np.asarray(
                source_file["mano_params_w/pose"][indices, HAND_LEFT],
                dtype=np.float32,
            )
            pose_c = np.asarray(
                source_file["mano_params_c/pose"][indices, HAND_LEFT],
                dtype=np.float32,
            )
            transl_w_old = np.asarray(
                source_file["mano_params_w/transl"][indices, HAND_LEFT],
                dtype=np.float32,
            )
            transl_c_old = np.asarray(
                source_file["mano_params_c/transl"][indices, HAND_LEFT],
                dtype=np.float32,
            )
            T = np.asarray(source_file["T_w2c_raw"][indices], dtype=np.float32)

            # A single larger MANO call is substantially faster than four
            # small calls on the shared CPU host.  The four contiguous blocks
            # are source-world, source-camera, target-world, target-camera.
            batch_verts, batch_joints = decode_geometry(
                legacy_layer,
                np.concatenate([go_w, go_c, go_w, go_c], axis=0),
                np.concatenate([pose_w, pose_c, pose_w, pose_c], axis=0),
                np.concatenate(
                    [current_shapes, current_shapes, target_betas, target_betas],
                    axis=0,
                ),
            )
            source_joints_w0, source_joints_c0, target_joints_w0, target_joints_c0 = (
                np.split(batch_joints, 4, axis=0)
            )
            _, _, target_verts_w0, target_verts_c0 = np.split(
                batch_verts, 4, axis=0
            )
            source_joints_w = source_joints_w0 + transl_w_old[:, None]
            source_joints_c = source_joints_c0 + transl_c_old[:, None]

            source_wrist_w = source_joints_w[:, 0]
            target_wrist_c = transform_points(T, source_joints_w[:, :1])[:, 0]
            transl_w_new = (source_wrist_w - target_joints_w0[:, 0]).astype(
                np.float32
            )
            transl_c_new = (target_wrist_c - target_joints_c0[:, 0]).astype(
                np.float32
            )
            target_verts_w = target_verts_w0 + transl_w_new[:, None]
            target_joints_w = target_joints_w0 + transl_w_new[:, None]
            target_verts_c = target_verts_c0 + transl_c_new[:, None]
            target_joints_c = target_joints_c0 + transl_c_new[:, None]
            expected_verts_c = transform_points(T, target_verts_w)
            expected_joints_c = transform_points(T, target_joints_w)

            kp2d_all = project_points(
                target_joints_c, np.asarray(source_file["K_fullimg"], dtype=np.float32)
            )
            tight_all, model_all, bbox_valid_all = bboxes_from_projection(
                kp2d_all, target_joints_c
            )
            visual_positions = np.flatnonzero(visual_valid[indices])
            if not bool(bbox_valid_all[visual_positions].all()):
                bad_frames = indices[visual_positions[~bbox_valid_all[visual_positions]]]
                raise RuntimeError(
                    f"{source}: refit invalidated existing visual bboxes at frames "
                    f"{bad_frames[:10].tolist()}"
                )
        else:
            key = "no_valid_left_hand"
            current_beta = np.zeros(10, dtype=np.float32)
            target_beta = np.zeros(10, dtype=np.float32)
            transl_w_new = np.empty((0, 3), dtype=np.float32)
            transl_c_new = np.empty((0, 3), dtype=np.float32)
            kp2d_all = np.empty((0, 21, 2), dtype=np.float32)
            tight_all = np.empty((0, 3), dtype=np.float32)
            model_all = np.empty((0, 3), dtype=np.float32)
            source_joints_w = np.empty((0, 21, 3), dtype=np.float32)
            source_joints_c = np.empty((0, 21, 3), dtype=np.float32)
            target_joints_w = np.empty((0, 21, 3), dtype=np.float32)
            target_joints_c = np.empty((0, 21, 3), dtype=np.float32)
            expected_joints_c = np.empty((0, 21, 3), dtype=np.float32)
            target_verts_c = np.empty((0, 778, 3), dtype=np.float32)
            expected_verts_c = np.empty((0, 778, 3), dtype=np.float32)

    clone_method: str | None = None
    try:
        clone_method = clone_or_copy(
            source, temporary, require_reflink=require_reflink
        )
        with h5py.File(temporary, "r+") as output:
            if indices.size:
                output["mano_params_w/shape"][indices, HAND_LEFT] = target_betas
                output["mano_params_c/shape"][indices, HAND_LEFT] = target_betas
                output["mano_params_w/transl"][indices, HAND_LEFT] = transl_w_new
                output["mano_params_c/transl"][indices, HAND_LEFT] = transl_c_new

                positions_by_frame = {int(frame): pos for pos, frame in enumerate(indices)}
                visual_positions = np.asarray(
                    [positions_by_frame[int(frame)] for frame in visual_indices],
                    dtype=np.int64,
                )
                output["kp2d"][visual_indices, HAND_LEFT, :, :2] = kp2d_all[
                    visual_positions
                ]
                output["bbx_tight_xys"][visual_indices, HAND_LEFT] = tight_all[
                    visual_positions
                ]
                output["bbx_xys"][visual_indices, HAND_LEFT] = model_all[
                    visual_positions
                ]

                # Keep the deliberate invalid-visual-slot patch intact.
                output["kp2d"][invisible_indices, HAND_LEFT] = np.zeros(
                    (invisible_indices.size, 21, 2), dtype=np.float32
                )
                output["bbx_tight_xys"][invisible_indices, HAND_LEFT] = np.zeros(
                    (invisible_indices.size, 3), dtype=np.float32
                )
                output["bbx_xys"][invisible_indices, HAND_LEFT] = np.zeros(
                    (invisible_indices.size, 3), dtype=np.float32
                )

            output.attrs["hot3d_left_beta_source_schema"] = decode_text(
                output.attrs.get("hot3d_left_beta_schema", "")
            )
            output.attrs["hot3d_left_beta_schema"] = (
                "legacy_common70_refit_recovered_v1"
            )
            output.attrs["hot3d_raw_left_beta_refit_schema"] = SCHEMA
            output.attrs["hot3d_raw_left_beta_refit_strategy"] = (
                "recover exact nine legacy/common70 refit betas from completed HDF5; "
                "preserve source raw world wrist; derive camera wrist with T_w2c_raw; "
                "recompute left transl_w/transl_c and valid-visual kp2d/bboxes; "
                "preserve invalid visual slots"
            )
            output.attrs["hot3d_raw_left_beta_refit_shape_key"] = key
            output.attrs["hot3d_raw_left_beta_refit_upstream_mapping_sha256"] = (
                upstream_mapping_sha256
            )
            output.attrs["hot3d_raw_left_beta_refit_recovered_mapping_sha256"] = (
                recovered_mapping_sha256
            )
            output.attrs["hot3d_raw_left_beta_refit_reference_root"] = str(
                reference_root.resolve()
            )
            output.attrs["hot3d_raw_left_beta_refit_source_h5"] = str(source.resolve())
            output.attrs["hot3d_raw_left_beta_refit_valid_left_frames"] = int(
                indices.size
            )
            output.attrs["hot3d_raw_left_beta_refit_generated_at"] = utc_now()
            output.attrs["hot3d_raw_left_beta_refit_complete"] = True
            output.flush()

        # Read back the critical fields before publishing the temporary file.
        with h5py.File(temporary, "r") as output:
            if indices.size:
                stored_beta_w = np.asarray(
                    output["mano_params_w/shape"][indices, HAND_LEFT]
                )
                stored_beta_c = np.asarray(
                    output["mano_params_c/shape"][indices, HAND_LEFT]
                )
                if not np.array_equal(stored_beta_w, stored_beta_c):
                    raise AssertionError(f"{source}: stored world/camera betas differ")
                if not np.allclose(
                    stored_beta_w, target_beta[None], rtol=0.0, atol=1e-7
                ):
                    raise AssertionError(f"{source}: stored beta differs from target")
                if invisible_indices.size:
                    for name in ("kp2d", "bbx_tight_xys", "bbx_xys"):
                        values = np.asarray(output[name][invisible_indices, HAND_LEFT])
                        if np.any(values != 0):
                            raise AssertionError(
                                f"{source}: invalid visual slots are nonzero in {name}"
                            )

        wrist_preservation_max_m = max_point_error(
            source_joints_w[:, :1], target_joints_w[:, :1]
        )
        world_to_camera_joint_max_m = max_point_error(
            expected_joints_c, target_joints_c
        )
        world_to_camera_vertex_max_m = max_point_error(
            expected_verts_c, target_verts_c
        )
        source_world_to_camera_joint_max_m = max_point_error(
            transform_points(T, source_joints_w) if indices.size else source_joints_c,
            source_joints_c,
        )
        limits = {
            "wrist_preservation_max_m": (wrist_preservation_max_m, 1e-6),
            "world_to_camera_joint_max_m": (world_to_camera_joint_max_m, 2e-5),
            "world_to_camera_vertex_max_m": (world_to_camera_vertex_max_m, 2e-5),
        }
        for name, (value, limit) in limits.items():
            if value >= limit:
                raise AssertionError(
                    f"{source}: {name}={value:.9g} does not satisfy < {limit:.9g}"
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()

    beta_delta_l2 = float(np.linalg.norm(target_beta - current_beta))
    return {
        "sequence": numeric_sequence_key(source),
        "source": str(source.resolve()),
        "output": str(target.resolve()),
        "shape_key": key,
        "valid_left_frames": int(indices.size),
        "visual_left_frames": int(visual_indices.size),
        "invisible_left_frames": int(invisible_indices.size),
        "clone_method": clone_method,
        "beta_delta_l2": beta_delta_l2,
        "wrist_preservation_max_m": wrist_preservation_max_m,
        "world_to_camera_joint_max_m": world_to_camera_joint_max_m,
        "world_to_camera_vertex_max_m": world_to_camera_vertex_max_m,
        "source_world_to_camera_joint_max_m": source_world_to_camera_joint_max_m,
    }


def validate_existing(path: Path, recovered_mapping_sha256: str) -> bool:
    try:
        with h5py.File(path, "r") as h5_file:
            return (
                decode_text(
                    h5_file.attrs.get("hot3d_raw_left_beta_refit_schema", "")
                )
                == SCHEMA
                and decode_text(
                    h5_file.attrs.get(
                        "hot3d_raw_left_beta_refit_recovered_mapping_sha256", ""
                    )
                )
                == recovered_mapping_sha256
                and bool(
                    h5_file.attrs.get("hot3d_raw_left_beta_refit_complete", False)
                )
            )
    except OSError:
        return False


def load_journal(path: Path) -> list[dict[str, Any]]:
    latest: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        latest[int(row["sequence"])] = row
    return [latest[key] for key in sorted(latest)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--mapping-cache", type=Path, default=DEFAULT_MAPPING_CACHE)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device for MANO decoding, e.g. cpu or cuda:7.",
    )
    parser.add_argument(
        "--sequence",
        type=int,
        action="append",
        default=[],
        help="Convert only this numeric raw sequence ID; repeat as needed.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Consolidate completed shard journals into the final manifest.",
    )
    parser.add_argument("--require-reflink", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    reference_root = args.reference_root.resolve()
    if args.shard_count < 1:
        raise ValueError(f"--shard-count must be positive, got {args.shard_count}")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError(
            f"--shard-index must be in [0, {args.shard_count}), got {args.shard_index}"
        )
    if args.finalize_only and (
        args.sequence or args.limit is not None or args.shard_count != 1
    ):
        raise ValueError(
            "--finalize-only cannot be combined with --sequence, --limit, or sharding"
        )
    if source_root == output_root or source_root in output_root.parents:
        raise ValueError("Output root must be independent from source root")

    mapping, upstream_sha, recovered_sha, reference_counts = (
        load_or_recover_reference_mapping(reference_root, args.mapping_cache.resolve())
    )
    sources = sorted(source_root.glob("seq_*.h5"), key=numeric_sequence_key)
    if args.sequence:
        selected = set(args.sequence)
        sources = [path for path in sources if numeric_sequence_key(path) in selected]
        found = {numeric_sequence_key(path) for path in sources}
        if found != selected:
            raise FileNotFoundError(f"Missing requested raw sequences: {sorted(selected - found)}")
    sources = [
        path
        for path in sources
        if numeric_sequence_key(path) % args.shard_count == args.shard_index
    ]
    if args.limit is not None:
        sources = sources[: args.limit]
    if not sources:
        raise RuntimeError(f"No source HDF5 files selected from {source_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    journal = (
        output_root / "_progress.jsonl"
        if args.shard_count == 1
        else output_root
        / f"_progress_shard{args.shard_index:02d}-of-{args.shard_count:02d}.jsonl"
    )
    written: list[dict[str, Any]] = []
    if not args.finalize_only:
        legacy_layer, _ = make_layers(args.mano_root)
        legacy_layer = legacy_layer.to(torch.device(args.device))
        for index, source in enumerate(sources, start=1):
            target = output_root / source.name
            if target.exists():
                if validate_existing(target, recovered_sha):
                    print(f"[hot3d-raw-refit] skip validated {source.name}", flush=True)
                    continue
                raise FileExistsError(
                    f"Refusing to overwrite unvalidated output: {target}"
                )
            row = convert_one(
                source,
                target,
                mapping=mapping,
                upstream_mapping_sha256=upstream_sha,
                recovered_mapping_sha256=recovered_sha,
                reference_root=reference_root,
                legacy_layer=legacy_layer,
                require_reflink=args.require_reflink,
            )
            written.append(row)
            with journal.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
                handle.flush()
            print(
                f"[hot3d-raw-refit] {index}/{len(sources)} {source.name} "
                f"key={row['shape_key']} valid={row['valid_left_frames']} "
                f"beta_l2={row['beta_delta_l2']:.4f} "
                f"w2c_joint={row['world_to_camera_joint_max_m'] * 1000:.4f}mm",
                flush=True,
            )

    rows_by_sequence: dict[int, dict[str, Any]] = {}
    for journal_path in sorted(output_root.glob("_progress*.jsonl")):
        for row in load_journal(journal_path):
            rows_by_sequence[int(row["sequence"])] = row
    rows = [rows_by_sequence[key] for key in sorted(rows_by_sequence)]
    source_count = len(list(source_root.glob("seq_*.h5")))
    full_run = args.finalize_only or (
        not args.sequence and args.limit is None and args.shard_count == 1
    )
    if args.finalize_only:
        output_count = len(list(output_root.glob("seq_*.h5")))
        if output_count != source_count:
            raise RuntimeError(
                f"Output has {output_count} HDF5 files but source has {source_count}"
            )
    if full_run and len(rows) != source_count:
        raise RuntimeError(
            f"Progress journal has {len(rows)} rows but source has {source_count} files"
        )
    manifest = {
        "schema": SCHEMA,
        "generated_at": utc_now(),
        "source_root": str(source_root),
        "output_root": str(output_root),
        "reference_root": str(reference_root),
        "upstream_mapping_sha256": upstream_sha,
        "recovered_mapping_sha256": recovered_sha,
        "reference_shape_counts": reference_counts,
        "mapping": {
            key: [float(value) for value in mapping[key]] for key in sorted(mapping)
        },
        "source_files": source_count,
        "converted_files": len(rows),
        "full_run_complete": full_run and len(rows) == source_count,
        "this_run_shard_count": args.shard_count,
        "this_run_shard_index": args.shard_index,
        "this_run_selected_files": len(sources),
        "results": rows,
        "results_written_this_run": written,
    }
    manifest_path = (
        output_root / "_manifest.json"
        if args.shard_count == 1
        else output_root
        / f"_manifest_shard{args.shard_index:02d}-of-{args.shard_count:02d}.json"
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[hot3d-raw-refit] wrote {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
