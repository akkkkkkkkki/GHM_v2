#!/usr/bin/env python3
"""Fill valid-but-RGB-invisible HOT3D MANO slots without rebuilding sidecars.

An entirely RGB-invisible hand side stays invalid and byte-identical.  A side
that is visible elsewhere in the same packaged sequence is considered to have
valid temporal MANO throughout: zero slots caused only by a missing 214-1 bbox
are reconstructed from processed HOT3D hand metadata.  Such slots receive full
world/camera MANO and projected 2D values, hand_valid=True, has_bbx=False.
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
import smplx
import torch
from manotorch.manolayer import ManoLayer
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.fit_hot3d_left_shape_basis import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    canonical_joints,
    make_layers,
)
from script.fix_hot3d_left_refit_camera_from_world import (  # noqa: E402
    array_equal,
    bboxes_from_projection,
    clone_or_copy,
    dataset_names,
    decode_geometry,
    max_point_error,
    numeric_sequence_key,
    project_points,
    transform_points,
)


DEFAULT_SOURCE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world/hot3d"
)
DEFAULT_ORIGINAL_V6_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6/hot3d"
)
DEFAULT_PROCESSED_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/"
    "hot3d"
)

SCHEMA = "hot3d_left_refit_camera_from_world_invisible_mano_filled_v1"
UPSTREAM_SCHEMA = "hot3d_left_beta_refit_camera_from_world_v1"
SIDES = ("left", "right")
LEFT = 0
RIGHT = 1
PARAM_GROUPS = ("mano_params_w", "mano_params_c")
PARAM_KEYS = ("pose", "shape", "global_orient", "transl")
CHANGED_DATASETS = {
    f"{group}/{key}" for group in PARAM_GROUPS for key in PARAM_KEYS
} | {
    "kp2d",
    "bbx_tight_xys",
    "bbx_xys",
    "mask/hand_valid_mask",
    "mask/has_bbx_mask",
}
STRATEGY = (
    "fill only zero MANO slots whose processed hand metadata has finite thetas/"
    "wrist_xform and lacks camera 214-1 bbox, provided the same side is nonzero "
    "elsewhere in the packaged sequence; entirely invisible sides remain "
    "unchanged and invalid; left uses existing sequence fitted beta and "
    "corrected-original-v6 world wrist anchor; right uses original beta; "
    "camera geometry derives from final world geometry through T_w2c_raw; "
    "filled hand_valid_mask=true and has_bbx_mask=false; projected kp2d/bboxes "
    "are stored without claiming image visibility; sidecars are not generated"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def all_zero_slots(h5_file: h5py.File) -> np.ndarray:
    frame_count = h5_file["mano_params_w/pose"].shape[0]
    result = np.ones((frame_count, len(SIDES)), dtype=bool)
    for group in PARAM_GROUPS:
        for key in PARAM_KEYS:
            values = np.asarray(h5_file[f"{group}/{key}"])
            result &= np.all(values == 0, axis=-1)
    return result


def raw_mano_valid(hand: Any) -> bool:
    if not isinstance(hand, dict):
        return False
    mano = hand.get("mano_pose")
    if not isinstance(mano, dict):
        return False
    wrist = mano.get("wrist_xform")
    thetas = mano.get("thetas")
    if not isinstance(wrist, list) or len(wrist) < 6:
        return False
    if not isinstance(thetas, list) or not thetas:
        return False
    try:
        return bool(
            np.isfinite(np.asarray(wrist[:6], dtype=np.float64)).all()
            and np.isfinite(np.asarray(thetas, dtype=np.float64)).all()
        )
    except (TypeError, ValueError):
        return False


def full_pose45(hand: dict[str, Any], pca_layer: Any) -> np.ndarray:
    pca = np.asarray(hand["mano_pose"]["thetas"], dtype=np.float32).reshape(-1)
    components = pca_layer.hand_components[: pca.size].detach().cpu().numpy()
    mean = pca_layer.hand_mean.detach().cpu().numpy()
    return (mean + components.T @ pca).astype(np.float32)


def build_pca_layers(mano_root: Path) -> dict[str, Any]:
    model_root = mano_root / "models"
    return {
        "left": smplx.create(
            str(model_root / "MANO_LEFT.pkl"),
            "mano",
            use_pca=True,
            is_rhand=False,
            num_pca_comps=15,
        ),
        "right": smplx.create(
            str(model_root / "MANO_RIGHT.pkl"),
            "mano",
            use_pca=True,
            is_rhand=True,
            num_pca_comps=15,
        ),
    }


def load_manifest(processed_root: Path, sequence_id: str) -> tuple[Path, dict[int, dict[str, Any]]]:
    path = processed_root / sequence_id / "frame_manifest.json"
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    return path, {int(frame["frame_idx"]): frame for frame in manifest["frames"]}


def resolve_hands_path(
    processed_root: Path,
    sequence_id: str,
    frame: dict[str, Any],
) -> Path:
    recorded = Path(str(frame.get("hands_json", "")))
    if recorded.is_file():
        return recorded
    return processed_root / sequence_id / "processed_hands" / recorded.name


def constant_sequence_beta(shapes: np.ndarray, label: str) -> np.ndarray:
    flattened = np.asarray(shapes, dtype=np.float32).reshape(-1, 10)
    present = flattened[np.any(flattened != 0, axis=-1)]
    if not present.size:
        raise ValueError(f"No nonzero beta available for {label}")
    beta = present[0].copy()
    if not np.allclose(present, beta[None], rtol=0.0, atol=2e-5):
        raise ValueError(f"Beta varies within {label}")
    return beta


def camera_orientations(global_orient_w: np.ndarray, T_w2c: np.ndarray) -> np.ndarray:
    R_w = Rotation.from_rotvec(np.asarray(global_orient_w, dtype=np.float64)).as_matrix()
    R_c = np.asarray(T_w2c[:, :3, :3], dtype=np.float64) @ R_w
    return Rotation.from_matrix(R_c).as_rotvec().astype(np.float32)


def reconstruct_side(
    *,
    side: str,
    side_idx: int,
    indices: np.ndarray,
    hands: list[dict[str, Any]],
    source: h5py.File,
    original: h5py.File,
    pca_layer: Any,
    geometry_layer: Any,
    corrected_left_layer: Any,
) -> dict[str, np.ndarray | float]:
    poses = np.stack([full_pose45(hand, pca_layer) for hand in hands])
    wrist = np.asarray(
        [hand["mano_pose"]["wrist_xform"][:6] for hand in hands],
        dtype=np.float32,
    )
    go_w = wrist[:, :3]
    raw_transl_w = wrist[:, 3:6]
    original_beta = constant_sequence_beta(
        np.asarray(original["mano_params_w/shape"]),
        f"original-v6 {original.filename}",
    )
    if side == "left":
        final_beta = constant_sequence_beta(
            np.asarray(source["mano_params_w/shape"][:, LEFT]),
            f"refit-left {source.filename}",
        )
        anchor_layer = corrected_left_layer
    else:
        final_beta = original_beta
        anchor_layer = geometry_layer
    original_betas = np.repeat(original_beta[None], indices.size, axis=0)
    final_betas = np.repeat(final_beta[None], indices.size, axis=0)

    _, anchor_joints_w = decode_geometry(
        anchor_layer,
        go_w,
        poses,
        original_betas,
        raw_transl_w,
    )
    _, zero_joints_w = decode_geometry(
        geometry_layer,
        go_w,
        poses,
        final_betas,
        None,
    )
    transl_w = (anchor_joints_w[:, 0] - zero_joints_w[:, 0]).astype(np.float32)
    verts_w, joints_w = decode_geometry(
        geometry_layer,
        go_w,
        poses,
        final_betas,
        transl_w,
    )

    T = np.asarray(source["T_w2c_raw"][indices], dtype=np.float32)
    go_c = camera_orientations(go_w, T)
    target_verts_c = transform_points(T, verts_w)
    target_joints_c = transform_points(T, joints_w)
    _, zero_joints_c = decode_geometry(
        geometry_layer,
        go_c,
        poses,
        final_betas,
        None,
    )
    transl_c = (target_joints_c[:, 0] - zero_joints_c[:, 0]).astype(np.float32)
    verts_c, joints_c = decode_geometry(
        geometry_layer,
        go_c,
        poses,
        final_betas,
        transl_c,
    )
    kp2d = project_points(joints_c, np.asarray(source["K_fullimg"], dtype=np.float32))
    tight, model, _ = bboxes_from_projection(kp2d, joints_c)

    return {
        "pose": poses,
        "shape": final_betas,
        "go_w": go_w,
        "transl_w": transl_w,
        "go_c": go_c,
        "transl_c": transl_c,
        "kp2d": kp2d,
        "tight": tight,
        "model": model,
        "anchor_wrist_w": anchor_joints_w[:, 0],
        "joints_w": joints_w,
        "verts_w": verts_w,
        "target_joints_c": target_joints_c,
        "target_verts_c": target_verts_c,
        "joints_c": joints_c,
        "verts_c": verts_c,
        "anchor_error_m": max_point_error(anchor_joints_w[:, :1], joints_w[:, :1]),
        "world_camera_joint_error_m": max_point_error(target_joints_c, joints_c),
        "world_camera_vertex_error_m": max_point_error(target_verts_c, verts_c),
    }


def validate_source(source: h5py.File, original: h5py.File) -> None:
    if str(source.attrs.get("hot3d_left_camera_fix_schema", "")) != UPSTREAM_SCHEMA:
        raise ValueError(
            f"Expected upstream schema {UPSTREAM_SCHEMA}, got "
            f"{source.attrs.get('hot3d_left_camera_fix_schema')!r}"
        )
    for name in ("meta/raw_frame_ids", "meta/raw_timestamp_ns", "T_w2c_raw"):
        if not array_equal(np.asarray(source[name]), np.asarray(original[name])):
            raise ValueError(f"Source/original mapping differs: {name}")


def changed_mapping_hash(
    split: str,
    sequence: int,
    raw_frame_ids: np.ndarray,
    filled_mask: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(SCHEMA.encode())
    digest.update(split.encode())
    digest.update(np.asarray([sequence], dtype="<i8").tobytes())
    digest.update(np.asarray(raw_frame_ids, dtype="<i8").tobytes())
    digest.update(np.asarray(filled_mask, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def validate_output(
    source_path: Path,
    output_path: Path,
    filled_mask: np.ndarray,
    excluded_mask: np.ndarray,
    repairs: dict[int, tuple[np.ndarray, dict[str, Any]]],
) -> dict[str, float]:
    with h5py.File(source_path, "r") as before, h5py.File(output_path, "r") as after:
        if dataset_names(before) != dataset_names(after):
            raise AssertionError("Dataset key set changed")
        for name in dataset_names(before):
            old = np.asarray(before[name])
            new = np.asarray(after[name])
            if name not in CHANGED_DATASETS:
                if not array_equal(old, new):
                    raise AssertionError(f"Non-target dataset changed: {name}")
                continue
            if old.ndim >= 2 and old.shape[1] == 2:
                if not array_equal(old[~filled_mask], new[~filled_mask]):
                    raise AssertionError(f"Non-filled slots changed: {name}")
                if not array_equal(old[excluded_mask], new[excluded_mask]):
                    raise AssertionError(f"Entirely invisible slots changed: {name}")

        hand_valid = np.asarray(after["mask/hand_valid_mask"], dtype=bool)
        has_bbx = np.asarray(after["mask/has_bbx_mask"], dtype=bool)
        if not np.all(hand_valid[filled_mask]):
            raise AssertionError("A filled slot is not hand-valid")
        if np.any(has_bbx[filled_mask]):
            raise AssertionError("An RGB-invisible filled slot has bbox-valid=true")

        kp_error = 0.0
        anchor_error = 0.0
        joint_error = 0.0
        vertex_error = 0.0
        for side_idx, (indices, repair) in repairs.items():
            kp_actual = np.asarray(after["kp2d"][indices, side_idx, :, :2])
            kp_error = max(
                kp_error,
                float(np.max(np.abs(kp_actual.astype(np.float64) - repair["kp2d"]), initial=0.0)),
            )
            anchor_error = max(anchor_error, float(repair["anchor_error_m"]))
            joint_error = max(joint_error, float(repair["world_camera_joint_error_m"]))
            vertex_error = max(vertex_error, float(repair["world_camera_vertex_error_m"]))
        metrics = {
            "anchor_wrist_max_m": anchor_error,
            "world_to_camera_joint_max_m": joint_error,
            "world_to_camera_vertex_max_m": vertex_error,
            "kp2d_projection_max_px": kp_error,
        }
        limits = {
            "anchor_wrist_max_m": 1e-6,
            "world_to_camera_joint_max_m": 1e-5,
            "world_to_camera_vertex_max_m": 1e-5,
            "kp2d_projection_max_px": 1e-5,
        }
        for name, limit in limits.items():
            if metrics[name] >= limit:
                raise AssertionError(f"{name}={metrics[name]:.9g} is not < {limit}")
        return metrics


def convert_one(
    source_path: Path,
    original_path: Path,
    target_path: Path,
    *,
    split: str,
    processed_root: Path,
    pca_layers: dict[str, Any],
    geometry_layers: dict[str, Any],
    corrected_left_layer: Any,
    require_reflink: bool,
) -> dict[str, Any]:
    if target_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {target_path}")
    sequence = numeric_sequence_key(source_path)
    temporary = target_path.with_name(f".{target_path.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    try:
        with h5py.File(source_path, "r") as source, h5py.File(original_path, "r") as original:
            validate_source(source, original)
            sequence_id = str(source["meta"].attrs["sequence_id"])
            manifest_path, frame_map = load_manifest(processed_root, sequence_id)
            raw_ids = np.asarray(source["meta/raw_frame_ids"], dtype=np.int64)
            timestamps = np.asarray(source["meta/raw_timestamp_ns"], dtype=np.int64)
            zero = all_zero_slots(source)
            filled = np.zeros_like(zero)
            excluded = np.zeros_like(zero)
            repairs: dict[int, tuple[np.ndarray, dict[str, Any]]] = {}
            source_counts = Counter()

            for side_idx, side in enumerate(SIDES):
                zero_indices = np.flatnonzero(zero[:, side_idx])
                if zero_indices.size == raw_ids.size:
                    excluded[:, side_idx] = True
                    source_counts[f"entirely_invisible_{side}"] = int(raw_ids.size)
                    continue
                if not zero_indices.size:
                    continue
                hands: list[dict[str, Any]] = []
                for local_idx in zero_indices.tolist():
                    raw_id = int(raw_ids[local_idx])
                    frame = frame_map.get(raw_id)
                    if frame is None:
                        raise KeyError(f"Manifest has no raw frame {raw_id}")
                    if int(frame["timestamp_ns"]) != int(timestamps[local_idx]):
                        raise ValueError(f"Timestamp mismatch at local frame {local_idx}")
                    hands_path = resolve_hands_path(processed_root, sequence_id, frame)
                    with hands_path.open("r", encoding="utf-8") as handle:
                        hand = json.load(handle).get(side)
                    if not raw_mano_valid(hand):
                        raise ValueError(f"Raw MANO invalid: {hands_path} side={side}")
                    if hand.get("boxes_amodal", {}).get("214-1") is not None:
                        raise ValueError(
                            f"Zero slot unexpectedly has RGB bbox: {hands_path} side={side}"
                        )
                    hands.append(hand)
                repair = reconstruct_side(
                    side=side,
                    side_idx=side_idx,
                    indices=zero_indices,
                    hands=hands,
                    source=source,
                    original=original,
                    pca_layer=pca_layers[side],
                    geometry_layer=geometry_layers[side],
                    corrected_left_layer=corrected_left_layer,
                )
                filled[zero_indices, side_idx] = True
                repairs[side_idx] = (zero_indices, repair)
                source_counts[f"filled_{side}"] = int(zero_indices.size)

            mapping_hash = changed_mapping_hash(split, sequence, raw_ids, filled)

        clone_method = clone_or_copy(source_path, temporary, require_reflink=require_reflink)
        with h5py.File(temporary, "r+") as output:
            for side_idx, (indices, repair) in repairs.items():
                output["mano_params_w/pose"][indices, side_idx] = repair["pose"]
                output["mano_params_w/shape"][indices, side_idx] = repair["shape"]
                output["mano_params_w/global_orient"][indices, side_idx] = repair["go_w"]
                output["mano_params_w/transl"][indices, side_idx] = repair["transl_w"]
                output["mano_params_c/pose"][indices, side_idx] = repair["pose"]
                output["mano_params_c/shape"][indices, side_idx] = repair["shape"]
                output["mano_params_c/global_orient"][indices, side_idx] = repair["go_c"]
                output["mano_params_c/transl"][indices, side_idx] = repair["transl_c"]
                output["kp2d"][indices, side_idx, :, :2] = repair["kp2d"]
                output["bbx_tight_xys"][indices, side_idx] = repair["tight"]
                output["bbx_xys"][indices, side_idx] = repair["model"]
                output["mask/hand_valid_mask"][indices, side_idx] = True
                output["mask/has_bbx_mask"][indices, side_idx] = False
            output.attrs["hot3d_offimage_fill_schema"] = SCHEMA
            output.attrs["hot3d_offimage_fill_strategy"] = STRATEGY
            output.attrs["hot3d_offimage_fill_source_h5"] = str(source_path.resolve())
            output.attrs["hot3d_offimage_fill_original_v6_h5"] = str(original_path.resolve())
            output.attrs["hot3d_offimage_fill_manifest"] = str(manifest_path.resolve())
            output.attrs["hot3d_offimage_fill_mapping_sha256"] = mapping_hash
            output.attrs["hot3d_offimage_fill_filled_left"] = int(filled[:, LEFT].sum())
            output.attrs["hot3d_offimage_fill_filled_right"] = int(filled[:, RIGHT].sum())
            output.attrs["hot3d_offimage_fill_excluded_left"] = int(excluded[:, LEFT].sum())
            output.attrs["hot3d_offimage_fill_excluded_right"] = int(excluded[:, RIGHT].sum())
            output.attrs["hot3d_offimage_fill_generated_at"] = utc_now()
            output.attrs["hot3d_offimage_fill_complete"] = True
            output.flush()

        validation = validate_output(source_path, temporary, filled, excluded, repairs)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, target_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    return {
        "split": split,
        "sequence": sequence,
        "sequence_id": sequence_id,
        "source": str(source_path.resolve()),
        "original_v6": str(original_path.resolve()),
        "output": str(target_path.resolve()),
        "processed_manifest": str(manifest_path.resolve()),
        "clone_method": clone_method,
        "mapping_sha256": mapping_hash,
        "filled_left": int(filled[:, LEFT].sum()),
        "filled_right": int(filled[:, RIGHT].sum()),
        "excluded_entire_left": int(excluded[:, LEFT].sum()),
        "excluded_entire_right": int(excluded[:, RIGHT].sum()),
        "validation": validation,
    }


def parse_items(tokens: list[str]) -> list[tuple[str, int]]:
    result = []
    for token in tokens:
        split, raw_sequence = token.split(":", 1)
        if split not in {"train", "test"}:
            raise ValueError(f"Invalid split in {token!r}")
        result.append((split, int(raw_sequence)))
    return result


def selected_sources(
    source_root: Path,
    splits: list[str],
    items: list[str] | None,
    limit: int | None,
) -> list[tuple[str, Path]]:
    if items:
        selected = [
            (split, source_root / split / f"seq_{sequence}.h5")
            for split, sequence in parse_items(items)
        ]
    else:
        selected = []
        for split in splits:
            selected.extend(
                (split, path)
                for path in sorted(
                    (source_root / split).glob("seq_*.h5"), key=numeric_sequence_key
                )
            )
    if limit is not None:
        selected = selected[:limit]
    for _, path in selected:
        if not path.is_file():
            raise FileNotFoundError(path)
    return selected


def validated_existing(path: Path, source: Path) -> bool:
    try:
        with h5py.File(path, "r") as output:
            return bool(
                output.attrs.get("hot3d_offimage_fill_schema") == SCHEMA
                and output.attrs.get("hot3d_offimage_fill_source_h5")
                == str(source.resolve())
                and output.attrs.get("hot3d_offimage_fill_complete", False)
            )
    except OSError:
        return False


def load_journal(path: Path) -> list[dict[str, Any]]:
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[(row["split"], int(row["sequence"]))] = row
    return sorted(latest.values(), key=lambda row: (row["split"], row["sequence"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--original-v6-root", type=Path, default=DEFAULT_ORIGINAL_V6_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["train", "test"])
    parser.add_argument("--items", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--require-reflink", action="store_true")
    parser.add_argument("--allow-output-outside-tmp", action="store_true")
    args = parser.parse_args()

    source_root = args.source_root.expanduser().resolve()
    original_root = args.original_v6_root.expanduser().resolve()
    processed_root = args.processed_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if output_root in {source_root, original_root}:
        raise ValueError("Output root must not overwrite an input root")
    if not args.allow_output_outside_tmp and not output_root.is_relative_to(Path("/tmp")):
        raise ValueError("Non-/tmp output requires --allow-output-outside-tmp")
    sources = selected_sources(source_root, args.splits, args.items, args.limit)
    if not sources:
        raise RuntimeError("No source HDF5 files selected")

    legacy_left, corrected_left = make_layers(args.mano_root)
    geometry_layers = {
        "left": legacy_left,
        "right": ManoLayer(
            mano_assets_root=str(args.mano_root), side="right", use_pca=False, flat_hand_mean=True
        ).eval(),
    }
    pca_layers = build_pca_layers(args.mano_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows_written = []
    failures = []
    for position, (split, source_path) in enumerate(sources, 1):
        original_path = original_root / split / source_path.name
        target_path = output_root / split / source_path.name
        journal_path = output_root / f"_{split}_progress.jsonl"
        try:
            if target_path.exists():
                if validated_existing(target_path, source_path):
                    print(f"[hot3d-offimage-fill] skip validated {split}/{source_path.name}", flush=True)
                    continue
                raise FileExistsError(f"Refusing to overwrite unvalidated output: {target_path}")
            row = convert_one(
                source_path,
                original_path,
                target_path,
                split=split,
                processed_root=processed_root,
                pca_layers=pca_layers,
                geometry_layers=geometry_layers,
                corrected_left_layer=corrected_left,
                require_reflink=args.require_reflink,
            )
            rows_written.append(row)
            with journal_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
                handle.flush()
            print(
                f"[hot3d-offimage-fill] {position}/{len(sources)} {split}/{source_path.name} "
                f"fill=({row['filled_left']},{row['filled_right']}) "
                f"excluded=({row['excluded_entire_left']},{row['excluded_entire_right']})",
                flush=True,
            )
        except Exception as error:
            failures.append(
                {
                    "split": split,
                    "sequence": numeric_sequence_key(source_path),
                    "source": str(source_path),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            print(
                f"[hot3d-offimage-fill] FAILED {split}/{source_path.name}: "
                f"{type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )

    all_rows = []
    for split in ("train", "test"):
        all_rows.extend(load_journal(output_root / f"_{split}_progress.jsonl"))
    source_manifest = source_root / "_manifest.json"
    manifest = {
        "schema": SCHEMA,
        "generated_at": utc_now(),
        "passed": not failures,
        "strategy": STRATEGY,
        "source_root": str(source_root),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256_file(source_manifest) if source_manifest.is_file() else None,
        "original_v6_root": str(original_root),
        "processed_root": str(processed_root),
        "output_root": str(output_root),
        "sidecar_policy": "not generated or copied; sidecars contain no image information for these slots",
        "changed_datasets": sorted(CHANGED_DATASETS),
        "selected_files": len(sources),
        "completed_files_total": len(all_rows),
        "completed_files_this_run": len(rows_written),
        "filled_left": sum(int(row["filled_left"]) for row in all_rows),
        "filled_right": sum(int(row["filled_right"]) for row in all_rows),
        "excluded_entire_left": sum(int(row["excluded_entire_left"]) for row in all_rows),
        "excluded_entire_right": sum(int(row["excluded_entire_right"]) for row in all_rows),
        "failure_count": len(failures),
        "failures": failures,
        "results": all_rows,
    }
    manifest_path = output_root / "_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[hot3d-offimage-fill] wrote {manifest_path}")
    if failures:
        raise SystemExit(f"Failed on {len(failures)} file(s)")


if __name__ == "__main__":
    main()
