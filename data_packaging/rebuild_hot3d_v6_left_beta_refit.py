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
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6/hot3d"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit/hot3d"
)
DEFAULT_MAPPING = ROOT / "reports/hot3d_left_beta_refit/beta_mapping.json"
SCHEMA = "hot3d_left_beta_corrected_to_legacy_v1"
FICLONE = 0x40049409


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def load_mapping(path: Path, beta_field: str) -> tuple[dict[str, np.ndarray], str]:
    raw = path.read_bytes()
    payload = json.loads(raw)
    if payload.get("schema") != "hot3d_corrected_to_legacy_left_beta_v1":
        raise ValueError(f"Unexpected mapping schema in {path}")
    mapping = {}
    for result in payload["results"]:
        if beta_field not in result:
            raise KeyError(f"{result['shape_key']} has no {beta_field}")
        mapping[result["shape_key"]] = np.asarray(result[beta_field], dtype=np.float32)
    if len(mapping) != 9:
        raise ValueError(f"Expected 9 HOT3D shape mappings, got {len(mapping)}")
    return mapping, hashlib.sha256(raw).hexdigest()


def geometry(
    layer,
    global_orient: torch.Tensor,
    hand_pose: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    full_pose = torch.cat([global_orient, hand_pose], dim=-1)
    with torch.no_grad():
        output = layer(full_pose, beta)
    return output.verts, canonical_joints(output.joints, output.verts)


def project(joints: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    if intrinsics.ndim == 2:
        uvw = np.einsum("ij,fkj->fki", intrinsics, joints)
    elif intrinsics.ndim == 3:
        uvw = np.einsum("fij,fkj->fki", intrinsics, joints)
    else:
        raise ValueError(f"Unexpected intrinsics shape {intrinsics.shape}")
    return (uvw[..., :2] / np.clip(uvw[..., 2:3], 1e-8, None)).astype(np.float32)


def tight_bboxes(kp2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(kp2d).all(axis=(-1, -2))
    mins = np.where(np.isfinite(kp2d), kp2d, np.inf).min(axis=1)
    maxs = np.where(np.isfinite(kp2d), kp2d, -np.inf).max(axis=1)
    sizes = np.max(maxs - mins, axis=-1)
    valid = finite & np.isfinite(sizes) & (sizes > 1e-4)
    bbox = np.zeros((kp2d.shape[0], 3), dtype=np.float32)
    bbox[:, :2] = (mins + maxs) * 0.5
    bbox[:, 2] = sizes
    bbox[~valid] = 0.0
    return bbox, valid


def summarize_errors(values: list[np.ndarray]) -> dict[str, float | int]:
    merged = np.concatenate([value.reshape(-1) for value in values])
    return {
        "count": int(merged.size),
        "mean_mm": float(merged.mean()),
        "p95_mm": float(np.quantile(merged, 0.95)),
        "max_mm": float(merged.max()),
    }


def empty_error_summary() -> dict[str, float | int | None]:
    return {"count": 0, "mean_mm": None, "p95_mm": None, "max_mm": None}


def convert_one(
    source: Path,
    target: Path,
    *,
    split: str,
    mapping: dict[str, np.ndarray],
    mapping_sha256: str,
    beta_field: str,
    legacy,
    corrected,
    require_reflink: bool,
) -> dict[str, Any]:
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    clone_method = clone_or_copy(source, temporary, require_reflink=require_reflink)
    with h5py.File(source, "r") as source_file:
        source_valid_left = np.asarray(
            source_file["mask/hand_valid_mask"][:, 0],
            dtype=bool,
        )
    if not bool(source_valid_left.any()):
        try:
            with h5py.File(temporary, "r+") as h5_file:
                h5_file.attrs["hot3d_left_beta_refit_schema"] = SCHEMA
                h5_file.attrs["hot3d_left_beta_refit_beta_field"] = beta_field
                h5_file.attrs["hot3d_left_beta_refit_shape_key"] = "no_valid_left_hand"
                h5_file.attrs["hot3d_left_beta_refit_mapping_sha256"] = mapping_sha256
                h5_file.attrs["hot3d_left_beta_refit_source_h5"] = str(source.resolve())
                h5_file.attrs["hot3d_left_beta_refit_generated_at"] = utc_now()
                h5_file.attrs["hot3d_left_beta_refit_complete"] = True
                h5_file.flush()
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
        return {
            "split": split,
            "seq": numeric_sequence_key(source),
            "source": str(source),
            "output": str(target),
            "shape_key": "no_valid_left_hand",
            "valid_left_frames": 0,
            "clone_method": clone_method,
            "vertex_error": empty_error_summary(),
            "joint_error": empty_error_summary(),
            "tip_error": empty_error_summary(),
            "wrist_translation_correction": empty_error_summary(),
        }
    try:
        with h5py.File(temporary, "r+") as h5_file:
            valid = np.asarray(h5_file["mask/hand_valid_mask"][:, 0], dtype=bool)
            indices = np.flatnonzero(valid)

            shape_w = np.asarray(h5_file["mano_params_w/shape"])
            original_beta = shape_w[int(indices[0]), 0].astype(np.float32)
            key = beta_key(original_beta)
            if key not in mapping:
                raise KeyError(f"{source}: no mapping for shape {key}")
            fitted_beta = mapping[key]
            valid_shapes = shape_w[indices, 0]
            if not np.allclose(valid_shapes, original_beta[None], rtol=0.0, atol=2e-5):
                raise ValueError(f"{source}: left beta varies within sequence")

            vertex_errors: list[np.ndarray] = []
            joint_errors: list[np.ndarray] = []
            tip_errors: list[np.ndarray] = []
            wrist_corrections: list[np.ndarray] = []
            camera_joints_new = None

            for coord in ("w", "c"):
                group = h5_file[f"mano_params_{coord}"]
                global_orient = torch.from_numpy(
                    np.asarray(group["global_orient"][indices, 0], dtype=np.float32)
                )
                hand_pose = torch.from_numpy(
                    np.asarray(group["pose"][indices, 0], dtype=np.float32)
                )
                original_beta_batch = torch.from_numpy(
                    np.repeat(original_beta[None], indices.size, axis=0)
                )
                fitted_beta_batch = torch.from_numpy(
                    np.repeat(fitted_beta[None], indices.size, axis=0)
                )
                _, source_joints = geometry(
                    legacy,
                    global_orient,
                    hand_pose,
                    original_beta_batch,
                )
                target_verts, target_joints = geometry(
                    corrected,
                    global_orient,
                    hand_pose,
                    original_beta_batch,
                )
                fit_verts, fit_joints = geometry(
                    legacy,
                    global_orient,
                    hand_pose,
                    fitted_beta_batch,
                )
                wrist_delta = target_joints[:, 0] - fit_joints[:, 0]
                # Preserve the source v6 physical wrist. MANO transl is additive,
                # so changing beta/shapedirs requires compensating the changed
                # beta-dependent root pivot in each coordinate frame.
                source_wrist_delta = source_joints[:, 0] - fit_joints[:, 0]
                fit_verts_corrected = fit_verts + wrist_delta[:, None]
                fit_joints_corrected = fit_joints + wrist_delta[:, None]

                if coord == "c":
                    vertex_error = (
                        torch.linalg.norm(fit_verts_corrected - target_verts, dim=-1)
                        * 1000.0
                    )
                    joint_error = (
                        torch.linalg.norm(fit_joints_corrected - target_joints, dim=-1)
                        * 1000.0
                    )
                    vertex_errors.append(vertex_error.cpu().numpy())
                    joint_errors.append(joint_error.cpu().numpy())
                    tip_errors.append(
                        joint_error[:, [4, 8, 12, 16, 20]].cpu().numpy()
                    )
                    wrist_corrections.append(
                        (torch.linalg.norm(source_wrist_delta, dim=-1) * 1000.0)
                        .cpu()
                        .numpy()
                    )

                transl = np.asarray(group["transl"])
                transl[indices, 0] += source_wrist_delta.cpu().numpy()
                group["transl"][...] = transl
                shapes = np.asarray(group["shape"])
                shapes[indices, 0] = fitted_beta
                group["shape"][...] = shapes

                if coord == "c":
                    camera_joints_new = (
                        fit_joints
                        + torch.from_numpy(transl[indices, 0])[:, None]
                    ).cpu().numpy()

            if camera_joints_new is None:
                raise RuntimeError("Camera geometry was not generated")
            intrinsics = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
            kp2d_new = project(camera_joints_new, intrinsics)
            kp2d = np.asarray(h5_file["kp2d"])
            kp2d[indices, 0, :, :2] = kp2d_new
            h5_file["kp2d"][...] = kp2d

            tight, bbox_valid = tight_bboxes(kp2d_new)
            bbx_tight = np.asarray(h5_file["bbx_tight_xys"])
            bbx_model = np.asarray(h5_file["bbx_xys"])
            bbx_tight[indices, 0] = tight
            bbx_model[indices, 0] = tight
            bbx_model[indices, 0, 2] *= np.float32(1.5)
            h5_file["bbx_tight_xys"][...] = bbx_tight
            h5_file["bbx_xys"][...] = bbx_model
            has_bbox = np.asarray(h5_file["mask/has_bbx_mask"], dtype=bool)
            has_bbox[indices, 0] = bbox_valid
            h5_file["mask/has_bbx_mask"][...] = has_bbox

            h5_file.attrs["hot3d_left_beta_refit_schema"] = SCHEMA
            h5_file.attrs["hot3d_left_beta_refit_beta_field"] = beta_field
            h5_file.attrs["hot3d_left_beta_refit_shape_key"] = key
            h5_file.attrs["hot3d_left_beta_refit_mapping_sha256"] = mapping_sha256
            h5_file.attrs["hot3d_left_beta_refit_source_h5"] = str(source.resolve())
            h5_file.attrs["hot3d_left_beta_refit_generated_at"] = utc_now()
            h5_file.attrs["hot3d_left_beta_refit_complete"] = True
            h5_file.flush()

        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()

    return {
        "split": split,
        "seq": numeric_sequence_key(source),
        "source": str(source),
        "output": str(target),
        "shape_key": key,
        "valid_left_frames": int(indices.size),
        "clone_method": clone_method,
        "vertex_error": summarize_errors(vertex_errors),
        "joint_error": summarize_errors(joint_errors),
        "tip_error": summarize_errors(tip_errors),
        "wrist_translation_correction": summarize_errors(wrist_corrections),
    }


def validate_existing(path: Path, mapping_sha256: str, beta_field: str) -> bool:
    try:
        with h5py.File(path, "r") as h5_file:
            return (
                h5_file.attrs.get("hot3d_left_beta_refit_schema") == SCHEMA
                and h5_file.attrs.get("hot3d_left_beta_refit_mapping_sha256")
                == mapping_sha256
                and h5_file.attrs.get("hot3d_left_beta_refit_beta_field")
                == beta_field
                and bool(h5_file.attrs.get("hot3d_left_beta_refit_complete", False))
            )
    except OSError:
        return False


def load_journal(path: Path) -> list[dict[str, Any]]:
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        latest[(str(row["split"]), int(row["seq"]))] = row
    return sorted(latest.values(), key=lambda row: (row["split"], int(row["seq"])))


def aggregate_manifest_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid_rows = [row for row in rows if int(row["valid_left_frames"]) > 0]

    def weighted_mean(name: str) -> float | None:
        counts = np.asarray([row[name]["count"] for row in valid_rows], dtype=np.float64)
        means = np.asarray([row[name]["mean_mm"] for row in valid_rows], dtype=np.float64)
        if not counts.size or counts.sum() <= 0:
            return None
        return float(np.average(means, weights=counts))

    return {
        "files": len(rows),
        "files_with_valid_left": len(valid_rows),
        "files_without_valid_left": len(rows) - len(valid_rows),
        "valid_left_frames": int(sum(int(row["valid_left_frames"]) for row in rows)),
        "vertex_error_weighted_mean_mm": weighted_mean("vertex_error"),
        "joint_error_weighted_mean_mm": weighted_mean("joint_error"),
        "tip_error_weighted_mean_mm": weighted_mean("tip_error"),
        "wrist_translation_correction_weighted_mean_mm": weighted_mean(
            "wrist_translation_correction"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["test"])
    parser.add_argument(
        "--beta-field",
        choices=("linear_initial_beta", "fitted_beta"),
        default="linear_initial_beta",
    )
    parser.add_argument("--require-reflink", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    if source_root == output_root or source_root in output_root.parents:
        raise ValueError("Output root must be independent from source root")
    mapping, mapping_sha256 = load_mapping(args.mapping, args.beta_field)
    legacy, corrected = make_layers(args.mano_root)
    output_root.mkdir(parents=True, exist_ok=True)

    all_results = []
    for split in args.splits:
        sources = sorted((source_root / split).glob("seq_*.h5"), key=numeric_sequence_key)
        if args.limit is not None:
            sources = sources[: args.limit]
        split_root = output_root / split
        split_root.mkdir(parents=True, exist_ok=True)
        journal = output_root / f"_{split}_progress.jsonl"
        for index, source in enumerate(sources, start=1):
            target = split_root / source.name
            if target.exists():
                if validate_existing(target, mapping_sha256, args.beta_field):
                    print(f"[hot3d-refit] skip validated {split}/{source.name}")
                    continue
                raise FileExistsError(f"Refusing to overwrite unvalidated output: {target}")
            result = convert_one(
                source,
                target,
                split=split,
                mapping=mapping,
                mapping_sha256=mapping_sha256,
                beta_field=args.beta_field,
                legacy=legacy,
                corrected=corrected,
                require_reflink=args.require_reflink,
            )
            all_results.append(result)
            with journal.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result) + "\n")
                handle.flush()
            if result["valid_left_frames"]:
                detail = (
                    f"vertex={result['vertex_error']['mean_mm']:.3f}mm "
                    f"joint={result['joint_error']['mean_mm']:.3f}mm"
                )
            else:
                detail = "no-valid-left-hand; copied unchanged"
            print(
                f"[hot3d-refit] {split} {index}/{len(sources)} {source.name} {detail}",
                flush=True,
            )

    journal_results = []
    manifest_splits = []
    for split in ("train", "test"):
        journal_path = output_root / f"_{split}_progress.jsonl"
        if not journal_path.exists():
            continue
        manifest_splits.append(split)
        split_rows = load_journal(journal_path)
        expected_files = len(list((source_root / split).glob("seq_*.h5")))
        if args.limit is None and split in args.splits and len(split_rows) != expected_files:
            raise RuntimeError(
                f"{split}: journal has {len(split_rows)} results, expected {expected_files}"
            )
        journal_results.extend(split_rows)
    manifest = {
        "schema": SCHEMA,
        "generated_at": utc_now(),
        "source_root": str(source_root),
        "output_root": str(output_root),
        "mapping": str(args.mapping.resolve()),
        "mapping_sha256": mapping_sha256,
        "beta_field": args.beta_field,
        "splits": manifest_splits,
        "summary": aggregate_manifest_results(journal_results),
        "results": journal_results,
        "results_written_this_run": all_results,
    }
    manifest_path = output_root / "_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[hot3d-refit] wrote {manifest_path}")


if __name__ == "__main__":
    main()
