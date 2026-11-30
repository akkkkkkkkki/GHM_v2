from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.fit_hot3d_left_shape_basis import DEFAULT_MANO_ROOT, make_layers
from script.rebuild_hot3d_v6_left_beta_refit import (
    clone_or_copy,
    load_journal,
    numeric_sequence_key,
    project,
    tight_bboxes,
    utc_now,
)


DEFAULT_SOURCE_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6/hot3d"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v7/hot3d"
)
SCHEMA = "genhand_hot3d_v7_corrected_left_gt_v1"
GT_CONVENTION = "original_beta_corrected_left_shapedirs"


def corrected_left_geometry(
    layer,
    global_orient: torch.Tensor,
    hand_pose: torch.Tensor,
    betas: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match MANOEnDecoder's native vertex/joint convention exactly."""
    pose_coeffs = torch.cat([global_orient, hand_pose], dim=-1)
    with torch.no_grad():
        output = layer(pose_coeffs, betas)
    return output.verts, output.joints


def summarize(values: np.ndarray) -> dict[str, float | int | None]:
    flattened = np.asarray(values, dtype=np.float64).reshape(-1)
    if not flattened.size:
        return {"count": 0, "mean": None, "p95": None, "max": None}
    return {
        "count": int(flattened.size),
        "mean": float(flattened.mean()),
        "p95": float(np.quantile(flattened, 0.95)),
        "max": float(flattened.max()),
    }


def mark_v7_file(h5_file: h5py.File, source: Path, valid_left_frames: int) -> None:
    h5_file.attrs["dataset_schema_version"] = "genhand_ego_v7"
    h5_file.attrs["hot3d_v7_schema"] = SCHEMA
    h5_file.attrs["hot3d_left_gt_convention"] = GT_CONVENTION
    h5_file.attrs["hot3d_v7_source_h5"] = str(source.resolve())
    h5_file.attrs["hot3d_v7_valid_left_frames"] = int(valid_left_frames)
    h5_file.attrs["hot3d_v7_generated_at"] = utc_now()
    h5_file.attrs["hot3d_v7_complete"] = True


def convert_one(
    source: Path,
    target: Path,
    *,
    split: str,
    corrected_left,
    require_reflink: bool,
) -> dict[str, Any]:
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    clone_method = None
    try:
        clone_method = clone_or_copy(
            source,
            temporary,
            require_reflink=require_reflink,
        )
        with h5py.File(temporary, "r+") as h5_file:
            valid = np.asarray(h5_file["mask/hand_valid_mask"][:, 0], dtype=bool)
            indices = np.flatnonzero(valid)
            kp_delta_px = np.empty((0,), dtype=np.float32)
            bbox_center_delta_px = np.empty((0,), dtype=np.float32)
            bbox_size_delta_px = np.empty((0,), dtype=np.float32)

            if indices.size:
                group = h5_file["mano_params_c"]
                global_orient = torch.from_numpy(
                    np.asarray(group["global_orient"][indices, 0], dtype=np.float32)
                )
                hand_pose = torch.from_numpy(
                    np.asarray(group["pose"][indices, 0], dtype=np.float32)
                )
                betas = torch.from_numpy(
                    np.asarray(group["shape"][indices, 0], dtype=np.float32)
                )
                transl = torch.from_numpy(
                    np.asarray(group["transl"][indices, 0], dtype=np.float32)
                )
                with torch.no_grad():
                    _, corrected_joints = corrected_left_geometry(
                        corrected_left,
                        global_orient,
                        hand_pose,
                        betas,
                    )
                    corrected_joints = corrected_joints + transl[:, None]

                intrinsics = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
                kp2d_new = project(corrected_joints.cpu().numpy(), intrinsics)
                kp2d = np.asarray(h5_file["kp2d"])
                kp2d_old = kp2d[indices, 0, :, :2].copy()
                kp2d[indices, 0, :, :2] = kp2d_new
                h5_file["kp2d"][...] = kp2d

                tight, bbox_valid = tight_bboxes(kp2d_new)
                bbx_tight = np.asarray(h5_file["bbx_tight_xys"])
                bbx_model = np.asarray(h5_file["bbx_xys"])
                bbx_model_old = bbx_model[indices, 0].copy()
                bbx_tight[indices, 0] = tight
                bbx_model_new = tight.copy()
                bbx_model_new[:, 2] *= np.float32(1.5)
                bbx_model[indices, 0] = bbx_model_new
                h5_file["bbx_tight_xys"][...] = bbx_tight
                h5_file["bbx_xys"][...] = bbx_model

                has_bbox = np.asarray(h5_file["mask/has_bbx_mask"], dtype=bool)
                has_bbox[indices, 0] = bbox_valid
                h5_file["mask/has_bbx_mask"][...] = has_bbox

                kp_delta_px = np.linalg.norm(kp2d_new - kp2d_old, axis=-1)
                bbox_center_delta_px = np.linalg.norm(
                    bbx_model_new[:, :2] - bbx_model_old[:, :2], axis=-1
                )
                bbox_size_delta_px = np.abs(
                    bbx_model_new[:, 2] - bbx_model_old[:, 2]
                )

            mark_v7_file(h5_file, source, int(indices.size))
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
        "clone_method": str(clone_method),
        "valid_left_frames": int(indices.size),
        "kp2d_delta_px": summarize(kp_delta_px),
        "bbox_center_delta_px": summarize(bbox_center_delta_px),
        "bbox_size_delta_px": summarize(bbox_size_delta_px),
    }


def validate_existing(path: Path, source: Path) -> bool:
    try:
        with h5py.File(path, "r") as h5_file:
            return (
                h5_file.attrs.get("hot3d_v7_schema") == SCHEMA
                and h5_file.attrs.get("hot3d_left_gt_convention") == GT_CONVENTION
                and h5_file.attrs.get("hot3d_v7_source_h5") == str(source.resolve())
                and bool(h5_file.attrs.get("hot3d_v7_complete", False))
            )
    except OSError:
        return False


def weighted_summary(rows: list[dict[str, Any]], name: str) -> float | None:
    counts = np.asarray([row[name]["count"] for row in rows], dtype=np.float64)
    means = np.asarray(
        [0.0 if row[name]["mean"] is None else row[name]["mean"] for row in rows],
        dtype=np.float64,
    )
    if not counts.size or counts.sum() == 0:
        return None
    return float(np.average(means, weights=counts))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build HOT3D v7 from v6 without refitting MANO parameters. Only valid-left "
            "kp2d/bboxes are regenerated with corrected left shapedirs."
        )
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["test"])
    parser.add_argument("--require-reflink", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    if source_root == output_root or source_root in output_root.parents:
        raise ValueError("Output root must be independent from source root")
    _, corrected_left = make_layers(args.mano_root)
    output_root.mkdir(parents=True, exist_ok=True)

    written: list[dict[str, Any]] = []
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
                if validate_existing(target, source):
                    print(f"[hot3d-v7] skip validated {split}/{source.name}")
                    continue
                raise FileExistsError(f"Refusing to overwrite unvalidated output: {target}")
            result = convert_one(
                source,
                target,
                split=split,
                corrected_left=corrected_left,
                require_reflink=args.require_reflink,
            )
            written.append(result)
            with journal.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            print(
                f"[hot3d-v7] {split} {index}/{len(sources)} {source.name} "
                f"valid_left={result['valid_left_frames']} "
                f"kp_delta={result['kp2d_delta_px']['mean']}",
                flush=True,
            )

    rows: list[dict[str, Any]] = []
    splits = []
    for split in ("train", "test"):
        journal = output_root / f"_{split}_progress.jsonl"
        if journal.exists():
            splits.append(split)
            rows.extend(load_journal(journal))
    manifest = {
        "schema": SCHEMA,
        "gt_convention": GT_CONVENTION,
        "generated_at": utc_now(),
        "source_root": str(source_root),
        "output_root": str(output_root),
        "splits": splits,
        "summary": {
            "files": len(rows),
            "valid_left_frames": int(sum(row["valid_left_frames"] for row in rows)),
            "kp2d_delta_px_weighted_mean": weighted_summary(rows, "kp2d_delta_px"),
            "bbox_center_delta_px_weighted_mean": weighted_summary(
                rows, "bbox_center_delta_px"
            ),
            "bbox_size_delta_px_weighted_mean": weighted_summary(
                rows, "bbox_size_delta_px"
            ),
        },
        "results": rows,
        "results_written_this_run": written,
    }
    manifest_path = output_root / "_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[hot3d-v7] wrote {manifest_path}")


if __name__ == "__main__":
    main()
