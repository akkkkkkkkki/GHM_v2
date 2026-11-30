#!/usr/bin/env python3
"""Build the canonical GENHAND v6 ego HDF5 tree.

V6 is deliberately independent of a particular visual frontend:

* ``f_imgseq`` and stale HaMeR metadata are removed;
* every file contains aligned per-frame ``image_paths``;
* ``bbx_tight_xys`` is recomputed from the 21 GT 2D joints;
* ``bbx_xys`` is exactly ``1.5 * bbx_tight_xys`` in square-size space.

The source tree is never modified.  Files are written atomically to a
``.building`` directory, progress is journaled, and the directory is only
published after every selected file passes validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np


DEFAULT_SOURCE_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego_img"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6"
)
DEFAULT_EGODEX_TRAIN_VIDEO_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/egodex/egodex-clips"
)
DEFAULT_EGODEX_TEST_VIDEO_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/egodex/test"
)

DATASETS = (
    "hot3d",
    "oakink2clip",
    # Intentional training-mask variant of OakInk2Clip.  It shares the same
    # images/geometry but is retained to reproduce the existing recon mixture.
    "oakink2clip_validall",
    "taco",
    "hoi4d",
    "arctic",
    "h2o",
    "egodex",
)
SPLITS = ("train", "val", "test")
BBOX_EXPANSION = 1.5
BBOX_SCHEMA = "gt_mano21_square_v1"
V6_SCHEMA = "genhand_ego_v6"
PROGRESS_NAME = "_v6_build_progress.jsonl"
MANIFEST_NAME = "_v6_manifest.json"

# These objects either contain an obsolete cached visual representation or are
# regenerated below.  ``first_img`` and ``xyzmap`` stay because they feed the
# separate scene encoder.
SKIP_OBJECT_PATHS = {
    "f_imgseq",
    "imgseq",
    "bbx_xys",
    "bbx_tight_xys",
    "image_paths",
    "hamer_meta",
    "hawor_meta",
    "detector_meta",
    "mask/has_f_imgseq_mask",
    "mask/has_bbx_mask",
    "meta/img_paths",
}
SKIP_ATTRIBUTE_NAMES = {
    "hamer_meta",
    "hawor_meta",
    "external_imgseq_path",
    # Some legacy ARCTIC files stored a JSON path list in an attribute.  A
    # same-named attribute would overwrite the v6 dataset in ``load_h5``.
    "image_paths",
    "img_paths",
}


@dataclass(frozen=True)
class SequenceSpec:
    dataset: str
    split: str
    source: Path
    output: Path

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.split}/{self.source.name}"


@dataclass
class SequenceResult:
    key: str
    dataset: str
    split: str
    source: str
    output: str
    status: str
    frames: int
    valid_bbox_slots: int
    invalid_hand_slots: int
    source_bbox_mismatch_slots: int
    image_paths: int
    source_bytes: int
    output_bytes: int
    bbox_sha256: str
    missing_image_paths: int = 0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def parse_repeated(values: Iterable[str] | None, allowed: tuple[str, ...]) -> list[str]:
    if not values:
        return list(allowed)
    selected: list[str] = []
    for value in values:
        for item in value.split(","):
            item = item.strip().lower()
            if not item:
                continue
            if item not in allowed:
                raise ValueError(f"Unsupported value {item!r}; expected one of {allowed}")
            if item not in selected:
                selected.append(item)
    return selected


def resolve_egodex_paths(
    meta: h5py.Group,
    *,
    split: str,
    frames: int,
    train_video_root: Path,
    test_video_root: Path,
) -> list[str]:
    sequence_id = decode_text(meta.attrs.get("sequence_id", "")).strip()
    if not sequence_id:
        raise KeyError("EgoDex sample has no meta.sequence_id")
    relative_sequence = Path(sequence_id)
    if relative_sequence.is_absolute() or ".." in relative_sequence.parts:
        raise ValueError(f"Unsafe EgoDex sequence_id={sequence_id!r}")

    first_frame_offset = int(meta.attrs.get("first_frame_offset", 0))
    if first_frame_offset < 0:
        raise ValueError(f"Invalid EgoDex first_frame_offset={first_frame_offset}")
    video_root = train_video_root if split == "train" else test_video_root
    relative_video = relative_sequence.with_suffix(".mp4")
    candidates = [video_root / relative_video]
    if relative_video.parts and re.fullmatch(
        r"part[0-9]+", relative_video.parts[0], re.IGNORECASE
    ):
        candidates.append(video_root.joinpath(*relative_video.parts[1:]))
    video_path = next((path.resolve() for path in candidates if path.is_file()), None)
    if video_path is None:
        raise FileNotFoundError(
            "EgoDex video was not found; tried "
            + ", ".join(str(path) for path in candidates)
        )
    return [
        f"{video_path}#frame={first_frame_offset + frame_idx:06d}"
        for frame_idx in range(frames)
    ]


def load_image_paths(
    source: h5py.File,
    *,
    dataset: str,
    split: str,
    frames: int,
    train_video_root: Path,
    test_video_root: Path,
) -> list[str]:
    if "meta/img_paths" in source:
        paths = [decode_text(value) for value in source["meta/img_paths"][...]]
    elif dataset == "egodex" and "meta" in source:
        paths = resolve_egodex_paths(
            source["meta"],
            split=split,
            frames=frames,
            train_video_root=train_video_root,
            test_video_root=test_video_root,
        )
    else:
        raise KeyError(f"{dataset}/{split} source has no meta/img_paths")
    if len(paths) != frames:
        raise ValueError(
            f"Image path count {len(paths)} does not match sequence length {frames}"
        )
    empty_mask = np.asarray([not path for path in paths], dtype=bool)
    if bool(empty_mask.any()):
        if "mask/has_img_mask" not in source:
            raise ValueError(
                "Image paths contain an empty entry but has_img_mask is missing"
            )
        has_img_mask = np.asarray(source["mask/has_img_mask"], dtype=bool)
        if has_img_mask.shape != (frames,):
            raise ValueError(
                f"Expected has_img_mask {(frames,)}, got {has_img_mask.shape}"
            )
        bad_empty = empty_mask & has_img_mask
        if bool(bad_empty.any()):
            bad_indices = np.flatnonzero(bad_empty)[:10].tolist()
            raise ValueError(
                "Image path is empty while has_img_mask=True at frames "
                f"{bad_indices}"
            )
    return paths


def canonical_bboxes(
    kp2d: np.ndarray,
    hand_valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return tight boxes, 1.5x model boxes, and their validity mask."""
    kp2d = np.asarray(kp2d, dtype=np.float32)
    hand_valid_mask = np.asarray(hand_valid_mask, dtype=bool)
    if kp2d.ndim != 4 or tuple(kp2d.shape[1:]) != (2, 21, 2):
        raise ValueError(f"Expected kp2d (F,2,21,2), got {kp2d.shape}")
    if hand_valid_mask.shape != kp2d.shape[:2]:
        raise ValueError(
            f"Expected hand_valid_mask {kp2d.shape[:2]}, got {hand_valid_mask.shape}"
        )

    # V6 boxes are amodal: every one of the 21 GT MANO joints participates and
    # coordinates are intentionally not clipped to the image boundary.
    all_finite = np.isfinite(kp2d).all(axis=(-1, -2))
    mins = np.where(np.isfinite(kp2d), kp2d, np.inf).min(axis=2)
    maxs = np.where(np.isfinite(kp2d), kp2d, -np.inf).max(axis=2)
    spans = maxs - mins
    sizes = np.max(spans, axis=-1)
    valid = hand_valid_mask & all_finite & np.isfinite(sizes) & (sizes > 1e-4)

    tight = np.zeros((*kp2d.shape[:2], 3), dtype=np.float32)
    tight[..., :2] = (mins + maxs) * 0.5
    tight[..., 2] = sizes
    tight[~valid] = 0.0
    expanded = tight.copy()
    expanded[..., 2] *= np.float32(BBOX_EXPANSION)
    return tight, expanded, valid


def bbox_digest(bbox: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(bbox).view(np.uint8)).hexdigest()


def copy_attributes(source: Any, output: Any) -> None:
    for name, value in source.attrs.items():
        if str(name).lower() in SKIP_ATTRIBUTE_NAMES:
            continue
        output.attrs[name] = value


def copy_filtered_group(
    source_file: h5py.File,
    source_group: h5py.Group,
    output_group: h5py.Group,
    prefix: str = "",
) -> None:
    copy_attributes(source_group, output_group)
    for name, obj in source_group.items():
        object_path = f"{prefix}/{name}" if prefix else name
        if object_path in SKIP_OBJECT_PATHS:
            continue
        if isinstance(obj, h5py.Group):
            child = output_group.create_group(name)
            copy_filtered_group(source_file, obj, child, object_path)
        else:
            source_file.copy(obj, output_group, name=name)


def dataset_kwargs(frames: int) -> dict[str, Any]:
    if frames <= 0:
        return {}
    return {
        "compression": "gzip",
        "compression_opts": 4,
        "shuffle": True,
        "chunks": (min(frames, 512), 2, 3),
    }


def string_dataset_kwargs(frames: int) -> dict[str, Any]:
    if frames <= 0:
        return {}
    return {
        "compression": "gzip",
        "compression_opts": 4,
        "chunks": (min(frames, 512),),
    }


def source_bbox_mismatches(
    source_bbox: np.ndarray | None,
    canonical_bbox: np.ndarray,
    valid: np.ndarray,
) -> int:
    if source_bbox is None:
        return int(valid.sum())
    source_bbox = np.asarray(source_bbox, dtype=np.float32)
    if source_bbox.shape != canonical_bbox.shape:
        return int(valid.sum())
    # Several legacy loaders quantized the center to integer pixels while
    # retaining the exact floating-point extent.  That sub-pixel convention is
    # harmless and is normalized away in v6; the important invariant here is
    # that the old size already represented GT*1.5 (not an extra crop scale).
    close_center = np.isclose(
        source_bbox[..., :2],
        canonical_bbox[..., :2],
        rtol=0.0,
        atol=1.01,
    ).all(axis=-1)
    close_size = np.isclose(
        source_bbox[..., 2],
        canonical_bbox[..., 2],
        rtol=2e-4,
        atol=1e-3,
    )
    close = close_center & close_size
    return int((valid & ~close).sum())


def validate_output(path: Path, expected_frames: int | None = None) -> bool:
    if not path.is_file():
        return False
    try:
        with h5py.File(path, "r") as h5_file:
            frames = int(h5_file.attrs["length"])
            if expected_frames is not None and frames != expected_frames:
                return False
            if h5_file.attrs.get("dataset_schema_version") != V6_SCHEMA:
                return False
            if "image_paths" in h5_file.attrs:
                return False
            required = {
                "bbx_xys": (frames, 2, 3),
                "bbx_tight_xys": (frames, 2, 3),
                "image_paths": (frames,),
                "mask/has_bbx_mask": (frames, 2),
            }
            for key, shape in required.items():
                if key not in h5_file or tuple(h5_file[key].shape) != shape:
                    return False
            forbidden = ("f_imgseq", "imgseq", "mask/has_f_imgseq_mask")
            if any(key in h5_file for key in forbidden):
                return False
            if not bool(h5_file.attrs.get("v6_complete", False)):
                return False
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def convert_one(
    spec: SequenceSpec,
    *,
    train_video_root: Path,
    test_video_root: Path,
    strict_source_bbox: bool,
) -> SequenceResult:
    spec.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = spec.output.with_name(f".{spec.output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    try:
        with h5py.File(spec.source, "r") as source:
            if "kp2d" not in source or "mask/hand_valid_mask" not in source:
                raise KeyError("Source requires kp2d and mask/hand_valid_mask")
            kp2d = np.asarray(source["kp2d"], dtype=np.float32)
            frames = int(source.attrs.get("length", kp2d.shape[0]))
            if kp2d.shape[0] != frames:
                raise ValueError(
                    f"kp2d frames {kp2d.shape[0]} do not match length={frames}"
                )
            hand_valid = np.asarray(source["mask/hand_valid_mask"], dtype=bool)
            tight_bbox, model_bbox, bbox_valid = canonical_bboxes(kp2d, hand_valid)
            source_bbox = (
                np.asarray(source["bbx_xys"], dtype=np.float32)
                if "bbx_xys" in source
                else None
            )
            if source_bbox is not None:
                if source_bbox.shape != model_bbox.shape:
                    raise ValueError(
                        f"Source bbox shape {source_bbox.shape} does not match {model_bbox.shape}"
                    )
                source_bbox_valid = (
                    np.isfinite(source_bbox).all(axis=-1)
                    & (source_bbox[..., 2] > 0)
                )
                if "mask/has_bbx_mask" in source:
                    source_bbox_valid &= np.asarray(
                        source["mask/has_bbx_mask"], dtype=bool
                    )
                bbox_valid &= source_bbox_valid
                tight_bbox[~bbox_valid] = 0.0
                model_bbox[~bbox_valid] = 0.0
            mismatch_slots = source_bbox_mismatches(
                source_bbox, model_bbox, bbox_valid
            )
            if strict_source_bbox and mismatch_slots:
                raise ValueError(
                    f"{mismatch_slots} valid source bbox slots differ from canonical 1.5x GT"
                )
            image_paths = load_image_paths(
                source,
                dataset=spec.dataset,
                split=spec.split,
                frames=frames,
                train_video_root=train_video_root,
                test_video_root=test_video_root,
            )

            with h5py.File(temporary, "w") as output:
                copy_filtered_group(source, source, output)
                output.create_dataset(
                    "bbx_tight_xys",
                    data=tight_bbox,
                    dtype=np.float32,
                    **dataset_kwargs(frames),
                )
                output.create_dataset(
                    "bbx_xys",
                    data=model_bbox,
                    dtype=np.float32,
                    **dataset_kwargs(frames),
                )
                output.create_dataset(
                    "image_paths",
                    data=np.asarray(image_paths, dtype=object),
                    dtype=h5py.string_dtype(encoding="utf-8"),
                    **string_dataset_kwargs(frames),
                )
                mask_group = output.require_group("mask")
                mask_group.create_dataset(
                    "has_bbx_mask",
                    data=bbox_valid,
                    dtype=np.bool_,
                    compression="gzip" if frames else None,
                    compression_opts=4 if frames else None,
                    shuffle=bool(frames),
                )

                output.attrs["length"] = frames
                output.attrs["dataset_id"] = spec.dataset
                output.attrs["split"] = spec.split
                output.attrs["dataset_schema_version"] = V6_SCHEMA
                output.attrs["bbox_schema_version"] = BBOX_SCHEMA
                output.attrs["bbox_source"] = "kp2d_all_21_joints_amodal"
                output.attrs["bbox_tight_expansion"] = 1.0
                output.attrs["bbox_model_expansion"] = BBOX_EXPANSION
                output.attrs["bbox_coordinate_space"] = "full_image_pixels"
                output.attrs["contains_f_imgseq"] = False
                output.attrs["contains_imgseq"] = False
                output.attrs["image_path_format"] = (
                    "video_frame_uri" if spec.dataset == "egodex" else "filesystem_path"
                )
                output.attrs["v6_source_h5"] = str(spec.source.resolve())
                output.attrs["v6_source_size"] = int(spec.source.stat().st_size)
                output.attrs["v6_source_mtime_ns"] = int(spec.source.stat().st_mtime_ns)
                if "first_img" in output and output["first_img"].ndim >= 2:
                    output.attrs["image_height"] = int(output["first_img"].shape[0])
                    output.attrs["image_width"] = int(output["first_img"].shape[1])
                output.attrs["v6_complete"] = True
                output.flush()

        os.replace(temporary, spec.output)
    finally:
        if temporary.exists():
            temporary.unlink()

    if not validate_output(spec.output, frames):
        raise RuntimeError(f"Output validation failed: {spec.output}")
    source_bytes = int(spec.source.stat().st_size)
    output_bytes = int(spec.output.stat().st_size)
    return SequenceResult(
        key=spec.key,
        dataset=spec.dataset,
        split=spec.split,
        source=str(spec.source),
        output=str(spec.output),
        status="converted",
        frames=frames,
        valid_bbox_slots=int(bbox_valid.sum()),
        invalid_hand_slots=int(hand_valid.size - bbox_valid.sum()),
        source_bbox_mismatch_slots=mismatch_slots,
        image_paths=len(image_paths),
        source_bytes=source_bytes,
        output_bytes=output_bytes,
        bbox_sha256=bbox_digest(model_bbox),
        missing_image_paths=int(sum(not path for path in image_paths)),
    )


def collect_specs(
    source_root: Path,
    staging_root: Path,
    datasets: list[str],
    splits: list[str],
    max_files_per_split: int | None,
) -> list[SequenceSpec]:
    specs: list[SequenceSpec] = []
    for dataset in datasets:
        found_dataset = False
        for split in splits:
            source_dir = source_root / dataset / split
            if not source_dir.is_dir():
                continue
            files = sorted(source_dir.glob("*.h5"))
            if max_files_per_split is not None:
                files = files[:max_files_per_split]
            if not files:
                continue
            found_dataset = True
            specs.extend(
                SequenceSpec(
                    dataset=dataset,
                    split=split,
                    source=source,
                    output=staging_root / dataset / split / source.name,
                )
                for source in files
            )
        if not found_dataset:
            raise FileNotFoundError(
                f"No selected HDF5 files found for dataset={dataset} under {source_root}"
            )
    return specs


def load_progress(path: Path) -> dict[str, SequenceResult]:
    completed: dict[str, SequenceResult] = {}
    if not path.is_file():
        return completed
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            result = SequenceResult(**json.loads(line))
        except Exception as exc:
            raise ValueError(f"Invalid progress row {path}:{line_number}: {exc}") from exc
        completed[result.key] = result
    return completed


def append_progress(path: Path, result: SequenceResult) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(asdict(result), ensure_ascii=False, sort_keys=True) + "\n")
        file.flush()
        os.fsync(file.fileno())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--dataset",
        action="append",
        help=(
            "Dataset to build; repeat or use commas. Defaults to all seven "
            "physical datasets plus the OakInk2Clip validall mask variant."
        ),
    )
    parser.add_argument(
        "--split",
        action="append",
        help="Split to build; repeat or use commas. Defaults to every available split.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-files-per-split", type=int)
    parser.add_argument(
        "--allow-source-bbox-mismatch",
        action="store_true",
        help="Publish canonical boxes even if the old source bbox is not exactly GT*1.5.",
    )
    parser.add_argument(
        "--egodex-train-video-root",
        type=Path,
        default=DEFAULT_EGODEX_TRAIN_VIDEO_ROOT,
    )
    parser.add_argument(
        "--egodex-test-video-root",
        type=Path,
        default=DEFAULT_EGODEX_TEST_VIDEO_ROOT,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print the selected inventory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.max_files_per_split is not None and args.max_files_per_split < 1:
        raise SystemExit("--max-files-per-split must be >= 1")

    datasets = parse_repeated(args.dataset, DATASETS)
    splits = parse_repeated(args.split, SPLITS)
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    staging_root = output_root.with_name(f"{output_root.name}.building")
    if not source_root.is_dir():
        raise SystemExit(f"Source root does not exist: {source_root}")
    if output_root.exists():
        raise SystemExit(
            f"Output already exists and will not be overwritten: {output_root}"
        )

    specs = collect_specs(
        source_root,
        staging_root,
        datasets,
        splits,
        args.max_files_per_split,
    )
    inventory = Counter((spec.dataset, spec.split) for spec in specs)
    print(f"Source: {source_root}")
    print(f"Output: {output_root}")
    print(f"Selected files: {len(specs)}")
    for (dataset, split), count in sorted(inventory.items()):
        print(f"  {dataset}/{split}: {count}")
    if args.dry_run:
        return 0

    staging_root.mkdir(parents=True, exist_ok=True)
    progress_path = staging_root / PROGRESS_NAME
    previous = load_progress(progress_path)
    completed: dict[str, SequenceResult] = {}
    pending: list[SequenceSpec] = []
    for spec in specs:
        old = previous.get(spec.key)
        if old is not None and validate_output(spec.output, old.frames):
            completed[spec.key] = old
        else:
            pending.append(spec)
    if completed:
        print(f"Resuming with {len(completed)} validated files; pending={len(pending)}")

    failures: list[str] = []
    convert_kwargs = {
        "train_video_root": args.egodex_train_video_root.expanduser().resolve(),
        "test_video_root": args.egodex_test_video_root.expanduser().resolve(),
        "strict_source_bbox": not args.allow_source_bbox_mismatch,
    }
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_to_spec = {
            executor.submit(convert_one, spec, **convert_kwargs): spec
            for spec in pending
        }
        for done_count, future in enumerate(as_completed(future_to_spec), start=1):
            spec = future_to_spec[future]
            try:
                result = future.result()
            except Exception as exc:
                failures.append(f"{spec.key}: {type(exc).__name__}: {exc}")
                print(f"[ERROR] {failures[-1]}", flush=True)
                continue
            completed[result.key] = result
            append_progress(progress_path, result)
            if done_count == 1 or done_count % 100 == 0 or done_count == len(pending):
                print(
                    f"[{done_count}/{len(pending)}] {result.key}: "
                    f"frames={result.frames}, valid_boxes={result.valid_bbox_slots}",
                    flush=True,
                )

    missing = [spec.key for spec in specs if spec.key not in completed]
    if failures or missing:
        print("V6 build is incomplete; staging data was preserved for resume.")
        for failure in failures[:20]:
            print(f"  {failure}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more failures")
        return 1

    ordered = [completed[spec.key] for spec in specs]
    manifest = {
        "schema": V6_SCHEMA,
        "bbox_schema": BBOX_SCHEMA,
        "bbox_model_expansion": BBOX_EXPANSION,
        "created_at": utc_now(),
        "source_root": str(source_root),
        "output_root": str(output_root),
        "datasets": datasets,
        "splits": splits,
        "selection": (
            "full" if args.max_files_per_split is None else "limited_smoke"
        ),
        "max_files_per_split": args.max_files_per_split,
        "counts": {
            f"{dataset}/{split}": count
            for (dataset, split), count in sorted(inventory.items())
        },
        "total_files": len(ordered),
        "total_frames": int(sum(result.frames for result in ordered)),
        "total_valid_bbox_slots": int(
            sum(result.valid_bbox_slots for result in ordered)
        ),
        "total_source_bbox_mismatch_slots": int(
            sum(result.source_bbox_mismatch_slots for result in ordered)
        ),
        "total_missing_image_paths": int(
            sum(result.missing_image_paths for result in ordered)
        ),
        "total_source_bytes": int(sum(result.source_bytes for result in ordered)),
        "total_output_bytes": int(sum(result.output_bytes for result in ordered)),
        "files": [asdict(result) for result in ordered],
    }
    manifest_path = staging_root / MANIFEST_NAME
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_manifest, manifest_path)
    os.replace(staging_root, output_root)
    print(
        f"Published {len(ordered)} files / {manifest['total_frames']} frames to {output_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
