#!/usr/bin/env python3
"""Build resumable first-frame DA3 scene sidecars for packaged reconstruction H5.

HOT3D remains the default contract.  ``--dataset-id xperience`` enables the
same join-key sidecar layout for variable-length Xperience action packages.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import h5py
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = "hot3d_da3_scene_v1"
DEFAULT_INPUT_DIR = Path(
    "/inspire/qb-ilm2/project/robot-body/public/qiuyang/"
    "hot3d_raw/main/train"
)
DEFAULT_OUTPUT_DIR = Path(
    "/inspire/qb-ilm2/project/robot-body/public/qiuyang/"
    "hot3d_raw/sidecars/da3/hot3d/train"
)
DEFAULT_DA3_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/Depth-Anything-3"
)


@dataclass(frozen=True)
class SourceSpec:
    source_h5: Path
    output_h5: Path
    join_key: str
    length: int
    first_locator: str
    K_fullimg: np.ndarray


@dataclass(frozen=True)
class FailureRecord:
    join_key: str
    source_h5: str
    error: str


def schema_version_for_dataset(dataset_id: str) -> str:
    normalized = str(dataset_id).strip().lower()
    return SCHEMA_VERSION if normalized == "hot3d" else f"{normalized}_da3_scene_v1"


def _decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _source_sort_key(path: Path) -> tuple[int, int | str]:
    suffix = path.stem.removeprefix("seq_")
    return (0, int(suffix)) if suffix.isdigit() else (1, path.name)


def shard_items(
    items: list[Path],
    num_shards: int,
    shard_id: int,
    strategy: str,
) -> list[Path]:
    if num_shards < 1 or not 0 <= shard_id < num_shards:
        raise ValueError(
            f"Expected 0 <= shard_id < num_shards, got {shard_id}/{num_shards}"
        )
    if strategy == "round_robin":
        return items[shard_id::num_shards]
    if strategy == "contiguous":
        start = len(items) * shard_id // num_shards
        stop = len(items) * (shard_id + 1) // num_shards
        return items[start:stop]
    raise ValueError(f"Unsupported shard strategy: {strategy}")


def read_source_spec(
    source_h5: Path,
    output_dir: Path,
    *,
    expected_dataset_id: str = "hot3d",
) -> SourceSpec:
    with h5py.File(source_h5, "r") as h5_file:
        if str(h5_file.attrs.get("status", "")) != "complete":
            raise ValueError(f"{source_h5}: source status is not complete")
        actual_dataset_id = str(h5_file.attrs.get("dataset_id", "")).lower()
        if actual_dataset_id != str(expected_dataset_id).lower():
            raise ValueError(
                f"{source_h5}: source dataset_id={actual_dataset_id!r}, "
                f"expected {expected_dataset_id!r}"
            )
        if bool(h5_file.attrs.get("contains_xyzmap", False)):
            raise ValueError(
                f"{source_h5}: main H5 unexpectedly contains xyzmap; use one scene source"
            )
        length = int(h5_file.attrs.get("length", -1))
        if str(expected_dataset_id).lower() == "hot3d" and length != 120:
            raise ValueError(f"{source_h5}: expected HOT3D length=120, got {length}")
        if length <= 0:
            raise ValueError(f"{source_h5}: expected positive length, got {length}")
        join_key = _decode_text(h5_file.attrs.get("join_key", "")).strip()
        if not join_key:
            raise ValueError(f"{source_h5}: missing join_key")
        if "image_paths" not in h5_file:
            raise KeyError(f"{source_h5}: missing image_paths")
        image_paths = h5_file["image_paths"]
        if image_paths.shape != (length,):
            raise ValueError(
                f"{source_h5}: expected image_paths {(length,)}, got {image_paths.shape}"
            )
        first_locator = _decode_text(image_paths[0]).strip()
        if not first_locator:
            raise ValueError(f"{source_h5}: first image locator is empty")
        if "K_fullimg" not in h5_file:
            raise KeyError(f"{source_h5}: missing K_fullimg")
        K_fullimg = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
        if K_fullimg.shape != (3, 3) or not np.isfinite(K_fullimg).all():
            raise ValueError(f"{source_h5}: invalid K_fullimg")
        if K_fullimg[0, 0] <= 0 or K_fullimg[1, 1] <= 0:
            raise ValueError(f"{source_h5}: non-positive focal length")

    output_h5 = output_dir / f"{join_key}.h5"
    return SourceSpec(
        source_h5=source_h5.resolve(),
        output_h5=output_h5,
        join_key=join_key,
        length=length,
        first_locator=first_locator,
        K_fullimg=K_fullimg,
    )


def checkpoint_metadata(checkpoint: Path) -> dict[str, Any]:
    checkpoint = checkpoint.expanduser().resolve()
    config_path = checkpoint / "config.json"
    weights_path = checkpoint / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"DA3 checkpoint must contain config.json and model.safetensors: {checkpoint}"
        )
    config_stat = config_path.stat()
    weights_stat = weights_path.stat()
    return {
        "da3_checkpoint": str(checkpoint),
        "da3_config_size": int(config_stat.st_size),
        "da3_config_mtime_ns": int(config_stat.st_mtime_ns),
        "da3_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "da3_weights_size": int(weights_stat.st_size),
        "da3_weights_mtime_ns": int(weights_stat.st_mtime_ns),
    }


def expected_metadata(
    spec: SourceSpec,
    *,
    checkpoint_meta: dict[str, Any],
    process_res: int,
    process_res_method: str,
    dataset_id: str = "hot3d",
    split: str = "train",
) -> dict[str, Any]:
    source_stat = spec.source_h5.stat()
    return {
        "schema_version": schema_version_for_dataset(dataset_id),
        "source_h5": str(spec.source_h5),
        "source_size": int(source_stat.st_size),
        "source_mtime_ns": int(source_stat.st_mtime_ns),
        "source_length": int(spec.length),
        "cache_key": spec.join_key,
        "dataset": str(dataset_id),
        "split": str(split),
        "source_first_locator_sha256": _text_sha256(spec.first_locator),
        "source_K_fullimg_sha256": _array_sha256(spec.K_fullimg),
        "da3_process_res": int(process_res),
        "da3_process_res_method": str(process_res_method),
        "depth_scale": "raw_nested_metric",
        "depth_to_hand_alignment": "none",
        "coordinate_space": "camera",
        **checkpoint_meta,
    }


def sidecar_is_complete(
    path: Path,
    metadata: dict[str, Any],
    *,
    full_audit: bool = False,
) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    try:
        with h5py.File(path, "r") as h5_file:
            if str(h5_file.attrs.get("status", "")) != "complete":
                return False, "status is not complete"
            for key, expected in metadata.items():
                if key not in h5_file.attrs:
                    return False, f"missing metadata {key}"
                actual = h5_file.attrs[key]
                if isinstance(actual, bytes):
                    actual = actual.decode("utf-8")
                if str(actual) != str(expected):
                    return False, f"metadata mismatch: {key}"
            for key in ("first_img", "xyzmap", "K_depth"):
                if key not in h5_file:
                    return False, f"missing dataset {key}"
            first_img = h5_file["first_img"]
            xyzmap = h5_file["xyzmap"]
            K_depth = h5_file["K_depth"]
            if (
                first_img.ndim != 3
                or first_img.shape[-1] != 3
                or first_img.dtype != np.uint8
            ):
                return False, "invalid first_img"
            if (
                xyzmap.shape != first_img.shape
                or xyzmap.dtype != np.float32
            ):
                return False, "invalid xyzmap"
            if K_depth.shape != (3, 3) or K_depth.dtype != np.float32:
                return False, "invalid K_depth"
            if "condition_mask/has_scene_mask" not in h5_file:
                return False, "missing condition_mask/has_scene_mask"
            scene_mask = h5_file["condition_mask/has_scene_mask"]
            if scene_mask.shape != (int(metadata["source_length"]),):
                return False, "invalid has_scene_mask"
            if not bool(h5_file.attrs.get("xyzmap_all_finite", False)):
                return False, "xyzmap finite audit is missing"
            if float(h5_file.attrs.get("depth_max", 0.0)) <= 0.0:
                return False, "invalid depth range"
            if full_audit:
                xyzmap_value = np.asarray(xyzmap, dtype=np.float32)
                K_depth_value = np.asarray(K_depth, dtype=np.float32)
                scene_mask_value = np.asarray(scene_mask, dtype=np.bool_)
                if not np.isfinite(xyzmap_value).all():
                    return False, "xyzmap contains non-finite values"
                if not np.isfinite(K_depth_value).all():
                    return False, "K_depth contains non-finite values"
                if K_depth_value[0, 0] <= 0 or K_depth_value[1, 1] <= 0:
                    return False, "K_depth has non-positive focal length"
                if not bool(scene_mask_value.all()):
                    return False, "has_scene_mask contains false values"
                valid_depth = xyzmap_value[..., 2][xyzmap_value[..., 2] > 0]
                if valid_depth.size == 0:
                    return False, "xyzmap has no positive depth"
                if not np.isclose(
                    float(valid_depth.min()),
                    float(h5_file.attrs.get("depth_min", np.nan)),
                    rtol=1e-5,
                    atol=1e-6,
                ):
                    return False, "depth_min audit mismatch"
                if not np.isclose(
                    float(valid_depth.max()),
                    float(h5_file.attrs.get("depth_max", np.nan)),
                    rtol=1e-5,
                    atol=1e-6,
                ):
                    return False, "depth_max audit mismatch"
    except Exception as exc:
        return False, f"unreadable: {exc}"
    return True, "complete"


def write_sidecar_atomic(
    spec: SourceSpec,
    *,
    metadata: dict[str, Any],
    first_img: np.ndarray,
    xyzmap: np.ndarray,
    K_depth: np.ndarray,
) -> None:
    first_img = np.ascontiguousarray(first_img, dtype=np.uint8)
    xyzmap = np.ascontiguousarray(xyzmap, dtype=np.float32)
    K_depth = np.ascontiguousarray(K_depth, dtype=np.float32)
    if first_img.ndim != 3 or first_img.shape[-1] != 3:
        raise ValueError(f"Invalid first_img shape: {first_img.shape}")
    if xyzmap.shape != first_img.shape or not np.isfinite(xyzmap).all():
        raise ValueError(f"Invalid xyzmap: {xyzmap.shape}/{xyzmap.dtype}")
    if K_depth.shape != (3, 3) or not np.isfinite(K_depth).all():
        raise ValueError(f"Invalid K_depth: {K_depth.shape}/{K_depth.dtype}")
    if K_depth[0, 0] <= 0 or K_depth[1, 1] <= 0:
        raise ValueError("K_depth has non-positive focal length")
    valid_depth = xyzmap[..., 2][xyzmap[..., 2] > 0]
    if valid_depth.size == 0:
        raise ValueError("xyzmap has no positive depth")

    spec.output_h5.parent.mkdir(parents=True, exist_ok=True)
    temporary = spec.output_h5.with_name(
        f".{spec.output_h5.name}.tmp-{os.getpid()}"
    )
    try:
        with h5py.File(temporary, "w") as h5_file:
            for key, value in metadata.items():
                h5_file.attrs[key] = value
            h5_file.attrs["join_key"] = spec.join_key
            h5_file.attrs["status"] = "writing"
            h5_file.attrs["contains_first_img"] = True
            h5_file.attrs["contains_xyzmap"] = True
            h5_file.attrs["xyzmap_all_finite"] = True
            h5_file.attrs["scene_height"] = int(first_img.shape[0])
            h5_file.attrs["scene_width"] = int(first_img.shape[1])
            h5_file.attrs["depth_min"] = float(valid_depth.min())
            h5_file.attrs["depth_max"] = float(valid_depth.max())
            h5_file.create_dataset(
                "first_img",
                data=first_img,
                dtype=np.uint8,
                compression="gzip",
                compression_opts=1,
                shuffle=True,
            )
            h5_file.create_dataset(
                "xyzmap",
                data=xyzmap,
                dtype=np.float32,
                compression="gzip",
                compression_opts=1,
                shuffle=True,
            )
            h5_file.create_dataset("K_depth", data=K_depth, dtype=np.float32)
            condition_mask = h5_file.create_group("condition_mask")
            condition_mask.create_dataset(
                "has_scene_mask",
                data=np.ones(spec.length, dtype=np.bool_),
                dtype=np.bool_,
                compression="gzip",
                compression_opts=1,
            )
            h5_file.attrs["status"] = "complete"
            h5_file.flush()
        os.replace(temporary, spec.output_h5)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _chunked(values: list[SourceSpec], batch_size: int) -> Iterable[list[SourceSpec]]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def infer_batch(
    specs: list[SourceSpec],
    *,
    runtime: dict[str, Any],
    args: argparse.Namespace,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    from model.online_da3 import infer_scene_from_paths

    scene = infer_scene_from_paths(
        [[spec.first_locator] for spec in specs],
        torch.from_numpy(np.stack([spec.K_fullimg for spec in specs])),
        runtime=runtime,
        process_res=args.process_res,
        process_res_method=args.process_res_method,
        decode_workers=args.decode_workers,
        inference_batch_size=args.inference_batch_size,
    )
    images = torch.as_tensor(scene["scene_first_img"]).detach().cpu().numpy()
    xyzmaps = torch.as_tensor(scene["scene_xyzmap"]).detach().cpu().numpy()
    intrinsics = torch.as_tensor(scene["scene_K_depth"]).detach().cpu().numpy()
    if images.shape[0] != len(specs) or xyzmaps.shape[0] != len(specs):
        raise RuntimeError("DA3 batch output count mismatch")
    return [
        (images[index], xyzmaps[index], intrinsics[index])
        for index in range(len(specs))
    ]


def build_specs(args: argparse.Namespace) -> tuple[list[SourceSpec], dict[str, Any]]:
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Packaged H5 input directory not found: {input_dir}")
    source_files = sorted(input_dir.glob("*.h5"), key=_source_sort_key)
    if not source_files:
        raise RuntimeError(f"No packaged H5 files under {input_dir}")
    source_files = shard_items(
        source_files,
        args.num_shards,
        args.shard_id,
        args.shard_strategy,
    )
    if args.limit is not None:
        source_files = source_files[: args.limit]
    if not source_files:
        raise RuntimeError("No packaged H5 files selected")
    specs = [
        read_source_spec(
            path,
            output_dir,
            expected_dataset_id=args.dataset_id,
        )
        for path in source_files
    ]
    if len({spec.join_key for spec in specs}) != len(specs):
        raise RuntimeError("Duplicate join_key in selected shard")
    return specs, checkpoint_metadata(args.checkpoint)


def run(args: argparse.Namespace) -> int:
    if str(args.dataset_id).strip().lower() == "xperience":
        from script.build_xperience_native_depth_sidecars import (
            run_from_legacy_da3_args,
        )

        print(
            "Xperience provides released metric stereo depth; routing the legacy "
            "DA3 stage to native-depth sidecar construction.",
            flush=True,
        )
        return run_from_legacy_da3_args(args)

    specs, checkpoint_meta = build_specs(args)
    pending: list[tuple[SourceSpec, dict[str, Any]]] = []
    resumed = 0
    for spec in specs:
        metadata = expected_metadata(
            spec,
            checkpoint_meta=checkpoint_meta,
            process_res=args.process_res,
            process_res_method=args.process_res_method,
            dataset_id=args.dataset_id,
            split=args.split,
        )
        complete, reason = sidecar_is_complete(
            spec.output_h5,
            metadata,
            full_audit=args.full_audit,
        )
        if complete and not args.overwrite:
            resumed += 1
        else:
            if spec.output_h5.exists() and not args.overwrite:
                print(
                    f"[resume] rebuild {spec.output_h5.name}: {reason}",
                    flush=True,
                )
            pending.append((spec, metadata))

    print(
        f"selected={len(specs)} pending={len(pending)} resumed={resumed} "
        f"shard={args.shard_id}/{args.num_shards}",
        flush=True,
    )
    if args.dry_run:
        for spec, _metadata in pending[:5]:
            print(
                f"[pending] {spec.source_h5.name} -> {spec.output_h5.name} "
                f"locator={spec.first_locator[:100]}",
                flush=True,
            )
        print("DRY_RUN complete; DA3 was not loaded and no sidecars were written.")
        return 0
    if not pending:
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    usage = os.statvfs(args.output_dir)
    free_gib = usage.f_bavail * usage.f_frsize / 1024**3
    if free_gib < args.min_free_gib:
        raise RuntimeError(
            f"Only {free_gib:.2f} GiB free under {args.output_dir}; "
            f"minimum is {args.min_free_gib:.2f} GiB"
        )

    from model.online_da3 import build_da3_runtime

    runtime = build_da3_runtime(
        da3_root=args.da3_root,
        checkpoint=args.checkpoint,
        device=args.device,
    )
    started = time.perf_counter()
    written = 0
    failures: list[FailureRecord] = []
    progress_path = args.output_dir / (
        f"progress.shard_{args.shard_id:03d}_of_{args.num_shards:03d}.jsonl"
    )
    progress_path.parent.mkdir(parents=True, exist_ok=True)

    def process_one_batch(batch: list[tuple[SourceSpec, dict[str, Any]]]) -> None:
        nonlocal written
        batch_specs = [item[0] for item in batch]
        outputs = infer_batch(batch_specs, runtime=runtime, args=args)
        for (spec, metadata), (first_img, xyzmap, K_depth) in zip(
            batch, outputs, strict=True
        ):
            write_sidecar_atomic(
                spec,
                metadata=metadata,
                first_img=first_img,
                xyzmap=xyzmap,
                K_depth=K_depth,
            )
            written += 1
            record = {
                "join_key": spec.join_key,
                "source_h5": str(spec.source_h5),
                "output_h5": str(spec.output_h5),
                "status": "written",
                "elapsed_seconds": time.perf_counter() - started,
            }
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            print(
                f"[{written}/{len(pending)}] {spec.join_key} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )

    pending_pairs = list(pending)
    for batch in _chunked(pending_pairs, args.batch_size):
        try:
            process_one_batch(batch)
        except Exception as batch_exc:
            if args.fail_fast:
                raise
            if len(batch) > 1:
                print(
                    f"[retry] batch of {len(batch)} failed: {batch_exc!r}; "
                    "retrying samples individually",
                    flush=True,
                )
                retry_items = batch
            else:
                retry_items = []
                spec = batch[0][0]
                failures.append(
                    FailureRecord(
                        join_key=spec.join_key,
                        source_h5=str(spec.source_h5),
                        error=repr(batch_exc),
                    )
                )
                print(f"[failed] {spec.join_key}: {batch_exc!r}", flush=True)
            for item in retry_items:
                try:
                    process_one_batch([item])
                except Exception as exc:
                    spec = item[0]
                    failures.append(
                        FailureRecord(
                            join_key=spec.join_key,
                            source_h5=str(spec.source_h5),
                            error=repr(exc),
                        )
                    )
                    print(f"[failed] {spec.join_key}: {exc!r}", flush=True)

    manifest = {
        "schema_version": schema_version_for_dataset(args.dataset_id),
        "dataset_id": args.dataset_id,
        "split": args.split,
        "input_dir": str(args.input_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "selected": len(specs),
        "resumed": resumed,
        "written": written,
        "failures": [asdict(record) for record in failures],
        "elapsed_seconds": time.perf_counter() - started,
    }
    manifest_path = args.output_dir / (
        f"manifest.shard_{args.shard_id:03d}_of_{args.num_shards:03d}.json"
    )
    _atomic_write_json(manifest_path, manifest)
    print(f"Manifest: {manifest_path}", flush=True)
    return 1 if failures else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset-id", default="hot3d")
    parser.add_argument("--split", default="train")
    parser.add_argument("--da3-root", type=Path, default=DEFAULT_DA3_ROOT)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_DA3_ROOT / "checkpoints",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument(
        "--process-res-method",
        choices=("upper_bound_resize", "lower_bound_resize"),
        default="upper_bound_resize",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--inference-batch-size", type=int, default=1)
    parser.add_argument("--decode-workers", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument(
        "--shard-strategy",
        choices=("contiguous", "round_robin"),
        default="contiguous",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-free-gib", type=float, default=20.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--full-audit",
        action="store_true",
        help="Read and validate every xyzmap value while checking resume state.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.process_res <= 0:
        parser.error("--process-res must be positive")
    if args.batch_size <= 0 or args.inference_batch_size <= 0:
        parser.error("--batch-size and --inference-batch-size must be positive")
    if args.decode_workers <= 0:
        parser.error("--decode-workers must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.min_free_gib < 0:
        parser.error("--min-free-gib must be non-negative")
    if not args.dataset_id.strip() or not args.split.strip():
        parser.error("--dataset-id and --split must be non-empty")
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
