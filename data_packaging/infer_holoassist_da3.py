#!/usr/bin/env python3
"""Run DA3 on deduplicated HoloAssist Fine-clip first frames."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np


DEFAULT_DA3_REPO = Path("/inspire/hdd/project/robot-dna/ky26130/Depth-Anything-3")
DEFAULT_MODEL = DEFAULT_DA3_REPO / "checkpoints"
MANIFEST_SCHEMA = "holoassist_fine_hamer_pseudogt_v1"


@dataclass(frozen=True)
class Sample:
    video_path: Path
    frame_index: int
    output_path: Path
    rel_path: str
    intrinsics: np.ndarray
    expected_size: tuple[int, int]
    join_keys: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate raw DA3 depth for the unique first-frame entries in a "
            "HoloAssist manifest."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--da3-repo", type=Path, default=DEFAULT_DA3_REPO)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--device",
        default="auto",
        help="'auto' maps shard id across visible CUDA devices.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help=(
            "Must remain 1: DA3 interprets a list as views of one scene, not "
            "an independent batch."
        ),
    )
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument(
        "--process-res-method",
        choices=(
            "upper_bound_resize",
            "lower_bound_resize",
            "upper_bound_crop",
            "lower_bound_crop",
        ),
        default="upper_bound_resize",
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Recompute valid existing depth files.",
    )
    parser.set_defaults(resume=True)
    parser.add_argument(
        "--no-intrinsics",
        action="store_false",
        dest="use_intrinsics",
        help="Do not pass HoloAssist K to DA3.",
    )
    parser.set_defaults(use_intrinsics=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Decode and validate up to ten assigned frames without loading DA3.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size != 1:
        raise ValueError(
            "--batch-size must be 1; DA3 list inputs are correlated views, "
            "so batching unrelated clip first frames would change predictions"
        )
    if args.process_res <= 0:
        raise ValueError("--process-res must be positive")
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("--shard-id must satisfy 0 <= id < num-shards")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")


def _safe_relative_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path.suffix != ".npy":
        raise ValueError(f"Unsafe DA3 rel_path: {value!r}")
    return path


def load_samples(args: argparse.Namespace) -> list[Sample]:
    with args.manifest.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise ValueError(f"Unsupported HoloAssist manifest: {args.manifest}")
    if manifest.get("stage") != "fine_clip_manifest":
        raise ValueError(f"Not a Fine-clip manifest: {args.manifest}")

    all_samples: list[Sample] = []
    seen_paths: set[str] = set()
    for item in manifest.get("da3_files", []):
        rel_path = str(item["rel_path"])
        if rel_path in seen_paths:
            raise ValueError(f"Duplicate DA3 rel_path in manifest: {rel_path}")
        seen_paths.add(rel_path)
        relative = _safe_relative_path(rel_path)
        K = np.asarray(item["cam_in"], dtype=np.float32)
        if K.shape != (3, 3) or not np.isfinite(K).all():
            raise ValueError(f"Invalid intrinsics for {rel_path}: {K.shape}")
        video_path = Path(item["video_path"])
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        frame_index = int(item["source_frame_index"])
        if frame_index < 0:
            raise ValueError(f"Negative video frame for {rel_path}: {frame_index}")
        all_samples.append(
            Sample(
                video_path=video_path,
                frame_index=frame_index,
                output_path=args.output_root / relative,
                rel_path=rel_path,
                intrinsics=K,
                expected_size=(
                    int(item["image_width"]),
                    int(item["image_height"]),
                ),
                join_keys=tuple(str(value) for value in item.get("join_keys", [])),
            )
        )
    samples = [
        sample
        for index, sample in enumerate(all_samples)
        if index % args.num_shards == args.shard_id
    ]
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        raise ValueError("No DA3 samples selected")
    return samples


class VideoDecoder:
    """Keep one OpenCV handle alive while adjacent samples share a video."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self.capture: cv2.VideoCapture | None = None

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.path = None

    def read_rgb(self, sample: Sample) -> np.ndarray:
        if self.path != sample.video_path:
            self.close()
            self.capture = cv2.VideoCapture(str(sample.video_path))
            self.path = sample.video_path
            if not self.capture.isOpened():
                self.close()
                raise RuntimeError(f"Cannot open video: {sample.video_path}")
        assert self.capture is not None
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, sample.frame_index)
        ok, image_bgr = self.capture.read()
        if not ok or image_bgr is None:
            raise RuntimeError(
                f"Cannot decode {sample.video_path} frame {sample.frame_index}"
            )
        width, height = sample.expected_size
        if image_bgr.shape[:2] != (height, width):
            raise RuntimeError(
                f"{sample.video_path} frame {sample.frame_index}: "
                f"decoded={image_bgr.shape[:2]}, expected={(height, width)}"
            )
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def valid_existing_depth(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        depth = np.load(path, allow_pickle=False)
    except Exception:
        return False
    return bool(
        depth.dtype == np.float32
        and depth.ndim == 2
        and np.isfinite(depth).all()
        and (depth > 0).any()
    )


def atomic_save_depth(path: Path, depth: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, depth)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def validate_depth(depth: Any, sample: Sample) -> np.ndarray:
    value = np.asarray(depth, dtype=np.float32)
    if value.ndim != 2 or not np.isfinite(value).all() or not (value > 0).any():
        raise RuntimeError(
            f"{sample.rel_path}: invalid DA3 depth {value.shape}/{value.dtype}"
        )
    return value


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def dry_run(samples: list[Sample]) -> int:
    decoder = VideoDecoder()
    try:
        for sample in samples[:10]:
            image = decoder.read_rgb(sample)
            print(
                f"{sample.video_path.name}#frame={sample.frame_index:06d} "
                f"image={image.shape} K={sample.intrinsics.shape} "
                f"-> {sample.output_path}"
            )
    finally:
        decoder.close()
    print(f"Dry run passed for {min(10, len(samples))}/{len(samples)} samples.")
    return 0


def choose_device(requested: str, torch: Any, shard_id: int) -> str:
    if requested != "auto":
        return requested
    count = int(torch.cuda.device_count())
    if count <= 0:
        raise RuntimeError("No CUDA device is visible for DA3 inference")
    return f"cuda:{shard_id % count}"


def import_depth_only_da3(src_root: Path) -> Any:
    """Import DA3 without eager optional export/evaluation dependencies.

    This runner never requests exports and never passes extrinsics.  Upstream
    nevertheless imports MoviePy/PLY/evo eagerly, so provide explicit guards
    whose functions fail loudly if those unused code paths are ever reached.
    """
    import types

    export_module = types.ModuleType("depth_anything_3.utils.export")

    def disabled_export(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("DA3 export is disabled in the depth-only runner")

    export_module.export = disabled_export
    pose_module = types.ModuleType("depth_anything_3.utils.pose_align")

    def disabled_pose_alignment(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError(
            "Pose alignment is disabled because this runner passes no extrinsics"
        )

    pose_module.align_poses_umeyama = disabled_pose_alignment
    pose_module.batch_align_poses_umeyama = disabled_pose_alignment
    sys.modules["depth_anything_3.utils.export"] = export_module
    sys.modules["depth_anything_3.utils.pose_align"] = pose_module
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3


def run_inference(samples: list[Sample], args: argparse.Namespace) -> int:
    pending: list[Sample] = []
    skipped = 0
    for sample in samples:
        if args.resume and valid_existing_depth(sample.output_path):
            skipped += 1
        else:
            pending.append(sample)
    print(f"assigned={len(samples)} valid_existing={skipped} pending={len(pending)}")
    if not pending:
        return 0

    import torch

    src_root = args.da3_repo.resolve() / "src"
    if not src_root.is_dir():
        raise FileNotFoundError(f"Missing DA3 src: {src_root}")
    DepthAnything3 = import_depth_only_da3(src_root)

    device = choose_device(args.device, torch, args.shard_id)
    print(f"Loading DA3 from {args.model.resolve()} on {device}")
    model = DepthAnything3.from_pretrained(
        str(args.model.resolve()),
        local_files_only=True,
    ).to(device)
    model.eval()

    decoder = VideoDecoder()
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for batch_start in range(0, len(pending), args.batch_size):
            batch = pending[batch_start : batch_start + args.batch_size]
            images: list[np.ndarray] = []
            readable: list[Sample] = []
            for sample in batch:
                try:
                    images.append(decoder.read_rgb(sample))
                    readable.append(sample)
                except Exception as exc:
                    failures.append({"rel_path": sample.rel_path, "error": repr(exc)})
            if readable:
                try:
                    intrinsics = (
                        np.stack(
                            [sample.intrinsics for sample in readable],
                            axis=0,
                        ).astype(np.float32)
                        if args.use_intrinsics
                        else None
                    )
                    with torch.inference_mode():
                        prediction = model.inference(
                            image=images,
                            intrinsics=intrinsics,
                            process_res=args.process_res,
                            process_res_method=args.process_res_method,
                        )
                    if prediction.depth is None or len(prediction.depth) != len(
                        readable
                    ):
                        raise RuntimeError("DA3 returned the wrong batch length")
                    for index, sample in enumerate(readable):
                        depth = validate_depth(prediction.depth[index], sample)
                        atomic_save_depth(sample.output_path, depth)
                        results.append(
                            {
                                "rel_path": sample.rel_path,
                                "shape": list(depth.shape),
                            }
                        )
                except Exception as exc:
                    for sample in readable:
                        failures.append(
                            {"rel_path": sample.rel_path, "error": repr(exc)}
                        )
            batch_number = batch_start // args.batch_size + 1
            total_batches = (len(pending) + args.batch_size - 1) // args.batch_size
            print(
                f"[{batch_number}/{total_batches}] saved={len(results)} "
                f"failed={len(failures)} elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    finally:
        decoder.close()

    report = {
        "stage": "holoassist_da3",
        "manifest": str(args.manifest.resolve()),
        "output_root": str(args.output_root.resolve()),
        "model": str(args.model.resolve()),
        "process_res": args.process_res,
        "process_res_method": args.process_res_method,
        "use_intrinsics": args.use_intrinsics,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "assigned": len(samples),
        "skipped_valid_existing": skipped,
        "saved": len(results),
        "failed": len(failures),
        "results": results,
        "failures": failures,
    }
    report_path = args.output_root / (
        f"_holoassist_da3_{args.manifest.stem}_shard_"
        f"{args.shard_id:03d}_of_{args.num_shards:03d}.json"
    )
    atomic_write_json(report_path, report)
    return 1 if failures else 0


def main() -> int:
    args = parse_args()
    validate_args(args)
    samples = load_samples(args)
    print(f"Manifest: {args.manifest.resolve()}")
    print(f"Output root: {args.output_root.resolve()}")
    print(f"Shard: {args.shard_id}/{args.num_shards}; samples={len(samples)}")
    if args.dry_run:
        return dry_run(samples)
    return run_inference(samples, args)


if __name__ == "__main__":
    raise SystemExit(main())
