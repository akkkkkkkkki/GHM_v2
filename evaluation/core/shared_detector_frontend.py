from __future__ import annotations

import argparse
import faulthandler
import fcntl
import hashlib
import json
import os
import resource
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.ego_image_paths import DEFAULT_DIRECT_RGB_ROOT  # noqa: E402
from script.eval_metrics.h5_sample import (
    load_eval_sample,
    prepare_image_paths,
)  # noqa: E402


SCHEMA_VERSION = 2
IMAGE_RESOLVER_VERSION = "prepare_image_paths_direct_rgb_v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decode_paths(value: Any) -> list[str]:
    array = np.asarray(value)
    result = []
    for item in array.reshape(-1).tolist():
        if isinstance(item, bytes):
            item = item.decode("utf-8")
        result.append(str(item))
    return result


def image_paths_from_h5(
    path: Path,
    image_root: Path,
    frame_cache_dir: Path | None = None,
    direct_rgb_root: Path | None = DEFAULT_DIRECT_RGB_ROOT,
) -> list[Path]:
    sample = load_eval_sample(path)
    length = int(sample.get("length", 0))
    prepare_image_paths(
        sample,
        image_root,
        frame_cache_dir,
        length=length,
        direct_rgb_root=direct_rgb_root,
    )
    meta = sample.get("meta")
    raw_paths = (
        _decode_paths(meta["img_paths"])
        if isinstance(meta, dict) and "img_paths" in meta
        else []
    )
    if not raw_paths:
        raise KeyError(
            f"{path} has no image paths; shared detection requires source RGB frames"
        )
    if length <= 0:
        length = len(raw_paths)
    if len(raw_paths) < length:
        raise ValueError(
            f"Image-path length mismatch in {path}: paths={len(raw_paths)}, length={length}"
        )
    paths = []
    for raw in raw_paths[:length]:
        candidate = Path(raw)
        paths.append(candidate if candidate.is_absolute() else image_root / candidate)
    missing = [candidate for candidate in paths if not candidate.is_file()]
    if missing:
        examples = ", ".join(str(candidate) for candidate in missing[:3])
        raise FileNotFoundError(
            f"{len(missing)}/{len(paths)} source RGB frames are missing for {path}; "
            f"examples: {examples}"
        )
    return paths


def image_signature(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        try:
            stat = path.stat()
            row = f"{path}\0{stat.st_size}\0{stat.st_mtime_ns}\n"
        except FileNotFoundError:
            row = f"{path}\0missing\n"
        digest.update(row.encode("utf-8"))
    return digest.hexdigest()


def xyxy_to_square(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = [float(value) for value in box]
    size = max(x2 - x1, y2 - y1)
    return np.asarray([(x1 + x2) / 2.0, (y1 + y2) / 2.0, size], dtype=np.float32)


def expected_manifest(
    source_h5: Path,
    weights: Path,
    paths: list[Path],
    threshold: float,
    *,
    detector_sha256: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "image_resolver_version": IMAGE_RESOLVER_VERSION,
        "source_h5": str(source_h5.resolve()),
        "detector_weights": str(weights.resolve()),
        "detector_sha256": (
            detector_sha256 if detector_sha256 is not None else sha256_file(weights)
        ),
        "threshold": float(threshold),
        "image_signature": image_signature(paths),
        "num_frames": len(paths),
        "hand_order": ["left", "right"],
        "class_mapping": {"0": "left", "1": "right"},
    }


def cache_matches(path: Path, expected: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return all(current.get(key) == value for key, value in expected.items())


def detector_lock_path(out_dir: Path) -> Path:
    """Return the lock shared by every reader/writer of one detector sequence."""

    return out_dir.parent / f".{out_dir.name}.lock"


@contextmanager
def detector_cache_lock(out_dir: Path, *, shared: bool = False):
    """Serialize detector writes and allow baseline readers to pin an artifact."""

    lock_path = detector_lock_path(out_dir)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(lock_file.fileno(), operation)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def shared_detector_cache_current(
    source_h5: Path,
    out_dir: Path,
    weights: Path,
    image_root: Path = Path("/"),
    frame_cache_dir: Path | None = None,
    direct_rgb_root: Path | None = DEFAULT_DIRECT_RGB_ROOT,
    threshold: float = 0.2,
    force: bool = False,
    *,
    detector_sha256: str | None = None,
) -> bool:
    """Return whether all shared-detector artifacts match the requested inputs."""
    source_h5 = source_h5.expanduser().resolve()
    out_dir = out_dir.expanduser().resolve()
    weights = weights.expanduser().resolve()
    image_root = image_root.expanduser().resolve()
    frame_cache_dir = (
        frame_cache_dir.expanduser().resolve() if frame_cache_dir is not None else None
    )
    direct_rgb_root = (
        direct_rgb_root.expanduser().resolve() if direct_rgb_root is not None else None
    )
    if not source_h5.is_file():
        raise FileNotFoundError(source_h5)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if force:
        return False
    if not (out_dir / "detections.npz").is_file():
        return False
    if not (out_dir / "bbox_overlay.h5").is_file():
        return False
    if not (out_dir / "manifest.json").is_file():
        return False

    paths = image_paths_from_h5(
        source_h5,
        image_root,
        frame_cache_dir,
        direct_rgb_root,
    )
    manifest = expected_manifest(
        source_h5,
        weights,
        paths,
        threshold,
        detector_sha256=detector_sha256,
    )
    return cache_matches(out_dir / "manifest.json", manifest)


def reset_tracker(model: Any) -> None:
    predictor = getattr(model, "predictor", None)
    for tracker in getattr(predictor, "trackers", []) or []:
        reset = getattr(tracker, "reset", None)
        if callable(reset):
            reset()


def reuse_reference_detector_cache(
    source_h5: Path, out_dir: Path, reference_dir: Path, weights: Path, **validation
) -> bool:
    """Reuse exact historical detector arrays only after validating all inputs."""
    reference_dir = reference_dir.resolve()
    out_dir = out_dir.resolve()
    if reference_dir == out_dir or not (reference_dir / "manifest.json").is_file():
        return False
    with detector_cache_lock(reference_dir, shared=True):
        if not shared_detector_cache_current(source_h5, reference_dir, weights, **validation):
            return False
        reference_sha = sha256_file(reference_dir / "detections.npz")
        with detector_cache_lock(out_dir):
            provenance = {
                "detector_reference_dir": str(reference_dir),
                "detector_reference_sha256": reference_sha,
            }
            if cache_matches(out_dir / "manifest.json", provenance) and shared_detector_cache_current(
                source_h5, out_dir, weights, **validation
            ):
                return True
            manifest = json.loads((reference_dir / "manifest.json").read_text())
            manifest.update(provenance)
            with np.load(reference_dir / "detections.npz", allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            save_artifact(out_dir, arrays, manifest)
            print(f"[shared-detector] restored exact reference arrays {reference_dir} -> {out_dir}", flush=True)
            return True


def run_detector(
    model: Any, paths: list[Path], threshold: float, device: str | None = None
) -> dict[str, np.ndarray]:
    frames = len(paths)
    boxes_xyxy = np.full((frames, 2, 4), np.nan, dtype=np.float32)
    bbx_xys = np.zeros((frames, 2, 3), dtype=np.float32)
    scores = np.zeros((frames, 2), dtype=np.float32)
    track_ids = np.full((frames, 2), -1, dtype=np.int64)
    detection_mask = np.zeros((frames, 2), dtype=bool)
    reset_tracker(model)

    for frame_idx, path in enumerate(paths):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"OpenCV could not decode source RGB frame: {path}")
        device_kwargs = {"device": device} if device is not None else {}
        result = model.track(image, conf=threshold, persist=True, verbose=False, **device_kwargs)[0]
        if result.boxes is None or len(result.boxes) == 0:
            continue
        frame_boxes = result.boxes.xyxy.detach().cpu().numpy()
        frame_scores = result.boxes.conf.detach().cpu().numpy()
        frame_classes = result.boxes.cls.detach().cpu().numpy().astype(np.int64)
        if result.boxes.id is None:
            frame_tracks = np.full(len(frame_boxes), -1, dtype=np.int64)
        else:
            frame_tracks = result.boxes.id.detach().cpu().numpy().astype(np.int64)
        # The shared detector has classes 0=left and 1=right.  If duplicate
        # same-side detections survive NMS, retain the highest confidence one.
        for hand_idx in (0, 1):
            candidates = np.flatnonzero(frame_classes == hand_idx)
            if candidates.size == 0:
                continue
            best = int(candidates[np.argmax(frame_scores[candidates])])
            boxes_xyxy[frame_idx, hand_idx] = frame_boxes[best]
            bbx_xys[frame_idx, hand_idx] = xyxy_to_square(frame_boxes[best])
            scores[frame_idx, hand_idx] = float(frame_scores[best])
            track_ids[frame_idx, hand_idx] = int(frame_tracks[best])
            detection_mask[frame_idx, hand_idx] = True
    return {
        "boxes_xyxy": boxes_xyxy,
        "bbx_xys": bbx_xys,
        "scores": scores,
        "track_ids": track_ids,
        "detection_mask": detection_mask,
    }


def detector_device(requested: str, torch_module: Any) -> str:
    """Avoid the reproduced legacy torch 1.x/Hopper YOLO GPU warmup crash."""
    if requested != "auto":
        return requested
    if not torch_module.cuda.is_available():
        return "cpu"
    torch_major = int(torch_module.__version__.split(".", 1)[0])
    capability = torch_module.cuda.get_device_capability(0)
    if torch_major < 2 and capability[0] >= 9:
        print(
            f"[shared-detector] torch={torch_module.__version__}, GPU capability={capability}: "
            "using CPU for YOLO because this legacy CUDA runtime crashes during GPU warmup",
            flush=True,
        )
        return "cpu"
    return "cuda:0"


def save_artifact(
    out_dir: Path, arrays: dict[str, np.ndarray], manifest: dict[str, Any]
) -> None:
    """Publish a complete detector artifact, with the manifest committed last."""

    out_dir.mkdir(parents=True, exist_ok=True)
    coverage = arrays["detection_mask"].sum(axis=0)
    payload = dict(manifest)
    payload.update(
        {
            "status": "ok",
            "artifact": str((out_dir / "detections.npz").resolve()),
            "bbox_overlay": str((out_dir / "bbox_overlay.h5").resolve()),
            "detected_left_frames": int(coverage[0]),
            "detected_right_frames": int(coverage[1]),
            "detected_hand_frames": int(coverage.sum()),
        }
    )
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{out_dir.name}.publish-", dir=out_dir.parent)
    )
    try:
        np.savez_compressed(temp_dir / "detections.npz", **arrays)
        with h5py.File(temp_dir / "bbox_overlay.h5", "w") as handle:
            handle.create_dataset("bbx_xys", data=arrays["bbx_xys"])
            mask = handle.create_group("mask")
            mask.create_dataset("has_bbx_mask", data=arrays["detection_mask"])
        (temp_dir / "manifest.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (temp_dir / "publishing.json").write_text(
            json.dumps({**manifest, "status": "publishing"}, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        # Readers treat the manifest as the commit marker.  Each data file is
        # atomically replaced first, then the matching manifest is published.
        # Invalidate any previous commit marker first so a crashed writer can
        # never leave new/partial data looking valid under an old manifest.
        os.replace(temp_dir / "publishing.json", out_dir / "manifest.json")
        os.replace(temp_dir / "detections.npz", out_dir / "detections.npz")
        os.replace(temp_dir / "bbox_overlay.h5", out_dir / "bbox_overlay.h5")
        os.replace(temp_dir / "manifest.json", out_dir / "manifest.json")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache shared HaWoR YOLO hand boxes for one sequence."
    )
    parser.add_argument("--source-h5", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=Path("/"))
    parser.add_argument("--frame-cache-dir", type=Path)
    parser.add_argument(
        "--direct-rgb-root",
        type=Path,
        default=DEFAULT_DIRECT_RGB_ROOT,
        help="Relocatable mano-hand RGB cache used instead of embedded legacy paths.",
    )
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda:0"), default="auto",
        help="YOLO device only; auto uses CPU for legacy torch 1.x on Hopper GPUs.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    faulthandler.enable(all_threads=True)
    _, core_hard_limit = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0, core_hard_limit))
    args = parse_args()
    source_h5 = args.source_h5.expanduser().resolve()
    weights = args.weights.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    if not source_h5.is_file():
        raise FileNotFoundError(source_h5)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    image_root = args.image_root.expanduser().resolve()
    frame_cache_dir = (
        args.frame_cache_dir.expanduser().resolve()
        if args.frame_cache_dir is not None
        else None
    )
    direct_rgb_root = args.direct_rgb_root.expanduser().resolve()
    detector_sha256 = sha256_file(weights)
    with detector_cache_lock(out_dir):
        # The parent may have queued this miss before another evaluation filled
        # it.  Recheck after taking the per-sequence lock.
        if shared_detector_cache_current(
            source_h5,
            out_dir,
            weights,
            image_root,
            frame_cache_dir,
            direct_rgb_root,
            args.threshold,
            args.force,
            detector_sha256=detector_sha256,
        ):
            print(f"[shared-detector] reuse {out_dir}", flush=True)
            return
        paths = image_paths_from_h5(
            source_h5,
            image_root,
            frame_cache_dir,
            direct_rgb_root,
        )
        manifest = expected_manifest(
            source_h5,
            weights,
            paths,
            args.threshold,
            detector_sha256=detector_sha256,
        )
        import torch
        import ultralytics
        from ultralytics import YOLO

        device = detector_device(args.device, torch)
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        manifest["detector_runtime"] = {
            "python": sys.executable,
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "device": device,
        }
        print(f"[shared-detector] runtime {json.dumps(manifest['detector_runtime'])}", flush=True)
        model = YOLO(str(weights))
        arrays = run_detector(model, paths, args.threshold, device=device)
        save_artifact(out_dir, arrays, manifest)
        print(f"[shared-detector] saved {out_dir}", flush=True)


if __name__ == "__main__":
    main()
