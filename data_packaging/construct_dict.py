"""Prepare HaMeR inputs in dataset env or encode them in HaMeR env."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
HANDINFRA_DIR = ROOT_DIR / "third_party" / "HandInfra"
if str(HANDINFRA_DIR) not in sys.path:
    sys.path.insert(0, str(HANDINFRA_DIR))

DATASET_CHOICES = [
    "arctic",
    "hoi4d",
    "taco",
    "oakink1",
    "oi1",
    "oakink2",
    "oi2",
    "oakink2clip",
    "oi2clip",
    "hot3d",
    "hot3dclip",
    "h2o",
    "egodex",
    "show3d",
    "dexycb",
    "holoassist",
    "xperience",
]
DEFAULT_RESCALE_BY_DATASET = {
    "arctic": 2.0,
    "hoi4d": 0.9,
    "taco": 0.6,
    "oakink1": 2.0,
    "oakink2": 2.0,
    "oakink2clip": 2.0,
    "hot3dclip": 2.0,
    "h2o": 2.0,
    "egodex": 2.0,
    "show3d": 2.0,
    "dexycb": 2.0,
    "holoassist": 2.0,
    "xperience": 2.0,
}
AUTO_HAMER_RESCALE_FACTOR = 2.0
DEFAULT_HAND_DETECTOR_WEIGHTS = Path(
    os.environ.get(
        "DETECTOR_CKPT",
        "/inspire/hdd/project/robot-dna/ky26130/HandFlow/weights/detector.pt",
    )
)
DEFAULT_HAMER_CHECKPOINT = Path(
    os.environ.get(
        "HAMER_CKPT",
        (
            "/inspire/hdd/project/robot-dna/ky26130/HandFlow/weights/"
            "hamer_official/_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
        ),
    )
)
DEFAULT_EGO_IMG_ROOT = Path(
    os.environ.get(
        "GENHAND_EGO_IMG_ROOT",
        "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego_img",
    )
)
DEFAULT_SHOW3D_PACKAGE_ROOT = Path(
    os.environ.get(
        "GENHAND_SHOW3D_PACKAGE_ROOT",
        (
            "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
            "mano_hand_transl_v6/show3d_rebuild_v3_staging"
        ),
    )
)
DEFAULT_GT_BBOX_ROOT = Path(
    os.environ.get(
        "GENHAND_GT_BBOX_ROOT",
        "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v6",
    )
)
DEFAULT_GT_AUG_H5_ROOT = Path(
    os.environ.get(
        "GENHAND_GT_AUG_H5_ROOT",
        "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/hamer_gtaug_h5",
    )
)
DEFAULT_GT_H5_ROOT = Path(
    os.environ.get(
        "GENHAND_GT_H5_ROOT",
        "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/hamer_gt_h5",
    )
)
DEFAULT_EGODEX_TEST_INDEX_DIR = Path(
    os.environ.get(
        "GENHAND_EGODEX_TEST_INDEX_DIR",
        (
            "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
            "mano_hand_transl_v5/egodex/test"
        ),
    )
)
DEFAULT_EGODEX_TRAIN_VIDEO_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/egodex/egodex-clips"
)
DEFAULT_EGODEX_TEST_VIDEO_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/egodex/test"
)
DEFAULT_EGODEX_VIDEO_ROOT = (
    Path(os.environ["EGODEX_VIDEO_ROOT"])
    if os.environ.get("EGODEX_VIDEO_ROOT")
    else None
)
DEFAULT_VISUAL_H5_ROOT = Path(
    os.environ.get(
        "GENHAND_VISUAL_H5_ROOT",
        "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/hamer_yolo_h5",
    )
)


def normalize_dataset_name(dataset_name: str) -> str:
    return {
        "oi1": "oakink1",
        "oi2": "oakink2",
        "oi2clip": "oakink2clip",
        "hot3d": "hot3dclip",
    }.get(dataset_name, dataset_name)


def sanitize_name(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(name)).strip("_") or "item"


def get_rescale_factor(dataset_name: str, override: float | None) -> float:
    if override is not None:
        return override

    normalized_name = normalize_dataset_name(dataset_name)
    if normalized_name not in DEFAULT_RESCALE_BY_DATASET:
        raise ValueError(f"No default rescale factor configured for dataset: {normalized_name}")
    return DEFAULT_RESCALE_BY_DATASET[normalized_name]


def get_encode_rescale_factor(
    dataset_name: str,
    override: float | None,
    auto_detect: bool,
) -> float:
    """Use the official WiLoR crop scale for raw detector boxes."""
    if override is not None:
        return float(override)
    if auto_detect:
        return AUTO_HAMER_RESCALE_FACTOR
    return get_rescale_factor(dataset_name, None)


def validate_shard_args(num_shards: int, shard_id: int) -> None:
    if num_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {num_shards}")
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError(f"--shard-id must be in [0, {num_shards - 1}], got {shard_id}")


def shard_items(
    items,
    num_shards: int,
    shard_id: int,
    strategy: str = "round_robin",
):
    validate_shard_args(num_shards, shard_id)
    if num_shards == 1:
        return items
    strategy = str(strategy).strip().lower()
    if strategy == "round_robin":
        return [item for idx, item in enumerate(items) if idx % num_shards == shard_id]
    if strategy == "contiguous":
        start = len(items) * shard_id // num_shards
        end = len(items) * (shard_id + 1) // num_shards
        return items[start:end]
    raise ValueError(
        "shard strategy must be 'round_robin' or 'contiguous', "
        f"got {strategy!r}"
    )


def get_manifest_path(out_dir: Path, num_shards: int, shard_id: int) -> Path:
    if num_shards == 1:
        return out_dir / "manifest.json"
    return out_dir / f"manifest.shard_{shard_id:03d}_of_{num_shards:03d}.json"


def get_progress_path(out_dir: Path, num_shards: int, shard_id: int) -> Path:
    if num_shards == 1:
        return out_dir / "progress.jsonl"
    return out_dir / f"progress.shard_{shard_id:03d}_of_{num_shards:03d}.jsonl"


def append_progress(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def xyxy_to_cxcy_scale(box, img_size: int = 1408):
    if box is None:
        return [0.0, 0.0, 0.0]

    x1, y1, x2, y2 = [float(v) for v in box]
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    s = max(w, h)

    # Validate bbox - reject if coordinates are way outside image bounds
    # This filters out corrupted annotations where MANO projection failed
    if s > img_size * 10 or x1 < -img_size * 10 or x2 > img_size * 10 or y1 < -img_size * 10 or y2 > img_size * 10:
        return [0.0, 0.0, 0.0]

    if s <= 0:
        return [0.0, 0.0, 0.0]
    return [(x1 + x2) * 0.5, (y1 + y2) * 0.5, s]


def xyxy_to_square(box: Any, bbox_scale: float = 1.0) -> torch.Tensor:
    """Convert a raw detector box to ``[cx, cy, side]`` without implicit padding."""
    if bbox_scale <= 0:
        raise ValueError(f"bbox_scale must be > 0, got {bbox_scale}")
    values = torch.as_tensor(box, dtype=torch.float32).reshape(-1)
    if values.numel() != 4 or not bool(torch.isfinite(values).all()):
        return torch.zeros(3, dtype=torch.float32)
    x1, y1, x2, y2 = values.tolist()
    side = max(x2 - x1, y2 - y1)
    if side <= 0:
        return torch.zeros(3, dtype=torch.float32)
    return torch.tensor(
        [(x1 + x2) * 0.5, (y1 + y2) * 0.5, side * bbox_scale],
        dtype=torch.float32,
    )


def detections_to_fixed_hand_slots(
    boxes_xyxy: Any,
    scores: Any,
    classes: Any,
    track_ids: Any | None = None,
    bbox_scale: float = 1.0,
    class_ids: tuple[int, int] = (0, 1),
) -> dict[str, torch.Tensor]:
    """Select the best left/right detection and return fixed two-hand tensors."""
    boxes = torch.as_tensor(boxes_xyxy, dtype=torch.float32).detach().cpu().reshape(-1, 4)
    confidence = torch.as_tensor(scores, dtype=torch.float32).detach().cpu().reshape(-1)
    class_tensor = torch.as_tensor(classes, dtype=torch.int64).detach().cpu().reshape(-1)
    if boxes.shape[0] != confidence.numel() or boxes.shape[0] != class_tensor.numel():
        raise ValueError("YOLO boxes, scores, and classes must have the same length")

    if track_ids is None:
        tracks = torch.full((boxes.shape[0],), -1, dtype=torch.int64)
    else:
        tracks = torch.as_tensor(track_ids, dtype=torch.int64).detach().cpu().reshape(-1)
        if tracks.numel() != boxes.shape[0]:
            raise ValueError("YOLO track_ids must have the same length as boxes")

    selected_xyxy = torch.zeros(2, 4, dtype=torch.float32)
    selected_bbx = torch.zeros(2, 3, dtype=torch.float32)
    selected_scores = torch.zeros(2, dtype=torch.float32)
    selected_tracks = torch.full((2,), -1, dtype=torch.int64)
    detection_mask = torch.zeros(2, dtype=torch.bool)

    for hand_slot, class_id in enumerate(class_ids):
        candidates = torch.nonzero(class_tensor == int(class_id), as_tuple=False).reshape(-1)
        if candidates.numel() == 0:
            continue
        finite_candidates = candidates[
            torch.isfinite(confidence[candidates]) & torch.isfinite(boxes[candidates]).all(dim=-1)
        ]
        if finite_candidates.numel() == 0:
            continue
        best = int(finite_candidates[torch.argmax(confidence[finite_candidates])])
        square = xyxy_to_square(boxes[best], bbox_scale=bbox_scale)
        if float(square[2]) <= 0:
            continue
        selected_xyxy[hand_slot] = boxes[best]
        selected_bbx[hand_slot] = square
        selected_scores[hand_slot] = confidence[best]
        selected_tracks[hand_slot] = tracks[best]
        detection_mask[hand_slot] = True

    return {
        "boxes_xyxy": selected_xyxy,
        "bbx_xys": selected_bbx,
        "scores": selected_scores,
        "track_ids": selected_tracks,
        "detection_mask": detection_mask,
    }


def _normalize_detector_class_name(value: Any) -> str:
    return re.sub(r"[^a-z]", "", str(value).lower())


def resolve_hand_detector_class_ids(names: Any) -> tuple[int, int]:
    """Resolve custom hand-detector classes and reject stock COCO YOLO weights."""
    if isinstance(names, dict):
        items = names.items()
    else:
        items = enumerate(names or [])
    normalized = {int(class_id): _normalize_detector_class_name(name) for class_id, name in items}
    left_aliases = {"left", "lefthand", "handleft", "lh"}
    right_aliases = {"right", "righthand", "handright", "rh"}
    left_ids = [class_id for class_id, name in normalized.items() if name in left_aliases]
    right_ids = [class_id for class_id, name in normalized.items() if name in right_aliases]
    if len(left_ids) != 1 or len(right_ids) != 1:
        raise RuntimeError(
            "The detector must have one left-hand and one right-hand class. "
            f"Got names={names!r}. Stock COCO yolov8x.pt is not a hand detector; "
            "use the WiLoR/HaWoR detector.pt or custom left/right hand weights."
        )
    return left_ids[0], right_ids[0]


def load_hand_detector(weights: Path, device: torch.device):
    """Load Ultralytics legacy weights while restoring torch.load afterwards."""
    if not weights.is_file():
        raise FileNotFoundError(f"Hand detector weights not found: {weights}")
    original_torch_load = torch.load

    def legacy_torch_load(*load_args, **load_kwargs):
        load_kwargs.setdefault("weights_only", False)
        try:
            return original_torch_load(*load_args, **load_kwargs)
        except TypeError:
            load_kwargs.pop("weights_only", None)
            return original_torch_load(*load_args, **load_kwargs)

    try:
        torch.load = legacy_torch_load
        from ultralytics import YOLO

        detector = YOLO(str(weights))
    except ModuleNotFoundError as exc:
        if exc.name == "dill":
            raise RuntimeError(
                "This detector checkpoint requires the 'dill' package. "
                "Use the hawor environment or install dill in the encoding environment."
            ) from exc
        raise
    finally:
        torch.load = original_torch_load

    detector.to(str(device))
    class_ids = resolve_hand_detector_class_ids(detector.names)
    return detector, class_ids


def reset_hand_detector_tracker(detector: Any) -> None:
    predictor = getattr(detector, "predictor", None)
    for tracker in getattr(predictor, "trackers", []) or []:
        reset = getattr(tracker, "reset", None)
        if callable(reset):
            reset()


def _empty_detection_sequence(num_frames: int) -> dict[str, torch.Tensor]:
    return {
        "boxes_xyxy": torch.zeros(num_frames, 2, 4, dtype=torch.float32),
        "bbx_xys": torch.zeros(num_frames, 2, 3, dtype=torch.float32),
        "scores": torch.zeros(num_frames, 2, dtype=torch.float32),
        "track_ids": torch.full((num_frames, 2), -1, dtype=torch.int64),
        "detection_mask": torch.zeros(num_frames, 2, dtype=torch.bool),
    }


def _detect_hands_in_bgr_frame(
    detector: Any,
    img_bgr: np.ndarray,
    threshold: float,
    bbox_scale: float,
    class_ids: tuple[int, int],
) -> dict[str, torch.Tensor]:
    tracking_unavailable = bool(
        getattr(detector, "_genhand_tracking_unavailable", False)
    )
    if not tracking_unavailable and importlib.util.find_spec("lap") is None:
        tracking_unavailable = True
        setattr(detector, "_genhand_tracking_unavailable", True)
        print(
            "  Warning: Ultralytics tracker dependency 'lap' is unavailable; "
            "using per-frame YOLO prediction with track_ids=-1.",
            flush=True,
        )
    if tracking_unavailable:
        results = detector.predict(img_bgr, conf=threshold, verbose=False)
    else:
        try:
            results = detector.track(
                img_bgr,
                conf=threshold,
                persist=True,
                verbose=False,
            )
        except ModuleNotFoundError as exc:
            if exc.name != "lap":
                raise
            # Handedness is provided by the detector's left/right classes, so
            # temporal tracker IDs are optional metadata rather than an input
            # to bbox slot assignment or HaMeR encoding.  Keep the visual
            # contract usable in lean encoding environments without allowing
            # Ultralytics to mutate the environment via runtime pip installs.
            setattr(detector, "_genhand_tracking_unavailable", True)
            print(
                "  Warning: Ultralytics tracker dependency 'lap' is unavailable; "
                "using per-frame YOLO prediction with track_ids=-1.",
                flush=True,
            )
            results = detector.predict(img_bgr, conf=threshold, verbose=False)
    if not results:
        return detections_to_fixed_hand_slots([], [], [], bbox_scale=bbox_scale, class_ids=class_ids)
    boxes = getattr(results[0], "boxes", None)
    if boxes is None or getattr(boxes, "xyxy", None) is None:
        return detections_to_fixed_hand_slots([], [], [], bbox_scale=bbox_scale, class_ids=class_ids)
    track_ids = getattr(boxes, "id", None)
    return detections_to_fixed_hand_slots(
        boxes.xyxy,
        boxes.conf,
        boxes.cls,
        track_ids=track_ids,
        bbox_scale=bbox_scale,
        class_ids=class_ids,
    )


def _store_frame_detections(
    sequence: dict[str, torch.Tensor],
    frame_index: int,
    frame: dict[str, torch.Tensor],
) -> None:
    for key in sequence:
        sequence[key][frame_index] = frame[key]


def detect_hand_boxes_from_paths(
    detector: Any,
    image_paths: list[str] | list[Path],
    threshold: float,
    bbox_scale: float,
    class_ids: tuple[int, int],
    *,
    return_rgb_frames: bool = False,
) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], list[np.ndarray]]:
    from hamer.encode_imgseq import _FramePathReader

    sequence = _empty_detection_sequence(len(image_paths))
    rgb_frames: list[np.ndarray] = []
    reset_hand_detector_tracker(detector)
    reader = _FramePathReader()
    try:
        for frame_index, image_path in enumerate(image_paths):
            img_rgb = reader.try_load(image_path)
            if img_rgb is None:
                if return_rgb_frames:
                    raise FileNotFoundError(
                        "Cannot reuse detector frames when an image is unreadable: "
                        f"{image_path}"
                    )
                print(f"  Warning: detector skipped unreadable image: {image_path}")
                continue
            if return_rgb_frames:
                rgb_frames.append(img_rgb)
            frame = _detect_hands_in_bgr_frame(
                detector,
                img_rgb[:, :, ::-1].copy(),
                threshold,
                bbox_scale,
                class_ids,
            )
            _store_frame_detections(sequence, frame_index, frame)
            completed = frame_index + 1
            if completed % 100 == 0 or completed == len(image_paths):
                print(
                    f"  detector progress: {completed}/{len(image_paths)} frames",
                    flush=True,
                )
    finally:
        reader.close()
    if return_rgb_frames:
        if len(rgb_frames) != len(image_paths):
            raise RuntimeError(
                f"Decoded {len(rgb_frames)}/{len(image_paths)} detector frames"
            )
        return sequence, rgb_frames
    return sequence


def detect_hand_boxes_from_imgseq(
    detector: Any,
    imgseq: torch.Tensor | np.ndarray,
    threshold: float,
    bbox_scale: float,
    class_ids: tuple[int, int],
) -> dict[str, torch.Tensor]:
    if len(imgseq.shape) != 4 or int(imgseq.shape[-1]) != 3:
        raise ValueError(f"imgseq must have shape (F,H,W,3), got {tuple(imgseq.shape)}")
    sequence = _empty_detection_sequence(int(imgseq.shape[0]))
    reset_hand_detector_tracker(detector)
    for frame_index in range(int(imgseq.shape[0])):
        frame_rgb = imgseq[frame_index]
        if torch.is_tensor(frame_rgb):
            frame_rgb = frame_rgb.detach().cpu().numpy()
        frame_rgb = np.asarray(frame_rgb)
        if frame_rgb.dtype != np.uint8:
            frame_rgb = np.clip(frame_rgb, 0, 255).astype(np.uint8)
        frame = _detect_hands_in_bgr_frame(
            detector,
            frame_rgb[:, :, ::-1].copy(),
            threshold,
            bbox_scale,
            class_ids,
        )
        _store_frame_detections(sequence, frame_index, frame)
    return sequence


def build_visual_frontend_masks(
    bbx_xys: torch.Tensor,
    f_imgseq: torch.Tensor,
    bbox_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    derived_bbox_mask = torch.isfinite(bbx_xys).all(dim=-1) & (bbx_xys[..., 2] > 0)
    if bbox_mask is not None:
        if tuple(bbox_mask.shape) != tuple(derived_bbox_mask.shape):
            raise ValueError(
                f"bbox mask shape {tuple(bbox_mask.shape)} does not match {tuple(derived_bbox_mask.shape)}"
            )
        derived_bbox_mask &= bbox_mask.to(dtype=torch.bool)
    feature_mask = torch.isfinite(f_imgseq).all(dim=-1) & (f_imgseq.abs().sum(dim=-1) > 0)
    if tuple(feature_mask.shape) != tuple(derived_bbox_mask.shape):
        raise ValueError(
            f"f_imgseq mask shape {tuple(feature_mask.shape)} does not match bbox {tuple(derived_bbox_mask.shape)}"
        )
    feature_mask &= derived_bbox_mask
    return {
        "has_bbx_mask": derived_bbox_mask.to(dtype=torch.bool),
        "has_f_imgseq_mask": feature_mask.to(dtype=torch.bool),
    }


def validate_encoded_visual_frontend(
    bbx_xys: Any,
    feats_seq: Any,
    bbox_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    if not torch.is_tensor(feats_seq):
        raise TypeError(f"Expected fixed HaMeR feature tensor, got {type(feats_seq)!r}")
    feats_seq = feats_seq.detach().cpu().to(dtype=torch.float32)
    bbx_xys = torch.as_tensor(bbx_xys, dtype=torch.float32).detach().cpu()
    if bbx_xys.ndim != 3 or tuple(bbx_xys.shape[1:]) != (2, 3):
        raise ValueError(f"Expected bbx_xys (F,2,3), got {tuple(bbx_xys.shape)}")
    if feats_seq.ndim != 3 or tuple(feats_seq.shape[1:]) != (2, 1024):
        raise ValueError(f"Expected f_imgseq (F,2,1024), got {tuple(feats_seq.shape)}")
    if feats_seq.shape[0] != bbx_xys.shape[0]:
        raise ValueError(
            f"Feature/bbox length mismatch: {feats_seq.shape[0]} vs {bbx_xys.shape[0]}"
        )
    if not bool(torch.isfinite(bbx_xys).all()):
        raise ValueError("bbx_xys contains non-finite values")
    masks = build_visual_frontend_masks(bbx_xys, feats_seq, bbox_mask=bbox_mask)
    feats_seq = feats_seq.clone()
    feats_seq[~masks["has_f_imgseq_mask"]] = 0.0
    return bbx_xys.contiguous(), feats_seq.contiguous(), masks


def write_visual_frontend_h5(
    output_path: Path,
    *,
    bbx_xys: Any,
    feats_seq: torch.Tensor,
    bbox_mask: torch.Tensor | None,
    detections: dict[str, torch.Tensor],
    metadata: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Atomically write the compact HDF5 sidecar consumed by HandDataset."""
    import h5py

    bbx_xys, feats_seq, masks = validate_encoded_visual_frontend(
        bbx_xys,
        feats_seq,
        bbox_mask=bbox_mask,
    )
    length = int(bbx_xys.shape[0])
    if detections and int(detections["boxes_xyxy"].shape[0]) != length:
        raise ValueError("Detector metadata length does not match encoded sequence")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()

    def compressed_kwargs() -> dict[str, Any]:
        if length == 0:
            return {}
        return {
            "compression": "gzip",
            "compression_opts": 4,
            "shuffle": True,
        }

    try:
        with h5py.File(temporary, "w") as h5_file:
            h5_file.attrs["schema_version"] = 1
            h5_file.attrs["length"] = length
            h5_file.attrs["hand_order"] = json.dumps(["left", "right"])
            for key, value in metadata.items():
                if value is not None:
                    h5_file.attrs[key] = str(value) if isinstance(value, Path) else value

            h5_file.create_dataset(
                "bbx_xys",
                data=bbx_xys.numpy(),
                dtype=np.float32,
                compression="gzip" if length else None,
                compression_opts=4 if length else None,
                shuffle=bool(length),
                chunks=(min(64, length), 2, 3) if length else None,
            )
            h5_file.create_dataset(
                "f_imgseq",
                data=feats_seq.numpy(),
                dtype=np.float32,
                compression="gzip" if length else None,
                compression_opts=4 if length else None,
                shuffle=bool(length),
                chunks=(min(16, length), 2, 1024) if length else None,
            )
            mask_group = h5_file.create_group("mask")
            for name, values in masks.items():
                mask_group.create_dataset(
                    name,
                    data=values.numpy(),
                    dtype=np.bool_,
                    **compressed_kwargs(),
                )

            if detections:
                detector_group = h5_file.create_group("detector_meta")
                detector_group.attrs["backend"] = "ultralytics_yolo_left_right"
                detector_group.attrs["bbox_convention"] = (
                    "raw YOLO xyxy -> square max(width,height) * detector_bbox_scale; "
                    "HaMeR crop expansion is applied once by hamer_rescale_factor"
                )
                detector_group.create_dataset(
                    "boxes_xyxy",
                    data=detections["boxes_xyxy"].detach().cpu().numpy(),
                    dtype=np.float32,
                    compression="gzip" if length else None,
                    compression_opts=4 if length else None,
                    shuffle=bool(length),
                )
                detector_group.create_dataset(
                    "scores",
                    data=detections["scores"].detach().cpu().numpy(),
                    dtype=np.float32,
                    compression="gzip" if length else None,
                    compression_opts=4 if length else None,
                    shuffle=bool(length),
                )
                detector_group.create_dataset(
                    "track_ids",
                    data=detections["track_ids"].detach().cpu().numpy(),
                    dtype=np.int64,
                    compression="gzip" if length else None,
                    compression_opts=4 if length else None,
                    shuffle=bool(length),
                )
            h5_file.attrs["status"] = "complete"
            h5_file.flush()
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return masks


def _decode_h5_path(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _egodex_video_image_paths(
    h5_file: Any,
    path: Path,
    length: int,
    video_root: Path | str | None,
) -> tuple[list[str], dict[str, Any]]:
    """Build lightweight ``mp4#frame=N`` URIs from EgoDex package metadata."""
    meta = h5_file.get("meta")
    dataset_id = (
        _decode_h5_path(meta.attrs.get("dataset_id", "")).strip().lower()
        if meta is not None
        else ""
    )
    if dataset_id != "egodex":
        raise KeyError(f"{path} has no meta/img_paths")
    if video_root is None:
        raise KeyError(
            f"{path} has no meta/img_paths; EgoDex requires --egodex-video-root"
        )

    sequence_id = _decode_h5_path(meta.attrs.get("sequence_id", "")).strip()
    if not sequence_id:
        raise KeyError(f"{path} has no meta.sequence_id")
    relative_sequence = Path(sequence_id)
    if relative_sequence.is_absolute() or ".." in relative_sequence.parts:
        raise ValueError(f"{path}: unsafe EgoDex sequence_id={sequence_id!r}")

    first_frame_offset = int(meta.attrs.get("first_frame_offset", 0))
    if first_frame_offset < 0:
        raise ValueError(
            f"{path}: invalid EgoDex first_frame_offset={first_frame_offset}"
        )
    resolved_root = Path(video_root).expanduser().resolve()
    relative_video = relative_sequence.with_suffix(".mp4")
    video_candidates = [resolved_root / relative_video]
    if relative_video.parts and re.fullmatch(r"part\d+", relative_video.parts[0], re.IGNORECASE):
        video_candidates.append(resolved_root.joinpath(*relative_video.parts[1:]))
    video_path = next(
        (candidate for candidate in video_candidates if candidate.is_file()),
        None,
    )
    if video_path is None:
        raise FileNotFoundError(
            f"EgoDex source video not found for {path.name}; tried: "
            + ", ".join(str(candidate) for candidate in video_candidates)
        )
    video_stat = video_path.stat()
    image_paths = [
        f"{video_path}#frame={first_frame_offset + frame_index:06d}"
        for frame_index in range(length)
    ]
    metadata = {
        "egodex_video_root": str(resolved_root),
        "egodex_video_path": str(video_path),
        "egodex_video_size": int(video_stat.st_size),
        "egodex_video_mtime_ns": int(video_stat.st_mtime_ns),
        "egodex_sequence_id": sequence_id,
        "egodex_first_frame_offset": first_frame_offset,
    }
    return image_paths, metadata


def read_ego_img_h5(
    path: Path,
    *,
    include_bbox: bool = False,
    egodex_video_root: Path | str | None = None,
) -> dict[str, Any]:
    """Read only the small index fields needed from an ego_img sample."""
    import h5py

    with h5py.File(path, "r") as h5_file:
        meta = h5_file.get("meta")
        fallback_length = (
            int(meta.attrs.get("length", 0))
            if meta is not None
            else 0
        )
        if fallback_length <= 0 and "bbx_xys" in h5_file:
            fallback_length = int(h5_file["bbx_xys"].shape[0])
        length = int(h5_file.attrs.get("length", fallback_length))
        sidecar_metadata: dict[str, Any] = {}
        if "image_paths" in h5_file:
            image_paths = [
                _decode_h5_path(value) for value in h5_file["image_paths"][...]
            ]
            if length <= 0:
                length = len(image_paths)
        elif "image_paths" in h5_file.attrs:
            raw_image_paths = h5_file.attrs["image_paths"]
            if isinstance(raw_image_paths, bytes):
                raw_image_paths = raw_image_paths.decode("utf-8")
            if isinstance(raw_image_paths, str):
                try:
                    raw_image_paths = json.loads(raw_image_paths)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}: root image_paths attribute is not valid JSON"
                    ) from exc
            if not isinstance(raw_image_paths, (list, tuple, np.ndarray)):
                raise TypeError(
                    f"{path}: root image_paths attribute must contain a path list"
                )
            image_paths = [_decode_h5_path(value) for value in raw_image_paths]
            if length <= 0:
                length = len(image_paths)
        elif "meta/img_paths" in h5_file:
            image_paths = [
                _decode_h5_path(value) for value in h5_file["meta/img_paths"][...]
            ]
            if length <= 0:
                length = len(image_paths)
        else:
            if length <= 0:
                raise ValueError(f"{path}: cannot infer sequence length")
            image_paths, sidecar_metadata = _egodex_video_image_paths(
                h5_file,
                path,
                length,
                egodex_video_root,
            )
        join_key = _decode_h5_path(h5_file.attrs.get("join_key", path.stem))
        result: dict[str, Any] = {
            "length": length,
            "join_key": join_key,
            "image_paths": image_paths,
        }
        if include_bbox:
            if "bbx_xys" not in h5_file:
                raise KeyError(f"{path} has no bbx_xys")
            bbx_xys = torch.from_numpy(
                np.asarray(h5_file["bbx_xys"], dtype=np.float32)
            )
            if tuple(bbx_xys.shape) != (length, 2, 3):
                raise ValueError(
                    f"{path}: expected bbx_xys shape {(length, 2, 3)}, "
                    f"got {tuple(bbx_xys.shape)}"
                )
            result["bbx_xys"] = bbx_xys
            if "mask/has_bbx_mask" in h5_file:
                bbox_mask = torch.from_numpy(
                    np.asarray(h5_file["mask/has_bbx_mask"], dtype=np.bool_)
                )
                if tuple(bbox_mask.shape) != (length, 2):
                    raise ValueError(
                        f"{path}: expected mask/has_bbx_mask shape {(length, 2)}, "
                        f"got {tuple(bbox_mask.shape)}"
                    )
                result["bbox_mask"] = bbox_mask
            for attr_name in (
                "bbox_source",
                "bbox_schema_version",
                "bbox_tight_expansion",
                "bbox_model_expansion",
            ):
                if attr_name in h5_file.attrs:
                    sidecar_metadata[f"source_{attr_name}"] = _decode_h5_path(
                        h5_file.attrs[attr_name]
                    )
        if sidecar_metadata:
            result["sidecar_metadata"] = sidecar_metadata

    if len(image_paths) != length:
        raise ValueError(
            f"{path}: length={length}, but image_paths contains {len(image_paths)} entries"
        )
    if not join_key:
        raise ValueError(f"{path}: empty join_key")
    return result


def read_gt_bbox_h5(
    path: Path,
    *,
    bbox_dataset: str = "bbx_xys",
) -> dict[str, Any]:
    """Read standardized GT boxes and validity from the actual training package."""
    import h5py

    with h5py.File(path, "r") as h5_file:
        meta = h5_file.get("meta")
        fallback_length = int(meta.attrs.get("length", 0)) if meta is not None else 0
        if fallback_length <= 0 and bbox_dataset in h5_file:
            fallback_length = int(h5_file[bbox_dataset].shape[0])
        length = int(h5_file.attrs.get("length", fallback_length))
        if length <= 0:
            raise ValueError(f"{path}: cannot infer GT bbox sequence length")
        if bbox_dataset not in h5_file:
            raise KeyError(f"{path}: missing GT bbox dataset {bbox_dataset!r}")
        bbx_xys = torch.from_numpy(
            np.asarray(h5_file[bbox_dataset], dtype=np.float32)
        )
        if tuple(bbx_xys.shape) != (length, 2, 3):
            raise ValueError(
                f"{path}: expected {bbox_dataset} shape {(length, 2, 3)}, "
                f"got {tuple(bbx_xys.shape)}"
            )
        if not bool(torch.isfinite(bbx_xys).all()):
            raise ValueError(f"{path}: {bbox_dataset} contains non-finite values")
        if bool((bbx_xys[..., 2] < 0).any()):
            raise ValueError(f"{path}: {bbox_dataset} contains negative sizes")

        bbox_mask = bbx_xys[..., 2] > 0
        if "mask/has_bbx_mask" in h5_file:
            stored_mask = torch.from_numpy(
                np.asarray(h5_file["mask/has_bbx_mask"], dtype=np.bool_)
            )
            if tuple(stored_mask.shape) != (length, 2):
                raise ValueError(
                    f"{path}: expected mask/has_bbx_mask shape {(length, 2)}, "
                    f"got {tuple(stored_mask.shape)}"
                )
            bbox_mask &= stored_mask

        bbox_attributes: dict[str, Any] = {}
        for attr_name in (
            "dataset_schema_version",
            "bbox_source",
            "bbox_schema_version",
            "bbox_tight_expansion",
            "bbox_model_expansion",
            "bbox_coordinate_space",
        ):
            if attr_name in h5_file.attrs:
                bbox_attributes[attr_name] = _decode_h5_path(h5_file.attrs[attr_name])

        join_key = _decode_h5_path(h5_file.attrs.get("join_key", path.stem))

    if not join_key:
        raise ValueError(f"{path}: empty GT bbox join_key")
    return {
        "length": length,
        "join_key": join_key,
        "bbx_xys": bbx_xys,
        "bbox_mask": bbox_mask,
        "bbox_dataset": bbox_dataset,
        "bbox_attributes": bbox_attributes,
    }


def validate_canonical_gt_bbox_source(
    source: dict[str, Any],
    path: Path,
) -> None:
    """Reject legacy per-dataset boxes in the canonical no-augmentation mode."""
    attributes = source["bbox_attributes"]
    schema = str(attributes.get("dataset_schema_version", ""))
    allowed_schemas = {
        "genhand_ego_v6",
        "holoassist_fine_hamer_pseudogt_v1",
    }
    if schema not in allowed_schemas:
        raise ValueError(
            f"{path}: --canonical-gt-bbox requires dataset_schema_version in "
            f"{sorted(allowed_schemas)!r}, got {schema!r}"
        )
    if source.get("bbox_dataset") != "bbx_xys":
        raise ValueError(
            f"{path}: canonical GT must read bbx_xys, got "
            f"{source.get('bbox_dataset')!r}"
        )
    try:
        tight_expansion = float(attributes["bbox_tight_expansion"])
        model_expansion = float(attributes["bbox_model_expansion"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{path}: canonical v6 bbox expansion metadata is missing or invalid"
        ) from exc
    if not np.isclose(tight_expansion, 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"{path}: expected bbox_tight_expansion=1.0, got {tight_expansion}"
        )
    if not np.isclose(model_expansion, 1.5, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"{path}: expected bbox_model_expansion=1.5, got {model_expansion}"
        )


def stable_gt_augmentation_seed(
    base_seed: int,
    dataset_name: str,
    split: str,
    join_key: str,
) -> int:
    """Return a shard-independent seed for one sequence's bbox augmentation."""
    payload = (
        f"gt_bbox_augmentation_v1\0{int(base_seed)}\0{dataset_name}\0"
        f"{split}\0{join_key}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & ((1 << 63) - 1)


def augment_gt_bbox_sequence(
    bbx_xys: torch.Tensor,
    bbox_mask: torch.Tensor,
    *,
    dataset_name: str,
    split: str,
    join_key: str,
    base_seed: int,
    probability: float,
    scale_min: float,
    scale_max: float,
    center_shift_factor: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply the detector-calibrated, temporally coherent GT bbox perturbation."""
    from model.utils.bbx_augmentation import augment_bbx_xys

    bbx_xys = torch.as_tensor(bbx_xys, dtype=torch.float32).detach().cpu()
    bbox_mask = torch.as_tensor(bbox_mask, dtype=torch.bool).detach().cpu()
    if bbx_xys.ndim != 3 or tuple(bbx_xys.shape[1:]) != (2, 3):
        raise ValueError(f"Expected GT bbx_xys (F,2,3), got {tuple(bbx_xys.shape)}")
    if tuple(bbox_mask.shape) != tuple(bbx_xys.shape[:-1]):
        raise ValueError(
            f"Expected GT bbox mask {tuple(bbx_xys.shape[:-1])}, "
            f"got {tuple(bbox_mask.shape)}"
        )

    sample_seed = stable_gt_augmentation_seed(
        base_seed,
        dataset_name,
        split,
        join_key,
    )
    generator = torch.Generator(device="cpu").manual_seed(sample_seed)
    augmented, parameters = augment_bbx_xys(
        bbx_xys.unsqueeze(0),
        valid_mask=bbox_mask.unsqueeze(0),
        probability=probability,
        scale_min=scale_min,
        scale_max=scale_max,
        center_shift_factor=center_shift_factor,
        generator=generator,
    )
    sampled_parameters = {
        "applied": parameters["applied"][0].tolist(),
        "scale": parameters["scale"][0].tolist(),
        "center_shift": parameters["center_shift"][0].tolist(),
    }
    return augmented[0].contiguous(), {
        "sample_seed": sample_seed,
        "sampled_parameters": sampled_parameters,
    }


def build_sidecar_metadata(
    *,
    source_h5: Path,
    dataset_name: str,
    split: str,
    join_key: str,
    checkpoint: Path,
    detector_weights: Path | None,
    detector_threshold: float | None,
    detector_bbox_scale: float | None,
    hamer_rescale_factor: float,
    class_ids: tuple[int, int] = (0, 1),
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_stat = source_h5.stat()
    checkpoint_stat = checkpoint.stat()
    metadata = {
        "source_h5": str(source_h5.resolve()),
        "source_size": int(source_stat.st_size),
        "source_mtime_ns": int(source_stat.st_mtime_ns),
        "dataset": dataset_name,
        "split": split,
        "cache_key": join_key,
        "hamer_checkpoint": str(checkpoint.resolve()),
        "hamer_checkpoint_size": int(checkpoint_stat.st_size),
        "hamer_checkpoint_mtime_ns": int(checkpoint_stat.st_mtime_ns),
        "hamer_rescale_factor": float(hamer_rescale_factor),
    }
    if detector_weights is not None:
        if detector_threshold is None or detector_bbox_scale is None:
            raise ValueError(
                "Detector threshold and bbox scale are required with detector weights"
            )
        detector_stat = detector_weights.stat()
        metadata.update(
            {
                "detector_weights": str(detector_weights.resolve()),
                "detector_weights_size": int(detector_stat.st_size),
                "detector_weights_mtime_ns": int(detector_stat.st_mtime_ns),
                "detector_threshold": float(detector_threshold),
                "detector_bbox_scale": float(detector_bbox_scale),
                "nominal_size_multiplier": float(
                    detector_bbox_scale * hamer_rescale_factor
                ),
                "left_class_id": int(class_ids[0]),
                "right_class_id": int(class_ids[1]),
            }
        )
    if extra_metadata:
        duplicate_keys = set(metadata).intersection(extra_metadata)
        if duplicate_keys:
            raise ValueError(
                f"Duplicate sidecar metadata keys: {sorted(duplicate_keys)}"
            )
        metadata.update(extra_metadata)
    return metadata


def parse_resume_path_maps(values: list[str] | tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """Parse explicit OLD=NEW provenance mappings used only during resume."""
    mappings: list[tuple[str, str]] = []
    seen_old_paths: set[str] = set()
    for value in values:
        old_path, separator, new_path = str(value).partition("=")
        if not separator or not old_path.strip() or not new_path.strip():
            raise ValueError(
                f"Invalid --resume-path-map {value!r}; expected absolute OLD=NEW paths"
            )
        old_path = os.path.normpath(os.path.expanduser(old_path.strip()))
        new_path = os.path.normpath(os.path.expanduser(new_path.strip()))
        if not os.path.isabs(old_path) or not os.path.isabs(new_path):
            raise ValueError(
                f"Invalid --resume-path-map {value!r}; OLD and NEW must be absolute"
            )
        if old_path in seen_old_paths:
            raise ValueError(f"Duplicate --resume-path-map source: {old_path}")
        seen_old_paths.add(old_path)
        mappings.append((old_path, new_path))
    return tuple(mappings)


def _map_resume_path(
    stored_path: Any,
    path_maps: tuple[tuple[str, str], ...],
) -> str:
    normalized = os.path.normpath(str(stored_path))
    for old_path, new_path in path_maps:
        if normalized == old_path:
            return new_path
        old_prefix = old_path + os.sep
        if normalized.startswith(old_prefix):
            suffix = normalized[len(old_prefix) :]
            return os.path.normpath(os.path.join(new_path, suffix))
    return normalized


def sidecar_is_complete(
    path: Path,
    *,
    expected_length: int,
    expected_metadata: dict[str, Any],
    allow_show3d_da3_stat_resume: bool = False,
    resume_path_maps: tuple[tuple[str, str], ...] = (),
    allow_relocated_model_mtime: bool = False,
    expected_bbx_xys: torch.Tensor | np.ndarray | None = None,
    expected_bbox_mask: torch.Tensor | np.ndarray | None = None,
) -> tuple[bool, str]:
    """Validate an existing sidecar before resume skips it."""
    # The packaged source may gain unrelated datasets such as ``first_img``
    # without changing the image/video-frame index consumed by YOLO+HaMeR.
    # Keep these attributes as provenance in newly written sidecars, but do not
    # use whole-file stat changes to invalidate an otherwise matching visual
    # sidecar. Identity, length, model, detector, crop, and mode metadata remain
    # strictly checked below.
    visual_mode = expected_metadata.get("visual_frontend_mode")
    volatile_source_metadata = (
        {"source_size", "source_mtime_ns"}
        if visual_mode == "yolo"
        else set()
    )
    da3_compatibility_resume = False
    if allow_show3d_da3_stat_resume and visual_mode in {"gt_aug", "gt_canonical"}:
        source_path = Path(str(expected_metadata.get("source_h5", "")))
        bbox_source_path = Path(
            str(expected_metadata.get("gt_bbox_source_h5", ""))
        )
        try:
            same_source = source_path.resolve() == bbox_source_path.resolve()
            if same_source and source_path.is_file():
                import h5py

                with h5py.File(source_path, "r") as source_file:
                    da3_compatibility_resume = (
                        str(source_file.attrs.get("dataset_id", "")).lower()
                        == "show3d"
                        and bool(source_file.attrs.get("contains_xyzmap", False))
                        and str(
                            source_file.attrs.get(
                                "depth_alignment_schema_version",
                                "",
                            )
                        )
                        == "show3d_da3_joint_scale_v1"
                        and "xyzmap" in source_file
                        and "K_depth" in source_file
                        and "depth_alignment_info" in source_file
                    )
        except (OSError, RuntimeError, ValueError):
            da3_compatibility_resume = False
        if da3_compatibility_resume:
            volatile_source_metadata.update(
                {
                    "source_size",
                    "source_mtime_ns",
                    "gt_bbox_source_size",
                    "gt_bbox_source_mtime_ns",
                }
            )
    if not path.is_file():
        return False, "missing"
    try:
        import h5py

        with h5py.File(path, "r") as h5_file:
            if h5_file.attrs.get("status") != "complete":
                return False, "status is not complete"
            if int(h5_file.attrs.get("schema_version", -1)) != 1:
                return False, "schema version mismatch"
            if int(h5_file.attrs.get("length", -1)) != expected_length:
                return False, "length mismatch"
            expected_shapes = {
                "bbx_xys": (expected_length, 2, 3),
                "f_imgseq": (expected_length, 2, 1024),
                "mask/has_bbx_mask": (expected_length, 2),
                "mask/has_f_imgseq_mask": (expected_length, 2),
            }
            for key, shape in expected_shapes.items():
                if key not in h5_file or tuple(h5_file[key].shape) != shape:
                    return False, f"{key} shape mismatch"

            legacy_visual_metadata: dict[str, str] = {}
            detector_group = h5_file.get("detector_meta")
            if detector_group is not None:
                detector_backend = detector_group.attrs.get("backend", "")
                if isinstance(detector_backend, bytes):
                    detector_backend = detector_backend.decode("utf-8")
                required_yolo_attrs = {
                    "detector_weights",
                    "detector_threshold",
                    "detector_bbox_scale",
                    "hamer_rescale_factor",
                    "left_class_id",
                    "right_class_id",
                }
                if (
                    detector_backend == "ultralytics_yolo_left_right"
                    and required_yolo_attrs.issubset(h5_file.attrs.keys())
                ):
                    # Sidecars written before visual mode/source provenance was
                    # introduced are still unambiguously identifiable as YOLO.
                    legacy_visual_metadata = {
                        "visual_frontend_mode": "yolo",
                        "visual_bbox_source": "yolo_left_right_detector",
                    }
            ignored_stat_mismatch = False
            relocated_path_keys: set[str] = set()
            relocatable_path_keys = {
                "source_h5",
                "gt_bbox_source_h5",
                "hamer_checkpoint",
                "detector_weights",
                "egodex_video_path",
            }
            for key, expected in expected_metadata.items():
                if key in volatile_source_metadata:
                    actual = h5_file.attrs.get(key)
                    if actual is None or str(actual) != str(expected):
                        ignored_stat_mismatch = True
                    continue
                if key not in h5_file.attrs:
                    inferred = legacy_visual_metadata.get(key)
                    if inferred is not None and str(inferred) == str(expected):
                        continue
                    return False, f"missing metadata {key}"
                actual = h5_file.attrs[key]
                if isinstance(actual, bytes):
                    actual = actual.decode("utf-8")
                if isinstance(expected, float):
                    if not np.isclose(float(actual), expected, rtol=0.0, atol=1e-12):
                        return False, f"metadata mismatch: {key}"
                elif str(actual) != str(expected):
                    if (
                        key in relocatable_path_keys
                        and resume_path_maps
                        and _map_resume_path(actual, resume_path_maps)
                        == os.path.normpath(str(expected))
                    ):
                        if key in {"source_h5", "gt_bbox_source_h5"}:
                            stat_prefix = "source" if key == "source_h5" else "gt_bbox_source"
                            for stat_suffix in ("size", "mtime_ns"):
                                stat_key = f"{stat_prefix}_{stat_suffix}"
                                stored_stat = h5_file.attrs.get(stat_key)
                                expected_stat = expected_metadata.get(stat_key)
                                if (
                                    stored_stat is None
                                    or expected_stat is None
                                    or str(stored_stat) != str(expected_stat)
                                ):
                                    return False, f"relocated source stat mismatch: {stat_key}"
                        relocated_path_keys.add(key)
                        continue
                    model_mtime_to_path = {
                        "hamer_checkpoint_mtime_ns": "hamer_checkpoint",
                        "detector_weights_mtime_ns": "detector_weights",
                    }
                    model_path_key = model_mtime_to_path.get(key)
                    if (
                        allow_relocated_model_mtime
                        and model_path_key in relocated_path_keys
                    ):
                        size_key = (
                            "hamer_checkpoint_size"
                            if model_path_key == "hamer_checkpoint"
                            else "detector_weights_size"
                        )
                        stored_size = h5_file.attrs.get(size_key)
                        expected_size = expected_metadata.get(size_key)
                        if (
                            stored_size is not None
                            and expected_size is not None
                            and str(stored_size) == str(expected_size)
                        ):
                            continue
                    return False, f"metadata mismatch: {key}"
            if ignored_stat_mismatch and da3_compatibility_resume:
                if expected_bbx_xys is None or expected_bbox_mask is None:
                    return False, "DA3 resume requires expected bbox and mask"
                expected_bbox_array = np.asarray(
                    torch.as_tensor(expected_bbx_xys).detach().cpu(),
                    dtype=np.float32,
                )
                expected_mask_array = np.asarray(
                    torch.as_tensor(expected_bbox_mask).detach().cpu(),
                    dtype=np.bool_,
                )
                actual_bbox_array = np.asarray(
                    h5_file["bbx_xys"],
                    dtype=np.float32,
                )
                actual_mask_array = np.asarray(
                    h5_file["mask/has_bbx_mask"],
                    dtype=np.bool_,
                )
                if not np.allclose(
                    actual_bbox_array,
                    expected_bbox_array,
                    rtol=0.0,
                    atol=0.0,
                    equal_nan=True,
                ):
                    return False, "DA3 resume bbox content mismatch"
                if not np.array_equal(actual_mask_array, expected_mask_array):
                    return False, "DA3 resume bbox mask mismatch"
    except Exception as exc:
        return False, f"unreadable: {exc}"
    return True, "complete"


def normalize_handside(handside: str | None) -> str:
    if handside in {"lh", "left"}:
        return "left"
    if handside in {"rh", "right"}:
        return "right"
    return "both"


def get_dataset(dataset_name: str, split: str):
    from dataset.config_helpers import (
        build_hoi4d_cfg,
        build_hot3dclip_cfg,
        build_h2o_cfg,
        build_oakink1_cfg,
        build_oakink2_cfg,
        build_taco_cfg,
        build_egodex_cfg,
        build_show3d_cfg,
        build_dexycb_cfg,
    )
    if dataset_name == "h2o":
        from dataset.h2o import H2O

        cfg = build_h2o_cfg(
            split=split,
            data_mode="3d_hp",
            data_root="/inspire/dataset/h2o/v1",
            enable_depth_alignment=False,
        )
        return H2O(cfg, export_packages=False)

    if dataset_name == "hoi4d":
        from dataset.hoi4d import HOI4D

        cfg = build_hoi4d_cfg(
            split=split,
            data_mode="3d+pose",
            data_root="data",
            load_obj_on_init=False,
        )
        return HOI4D(cfg)

    if dataset_name == "taco":
        from dataset.taco import TACO

        cfg = build_taco_cfg(
            split=split,
            data_mode="3d+pose",
            data_root="data",
        )
        return TACO(cfg)

    if dataset_name == "oakink1":
        from dataset.oakink1 import OAKINK1

        cfg = build_oakink1_cfg(
            split=split,
            data_mode="3d+pose",
            data_root="data",
        )
        cfg.ALL_INIT = True
        return OAKINK1(cfg)

    if dataset_name == "oakink2":
        from dataset.oakink2 import OAKINK2

        cfg = build_oakink2_cfg(
            split=split,
            data_mode="3d+pose",
            data_root="data",
        )
        return OAKINK2(cfg)

    if dataset_name == "oakink2clip":
        from dataset.oakink2clip import OAKINK2CLIP

        cfg = build_oakink2_cfg(
            split=split,
            data_mode="3d+pose",
            data_root="data",
        )
        return OAKINK2CLIP(cfg)

    if dataset_name == "hot3dclip":
        from dataset.hot3d_clip import HOT3DCLIP

        cfg = build_hot3dclip_cfg(
            split=split,
            data_mode="3d_hp",
            data_root=os.environ.get(
                "HOT3D_PROCESSED_ROOT",
                "/inspire/qb-ilm/project/robot-body/public/qiuyang/dataset/hot3d_processed",
            ),
            mano_assets_root=os.environ.get(
                "MANO_ASSETS_ROOT",
                str(ROOT_DIR / "assets" / "mano_v1_2"),
            ),
            split_list_root=os.environ.get(
                "HOT3D_SPLIT_LIST_ROOT",
                str(ROOT_DIR / "assets" / "hot3d_splits"),
            ),
            depth_source="da3",
        )
        return HOT3DCLIP(cfg, export_packages=False)

    if dataset_name == "egodex":
        from dataset.egodex_clip import EgoDex

        cfg = build_egodex_cfg(
            split=split,
            data_root="/inspire/qb-ilm/project/robot-body/public/qiuyang/dataset/egodex-clips",
        )
        return EgoDex(cfg, export_packages=False)

    if dataset_name == "show3d":
        from dataset.show3d import SHOW3D

        cfg = build_show3d_cfg(
            split=split,
            data_root="/inspire/dataset/show3d",
            hand_pose_root="/inspire/dataset/show3d/v2-handpose/v2",
            use_packaged_timeline=True,
        )
        return SHOW3D(cfg, export_packages=False)

    if dataset_name == "dexycb":
        from dataset.dexycb import DEXYCB

        cfg = build_dexycb_cfg(
            split=split,
            data_root="/inspire/dataset/dexycb/v1/dexycb",
            data_mode='3d_hpo',
            setup='s0',
            load_obj_on_init=True,
            min_motion_frames=60,
            adjust_first_frame=False,
            filter_invisible_hand=False,
            depth_source='da3',
        )
        return DEXYCB(cfg, export_packages=False)

    raise ValueError(f"Unknown dataset: {dataset_name}")


def iter_dataset_cache_entries(dataset, dataset_name: str):
    min_motion_frames = getattr(dataset, "min_motion_frames", 0)
    entries = []

    if dataset_name == "hoi4d":
        for seq_order, seq_id in enumerate(dataset.seq_vlist):
            for clip_order, (begin_frame, end_frame, clip_id) in enumerate(dataset.seq_vclips[seq_id]):
                dataset_idxs = [
                    dataset.seq_frame2idx[(seq_id, frame_idx)]
                    for frame_idx in range(begin_frame, end_frame + 1)
                ]
                length = len(dataset_idxs)
                if length < min_motion_frames:
                    continue

                handside = normalize_handside(dataset._detect_clip_hands(seq_id, begin_frame, end_frame))
                entries.append({
                    "name": sanitize_name(str(clip_id)),
                    "cache_key": str(clip_id),
                    "dataset_idxs": dataset_idxs,
                    "length": length,
                    "handside": handside,
                    "meta": {
                        "dataset_id": "hoi4d",
                        "seq_id": [seq_order, seq_id],
                        "clip_id": [clip_order, clip_id],
                        "length": length,
                        "hand_side": handside,
                        "source": "prepared_cache",
                    },
                })
        return entries

    if dataset_name == "oakink1":
        default_handside = "right"
    elif dataset_name in {"oakink2", "oakink2clip", "taco", "hot3dclip", "h2o", "egodex", "show3d", "dexycb"}:
        default_handside = "both"
    else:
        default_handside = None

    for seq_meta in dataset.seq_info:
        seq_idx = seq_meta["seq_idx"]
        dataset_idxs = list(dataset.seq2idxs[seq_idx])
        length = len(dataset_idxs)
        if length < min_motion_frames:
            continue

        handside = normalize_handside(seq_meta.get("handside", default_handside))
        meta = dict(seq_meta)
        meta["dataset_id"] = dataset_name
        meta["source"] = "prepared_cache"
        meta["handside"] = handside
        meta["length"] = length
        cache_key = (
            str(seq_meta.get("join_key", f"show3d_{seq_idx}"))
            if dataset_name == "show3d"
            else str(seq_idx)
        )

        entries.append({
            "name": str(seq_idx),
            "cache_key": cache_key,
            "dataset_idxs": dataset_idxs,
            "length": length,
            "handside": handside,
            "meta": meta,
        })

    return entries


def build_prepared_package(dataset, entry):
    image_paths = []
    bbx_seq = []

    for dataset_idx in entry["dataset_idxs"]:
        image_paths.append(str(Path(dataset.get_image_path(dataset_idx)).resolve()))

        hand_bbx = dataset._collect_hand_bbx_for_idx(dataset_idx)
        left_box = xyxy_to_cxcy_scale(hand_bbx.get("lh"))
        right_box = xyxy_to_cxcy_scale(hand_bbx.get("rh"))
        left_box[2] *= 1.5
        right_box[2] *= 1.5 # 加上1.5倍补丁

        handside = entry["handside"]
        if handside == "left":
            right_box = [0.0, 0.0, 0.0]
        elif handside == "right":
            left_box = [0.0, 0.0, 0.0]

        bbx_seq.append([left_box, right_box])

    return {
        "name": entry["name"],
        "cache_key": entry["cache_key"],
        "meta": entry["meta"],
        "length": entry["length"],
        "dataset_idxs": entry["dataset_idxs"],
        "image_paths": image_paths,
        "bbx_xys": torch.as_tensor(bbx_seq, dtype=torch.float32),
    }


def get_prepared_input_dir(dataset_name: str, split: str) -> Path:
    return Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/hamer_input") / dataset_name / split


def get_hamer_output_dir(dataset_name: str, split: str, auto_detect: bool) -> Path:
    dataset_dir = "hot3d" if dataset_name == "hot3dclip" else dataset_name
    mode_name = "" if auto_detect else "bbx"
    return DEFAULT_VISUAL_H5_ROOT / dataset_dir / split / mode_name


def get_ego_img_input_dir(dataset_name: str, split: str) -> Path:
    dataset_dir = "hot3d" if dataset_name == "hot3dclip" else dataset_name
    if dataset_dir == "show3d":
        packaged_dir = DEFAULT_SHOW3D_PACKAGE_ROOT / split
        if packaged_dir.is_dir():
            return packaged_dir
    input_dir = DEFAULT_EGO_IMG_ROOT / dataset_dir / split
    if (
        dataset_dir == "egodex"
        and str(split).lower() == "test"
        and not input_dir.is_dir()
        and DEFAULT_EGODEX_TEST_INDEX_DIR.is_dir()
    ):
        return DEFAULT_EGODEX_TEST_INDEX_DIR
    return input_dir


def get_gt_bbox_input_dir(dataset_name: str, split: str) -> Path:
    dataset_dir = "hot3d" if dataset_name == "hot3dclip" else dataset_name
    return DEFAULT_GT_BBOX_ROOT / dataset_dir / split


def get_gt_aug_output_dir(dataset_name: str, split: str) -> Path:
    dataset_dir = "hot3d" if dataset_name == "hot3dclip" else dataset_name
    return DEFAULT_GT_AUG_H5_ROOT / dataset_dir / split


def get_gt_output_dir(dataset_name: str, split: str) -> Path:
    dataset_dir = "hot3d" if dataset_name == "hot3dclip" else dataset_name
    return DEFAULT_GT_H5_ROOT / dataset_dir / split


def prepare_from_dataset_cache(args):
    dataset_name = normalize_dataset_name(args.dataset)
    dataset = get_dataset(dataset_name, args.split)
    entries = iter_dataset_cache_entries(dataset, dataset_name)

    if not entries:
        raise RuntimeError(f"No cache entries found for dataset {dataset_name}")

    sharded_entries = shard_items(entries, args.num_shards, args.shard_id)
    if not sharded_entries:
        raise RuntimeError(
            f"No cache entries assigned to shard {args.shard_id}/{args.num_shards} for dataset {dataset_name}"
        )

    if args.all:
        entries_to_process = sharded_entries
        print(
            f"Preparing {len(entries_to_process)} cache entries "
            f"for shard {args.shard_id}/{args.num_shards}..."
        )
    else:
        if args.index >= len(sharded_entries):
            raise ValueError(f"Index {args.index} out of range [0, {len(sharded_entries)-1}] for selected shard")
        entries_to_process = [sharded_entries[args.index]]
        print(f"Preparing cache entry {args.index}: {entries_to_process[0]['name']}")

    out_dir = Path(args.output_dir) if args.output_dir else get_prepared_input_dir(dataset_name, args.split)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for i, entry in enumerate(entries_to_process):
        out_path = out_dir / f"{entry['name']}.pt"
        print(f"\n[{i+1}/{len(entries_to_process)}] Preparing {entry['name']}...")

        if out_path.exists() and not args.overwrite:
            print(f"  Skip existing {out_path}")
            manifest.append({
                "name": entry["name"],
                "cache_key": entry["cache_key"],
                "path": str(out_path),
                "status": "skipped",
            })
            continue

        package = build_prepared_package(dataset, entry)
        torch.save(package, out_path)
        print(f"  ✓ Saved to {out_path}")
        manifest.append({
            "name": entry["name"],
            "cache_key": entry["cache_key"],
            "path": str(out_path),
            "status": "saved",
        })

    manifest_path = get_manifest_path(out_dir, args.num_shards, args.shard_id)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Prepare done. Output directory: {out_dir}")
    print(f"  Manifest: {manifest_path}")


def import_hamer_tools():
    from hamer.encode_imgseq import (
        build_hamer_runtime,
        encode_seq_auto_detect_from_imgseq,
        encode_seq_auto_detect_from_paths,
        encode_seq_from_bbx,
        encode_seq_from_bbx_paths,
    )
    return (
        build_hamer_runtime,
        encode_seq_auto_detect_from_imgseq,
        encode_seq_from_bbx,
        encode_seq_auto_detect_from_paths,
        encode_seq_from_bbx_paths,
    )


def load_imgseq_from_paths(image_paths):
    from hamer.encode_imgseq import _try_load_rgb_frame_from_path

    frames = []
    missing_indices = []

    for frame_idx, image_path in enumerate(image_paths):
        img_rgb = _try_load_rgb_frame_from_path(image_path)
        if img_rgb is None:
            print(f"  Warning: failed to read image, will use a placeholder frame: {image_path}")
            frames.append(None)
            missing_indices.append(frame_idx)
            continue

        frames.append(torch.as_tensor(img_rgb, dtype=torch.uint8))

    if not missing_indices:
        return torch.stack(frames)

    valid_indices = [idx for idx, frame in enumerate(frames) if frame is not None]
    if not valid_indices:
        raise FileNotFoundError(
            f"Failed to read every image in this sequence. First path: {image_paths[0]}"
        )

    for missing_idx in missing_indices:
        nearest_valid_idx = min(valid_indices, key=lambda idx: abs(idx - missing_idx))
        frames[missing_idx] = frames[nearest_valid_idx].clone()

    print(
        f"  Warning: replaced {len(missing_indices)} missing frame(s) with the nearest valid frame."
    )
    return torch.stack(frames)


def process_clip(clip_data, auto_detect=False, rescale_factor=2.0, runtime=None, encode_auto=None, encode_bbx=None):
    print(f"  Processing clip with imgseq shape: {clip_data['imgseq'].shape}")

    if auto_detect:
        print("  Using auto-detection mode...")
        feats_seq, meta_seq = encode_auto(
            clip_data["imgseq"],
            rescale_factor=rescale_factor,
            runtime=runtime,
        )
    else:
        print("  Using bbx-based mode...")
        feats_seq, meta_seq = encode_bbx(
            imgseq=clip_data["imgseq"],
            bbx_xys=clip_data["bbx_xys"],
            rescale_factor=rescale_factor,
            runtime=runtime,
        )

    clip_data["f_imgseq"] = feats_seq.detach().cpu() if isinstance(feats_seq, torch.Tensor) else feats_seq
    clip_data["hamer_meta"] = meta_seq

    if isinstance(clip_data.get("length"), int):
        clip_data["length"] = torch.tensor(clip_data["length"])

    feat_desc = (
        str(tuple(clip_data["f_imgseq"].shape))
        if isinstance(clip_data["f_imgseq"], torch.Tensor)
        else f"list(len={len(clip_data['f_imgseq'])})"
    )
    print(f"  ✓ Added f_imgseq with shape: {feat_desc}")
    return clip_data


def encode_ego_img_h5(args):
    """Build stored-GT, canonical-GT, GT-aug, or YOLO HaMeR sidecars."""
    dataset_name = normalize_dataset_name(args.dataset)
    gt_bbox_augmentation = bool(getattr(args, "gt_bbox_augmentation", False))
    canonical_gt_bbox = bool(getattr(args, "canonical_gt_bbox", False))
    external_gt_bbox = gt_bbox_augmentation or canonical_gt_bbox
    if sum((bool(args.auto), gt_bbox_augmentation, canonical_gt_bbox)) > 1:
        raise ValueError(
            "--auto, --gt-bbox-augmentation, and --canonical-gt-bbox are mutually exclusive"
        )
    if not args.auto and args.rescale is None:
        raise ValueError(
            "GT-box ego_img encoding requires an explicit --rescale. Use 1.0 to "
            "consume the stored bbox exactly, or 1.3333333333333333 to expand a "
            "stored v6 tight*1.5 box to the tight*2 HaMeR crop."
        )
    rescale_factor = (
        get_encode_rescale_factor(dataset_name, args.rescale, True)
        if args.auto
        else float(args.rescale)
    )
    egodex_video_root = None
    if dataset_name == "egodex":
        configured_video_root = (
            Path(args.egodex_video_root)
            if args.egodex_video_root is not None
            else (
                DEFAULT_EGODEX_TRAIN_VIDEO_ROOT
                if str(args.split).lower() == "train"
                else DEFAULT_EGODEX_TEST_VIDEO_ROOT
            )
        )
        egodex_video_root = configured_video_root.expanduser().resolve()
        if not egodex_video_root.is_dir():
            raise RuntimeError(
                f"EgoDex video root not found: {egodex_video_root}. "
                "Set --egodex-video-root or EGODEX_VIDEO_ROOT."
            )
    in_dir = Path(args.input_dir) if args.input_dir else get_ego_img_input_dir(dataset_name, args.split)
    if not in_dir.is_dir():
        raise RuntimeError(f"Packaged HDF5 input directory not found: {in_dir}")
    h5_files = sorted(in_dir.glob("*.h5"))
    if not h5_files:
        raise RuntimeError(f"No packaged .h5 files found in {in_dir}")
    sharded_files = shard_items(
        h5_files,
        args.num_shards,
        args.shard_id,
        strategy=getattr(args, "shard_strategy", "round_robin"),
    )
    if not sharded_files:
        raise RuntimeError(
            f"No ego_img files assigned to shard {args.shard_id}/{args.num_shards}"
        )
    if not args.all and args.index >= len(sharded_files):
        raise ValueError(
            f"Index {args.index} out of range [0, {len(sharded_files)-1}] for selected shard"
        )
    files_to_process = sharded_files if args.all else [sharded_files[args.index]]

    bbox_in_dir = None
    if external_gt_bbox:
        configured_bbox_dir = getattr(args, "bbox_input_dir", None)
        bbox_in_dir = (
            Path(configured_bbox_dir).expanduser()
            if configured_bbox_dir is not None
            else get_gt_bbox_input_dir(dataset_name, args.split)
        )
        if not bbox_in_dir.is_dir():
            raise RuntimeError(
                f"GT bbox input directory not found: {bbox_in_dir}. "
                "Set --bbox-input-dir or GENHAND_GT_BBOX_ROOT."
            )

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"HaMeR checkpoint not found: {checkpoint}")
    detector_weights = None
    if args.auto:
        detector_weights = Path(args.detector_weights).expanduser().resolve()
        if not detector_weights.is_file():
            raise FileNotFoundError(f"Hand detector weights not found: {detector_weights}")

    out_dir = (
        Path(args.output_dir).expanduser()
        if args.output_dir
        else (
            get_gt_output_dir(dataset_name, args.split)
            if canonical_gt_bbox
            else (
                get_gt_aug_output_dir(dataset_name, args.split)
                if gt_bbox_augmentation
                else get_hamer_output_dir(dataset_name, args.split, args.auto)
            )
        )
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = get_progress_path(out_dir, args.num_shards, args.shard_id)

    specs: list[dict[str, Any]] = []
    output_names: set[str] = set()
    manifest: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for source_h5 in files_to_process:
        source = read_ego_img_h5(
            source_h5,
            include_bbox=not args.auto and not external_gt_bbox,
            egodex_video_root=egodex_video_root,
        )
        gt_bbox_source_h5 = None
        gt_bbox_metadata: dict[str, Any] = {}
        if external_gt_bbox:
            gt_bbox_source_h5 = bbox_in_dir / source_h5.name
            if not gt_bbox_source_h5.is_file():
                raise FileNotFoundError(
                    f"GT bbox source missing for {source_h5.name}: {gt_bbox_source_h5}"
                )
            bbox_dataset = "bbx_xys"
            gt_bbox_source = read_gt_bbox_h5(
                gt_bbox_source_h5,
                bbox_dataset=bbox_dataset,
            )
            if canonical_gt_bbox:
                validate_canonical_gt_bbox_source(
                    gt_bbox_source,
                    gt_bbox_source_h5,
                )
            if gt_bbox_source["join_key"] != source["join_key"]:
                raise ValueError(
                    f"join_key mismatch for {source_h5.name}: ego_img={source['join_key']!r}, "
                    f"GT bbox={gt_bbox_source['join_key']!r}"
                )
            if gt_bbox_source["length"] != source["length"]:
                raise ValueError(
                    f"length mismatch for {source_h5.name}: ego_img={source['length']}, "
                    f"GT bbox={gt_bbox_source['length']}"
                )
            source["bbx_xys"] = gt_bbox_source["bbx_xys"]
            source["bbox_mask"] = gt_bbox_source["bbox_mask"]
            bbox_stat = gt_bbox_source_h5.stat()
            gt_bbox_metadata = {
                "gt_bbox_source_h5": str(gt_bbox_source_h5.resolve()),
                "gt_bbox_source_size": int(bbox_stat.st_size),
                "gt_bbox_source_mtime_ns": int(bbox_stat.st_mtime_ns),
            }
            metadata_bbox_attributes = gt_bbox_source["bbox_attributes"]
            if not canonical_gt_bbox:
                # Preserve the exact GT-augmentation resume metadata contract
                # used by sidecars written before canonical-GT mode existed.
                legacy_attribute_names = {
                    "bbox_source",
                    "bbox_schema_version",
                    "bbox_tight_expansion",
                    "bbox_model_expansion",
                }
                metadata_bbox_attributes = {
                    name: value
                    for name, value in metadata_bbox_attributes.items()
                    if name in legacy_attribute_names
                }
            for attr_name, attr_value in metadata_bbox_attributes.items():
                gt_bbox_metadata[f"gt_bbox_source_{attr_name}"] = attr_value
            if gt_bbox_augmentation:
                augmented_bbox, augmentation_info = augment_gt_bbox_sequence(
                    source["bbx_xys"],
                    source["bbox_mask"],
                    dataset_name=dataset_name,
                    split=args.split,
                    join_key=source["join_key"],
                    base_seed=args.gt_aug_seed,
                    probability=args.gt_aug_probability,
                    scale_min=args.gt_aug_scale_min,
                    scale_max=args.gt_aug_scale_max,
                    center_shift_factor=args.gt_aug_center_shift_factor,
                )
                source["bbx_xys"] = augmented_bbox
                gt_bbox_metadata.update(
                    {
                        "gt_bbox_augmentation_schema": "detector_calibrated_sequence_v1",
                        "gt_bbox_augmentation_base_seed": int(args.gt_aug_seed),
                        "gt_bbox_augmentation_sample_seed": int(
                            augmentation_info["sample_seed"]
                        ),
                        "gt_bbox_augmentation_probability": float(
                            args.gt_aug_probability
                        ),
                        "gt_bbox_augmentation_scale_min": float(
                            args.gt_aug_scale_min
                        ),
                        "gt_bbox_augmentation_scale_max": float(
                            args.gt_aug_scale_max
                        ),
                        "gt_bbox_augmentation_scale_distribution": "log_uniform",
                        "gt_bbox_augmentation_center_shift_factor": float(
                            args.gt_aug_center_shift_factor
                        ),
                        "gt_bbox_augmentation_temporal_mode": "per_sequence_per_hand",
                        "gt_bbox_augmentation_sampled_parameters": json.dumps(
                            augmentation_info["sampled_parameters"],
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    }
                )
            else:
                gt_bbox_metadata.update(
                    {
                        "gt_bbox_source_dataset": bbox_dataset,
                        "gt_bbox_transform": "none",
                        "gt_bbox_definition": "GT MANO-21 tight square * 1.5",
                    }
                )
        output_name = f"{sanitize_name(source['join_key'])}.h5"
        if output_name in output_names:
            raise RuntimeError(f"Duplicate sidecar output name in shard: {output_name}")
        output_names.add(output_name)
        output_h5 = out_dir / output_name
        extra_metadata = dict(source.get("sidecar_metadata", {}))
        extra_metadata.update(gt_bbox_metadata)
        visual_mode = (
            "yolo"
            if args.auto
            else (
                "gt_aug"
                if gt_bbox_augmentation
                else ("gt_canonical" if canonical_gt_bbox else "gt_bbox")
            )
        )
        extra_metadata.update(
            {
                "visual_frontend_mode": visual_mode,
                "visual_bbox_source": (
                    "yolo_left_right_detector"
                    if args.auto
                    else (
                        "augmented_gt_bbox"
                        if gt_bbox_augmentation
                        else (
                            "canonical_gt_mano21_tight_x1p5"
                            if canonical_gt_bbox
                            else "source_h5_bbx_xys"
                        )
                    )
                ),
            }
        )
        metadata = build_sidecar_metadata(
            source_h5=source_h5,
            dataset_name=dataset_name,
            split=args.split,
            join_key=source["join_key"],
            checkpoint=checkpoint,
            detector_weights=detector_weights,
            detector_threshold=args.detector_threshold if args.auto else None,
            detector_bbox_scale=args.detector_bbox_scale if args.auto else None,
            hamer_rescale_factor=rescale_factor,
            extra_metadata=extra_metadata,
        )
        spec = {
            "source_h5": source_h5,
            "gt_bbox_source_h5": gt_bbox_source_h5,
            "source": source,
            "output_h5": output_h5,
            "metadata": metadata,
            "extra_metadata": extra_metadata,
        }
        specs.append(spec)
        complete, reason = sidecar_is_complete(
            output_h5,
            expected_length=source["length"],
            expected_metadata=metadata,
            allow_show3d_da3_stat_resume=bool(
                getattr(args, "resume_after_show3d_da3", False)
            ),
            resume_path_maps=tuple(getattr(args, "resume_path_maps", ())),
            allow_relocated_model_mtime=bool(
                getattr(args, "resume_relocated_model_mtime", False)
            ),
            expected_bbx_xys=source.get("bbx_xys"),
            expected_bbox_mask=source.get("bbox_mask"),
        )
        if complete and not args.overwrite:
            record = {
                "key": source["join_key"],
                "source": str(source_h5),
                "path": str(output_h5),
                "length": source["length"],
                "status": "resumed",
            }
            manifest.append(record)
            print(f"[resume] {source['join_key']} -> {output_h5.name}", flush=True)
        else:
            if output_h5.exists() and not args.overwrite:
                print(f"[resume] rebuild {output_h5.name}: {reason}", flush=True)
            pending.append(spec)

    print(
        f"input_h5={in_dir} output={out_dir} shard={args.shard_id}/{args.num_shards} "
        f"selected={len(specs)} pending={len(pending)} resumed={len(manifest)}",
        flush=True,
    )
    if args.auto:
        print(
            f"mode=YOLO bbox_scale={args.detector_bbox_scale:g}; "
            f"HaMeR rescale={rescale_factor:g}; batch_size={args.hamer_batch_size}",
            flush=True,
        )
    elif gt_bbox_augmentation:
        print(
            f"mode=GT_AUG bbox_source={bbox_in_dir}; seed={args.gt_aug_seed}; "
            f"p={args.gt_aug_probability:g}; scale=[{args.gt_aug_scale_min:g},"
            f"{args.gt_aug_scale_max:g}]; shift={args.gt_aug_center_shift_factor:g}; "
            f"HaMeR rescale={rescale_factor:g}; batch_size={args.hamer_batch_size}",
            flush=True,
        )
    elif canonical_gt_bbox:
        print(
            f"mode=GT_CANONICAL bbox_source={bbox_in_dir}; bbox_dataset=bbx_xys; "
            f"augmentation=none; HaMeR rescale={rescale_factor:g}; "
            f"batch_size={args.hamer_batch_size}",
            flush=True,
        )
    else:
        print(
            f"mode=GT stored bbx_xys; HaMeR rescale={rescale_factor:g}; "
            f"batch_size={args.hamer_batch_size}",
            flush=True,
        )
    if egodex_video_root is not None:
        print(f"EgoDex video_root={egodex_video_root}", flush=True)

    if args.dry_run:
        print("DRY_RUN complete; models were not loaded and no sidecars were written.", flush=True)
        return

    if pending:
        build_hamer_runtime, _, _, _, encode_bbx_paths = import_hamer_tools()
        from hamer.encode_imgseq import encode_seq_from_bbx_frames

        runtime = build_hamer_runtime(
            checkpoint=str(checkpoint),
            with_detector=False,
            cache_dir=args.hamer_cache_dir,
        )
        detector = None
        class_ids = (0, 1)
        if args.auto:
            detector, class_ids = load_hand_detector(
                detector_weights, runtime["device"]
            )

        for item_index, spec in enumerate(pending, start=1):
            source = spec["source"]
            source_h5 = spec["source_h5"]
            output_h5 = spec["output_h5"]
            print(
                f"[{item_index}/{len(pending)}] {source['join_key']} frames={source['length']}",
                flush=True,
            )
            decoded_rgb_frames = None
            if args.auto:
                detections, decoded_rgb_frames = detect_hand_boxes_from_paths(
                    detector,
                    source["image_paths"],
                    threshold=args.detector_threshold,
                    bbox_scale=args.detector_bbox_scale,
                    class_ids=class_ids,
                    return_rgb_frames=True,
                )
                bbx_xys = detections["bbx_xys"]
                bbox_mask = detections["detection_mask"]
            else:
                detections = {}
                bbx_xys = source["bbx_xys"]
                bbox_mask = source.get("bbox_mask")
            encode_bbx_xys = bbx_xys
            if bbox_mask is not None:
                encode_mask = torch.as_tensor(bbox_mask, dtype=torch.bool)
                if tuple(encode_mask.shape) != tuple(bbx_xys.shape[:-1]):
                    raise ValueError(
                        f"bbox mask shape {tuple(encode_mask.shape)} does not match "
                        f"bbox shape {tuple(bbx_xys.shape[:-1])}"
                    )
                # Some source datasets retain sentinel/placeholder coordinates
                # (occasionally extremely large) for invisible hands. Preserve
                # the original boxes in the sidecar, but never crop or encode a
                # hand whose authoritative validity mask is false.
                encode_bbx_xys = bbx_xys.clone()
                encode_bbx_xys[~encode_mask] = 0.0
            if decoded_rgb_frames is not None:
                feats_seq, _ = encode_seq_from_bbx_frames(
                    rgb_frames=decoded_rgb_frames,
                    bbx_xys=encode_bbx_xys,
                    rescale_factor=rescale_factor,
                    runtime=runtime,
                    return_meta=False,
                    batch_size=args.hamer_batch_size,
                )
                del decoded_rgb_frames
            else:
                feats_seq, _ = encode_bbx_paths(
                    image_paths=source["image_paths"],
                    bbx_xys=encode_bbx_xys,
                    rescale_factor=rescale_factor,
                    runtime=runtime,
                    return_meta=False,
                    batch_size=args.hamer_batch_size,
                )
            metadata = build_sidecar_metadata(
                source_h5=source_h5,
                dataset_name=dataset_name,
                split=args.split,
                join_key=source["join_key"],
                checkpoint=checkpoint,
                detector_weights=detector_weights,
                detector_threshold=args.detector_threshold if args.auto else None,
                detector_bbox_scale=args.detector_bbox_scale if args.auto else None,
                hamer_rescale_factor=rescale_factor,
                class_ids=class_ids,
                extra_metadata=spec["extra_metadata"],
            )
            masks = write_visual_frontend_h5(
                output_h5,
                bbx_xys=bbx_xys,
                feats_seq=feats_seq,
                bbox_mask=bbox_mask,
                detections=detections,
                metadata=metadata,
            )
            coverage = masks["has_bbx_mask"].sum(dim=0).tolist()
            feature_coverage = masks["has_f_imgseq_mask"].sum(dim=0).tolist()
            record = {
                "key": source["join_key"],
                "source": str(source_h5),
                "path": str(output_h5),
                "length": source["length"],
                "left_bbox_frames": int(coverage[0]),
                "right_bbox_frames": int(coverage[1]),
                "left_feature_frames": int(feature_coverage[0]),
                "right_feature_frames": int(feature_coverage[1]),
                "status": "saved",
            }
            manifest.append(record)
            append_progress(progress_path, record)
            print(
                f"  saved {output_h5.name}: bbox L/R={coverage}, feature L/R={feature_coverage}",
                flush=True,
            )

    manifest.sort(key=lambda row: row["key"])
    manifest_path = get_manifest_path(out_dir, args.num_shards, args.shard_id)
    temporary_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary_manifest, manifest_path)
    print(f"Done. HDF5 sidecars: {out_dir}", flush=True)
    print(f"Manifest: {manifest_path}; resume log: {progress_path}", flush=True)


def encode_raw_dict(args):
    build_hamer_runtime, _encode_auto, encode_bbx, _, _ = import_hamer_tools()
    checkpoint = Path(args.checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"HaMeR checkpoint not found: {checkpoint}")
    runtime = build_hamer_runtime(
        checkpoint=str(checkpoint),
        with_detector=False,
        cache_dir=args.hamer_cache_dir,
    )
    rescale_factor = get_encode_rescale_factor(args.dataset, args.rescale, args.auto)
    detector = None
    class_ids = (0, 1)
    detector_weights = Path(args.detector_weights).expanduser()
    if args.auto:
        detector, class_ids = load_hand_detector(detector_weights, runtime["device"])

    dataset_dir_name = normalize_dataset_name(args.dataset)
    raw_dir = ROOT_DIR / "example_data" / dataset_dir_name / "raw_dict"
    if not raw_dir.exists():
        raise RuntimeError(f"Directory {raw_dir} not found.")

    pt_files = sorted(raw_dir.glob("*.pt"))
    if not pt_files:
        raise RuntimeError(f"No .pt files found in {raw_dir}.")

    sharded_files = shard_items(pt_files, args.num_shards, args.shard_id)
    if not sharded_files:
        raise RuntimeError(
            f"No raw_dict files assigned to shard {args.shard_id}/{args.num_shards} for dataset {dataset_dir_name}"
        )

    if not args.all and args.index >= len(sharded_files):
        raise ValueError(f"Index {args.index} out of range [0, {len(sharded_files)-1}] for selected shard")

    files_to_process = sharded_files if args.all else [sharded_files[args.index]]
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT_DIR / "example_data" / dataset_dir_name / "dict_with_f_seq"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using rescale factor {rescale_factor} for dataset {dataset_dir_name}")
    print(f"Using shard {args.shard_id}/{args.num_shards} with {len(files_to_process)} item(s)")

    for i, data_path in enumerate(files_to_process):
        print(f"\n[{i+1}/{len(files_to_process)}] Processing {data_path.name}...")
        out_path = out_dir / f"{data_path.stem}.h5"
        if out_path.exists() and not args.overwrite:
            print(f"  Skip existing {out_path}")
            continue
        try:
            clip_data = torch.load(data_path, map_location="cpu", weights_only=False)
        except TypeError:
            clip_data = torch.load(data_path, map_location="cpu")

        detections = None
        if args.auto:
            detections = detect_hand_boxes_from_imgseq(
                detector,
                clip_data["imgseq"],
                threshold=args.detector_threshold,
                bbox_scale=args.detector_bbox_scale,
                class_ids=class_ids,
            )
            clip_data["bbx_xys"] = detections["bbx_xys"]

        feats_seq, _ = encode_bbx(
            imgseq=clip_data["imgseq"],
            bbx_xys=torch.as_tensor(clip_data["bbx_xys"], dtype=torch.float32),
            rescale_factor=rescale_factor,
            runtime=runtime,
            return_meta=False,
        )
        metadata = build_sidecar_metadata(
            source_h5=data_path,
            dataset_name=dataset_dir_name,
            split=args.split,
            join_key=str(clip_data.get("join_key", data_path.stem)),
            checkpoint=checkpoint.resolve(),
            detector_weights=detector_weights.resolve(),
            detector_threshold=args.detector_threshold,
            detector_bbox_scale=args.detector_bbox_scale,
            hamer_rescale_factor=rescale_factor,
            class_ids=class_ids,
        )
        write_visual_frontend_h5(
            out_path,
            bbx_xys=clip_data["bbx_xys"],
            feats_seq=feats_seq,
            bbox_mask=detections["detection_mask"] if detections is not None else None,
            detections=detections or {},
            metadata=metadata,
        )
        print(f"  ✓ Saved to {out_path}")


def encode_prepared_cache(args):
    (
        build_hamer_runtime,
        _encode_auto,
        _encode_bbx,
        _encode_auto_paths,
        encode_bbx_paths,
    ) = import_hamer_tools()
    dataset_name = normalize_dataset_name(args.dataset)
    rescale_factor = get_encode_rescale_factor(dataset_name, args.rescale, args.auto)
    in_dir = Path(args.input_dir) if args.input_dir else get_prepared_input_dir(dataset_name, args.split)
    if not in_dir.exists():
        raise RuntimeError(f"Prepared input directory not found: {in_dir}")

    pt_files = sorted(in_dir.glob("*.pt"))
    if not pt_files:
        raise RuntimeError(f"No prepared .pt files found in {in_dir}")

    sharded_files = shard_items(pt_files, args.num_shards, args.shard_id)
    if not sharded_files:
        raise RuntimeError(
            f"No prepared_cache files assigned to shard {args.shard_id}/{args.num_shards} for dataset {dataset_name}"
        )

    if not args.all and args.index >= len(sharded_files):
        raise ValueError(f"Index {args.index} out of range [0, {len(sharded_files)-1}] for selected shard")

    files_to_process = sharded_files if args.all else [sharded_files[args.index]]
    out_dir = Path(args.output_dir) if args.output_dir else get_hamer_output_dir(dataset_name, args.split, args.auto)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = Path(args.checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"HaMeR checkpoint not found: {checkpoint}")
    detector_weights = Path(args.detector_weights).expanduser()
    if args.auto and not detector_weights.is_file():
        raise FileNotFoundError(f"Hand detector weights not found: {detector_weights}")

    runtime = build_hamer_runtime(
        checkpoint=str(checkpoint),
        with_detector=False,
        cache_dir=args.hamer_cache_dir,
    )
    detector = None
    class_ids = (0, 1)
    if args.auto:
        detector, class_ids = load_hand_detector(detector_weights, runtime["device"])

    print(f"Using HaMeR rescale factor {rescale_factor} for dataset {dataset_name}", flush=True)
    if args.auto:
        print(
            "Using raw YOLO hand boxes with "
            f"detector bbox scale {args.detector_bbox_scale}; nominal crop multiplier "
            f"{args.detector_bbox_scale * rescale_factor:g} (before HaMeR aspect adjustment)",
            flush=True,
        )
    print(
        f"Using shard {args.shard_id}/{args.num_shards} with {len(files_to_process)} item(s)",
        flush=True,
    )

    manifest = []
    for i, data_path in enumerate(files_to_process):
        print(f"\n[{i+1}/{len(files_to_process)}] Encoding {data_path.name}...", flush=True)

        out_path = out_dir / f"{data_path.stem}.h5"
        if out_path.exists() and not args.overwrite:
            print(f"  Skip existing {out_path}", flush=True)
            manifest.append({"name": data_path.stem, "path": str(out_path), "status": "skipped"})
            continue

        try:
            package = torch.load(data_path, map_location="cpu", weights_only=False)
        except TypeError:
            package = torch.load(data_path, map_location="cpu")
        package_mask = package.get("mask", {})
        clip_data = {
            "meta": package["meta"],
            "length": package["length"],
            "image_paths": package["image_paths"],
            "dataset_idxs": package.get("dataset_idxs", []),
            "cache_key": package.get("cache_key", data_path.stem),
            "mask": dict(package_mask) if isinstance(package_mask, dict) else {},
        }
        seq_len = int(torch.as_tensor(package["length"]).item())
        if len(package["image_paths"]) != seq_len:
            raise ValueError(
                f"Length mismatch in {data_path}: length={seq_len}, "
                f"image_paths={len(package['image_paths'])}"
            )

        detections = None
        if args.auto:
            detections = detect_hand_boxes_from_paths(
                detector,
                package["image_paths"],
                threshold=args.detector_threshold,
                bbox_scale=args.detector_bbox_scale,
                class_ids=class_ids,
            )
            clip_data["bbx_xys"] = detections["bbx_xys"]
        else:
            clip_data["bbx_xys"] = torch.as_tensor(package["bbx_xys"], dtype=torch.float32)

        feats_seq, _ = encode_bbx_paths(
            image_paths=package["image_paths"],
            bbx_xys=clip_data["bbx_xys"],
            rescale_factor=rescale_factor,
            runtime=runtime,
            return_meta=False,
            batch_size=args.hamer_batch_size,
        )
        metadata = build_sidecar_metadata(
            source_h5=data_path,
            dataset_name=dataset_name,
            split=args.split,
            join_key=str(clip_data["cache_key"]),
            checkpoint=checkpoint.resolve(),
            detector_weights=detector_weights.resolve(),
            detector_threshold=args.detector_threshold,
            detector_bbox_scale=args.detector_bbox_scale,
            hamer_rescale_factor=rescale_factor,
            class_ids=class_ids,
        )
        masks = write_visual_frontend_h5(
            out_path,
            bbx_xys=clip_data["bbx_xys"],
            feats_seq=feats_seq,
            bbox_mask=detections["detection_mask"] if detections is not None else None,
            detections=detections or {},
            metadata=metadata,
        )
        if detections is not None:
            coverage = masks["has_bbx_mask"].sum(dim=0).tolist()
            print(
                f"  Detected frames: left={int(coverage[0])}/{seq_len}, "
                f"right={int(coverage[1])}/{seq_len}",
                flush=True,
            )
        manifest.append({"name": data_path.stem, "path": str(out_path), "status": "saved"})

    manifest_path = get_manifest_path(out_dir, args.num_shards, args.shard_id)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Encode done. Output directory: {out_dir}", flush=True)
    print(f"  Manifest: {manifest_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build compact YOLO/stored-GT/canonical-GT/GT-aug bbox + HaMeR-feature "
            "HDF5 sidecars."
        )
    )
    parser.add_argument("--dataset", type=str, default="oakink2clip", choices=DATASET_CHOICES)
    parser.add_argument(
        "--source",
        type=str,
        default="packaged_h5",
        choices=["packaged_h5", "ego_img", "dataset_cache", "prepared_cache", "raw_dict"],
        help=(
            "packaged_h5: read image_paths (or legacy meta/img_paths) directly from "
            "self-describing H5 samples and write compact visual sidecars; ego_img is "
            "a backward-compatible alias; other modes are legacy inputs."
        ),
    )
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument(
        "--auto",
        action="store_true",
        help=(
            "Detect left/right hands with WiLoR/HaWoR YOLO weights, then use those exact "
            "boxes for both bbx_xys and HaMeR f_imgseq."
        ),
    )
    parser.add_argument(
        "--gt-bbox-augmentation",
        action="store_true",
        help=(
            "Read standardized GT boxes from --bbox-input-dir, apply a deterministic "
            "detector-calibrated perturbation, and encode matching HaMeR features."
        ),
    )
    parser.add_argument(
        "--canonical-gt-bbox",
        action="store_true",
        help=(
            "Read canonical v6 bbx_xys (GT MANO-21 tight square * 1.5) from "
            "--bbox-input-dir without augmentation and encode matching HaMeR features."
        ),
    )
    parser.add_argument(
        "--rescale",
        type=float,
        default=None,
        help=(
            "Override HaMeR crop rescale. --auto defaults to 2.0 on raw YOLO boxes; "
            "direct ego_img GT-box mode requires an explicit value. Canonical v6 "
            "bbx_xys is tight*1.5, so rescale=4/3 yields a nominal tight*2 crop."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_HAMER_CHECKPOINT,
        help="HaMeR checkpoint. Defaults to HAMER_CKPT or the local HandFlow weights.",
    )
    parser.add_argument(
        "--hamer-cache-dir",
        type=Path,
        default=Path(os.environ["HAMER_DATA"]) if "HAMER_DATA" in os.environ else None,
        help=(
            "Directory containing _DATA for relative MANO paths. If omitted, infer it "
            "from a checkpoint under <root>/_DATA/hamer_ckpts/."
        ),
    )
    parser.add_argument(
        "--detector-weights",
        type=Path,
        default=DEFAULT_HAND_DETECTOR_WEIGHTS,
        help=(
            "Custom YOLO weights with left/right classes. Stock COCO yolov8x.pt is not valid. "
            "Defaults to DETECTOR_CKPT or local WiLoR weights."
        ),
    )
    parser.add_argument(
        "--detector-threshold",
        type=float,
        default=0.3,
        help="YOLO confidence threshold used by --auto.",
    )
    parser.add_argument(
        "--detector-bbox-scale",
        type=float,
        default=1.0,
        help=(
            "Optional pre-HaMeR multiplier on the square YOLO box. Default 1.0 avoids "
            "double expansion; normally adjust --rescale instead."
        ),
    )
    parser.add_argument(
        "--hamer-batch-size",
        type=int,
        default=16,
        help="Number of detected hand crops per HaMeR forward pass.",
    )
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1, help="Split work into N shards. Default disables sharding.")
    parser.add_argument("--shard-id", type=int, default=0, help="0-based shard index. Only used when --num-shards > 1.")
    parser.add_argument(
        "--shard-strategy",
        choices=("round_robin", "contiguous"),
        default="round_robin",
        help=(
            "How packaged-H5 inputs are divided. contiguous avoids many workers "
            "seeking through the same source recording at once."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate packaged-H5 inventory and resume state without loading models or writing files.",
    )
    parser.add_argument(
        "--resume-after-show3d-da3",
        action="store_true",
        help=(
            "One-time compatibility resume after attaching Show3D DA3 xyzmap data. "
            "Source stat changes are accepted only for DA3-tagged packages whose "
            "deterministically reconstructed GT bbox and mask still match the sidecar."
        ),
    )
    parser.add_argument(
        "--resume-path-map",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help=(
            "Explicitly map an absolute path stored in an existing sidecar to its "
            "current absolute path. May be repeated. Relocated source H5 files must "
            "retain identical size and mtime metadata."
        ),
    )
    parser.add_argument(
        "--resume-relocated-model-mtime",
        action="store_true",
        help=(
            "With --resume-path-map, accept a model checkpoint mtime change only when "
            "its stored and current byte sizes match. Intended for an explicitly "
            "audited storage migration."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Override the packaged-H5 input directory (or the legacy prepared-cache input).",
    )
    parser.add_argument(
        "--bbox-input-dir",
        type=Path,
        default=None,
        help=(
            "GT package directory paired by filename with ego_img. Only used by "
            "--gt-bbox-augmentation or --canonical-gt-bbox; defaults to "
            "mano_hand_transl_v6/<dataset>/<split>."
        ),
    )
    parser.add_argument(
        "--gt-aug-seed",
        type=int,
        default=20260723,
        help="Base seed for deterministic per-sequence GT bbox augmentation.",
    )
    parser.add_argument(
        "--gt-aug-probability",
        type=float,
        default=0.8,
        help="Per-sequence, per-hand probability of perturbing a GT box trajectory.",
    )
    parser.add_argument(
        "--gt-aug-scale-min",
        type=float,
        default=0.6,
        help="Minimum log-uniform GT bbox size multiplier.",
    )
    parser.add_argument(
        "--gt-aug-scale-max",
        type=float,
        default=1.3,
        help="Maximum log-uniform GT bbox size multiplier.",
    )
    parser.add_argument(
        "--gt-aug-center-shift-factor",
        type=float,
        default=0.12,
        help="Maximum absolute x/y center shift as a fraction of the GT bbox size.",
    )
    parser.add_argument(
        "--egodex-video-root",
        type=Path,
        default=DEFAULT_EGODEX_VIDEO_ROOT,
        help=(
            "Root containing EgoDex part*/<action>/*.mp4 files. Used to synthesize "
            "mp4#frame=N paths when EgoDex H5 files have no meta/img_paths. "
            "Defaults to EGODEX_VIDEO_ROOT when set; otherwise selects the local "
            "global_user train/test video root from --split."
        ),
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override default output directory")
    args = parser.parse_args()
    args.resume_path_maps = parse_resume_path_maps(args.resume_path_map)
    validate_shard_args(args.num_shards, args.shard_id)
    if args.resume_relocated_model_mtime and not args.resume_path_maps:
        raise ValueError(
            "--resume-relocated-model-mtime requires at least one --resume-path-map"
        )
    if args.rescale is not None and args.rescale <= 0:
        raise ValueError(f"--rescale must be > 0, got {args.rescale}")
    if sum(
        (
            bool(args.auto),
            bool(args.gt_bbox_augmentation),
            bool(args.canonical_gt_bbox),
        )
    ) > 1:
        raise ValueError(
            "--auto, --gt-bbox-augmentation, and --canonical-gt-bbox are mutually exclusive"
        )
    external_gt_bbox = args.gt_bbox_augmentation or args.canonical_gt_bbox
    if args.resume_after_show3d_da3 and (
        normalize_dataset_name(args.dataset) != "show3d"
        or not external_gt_bbox
    ):
        raise ValueError(
            "--resume-after-show3d-da3 requires Show3D with "
            "--gt-bbox-augmentation or --canonical-gt-bbox"
        )
    if args.bbox_input_dir is not None and not external_gt_bbox:
        raise ValueError(
            "--bbox-input-dir requires --gt-bbox-augmentation or --canonical-gt-bbox"
        )
    if external_gt_bbox and args.source not in {"packaged_h5", "ego_img"}:
        raise ValueError(
            "--gt-bbox-augmentation/--canonical-gt-bbox requires "
            "--source packaged_h5 (or its legacy ego_img alias)"
        )
    if args.gt_aug_seed < 0:
        raise ValueError(f"--gt-aug-seed must be >= 0, got {args.gt_aug_seed}")
    if not 0.0 <= args.gt_aug_probability <= 1.0:
        raise ValueError(
            f"--gt-aug-probability must be in [0,1], got {args.gt_aug_probability}"
        )
    if args.gt_aug_scale_min <= 0 or args.gt_aug_scale_max <= 0:
        raise ValueError("GT augmentation scale bounds must be positive")
    if args.gt_aug_scale_min > args.gt_aug_scale_max:
        raise ValueError(
            f"--gt-aug-scale-min must be <= --gt-aug-scale-max, got "
            f"{args.gt_aug_scale_min} > {args.gt_aug_scale_max}"
        )
    if args.gt_aug_center_shift_factor < 0:
        raise ValueError(
            "--gt-aug-center-shift-factor must be non-negative, got "
            f"{args.gt_aug_center_shift_factor}"
        )
    if not 0.0 <= args.detector_threshold <= 1.0:
        raise ValueError(
            f"--detector-threshold must be in [0,1], got {args.detector_threshold}"
        )
    if args.detector_bbox_scale <= 0:
        raise ValueError(
            f"--detector-bbox-scale must be > 0, got {args.detector_bbox_scale}"
        )
    if args.hamer_batch_size < 1:
        raise ValueError(f"--hamer-batch-size must be >= 1, got {args.hamer_batch_size}")

    if args.source == "dataset_cache":
        prepare_from_dataset_cache(args)
    elif args.source in {"packaged_h5", "ego_img"}:
        encode_ego_img_h5(args)
    elif args.source == "prepared_cache":
        encode_prepared_cache(args)
    else:
        encode_raw_dict(args)


if __name__ == "__main__":
    main()
