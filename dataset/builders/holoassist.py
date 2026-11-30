"""HoloAssist Fine-clip packaging from LatentAct HaMeR pseudo ground truth.

The pipeline is deliberately split into three stages:

1. :func:`prepare_manifest` scans Fine annotations and HaMeR prediction pickles,
   fixes a 30 Hz output timeline, trims each clip to its first/last valid hand,
   requires at least one valid HaMeR hand on every retained frame by default,
   and emits a stable clip/DA3 manifest.
2. ``script/infer_holoassist_da3.py`` runs DA3 on the deduplicated first-frame
   ``mp4#frame`` URIs in that manifest.
3. :func:`build_packages` writes final HDF5 samples containing MANO pseudo-GT,
   independent left/right masks, image paths, camera motion, and an aligned DA3
   scene map.  Visual HaMeR features intentionally remain external sidecars.

HaMeR predicts only a right MANO model.  For a left-hand detection its saved
vertices/joints have already been reflected in x, while ``thetas`` and ``betas``
remain right-hand parameters.  We therefore mirror-conjugate all 16 rotation
matrices with ``M = diag(-1, 1, 1)`` before decoding with MANO_LEFT.  Betas are
kept unchanged, as requested; no optimization or beta refit is performed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
from typing import Any, Iterable, Mapping, Sequence

import h5py
import numpy as np


DATASET_ID = "holoassist"
SCHEMA_VERSION = "holoassist_fine_hamer_pseudogt_v1"
LAYOUT_VERSION = 6
TARGET_FPS = 30.0
MIN_PACKED_FRAMES = 61
SIDE_TO_INDEX = {"left": 0, "right": 1}
SIDES = ("left", "right")
TIP_JOINT_IDS = (4, 8, 12, 16, 20)
TIP_VERTEX_IDS = (744, 320, 443, 554, 671)
BBOX_EXPANSION = 1.5

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = Path("/inspire/dataset/holoassist/v1/HoloAssit")
DEFAULT_ANNOTATION_PATH = DEFAULT_DATASET_ROOT / "data-annotation-trainval-v1_1.json"
DEFAULT_SPLIT_ROOT = DEFAULT_DATASET_ROOT / "holoassist-release/src/data_2221"
DEFAULT_HAMER_ROOT = Path(
    "/inspire/hdd/project/robot-dna/ky26130/latentact/downloads/holo_hamer_preds"
)
DEFAULT_MANO_ROOT = ROOT / "assets/mano_v1_2"

MIRROR_X = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)
_HOLO_AXIS_BASIS = np.asarray(
    [
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)
# This is the same camera-axis conversion used by the official HoloAssist loader.
HOLO_TO_OPENCV = np.linalg.inv(_HOLO_AXIS_BASIS).astype(np.float32)


class HoloAssistError(RuntimeError):
    """Raised when HoloAssist sources cannot be aligned unambiguously."""


@dataclass(frozen=True)
class ManifestOptions:
    split: str
    target_fps: float = TARGET_FPS
    min_frames: int = MIN_PACKED_FRAMES
    correct_only: bool = True
    max_beta_norm: float | None = 0.5
    require_any_hand_every_frame: bool = True
    num_shards: int = 1
    shard_id: int = 0
    limit_videos: int | None = None


@dataclass(frozen=True)
class BuildOptions:
    max_beta_norm: float | None = 0.5
    min_valid_joints: int = 3
    alignment_outlier_threshold: float = 0.3
    num_shards: int = 1
    shard_id: int = 0
    limit: int | None = None
    overwrite: bool = False


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return cleaned or "unnamed"


def video_path(dataset_root: Path, video_name: str) -> Path:
    return (
        dataset_root
        / "video_pitch_shifted"
        / video_name
        / "Export_py/Video_pitchshift.mp4"
    )


def video_info_root(dataset_root: Path, video_name: str) -> Path:
    return dataset_root / "cam_info" / video_name / "Export_py/Video"


def hamer_path(hamer_root: Path, video_name: str) -> Path:
    return hamer_root / f"{video_name}_masks_hamer.pkl"


def parse_intrinsics(path: Path) -> tuple[np.ndarray, tuple[int, int]]:
    values = np.fromstring(path.read_text(encoding="utf-8").strip(), sep="\t")
    if values.size < 9:
        raise HoloAssistError(f"Invalid HoloAssist intrinsics: {path}")
    K = values[:9].reshape(3, 3).astype(np.float32)
    if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise HoloAssistError(f"Non-finite HoloAssist intrinsics: {path}")
    if values.size >= 11:
        width = int(round(float(values[-2])))
        height = int(round(float(values[-1])))
    else:
        width, height = 896, 504
    if width <= 0 or height <= 0:
        raise HoloAssistError(f"Invalid image size in {path}: {(width, height)}")
    return K, (width, height)


def load_split_sessions(split_root: Path, split: str) -> set[str]:
    split = str(split).lower()
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported HoloAssist split: {split}")
    path = split_root / f"{split}_0724.txt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def is_fine_event(event: Mapping[str, Any]) -> bool:
    return "fine" in str(event.get("label", "")).lower()


def is_correct_event(event: Mapping[str, Any]) -> bool:
    value = event.get("attributes", {}).get("Action Correctness", "")
    # Do not use a generic `"correct" in value` test: several negative labels
    # are named "Wrong Action, corrected ...".
    return "correct action" in str(value).lower()


def event_caption(event: Mapping[str, Any]) -> str:
    attributes = event.get("attributes", {})
    verb = str(attributes.get("Verb", "")).strip()
    noun = str(attributes.get("Noun", "")).strip()
    caption = " ".join(value for value in (verb, noun) if value and value != "none")
    return caption or "hand interaction"


def output_pose_rows(
    start_seconds: float, length: int, target_fps: float
) -> np.ndarray:
    # The official loader indexes Pose_sync as int(t_start * 30) + i.
    start_row = int(float(start_seconds) * float(target_fps))
    return start_row + np.arange(int(length), dtype=np.int64)


def source_frame_indices(
    pose_rows: np.ndarray,
    source_fps: float,
    target_fps: float = TARGET_FPS,
) -> np.ndarray:
    # Nearest source-video frame to each fixed-rate Holo Pose_sync row.
    return np.rint(
        np.asarray(pose_rows, dtype=np.float64) * float(source_fps) / float(target_fps)
    ).astype(np.int64)


def mirror_conjugate_rotations(rotations: np.ndarray) -> np.ndarray:
    rotations = np.asarray(rotations, dtype=np.float32)
    if rotations.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (...,3,3) rotations, got {rotations.shape}")
    return np.einsum(
        "ij,...jk,kl->...il",
        MIRROR_X,
        rotations,
        MIRROR_X,
    ).astype(np.float32)


def _side_detection_count(frame: Mapping[str, Any], side: str) -> int:
    payload = frame.get(side)
    if not isinstance(payload, Mapping):
        return 0
    betas = np.asarray(payload.get("betas", []))
    return int(betas.shape[0]) if betas.ndim >= 1 else 0


def valid_hamer_side(
    frame: Mapping[str, Any] | None,
    side: str,
    max_beta_norm: float | None,
) -> bool:
    if not isinstance(frame, Mapping):
        return False
    payload = frame.get(side)
    if not isinstance(payload, Mapping) or _side_detection_count(frame, side) != 1:
        return False
    expected_shapes = {
        "thetas": (1, 16, 3, 3),
        "betas": (1, 10),
        "cam_t": (1, 3),
        "joints": (1, 21, 3),
        "verts": (1, 778, 3),
    }
    for key, shape in expected_shapes.items():
        value = np.asarray(payload.get(key, []))
        if value.shape != shape or not np.isfinite(value).all():
            return False
    beta = np.asarray(payload["betas"][0], dtype=np.float32)
    if max_beta_norm is not None and float(np.linalg.norm(beta)) > max_beta_norm:
        return False
    rotations = np.asarray(payload["thetas"][0], dtype=np.float32)
    determinants = np.linalg.det(rotations)
    if not np.allclose(determinants, 1.0, atol=2e-3, rtol=0.0):
        return False
    return True


def every_frame_has_valid_hand(per_side_validity: np.ndarray) -> bool:
    """Return whether every timeline frame has at least one valid hand side."""
    value = np.asarray(per_side_validity, dtype=np.bool_)
    if value.ndim != 2 or value.shape[1] != len(SIDES):
        raise ValueError(
            "Expected per-side validity with shape (frames, 2), " f"got {value.shape}"
        )
    return bool(len(value) > 0 and value.any(axis=1).all())


def _resource_record(
    dataset_root: Path,
    hamer_root: Path,
    video_name: str,
) -> dict[str, Any]:
    media = video_path(dataset_root, video_name)
    info_root = video_info_root(dataset_root, video_name)
    prediction = hamer_path(hamer_root, video_name)
    intrinsics = info_root / "Intrinsics.txt"
    poses = info_root / "Pose_sync.txt"
    video_timing = info_root / "VideoMp4Timing.txt"
    paths = {
        "video_path": media,
        "hamer_path": prediction,
        "intrinsics_path": intrinsics,
        "pose_sync_path": poses,
        "video_timing_path": video_timing,
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    record = {name: str(path.resolve()) for name, path in paths.items()}
    record["missing"] = missing
    if not missing:
        K, image_size = parse_intrinsics(intrinsics)
        record["K_fullimg"] = K.tolist()
        record["image_width"] = image_size[0]
        record["image_height"] = image_size[1]
        stat = prediction.stat()
        record["hamer_size"] = int(stat.st_size)
        record["hamer_mtime_ns"] = int(stat.st_mtime_ns)
    return record


def _eligible_candidates(
    annotations: Sequence[Mapping[str, Any]],
    sessions: set[str],
    resources: Mapping[str, Mapping[str, Any]],
    options: ManifestOptions,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    candidates: list[dict[str, Any]] = []
    counters: defaultdict[str, int] = defaultdict(int)
    for record_index, annotation in enumerate(annotations):
        video_name = str(annotation.get("video_name", ""))
        if video_name not in sessions:
            continue
        counters["split_videos_in_annotation"] += 1
        video_metadata = annotation.get("videoMetadata", {}).get("video", {})
        source_fps = float(video_metadata.get("fps", 0.0))
        if not np.isfinite(source_fps) or source_fps <= 0:
            counters["invalid_source_fps_videos"] += 1
            continue
        resource = resources[video_name]
        if resource.get("missing"):
            counters["videos_missing_resources"] += 1
        for event_index, event in enumerate(annotation.get("events", [])):
            if not is_fine_event(event):
                continue
            counters["fine_events"] += 1
            if options.correct_only and not is_correct_event(event):
                counters["incorrect_fine_events"] += 1
                continue
            start = float(event.get("start", 0.0))
            end = float(event.get("end", 0.0))
            base_length = int(max(0.0, end - start) * options.target_fps)
            if base_length < options.min_frames:
                counters["fine_events_too_short_before_hamer"] += 1
                continue
            if resource.get("missing"):
                counters["fine_events_missing_resources"] += 1
                continue
            seq_idx = len(candidates)
            candidates.append(
                {
                    "seq_idx": seq_idx,
                    "join_key": f"holoassist_{options.split}_{seq_idx}",
                    "split": options.split,
                    "video_name": video_name,
                    "source_record_index": record_index,
                    "source_event_index": event_index,
                    "event_id": event.get("id", event_index),
                    "fine_start_seconds": start,
                    "fine_end_seconds": end,
                    "source_fps": source_fps,
                    "target_fps": options.target_fps,
                    "untrimmed_pose_start_row": int(start * options.target_fps),
                    "untrimmed_length": base_length,
                    "caption": event_caption(event),
                    "verb": str(event.get("attributes", {}).get("Verb", "")),
                    "noun": str(event.get("attributes", {}).get("Noun", "")),
                    "source_hand_field": str(
                        event.get("attributes", {}).get("adverbial", "")
                    ),
                    "action_correctness": str(
                        event.get("attributes", {}).get("Action Correctness", "")
                    ),
                }
            )
    counters["eligible_before_hamer"] = len(candidates)
    return candidates, dict(counters)


def prepare_manifest(
    *,
    output_path: Path,
    options: ManifestOptions,
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    annotation_path: Path = DEFAULT_ANNOTATION_PATH,
    split_root: Path = DEFAULT_SPLIT_ROOT,
    hamer_root: Path = DEFAULT_HAMER_ROOT,
) -> dict[str, Any]:
    if options.target_fps <= 0:
        raise ValueError("target_fps must be positive")
    if not math.isclose(options.target_fps, TARGET_FPS, abs_tol=1e-8):
        raise ValueError(
            f"HoloAssist packages must use the Pose_sync rate of {TARGET_FPS:g} Hz"
        )
    if options.min_frames <= 0:
        raise ValueError("min_frames must be positive")
    if options.num_shards <= 0 or not 0 <= options.shard_id < options.num_shards:
        raise ValueError("Invalid manifest shard")
    annotations = _load_json(annotation_path)
    if not isinstance(annotations, list):
        raise TypeError(f"Expected annotation list: {annotation_path}")
    sessions = load_split_sessions(split_root, options.split)
    annotation_by_name = {
        str(value.get("video_name", "")): value for value in annotations
    }
    selected_names = sorted(sessions.intersection(annotation_by_name))
    resources = {
        name: _resource_record(dataset_root, hamer_root, name)
        for name in selected_names
    }
    candidates, counters = _eligible_candidates(
        annotations,
        sessions,
        resources,
        options,
    )
    candidates_by_video: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        candidates_by_video[candidate["video_name"]].append(candidate)
    video_names = sorted(candidates_by_video)
    shard_video_names = [
        name
        for index, name in enumerate(video_names)
        if index % options.num_shards == options.shard_id
    ]
    if options.limit_videos is not None:
        shard_video_names = shard_video_names[: options.limit_videos]

    accepted: list[dict[str, Any]] = []
    da3_by_key: dict[str, dict[str, Any]] = {}
    scan_errors: list[dict[str, str]] = []
    total_left_valid = 0
    total_right_valid = 0
    total_any_valid = 0
    total_frames = 0
    for video_number, video_name in enumerate(shard_video_names, start=1):
        prediction_path = Path(resources[video_name]["hamer_path"])
        try:
            with prediction_path.open("rb") as handle:
                predictions = pickle.load(handle)
            _, _, pose_matrices = _load_pose_sync(
                Path(resources[video_name]["pose_sync_path"])
            )
        except Exception as exc:  # noqa: BLE001 - retain per-video failure provenance.
            scan_errors.append({"video_name": video_name, "error": repr(exc)})
            continue
        camera_valid = np.asarray(
            [_valid_transform(transform) for transform in pose_matrices],
            dtype=np.bool_,
        )
        validity_cache: dict[int, tuple[bool, bool]] = {}

        def source_validity(source_frame: int) -> tuple[bool, bool]:
            cached = validity_cache.get(source_frame)
            if cached is not None:
                return cached
            frame = predictions.get(int(source_frame))
            value = (
                valid_hamer_side(frame, "left", options.max_beta_norm),
                valid_hamer_side(frame, "right", options.max_beta_norm),
            )
            validity_cache[source_frame] = value
            return value

        for candidate in candidates_by_video[video_name]:
            pose_rows = candidate["untrimmed_pose_start_row"] + np.arange(
                candidate["untrimmed_length"], dtype=np.int64
            )
            if int(pose_rows[0]) < 0 or int(pose_rows[-1]) >= len(camera_valid):
                counters["fine_events_outside_pose_sync"] = (
                    counters.get("fine_events_outside_pose_sync", 0) + 1
                )
                continue
            source_frames = source_frame_indices(
                pose_rows,
                candidate["source_fps"],
                candidate["target_fps"],
            )
            per_side = np.asarray(
                [source_validity(int(frame)) for frame in source_frames],
                dtype=np.bool_,
            )
            per_side &= camera_valid[pose_rows, None]
            any_valid = per_side.any(axis=1)
            if not bool(any_valid.any()):
                counters["fine_events_without_hamer"] = (
                    counters.get("fine_events_without_hamer", 0) + 1
                )
                continue
            valid_positions = np.flatnonzero(any_valid)
            first_position = int(valid_positions[0])
            last_position = int(valid_positions[-1])
            length = last_position - first_position + 1
            if length < options.min_frames:
                counters["fine_events_too_short_after_hamer"] = (
                    counters.get("fine_events_too_short_after_hamer", 0) + 1
                )
                continue
            trimmed_side = per_side[first_position : last_position + 1]
            trimmed_source = source_frames[first_position : last_position + 1]
            all_frames_have_any_hand = every_frame_has_valid_hand(trimmed_side)
            if options.require_any_hand_every_frame and not all_frames_have_any_hand:
                counters["fine_events_with_internal_hamer_gaps"] = (
                    counters.get("fine_events_with_internal_hamer_gaps", 0) + 1
                )
                continue
            record = dict(candidate)
            record.update(
                {
                    "pose_start_row": int(pose_rows[first_position]),
                    "length": int(length),
                    "trimmed_prefix_frames": first_position,
                    "trimmed_suffix_frames": int(
                        candidate["untrimmed_length"] - last_position - 1
                    ),
                    "first_source_frame": int(trimmed_source[0]),
                    "last_source_frame": int(trimmed_source[-1]),
                    "left_valid_frames": int(trimmed_side[:, 0].sum()),
                    "right_valid_frames": int(trimmed_side[:, 1].sum()),
                    "any_valid_frames": int(trimmed_side.any(axis=1).sum()),
                    "both_valid_frames": int(trimmed_side.all(axis=1).sum()),
                    "all_frames_have_any_hand": all_frames_have_any_hand,
                    "camera_valid_frames": int(
                        camera_valid[
                            pose_rows[first_position : last_position + 1]
                        ].sum()
                    ),
                    "unique_source_frames": int(np.unique(trimmed_source).size),
                }
            )
            depth_rel_path = (
                Path(options.split)
                / _safe_name(video_name)
                / f"{int(trimmed_source[0]):06d}.npy"
            )
            record["depth_rel_path"] = depth_rel_path.as_posix()
            record["rgb_uri"] = (
                f"{resources[video_name]['video_path']}"
                f"#frame={int(trimmed_source[0]):06d}"
            )
            accepted.append(record)
            total_frames += length
            total_left_valid += record["left_valid_frames"]
            total_right_valid += record["right_valid_frames"]
            total_any_valid += record["any_valid_frames"]
            key = record["depth_rel_path"]
            if key not in da3_by_key:
                da3_by_key[key] = {
                    "rgb_uri": record["rgb_uri"],
                    "video_path": resources[video_name]["video_path"],
                    "video_name": video_name,
                    "source_frame_index": int(trimmed_source[0]),
                    "rel_path": key,
                    "cam_in": resources[video_name]["K_fullimg"],
                    "image_width": resources[video_name]["image_width"],
                    "image_height": resources[video_name]["image_height"],
                    "join_keys": [],
                }
            da3_by_key[key]["join_keys"].append(record["join_key"])
        del predictions
        gc.collect()
        print(
            f"[manifest {options.split} shard {options.shard_id}/{options.num_shards}] "
            f"videos={video_number}/{len(shard_video_names)} clips={len(accepted)}",
            flush=True,
        )

    accepted.sort(key=lambda value: int(value["seq_idx"]))
    da3_files = [da3_by_key[key] for key in sorted(da3_by_key)]
    summary = {
        **counters,
        "selected_videos_this_shard": len(shard_video_names),
        "accepted_clips_this_shard": len(accepted),
        "packed_frames_this_shard": total_frames,
        "left_valid_frames_this_shard": total_left_valid,
        "right_valid_frames_this_shard": total_right_valid,
        "any_valid_frames_this_shard": total_any_valid,
        "unique_da3_frames_this_shard": len(da3_files),
        "scan_error_videos": len(scan_errors),
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "stage": "fine_clip_manifest",
        "split": options.split,
        "target_fps": options.target_fps,
        "min_frames": options.min_frames,
        "correct_only": options.correct_only,
        "max_beta_norm": options.max_beta_norm,
        "require_any_hand_every_frame": options.require_any_hand_every_frame,
        "num_shards": options.num_shards,
        "shard_id": options.shard_id,
        "dataset_root": str(dataset_root.resolve()),
        "annotation_path": str(annotation_path.resolve()),
        "split_root": str(split_root.resolve()),
        "hamer_root": str(hamer_root.resolve()),
        "left_rotation_conversion": "all16_MRM_M_diag_minus1_1_1",
        "left_beta_conversion": "none_original_hamer_beta",
        "side_order": list(SIDES),
        "summary": summary,
        "scan_errors": scan_errors,
        "video_sources": {
            name: resources[name] for name in shard_video_names if name in resources
        },
        "records": accepted,
        "da3_files": da3_files,
    }
    _atomic_write_json(output_path, payload)
    return payload


def _parse_video_frame_uri(uri: str) -> tuple[Path, int]:
    marker = "#frame="
    if marker not in uri:
        raise ValueError(f"Not a video-frame URI: {uri}")
    path_value, frame_value = uri.rsplit(marker, 1)
    return Path(path_value), int(frame_value)


def _load_pose_sync(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            value = np.fromstring(line.strip(), sep="\t", dtype=np.float64)
            if value.size < 18:
                raise HoloAssistError(
                    f"{path}:{line_number}: expected at least 18 values, got {value.size}"
                )
            rows.append(value[:18])
    if not rows:
        raise HoloAssistError(f"Empty Pose_sync: {path}")
    array = np.stack(rows)
    return (
        array[:, 0].astype(np.float64),
        array[:, 1].astype(np.float64),
        array[:, 2:18].reshape(-1, 4, 4).astype(np.float32),
    )


def _valid_transform(transform: np.ndarray) -> bool:
    return bool(
        transform.shape == (4, 4)
        and np.isfinite(transform).all()
        and np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-4)
        and abs(float(np.linalg.det(transform[:3, :3])) - 1.0) < 2e-2
    )


def _fill_invalid_transforms(
    transforms: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    result = np.asarray(transforms, dtype=np.float32).copy()
    valid_indices = np.flatnonzero(valid)
    if not valid_indices.size:
        raise HoloAssistError("No valid camera transform in clip")
    for index in np.flatnonzero(~valid):
        nearest = int(valid_indices[np.argmin(np.abs(valid_indices - index))])
        result[index] = result[nearest]
    return result


def _camera_trajectory(
    pose_matrices: np.ndarray,
    pose_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if int(pose_rows.min()) < 0 or int(pose_rows.max()) >= len(pose_matrices):
        raise HoloAssistError(
            f"Pose_sync rows out of range: [{pose_rows.min()}, {pose_rows.max()}] "
            f"for length {len(pose_matrices)}"
        )
    world_from_camera_holo = pose_matrices[pose_rows]
    valid = np.asarray(
        [_valid_transform(transform) for transform in world_from_camera_holo],
        dtype=np.bool_,
    )
    filled = _fill_invalid_transforms(world_from_camera_holo, valid)
    camera_from_world_holo = np.linalg.inv(filled)
    T_w2c_raw = np.einsum("ij,fjk->fik", HOLO_TO_OPENCV, camera_from_world_holo).astype(
        np.float32
    )
    import torch

    from dataset.utils import normalize_T_w2c

    T_w2c = (
        normalize_T_w2c(torch.from_numpy(T_w2c_raw).float())
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    return T_w2c_raw, T_w2c, valid


def _canonical_joints(joints: Any, verts: Any) -> Any:
    result = joints.clone()
    result[:, list(TIP_JOINT_IDS)] = verts[:, list(TIP_VERTEX_IDS)]
    return result


def _prepare_video_hamer(
    predictions: Mapping[int, Mapping[str, Any]],
    needed_source_frames: Iterable[int],
    *,
    mano_layers: Mapping[str, Any],
    max_beta_norm: float | None,
    batch_size: int = 512,
) -> dict[tuple[int, str], dict[str, np.ndarray]]:
    import torch
    from pytorch3d.transforms import matrix_to_axis_angle

    result: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    source_frames = sorted({int(value) for value in needed_source_frames})
    for side in SIDES:
        valid_frames = [
            frame
            for frame in source_frames
            if valid_hamer_side(predictions.get(frame), side, max_beta_norm)
        ]
        for chunk_start in range(0, len(valid_frames), batch_size):
            chunk_frames = valid_frames[chunk_start : chunk_start + batch_size]
            rotations_np = np.stack(
                [predictions[frame][side]["thetas"][0] for frame in chunk_frames]
            ).astype(np.float32)
            if side == "left":
                rotations_np = mirror_conjugate_rotations(rotations_np)
            betas_np = np.stack(
                [predictions[frame][side]["betas"][0] for frame in chunk_frames]
            ).astype(np.float32)
            cam_t_np = np.stack(
                [predictions[frame][side]["cam_t"][0] for frame in chunk_frames]
            ).astype(np.float32)
            target_wrist_np = np.stack(
                [predictions[frame][side]["joints"][0, 0] for frame in chunk_frames]
            ).astype(np.float32)
            rotations = torch.from_numpy(rotations_np).float()
            full_pose = matrix_to_axis_angle(rotations).reshape(-1, 48)
            betas = torch.from_numpy(betas_np).float()
            with torch.no_grad():
                output = mano_layers[side](full_pose, betas)
                joints_local = _canonical_joints(output.joints, output.verts)
            target_wrist = torch.from_numpy(target_wrist_np).float()
            wrist_delta = target_wrist - joints_local[:, 0]
            transl_c = torch.from_numpy(cam_t_np).float() + wrist_delta
            joints_c = joints_local + transl_c[:, None]
            pose_np = full_pose.cpu().numpy().reshape(-1, 16, 3)
            for local_index, frame in enumerate(chunk_frames):
                result[(frame, side)] = {
                    "global_orient_c": pose_np[local_index, 0].astype(np.float32),
                    "pose": pose_np[local_index, 1:].reshape(45).astype(np.float32),
                    "shape": betas_np[local_index],
                    "transl_c": transl_c[local_index].cpu().numpy().astype(np.float32),
                    "joints_c": joints_c[local_index].cpu().numpy().astype(np.float32),
                    "wrist_delta": wrist_delta[local_index]
                    .cpu()
                    .numpy()
                    .astype(np.float32),
                }
    return result


def _project_points(points: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float32)
    z = points[..., 2]
    valid = np.isfinite(points).all(axis=-1) & (z > 1e-5)
    projected = np.zeros(points.shape[:-1] + (2,), dtype=np.float32)
    homogeneous = np.einsum("ij,...j->...i", K, points)
    projected[..., 0] = homogeneous[..., 0] / np.clip(homogeneous[..., 2], 1e-6, None)
    projected[..., 1] = homogeneous[..., 1] / np.clip(homogeneous[..., 2], 1e-6, None)
    projected[~valid] = 0.0
    return projected, valid


def _square_bbox(points: np.ndarray) -> np.ndarray:
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = (minimum + maximum) * 0.5
    size = float(np.max(maximum - minimum))
    return np.asarray([center[0], center[1], size], dtype=np.float32)


def _depth_to_xyz(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    height, width = depth.shape
    ys, xs = np.indices((height, width), dtype=np.float32)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    xyz = np.zeros((height, width, 3), dtype=np.float32)
    xyz[..., 2] = depth
    xyz[..., 0] = (xs - cx) * depth / fx
    xyz[..., 1] = (ys - cy) * depth / fy
    valid = np.isfinite(depth) & (depth > 0)
    xyz[~valid] = 0.0
    return xyz


def _scale_intrinsics(
    K: np.ndarray,
    rgb_size: tuple[int, int],
    depth_shape: tuple[int, int],
) -> np.ndarray:
    rgb_width, rgb_height = rgb_size
    depth_height, depth_width = depth_shape
    result = np.asarray(K, dtype=np.float32).copy()
    result[0, :] *= depth_width / float(rgb_width)
    result[1, :] *= depth_height / float(rgb_height)
    return result


def _decode_video_frame_rgb(video: Path, frame_index: int) -> np.ndarray:
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise HoloAssistError(f"Cannot open video: {video}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, image_bgr = capture.read()
        if not ok or image_bgr is None:
            raise HoloAssistError(f"Cannot decode {video} frame {frame_index}")
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _align_da3_scene(
    depth_path: Path,
    *,
    K_fullimg: np.ndarray,
    image_size: tuple[int, int],
    first_joints: np.ndarray,
    first_joint_valid: np.ndarray,
    min_valid_joints: int,
    outlier_threshold: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from dataset.align_utils import align_depth_to_joints

    depth = np.load(depth_path, allow_pickle=False).astype(np.float32, copy=False)
    if depth.ndim != 2 or not np.isfinite(depth).all() or not (depth > 0).any():
        raise HoloAssistError(
            f"Invalid DA3 depth: {depth_path} {depth.shape}/{depth.dtype}"
        )
    K_depth = _scale_intrinsics(K_fullimg, image_size, depth.shape)
    valid_joints = first_joints[first_joint_valid]
    if len(valid_joints) < min_valid_joints:
        raise HoloAssistError(
            f"Only {len(valid_joints)} first-frame joints for DA3 alignment"
        )
    aligned = align_depth_to_joints(
        metric_depth=depth,
        joints_3d_c=valid_joints,
        K=K_depth,
        H=depth.shape[0],
        W=depth.shape[1],
        min_valid_joints=min_valid_joints,
        outlier_threshold=outlier_threshold,
        use_robust_estimation=True,
    )
    if not bool(aligned.get("success", False)):
        raise HoloAssistError(f"DA3 alignment failed: {aligned.get('error')}")
    aligned_depth = np.asarray(aligned["aligned_depth"], dtype=np.float32)
    xyzmap = _depth_to_xyz(aligned_depth, K_depth)
    info = {
        "schema_version": "holoassist_da3_joint_scale_v1",
        "depth_path": str(depth_path.resolve()),
        "depth_sha256": _array_sha256(depth),
        "alignment_scale": float(aligned["scale"]),
        "num_valid_joints": int(aligned.get("num_valid_joints", len(valid_joints))),
        "mean_error_mm": float(aligned.get("mean_error_mm", np.nan)),
        "median_error_mm": float(aligned.get("median_error_mm", np.nan)),
    }
    return xyzmap, K_depth, info


def _build_clip_arrays(
    record: Mapping[str, Any],
    *,
    prepared_hamer: Mapping[tuple[int, str], Mapping[str, np.ndarray]],
    mano_layers: Mapping[str, Any],
    K: np.ndarray,
    pose_times: np.ndarray,
    pose_timestamps: np.ndarray,
    pose_matrices: np.ndarray,
) -> dict[str, Any]:
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

    from dataset.utils import compute_cam_angvel, compute_cam_tvel, get_R_c2gv

    length = int(record["length"])
    pose_rows = int(record["pose_start_row"]) + np.arange(length, dtype=np.int64)
    source_frames = source_frame_indices(
        pose_rows,
        float(record["source_fps"]),
        float(record["target_fps"]),
    )
    T_w2c_raw, T_w2c, camera_pose_valid = _camera_trajectory(pose_matrices, pose_rows)
    T_c2w_raw = np.linalg.inv(T_w2c_raw).astype(np.float32)

    pose = np.zeros((length, 2, 45), dtype=np.float32)
    shape = np.zeros((length, 2, 10), dtype=np.float32)
    global_orient_c = np.zeros((length, 2, 3), dtype=np.float32)
    transl_c = np.zeros((length, 2, 3), dtype=np.float32)
    global_orient_w = np.zeros((length, 2, 3), dtype=np.float32)
    transl_w = np.zeros((length, 2, 3), dtype=np.float32)
    joints_c = np.zeros((length, 2, 21, 3), dtype=np.float32)
    joints_w = np.zeros_like(joints_c)
    hand_valid = np.zeros((length, 2), dtype=np.bool_)
    wrist_delta = np.zeros((length, 2, 3), dtype=np.float32)

    for frame_index, source_frame in enumerate(source_frames.tolist()):
        for side, side_index in SIDE_TO_INDEX.items():
            item = prepared_hamer.get((int(source_frame), side))
            if item is None or not camera_pose_valid[frame_index]:
                continue
            pose[frame_index, side_index] = item["pose"]
            shape[frame_index, side_index] = item["shape"]
            global_orient_c[frame_index, side_index] = item["global_orient_c"]
            transl_c[frame_index, side_index] = item["transl_c"]
            joints_c[frame_index, side_index] = item["joints_c"]
            wrist_delta[frame_index, side_index] = item["wrist_delta"]
            hand_valid[frame_index, side_index] = True

    valid_frame_indices, valid_side_indices = np.nonzero(hand_valid)
    if len(valid_frame_indices):
        go_c = torch.from_numpy(
            global_orient_c[valid_frame_indices, valid_side_indices]
        ).float()
        R_go_c = axis_angle_to_matrix(go_c).cpu().numpy()
        R_c2w = T_c2w_raw[valid_frame_indices, :3, :3]
        R_go_w = np.einsum("nij,njk->nik", R_c2w, R_go_c)
        global_orient_w[valid_frame_indices, valid_side_indices] = (
            matrix_to_axis_angle(torch.from_numpy(R_go_w).float()).cpu().numpy()
        )
        joints_w[valid_frame_indices, valid_side_indices] = (
            np.einsum(
                "nij,nkj->nki",
                R_c2w,
                joints_c[valid_frame_indices, valid_side_indices],
            )
            + T_c2w_raw[valid_frame_indices, None, :3, 3]
        )

    # ManoLayer translation is an additive offset after its internally
    # root-centred global rotation; transforming transl_c as an ordinary point
    # does not preserve the decoded hand.  Compose the world orientation, decode
    # it, then choose the unique additive translation that aligns the wrist.
    # This is deterministic parameter conversion, not an optimization/refit.
    for side, side_index in SIDE_TO_INDEX.items():
        frame_indices = np.flatnonzero(hand_valid[:, side_index])
        if not len(frame_indices):
            continue
        full_pose_w = torch.from_numpy(
            np.concatenate(
                [
                    global_orient_w[frame_indices, side_index],
                    pose[frame_indices, side_index],
                ],
                axis=-1,
            )
        ).float()
        betas_w = torch.from_numpy(shape[frame_indices, side_index]).float()
        with torch.no_grad():
            world_output = mano_layers[side](full_pose_w, betas_w)
            joints_local_w = _canonical_joints(
                world_output.joints,
                world_output.verts,
            )
        target_joints_w = torch.from_numpy(joints_w[frame_indices, side_index]).float()
        translation = target_joints_w[:, 0] - joints_local_w[:, 0]
        decoded_joints_w = joints_local_w + translation[:, None]
        decode_error = float(
            torch.linalg.vector_norm(
                decoded_joints_w - target_joints_w,
                dim=-1,
            )
            .max()
            .item()
        )
        if decode_error > 5e-5:
            raise HoloAssistError(
                f"{record['join_key']}: {side} world MANO decode error "
                f"{decode_error:.8f} m"
            )
        transl_w[frame_indices, side_index] = (
            translation.cpu().numpy().astype(np.float32)
        )

    kp2d, depth_valid = _project_points(joints_c, K)
    # MANO supervision is hand-level in the rest of the training schema. If
    # one joint falls behind the camera, mask the whole reconstructed hand.
    hand_valid &= depth_valid.all(axis=-1)
    joint_valid = np.broadcast_to(hand_valid[..., None], depth_valid.shape).copy()
    bbox_tight = np.zeros((length, 2, 3), dtype=np.float32)
    bbox_model = np.zeros_like(bbox_tight)
    bbox_valid = np.zeros((length, 2), dtype=np.bool_)
    for frame_index in range(length):
        for side_index in range(2):
            if not hand_valid[frame_index, side_index]:
                continue
            valid_points = kp2d[frame_index, side_index][
                joint_valid[frame_index, side_index]
            ]
            if len(valid_points) < 3:
                continue
            tight = _square_bbox(valid_points)
            if not np.isfinite(tight).all() or tight[2] <= 1.0:
                continue
            bbox_tight[frame_index, side_index] = tight
            bbox_model[frame_index, side_index] = tight
            bbox_model[frame_index, side_index, 2] *= BBOX_EXPANSION
            bbox_valid[frame_index, side_index] = True

    T_w2c_t = torch.from_numpy(T_w2c).float()
    cam_angvel = compute_cam_angvel(T_w2c_t[:, :3, :3]).cpu().numpy()
    cam_tvel = compute_cam_tvel(T_w2c_t[:, :3, 3]).cpu().numpy()
    motion_valid = np.zeros(length, dtype=np.bool_)
    if length > 1:
        motion_valid[:-1] = camera_pose_valid[:-1] & camera_pose_valid[1:]
        motion_valid[-1] = motion_valid[-2]
    cam_angvel[~motion_valid] = np.asarray(
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32
    )
    cam_tvel[~motion_valid] = 0.0
    gravity_vec = np.asarray([0.0, -1.0, 0.0], dtype=np.float32)
    R_c2gv = (
        get_R_c2gv(
            torch.from_numpy(T_w2c_raw[:, :3, :3]).float(),
            axis_gravity_in_w=torch.from_numpy(gravity_vec).float(),
        )
        .cpu()
        .numpy()
    )
    return {
        "length": length,
        "pose_rows": pose_rows,
        "source_frames": source_frames,
        "pose_times": pose_times[pose_rows],
        "pose_timestamps": pose_timestamps[pose_rows],
        "mano_params_c": {
            "pose": pose,
            "shape": shape,
            "global_orient": global_orient_c,
            "transl": transl_c,
        },
        "mano_params_w": {
            "pose": pose.copy(),
            "shape": shape.copy(),
            "global_orient": global_orient_w,
            "transl": transl_w,
        },
        "joints_3d_c": joints_c,
        "joints_3d_w": joints_w,
        "kp2d": kp2d,
        "bbx_tight_xys": bbox_tight,
        "bbx_xys": bbox_model,
        "T_w2c_raw": T_w2c_raw,
        "T_w2c": T_w2c,
        "R_c2gv": R_c2gv,
        "gravity_vec": gravity_vec,
        "cam_angvel": cam_angvel.astype(np.float32),
        "cam_tvel": cam_tvel.astype(np.float32),
        "hand_valid_mask": hand_valid,
        "joint_valid_mask": joint_valid,
        "has_bbx_mask": bbox_valid,
        "has_img_mask": np.ones(length, dtype=np.bool_),
        "camera_pose_valid": camera_pose_valid,
        "has_cam_mask": motion_valid,
        "wrist_translation_correction": wrist_delta,
    }


def _dataset_kwargs(value: np.ndarray) -> dict[str, Any]:
    if value.ndim == 0 or value.size == 0:
        return {}
    return {"compression": "gzip", "compression_opts": 4, "shuffle": True}


def _write_array(
    parent: h5py.Group,
    name: str,
    value: Any,
    dtype: Any | None = None,
) -> None:
    array = np.asarray(value, dtype=dtype)
    parent.create_dataset(name, data=array, dtype=dtype, **_dataset_kwargs(array))


def _write_strings(parent: h5py.Group, name: str, values: Sequence[str]) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    parent.create_dataset(
        name,
        data=np.asarray(list(values), dtype=object),
        dtype=dtype,
        compression="gzip" if values else None,
        compression_opts=4 if values else None,
    )


def _write_scalar_mask(group: h5py.Group, name: str, value: bool) -> None:
    group.attrs[name] = bool(value)
    group.create_dataset(name, data=np.bool_(value))


def write_package(
    output_path: Path,
    *,
    record: Mapping[str, Any],
    arrays: Mapping[str, Any],
    K_fullimg: np.ndarray,
    image_size: tuple[int, int],
    first_img: np.ndarray,
    xyzmap: np.ndarray,
    K_depth: np.ndarray,
    alignment_info: Mapping[str, Any],
    image_paths: Sequence[str],
    source_paths: Mapping[str, Any],
    max_beta_norm: float | None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    length = int(arrays["length"])
    first_img = np.asarray(first_img, dtype=np.uint8)
    try:
        with h5py.File(temporary, "w") as output:
            output.attrs.update(
                {
                    "length": length,
                    "join_key": str(record["join_key"]),
                    "seq_idx": int(record["seq_idx"]),
                    "sequence_id": str(record["join_key"]),
                    "dataset_id": DATASET_ID,
                    "split": str(record["split"]),
                    "dataset_schema_version": SCHEMA_VERSION,
                    "genhand_layout_version": LAYOUT_VERSION,
                    "caption": str(record["caption"]),
                    "has_text": True,
                    "contains_f_imgseq": False,
                    "contains_imgseq": False,
                    "contains_first_img": True,
                    "contains_xyzmap": True,
                    "image_path_format": "video_frame_uri",
                    "image_width": int(image_size[0]),
                    "image_height": int(image_size[1]),
                    "source_fps": float(record["source_fps"]),
                    "fps": float(record["target_fps"]),
                    "left_rotation_conversion": "all16_MRM_M_diag_minus1_1_1",
                    "left_beta_conversion": "none_original_hamer_beta",
                    "left_mano_decoder": "legacy_MANO_LEFT",
                    "hamer_model_handedness": "right_only",
                    "all_frames_have_any_hamer": bool(
                        record.get(
                            "all_frames_have_any_hand",
                            int(record.get("any_valid_frames", -1)) == length,
                        )
                    ),
                    "mano_world_translation_conversion": (
                        "decode_composed_world_orientation_then_wrist_align_v1"
                    ),
                    "hamer_beta_norm_max": (
                        "none" if max_beta_norm is None else float(max_beta_norm)
                    ),
                    "hand_order": json.dumps(list(SIDES)),
                    "bbox_coordinate_space": "full_image_pixels",
                    "bbox_source": "projected_legacy_mano21_from_hamer_pseudogt",
                    "bbox_tight_expansion": 1.0,
                    "bbox_model_expansion": BBOX_EXPANSION,
                    "first_frame_idx": int(record["first_source_frame"]),
                    "first_frame_adjusted": bool(record["trimmed_prefix_frames"]),
                    "first_img_color_space": "RGB",
                    "first_img_sha256": _array_sha256(first_img),
                    "world_frame": "holoassist_slam_world",
                    "world_frame_is_physical": True,
                    "temporal_global_supervision": True,
                    "camera_motion_conditioning": True,
                    "complete": False,
                }
            )
            for name in (
                "joints_3d_c",
                "joints_3d_w",
                "kp2d",
                "bbx_tight_xys",
                "bbx_xys",
                "T_w2c_raw",
                "T_w2c",
                "R_c2gv",
                "gravity_vec",
                "cam_angvel",
                "cam_tvel",
            ):
                _write_array(output, name, arrays[name])
            _write_array(output, "K_fullimg", K_fullimg)
            _write_array(output, "K_depth", K_depth)
            _write_array(output, "first_img", first_img, np.uint8)
            _write_array(output, "xyzmap", xyzmap, np.float32)
            _write_strings(output, "image_paths", image_paths)

            for group_name in ("mano_params_c", "mano_params_w"):
                group = output.create_group(group_name)
                for key in ("pose", "shape", "global_orient", "transl"):
                    _write_array(group, key, arrays[group_name][key], np.float32)

            mask = output.create_group("mask")
            _write_scalar_mask(mask, "valid", True)
            _write_scalar_mask(mask, "has_text", True)
            _write_scalar_mask(mask, "has_mano", True)
            _write_scalar_mask(mask, "has_joint3d", True)
            _write_scalar_mask(mask, "has_2d", True)
            _write_scalar_mask(mask, "has_cam", True)
            _write_scalar_mask(mask, "spv_incam_only", False)
            _write_array(mask, "hand_valid_mask", arrays["hand_valid_mask"], np.bool_)
            _write_array(mask, "joint_valid_mask", arrays["joint_valid_mask"], np.bool_)
            _write_array(mask, "has_bbx_mask", arrays["has_bbx_mask"], np.bool_)
            _write_array(mask, "has_img_mask", arrays["has_img_mask"], np.bool_)

            condition = output.create_group("condition_mask")
            _write_array(
                condition,
                "has_2d_mask",
                np.asarray(arrays["has_bbx_mask"]).any(axis=1),
                np.bool_,
            )
            _write_array(condition, "has_cam_mask", arrays["has_cam_mask"], np.bool_)
            _write_array(
                condition,
                "has_scene_mask",
                np.ones(length, dtype=np.bool_),
                np.bool_,
            )

            meta = output.create_group("meta")
            meta.attrs.update(
                {
                    "dataset_id": DATASET_ID,
                    "seq_idx": int(record["seq_idx"]),
                    "sequence_id": str(record["join_key"]),
                    "video_name": str(record["video_name"]),
                    "split": str(record["split"]),
                    "is_ego": True,
                    "handside": "both",
                    "length": length,
                    "event_id": str(record["event_id"]),
                    "source_event_index": int(record["source_event_index"]),
                    "fine_start_seconds": float(record["fine_start_seconds"]),
                    "fine_end_seconds": float(record["fine_end_seconds"]),
                    "verb": str(record["verb"]),
                    "noun": str(record["noun"]),
                    "source_hand_field": str(record["source_hand_field"]),
                    "source_hand_field_used_for_validity": False,
                    "action_correctness": str(record["action_correctness"]),
                    "source_hamer_path": str(source_paths["hamer_path"]),
                    "source_video_path": str(source_paths["video_path"]),
                    "source_pose_sync_path": str(source_paths["pose_sync_path"]),
                    "source_intrinsics_path": str(source_paths["intrinsics_path"]),
                    "source_video_timing_path": str(source_paths["video_timing_path"]),
                    "depth_path": str(alignment_info["depth_path"]),
                }
            )
            _write_array(meta, "pose_sync_rows", arrays["pose_rows"], np.int64)
            _write_array(
                meta, "source_frame_indices", arrays["source_frames"], np.int64
            )
            _write_array(meta, "pose_times", arrays["pose_times"], np.float64)
            _write_array(meta, "pose_timestamps", arrays["pose_timestamps"], np.float64)
            _write_array(
                meta, "camera_pose_valid", arrays["camera_pose_valid"], np.bool_
            )
            _write_array(
                meta,
                "wrist_translation_correction",
                arrays["wrist_translation_correction"],
                np.float32,
            )

            alignment = output.create_group("depth_alignment_info")
            for key, value in alignment_info.items():
                alignment.attrs[key] = value

            _write_strings(output, "text_options", [str(record["caption"])])
            _write_strings(output, "text_option_coord_state", ["without_coord"])
            _write_array(output, "text_option_group_id", np.zeros(1, dtype=np.int64))
            output.attrs["complete"] = True
            output.flush()
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


_VALIDATION_UNSET = object()


def validate_package(
    path: Path,
    expected_record: Mapping[str, Any] | None = None,
    expected_max_beta_norm: float | None | object = _VALIDATION_UNSET,
) -> dict[str, Any]:
    with h5py.File(path, "r") as h5_file:
        length = int(h5_file.attrs["length"])
        if h5_file.attrs.get("dataset_id") != DATASET_ID:
            raise HoloAssistError(f"{path}: wrong dataset_id")
        if h5_file.attrs.get("dataset_schema_version") != SCHEMA_VERSION:
            raise HoloAssistError(f"{path}: wrong schema")
        if not bool(h5_file.attrs.get("complete", False)):
            raise HoloAssistError(f"{path}: incomplete package")
        if not bool(h5_file.attrs.get("contains_xyzmap", False)):
            raise HoloAssistError(f"{path}: scene is disabled")
        if (
            h5_file.attrs.get("left_rotation_conversion")
            != "all16_MRM_M_diag_minus1_1_1"
        ):
            raise HoloAssistError(f"{path}: missing MRM provenance")
        if h5_file.attrs.get("left_beta_conversion") != "none_original_hamer_beta":
            raise HoloAssistError(f"{path}: beta is not original HaMeR beta")
        if (
            h5_file.attrs.get("mano_world_translation_conversion")
            != "decode_composed_world_orientation_then_wrist_align_v1"
        ):
            raise HoloAssistError(
                f"{path}: stale or missing world MANO translation conversion"
            )
        if expected_max_beta_norm is not _VALIDATION_UNSET:
            stored_beta_norm = h5_file.attrs.get("hamer_beta_norm_max")
            if expected_max_beta_norm is None:
                beta_norm_matches = str(stored_beta_norm) == "none"
            else:
                try:
                    beta_norm_matches = math.isclose(
                        float(stored_beta_norm),
                        float(expected_max_beta_norm),
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                except (TypeError, ValueError):
                    beta_norm_matches = False
            if not beta_norm_matches:
                raise HoloAssistError(
                    f"{path}: hamer_beta_norm_max={stored_beta_norm!r}, "
                    f"expected {expected_max_beta_norm!r}"
                )
        if expected_record is not None:
            if int(expected_record["length"]) != length:
                raise HoloAssistError(f"{path}: manifest length mismatch")
            if str(expected_record["join_key"]) != str(h5_file.attrs["join_key"]):
                raise HoloAssistError(f"{path}: manifest join_key mismatch")
            expected_strict_hamer = bool(
                expected_record.get(
                    "all_frames_have_any_hand",
                    int(expected_record.get("any_valid_frames", -1)) == length,
                )
            )
            if expected_strict_hamer and not bool(
                h5_file.attrs.get("all_frames_have_any_hamer", False)
            ):
                raise HoloAssistError(
                    f"{path}: missing strict per-frame HaMeR provenance"
                )
        required_shapes = {
            "mano_params_c/pose": (length, 2, 45),
            "mano_params_c/shape": (length, 2, 10),
            "mano_params_c/global_orient": (length, 2, 3),
            "mano_params_c/transl": (length, 2, 3),
            "mano_params_w/pose": (length, 2, 45),
            "mano_params_w/shape": (length, 2, 10),
            "mano_params_w/global_orient": (length, 2, 3),
            "mano_params_w/transl": (length, 2, 3),
            "joints_3d_c": (length, 2, 21, 3),
            "joints_3d_w": (length, 2, 21, 3),
            "kp2d": (length, 2, 21, 2),
            "bbx_xys": (length, 2, 3),
            "T_w2c_raw": (length, 4, 4),
            "T_w2c": (length, 4, 4),
            "cam_angvel": (length, 6),
            "cam_tvel": (length, 3),
            "image_paths": (length,),
            "mask/hand_valid_mask": (length, 2),
            "mask/joint_valid_mask": (length, 2, 21),
            "mask/has_bbx_mask": (length, 2),
            "mask/has_img_mask": (length,),
            "condition_mask/has_scene_mask": (length,),
        }
        for key, shape in required_shapes.items():
            if key not in h5_file or tuple(h5_file[key].shape) != shape:
                actual = tuple(h5_file[key].shape) if key in h5_file else None
                raise HoloAssistError(f"{path}: {key}={actual}, expected {shape}")
        if not np.asarray(h5_file["condition_mask/has_scene_mask"], dtype=bool).all():
            raise HoloAssistError(f"{path}: has_scene_mask is not all true")
        xyzmap = np.asarray(h5_file["xyzmap"], dtype=np.float32)
        if xyzmap.ndim != 3 or xyzmap.shape[-1] != 3 or not np.isfinite(xyzmap).all():
            raise HoloAssistError(f"{path}: invalid xyzmap")
        if not (xyzmap[..., 2] > 0).any():
            raise HoloAssistError(f"{path}: empty xyzmap")
        hand_valid = np.asarray(h5_file["mask/hand_valid_mask"], dtype=bool)
        joint_valid = np.asarray(h5_file["mask/joint_valid_mask"], dtype=bool)
        if (
            bool(h5_file.attrs.get("all_frames_have_any_hamer", False))
            and not hand_valid.any(axis=1).all()
        ):
            raise HoloAssistError(
                f"{path}: strict HaMeR coverage provenance contradicts hand masks"
            )
        if not np.array_equal(joint_valid.all(axis=-1), hand_valid):
            raise HoloAssistError(f"{path}: joint/hand validity mismatch")
        T_raw = np.asarray(h5_file["T_w2c_raw"], dtype=np.float32)
        joints_w = np.asarray(h5_file["joints_3d_w"], dtype=np.float32)
        joints_c = np.asarray(h5_file["joints_3d_c"], dtype=np.float32)
        transformed = (
            np.einsum("fij,fhkj->fhki", T_raw[:, :3, :3], joints_w)
            + T_raw[:, None, None, :3, 3]
        )
        transform_error = (
            float(np.max(np.abs(transformed - joints_c)[joint_valid]))
            if joint_valid.any()
            else 0.0
        )
        if transform_error > 3e-4:
            raise HoloAssistError(f"{path}: world-camera error={transform_error}")
        K = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
        projected, depth_valid = _project_points(joints_c, K)
        projection_mask = joint_valid & depth_valid
        if projection_mask.any():
            stored_kp2d = np.asarray(h5_file["kp2d"], dtype=np.float32)
            projection_error = float(
                np.max(np.abs(projected - stored_kp2d)[projection_mask])
            )
        else:
            projection_error = 0.0
        if projection_error > 2e-3:
            raise HoloAssistError(f"{path}: projection error={projection_error}")
        normalized_first_error = float(
            np.max(np.abs(np.asarray(h5_file["T_w2c"])[0] - np.eye(4)))
        )
        if normalized_first_error > 3e-4:
            raise HoloAssistError(f"{path}: first normalized camera is not identity")
        return {
            "length": length,
            "left_valid_frames": int(hand_valid[:, 0].sum()),
            "right_valid_frames": int(hand_valid[:, 1].sum()),
            "world_camera_max_error": transform_error,
            "projection_max_error": projection_error,
            "scene_positive_pixels": int((xyzmap[..., 2] > 0).sum()),
        }


def build_packages(
    *,
    manifest_path: Path,
    da3_root: Path,
    output_root: Path,
    options: BuildOptions,
    mano_root: Path = DEFAULT_MANO_ROOT,
) -> dict[str, Any]:
    if options.num_shards <= 0 or not 0 <= options.shard_id < options.num_shards:
        raise ValueError("Invalid build shard")
    manifest = _load_json(manifest_path)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise HoloAssistError(f"Unsupported manifest: {manifest_path}")
    manifest_beta_norm = manifest.get("max_beta_norm")
    if manifest_beta_norm is None:
        beta_norm_matches = options.max_beta_norm is None
    else:
        beta_norm_matches = options.max_beta_norm is not None and math.isclose(
            float(manifest_beta_norm),
            float(options.max_beta_norm),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    if not beta_norm_matches:
        raise HoloAssistError(
            "Build max_beta_norm must match the manifest: "
            f"manifest={manifest_beta_norm!r}, build={options.max_beta_norm!r}"
        )
    all_records = sorted(
        manifest.get("records", []), key=lambda value: int(value["seq_idx"])
    )
    if bool(manifest.get("require_any_hand_every_frame", False)):
        non_strict_records = [
            str(record.get("join_key", record.get("seq_idx")))
            for record in all_records
            if int(record.get("any_valid_frames", -1)) != int(record["length"])
        ]
        if non_strict_records:
            raise HoloAssistError(
                "Strict manifest contains clips without per-frame HaMeR: "
                f"{non_strict_records[:10]}"
            )
    video_names = sorted({str(record["video_name"]) for record in all_records})
    owned_videos = {
        video_name
        for index, video_name in enumerate(video_names)
        if index % options.num_shards == options.shard_id
    }
    records = [
        record for record in all_records if str(record["video_name"]) in owned_videos
    ]
    if options.limit is not None:
        records = records[: options.limit]
    if not records:
        raise HoloAssistError("No manifest records selected")
    missing_depth = [
        str(record["depth_rel_path"])
        for record in records
        if not (da3_root / str(record["depth_rel_path"])).is_file()
    ]
    if missing_depth:
        raise HoloAssistError(
            f"DA3 preflight failed: {len(missing_depth)}/{len(records)} depth "
            f"files are missing under {da3_root}; first={missing_depth[:10]}"
        )

    from manotorch.manolayer import ManoLayer

    mano_layers = {
        side: ManoLayer(
            mano_assets_root=str(mano_root),
            side=side,
            use_pca=False,
            flat_hand_mean=True,
        ).eval()
        for side in SIDES
    }
    by_video: defaultdict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_video[str(record["video_name"])].append(record)
    video_sources = manifest["video_sources"]
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for video_number, video_name in enumerate(sorted(by_video), start=1):
        sources = video_sources[video_name]
        with Path(sources["hamer_path"]).open("rb") as handle:
            predictions = pickle.load(handle)
        pose_times, pose_timestamps, pose_matrices = _load_pose_sync(
            Path(sources["pose_sync_path"])
        )
        K, image_size = parse_intrinsics(Path(sources["intrinsics_path"]))
        needed_frames: set[int] = set()
        for record in by_video[video_name]:
            pose_rows = int(record["pose_start_row"]) + np.arange(
                int(record["length"]), dtype=np.int64
            )
            needed_frames.update(
                source_frame_indices(
                    pose_rows,
                    float(record["source_fps"]),
                    float(record["target_fps"]),
                ).tolist()
            )
        prepared = _prepare_video_hamer(
            predictions,
            needed_frames,
            mano_layers=mano_layers,
            max_beta_norm=options.max_beta_norm,
        )
        for record in by_video[video_name]:
            output_path = (
                output_root / str(record["split"]) / f"seq_{int(record['seq_idx'])}.h5"
            )
            if output_path.is_file() and not options.overwrite:
                try:
                    metrics = validate_package(
                        output_path,
                        record,
                        expected_max_beta_norm=options.max_beta_norm,
                    )
                    results.append(
                        {
                            "seq_idx": int(record["seq_idx"]),
                            "join_key": record["join_key"],
                            "path": str(output_path.resolve()),
                            "status": "resumed",
                            **metrics,
                        }
                    )
                    continue
                except Exception:
                    pass
            try:
                arrays = _build_clip_arrays(
                    record,
                    prepared_hamer=prepared,
                    mano_layers=mano_layers,
                    K=K,
                    pose_times=pose_times,
                    pose_timestamps=pose_timestamps,
                    pose_matrices=pose_matrices,
                )
                source_frames = arrays["source_frames"]
                image_paths = [
                    f"{sources['video_path']}#frame={int(frame):06d}"
                    for frame in source_frames.tolist()
                ]
                first_img = _decode_video_frame_rgb(
                    Path(sources["video_path"]), int(source_frames[0])
                )
                if first_img.shape[:2] != (image_size[1], image_size[0]):
                    raise HoloAssistError(
                        f"Decoded RGB size {first_img.shape[:2]} != {image_size[::-1]}"
                    )
                depth_path = da3_root / str(record["depth_rel_path"])
                xyzmap, K_depth, alignment_info = _align_da3_scene(
                    depth_path,
                    K_fullimg=K,
                    image_size=image_size,
                    first_joints=arrays["joints_3d_c"][0],
                    first_joint_valid=arrays["joint_valid_mask"][0],
                    min_valid_joints=options.min_valid_joints,
                    outlier_threshold=options.alignment_outlier_threshold,
                )
                write_package(
                    output_path,
                    record=record,
                    arrays=arrays,
                    K_fullimg=K,
                    image_size=image_size,
                    first_img=first_img,
                    xyzmap=xyzmap,
                    K_depth=K_depth,
                    alignment_info=alignment_info,
                    image_paths=image_paths,
                    source_paths=sources,
                    max_beta_norm=options.max_beta_norm,
                )
                metrics = validate_package(
                    output_path,
                    record,
                    expected_max_beta_norm=options.max_beta_norm,
                )
                results.append(
                    {
                        "seq_idx": int(record["seq_idx"]),
                        "join_key": record["join_key"],
                        "path": str(output_path.resolve()),
                        "status": "saved",
                        **metrics,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - record clip failure and continue.
                failures.append(
                    {
                        "seq_idx": int(record["seq_idx"]),
                        "join_key": record["join_key"],
                        "error": repr(exc),
                    }
                )
            print(
                f"[build shard {options.shard_id}/{options.num_shards}] "
                f"videos={video_number}/{len(by_video)} saved={len(results)} "
                f"failed={len(failures)}",
                flush=True,
            )
        del predictions, prepared
        gc.collect()
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": "package_build",
        "split": str(manifest["split"]),
        "manifest_path": str(manifest_path.resolve()),
        "da3_root": str(da3_root.resolve()),
        "output_root": str(output_root.resolve()),
        "num_shards": options.num_shards,
        "shard_id": options.shard_id,
        "saved_or_resumed": len(results),
        "failed": len(failures),
        "results": sorted(results, key=lambda value: int(value["seq_idx"])),
        "failures": failures,
    }
    report_path = output_root / (
        f"_holoassist_build_{manifest['split']}_shard_"
        f"{options.shard_id:03d}_of_{options.num_shards:03d}.json"
    )
    _atomic_write_json(report_path, report)
    return report
