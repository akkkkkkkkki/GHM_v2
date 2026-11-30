#!/usr/bin/env python3
"""Build frozen action-start HoloAssist splits for GenHand vs LatentAct.

This is deliberately *not* LatentAct's overlapping stride-1 benchmark.  It
keeps one forecasting condition per action, always at local frame zero, which
matches the protocol used by ``prepare_holoassist_latentact_staging.py``.  The
builder intersects selected LatentAct ``tasks/{train,val,test}`` splits with
GenHand's clean HoloAssist validation packages and stages the same image, text,
and contact point for both methods.  ``tasks/train`` is an intentionally
asymmetric diagnostic: those actions were seen by LatentAct but are held out
from GenHand, so it must not be presented as a fair benchmark comparison.

The selection never depends on model predictions.  Every accepted sample has:

* an exact video/task/source-frame match between the two datasets;
* 60--120 GenHand frames and a valid right hand throughout;
* at least 30 native LatentAct frames;
* a finite first-frame contact that projects inside the shared RGB image; and
* a valid scene point whose depth is within 20 cm of the released contact.

LatentAct's internal MANO camera-outlier filter is audited and stored per
record.  Pass ``--require-latentact-official-camera-filter`` to apply it when
building the paper-compatible common subset.  Without that flag, the existing
action-start protocol is preserved for backward compatibility.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
from typing import Any, Iterable, Mapping

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6/holoassist"
)
DEFAULT_MANIFEST_ROOT = ROOT / ".cache/holoassist/manifests"
DEFAULT_CONTACT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/latentact/downloads/"
    "holo_contact_dir"
)
DEFAULT_LATENTACT_SETTINGS = Path(
    "/inspire/hdd/project/robot-dna/ky26130/latentact/data/settings.json"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_eval_data/"
    "holoassist_latentact_action_start_v1"
)

PROTOCOL = "holoassist_latentact_tasks_action_start_shared_contact_v1"
STAGING_VERSION = f"{PROTOCOL}_staging_v2"
WINDOW_STEPS = 30
MIN_H5_FRAMES = 60
MAX_H5_FRAMES = 120
MAX_CONTACT_DEPTH_DIFFERENCE_M = 0.20
SUPPORTED_SPLITS = ("train", "val", "test")


@dataclass
class ContactEntry:
    global_id: int
    split: str
    contact_file: str
    contact_index: int
    video_name: str
    task: str
    contact_range: tuple[int, int]
    native_length: int
    cam_t: np.ndarray
    first_contacts_m: np.ndarray
    genhand_record: dict[str, Any]
    official_cam_filter_pass: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument(
        "--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT
    )
    parser.add_argument("--contact-root", type=Path, default=DEFAULT_CONTACT_ROOT)
    parser.add_argument(
        "--latentact-settings", type=Path, default=DEFAULT_LATENTACT_SETTINGS
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--splits",
        default="val,test",
        help="Comma-separated LatentAct task splits to emit (train,val,test).",
    )
    parser.add_argument(
        "--genhand-source-splits",
        default="val",
        help=(
            "Comma-separated GenHand HoloAssist manifests to match (train,val). "
            "The default preserves the original video-disjoint common subset."
        ),
    )
    parser.add_argument(
        "--flatten-to-val-by-latentact-id",
        action="store_true",
        help=(
            "Stage every accepted source as val/seq_<latentact_global_id>.h5. "
            "This gives train+val sources collision-free ids for one eval job."
        ),
    )
    parser.add_argument(
        "--allow-genhand-train-video-overlap",
        action="store_true",
        help=(
            "Allow LatentAct test actions from a GenHand-train video. Use only "
            "with --checkpoint-training-manifest so exact training H5 leakage "
            "is rejected independently."
        ),
    )
    parser.add_argument(
        "--checkpoint-training-manifest",
        type=Path,
        default=None,
        help=(
            "JSONL manifest of H5 files actually exposed to the checkpoint. "
            "Any matched source_path in this manifest is rejected."
        ),
    )
    parser.add_argument(
        "--min-h5-frames",
        type=int,
        default=MIN_H5_FRAMES,
        help=f"Minimum staged H5 length (default: {MIN_H5_FRAMES}).",
    )
    parser.add_argument(
        "--max-h5-frames",
        type=int,
        default=MAX_H5_FRAMES,
        help=f"Maximum staged H5 length (default: {MAX_H5_FRAMES}).",
    )
    parser.add_argument(
        "--max-samples-per-split",
        type=int,
        default=None,
        help=(
            "Emit at most N accepted actions per split. Candidates are checked "
            "in ascending LatentAct global-id order; intended for diagnostics."
        ),
    )
    parser.add_argument(
        "--one-per-video",
        action="store_true",
        help="Keep at most one accepted action from each source video.",
    )
    parser.add_argument(
        "--require-latentact-official-camera-filter",
        action="store_true",
        help=(
            "Keep only actions that survive LatentAct's official per-split "
            "MANO camera-translation outlier filter. Required for the strict "
            "paper-compatible common-subset comparison."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the complete audit and write manifests without copying H5 files.",
    )
    return parser.parse_args()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _manifest_records(path: Path) -> list[dict[str, Any]]:
    payload = _read_json(path)
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError(f"Missing records list in {path}")
    return records


def _parse_splits(value: str) -> tuple[str, ...]:
    result = tuple(part.strip() for part in value.split(",") if part.strip())
    if not result:
        raise ValueError("--splits selected no splits")
    unknown = sorted(set(result) - set(SUPPORTED_SPLITS))
    if unknown:
        raise ValueError(
            f"Unsupported splits {unknown}; choose from {list(SUPPORTED_SPLITS)}"
        )
    if len(set(result)) != len(result):
        raise ValueError(f"Duplicate split in --splits={value!r}")
    return result


def _parse_genhand_splits(value: str) -> tuple[str, ...]:
    result = tuple(part.strip() for part in value.split(",") if part.strip())
    if not result:
        raise ValueError("--genhand-source-splits selected no splits")
    unknown = sorted(set(result) - {"train", "val"})
    if unknown:
        raise ValueError(
            f"Unsupported GenHand splits {unknown}; choose from train,val"
        )
    if len(set(result)) != len(result):
        raise ValueError(
            f"Duplicate GenHand split in --genhand-source-splits={value!r}"
        )
    return result


def _training_source_paths(path: Path | None) -> set[Path]:
    if path is None:
        return set()
    if not path.is_file():
        raise FileNotFoundError(path)
    result: set[Path] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            source = value.get("source_path") or value.get("source_h5")
            if not isinstance(source, str) or not source:
                raise ValueError(
                    f"Missing source_path in {path}:{line_number}"
                )
            result.add(Path(source).expanduser().resolve())
    return result


def _exact_genhand_index(
    records: Iterable[dict[str, Any]],
) -> dict[tuple[str, str, int], list[dict[str, Any]]]:
    result: defaultdict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(
        list
    )
    for record in records:
        key = (
            str(record["video_name"]),
            str(record["caption"]),
            int(record["first_source_frame"]),
        )
        result[key].append(record)
    return dict(result)


def _finite_contacts(value: Any) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=np.float32).reshape(-1, 3)
    except (TypeError, ValueError):
        return np.empty((0, 3), dtype=np.float32)
    if result.size == 0 or not np.isfinite(result).all():
        return np.empty((0, 3), dtype=np.float32)
    return result


def _load_contact_candidates(
    *,
    contact_root: Path,
    settings_path: Path,
    splits: tuple[str, ...],
    genhand_index: Mapping[tuple[str, str, int], list[dict[str, Any]]],
) -> tuple[
    dict[str, list[ContactEntry]],
    dict[str, dict[str, Any]],
    dict[str, int],
]:
    settings = _read_json(settings_path)
    task_settings = settings.get("tasks") if isinstance(settings, dict) else None
    if not isinstance(task_settings, dict):
        raise ValueError(f"Missing tasks setting in {settings_path}")

    all_task_memberships: dict[int, str] = {}
    for setting_split in ("train", "val", "test"):
        ids = task_settings.get(setting_split)
        if not isinstance(ids, list):
            raise ValueError(
                f"Missing tasks/{setting_split} list in {settings_path}"
            )
        for value in ids:
            global_id = int(value)
            if global_id in all_task_memberships:
                raise ValueError(
                    f"LatentAct global id {global_id} belongs to multiple task splits"
                )
            all_task_memberships[global_id] = setting_split

    memberships: dict[int, str] = {}
    for split in splits:
        for value in task_settings[split]:
            global_id = int(value)
            memberships[global_id] = split

    load_order_path = contact_root / "load_order.json"
    load_order = _read_json(load_order_path)
    filenames = load_order.get("holo") if isinstance(load_order, dict) else None
    if not isinstance(filenames, list) or not filenames:
        raise ValueError(f"Missing holo load order in {load_order_path}")

    candidates: dict[str, list[ContactEntry]] = {split: [] for split in splits}
    audit: dict[str, dict[str, Any]] = {
        split: {
            "latentact_setting_ids": len(task_settings[split]),
            "loaded_setting_entries": 0,
            "native_length_ge_30": 0,
            "exact_genhand_matches": 0,
            "ambiguous_genhand_matches": 0,
        }
        for split in splits
    }
    camera_moments = {
        split: {
            "count": 0,
            "sum": np.zeros(3, dtype=np.float64),
            "sum_squares": np.zeros(3, dtype=np.float64),
        }
        for split in splits
    }
    offsets: dict[str, int] = {}
    offset = 0

    for file_number, filename_value in enumerate(filenames, start=1):
        filename = str(filename_value)
        path = contact_root / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        print(
            f"[contact {file_number:02d}/{len(filenames)}] loading {path}",
            flush=True,
        )
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        required = (
            "names",
            "ranges",
            "tasks",
            "thetas",
            "cam_t",
            "contacts",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise KeyError(f"{path} is missing {missing}")
        lengths = {key: len(payload[key]) for key in required}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Inconsistent list lengths in {path}: {lengths}")
        count = lengths["names"]
        offsets[filename] = offset

        for local_index in range(count):
            global_id = offset + local_index
            split = memberships.get(global_id)
            if split is None:
                continue
            split_audit = audit[split]
            split_audit["loaded_setting_entries"] += 1
            cam_t = np.asarray(payload["cam_t"][local_index], dtype=np.float64)
            cam_t = cam_t.reshape(-1, 3)
            if cam_t.size == 0 or not np.isfinite(cam_t).all():
                raise ValueError(f"Invalid cam_t in {path}[{local_index}]")
            moments = camera_moments[split]
            moments["count"] += int(len(cam_t))
            moments["sum"] += cam_t.sum(axis=0, dtype=np.float64)
            moments["sum_squares"] += np.square(cam_t).sum(
                axis=0, dtype=np.float64
            )

            native_length = int(len(payload["thetas"][local_index]))
            if native_length < WINDOW_STEPS:
                continue
            split_audit["native_length_ge_30"] += 1
            video_name = str(payload["names"][local_index])
            task = str(payload["tasks"][local_index])
            contact_range = tuple(
                int(value) for value in payload["ranges"][local_index]
            )
            if len(contact_range) != 2:
                raise ValueError(
                    f"Invalid range in {path}[{local_index}]: {contact_range}"
                )
            key = (video_name, task, contact_range[0])
            matches = genhand_index.get(key, [])
            if len(matches) > 1:
                split_audit["ambiguous_genhand_matches"] += 1
                continue
            if not matches:
                continue
            split_audit["exact_genhand_matches"] += 1
            first_contacts = _finite_contacts(
                payload["contacts"][local_index][0]
                if len(payload["contacts"][local_index])
                else []
            )
            candidates[split].append(
                ContactEntry(
                    global_id=global_id,
                    split=split,
                    contact_file=filename,
                    contact_index=local_index,
                    video_name=video_name,
                    task=task,
                    contact_range=contact_range,
                    native_length=native_length,
                    cam_t=cam_t.astype(np.float32),
                    first_contacts_m=first_contacts,
                    genhand_record=matches[0],
                )
            )
        offset += count
        del payload
        gc.collect()

    if set(all_task_memberships) != set(range(offset)):
        missing_ids = sorted(set(all_task_memberships) - set(range(offset)))
        unassigned_ids = sorted(set(range(offset)) - set(all_task_memberships))
        raise ValueError(
            "tasks split membership does not partition the contact load order: "
            f"missing={missing_ids[:10]}, unassigned={unassigned_ids[:10]}"
        )

    for split in splits:
        moments = camera_moments[split]
        count = int(moments["count"])
        if count <= 0:
            raise ValueError(f"No camera translations loaded for tasks/{split}")
        mean = moments["sum"] / count
        variance = np.maximum(moments["sum_squares"] / count - mean**2, 0.0)
        std = np.sqrt(variance)
        for entry in candidates[split]:
            entry.official_cam_filter_pass = bool(
                not np.any(np.abs(entry.cam_t.astype(np.float64) - mean) > std)
            )
        audit[split]["official_cam_t_mean_m"] = mean.tolist()
        audit[split]["official_cam_t_std_m"] = std.tolist()

    return candidates, audit, offsets


def _replace_dataset(handle: h5py.File, name: str, value: np.ndarray) -> None:
    if name in handle:
        del handle[name]
    handle.create_dataset(name, data=value)


def _replace_string_dataset(
    handle: h5py.File, name: str, values: list[str]
) -> None:
    if name in handle:
        del handle[name]
    handle.create_dataset(
        name,
        data=np.asarray(values, dtype=object),
        dtype=h5py.string_dtype(encoding="utf-8"),
    )


def _staged_file_current(
    path: Path,
    *,
    source_path: Path,
    source_mtime_ns: int,
    entry: ContactEntry,
    contact_pixel: tuple[int, int],
    contact_ratio: np.ndarray,
    prompt: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        with h5py.File(path, "r") as handle:
            attrs = handle.attrs
            if str(attrs.get("holoassist_latentact_staging_version", "")) != STAGING_VERSION:
                return False
            if Path(str(attrs.get("staging_source_h5", ""))).resolve() != source_path:
                return False
            if int(attrs.get("staging_source_mtime_ns", -1)) != source_mtime_ns:
                return False
            if int(attrs.get("latentact_global_id", -1)) != entry.global_id:
                return False
            if int(attrs.get("latentact_window_start", -1)) != 0:
                return False
            if "object_coord_ratio" not in handle or "contact_pixel" not in handle:
                return False
            if not np.allclose(
                np.asarray(handle["object_coord_ratio"]), contact_ratio, atol=1e-7
            ):
                return False
            if tuple(int(v) for v in handle["contact_pixel"][:]) != contact_pixel:
                return False
            options = [
                value.decode("utf-8") if isinstance(value, bytes) else str(value)
                for value in handle["text_options"][:]
            ]
            return options == [prompt] and str(attrs.get("caption", "")) == prompt
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _write_staged_file(
    *,
    source_path: Path,
    output_path: Path,
    source_mtime_ns: int,
    entry: ContactEntry,
    centroid_m: np.ndarray,
    contact_pixel: tuple[int, int],
    contact_ratio: np.ndarray,
    xyzmap_pixel: tuple[int, int],
    object_point_m: np.ndarray,
    prompt: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    temporary.unlink(missing_ok=True)
    try:
        shutil.copy2(source_path, temporary)
        with h5py.File(temporary, "r+") as handle:
            _replace_dataset(
                handle, "object_coord_ratio", contact_ratio.astype(np.float32)
            )
            _replace_dataset(
                handle,
                "contact_pixel",
                np.asarray(contact_pixel, dtype=np.int32),
            )
            _replace_dataset(
                handle,
                "latentact_contact_centroid_m",
                centroid_m.astype(np.float32),
            )
            _replace_dataset(
                handle,
                "contact_object_point_m",
                object_point_m.astype(np.float32),
            )
            _replace_string_dataset(handle, "text_options", [prompt])
            _replace_string_dataset(
                handle, "text_option_coord_state", ["with_coord"]
            )
            handle.attrs["caption"] = prompt
            handle.attrs["holoassist_latentact_staging_version"] = STAGING_VERSION
            handle.attrs["staging_source_h5"] = str(source_path)
            handle.attrs["staging_source_mtime_ns"] = source_mtime_ns
            handle.attrs["latentact_contact_file"] = entry.contact_file
            handle.attrs["latentact_contact_index"] = entry.contact_index
            handle.attrs["latentact_global_id"] = entry.global_id
            handle.attrs["latentact_split"] = f"tasks/{entry.split}"
            handle.attrs["latentact_window_start"] = 0
            handle.attrs["latentact_window_steps"] = WINDOW_STEPS
            handle.attrs["holoassist_source_video_group"] = entry.video_name
            handle.attrs["holoassist_source_action_group"] = (
                f"{entry.video_name}:{entry.contact_range[0]}-"
                f"{entry.contact_range[1]}:{entry.task}"
            )
            handle.attrs["latentact_contact_range"] = np.asarray(
                entry.contact_range, dtype=np.int64
            )
            handle.attrs["latentact_contact_xyzmap_pixel"] = np.asarray(
                xyzmap_pixel, dtype=np.int32
            )
            # The contact coordinate changed the T5 prompt, so the copied
            # source embedding must be regenerated before inference.
            handle.attrs["text_embeds_stale"] = True
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


def _evaluate_candidate(
    *,
    entry: ContactEntry,
    source_root: Path,
    staging_root: Path,
    train_videos: set[str],
    dry_run: bool,
    require_official_cam_filter: bool = False,
    allow_train_video_overlap: bool = False,
    checkpoint_training_paths: set[Path] | None = None,
    output_split: str = "val",
    eval_seq_id: int | None = None,
    min_h5_frames: int = MIN_H5_FRAMES,
    max_h5_frames: int = MAX_H5_FRAMES,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    manifest_record = entry.genhand_record
    source_seq_id = int(manifest_record["seq_idx"])
    source_split = str(manifest_record.get("split", "val"))
    seq_id = source_seq_id if eval_seq_id is None else int(eval_seq_id)
    source_path = (
        source_root / source_split / f"seq_{source_seq_id}.h5"
    ).resolve()
    output_path = (staging_root / output_split / f"seq_{seq_id}.h5").resolve()
    rejection = {
        "latentact_global_id": entry.global_id,
        "latentact_split": f"tasks/{entry.split}",
        "seq_id": seq_id,
        "video_name": entry.video_name,
        "caption": entry.task,
        "contact_range": list(entry.contact_range),
        "reasons": [],
    }
    reasons: list[str] = rejection["reasons"]
    if require_official_cam_filter and not entry.official_cam_filter_pass:
        reasons.append("latentact_official_cam_filter_fail")
        return None, rejection
    if entry.video_name in train_videos and not allow_train_video_overlap:
        reasons.append("genhand_train_video_overlap")
    if not source_path.is_file():
        reasons.append("missing_genhand_h5")
        return None, rejection
    checkpoint_training_paths = checkpoint_training_paths or set()
    if source_path in checkpoint_training_paths:
        reasons.append("exact_h5_in_checkpoint_training_view")
        return None, rejection
    if entry.first_contacts_m.size == 0:
        reasons.append("invalid_first_frame_contact")

    required = (
        "first_img",
        "xyzmap",
        "K_fullimg",
        "mask/hand_valid_mask",
    )
    geometry: dict[str, Any] = {}
    try:
        with h5py.File(source_path, "r") as handle:
            missing = [name for name in required if name not in handle]
            if missing:
                reasons.append("missing_h5_fields:" + ",".join(missing))
                return None, rejection
            length = int(handle.attrs.get("length", 0))
            fps = float(handle.attrs.get("fps", 30.0))
            source_fps = float(handle.attrs.get("source_fps", fps))
            if not min_h5_frames <= length <= max_h5_frames:
                reasons.append(
                    f"h5_length_outside_{min_h5_frames}_{max_h5_frames}"
                )
            right_valid = np.asarray(
                handle["mask/hand_valid_mask"][:, 1], dtype=bool
            )
            if right_valid.shape != (length,) or not right_valid.all():
                reasons.append("right_hand_not_valid_throughout")
            if not np.isfinite(source_fps) or source_fps <= 0:
                reasons.append("invalid_source_fps")
            elif (length - 1) / fps + 1e-9 < (WINDOW_STEPS - 1) / source_fps:
                reasons.append("insufficient_duration_for_30_native_steps")

            if entry.first_contacts_m.size:
                centroid = entry.first_contacts_m.mean(axis=0).astype(np.float32)
                projection = np.asarray(handle["K_fullimg"], dtype=np.float64) @ centroid
                if not np.isfinite(projection).all() or projection[2] <= 0:
                    reasons.append("invalid_contact_projection")
                else:
                    uv = projection[:2] / projection[2]
                    image_height, image_width = handle["first_img"].shape[:2]
                    contact_x = int(round(float(uv[0])))
                    contact_y = int(round(float(uv[1])))
                    if not (
                        0 <= contact_x < image_width
                        and 0 <= contact_y < image_height
                    ):
                        reasons.append("contact_outside_image")
                    else:
                        map_height, map_width = handle["xyzmap"].shape[:2]
                        map_x = min(
                            max(int(round(contact_x * map_width / image_width)), 0),
                            map_width - 1,
                        )
                        map_y = min(
                            max(int(round(contact_y * map_height / image_height)), 0),
                            map_height - 1,
                        )
                        object_point = np.asarray(
                            handle["xyzmap"][map_y, map_x], dtype=np.float32
                        )
                        if (
                            object_point.shape != (3,)
                            or not np.isfinite(object_point).all()
                            or object_point[2] <= 0
                        ):
                            reasons.append("invalid_xyzmap_contact")
                        else:
                            depth_difference = abs(
                                float(object_point[2] - centroid[2])
                            )
                            if depth_difference > MAX_CONTACT_DEPTH_DIFFERENCE_M:
                                reasons.append("contact_scene_depth_mismatch")
                            contact_ratio = np.asarray(
                                [
                                    contact_x / image_width,
                                    contact_y / image_height,
                                ],
                                dtype=np.float32,
                            )
                            geometry = {
                                "length": length,
                                "fps": fps,
                                "source_fps": source_fps,
                                "centroid": centroid,
                                "contact_pixel": (contact_x, contact_y),
                                "contact_ratio": contact_ratio,
                                "xyzmap_pixel": (map_x, map_y),
                                "object_point": object_point,
                                "depth_difference": depth_difference,
                            }
    except (KeyError, OSError, TypeError, ValueError) as error:
        reasons.append(f"h5_validation_error:{type(error).__name__}")

    if reasons:
        return None, rejection
    if not geometry:
        reasons.append("missing_valid_geometry")
        return None, rejection

    contact_ratio = geometry["contact_ratio"]
    prompt = f"{entry.task} <{contact_ratio[0]:.6f},{contact_ratio[1]:.6f}>"
    source_mtime_ns = int(source_path.stat().st_mtime_ns)
    reused = _staged_file_current(
        output_path,
        source_path=source_path,
        source_mtime_ns=source_mtime_ns,
        entry=entry,
        contact_pixel=geometry["contact_pixel"],
        contact_ratio=contact_ratio,
        prompt=prompt,
    )
    if dry_run:
        staging_status = "would-reuse" if reused else "would-write"
    elif reused:
        staging_status = "reused"
    else:
        _write_staged_file(
            source_path=source_path,
            output_path=output_path,
            source_mtime_ns=source_mtime_ns,
            entry=entry,
            centroid_m=geometry["centroid"],
            contact_pixel=geometry["contact_pixel"],
            contact_ratio=contact_ratio,
            xyzmap_pixel=geometry["xyzmap_pixel"],
            object_point_m=geometry["object_point"],
            prompt=prompt,
        )
        staging_status = "written"

    action_id = (
        f"{entry.video_name}:{entry.contact_range[0]}-"
        f"{entry.contact_range[1]}:{entry.task}"
    )
    record = {
        "seq_id": seq_id,
        "source_seq_id": source_seq_id,
        "condition_id": f"seq_{seq_id}",
        "window_id": f"latentact_{entry.global_id}_start_0",
        "group_id": action_id,
        "source_video_group": entry.video_name,
        "source_action_group": action_id,
        "split": output_split,
        "genhand_source_split": source_split,
        "video_name": entry.video_name,
        "caption": entry.task,
        "verb": manifest_record.get("verb"),
        "noun": manifest_record.get("noun"),
        "source_event_index": manifest_record.get("source_event_index"),
        "event_id": manifest_record.get("event_id"),
        "latentact_text": entry.task,
        "genhand_text": prompt,
        "length": geometry["length"],
        "fps": geometry["fps"],
        "source_fps": geometry["source_fps"],
        "source_h5": str(source_path),
        "h5": str(output_path),
        "contact_file": str((DEFAULT_CONTACT_ROOT / entry.contact_file).resolve()),
        "contact_index": entry.contact_index,
        "latentact_global_id": entry.global_id,
        "latentact_split": f"tasks/{entry.split}",
        "latentact_motion_length": entry.native_length,
        "latentact_window_start": 0,
        "latentact_window_stop": WINDOW_STEPS,
        "latentact_official_cam_filter_pass": entry.official_cam_filter_pass,
        "contact_range": list(entry.contact_range),
        "contact_vertex_count": int(len(entry.first_contacts_m)),
        "latentact_contact_centroid_m": geometry["centroid"].tolist(),
        "contact_pixel": list(geometry["contact_pixel"]),
        "contact_ratio": contact_ratio.tolist(),
        "xyzmap_pixel": list(geometry["xyzmap_pixel"]),
        "object_point_3d": geometry["object_point"].tolist(),
        "contact_object_depth_difference_m": geometry["depth_difference"],
        "genhand_train_video_overlap": entry.video_name in train_videos,
        "exact_h5_in_checkpoint_training_view": False,
        # Keep the frozen selection byte-stable across a fresh write and a
        # cache hit. The operational written/reused status remains in stdout.
        "staging_status": "dry_run" if dry_run else "ready",
    }
    print(
        f"[{staging_status}] tasks/{entry.split} global={entry.global_id} "
        f"seq_{seq_id} {entry.task!r}",
        flush=True,
    )
    return record, rejection


def _selection_payload(
    *,
    split: str,
    records: list[dict[str, Any]],
    audit: dict[str, Any],
    staging_root: Path,
    dry_run: bool,
    require_official_cam_filter: bool,
    genhand_source_splits: tuple[str, ...] = ("val",),
    allow_train_video_overlap: bool = False,
    min_h5_frames: int = MIN_H5_FRAMES,
    max_h5_frames: int = MAX_H5_FRAMES,
    checkpoint_training_manifest: Path | None = None,
) -> dict[str, Any]:
    selected_video_groups = sorted({r["source_video_group"] for r in records})
    selected_action_groups = sorted({r["source_action_group"] for r in records})
    return {
        "protocol": PROTOCOL,
        "dataset": "holoassist",
        "latentact_setting": "tasks",
        "latentact_split": split,
        "genhand_split": ",".join(genhand_source_splits),
        "window_sampling": "one action-start window; local start=0; no stride-1 overlap",
        "window_steps": WINDOW_STEPS,
        "is_official_latentact_benchmark": False,
        "paper_compatible_common_subset": require_official_cam_filter,
        "require_latentact_official_camera_filter": require_official_cam_filter,
        "official_benchmark_difference": (
            "LatentAct's official loader enumerates overlapping stride-1 windows "
            "whereas this frozen shared set uses one action-start window. "
            + (
                "Both use the same MANO camera-outlier filter."
                if require_official_cam_filter
                else "This selection records, but does not apply, that camera filter."
            )
        ),
        "selection_policy": (
            "prediction-independent exact GenHand/LatentAct action match from "
            f"GenHand splits {','.join(genhand_source_splits)}; "
            f"{min_h5_frames}--{max_h5_frames} GenHand frames; right hand valid "
            "throughout; at least 30 LatentAct native frames; finite first-frame "
            "contact; contact inside RGB; valid shared xyzmap point; <=0.20 m "
            "contact/scene depth gap"
            + (
                "; exact source H5 absent from the checkpoint training manifest"
                if checkpoint_training_manifest is not None
                else ""
            )
            + (
                "; GenHand train-video overlap allowed by LatentAct task protocol"
                if allow_train_video_overlap
                else "; no GenHand train-video overlap"
            )
            + (
                "; passes LatentAct's official MANO camera-translation filter"
                if require_official_cam_filter
                else ""
            )
        ),
        "conditioning": (
            "both methods receive the same action-start image, action text, and "
            "contact pixel; neither method receives a GT wrist trajectory"
        ),
        "ground_truth_note": "HoloAssist HaMeR pseudo-GT, not native MANO ground truth",
        "checkpoint_training_manifest": (
            str(checkpoint_training_manifest)
            if checkpoint_training_manifest is not None
            else None
        ),
        "staging_root": str(staging_root),
        "dry_run": dry_run,
        "selected_count": len(records),
        "selected_video_group_count": len(selected_video_groups),
        "selected_action_group_count": len(selected_action_groups),
        "official_cam_filter_subset_count": sum(
            bool(r["latentact_official_cam_filter_pass"]) for r in records
        ),
        "audit": audit,
        "records": records,
    }


def main() -> int:
    args = parse_args()
    args.source_root = args.source_root.expanduser().resolve()
    args.manifest_root = args.manifest_root.expanduser().resolve()
    args.contact_root = args.contact_root.expanduser().resolve()
    args.latentact_settings = args.latentact_settings.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    if args.checkpoint_training_manifest is not None:
        args.checkpoint_training_manifest = (
            args.checkpoint_training_manifest.expanduser().resolve()
        )
    splits = _parse_splits(args.splits)
    genhand_source_splits = _parse_genhand_splits(args.genhand_source_splits)
    if args.max_samples_per_split is not None and args.max_samples_per_split <= 0:
        raise ValueError("--max-samples-per-split must be positive")
    if args.min_h5_frames < WINDOW_STEPS:
        raise ValueError(
            f"--min-h5-frames must be at least {WINDOW_STEPS}"
        )
    if args.max_h5_frames < args.min_h5_frames:
        raise ValueError("--max-h5-frames must be >= --min-h5-frames")
    if (
        args.allow_genhand_train_video_overlap
        and args.checkpoint_training_manifest is None
    ):
        raise ValueError(
            "--allow-genhand-train-video-overlap requires "
            "--checkpoint-training-manifest"
        )
    required = (
        args.source_root,
        args.manifest_root / "train.json",
        args.manifest_root / "val.json",
        args.contact_root,
        args.contact_root / "load_order.json",
        args.latentact_settings,
    )
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    train_records = _manifest_records(args.manifest_root / "train.json")
    val_records = _manifest_records(args.manifest_root / "val.json")
    train_videos = {str(record["video_name"]) for record in train_records}
    val_videos = {str(record["video_name"]) for record in val_records}
    video_overlap = sorted(train_videos & val_videos)
    if video_overlap:
        raise ValueError(
            "GenHand train/val manifests share source videos: "
            f"{video_overlap[:20]}"
        )

    source_records_by_split = {"train": train_records, "val": val_records}
    selected_genhand_records = [
        record
        for source_split in genhand_source_splits
        for record in source_records_by_split[source_split]
    ]
    checkpoint_training_paths = _training_source_paths(
        args.checkpoint_training_manifest
    )

    candidates, scan_audit, offsets = _load_contact_candidates(
        contact_root=args.contact_root,
        settings_path=args.latentact_settings,
        splits=splits,
        genhand_index=_exact_genhand_index(selected_genhand_records),
    )
    staging_root = (args.output_root / "staging/holoassist").resolve()
    all_rejections: list[dict[str, Any]] = []
    split_payloads: dict[str, dict[str, Any]] = {}
    for split in splits:
        records: list[dict[str, Any]] = []
        rejections: list[dict[str, Any]] = []
        selected_videos: set[str] = set()
        skipped_selected_video_duplicates = 0
        evaluated_candidates = 0
        ordered_candidates = sorted(
            candidates[split], key=lambda value: value.global_id
        )
        for entry in ordered_candidates:
            if args.one_per_video and entry.video_name in selected_videos:
                skipped_selected_video_duplicates += 1
                continue
            if (
                args.max_samples_per_split is not None
                and len(records) >= args.max_samples_per_split
            ):
                break
            evaluated_candidates += 1
            record, rejection = _evaluate_candidate(
                entry=entry,
                source_root=args.source_root,
                staging_root=staging_root,
                train_videos=train_videos,
                dry_run=args.dry_run,
                require_official_cam_filter=(
                    args.require_latentact_official_camera_filter
                ),
                allow_train_video_overlap=(
                    args.allow_genhand_train_video_overlap
                ),
                checkpoint_training_paths=checkpoint_training_paths,
                output_split="val",
                eval_seq_id=(
                    entry.global_id
                    if args.flatten_to_val_by_latentact_id
                    else None
                ),
                min_h5_frames=args.min_h5_frames,
                max_h5_frames=args.max_h5_frames,
            )
            if record is None:
                rejections.append(rejection)
            else:
                # Store the actual CLI contact root rather than the site default.
                record["contact_file"] = str(
                    (args.contact_root / entry.contact_file).resolve()
                )
                records.append(record)
                selected_videos.add(entry.video_name)
        reason_counts = Counter(
            reason for rejected in rejections for reason in rejected["reasons"]
        )
        audit = {
            **scan_audit[split],
            "genhand_train_video_count": len(train_videos),
            "genhand_val_video_count": len(val_videos),
            "genhand_train_val_video_overlap_count": 0,
            "genhand_source_splits": list(genhand_source_splits),
            "checkpoint_training_manifest": (
                str(args.checkpoint_training_manifest)
                if args.checkpoint_training_manifest is not None
                else None
            ),
            "checkpoint_training_source_count": len(checkpoint_training_paths),
            "allow_genhand_train_video_overlap": (
                args.allow_genhand_train_video_overlap
            ),
            "flatten_to_val_by_latentact_id": (
                args.flatten_to_val_by_latentact_id
            ),
            "min_h5_frames": args.min_h5_frames,
            "max_h5_frames": args.max_h5_frames,
            "geometry_candidates": len(candidates[split]),
            "evaluated_geometry_candidates": evaluated_candidates,
            "unevaluated_or_duplicate_geometry_candidates": (
                len(ordered_candidates) - evaluated_candidates
            ),
            "skipped_selected_video_duplicates": (
                skipped_selected_video_duplicates
            ),
            "diagnostic_limit_per_split": args.max_samples_per_split,
            "one_per_video": args.one_per_video,
            "require_latentact_official_camera_filter": (
                args.require_latentact_official_camera_filter
            ),
            "selected": len(records),
            "selected_distinct_videos": len({r["video_name"] for r in records}),
            "selected_official_cam_filter_subset": sum(
                bool(r["latentact_official_cam_filter_pass"]) for r in records
            ),
            "rejected": len(rejections),
            "rejection_reason_counts": dict(sorted(reason_counts.items())),
        }
        payload = _selection_payload(
            split=split,
            records=records,
            audit=audit,
            staging_root=staging_root,
            dry_run=args.dry_run,
            require_official_cam_filter=(
                args.require_latentact_official_camera_filter
            ),
            genhand_source_splits=genhand_source_splits,
            allow_train_video_overlap=args.allow_genhand_train_video_overlap,
            min_h5_frames=args.min_h5_frames,
            max_h5_frames=args.max_h5_frames,
            checkpoint_training_manifest=args.checkpoint_training_manifest,
        )
        # tasks/train is always a diagnostic subset after intersecting with
        # GenHand val and applying the shared eligibility filters, even when
        # every eligible action is retained.
        payload["diagnostic_subset"] = bool(
            split == "train" or args.max_samples_per_split is not None
        )
        payload["selection_truncated"] = args.max_samples_per_split is not None
        if split == "train":
            payload["asymmetric_split_note"] = (
                "LatentAct tasks/train intersect GenHand val: seen by LatentAct, "
                "held out from GenHand; diagnostic only, not a fair ranking."
            )
        selection_suffix = (
            "_official_cam_filter"
            if args.require_latentact_official_camera_filter
            else ""
        )
        output_path = args.output_root / f"tasks_{split}{selection_suffix}.json"
        _atomic_write_json(output_path, payload)
        split_payloads[split] = payload
        all_rejections.extend(rejections)
        print(
            f"[result] tasks/{split}: selected={len(records)}, "
            f"rejected={len(rejections)}, manifest={output_path}",
            flush=True,
        )

    source_fingerprint = hashlib.sha256(
        json.dumps(offsets, sort_keys=True).encode("utf-8")
    ).hexdigest()
    audit_payload = {
        "protocol": PROTOCOL,
        "dry_run": args.dry_run,
        "source_root": str(args.source_root),
        "manifest_root": str(args.manifest_root),
        "contact_root": str(args.contact_root),
        "latentact_settings": str(args.latentact_settings),
        "genhand_source_splits": list(genhand_source_splits),
        "checkpoint_training_manifest": (
            str(args.checkpoint_training_manifest)
            if args.checkpoint_training_manifest is not None
            else None
        ),
        "contact_load_order_offsets": offsets,
        "contact_load_order_offsets_sha256": source_fingerprint,
        "split_summaries": {
            split: split_payloads[split]["audit"] for split in splits
        },
        "rejections": all_rejections,
    }
    audit_name = (
        "audit_official_cam_filter.json"
        if args.require_latentact_official_camera_filter
        else "audit.json"
    )
    audit_path = args.output_root / audit_name
    _atomic_write_json(audit_path, audit_payload)
    print(f"[result] audit={audit_path}", flush=True)
    if args.dry_run:
        print(
            "[dry-run] manifests point at would-be staged files; do not run "
            "inference until rebuilding without --dry-run",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
