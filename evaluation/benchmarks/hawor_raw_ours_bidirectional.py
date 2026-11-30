#!/usr/bin/env python3
"""Run Ours bidirectional infill on HaWoR's 27 raw HOT3D test videos.

The protocol is deliberately strict:

* HaWoR's GT-frustum detector supplies the reference visibility;
* visual crops are explicitly either HaWoR-clipped or Ours-compatible amodal;
* visible MANO anchors are predictions from Ours' regression head;
* missing motion is sampled by Ours' diffusion head and integrated from both
  predicted visible endpoints;
* raw ``anno.pth`` MANO is used for the labeled amodal crop and evaluation,
  but MANO parameter tensors are never supplied as model motion conditions.

Inference samples contain zero MANO placeholders and explicitly disable the
MANO-at-frame-zero condition.  The non-GT scene condition is generated once
from raw frame 0 of each full HaWoR video (RGB + DA3 XYZ) and shared by every
window from that video.  These constraints make accidental GT-anchor leakage
or silent scene removal machine-checkable instead of relying on convention.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_VIDEO_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_testset_export"
)
DEFAULT_TRACKS_ROOT = ROOT / "outputs/hawor_hot3d_native_slam"
DEFAULT_WORK_ROOT = ROOT / "outputs/hawor_raw_ours_bidirectional"
DEFAULT_MANIFEST = ROOT / "reports/hawor_raw_ours_bidirectional/manifest.json"
DEFAULT_OURS_CHECKPOINT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/runs/"
    "hot3d_filled_yolo_fixed_imgspan_prev_local_mano_only_2gpu_b32_"
    "20260820_150136/checkpoints/epoch99-val_loss_total553.3120.ckpt"
)
DEFAULT_HAMER_CHECKPOINT = Path(
    "/inspire/hdd/project/robot-dna/ky26130/HandFlow/weights/hamer_official/"
    "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
)
DEFAULT_DA3_ROOT = Path(
    "/inspire/hdd/project/robot-dna/ky26130/Depth-Anything-3"
)
DEFAULT_DA3_CHECKPOINT = DEFAULT_DA3_ROOT / "checkpoints"
DEFAULT_SCENE_ROOT = DEFAULT_WORK_ROOT / "scene_seqfirst"
DEFAULT_BBOX_ROOT = DEFAULT_WORK_ROOT / "bbox_ours_amodal_gt"
DEFAULT_MANO_ROOT = ROOT / "assets/mano_v1_2"

BBOX_MODE_OURS_AMODAL = "ours_amodal_gt"
BBOX_MODE_HAWOR_CLIPPED = "hawor_clipped"
BBOX_MODES = (BBOX_MODE_OURS_AMODAL, BBOX_MODE_HAWOR_CLIPPED)
BBOX_SOURCES = {
    BBOX_MODE_OURS_AMODAL: "raw_gt_mano21_amodal_square_1p5",
    BBOX_MODE_HAWOR_CLIPPED: "hawor_gt_frustum_xyxy_20pct_clipped_to_center_square",
}

SIDES = ("left", "right")
SIDE_TO_INDEX = {side: index for index, side in enumerate(SIDES)}
# Exact test list released in HaWoR/hot3d/export_gt.py.  Keep the default
# evaluation pinned to this list instead of silently picking up extra folders
# that may later appear below the raw export root.
HAWOR_TEST_VIDEOS = (
    "P0001_a68492d5",
    "P0001_9b6feab7",
    "P0014_8254f925",
    "P0011_76ea6d47",
    "P0014_84ea2dcc",
    "P0001_8d136980",
    "P0012_476bae57",
    "P0012_130a66e1",
    "P0014_24cb3bf0",
    "P0010_1c9fe708",
    "P0002_2ea9af5b",
    "P0011_11475e24",
    "P0010_0ecbf39f",
    "P0010_160e551c",
    "P0015_42b8b389",
    "P0012_915e71c6",
    "P0002_65085bfc",
    "P0011_47878e48",
    "P0011_cee8fe4f",
    "P0002_016222d1",
    "P0012_d85e10f6",
    "P0012_119de519",
    "P0010_41c4c626",
    "P0012_f7e3880b",
    "P0009_02511c2f",
    "P0011_72efb935",
    "P0010_924e574e",
)
SOURCE_PREDICTION = "ours_diffusion_inpaint_all"
NO_POST_PREDICTION = "ours_diffusion_inpaint_c0_no_post"
BIDIRECTIONAL_PREDICTION = "ours_diffusion_inpaint_c0_bidirectional"
PROTOCOL_NAME = (
    "hawor_raw_oracle_visibility_ours_pred_visible_bidirectional_"
    "seqfirst_scene_packed_bbox_v3"
)
SCHEMA_VERSION = 3


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object in {path}, got {type(value)!r}")
    return value


def save_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_pt(path: Path) -> dict[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, dict):
        raise TypeError(f"Expected dict in {path}, got {type(value)!r}")
    return value


def selected_videos(
    video_root: Path,
    requested: list[str] | None,
    max_videos: int | None,
) -> list[str]:
    available = sorted(path.parent.name for path in video_root.glob("*/anno.pth"))
    if requested:
        missing = sorted(set(requested) - set(available))
        if missing:
            raise FileNotFoundError(f"Unknown HOT3D videos: {missing}")
        videos = list(dict.fromkeys(requested))
    else:
        missing = sorted(set(HAWOR_TEST_VIDEOS) - set(available))
        if missing:
            raise FileNotFoundError(
                "Raw export is missing HaWoR test videos: " + ", ".join(missing)
            )
        videos = list(HAWOR_TEST_VIDEOS)
    if max_videos is not None:
        videos = videos[:max_videos]
    if not videos:
        raise ValueError(f"No HOT3D videos found under {video_root}")
    return videos


def image_paths(video_root: Path, video: str) -> list[Path]:
    result = sorted((video_root / video / "extracted_images").glob("*.jpg"))
    if not result:
        raise FileNotFoundError(video_root / video / "extracted_images/*.jpg")
    return result



def sequence_intrinsics(video_root: Path, video: str) -> torch.Tensor:
    """Return the fixed HOT3D RGB intrinsics for one raw sequence."""
    focal = float((video_root / video / "focal.txt").read_text().strip())
    return torch.tensor(
        [[focal, 0.0, 704.0], [0.0, focal, 704.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )


def command_inventory(args: argparse.Namespace) -> None:
    videos = selected_videos(args.video_root, args.video, args.max_videos)
    rows = []
    for video in videos:
        video_dir = args.video_root / video
        paths = image_paths(args.video_root, video)
        rows.append(
            {
                "video": video,
                "frames": len(paths),
                "video_dir": str(video_dir.resolve()),
                "annotation": str((video_dir / "anno.pth").resolve()),
                "rgb_video": str((video_dir / f"{video}.mp4").resolve()),
            }
        )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source": "HaWoR/hot3d/export_gt.py",
        "video_root": str(args.video_root.resolve()),
        "video_count": len(rows),
        "frame_count": sum(int(row["frames"]) for row in rows),
        "videos": rows,
    }
    save_json(args.output, payload)
    print(
        json.dumps(
            {
                "inventory": str(args.output.resolve()),
                "videos": payload["video_count"],
                "frames": payload["frame_count"],
            },
            indent=2,
        )
    )


def tracks_path(tracks_root: Path, video: str) -> Path:
    return tracks_root / video / "preprocess/preprocess_gtdet_tracks.npy"


def load_annotations(video_root: Path, video: str) -> dict[str, Any]:
    import joblib

    value = joblib.load(video_root / video / "anno.pth")
    if not isinstance(value, dict):
        raise TypeError(f"Unexpected anno.pth payload for {video}: {type(value)!r}")
    return value


def annotation_exists(
    video_root: Path,
    video: str,
    length: int,
) -> torch.Tensor:
    annotations = load_annotations(video_root, video)
    rotations = torch.stack(
        (
            torch.as_tensor(annotations["rot_l"]),
            torch.as_tensor(annotations["rot_r"]),
        ),
        dim=1,
    ).float()
    if rotations.shape[0] < length:
        raise ValueError(
            f"{video}: anno has {rotations.shape[0]} frames, images have {length}"
        )
    return (rotations[:length] != 0).any(dim=-1)


def xyxy_to_center_square(box: Any) -> torch.Tensor:
    flat = torch.as_tensor(np.asarray(box), dtype=torch.float32).reshape(-1)
    if flat.numel() < 4:
        raise ValueError(f"Expected xyxy box, got {flat.tolist()}")
    x1, y1, x2, y2 = flat[:4]
    size = torch.maximum(x2 - x1, y2 - y1)
    if not torch.isfinite(flat[:4]).all() or float(size) <= 0:
        return torch.zeros(3, dtype=torch.float32)
    return torch.stack(((x1 + x2) * 0.5, (y1 + y2) * 0.5, size))


def load_track_arrays(
    tracks_root: Path,
    video: str,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    path = tracks_path(tracks_root, video)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing HaWoR GT-frustum tracks: {path}. Run the tracks stage first."
        )
    raw = np.load(path, allow_pickle=True)
    if isinstance(raw, np.ndarray) and raw.shape == ():
        raw = raw.item()
    if not isinstance(raw, dict):
        raise TypeError(f"Unexpected tracks payload in {path}: {type(raw)!r}")

    visible = torch.zeros(length, 2, dtype=torch.bool)
    boxes = torch.zeros(length, 2, 3, dtype=torch.float32)
    for side_index in range(2):
        records = raw.get(side_index, raw.get(str(side_index)))
        if records is None or len(records) < length:
            raise ValueError(
                f"{video}: side {side_index} track length "
                f"{0 if records is None else len(records)} < {length}"
            )
        for frame, record in enumerate(records[:length]):
            if not bool(record.get("det", False)):
                continue
            box = xyxy_to_center_square(record["det_box"])
            if float(box[2]) <= 0:
                continue
            visible[frame, side_index] = True
            boxes[frame, side_index] = box
    return visible, boxes


def contiguous_ranges(mask: torch.Tensor) -> list[tuple[int, int]]:
    values = torch.as_tensor(mask, dtype=torch.bool).flatten().tolist()
    result: list[tuple[int, int]] = []
    start: int | None = None
    for index, selected in enumerate(values):
        if selected and start is None:
            start = index
        if start is not None and (not selected or index == len(values) - 1):
            end = index + 1 if selected and index == len(values) - 1 else index
            result.append((start, end))
            start = None
    return result


def choose_window(
    *,
    length: int,
    left_anchor: int,
    right_anchor: int,
    max_len: int,
) -> tuple[int, int] | None:
    if not (0 <= left_anchor < right_anchor < length):
        return None
    if right_anchor - left_anchor + 1 > max_len:
        return None
    window_len = min(length, max_len)
    earliest = max(0, right_anchor - window_len + 1)
    latest = min(left_anchor, length - window_len)
    if earliest > latest:
        return None
    preferred = (left_anchor + right_anchor - window_len + 1) // 2
    start = max(earliest, min(preferred, latest))
    end = start + window_len
    if not (start <= left_anchor < right_anchor < end and end <= length):
        raise AssertionError((start, end, left_anchor, right_anchor, length))
    return start, end


def pack_gap_rows(
    gap_rows: list[dict[str, Any]],
    *,
    max_len: int,
) -> list[dict[str, Any]]:
    """Pack every gap that fits together into one model-window forward pass."""
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in gap_rows:
        grouped[str(row["video"])].append(row)

    packed: list[dict[str, Any]] = []
    for video, video_gap_rows in grouped.items():
        source_lengths = {int(row["source_length"]) for row in video_gap_rows}
        if len(source_lengths) != 1:
            raise ValueError(f"{video}: inconsistent source lengths {source_lengths}")
        source_length = source_lengths.pop()
        raw_segments = [
            dict(row["segments"][0])
            for row in video_gap_rows
        ]
        raw_segments.sort(
            key=lambda segment: (
                int(segment["raw_left_anchor"]),
                int(segment["raw_right_anchor"]),
                int(segment["side_index"]),
            )
        )

        segment_groups: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        current_left = 0
        current_right = 0
        for segment in raw_segments:
            left = int(segment["raw_left_anchor"])
            right = int(segment["raw_right_anchor"])
            candidate_left = min(current_left, left) if current else left
            candidate_right = max(current_right, right) if current else right
            if current and candidate_right - candidate_left + 1 > max_len:
                segment_groups.append(current)
                current = []
                candidate_left = left
                candidate_right = right
            current.append(segment)
            current_left = candidate_left
            current_right = candidate_right
        if current:
            segment_groups.append(current)

        for raw_group in segment_groups:
            group_left = min(int(segment["raw_left_anchor"]) for segment in raw_group)
            group_right = max(int(segment["raw_right_anchor"]) for segment in raw_group)
            window = choose_window(
                length=source_length,
                left_anchor=group_left,
                right_anchor=group_right,
                max_len=max_len,
            )
            if window is None:
                raise AssertionError(
                    f"{video}: packed anchor span [{group_left}, {group_right}] "
                    f"does not fit max_len={max_len}"
                )
            window_start, window_end = window
            local_segments = []
            frames = []
            for raw_segment in raw_group:
                segment = dict(raw_segment)
                segment["start"] = int(segment["raw_start"]) - window_start
                segment["end_exclusive"] = (
                    int(segment["raw_end_exclusive"]) - window_start
                )
                segment["left_anchor"] = (
                    int(segment["raw_left_anchor"]) - window_start
                )
                segment["right_anchor"] = (
                    int(segment["raw_right_anchor"]) - window_start
                )
                local_segments.append(segment)
                frames.extend(
                    {
                        "frame_offset": frame - window_start,
                        "raw_frame": frame,
                        "side_index": int(segment["side_index"]),
                        "side": str(segment["side"]),
                    }
                    for frame in range(
                        int(segment["raw_start"]),
                        int(segment["raw_end_exclusive"]),
                    )
                )
            side_indices = {int(segment["side_index"]) for segment in local_segments}
            side_names = {str(segment["side"]) for segment in local_segments}
            packed.append(
                {
                    "seq": "",
                    "video": video,
                    "hot3d_sequence_id": video,
                    "side": next(iter(side_names)) if len(side_names) == 1 else "both",
                    "side_index": (
                        next(iter(side_indices)) if len(side_indices) == 1 else -1
                    ),
                    "source_length": source_length,
                    "length": window_end - window_start,
                    "window_start": window_start,
                    "window_end_exclusive": window_end,
                    "gap_count": len(local_segments),
                    "gap_length": sum(
                        int(segment["length"]) for segment in local_segments
                    ),
                    "max_gap_length": max(
                        int(segment["length"]) for segment in local_segments
                    ),
                    "segments": local_segments,
                    "frames": frames,
                }
            )

    for task_index, row in enumerate(packed):
        row["seq"] = str(task_index)
    return packed


def command_manifest(args: argparse.Namespace) -> None:
    if args.max_len < 3:
        raise ValueError("--max-len must be at least 3")
    if not 1 <= args.max_gap <= args.max_len - 2:
        raise ValueError("--max-gap must be in [1, max-len-2] for two anchors")
    sides = SIDES if args.hand == "both" else (args.hand,)
    videos = selected_videos(args.video_root, args.video, args.max_videos)
    rows: list[dict[str, Any]] = []
    video_rows: list[dict[str, Any]] = []
    skipped: defaultdict[str, int] = defaultdict(int)

    stop = False
    for video in videos:
        paths = image_paths(args.video_root, video)
        length = len(paths)
        exists = annotation_exists(args.video_root, video, length)
        visible, _ = load_track_arrays(args.tracks_root, video, length)
        visible &= exists
        before = len(rows)
        invisible_segments = 0
        invisible_frames = 0
        for side in sides:
            side_index = SIDE_TO_INDEX[side]
            target = exists[:, side_index] & ~visible[:, side_index]
            for start, end in contiguous_ranges(target):
                invisible_segments += 1
                invisible_frames += end - start
                if end - start > args.max_gap:
                    skipped["gap_too_long"] += 1
                    continue
                left_anchor = start - 1
                right_anchor = end
                if left_anchor < 0 or right_anchor >= length:
                    skipped["edge_gap"] += 1
                    continue
                if not (
                    bool(visible[left_anchor, side_index])
                    and bool(visible[right_anchor, side_index])
                ):
                    skipped["missing_immediate_two_anchor"] += 1
                    continue
                window = choose_window(
                    length=length,
                    left_anchor=left_anchor,
                    right_anchor=right_anchor,
                    max_len=args.max_len,
                )
                if window is None:
                    skipped["does_not_fit_window"] += 1
                    continue
                window_start, window_end = window
                local_start = start - window_start
                local_end = end - window_start
                task_id = str(len(rows))
                segment = {
                    "start": local_start,
                    "end_exclusive": local_end,
                    "side_index": side_index,
                    "side": side,
                    "length": end - start,
                    "left_anchor": left_anchor - window_start,
                    "right_anchor": right_anchor - window_start,
                    "raw_start": start,
                    "raw_end_exclusive": end,
                    "raw_left_anchor": left_anchor,
                    "raw_right_anchor": right_anchor,
                }
                rows.append(
                    {
                        "seq": task_id,
                        "video": video,
                        "hot3d_sequence_id": video,
                        "side": side,
                        "side_index": side_index,
                        "source_length": length,
                        "length": window_end - window_start,
                        "window_start": window_start,
                        "window_end_exclusive": window_end,
                        "gap_length": end - start,
                        "segments": [segment],
                        "frames": [
                            {
                                "frame_offset": frame - window_start,
                                "raw_frame": frame,
                                "side_index": side_index,
                                "side": side,
                            }
                            for frame in range(start, end)
                        ],
                    }
                )
                if args.limit is not None and len(rows) >= args.limit:
                    stop = True
                    break
            if stop:
                break
        video_rows.append(
            {
                "video": video,
                "frames": length,
                "tasks": len(rows) - before,
                "raw_invisible_segments": invisible_segments,
                "raw_invisible_hand_frames": invisible_frames,
            }
        )
        if stop:
            break


    gap_rows = rows
    rows = pack_gap_rows(gap_rows, max_len=args.max_len)
    window_counts: defaultdict[str, int] = defaultdict(int)
    gap_counts: defaultdict[str, int] = defaultdict(int)
    for row in rows:
        window_counts[str(row["video"])] += 1
        gap_counts[str(row["video"])] += len(row["segments"])
    for video_row in video_rows:
        video = str(video_row["video"])
        video_row["tasks"] = window_counts[video]
        video_row["model_windows"] = window_counts[video]
        video_row["evaluable_gaps"] = gap_counts[video]

    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL_NAME,
        "protocol_definition": {
            "visibility": (
                "HaWoR GT-frustum detector: >=2 projected GT MANO21 joints in image"
            ),
            "visual_bbox": BBOX_SOURCES[args.bbox_mode],
            "visible_mano": "Ours regression prediction; never GT MANO",
            "missing_mano": (
                "Ours DDIM motion diffusion with left/right predicted-visible "
                "anchors and smoothstep C0/SO(3) blending"
            ),
            "gt_mano": "metrics and visualization only",
            "camera": "HOT3D GT world-to-camera",
            "scene": (
                "raw full-sequence frame 0 RGB plus DA3 XYZ; shared by all windows"
            ),
        },
        "video_root": str(args.video_root.resolve()),
        "tracks_root": str(args.tracks_root.resolve()),
        "hawor_test_videos": list(HAWOR_TEST_VIDEOS),
        "hand": args.hand,
        "bbox_mode": args.bbox_mode,
        "max_len": args.max_len,
        "max_gap": args.max_gap,
        "model_forward_unit": "one packed 120-frame window with all missing spans",
        "video_count": len(video_rows),
        "task_count": len(rows),
        "gap_count": sum(len(row["segments"]) for row in rows),
        "target_hand_frames": sum(int(row["gap_length"]) for row in rows),
        "skipped_segments": dict(sorted(skipped.items())),
        "videos": video_rows,
        "sequences": rows,
    }
    save_json(args.output, payload)
    print(
        json.dumps(
            {
                "manifest": str(args.output.resolve()),
                "videos": payload["video_count"],
                "tasks": payload["task_count"],
                "gaps": payload["gap_count"],
                "target_hand_frames": payload["target_hand_frames"],
                "skipped": payload["skipped_segments"],
            },
            indent=2,
        )
    )


def rows_by_video(
    manifest: dict[str, Any],
    requested: list[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    requested_set = set(requested or [])
    for row in manifest["sequences"]:
        video = str(row["video"])
        if requested_set and video not in requested_set:
            continue
        grouped[video].append(row)
    missing = requested_set - set(grouped)
    if missing:
        raise KeyError(f"Videos absent from manifest: {sorted(missing)}")
    return dict(grouped)


def manifest_bbox_mode(manifest: dict[str, Any]) -> str:
    # Manifests written before the explicit bbox protocol used HaWoR-clipped boxes.
    mode = str(manifest.get("bbox_mode", BBOX_MODE_HAWOR_CLIPPED))
    if mode not in BBOX_MODES:
        raise ValueError(f"Unsupported manifest bbox_mode={mode!r}")
    return mode


def selected_window_frames(rows: list[dict[str, Any]]) -> list[int]:
    return sorted(
        {
            frame
            for row in rows
            for frame in range(
                int(row["window_start"]),
                int(row["window_end_exclusive"]),
            )
        }
    )


def amodal_square_boxes(
    points_c: torch.Tensor,
    K: torch.Tensor,
    *,
    expansion: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project full MANO21 geometry without image clipping, matching Ours GT boxes."""
    points = torch.as_tensor(points_c).detach().cpu().float()
    intrinsics = torch.as_tensor(K).detach().cpu().float()
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"Expected points_c (F,N,3), got {tuple(points.shape)}")
    if tuple(intrinsics.shape) != (3, 3):
        raise ValueError(f"Expected K (3,3), got {tuple(intrinsics.shape)}")
    if expansion <= 0:
        raise ValueError("bbox expansion must be positive")
    homogeneous = torch.einsum("ij,fnj->fni", intrinsics, points)
    depth = points[..., 2]
    uv = homogeneous[..., :2] / homogeneous[..., 2:].clamp_min(1e-8)
    point_valid = (
        torch.isfinite(points).all(dim=-1)
        & torch.isfinite(uv).all(dim=-1)
        & (depth > 1e-6)
    )
    valid = point_valid.all(dim=-1)
    minimum = uv.amin(dim=1)
    maximum = uv.amax(dim=1)
    size = (maximum - minimum).amax(dim=-1) * float(expansion)
    boxes = torch.stack(
        (
            (minimum[:, 0] + maximum[:, 0]) * 0.5,
            (minimum[:, 1] + maximum[:, 1]) * 0.5,
            size,
        ),
        dim=-1,
    )
    valid &= torch.isfinite(boxes).all(dim=-1) & (size > 0)
    boxes[~valid] = 0
    return boxes.float(), valid.bool()


def bbox_cache_errors(
    cache: dict[str, Any],
    video: str,
    expected_frames: list[int] | None = None,
) -> list[str]:
    errors: list[str] = []
    if str(cache.get("video", "")) != video:
        errors.append(f"video={cache.get('video')!r}, expected {video!r}")
    if str(cache.get("bbox_mode", "")) != BBOX_MODE_OURS_AMODAL:
        errors.append(
            f"bbox_mode={cache.get('bbox_mode')!r}, expected "
            f"{BBOX_MODE_OURS_AMODAL!r}"
        )
    indices = torch.as_tensor(cache.get("frame_indices", [])).long()
    boxes = torch.as_tensor(cache.get("bbx_xys", [])).float()
    visible = torch.as_tensor(cache.get("reference_visible_mask", [])).bool()
    if indices.ndim != 1:
        errors.append(f"frame_indices shape={tuple(indices.shape)}, expected (F,)")
    if boxes.ndim != 3 or tuple(boxes.shape[1:]) != (2, 3):
        errors.append(f"bbx_xys shape={tuple(boxes.shape)}, expected (F,2,3)")
    if visible.ndim != 2 or tuple(visible.shape[1:]) != (2,):
        errors.append(
            f"reference_visible_mask shape={tuple(visible.shape)}, expected (F,2)"
        )
    if (
        indices.ndim == 1
        and boxes.ndim == 3
        and visible.ndim == 2
        and not (len(indices) == len(boxes) == len(visible))
    ):
        errors.append("bbox cache arrays have inconsistent frame counts")
    if expected_frames is not None and indices.ndim == 1:
        if indices.tolist() != [int(frame) for frame in expected_frames]:
            errors.append("frame_indices do not match packed manifest windows")
    if boxes.ndim == 3 and visible.ndim == 2 and len(boxes) == len(visible):
        valid_box = torch.isfinite(boxes).all(dim=-1) & (boxes[..., 2] > 0)
        if not torch.equal(valid_box, visible):
            errors.append("positive amodal boxes do not exactly match reference visibility")
        if bool(boxes[~visible].ne(0).any()):
            errors.append("non-visible bbox slots must be zero")
    return errors


def command_bbox(args: argparse.Namespace) -> None:
    """Cache Ours-compatible amodal GT boxes while preserving HaWoR visibility."""
    from script.eval_metrics.probe_hot3d_invisible_masks import RawManoRuntime

    manifest = load_json(args.manifest)
    mode = manifest_bbox_mode(manifest)
    grouped = rows_by_video(manifest, args.video)
    if args.max_videos is not None:
        grouped = dict(list(grouped.items())[: args.max_videos])
    if mode == BBOX_MODE_HAWOR_CLIPPED:
        print(
            json.dumps(
                {
                    "bbox_mode": mode,
                    "bbox_cache_required": False,
                    "videos": len(grouped),
                },
                indent=2,
            )
        )
        return

    if abs(float(args.expansion) - 1.5) > 1e-8:
        raise ValueError(
            "ours_amodal_gt is the canonical Ours box and requires --expansion 1.5"
        )
    runtime = RawManoRuntime(args.mano_assets_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for index, (video, rows) in enumerate(grouped.items(), start=1):
        frame_indices = selected_window_frames(rows)
        output = args.output_root / f"{video}.pt"
        if output.is_file() and not args.force:
            cache = load_pt(output)
            errors = bbox_cache_errors(cache, video, frame_indices)
            if errors:
                raise RuntimeError(f"Invalid amodal bbox cache {output}: {errors}")
            summary = dict(cache.get("stats", {}), video=video, reused=True)
            summaries.append(summary)
            print(f"[bbox {index}/{len(grouped)}] reuse {output}", flush=True)
            continue

        paths = image_paths(args.video_root, video)
        source_length = len(paths)
        visible, hawor_boxes = load_track_arrays(
            args.tracks_root, video, source_length
        )
        selected = torch.as_tensor(frame_indices, dtype=torch.long)
        selected_visible = visible.index_select(0, selected)
        selected_hawor_boxes = hawor_boxes.index_select(0, selected)
        annotations = load_annotations(args.video_root, video)
        t_w2c = load_raw_camera(args.video_root, video).index_select(0, selected)
        K = sequence_intrinsics(args.video_root, video)
        boxes = torch.zeros(len(frame_indices), 2, 3, dtype=torch.float32)
        geometry_valid = torch.zeros(len(frame_indices), 2, dtype=torch.bool)
        for side_index, side in enumerate(SIDES):
            gt_world = gt_world_geometry(
                runtime, annotations, side, frame_indices
            )
            joints_c = transform_world_points(gt_world["joints"], t_w2c)
            side_boxes, side_valid = amodal_square_boxes(
                joints_c, K, expansion=args.expansion
            )
            geometry_valid[:, side_index] = side_valid
            missing = selected_visible[:, side_index] & ~side_valid
            if bool(missing.any()):
                bad = selected[missing].tolist()[:8]
                raise RuntimeError(
                    f"{video} {side}: {int(missing.sum())} HaWoR-visible frames "
                    f"lack a valid amodal MANO21 projection, examples={bad}"
                )
            boxes[:, side_index] = side_boxes
        boxes[~selected_visible] = 0
        valid_box = torch.isfinite(boxes).all(dim=-1) & (boxes[..., 2] > 0)
        if not torch.equal(valid_box, selected_visible):
            raise AssertionError(f"{video}: amodal bbox mask changed HaWoR visibility")

        chosen = selected_visible
        center_shift = torch.linalg.norm(
            boxes[..., :2] - selected_hawor_boxes[..., :2], dim=-1
        )[chosen]
        size_ratio = (
            boxes[..., 2] / selected_hawor_boxes[..., 2].clamp_min(1e-8)
        )[chosen]
        half = boxes[..., 2] * 0.5
        partly_outside = (
            (boxes[..., 0] - half < 0)
            | (boxes[..., 1] - half < 0)
            | (boxes[..., 0] + half > 1408)
            | (boxes[..., 1] + half > 1408)
        ) & chosen
        center_outside = (
            (boxes[..., 0] < 0)
            | (boxes[..., 0] >= 1408)
            | (boxes[..., 1] < 0)
            | (boxes[..., 1] >= 1408)
        ) & chosen
        stats = {
            "selected_frames": len(frame_indices),
            "visible_hands": int(chosen.sum()),
            "partly_outside_hands": int(partly_outside.sum()),
            "center_outside_hands": int(center_outside.sum()),
            "median_center_shift_from_hawor_px": (
                float(center_shift.median()) if center_shift.numel() else None
            ),
            "median_size_ratio_to_hawor": (
                float(size_ratio.median()) if size_ratio.numel() else None
            ),
        }
        payload = {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL_NAME,
            "video": video,
            "source_length": source_length,
            "frame_indices": selected,
            "reference_visible_mask": selected_visible,
            "bbx_xys": boxes,
            "bbox_mode": mode,
            "bbox_source": BBOX_SOURCES[mode],
            "bbox_expansion": float(args.expansion),
            "gt_derived_visual_crop": True,
            "stats": stats,
        }
        errors = bbox_cache_errors(payload, video, frame_indices)
        if errors:
            raise RuntimeError(f"Generated invalid bbox cache for {video}: {errors}")
        torch.save(payload, output)
        summaries.append(dict(stats, video=video, reused=False))
        print(
            f"[bbox {index}/{len(grouped)}] {video} "
            f"visible={stats['visible_hands']} -> {output}",
            flush=True,
        )

    save_json(
        args.output_root / "summary.json",
        {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL_NAME,
            "manifest": str(args.manifest.resolve()),
            "bbox_mode": mode,
            "bbox_source": BBOX_SOURCES[mode],
            "video_count": len(grouped),
            "videos": summaries,
        },
    )
    print(f"bbox_root={args.output_root.resolve()} videos={len(grouped)}")


def scene_cache_errors(cache: dict[str, Any], video: str) -> list[str]:
    """Validate that a cache is the one static scene for raw sequence frame 0."""
    errors: list[str] = []
    if str(cache.get("video", "")) != video:
        errors.append(f"video={cache.get('video')!r}, expected {video!r}")
    if int(cache.get("raw_frame", -1)) != 0:
        errors.append(f"raw_frame={cache.get('raw_frame')!r}, expected 0")
    if str(cache.get("scene_scope", "")) != "raw_sequence":
        errors.append(
            f"scene_scope={cache.get('scene_scope')!r}, expected 'raw_sequence'"
        )
    for key in ("first_img", "xyzmap"):
        if key not in cache:
            errors.append(f"missing {key}")
            continue
        value = torch.as_tensor(cache[key])
        if value.ndim != 3 or value.shape[-1] != 3:
            errors.append(f"{key} shape={tuple(value.shape)}, expected HxWx3")
    if "first_img" in cache and torch.as_tensor(cache["first_img"]).dtype != torch.uint8:
        errors.append("first_img must be uint8 RGB")
    if "xyzmap" in cache:
        xyzmap = torch.as_tensor(cache["xyzmap"]).float()
        if not bool(torch.isfinite(xyzmap).all()):
            errors.append("xyzmap contains non-finite values")
        elif not bool((xyzmap[..., 2] > 0).any()):
            errors.append("xyzmap has no positive depth")
    if "first_img" in cache and "xyzmap" in cache:
        first_img = torch.as_tensor(cache["first_img"])
        xyzmap = torch.as_tensor(cache["xyzmap"])
        if tuple(first_img.shape[:2]) != tuple(xyzmap.shape[:2]):
            errors.append(
                f"scene RGB/XYZ size mismatch {tuple(first_img.shape[:2])} vs "
                f"{tuple(xyzmap.shape[:2])}"
            )
    return errors


def command_scene(args: argparse.Namespace) -> None:
    """Infer one DA3 scene from raw frame 0 for each selected full sequence."""
    from model.online_da3 import build_da3_runtime, infer_scene_from_paths

    manifest = load_json(args.manifest)
    grouped = rows_by_video(manifest, args.video)
    videos = list(grouped)
    if args.max_videos is not None:
        videos = videos[: args.max_videos]
    if not videos:
        raise ValueError("No manifest videos selected for scene inference")

    args.output_root.mkdir(parents=True, exist_ok=True)
    pending: list[str] = []
    summaries: list[dict[str, Any]] = []
    for video in videos:
        output = args.output_root / f"{video}.pt"
        if output.is_file() and not args.force:
            cache = load_pt(output)
            errors = scene_cache_errors(cache, video)
            if errors:
                raise RuntimeError(f"Invalid scene cache {output}: {errors}")
            xyzmap = torch.as_tensor(cache["xyzmap"]).float()
            summaries.append(
                {
                    "video": video,
                    "raw_frame": 0,
                    "reused": True,
                    "height": int(xyzmap.shape[0]),
                    "width": int(xyzmap.shape[1]),
                    "positive_depth_pixels": int((xyzmap[..., 2] > 0).sum()),
                }
            )
        else:
            pending.append(video)

    runtime = None
    if pending:
        runtime = build_da3_runtime(
            da3_root=args.da3_root,
            checkpoint=args.checkpoint,
            device=args.device,
        )
    for index, video in enumerate(pending, start=1):
        paths = image_paths(args.video_root, video)
        frame0 = paths[0]
        K = sequence_intrinsics(args.video_root, video)
        with torch.no_grad():
            inferred = infer_scene_from_paths(
                [[str(frame0)]],
                K[None],
                runtime=runtime,
                process_res=args.process_res,
                process_res_method=args.process_res_method,
                decode_workers=args.decode_workers,
                inference_batch_size=1,
            )
        first_img = torch.as_tensor(inferred["scene_first_img"])[0].cpu().to(
            dtype=torch.uint8
        )
        xyzmap = torch.as_tensor(inferred["scene_xyzmap"])[0].cpu().float()
        payload = {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL_NAME,
            "video": video,
            "scene_scope": "raw_sequence",
            "raw_frame": 0,
            "image_path": str(frame0.resolve()),
            "K_fullimg": K,
            "first_img": first_img,
            "xyzmap": xyzmap,
            "K_depth": torch.as_tensor(inferred["scene_K_depth"])[0].cpu().float(),
            "depth": torch.as_tensor(inferred["scene_depth"])[0].cpu().float(),
            "da3_root": str(args.da3_root.resolve()),
            "da3_checkpoint": str(args.checkpoint.resolve()),
            "process_res": int(args.process_res),
            "process_res_method": str(args.process_res_method),
        }
        errors = scene_cache_errors(payload, video)
        if errors:
            raise RuntimeError(f"Generated invalid scene for {video}: {errors}")
        output = args.output_root / f"{video}.pt"
        torch.save(payload, output)
        summary = {
            "video": video,
            "raw_frame": 0,
            "reused": False,
            "height": int(xyzmap.shape[0]),
            "width": int(xyzmap.shape[1]),
            "positive_depth_pixels": int((xyzmap[..., 2] > 0).sum()),
        }
        summaries.append(summary)
        print(
            f"[scene {index}/{len(pending)}] {video} raw_frame=0 -> {output}",
            flush=True,
        )
    save_json(
        args.output_root / "summary.json",
        {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL_NAME,
            "scene_scope": "raw_sequence",
            "raw_frame": 0,
            "video_count": len(videos),
            "videos": sorted(summaries, key=lambda row: videos.index(row["video"])),
        },
    )
    print(f"scene_root={args.output_root.resolve()} videos={len(videos)}")


def command_encode(args: argparse.Namespace) -> None:
    executable = Path(sys.executable).resolve().as_posix()
    supported_env = any(
        marker in executable for marker in ("/envs/hamer/", "/envs/handflow/")
    )
    if not args.allow_non_hamer_env and not supported_env:
        raise RuntimeError(
            "HaMeR encoding must run in the hamer or handflow environment; got "
            f"{sys.executable}. Pass --allow-non-hamer-env only for an explicit "
            "environment-recovery experiment."
        )
    from hamer.encode_imgseq import (
        build_hamer_runtime,
        encode_batch_from_bbx_paths,
    )

    manifest = load_json(args.manifest)
    bbox_mode = manifest_bbox_mode(manifest)
    grouped = rows_by_video(manifest, args.video)
    if args.max_videos is not None:
        grouped = dict(list(grouped.items())[: args.max_videos])
    runtime = build_hamer_runtime(
        checkpoint=str(args.checkpoint),
        with_detector=False,
        device=args.device,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for index, (video, rows) in enumerate(grouped.items(), start=1):
        output = args.output_root / f"{video}.pt"
        if output.is_file() and not args.force:
            cached = load_pt(output)
            cached_mode = str(
                cached.get("bbox_mode", BBOX_MODE_HAWOR_CLIPPED)
            )
            if cached_mode != bbox_mode:
                raise RuntimeError(
                    f"{output}: bbox_mode={cached_mode!r}, expected {bbox_mode!r}; "
                    "use a separate output root or pass --force"
                )
            summaries.append(dict(cached.get("stats", {}), video=video, reused=True))
            print(f"[hamer {index}/{len(grouped)}] reuse {output}", flush=True)
            continue
        paths = image_paths(args.video_root, video)
        length = len(paths)
        visible, hawor_boxes = load_track_arrays(
            args.tracks_root, video, length
        )
        frame_indices = selected_window_frames(rows)
        selected = torch.as_tensor(frame_indices, dtype=torch.long)
        requested_mask = visible.index_select(0, selected)
        if bbox_mode == BBOX_MODE_OURS_AMODAL:
            bbox_path = args.bbox_root / f"{video}.pt"
            if not bbox_path.is_file():
                raise FileNotFoundError(
                    f"Missing Ours-compatible bbox cache: {bbox_path}. "
                    "Run the bbox stage first."
                )
            bbox_cache = load_pt(bbox_path)
            errors = bbox_cache_errors(bbox_cache, video, frame_indices)
            if errors:
                raise RuntimeError(f"Invalid bbox cache {bbox_path}: {errors}")
            cached_visible = torch.as_tensor(
                bbox_cache["reference_visible_mask"]
            ).bool()
            if not torch.equal(cached_visible, requested_mask):
                raise RuntimeError(
                    f"{video}: bbox cache changed HaWoR reference visibility"
                )
            selected_boxes = torch.as_tensor(
                bbox_cache["bbx_xys"]
            ).float()
            bbox_source = str(bbox_cache["bbox_source"])
        else:
            selected_boxes = hawor_boxes.index_select(0, selected)
            bbox_source = BBOX_SOURCES[bbox_mode]
        features, encoded_mask, stats = encode_batch_from_bbx_paths(
            [[str(paths[frame]) for frame in frame_indices]],
            selected_boxes[None],
            requested_mask[None],
            [args.rescale_factor],
            runtime=runtime,
            batch_size=args.batch_size,
            preprocess_backend=args.preprocess_backend,
            gaussian_mode=args.gaussian_mode,
            temporal_stride=args.temporal_stride,
            amp_dtype=args.amp_dtype,
        )
        features = features[0].detach().cpu().float()
        encoded_mask = encoded_mask[0].detach().cpu().bool()
        expected_shape = (len(frame_indices), 2, 1024)
        if tuple(features.shape) != expected_shape:
            raise ValueError(
                f"{video}: HaMeR feature shape {tuple(features.shape)} != "
                f"{expected_shape}"
            )
        if tuple(encoded_mask.shape) != expected_shape[:2]:
            raise ValueError(
                f"{video}: encoded mask shape {tuple(encoded_mask.shape)} != "
                f"{expected_shape[:2]}"
            )
        missing = requested_mask & ~encoded_mask
        if bool(missing.any()):
            raise RuntimeError(
                f"{video}: HaMeR failed to encode {int(missing.sum())} requested hands"
            )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL_NAME,
            "video": video,
            "source_length": length,
            "frame_indices": selected,
            "f_imgseq": features,
            "encoded_mask": encoded_mask,
            "reference_visible_mask": requested_mask,
            "bbx_xys": selected_boxes,
            "hamer_checkpoint": str(args.checkpoint.resolve()),
            "feature_dim": 1024,
            "hamer_rescale_factor": float(args.rescale_factor),
            "bbox_mode": bbox_mode,
            "bbox_source": bbox_source,
            "gt_derived_visual_crop": True,
            "stats": stats,
        }
        torch.save(payload, output)
        summaries.append(dict(stats, video=video, reused=False))
        print(
            f"[hamer {index}/{len(grouped)}] {video} "
            f"encoded={stats['encoded_hands']} -> {output}",
            flush=True,
        )
    save_json(
        args.output_root / "summary.json",
        {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL_NAME,
            "manifest": str(args.manifest.resolve()),
            "videos": summaries,
        },
    )


def load_raw_camera(video_root: Path, video: str) -> torch.Tensor:
    video_dir = video_root / video
    with (video_dir / "head_pose.pkl").open("rb") as handle:
        head_to_world = torch.as_tensor(pickle.load(handle)).float()
    with (video_dir / "ego_extrinsics.pkl").open("rb") as handle:
        camera_to_head = torch.as_tensor(pickle.load(handle)).float()
    if head_to_world.shape != camera_to_head.shape:
        raise ValueError(
            f"{video}: camera array mismatch {head_to_world.shape} vs "
            f"{camera_to_head.shape}"
        )
    rotate_90 = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    camera_to_world = head_to_world @ camera_to_head @ rotate_90
    return torch.linalg.inv(camera_to_world).float()


def cache_window(
    cache: dict[str, Any],
    window_start: int,
    window_end: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cached_indices = torch.as_tensor(cache["frame_indices"]).long().tolist()
    lookup = {frame: index for index, frame in enumerate(cached_indices)}
    raw_indices = list(range(window_start, window_end))
    try:
        offsets = torch.as_tensor([lookup[frame] for frame in raw_indices]).long()
    except KeyError as error:
        raise KeyError(
            f"Feature cache {cache.get('video')} lacks raw frame {error.args[0]}"
        ) from error
    return (
        torch.as_tensor(cache["f_imgseq"]).float().index_select(0, offsets),
        torch.as_tensor(cache["encoded_mask"]).bool().index_select(0, offsets),
        torch.as_tensor(cache["reference_visible_mask"]).bool().index_select(0, offsets),
        torch.as_tensor(cache["bbx_xys"]).float().index_select(0, offsets),
    )


def build_placeholder_mano(length: int) -> dict[str, torch.Tensor]:
    return {
        "global_orient": torch.zeros(length, 2, 3, dtype=torch.float32),
        "pose": torch.zeros(length, 2, 45, dtype=torch.float32),
        "shape": torch.zeros(length, 2, 10, dtype=torch.float32),
        "transl": torch.zeros(length, 2, 3, dtype=torch.float32),
    }


def materialize_one(
    *,
    row: dict[str, Any],
    video_root: Path,
    feature_root: Path,
    scene_root: Path,
    samples_root: Path,
    camera_cache: dict[str, torch.Tensor],
    exists_cache: dict[str, torch.Tensor],
    scene_cache: dict[str, dict[str, Any]],
    force: bool,
) -> Path:
    from dataset.utils import (
        compute_cam_angvel,
        compute_cam_tvel,
        get_R_c2gv,
        normalize_T_w2c,
    )

    seq = str(row["seq"])
    output = samples_root / f"seq_{seq}" / "sample.pt"
    if output.is_file() and not force:
        return output
    video = str(row["video"])
    if video not in scene_cache:
        scene_path = scene_root / f"{video}.pt"
        if not scene_path.is_file():
            raise FileNotFoundError(
                f"Missing sequence-frame-0 scene cache: {scene_path}. Run scene stage."
            )
        loaded_scene = load_pt(scene_path)
        errors = scene_cache_errors(loaded_scene, video)
        if errors:
            raise RuntimeError(f"Invalid scene cache {scene_path}: {errors}")
        scene_cache[video] = loaded_scene
    scene = scene_cache[video]
    start = int(row["window_start"])
    end = int(row["window_end_exclusive"])
    length = end - start
    cache = load_pt(feature_root / f"{video}.pt")
    bbox_mode = str(cache.get("bbox_mode", BBOX_MODE_HAWOR_CLIPPED))
    if bbox_mode not in BBOX_MODES:
        raise RuntimeError(
            f"{video}: feature cache has unsupported bbox_mode={bbox_mode!r}"
        )
    bbox_source = str(cache.get("bbox_source", BBOX_SOURCES[bbox_mode]))
    if bbox_source != BBOX_SOURCES[bbox_mode]:
        raise RuntimeError(
            f"{video}: bbox_source={bbox_source!r} does not match "
            f"bbox_mode={bbox_mode!r}"
        )
    f_imgseq, encoded, reference_visible, bbx_xys = cache_window(
        cache, start, end
    )
    active = encoded & reference_visible
    f_imgseq[~active] = 0
    bbx_xys[~active] = 0

    segments = list(row["segments"])
    if not segments:
        raise ValueError(f"seq_{seq}: packed window has no target gaps")
    for segment in segments:
        side_index = int(segment["side_index"])
        gap_start = int(segment["start"])
        gap_end = int(segment["end_exclusive"])
        left_anchor = int(segment["left_anchor"])
        right_anchor = int(segment["right_anchor"])
        if bool(active[gap_start:gap_end, side_index].any()):
            raise AssertionError(
                f"seq_{seq}: target [{gap_start},{gap_end}) still has visual input"
            )
        if not (
            bool(active[left_anchor, side_index])
            and bool(active[right_anchor, side_index])
        ):
            raise RuntimeError(
                f"seq_{seq}: gap [{gap_start},{gap_end}) lacks a visible anchor"
            )

    if video not in camera_cache:
        camera_cache[video] = load_raw_camera(video_root, video)
    if video not in exists_cache:
        exists_cache[video] = annotation_exists(
            video_root, video, int(row["source_length"])
        )
    t_w2c_raw = camera_cache[video][start:end].clone()
    hand_valid = exists_cache[video][start:end].clone()
    t_w2c = normalize_T_w2c(t_w2c_raw)
    K = sequence_intrinsics(video_root, video)
    raw_paths = image_paths(video_root, video)[start:end]
    missing_mask = hand_valid & ~reference_visible
    placeholder_c = build_placeholder_mano(length)
    placeholder_w = {key: value.clone() for key, value in placeholder_c.items()}
    sample = {
        "schema_version": SCHEMA_VERSION,
        "dataset_schema_version": "hawor_raw_ours_no_gt_mano_seqfirst_scene_bbox_v3",
        "dataset_id": "hot3d",
        "split": "test",
        "length": length,
        "image_paths": [str(path) for path in raw_paths],
        "image_width": 1408,
        "image_height": 1408,
        "K_fullimg": K,
        "first_img": torch.as_tensor(scene["first_img"]).clone(),
        "xyzmap": torch.as_tensor(scene["xyzmap"]).clone().float(),
        "T_w2c_raw": t_w2c_raw,
        "T_w2c": t_w2c,
        "R_c2gv": get_R_c2gv(t_w2c_raw[:, :3, :3]),
        "gravity_vec": torch.tensor([0.0, 0.0, -1.0]),
        "cam_angvel": compute_cam_angvel(t_w2c[:, :3, :3]),
        "cam_tvel": compute_cam_tvel(t_w2c[:, :3, 3]),
        "bbx_xys": bbx_xys,
        "f_imgseq": f_imgseq,
        "kp2d": torch.zeros(length, 2, 21, 3, dtype=torch.float32),
        "mano_params_c": placeholder_c,
        "mano_params_w": placeholder_w,
        "contains_f_imgseq": True,
        "contains_imgseq": False,
        "has_text": torch.tensor(False),
        "caption": [""],
        "condition_mask": {
            "has_2d_mask": torch.zeros(length, dtype=torch.bool),
            "has_cam_mask": torch.zeros(length, dtype=torch.bool),
            "has_scene_mask": torch.ones(length, dtype=torch.bool),
        },
        "mask": {
            "valid": torch.tensor(True),
            "hand_valid_mask": hand_valid,
            "has_img_mask": torch.ones(length, dtype=torch.bool),
            "has_bbx_mask": active,
            "has_f_imgseq_mask": active,
            "reference_has_bbx_mask": reference_visible,
            "has_mano": torch.tensor(False),
            "has_mano0_mask": torch.zeros(2, dtype=torch.bool),
        },
        "strict_missing_mask": missing_mask,
        "raw_inference_protocol": {
            "name": PROTOCOL_NAME,
            "visible_mano_source": "ours_regression_prediction",
            "missing_motion_source": "ours_diffusion",
            "gt_mano_in_model_input": False,
            "mano_target_payload": "all-zero shape-only placeholder",
            "mano0_condition_enabled": False,
            "visibility_source": "hawor_gt_frustum",
            "bbox_mode": bbox_mode,
            "bbox_source": bbox_source,
            "gt_derived_visual_crop": bool(
                cache.get("gt_derived_visual_crop", True)
            ),
            "gt_mano_parameter_tensor_in_model_input": False,
            "camera_source": "hot3d_gt",
            "scene_source": "raw_sequence_frame0_rgb_plus_da3_xyz",
            "scene_scope": "raw_sequence",
            "scene_sequence_id": video,
            "scene_raw_frame": 0,
        },
        "meta": {
            "dataset_id": "hot3d",
            "hot3d_sequence_id": video,
            "sequence_id": video,
            "seq_idx": int(seq),
            "task_id": seq,
            "length": length,
            "source_length": int(row["source_length"]),
            "window_start": start,
            "window_end": end,
            "raw_frame_start": start,
            "raw_frame_end": end - 1,
            "raw_frame_ids": torch.arange(start, end, dtype=torch.long),
            "target_side": str(row["side"]),
            "target_gap_count": len(segments),
            "target_segments": [dict(segment) for segment in segments],
            "scene_sequence_id": video,
            "scene_raw_frame": 0,
            "scene_image_path": str(scene["image_path"]),
            "is_ego": True,
            "handside": "both",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sample, output)
    return output


def command_materialize(args: argparse.Namespace) -> None:
    manifest = load_json(args.manifest)
    rows = list(manifest["sequences"])
    if args.seq:
        selected = {str(value).removeprefix("seq_") for value in args.seq}
        rows = [row for row in rows if str(row["seq"]) in selected]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No manifest tasks selected")
    camera_cache: dict[str, torch.Tensor] = {}
    exists_cache: dict[str, torch.Tensor] = {}
    scene_cache: dict[str, dict[str, Any]] = {}
    paths = []
    for index, row in enumerate(rows, start=1):
        paths.append(
            materialize_one(
                row=row,
                video_root=args.video_root,
                feature_root=args.feature_root,
                scene_root=args.scene_root,
                samples_root=args.samples_root,
                camera_cache=camera_cache,
                exists_cache=exists_cache,
                scene_cache=scene_cache,
                force=args.force,
            )
        )
        if index % 25 == 0 or index == len(rows):
            print(f"[materialize {index}/{len(rows)}]", flush=True)
    print(f"samples_root={args.samples_root.resolve()} count={len(paths)}")


def audit_sample(row: dict[str, Any], sample: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    length = int(sample["length"])
    if length != int(row["length"]):
        errors.append(f"length {length} != manifest {row['length']}")
    for space in ("mano_params_c", "mano_params_w"):
        for key, value in sample[space].items():
            if bool(torch.as_tensor(value).ne(0).any()):
                errors.append(f"{space}.{key} is not the zero placeholder")
    mask = sample["mask"]
    if bool(torch.as_tensor(mask["has_mano"])):
        errors.append("mask.has_mano must be false")
    if bool(torch.as_tensor(mask["has_mano0_mask"]).any()):
        errors.append("mask.has_mano0_mask must be all false")
    if "first_img" not in sample or "xyzmap" not in sample:
        errors.append("sequence-frame-0 scene payload is missing")
    else:
        first_img = torch.as_tensor(sample["first_img"])
        xyzmap = torch.as_tensor(sample["xyzmap"]).float()
        if (
            first_img.ndim != 3
            or xyzmap.ndim != 3
            or first_img.shape[-1] != 3
            or xyzmap.shape[-1] != 3
            or tuple(first_img.shape[:2]) != tuple(xyzmap.shape[:2])
        ):
            errors.append(
                f"invalid scene shapes RGB={tuple(first_img.shape)} "
                f"XYZ={tuple(xyzmap.shape)}"
            )
        if not bool(torch.isfinite(xyzmap).all()) or not bool(
            (xyzmap[..., 2] > 0).any()
        ):
            errors.append("sequence scene XYZ is invalid or empty")
    scene_mask = torch.as_tensor(
        sample.get("condition_mask", {}).get("has_scene_mask", [])
    ).bool()
    if tuple(scene_mask.shape) != (length,) or not bool(scene_mask.all()):
        errors.append("has_scene_mask must be true for the full packed window")

    active = torch.as_tensor(mask["has_bbx_mask"]).bool() & torch.as_tensor(
        mask["has_f_imgseq_mask"]
    ).bool()
    reference = torch.as_tensor(mask["reference_has_bbx_mask"]).bool()
    for segment in row["segments"]:
        side = int(segment["side_index"])
        start = int(segment["start"])
        end = int(segment["end_exclusive"])
        left = int(segment["left_anchor"])
        right = int(segment["right_anchor"])
        if bool(active[start:end, side].any()):
            errors.append(
                f"target [{start},{end}) side={side} retains a visual condition"
            )
        if bool(reference[start:end, side].any()):
            errors.append(
                f"target [{start},{end}) side={side} is not HaWoR-invisible"
            )
        if not bool(active[left, side]) or not bool(active[right, side]):
            errors.append(
                f"target [{start},{end}) side={side} lacks a visible anchor"
            )
    features = torch.as_tensor(sample["f_imgseq"])
    boxes = torch.as_tensor(sample["bbx_xys"])
    if bool(features[~active].ne(0).any()):
        errors.append("a frame without an active visual mask retains HaMeR features")
    if bool(boxes[~active].ne(0).any()):
        errors.append("a frame without an active visual mask retains a crop box")

    protocol = sample.get("raw_inference_protocol", {})
    if protocol.get("gt_mano_in_model_input") is not False:
        errors.append("protocol does not explicitly forbid GT MANO input")
    bbox_mode = str(protocol.get("bbox_mode", BBOX_MODE_HAWOR_CLIPPED))
    if bbox_mode not in BBOX_MODES:
        errors.append(f"unsupported bbox_mode={bbox_mode!r}")
    elif protocol.get("bbox_source") != BBOX_SOURCES[bbox_mode]:
        errors.append(
            f"bbox source {protocol.get('bbox_source')!r} does not match "
            f"mode {bbox_mode!r}"
        )
    if protocol.get("scene_scope") != "raw_sequence":
        errors.append("scene scope must be the full raw sequence")
    if int(protocol.get("scene_raw_frame", -1)) != 0:
        errors.append("scene must come from raw sequence frame 0")
    if protocol.get("scene_sequence_id") != str(row["video"]):
        errors.append("scene sequence id does not match the packed window")
    return errors


def command_audit(args: argparse.Namespace) -> None:
    manifest = load_json(args.manifest)
    rows = list(manifest["sequences"])
    if args.limit is not None:
        rows = rows[: args.limit]
    failures: list[dict[str, Any]] = []
    for row in rows:
        seq = str(row["seq"])
        path = args.samples_root / f"seq_{seq}/sample.pt"
        if not path.is_file():
            failures.append({"seq": seq, "errors": [f"missing {path}"]})
            continue
        errors = audit_sample(row, load_pt(path))
        if errors:
            failures.append({"seq": seq, "errors": errors})
    summary = {
        "protocol": PROTOCOL_NAME,
        "checked_tasks": len(rows),
        "failed_tasks": len(failures),
        "failures": failures,
    }
    if args.output is not None:
        save_json(args.output, summary)
    print(json.dumps(summary, indent=2))
    if failures:
        raise RuntimeError(f"Raw infill protocol audit failed for {len(failures)} tasks")


def source_prediction_dir(run_root: Path, seq: str) -> Path:
    return (
        run_root
        / "diffusion_inpaint_source/run/hot3d/test"
        / f"seq_{seq}/predictions/{SOURCE_PREDICTION}"
    )


def rollout_prediction_dir(
    run_root: Path,
    seq: str,
    *,
    bidirectional: bool,
) -> Path:
    if bidirectional:
        subdir = "c0_bidirectional_anchored/run"
        prediction_name = BIDIRECTIONAL_PREDICTION
    else:
        subdir = "c0_missing_only/run"
        prediction_name = NO_POST_PREDICTION
    return (
        run_root
        / subdir
        / "hot3d/test"
        / f"seq_{seq}/predictions/{prediction_name}"
    )


def selected_manifest_rows(
    manifest: dict[str, Any],
    *,
    seqs: list[str] | None,
    limit: int | None,
    shard_count: int = 1,
    shard_index: int = 0,
) -> list[dict[str, Any]]:
    rows = list(manifest["sequences"])
    if seqs:
        requested = {str(value).removeprefix("seq_") for value in seqs}
        available = {str(row["seq"]) for row in rows}
        missing = requested - available
        if missing:
            raise KeyError(f"Tasks absent from manifest: {sorted(missing)}")
        rows = [row for row in rows if str(row["seq"]) in requested]
    if limit is not None:
        rows = rows[:limit]
    rows = [
        row
        for index, row in enumerate(rows)
        if index % shard_count == shard_index
    ]
    if not rows:
        raise ValueError("No manifest tasks selected")
    return rows


def command_infer(args: argparse.Namespace) -> None:
    from demo.common import compose_config, instantiate_model
    from script.eval_metrics.diffusion_steps import configure_model_diffusion_steps
    from script.eval_metrics.direct_regression import resolve_device
    from script.eval_metrics.run_hot3d_diffusion_inpaint_model import (
        prediction_current,
        run_one,
    )

    if args.diffusion_steps <= 0:
        raise ValueError("--diffusion-steps must be positive")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("--shard-index must be in [0, shard-count)")
    manifest = load_json(args.manifest)
    rows = selected_manifest_rows(
        manifest,
        seqs=args.seq,
        limit=args.limit,
        shard_count=args.shard_count,
        shard_index=args.shard_index,
    )
    args.ckpt = args.ckpt.expanduser().resolve()
    if not args.ckpt.is_file():
        raise FileNotFoundError(args.ckpt)

    pending: list[tuple[dict[str, Any], Path, Path, int]] = []
    for row in rows:
        seq = str(row["seq"])
        data_dir = args.samples_root / f"seq_{seq}"
        sample_path = data_dir / "sample.pt"
        if not sample_path.is_file():
            raise FileNotFoundError(sample_path)
        errors = audit_sample(row, load_pt(sample_path))
        if errors:
            raise RuntimeError(f"seq_{seq} protocol audit failed: {errors}")
        output_dir = source_prediction_dir(args.run_root, seq)
        sequence_seed = args.seed + int(seq)
        if not prediction_current(
            output_dir,
            args.ckpt,
            diffusion_steps=args.diffusion_steps,
            seed=sequence_seed,
            force=args.force,
        ):
            pending.append((row, data_dir, output_dir, sequence_seed))
    if not pending:
        print("All selected raw diffusion-inpaint predictions already exist.")
        return

    device = resolve_device(args.device)
    config_args = argparse.Namespace(
        exp=None,
        ckpt_path=args.ckpt,
        scene_local_repo_path=str(ROOT / "checkpoint/dinov2"),
        scene_local_checkpoint_path=str(
            ROOT / "checkpoint/dinov2_vitl14_pretrain.pth"
        ),
        text_local_pretrained_path=str(
            ROOT
            / "checkpoint/models--t5-3b/snapshots/"
            "bed96aab9ee46012a5046386105ee5fd0ac572f0"
        ),
        text_cache_dir=str(ROOT / "checkpoint"),
        text_local_files_only=True,
    )
    model, _ = instantiate_model(compose_config(config_args), args.ckpt, device)
    representation = str(getattr(model.pipeline.endecoder, "encode_type", ""))
    if representation != "cam0_prev_local_delta":
        raise ValueError(
            "Raw bidirectional runner requires cam0_prev_local_delta, got "
            f"{representation!r}"
        )
    configure_model_diffusion_steps(model, args.diffusion_steps)
    for index, (row, data_dir, output_dir, sequence_seed) in enumerate(
        pending, start=1
    ):
        torch.manual_seed(sequence_seed)
        run_one(
            model,
            data_dir,
            output_dir,
            device,
            args.ckpt,
            diffusion_steps=args.diffusion_steps,
            seed=sequence_seed,
        )
        print(
            f"[raw-infer {index}/{len(pending)}] seq_{row['seq']} "
            f"{row['video']} gaps={len(row['segments'])} "
            f"missing_frames={row['gap_length']}",
            flush=True,
        )
    print(f"run_root={args.run_root.resolve()}")


def sequence_tensor(value: Any, ndim: int, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().cpu().float()
    if tensor.ndim == ndim + 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != ndim:
        raise ValueError(f"Expected {name} ndim={ndim}, got {tuple(tensor.shape)}")
    return tensor


def annotation_parameters(
    annotations: dict[str, Any],
    side: str,
    indices: Iterable[int],
) -> dict[str, torch.Tensor]:
    suffix = "l" if side == "left" else "r"
    selected = torch.as_tensor(list(indices), dtype=torch.long)
    mapping = {
        "global_orient": f"rot_{suffix}",
        "transl": f"trans_{suffix}",
        "pose": f"pose_{suffix}",
        "shape": f"betas_{suffix}",
    }
    result = {
        key: torch.as_tensor(annotations[source]).float().index_select(0, selected)
        for key, source in mapping.items()
    }
    return result


def gt_world_geometry(
    runtime: Any,
    annotations: dict[str, Any],
    side: str,
    indices: Iterable[int],
) -> dict[str, torch.Tensor]:
    params = annotation_parameters(annotations, side, indices)
    joints, verts = runtime.geometry(
        side,
        params["global_orient"],
        params["pose"],
        params["shape"],
        corrected_left=side == "left",
    )
    translation = params["transl"]
    return {
        "joints": joints.float() + translation[:, None],
        "verts": verts.float() + translation[:, None],
    }


def transform_world_points(
    points_w: torch.Tensor,
    t_w2c: torch.Tensor,
) -> torch.Tensor:
    return (
        torch.einsum("fij,fnj->fni", t_w2c[:, :3, :3].float(), points_w.float())
        + t_w2c[:, None, :3, 3].float()
    )


def canonical_geometry(
    joints: torch.Tensor,
    verts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints

    return canonicalize_mano21_joints(joints, verts), verts.float()


def evaluate_method_segment(
    *,
    prediction: dict[str, Any],
    side_index: int,
    local_start: int,
    local_end: int,
    gt_world: dict[str, torch.Tensor],
    t_w2c: torch.Tensor,
    fps: float,
) -> dict[str, Any]:
    from script.eval_metrics.c0_rollout_metrics import metric_bundle
    from script.eval_metrics.model_metrics import masked_segment_motion_metrics

    pred_joints_w_all = sequence_tensor(
        prediction["pred_joints_w"], 4, "pred_joints_w"
    )
    pred_verts_w_all = sequence_tensor(
        prediction["pred_verts_w"], 4, "pred_verts_w"
    )
    target_mask = torch.as_tensor(prediction["prediction_target_mask"]).bool()
    if target_mask.ndim == 3 and target_mask.shape[0] == 1:
        target_mask = target_mask[0]
    if not bool(target_mask[local_start:local_end, side_index].all()):
        raise RuntimeError("Bidirectional/no-post prediction did not emit the full target gap")
    pred_joints_w = pred_joints_w_all[local_start:local_end, side_index]
    pred_verts_w = pred_verts_w_all[local_start:local_end, side_index]
    finite = bool(torch.isfinite(pred_joints_w).all()) and bool(
        torch.isfinite(pred_verts_w).all()
    )
    if not finite:
        raise RuntimeError("Non-finite predicted geometry in selected raw gap")
    pred_joints_c = transform_world_points(pred_joints_w, t_w2c)
    pred_verts_c = transform_world_points(pred_verts_w, t_w2c)
    gt_joints_c = transform_world_points(gt_world["joints"], t_w2c)
    gt_verts_c = transform_world_points(gt_world["verts"], t_w2c)
    pred_joints_c, pred_verts_c = canonical_geometry(pred_joints_c, pred_verts_c)
    gt_joints_c, gt_verts_c = canonical_geometry(gt_joints_c, gt_verts_c)
    pred_joints_w, _ = canonical_geometry(pred_joints_w, pred_verts_w)
    gt_joints_w, _ = canonical_geometry(gt_world["joints"], gt_world["verts"])
    hand_mask = torch.ones(local_end - local_start, 1, dtype=torch.bool)
    geometry_metrics = metric_bundle(
        pred_joints_c[:, None],
        gt_joints_c[:, None],
        pred_verts_c[:, None],
        gt_verts_c[:, None],
        hand_mask,
        fps,
    )
    motion_metrics = masked_segment_motion_metrics(
        pred_joints_w[:, None],
        gt_joints_w[:, None],
        hand_mask,
    )
    return {
        "valid_hand_frames": local_end - local_start,
        **geometry_metrics,
        **motion_metrics,
    }


def anchor_errors(
    *,
    source: dict[str, Any],
    side_index: int,
    local_anchor_indices: list[int],
    gt_world: dict[str, torch.Tensor],
    t_w2c: torch.Tensor,
) -> dict[str, float]:
    geometry = source.get("pred_geom_c")
    if not isinstance(geometry, dict):
        raise KeyError("Source prediction has no pred_geom_c")
    pred_joints = sequence_tensor(geometry["joints"], 4, "pred_geom_c.joints")
    pred_verts = sequence_tensor(geometry["verts"], 4, "pred_geom_c.verts")
    selected = torch.as_tensor(local_anchor_indices, dtype=torch.long)
    pred_joints = pred_joints.index_select(0, selected)[:, side_index]
    pred_verts = pred_verts.index_select(0, selected)[:, side_index]
    gt_joints = transform_world_points(gt_world["joints"], t_w2c)
    gt_verts = transform_world_points(gt_world["verts"], t_w2c)
    pred_joints, _ = canonical_geometry(pred_joints, pred_verts)
    gt_joints, _ = canonical_geometry(gt_joints, gt_verts)
    joint_error = torch.linalg.norm(pred_joints - gt_joints, dim=-1) * 1000.0
    return {
        "mpjpe_abs_mm": float(joint_error.mean()),
        "wrist_error_mm": float(joint_error[:, 0].mean()),
    }


COUNT_KEYS = {
    "valid_hand_frames",
    "valid_rte_frames",
    "valid_accel_triplets",
    "aligned_evaluable_hand_frames",
    "rte_evaluable_hand_frames",
    "aligned_segments",
    "rte_segments",
}


def metric_weight(key: str, block: dict[str, Any]) -> int:
    if key == "cam_rte_percent":
        return int(block.get("valid_rte_frames", 0) or 0)
    if key == "cam_accel_error_mps2":
        return int(block.get("valid_accel_triplets", 0) or 0)
    if key in {"w_mpjpe_mm", "wa_mpjpe_mm", "w_se3_mpjpe_mm", "wa_se3_mpjpe_mm"}:
        return int(block.get("aligned_evaluable_hand_frames", 0) or 0)
    if key == "rte_percent":
        return int(block.get("rte_evaluable_hand_frames", 0) or 0)
    return int(block.get("valid_hand_frames", 0) or 0)


def aggregate_metric_blocks(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    if not blocks:
        return {"segments": 0, "valid_hand_frames": 0}
    result: dict[str, Any] = {"segments": len(blocks)}
    for key in sorted({key for block in blocks for key in block}):
        if key in COUNT_KEYS:
            result[key] = sum(int(block.get(key, 0) or 0) for block in blocks)
            continue
        pairs = [
            (float(block[key]), metric_weight(key, block))
            for block in blocks
            if block.get(key) is not None and metric_weight(key, block) > 0
        ]
        denominator = sum(weight for _, weight in pairs)
        result[key] = (
            sum(value * weight for value, weight in pairs) / denominator
            if denominator
            else None
        )
    return result


BOUNDARY_METRIC_KEYS = (
    "right_boundary_wrist_step_before_mm",
    "right_boundary_wrist_step_after_mm",
    "right_boundary_root_rotation_step_before_deg",
    "right_boundary_root_rotation_step_after_deg",
)


def target_boundary_metrics(
    prediction: dict[str, Any],
    target: dict[str, Any],
) -> dict[str, float]:
    identity = (
        int(target["start"]),
        int(target["end_exclusive"]),
        int(target["side_index"]),
    )
    matches = [
        segment
        for segment in prediction.get("segments", [])
        if (
            int(segment["start"]),
            int(segment["end_exclusive"]),
            int(segment["side_index"]),
        )
        == identity
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one bidirectional segment for {identity}, got {len(matches)}"
        )
    segment = matches[0]
    if segment.get("blend_status") != "bidirectional":
        raise RuntimeError(
            f"Target segment {identity} was not bidirectional: "
            f"{segment.get('blend_status')}"
        )
    missing = [key for key in BOUNDARY_METRIC_KEYS if key not in segment]
    if missing:
        raise KeyError(f"Target segment {identity} lacks boundary metrics: {missing}")
    return {key: float(segment[key]) for key in BOUNDARY_METRIC_KEYS}


def aggregate_boundary_blocks(blocks: list[dict[str, float]]) -> dict[str, Any]:
    result: dict[str, Any] = {"segments": len(blocks)}
    for key in BOUNDARY_METRIC_KEYS:
        values = [float(block[key]) for block in blocks]
        result[key] = sum(values) / len(values) if values else None
    return result


def gap_groups(gaps: list[dict[str, Any]]) -> dict[str, list[int]]:
    return {
        "le30": [index for index, gap in enumerate(gaps) if int(gap["gap_length"]) <= 30],
        "31_60": [
            index
            for index, gap in enumerate(gaps)
            if 31 <= int(gap["gap_length"]) <= 60
        ],
        "gt60": [index for index, gap in enumerate(gaps) if int(gap["gap_length"]) > 60],
        "all": list(range(len(gaps))),
    }


def report_markdown(payload: dict[str, Any]) -> str:
    metrics = (
        ("mpjpe_abs_mm", "Abs MPJPE ↓"),
        ("mpjpe_root_relative_mm", "Root-rel MPJPE ↓"),
        ("pa_mpjpe_mm", "PA-MPJPE ↓"),
        ("w_mpjpe_mm", "W-MPJPE ↓"),
        ("wa_mpjpe_mm", "WA-MPJPE ↓"),
        ("rte_percent", "RTE % ↓"),
    )
    lines = [
        "# HaWoR raw HOT3D — Ours predicted-visible bidirectional infill",
        "",
        "Visible frames are Ours regression MANO predictions. Missing frames are "
        "Ours diffusion motion blended from the two predicted-visible endpoints. "
        "GT MANO parameter tensors are absent from motion conditions; GT-derived "
        "visibility/crops are explicitly labeled below.",
        "",
        f"Visual bbox: {payload['bbox_mode']} ({payload['bbox_source']})  ",
        f"Videos: {payload['video_count']}  ",
        f"Model forward windows: {payload['model_window_count']}  ",
        f"Two-anchor gaps: {payload['task_count']}  ",
        f"Missing hand-frames: {payload['target_hand_frames']}  ",
        f"Visible-anchor Abs MPJPE: {payload['visible_anchor_metrics']['mpjpe_abs_mm']:.3f} mm  ",
        "",
    ]
    for group_name, group in payload["groups"].items():
        if int(group["task_count"]) == 0:
            continue
        lines.extend(
            [
                f"## {group_name}",
                "",
                f"{group['task_count']} gaps / {group['target_hand_frames']} hand-frames.",
                (
                    "Right boundary wrist step: "
                    f"{group['right_boundary']['right_boundary_wrist_step_before_mm']:.3f}"
                    " → "
                    f"{group['right_boundary']['right_boundary_wrist_step_after_mm']:.3f} mm; "
                    "root rotation step: "
                    f"{group['right_boundary']['right_boundary_root_rotation_step_before_deg']:.3f}"
                    " → "
                    f"{group['right_boundary']['right_boundary_root_rotation_step_after_deg']:.3f}°."
                ),
                "",
                "| Method | " + " | ".join(label for _, label in metrics) + " |",
                "|---|" + "---:|" * len(metrics),
            ]
        )
        for method_name, label in (
            ("forward", "Ours forward-only"),
            ("bidirectional", "Ours bidirectional"),
        ):
            values = group["methods"][method_name]
            cells = []
            for key, _ in metrics:
                value = values.get(key)
                cells.append("—" if value is None else f"{float(value):.3f}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.extend(["", ""])
    return "\n".join(lines).rstrip() + "\n"


def command_metrics(args: argparse.Namespace) -> None:
    from script.eval_metrics.probe_hot3d_invisible_masks import RawManoRuntime

    manifest = load_json(args.manifest)
    rows = selected_manifest_rows(
        manifest,
        seqs=args.seq,
        limit=args.limit,
    )
    runtime = RawManoRuntime(args.mano_assets_root)
    annotations_cache: dict[str, dict[str, Any]] = {}
    camera_cache: dict[str, torch.Tensor] = {}
    task_results: list[dict[str, Any]] = []
    method_blocks: dict[str, list[dict[str, Any]]] = {
        "forward": [],
        "bidirectional": [],
    }
    anchor_blocks: list[dict[str, float]] = []
    boundary_blocks: list[dict[str, float]] = []

    for index, row in enumerate(rows, start=1):
        seq = str(row["seq"])
        video = str(row["video"])
        if video not in annotations_cache:
            annotations_cache[video] = load_annotations(args.video_root, video)
            camera_cache[video] = load_raw_camera(args.video_root, video)
        predictions = {
            "forward": load_pt(
                rollout_prediction_dir(
                    args.run_root, seq, bidirectional=False
                )
                / "predict_output.pt"
            ),
            "bidirectional": load_pt(
                rollout_prediction_dir(
                    args.run_root, seq, bidirectional=True
                )
                / "predict_output.pt"
            ),
        }
        source = load_pt(
            source_prediction_dir(args.run_root, seq) / "predict_output.pt"
        )

        for segment_index, segment in enumerate(row["segments"]):
            side = str(segment["side"])
            side_index = int(segment["side_index"])
            local_start = int(segment["start"])
            local_end = int(segment["end_exclusive"])
            raw_start = int(segment["raw_start"])
            raw_end = int(segment["raw_end_exclusive"])
            gt_world = gt_world_geometry(
                runtime,
                annotations_cache[video],
                side,
                range(raw_start, raw_end),
            )
            t_gap = camera_cache[video][raw_start:raw_end]
            task_methods = {}
            for method_name, prediction in predictions.items():
                block = evaluate_method_segment(
                    prediction=prediction,
                    side_index=side_index,
                    local_start=local_start,
                    local_end=local_end,
                    gt_world=gt_world,
                    t_w2c=t_gap,
                    fps=args.fps,
                )
                method_blocks[method_name].append(block)
                task_methods[method_name] = block
            boundary_block = target_boundary_metrics(
                predictions["bidirectional"], segment
            )
            boundary_blocks.append(boundary_block)

            raw_anchors = [
                int(segment["raw_left_anchor"]),
                int(segment["raw_right_anchor"]),
            ]
            gt_anchors = gt_world_geometry(
                runtime,
                annotations_cache[video],
                side,
                raw_anchors,
            )
            anchor_block = anchor_errors(
                source=source,
                side_index=side_index,
                local_anchor_indices=[
                    int(segment["left_anchor"]),
                    int(segment["right_anchor"]),
                ],
                gt_world=gt_anchors,
                t_w2c=camera_cache[video].index_select(
                    0, torch.as_tensor(raw_anchors, dtype=torch.long)
                ),
            )
            anchor_blocks.append(anchor_block)
            task_results.append(
                {
                    "seq": seq,
                    "segment_index": segment_index,
                    "video": video,
                    "side": side,
                    "gap_length": int(segment["length"]),
                    "raw_start": raw_start,
                    "raw_end_exclusive": raw_end,
                    "visible_anchor_metrics": anchor_block,
                    "right_boundary": boundary_block,
                    "methods": task_methods,
                }
            )
        if index % 25 == 0 or index == len(rows):
            print(
                f"[metrics windows {index}/{len(rows)} gaps={len(task_results)}]",
                flush=True,
            )

    groups_payload: dict[str, Any] = {}
    for group_name, indices in gap_groups(task_results).items():
        methods = {
            method_name: aggregate_metric_blocks(
                [blocks[index] for index in indices]
            )
            for method_name, blocks in method_blocks.items()
        }
        delta = {}
        for key in sorted(set(methods["forward"]) | set(methods["bidirectional"])):
            before = methods["forward"].get(key)
            after = methods["bidirectional"].get(key)
            delta[key] = (
                float(after) - float(before)
                if before is not None and after is not None and key not in COUNT_KEYS
                else None
            )
        groups_payload[group_name] = {
            "task_count": len(indices),
            "target_hand_frames": sum(
                int(task_results[index]["gap_length"]) for index in indices
            ),
            "methods": methods,
            "bidirectional_minus_forward": delta,
            "right_boundary": aggregate_boundary_blocks(
                [boundary_blocks[index] for index in indices]
            ),
        }
    anchor_summary = {
        key: sum(block[key] for block in anchor_blocks) / len(anchor_blocks)
        for key in ("mpjpe_abs_mm", "wrist_error_mm")
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL_NAME,
        "manifest": str(args.manifest.resolve()),
        "run_root": str(args.run_root.resolve()),
        "video_root": str(args.video_root.resolve()),
        "bbox_mode": manifest_bbox_mode(manifest),
        "bbox_source": BBOX_SOURCES[manifest_bbox_mode(manifest)],
        "video_count": len({str(row["video"]) for row in rows}),
        "model_window_count": len(rows),
        "task_count": len(task_results),
        "gap_count": len(task_results),
        "target_hand_frames": sum(
            int(result["gap_length"]) for result in task_results
        ),
        "eval_fps": float(args.fps),
        "visible_anchor_source": "source prediction pred_geom_c at two visible endpoints",
        "visible_anchor_metrics": anchor_summary,
        "right_boundary": aggregate_boundary_blocks(boundary_blocks),
        "groups": groups_payload,
        "tasks": task_results,
    }
    save_json(args.output, payload)
    report_path = args.report_md or args.output.with_suffix(".md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_markdown(payload), encoding="utf-8")
    print(f"metrics={args.output.resolve()}")
    print(f"report={report_path.resolve()}")


SKELETON_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


def project_points(points_c: torch.Tensor, K: torch.Tensor) -> np.ndarray:
    points = points_c.detach().cpu().float()
    homogeneous = torch.einsum("ij,nj->ni", K.float(), points)
    uv = homogeneous[:, :2] / homogeneous[:, 2:].clamp_min(1e-8)
    return uv.numpy()


def draw_skeleton(
    image_rgb: np.ndarray,
    points_c: torch.Tensor,
    K: torch.Tensor,
    color: tuple[int, int, int],
    *,
    alpha: float,
    thickness: int,
) -> None:
    import cv2

    uv = project_points(points_c, K)
    depth = points_c.detach().cpu().numpy()[:, 2]
    height, width = image_rgb.shape[:2]
    valid = (
        np.isfinite(uv).all(axis=1)
        & np.isfinite(depth)
        & (depth > 1e-6)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
    )
    layer = image_rgb.copy()
    for first, second in SKELETON_EDGES:
        if valid[first] and valid[second]:
            p0 = tuple(np.round(uv[first]).astype(np.int32))
            p1 = tuple(np.round(uv[second]).astype(np.int32))
            cv2.line(layer, p0, p1, color, thickness, cv2.LINE_AA)
    for index, selected in enumerate(valid):
        if selected:
            point = tuple(np.round(uv[index]).astype(np.int32))
            cv2.circle(layer, point, thickness + 3, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(layer, point, thickness + 1, color, -1, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, image_rgb, 1.0 - alpha, 0.0, dst=image_rgb)


def draw_mesh(
    image_rgb: np.ndarray,
    verts_c: torch.Tensor,
    K: torch.Tensor,
    faces: torch.Tensor | np.ndarray,
    color: tuple[int, int, int],
    *,
    fill_alpha: float,
    edge_alpha: float,
    edge_stride: int = 3,
) -> None:
    """Overlay a translucent MANO surface and a sparse topology wireframe."""
    import cv2

    uv = project_points(verts_c, K)
    depth = verts_c.detach().cpu().numpy()[:, 2]
    faces_np = np.asarray(torch.as_tensor(faces).detach().cpu(), dtype=np.int64)
    if faces_np.ndim != 2 or faces_np.shape[1] != 3:
        raise ValueError(f"Expected triangular MANO faces, got {faces_np.shape}")
    height, width = image_rgb.shape[:2]
    valid_vertex = (
        np.isfinite(uv).all(axis=1)
        & np.isfinite(depth)
        & (depth > 1e-6)
    )
    valid_face = valid_vertex[faces_np].all(axis=1)
    if not bool(valid_face.any()):
        return
    triangles_uv = uv[faces_np[valid_face]]
    minimum = triangles_uv.min(axis=1)
    maximum = triangles_uv.max(axis=1)
    in_view = (
        (maximum[:, 0] >= 0)
        & (minimum[:, 0] < width)
        & (maximum[:, 1] >= 0)
        & (minimum[:, 1] < height)
    )
    if not bool(in_view.any()):
        return
    padding = float(max(height, width) * 2)
    triangles = np.rint(
        np.clip(triangles_uv[in_view], -padding, padding)
    ).astype(np.int32)

    fill_layer = image_rgb.copy()
    cv2.fillPoly(fill_layer, list(triangles), color, cv2.LINE_AA)
    cv2.addWeighted(
        fill_layer,
        fill_alpha,
        image_rgb,
        1.0 - fill_alpha,
        0.0,
        dst=image_rgb,
    )
    wire_layer = image_rgb.copy()
    cv2.polylines(
        wire_layer,
        list(triangles[::max(1, edge_stride)]),
        True,
        color,
        1,
        cv2.LINE_AA,
    )
    cv2.addWeighted(
        wire_layer,
        edge_alpha,
        image_rgb,
        1.0 - edge_alpha,
        0.0,
        dst=image_rgb,
    )


def command_visualize(args: argparse.Namespace) -> None:
    import cv2

    from demo.common import write_browser_compatible_rgb_video
    from script.eval_metrics.probe_hot3d_invisible_masks import RawManoRuntime

    manifest = load_json(args.manifest)
    rows = list(manifest["sequences"])
    if args.video:
        selected_videos_set = set(args.video)
        rows = [row for row in rows if str(row["video"]) in selected_videos_set]
    if args.seq:
        requested = {str(value).removeprefix("seq_") for value in args.seq}
        rows = [row for row in rows if str(row["seq"]) in requested]
    else:
        rows = sorted(
            rows,
            key=lambda row: (
                int(row.get("max_gap_length", row["gap_length"])),
                int(row["gap_length"]),
            ),
            reverse=True,
        )
        rows = rows[: args.top_k]
    if not rows:
        raise ValueError("No visualization tasks selected")

    runtime = RawManoRuntime(args.mano_assets_root)
    annotations_cache: dict[str, dict[str, Any]] = {}
    camera_cache: dict[str, torch.Tensor] = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, row in enumerate(rows, start=1):
        seq = str(row["seq"])
        video = str(row["video"])
        window_start = int(row["window_start"])
        window_end = int(row["window_end_exclusive"])
        length = window_end - window_start
        segments = list(row["segments"])
        if not segments:
            raise ValueError(f"seq_{seq}: packed window has no target gaps")
        target_side_indices = sorted(
            {int(segment["side_index"]) for segment in segments}
        )
        target_segment_index = torch.full(
            (length, 2), -1, dtype=torch.long
        )
        for segment_index, segment in enumerate(segments):
            side_index = int(segment["side_index"])
            gap_start = int(segment["start"])
            gap_end = int(segment["end_exclusive"])
            if bool(target_segment_index[gap_start:gap_end, side_index].ge(0).any()):
                raise ValueError(
                    f"seq_{seq}: overlapping target gaps for side {side_index}"
                )
            target_segment_index[gap_start:gap_end, side_index] = segment_index

        if video not in annotations_cache:
            annotations_cache[video] = load_annotations(args.video_root, video)
            camera_cache[video] = load_raw_camera(args.video_root, video)
        t_window = camera_cache[video][window_start:window_end]
        source_dir = source_prediction_dir(args.run_root, seq)
        sample = load_pt(source_dir / "sample.pt")
        source = load_pt(source_dir / "predict_output.pt")
        bidirectional = load_pt(
            rollout_prediction_dir(args.run_root, seq, bidirectional=True)
            / "predict_output.pt"
        )
        source_geometry = source["pred_geom_c"]
        direct_joints_all = sequence_tensor(
            source_geometry["joints"], 4, "pred_geom_c.joints"
        )
        direct_verts_all = sequence_tensor(
            source_geometry["verts"], 4, "pred_geom_c.verts"
        )
        infill_joints_w_all = sequence_tensor(
            bidirectional["pred_joints_w"], 4, "pred_joints_w"
        )
        infill_verts_w_all = sequence_tensor(
            bidirectional["pred_verts_w"], 4, "pred_verts_w"
        )
        geometry_by_side: dict[int, dict[str, torch.Tensor]] = {}
        faces_by_side: dict[int, torch.Tensor] = {}
        for side_index in target_side_indices:
            side = SIDES[side_index]
            gt_world = gt_world_geometry(
                runtime,
                annotations_cache[video],
                side,
                range(window_start, window_end),
            )
            gt_joints_c = transform_world_points(gt_world["joints"], t_window)
            gt_verts_c = transform_world_points(gt_world["verts"], t_window)
            gt_joints_c, gt_verts_c = canonical_geometry(
                gt_joints_c, gt_verts_c
            )
            direct_joints_c = direct_joints_all[:, side_index]
            direct_verts_c = direct_verts_all[:, side_index]
            direct_joints_c, direct_verts_c = canonical_geometry(
                direct_joints_c, direct_verts_c
            )
            infill_joints_c = transform_world_points(
                infill_joints_w_all[:, side_index], t_window
            )
            infill_verts_c = transform_world_points(
                infill_verts_w_all[:, side_index], t_window
            )
            infill_joints_c, infill_verts_c = canonical_geometry(
                infill_joints_c, infill_verts_c
            )
            geometry_by_side[side_index] = {
                "gt_joints": gt_joints_c,
                "gt_verts": gt_verts_c,
                "direct_joints": direct_joints_c,
                "direct_verts": direct_verts_c,
                "infill_joints": infill_joints_c,
                "infill_verts": infill_verts_c,
            }
            faces_by_side[side_index] = runtime.layers[side].th_faces
        active = torch.as_tensor(sample["mask"]["has_bbx_mask"]).bool() & torch.as_tensor(
            sample["mask"]["has_f_imgseq_mask"]
        ).bool()
        if tuple(active.shape) != (length, 2):
            raise ValueError(
                f"seq_{seq}: active mask {tuple(active.shape)} != {(length, 2)}"
            )
        K = torch.as_tensor(sample["K_fullimg"]).float()
        paths = [Path(path) for path in sample["image_paths"]]
        if len(paths) != length:
            raise ValueError(
                f"seq_{seq}: image path count {len(paths)} != window length {length}"
            )
        frames_rgb: list[np.ndarray] = []
        frame_errors: list[float | None] = []
        frame_errors_by_side: list[dict[str, float | None]] = []
        for frame, path in enumerate(paths):
            image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(path)
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            status_parts: list[str] = []
            side_errors: dict[str, float | None] = {}
            for side_index in target_side_indices:
                side = SIDES[side_index]
                geometry = geometry_by_side[side_index]
                gt_joints = geometry["gt_joints"][frame]
                gt_verts = geometry["gt_verts"][frame]
                faces = faces_by_side[side_index]
                draw_mesh(
                    image_rgb,
                    gt_verts,
                    K,
                    faces,
                    (45, 220, 80),
                    fill_alpha=0.10,
                    edge_alpha=0.42,
                )
                draw_skeleton(
                    image_rgb,
                    gt_joints,
                    K,
                    (45, 220, 80),
                    alpha=0.62,
                    thickness=2,
                )

                segment_index = int(target_segment_index[frame, side_index])
                if segment_index >= 0:
                    mode = f"INFILL-g{segment_index + 1}"
                    pred_joints = geometry["infill_joints"][frame]
                    pred_verts = geometry["infill_verts"][frame]
                    color = (255, 65, 55)
                elif bool(active[frame, side_index]):
                    mode = "VISIBLE"
                    pred_joints = geometry["direct_joints"][frame]
                    pred_verts = geometry["direct_verts"][frame]
                    color = (55, 135, 255)
                else:
                    mode = "NO-TARGET"
                    pred_joints = None
                    pred_verts = None
                    color = (170, 170, 170)
                status_parts.append(f"{side[0].upper()}:{mode}")

                error = None
                if (
                    pred_joints is not None
                    and pred_verts is not None
                    and bool(torch.isfinite(pred_joints).all())
                    and bool(torch.isfinite(pred_verts).all())
                ):
                    draw_mesh(
                        image_rgb,
                        pred_verts,
                        K,
                        faces,
                        color,
                        fill_alpha=0.18,
                        edge_alpha=0.72,
                        edge_stride=2,
                    )
                    draw_skeleton(
                        image_rgb,
                        pred_joints,
                        K,
                        color,
                        alpha=0.94,
                        thickness=3,
                    )
                    if bool(torch.isfinite(gt_joints).all()):
                        error = float(
                            torch.linalg.norm(
                                pred_joints - gt_joints, dim=-1
                            ).mean()
                            * 1000.0
                        )
                side_errors[side] = error

            finite_errors = [
                value for value in side_errors.values() if value is not None
            ]
            frame_error = (
                sum(finite_errors) / len(finite_errors)
                if finite_errors
                else None
            )
            frame_errors.append(frame_error)
            frame_errors_by_side.append(side_errors)
            cv2.rectangle(
                image_rgb,
                (0, 0),
                (image_rgb.shape[1], 108),
                (15, 15, 15),
                -1,
            )
            raw_frame = window_start + frame
            status = " | ".join(status_parts)
            text = (
                f"window {seq} | {video} | raw {raw_frame} | "
                f"{len(segments)} gaps / one forward | {status}"
            )
            cv2.putText(
                image_rgb,
                text,
                (24, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (245, 245, 245),
                2,
                cv2.LINE_AA,
            )
            error_text = "MANO mesh+skeleton: GT green | visible blue | infill red"
            if frame_error is not None:
                error_text += f" | Abs MPJPE {frame_error:.1f} mm"
            cv2.putText(
                image_rgb,
                error_text,
                (24, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.66,
                (225, 225, 225),
                2,
                cv2.LINE_AA,
            )
            if args.width > 0 and image_rgb.shape[1] != args.width:
                scale = args.width / image_rgb.shape[1]
                image_rgb = cv2.resize(
                    image_rgb,
                    (args.width, int(round(image_rgb.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            frames_rgb.append(image_rgb)

        output = args.output_dir / (
            f"task_{int(seq):04d}_{video}_window_"
            f"{window_start}_{window_end}_gaps_{len(segments)}.mp4"
        )
        write_browser_compatible_rgb_video(output, frames_rgb, args.fps)
        sidecar = {
            "protocol": PROTOCOL_NAME,
            "seq": seq,
            "video": video,
            "side": str(row["side"]),
            "model_forward_count": 1,
            "gap_count": len(segments),
            "gap_length": int(row["gap_length"]),
            "raw_window": [window_start, window_end],
            "segments": [dict(segment) for segment in segments],
            "raw_gaps": [
                [
                    int(segment["raw_start"]),
                    int(segment["raw_end_exclusive"]),
                ]
                for segment in segments
            ],
            "mesh_overlay": True,
            "video_path": str(output.resolve()),
            "source_prediction": str((source_dir / "predict_output.pt").resolve()),
            "bidirectional_prediction": str(
                (
                    rollout_prediction_dir(args.run_root, seq, bidirectional=True)
                    / "predict_output.pt"
                ).resolve()
            ),
            "frame_abs_mpjpe_mm": frame_errors,
            "frame_abs_mpjpe_by_side_mm": frame_errors_by_side,
        }
        save_json(output.with_suffix(".json"), sidecar)
        outputs.append(sidecar)
        print(
            f"[visualize {index}/{len(rows)}] {output} "
            f"(one forward, {len(segments)} gaps)",
            flush=True,
        )
    save_json(
        args.output_dir / "index.json",
        {
            "protocol": PROTOCOL_NAME,
            "model_window_count": len(outputs),
            "gap_count": sum(int(item["gap_count"]) for item in outputs),
            "visualizations": outputs,
        },
    )


def add_common_roots(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--tracks-root", type=Path, default=DEFAULT_TRACKS_ROOT)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HaWoR raw HOT3D evaluation with Ours-pred visible anchors."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory = subparsers.add_parser("inventory")
    inventory.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    inventory.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/hawor_raw_ours_bidirectional/dataset_inventory.json",
    )
    inventory.add_argument("--video", action="append")
    inventory.add_argument("--max-videos", type=int)
    inventory.set_defaults(func=command_inventory)

    manifest = subparsers.add_parser("manifest")
    add_common_roots(manifest)
    manifest.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    manifest.add_argument("--hand", choices=("right", "left", "both"), default="right")
    manifest.add_argument(
        "--bbox-mode", choices=BBOX_MODES, default=BBOX_MODE_OURS_AMODAL
    )
    manifest.add_argument("--max-len", type=int, default=120)
    manifest.add_argument("--max-gap", type=int, default=118)
    manifest.add_argument("--video", action="append")
    manifest.add_argument("--max-videos", type=int)
    manifest.add_argument("--limit", type=int)
    manifest.set_defaults(func=command_manifest)

    bbox = subparsers.add_parser("bbox")
    add_common_roots(bbox)
    bbox.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    bbox.add_argument("--output-root", type=Path, default=DEFAULT_BBOX_ROOT)
    bbox.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    bbox.add_argument("--expansion", type=float, default=1.5)
    bbox.add_argument("--video", action="append")
    bbox.add_argument("--max-videos", type=int)
    bbox.add_argument("--force", action="store_true")
    bbox.set_defaults(func=command_bbox)

    scene = subparsers.add_parser("scene")
    scene.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    scene.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    scene.add_argument("--output-root", type=Path, default=DEFAULT_SCENE_ROOT)
    scene.add_argument("--da3-root", type=Path, default=DEFAULT_DA3_ROOT)
    scene.add_argument("--checkpoint", type=Path, default=DEFAULT_DA3_CHECKPOINT)
    scene.add_argument("--device", default="cuda")
    scene.add_argument("--process-res", type=int, default=504)
    scene.add_argument(
        "--process-res-method",
        choices=("upper_bound_resize", "lower_bound_resize"),
        default="upper_bound_resize",
    )
    scene.add_argument("--decode-workers", type=int, default=1)
    scene.add_argument("--video", action="append")
    scene.add_argument("--max-videos", type=int)
    scene.add_argument("--force", action="store_true")
    scene.set_defaults(func=command_scene)

    encode = subparsers.add_parser("encode")
    add_common_roots(encode)
    encode.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    encode.add_argument(
        "--output-root", type=Path, default=DEFAULT_WORK_ROOT / "hamer_features"
    )
    encode.add_argument("--bbox-root", type=Path, default=DEFAULT_BBOX_ROOT)
    encode.add_argument("--checkpoint", type=Path, default=DEFAULT_HAMER_CHECKPOINT)
    encode.add_argument("--rescale-factor", type=float, default=4.0 / 3.0)
    encode.add_argument("--batch-size", type=int, default=32)
    encode.add_argument("--device", default="cuda")
    encode.add_argument("--preprocess-backend", choices=("skimage", "torch"), default="skimage")
    encode.add_argument("--gaussian-mode", choices=("reference", "off"), default="reference")
    encode.add_argument("--temporal-stride", type=int, default=1)
    encode.add_argument("--amp-dtype", choices=("inherit", "none", "fp16", "bf16"), default="inherit")
    encode.add_argument("--video", action="append")
    encode.add_argument("--max-videos", type=int)
    encode.add_argument("--force", action="store_true")
    encode.add_argument("--allow-non-hamer-env", action="store_true")
    encode.set_defaults(func=command_encode)

    materialize = subparsers.add_parser("materialize")
    materialize.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    materialize.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    materialize.add_argument(
        "--feature-root", type=Path, default=DEFAULT_WORK_ROOT / "hamer_features"
    )
    materialize.add_argument(
        "--scene-root", type=Path, default=DEFAULT_SCENE_ROOT
    )
    materialize.add_argument(
        "--samples-root", type=Path, default=DEFAULT_WORK_ROOT / "samples"
    )
    materialize.add_argument("--seq", nargs="+")
    materialize.add_argument("--limit", type=int)
    materialize.add_argument("--force", action="store_true")
    materialize.set_defaults(func=command_materialize)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    audit.add_argument(
        "--samples-root", type=Path, default=DEFAULT_WORK_ROOT / "samples"
    )
    audit.add_argument("--output", type=Path)
    audit.add_argument("--limit", type=int)
    audit.set_defaults(func=command_audit)

    infer = subparsers.add_parser("infer")
    infer.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    infer.add_argument(
        "--samples-root", type=Path, default=DEFAULT_WORK_ROOT / "samples"
    )
    infer.add_argument("--run-root", type=Path, default=DEFAULT_WORK_ROOT / "epoch99")
    infer.add_argument("--ckpt", type=Path, default=DEFAULT_OURS_CHECKPOINT)
    infer.add_argument("--diffusion-steps", type=int, default=10)
    infer.add_argument("--seed", type=int, default=1234)
    infer.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    infer.add_argument("--seq", nargs="+")
    infer.add_argument("--limit", type=int)
    infer.add_argument("--shard-count", type=int, default=1)
    infer.add_argument("--shard-index", type=int, default=0)
    infer.add_argument("--force", action="store_true")
    infer.set_defaults(func=command_infer)

    metrics = subparsers.add_parser("metrics")
    metrics.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    metrics.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    metrics.add_argument("--run-root", type=Path, default=DEFAULT_WORK_ROOT / "epoch99")
    metrics.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/hawor_raw_ours_bidirectional/epoch99_metrics.json",
    )
    metrics.add_argument("--report-md", type=Path)
    metrics.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    metrics.add_argument("--fps", type=float, default=30.0)
    metrics.add_argument("--seq", nargs="+")
    metrics.add_argument("--limit", type=int)
    metrics.set_defaults(func=command_metrics)

    visualize = subparsers.add_parser("visualize")
    visualize.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    visualize.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    visualize.add_argument("--run-root", type=Path, default=DEFAULT_WORK_ROOT / "epoch99")
    visualize.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "visualizations/hawor_raw_ours_bidirectional/epoch99",
    )
    visualize.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    visualize.add_argument("--seq", nargs="+")
    visualize.add_argument("--video", action="append")
    visualize.add_argument("--top-k", type=int, default=6)
    visualize.add_argument("--fps", type=float, default=30.0)
    visualize.add_argument("--width", type=int, default=960)
    visualize.set_defaults(func=command_visualize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    args.func(args)


if __name__ == "__main__":
    main()
