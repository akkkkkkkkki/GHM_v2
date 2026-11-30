#!/usr/bin/env python3
"""Inspect SHOW3D joints-only packages and visual sidecars in Rerun."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]

HAND_NAMES = ("left", "right")
HAND_COLORS = ((40, 210, 220, 255), (245, 125, 75, 255))
TIGHT_COLOR = (80, 220, 100, 255)
MODEL_COLOR = (40, 170, 255, 255)
DERIVED_COLOR = (255, 210, 50, 255)
EXTERNAL_COLOR = (235, 80, 210, 255)
REPROJECTED_COLOR = (255, 255, 255, 255)
RAW_W2C_COLOR = (180, 180, 180, 255)
NORMALIZED_COLOR = (200, 90, 255, 255)
CAMERA_COLORS = ((90, 150, 255, 255), (255, 190, 70, 255))
SYNTHETIC_JOINT_COLOR = (255, 70, 190, 255)

HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass
class Show3dSample:
    path: Path
    name: str
    join_key: str
    length: int
    width: int
    height: int
    attrs: dict[str, Any]
    image_paths: list[str]
    source_frame_ids: Any
    timestamps: Any
    K: Any
    joints_w: Any
    joints_c: Any
    joint_confidence: Any
    kp2d: Any
    bbox_tight: Any
    bbox_model: Any
    T_w2c_raw: Any
    T_w2c: Any
    hand_valid: Any
    joint_valid: Any
    bbox_valid: Any


@dataclass
class VisualSidecar:
    path: Path
    join_key: str
    mode: str
    rescale_factor: float
    bbox: Any
    bbox_valid: Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write an interactive SHOW3D RGB/bbox/joints/extrinsics check to one Rerun .rrd."
        )
    )
    parser.add_argument(
        "--sample-path",
        type=Path,
        action="append",
        required=True,
        help="SHOW3D seq_*.h5. Repeat for the two headset views of one scene.",
    )
    parser.add_argument(
        "--sidecar-path",
        type=Path,
        action="append",
        default=[],
        help="Optional HaMeR/YOLO visual sidecar. Matched through cache_key/join_key.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "tmp" / "show3d_rerun" / "show3d_geometry_check.rrd",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="JSON summary path. Defaults beside --output.",
    )
    parser.add_argument(
        "--frame-indices",
        type=str,
        default=None,
        help="Comma-separated packed H5 frame indices. Overrides --max-frames.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=48,
        help="Uniformly sample at most this many frames; <=0 logs all frames.",
    )
    parser.add_argument(
        "--annotated-only",
        action="store_true",
        help="Sample only frames where at least one hand passes hand_valid_mask.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=88)
    parser.add_argument("--frustum-depth", type=float, default=0.25)
    parser.add_argument(
        "--spawn",
        action="store_true",
        help="Also connect to a spawned viewer while saving the .rrd.",
    )
    return parser.parse_args()


def _runtime():
    missing = []
    modules = {}
    for name in ("cv2", "h5py", "numpy", "rerun"):
        try:
            modules[name] = __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise RuntimeError(
            "Missing dependencies: " + ", ".join(missing) + ". Run in the genmo environment."
        )
    return modules["cv2"], modules["h5py"], modules["numpy"], modules["rerun"]


def _decode(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _sanitize(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", value).strip("_") or "sample"


def load_sample(path: Path, h5py: Any, np: Any) -> Show3dSample:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as h5_file:
        if _decode(h5_file.attrs.get("dataset_id", "")) != "show3d":
            raise ValueError(f"Not a SHOW3D package: {path}")
        if not bool(h5_file.attrs.get("complete", False)):
            raise ValueError(f"Incomplete SHOW3D package: {path}")
        length = int(h5_file.attrs["length"])
        camera = _decode(
            h5_file["meta"].attrs.get(
                "camera", h5_file.attrs.get("source_camera", path.stem)
            )
        )
        sequence_id = _decode(h5_file.attrs.get("sequence_id", path.stem))
        name = _sanitize(f"{camera}_{path.stem}")
        image_paths = [_decode(value) for value in h5_file["image_paths"][...]]
        values = {
            "source_frame_ids": np.asarray(
                h5_file["meta/video_frame_indices"], dtype=np.int64
            ),
            "timestamps": np.asarray(h5_file["meta/timestamps"], dtype=np.float64),
            "K": np.asarray(h5_file["K_fullimg"], dtype=np.float32),
            "joints_w": np.asarray(h5_file["joints_3d_w"], dtype=np.float32),
            "joints_c": np.asarray(h5_file["joints_3d_c"], dtype=np.float32),
            "joint_confidence": np.asarray(
                h5_file["joint_confidence"], dtype=np.float32
            ),
            "kp2d": np.asarray(h5_file["kp2d"], dtype=np.float32),
            "bbox_tight": np.asarray(h5_file["bbx_tight_xys"], dtype=np.float32),
            "bbox_model": np.asarray(h5_file["bbx_xys"], dtype=np.float32),
            "T_w2c_raw": np.asarray(h5_file["T_w2c_raw"], dtype=np.float32),
            "T_w2c": np.asarray(h5_file["T_w2c"], dtype=np.float32),
            "hand_valid": np.asarray(h5_file["mask/hand_valid_mask"], dtype=bool),
            "joint_valid": np.asarray(h5_file["mask/joint_valid_mask"], dtype=bool),
            "bbox_valid": np.asarray(h5_file["mask/has_bbx_mask"], dtype=bool),
        }
        attrs = {str(key): _json_value(value) for key, value in h5_file.attrs.items()}
        attrs["sequence_id"] = sequence_id
        join_key = _decode(h5_file.attrs["join_key"])
        width = int(h5_file.attrs["image_width"])
        height = int(h5_file.attrs["image_height"])

    if len(image_paths) != length:
        raise ValueError(f"{path}: image_paths length mismatch")
    expected = {
        "source_frame_ids": (length,),
        "timestamps": (length,),
        "joints_w": (length, 2, 21, 3),
        "joints_c": (length, 2, 21, 3),
        "joint_confidence": (length, 2, 21),
        "kp2d": (length, 2, 21, 2),
        "bbox_tight": (length, 2, 3),
        "bbox_model": (length, 2, 3),
        "T_w2c_raw": (length, 4, 4),
        "T_w2c": (length, 4, 4),
        "hand_valid": (length, 2),
        "joint_valid": (length, 2, 21),
        "bbox_valid": (length, 2),
    }
    for key, shape in expected.items():
        if values[key].shape != shape:
            raise ValueError(f"{path}: {key} shape={values[key].shape}, expected={shape}")
    if values["K"].shape != (3, 3):
        raise ValueError(f"{path}: K_fullimg shape={values['K'].shape}")
    return Show3dSample(
        path=path,
        name=name,
        join_key=join_key,
        length=length,
        width=width,
        height=height,
        attrs=attrs,
        image_paths=image_paths,
        **values,
    )


def load_sidecar(path: Path, h5py: Any, np: Any) -> VisualSidecar:
    path = path.expanduser().resolve()
    with h5py.File(path, "r") as h5_file:
        join_key = _decode(
            h5_file.attrs.get("cache_key", h5_file.attrs.get("join_key", path.stem))
        )
        bbox = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
        if "mask/has_bbx_mask" in h5_file:
            bbox_valid = np.asarray(h5_file["mask/has_bbx_mask"], dtype=bool)
        else:
            bbox_valid = np.isfinite(bbox).all(axis=-1) & (bbox[..., 2] > 0)
        mode = _decode(h5_file.attrs.get("visual_frontend_mode", "external"))
        rescale_factor = float(h5_file.attrs.get("hamer_rescale_factor", 1.0))
    if bbox.ndim != 3 or bbox.shape[1:] != (2, 3):
        raise ValueError(f"{path}: invalid sidecar bbx_xys shape={bbox.shape}")
    if bbox_valid.shape != bbox.shape[:2]:
        raise ValueError(f"{path}: invalid sidecar bbox mask shape={bbox_valid.shape}")
    return VisualSidecar(path, join_key, mode, rescale_factor, bbox, bbox_valid)


def transform_points(T: Any, points: Any, np: Any) -> Any:
    return np.einsum("...ij,...hkj->...hki", T[..., :3, :3], points) + T[
        ..., None, None, :3, 3
    ]


def project_points(points: Any, K: Any, np: Any) -> tuple[Any, Any]:
    valid = np.isfinite(points).all(axis=-1) & (points[..., 2] > 1e-6)
    uv = np.zeros((*points.shape[:-1], 2), dtype=np.float32)
    if valid.any():
        selected = points[valid]
        uv[valid, 0] = K[0, 0] * selected[:, 0] / selected[:, 2] + K[0, 2]
        uv[valid, 1] = K[1, 1] * selected[:, 1] / selected[:, 2] + K[1, 2]
    return uv, valid


def sample_metrics(sample: Show3dSample, np: Any) -> dict[str, Any]:
    from_raw = transform_points(sample.T_w2c_raw, sample.joints_w, np)
    w2c_delta = from_raw - sample.joints_c
    valid = sample.joint_valid
    projected, depth_valid = project_points(sample.joints_c, sample.K, np)
    projection_valid = valid & depth_valid
    projection_delta = projected - sample.kp2d

    T0 = sample.T_w2c_raw[0]
    joints_c0_basis = transform_points(T0[None], sample.joints_w, np)
    normalized_chain = transform_points(sample.T_w2c, joints_c0_basis, np)
    normalized_delta = normalized_chain - sample.joints_c

    bbox_mask = sample.bbox_valid
    if bbox_mask.any():
        bbox_center_error = float(
            np.max(np.abs(sample.bbox_model[..., :2] - sample.bbox_tight[..., :2])[bbox_mask])
        )
        bbox_scale_error = float(
            np.max(
                np.abs(
                    sample.bbox_model[..., 2]
                    - 1.5 * sample.bbox_tight[..., 2]
                )[bbox_mask]
            )
        )
        bbox_ratio = (
            sample.bbox_model[..., 2][bbox_mask]
            / sample.bbox_tight[..., 2][bbox_mask]
        )
    else:
        bbox_center_error = 0.0
        bbox_scale_error = 0.0
        bbox_ratio = np.asarray([], dtype=np.float32)

    rotations = sample.T_w2c_raw[:, :3, :3]
    ortho = np.einsum("fji,fjk->fik", rotations, rotations)
    ortho_error = float(np.max(np.abs(ortho - np.eye(3, dtype=np.float32))))
    det = np.linalg.det(rotations)

    def masked_max(values: Any, mask: Any) -> float:
        expanded = np.broadcast_to(mask, values.shape)
        return float(np.max(np.abs(values)[expanded])) if expanded.any() else 0.0

    return {
        "path": str(sample.path),
        "join_key": sample.join_key,
        "sequence_id": sample.attrs["sequence_id"],
        "frames": sample.length,
        "valid_hand_frames": [int(value) for value in sample.hand_valid.sum(axis=0)],
        "valid_bbox_frames": [int(value) for value in sample.bbox_valid.sum(axis=0)],
        "raw_w2c_max_abs_m": masked_max(w2c_delta, valid[..., None]),
        "raw_w2c_mean_joint_l2_m": float(
            np.linalg.norm(w2c_delta, axis=-1)[valid].mean()
        ) if valid.any() else 0.0,
        "projection_max_abs_px": masked_max(
            projection_delta, projection_valid[..., None]
        ),
        "normalized_chain_max_abs_m": masked_max(
            normalized_delta, valid[..., None]
        ),
        "bbox_center_max_abs_px": bbox_center_error,
        "bbox_x1p5_side_max_abs_px": bbox_scale_error,
        "bbox_side_ratio_min": float(bbox_ratio.min()) if bbox_ratio.size else 0.0,
        "bbox_side_ratio_max": float(bbox_ratio.max()) if bbox_ratio.size else 0.0,
        "raw_rotation_orthonormal_max_abs": ortho_error,
        "raw_rotation_det_min": float(det.min()),
        "raw_rotation_det_max": float(det.max()),
        "normalized_T_first_identity_max_abs": float(
            np.max(np.abs(sample.T_w2c[0] - np.eye(4, dtype=np.float32)))
        ),
        "T_w2c_raw_first": sample.T_w2c_raw[0].tolist(),
        "T_w2c_normalized_first": sample.T_w2c[0].tolist(),
    }


def cross_view_metrics(samples: list[Show3dSample], np: Any) -> dict[str, Any] | None:
    if len(samples) < 2:
        return None
    first, second = samples[:2]
    first_scene = "/".join(str(first.attrs["sequence_id"]).split("/")[:2])
    second_scene = "/".join(str(second.attrs["sequence_id"]).split("/")[:2])
    if first_scene != second_scene:
        raise ValueError(
            f"Cross-view samples belong to different scenes: {first_scene} vs {second_scene}"
        )
    if not np.array_equal(first.source_frame_ids, second.source_frame_ids):
        raise ValueError("Cross-view samples must have identical source frame ids")
    valid = first.joint_valid & second.joint_valid
    world_delta = first.joints_w - second.joints_w

    T_c1_from_c0 = np.einsum(
        "fij,fjk->fik", second.T_w2c_raw, np.linalg.inv(first.T_w2c_raw)
    )
    c0_to_c1 = transform_points(T_c1_from_c0, first.joints_c, np)
    camera_delta = c0_to_c1 - second.joints_c

    world_l2 = np.linalg.norm(world_delta, axis=-1)[valid]
    camera_l2 = np.linalg.norm(camera_delta, axis=-1)[valid]

    def max_abs(values: Any) -> float:
        expanded = np.broadcast_to(valid[..., None], values.shape)
        return float(np.max(np.abs(values)[expanded])) if expanded.any() else 0.0

    return {
        "views": [first.name, second.name],
        "valid_joint_count": int(valid.sum()),
        "world_joint_max_abs_m": max_abs(world_delta),
        "camera0_to_camera1_max_abs_m": max_abs(camera_delta),
        "world_joint_mean_l2_m": float(world_l2.mean()) if world_l2.size else 0.0,
        "world_joint_max_l2_m": float(world_l2.max()) if world_l2.size else 0.0,
        "camera0_to_camera1_mean_l2_m": (
            float(camera_l2.mean()) if camera_l2.size else 0.0
        ),
        "camera0_to_camera1_max_l2_m": (
            float(camera_l2.max()) if camera_l2.size else 0.0
        ),
    }


def choose_indices(
    length: int,
    args: argparse.Namespace,
    samples: list[Show3dSample],
    np: Any,
) -> list[int]:
    candidates = np.arange(length, dtype=np.int64)
    if args.annotated_only:
        annotated = np.zeros(length, dtype=bool)
        for sample in samples:
            annotated |= sample.hand_valid.any(axis=1)
        candidates = candidates[annotated]
        if not len(candidates):
            raise ValueError("No annotated frames found")
    if args.frame_indices:
        indices = sorted({int(value.strip()) for value in args.frame_indices.split(",") if value.strip()})
        if args.annotated_only:
            allowed = set(int(value) for value in candidates)
            indices = [idx for idx in indices if idx in allowed]
    elif args.max_frames <= 0 or len(candidates) <= args.max_frames:
        indices = [int(value) for value in candidates]
    else:
        positions = np.linspace(0, len(candidates) - 1, args.max_frames).astype(np.int64)
        indices = sorted({int(candidates[position]) for position in positions})
    if not indices:
        raise ValueError("No frame indices selected")
    invalid = [idx for idx in indices if idx < 0 or idx >= length]
    if invalid:
        raise ValueError(f"Frame indices out of range [0,{length - 1}]: {invalid}")
    return indices


class FrameReader:
    def __init__(self, cv2: Any):
        self.cv2 = cv2
        self.captures: dict[str, Any] = {}
        self.next_frames: dict[str, int] = {}

    def read_bgr(self, uri: str) -> Any:
        if "#frame=" not in uri:
            image = self.cv2.imread(uri)
            if image is None:
                raise FileNotFoundError(uri)
            return image
        video_path, frame_text = uri.rsplit("#frame=", 1)
        frame_idx = int(frame_text)
        capture = self.captures.get(video_path)
        if capture is None:
            capture = self.cv2.VideoCapture(video_path)
            if not capture.isOpened():
                raise OSError(f"Failed to open video: {video_path}")
            self.captures[video_path] = capture
            self.next_frames[video_path] = 0
        next_frame = self.next_frames[video_path]
        gap = frame_idx - next_frame
        if 0 < gap <= 64:
            for _ in range(gap):
                if not capture.grab():
                    raise OSError(f"Failed to seek {video_path} to frame {frame_idx}")
        elif gap != 0:
            capture.set(self.cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = capture.read()
        self.next_frames[video_path] = frame_idx + 1
        if not ok or frame is None:
            raise OSError(f"Failed to read {video_path} frame {frame_idx}")
        return frame

    def close(self) -> None:
        for capture in self.captures.values():
            capture.release()
        self.captures.clear()


def start_recording(rr: Any, output: Path, spawn: bool) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    rr.init("show3d_geometry_check", recording_id=output.stem)
    if spawn and all(hasattr(rr, name) for name in ("spawn", "set_sinks", "FileSink", "GrpcSink")):
        rr.spawn()
        rr.set_sinks(rr.FileSink(str(output)), rr.GrpcSink())
    else:
        rr.save(str(output))


def set_blueprint(rr: Any, samples: list[Show3dSample]) -> None:
    try:
        import rerun.blueprint as rrb

        image_views = [
            rrb.Spatial2DView(origin=f"/images/{sample.name}", name=f"RGB {sample.name}")
            for sample in samples
        ]
        camera_views = [
            rrb.Spatial3DView(
                origin=f"/camera_space/{sample.name}", name=f"camera {sample.name}"
            )
            for sample in samples
        ]
        blueprint = rrb.Blueprint(
            rrb.Horizontal(
                rrb.Vertical(*image_views),
                rrb.Vertical(
                    rrb.Spatial3DView(
                        origin="/rig_space_nonphysical", name="moving rig (nonphysical)"
                    ),
                    rrb.Tabs(*camera_views),
                    rrb.Tabs(
                        rrb.TextDocumentView(origin="/summary", name="summary"),
                        rrb.TextDocumentView(
                            origin="/frame_status", name="annotation status"
                        ),
                        rrb.TimeSeriesView(origin="/metrics", name="errors"),
                    ),
                ),
                column_shares=[1.2, 1.0],
            ),
            collapse_panels=True,
        )
        rr.send_blueprint(blueprint)
    except Exception as exc:
        print(f"[warn] could not install Rerun blueprint: {exc}", file=sys.stderr)


def _log_or_clear(rr: Any, path: str, archetype: Any | None, *, static: bool = False) -> None:
    if archetype is None:
        rr.log(path, rr.Clear(recursive=True))
    else:
        rr.log(path, archetype, static=static)


def log_boxes(
    rr: Any,
    path: str,
    boxes: Any,
    valid: Any,
    color: tuple[int, int, int, int],
    label: str,
    np: Any,
) -> None:
    selected = [idx for idx in range(2) if bool(valid[idx]) and float(boxes[idx, 2]) > 0]
    if not selected:
        _log_or_clear(rr, path, None)
        return
    centers = np.asarray([boxes[idx, :2] for idx in selected], dtype=np.float32)
    sizes = np.asarray([[boxes[idx, 2], boxes[idx, 2]] for idx in selected], dtype=np.float32)
    labels = [f"{label}:{HAND_NAMES[idx]}" for idx in selected]
    colors = np.tile(np.asarray(color, dtype=np.uint8), (len(selected), 1))
    _log_or_clear(
        rr,
        path,
        rr.Boxes2D(centers=centers, sizes=sizes, colors=colors, labels=labels, show_labels=False),
    )


def log_skeleton_2d(
    rr: Any,
    root: str,
    points: Any,
    valid: Any,
    color: tuple[int, int, int, int],
    np: Any,
) -> None:
    rr.log(root, rr.Clear(recursive=True))
    valid_ids = np.flatnonzero(valid)
    if len(valid_ids):
        rr.log(
            f"{root}/points",
            rr.Points2D(
                points[valid_ids],
                colors=np.tile(np.asarray(color, dtype=np.uint8), (len(valid_ids), 1)),
                radii=3.0,
                keypoint_ids=valid_ids.astype(np.int32),
            ),
        )
    strips = [points[[a, b]] for a, b in HAND_EDGES if valid[a] and valid[b]]
    if strips:
        rr.log(f"{root}/bones", rr.LineStrips2D(strips, colors=np.asarray(color, dtype=np.uint8), radii=1.5))
    if bool(valid[0]) and np.isfinite(points[1]).all():
        rr.log(
            f"{root}/joint1_interpolated_not_supervised",
            rr.Points2D([points[1]], colors=[SYNTHETIC_JOINT_COLOR], radii=5.0),
        )


def log_skeleton_3d(
    rr: Any,
    root: str,
    points: Any,
    valid: Any,
    color: tuple[int, int, int, int],
    np: Any,
    *,
    points_only: bool = False,
) -> None:
    rr.log(root, rr.Clear(recursive=True))
    valid_ids = np.flatnonzero(valid)
    if len(valid_ids):
        rr.log(
            f"{root}/points",
            rr.Points3D(
                points[valid_ids],
                colors=np.tile(np.asarray(color, dtype=np.uint8), (len(valid_ids), 1)),
                radii=0.004 if not points_only else 0.0025,
                keypoint_ids=valid_ids.astype(np.int32),
            ),
        )
    if not points_only:
        strips = [points[[a, b]] for a, b in HAND_EDGES if valid[a] and valid[b]]
        if strips:
            rr.log(f"{root}/bones", rr.LineStrips3D(strips, colors=np.asarray(color, dtype=np.uint8), radii=0.002))
    if bool(valid[0]) and np.isfinite(points[1]).all() and not points_only:
        rr.log(
            f"{root}/joint1_interpolated_not_supervised",
            rr.Points3D([points[1]], colors=[SYNTHETIC_JOINT_COLOR], radii=0.006),
        )


def camera_geometry(sample: Show3dSample, frame_idx: int, depth: float, np: Any) -> tuple[Any, Any, Any]:
    T_c2w = np.linalg.inv(sample.T_w2c_raw[frame_idx])
    center = T_c2w[:3, 3]
    corners_uv = np.asarray(
        [[0, 0], [sample.width - 1, 0], [sample.width - 1, sample.height - 1], [0, sample.height - 1]],
        dtype=np.float32,
    )
    corners_c = np.column_stack(
        [
            (corners_uv[:, 0] - sample.K[0, 2]) * depth / sample.K[0, 0],
            (corners_uv[:, 1] - sample.K[1, 2]) * depth / sample.K[1, 1],
            np.full(4, depth, dtype=np.float32),
        ]
    )
    corners_w = corners_c @ T_c2w[:3, :3].T + center
    strips = [np.stack([center, corner]) for corner in corners_w]
    strips.append(np.concatenate([corners_w, corners_w[:1]], axis=0))
    axis_vectors = T_c2w[:3, :3] * 0.08
    return center, strips, axis_vectors.T


def markdown_summary(
    samples: list[Show3dSample],
    reports: list[dict[str, Any]],
    cross_report: dict[str, Any] | None,
    indices: list[int],
    sidecars: list[VisualSidecar],
) -> str:
    lines = [
        "# SHOW3D geometry check",
        "",
        "> `rig_space_nonphysical` is the per-frame moving SHOW3D rig frame. It is not a physical global world or a physical first-frame c0.",
        "",
        "**Real exported 2D layers:** `bbx_tight_xys`, `bbx_xys (tight x1.5)`, and `kp2d`.",
        "",
        "**Diagnostic layer:** `derived_tight_x2_hamer_crop` is computed only for comparison and is not stored in the main H5.",
        "",
        "Joint 1 is interpolated because UmeTrack lacks MANO thumb-proximal; it is magenta and excluded from supervision.",
        "",
        "The source hand pose is automatic mono-tracking, not human-annotated GT. Confidence/masks do not guarantee pixel-perfect alignment.",
        "",
        f"Logged packed frames: `{indices}`",
        "",
        "| view | raw w2c max (m) | reprojection max (px) | normalized chain max (m) | bbox x1.5 error (px) |",
        "|---|---:|---:|---:|---:|",
    ]
    for sample, report in zip(samples, reports):
        lines.append(
            f"| {sample.name} | {report['raw_w2c_max_abs_m']:.3e} | "
            f"{report['projection_max_abs_px']:.3e} | "
            f"{report['normalized_chain_max_abs_m']:.3e} | "
            f"{report['bbox_x1p5_side_max_abs_px']:.3e} |"
        )
    lines.extend(["", "## Rotation and bbox diagnostics", ""])
    for sample, report in zip(samples, reports):
        lines.append(
            f"- `{sample.name}`: rotation ortho max `{report['raw_rotation_orthonormal_max_abs']:.3e}`, "
            f"det range `[{report['raw_rotation_det_min']:.9f}, {report['raw_rotation_det_max']:.9f}]`, "
            f"bbox side ratio `[{report['bbox_side_ratio_min']:.6f}, {report['bbox_side_ratio_max']:.6f}]`."
        )
    if cross_report is not None:
        lines.extend(
            [
                "",
                "## Cross-view",
                "",
                f"- Rig-space joint max error: `{cross_report['world_joint_max_abs_m']:.3e} m`",
                f"- Camera0-to-camera1 joint max error: `{cross_report['camera0_to_camera1_max_abs_m']:.3e} m`",
            ]
        )
    if sidecars:
        lines.extend(["", "## External sidecars", ""])
        for sidecar in sidecars:
            lines.append(
                f"- `{sidecar.join_key}`: mode=`{sidecar.mode}`, HaMeR rescale=`{sidecar.rescale_factor:g}`, path=`{sidecar.path}`"
            )
    else:
        lines.extend(
            [
                "",
                "No external sidecar was supplied. Therefore this recording contains no real YOLO bbox.",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    cv2, h5py, np, rr = _runtime()
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be in [1,100]")
    if args.frustum_depth <= 0:
        raise ValueError("--frustum-depth must be positive")

    samples = [load_sample(path, h5py, np) for path in args.sample_path]
    if len({sample.name for sample in samples}) != len(samples):
        raise ValueError("Duplicate SHOW3D sample view names")
    length = min(sample.length for sample in samples)
    if any(sample.length != length for sample in samples):
        raise ValueError("Combined SHOW3D views must have equal lengths")
    if len(samples) > 1:
        reference_ids = samples[0].source_frame_ids
        for sample in samples[1:]:
            if not np.array_equal(reference_ids, sample.source_frame_ids):
                raise ValueError("Combined SHOW3D views must use identical source frames")

    sidecars = [load_sidecar(path, h5py, np) for path in args.sidecar_path]
    sidecar_by_key = {sidecar.join_key: sidecar for sidecar in sidecars}
    if len(sidecar_by_key) != len(sidecars):
        raise ValueError("Duplicate visual sidecar join keys")
    for sidecar in sidecars:
        if sidecar.join_key not in {sample.join_key for sample in samples}:
            raise ValueError(f"No SHOW3D sample matches sidecar {sidecar.join_key}")
        if sidecar.bbox.shape[0] != length:
            raise ValueError(f"Sidecar length mismatch: {sidecar.path}")

    indices = choose_indices(length, args, samples, np)
    reports = [sample_metrics(sample, np) for sample in samples]
    cross_report = cross_view_metrics(samples, np)
    summary = {
        "samples": reports,
        "cross_view": cross_report,
        "logged_packed_frames": indices,
        "logged_source_frames": [int(samples[0].source_frame_ids[idx]) for idx in indices],
        "sidecars": [
            {
                "path": str(sidecar.path),
                "join_key": sidecar.join_key,
                "mode": sidecar.mode,
                "hamer_rescale_factor": sidecar.rescale_factor,
            }
            for sidecar in sidecars
        ],
        "coordinate_warning": (
            "SHOW3D joints_3d_w uses a per-frame moving rig frame; it is not a physical global world/c0."
        ),
        "annotated_only": bool(args.annotated_only),
    }
    summary_path = args.summary or args.output.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    start_recording(rr, args.output, args.spawn)
    set_blueprint(rr, samples)
    summary_markdown = markdown_summary(samples, reports, cross_report, indices, sidecars)
    rr.log("/summary", rr.TextDocument(summary_markdown, media_type="text/markdown"), static=True)
    rr.log(
        "/rig_space_nonphysical/coordinate_warning",
        rr.TextDocument(summary["coordinate_warning"], media_type="text/plain"),
        static=True,
    )
    rr.log(
        "/rig_space_nonphysical/axes",
        rr.Arrows3D(
            origins=np.zeros((3, 3), dtype=np.float32),
            vectors=np.eye(3, dtype=np.float32) * 0.15,
            colors=[[255, 60, 60, 255], [60, 255, 60, 255], [60, 100, 255, 255]],
            labels=["rig +x", "rig +y", "rig +z"],
        ),
        static=True,
    )

    for sample in samples:
        try:
            rr.log(f"/camera_space/{sample.name}", rr.ViewCoordinates.RDF, static=True)
        except Exception:
            pass

    reader = FrameReader(cv2)
    try:
        for packed_idx in indices:
            source_frame = int(samples[0].source_frame_ids[packed_idx])
            rr.set_time("source_frame", sequence=source_frame)
            for sample_idx, sample in enumerate(samples):
                image_root = f"/images/{sample.name}"
                frame_bgr = reader.read_bgr(sample.image_paths[packed_idx])
                ok, encoded = cv2.imencode(
                    ".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]
                )
                if not ok:
                    raise RuntimeError(f"JPEG encoding failed: {sample.image_paths[packed_idx]}")
                rr.log(
                    f"{image_root}/rgb",
                    rr.EncodedImage(contents=encoded.tobytes(), media_type="image/jpeg"),
                )
                confidences = sample.joint_confidence[packed_idx, :, 0]
                rr.log(
                    f"/frame_status/{sample.name}",
                    rr.TextDocument(
                        f"packed={packed_idx}, source={source_frame}; "
                        f"left confidence={confidences[0]:.3f}, valid={bool(sample.hand_valid[packed_idx, 0])}; "
                        f"right confidence={confidences[1]:.3f}, valid={bool(sample.hand_valid[packed_idx, 1])}",
                        media_type="text/plain",
                    ),
                )
                rr.log(
                    f"/metrics/{sample.name}/left_confidence",
                    rr.Scalars(float(confidences[0])),
                )
                rr.log(
                    f"/metrics/{sample.name}/right_confidence",
                    rr.Scalars(float(confidences[1])),
                )
                log_boxes(
                    rr,
                    f"{image_root}/bbox/real_tight_x1",
                    sample.bbox_tight[packed_idx],
                    sample.bbox_valid[packed_idx],
                    TIGHT_COLOR,
                    "real tight x1",
                    np,
                )
                log_boxes(
                    rr,
                    f"{image_root}/bbox/real_model_x1p5",
                    sample.bbox_model[packed_idx],
                    sample.bbox_valid[packed_idx],
                    MODEL_COLOR,
                    "real model x1.5",
                    np,
                )
                derived_x2 = sample.bbox_tight[packed_idx].copy()
                derived_x2[:, 2] *= 2.0
                log_boxes(
                    rr,
                    f"{image_root}/bbox/derived_tight_x2_hamer_crop",
                    derived_x2,
                    sample.bbox_valid[packed_idx],
                    DERIVED_COLOR,
                    "derived tight x2",
                    np,
                )

                projected, projected_valid = project_points(
                    sample.joints_c[packed_idx], sample.K, np
                )
                for hand_idx, hand_name in enumerate(HAND_NAMES):
                    valid = sample.joint_valid[packed_idx, hand_idx]
                    log_skeleton_2d(
                        rr,
                        f"{image_root}/kp2d_stored/{hand_name}",
                        sample.kp2d[packed_idx, hand_idx],
                        valid,
                        HAND_COLORS[hand_idx],
                        np,
                    )
                    reproject_valid = valid & projected_valid[hand_idx]
                    points = projected[hand_idx, reproject_valid]
                    reproj_path = f"{image_root}/kp2d_reprojected_from_joints_c/{hand_name}"
                    if len(points):
                        rr.log(
                            reproj_path,
                            rr.Points2D(points, colors=[REPROJECTED_COLOR], radii=1.5),
                        )
                    else:
                        rr.log(reproj_path, rr.Clear(recursive=True))

                sidecar = sidecar_by_key.get(sample.join_key)
                if sidecar is not None:
                    log_boxes(
                        rr,
                        f"{image_root}/bbox/external_{_sanitize(sidecar.mode)}_stored",
                        sidecar.bbox[packed_idx],
                        sidecar.bbox_valid[packed_idx],
                        EXTERNAL_COLOR,
                        f"external {sidecar.mode}",
                        np,
                    )
                    crop = sidecar.bbox[packed_idx].copy()
                    crop[:, 2] *= sidecar.rescale_factor
                    log_boxes(
                        rr,
                        f"{image_root}/bbox/external_{_sanitize(sidecar.mode)}_hamer_crop",
                        crop,
                        sidecar.bbox_valid[packed_idx],
                        NORMALIZED_COLOR,
                        f"{sidecar.mode} crop x{sidecar.rescale_factor:g}",
                        np,
                    )

                from_raw = transform_points(
                    sample.T_w2c_raw[packed_idx : packed_idx + 1],
                    sample.joints_w[packed_idx : packed_idx + 1],
                    np,
                )[0]
                joints_c0_basis = transform_points(
                    sample.T_w2c_raw[0:1],
                    sample.joints_w[packed_idx : packed_idx + 1],
                    np,
                )
                from_normalized = transform_points(
                    sample.T_w2c[packed_idx : packed_idx + 1], joints_c0_basis, np
                )[0]
                for hand_idx, hand_name in enumerate(HAND_NAMES):
                    valid = sample.joint_valid[packed_idx, hand_idx]
                    log_skeleton_3d(
                        rr,
                        f"/rig_space_nonphysical/hands/{hand_name}/{sample.name}_stored",
                        sample.joints_w[packed_idx, hand_idx],
                        valid,
                        HAND_COLORS[hand_idx],
                        np,
                        points_only=sample_idx > 0,
                    )
                    camera_root = f"/camera_space/{sample.name}/{hand_name}"
                    log_skeleton_3d(
                        rr,
                        f"{camera_root}/joints_c_stored",
                        sample.joints_c[packed_idx, hand_idx],
                        valid,
                        HAND_COLORS[hand_idx],
                        np,
                    )
                    log_skeleton_3d(
                        rr,
                        f"{camera_root}/from_T_w2c_raw_joints_w",
                        from_raw[hand_idx],
                        valid,
                        RAW_W2C_COLOR,
                        np,
                        points_only=True,
                    )
                    log_skeleton_3d(
                        rr,
                        f"{camera_root}/from_normalized_T_pseudo_c0",
                        from_normalized[hand_idx],
                        valid,
                        NORMALIZED_COLOR,
                        np,
                        points_only=True,
                    )

                center, frustum, axes = camera_geometry(
                    sample, packed_idx, args.frustum_depth, np
                )
                camera_path = f"/rig_space_nonphysical/cameras/{sample.name}/current"
                rr.log(
                    f"{camera_path}/center",
                    rr.Points3D(
                        [center],
                        colors=[CAMERA_COLORS[sample_idx % len(CAMERA_COLORS)]],
                        radii=0.012,
                    ),
                )
                rr.log(
                    f"{camera_path}/frustum",
                    rr.LineStrips3D(
                        frustum,
                        colors=[CAMERA_COLORS[sample_idx % len(CAMERA_COLORS)]],
                        radii=0.0015,
                    ),
                )
                rr.log(
                    f"{camera_path}/axes",
                    rr.Arrows3D(
                        origins=np.repeat(center[None], 3, axis=0),
                        vectors=axes,
                        colors=[[255, 60, 60, 255], [60, 255, 60, 255], [60, 100, 255, 255]],
                        labels=["camera +x", "camera +y", "camera +z"],
                    ),
                )

                valid = sample.joint_valid[packed_idx]
                valid_xyz = np.broadcast_to(valid[..., None], from_raw.shape)
                raw_error = float(
                    np.max(np.abs(from_raw - sample.joints_c[packed_idx])[valid_xyz])
                ) if valid.any() else 0.0
                projection_mask = valid & projected_valid
                projection_xy = np.broadcast_to(
                    projection_mask[..., None], projected.shape
                )
                reproj_error = float(
                    np.max(
                        np.abs(projected - sample.kp2d[packed_idx])[projection_xy]
                    )
                ) if projection_mask.any() else 0.0
                rr.log(f"/metrics/{sample.name}/raw_w2c_max_abs_m", rr.Scalars(raw_error))
                rr.log(f"/metrics/{sample.name}/projection_max_abs_px", rr.Scalars(reproj_error))
    finally:
        reader.close()
        for name in ("disconnect", "shutdown"):
            fn = getattr(rr, name, None)
            if fn is not None:
                try:
                    fn()
                    break
                except Exception:
                    pass

    print(f"Rerun recording: {args.output.resolve()}")
    print(f"Summary: {summary_path.resolve()}")
    for report in reports:
        print(
            f"{report['join_key']}: raw_w2c={report['raw_w2c_max_abs_m']:.3e} m "
            f"projection={report['projection_max_abs_px']:.3e} px "
            f"bbox_x1.5={report['bbox_x1p5_side_max_abs_px']:.3e} px"
        )
    if cross_report is not None:
        print(
            "cross_view: "
            f"world={cross_report['world_joint_max_abs_m']:.3e} m "
            f"camera={cross_report['camera0_to_camera1_max_abs_m']:.3e} m"
        )


if __name__ == "__main__":
    main()
