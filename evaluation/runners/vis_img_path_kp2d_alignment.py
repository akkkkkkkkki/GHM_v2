from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import h5py
import numpy as np
from PIL import Image


PACKED_ROOT = Path("/inspire/dataset/mano-hand/v5")
TACO_ROOT = Path("/inspire/dataset/taco/v1")
H2O_ROOT = Path("/inspire/dataset/h2o/v1")
HOI4D_ROOT = Path("/inspire/dataset/hoi4d/v1/HOI4D/HOI4D_release")
HOT3D_PROCESSED_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed")
OAKINK2_ROOT = Path("/inspire/dataset/oakink2/21705616140d726607027e70d58b7837f442ffd8/OakInk-v2/data")

OAKINK2_CAMERA_SERIAL = {
    "allocentric_left": "104422070088",
    "allocentric_right": "104422070904",
    "egocentric": "104422070969",
    "allocentric_top": "104422071041",
}

HAND_NAMES = ("left", "right")
HAND_COLORS = (
    (50, 220, 255),  # RGB-ish cyan/yellow pair, passed directly to cv2 on RGB arrays.
    (255, 210, 40),
)
SKELETON = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass(frozen=True)
class ResolvedSeq:
    dataset: str
    split: str
    h5_path: Path
    uris: list[str]
    source_kind: str
    source_meta: dict[str, Any]


def _decode_text(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "tolist"):
        return _decode_text(value.tolist())
    if isinstance(value, list):
        return [_decode_text(item) for item in value]
    return value


def _attrs(group: h5py.Group | h5py.File) -> dict[str, Any]:
    return {key: _decode_text(value) for key, value in group.attrs.items()}


def _json_attr(attrs: dict[str, Any], key: str) -> dict[str, Any]:
    value = attrs.get(key)
    if not value:
        return {}
    if isinstance(value, dict):
        return value
    return json.loads(str(value))


def _raw_frame_ids(h5: h5py.File) -> np.ndarray:
    if "meta" in h5 and "raw_frame_ids" in h5["meta"]:
        return np.asarray(h5["meta/raw_frame_ids"][()], dtype=np.int64)
    length = int(h5["kp2d"].shape[0])
    meta_attrs = _attrs(h5["meta"]) if "meta" in h5 else {}
    first = int(meta_attrs.get("first_frame_idx", meta_attrs.get("raw_frame_start", 0)))
    return np.arange(first, first + length, dtype=np.int64)


def _resolve_taco(h5: h5py.File, h5_path: Path, dataset: str, split: str) -> ResolvedSeq:
    meta_attrs = _attrs(h5["meta"])
    info = _json_attr(meta_attrs, "extrinsics_sidecar_meta_json")
    frame_ids = _raw_frame_ids(h5)
    cam_id = str(info["camID"])
    task = str(info["taskTriplet"])
    video_time = str(info["videoTime"])
    if cam_id == "ego":
        video = TACO_ROOT / "Egocentric_RGB_Videos" / task / video_time / "color.mp4"
    else:
        video = TACO_ROOT / "Allocentric_RGB_Videos" / task / video_time / f"{cam_id}.mp4"
    uris = [f"{video}#frame={int(frame_id):06d}" for frame_id in frame_ids]
    return ResolvedSeq(dataset, split, h5_path, uris, "video", info)


def _resolve_hoi4d(h5: h5py.File, h5_path: Path, dataset: str, split: str) -> ResolvedSeq:
    meta_attrs = _attrs(h5["meta"])
    info = _json_attr(meta_attrs, "extrinsics_sidecar_meta_json")
    seq_id = str(info.get("seq_id") or str(h5.attrs.get("join_key")).rsplit("_validclip_", 1)[0])
    video = HOI4D_ROOT / seq_id / "align_rgb" / "image.mp4"
    frame_ids = _raw_frame_ids(h5)
    uris = [f"{video}#frame={int(frame_id):06d}" for frame_id in frame_ids]
    return ResolvedSeq(dataset, split, h5_path, uris, "video", info)


def _resolve_h2o(h5: h5py.File, h5_path: Path, dataset: str, split: str) -> ResolvedSeq:
    meta_attrs = _attrs(h5["meta"])
    seq_id = str(meta_attrs["sequence_id"])
    frame_ids = _raw_frame_ids(h5)
    uris = [str(H2O_ROOT / seq_id / "rgb" / f"{int(frame_id):06d}.png") for frame_id in frame_ids]
    return ResolvedSeq(dataset, split, h5_path, uris, "image", meta_attrs)


def _resolve_hot3d(h5: h5py.File, h5_path: Path, dataset: str, split: str) -> ResolvedSeq:
    meta_attrs = _attrs(h5["meta"])
    sequence_id = str(meta_attrs["sequence_id"])
    if "raw_timestamp_ns" not in h5["meta"]:
        raise KeyError(f"missing meta/raw_timestamp_ns in {h5_path}")
    timestamps = np.asarray(h5["meta/raw_timestamp_ns"][()], dtype=np.int64)
    uris = [
        str(HOT3D_PROCESSED_ROOT / sequence_id / "undistort_images" / "camera-rgb" / f"{int(ts)}.png")
        for ts in timestamps
    ]
    return ResolvedSeq(dataset, split, h5_path, uris, "image", meta_attrs)


def _resolve_oakink2clip(h5: h5py.File, h5_path: Path, dataset: str, split: str) -> ResolvedSeq:
    meta_attrs = _attrs(h5["meta"])
    info = _json_attr(meta_attrs, "extrinsics_sidecar_meta_json")
    seq_token = str(info.get("seq_token") or meta_attrs["seq_token"])
    cam_name = str(info["cam_name"])
    try:
        cam_serial = OAKINK2_CAMERA_SERIAL[cam_name]
    except KeyError as exc:
        raise KeyError(f"unknown OakInk2 camera name {cam_name!r} in {h5_path}") from exc
    frame_ids = _raw_frame_ids(h5)
    uris = [str(OAKINK2_ROOT / seq_token / cam_serial / f"{int(frame_id):06d}.png") for frame_id in frame_ids]
    source_meta = dict(info)
    source_meta["cam_serial"] = cam_serial
    return ResolvedSeq(dataset, split, h5_path, uris, "image", source_meta)


def _resolve_arctic(h5: h5py.File, h5_path: Path, dataset: str, split: str) -> ResolvedSeq:
    attrs = _attrs(h5)
    image_paths_raw = attrs.get("image_paths")
    if not image_paths_raw:
        raise KeyError(f"missing top-level image_paths attr in {h5_path}")
    image_paths = json.loads(str(image_paths_raw)) if isinstance(image_paths_raw, str) else list(image_paths_raw)
    return ResolvedSeq(dataset, split, h5_path, [str(path) for path in image_paths], "image", _attrs(h5["meta"]))


RESOLVERS = {
    "arctic": _resolve_arctic,
    "h2o": _resolve_h2o,
    "hoi4d": _resolve_hoi4d,
    "hot3d": _resolve_hot3d,
    "oakink2clip": _resolve_oakink2clip,
    "taco": _resolve_taco,
}


def resolve_seq(h5_path: Path) -> ResolvedSeq:
    dataset = h5_path.parent.parent.name
    split = h5_path.parent.name
    try:
        resolver = RESOLVERS[dataset]
    except KeyError as exc:
        raise KeyError(f"unsupported dataset {dataset!r}; supported: {sorted(RESOLVERS)}") from exc
    with h5py.File(h5_path, "r") as h5:
        resolved = resolver(h5, h5_path, dataset, split)
        length = int(h5["kp2d"].shape[0])
    if len(resolved.uris) != length:
        raise ValueError(f"resolved {len(resolved.uris)} image URIs but kp2d length is {length}: {h5_path}")
    return resolved


class VideoReaderCache:
    def __init__(self) -> None:
        self._captures: dict[str, cv2.VideoCapture] = {}

    def read(self, video_path: str, frame_idx: int) -> np.ndarray:
        cap = self._captures.get(video_path)
        if cap is None:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise OSError(f"failed to open video: {video_path}")
            self._captures[video_path] = cap
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise OSError(f"failed to read frame {frame_idx} from {video_path}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        for cap in self._captures.values():
            cap.release()
        self._captures.clear()


def read_uri(uri: str, video_cache: VideoReaderCache) -> np.ndarray:
    if "#frame=" in uri:
        video_path, frame_part = uri.rsplit("#frame=", 1)
        return video_cache.read(video_path, int(frame_part))
    with Image.open(uri) as image:
        return np.asarray(image.convert("RGB"))


def _resize_with_points(
    image: np.ndarray,
    points: np.ndarray,
    max_panel_width: int,
    max_panel_height: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(max_panel_width / max(width, 1), max_panel_height / max(height, 1), 1.0)
    if scale < 1.0:
        new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
        points = points * scale
    return image, points, scale


def _valid_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    finite = np.isfinite(points).all(axis=-1)
    nonzero = np.linalg.norm(points, axis=-1) > 1e-4
    return finite & nonzero


def draw_kp2d(image: np.ndarray, kp2d: np.ndarray, hand_valid: np.ndarray | None = None) -> np.ndarray:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for hand_idx in range(min(kp2d.shape[0], len(HAND_NAMES))):
        if hand_valid is not None and hand_idx < hand_valid.shape[0] and not bool(hand_valid[hand_idx]):
            continue
        points = np.asarray(kp2d[hand_idx], dtype=np.float32)
        valid = _valid_points(points)
        if int(valid.sum()) < 3:
            continue
        color = HAND_COLORS[hand_idx]
        for j0, j1 in SKELETON:
            if j0 >= points.shape[0] or j1 >= points.shape[0] or not (valid[j0] and valid[j1]):
                continue
            p0 = tuple(np.round(points[j0]).astype(int))
            p1 = tuple(np.round(points[j1]).astype(int))
            if not (_near_canvas(p0, width, height) or _near_canvas(p1, width, height)):
                continue
            cv2.line(canvas, p0, p1, color, 2, lineType=cv2.LINE_AA)
        for joint_idx, point in enumerate(points):
            if not valid[joint_idx]:
                continue
            p = tuple(np.round(point).astype(int))
            if not _inside_canvas(p, width, height):
                continue
            radius = 5 if joint_idx == 0 else 3
            cv2.circle(canvas, p, radius, color, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, p, radius + 1, (0, 0, 0), 1, lineType=cv2.LINE_AA)

        visible_points = points[valid]
        x0, y0 = np.floor(np.nanmin(visible_points, axis=0)).astype(int)
        x1, y1 = np.ceil(np.nanmax(visible_points, axis=0)).astype(int)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width - 1, x1), min(height - 1, y1)
        if x1 > x0 and y1 > y0:
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
            cv2.putText(
                canvas,
                HAND_NAMES[hand_idx],
                (x0, max(16, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                lineType=cv2.LINE_AA,
            )
    return canvas


def _inside_canvas(point: tuple[int, int], width: int, height: int) -> bool:
    x, y = point
    return 0 <= x < width and 0 <= y < height


def _near_canvas(point: tuple[int, int], width: int, height: int) -> bool:
    x, y = point
    margin = max(width, height)
    return -margin <= x < width + margin and -margin <= y < height + margin


def add_title_bar(image: np.ndarray, lines: list[str]) -> np.ndarray:
    bar_height = 24 + 18 * max(0, len(lines) - 1)
    bar = np.full((bar_height, image.shape[1], 3), 24, dtype=np.uint8)
    y = 17
    for idx, line in enumerate(lines):
        color = (245, 245, 245) if idx == 0 else (190, 190, 190)
        cv2.putText(bar, line[:140], (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, lineType=cv2.LINE_AA)
        y += 18
    return np.concatenate([bar, image], axis=0)


def parse_frame_selector(selector: str, length: int) -> list[int]:
    if length <= 0:
        return []
    selected: list[int] = []
    for item in selector.split(","):
        item = item.strip().lower()
        if not item:
            continue
        if item in {"first", "start"}:
            idx = 0
        elif item in {"middle", "mid", "center"}:
            idx = length // 2
        elif item in {"last", "end"}:
            idx = length - 1
        else:
            idx = int(item)
            if idx < 0:
                idx = length + idx
        if 0 <= idx < length and idx not in selected:
            selected.append(idx)
    return selected


def make_contact_sheet(panels: list[np.ndarray], columns: int, fill: int = 32) -> np.ndarray:
    if not panels:
        raise ValueError("no panels to render")
    columns = max(1, columns)
    rows = (len(panels) + columns - 1) // columns
    panel_width = max(panel.shape[1] for panel in panels)
    panel_height = max(panel.shape[0] for panel in panels)
    sheet = np.full((rows * panel_height, columns * panel_width, 3), fill, dtype=np.uint8)
    for idx, panel in enumerate(panels):
        row, col = divmod(idx, columns)
        y = row * panel_height
        x = col * panel_width
        sheet[y : y + panel.shape[0], x : x + panel.shape[1]] = panel
    return sheet


def _seq_sort_key(path: Path) -> tuple[int, str]:
    stem = path.stem
    suffix = stem.rsplit("_", 1)[-1]
    return (int(suffix), stem) if suffix.isdigit() else (10**12, stem)


def iter_h5_paths(
    datasets: Iterable[str],
    splits: Iterable[str] | None,
    seq_indices: set[int] | None,
    max_seqs_per_split: int | None,
) -> list[Path]:
    paths: list[Path] = []
    for dataset in datasets:
        dataset_root = PACKED_ROOT / dataset
        split_dirs = [dataset_root / split for split in splits] if splits else sorted(p for p in dataset_root.iterdir() if p.is_dir())
        for split_dir in split_dirs:
            if not split_dir.is_dir():
                continue
            candidates = sorted(split_dir.glob("seq_*.h5"), key=_seq_sort_key)
            if seq_indices is not None:
                candidates = [path for path in candidates if int(path.stem.rsplit("_", 1)[-1]) in seq_indices]
            if max_seqs_per_split is not None:
                candidates = candidates[:max_seqs_per_split]
            paths.extend(candidates)
    return paths


def render_seq(
    h5_path: Path,
    frame_selector: str,
    out_dir: Path,
    manifest_f,
    max_panel_width: int,
    max_panel_height: int,
    columns: int,
    video_cache: VideoReaderCache,
    manifest_scope: str,
    render: bool,
    check_exists: bool,
) -> dict[str, Any]:
    resolved = resolve_seq(h5_path)
    source_exists_cache: dict[str, bool] = {}

    def source_exists(uri: str) -> bool | None:
        if not check_exists:
            return None
        base = uri.split("#frame=", 1)[0]
        exists = source_exists_cache.get(base)
        if exists is None:
            exists = Path(base).exists()
            source_exists_cache[base] = exists
        return exists

    missing = [uri for uri in resolved.uris if source_exists(uri) is False]
    if missing and render:
        raise FileNotFoundError(f"{h5_path}: {len(missing)} missing image/video paths; first={missing[0]}")

    frame_indices = parse_frame_selector(frame_selector, len(resolved.uris))
    rendered_set = set(frame_indices) if render else set()
    manifest_indices = range(len(resolved.uris)) if manifest_scope == "all" else frame_indices
    for frame_idx in manifest_indices:
        uri = resolved.uris[frame_idx]
        record = {
            "dataset": resolved.dataset,
            "split": resolved.split,
            "h5_path": str(h5_path),
            "seq": h5_path.stem,
            "frame_idx": int(frame_idx),
            "source_uri": uri,
            "source_kind": resolved.source_kind,
            "source_exists": source_exists(uri),
            "rendered": frame_idx in rendered_set,
        }
        manifest_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if not render:
        return {
            "h5_path": str(h5_path),
            "output": None,
            "frames": len(resolved.uris),
            "rendered_frames": 0,
            "source_kind": resolved.source_kind,
            "missing_sources": len(missing),
        }

    with h5py.File(h5_path, "r") as h5:
        kp2d_all = np.asarray(h5["kp2d"][()], dtype=np.float32)
        hand_valid_all = None
        if "mask" in h5 and "hand_valid_mask" in h5["mask"]:
            hand_valid_all = np.asarray(h5["mask/hand_valid_mask"][()], dtype=bool)

    panels: list[np.ndarray] = []
    records = []
    for frame_idx in frame_indices:
        uri = resolved.uris[frame_idx]
        image = read_uri(uri, video_cache)
        kp2d = kp2d_all[frame_idx]
        hand_valid = hand_valid_all[frame_idx] if hand_valid_all is not None else None
        image, kp2d_scaled, scale = _resize_with_points(image, kp2d, max_panel_width, max_panel_height)
        overlay = draw_kp2d(image, kp2d_scaled, hand_valid)
        source_frame = uri.rsplit("#frame=", 1)[-1] if "#frame=" in uri else Path(uri).stem
        seq_name = h5_path.stem
        title = f"{resolved.dataset}/{resolved.split}/{seq_name}  t={frame_idx}/{len(resolved.uris)-1}  src={source_frame}"
        subtitle = uri.split("#frame=", 1)[0]
        panels.append(add_title_bar(overlay, [title, subtitle]))
        record = {
            "dataset": resolved.dataset,
            "split": resolved.split,
            "h5_path": str(h5_path),
            "seq": seq_name,
            "frame_idx": int(frame_idx),
            "source_uri": uri,
            "source_kind": resolved.source_kind,
            "scale": float(scale),
            "rendered": True,
        }
        records.append(record)

    sheet = make_contact_sheet(panels, columns=columns)
    save_dir = out_dir / resolved.dataset / resolved.split
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{h5_path.stem}.jpg"
    Image.fromarray(sheet).save(save_path, quality=92)
    return {
        "h5_path": str(h5_path),
        "output": str(save_path),
        "frames": len(records),
        "rendered_frames": len(records),
        "source_kind": resolved.source_kind,
        "missing_sources": len(missing),
    }


def _parse_seq_indices(values: list[str] | None) -> set[int] | None:
    if not values:
        return None
    out: set[int] = set()
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                out.add(int(part))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize packed h5 kp2d over resolved raw RGB image/video frames.")
    parser.add_argument("--datasets", nargs="+", default=["taco"], choices=sorted(RESOLVERS))
    parser.add_argument("--splits", nargs="+", default=None, help="Default: all existing splits for each dataset.")
    parser.add_argument("--seq-indices", nargs="+", default=None, help="Sequence numeric ids, e.g. --seq-indices 0 1 100 or 0,1,100.")
    parser.add_argument("--max-seqs-per-split", type=int, default=3, help="Use 0 to process every matching seq.")
    parser.add_argument("--frames", default="first,mid,last", help="Comma list: first,mid,last or numeric frame indices.")
    parser.add_argument("--out-dir", type=Path, default=Path("align_vis/img_path_kp2d_check"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--manifest-scope", choices=["rendered", "all"], default="rendered")
    parser.add_argument("--no-render", action="store_true", help="Only write the manifest/summary; do not decode images or save contact sheets.")
    parser.add_argument("--skip-exists-check", action="store_true", help="Do not stat source image/video paths while writing the manifest.")
    parser.add_argument("--continue-on-error", action="store_true", help="Record per-sequence errors in summary.json and continue.")
    parser.add_argument("--max-panel-width", type=int, default=640)
    parser.add_argument("--max-panel-height", type=int, default=480)
    parser.add_argument("--columns", type=int, default=3)
    args = parser.parse_args()
    render = not args.no_render
    manifest_scope = "all" if args.no_render and args.manifest_scope == "rendered" else args.manifest_scope

    max_seqs = None if args.max_seqs_per_split == 0 else args.max_seqs_per_split
    h5_paths = iter_h5_paths(
        args.datasets,
        args.splits,
        _parse_seq_indices(args.seq_indices),
        max_seqs,
    )
    if not h5_paths:
        raise SystemExit("no h5 files matched")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest or (args.out_dir / "manifest.jsonl")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    video_cache = VideoReaderCache()
    results = []
    errors = []
    try:
        with manifest_path.open("w", encoding="utf-8") as manifest_f:
            for h5_path in h5_paths:
                try:
                    result = render_seq(
                        h5_path,
                        args.frames,
                        args.out_dir,
                        manifest_f,
                        args.max_panel_width,
                        args.max_panel_height,
                        args.columns,
                        video_cache,
                        manifest_scope,
                        render,
                        not args.skip_exists_check,
                    )
                except Exception as exc:
                    if not args.continue_on_error:
                        raise
                    error = {"h5_path": str(h5_path), "error": f"{type(exc).__name__}: {exc}"}
                    errors.append(error)
                    print(f"[error] {h5_path}: {error['error']}")
                    continue
                results.append(result)
                output = result["output"] if result["output"] is not None else f"{result['frames']} manifest rows"
                print(f"[ok] {output}")
    finally:
        video_cache.close()

    summary_path = args.out_dir / "summary.json"
    summary = {
        "manifest": str(manifest_path),
        "render": render,
        "manifest_scope": manifest_scope,
        "num_sequences": len(results),
        "num_errors": len(errors),
        "num_frames": int(sum(int(item["frames"]) for item in results)),
        "num_missing_sources": int(sum(int(item.get("missing_sources", 0)) for item in results)),
        "results": results,
        "errors": errors,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"processed {len(results)} sequences")
    if render:
        print(f"wrote {len(results)} contact sheets")
    print(f"manifest: {manifest_path}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
