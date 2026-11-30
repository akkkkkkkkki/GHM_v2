#!/usr/bin/env python3
"""Draw projected eval joints as MP4 overlays.

This is a lightweight alternative to demo/render_only.py when only the joints
are needed. It avoids nvdiffrast and can render prediction joints from existing
eval .work directories.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import load_pt, save_json, write_browser_compatible_rgb_video
from demo.render_only import (
    _compute_gt_world_raw_cam_geom,
    _compute_pred_world_raw_cam_geom,
    _hand_valid_for_frame,
    _project_points,
    _select_camera_intrinsics,
)


SKELETON_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]

PRED_COLORS_RGB = {
    0: (45, 225, 70),
    1: (255, 80, 45),
}
GT_COLORS_RGB = {
    0: (40, 160, 255),
    1: (255, 215, 65),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay projected joints from an eval output directory.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help=(
            "Eval seq dirs, manifest.json files, or task work dirs containing "
            "predict_output.pt and sample.pt."
        ),
    )
    parser.add_argument(
        "--tasks",
        default="reconstruction,generation,generation_wrist",
        help="Comma/space separated tasks to render when the input is a seq dir/manifest.",
    )
    parser.add_argument(
        "--source",
        choices=("pred", "gt", "both"),
        default="pred",
        help="Which joints to draw.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output root. Default writes next to each seq video.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Output video FPS.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Limit rendered frames for quick inspection.",
    )
    parser.add_argument(
        "--geometry-source",
        choices=("auto", "incam", "world_raw"),
        default="auto",
        help="How to obtain camera-space joints.",
    )
    parser.add_argument(
        "--mano-assets-root",
        type=str,
        default="assets/mano_v1_2",
        help="MANO assets root used for world_raw generation tasks.",
    )
    parser.add_argument(
        "--orientation-source",
        choices=("sample_w", "pred_global_orient_gv"),
        default="pred_global_orient_gv",
    )
    parser.add_argument(
        "--translation-rollout-source",
        choices=("sample_w", "pred_global_orient_gv"),
        default="pred_global_orient_gv",
    )
    parser.add_argument(
        "--use-first-image-background",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse frame 0 background, matching eval_egodex.sh defaults.",
    )
    parser.add_argument(
        "--egodex-raw-root",
        type=Path,
        default=Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/egodex"),
        help="Raw EgoDex root used to find same-name MP4 backgrounds.",
    )
    parser.add_argument(
        "--blank-background",
        action="store_true",
        help="Do not read raw MP4 backgrounds; draw on a dark canvas.",
    )
    parser.add_argument(
        "--video-codec",
        choices=("auto", "h264", "mp4v"),
        default="auto",
        help="auto/h264 tries browser-compatible H.264 first; mp4v is a wider fallback.",
    )
    parser.add_argument("--point-radius", type=int, default=4)
    parser.add_argument("--line-thickness", type=int, default=2)
    return parser.parse_args()


def split_tasks(raw: str) -> list[str]:
    tasks = [item for item in raw.replace(",", " ").split() if item]
    valid = {"reconstruction", "generation", "generation_wrist"}
    unknown = sorted(set(tasks) - valid)
    if unknown:
        raise ValueError(f"Unknown tasks: {unknown}; valid tasks are {sorted(valid)}")
    return tasks


def infer_mode(prediction: dict[str, Any], raw_sample: dict[str, Any], task_name: str) -> str:
    mode = prediction.get("mode") or raw_sample.get("mode") or task_name
    if isinstance(mode, bytes):
        mode = mode.decode("utf-8", errors="replace")
    return str(mode)


def resolve_geometry_source(args: argparse.Namespace, mode: str) -> str:
    if args.geometry_source != "auto":
        return args.geometry_source
    return "incam" if mode == "reconstruction" else "world_raw"


def squeeze_joints(value: Any) -> torch.Tensor:
    joints = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
    if joints.ndim == 5 and joints.shape[0] == 1:
        joints = joints[0]
    if joints.ndim != 4 or joints.shape[-1] != 3:
        raise ValueError(f"Expected joints shape (F, H, J, 3), got {tuple(joints.shape)}")
    return joints


def get_pred_joints(
    prediction: dict[str, Any],
    raw_sample: dict[str, Any],
    args: argparse.Namespace,
    mode: str,
    geometry_source: str,
    first_valid_frame_idx: int,
) -> torch.Tensor:
    if geometry_source == "incam":
        return squeeze_joints(prediction["pred_geom_c"]["joints"])

    use_cam0_render = (
        args.use_first_image_background
        and mode in {"generation", "generation_wrist"}
    )
    geom = _compute_pred_world_raw_cam_geom(
        prediction,
        raw_sample,
        args.mano_assets_root,
        args.orientation_source,
        args.translation_rollout_source,
        "gt",
        first_valid_frame_idx,
        use_cam0_render=use_cam0_render,
    )
    return squeeze_joints(geom["joints"])


def get_gt_joints(
    raw_sample: dict[str, Any],
    args: argparse.Namespace,
    mode: str,
    geometry_source: str,
) -> torch.Tensor:
    if geometry_source == "incam":
        return squeeze_joints(raw_sample["joints_3d_c"])

    use_cam0_render = (
        args.use_first_image_background
        and mode in {"generation", "generation_wrist"}
    )
    geom = _compute_gt_world_raw_cam_geom(
        raw_sample,
        args.mano_assets_root,
        use_cam0_render=use_cam0_render,
    )
    if geom is None:
        raise RuntimeError("GT MANO parameters are unavailable for world_raw rendering.")
    return squeeze_joints(geom["joints"])


def find_first_valid_frame(raw_sample: dict[str, Any], length: int) -> int:
    for frame_idx in range(length):
        if bool(np.any(_hand_valid_for_frame(raw_sample, frame_idx))):
            return frame_idx
    raise RuntimeError("No frames with valid hands.")


def resolve_work_dirs(path: Path, tasks: list[str]) -> list[tuple[str, Path, Path]]:
    path = path.resolve()
    if path.is_file() and path.name == "manifest.json":
        manifest_path = path
        seq_dir = path.parent
        manifest = json.loads(path.read_text(encoding="utf-8"))
        work_dirs = manifest.get("work_dirs", {})
        return [
            (task, Path(work_dirs[task]).resolve(), seq_dir)
            for task in tasks
            if task in work_dirs
        ]

    if path.is_dir() and (path / "manifest.json").exists():
        return resolve_work_dirs(path / "manifest.json", tasks)

    if path.is_dir() and (path / "predict_output.pt").exists() and (path / "sample.pt").exists():
        task = path.name
        if path.parent.name == ".work":
            seq_dir = path.parent.parent
        else:
            seq_dir = path
        return [(task, path, seq_dir)]

    raise FileNotFoundError(f"Cannot resolve eval work dir from: {path}")


def normalize_sequence_id(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def resolve_raw_mp4(raw_sample: dict[str, Any], args: argparse.Namespace) -> Path | None:
    if args.blank_background:
        return None

    sample_path = raw_sample.get("sample_path")
    if isinstance(sample_path, str):
        candidate = Path(sample_path).with_suffix(".mp4")
        if candidate.exists():
            return candidate

    meta = raw_sample.get("meta", {})
    if not isinstance(meta, dict):
        meta = {}
    sequence_id = normalize_sequence_id(meta.get("sequence_id"))
    if not sequence_id:
        return None

    rel = Path(sequence_id)
    direct = args.egodex_raw_root / rel.with_suffix(".mp4")
    if direct.exists():
        return direct

    if len(rel.parts) >= 2:
        action = rel.parts[-2]
        video_name = rel.with_suffix(".mp4").name
        candidates = sorted(args.egodex_raw_root.glob(f"*/{action}/{video_name}"))
        if candidates:
            return candidates[0]

    return None


def blank_frame_for_K(K: np.ndarray) -> np.ndarray:
    width = int(round(float(K[0, 2]) * 2.0))
    height = int(round(float(K[1, 2]) * 2.0))
    if width <= 0 or height <= 0:
        width, height = 1920, 1080
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (18, 18, 18)
    return frame


def read_background(
    cap: cv2.VideoCapture | None,
    raw_sample: dict[str, Any],
    frame_idx: int,
    bg_frame_idx: int,
    K: np.ndarray,
) -> np.ndarray:
    if "first_img" in raw_sample and bg_frame_idx == 0:
        return torch.as_tensor(raw_sample["first_img"], dtype=torch.uint8).cpu().numpy().copy()
    if "imgseq" in raw_sample:
        imgseq = torch.as_tensor(raw_sample["imgseq"], dtype=torch.uint8).cpu().numpy()
        if bg_frame_idx < len(imgseq):
            return imgseq[bg_frame_idx].copy()
    if cap is not None and cap.isOpened():
        offset = int(raw_sample.get("meta", {}).get("first_frame_offset", 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(bg_frame_idx) + offset)
        ok, frame_bgr = cap.read()
        if ok:
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return blank_frame_for_K(K)


def draw_label(image_rgb: np.ndarray, text: str) -> None:
    cv2.putText(
        image_rgb,
        text,
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        image_rgb,
        text,
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def write_rgb_video_mp4v(path: Path, frames_rgb: list[np.ndarray], fps: float) -> None:
    height = max(frame.shape[0] for frame in frames_rgb)
    width = max(frame.shape[1] for frame in frames_rgb)
    height += height % 2
    width += width % 2
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open mp4v writer for {path}")
    try:
        for frame_rgb in frames_rgb:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[: frame_rgb.shape[0], : frame_rgb.shape[1]] = frame_rgb
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def write_rgb_video(path: Path, frames_rgb: list[np.ndarray], fps: float, codec: str) -> None:
    if codec == "mp4v":
        write_rgb_video_mp4v(path, frames_rgb, fps)
        return

    try:
        write_browser_compatible_rgb_video(path, frames_rgb, fps)
        return
    except RuntimeError as exc:
        if codec == "h264":
            raise
        print(f"[warn] H.264 writer failed for {path}: {exc}")

    write_rgb_video_mp4v(path, frames_rgb, fps)


def draw_one_hand(
    image_rgb: np.ndarray,
    joints_xyz: np.ndarray,
    K: np.ndarray,
    color: tuple[int, int, int],
    point_radius: int,
    line_thickness: int,
    alpha: float = 1.0,
) -> int:
    height, width = image_rgb.shape[:2]
    joints_uv = _project_points(joints_xyz, K)
    depth = joints_xyz[:, 2]
    in_image = (
        np.isfinite(joints_uv).all(axis=1)
        & np.isfinite(depth)
        & (depth > 1e-6)
        & (joints_uv[:, 0] >= 0)
        & (joints_uv[:, 0] < width)
        & (joints_uv[:, 1] >= 0)
        & (joints_uv[:, 1] < height)
    )

    layer = image_rgb if alpha >= 1.0 else image_rgb.copy()
    for start, end in SKELETON_EDGES:
        if in_image[start] and in_image[end]:
            p0 = tuple(np.round(joints_uv[start]).astype(np.int32))
            p1 = tuple(np.round(joints_uv[end]).astype(np.int32))
            cv2.line(layer, p0, p1, color, line_thickness, cv2.LINE_AA)
    for joint_idx, ok in enumerate(in_image):
        if not bool(ok):
            continue
        point = tuple(np.round(joints_uv[joint_idx]).astype(np.int32))
        cv2.circle(layer, point, point_radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(layer, point, point_radius, color, -1, cv2.LINE_AA)

    if alpha < 1.0:
        cv2.addWeighted(layer, alpha, image_rgb, 1.0 - alpha, 0.0, dst=image_rgb)
    return int(in_image.sum())


def draw_joints(
    image_rgb: np.ndarray,
    K: np.ndarray,
    hand_valid: np.ndarray,
    pred_joints: torch.Tensor | None,
    gt_joints: torch.Tensor | None,
    frame_idx: int,
    args: argparse.Namespace,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for hand_idx in range(min(len(hand_valid), 2)):
        if not bool(hand_valid[hand_idx]):
            continue
        if gt_joints is not None:
            counts[f"gt_h{hand_idx}"] = draw_one_hand(
                image_rgb,
                gt_joints[frame_idx, hand_idx].numpy(),
                K,
                GT_COLORS_RGB[hand_idx],
                max(2, args.point_radius - 1),
                max(1, args.line_thickness),
                alpha=0.75,
            )
        if pred_joints is not None:
            counts[f"pred_h{hand_idx}"] = draw_one_hand(
                image_rgb,
                pred_joints[frame_idx, hand_idx].numpy(),
                K,
                PRED_COLORS_RGB[hand_idx],
                args.point_radius,
                args.line_thickness,
                alpha=1.0,
            )
    return counts


def output_path_for(
    task_name: str,
    work_dir: Path,
    seq_dir: Path,
    args: argparse.Namespace,
) -> Path:
    source_suffix = {
        "pred": "joints_overlay",
        "gt": "gt_joints_overlay",
        "both": "pred_gt_joints_overlay",
    }[args.source]
    filename = f"{task_name}_{source_suffix}.mp4"
    if args.out_dir is None:
        return seq_dir / filename

    seq_name = seq_dir.name
    run_name = seq_dir.parent.name
    return args.out_dir / run_name / seq_name / filename


def render_work_dir(
    task_name: str,
    work_dir: Path,
    seq_dir: Path,
    args: argparse.Namespace,
) -> Path:
    prediction = load_pt(work_dir / "predict_output.pt")
    raw_sample = load_pt(work_dir / "sample.pt")
    mode = infer_mode(prediction, raw_sample, task_name)
    geometry_source = resolve_geometry_source(args, mode)
    length = int(raw_sample.get("length", 0))
    if length <= 0:
        length = int(squeeze_joints(raw_sample["joints_3d_c"]).shape[0])
    if args.max_frames is not None:
        length = min(length, int(args.max_frames))
    first_valid_frame_idx = find_first_valid_frame(raw_sample, length)

    pred_joints = None
    gt_joints = None
    if args.source in {"pred", "both"}:
        pred_joints = get_pred_joints(
            prediction,
            raw_sample,
            args,
            mode,
            geometry_source,
            first_valid_frame_idx,
        )
    if args.source in {"gt", "both"}:
        gt_joints = get_gt_joints(raw_sample, args, mode, geometry_source)

    raw_mp4 = resolve_raw_mp4(raw_sample, args)
    cap = cv2.VideoCapture(str(raw_mp4)) if raw_mp4 is not None else None
    if cap is not None and not cap.isOpened():
        cap.release()
        cap = None

    use_cam0_render = (
        geometry_source == "world_raw"
        and args.use_first_image_background
        and mode in {"generation", "generation_wrist"}
    )
    frames: list[np.ndarray] = []
    frame_metas: list[dict[str, Any]] = []

    for frame_idx in range(length):
        hand_valid = _hand_valid_for_frame(raw_sample, frame_idx)
        if not bool(np.any(hand_valid)):
            continue
        camera_frame_idx = 0 if use_cam0_render else frame_idx
        K = _select_camera_intrinsics(raw_sample, camera_frame_idx)
        bg_frame_idx = 0 if args.use_first_image_background else frame_idx
        image_rgb = read_background(cap, raw_sample, frame_idx, bg_frame_idx, K)
        counts = draw_joints(
            image_rgb,
            K,
            hand_valid,
            pred_joints,
            gt_joints,
            frame_idx,
            args,
        )
        source_text = args.source
        if args.source == "both":
            source_text = "pred+gt"
        label = (
            f"{seq_dir.name} {task_name} {source_text} "
            f"frame={frame_idx} bg={bg_frame_idx}"
        )
        draw_label(image_rgb, label)
        frames.append(image_rgb)
        frame_metas.append(
            {
                "frame_idx": frame_idx,
                "background_frame_idx": bg_frame_idx,
                "camera_frame_idx": camera_frame_idx,
                "counts": counts,
            }
        )

    if cap is not None:
        cap.release()
    if not frames:
        raise RuntimeError(f"No drawable frames for {work_dir}")

    out_path = output_path_for(task_name, work_dir, seq_dir, args)
    write_rgb_video(out_path, frames, args.fps, args.video_codec)
    save_json(
        out_path.with_suffix(".json"),
        {
            "task": task_name,
            "work_dir": str(work_dir),
            "seq_dir": str(seq_dir),
            "mode": mode,
            "source": args.source,
            "geometry_source": geometry_source,
            "use_first_image_background": args.use_first_image_background,
            "raw_mp4": str(raw_mp4) if raw_mp4 is not None else None,
            "output": str(out_path),
            "num_frames": len(frames),
            "frame_metas": frame_metas,
        },
    )
    print(f"[ok] {work_dir} -> {out_path}")
    return out_path


def main() -> int:
    args = parse_args()
    tasks = split_tasks(args.tasks)
    rendered: list[Path] = []
    for input_path in args.inputs:
        for task_name, work_dir, seq_dir in resolve_work_dirs(input_path, tasks):
            rendered.append(render_work_dir(task_name, work_dir, seq_dir, args))
    print(f"Rendered {len(rendered)} videos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
