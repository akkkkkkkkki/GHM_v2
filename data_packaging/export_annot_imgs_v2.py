#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
"""
之所以是v2，是区分之前那个文件。这个导出的是一个clip用8张图片来描述。

python script/export_annot_imgs_v2.py --dataset oakink2clip --draw-bbx --workers 16 --resize-scale 0.5 --save-format jpg --jpg-quality 85 --split test
python script/export_annot_imgs_v2.py --dataset taco --draw-bbx --workers 16 --resize-scale 0.5 --save-format jpg --jpg-quality 85 --split test
python script/export_annot_imgs_v2.py --dataset oakink1 --draw-bbx --workers 16 --resize-scale 0.5 --save-format jpg --jpg-quality 85 --split test
python script/export_annot_imgs_v2.py --dataset hoi4d --draw-bbx --workers 16 --resize-scale 0.5 --save-format jpg --jpg-quality 85 --split test

"""

ROOT_DIR = Path(__file__).resolve().parents[1]


def _resolve_image_path(first_frame_path: str) -> Path:
    p = Path(first_frame_path)
    if not p.is_absolute():
        p = ROOT_DIR / p
    return p


def _build_safe_key(key: str) -> str:
    return str(key).replace("/", "__")


def _build_frame_name(index: int, suffix: str) -> str:
    return f"{index}{suffix}"


def _find_annotation_json(annot_root: Path, dataset: str, split: Optional[str]) -> tuple[Path, Path]:
    candidate_dirs = []
    if split:
        candidate_dirs.append(annot_root / split)
    candidate_dirs.append(annot_root)

    seen_dirs = set()
    unique_candidate_dirs = []
    for candidate_dir in candidate_dirs:
        candidate_dir = candidate_dir.resolve()
        if candidate_dir in seen_dirs:
            continue
        seen_dirs.add(candidate_dir)
        unique_candidate_dirs.append(candidate_dir)

    def _pick_json(candidate_dir: Path) -> Optional[Path]:
        frames_json = candidate_dir / f"{dataset}_frames.json"
        mid_json = candidate_dir / f"{dataset}_mid.json"
        base_json = candidate_dir / f"{dataset}.json"
        for json_path in [frames_json, mid_json, base_json]:
            if json_path.exists():
                return json_path
        return None

    for candidate_dir in unique_candidate_dirs:
        in_path = _pick_json(candidate_dir)
        if in_path is not None:
            return candidate_dir, in_path

    if split is None and annot_root.exists():
        matches = []
        for child in annot_root.iterdir():
            if not child.is_dir():
                continue
            in_path = _pick_json(child)
            if in_path is not None:
                matches.append((child, in_path))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            matched_splits = ", ".join(sorted(path.name for path, _ in matches))
            raise FileNotFoundError(
                f"Found multiple split matches for {dataset} under {annot_root}: {matched_splits}. "
                "Please pass --split explicitly."
            )

    searched_dirs = ", ".join(str(path) for path in unique_candidate_dirs)
    raise FileNotFoundError(
        f"Cannot find annotation json for dataset={dataset} under: {searched_dirs}"
    )


def _shrink_bbx(bbx: list[float], scale: float, img_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in bbx]
    if scale <= 0 or scale > 1:
        scale = 1.0

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    half_w = max((x2 - x1) * scale / 2.0, 1.0)
    half_h = max((y2 - y1) * scale / 2.0, 1.0)

    h, w = img_shape[:2]
    nx1 = max(0, min(int(round(cx - half_w)), w - 1))
    ny1 = max(0, min(int(round(cy - half_h)), h - 1))
    nx2 = max(0, min(int(round(cx + half_w)), w - 1))
    ny2 = max(0, min(int(round(cy + half_h)), h - 1))
    return nx1, ny1, nx2, ny2


def _draw_hand_bbx(img: np.ndarray, hand_bbx: dict, bbx_scale: float = 1.0) -> np.ndarray:
    """在图片上画左右手的 bounding box，绿色=左手，蓝色=右手"""
    colors = {"lh": (0, 255, 0), "rh": (255, 0, 0)}  # 绿色=左手, 蓝色=右手

    for hand_side in ["lh", "rh"]:
        bbx = hand_bbx.get(hand_side)
        if bbx is None:
            continue

        x1, y1, x2, y2 = _shrink_bbx(bbx, bbx_scale, img.shape)
        cv2.rectangle(img, (x1, y1), (x2, y2), colors[hand_side], 3)

    return img


def _resize_image(img: np.ndarray, resize_scale: float) -> np.ndarray:
    if resize_scale == 1.0:
        return img

    h, w = img.shape[:2]
    new_w = max(1, int(round(w * resize_scale)))
    new_h = max(1, int(round(h * resize_scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _save_image(dst_path: Path, img: np.ndarray, save_format: str, jpg_quality: int) -> None:
    if save_format == ".jpg":
        cv2.imwrite(str(dst_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)])
        return
    cv2.imwrite(str(dst_path), img)


def _extract_hand_bbx_list(meta: dict, num_frames: int) -> list[Optional[dict]]:
    hand_bbx_list = meta.get("hand_bbx_list")
    if isinstance(hand_bbx_list, list):
        return hand_bbx_list

    hand_bbx = meta.get("hand_bbx")
    if isinstance(hand_bbx, list):
        return hand_bbx
    if isinstance(hand_bbx, dict):
        return [hand_bbx] * num_frames
    return [None] * num_frames


def _export_single_frame_from_args(args: tuple) -> tuple[str, str]:
    return _export_single_frame(*args)


def _export_single_frame(
    clip_key: str,
    src_path: Path,
    dst_path: Path,
    overwrite: bool,
    draw_bbx: bool,
    current_bbx: Optional[dict],
    effective_bbx_scale: float,
    resize_scale: float,
    save_format: str,
    jpg_quality: int,
) -> tuple[str, str]:
    if not src_path.exists():
        return "missing", clip_key

    if dst_path.exists() and not overwrite:
        return "exists", clip_key

    needs_reencode = draw_bbx or resize_scale != 1.0 or save_format != src_path.suffix.lower()

    if needs_reencode:
        img = cv2.imread(str(src_path))
        if img is not None:
            if draw_bbx and current_bbx:
                img = _draw_hand_bbx(img, current_bbx, effective_bbx_scale)
            img = _resize_image(img, resize_scale)
            _save_image(dst_path, img, save_format, jpg_quality)
            return "copied", clip_key
        return "decode_failed", clip_key

    shutil.copy2(src_path, dst_path)
    return "copied", clip_key


def export_images(
    dataset: str,
    annot_root: Path,
    split: Optional[str],
    out_dir: Optional[Path],
    overwrite: bool,
    draw_bbx: bool = False,
    bbx_scale: Optional[float] = None,
    resize_scale: float = 1.0,
    save_format: str = ".png",
    jpg_quality: int = 90,
    workers: Optional[int] = None,
) -> None:
    resolved_annot_root, in_path = _find_annotation_json(annot_root, dataset, split)
    inferred_out = resolved_annot_root / dataset

    target_dir = out_dir or inferred_out
    target_dir.mkdir(parents=True, exist_ok=True)
    effective_bbx_scale = bbx_scale if bbx_scale is not None else (0.8 if dataset == "oakink2clip" else 1.0)
    max_workers = workers or min(32, max(1, os.cpu_count() or 4))

    with in_path.open("r", encoding="utf-8") as f:
        annot = json.load(f)

    copied = 0
    exported_clip_keys = set()
    skipped_missing = 0
    skipped_exists = 0
    skipped_decode_failed = 0
    tasks = []

    for key, meta in annot.items():
        frame_paths = meta.get("frame_paths")
        if isinstance(frame_paths, list) and frame_paths:
            candidates = frame_paths
        else:
            single_path = meta.get("mid_frame_path") or meta.get("first_frame_path")
            candidates = [single_path] if single_path else []

        if not candidates:
            skipped_missing += 1
            continue

        clip_key = _build_safe_key(str(key))
        clip_dir = target_dir / clip_key
        clip_dir.mkdir(parents=True, exist_ok=True)
        hand_bbx_list = _extract_hand_bbx_list(meta, len(candidates))

        for idx, frame_path in enumerate(candidates):
            src_path = _resolve_image_path(frame_path)
            dst_name = _build_frame_name(idx, save_format)
            dst_path = clip_dir / dst_name
            current_bbx = hand_bbx_list[idx] if idx < len(hand_bbx_list) else None
            tasks.append(
                (
                    clip_key,
                    src_path,
                    dst_path,
                    overwrite,
                    draw_bbx,
                    current_bbx,
                    effective_bbx_scale,
                    resize_scale,
                    save_format,
                    jpg_quality,
                )
            )

    if max_workers == 1:
        results = [_export_single_frame(*task) for task in tasks]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_export_single_frame_from_args, tasks))

    for status, clip_key in results:
        if status == "copied":
            copied += 1
            exported_clip_keys.add(clip_key)
        elif status == "missing":
            skipped_missing += 1
        elif status == "exists":
            skipped_exists += 1
        elif status == "decode_failed":
            skipped_decode_failed += 1

    print(f"[export] exported {len(exported_clip_keys)} clips / {copied} images to {target_dir} with {max_workers} workers")
    if skipped_missing:
        print(f"[export] skipped {skipped_missing} entries without valid frames")
    if skipped_exists and not overwrite:
        print(f"[export] skipped {skipped_exists} existing files (use --overwrite to replace)")
    if skipped_decode_failed:
        print(f"[export] skipped {skipped_decode_failed} images because OpenCV failed to decode them")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export annotation frames to clip directories, with one directory per clip."
    )
    parser.add_argument("--dataset", type=str, default="oakink2clip", help="Dataset name (default: oakink2clip)")
    parser.add_argument("--annot-root", type=str, default="annot_frames_info", help="Path to annot_frames_info directory")
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Optional data split subdirectory under annot_root, e.g. train/val/test",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional output directory (defaults to annot_root/<dataset>)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing images under the output directory",
    )
    parser.add_argument(
        "--draw-bbx",
        action="store_true",
        help="Draw hand bounding boxes with LEFT/RIGHT labels on images",
    )
    parser.add_argument(
        "--bbx-scale",
        type=float,
        default=None,
        help="Scale factor applied to bounding boxes when drawing (default: 0.8 for oakink2clip, else 1.0)",
    )
    parser.add_argument(
        "--resize-scale",
        type=float,
        default=1.0,
        help="Resize scale before saving, e.g. 0.5 means half resolution (default: 1.0)",
    )
    parser.add_argument(
        "--save-format",
        choices=["png", "jpg"],
        default="png",
        help="Output image format (default: png)",
    )
    parser.add_argument(
        "--jpg-quality",
        type=int,
        default=90,
        help="JPEG quality when --save-format jpg (default: 90)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: auto)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.resize_scale <= 0:
        raise ValueError("--resize-scale must be > 0")
    if not 1 <= args.jpg_quality <= 100:
        raise ValueError("--jpg-quality must be between 1 and 100")
    if args.workers is not None and args.workers <= 0:
        raise ValueError("--workers must be > 0")

    annot_root = Path(args.annot_root)
    out_dir = Path(args.out_dir) if args.out_dir else None
    export_images(
        args.dataset,
        annot_root,
        args.split,
        out_dir,
        args.overwrite,
        args.draw_bbx,
        args.bbx_scale,
        args.resize_scale,
        f".{args.save_format}",
        args.jpg_quality,
        args.workers,
    )


if __name__ == "__main__":
    main()
