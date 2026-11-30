from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from PIL import Image


DEFAULT_CACHE_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/add_img")


@dataclass
class Stats:
    records: int = 0
    written: int = 0
    skipped_existing: int = 0
    errors: int = 0
    images_copied: int = 0
    images_transcoded: int = 0
    videos_decoded: int = 0
    by_dataset: dict[str, int] = field(default_factory=dict)
    by_source_kind: dict[str, int] = field(default_factory=dict)

    def add_record(self, row: dict[str, Any]) -> None:
        self.records += 1
        dataset = str(row.get("dataset", "unknown"))
        source_kind = str(row.get("source_kind", "unknown"))
        self.by_dataset[dataset] = self.by_dataset.get(dataset, 0) + 1
        self.by_source_kind[source_kind] = self.by_source_kind.get(source_kind, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "records": self.records,
            "written": self.written,
            "skipped_existing": self.skipped_existing,
            "errors": self.errors,
            "images_copied": self.images_copied,
            "images_transcoded": self.images_transcoded,
            "videos_decoded": self.videos_decoded,
            "by_dataset": dict(sorted(self.by_dataset.items())),
            "by_source_kind": dict(sorted(self.by_source_kind.items())),
        }


class VideoReaderCache:
    def __init__(self) -> None:
        self._captures: dict[str, cv2.VideoCapture] = {}
        self._last_frame: dict[str, int] = {}

    def read(self, video_path: str, frame_idx: int) -> np.ndarray:
        cap = self._captures.get(video_path)
        if cap is None:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise OSError(f"failed to open video: {video_path}")
            self._captures[video_path] = cap
            self._last_frame[video_path] = -1

        last_frame = self._last_frame.get(video_path, -1)
        if frame_idx != last_frame + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise OSError(f"failed to read frame {frame_idx} from {video_path}")
        self._last_frame[video_path] = frame_idx
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        for cap in self._captures.values():
            cap.release()
        self._captures.clear()
        self._last_frame.clear()


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid jsonl: {exc}") from exc


def iter_jsonl_groups(path: Path, max_records: int = 0) -> Iterator[list[dict[str, Any]]]:
    current_key: tuple[Any, ...] | None = None
    current_group: list[dict[str, Any]] = []
    count = 0
    for row in iter_jsonl(path):
        if max_records and count >= max_records:
            break
        key = (row.get("h5_path"), row.get("dataset"), row.get("split"), row.get("seq"))
        if current_group and key != current_key:
            yield current_group
            current_group = []
        current_key = key
        current_group.append(row)
        count += 1
    if current_group:
        yield current_group


def split_source_uri(uri: str) -> tuple[Path, int | None]:
    if "#frame=" not in uri:
        return Path(uri), None
    video_path, frame_part = uri.rsplit("#frame=", 1)
    return Path(video_path), int(frame_part)


def cache_path_for_row(row: dict[str, Any], cache_root: Path, output_format: str) -> Path:
    dataset = str(row["dataset"])
    split = str(row["split"])
    seq = str(row["seq"])
    frame_idx = int(row["frame_idx"])
    return cache_root / dataset / split / seq / f"{frame_idx:06d}.{output_format}"


def atomic_copy(src: Path, dst: Path, *, copy_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    try:
        if copy_mode == "copy":
            shutil.copyfile(src, tmp)
        elif copy_mode == "hardlink":
            os.link(src, tmp)
        elif copy_mode == "symlink":
            os.symlink(src, tmp)
        else:
            raise ValueError(f"unknown copy mode: {copy_mode}")
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        raise


def atomic_save_png(image: np.ndarray, dst: Path, *, compress_level: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        Image.fromarray(image).save(tmp, format="PNG", compress_level=compress_level)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def load_image_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def materialize_one(
    row: dict[str, Any],
    dst: Path,
    *,
    video_cache: VideoReaderCache,
    output_format: str,
    png_compress_level: int,
    image_copy_mode: str,
    overwrite: bool,
    dry_run: bool,
) -> str:
    source_uri = str(row["source_uri"])
    source_path, source_frame = split_source_uri(source_uri)
    if dst.exists() and not overwrite:
        return "skipped_existing"
    if not source_path.exists():
        raise FileNotFoundError(f"source path does not exist: {source_path}")
    if dry_run:
        return "written"

    if source_frame is None:
        if output_format == "png" and source_path.suffix.lower() == ".png":
            atomic_copy(source_path, dst, copy_mode=image_copy_mode)
            return "image_copied"
        image = load_image_rgb(source_path)
        if output_format != "png":
            raise ValueError(f"unsupported output format: {output_format}")
        atomic_save_png(image, dst, compress_level=png_compress_level)
        return "image_transcoded"

    frame = video_cache.read(str(source_path), int(source_frame))
    if output_format != "png":
        raise ValueError(f"unsupported output format: {output_format}")
    atomic_save_png(frame, dst, compress_level=png_compress_level)
    return "video_decoded"


def update_stats_for_status(stats: Stats, status: str) -> None:
    if status == "skipped_existing":
        stats.skipped_existing += 1
    elif status == "image_copied":
        stats.written += 1
        stats.images_copied += 1
    elif status == "image_transcoded":
        stats.written += 1
        stats.images_transcoded += 1
    elif status == "video_decoded":
        stats.written += 1
        stats.videos_decoded += 1
    elif status == "written":
        stats.written += 1
    else:
        raise ValueError(f"unknown status: {status}")


def merge_stats(dst: Stats, src: dict[str, Any]) -> None:
    dst.records += int(src.get("records", 0))
    dst.written += int(src.get("written", 0))
    dst.skipped_existing += int(src.get("skipped_existing", 0))
    dst.errors += int(src.get("errors", 0))
    dst.images_copied += int(src.get("images_copied", 0))
    dst.images_transcoded += int(src.get("images_transcoded", 0))
    dst.videos_decoded += int(src.get("videos_decoded", 0))
    for key, value in dict(src.get("by_dataset", {})).items():
        dst.by_dataset[key] = dst.by_dataset.get(key, 0) + int(value)
    for key, value in dict(src.get("by_source_kind", {})).items():
        dst.by_source_kind[key] = dst.by_source_kind.get(key, 0) + int(value)


def process_group(task: tuple[list[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    rows, cfg = task
    cache_root = Path(cfg["cache_root"])
    output_format = str(cfg["output_format"])
    png_compress_level = int(cfg["png_compress_level"])
    image_copy_mode = str(cfg["image_copy_mode"])
    overwrite = bool(cfg["overwrite"])
    dry_run = bool(cfg["dry_run"])
    continue_on_error = bool(cfg["continue_on_error"])

    stats = Stats()
    errors: list[dict[str, Any]] = []
    output_lines: list[str] = []
    video_cache = VideoReaderCache()
    try:
        for row in rows:
            stats.add_record(row)
            dst = cache_path_for_row(row, cache_root, output_format)
            out_row = dict(row)
            out_row["cache_path"] = str(dst)
            out_row["cache_format"] = output_format
            try:
                status = materialize_one(
                    row,
                    dst,
                    video_cache=video_cache,
                    output_format=output_format,
                    png_compress_level=png_compress_level,
                    image_copy_mode=image_copy_mode,
                    overwrite=overwrite,
                    dry_run=dry_run,
                )
                update_stats_for_status(stats, status)
                out_row["cache_status"] = status
                out_row["cache_exists"] = True
            except Exception as exc:
                stats.errors += 1
                error = {
                    "h5_path": row.get("h5_path"),
                    "frame_idx": row.get("frame_idx"),
                    "source_uri": row.get("source_uri"),
                    "cache_path": str(dst),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                errors.append(error)
                out_row["cache_status"] = "error"
                out_row["cache_exists"] = False
                out_row["cache_error"] = error["error"]
                if not continue_on_error:
                    output_lines.append(json.dumps(out_row, ensure_ascii=False))
                    raise
            output_lines.append(json.dumps(out_row, ensure_ascii=False))
    finally:
        video_cache.close()

    return {
        "stats": stats.to_dict(),
        "errors": errors,
        "output_lines": output_lines,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize raw image/video manifest rows into a PNG frame cache.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--output-manifest", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--output-format", choices=["png"], default="png")
    parser.add_argument("--png-compress-level", type=int, default=3)
    parser.add_argument("--image-copy-mode", choices=["copy", "hardlink", "symlink"], default="copy")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-chunksize", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=1000)
    args = parser.parse_args()

    if not 0 <= args.png_compress_level <= 9:
        raise ValueError("--png-compress-level must be in [0, 9]")
    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if args.worker_chunksize < 1:
        raise ValueError("--worker-chunksize must be >= 1")

    args.cache_root.mkdir(parents=True, exist_ok=True)
    output_manifest = args.output_manifest or (args.cache_root / "cache_manifest.jsonl")
    summary_path = args.summary or (args.cache_root / "materialize_summary.json")
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    stats = Stats()
    errors: list[dict[str, Any]] = []
    cfg = {
        "cache_root": str(args.cache_root),
        "output_format": args.output_format,
        "png_compress_level": args.png_compress_level,
        "image_copy_mode": args.image_copy_mode,
        "overwrite": args.overwrite,
        "dry_run": args.dry_run,
        "continue_on_error": args.continue_on_error,
    }
    tasks = ((group, cfg) for group in iter_jsonl_groups(args.manifest, args.max_records))
    next_progress = args.progress_every if args.progress_every > 0 else 0

    with output_manifest.open("w", encoding="utf-8") as out_f:
        if args.num_workers == 1:
            results_iter = map(process_group, tasks)
            for result in results_iter:
                for line in result["output_lines"]:
                    out_f.write(line + "\n")
                merge_stats(stats, result["stats"])
                errors.extend(result["errors"])
                if next_progress and stats.records >= next_progress:
                    print(
                        f"[progress] records={stats.records} written={stats.written} "
                        f"skipped={stats.skipped_existing} errors={stats.errors}"
                    )
                    while next_progress and stats.records >= next_progress:
                        next_progress += args.progress_every
        else:
            print(f"using {args.num_workers} workers; each task is one contiguous h5 seq")
            with Pool(processes=args.num_workers) as pool:
                for result in pool.imap_unordered(process_group, tasks, chunksize=args.worker_chunksize):
                    for line in result["output_lines"]:
                        out_f.write(line + "\n")
                    merge_stats(stats, result["stats"])
                    errors.extend(result["errors"])
                    if next_progress and stats.records >= next_progress:
                        print(
                            f"[progress] records={stats.records} written={stats.written} "
                            f"skipped={stats.skipped_existing} errors={stats.errors}"
                        )
                        while next_progress and stats.records >= next_progress:
                            next_progress += args.progress_every

    summary = {
        "manifest": str(args.manifest),
        "cache_root": str(args.cache_root),
        "output_manifest": str(output_manifest),
        "dry_run": bool(args.dry_run),
        "num_workers": int(args.num_workers),
        "worker_chunksize": int(args.worker_chunksize),
        "stats": stats.to_dict(),
        "errors": errors,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"done records={stats.records} written={stats.written} skipped={stats.skipped_existing} "
        f"errors={stats.errors}"
    )
    print(f"cache manifest: {output_manifest}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
