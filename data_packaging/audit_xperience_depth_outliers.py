#!/usr/bin/env python3
"""Build a non-destructive Xperience window exclusion list from cached depth.

The episode HDF5 files are read but never modified. A scene is excluded when
any pixel in its cached metric depth map is strictly greater than the requested
threshold. The resulting compact report is consumed by the training loader
before it creates a sampler.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import h5py
import numpy as np


DEFAULT_CACHE_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/xperience_native_depth_frames_v1"
)
SCHEMA_VERSION = "xperience_depth_outlier_exclusions_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def scan_episode(
    cache_root_text: str,
    episode: dict[str, Any],
    threshold_m: float,
    block_size: int,
) -> dict[str, Any]:
    cache_root = Path(cache_root_text)
    relative = Path(episode["episode_h5_relpath"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe episode path: {relative}")
    path = cache_root / relative
    rows: list[int] = []
    frame_ids: list[int] = []
    pixel_counts: list[int] = []
    maxima: list[float] = []
    with h5py.File(path, "r") as h5_file:
        if (
            h5_file.attrs.get("status") != "complete"
            or h5_file.attrs.get("uuid") != episode["uuid"]
            or h5_file.attrs.get("episode") != episode["episode"]
        ):
            raise ValueError(f"Episode identity/status mismatch: {path}")
        depth = h5_file["depth_m"]
        source_frame_ids = h5_file["frame_ids"]
        if (
            depth.dtype != np.float32
            or depth.ndim != 3
            or depth.shape[0] != int(episode["N"])
            or source_frame_ids.shape != (depth.shape[0],)
        ):
            raise ValueError(f"Episode depth/frame shape mismatch: {path}")
        for begin in range(0, depth.shape[0], block_size):
            end = min(begin + block_size, depth.shape[0])
            values = np.asarray(depth[begin:end], dtype=np.float32)
            if not np.isfinite(values).all() or bool((values < 0).any()):
                raise ValueError(f"Non-finite or negative cached depth: {path}")
            over = values > threshold_m
            selected = np.flatnonzero(over.any(axis=(1, 2)))
            for local_index in selected:
                row = begin + int(local_index)
                mask = over[local_index]
                rows.append(row)
                frame_ids.append(int(source_frame_ids[row]))
                pixel_counts.append(int(mask.sum()))
                maxima.append(float(values[local_index].max()))
    return {
        "uuid": str(episode["uuid"]),
        "episode": str(episode["episode"]),
        "episode_h5_relpath": str(relative),
        "scenes_scanned": int(episode["N"]),
        "row_indices": rows,
        "source_frame_ids": frame_ids,
        "pixel_counts_over_threshold": pixel_counts,
        "max_depth_m": maxima,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--threshold-m", type=float, default=100.0)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()
    if not np.isfinite(args.threshold_m) or args.threshold_m <= 0:
        parser.error("--threshold-m must be finite and positive")
    if args.workers <= 0 or args.block_size <= 0 or args.progress_every <= 0:
        parser.error("worker, block and progress counts must be positive")
    return args


def main() -> int:
    args = parse_args()
    cache_root = args.cache_root.expanduser().resolve()
    complete_path = cache_root / "COMPLETE.json"
    complete = read_json(complete_path)
    if str(complete.get("status", "")).lower() != "complete":
        raise RuntimeError(f"Xperience scene cache is not complete: {cache_root}")
    episodes_path = cache_root / "manifests/episodes.train.jsonl"
    actions_path = cache_root / "manifests/actions.train.jsonl"
    episodes = read_jsonl(episodes_path)

    started = time.monotonic()
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                scan_episode,
                str(cache_root),
                episode,
                float(args.threshold_m),
                int(args.block_size),
            ): episode
            for episode in episodes
        }
        for finished, future in enumerate(as_completed(futures), start=1):
            episode = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append(
                    {
                        "uuid": str(episode.get("uuid", "")),
                        "episode": str(episode.get("episode", "")),
                        "error": repr(exc),
                    }
                )
            if finished % args.progress_every == 0 or finished == len(futures):
                outliers = sum(len(result["source_frame_ids"]) for result in results)
                print(
                    f"[scan {finished}/{len(futures)}] "
                    f"outlier_scenes={outliers} failures={len(failures)}",
                    flush=True,
                )
    if failures:
        raise RuntimeError(f"Depth scan failed for {len(failures)} episodes: {failures[:5]}")

    results.sort(key=lambda row: (row["uuid"], row["episode"]))
    affected = [row for row in results if row["source_frame_ids"]]
    outlier_keys = {
        (row["uuid"], row["episode"], int(frame_id))
        for row in affected
        for frame_id in row["source_frame_ids"]
    }
    referenced_outliers = 0
    affected_actions = 0
    with actions_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            action = json.loads(line)
            count = sum(
                (action["uuid"], action["episode"], int(frame_id)) in outlier_keys
                for frame_id in action["source_frame_ids"]
            )
            referenced_outliers += count
            affected_actions += int(count > 0)

    report_path = cache_root / "reports/depth_over_100m_scenes.jsonl"
    summary_path = cache_root / "reports/depth_over_100m_summary.json"
    report_payload = b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for row in affected
    )
    atomic_write(report_path, report_payload)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "criterion": "exclude a training window when any cached depth_m pixel is strictly greater than threshold_m",
        "threshold_m": float(args.threshold_m),
        "cache_root": str(cache_root),
        "source_complete_sha256": sha256(complete_path),
        "source_episodes_sha256": sha256(episodes_path),
        "source_actions_sha256": sha256(actions_path),
        "report_relpath": str(report_path.relative_to(cache_root)),
        "report_sha256": hashlib.sha256(report_payload).hexdigest(),
        "episodes_scanned": len(results),
        "scenes_scanned": sum(int(row["scenes_scanned"]) for row in results),
        "affected_episodes": len(affected),
        "outlier_scenes": len(outlier_keys),
        "affected_actions": affected_actions,
        "excluded_window_references": referenced_outliers,
        "limit_episodes": None,
        "workers": int(args.workers),
        "elapsed_seconds": time.monotonic() - started,
    }
    atomic_write(
        summary_path,
        (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
