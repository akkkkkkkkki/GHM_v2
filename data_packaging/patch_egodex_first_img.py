#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import cv2
import h5py


DEFAULT_FRAME_ROOT = Path("/inspire/hdd/global_user/ky26130")
DEFAULT_ROOTS = [
    Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego/egodex"),
    Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v5/egodex"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patch EgoDex h5 packages with first_img from pre-extracted first-frame PNGs.",
    )
    parser.add_argument("--root", type=Path, action="append", default=[], help="EgoDex package root. Repeatable.")
    parser.add_argument("--frame-root", type=Path, default=DEFAULT_FRAME_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="Process at most N h5 files after sorting. 0 means all.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-sequence-id", action="store_true")
    parser.add_argument("--compression", default="gzip")
    parser.add_argument("--progress-every", type=int, default=500)
    return parser.parse_args()


def load_manifest(path: Path) -> dict[int, dict[str, Any]]:
    payload = json.loads(path.read_text())
    files = payload.get("files", [])
    by_idx = {}
    for item in files:
        by_idx[int(item["idx"])] = item
    return by_idx


def seq_idx_from_path(path: Path) -> int:
    match = re.fullmatch(r"seq_(\d+)", path.stem)
    if not match:
        raise ValueError(f"Cannot parse seq idx from {path}")
    return int(match.group(1))


def read_h5_sequence_id(path: Path) -> str | None:
    with h5py.File(path, "r") as h5:
        if "meta" not in h5:
            return None
        value = h5["meta"].attrs.get("sequence_id")
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if value is None:
        return None
    return str(value)


def load_rgb(path: Path):
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def patch_one(
    h5_path: Path,
    frame_root: Path,
    by_idx: dict[int, dict[str, Any]],
    dry_run: bool,
    check_sequence_id: bool,
    compression: str | None,
) -> str:
    seq_idx = seq_idx_from_path(h5_path)
    item = by_idx.get(seq_idx)
    if item is None:
        return "missing_manifest"

    rel_path = Path(str(item.get("rel_path", "")))
    image_path = frame_root / rel_path
    if not image_path.is_file():
        return "missing_png"

    if dry_run:
        return "would_patch"

    with h5py.File(h5_path, "r+") as h5:
        if "first_img" in h5:
            return "exists"
        if check_sequence_id:
            sequence_id = None
            if "meta" in h5:
                value = h5["meta"].attrs.get("sequence_id")
                if isinstance(value, bytes):
                    sequence_id = value.decode("utf-8")
                elif value is not None:
                    sequence_id = str(value)
            if sequence_id:
                expected_rel = Path(sequence_id).with_suffix(".png")
                if expected_rel != rel_path:
                    return "sequence_mismatch"
        image_rgb = load_rgb(image_path)
        h5.create_dataset(
            "first_img",
            data=image_rgb,
            compression=compression,
            chunks=image_rgb.shape,
        )
    return "patched"


def main() -> None:
    args = parse_args()
    roots = args.root or DEFAULT_ROOTS
    frame_root = args.frame_root
    manifest = args.manifest or (frame_root / "egodex_first_frames.json")
    by_idx = load_manifest(manifest)

    print(f"manifest={manifest} entries={len(by_idx)}")
    print(f"frame_root={frame_root}")
    print(f"dry_run={args.dry_run}")
    print(f"check_sequence_id={args.check_sequence_id}")

    totals: dict[str, int] = {}
    processed = 0
    for root in roots:
        paths = sorted(root.rglob("*.h5"))
        if args.limit > 0:
            paths = paths[: args.limit]
        print(f"root={root} files={len(paths)}")
        for h5_path in paths:
            try:
                status = patch_one(
                    h5_path,
                    frame_root,
                    by_idx,
                    args.dry_run,
                    args.check_sequence_id,
                    None if args.compression.lower() == "none" else args.compression,
                )
            except Exception as exc:
                status = f"error:{type(exc).__name__}"
                print(f"error path={h5_path} type={type(exc).__name__} message={exc}", flush=True)
            totals[status] = totals.get(status, 0) + 1
            processed += 1
            if args.progress_every > 0 and processed % args.progress_every == 0:
                print(f"progress processed={processed} totals={totals}", flush=True)

    print(f"done processed={processed} totals={totals}")


if __name__ == "__main__":
    main()
