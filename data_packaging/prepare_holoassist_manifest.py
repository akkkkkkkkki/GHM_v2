#!/usr/bin/env python3
"""Build a stable 30 Hz HoloAssist Fine-clip and DA3 manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.holoassist import (  # noqa: E402
    DEFAULT_ANNOTATION_PATH,
    DEFAULT_DATASET_ROOT,
    DEFAULT_HAMER_ROOT,
    DEFAULT_SPLIT_ROOT,
    MIN_PACKED_FRAMES,
    ManifestOptions,
    prepare_manifest,
)


def optional_float(value: str) -> float | None:
    if value.strip().lower() in {"none", "off", "disabled"}:
        return None
    result = float(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be positive or 'none'")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter HoloAssist Fine annotations against both HaMeR streams and "
            "emit a stable clip/DA3 manifest."
        )
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--annotation-path", type=Path, default=DEFAULT_ANNOTATION_PATH)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--min-frames", type=int, default=MIN_PACKED_FRAMES)
    parser.add_argument(
        "--max-beta-norm",
        type=optional_float,
        default=0.5,
        help="Mask extreme HaMeR beta vectors; pass 'none' to disable.",
    )
    parser.add_argument(
        "--include-incorrect",
        action="store_true",
        help="Include Fine clips not labeled 'Correct Action'.",
    )
    parser.add_argument(
        "--allow-empty-hand-frames",
        action="store_true",
        help=(
            "Allow retained clips to contain internal frames with neither HaMeR "
            "hand valid. By default every frame must have at least one valid hand."
        ),
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument(
        "--limit-videos",
        type=int,
        default=None,
        help="Scan at most this many videos after sharding (smoke tests).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    options = ManifestOptions(
        split=args.split,
        min_frames=args.min_frames,
        correct_only=not args.include_incorrect,
        max_beta_norm=args.max_beta_norm,
        require_any_hand_every_frame=not args.allow_empty_hand_frames,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        limit_videos=args.limit_videos,
    )
    payload = prepare_manifest(
        output_path=args.output,
        options=options,
        dataset_root=args.dataset_root,
        annotation_path=args.annotation_path,
        split_root=args.split_root,
        hamer_root=args.hamer_root,
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"Manifest: {args.output.resolve()}")
    return 1 if payload["summary"]["scan_error_videos"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
