#!/usr/bin/env python3
"""Write final HoloAssist GT packages after DA3 inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.holoassist import (  # noqa: E402
    BuildOptions,
    DEFAULT_MANO_ROOT,
    build_packages,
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
            "Combine HoloAssist HaMeR pseudo-GT, masks, image paths, camera "
            "motion, and aligned DA3 scene maps into final HDF5 packages."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--da3-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument(
        "--max-beta-norm",
        type=optional_float,
        default=argparse.SUPPRESS,
        help="Must match manifest; omitted means read it from the manifest.",
    )
    parser.add_argument("--min-valid-joints", type=int, default=3)
    parser.add_argument("--alignment-outlier-threshold", type=float, default=0.3)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not hasattr(args, "max_beta_norm"):
        with args.manifest.open("r", encoding="utf-8") as handle:
            max_beta_norm = json.load(handle).get("max_beta_norm")
    else:
        max_beta_norm = args.max_beta_norm
    report = build_packages(
        manifest_path=args.manifest,
        da3_root=args.da3_root,
        output_root=args.output_root,
        mano_root=args.mano_root,
        options=BuildOptions(
            max_beta_norm=max_beta_norm,
            min_valid_joints=args.min_valid_joints,
            alignment_outlier_threshold=args.alignment_outlier_threshold,
            num_shards=args.num_shards,
            shard_id=args.shard_id,
            limit=args.limit,
            overwrite=args.overwrite,
        ),
    )
    print(
        json.dumps(
            {
                "saved_or_resumed": report["saved_or_resumed"],
                "failed": report["failed"],
            },
            indent=2,
        )
    )
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
