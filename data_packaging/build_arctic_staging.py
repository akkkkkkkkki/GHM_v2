#!/usr/bin/env python3
"""Build split-aware ARCTIC HDF5 packages in an isolated staging tree."""

from __future__ import annotations

import argparse
from pathlib import Path

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from dataset.arctic import ARCTIC
from lib.utils.config import CN


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "staging/arctic_abs40_min60_20260807"
)
DEFAULT_DATA_ROOT = Path("/inspire/dataset/arctic/v1/data/arctic_data/data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--stage-root", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--absent-split-frames", type=int, default=40)
    parser.add_argument("--min-frames", type=int, default=60)
    parser.add_argument("--annot-info-max-frames", type=int, default=8)
    parser.add_argument("--rebuild-annot-info", action="store_true")
    parser.add_argument("--export-da3-json", action="store_true")
    parser.add_argument("--build-h5", action="store_true")
    parser.add_argument("--hdf5-compression", default="none")
    return parser.parse_args()


def build_cfg(args: argparse.Namespace) -> CN:
    split = args.split
    stage = args.stage_root.resolve()
    base = {
        "TYPE": "ARCTIC",
        "DATA_MODE": "3d_hp",
        "DATA_ROOT": str(args.data_root.resolve()),
        "DATA_SPLIT": split,
        "SOURCE_DATA_SPLIT": "val" if split == "test" else "train",
        "SETUP": "p2",
        "FILTER_INVISIBLE_HAND": True,
        "PRESERVE_TIMELINE": True,
        "ADJUST_FIRST_FRAME": False,
        "BOTH_HANDS_ABSENT_SPLIT_FRAMES": args.absent_split_frames,
        "MIN_MOTION_FRAMES": args.min_frames,
        "ANNOT_INFO_MAX_FRAMES": args.annot_info_max_frames,
        "ANNOT_INFO_ROOT": str(stage / "annot_frames_info"),
        "REBUILD_ANNOT_INFO": args.rebuild_annot_info,
        "DEPTH_SOURCE": "da3",
        "DEPTH_ROOT": str(stage / "da3" / "arctic"),
        "DA3_JSON_PATH": str(stage / "manifests" / f"arctic_p2_{split}.json"),
        "EXPORT_ROOT": str(stage / "ego" / "arctic" / split),
        "EXPORT_FORMAT": "h5",
        "HDF5_COMPRESSION": args.hdf5_compression,
        "EXPORT_NUM_SHARDS": args.num_shards,
        "EXPORT_SHARD_ID": args.shard_id,
        "LIGHT_WEIGHT_INIT": False,
        "MANO_ASSETS_ROOT": str(REPO_ROOT / "assets" / "mano_v1_2"),
    }
    cfg = CN(base)
    cfg.DATA_PRESET = CN(
        {
            "USE_CACHE": True,
            "USE_FULL_IMAGE": True,
            "BBOX_EXPAND_RATIO": 1.0,
            "IMAGE_SIZE": (1000, 1000),
            "CENTER_IDX": 0,
        }
    )
    cfg.TRANSFORM = CN(
        {
            "TYPE": "SimpleTransform3DHPose",
            "AUG": False,
            "CENTER_JIT": 0.0,
            "SCALE_JIT": 0.0,
            "COLOR_JIT": 0.0,
            "ROT_JIT": 0,
            "ROT_PROB": 0,
        }
    )
    return cfg


def main() -> int:
    args = parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("--shard-id must satisfy 0 <= id < --num-shards")
    if args.absent_split_frames <= 0 or args.min_frames <= 0:
        raise ValueError("split and minimum frame thresholds must be positive")
    cfg = build_cfg(args)
    dataset = ARCTIC(cfg, export_packages=args.build_h5)
    print(
        f"ARCTIC {args.split}: clips={len(dataset.seq_info)} "
        f"frames={sum(item['length'] for item in dataset.seq_info)} "
        f"shard={args.shard_id}/{args.num_shards}"
    )
    if args.export_da3_json:
        print(f"DA3 manifest: {dataset.export_da3_json()}")
    if args.build_h5:
        dataset.build_sequence()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
