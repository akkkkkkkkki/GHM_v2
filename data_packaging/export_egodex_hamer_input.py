from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


DEFAULT_RAW_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/egodex/test")
DEFAULT_HAMER_INPUT_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/hamer_input")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export EgoDex prepared HaMeR input .pt files from raw EgoDex HDF5+MP4 sequences.",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
        help="Raw EgoDex .hdf5 file or split directory containing <action>/<seq>.hdf5 and matching MP4 files.",
    )
    parser.add_argument("--split", default="test", help="Split name used in the output path.")
    parser.add_argument(
        "--hamer-input-root",
        type=Path,
        default=DEFAULT_HAMER_INPUT_ROOT,
        help="Root under which egodex/<split>/seq_*.pt will be written.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing prepared input .pt files.")
    parser.add_argument(
        "--min-motion-frames",
        type=int,
        default=30,
        help="Skip sequences shorter than this after first-frame trimming.",
    )
    parser.add_argument(
        "--first-frame-min-ratio",
        type=float,
        default=0.5,
        help="Minimum bbox-inside-image ratio for selecting the first usable frame.",
    )
    parser.add_argument(
        "--first-frame-max-search",
        type=int,
        default=50,
        help="Maximum number of initial frames to search for a usable first frame.",
    )
    parser.add_argument(
        "--camera-transform",
        choices=["c2w", "w2c"],
        default="c2w",
        help="Raw EgoDex transforms/camera convention.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from dataset.egodex_clip import EgoDex, build_egodex_cfg

    raw_root = args.raw_root.expanduser().resolve()
    hamer_input_root = args.hamer_input_root.expanduser().resolve()
    if not raw_root.exists():
        raise FileNotFoundError(raw_root)

    cfg = build_egodex_cfg(
        split=args.split,
        data_root=str(raw_root),
        depth_root=None,
        export_hamer_input_dir=str(hamer_input_root),
        hamer_root=None,
        first_frame_min_ratio=args.first_frame_min_ratio,
        first_frame_max_search=args.first_frame_max_search,
        min_motion_frames=args.min_motion_frames,
        camera_transform=args.camera_transform,
    )
    dataset = EgoDex(cfg, export_packages=False)
    dataset.export_hamer_input(split=args.split, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
