from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.config_helpers import build_hot3dclip_cfg
from dataset.hot3d_clip import HOT3DCLIP


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DA3 first-frame JSON for HOT3DClip.")
    parser.add_argument("--processed-root", required=True, type=Path)
    parser.add_argument("--out", default="/mnt/archive/users/qiuyang/gen_hand/da3/HOT3DClip_first_frame_adjusted.json")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-search", type=int, default=50)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    cfg = build_hot3dclip_cfg(
        split=args.split,
        data_root=str(args.processed_root),
        first_frame_max_search=args.max_search,
    )
    cfg.DATA_PRESET.USE_CACHE = not args.no_cache
    dataset = HOT3DCLIP(cfg, export_packages=False)
    out_path = dataset.export_da3_json(args.out)
    print(f"[generate_hot3d_da3_json] wrote {out_path} with {len(dataset.seq_info)} sequences")


if __name__ == "__main__":
    main()
