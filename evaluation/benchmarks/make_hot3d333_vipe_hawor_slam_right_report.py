#!/usr/bin/env python3
"""Report the exact shared-valid right-hand all333 comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours-oracle", type=Path, required=True)
    parser.add_argument("--hawor-native-slam", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict:
    value = json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(path)
    return value


def main() -> None:
    args = parse_args()
    ours_path = args.ours_oracle.expanduser().resolve()
    hawor_path = args.hawor_native_slam.expanduser().resolve()
    ours = load(ours_path)
    hawor = load(hawor_path)
    ours_right = ours["aggregate"]["pred_delta_orientation"]["right"]
    hawor_right = hawor["first_frame_shared_yolo"]["per_hand"]["right"]
    ours_n = int(ours_right["valid_hand_frames"])
    hawor_n = int(hawor_right["valid_hand_frames"])
    if ours_n != hawor_n:
        raise ValueError(f"Right-hand frame intersection mismatch: Ours={ours_n}, HaWoR={hawor_n}")
    result = {
        "schema": "hot3d_all333_vipe_ours_vs_hawor_native_slam_right_v1",
        "selection": "all333",
        "hand": "right",
        "protocol": "shared HaWoR-YOLO + first-frame anchor + exact HaWoR prediction-valid intersection",
        "ours": {"method": "Ours ViPE naive delta-C0", **ours_right},
        "hawor": {"method": "HaWoR predicted-camera + DROID-SLAM", **hawor_right},
        "difference_ours_minus_hawor_mm": {
            "w_mpjpe_mm": float(ours_right["w_mpjpe_mm"]) - float(hawor_right["w_mpjpe_mm"]),
            "wa_mpjpe_mm": float(ours_right["wa_mpjpe_mm"]) - float(hawor_right["wa_mpjpe_mm"]),
        },
        "sources": {"ours_oracle": str(ours_path), "hawor_native_slam": str(hawor_path)},
    }
    output = args.output_json.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = args.output_md.expanduser().resolve()
    md.write_text(
        "# HOT3D all333 — ViPE Ours vs native-SLAM HaWoR (right hand)\n\n"
        f"Shared valid frames: {ours_n}\n\n"
        "| Method | W ↓ | WA ↓ |\n|---|---:|---:|\n"
        f"| Ours ViPE naive delta-C0 | {ours_right['w_mpjpe_mm']:.3f} | {ours_right['wa_mpjpe_mm']:.3f} |\n"
        f"| HaWoR predicted camera + SLAM | {hawor_right['w_mpjpe_mm']:.3f} | {hawor_right['wa_mpjpe_mm']:.3f} |\n"
        f"| Ours − HaWoR | {result['difference_ours_minus_hawor_mm']['w_mpjpe_mm']:.3f} | {result['difference_ours_minus_hawor_mm']['wa_mpjpe_mm']:.3f} |\n",
        encoding="utf-8",
    )
    print(output)
    print(md)


if __name__ == "__main__":
    main()
