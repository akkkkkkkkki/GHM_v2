from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.h5_sample import load_eval_sample  # noqa: E402
from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    DEFAULT_PROCESSED_ROOT,
    RawManoRuntime,
    raw_sequence,
)


DEFAULT_H5_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5_hamer_v4/hot3d/test"
)


def sequence_segments(mask: torch.Tensor) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for side_index, side in enumerate(("left", "right")):
        start: int | None = None
        side_mask = mask[:, side_index].tolist()
        for frame_offset, selected in enumerate(side_mask):
            if selected and start is None:
                start = frame_offset
            if start is not None and (
                not selected or frame_offset == len(side_mask) - 1
            ):
                end = (
                    frame_offset + 1
                    if selected and frame_offset == len(side_mask) - 1
                    else frame_offset
                )
                segments.append(
                    {
                        "side": side,
                        "side_index": side_index,
                        "start": start,
                        "end_exclusive": end,
                        "length": end - start,
                    }
                )
                start = None
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a HOT3D-Clips missing-frame manifest using HaWoR's released "
            "GT projection rule: fewer than two MANO joints inside the image."
        )
    )
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ROOT_DIR / "reports/hot3d_hawor_missing_manifest.json",
    )
    parser.add_argument(
        "--out-seqs",
        type=Path,
        default=ROOT_DIR / "reports/hot3d_hawor_missing_seqs.txt",
    )
    args = parser.parse_args()

    h5_paths = sorted(
        args.h5_root.glob("seq_*.h5"),
        key=lambda path: int(path.stem.removeprefix("seq_")),
    )
    if not h5_paths:
        raise FileNotFoundError(f"No seq_*.h5 files under {args.h5_root}")

    runtime = RawManoRuntime(args.mano_assets_root)
    rows: list[dict[str, Any]] = []
    total_missing = 0
    total_gt = 0
    all_segment_lengths: list[int] = []

    for index, h5_path in enumerate(h5_paths, start=1):
        sample = load_eval_sample(h5_path)
        raw = raw_sequence(sample, args.processed_root, runtime)
        mask = raw["gt_exists"] & (raw["projected_inside"] < 2)
        segments = sequence_segments(mask)
        missing_count = int(mask.sum().item())
        gt_count = int(raw["gt_exists"].sum().item())
        total_missing += missing_count
        total_gt += gt_count
        all_segment_lengths.extend(segment["length"] for segment in segments)
        if missing_count:
            frame_rows = []
            for frame_offset, side_index in torch.nonzero(mask).tolist():
                frame_rows.append(
                    {
                        "frame_offset": int(frame_offset),
                        "side": ("left", "right")[int(side_index)],
                        "side_index": int(side_index),
                        "projected_inside_joints": int(
                            raw["projected_inside"][frame_offset, side_index].item()
                        ),
                        "annotation_visible": bool(
                            raw["annotation_visible"][frame_offset, side_index].item()
                        ),
                        "visibility": float(
                            raw["visibility"][frame_offset, side_index].item()
                        ),
                    }
                )
            rows.append(
                {
                    "seq": h5_path.stem.removeprefix("seq_"),
                    "sequence_id": sample["meta"]["sequence_id"],
                    "hot3d_sequence_id": sample["meta"].get("hot3d_sequence_id"),
                    "h5_path": str(h5_path),
                    "length": int(sample["length"]),
                    "gt_hand_frames": gt_count,
                    "missing_hand_frames": missing_count,
                    "segments": segments,
                    "frames": frame_rows,
                }
            )
        if index % 25 == 0 or index == len(h5_paths):
            print(
                f"[{index}/{len(h5_paths)}] target_seqs={len(rows)} "
                f"missing_hand_frames={total_missing}",
                flush=True,
            )

    payload = {
        "protocol": "gt_mano_exists_and_projected_inside_joints_lt_2",
        "h5_root": str(args.h5_root),
        "processed_root": str(args.processed_root),
        "available_sequence_count": len(h5_paths),
        "target_sequence_count": len(rows),
        "gt_hand_frames": total_gt,
        "missing_hand_frames": total_missing,
        "missing_ratio": total_missing / max(total_gt, 1),
        "segment_count": len(all_segment_lengths),
        "segment_length_min": min(all_segment_lengths) if all_segment_lengths else None,
        "segment_length_max": max(all_segment_lengths) if all_segment_lengths else None,
        "sequences": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    args.out_seqs.parent.mkdir(parents=True, exist_ok=True)
    args.out_seqs.write_text(
        "".join(f"{row['seq']}\n" for row in rows),
        encoding="utf-8",
    )
    print(f"manifest={args.out_json}", flush=True)
    print(f"seqs={args.out_seqs}", flush=True)


if __name__ == "__main__":
    main()
