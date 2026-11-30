#!/usr/bin/env python3
"""Score HandFlow's predicted ViPE-world trajectory against HOT3D official v7."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from script.eval_metrics.model_metrics import (
    camera_points_to_world,
    masked_world_mpjpe_metrics_mm,
    valid_hand_mask,
)


def aggregate(rows: list[dict], hand: str | None = None) -> dict:
    selected = [row if hand is None else row["per_hand"][hand] for row in rows]
    result = {}
    for metric, count in (
        ("w_mpjpe_mm", "w_valid_hand_frames"),
        ("wa_mpjpe_mm", "wa_valid_hand_frames"),
    ):
        total = sum(int(row.get(count, 0) or 0) for row in selected)
        result[metric] = (
            sum(float(row[metric]) * int(row[count]) for row in selected if row.get(metric) is not None)
            / total
            if total
            else None
        )
        result[count] = total
    result["valid_hand_frames"] = sum(int(row["valid_hand_frames"]) for row in selected)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handflow-root", type=Path, required=True)
    parser.add_argument("--protocol-report", type=Path, required=True)
    parser.add_argument("--gt-cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.protocol_report.read_text())
    if protocol.get("selection") != "common70" or protocol.get("completed_sequences") != 70:
        raise ValueError("protocol report must be a complete official-v7 common70 report")
    protocol_rows = {str(row["seq"]): row for row in protocol["per_seq"]}
    rows = []
    for seq in map(str, protocol["seqs"]):
        handflow_path = args.handflow_root / f"seq_{seq}/handflow.npz"
        vipe_path = args.handflow_root / f"seq_{seq}/vipe.npz"
        cache_path = args.gt_cache_root / f"seq_{seq}.pt"
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cache.get("schema") != "hot3d_original_beta_corrected_left_shapedirs_v1":
            raise ValueError(f"seq_{seq}: unexpected GT geometry schema")
        if "mano_hand_transl_v7" not in str(cache.get("source_h5")):
            raise ValueError(f"seq_{seq}: GT is not official v7")
        with np.load(handflow_path, allow_pickle=False) as value:
            pred_cam = torch.from_numpy(np.asarray(value["joints_cam"], dtype=np.float32))
            detector_sample = Path(str(value["shared_detector_artifact"].item()))
        with np.load(vipe_path, allow_pickle=False) as value:
            c2w = torch.from_numpy(np.asarray(value["c2w"], dtype=np.float32))
        with np.load(detector_sample, allow_pickle=False) as value:
            boxes = torch.from_numpy(np.asarray(value["bbx_xys"], dtype=np.float32))
        if boxes.ndim == 4:
            boxes = boxes[0]
        gt_cam = cache["joints"].float()
        source_h5 = Path(cache["source_h5"])
        with h5py.File(source_h5) as handle:
            t_w2c = torch.from_numpy(handle["T_w2c_raw"][...]).float()
            official_valid = torch.from_numpy(handle["mask/hand_valid_mask"][...]).bool()
        length = min(len(pred_cam), len(c2w), len(gt_cam), len(t_w2c), len(boxes))
        if length != int(protocol_rows[seq]["frames"]):
            raise ValueError(f"seq_{seq}: frame-count mismatch")
        pred_h = torch.cat(
            (pred_cam[:length], torch.ones((*pred_cam[:length].shape[:-1], 1))), dim=-1
        )
        pred_world = torch.einsum("fij,fhkj->fhki", c2w[:length], pred_h)[..., :3]
        gt_world = camera_points_to_world(gt_cam[:length], t_w2c[:length])
        mask = valid_hand_mask(
            {"mask": {"hand_valid_mask": official_valid[:length]}}, boxes[:length], length
        )
        if int(mask.sum()) != int(protocol_rows[seq]["protocol_valid_hand_frames"]):
            raise ValueError(f"seq_{seq}: detector/official-v7 mask mismatch")
        row = {
            "seq": seq,
            "valid_hand_frames": int(mask.sum()),
            **masked_world_mpjpe_metrics_mm(pred_world, gt_world, mask),
            "per_hand": {},
        }
        for hand, index in (("left", 0), ("right", 1)):
            hand_mask = torch.zeros_like(mask)
            hand_mask[:, index] = mask[:, index]
            row["per_hand"][hand] = {
                "valid_hand_frames": int(hand_mask.sum()),
                **masked_world_mpjpe_metrics_mm(pred_world, gt_world, hand_mask),
            }
        rows.append(row)

    payload = {
        "schema": "handflow_common70_official_v7_native_vipe_world_v1",
        "selection": "common70",
        "completed_sequences": len(rows),
        "prediction_route": "joints_cam transformed by HandFlow predicted ViPE c2w",
        "prediction_uses_time_varying_gt_extrinsics": False,
        "gt_target": "official_v7_original_beta_corrected_left_shapedirs",
        "aggregate": aggregate(rows),
        "per_hand": {hand: aggregate(rows, hand) for hand in ("left", "right")},
        "per_seq": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"aggregate": payload["aggregate"], "per_hand": payload["per_hand"]}, indent=2))


if __name__ == "__main__":
    main()
