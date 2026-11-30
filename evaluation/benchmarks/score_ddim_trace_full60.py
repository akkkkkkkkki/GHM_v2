#!/usr/bin/env python3
"""Score every DDIM pred_xstart in traced HOT3D 16-to-60 reconstruction runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from model.mano_endecoder import MANOEnDecoder
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.h5_sample import load_eval_sample
from script.eval_metrics.model_metrics import (
    load_mano_params,
    masked_mean_l2_mm,
    masked_pa_mpjpe_mm,
    root_relative,
)


FRAMES = 60
RIGHT = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument("--mano-assets", type=Path, default=Path("assets/mano_v1_2"))
    return parser.parse_args()


def geometry(endecoder: MANOEnDecoder, params: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.inference_mode():
        result = endecoder.mano_forward(**params)
    return canonicalize_mano21_joints(result["joints"][0], result["verts"][0]).cpu()


def metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict[str, float | int | None]:
    pred = pred[:, None]
    gt = gt[:, None]
    mask = torch.isfinite(pred).flatten(-2).all(-1) & torch.isfinite(gt).flatten(-2).all(-1)
    return {
        "valid_frames": int(mask.sum()),
        "mpjpe_root_relative": masked_mean_l2_mm(root_relative(pred), root_relative(gt), mask),
        "pa_mpjpe": masked_pa_mpjpe_mm(pred, gt, mask),
    }


def step_change(current: torch.Tensor, previous: torch.Tensor) -> float:
    current = current[:, None]
    previous = previous[:, None]
    mask = torch.isfinite(current).flatten(-2).all(-1) & torch.isfinite(previous).flatten(-2).all(-1)
    value = masked_mean_l2_mm(root_relative(current), root_relative(previous), mask)
    if value is None:
        raise RuntimeError("No finite step-to-step joint changes")
    return value


def weighted(rows: list[dict[str, Any]], key: str) -> float | None:
    pairs = [(row.get(key), int(row["valid_frames"])) for row in rows]
    pairs = [(value, count) for value, count in pairs if value is not None and count]
    if not pairs:
        return None
    return sum(float(value) * count for value, count in pairs) / sum(count for _, count in pairs)


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    manifest_rows = {str(row["seq"]): row for row in manifest["sequences"]}
    endecoder = MANOEnDecoder(stats_path=None, mano_assets_root=str(args.mano_assets)).cpu().eval()
    per_sequence: dict[str, list[dict[str, Any]]] = {}
    expected_timesteps: list[int] | None = None

    for seq in args.sequences:
        sample = load_eval_sample(Path(manifest_rows[str(seq)]["filled_gt_h5"]))
        gt_params = load_mano_params(sample["mano_params_c"], torch.device("cpu"))
        gt_params = {key: value[:, :FRAMES] for key, value in gt_params.items()}
        gt = geometry(endecoder, gt_params)[:, RIGHT]

        payload = torch.load(
            args.trace_root / f"seq_{seq}" / "predict_output.pt",
            map_location="cpu",
            weights_only=False,
        )
        timesteps = [int(value) for value in payload["diffusion_trace_original_timesteps"]]
        if expected_timesteps is None:
            expected_timesteps = timesteps
        elif timesteps != expected_timesteps:
            raise ValueError(f"Timestep mismatch for seq_{seq}: {timesteps} vs {expected_timesteps}")
        traces = payload["window_diffusion_trace_decode_dicts"][0]
        if len(traces) != len(timesteps):
            raise ValueError(f"Trace length mismatch for seq_{seq}")

        sequence_rows: list[dict[str, Any]] = []
        previous = None
        for index, (timestep, decoded) in enumerate(zip(timesteps, traces)):
            params = {
                "hand_pose": torch.as_tensor(decoded["hand_pose"]).float()[None, :FRAMES],
                "betas": torch.as_tensor(decoded["betas"]).float()[None, :FRAMES],
                "global_orient": torch.as_tensor(decoded["global_orient_c"]).float()[None, :FRAMES],
                "transl": torch.zeros(1, FRAMES, 2, 3),
            }
            pred = geometry(endecoder, params)[:, RIGHT]
            row = {"step_index": index + 1, "original_timestep": timestep, **metrics(pred, gt)}
            row["step_to_step_rootrel_change"] = (
                None if previous is None else step_change(pred, previous)
            )
            sequence_rows.append(row)
            previous = pred
        per_sequence[str(seq)] = sequence_rows
        print(f"scored seq_{seq}", flush=True)

    aggregate = []
    assert expected_timesteps is not None
    for index, timestep in enumerate(expected_timesteps):
        rows = [per_sequence[str(seq)][index] for seq in args.sequences]
        aggregate.append(
            {
                "step_index": index + 1,
                "original_timestep": timestep,
                "valid_frames": sum(int(row["valid_frames"]) for row in rows),
                "mpjpe_root_relative": weighted(rows, "mpjpe_root_relative"),
                "pa_mpjpe": weighted(rows, "pa_mpjpe"),
                "step_to_step_rootrel_change": weighted(rows, "step_to_step_rootrel_change"),
            }
        )

    output = {
        "schema": "ours_ddim_pred_xstart_trace_hot3d_full60_v1",
        "sequences": [str(seq) for seq in args.sequences],
        "frames_per_sequence": FRAMES,
        "total_frames": len(args.sequences) * FRAMES,
        "seed": 1234,
        "aggregate_mm": aggregate,
        "per_sequence_mm": per_sequence,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
