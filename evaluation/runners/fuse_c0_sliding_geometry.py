#!/usr/bin/env python3
"""Smoothly fuse absolute MANO trajectories from sliding C0 predictions.

This is a render-only path. Each window is decoded in its native C0
representation and transformed into the full sequence C0. Hand-pose joints and
global orientation are interpolated on SO(3); physical wrist and shape use the
same smooth blend curve. MANO geometry is decoded only after trajectory fusion.
No delta/velocity motion representation is rebuilt.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from model.utils.rotation_conversions import (  # noqa: E402
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)
from script.fuse_c0_sliding_predictions import (  # noqa: E402
    geodesic_lerp,
    relax_anchor_observation_masks,
    window_in_source_c0,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-data-dir", type=Path, required=True)
    parser.add_argument("--window-data-dir", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument(
        "--blend-curve",
        choices=("hard", "linear", "smoothstep", "cosine"),
        default="smoothstep",
    )
    return parser.parse_args()


def load_cache(data_dir: Path) -> tuple[dict, dict]:
    sample_path = data_dir / "sample.pt"
    prediction_path = data_dir / "predict_output.pt"
    if not sample_path.is_file() or not prediction_path.is_file():
        raise FileNotFoundError(f"Incomplete prediction cache: {data_dir}")
    return (
        torch.load(sample_path, map_location="cpu", weights_only=False),
        torch.load(prediction_path, map_location="cpu", weights_only=False),
    )


def mark_full_sequence_as_window(sample: dict) -> dict:
    """Attach window bounds when decoding one complete rollout as a reference."""
    marked = copy.deepcopy(sample)
    metadata = marked.setdefault("meta", {})
    metadata["window_start"] = 0
    metadata["window_end"] = int(marked["length"])
    return marked


def blend_weights(count: int, curve: str) -> torch.Tensor:
    if count <= 0:
        return torch.empty(0, dtype=torch.float32)
    if curve == "hard":
        return torch.ones(count, dtype=torch.float32)
    if count == 1:
        return torch.tensor([0.5], dtype=torch.float32)
    t = torch.linspace(0.0, 1.0, count, dtype=torch.float32)
    if curve == "linear":
        return t
    if curve == "smoothstep":
        return t * t * (3.0 - 2.0 * t)
    if curve == "cosine":
        return 0.5 - 0.5 * torch.cos(torch.pi * t)
    raise ValueError(f"Unknown blend curve: {curve}")


def fuse_mano_windows(
    windows: list[dict[str, object]],
    source_length: int,
    blend_curve: str = "smoothstep",
) -> tuple[dict[str, torch.Tensor], list[dict[str, int]]]:
    if not windows:
        raise ValueError("At least one window is required")
    windows = sorted(windows, key=lambda item: (int(item["start"]), int(item["end"])))
    if int(windows[0]["start"]) != 0 or int(windows[-1]["end"]) != source_length:
        raise ValueError("Windows must cover both source endpoints")

    keys = ("pose", "betas", "rotation_c0", "wrist_c0")
    first_end = int(windows[0]["end"])
    output: dict[str, torch.Tensor] = {}
    for key in keys:
        value = windows[0][key].float()
        tensor = torch.empty(source_length, *value.shape[1:], dtype=torch.float32)
        tensor[:first_end] = value
        output[key] = tensor

    covered_end = first_end
    overlaps: list[dict[str, int]] = []
    for window in windows[1:]:
        start, end = int(window["start"]), int(window["end"])
        if start > covered_end:
            raise ValueError(
                f"Gap between fused coverage [0,{covered_end}) and window [{start},{end})"
            )
        if end <= covered_end:
            raise ValueError(
                f"Window [{start},{end}) does not extend coverage [0,{covered_end})"
            )

        overlap_end = min(covered_end, end)
        overlap_count = overlap_end - start
        if overlap_count > 0:
            weight = blend_weights(overlap_count, blend_curve)
            overlaps.append({"start": start, "end": overlap_end})
            linear_weight = weight[:, None, None]

            for key in ("betas", "wrist_c0"):
                current = window[key][:overlap_count].float()
                output[key][start:overlap_end] = (
                    output[key][start:overlap_end] * (1.0 - linear_weight)
                    + current * linear_weight
                )

            old_pose = output["pose"][start:overlap_end]
            new_pose = window["pose"][:overlap_count].float()
            old_pose_rot = axis_angle_to_matrix(
                old_pose.reshape(overlap_count, 2, 15, 3)
            )
            new_pose_rot = axis_angle_to_matrix(
                new_pose.reshape(overlap_count, 2, 15, 3)
            )
            output["pose"][start:overlap_end] = matrix_to_axis_angle(
                geodesic_lerp(
                    old_pose_rot,
                    new_pose_rot,
                    weight[:, None, None],
                )
            ).reshape(overlap_count, 2, 45)
            output["rotation_c0"][start:overlap_end] = geodesic_lerp(
                output["rotation_c0"][start:overlap_end],
                window["rotation_c0"][:overlap_count].float(),
                weight[:, None],
            )

        extension_start = max(covered_end, start)
        local_start = extension_start - start
        for key in keys:
            output[key][extension_start:end] = window[key][local_start:].float()
        covered_end = end

    if covered_end != source_length:
        raise ValueError(f"Fused coverage ends at {covered_end}, expected {source_length}")
    return output, overlaps


def mano_trajectory_to_camera_geometry(
    trajectory: dict[str, torch.Tensor],
    full_extrinsics: torch.Tensor,
    endecoder: MANOEnDecoder,
) -> dict[str, torch.Tensor]:
    pose = trajectory["pose"].float()
    betas = trajectory["betas"].float()
    rotation_c0 = trajectory["rotation_c0"].float()
    wrist_c0 = trajectory["wrist_c0"].float()
    frames = pose.shape[0]

    transform_ct_from_c0 = full_extrinsics.float() @ torch.linalg.inv(
        full_extrinsics[:1].float()
    )
    rotation_ct_from_c0 = transform_ct_from_c0[:, :3, :3]
    translation_ct_from_c0 = transform_ct_from_c0[:, :3, 3]
    rotation_c = torch.einsum(
        "fij,fhjk->fhik",
        rotation_ct_from_c0,
        rotation_c0,
    )
    global_orient_c = matrix_to_axis_angle(rotation_c)
    wrist_c = (
        torch.einsum("fij,fhj->fhi", rotation_ct_from_c0, wrist_c0)
        + translation_ct_from_c0[:, None]
    )

    zero_transl = torch.zeros(frames, 2, 3, dtype=torch.float32)
    with torch.no_grad():
        root_offset = endecoder.mano_forward(
            hand_pose=pose.unsqueeze(0),
            betas=betas.unsqueeze(0),
            global_orient=global_orient_c.unsqueeze(0),
            transl=zero_transl.unsqueeze(0),
        )["joints"][0, ..., 0, :]
        transl_c = wrist_c - root_offset
        geometry = endecoder.mano_forward(
            hand_pose=pose.unsqueeze(0),
            betas=betas.unsqueeze(0),
            global_orient=global_orient_c.unsqueeze(0),
            transl=transl_c.unsqueeze(0),
        )
    return {
        key: value[0].detach().cpu()
        for key, value in geometry.items()
        if torch.is_tensor(value)
    }


def main() -> None:
    args = parse_args()
    full_sample, full_prediction = load_cache(args.full_data_dir)
    source_length = int(full_sample["length"])
    full_extrinsics = full_sample["T_w2c_raw"].float()
    if int(full_extrinsics.shape[0]) != source_length:
        raise ValueError("Full sample extrinsics do not match source length")
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).eval()

    windows: list[dict[str, object]] = []
    relaxed_anchor_windows: list[dict[str, object]] = []
    for data_dir in args.window_data_dir:
        sample, prediction = load_cache(data_dir)
        if data_dir.resolve() == args.full_data_dir.resolve():
            sample = mark_full_sequence_as_window(sample)
        try:
            window = window_in_source_c0(
                sample,
                prediction,
                full_extrinsics,
                endecoder,
                anchor_source="pred",
            )
        except RuntimeError as exc:
            if "No valid predicted camera anchor" not in str(exc):
                raise
            window = window_in_source_c0(
                relax_anchor_observation_masks(sample),
                prediction,
                full_extrinsics,
                endecoder,
                anchor_source="pred",
            )
            relaxed_anchor_windows.append(
                {
                    "start": int(window["start"]),
                    "end": int(window["end"]),
                    "reason": str(exc),
                }
            )
        window["data_dir"] = data_dir
        windows.append(window)

    fused_trajectory, overlaps = fuse_mano_windows(
        windows,
        source_length,
        blend_curve=args.blend_curve,
    )
    fused_geometry = mano_trajectory_to_camera_geometry(
        fused_trajectory,
        full_extrinsics,
        endecoder,
    )
    output_prediction = copy.deepcopy(full_prediction)
    output_prediction["pred_geom_c"] = fused_geometry

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(full_sample, args.out_dir / "sample.pt")
    torch.save(output_prediction, args.out_dir / "predict_output.pt")
    info_src = args.full_data_dir / "input_sample.info.json"
    if info_src.is_file():
        shutil.copy2(info_src, args.out_dir / info_src.name)

    manifest = {
        "kind": "fused-sliding-c0-render-geometry-cache",
        "visualization_only": True,
        "full_data_dir": str(args.full_data_dir.resolve()),
        "source_length": source_length,
        "windows": [
            {
                "start": int(item["start"]),
                "end": int(item["end"]),
                "data_dir": str(item["data_dir"].resolve()),
            }
            for item in windows
        ],
        "overlaps": overlaps,
        "relaxed_pred_anchor_windows": relaxed_anchor_windows,
        "blend_curve": args.blend_curve,
        "fusion": (
            "source-C0 MANO pose/global-orientation SO(3) interpolation + "
            "physical-wrist/shape smooth blend, followed by one MANO decode"
        ),
        "vertex_cross_fade": False,
        "motion_representation_rebuilt": False,
    }
    (args.out_dir / "fusion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Fused render-only MANO trajectory cache: {args.out_dir}")


if __name__ == "__main__":
    main()
