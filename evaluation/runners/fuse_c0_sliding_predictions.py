#!/usr/bin/env python3
"""Fuse absolute-C0 sliding-window predictions in one source C0 frame.

Each input window encodes MANO translation in the coordinate frame of that
window's first camera.  This script transforms the physical wrist and global
orientation into the full sequence's first camera before cross-fading the
overlap.  MANO translation is recovered only after the wrist transform, so it
is never treated as a physical 3D point.

Window orientation is recovered with the same predicted direct-camera anchor
used by the per-window ``world_raw`` renderer.  The fused cache also carries a
camera-space orientation trajectory consistent with the fused result, so a
subsequent predicted-anchor render reproduces the fused absolute rotations.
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

from model.mano_endecoder import MANOEnDecoder, rollout_delta_global_orient_prev_rotmat
from model.utils.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)
from demo.render_only import (  # noqa: E402
    _nearest_valid_pred_anchor_frame_indices,
    _recover_global_orient_c0_from_prev,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-data-dir", type=Path, required=True)
    parser.add_argument("--window-data-dir", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument(
        "--anchor-source",
        choices=("pred", "gt"),
        default="pred",
        help="Orientation anchor used for each independent window.",
    )
    parser.add_argument(
        "--keep-prefix",
        type=int,
        help=(
            "Stitch only the first N frames from each window. Window starts must "
            "advance by N and cover the full source sequence. Without this option, "
            "overlapping windows are cross-faded."
        ),
    )
    return parser.parse_args()


def load_cache(data_dir: Path) -> tuple[dict, dict]:
    sample_path = data_dir / "sample.pt"
    prediction_path = data_dir / "predict_output.pt"
    if not sample_path.is_file() or not prediction_path.is_file():
        raise FileNotFoundError(f"Incomplete prediction cache: {data_dir}")
    return (
        torch.load(sample_path, map_location="cpu"),
        torch.load(prediction_path, map_location="cpu"),
    )


def metadata_int(sample: dict, key: str) -> int:
    value = sample.get(key)
    if value is None and isinstance(sample.get("meta"), dict):
        value = sample["meta"].get(key)
    if value is None:
        raise KeyError(f"Window sample is missing {key}")
    return int(value)


def relax_anchor_observation_masks(sample: dict) -> dict:
    """Keep a predicted anchor usable when detector masks reject every frame."""
    relaxed = copy.deepcopy(sample)
    length = int(relaxed["length"])
    mask = relaxed.setdefault("mask", {})
    for key in ("hand_valid_mask", "has_bbx_mask", "has_f_imgseq_mask"):
        value = mask.get(key)
        mask[key] = (
            torch.ones_like(value, dtype=torch.bool)
            if torch.is_tensor(value)
            else torch.ones(length, 2, dtype=torch.bool)
        )
    boxes = relaxed.get("bbx_xys")
    if torch.is_tensor(boxes):
        boxes = boxes.clone()
        invalid = ~torch.isfinite(boxes).all(dim=-1) | (boxes[..., 2] <= 0)
        boxes[invalid] = boxes.new_tensor([0.0, 0.0, 1.0])
        relaxed["bbx_xys"] = boxes
    return relaxed


def window_in_source_c0(
    sample: dict,
    prediction: dict,
    full_extrinsics: torch.Tensor,
    endecoder: MANOEnDecoder,
    anchor_source: str = "pred",
) -> dict[str, torch.Tensor | int]:
    start = metadata_int(sample, "window_start")
    end = metadata_int(sample, "window_end")
    length = end - start
    decode = prediction["decode_dict"]
    pose = decode["hand_pose"].float()
    betas = decode["betas"].float()
    transl_local = decode["transl_c0"].float()
    delta_go = decode["delta_global_orient_prev"].float()
    if pose.shape[0] != length or betas.shape[0] != length or transl_local.shape[0] != length:
        raise ValueError(f"Window [{start},{end}) prediction length mismatch")

    if anchor_source == "pred":
        anchor_indices = _nearest_valid_pred_anchor_frame_indices(sample, prediction)
        go_local = _recover_global_orient_c0_from_prev(
            delta_go.unsqueeze(0),
            sample,
            prediction,
            "pred",
            anchor_indices,
        )[0]
    else:
        anchor_local = sample["mano_params_c"]["global_orient"][0].float()
        rotation_local = rollout_delta_global_orient_prev_rotmat(
            delta_go.unsqueeze(0),
            anchor_local.unsqueeze(0),
        )[0]
        go_local = matrix_to_axis_angle(rotation_local)
    rotation_local = axis_angle_to_matrix(go_local.float())
    zero_transl = torch.zeros_like(transl_local)
    with torch.no_grad():
        root_offset_local = endecoder.mano_forward(
            hand_pose=pose.unsqueeze(0),
            betas=betas.unsqueeze(0),
            global_orient=go_local.unsqueeze(0),
            transl=zero_transl.unsqueeze(0),
        )["joints"][0, ..., 0, :]
    wrist_local = transl_local + root_offset_local

    transform_c0_from_local = full_extrinsics[0] @ torch.linalg.inv(full_extrinsics[start])
    rotation_c0_from_local = transform_c0_from_local[:3, :3].float()
    translation_c0_from_local = transform_c0_from_local[:3, 3].float()
    rotation_c0 = torch.einsum(
        "ij,fhjk->fhik", rotation_c0_from_local, rotation_local
    )
    wrist_c0 = (
        torch.einsum("ij,fhj->fhi", rotation_c0_from_local, wrist_local)
        + translation_c0_from_local[None, None]
    )
    return {
        "start": start,
        "end": end,
        "pose": pose,
        "betas": betas,
        "rotation_c0": rotation_c0,
        "wrist_c0": wrist_c0,
    }


def geodesic_lerp(
    rotation_a: torch.Tensor,
    rotation_b: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    relative = rotation_a.transpose(-1, -2) @ rotation_b
    relative_aa = matrix_to_axis_angle(relative)
    return rotation_a @ axis_angle_to_matrix(relative_aa * weight[..., None])


def trajectory_to_prediction_fields(
    *,
    pose: torch.Tensor,
    betas: torch.Tensor,
    rotation: torch.Tensor,
    wrist: torch.Tensor,
    endecoder: MANOEnDecoder,
) -> dict[str, torch.Tensor]:
    """Rebuild a self-consistent absolute-C0 prediction from a MANO trajectory."""
    source_length = int(pose.shape[0])
    go_c0 = matrix_to_axis_angle(rotation)
    zero_transl = torch.zeros(source_length, 2, 3, dtype=torch.float32)
    with torch.no_grad():
        root_offset = endecoder.mano_forward(
            hand_pose=pose.unsqueeze(0),
            betas=betas.unsqueeze(0),
            global_orient=go_c0.unsqueeze(0),
            transl=zero_transl.unsqueeze(0),
        )["joints"][0, ..., 0, :]
    transl_c0 = wrist - root_offset
    delta_rotation = torch.eye(3, dtype=torch.float32).reshape(1, 1, 3, 3).repeat(
        source_length, 2, 1, 1
    )
    delta_rotation[1:] = rotation[:-1].transpose(-1, -2) @ rotation[1:]
    delta_go = matrix_to_axis_angle(delta_rotation)
    return {
        "hand_pose": pose,
        "betas": betas,
        "global_orient_c0": go_c0,
        "delta_global_orient_prev": delta_go,
        "transl_c0": transl_c0,
        "wrist_c0": wrist,
    }


def stitch_window_prefixes(
    windows: list[dict[str, torch.Tensor | int]],
    source_length: int,
    keep_prefix: int,
    endecoder: MANOEnDecoder,
) -> tuple[dict[str, torch.Tensor], list[dict[str, int]]]:
    """Commit exactly the first ``keep_prefix`` predictions from every window."""
    if not windows:
        raise ValueError("At least one window is required")
    if keep_prefix <= 0:
        raise ValueError("keep_prefix must be positive")
    windows = sorted(windows, key=lambda item: (int(item["start"]), int(item["end"])))

    first = windows[0]
    fields = {
        "pose": torch.empty(
            source_length, *first["pose"].shape[1:], dtype=torch.float32
        ),
        "betas": torch.empty(
            source_length, *first["betas"].shape[1:], dtype=torch.float32
        ),
        "rotation": torch.empty(
            source_length, *first["rotation_c0"].shape[1:], dtype=torch.float32
        ),
        "wrist": torch.empty(
            source_length, *first["wrist_c0"].shape[1:], dtype=torch.float32
        ),
    }
    source_keys = {
        "pose": "pose",
        "betas": "betas",
        "rotation": "rotation_c0",
        "wrist": "wrist_c0",
    }
    covered_end = 0
    commitments: list[dict[str, int]] = []
    for window in windows:
        start, end = int(window["start"]), int(window["end"])
        if start != covered_end:
            raise ValueError(
                "Prefix windows must start at the next uncommitted frame: "
                f"expected={covered_end}, actual={start}, window=[{start},{end})"
            )
        window_length = end - start
        if window_length <= 0:
            raise ValueError(f"Invalid window [{start},{end})")
        commit_count = min(keep_prefix, window_length, source_length - start)
        commit_end = start + commit_count
        for output_key, input_key in source_keys.items():
            value = window[input_key]
            if int(value.shape[0]) != window_length:
                raise ValueError(
                    f"Window [{start},{end}) field {input_key} length "
                    f"{value.shape[0]} != {window_length}"
                )
            fields[output_key][start:commit_end] = value[:commit_count].float()
        commitments.append(
            {
                "window_start": start,
                "window_end": end,
                "commit_start": start,
                "commit_end": commit_end,
            }
        )
        covered_end = commit_end
        if covered_end == source_length:
            break

    if covered_end != source_length:
        raise ValueError(
            f"Prefix windows cover [0,{covered_end}), expected [0,{source_length})"
        )
    return (
        trajectory_to_prediction_fields(
            pose=fields["pose"],
            betas=fields["betas"],
            rotation=fields["rotation"],
            wrist=fields["wrist"],
            endecoder=endecoder,
        ),
        commitments,
    )


def fuse_windows(
    windows: list[dict[str, torch.Tensor | int]],
    source_length: int,
    endecoder: MANOEnDecoder,
) -> dict[str, torch.Tensor]:
    if not windows:
        raise ValueError("At least one window is required")
    windows = sorted(windows, key=lambda item: (int(item["start"]), int(item["end"])))
    if int(windows[0]["start"]) != 0 or int(windows[-1]["end"]) != source_length:
        raise ValueError(
            "Windows must cover both source endpoints, got "
            f"first_start={int(windows[0]['start'])}, "
            f"last_end={int(windows[-1]['end'])}, source_length={source_length}"
        )

    first = windows[0]
    first_end = int(first["end"])
    pose = torch.empty(source_length, *first["pose"].shape[1:], dtype=torch.float32)
    betas = torch.empty(source_length, *first["betas"].shape[1:], dtype=torch.float32)
    rotation = torch.empty(source_length, *first["rotation_c0"].shape[1:], dtype=torch.float32)
    wrist = torch.empty(source_length, *first["wrist_c0"].shape[1:], dtype=torch.float32)
    pose[:first_end] = first["pose"]
    betas[:first_end] = first["betas"]
    rotation[:first_end] = first["rotation_c0"]
    wrist[:first_end] = first["wrist_c0"]

    covered_end = first_end
    for window in windows[1:]:
        start, end = int(window["start"]), int(window["end"])
        if start > covered_end:
            raise ValueError(
                f"Gap between fused coverage [0,{covered_end}) and window [{start},{end})"
            )
        if end <= covered_end:
            raise ValueError(
                f"Window [{start},{end}) does not extend current coverage [0,{covered_end})"
            )

        overlap_end = min(covered_end, end)
        overlap_count = overlap_end - start
        if overlap_count > 0:
            # Inclusive endpoints preserve the previous result at overlap entry and
            # reach the new window at overlap exit, matching the original two-window
            # diagnostic while allowing any number of ordered windows.
            weight_new = torch.linspace(0.0, 1.0, overlap_count, dtype=torch.float32)
            local_slice = slice(0, overlap_count)
            weight_fields = weight_new[:, None, None]
            pose[start:overlap_end] = (
                pose[start:overlap_end] * (1.0 - weight_fields)
                + window["pose"][local_slice] * weight_fields
            )
            betas[start:overlap_end] = (
                betas[start:overlap_end] * (1.0 - weight_fields)
                + window["betas"][local_slice] * weight_fields
            )
            wrist[start:overlap_end] = (
                wrist[start:overlap_end] * (1.0 - weight_fields)
                + window["wrist_c0"][local_slice] * weight_fields
            )
            rotation[start:overlap_end] = geodesic_lerp(
                rotation[start:overlap_end],
                window["rotation_c0"][local_slice],
                weight_new[:, None],
            )

        extension_start = max(covered_end, start)
        local_extension_start = extension_start - start
        pose[extension_start:end] = window["pose"][local_extension_start:]
        betas[extension_start:end] = window["betas"][local_extension_start:]
        rotation[extension_start:end] = window["rotation_c0"][local_extension_start:]
        wrist[extension_start:end] = window["wrist_c0"][local_extension_start:]
        covered_end = end

    return trajectory_to_prediction_fields(
        pose=pose,
        betas=betas,
        rotation=rotation,
        wrist=wrist,
        endecoder=endecoder,
    )


def fuse_two_windows(
    first: dict[str, torch.Tensor | int],
    second: dict[str, torch.Tensor | int],
    source_length: int,
    endecoder: MANOEnDecoder,
) -> dict[str, torch.Tensor]:
    """Backward-compatible wrapper for the original two-window API."""
    return fuse_windows([first, second], source_length, endecoder)


def c0_orientations_to_camera(
    global_orient_c0: torch.Tensor,
    full_extrinsics: torch.Tensor,
) -> torch.Tensor:
    """Transform source-C0 rotations into every raw camera coordinate frame."""
    transform_ct_from_c0 = full_extrinsics @ torch.linalg.inv(full_extrinsics[:1])
    rotation_ct_from_c0 = transform_ct_from_c0[:, :3, :3].float()
    rotation_c = torch.einsum(
        "fij,fhjk->fhik",
        rotation_ct_from_c0,
        axis_angle_to_matrix(global_orient_c0.float()),
    )
    return matrix_to_axis_angle(rotation_c).to(global_orient_c0)


def main() -> None:
    args = parse_args()
    if not args.window_data_dir:
        raise ValueError("At least one --window-data-dir is required")
    if args.keep_prefix is not None and args.keep_prefix <= 0:
        raise ValueError("--keep-prefix must be positive")
    full_sample, full_prediction = load_cache(args.full_data_dir)
    source_length = int(full_sample["length"])
    full_extrinsics = full_sample["T_w2c_raw"].float()
    if full_extrinsics.shape[0] != source_length:
        raise ValueError("Full sample extrinsics do not match source length")

    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).eval()
    windows = []
    relaxed_anchor_windows = []
    for data_dir in args.window_data_dir:
        sample, prediction = load_cache(data_dir)
        try:
            window = window_in_source_c0(
                sample,
                prediction,
                full_extrinsics,
                endecoder,
                anchor_source=args.anchor_source,
            )
        except RuntimeError as exc:
            if (
                args.anchor_source != "pred"
                or "No valid predicted camera anchor" not in str(exc)
            ):
                raise
            window = window_in_source_c0(
                relax_anchor_observation_masks(sample),
                prediction,
                full_extrinsics,
                endecoder,
                anchor_source=args.anchor_source,
            )
            relaxed_anchor_windows.append(
                {
                    "start": int(window["start"]),
                    "end": int(window["end"]),
                    "reason": str(exc),
                }
            )
        windows.append(window)
    windows.sort(key=lambda item: int(item["start"]))
    commitments = None
    if args.keep_prefix is None:
        fused = fuse_windows(windows, source_length, endecoder)
    else:
        fused, commitments = stitch_window_prefixes(
            windows,
            source_length,
            args.keep_prefix,
            endecoder,
        )

    output_prediction = copy.deepcopy(full_prediction)
    decode = output_prediction["decode_dict"]
    for key in (
        "hand_pose",
        "betas",
        "global_orient_c0",
        "delta_global_orient_prev",
        "transl_c0",
    ):
        decode[key] = fused[key]
    # The predicted-anchor renderer gets its direct orientation anchor from this
    # field.  Keeping it consistent with the fused C0 trajectory makes the
    # delta rollout reconstruct the fused absolute rotation exactly.
    decode["global_orient_c"] = c0_orientations_to_camera(
        fused["global_orient_c0"],
        full_extrinsics,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(full_sample, args.out_dir / "sample.pt")
    torch.save(output_prediction, args.out_dir / "predict_output.pt")
    info_src = args.full_data_dir / "input_sample.info.json"
    if info_src.is_file():
        shutil.copy2(info_src, args.out_dir / info_src.name)
    manifest = {
        "kind": "fused-sliding-c0-prediction-cache",
        "full_data_dir": str(args.full_data_dir.resolve()),
        "window_data_dirs": [str(path.resolve()) for path in args.window_data_dir],
        "source_length": source_length,
        "windows": [
            {"start": int(item["start"]), "end": int(item["end"])} for item in windows
        ],
        "selection_mode": (
            "overlap_blend" if args.keep_prefix is None else "keep_window_prefix"
        ),
        "keep_prefix": args.keep_prefix,
        "commitments": commitments,
        "relaxed_pred_anchor_windows": relaxed_anchor_windows,
        "overlap_fusion": (
            "sequential linear physical-wrist/pose/betas + SO(3) geodesic GO"
            if args.keep_prefix is None
            else None
        ),
        "coordinate_frame": "source raw-frame-0 camera C0",
        "mano_translation": "recovered after physical-wrist transform and fusion",
        "orientation_anchor_source": args.anchor_source,
        "render_anchor_required": args.anchor_source,
    }
    (args.out_dir / "fusion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Fused cache: {args.out_dir}")


if __name__ == "__main__":
    main()
