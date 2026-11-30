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

from model.utils.rotation_conversions import (  # noqa: E402
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)
from script.eval_metrics.build_hot3d_c0_infill_no_post import (  # noqa: E402
    manifest_case_id,
    sequence_directory_name,
    sequence_tensor,
    source_paths,
)
from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    RawManoRuntime,
    load_json,
    load_pt,
)


PROTOCOL_VERSION = 2
DIRECTIONS = ("left_forward", "right_backward")
GO_FUSED = "go_bidirectional_fused"
BUILD_MODES = (*DIRECTIONS, "all_predictable", GO_FUSED)
DEFAULT_SOURCE_PREDICTION_NAME = "ours_diffusion_inpaint_all"
DEFAULT_OUTPUT_PREDICTIONS = {
    "left_forward": "ours_diffusion_inpaint_c0_abs_left_forward",
    "right_backward": "ours_diffusion_inpaint_c0_abs_right_backward",
    "all_predictable": "ours_diffusion_inpaint_c0_abs_all_predictable",
    GO_FUSED: "ours_diffusion_inpaint_c0_abs_go_bidirectional_fused",
}


def temporal_blend_weights(
    length: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Smoothly transfer trust from the left GO rollout to the right rollout."""
    if length < 1:
        raise ValueError(f"Expected a positive gap length, got {length}")
    if length == 1:
        return torch.full((1,), 0.5, device=device, dtype=dtype)
    linear = torch.linspace(0.0, 1.0, length, device=device, dtype=dtype)
    return linear.square() * (3.0 - 2.0 * linear)


def blend_global_orient_c0(
    forward: torch.Tensor,
    backward: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Geodesically blend two GO trajectories without touching pose or transl."""
    if forward.shape != backward.shape or forward.ndim != 2 or forward.shape[-1] != 3:
        raise ValueError(
            "Expected matching GO trajectories with shape (F,3), got "
            f"{tuple(forward.shape)} and {tuple(backward.shape)}"
        )
    weights = temporal_blend_weights(
        int(forward.shape[0]),
        device=forward.device,
        dtype=torch.float32,
    )
    forward_rotation = axis_angle_to_matrix(forward.float())
    backward_rotation = axis_angle_to_matrix(backward.float())
    relative = forward_rotation.transpose(-1, -2) @ backward_rotation
    relative_axis_angle = matrix_to_axis_angle(relative)
    blended_rotation = forward_rotation @ axis_angle_to_matrix(
        relative_axis_angle * weights[:, None]
    )
    return matrix_to_axis_angle(blended_rotation).to(forward), weights


def select_segment_direction(
    build_mode: str,
    segment: dict[str, Any],
) -> str | None:
    """Route one gap without fusion; unified mode deterministically prefers left."""
    if build_mode in (*DIRECTIONS, GO_FUSED):
        return build_mode
    if build_mode != "all_predictable":
        raise ValueError(f"Unsupported build mode: {build_mode!r}")
    if segment.get("left_anchor") is not None:
        return "left_forward"
    if segment.get("right_anchor") is not None:
        return "right_backward"
    return None


def compose_orientation_from_anchor(
    delta_global_orient_prev: torch.Tensor,
    *,
    anchor_global_orient_c0: torch.Tensor,
    anchor_index: int,
    start: int,
    end: int,
    side_index: int,
    direction: str,
) -> torch.Tensor:
    """Recover gap GO from one direct anchor; the opposite anchor is never read."""
    if direction not in DIRECTIONS:
        raise ValueError(f"Unsupported direction: {direction!r}")
    if delta_global_orient_prev.ndim != 3 or tuple(
        delta_global_orient_prev.shape[-2:]
    ) != (2, 3):
        raise ValueError(
            "Expected delta_global_orient_prev shape (L,2,3), got "
            f"{tuple(delta_global_orient_prev.shape)}"
        )
    sequence_length = int(delta_global_orient_prev.shape[0])
    if not (0 <= start < end <= sequence_length and side_index in (0, 1)):
        raise IndexError(
            f"Invalid gap start={start}, end={end}, side={side_index}, "
            f"length={sequence_length}"
        )
    if direction == "left_forward" and anchor_index != start - 1:
        raise IndexError(
            f"left_forward requires anchor=start-1, got anchor={anchor_index}, start={start}"
        )
    if direction == "right_backward" and anchor_index != end:
        raise IndexError(
            f"right_backward requires anchor=end, got anchor={anchor_index}, end={end}"
        )
    if not 0 <= anchor_index < sequence_length:
        raise IndexError(
            f"Anchor {anchor_index} is outside sequence length {sequence_length}"
        )

    delta_rotation = axis_angle_to_matrix(
        delta_global_orient_prev[:, side_index].float()
    )
    current_rotation = axis_angle_to_matrix(anchor_global_orient_c0.float())
    if direction == "left_forward":
        rotations = []
        for frame_index in range(anchor_index + 1, end):
            current_rotation = current_rotation @ delta_rotation[frame_index]
            rotations.append(current_rotation)
    else:
        recovered: dict[int, torch.Tensor] = {}
        for frame_index in range(anchor_index, start, -1):
            current_rotation = current_rotation @ delta_rotation[frame_index].transpose(
                -1, -2
            )
            recovered[frame_index - 1] = current_rotation
        rotations = [recovered[index] for index in range(start, end)]
    if len(rotations) != end - start:
        raise RuntimeError(
            f"Recovered {len(rotations)} rotations for a {end - start}-frame gap"
        )
    return matrix_to_axis_angle(torch.stack(rotations)).to(delta_global_orient_prev)


def camera_global_orient_to_c0(
    global_orient_c: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> torch.Tensor:
    """Convert each direct camera-space GO to fixed camera-0 coordinates."""
    if global_orient_c.ndim != 3 or tuple(global_orient_c.shape[-2:]) != (2, 3):
        raise ValueError(
            f"Expected global_orient_c (L,2,3), got {tuple(global_orient_c.shape)}"
        )
    if t_w2c_raw.ndim != 3 or tuple(t_w2c_raw.shape[-2:]) != (4, 4):
        raise ValueError(f"Expected T_w2c_raw (L,4,4), got {tuple(t_w2c_raw.shape)}")
    length = min(global_orient_c.shape[0], t_w2c_raw.shape[0])
    rotation_c0_from_ct = (
        t_w2c_raw[0, :3, :3] @ torch.linalg.inv(t_w2c_raw[:length])[:, :3, :3]
    )
    rotation_c0 = torch.einsum(
        "lij,lhjk->lhik",
        rotation_c0_from_ct,
        axis_angle_to_matrix(global_orient_c[:length].float()),
    )
    return matrix_to_axis_angle(rotation_c0).to(global_orient_c)


def offset_aware_c0_to_world(
    runtime: RawManoRuntime,
    *,
    side: str,
    global_orient_c0: torch.Tensor,
    transl_c0: torch.Tensor,
    hand_pose: torch.Tensor,
    betas: torch.Tensor,
    t_w2c0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert the checkpoint's wrist-offset-aware absolute C0 MANO roots."""
    t_c02w = torch.linalg.inv(t_w2c0.float())
    rotation_w = t_c02w[:3, :3] @ axis_angle_to_matrix(global_orient_c0.float())
    global_orient_w = matrix_to_axis_angle(rotation_w).to(global_orient_c0)
    joints_c0, _ = runtime.geometry(side, global_orient_c0, hand_pose, betas)
    joints_w, _ = runtime.geometry(side, global_orient_w, hand_pose, betas)
    wrist_c0 = joints_c0[:, 0] + transl_c0
    wrist_w = (
        torch.einsum("ij,fj->fi", t_c02w[:3, :3], wrist_c0.float()) + t_c02w[:3, 3]
    )
    transl_w = wrist_w.to(joints_w) - joints_w[:, 0]
    return global_orient_w, transl_w.to(transl_c0)


def prediction_dir(
    run: Path,
    case_id: str,
    prediction_name: str,
    *,
    dataset: str,
    split: str,
) -> Path:
    return (
        run
        / dataset
        / split
        / sequence_directory_name(case_id)
        / "predictions"
        / prediction_name
    )


def output_current(
    output_path: Path,
    metadata_path: Path,
    *,
    sources: tuple[Path, ...],
    direction: str,
    force: bool,
) -> bool:
    if force or not output_path.is_file() or not metadata_path.is_file():
        return False
    if output_path.stat().st_mtime_ns < max(
        path.stat().st_mtime_ns for path in sources
    ):
        return False
    try:
        metadata = load_json(metadata_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return (
        int(metadata.get("protocol_version", -1)) == PROTOCOL_VERSION
        and metadata.get("direction") == direction
        and metadata.get("source_sample") == str(sources[0].resolve())
        and metadata.get("source_prediction") == str(sources[1].resolve())
        and metadata.get("manifest") == str(sources[2].resolve())
    )


def build_one(
    *,
    row: dict[str, Any],
    manifest_path: Path,
    source_run: Path,
    source_prediction_name: str,
    output_run: Path,
    output_prediction_name: str,
    direction: str,
    runtime: RawManoRuntime,
    force: bool,
    dataset: str = "hot3d",
    split: str = "test",
    case_field: str = "seq",
) -> dict[str, Any]:
    if direction not in BUILD_MODES:
        raise ValueError(f"Unsupported build mode: {direction!r}")
    seq = manifest_case_id(row, case_field)
    sample_path, source_prediction_path = source_paths(
        source_run,
        seq,
        source_prediction_name,
        dataset=dataset,
        split=split,
    )
    output_dir = prediction_dir(
        output_run,
        seq,
        output_prediction_name,
        dataset=dataset,
        split=split,
    )
    output_path = output_dir / "predict_output.pt"
    metadata_path = output_dir / "c0_abs_single_anchor_meta.json"
    sources = (sample_path, source_prediction_path, manifest_path)
    if output_current(
        output_path,
        metadata_path,
        sources=sources,
        direction=direction,
        force=force,
    ):
        print(f"[reuse] {direction} seq_{seq}", flush=True)
        return load_json(metadata_path)

    sample = load_pt(sample_path)
    prediction = load_pt(source_prediction_path)
    decode = prediction.get("decode_dict")
    params_c = prediction.get("pred_mano_params_c")
    if not isinstance(decode, dict) or not isinstance(params_c, dict):
        raise KeyError(
            f"Source prediction for seq_{seq} needs decode_dict and pred_mano_params_c"
        )
    required_decode = (
        "hand_pose",
        "betas",
        "delta_global_orient_prev",
        "transl_c0",
    )
    missing = [key for key in required_decode if key not in decode]
    if missing:
        raise KeyError(
            f"Checkpoint output is not cam0_prev_go_abs_transl; missing {missing}"
        )
    if "global_orient" not in params_c:
        raise KeyError(
            "pred_mano_params_c.global_orient is required as the direct GO anchor"
        )

    hand_pose = sequence_tensor(decode["hand_pose"], 3, "hand_pose")
    betas = sequence_tensor(decode["betas"], 3, "betas")
    delta_go = sequence_tensor(
        decode["delta_global_orient_prev"], 3, "delta_global_orient_prev"
    )
    absolute_transl_c0 = sequence_tensor(decode["transl_c0"], 3, "transl_c0")
    direct_go_c = sequence_tensor(
        params_c["global_orient"], 3, "pred_mano_params_c.global_orient"
    )
    t_w2c_raw = sequence_tensor(sample["T_w2c_raw"], 3, "T_w2c_raw")
    length = min(
        int(sample["length"]),
        hand_pose.shape[0],
        betas.shape[0],
        delta_go.shape[0],
        absolute_transl_c0.shape[0],
        direct_go_c.shape[0],
        t_w2c_raw.shape[0],
    )
    hand_pose = hand_pose[:length]
    betas = betas[:length]
    delta_go = delta_go[:length]
    absolute_transl_c0 = absolute_transl_c0[:length]
    direct_go_c = direct_go_c[:length]
    t_w2c_raw = t_w2c_raw[:length]
    direct_go_c0 = camera_global_orient_to_c0(direct_go_c, t_w2c_raw)

    pred_joints_w = torch.full((length, 2, 21, 3), float("nan"))
    pred_verts_w = torch.full((length, 2, 778, 3), float("nan"))
    pred_transl_w = torch.full((length, 2, 3), float("nan"))
    output_go_c0 = torch.full((length, 2, 3), float("nan"))
    output_transl_c0 = torch.full((length, 2, 3), float("nan"))
    output_pose = torch.full((length, 2, 45), float("nan"))
    output_betas = torch.full((length, 2, 10), float("nan"))
    valid_mask = torch.zeros(length, 2, dtype=torch.bool)
    target_mask = torch.zeros(length, 2, dtype=torch.bool)
    segment_rows: list[dict[str, Any]] = []

    for raw_segment in row.get("segments", []):
        segment = dict(raw_segment)
        start = int(segment["start"])
        end = int(segment["end_exclusive"])
        side_index = int(segment["side_index"])
        segment_direction = select_segment_direction(direction, segment)
        fused_go = segment_direction == GO_FUSED
        anchor_key = (
            "left_anchor+right_anchor"
            if fused_go
            else (
                "left_anchor"
                if segment_direction == "left_forward"
                else "right_anchor" if segment_direction == "right_backward" else None
            )
        )
        anchor_value = (
            segment.get(anchor_key)
            if anchor_key is not None and not fused_go
            else None
        )
        anchor_index = int(anchor_value) if anchor_value is not None else None
        left_anchor = segment.get("left_anchor")
        right_anchor = segment.get("right_anchor")
        target_mask[start:end, side_index] = True
        status = "ok"
        reason: str | None = None
        if not (0 <= start < end <= length and side_index in (0, 1)):
            status, reason = "skipped", "invalid_gap"
        elif segment_direction is None:
            status, reason = "skipped", "no_temporal_anchor"
        elif fused_go and (left_anchor is None or right_anchor is None):
            status, reason = "skipped", "go_fusion_requires_two_anchors"
        elif not fused_go and anchor_index is None:
            status, reason = "skipped", f"missing_{anchor_key}"
        else:
            expected_anchor = start - 1 if segment_direction == "left_forward" else end
            anchors_are_valid = (
                int(left_anchor) == start - 1 and int(right_anchor) == end
                if fused_go
                else anchor_index == expected_anchor
            )
            direct_anchor_values = (
                torch.cat(
                    (
                        direct_go_c0[int(left_anchor), side_index],
                        direct_go_c0[int(right_anchor), side_index],
                    )
                )
                if fused_go
                else direct_go_c0[anchor_index, side_index]
            )
            if not anchors_are_valid:
                status, reason = "skipped", "anchor_is_not_immediate_gap_boundary"
            elif not torch.isfinite(direct_anchor_values).all():
                status, reason = "skipped", "nonfinite_direct_go_anchor"
            else:
                delta_start = (
                    start if segment_direction in ("left_forward", GO_FUSED) else start + 1
                )
                delta_end = end + 1 if fused_go else (
                    end if segment_direction == "left_forward" else end + 1
                )
                values = torch.cat(
                    (
                        delta_go[delta_start:delta_end, side_index].flatten(),
                        absolute_transl_c0[start:end, side_index].flatten(),
                        hand_pose[start:end, side_index].flatten(),
                        betas[start:end, side_index].flatten(),
                    )
                )
                if not torch.isfinite(values).all():
                    status, reason = "skipped", "nonfinite_predicted_gap_features"

        if status == "ok":
            assert segment_direction is not None
            if fused_go:
                assert left_anchor is not None and right_anchor is not None
                forward_go = compose_orientation_from_anchor(
                    delta_go,
                    anchor_global_orient_c0=direct_go_c0[int(left_anchor), side_index],
                    anchor_index=int(left_anchor),
                    start=start,
                    end=end,
                    side_index=side_index,
                    direction="left_forward",
                )
                backward_go = compose_orientation_from_anchor(
                    delta_go,
                    anchor_global_orient_c0=direct_go_c0[int(right_anchor), side_index],
                    anchor_index=int(right_anchor),
                    start=start,
                    end=end,
                    side_index=side_index,
                    direction="right_backward",
                )
                go_c0, blend_weights = blend_global_orient_c0(
                    forward_go, backward_go
                )
            else:
                assert anchor_index is not None
                go_c0 = compose_orientation_from_anchor(
                    delta_go,
                    anchor_global_orient_c0=direct_go_c0[anchor_index, side_index],
                    anchor_index=anchor_index,
                    start=start,
                    end=end,
                    side_index=side_index,
                    direction=segment_direction,
                )
                blend_weights = None
            transl_c0 = absolute_transl_c0[start:end, side_index]
            pose = hand_pose[start:end, side_index]
            shape = betas[start:end, side_index]
            side = ("left", "right")[side_index]
            go_w, transl_w = offset_aware_c0_to_world(
                runtime,
                side=side,
                global_orient_c0=go_c0,
                transl_c0=transl_c0,
                hand_pose=pose,
                betas=shape,
                t_w2c0=t_w2c_raw[0],
            )
            joints_w, verts_w = runtime.geometry(side, go_w, pose, shape)
            joints_w = joints_w + transl_w[:, None]
            verts_w = verts_w + transl_w[:, None]
            pred_joints_w[start:end, side_index] = joints_w
            pred_verts_w[start:end, side_index] = verts_w
            pred_transl_w[start:end, side_index] = transl_w
            output_go_c0[start:end, side_index] = go_c0
            output_transl_c0[start:end, side_index] = transl_c0
            output_pose[start:end, side_index] = pose
            output_betas[start:end, side_index] = shape
            valid_mask[start:end, side_index] = True

        segment.update(
            {
                "build_mode": direction,
                "direction_used": segment_direction,
                "anchor_key_used": anchor_key,
                "anchor_index_used": anchor_index,
                "left_anchor_index_used": (
                    int(left_anchor)
                    if fused_go and left_anchor is not None
                    else None
                ),
                "right_anchor_index_used": (
                    int(right_anchor)
                    if fused_go and right_anchor is not None
                    else None
                ),
                "opposite_anchor_used": fused_go,
                "go_blend_weight_first": (
                    float(blend_weights[0]) if blend_weights is not None else None
                ),
                "go_blend_weight_last": (
                    float(blend_weights[-1]) if blend_weights is not None else None
                ),
                "translation_mode": "absolute_transl_c0_per_frame",
                "status": status,
                "reason": reason,
            }
        )
        segment_rows.append(segment)

    payload = {
        "pred_joints_w": pred_joints_w,
        "pred_verts_w": pred_verts_w,
        "pred_transl_w": pred_transl_w,
        "prediction_valid_mask": valid_mask,
        "prediction_target_mask": target_mask,
        "pred_mano_params_c0_missing_only": {
            "hand_pose": output_pose,
            "betas": output_betas,
            "global_orient": output_go_c0,
            "transl": output_transl_c0,
        },
        "protocol": {
            "name": (
                "hot3d_abs_translation_bidirectional_go_fusion"
                if direction == GO_FUSED
                else "hot3d_independent_abs_translation_single_go_anchor"
            ),
            "version": PROTOCOL_VERSION,
            "direction": direction,
            "orientation": (
                "delta_global_orient_prev composed forward from only the direct left GO anchor"
                if direction == "left_forward"
                else (
                    "left-forward and right-backward GO integrations fused geodesically; pose and absolute transl_c0 unchanged"
                    if direction == GO_FUSED
                    else (
                    "prefer direct left GO anchor and forward composition; use direct right GO anchor backward only for leading gaps"
                    if direction == "all_predictable"
                    else "delta_global_orient_prev inverted backward from only the direct right GO anchor"
                    )
                )
            ),
            "translation": "decode_dict.transl_c0 copied independently for every target frame",
            "translation_anchor": None,
            "translation_integration": False,
            "opposite_go_anchor": direction == GO_FUSED,
            "two_sided_policy": (
                "left_forward" if direction == "all_predictable" else direction
            ),
            "fusion": direction == GO_FUSED,
            "endpoint_correction": direction == GO_FUSED,
            "shape_policy": "per-frame predicted betas",
        },
        "segments": segment_rows,
        "source_prediction_path": str(source_prediction_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
    }
    minimal_sample = {
        "length": length,
        "meta": sample.get("meta", {}),
        "source_sample_path": str(sample_path.resolve()),
        "c0_infill_rollout_mask": valid_mask,
        "c0_infill_missing_mask": target_mask,
    }
    metadata = {
        "seq": seq,
        "protocol_version": PROTOCOL_VERSION,
        "direction": direction,
        "source_sample": str(sample_path.resolve()),
        "source_prediction": str(source_prediction_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "output_prediction": str(output_path.resolve()),
        "selected_hand_frames": int(target_mask.sum().item()),
        "emitted_hand_frames": int(valid_mask.sum().item()),
        "segments": len(segment_rows),
        "emitted_segments": sum(item["status"] == "ok" for item in segment_rows),
        "skipped_segments": [item for item in segment_rows if item["status"] != "ok"],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    torch.save(minimal_sample, output_dir / "sample.pt")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"[write] {direction} seq_{seq} emitted={metadata['emitted_hand_frames']}/"
        f"{metadata['selected_hand_frames']}",
        flush=True,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build one HOT3D C0 prediction: left-forward, right-backward, or "
            "all-predictable deterministic single-anchor GO, with direct absolute "
            "transl_c0 and no fusion."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--direction", choices=BUILD_MODES, required=True)
    parser.add_argument("--dataset", default="hot3d")
    parser.add_argument("--split", default="test")
    parser.add_argument("--case-field", default="seq")
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument(
        "--source-prediction-name", default=DEFAULT_SOURCE_PREDICTION_NAME
    )
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--output-prediction-name")
    parser.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-summary", action="store_true")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")
    output_prediction_name = (
        args.output_prediction_name or DEFAULT_OUTPUT_PREDICTIONS[args.direction]
    )

    manifest = load_json(args.manifest)
    rows = list(manifest["sequences"])
    if args.seq:
        requested = {str(value).removeprefix("seq_") for value in args.seq}
        available = {manifest_case_id(row, args.case_field) for row in rows}
        unknown = sorted(requested - available)
        if unknown:
            raise KeyError(f"Sequences are absent from manifest: {unknown}")
        rows = [
            row for row in rows if manifest_case_id(row, args.case_field) in requested
        ]
    if args.limit is not None:
        rows = rows[: args.limit]
    rows = [
        row
        for index, row in enumerate(rows)
        if index % args.shard_count == args.shard_index
    ]
    if not rows:
        raise ValueError("No manifest sequences selected")

    runtime = RawManoRuntime(args.mano_assets_root)
    results = [
        build_one(
            row=row,
            manifest_path=args.manifest,
            source_run=args.source_run,
            source_prediction_name=args.source_prediction_name,
            output_run=args.output_run,
            output_prediction_name=output_prediction_name,
            direction=args.direction,
            runtime=runtime,
            force=args.force,
            dataset=args.dataset,
            split=args.split,
            case_field=args.case_field,
        )
        for row in rows
    ]
    summary = {
        "protocol": (
            "hot3d_abs_translation_bidirectional_go_fusion"
            if args.direction == GO_FUSED
            else "hot3d_independent_abs_translation_single_go_anchor"
        ),
        "protocol_version": PROTOCOL_VERSION,
        "direction": args.direction,
        "fusion": args.direction == GO_FUSED,
        "manifest": str(args.manifest.resolve()),
        "source_run": str(args.source_run.resolve()),
        "output_run": str(args.output_run.resolve()),
        "prediction_name": output_prediction_name,
        "sequence_count": len(results),
        "selected_hand_frames": sum(
            int(row["selected_hand_frames"]) for row in results
        ),
        "emitted_hand_frames": sum(int(row["emitted_hand_frames"]) for row in results),
        "segments": sum(int(row["segments"]) for row in results),
        "emitted_segments": sum(int(row["emitted_segments"]) for row in results),
    }
    if not args.no_summary:
        summary_path = args.output_run / f"c0_abs_{args.direction}_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
