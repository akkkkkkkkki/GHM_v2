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
    ABS_GO_ABS_TRANSL_REPRESENTATION,
    LEGACY_C0_VEL_REPRESENTATION,
    PREV_GO_ABS_TRANSL_REPRESENTATION,
    PREV_LOCAL_REPRESENTATION,
    camera_mano_params_to_world,
    c0_mano_params_to_world,
    rebase_delta_orient_from_right_no_post,
    manifest_case_id,
    resolve_motion_representation,
    reverse_integrate_transl_vel_no_post,
    rollout_prev_go_abs_transl_from_right_no_post,
    rollout_prev_local_from_right_no_post,
    sequence_directory_name,
    sequence_tensor,
    source_paths,
    world_mano_params_to_c0,
)
from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    RawManoRuntime,
    load_json,
    load_pt,
)


PROTOCOL_VERSION = 3
DEFAULT_SOURCE_PREDICTION_NAME = "ours_diffusion_inpaint_all"
DEFAULT_NO_POST_PREDICTION_NAME = "ours_diffusion_inpaint_c0_no_post"
DEFAULT_OUTPUT_PREDICTION_NAME = "ours_diffusion_inpaint_c0_bidirectional"


def resolve_run_paths(
    *,
    run_root: Path | None,
    source_run: Path | None,
    no_post_run: Path | None,
    output_run: Path | None,
) -> tuple[Path, Path, Path]:
    """Resolve the standard experiment layout while allowing explicit overrides."""
    if run_root is not None:
        source_run = source_run or run_root / "diffusion_inpaint_source/run"
        no_post_run = no_post_run or run_root / "c0_missing_only/run"
        output_run = output_run or run_root / "c0_bidirectional_anchored/run"
    missing = [
        name
        for name, value in (
            ("--source-run", source_run),
            ("--no-post-run", no_post_run),
            ("--output-run", output_run),
        )
        if value is None
    ]
    if missing:
        raise ValueError(
            "Pass --run-root for the standard layout, or provide " + ", ".join(missing)
        )
    assert source_run is not None
    assert no_post_run is not None
    assert output_run is not None
    return source_run, no_post_run, output_run


def temporal_blend_weights(
    length: int,
    *,
    curve: str = "smoothstep",
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Blend from the left rollout to the right rollout across a missing gap."""
    if length < 1:
        raise ValueError(f"Expected a positive gap length, got {length}")
    if length == 1:
        return torch.full((1,), 0.5, device=device, dtype=dtype)
    weights = torch.linspace(0.0, 1.0, length, device=device, dtype=dtype)
    if curve == "linear":
        return weights
    if curve == "smoothstep":
        return weights.square() * (3.0 - 2.0 * weights)
    raise ValueError(f"Unsupported blend curve: {curve!r}")


def blend_c0_trajectories(
    forward_global_orient_c0: torch.Tensor,
    forward_transl_c0: torch.Tensor,
    backward_global_orient_c0: torch.Tensor,
    backward_transl_c0: torch.Tensor,
    *,
    curve: str = "smoothstep",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse two C0 root trajectories with translation lerp and SO(3) geodesics."""
    expected_shape = forward_global_orient_c0.shape
    tensors = (
        forward_transl_c0,
        backward_global_orient_c0,
        backward_transl_c0,
    )
    if any(tensor.shape != expected_shape for tensor in tensors):
        raise ValueError(
            "Expected matching trajectory shapes, got "
            f"{expected_shape} and {[tuple(tensor.shape) for tensor in tensors]}"
        )
    if forward_global_orient_c0.ndim != 2 or expected_shape[-1] != 3:
        raise ValueError(f"Expected trajectory shape (F,3), got {expected_shape}")

    weights = temporal_blend_weights(
        expected_shape[0],
        curve=curve,
        device=forward_global_orient_c0.device,
        dtype=torch.float32,
    )
    forward_rotation = axis_angle_to_matrix(forward_global_orient_c0.float())
    backward_rotation = axis_angle_to_matrix(backward_global_orient_c0.float())
    relative_rotation = forward_rotation.transpose(-1, -2) @ backward_rotation
    relative_axis_angle = matrix_to_axis_angle(relative_rotation)
    interpolated_rotation = forward_rotation @ axis_angle_to_matrix(
        relative_axis_angle * weights[:, None]
    )
    blended_global_orient = matrix_to_axis_angle(interpolated_rotation).to(
        forward_global_orient_c0
    )
    blended_translation = (
        (1.0 - weights[:, None]) * forward_transl_c0.float()
        + weights[:, None] * backward_transl_c0.float()
    ).to(forward_transl_c0)
    return blended_global_orient, blended_translation, weights


def rollout_from_right_no_post(
    representation: str,
    orientation_motion: torch.Tensor,
    translation_motion: torch.Tensor,
    anchor_index: int,
    start: int,
    end: int,
    side_index: int,
    anchor_global_orient_c0: torch.Tensor,
    anchor_transl_c0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the right-anchored trajectory for either supported C0 encoding."""
    if representation == PREV_LOCAL_REPRESENTATION:
        return rollout_prev_local_from_right_no_post(
            orientation_motion,
            translation_motion,
            anchor_index,
            start,
            end,
            side_index,
            anchor_global_orient_c0,
            anchor_transl_c0,
        )
    if representation == LEGACY_C0_VEL_REPRESENTATION:
        return (
            rebase_delta_orient_from_right_no_post(
                orientation_motion,
                anchor_index,
                start,
                end,
                side_index,
                anchor_global_orient_c0,
            ),
            reverse_integrate_transl_vel_no_post(
                translation_motion,
                anchor_index,
                start,
                end,
                side_index,
                anchor_transl_c0,
            ),
        )
    if representation == PREV_GO_ABS_TRANSL_REPRESENTATION:
        return rollout_prev_go_abs_transl_from_right_no_post(
            orientation_motion,
            translation_motion,
            anchor_index,
            start,
            end,
            side_index,
            anchor_global_orient_c0,
        )
    if representation == ABS_GO_ABS_TRANSL_REPRESENTATION:
        return (
            orientation_motion[start:end, side_index].clone(),
            translation_motion[start:end, side_index].clone(),
        )
    raise ValueError(f"Unsupported C0 motion representation: {representation}")


def one_sided_extrapolation_mode(
    left_anchor: object,
    right_anchor: object,
) -> tuple[str, str] | None:
    if left_anchor is not None and right_anchor is None:
        return "forward_extrapolation_from_left", "left"
    if left_anchor is None and right_anchor is not None:
        return "backward_extrapolation_from_right", "right"
    return None


def prediction_dir(
    run: Path,
    case_id: str,
    prediction_name: str,
    *,
    dataset: str = "hot3d",
    split: str = "test",
) -> Path:
    return (
        run
        / dataset
        / split
        / sequence_directory_name(case_id)
        / "predictions"
        / prediction_name
    )


def rotation_distance_deg(first: torch.Tensor, second: torch.Tensor) -> float:
    first_rotation = axis_angle_to_matrix(first.float())
    second_rotation = axis_angle_to_matrix(second.float())
    relative = first_rotation.transpose(-1, -2) @ second_rotation
    cosine = ((torch.trace(relative) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cosine)).item())


def visible_anchor_wrist_world(
    runtime: RawManoRuntime,
    side: str,
    frame: int,
    side_index: int,
    visible_global_orient_w: torch.Tensor,
    visible_transl_w: torch.Tensor,
    hand_pose: torch.Tensor,
    betas: torch.Tensor,
) -> torch.Tensor:
    joints, _ = runtime.geometry(
        side,
        visible_global_orient_w[frame : frame + 1, side_index],
        hand_pose[frame : frame + 1, side_index],
        betas[frame : frame + 1, side_index],
    )
    return joints[0, 0] + visible_transl_w[frame, side_index]


def build_one(
    *,
    seq: str,
    source_run: Path,
    source_prediction_name: str,
    no_post_run: Path,
    no_post_prediction_name: str,
    output_run: Path,
    output_prediction_name: str,
    runtime: RawManoRuntime,
    blend_curve: str,
    force: bool,
    dataset: str = "hot3d",
    split: str = "test",
) -> dict[str, Any]:
    sample_path, source_prediction_path = source_paths(
        source_run,
        seq,
        source_prediction_name,
        dataset=dataset,
        split=split,
    )
    no_post_dir = prediction_dir(
        no_post_run,
        seq,
        no_post_prediction_name,
        dataset=dataset,
        split=split,
    )
    no_post_prediction_path = no_post_dir / "predict_output.pt"
    no_post_sample_path = no_post_dir / "sample.pt"
    if not no_post_prediction_path.is_file():
        raise FileNotFoundError(no_post_prediction_path)
    if not no_post_sample_path.is_file():
        raise FileNotFoundError(no_post_sample_path)

    output_dir = prediction_dir(
        output_run,
        seq,
        output_prediction_name,
        dataset=dataset,
        split=split,
    )
    output_path = output_dir / "predict_output.pt"
    metadata_path = output_dir / "c0_infill_bidirectional_meta.json"
    sources = (sample_path, source_prediction_path, no_post_prediction_path)
    if not force and output_path.is_file() and metadata_path.is_file():
        metadata = load_json(metadata_path)
        source_match = (
            metadata.get("source_sample") == str(sample_path.resolve())
            and metadata.get("source_prediction")
            == str(source_prediction_path.resolve())
            and metadata.get("no_post_prediction")
            == str(no_post_prediction_path.resolve())
        )
        source_mtime = max(path.stat().st_mtime_ns for path in sources)
        if (
            int(metadata.get("protocol_version", -1)) == PROTOCOL_VERSION
            and metadata.get("blend_curve") == blend_curve
            and source_match
            and output_path.stat().st_mtime_ns >= source_mtime
        ):
            print(f"[reuse] seq_{seq}", flush=True)
            return metadata

    sample = load_pt(sample_path)
    source_prediction = load_pt(source_prediction_path)
    no_post_prediction = load_pt(no_post_prediction_path)
    no_post_sample = load_pt(no_post_sample_path)

    decode = source_prediction.get("decode_dict")
    params_c_raw = source_prediction.get("pred_mano_params_c")
    if not isinstance(decode, dict) or not isinstance(params_c_raw, dict):
        raise KeyError(
            f"Source prediction for seq_{seq} needs decode_dict and pred_mano_params_c"
        )
    representation, orientation_key, translation_key = resolve_motion_representation(
        decode
    )
    hand_pose = sequence_tensor(decode["hand_pose"], 3, "hand_pose")
    betas = sequence_tensor(decode["betas"], 3, "betas")
    orientation_motion = sequence_tensor(decode[orientation_key], 3, orientation_key)
    translation_motion = sequence_tensor(decode[translation_key], 3, translation_key)
    global_orient_c = sequence_tensor(
        params_c_raw["global_orient"], 3, "pred_mano_params_c.global_orient"
    )
    transl_c = sequence_tensor(params_c_raw["transl"], 3, "pred_mano_params_c.transl")
    t_w2c_raw = sequence_tensor(sample["T_w2c_raw"], 3, "T_w2c_raw")

    no_post_params = no_post_prediction.get("pred_mano_params_c0_missing_only")
    if not isinstance(no_post_params, dict):
        raise KeyError(
            f"No-post prediction for seq_{seq} lacks pred_mano_params_c0_missing_only"
        )
    forward_global_orient_c0 = sequence_tensor(
        no_post_params["global_orient"], 3, "no_post.global_orient"
    )
    forward_transl_c0 = sequence_tensor(no_post_params["transl"], 3, "no_post.transl")
    pred_joints_w = sequence_tensor(
        no_post_prediction["pred_joints_w"], 4, "no_post.pred_joints_w"
    ).clone()
    pred_verts_w = sequence_tensor(
        no_post_prediction["pred_verts_w"], 4, "no_post.pred_verts_w"
    ).clone()
    pred_transl_w = sequence_tensor(
        no_post_prediction["pred_transl_w"], 3, "no_post.pred_transl_w"
    ).clone()
    output_global_orient_c0 = forward_global_orient_c0.clone()
    output_transl_c0 = forward_transl_c0.clone()

    length = min(
        int(sample["length"]),
        hand_pose.shape[0],
        betas.shape[0],
        orientation_motion.shape[0],
        translation_motion.shape[0],
        global_orient_c.shape[0],
        transl_c.shape[0],
        t_w2c_raw.shape[0],
        pred_joints_w.shape[0],
        pred_verts_w.shape[0],
        pred_transl_w.shape[0],
        output_global_orient_c0.shape[0],
        output_transl_c0.shape[0],
    )
    hand_pose = hand_pose[:length]
    betas = betas[:length]
    orientation_motion = orientation_motion[:length]
    translation_motion = translation_motion[:length]
    global_orient_c = global_orient_c[:length]
    transl_c = transl_c[:length]
    t_w2c_raw = t_w2c_raw[:length]
    pred_joints_w = pred_joints_w[:length]
    pred_verts_w = pred_verts_w[:length]
    pred_transl_w = pred_transl_w[:length]
    output_global_orient_c0 = output_global_orient_c0[:length]
    output_transl_c0 = output_transl_c0[:length]

    visible_global_orient_w, visible_transl_w = camera_mano_params_to_world(
        runtime,
        global_orient_c,
        transl_c,
        hand_pose,
        betas,
        t_w2c_raw,
    )
    visible_global_orient_c0, visible_transl_c0 = world_mano_params_to_c0(
        visible_global_orient_w,
        visible_transl_w,
        t_w2c_raw[0],
    )

    original_pred_joints_w = pred_joints_w.clone()
    segment_rows: list[dict[str, Any]] = []
    blended_segments = 0
    one_sided_extrapolated_segments = 0
    for raw_segment in no_post_prediction.get("segments", []):
        segment = dict(raw_segment)
        start = int(segment["start"])
        end = int(segment["end_exclusive"])
        side_index = int(segment["side_index"])
        left_anchor = segment.get("left_anchor")
        right_anchor = segment.get("right_anchor")
        status = str(segment.get("status", "ok"))
        segment["blend_curve"] = blend_curve
        segment["blend_status"] = "not_applicable"
        if status != "ok":
            segment["blend_status"] = "source_segment_not_emitted"
            segment_rows.append(segment)
            continue
        if left_anchor is None or right_anchor is None:
            extrapolation = one_sided_extrapolation_mode(left_anchor, right_anchor)
            if extrapolation is None:
                segment["blend_status"] = "one_sided_no_anchor"
            else:
                blend_status, anchor_mode = extrapolation
                segment["blend_status"] = blend_status
                segment["blend_anchor_mode"] = anchor_mode
                one_sided_extrapolated_segments += 1
            segment_rows.append(segment)
            continue

        left_anchor = int(left_anchor)
        right_anchor = int(right_anchor)
        if not (
            0 <= left_anchor < start < end <= right_anchor < length
            and side_index in (0, 1)
        ):
            segment["blend_status"] = "invalid_two_anchor_segment"
            segment_rows.append(segment)
            continue
        forward_go = forward_global_orient_c0[start:end, side_index]
        forward_transl = forward_transl_c0[start:end, side_index]
        source_values = torch.cat(
            (
                forward_go.flatten(),
                forward_transl.flatten(),
                orientation_motion[start + 1 : right_anchor + 1, side_index].flatten(),
                translation_motion[start + 1 : right_anchor + 1, side_index].flatten(),
                visible_global_orient_c0[right_anchor, side_index],
                visible_transl_c0[right_anchor, side_index],
            )
        )
        if not torch.isfinite(source_values).all():
            segment["blend_status"] = "nonfinite_two_anchor_features"
            segment_rows.append(segment)
            continue

        backward_go, backward_transl = rollout_from_right_no_post(
            representation,
            orientation_motion,
            translation_motion,
            right_anchor,
            start,
            end,
            side_index,
            visible_global_orient_c0[right_anchor, side_index],
            visible_transl_c0[right_anchor, side_index],
        )
        blended_go, blended_transl, weights = blend_c0_trajectories(
            forward_go,
            forward_transl,
            backward_go,
            backward_transl,
            curve=blend_curve,
        )

        side = ("left", "right")[side_index]
        blended_go_w, blended_transl_w = c0_mano_params_to_world(
            blended_go[:, None], blended_transl[:, None], t_w2c_raw[0]
        )
        joints_w, verts_w = runtime.geometry(
            side,
            blended_go_w[:, 0],
            hand_pose[start:end, side_index],
            betas[start:end, side_index],
        )
        joints_w = joints_w + blended_transl_w[:, 0, None]
        verts_w = verts_w + blended_transl_w[:, 0, None]
        pred_joints_w[start:end, side_index] = joints_w
        pred_verts_w[start:end, side_index] = verts_w
        pred_transl_w[start:end, side_index] = blended_transl_w[:, 0]
        output_global_orient_c0[start:end, side_index] = blended_go
        output_transl_c0[start:end, side_index] = blended_transl

        right_anchor_wrist = visible_anchor_wrist_world(
            runtime,
            side,
            right_anchor,
            side_index,
            visible_global_orient_w,
            visible_transl_w,
            hand_pose,
            betas,
        )
        boundary_before_mm = float(
            torch.linalg.norm(
                right_anchor_wrist - original_pred_joints_w[end - 1, side_index, 0]
            ).item()
            * 1000.0
        )
        boundary_after_mm = float(
            torch.linalg.norm(
                right_anchor_wrist - pred_joints_w[end - 1, side_index, 0]
            ).item()
            * 1000.0
        )
        segment.update(
            {
                "blend_status": "bidirectional",
                "blend_anchor_mode": "both",
                "bidirectional_right_anchor_used": True,
                "blend_weight_first": float(weights[0].item()),
                "blend_weight_last": float(weights[-1].item()),
                "right_boundary_wrist_step_before_mm": boundary_before_mm,
                "right_boundary_wrist_step_after_mm": boundary_after_mm,
                "right_boundary_root_rotation_step_before_deg": rotation_distance_deg(
                    forward_go[-1],
                    visible_global_orient_c0[right_anchor, side_index],
                ),
                "right_boundary_root_rotation_step_after_deg": rotation_distance_deg(
                    blended_go[-1],
                    visible_global_orient_c0[right_anchor, side_index],
                ),
            }
        )
        blended_segments += 1
        segment_rows.append(segment)

    output_params = {
        key: sequence_tensor(value, 3, f"no_post.{key}")[:length].clone()
        for key, value in no_post_params.items()
        if key in ("hand_pose", "betas")
    }
    output_params["global_orient"] = output_global_orient_c0
    output_params["transl"] = output_transl_c0
    payload = dict(no_post_prediction)
    payload.update(
        {
            "pred_joints_w": pred_joints_w,
            "pred_verts_w": pred_verts_w,
            "pred_transl_w": pred_transl_w,
            "pred_mano_params_c0_missing_only": output_params,
            "protocol": {
                "name": "regression_c0_bidirectional_two_anchor_blending",
                "version": PROTOCOL_VERSION,
                "source_protocol": no_post_prediction.get("protocol"),
                "motion_representation": representation,
                "orientation_field": orientation_key,
                "translation_field": translation_key,
                "blend_curve": blend_curve,
                "translation_blending": "linear interpolation between forward and backward C0 trajectories",
                "orientation_blending": "SO(3) geodesic interpolation between forward and backward C0 trajectories",
                "two_anchor_policy": "first missing frame is forward-only; last missing frame is backward-only",
                "one_sided_policy": (
                    "retain the source no-post rollout: leading gaps are "
                    "integrated backward from the right anchor; trailing gaps "
                    "are integrated forward from the left anchor"
                ),
                "right_endpoint_correction": True,
                "shape_policy": "per-frame diffusion betas inherited from source no-post rollout",
            },
            "segments": segment_rows,
            "source_no_post_prediction_path": str(no_post_prediction_path.resolve()),
        }
    )
    boundary_before = [
        float(row["right_boundary_wrist_step_before_mm"])
        for row in segment_rows
        if row.get("blend_status") == "bidirectional"
    ]
    boundary_after = [
        float(row["right_boundary_wrist_step_after_mm"])
        for row in segment_rows
        if row.get("blend_status") == "bidirectional"
    ]
    rotation_before = [
        float(row["right_boundary_root_rotation_step_before_deg"])
        for row in segment_rows
        if row.get("blend_status") == "bidirectional"
    ]
    rotation_after = [
        float(row["right_boundary_root_rotation_step_after_deg"])
        for row in segment_rows
        if row.get("blend_status") == "bidirectional"
    ]
    metadata = {
        "seq": seq,
        "protocol_version": PROTOCOL_VERSION,
        "motion_representation": representation,
        "blend_curve": blend_curve,
        "source_sample": str(sample_path.resolve()),
        "source_prediction": str(source_prediction_path.resolve()),
        "no_post_prediction": str(no_post_prediction_path.resolve()),
        "output_prediction": str(output_path.resolve()),
        "segments": len(segment_rows),
        "bidirectional_segments": blended_segments,
        "one_sided_extrapolated_segments": one_sided_extrapolated_segments,
        "segment_details": segment_rows,
        "mean_right_boundary_wrist_step_before_mm": (
            sum(boundary_before) / len(boundary_before) if boundary_before else None
        ),
        "mean_right_boundary_wrist_step_after_mm": (
            sum(boundary_after) / len(boundary_after) if boundary_after else None
        ),
        "mean_right_boundary_root_rotation_step_before_deg": (
            sum(rotation_before) / len(rotation_before) if rotation_before else None
        ),
        "mean_right_boundary_root_rotation_step_after_deg": (
            sum(rotation_after) / len(rotation_after) if rotation_after else None
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    torch.save(no_post_sample, output_dir / "sample.pt")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[write] seq_{seq} bidirectional={blended_segments} "
        f"one_sided={one_sided_extrapolated_segments}/{len(segment_rows)} "
        f"boundary_mm={metadata['mean_right_boundary_wrist_step_before_mm']}->"
        f"{metadata['mean_right_boundary_wrist_step_after_mm']}",
        flush=True,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Blend HOT3D C0 infill trajectories rolled from the visible left "
            "and right anchors. Supports cam0_prev_local_delta and legacy "
            "cam0_rel_c0_vel; existing no-post outputs are preserved for "
            "one-sided gaps."
        )
    )
    parser.add_argument("--dataset", default="hot3d")
    parser.add_argument("--split", default="test")
    parser.add_argument("--case-field", default="seq")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--run-root",
        type=Path,
        help=(
            "Experiment root containing diffusion_inpaint_source and "
            "c0_missing_only; derives all three run paths."
        ),
    )
    parser.add_argument("--source-run", type=Path)
    parser.add_argument(
        "--source-prediction-name", default=DEFAULT_SOURCE_PREDICTION_NAME
    )
    parser.add_argument("--no-post-run", type=Path)
    parser.add_argument(
        "--no-post-prediction-name", default=DEFAULT_NO_POST_PREDICTION_NAME
    )
    parser.add_argument("--output-run", type=Path)
    parser.add_argument(
        "--output-prediction-name", default=DEFAULT_OUTPUT_PREDICTION_NAME
    )
    parser.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument(
        "--blend-curve", choices=("linear", "smoothstep"), default="smoothstep"
    )
    parser.add_argument(
        "--seq",
        nargs="+",
        help="Optional sequence ids; omit to process every sequence in the manifest.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Do not overwrite the run-level summary for a subset build.",
    )
    args = parser.parse_args()

    try:
        args.source_run, args.no_post_run, args.output_run = resolve_run_paths(
            run_root=args.run_root,
            source_run=args.source_run,
            no_post_run=args.no_post_run,
            output_run=args.output_run,
        )
    except ValueError as error:
        parser.error(str(error))

    manifest = load_json(args.manifest)
    available_in_order = [
        manifest_case_id(row, args.case_field) for row in manifest["sequences"]
    ]
    available = set(available_in_order)
    seqs = (
        [
            (
                str(value).removeprefix("seq_")
                if args.case_field == "seq"
                else str(value)
            )
            for value in args.seq
        ]
        if args.seq
        else available_in_order
    )
    missing = sorted(set(seqs) - available)
    if missing:
        raise KeyError(f"Sequences are absent from manifest: {missing}")

    runtime = RawManoRuntime(args.mano_assets_root)
    results = [
        build_one(
            seq=seq,
            source_run=args.source_run,
            source_prediction_name=args.source_prediction_name,
            no_post_run=args.no_post_run,
            no_post_prediction_name=args.no_post_prediction_name,
            output_run=args.output_run,
            output_prediction_name=args.output_prediction_name,
            runtime=runtime,
            blend_curve=args.blend_curve,
            force=args.force,
            dataset=args.dataset,
            split=args.split,
        )
        for seq in seqs
    ]
    summary = {
        "protocol": "regression_c0_bidirectional_two_anchor_blending",
        "protocol_version": PROTOCOL_VERSION,
        "manifest": str(args.manifest.resolve()),
        "dataset": args.dataset,
        "split": args.split,
        "case_field": args.case_field,
        "source_run": str(args.source_run.resolve()),
        "no_post_run": str(args.no_post_run.resolve()),
        "output_run": str(args.output_run.resolve()),
        "output_prediction_name": args.output_prediction_name,
        "blend_curve": args.blend_curve,
        "sequence_count": len(results),
        "bidirectional_segments": sum(
            int(row["bidirectional_segments"]) for row in results
        ),
    }
    if not args.no_summary:
        summary_path = args.output_run / "c0_infill_bidirectional_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
