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

from model.mano_endecoder import (  # noqa: E402
    MANOEnDecoder,
    rollout_delta_global_orient_prev_rotmat,
)
from model.utils.rotation_conversions import (  # noqa: E402
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)
from script.eval_metrics.cam_metrics import (  # noqa: E402
    MANO21_JOINT_DEFINITION,
    MANO21_TIP_JOINT_IDS,
    MANO21_TIP_VERTEX_IDS,
    canonicalize_mano21_joints,
    compute_cam_joint_metrics,
    resolve_eval_fps,
)
from script.eval_metrics.model_metrics import (  # noqa: E402
    PSEUDO_WORLD_ALIGNMENT_SCHEMA,
    PSEUDO_WORLD_COORDINATE_FRAME,
    load_mano_params,
    load_pt,
    masked_mean_l2_mm,
    masked_pa_mpjpe_mm,
    masked_world_mpjpe_metrics_mm,
    maybe_squeeze_batch,
    pseudo_world_metric_metadata,
    root_relative,
    root_relative_points,
    to_tensor,
    valid_hand_mask,
)


METRIC_KEYS = (
    "mpvpe_abs_mm",
    "mpvpe_root_relative_mm",
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    "cam_rte_percent",
    "cam_accel_error_mps2",
    "pa_joint_auc_0_50",
    "rollout_transl_l2_mm",
    "rollout_global_orient_geodesic_deg",
    "direct_transl_l2_mm",
    "direct_global_orient_geodesic_deg",
)
C0_ROLLOUT_SCHEMA_VERSION = 8

POSE_PARAMETER_METRIC_KEYS = (
    "transl_l2_mm",
    "global_orient_geodesic_deg",
)


def seq_sort_key(path: Path) -> tuple[int, str]:
    value = path.name.removeprefix("seq_")
    return (int(value), value) if value.isdigit() else (10**12, value)


def find_seq_dirs(
    eval_root: Path,
    seqs: list[str] | None,
    prediction_name: str,
    require_prediction: bool,
) -> tuple[list[Path], list[Path]]:
    if seqs:
        candidates = [eval_root / f"seq_{str(seq).removeprefix('seq_')}" for seq in seqs]
        missing_dirs = [path for path in candidates if not path.is_dir()]
        if missing_dirs:
            raise FileNotFoundError(f"Missing sequence directories: {missing_dirs}")
    else:
        candidates = sorted(eval_root.glob("seq_*"), key=seq_sort_key)
        if not candidates:
            raise FileNotFoundError(f"No seq_* directories under {eval_root}")

    def cache_is_complete(seq_dir: Path) -> bool:
        data_dir = seq_dir / ".work" / prediction_name
        if not (data_dir / "sample.pt").is_file():
            return False
        return not require_prediction or (data_dir / "predict_output.pt").is_file()

    result = [path for path in candidates if cache_is_complete(path)]
    skipped = [path for path in candidates if path not in result]
    if seqs and skipped:
        required = ["sample.pt"]
        if require_prediction:
            required.append("predict_output.pt")
        raise FileNotFoundError(
            f"Explicitly selected sequences are missing {prediction_name} cache files "
            f"{required}: {skipped}"
        )
    if not result:
        raise FileNotFoundError(
            f"No complete .work/{prediction_name} caches under {eval_root}"
        )
    return result, skipped


def batch_extrinsics(value: Any, device: torch.device) -> torch.Tensor:
    tensor = to_tensor(value).to(device)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4 or tensor.shape[-2:] != (4, 4):
        raise ValueError(f"Expected T_w2c_raw shape (L,4,4) or (B,L,4,4), got {tuple(tensor.shape)}")
    return tensor


def camera_points_to_c0(points_c: torch.Tensor, t_w2c_raw: torch.Tensor) -> torch.Tensor:
    """Transform moving-camera points into the fixed first-camera frame."""
    if points_c.ndim != 5 or points_c.shape[-1] != 3:
        raise ValueError(f"Expected points shape (B,L,H,N,3), got {tuple(points_c.shape)}")
    if t_w2c_raw.ndim != 4 or t_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(f"Expected extrinsics shape (B,L,4,4), got {tuple(t_w2c_raw.shape)}")
    t_c0_from_ct = t_w2c_raw[:, :1] @ torch.linalg.inv(t_w2c_raw)
    rotation = t_c0_from_ct[:, :, :3, :3].to(points_c)
    translation = t_c0_from_ct[:, :, :3, 3].to(points_c)
    return (
        torch.einsum("blij,blhkj->blhki", rotation, points_c)
        + translation[:, :, None, None]
    )


def c0_points_to_camera(points_c0: torch.Tensor, t_w2c_raw: torch.Tensor) -> torch.Tensor:
    """Transform fixed-first-camera points into each moving raw-camera frame."""
    if points_c0.ndim != 5 or points_c0.shape[-1] != 3:
        raise ValueError(f"Expected points shape (B,L,H,N,3), got {tuple(points_c0.shape)}")
    if t_w2c_raw.ndim != 4 or t_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(f"Expected extrinsics shape (B,L,4,4), got {tuple(t_w2c_raw.shape)}")
    t_ct_from_c0 = t_w2c_raw @ torch.linalg.inv(t_w2c_raw[:, :1])
    rotation = t_ct_from_c0[:, :, :3, :3].to(points_c0)
    translation = t_ct_from_c0[:, :, :3, 3].to(points_c0)
    return (
        torch.einsum("blij,blhkj->blhki", rotation, points_c0)
        + translation[:, :, None, None]
    )


def world_points_to_camera(
    points_w: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> torch.Tensor:
    """Transform physical world points into each moving raw camera."""
    if points_w.ndim != 5 or points_w.shape[-1] != 3:
        raise ValueError(f"Expected points shape (B,L,H,N,3), got {tuple(points_w.shape)}")
    if t_w2c_raw.ndim != 4 or t_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(f"Expected extrinsics shape (B,L,4,4), got {tuple(t_w2c_raw.shape)}")
    rotation = t_w2c_raw[:, :, :3, :3].to(points_w)
    translation = t_w2c_raw[:, :, :3, 3].to(points_w)
    return (
        torch.einsum("blij,blhkj->blhki", rotation, points_w)
        + translation[:, :, None, None]
    )


def world_mano_params_to_affine_c0(
    global_orient_w: torch.Tensor,
    transl_w: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode world MANO root parameters in the model's affine-c0 convention."""
    if global_orient_w.shape != transl_w.shape or global_orient_w.ndim != 4:
        raise ValueError(
            "Expected matching world root fields with shape (B,L,H,3), got "
            f"{tuple(global_orient_w.shape)} and {tuple(transl_w.shape)}"
        )
    rotation_w2c0 = t_w2c_raw[:, 0, :3, :3].to(global_orient_w)
    translation_w2c0 = t_w2c_raw[:, 0, :3, 3].to(transl_w)
    rotation_c0 = torch.einsum(
        "bij,blhjk->blhik",
        rotation_w2c0,
        axis_angle_to_matrix(global_orient_w.float()),
    )
    transl_c0 = (
        torch.einsum("bij,blhj->blhi", rotation_w2c0.to(transl_w), transl_w)
        + translation_w2c0[:, None, None]
    )
    return matrix_to_axis_angle(rotation_c0).to(global_orient_w), transl_c0


def affine_c0_mano_params_to_world(
    global_orient_c0: torch.Tensor,
    transl_c0: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert the model's affine-c0 MANO root encoding back to world parameters."""
    if global_orient_c0.shape != transl_c0.shape or global_orient_c0.ndim != 4:
        raise ValueError(
            "Expected matching affine-c0 root fields with shape (B,L,H,3), got "
            f"{tuple(global_orient_c0.shape)} and {tuple(transl_c0.shape)}"
        )
    rotation_w2c0 = t_w2c_raw[:, 0, :3, :3].to(global_orient_c0)
    translation_w2c0 = t_w2c_raw[:, 0, :3, 3].to(transl_c0)
    rotation_c02w = rotation_w2c0.transpose(-1, -2)
    rotation_w = torch.einsum(
        "bij,blhjk->blhik",
        rotation_c02w,
        axis_angle_to_matrix(global_orient_c0.float()),
    )
    transl_w = torch.einsum(
        "bij,blhj->blhi",
        rotation_c02w.to(transl_c0),
        transl_c0 - translation_w2c0[:, None, None],
    )
    return matrix_to_axis_angle(rotation_w).to(global_orient_c0), transl_w


def camera_mano_params_to_world(
    endecoder: MANOEnDecoder,
    params_c: dict[str, torch.Tensor],
    t_w2c_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover world MANO roots by transforming the decoded physical wrist."""
    required = ("hand_pose", "betas", "global_orient", "transl")
    missing = [key for key in required if key not in params_c]
    if missing:
        raise KeyError(f"Camera MANO parameters are missing {missing}")
    global_orient_c = params_c["global_orient"]
    transl_c = params_c["transl"]
    if global_orient_c.shape != transl_c.shape or global_orient_c.ndim != 4:
        raise ValueError(
            "Expected matching camera root fields with shape (B,L,H,3), got "
            f"{tuple(global_orient_c.shape)} and {tuple(transl_c.shape)}"
        )
    if params_c["hand_pose"].shape[:3] != transl_c.shape[:3] or params_c[
        "betas"
    ].shape[:3] != transl_c.shape[:3]:
        raise ValueError("Camera MANO pose, shape, and root fields must share (B,L,H)")

    rotation_w2c = t_w2c_raw[:, :, :3, :3].to(global_orient_c)
    translation_w2c = t_w2c_raw[:, :, :3, 3].to(transl_c)
    rotation_c2w = rotation_w2c.transpose(-1, -2)
    rotation_w = torch.einsum(
        "blij,blhjk->blhik",
        rotation_c2w,
        axis_angle_to_matrix(global_orient_c.float()),
    )
    global_orient_w = matrix_to_axis_angle(rotation_w).to(global_orient_c)
    zero_transl = torch.zeros_like(transl_c)
    with torch.no_grad():
        root_c = endecoder.mano_forward(
            hand_pose=params_c["hand_pose"],
            betas=params_c["betas"],
            global_orient=global_orient_c,
            transl=zero_transl,
        )["joints"][..., 0, :]
        root_w = endecoder.mano_forward(
            hand_pose=params_c["hand_pose"],
            betas=params_c["betas"],
            global_orient=global_orient_w,
            transl=zero_transl,
        )["joints"][..., 0, :]
    wrist_c = root_c + transl_c
    wrist_w = torch.einsum(
        "blij,blhj->blhi",
        rotation_c2w.to(wrist_c),
        wrist_c - translation_w2c[:, :, None].to(wrist_c),
    )
    return global_orient_w, (wrist_w - root_w).to(transl_c)


def camera_pose_to_c0(
    endecoder: MANOEnDecoder,
    params_c: dict[str, torch.Tensor],
    t_w2c_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert camera MANO roots to affine c0 without treating transl as a point."""
    global_orient_w, transl_w = camera_mano_params_to_world(
        endecoder,
        params_c,
        t_w2c_raw,
    )
    return world_mano_params_to_affine_c0(
        global_orient_w,
        transl_w,
        t_w2c_raw,
    )


def world_mano_params_to_offset_aware_c0(
    endecoder: MANOEnDecoder,
    params_w: dict[str, torch.Tensor],
    t_w2c_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the exact absolute-c0 target used by the current encoder."""
    return endecoder.get_offset_aware_mano_params_c0(
        {
            "pose": params_w["hand_pose"],
            "shape": params_w["betas"],
            "global_orient": params_w["global_orient"],
            "transl": params_w["transl"],
        },
        t_w2c_raw,
        ref_tensor=params_w["global_orient"],
    )


def recover_global_orient_c0_from_delta(
    delta_global_orient_c0: torch.Tensor,
    first_camera_global_orient: torch.Tensor,
) -> torch.Tensor:
    """Recover absolute c0 orientation from a supplied frame-0 anchor."""
    r_delta = axis_angle_to_matrix(delta_global_orient_c0)
    r_anchor = axis_angle_to_matrix(first_camera_global_orient)
    r_c0 = torch.einsum("bhij,blhjk->blhik", r_anchor, r_delta)
    return matrix_to_axis_angle(r_c0)


def recover_global_orient_c0_from_prev(
    delta_global_orient_prev: torch.Tensor,
    first_camera_global_orient: torch.Tensor,
) -> torch.Tensor:
    """Recover absolute c0 orientation from adjacent previous-root deltas."""
    r_c0 = rollout_delta_global_orient_prev_rotmat(
        delta_global_orient_prev,
        first_camera_global_orient,
    )
    return matrix_to_axis_angle(r_c0).to(delta_global_orient_prev)


def rotation_geodesic_deg(
    pred_global_orient: torch.Tensor,
    gt_global_orient: torch.Tensor,
) -> torch.Tensor:
    """SO(3) geodesic distance in degrees for axis-angle rotations."""
    pred_r = axis_angle_to_matrix(pred_global_orient.float())
    gt_r = axis_angle_to_matrix(gt_global_orient.float())
    relative_r = pred_r @ gt_r.transpose(-1, -2)
    cosine = ((relative_r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(
        -1.0,
        1.0,
    )
    return torch.rad2deg(torch.acos(cosine))


def pose_parameter_errors(
    pred_transl: torch.Tensor,
    gt_transl: torch.Tensor,
    pred_global_orient: torch.Tensor,
    gt_global_orient: torch.Tensor,
    hand_mask: torch.Tensor,
) -> dict[str, float | int | None]:
    """Translation and root-orientation errors on a shared (L,H) mask."""
    if pred_transl.shape != gt_transl.shape or pred_transl.shape[-1] != 3:
        raise ValueError(
            f"Translation shapes must match and end in 3: {tuple(pred_transl.shape)} "
            f"vs {tuple(gt_transl.shape)}"
        )
    if pred_global_orient.shape != gt_global_orient.shape or pred_global_orient.shape[-1] != 3:
        raise ValueError(
            "Orientation shapes must match and end in 3: "
            f"{tuple(pred_global_orient.shape)} vs {tuple(gt_global_orient.shape)}"
        )
    if hand_mask.shape != pred_transl.shape[:-1]:
        raise ValueError(
            f"Mask shape {tuple(hand_mask.shape)} does not match pose shape "
            f"{tuple(pred_transl.shape[:-1])}"
        )

    valid = hand_mask.bool()
    count = int(valid.sum().item())
    if not count:
        return {
            "transl_l2_mm": None,
            "global_orient_geodesic_deg": None,
            "valid_hand_frames": 0,
        }
    transl_error_mm = torch.linalg.norm(pred_transl - gt_transl, dim=-1) * 1000.0
    orient_error_deg = rotation_geodesic_deg(pred_global_orient, gt_global_orient)
    return {
        "transl_l2_mm": float(transl_error_mm[valid].mean()),
        "global_orient_geodesic_deg": float(orient_error_deg[valid].mean()),
        "valid_hand_frames": count,
    }


def compare_pose_parameter_errors(
    direct: dict[str, float | int | None] | None,
    rollout: dict[str, float | int | None],
) -> dict[str, dict[str, float | None]]:
    """Report how much rollout changes each error relative to direct reconstruction."""
    delta: dict[str, float | None] = {}
    ratio: dict[str, float | None] = {}
    for key in POSE_PARAMETER_METRIC_KEYS:
        direct_value = direct.get(key) if direct is not None else None
        rollout_value = rollout.get(key)
        if direct_value is None or rollout_value is None:
            delta[key] = None
            ratio[key] = None
            continue
        direct_float = float(direct_value)
        rollout_float = float(rollout_value)
        delta[key] = rollout_float - direct_float
        ratio[key] = rollout_float / direct_float if direct_float > 0.0 else None
    return {"rollout_minus_direct": delta, "rollout_over_direct": ratio}


def weighted_pose_parameter_average(
    blocks: list[dict[str, float | int | None]],
) -> dict[str, float | int | None]:
    valid_blocks = [
        block
        for block in blocks
        if int(block.get("valid_hand_frames", 0) or 0) > 0
    ]
    count = sum(int(block["valid_hand_frames"]) for block in valid_blocks)
    result: dict[str, float | int | None] = {"valid_hand_frames": count}
    for key in POSE_PARAMETER_METRIC_KEYS:
        pairs = [
            (block.get(key), int(block["valid_hand_frames"]))
            for block in valid_blocks
            if block.get(key) is not None
        ]
        denominator = sum(weight for _, weight in pairs)
        result[key] = (
            sum(float(value) * weight for value, weight in pairs) / denominator
            if denominator
            else None
        )
    return result


def camera_anchored_gt_c0_pose(
    endecoder: MANOEnDecoder,
    params_c: dict[str, torch.Tensor],
    params_w: dict[str, torch.Tensor],
    t_w2c_raw: torch.Tensor,
    camera_pose_c0: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build world-derived c0 motion, anchored to the camera annotation at frame 0.

    The c0 motion fields encode an affine transform of the world MANO translation
    parameter. Camera MANO translations therefore have to be converted through
    the decoded wrist before they can provide the frame-0 affine-c0 anchor.
    """
    if camera_pose_c0 is None:
        camera_pose_c0 = camera_pose_to_c0(endecoder, params_c, t_w2c_raw)
    camera_global_orient_c0, camera_transl_c0 = camera_pose_c0
    raw_global_orient_c0, raw_transl_c0 = endecoder.get_mano_params_c0(
        params_w,
        t_w2c_raw,
        ref_tensor=params_c["global_orient"],
    )
    transl_vel_c0 = endecoder.get_transl_vel_c0(raw_transl_c0)
    transl_c0 = endecoder.rollout_transl_vel_c0(
        transl_vel_c0,
        camera_transl_c0[:, 0],
    )
    raw_rotation_c0 = axis_angle_to_matrix(raw_global_orient_c0)
    delta_global_orient_c0 = matrix_to_axis_angle(
        raw_rotation_c0[:, :1].transpose(-1, -2) @ raw_rotation_c0
    )
    global_orient_c0 = recover_global_orient_c0_from_delta(
        delta_global_orient_c0,
        camera_global_orient_c0[:, 0],
    )
    return global_orient_c0, transl_c0, raw_global_orient_c0, raw_transl_c0


def gt_rollout_features(
    endecoder: MANOEnDecoder,
    params_c: dict[str, torch.Tensor],
    params_w: dict[str, torch.Tensor],
    t_w2c_raw: torch.Tensor,
    camera_pose_c0: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    global_orient_c0, _, _, raw_transl_c0 = camera_anchored_gt_c0_pose(
        endecoder,
        params_c,
        params_w,
        t_w2c_raw,
        camera_pose_c0,
    )
    return (
        {
            "hand_pose": params_c["hand_pose"],
            "betas": params_c["betas"],
            "global_orient_c0": global_orient_c0,
            "transl_vel_c0": endecoder.get_transl_vel_c0(raw_transl_c0),
        },
        {
            "orientation": (
                "GT affine-c0 relative orientation from mano_params_w + T_w2c_raw, "
                "anchored to wrist-corrected mano_params_c frame 0"
            ),
            "translation_velocity": (
                "GT affine-c0 MANO-translation velocity from mano_params_w + T_w2c_raw, "
                "anchored to wrist-corrected mano_params_c frame 0"
            ),
        },
    )


def prediction_rollout_features(
    prediction: dict[str, Any],
    params_c: dict[str, torch.Tensor],
    device: torch.device,
    anchor_source: str,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    decode = prediction.get("decode_dict")
    if not isinstance(decode, dict):
        raise KeyError("Prediction has no decode_dict")

    required = ("hand_pose", "betas")
    missing = [key for key in required if key not in decode]
    if missing:
        raise KeyError(f"Prediction decode_dict is missing {missing}")
    if "transl_c0" in decode:
        translation_key = "transl_c0"
    elif "transl_delta_prev_local" in decode:
        translation_key = "transl_delta_prev_local"
    elif "transl_vel_c0" in decode:
        translation_key = "transl_vel_c0"
    elif "local_transl_vel" in decode:
        raise KeyError(
            "This cache uses legacy local_transl_vel, but this evaluator requires a c0 rollout"
        )
    else:
        raise KeyError(
            "Prediction needs transl_c0, transl_delta_prev_local, or legacy transl_vel_c0"
        )

    hand_pose = to_tensor(decode["hand_pose"]).to(device)
    betas = to_tensor(decode["betas"]).to(device)
    translation_feature = to_tensor(decode[translation_key]).to(device)
    if hand_pose.ndim == 3:
        hand_pose = hand_pose.unsqueeze(0)
    if betas.ndim == 3:
        betas = betas.unsqueeze(0)
    if translation_feature.ndim == 3:
        translation_feature = translation_feature.unsqueeze(0)

    if "delta_global_orient_prev" in decode:
        delta = to_tensor(decode["delta_global_orient_prev"]).to(device)
        if delta.ndim == 3:
            delta = delta.unsqueeze(0)
        if anchor_source == "pred":
            if "global_orient_c" not in decode:
                raise KeyError(
                    "Predicted previous-root orientation requires "
                    "decode_dict.global_orient_c as its frame-0 anchor"
                )
            anchor = to_tensor(decode["global_orient_c"]).to(device)
            if anchor.ndim == 3:
                anchor = anchor.unsqueeze(0)
            anchor = anchor[:, 0]
            orientation_source = (
                "prediction delta_global_orient_prev + prediction "
                "global_orient_c frame-0 anchor"
            )
        else:
            anchor = params_c["global_orient"][:, 0]
            orientation_source = (
                "prediction delta_global_orient_prev + GT first-frame orientation anchor"
            )
        global_orient_c0 = recover_global_orient_c0_from_prev(delta, anchor)
    elif anchor_source == "pred" and "delta_global_orient_c0" in decode:
        if "global_orient_c" not in decode:
            raise KeyError(
                "Fully predicted relative-c0 orientation requires "
                "decode_dict.global_orient_c as its frame-0 anchor"
            )
        delta = to_tensor(decode["delta_global_orient_c0"]).to(device)
        global_orient_c = to_tensor(decode["global_orient_c"]).to(device)
        if delta.ndim == 3:
            delta = delta.unsqueeze(0)
        if global_orient_c.ndim == 3:
            global_orient_c = global_orient_c.unsqueeze(0)
        global_orient_c0 = recover_global_orient_c0_from_delta(
            delta,
            global_orient_c[:, 0],
        )
        orientation_source = (
            "prediction delta_global_orient_c0 + prediction global_orient_c frame-0 anchor"
        )
    elif anchor_source == "pred" and "global_orient_c0" in decode:
        global_orient_c0 = to_tensor(decode["global_orient_c0"]).to(device)
        if global_orient_c0.ndim == 3:
            global_orient_c0 = global_orient_c0.unsqueeze(0)
        orientation_source = "prediction.decode_dict.global_orient_c0 (absolute prediction)"
    elif anchor_source == "pred":
        raise KeyError(
            "Fully predicted c0 orientation requires global_orient_c0, "
            "delta_global_orient_prev, or delta_global_orient_c0"
        )
    elif "delta_global_orient_c0" in decode:
        if "global_orient_c0" in decode:
            global_orient_c0 = to_tensor(decode["global_orient_c0"]).to(device)
            if global_orient_c0.ndim == 3:
                global_orient_c0 = global_orient_c0.unsqueeze(0)
        else:
            delta = to_tensor(decode["delta_global_orient_c0"]).to(device)
            if delta.ndim == 3:
                delta = delta.unsqueeze(0)
            global_orient_c0 = recover_global_orient_c0_from_delta(
                delta,
                params_c["global_orient"][:, 0],
            )
        orientation_source = "prediction delta_global_orient_c0 + GT first-frame orientation anchor"
    elif "global_orient_c0" in decode:
        global_orient_c0 = to_tensor(decode["global_orient_c0"]).to(device)
        if global_orient_c0.ndim == 3:
            global_orient_c0 = global_orient_c0.unsqueeze(0)
        orientation_source = "prediction.decode_dict.global_orient_c0 (absolute prediction)"
    else:
        raise KeyError(
            "Prediction needs global_orient_c0, delta_global_orient_prev, "
            "or delta_global_orient_c0"
        )

    features = {
        "hand_pose": hand_pose,
        "betas": betas,
        "global_orient_c0": global_orient_c0,
        translation_key: translation_feature,
    }
    return (
        features,
        {
            "orientation": orientation_source,
            "translation_velocity": f"prediction.decode_dict.{translation_key}",
        },
    )


def predicted_camera_pose_to_c0(
    endecoder: MANOEnDecoder,
    prediction: dict[str, Any],
    device: torch.device,
    t_w2c_raw: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Load direct camera MANO predictions and convert them to affine c0."""
    params = prediction.get("pred_mano_params_c")
    if not isinstance(params, dict):
        raise KeyError(
            "--anchor-source pred requires prediction.pred_mano_params_c"
        )
    params_c = load_mano_params(params, device)
    global_orient_c0, transl_c0 = camera_pose_to_c0(
        endecoder,
        params_c,
        t_w2c_raw,
    )
    return params_c, global_orient_c0, transl_c0


def rollout_c0_geometry(
    endecoder: MANOEnDecoder,
    features: dict[str, torch.Tensor],
    first_translation_c0: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Roll out affine-c0 roots, invert them to world, then decode MANO in world."""
    if "transl_c0" in features:
        transl_c0 = features["transl_c0"]
    elif "transl_delta_prev_local" in features:
        transl_c0 = endecoder.rollout_transl_delta_prev_local(
            features["transl_delta_prev_local"],
            features["global_orient_c0"],
            first_translation_c0,
        )
    else:
        transl_c0 = endecoder.rollout_transl_vel_c0(
            features["transl_vel_c0"],
            first_translation_c0,
        )
    if "transl_c0" in features:
        fixed_c0_extrinsics = t_w2c_raw[:, :1].expand(
            -1, transl_c0.shape[1], -1, -1
        )
        global_orient_w, transl_w = camera_mano_params_to_world(
            endecoder,
            {
                "hand_pose": features["hand_pose"],
                "betas": features["betas"],
                "global_orient": features["global_orient_c0"],
                "transl": transl_c0,
            },
            fixed_c0_extrinsics,
        )
    else:
        global_orient_w, transl_w = affine_c0_mano_params_to_world(
            features["global_orient_c0"],
            transl_c0,
            t_w2c_raw,
        )
    with torch.no_grad():
        geometry_w = endecoder.mano_forward(
            hand_pose=features["hand_pose"],
            betas=features["betas"],
            global_orient=global_orient_w,
            transl=transl_w,
        )
    geometry_w["global_orient_c0"] = features["global_orient_c0"]
    geometry_w["transl_c0"] = transl_c0
    geometry_w["global_orient_w"] = global_orient_w
    geometry_w["transl_w"] = transl_w
    return geometry_w


def metric_bundle(
    pred_joints: torch.Tensor,
    gt_joints: torch.Tensor,
    pred_verts: torch.Tensor,
    gt_verts: torch.Tensor,
    hand_mask: torch.Tensor,
    fps: float,
) -> dict[str, Any]:
    return {
        "mpvpe_abs_mm": masked_mean_l2_mm(pred_verts, gt_verts, hand_mask),
        "mpvpe_root_relative_mm": masked_mean_l2_mm(
            root_relative_points(pred_verts, pred_joints[:, :, 0]),
            root_relative_points(gt_verts, gt_joints[:, :, 0]),
            hand_mask,
        ),
        "mpjpe_abs_mm": masked_mean_l2_mm(pred_joints, gt_joints, hand_mask),
        "mpjpe_root_relative_mm": masked_mean_l2_mm(
            root_relative(pred_joints),
            root_relative(gt_joints),
            hand_mask,
        ),
        "pa_mpjpe_mm": masked_pa_mpjpe_mm(pred_joints, gt_joints, hand_mask),
        **compute_cam_joint_metrics(pred_joints, gt_joints, hand_mask, fps),
    }


def evaluate_native_c0_w_wa(
    data_dir: Path,
    dataset: str | None,
    device: torch.device,
    endecoder: MANOEnDecoder,
    bbox_protocol: str,
) -> dict[str, Any]:
    """Evaluate only W/WA from the model's native c0 prediction route.

    Prediction geometry is built from the cached c0 head fields.  Time-varying
    GT extrinsics are used only to express GT camera annotations in c0; they do
    not construct the predicted trajectory.  This lightweight path is intended
    for fixed-split world-grounded comparisons such as HOT3D common70.
    """

    sample_path = data_dir / "sample.pt"
    prediction_path = data_dir / "predict_output.pt"
    sample = load_pt(sample_path)
    prediction = load_pt(prediction_path)
    if not isinstance(sample.get("mano_params_c"), dict):
        raise KeyError(f"Native c0 W/WA requires camera MANO GT: {sample_path}")
    if "T_w2c_raw" not in sample:
        raise KeyError(f"Native c0 W/WA requires T_w2c_raw: {sample_path}")

    params_c = load_mano_params(sample["mano_params_c"], device)
    t_w2c_raw = batch_extrinsics(sample["T_w2c_raw"], device)
    features, feature_sources = prediction_rollout_features(
        prediction,
        params_c,
        device,
        "pred",
    )

    if "transl_c0" in features:
        # The current absolute-c0 representation is offset-aware MANO in c0, so
        # it can be decoded directly without any GT camera transform.
        transl_c0 = features["transl_c0"]
        with torch.no_grad():
            pred_geom_c0 = endecoder.mano_forward(
                hand_pose=features["hand_pose"],
                betas=features["betas"],
                global_orient=features["global_orient_c0"],
                transl=transl_c0,
            )
        prediction_geometry_route = "direct_offset_aware_mano_decode_in_c0"
    else:
        # Legacy delta/velocity representations need their predicted frame-0
        # camera anchor. Only the fixed frame-0 gauge enters prediction; the GT
        # temporal camera trajectory is not used to create predicted motion.
        _, _, direct_transl_c0 = predicted_camera_pose_to_c0(
            endecoder,
            prediction,
            device,
            t_w2c_raw,
        )
        pred_geom_w = rollout_c0_geometry(
            endecoder,
            features,
            direct_transl_c0[:, 0],
            t_w2c_raw,
        )
        pred_length = pred_geom_w["joints"].shape[1]
        fixed_w2c0 = t_w2c_raw[:, :1].expand(-1, pred_length, -1, -1)
        pred_geom_c0 = {
            key: world_points_to_camera(value[:, :pred_length], fixed_w2c0)
            for key, value in pred_geom_w.items()
            if key in {"joints", "verts"}
        }
        prediction_geometry_route = "predicted_anchor_c0_rollout_then_fixed_c0_gauge"

    with torch.no_grad():
        gt_geom_c = endecoder.mano_forward(**params_c)
    bbx_all = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)
    length = min(
        int(sample.get("length", pred_geom_c0["joints"].shape[1])),
        pred_geom_c0["joints"].shape[1],
        gt_geom_c["joints"].shape[1],
        t_w2c_raw.shape[1],
        bbx_all.shape[0],
    )
    pred_joints_c0 = pred_geom_c0["joints"][0, :length].detach().cpu()
    pred_verts_c0 = pred_geom_c0["verts"][0, :length].detach().cpu()
    gt_joints_c = gt_geom_c["joints"][0, :length].detach().cpu()
    gt_verts_c = gt_geom_c["verts"][0, :length].detach().cpu()
    gt_joints_c0 = camera_points_to_c0(
        gt_joints_c.unsqueeze(0).to(device),
        t_w2c_raw[:, :length],
    )[0].detach().cpu()
    gt_verts_c0 = camera_points_to_c0(
        gt_verts_c.unsqueeze(0).to(device),
        t_w2c_raw[:, :length],
    )[0].detach().cpu()
    pred_joints_c0 = canonicalize_mano21_joints(pred_joints_c0, pred_verts_c0)
    gt_joints_c0 = canonicalize_mano21_joints(gt_joints_c0, gt_verts_c0)
    hand_mask = valid_hand_mask(sample, bbx_all[:length], length)

    metrics = masked_world_mpjpe_metrics_mm(
        pred_joints_c0,
        gt_joints_c0,
        hand_mask,
    )
    per_hand = {}
    for hand_name, hand_idx in (("left", 0), ("right", 1)):
        one_hand_mask = torch.zeros_like(hand_mask)
        one_hand_mask[:, hand_idx] = hand_mask[:, hand_idx]
        per_hand[hand_name] = {
            "valid_hand_frames": int(one_hand_mask.sum().item()),
            **masked_world_mpjpe_metrics_mm(
                pred_joints_c0,
                gt_joints_c0,
                one_hand_mask,
            ),
        }

    return {
        "sample": str(sample_path),
        "prediction": str(prediction_path),
        "source": "prediction.decode_dict native c0 head",
        "coordinate_frame": "fixed_first_raw_camera_c0",
        "prediction_geometry_route": prediction_geometry_route,
        "prediction_uses_time_varying_gt_extrinsics": False,
        "gt_target_extrinsics": "sample.T_w2c_raw",
        "bbox_protocol": bbox_protocol,
        "feature_sources": feature_sources,
        "orientation_anchor": feature_sources["orientation"],
        "translation_anchor_source": "pred",
        "require_valid_first_frame": False,
        "valid_hand_frames": int(hand_mask.sum().item()),
        **metrics,
        "per_hand": per_hand,
    }


def evaluate_one(
    data_dir: Path,
    source: str,
    anchor_source: str,
    dataset: str | None,
    fps: float | None,
    device: torch.device,
    endecoder: MANOEnDecoder,
    bbox_protocol: str = "gt_reference",
    require_valid_first_frame: bool = True,
) -> dict[str, Any]:
    sample_path = data_dir / "sample.pt"
    prediction_path = data_dir / "predict_output.pt"
    sample = load_pt(sample_path)
    if not isinstance(sample.get("mano_params_c"), dict) or not isinstance(
        sample.get("mano_params_w"), dict
    ):
        raise KeyError(f"c0 rollout requires MANO camera/world GT: {sample_path}")
    if "T_w2c_raw" not in sample:
        raise KeyError(f"c0 rollout requires T_w2c_raw: {sample_path}")

    params_c = load_mano_params(sample["mano_params_c"], device)
    params_w = load_mano_params(sample["mano_params_w"], device)
    t_w2c_raw = batch_extrinsics(sample["T_w2c_raw"], device)
    prediction = (
        load_pt(prediction_path)
        if source == "prediction" or anchor_source == "pred"
        else None
    )

    camera_gt_global_orient_c0, camera_gt_transl_c0 = camera_pose_to_c0(
        endecoder,
        params_c,
        t_w2c_raw,
    )
    camera_gt_pose_c0 = (camera_gt_global_orient_c0, camera_gt_transl_c0)

    direct_params_c = None
    direct_global_orient_c0 = None
    direct_transl_c0 = None
    if prediction is not None and isinstance(
        prediction.get("pred_mano_params_c"),
        dict,
    ):
        (
            direct_params_c,
            direct_global_orient_c0,
            direct_transl_c0,
        ) = predicted_camera_pose_to_c0(
            endecoder,
            prediction,
            device,
            t_w2c_raw,
        )

    if source == "gt":
        features, feature_sources = gt_rollout_features(
            endecoder,
            params_c,
            params_w,
            t_w2c_raw,
            camera_gt_pose_c0,
        )
    else:
        if prediction is None:
            raise RuntimeError("Prediction payload was not loaded")
        features, feature_sources = prediction_rollout_features(
            prediction,
            params_c,
            device,
            anchor_source,
        )

    uses_offset_aware_absolute_translation = "transl_c0" in features
    if uses_offset_aware_absolute_translation:
        (
            rollout_gt_global_orient_c0,
            rollout_gt_transl_c0,
        ) = world_mano_params_to_offset_aware_c0(
            endecoder,
            params_w,
            t_w2c_raw,
        )
        rollout_translation_target = (
            "MANOEnDecoder.get_offset_aware_mano_params_c0"
        )
    else:
        rollout_gt_global_orient_c0 = camera_gt_global_orient_c0
        rollout_gt_transl_c0 = camera_gt_transl_c0
        rollout_translation_target = "legacy_affine_c0"

    if anchor_source == "gt":
        first_translation_c0 = camera_gt_transl_c0[:, 0]
        anchor_description = (
            "GT mano_params_c frame-0 MANO translation converted through the "
            "decoded wrist to affine c0"
        )
    else:
        if direct_transl_c0 is None:
            raise KeyError(
                "--anchor-source pred requires prediction.pred_mano_params_c"
            )
        first_translation_c0 = direct_transl_c0[:, 0]
        anchor_description = (
            "prediction.pred_mano_params_c frame-0 MANO translation converted "
            "through the decoded wrist to affine c0"
        )

    pred_geom_w = rollout_c0_geometry(
        endecoder,
        features,
        first_translation_c0,
        t_w2c_raw,
    )
    (
        gt_global_orient_c0,
        gt_transl_c0,
        raw_gt_global_orient_c0,
        raw_gt_transl_c0,
    ) = camera_anchored_gt_c0_pose(
        endecoder,
        params_c,
        params_w,
        t_w2c_raw,
        camera_gt_pose_c0,
    )
    with torch.no_grad():
        gt_geom_c = endecoder.mano_forward(**params_c)

    bbx_all = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)
    length_candidates = [
        int(sample.get("length", pred_geom_w["joints"].shape[1])),
        pred_geom_w["joints"].shape[1],
        gt_geom_c["joints"].shape[1],
        t_w2c_raw.shape[1],
        bbx_all.shape[0],
    ]
    if direct_transl_c0 is not None and direct_global_orient_c0 is not None:
        length_candidates.extend(
            [direct_transl_c0.shape[1], direct_global_orient_c0.shape[1]]
        )
    length = min(length_candidates)
    pred_geom_c = {
        key: world_points_to_camera(value[:, :length], t_w2c_raw[:, :length])
        for key, value in pred_geom_w.items()
        if key in {"joints", "verts"}
    }
    pred_joints = pred_geom_c["joints"][0].detach().cpu()
    pred_verts = pred_geom_c["verts"][0].detach().cpu()
    gt_joints = gt_geom_c["joints"][0, :length].detach().cpu()
    gt_verts = gt_geom_c["verts"][0, :length].detach().cpu()
    pred_joints = canonicalize_mano21_joints(pred_joints, pred_verts)
    gt_joints = canonicalize_mano21_joints(gt_joints, gt_verts)
    pred_joints_c0_eval = camera_points_to_c0(
        pred_joints.unsqueeze(0).to(device),
        t_w2c_raw[:, :length],
    )[0].detach().cpu()
    gt_joints_c0_eval = camera_points_to_c0(
        gt_joints.unsqueeze(0).to(device),
        t_w2c_raw[:, :length],
    )[0].detach().cpu()

    bbx = bbx_all[:length]
    hand_mask = valid_hand_mask(sample, bbx, length)
    valid_hand_frames_before_anchor_filter = int(hand_mask.sum().item())
    valid_first_frame_hands = int(hand_mask[0].sum().item()) if length else 0
    if require_valid_first_frame:
        hand_mask = hand_mask & hand_mask[:1]
    valid_hand_frames = int(hand_mask.sum().item())

    annotation_consistency = pose_parameter_errors(
        raw_gt_transl_c0[0, :1].detach().cpu(),
        camera_gt_transl_c0[0, :1].detach().cpu(),
        raw_gt_global_orient_c0[0, :1].detach().cpu(),
        camera_gt_global_orient_c0[0, :1].detach().cpu(),
        hand_mask[:1],
    )
    c0_target_consistency = pose_parameter_errors(
        gt_transl_c0[0, :length].detach().cpu(),
        camera_gt_transl_c0[0, :length].detach().cpu(),
        gt_global_orient_c0[0, :length].detach().cpu(),
        camera_gt_global_orient_c0[0, :length].detach().cpu(),
        hand_mask,
    )
    resolved_dataset, resolved_fps, fps_source = resolve_eval_fps(
        dataset,
        fps,
        sample_path,
    )
    metrics = metric_bundle(
        pred_joints,
        gt_joints,
        pred_verts,
        gt_verts,
        hand_mask,
        resolved_fps,
    )
    metrics.update(
        masked_world_mpjpe_metrics_mm(
            pred_joints_c0_eval,
            gt_joints_c0_eval,
            hand_mask,
        )
    )

    rollout_pose_errors = pose_parameter_errors(
        pred_geom_w["transl_c0"][0, :length].detach().cpu(),
        rollout_gt_transl_c0[0, :length].detach().cpu(),
        pred_geom_w["global_orient_c0"][0, :length].detach().cpu(),
        rollout_gt_global_orient_c0[0, :length].detach().cpu(),
        hand_mask,
    )
    direct_pose_errors = None
    if direct_transl_c0 is not None and direct_global_orient_c0 is not None:
        direct_pose_errors = pose_parameter_errors(
            direct_transl_c0[0, :length].detach().cpu(),
            camera_gt_transl_c0[0, :length].detach().cpu(),
            direct_global_orient_c0[0, :length].detach().cpu(),
            camera_gt_global_orient_c0[0, :length].detach().cpu(),
            hand_mask,
        )
    pose_error_comparison = compare_pose_parameter_errors(
        direct_pose_errors,
        rollout_pose_errors,
    )
    metrics.update(
        {
            "rollout_transl_l2_mm": rollout_pose_errors["transl_l2_mm"],
            "rollout_global_orient_geodesic_deg": rollout_pose_errors[
                "global_orient_geodesic_deg"
            ],
            "direct_transl_l2_mm": (
                direct_pose_errors["transl_l2_mm"]
                if direct_pose_errors is not None
                else None
            ),
            "direct_global_orient_geodesic_deg": (
                direct_pose_errors["global_orient_geodesic_deg"]
                if direct_pose_errors is not None
                else None
            ),
        }
    )

    per_hand = {}
    for hand_name, hand_idx in (("left", 0), ("right", 1)):
        one_hand_mask = torch.zeros_like(hand_mask)
        one_hand_mask[:, hand_idx] = hand_mask[:, hand_idx]
        rollout_hand_pose_errors = pose_parameter_errors(
            pred_geom_w["transl_c0"][0, :length].detach().cpu(),
            rollout_gt_transl_c0[0, :length].detach().cpu(),
            pred_geom_w["global_orient_c0"][0, :length].detach().cpu(),
            rollout_gt_global_orient_c0[0, :length].detach().cpu(),
            one_hand_mask,
        )
        direct_hand_pose_errors = None
        if direct_transl_c0 is not None and direct_global_orient_c0 is not None:
            direct_hand_pose_errors = pose_parameter_errors(
                direct_transl_c0[0, :length].detach().cpu(),
                camera_gt_transl_c0[0, :length].detach().cpu(),
                direct_global_orient_c0[0, :length].detach().cpu(),
                camera_gt_global_orient_c0[0, :length].detach().cpu(),
                one_hand_mask,
            )
        per_hand[hand_name] = {
            "valid_hand_frames": int(one_hand_mask.sum().item()),
            **metric_bundle(
                pred_joints,
                gt_joints,
                pred_verts,
                gt_verts,
                one_hand_mask,
                resolved_fps,
            ),
            **masked_world_mpjpe_metrics_mm(
                pred_joints_c0_eval,
                gt_joints_c0_eval,
                one_hand_mask,
            ),
            "pose_parameter_errors": {
                "direct": direct_hand_pose_errors,
                "rollout": rollout_hand_pose_errors,
                **compare_pose_parameter_errors(
                    direct_hand_pose_errors,
                    rollout_hand_pose_errors,
                ),
            },
        }

    return {
        "sample": str(sample_path),
        "prediction": str(prediction_path) if prediction is not None else None,
        "source": source,
        "coordinate_frame": "moving_raw_camera_c_t",
        "rollout_coordinate_frame": "affine_first_raw_camera_c0_mano_root_code",
        "rollout_geometry_frame": "world_then_moving_raw_camera_c_t",
        "evaluation_coordinate_frame": "moving_raw_camera_c_t",
        "camera_transform_source": "sample.T_w2c_raw",
        "mano_translation_transform": (
            "decoded wrist transformed as a physical point; MANO transl recovered "
            "after subtracting the target-frame zero-transl wrist offset"
        ),
        **pseudo_world_metric_metadata("T_w2c_raw"),
        "bbox_protocol": bbox_protocol,
        "translation_anchor_source": anchor_source,
        "translation_anchor": anchor_description,
        "rollout_translation_target": rollout_translation_target,
        "orientation_anchor": feature_sources["orientation"],
        "feature_sources": feature_sources,
        "frames": length,
        "valid_hand_frames": valid_hand_frames,
        "valid_hand_frames_before_anchor_filter": valid_hand_frames_before_anchor_filter,
        "excluded_valid_hand_frames_no_frame0": (
            valid_hand_frames_before_anchor_filter - valid_hand_frames
        ),
        "valid_first_frame_hands": valid_first_frame_hands,
        "require_valid_first_frame": require_valid_first_frame,
        "eval_dataset": resolved_dataset,
        "eval_fps": resolved_fps,
        "eval_fps_source": fps_source,
        "joint_definition": MANO21_JOINT_DEFINITION,
        "mano21_tip_joint_ids": list(MANO21_TIP_JOINT_IDS),
        "mano21_tip_vertex_ids": list(MANO21_TIP_VERTEX_IDS),
        "gt_frame0_annotation_consistency": annotation_consistency,
        "gt_c0_target_consistency": c0_target_consistency,
        "pose_parameter_errors": {
            "direct": direct_pose_errors,
            "rollout": rollout_pose_errors,
            **pose_error_comparison,
        },
        **metrics,
        "per_hand": per_hand,
    }


def weighted_average(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in METRIC_KEYS:
        if key == "cam_accel_error_mps2":
            weight_key = "valid_accel_triplets"
        elif key == "cam_rte_percent":
            weight_key = "valid_rte_frames"
        elif key == "w_mpjpe_mm":
            weight_key = "w_valid_hand_frames"
        elif key == "wa_mpjpe_mm":
            weight_key = "wa_valid_hand_frames"
        else:
            weight_key = "valid_hand_frames"
        pairs = [
            (row.get(key), int(row.get(weight_key, 0) or 0))
            for row in rows
        ]
        denominator = sum(weight for value, weight in pairs if value is not None and weight > 0)
        result[key] = (
            sum(float(value) * weight for value, weight in pairs if value is not None and weight > 0)
            / denominator
            if denominator
            else None
        )
    for key in (
        "valid_hand_frames",
        "valid_hand_frames_before_anchor_filter",
        "excluded_valid_hand_frames_no_frame0",
        "valid_first_frame_hands",
        "valid_accel_triplets",
        "valid_rte_frames",
        "w_valid_hand_frames",
        "wa_valid_hand_frames",
    ):
        result[key] = sum(int(row.get(key, 0) or 0) for row in rows)
    return result


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    eval_root = args.eval_root.expanduser().resolve()
    require_prediction = args.source == "prediction" or args.anchor_source == "pred"
    seq_dirs, skipped_seq_dirs = find_seq_dirs(
        eval_root,
        args.seq,
        args.prediction_name,
        require_prediction,
    )
    device = torch.device(args.device)
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device).eval()
    rows = []
    for seq_dir in seq_dirs:
        data_dir = seq_dir / ".work" / args.prediction_name
        row = evaluate_one(
            data_dir,
            args.source,
            args.anchor_source,
            args.dataset,
            args.fps,
            device,
            endecoder,
            args.bbox_protocol,
            args.require_valid_first_frame,
        )
        row["seq"] = seq_dir.name.removeprefix("seq_")
        row["data_dir"] = str(data_dir)
        rows.append(row)
    aggregate = weighted_average(rows)
    aggregate_direct_pose_errors = {
        "transl_l2_mm": aggregate["direct_transl_l2_mm"],
        "global_orient_geodesic_deg": aggregate["direct_global_orient_geodesic_deg"],
    }
    aggregate_rollout_pose_errors = {
        "transl_l2_mm": aggregate["rollout_transl_l2_mm"],
        "global_orient_geodesic_deg": aggregate["rollout_global_orient_geodesic_deg"],
    }
    aggregate_annotation_consistency = weighted_pose_parameter_average(
        [row["gt_frame0_annotation_consistency"] for row in rows]
    )
    aggregate_c0_target_consistency = weighted_pose_parameter_average(
        [row["gt_c0_target_consistency"] for row in rows]
    )
    resolved_dataset, resolved_fps, fps_source = resolve_eval_fps(
        args.dataset,
        args.fps,
        eval_root,
    )
    return {
        "kind": "first-camera-c0-rollout-camera-eval",
        "c0_rollout_schema_version": C0_ROLLOUT_SCHEMA_VERSION,
        "source": args.source,
        "source_semantics": (
            "predicted c0 rollout evaluated in each moving camera"
            if args.source == "prediction"
            else "GT c0-rollout/camera annotation-consistency and representation sanity check"
        ),
        "coordinate_frame": "moving_raw_camera_c_t",
        "rollout_coordinate_frame": "affine_first_raw_camera_c0_mano_root_code",
        "rollout_geometry_frame": "world_then_moving_raw_camera_c_t",
        "evaluation_coordinate_frame": "moving_raw_camera_c_t",
        "camera_transform_source": "sample.T_w2c_raw",
        "mano_translation_transform": (
            "decoded wrist transformed as a physical point; MANO transl recovered "
            "after subtracting the target-frame zero-transl wrist offset"
        ),
        "world_alignment_schema": PSEUDO_WORLD_ALIGNMENT_SCHEMA,
        "world_metric_coordinate_frame": PSEUDO_WORLD_COORDINATE_FRAME,
        "world_alignment_transform": "Sim(3)",
        "w_alignment_reference": "first_two_valid_frames_independently_per_hand",
        "wa_alignment_reference": "all_valid_frames_independently_per_hand",
        "bbox_protocol": args.bbox_protocol,
        "translation_anchor_source": args.anchor_source,
        "orientation_anchor_sources": sorted({row["orientation_anchor"] for row in rows}),
        "require_valid_first_frame": args.require_valid_first_frame,
        "eval_root": str(eval_root),
        "prediction_name": args.prediction_name,
        "dataset": resolved_dataset,
        "eval_fps": resolved_fps,
        "eval_fps_source": fps_source,
        "metric_keys": list(METRIC_KEYS),
        "gt_frame0_annotation_consistency": aggregate_annotation_consistency,
        "gt_c0_target_consistency": aggregate_c0_target_consistency,
        "pose_parameter_comparison": {
            "direct": aggregate_direct_pose_errors,
            "rollout": aggregate_rollout_pose_errors,
            **compare_pose_parameter_errors(
                aggregate_direct_pose_errors,
                aggregate_rollout_pose_errors,
            ),
        },
        "seqs": [row["seq"] for row in rows],
        "num_seqs": len(rows),
        "num_skipped_seq_dirs_missing_cache": len(skipped_seq_dirs),
        "skipped_seq_dirs_missing_cache": [path.name for path in skipped_seq_dirs],
        "aggregate": aggregate,
        "per_seq": rows,
    }


def build_markdown(report: dict[str, Any]) -> str:
    comparison = report["pose_parameter_comparison"]
    annotation_consistency = report.get("gt_frame0_annotation_consistency", {})
    c0_target_consistency = report.get("gt_c0_target_consistency", {})

    def format_value(value: float | int | None, digits: int = 3) -> str:
        if value is None:
            return "n/a"
        return f"{float(value):.{digits}f}"

    def format_ratio(value: float | int | None) -> str:
        return "n/a" if value is None else f"{float(value):.3f}x"

    skipped = report.get("skipped_seq_dirs_missing_cache", [])
    lines = [
        "# Direct vs C0 Rollout Pose Evaluation",
        "",
        f"- Evaluation root: `{report['eval_root']}`",
        f"- Prediction cache: `{report['prediction_name']}`",
        f"- Evaluated sequences: {report['num_seqs']}",
        f"- Evaluated hand-frames: {report['aggregate']['valid_hand_frames']}",
        (
            "- W-MPJPE (c0, per-hand first-two-valid Sim(3)): "
            f"{format_value(report['aggregate'].get('w_mpjpe_mm'))} mm"
        ),
        (
            "- WA-MPJPE (c0, per-hand all-valid Sim(3)): "
            f"{format_value(report['aggregate'].get('wa_mpjpe_mm'))} mm"
        ),
        f"- Skipped sequence directories without this cache: {len(skipped)}",
        (
            "- World-derived vs wrist-corrected camera-derived affine-c0 GT "
            "frame-0 translation mismatch: "
            f"{format_value(annotation_consistency.get('transl_l2_mm'))} mm"
        ),
        (
            "- World-derived vs camera-derived affine-c0 GT frame-0 "
            "orientation mismatch: "
            f"{format_value(annotation_consistency.get('global_orient_geodesic_deg'))} deg"
        ),
        (
            "- World-derived vs camera-derived c0 translation target mismatch: "
            f"{format_value(c0_target_consistency.get('transl_l2_mm'))} mm"
        ),
        (
            "- World-derived vs camera-derived c0 orientation target mismatch: "
            f"{format_value(c0_target_consistency.get('global_orient_geodesic_deg'))} deg"
        ),
    ]
    if skipped:
        lines.append("- Skipped: " + ", ".join(f"`{name}`" for name in skipped))
    lines.extend(
        [
            "",
            "## Aggregate",
            "",
            "Lower is better.",
            "",
            "| Metric | Direct | C0 rollout | Rollout - direct | Rollout / direct |",
            "|---|---:|---:|---:|---:|",
            (
                "| Translation L2 (mm) | "
                f"{format_value(comparison['direct']['transl_l2_mm'])} | "
                f"{format_value(comparison['rollout']['transl_l2_mm'])} | "
                f"{format_value(comparison['rollout_minus_direct']['transl_l2_mm'])} | "
                f"{format_ratio(comparison['rollout_over_direct']['transl_l2_mm'])} |"
            ),
            (
                "| Global orientation geodesic (deg) | "
                f"{format_value(comparison['direct']['global_orient_geodesic_deg'])} | "
                f"{format_value(comparison['rollout']['global_orient_geodesic_deg'])} | "
                f"{format_value(comparison['rollout_minus_direct']['global_orient_geodesic_deg'])} | "
                f"{format_ratio(comparison['rollout_over_direct']['global_orient_geodesic_deg'])} |"
            ),
            "",
            "## Per-sequence",
            "",
            "| Seq | Hand-frames | W (mm) | WA (mm) | Direct transl (mm) | Rollout transl (mm) | Transl ratio | Direct rot (deg) | Rollout rot (deg) | Rot ratio |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["per_seq"]:
        pose = row["pose_parameter_errors"]
        lines.append(
            f"| {row['seq']} | {row['valid_hand_frames']} | "
            f"{format_value(row.get('w_mpjpe_mm'))} | "
            f"{format_value(row.get('wa_mpjpe_mm'))} | "
            f"{format_value(pose['direct']['transl_l2_mm'] if pose['direct'] else None)} | "
            f"{format_value(pose['rollout']['transl_l2_mm'])} | "
            f"{format_ratio(pose['rollout_over_direct']['transl_l2_mm'])} | "
            f"{format_value(pose['direct']['global_orient_geodesic_deg'] if pose['direct'] else None)} | "
            f"{format_value(pose['rollout']['global_orient_geodesic_deg'])} | "
            f"{format_ratio(pose['rollout_over_direct']['global_orient_geodesic_deg'])} |"
        )
    lines.extend(
        [
            "",
            "## Protocol",
            "",
            "- `mano_params_c` is converted through the decoded wrist into the shared affine-c0 root target.",
            "- World-derived affine-c0 motion remains a separately reported training-target consistency diagnostic.",
            "- Direct affine-c0 root parameters are wrist-corrected from `pred_mano_params_c`.",
            "- C0 translation rolls out the cached translation feature from that wrist-corrected frame-0 anchor.",
            "- C0 orientation rolls out the cached relative-orientation feature from the predicted frame-0 orientation.",
            "- Affine-c0 roots are inverted to world MANO parameters; MANO is decoded in world and only physical geometry is transformed to each camera.",
            "- Direct and rollout metrics use the same valid hand/frame mask.",
            "",
        ]
    )
    return "\n".join(lines)


def print_pose_parameter_summary(report: dict[str, Any]) -> None:
    comparison = report["pose_parameter_comparison"]
    skipped = report.get("skipped_seq_dirs_missing_cache", [])
    if skipped:
        print(
            f"skipped {len(skipped)} seq dirs without the requested cache: "
            + ", ".join(skipped)
        )

    def format_value(value: float | None, suffix: str = "") -> str:
        return "n/a" if value is None else f"{value:.3f}{suffix}"

    print(
        "pseudo_world: "
        f"W={format_value(report['aggregate'].get('w_mpjpe_mm'), ' mm')}, "
        f"WA={format_value(report['aggregate'].get('wa_mpjpe_mm'), ' mm')}"
    )
    for key, label, suffix in (
        ("transl_l2_mm", "translation_l2", " mm"),
        ("global_orient_geodesic_deg", "global_orientation_geodesic", " deg"),
    ):
        direct = comparison["direct"][key]
        rollout = comparison["rollout"][key]
        delta = comparison["rollout_minus_direct"][key]
        ratio = comparison["rollout_over_direct"][key]
        print(
            f"{label}: direct={format_value(direct, suffix)}, "
            f"rollout={format_value(rollout, suffix)}, "
            f"delta={format_value(delta, suffix)}, "
            f"ratio={format_value(ratio)}x"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate MANO reconstructed by the cached c0 motion representation "
            "after transforming it into each moving camera coordinate frame."
        )
    )
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--prediction-name", default="regression_direct")
    parser.add_argument("--source", choices=("gt", "prediction"), required=True)
    parser.add_argument(
        "--anchor-source",
        choices=("gt", "pred"),
        default=None,
        help=(
            "Initial c0 MANO translation/orientation anchor. Defaults to pred for prediction "
            "rollout and gt for GT sanity, preventing accidental GT-anchor leakage."
        ),
    )
    parser.add_argument("--dataset")
    parser.add_argument(
        "--bbox-protocol",
        choices=("gt_reference",),
        default="gt_reference",
        help=(
            "Input-cache protocol. This entrypoint currently supports the ordinary "
            "GT/reference-bbox cache layout only."
        ),
    )
    parser.add_argument("--fps", type=float)
    parser.add_argument("--seq", action="append")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument(
        "--require-valid-first-frame",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Evaluate only hands valid at frame 0, because this protocol performs one "
            "uninterrupted rollout from the frame-0 anchor."
        ),
    )
    parser.add_argument("--out-json", type=Path)
    parser.add_argument(
        "--out-md",
        type=Path,
        help="Markdown report path. Defaults to --out-json with a .md suffix.",
    )
    parser.add_argument("--quiet", action="store_true", help="Print only the compact direct-vs-rollout summary.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.anchor_source is None:
        args.anchor_source = "pred" if args.source == "prediction" else "gt"
    if args.source == "gt" and args.anchor_source != "gt":
        raise ValueError("--source gt requires --anchor-source gt")
    report = build_report(args)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.quiet:
        print_pose_parameter_summary(report)
    else:
        print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
        print(f"JSON: {args.out_json}")
    out_md = args.out_md
    if out_md is None and args.out_json is not None:
        out_md = args.out_json.with_suffix(".md")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(build_markdown(report), encoding="utf-8")
        print(f"Markdown: {out_md}")


if __name__ == "__main__":
    main()
