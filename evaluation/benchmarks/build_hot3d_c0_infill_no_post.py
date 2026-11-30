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
from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    RawManoRuntime,
    load_json,
    load_pt,
)


PROTOCOL_VERSION = 10
DEFAULT_MANIFEST = (
    ROOT_DIR / "reports/hot3d_camera_from_world/hot3d_hawor_anchored_le30_manifest.json"
)
DEFAULT_SOURCE_RUN = (
    ROOT_DIR / "outputs/hot3d_camera_from_world/hot3d_hawor_missing_strict_eval/run"
)
DEFAULT_OUTPUT_RUN = ROOT_DIR / "outputs/hot3d_c0_infill_no_post/run"

PREV_LOCAL_REPRESENTATION = "cam0_prev_local_delta"
PREV_GO_ABS_TRANSL_REPRESENTATION = "cam0_prev_go_abs_transl"
ABS_GO_ABS_TRANSL_REPRESENTATION = "cam0_abs_go_abs_transl"
LEGACY_C0_VEL_REPRESENTATION = "cam0_rel_c0_vel"
MOTION_REPRESENTATION_FIELDS = {
    PREV_LOCAL_REPRESENTATION: (
        "delta_global_orient_prev",
        "transl_delta_prev_local",
    ),
    LEGACY_C0_VEL_REPRESENTATION: (
        "delta_global_orient_c0",
        "transl_vel_c0",
    ),
    PREV_GO_ABS_TRANSL_REPRESENTATION: (
        "delta_global_orient_prev",
        "transl_c0",
    ),
    ABS_GO_ABS_TRANSL_REPRESENTATION: (
        "global_orient_c0",
        "transl_c0",
    ),
}
MOTION_REPRESENTATION_FORBIDDEN_FIELDS = {
    PREV_LOCAL_REPRESENTATION: ("transl_c0",),
    PREV_GO_ABS_TRANSL_REPRESENTATION: ("transl_delta_prev_local",),
    ABS_GO_ABS_TRANSL_REPRESENTATION: (
        "delta_global_orient_prev",
        "delta_global_orient_c0",
    ),
}


def resolve_motion_representation(
    decode: dict[str, Any],
) -> tuple[str, str, str]:
    matches = [
        (representation, *fields)
        for representation, fields in MOTION_REPRESENTATION_FIELDS.items()
        if all(field in decode for field in fields)
        and not any(
            field in decode
            for field in MOTION_REPRESENTATION_FORBIDDEN_FIELDS.get(representation, ())
        )
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            "decode_dict contains multiple supported C0 motion representations: "
            f"{[match[0] for match in matches]}"
        )

    available = sorted(
        field
        for fields in MOTION_REPRESENTATION_FIELDS.values()
        for field in fields
        if field in decode
    )
    expected = " or ".join(
        f"{representation}={fields}"
        for representation, fields in MOTION_REPRESENTATION_FIELDS.items()
    )
    raise KeyError(
        "Source prediction does not contain a complete supported C0 motion "
        f"representation; found {available}, expected {expected}"
    )


def sequence_tensor(value: Any, expected_ndim: int, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().cpu().float()
    if tensor.ndim == expected_ndim + 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != expected_ndim:
        raise ValueError(
            f"Expected {name} ndim {expected_ndim}, got {tuple(tensor.shape)}"
        )
    return tensor


def camera_pose_to_c0(
    global_orient_c: torch.Tensor,
    transl_c: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform unbatched moving-camera MANO roots into fixed camera 0."""
    if global_orient_c.shape != transl_c.shape or global_orient_c.shape[-2:] != (
        2,
        3,
    ):
        raise ValueError(
            "Expected camera root tensors (L,2,3), got "
            f"{tuple(global_orient_c.shape)} and {tuple(transl_c.shape)}"
        )
    if t_w2c_raw.ndim != 3 or t_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(f"Expected T_w2c_raw (L,4,4), got {tuple(t_w2c_raw.shape)}")
    length = global_orient_c.shape[0]
    t_c0_from_ct = t_w2c_raw[:1] @ torch.linalg.inv(t_w2c_raw[:length])
    rotation_c0_from_ct = t_c0_from_ct[:, :3, :3]
    translation_c0_from_ct = t_c0_from_ct[:, :3, 3]
    rotation_c0 = torch.einsum(
        "lij,lhjk->lhik",
        rotation_c0_from_ct,
        axis_angle_to_matrix(global_orient_c),
    )
    transl_c0 = (
        torch.einsum("lij,lhj->lhi", rotation_c0_from_ct, transl_c)
        + translation_c0_from_ct[:, None]
    )
    return matrix_to_axis_angle(rotation_c0), transl_c0


def camera_mano_params_to_world(
    runtime: RawManoRuntime,
    global_orient_c: torch.Tensor,
    transl_c: torch.Tensor,
    hand_pose: torch.Tensor,
    betas: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert MANO roots by preserving the decoded wrist, not treating transl as a point."""
    if not (
        global_orient_c.shape == transl_c.shape
        and global_orient_c.shape[-2:] == (2, 3)
        and hand_pose.shape[:2] == global_orient_c.shape[:2]
        and betas.shape[:2] == global_orient_c.shape[:2]
    ):
        raise ValueError("Incompatible MANO camera parameter shapes")
    t_c2w = torch.linalg.inv(t_w2c_raw[: global_orient_c.shape[0]])
    rotation_w = torch.einsum(
        "lij,lhjk->lhik",
        t_c2w[:, :3, :3],
        axis_angle_to_matrix(global_orient_c),
    )
    global_orient_w = matrix_to_axis_angle(rotation_w)
    transl_w = torch.empty_like(transl_c)
    for side_index, side in enumerate(("left", "right")):
        joints_c, _ = runtime.geometry(
            side,
            global_orient_c[:, side_index],
            hand_pose[:, side_index],
            betas[:, side_index],
        )
        joints_w, _ = runtime.geometry(
            side,
            global_orient_w[:, side_index],
            hand_pose[:, side_index],
            betas[:, side_index],
        )
        wrist_c = joints_c[:, 0] + transl_c[:, side_index]
        wrist_w = (
            torch.einsum("lij,lj->li", t_c2w[:, :3, :3], wrist_c) + t_c2w[:, :3, 3]
        )
        transl_w[:, side_index] = wrist_w - joints_w[:, 0]
    return global_orient_w, transl_w


def world_mano_params_to_c0(
    global_orient_w: torch.Tensor,
    transl_w: torch.Tensor,
    t_w2c0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the exact fixed-c0 parameter encoding used to train transl_vel_c0."""
    rotation_c0 = t_w2c0[:3, :3] @ axis_angle_to_matrix(global_orient_w)
    transl_c0 = torch.einsum("ij,lhj->lhi", t_w2c0[:3, :3], transl_w) + t_w2c0[:3, 3]
    return matrix_to_axis_angle(rotation_c0), transl_c0


def c0_mano_params_to_world(
    global_orient_c0: torch.Tensor,
    transl_c0: torch.Tensor,
    t_w2c0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert the checkpoint's fixed-c0 MANO parameter encoding."""
    t_c02w = torch.linalg.inv(t_w2c0)
    rotation_w = t_c02w[:3, :3] @ axis_angle_to_matrix(global_orient_c0)
    transl_w = torch.einsum(
        "ij,lhj->lhi",
        t_c02w[:3, :3],
        transl_c0 - t_w2c0[:3, 3],
    )
    return matrix_to_axis_angle(rotation_w), transl_w


def rebase_delta_orient_no_post(
    delta_global_orient_c0: torch.Tensor,
    anchor_index: int,
    start: int,
    end: int,
    side_index: int,
    anchor_global_orient_c0: torch.Tensor,
) -> torch.Tensor:
    """Recover gap c0 orientations from only the left visible anchor."""
    if not (0 <= anchor_index < start <= end <= delta_global_orient_c0.shape[0]):
        raise IndexError(
            f"Invalid gap anchor={anchor_index}, start={start}, end={end}, "
            f"length={delta_global_orient_c0.shape[0]}"
        )
    delta_rotation = axis_angle_to_matrix(delta_global_orient_c0[:, side_index])
    relative_from_anchor = (
        delta_rotation[anchor_index].transpose(-1, -2) @ delta_rotation[start:end]
    )
    anchor_rotation = axis_angle_to_matrix(anchor_global_orient_c0)
    return matrix_to_axis_angle(anchor_rotation @ relative_from_anchor)


def integrate_transl_vel_no_post(
    transl_vel_c0: torch.Tensor,
    start: int,
    end: int,
    side_index: int,
    anchor_transl_c0: torch.Tensor,
) -> torch.Tensor:
    """Integrate v[t]=p[t]-p[t-1] from the left anchor, without endpoint repair."""
    if not (0 < start <= end <= transl_vel_c0.shape[0]):
        raise IndexError(
            f"Invalid gap start={start}, end={end}, length={transl_vel_c0.shape[0]}"
        )
    increments = transl_vel_c0[start:end, side_index]
    return anchor_transl_c0[None] + increments.cumsum(dim=0)


def rebase_delta_orient_from_right_no_post(
    delta_global_orient_c0: torch.Tensor,
    anchor_index: int,
    start: int,
    end: int,
    side_index: int,
    anchor_global_orient_c0: torch.Tensor,
) -> torch.Tensor:
    """Recover gap c0 orientations from only the right visible anchor."""
    if not (0 <= start < end <= anchor_index < delta_global_orient_c0.shape[0]):
        raise IndexError(
            f"Invalid gap start={start}, end={end}, anchor={anchor_index}, "
            f"length={delta_global_orient_c0.shape[0]}"
        )
    delta_rotation = axis_angle_to_matrix(delta_global_orient_c0[:, side_index])
    relative_from_anchor = (
        delta_rotation[anchor_index].transpose(-1, -2) @ delta_rotation[start:end]
    )
    anchor_rotation = axis_angle_to_matrix(anchor_global_orient_c0)
    return matrix_to_axis_angle(anchor_rotation @ relative_from_anchor)


def reverse_integrate_transl_vel_no_post(
    transl_vel_c0: torch.Tensor,
    anchor_index: int,
    start: int,
    end: int,
    side_index: int,
    anchor_transl_c0: torch.Tensor,
) -> torch.Tensor:
    """Recover p[t] backwards from p[a] using v[k]=p[k]-p[k-1]."""
    if not (0 <= start < end <= anchor_index < transl_vel_c0.shape[0]):
        raise IndexError(
            f"Invalid gap start={start}, end={end}, anchor={anchor_index}, "
            f"length={transl_vel_c0.shape[0]}"
        )
    increments = transl_vel_c0[start + 1 : anchor_index + 1, side_index]
    reverse_sums = torch.flip(
        torch.cumsum(torch.flip(increments, dims=(0,)), dim=0), dims=(0,)
    )
    return anchor_transl_c0[None] - reverse_sums[: end - start]


def rollout_prev_local_from_left_no_post(
    delta_global_orient_prev: torch.Tensor,
    transl_delta_prev_local: torch.Tensor,
    anchor_index: int,
    start: int,
    end: int,
    side_index: int,
    anchor_global_orient_c0: torch.Tensor,
    anchor_transl_c0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose adjacent local motion forward from a visible left anchor."""
    if delta_global_orient_prev.shape != transl_delta_prev_local.shape:
        raise ValueError(
            "Previous-local orientation/translation shape mismatch: "
            f"{tuple(delta_global_orient_prev.shape)} vs "
            f"{tuple(transl_delta_prev_local.shape)}"
        )
    if not (
        delta_global_orient_prev.ndim == 3
        and delta_global_orient_prev.shape[-2:] == (2, 3)
    ):
        raise ValueError(
            "Expected previous-local motion shape (L,2,3), got "
            f"{tuple(delta_global_orient_prev.shape)}"
        )
    if not (
        0 <= anchor_index < start < end <= delta_global_orient_prev.shape[0]
        and side_index in (0, 1)
    ):
        raise IndexError(
            f"Invalid gap anchor={anchor_index}, start={start}, end={end}, "
            f"side={side_index}, length={delta_global_orient_prev.shape[0]}"
        )

    delta_rotation = axis_angle_to_matrix(
        delta_global_orient_prev[:, side_index].float()
    )
    local_steps = transl_delta_prev_local[:, side_index].float()
    current_rotation = axis_angle_to_matrix(anchor_global_orient_c0.float())
    current_translation = anchor_transl_c0.float()
    rotations: list[torch.Tensor] = []
    translations: list[torch.Tensor] = []
    for frame_index in range(anchor_index + 1, end):
        current_translation = (
            current_translation + current_rotation @ local_steps[frame_index]
        )
        current_rotation = current_rotation @ delta_rotation[frame_index]
        if frame_index >= start:
            rotations.append(current_rotation)
            translations.append(current_translation)

    return (
        matrix_to_axis_angle(torch.stack(rotations)).to(delta_global_orient_prev),
        torch.stack(translations).to(transl_delta_prev_local),
    )


def rollout_prev_local_from_right_no_post(
    delta_global_orient_prev: torch.Tensor,
    transl_delta_prev_local: torch.Tensor,
    anchor_index: int,
    start: int,
    end: int,
    side_index: int,
    anchor_global_orient_c0: torch.Tensor,
    anchor_transl_c0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert adjacent local motion backward from a visible right anchor."""
    if delta_global_orient_prev.shape != transl_delta_prev_local.shape:
        raise ValueError(
            "Previous-local orientation/translation shape mismatch: "
            f"{tuple(delta_global_orient_prev.shape)} vs "
            f"{tuple(transl_delta_prev_local.shape)}"
        )
    if not (
        delta_global_orient_prev.ndim == 3
        and delta_global_orient_prev.shape[-2:] == (2, 3)
    ):
        raise ValueError(
            "Expected previous-local motion shape (L,2,3), got "
            f"{tuple(delta_global_orient_prev.shape)}"
        )
    if not (
        0 <= start < end <= anchor_index < delta_global_orient_prev.shape[0]
        and side_index in (0, 1)
    ):
        raise IndexError(
            f"Invalid gap start={start}, end={end}, anchor={anchor_index}, "
            f"side={side_index}, length={delta_global_orient_prev.shape[0]}"
        )

    delta_rotation = axis_angle_to_matrix(
        delta_global_orient_prev[:, side_index].float()
    )
    local_steps = transl_delta_prev_local[:, side_index].float()
    current_rotation = axis_angle_to_matrix(anchor_global_orient_c0.float())
    current_translation = anchor_transl_c0.float()
    recovered: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for frame_index in range(anchor_index, start, -1):
        previous_rotation = current_rotation @ delta_rotation[frame_index].transpose(
            -1, -2
        )
        previous_translation = (
            current_translation - previous_rotation @ local_steps[frame_index]
        )
        previous_index = frame_index - 1
        if previous_index < end:
            recovered[previous_index] = (
                previous_rotation,
                previous_translation,
            )
        current_rotation = previous_rotation
        current_translation = previous_translation

    rotations, translations = zip(*(recovered[index] for index in range(start, end)))
    return (
        matrix_to_axis_angle(torch.stack(rotations)).to(delta_global_orient_prev),
        torch.stack(translations).to(transl_delta_prev_local),
    )


def rollout_prev_go_abs_transl_from_left_no_post(
    delta_global_orient_prev: torch.Tensor,
    transl_c0: torch.Tensor,
    anchor_index: int,
    start: int,
    end: int,
    side_index: int,
    anchor_global_orient_c0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose adjacent orientations while reading absolute C0 translation."""
    global_orient_c0, _ = rollout_prev_local_from_left_no_post(
        delta_global_orient_prev,
        torch.zeros_like(delta_global_orient_prev),
        anchor_index,
        start,
        end,
        side_index,
        anchor_global_orient_c0,
        torch.zeros_like(anchor_global_orient_c0),
    )
    return global_orient_c0, transl_c0[start:end, side_index].clone()


def rollout_prev_go_abs_transl_from_right_no_post(
    delta_global_orient_prev: torch.Tensor,
    transl_c0: torch.Tensor,
    anchor_index: int,
    start: int,
    end: int,
    side_index: int,
    anchor_global_orient_c0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert adjacent orientations while reading absolute C0 translation."""
    global_orient_c0, _ = rollout_prev_local_from_right_no_post(
        delta_global_orient_prev,
        torch.zeros_like(delta_global_orient_prev),
        anchor_index,
        start,
        end,
        side_index,
        anchor_global_orient_c0,
        torch.zeros_like(anchor_global_orient_c0),
    )
    return global_orient_c0, transl_c0[start:end, side_index].clone()


def nearest_left_condition_anchor(
    condition_mask: torch.Tensor,
    start: int,
    side_index: int,
) -> int | None:
    """Return the nearest earlier frame with a valid per-hand visual condition."""
    if condition_mask.ndim != 2 or condition_mask.shape[1] != 2:
        raise ValueError(
            f"Expected condition mask (L,2), got {tuple(condition_mask.shape)}"
        )
    if not (0 <= start <= condition_mask.shape[0] and side_index in (0, 1)):
        raise IndexError(
            f"Invalid anchor query start={start}, side={side_index}, "
            f"length={condition_mask.shape[0]}"
        )
    candidates = torch.nonzero(
        condition_mask[:start, side_index], as_tuple=False
    ).flatten()
    return int(candidates[-1].item()) if candidates.numel() else None


def nearest_right_condition_anchor(
    condition_mask: torch.Tensor,
    end: int,
    side_index: int,
) -> int | None:
    """Return the nearest later frame with a valid per-hand visual condition."""
    if condition_mask.ndim != 2 or condition_mask.shape[1] != 2:
        raise ValueError(
            f"Expected condition mask (L,2), got {tuple(condition_mask.shape)}"
        )
    if not (0 <= end <= condition_mask.shape[0] and side_index in (0, 1)):
        raise IndexError(
            f"Invalid anchor query end={end}, side={side_index}, "
            f"length={condition_mask.shape[0]}"
        )
    candidates = torch.nonzero(
        condition_mask[end:, side_index], as_tuple=False
    ).flatten()
    return int(end + candidates[0].item()) if candidates.numel() else None


def regression_missing_segments(condition_mask: torch.Tensor) -> list[dict[str, Any]]:
    """Return maximal per-hand runs where regression is unavailable."""
    if condition_mask.ndim != 2 or condition_mask.shape[1] != 2:
        raise ValueError(
            f"Expected condition mask (L,2), got {tuple(condition_mask.shape)}"
        )
    length = int(condition_mask.shape[0])
    missing_mask = ~condition_mask.bool()
    segments: list[dict[str, Any]] = []
    for side_index, side in enumerate(("left", "right")):
        start: int | None = None
        for frame in range(length + 1):
            is_missing = frame < length and bool(missing_mask[frame, side_index])
            if is_missing and start is None:
                start = frame
            elif not is_missing and start is not None:
                segments.append(
                    {
                        "start": start,
                        "end_exclusive": frame,
                        "length": frame - start,
                        "side": side,
                        "side_index": side_index,
                        "source": "regression_missing",
                    }
                )
                start = None
    return segments


def c0_points_to_world(
    points_c0: torch.Tensor,
    t_w2c0: torch.Tensor,
) -> torch.Tensor:
    if points_c0.ndim != 3 or points_c0.shape[-1] != 3:
        raise ValueError(f"Expected points (F,N,3), got {tuple(points_c0.shape)}")
    t_w_from_c0 = torch.linalg.inv(t_w2c0)
    return (
        torch.einsum("ij,fkj->fki", t_w_from_c0[:3, :3], points_c0) + t_w_from_c0[:3, 3]
    )


def sequence_directory_name(case_id: str) -> str:
    value = str(case_id)
    return value if value.startswith("seq_") else f"seq_{value}"


def manifest_case_id(row: dict[str, Any], case_field: str) -> str:
    if case_field in row:
        return str(row[case_field])
    if case_field != "seq":
        raise KeyError(f"Manifest row lacks --case-field {case_field!r}: {row}")
    return str(row["seq"])


def source_paths(
    source_run: Path,
    case_id: str,
    prediction_name: str,
    *,
    dataset: str = "hot3d",
    split: str = "test",
) -> tuple[Path, Path]:
    case_directory = sequence_directory_name(case_id)
    prediction_dir = (
        source_run / dataset / split / case_directory / "predictions" / prediction_name
    )
    sample_path = prediction_dir / "sample.pt"
    prediction_path = prediction_dir / "predict_output.pt"
    if not sample_path.is_file():
        fallback = source_run / dataset / split / case_directory / "inputs/gt/sample.pt"
        if fallback.is_file():
            sample_path = fallback
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)
    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)
    return sample_path, prediction_path


def output_current(
    output_path: Path,
    metadata_path: Path,
    sources: tuple[Path, ...],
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
        and metadata.get("source_sample") == str(sources[0].resolve())
        and metadata.get("source_prediction") == str(sources[1].resolve())
    )


def build_one(
    *,
    row: dict[str, Any],
    source_run: Path,
    source_prediction_name: str,
    output_run: Path,
    output_prediction_name: str,
    runtime: RawManoRuntime,
    force: bool,
    dataset: str = "hot3d",
    split: str = "test",
    case_field: str = "seq",
) -> dict[str, Any]:
    seq = manifest_case_id(row, case_field)
    case_directory = sequence_directory_name(seq)
    sample_path, source_prediction_path = source_paths(
        source_run,
        seq,
        source_prediction_name,
        dataset=dataset,
        split=split,
    )
    output_dir = (
        output_run
        / dataset
        / split
        / case_directory
        / "predictions"
        / output_prediction_name
    )
    output_path = output_dir / "predict_output.pt"
    metadata_path = output_dir / "c0_infill_no_post_meta.json"
    sources = (sample_path, source_prediction_path)
    if output_current(output_path, metadata_path, sources, force):
        metadata = load_json(metadata_path)
        print(f"[reuse] seq_{seq}", flush=True)
        return metadata

    sample = load_pt(sample_path)
    prediction = load_pt(source_prediction_path)
    decode = prediction.get("decode_dict")
    params_c_raw = prediction.get("pred_mano_params_c")
    if not isinstance(decode, dict) or not isinstance(params_c_raw, dict):
        raise KeyError(
            f"Source prediction for seq_{seq} needs decode_dict and pred_mano_params_c"
        )
    required_decode = ("hand_pose", "betas")
    missing = [key for key in required_decode if key not in decode]
    if missing:
        raise KeyError(
            f"Source prediction for seq_{seq} is missing decode fields {missing}"
        )
    (
        motion_representation,
        orientation_motion_key,
        translation_motion_key,
    ) = resolve_motion_representation(decode)

    hand_pose = sequence_tensor(decode["hand_pose"], 3, "hand_pose")
    betas = sequence_tensor(decode["betas"], 3, "betas")
    orientation_motion = sequence_tensor(
        decode[orientation_motion_key], 3, orientation_motion_key
    )
    translation_motion = sequence_tensor(
        decode[translation_motion_key], 3, translation_motion_key
    )
    global_orient_c = sequence_tensor(
        params_c_raw["global_orient"], 3, "pred_mano_params_c.global_orient"
    )
    transl_c = sequence_tensor(params_c_raw["transl"], 3, "pred_mano_params_c.transl")
    t_w2c_raw = sequence_tensor(sample["T_w2c_raw"], 3, "T_w2c_raw")
    length = min(
        int(sample["length"]),
        hand_pose.shape[0],
        betas.shape[0],
        orientation_motion.shape[0],
        translation_motion.shape[0],
        global_orient_c.shape[0],
        transl_c.shape[0],
        t_w2c_raw.shape[0],
    )
    hand_pose = hand_pose[:length]
    betas = betas[:length]
    orientation_motion = orientation_motion[:length]
    translation_motion = translation_motion[:length]
    global_orient_c = global_orient_c[:length]
    transl_c = transl_c[:length]
    t_w2c_raw = t_w2c_raw[:length]
    visible_go_w, visible_transl_w = camera_mano_params_to_world(
        runtime,
        global_orient_c,
        transl_c,
        hand_pose,
        betas,
        t_w2c_raw,
    )
    visible_go_c0, visible_transl_c0 = world_mano_params_to_c0(
        visible_go_w, visible_transl_w, t_w2c_raw[0]
    )

    bbox_mask = torch.as_tensor(
        sample.get("mask", {}).get(
            "has_bbx_mask", torch.ones(length, 2, dtype=torch.bool)
        )
    ).bool()
    if bbox_mask.ndim == 3 and bbox_mask.shape[0] == 1:
        bbox_mask = bbox_mask[0]
    bbox_mask = bbox_mask[:length]
    feature_mask = torch.as_tensor(
        sample.get("mask", {}).get("has_f_imgseq_mask", bbox_mask)
    ).bool()
    if feature_mask.ndim == 3 and feature_mask.shape[0] == 1:
        feature_mask = feature_mask[0]
    feature_mask = feature_mask[:length]
    if feature_mask.ndim == 1:
        feature_mask = feature_mask[:, None].expand(length, 2)
    regression_finite_mask = (
        torch.isfinite(global_orient_c).all(dim=-1)
        & torch.isfinite(transl_c).all(dim=-1)
        & torch.isfinite(hand_pose).all(dim=-1)
        & torch.isfinite(betas).all(dim=-1)
        & torch.isfinite(visible_go_c0).all(dim=-1)
        & torch.isfinite(visible_transl_c0).all(dim=-1)
    )
    condition_mask = bbox_mask & feature_mask
    anchor_mask = condition_mask & regression_finite_mask
    requested_missing_mask = ~condition_mask
    segments = regression_missing_segments(condition_mask)

    pred_joints_w = torch.full((length, 2, 21, 3), float("nan"), dtype=torch.float32)
    pred_verts_w = torch.full((length, 2, 778, 3), float("nan"), dtype=torch.float32)
    pred_transl_w = torch.full((length, 2, 3), float("nan"), dtype=torch.float32)
    valid_mask = torch.zeros(length, 2, dtype=torch.bool)
    target_mask = torch.zeros(length, 2, dtype=torch.bool)
    output_go_c0 = torch.full((length, 2, 3), float("nan"))
    output_transl_c0 = torch.full((length, 2, 3), float("nan"))
    output_pose = torch.full((length, 2, 45), float("nan"))
    output_betas = torch.full((length, 2, 10), float("nan"))
    segment_rows: list[dict[str, Any]] = []

    for segment in segments:
        start = int(segment["start"])
        end = int(segment["end_exclusive"])
        side_index = int(segment["side_index"])
        left_anchor = nearest_left_condition_anchor(anchor_mask, start, side_index)
        right_anchor = nearest_right_condition_anchor(anchor_mask, end, side_index)
        anchor_mode = (
            "left"
            if left_anchor is not None
            else "right" if right_anchor is not None else None
        )
        anchor_index = left_anchor if anchor_mode == "left" else right_anchor
        rollout_start = left_anchor + 1 if anchor_mode == "left" else start
        rollout_end = end
        status = "ok"
        reason: str | None = None
        if not (0 <= start < end <= length and side_index in (0, 1)):
            status = "skipped"
            reason = "invalid_or_edge_segment"
        elif anchor_index is None:
            status = "skipped"
            reason = "no_temporal_yolo_valid_anchor"
        else:
            anchor_values = torch.cat(
                (
                    visible_go_c0[anchor_index, side_index],
                    visible_transl_c0[anchor_index, side_index],
                )
            )
            if motion_representation in (
                PREV_LOCAL_REPRESENTATION,
                PREV_GO_ABS_TRANSL_REPRESENTATION,
            ):
                motion_start = rollout_start if anchor_mode == "left" else start + 1
                motion_end = end if anchor_mode == "left" else anchor_index + 1
                motion_values = (
                    orientation_motion[motion_start:motion_end, side_index].flatten(),
                    translation_motion[motion_start:motion_end, side_index].flatten(),
                )
            elif anchor_mode == "left":
                motion_values = (
                    orientation_motion[anchor_index:end, side_index].flatten(),
                    translation_motion[rollout_start:end, side_index].flatten(),
                )
            else:
                motion_values = (
                    orientation_motion[start : anchor_index + 1, side_index].flatten(),
                    translation_motion[
                        start + 1 : anchor_index + 1, side_index
                    ].flatten(),
                )
            source_values = torch.cat(
                (
                    hand_pose[rollout_start:end, side_index].flatten(),
                    betas[rollout_start:end, side_index].flatten(),
                    *motion_values,
                )
            )
            if not torch.isfinite(anchor_values).all():
                status = "skipped"
                reason = f"nonfinite_{anchor_mode}_anchor"
            elif not torch.isfinite(source_values).all():
                status = "skipped"
                reason = "nonfinite_regression_c0_features"

        if status == "ok":
            if motion_representation == PREV_LOCAL_REPRESENTATION:
                if anchor_mode == "left":
                    go_c0, transl_c0 = rollout_prev_local_from_left_no_post(
                        orientation_motion,
                        translation_motion,
                        anchor_index,
                        rollout_start,
                        end,
                        side_index,
                        visible_go_c0[anchor_index, side_index],
                        visible_transl_c0[anchor_index, side_index],
                    )
                else:
                    go_c0, transl_c0 = rollout_prev_local_from_right_no_post(
                        orientation_motion,
                        translation_motion,
                        anchor_index,
                        start,
                        end,
                        side_index,
                        visible_go_c0[anchor_index, side_index],
                        visible_transl_c0[anchor_index, side_index],
                    )
            elif motion_representation == PREV_GO_ABS_TRANSL_REPRESENTATION:
                if anchor_mode == "left":
                    go_c0, transl_c0 = rollout_prev_go_abs_transl_from_left_no_post(
                        orientation_motion,
                        translation_motion,
                        anchor_index,
                        rollout_start,
                        end,
                        side_index,
                        visible_go_c0[anchor_index, side_index],
                    )
                else:
                    go_c0, transl_c0 = rollout_prev_go_abs_transl_from_right_no_post(
                        orientation_motion,
                        translation_motion,
                        anchor_index,
                        start,
                        end,
                        side_index,
                        visible_go_c0[anchor_index, side_index],
                    )
            elif motion_representation == ABS_GO_ABS_TRANSL_REPRESENTATION:
                go_c0 = orientation_motion[rollout_start:end, side_index].clone()
                transl_c0 = translation_motion[rollout_start:end, side_index].clone()
            elif anchor_mode == "left":
                go_c0 = rebase_delta_orient_no_post(
                    orientation_motion,
                    anchor_index,
                    rollout_start,
                    end,
                    side_index,
                    visible_go_c0[anchor_index, side_index],
                )
                transl_c0 = integrate_transl_vel_no_post(
                    translation_motion,
                    rollout_start,
                    end,
                    side_index,
                    visible_transl_c0[anchor_index, side_index],
                )
            else:
                go_c0 = rebase_delta_orient_from_right_no_post(
                    orientation_motion,
                    anchor_index,
                    start,
                    end,
                    side_index,
                    visible_go_c0[anchor_index, side_index],
                )
                transl_c0 = reverse_integrate_transl_vel_no_post(
                    translation_motion,
                    anchor_index,
                    start,
                    end,
                    side_index,
                    visible_transl_c0[anchor_index, side_index],
                )
            side = ("left", "right")[side_index]
            go_w, transl_w = c0_mano_params_to_world(
                go_c0[:, None], transl_c0[:, None], t_w2c_raw[0]
            )
            joints_w, verts_w = runtime.geometry(
                side,
                go_w[:, 0],
                hand_pose[rollout_start:end, side_index],
                betas[rollout_start:end, side_index],
            )
            joints_w = joints_w + transl_w[:, 0, None]
            verts_w = verts_w + transl_w[:, 0, None]
            pred_joints_w[rollout_start:end, side_index] = joints_w
            pred_verts_w[rollout_start:end, side_index] = verts_w
            pred_transl_w[rollout_start:end, side_index] = transl_w[:, 0]
            output_go_c0[rollout_start:end, side_index] = go_c0
            output_transl_c0[rollout_start:end, side_index] = transl_c0
            output_pose[rollout_start:end, side_index] = hand_pose[
                rollout_start:end, side_index
            ]
            output_betas[rollout_start:end, side_index] = betas[
                rollout_start:end, side_index
            ]
            valid_mask[rollout_start:end, side_index] = True
            target_mask[start:end, side_index] = True

        segment_rows.append(
            {
                "start": start,
                "end_exclusive": end,
                "side_index": side_index,
                "anchor_mode": anchor_mode,
                "left_anchor": left_anchor,
                "requested_left_anchor": start - 1,
                "right_anchor": right_anchor,
                "requested_right_anchor": end,
                "rollout_start": rollout_start,
                "rollout_end_exclusive": rollout_end,
                "anchor_search_distance": (
                    start - 1 - left_anchor
                    if anchor_mode == "left"
                    else right_anchor - end if anchor_mode == "right" else None
                ),
                "rollout_length": end - rollout_start,
                "target_length": end - start,
                "right_anchor_used": anchor_mode == "right",
                "status": status,
                "reason": reason,
            }
        )

    payload = {
        "pred_joints_w": pred_joints_w,
        "pred_verts_w": pred_verts_w,
        "pred_transl_w": pred_transl_w,
        "prediction_valid_mask": valid_mask,
        "prediction_target_mask": target_mask,
        "prediction_requested_mask": requested_missing_mask,
        "pred_mano_params_c0_missing_only": {
            "hand_pose": output_pose,
            "betas": output_betas,
            "global_orient": output_go_c0,
            "transl": output_transl_c0,
        },
        "protocol": {
            "name": "regression_c0_nearest_temporal_anchor_no_post_correction",
            "version": PROTOCOL_VERSION,
            "source": "decode_dict C0 motion with regression-visible anchors",
            "motion_representation": motion_representation,
            "orientation_field": orientation_motion_key,
            "translation_field": translation_motion_key,
            "rollout_slots": (
                "each maximal regression-missing run uses the nearest earlier "
                "YOLO-valid regression anchor, or the nearest later anchor as a fallback"
            ),
            "target_definition": (
                "not active (has_bbx_mask and has_f_imgseq_mask) after strict-clear"
            ),
            "scored_slots": "successfully emitted regression-missing hand-frames",
            "orientation": (
                "adjacent previous-root rotations are composed sequentially for "
                "cam0_prev_local_delta and cam0_prev_go_abs_transl; absolute GO is "
                "decoded directly; legacy relative-c0 rotations are rebased"
            ),
            "translation": (
                "previous-root-local deltas are rotated by the previous root before "
                "accumulation for cam0_prev_local_delta; transl_c0 is decoded directly "
                "for absolute-translation representations; legacy transl_vel_c0 is "
                "summed; the later-anchor fallback exactly inverts relative fields"
            ),
            "absolute_translation_output": (
                "integrated c0 MANO translation parameter inverted to the checkpoint's "
                "world MANO parameter convention"
            ),
            "right_endpoint_correction": False,
            "right_anchor_fallback": True,
            "shape_policy": "per-frame regression betas",
        },
        "segments": segment_rows,
        "source_prediction_path": str(source_prediction_path.resolve()),
    }
    minimal_sample = {
        "length": length,
        "meta": sample.get("meta", {}),
        "source_sample_path": str(sample_path.resolve()),
        "c0_infill_rollout_mask": valid_mask,
        "c0_infill_missing_mask": target_mask,
        "c0_infill_requested_missing_mask": requested_missing_mask,
    }
    metadata = {
        "seq": seq,
        "protocol_version": PROTOCOL_VERSION,
        "motion_representation": motion_representation,
        "source_sample": str(sample_path.resolve()),
        "source_prediction": str(source_prediction_path.resolve()),
        "output_prediction": str(output_path.resolve()),
        "target_definition": (
            "not active (has_bbx_mask and has_f_imgseq_mask) after strict-clear"
        ),
        "selected_hand_frames": int(requested_missing_mask.sum().item()),
        "emitted_hand_frames": int(target_mask.sum().item()),
        "rollout_hand_frames": int(valid_mask.sum().item()),
        "segments": len(segment_rows),
        "emitted_segments": sum(item["status"] == "ok" for item in segment_rows),
        "segment_details": segment_rows,
        "skipped_segments": [item for item in segment_rows if item["status"] != "ok"],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    torch.save(minimal_sample, output_dir / "sample.pt")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[write] seq_{seq} emitted={metadata['emitted_hand_frames']}/"
        f"{metadata['selected_hand_frames']}",
        flush=True,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build HOT3D infill predictions from the nearest earlier YOLO-valid "
            "regression anchor, falling back to the nearest later anchor for "
            "leading missing runs. Supports adjacent previous-root local motion "
            "and absolute translation, absolute C0 roots, and legacy relative-c0 "
            "velocity without endpoint correction."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset", default="hot3d")
    parser.add_argument("--split", default="test")
    parser.add_argument("--case-field", default="seq")
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--source-prediction-name", default="ours_infill_all")
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    parser.add_argument(
        "--output-prediction-name", default="ours_regression_c0_no_post"
    )
    parser.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument(
        "--seq",
        nargs="+",
        help="Optional sequence ids to build, for example --seq 240 83 216.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Do not overwrite the run-level summary for a subset build.",
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")

    manifest = load_json(args.manifest)
    rows = list(manifest["sequences"])
    if args.seq:
        requested_seqs = {
            (
                str(value).removeprefix("seq_")
                if args.case_field == "seq"
                else str(value)
            )
            for value in args.seq
        }
        available_seqs = {manifest_case_id(row, args.case_field) for row in rows}
        unknown_seqs = sorted(requested_seqs - available_seqs)
        if unknown_seqs:
            raise KeyError(f"Sequences are absent from manifest: {unknown_seqs}")
        rows = [
            row
            for row in rows
            if manifest_case_id(row, args.case_field) in requested_seqs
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
            source_run=args.source_run,
            source_prediction_name=args.source_prediction_name,
            output_run=args.output_run,
            output_prediction_name=args.output_prediction_name,
            runtime=runtime,
            force=args.force,
            dataset=args.dataset,
            split=args.split,
            case_field=args.case_field,
        )
        for row in rows
    ]
    summary = {
        "protocol": "regression_c0_nearest_temporal_anchor_no_post_correction",
        "protocol_version": PROTOCOL_VERSION,
        "target_definition": (
            "not active (has_bbx_mask and has_f_imgseq_mask) after strict-clear"
        ),
        "manifest": str(args.manifest.resolve()),
        "dataset": args.dataset,
        "split": args.split,
        "case_field": args.case_field,
        "source_run": str(args.source_run.resolve()),
        "output_run": str(args.output_run.resolve()),
        "sequence_count": len(results),
        "selected_hand_frames": sum(
            int(row["selected_hand_frames"]) for row in results
        ),
        "emitted_hand_frames": sum(int(row["emitted_hand_frames"]) for row in results),
        "rollout_hand_frames": sum(int(row["rollout_hand_frames"]) for row in results),
        "segments": sum(int(row["segments"]) for row in results),
        "emitted_segments": sum(int(row["emitted_segments"]) for row in results),
    }
    if not args.no_summary:
        summary_path = (
            args.output_run / f"c0_infill_no_post_summary_shard{args.shard_index}.json"
        )
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
