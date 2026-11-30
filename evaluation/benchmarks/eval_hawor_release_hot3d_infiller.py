#!/usr/bin/env python3
"""Evaluate the released HaWoR infiller on HaWoR's native HOT3D export.

This is an infiller-only controlled experiment.  The visible MANO parameters
always come from HOT3D GT (``anno.pth``).  They are transformed to camera space
with the HOT3D GT camera, then transformed back to world space with either:

* ``gt``: the same HOT3D GT camera; or
* ``hawor_slam``: HaWoR's released ``hawor_slam_w_scale_*.npz`` trajectory.

That 2-way camera switch tests the otherwise undocumented ambiguity in the
paper's Table 4(b) without mixing in errors from the HaWoR image regressor.
The missing mask follows HaWoR's released HOT3D oracle detector: a hand is
visible when at least two projected MANO21 joints lie inside the image.

The script evaluates Last Pose, LERP, and the released infiller checkpoint.  It
reports both the paper's 100-frame slicing interpretation and the per-gap
missing-only protocol used by our local infill comparison.  The released code
does not include the exact Table 4(b) evaluator, so the protocols are named
explicitly instead of claiming bit-exact reproduction.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import joblib
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HAWOR_ROOT = Path(
    "/inspire/hdd/project/robot-dna/ky26130/HaWoR"
)
DEFAULT_VIDEO_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_testset_export"
)
DEFAULT_OUTPUT_ROOT = ROOT / "reports/hawor_release_hot3d_infiller"
SIDES = ("left", "right")
SIDE_TO_INDEX = {side: index for index, side in enumerate(SIDES)}
METHOD_LABELS = {
    "last_pose": "Last Pose",
    "lerp": "LERP",
    "proposed": "Proposed infiller",
}


# HaWoR still references aliases removed in NumPy 2.
for _alias, _replacement in {
    "float_": np.float64,
    "complex_": np.complex128,
    "bool": np.bool_,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "str": str,
    "long": int,
}.items():
    if _alias not in np.__dict__:
        setattr(np, _alias, _replacement)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Infiller-only HaWoR HOT3D evaluation with GT MANO inputs and an "
            "explicit GT-vs-HaWoR-SLAM camera switch."
        )
    )
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument(
        "--weight",
        type=Path,
        help="Defaults to <hawor-root>/weights/hawor/checkpoints/infiller.pt.",
    )
    parser.add_argument(
        "--camera-source",
        choices=("gt", "hawor_slam"),
        default="gt",
        help=(
            "World transform applied to the GT camera-frame MANO inputs. "
            "hawor_slam requires released SLAM npz caches."
        ),
    )
    parser.add_argument(
        "--slam-root",
        type=Path,
        help=(
            "Optional root containing <video>/SLAM or <video>/preprocess/SLAM. "
            "Without it, caches are searched below --video-root."
        ),
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(METHOD_LABELS),
        default=list(METHOD_LABELS),
    )
    parser.add_argument(
        "--hand",
        choices=("right", "left", "both"),
        default="right",
        help="The released HOT3D evaluator scores right hand only.",
    )
    parser.add_argument("--video", action="append")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--metric-chunk-length", type=int, default=100)
    parser.add_argument(
        "--mano-chunk-length",
        type=int,
        default=512,
        help="Chunk size used only for MANO decoding memory control.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Check native data/camera files without loading MANO or the infiller.",
    )
    return parser.parse_args()


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    for name in ("hawor_root", "video_root", "output_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.weight is None:
        args.weight = args.hawor_root / "weights/hawor/checkpoints/infiller.pt"
    else:
        args.weight = args.weight.expanduser().resolve()
    if args.slam_root is not None:
        args.slam_root = args.slam_root.expanduser().resolve()
    if args.horizon <= 1:
        raise ValueError("--horizon must be greater than 1")
    if args.metric_chunk_length <= 1:
        raise ValueError("--metric-chunk-length must be greater than 1")
    if args.mano_chunk_length <= 0:
        raise ValueError("--mano-chunk-length must be positive")
    args.methods = list(dict.fromkeys(args.methods))
    return args


def selected_videos(
    video_root: Path,
    requested: list[str] | None,
    max_videos: int | None,
) -> list[str]:
    available = sorted(
        path.parent.name for path in video_root.glob("*/anno.pth")
    )
    if requested is None:
        selected = available
    else:
        missing = sorted(set(requested) - set(available))
        if missing:
            raise FileNotFoundError(f"Unknown HaWoR HOT3D videos: {missing}")
        selected = list(dict.fromkeys(requested))
    if max_videos is not None:
        selected = selected[:max_videos]
    if not selected:
        raise ValueError("No HOT3D videos selected")
    return selected


def image_paths(video_dir: Path) -> list[Path]:
    paths = sorted((video_dir / "extracted_images").glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(video_dir / "extracted_images/*.jpg")
    return paths


def load_gt_parameters(video_dir: Path, length: int) -> dict[str, np.ndarray]:
    annotations = joblib.load(video_dir / "anno.pth")
    values = {
        "rot": torch.stack([annotations["rot_l"], annotations["rot_r"]]),
        "trans": torch.stack(
            [annotations["trans_l"], annotations["trans_r"]]
        ),
        "hand_pose": torch.stack(
            [annotations["pose_l"], annotations["pose_r"]]
        ),
        "betas": torch.stack(
            [annotations["betas_l"], annotations["betas_r"]]
        ),
    }
    result: dict[str, np.ndarray] = {}
    for key, value in values.items():
        if value.shape[1] < length:
            raise ValueError(
                f"{video_dir.name}: anno {key} has {value.shape[1]} frames, "
                f"but images have {length}"
            )
        result[key] = value[:, :length].float().cpu().numpy().astype(np.float32)
    result["exists"] = np.any(result["rot"] != 0.0, axis=-1)
    return result


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return device


def install_hawor_imports(
    hawor_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    root_text = str(hawor_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    if device.type == "cpu":
        # Released MANO helpers call .cuda() unconditionally.
        torch.nn.Module.cuda = lambda module, device=None: module  # type: ignore[method-assign]
        torch.Tensor.cuda = (  # type: ignore[method-assign]
            lambda tensor, device=None, non_blocking=False: tensor
        )

    from hawor.utils.process import run_mano, run_mano_left
    from hawor.utils.rotation import (
        angle_axis_to_rotation_matrix,
        rotation_matrix_to_angle_axis,
    )
    from infiller.lib.model.network import TransformerModel
    from lib.eval_utils.custom_utils import (
        algin_cam_traj_wo_scale,
        cam2world_convert,
        load_gt_cam,
        load_slam_cam,
    )
    from lib.eval_utils.eval_utils import (
        align_pcl,
        batch_compute_similarity_transform_torch,
    )
    from lib.eval_utils.filling_utils import (
        filling_postprocess,
        filling_preprocess,
    )

    return {
        "run_mano": run_mano,
        "run_mano_left": run_mano_left,
        "angle_axis_to_rotation_matrix": angle_axis_to_rotation_matrix,
        "rotation_matrix_to_angle_axis": rotation_matrix_to_angle_axis,
        "TransformerModel": TransformerModel,
        "algin_cam_traj_wo_scale": algin_cam_traj_wo_scale,
        "cam2world_convert": cam2world_convert,
        "load_gt_cam": load_gt_cam,
        "load_slam_cam": load_slam_cam,
        "align_pcl": align_pcl,
        "batch_compute_similarity_transform_torch": (
            batch_compute_similarity_transform_torch
        ),
        "filling_postprocess": filling_postprocess,
        "filling_preprocess": filling_preprocess,
    }


def mano_runner_for_side(
    side: str,
    runtime: dict[str, Any],
) -> Callable[..., dict[str, torch.Tensor]]:
    return runtime["run_mano_left" if side == "left" else "run_mano"]


def decode_joints(
    parameters: dict[str, np.ndarray],
    runtime: dict[str, Any],
    chunk_length: int,
) -> torch.Tensor:
    length = parameters["trans"].shape[1]
    output = torch.empty((2, length, 21, 3), dtype=torch.float32)
    for side_index, side in enumerate(SIDES):
        runner = mano_runner_for_side(side, runtime)
        chunks: list[torch.Tensor] = []
        for start in range(0, length, chunk_length):
            end = min(length, start + chunk_length)
            decoded = runner(
                torch.from_numpy(parameters["trans"][side_index : side_index + 1, start:end]),
                torch.from_numpy(parameters["rot"][side_index : side_index + 1, start:end]),
                torch.from_numpy(parameters["hand_pose"][side_index : side_index + 1, start:end]),
                betas=torch.from_numpy(parameters["betas"][side_index : side_index + 1, start:end]),
            )
            chunks.append(decoded["joints"][0].detach().cpu().float())
        output[side_index] = torch.cat(chunks, dim=0)
    return output


def gt_visibility(
    *,
    video_dir: Path,
    video_root: Path,
    video: str,
    gt_parameters: dict[str, np.ndarray],
    gt_joints_w: torch.Tensor,
    runtime: dict[str, Any],
    length: int,
) -> tuple[np.ndarray, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    r_w2c, t_w2c, r_c2w, t_c2w = runtime["load_gt_cam"](
        str(video_root), video
    )
    r_w2c = r_w2c[:length].float().cpu()
    t_w2c = t_w2c[:length].float().cpu()
    r_c2w = r_c2w[:length].float().cpu()
    t_c2w = t_c2w[:length].float().cpu()
    if r_w2c.shape[0] != length:
        raise ValueError(
            f"{video}: GT camera has {r_w2c.shape[0]} frames, expected {length}"
        )

    first_image = cv2.imread(str(image_paths(video_dir)[0]))
    if first_image is None:
        raise FileNotFoundError("Cannot read first HOT3D image")
    height, width = first_image.shape[:2]
    focal = float((video_dir / "focal.txt").read_text().strip())
    intrinsic = torch.tensor(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )

    joints_c = (
        torch.einsum("tij,htnj->htni", r_w2c, gt_joints_w)
        + t_w2c[None, :, None]
    )
    homogeneous = torch.einsum("ij,htnj->htni", intrinsic, joints_c)
    projected = homogeneous[..., :2] / homogeneous[..., 2:3]
    inside = (
        (projected[..., 0] >= 0)
        & (projected[..., 0] < width)
        & (projected[..., 1] >= 0)
        & (projected[..., 1] < height)
    )
    visible = (inside.sum(dim=-1) >= 2).cpu().numpy()
    visible &= gt_parameters["exists"]
    return visible, (r_w2c, t_w2c, r_c2w, t_c2w)


def slam_candidate_paths(
    *,
    video_root: Path,
    video: str,
    slam_root: Path | None,
    start: int,
    end: int,
) -> list[Path]:
    filename = f"hawor_slam_w_scale_{start}_{end}.npz"
    roots: list[Path] = []
    if slam_root is not None:
        roots.extend(
            [
                slam_root / video / "preprocess/SLAM",
                slam_root / video / "SLAM",
                slam_root / video,
                slam_root,
            ]
        )
    video_dir = video_root / video
    roots.extend(
        [
            video_dir / "preprocess/SLAM",
            video_dir / "SLAM",
        ]
    )
    result: list[Path] = []
    for root in roots:
        candidate = root / filename
        if candidate not in result:
            result.append(candidate)
    return result


def required_slam_paths(
    *,
    video_root: Path,
    video: str,
    slam_root: Path | None,
    length: int,
) -> tuple[list[Path], list[list[Path]]]:
    found: list[Path] = []
    missing: list[list[Path]] = []
    for start in range(0, length, 1000):
        end = min(length, start + 1000)
        candidates = slam_candidate_paths(
            video_root=video_root,
            video=video,
            slam_root=slam_root,
            start=start,
            end=end,
        )
        selected = next((path for path in candidates if path.is_file()), None)
        if selected is None:
            missing.append(candidates)
        else:
            found.append(selected)
    return found, missing


def load_aligned_slam_camera(
    *,
    video_root: Path,
    video: str,
    slam_root: Path | None,
    gt_camera: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    runtime: dict[str, Any],
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    paths, missing = required_slam_paths(
        video_root=video_root,
        video=video,
        slam_root=slam_root,
        length=length,
    )
    if missing:
        searched = "\n".join(
            f"  chunk {index}: " + ", ".join(str(path) for path in choices)
            for index, choices in enumerate(missing)
        )
        raise FileNotFoundError(
            f"{video}: missing HaWoR SLAM caches. Searched:\n{searched}"
        )

    _, _, gt_r_c2w, gt_t_c2w = gt_camera
    rotations: list[torch.Tensor] = []
    translations: list[torch.Tensor] = []
    for path in paths:
        stem_parts = path.stem.rsplit("_", 2)
        start, end = int(stem_parts[-2]), int(stem_parts[-1])
        _, _, r_c2w, t_c2w = runtime["load_slam_cam"](str(path))
        expected = end - start
        if len(r_c2w) != expected:
            raise ValueError(
                f"{path}: SLAM length {len(r_c2w)} != expected {expected}"
            )
        _, _, r_c2w, t_c2w = runtime["algin_cam_traj_wo_scale"](
            r_c2w.float().cpu(),
            t_c2w.float().cpu(),
            gt_r_c2w[start:end],
            gt_t_c2w[start:end],
        )
        rotations.append(r_c2w.float().cpu())
        translations.append(t_c2w.float().cpu())
    return torch.cat(rotations)[:length], torch.cat(translations)[:length]


def camera_zero_wrist(
    *,
    side: str,
    root_camera: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    runtime: dict[str, Any],
    chunk_length: int,
) -> torch.Tensor:
    runner = mano_runner_for_side(side, runtime)
    length = len(root_camera)
    chunks: list[torch.Tensor] = []
    for start in range(0, length, chunk_length):
        end = min(length, start + chunk_length)
        zeros = torch.zeros((1, end - start, 3), dtype=torch.float32)
        output = runner(
            zeros,
            torch.from_numpy(root_camera[None, start:end]),
            torch.from_numpy(hand_pose[None, start:end]),
            betas=torch.from_numpy(betas[None, start:end]),
        )
        chunks.append(output["joints"][0, :, 0].detach().cpu().float())
    return torch.cat(chunks)


def gt_world_to_gt_camera_parameters(
    *,
    gt_parameters: dict[str, np.ndarray],
    gt_camera: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    runtime: dict[str, Any],
    chunk_length: int,
) -> dict[str, np.ndarray]:
    r_w2c, _, r_c2w, t_c2w = gt_camera
    length = gt_parameters["trans"].shape[1]
    output = {
        "trans": np.zeros((2, length, 3), dtype=np.float32),
        "rot": np.zeros((2, length, 3), dtype=np.float32),
        "hand_pose": gt_parameters["hand_pose"].copy(),
        "betas": gt_parameters["betas"].copy(),
    }
    to_matrix = runtime["angle_axis_to_rotation_matrix"]
    to_axis_angle = runtime["rotation_matrix_to_angle_axis"]
    identity = torch.eye(3, dtype=torch.float32)

    for side_index, side in enumerate(SIDES):
        root_world = torch.from_numpy(gt_parameters["rot"][side_index]).float()
        root_world_matrix = to_matrix(root_world)
        root_camera_matrix = torch.einsum(
            "tij,tjk->tik", r_w2c, root_world_matrix
        )
        root_camera = to_axis_angle(root_camera_matrix).cpu().numpy().astype(np.float32)
        wrist_zero_camera = camera_zero_wrist(
            side=side,
            root_camera=root_camera,
            hand_pose=gt_parameters["hand_pose"][side_index],
            betas=gt_parameters["betas"][side_index],
            runtime=runtime,
            chunk_length=chunk_length,
        )

        # Exact inverse of HaWoR's cam2world_convert parameter translation:
        # tw = Rc2w * tc + tc2w + (Rc2w - I) * wrist_zero_camera.
        correction = torch.einsum(
            "tij,tj->ti", r_c2w - identity, wrist_zero_camera
        )
        target = (
            torch.from_numpy(gt_parameters["trans"][side_index]).float()
            - t_c2w
            - correction
        )
        trans_camera = torch.einsum("tij,tj->ti", r_w2c, target)
        output["rot"][side_index] = root_camera
        output["trans"][side_index] = trans_camera.cpu().numpy().astype(np.float32)
    return output


def camera_to_world_parameters(
    *,
    camera_parameters: dict[str, np.ndarray],
    r_c2w: torch.Tensor,
    t_c2w: torch.Tensor,
    runtime: dict[str, Any],
) -> dict[str, np.ndarray]:
    length = camera_parameters["trans"].shape[1]
    output = {
        "trans": np.zeros((2, length, 3), dtype=np.float32),
        "rot": np.zeros((2, length, 3), dtype=np.float32),
        "hand_pose": np.zeros((2, length, 45), dtype=np.float32),
        "betas": np.zeros((2, length, 10), dtype=np.float32),
    }
    to_matrix = runtime["angle_axis_to_rotation_matrix"]
    for side_index, side in enumerate(SIDES):
        root = torch.from_numpy(camera_parameters["rot"][side_index]).float()
        pose = torch.from_numpy(
            camera_parameters["hand_pose"][side_index]
        ).float().reshape(length, 15, 3)
        data_camera = {
            "init_root_orient": to_matrix(root).unsqueeze(0),
            "init_hand_pose": to_matrix(pose).unsqueeze(0),
            "init_betas": torch.from_numpy(
                camera_parameters["betas"][side_index : side_index + 1]
            ).float(),
            "init_trans": torch.from_numpy(
                camera_parameters["trans"][side_index : side_index + 1]
            ).float(),
        }
        world = runtime["cam2world_convert"](
            r_c2w, t_c2w, data_camera, side
        )
        output["trans"][side_index] = world["init_trans"][0].cpu().numpy()
        output["rot"][side_index] = world["init_root_orient"][0].cpu().numpy()
        output["hand_pose"][side_index] = (
            world["init_hand_pose"][0].reshape(length, 45).cpu().numpy()
        )
        output["betas"][side_index] = world["init_betas"][0].cpu().numpy()
    return output


def parameter_roundtrip_audit(
    reconstructed: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    exists: np.ndarray,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for key in ("trans", "hand_pose", "betas"):
        diff = np.abs(reconstructed[key] - target[key])
        result[f"{key}_max_abs"] = float(diff[exists].max(initial=0.0))
    # Axis-angle itself is discontinuous at pi; report matrix error elsewhere
    # only through decoded geometry, and keep this value as a diagnostic.
    orient_diff = np.abs(reconstructed["rot"] - target["rot"])
    result["rot_axis_angle_max_abs"] = float(
        orient_diff[exists].max(initial=0.0)
    )
    return result


def contiguous_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    indices = np.flatnonzero(mask)
    if len(indices) == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    groups = np.split(indices, breaks)
    return [(int(group[0]), int(group[-1]) + 1) for group in groups]


def select_release_window(
    *,
    visible: np.ndarray,
    side_index: int,
    start: int,
    end: int,
    horizon: int,
) -> tuple[int, int, int, int] | None:
    left = np.flatnonzero(visible[side_index, :start])
    right = np.flatnonzero(visible[side_index, end:])
    if len(left) == 0 or len(right) == 0:
        return None
    left_anchor = int(left[-1])
    right_anchor = int(end + right[0])
    lower = max(0, right_anchor - horizon + 1)
    common = np.flatnonzero(visible[:, lower:start].all(axis=0)) + lower
    if len(common) == 0:
        return None
    window_start = int(common[-1])
    window_end = min(visible.shape[1], window_start + horizon)
    if right_anchor >= window_end:
        return None
    if any(visible[side, window_start:window_end].sum() < 2 for side in range(2)):
        return None
    return window_start, window_end, left_anchor, right_anchor


def build_infiller_model(
    *,
    weight: Path,
    runtime: dict[str, Any],
    device: torch.device,
    horizon: int,
) -> torch.nn.Module:
    checkpoint = torch.load(weight, map_location=device, weights_only=False)
    checkpoint_horizon = int(checkpoint.get("horizon", horizon))
    if checkpoint_horizon != horizon:
        raise ValueError(
            f"Checkpoint horizon={checkpoint_horizon}, requested horizon={horizon}"
        )
    model = runtime["TransformerModel"](
        seq_len=horizon,
        input_dim=218,
        d_model=int(checkpoint.get("d_model", 384)),
        nhead=int(checkpoint.get("nhead", 8)),
        d_hid=int(checkpoint.get("d_hid", 2048)),
        nlayers=int(checkpoint.get("nlayers", 8)),
        dropout=0.05,
        out_dim=218,
        masked_attention_stage=True,
    ).to(device)
    model.load_state_dict(checkpoint["transformer_encoder_state_dict"])
    return model.eval()


def last_pose_fill(
    parameters: dict[str, np.ndarray],
    valid: np.ndarray,
) -> dict[str, np.ndarray]:
    output = {key: value.copy() for key, value in parameters.items()}
    for side_index in range(2):
        last_valid: int | None = None
        for frame in range(valid.shape[1]):
            if valid[side_index, frame]:
                last_valid = frame
            elif last_valid is not None:
                for key in output:
                    output[key][side_index, frame] = output[key][
                        side_index, last_valid
                    ]
    return output


def run_window(
    *,
    parameters: dict[str, np.ndarray],
    valid: np.ndarray,
    methods: Iterable[str],
    model: torch.nn.Module | None,
    runtime: dict[str, Any],
    device: torch.device,
    horizon: int,
) -> dict[str, dict[str, np.ndarray]]:
    filling_item = {key: value.copy() for key, value in parameters.items()}
    filling_item["valid"] = valid.copy()
    filling_input, transform = runtime["filling_preprocess"](filling_item)
    original_length = int(len(filling_input))
    if original_length > horizon:
        raise ValueError(f"Infiller window {original_length} exceeds {horizon}")

    result: dict[str, dict[str, np.ndarray]] = {}
    if "last_pose" in methods:
        result["last_pose"] = last_pose_fill(parameters, valid)
    if "lerp" in methods:
        lerp_tensor = torch.from_numpy(filling_input).float().reshape(
            original_length, 2, -1
        )
        result["lerp"] = runtime["filling_postprocess"](
            lerp_tensor, transform
        )
    if "proposed" in methods:
        if model is None:
            raise RuntimeError("Proposed method requested without infiller model")
        model_input = (
            torch.from_numpy(filling_input).float().unsqueeze(1).to(device)
        )
        if original_length < horizon:
            padding = model_input[-1:].repeat(horizon - original_length, 1, 1)
            model_input = torch.cat((model_input, padding), dim=0)
            valid_padded = np.concatenate(
                (
                    valid,
                    np.ones((2, horizon - original_length), dtype=bool),
                ),
                axis=1,
            )
        else:
            valid_padded = valid
        common_valid = torch.from_numpy(valid_padded.all(axis=0)).to(device)
        data_mask = torch.zeros(
            (horizon, 1, 1), dtype=model_input.dtype, device=device
        )
        data_mask[common_valid, 0, 0] = 1
        attention_mask = (~common_valid[None, None, None, :]).expand(
            1, 1, horizon, horizon
        )
        source_mask = torch.zeros(
            (horizon, horizon), dtype=torch.bool, device=device
        )
        prediction = model(
            model_input, source_mask, data_mask, attention_mask
        )
        prediction = (
            prediction.permute(1, 0, 2)
            .reshape(horizon, 2, -1)
            .detach()
            .cpu()[:original_length]
        )
        result["proposed"] = runtime["filling_postprocess"](
            prediction, transform
        )
    return result


def initialize_predictions(
    source_parameters: dict[str, np.ndarray],
    visible: np.ndarray,
    methods: Iterable[str],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    predictions = {
        method: {key: value.copy() for key, value in source_parameters.items()}
        for method in methods
    }
    valid = {method: visible.copy() for method in methods}
    return predictions, valid


def run_all_gaps(
    *,
    source_parameters: dict[str, np.ndarray],
    exists: np.ndarray,
    visible: np.ndarray,
    methods: list[str],
    selected_side_indices: list[int],
    model: torch.nn.Module | None,
    runtime: dict[str, Any],
    device: torch.device,
    horizon: int,
) -> tuple[
    dict[str, dict[str, np.ndarray]],
    dict[str, np.ndarray],
    list[dict[str, int]],
    dict[str, int],
]:
    predictions, prediction_valid = initialize_predictions(
        source_parameters, visible, methods
    )
    missing = exists & ~visible
    completed: list[dict[str, int]] = []
    skipped: defaultdict[str, int] = defaultdict(int)
    for side_index in selected_side_indices:
        for start, end in contiguous_segments(missing[side_index]):
            selected = select_release_window(
                visible=visible,
                side_index=side_index,
                start=start,
                end=end,
                horizon=horizon,
            )
            if selected is None:
                skipped["no_release_compatible_window"] += 1
                continue
            window_start, window_end, left_anchor, right_anchor = selected
            window_parameters = {
                key: value[:, window_start:window_end].copy()
                for key, value in source_parameters.items()
            }
            window_valid = visible[:, window_start:window_end].copy()
            with torch.inference_mode():
                outputs = run_window(
                    parameters=window_parameters,
                    valid=window_valid,
                    methods=methods,
                    model=model,
                    runtime=runtime,
                    device=device,
                    horizon=horizon,
                )
            local_start = start - window_start
            local_end = end - window_start
            for method, output in outputs.items():
                for key in predictions[method]:
                    predictions[method][key][side_index, start:end] = output[key][
                        side_index, local_start:local_end
                    ]
                prediction_valid[method][side_index, start:end] = True
            completed.append(
                {
                    "side_index": side_index,
                    "start": start,
                    "end_exclusive": end,
                    "length": end - start,
                    "left_anchor": left_anchor,
                    "right_anchor": right_anchor,
                    "window_start": window_start,
                    "window_end_exclusive": window_end,
                }
            )
    return predictions, prediction_valid, completed, dict(skipped)


def apply_alignment(
    *,
    gt_fit: torch.Tensor,
    pred_fit: torch.Tensor,
    pred_all: torch.Tensor,
    align_pcl: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    fixed_scale: bool = False,
) -> torch.Tensor:
    scale, rotation, translation = align_pcl(
        gt_fit.reshape(1, -1, 3),
        pred_fit.reshape(1, -1, 3),
        fixed_scale=fixed_scale,
    )
    return (
        scale[0] * torch.einsum("ij,tnj->tni", rotation[0], pred_all)
        + translation[0, None, None]
    )


def empty_metric_accumulator() -> dict[str, list[np.ndarray]]:
    return {name: [] for name in ("w", "wa", "pa", "rte")}


def add_aligned_metrics(
    *,
    accumulator: dict[str, list[np.ndarray]],
    gt: torch.Tensor,
    pred: torch.Tensor,
    gt_trans: torch.Tensor,
    pred_trans: torch.Tensor,
    fit_mask: torch.Tensor,
    score_mask: torch.Tensor,
    runtime: dict[str, Any],
) -> bool:
    # torch.flatnonzero is not available in the project pinned PyTorch.
    fit_indices = torch.nonzero(fit_mask, as_tuple=False).flatten()
    score_indices = torch.nonzero(score_mask, as_tuple=False).flatten()
    if len(fit_indices) == 0 or len(score_indices) == 0:
        return False
    first_indices = fit_indices[: min(2, len(fit_indices))]
    pred_score = pred[score_indices]
    gt_score = gt[score_indices]
    w_aligned = apply_alignment(
        gt_fit=gt[first_indices],
        pred_fit=pred[first_indices],
        pred_all=pred_score,
        align_pcl=runtime["align_pcl"],
    )
    wa_aligned = apply_alignment(
        gt_fit=gt[fit_indices],
        pred_fit=pred[fit_indices],
        pred_all=pred_score,
        align_pcl=runtime["align_pcl"],
    )
    accumulator["w"].append(
        torch.linalg.vector_norm(w_aligned - gt_score, dim=-1)
        .mean(dim=-1)
        .numpy()
        * 1000.0
    )
    accumulator["wa"].append(
        torch.linalg.vector_norm(wa_aligned - gt_score, dim=-1)
        .mean(dim=-1)
        .numpy()
        * 1000.0
    )
    pa_aligned = runtime["batch_compute_similarity_transform_torch"](
        pred_score, gt_score
    )
    accumulator["pa"].append(
        torch.linalg.vector_norm(pa_aligned - gt_score, dim=-1)
        .mean(dim=-1)
        .numpy()
        * 1000.0
    )

    # Match HaWoR compute_rte: align MANO global translations with SE(3),
    # then normalize each translation error by total GT path length.
    gt_root = gt_trans[fit_indices]
    pred_root = pred_trans[fit_indices]
    if len(gt_root) >= 2:
        _, rotation, translation = runtime["align_pcl"](
            gt_root[None], pred_root[None], fixed_scale=True
        )
        pred_score_root = (
            torch.einsum("ij,tj->ti", rotation[0], pred_trans[score_indices])
            + translation[0]
        )
        displacement = torch.linalg.vector_norm(
            gt_root[1:] - gt_root[:-1], dim=-1
        ).sum()
        if float(displacement) > 0:
            accumulator["rte"].append(
                (
                    torch.linalg.vector_norm(
                        pred_score_root - gt_trans[score_indices], dim=-1
                    )
                    / displacement
                    * 100.0
                ).numpy()
            )
    return True


def summarize_accumulator(
    accumulator: dict[str, list[np.ndarray]],
    windows: int,
) -> dict[str, float | int | None]:
    result: dict[str, float | int | None] = {"windows": windows}
    names = {
        "w": "w_mpjpe_mm",
        "wa": "wa_mpjpe_mm",
        "pa": "pa_mpjpe_mm",
        "rte": "rte_percent",
    }
    for short, name in names.items():
        values = (
            np.concatenate(accumulator[short])
            if accumulator[short]
            else np.empty((0,), dtype=np.float32)
        )
        result[name] = float(values.mean()) if len(values) else None
        result[f"{short}_frames"] = int(len(values))
        result[f"{short}_sum"] = float(values.sum())
    return result


def metric_side_indices(hand: str) -> list[int]:
    if hand == "both":
        return [0, 1]
    return [SIDE_TO_INDEX[hand]]


def evaluate_paper_chunks(
    *,
    gt_joints: torch.Tensor,
    pred_joints: torch.Tensor,
    gt_trans: torch.Tensor,
    pred_trans: torch.Tensor,
    exists: np.ndarray,
    visible: np.ndarray,
    pred_valid: np.ndarray,
    side_indices: list[int],
    chunk_length: int,
    score_missing_only: bool,
    runtime: dict[str, Any],
) -> dict[str, float | int | None]:
    accumulator = empty_metric_accumulator()
    windows = 0
    length = gt_joints.shape[1]
    for side_index in side_indices:
        completed_missing = exists[side_index] & ~visible[side_index] & pred_valid[side_index]
        for start in range(0, length, chunk_length):
            end = min(length, start + chunk_length)
            missing_chunk = completed_missing[start:end]
            if not missing_chunk.any():
                continue
            finite = np.isfinite(pred_joints[side_index, start:end].numpy()).all(
                axis=(-1, -2)
            )
            fit_np = exists[side_index, start:end] & pred_valid[side_index, start:end] & finite
            score_np = missing_chunk & finite if score_missing_only else fit_np
            if add_aligned_metrics(
                accumulator=accumulator,
                gt=gt_joints[side_index, start:end],
                pred=pred_joints[side_index, start:end],
                gt_trans=gt_trans[side_index, start:end],
                pred_trans=pred_trans[side_index, start:end],
                fit_mask=torch.from_numpy(fit_np),
                score_mask=torch.from_numpy(score_np),
                runtime=runtime,
            ):
                windows += 1
    return summarize_accumulator(accumulator, windows)


def evaluate_per_gap(
    *,
    gt_joints: torch.Tensor,
    pred_joints: torch.Tensor,
    gt_trans: torch.Tensor,
    pred_trans: torch.Tensor,
    completed_segments: list[dict[str, int]],
    pred_valid: np.ndarray,
    side_indices: list[int],
    runtime: dict[str, Any],
) -> dict[str, float | int | None]:
    allowed = set(side_indices)
    accumulator = empty_metric_accumulator()
    windows = 0
    for segment in completed_segments:
        side_index = int(segment["side_index"])
        if side_index not in allowed:
            continue
        start = int(segment["start"])
        end = int(segment["end_exclusive"])
        finite = np.isfinite(pred_joints[side_index, start:end].numpy()).all(
            axis=(-1, -2)
        )
        valid_np = pred_valid[side_index, start:end] & finite
        if not valid_np.all():
            continue
        mask = torch.ones(end - start, dtype=torch.bool)
        if add_aligned_metrics(
            accumulator=accumulator,
            gt=gt_joints[side_index, start:end],
            pred=pred_joints[side_index, start:end],
            gt_trans=gt_trans[side_index, start:end],
            pred_trans=pred_trans[side_index, start:end],
            fit_mask=mask,
            score_mask=mask,
            runtime=runtime,
        ):
            windows += 1
    return summarize_accumulator(accumulator, windows)


def evaluate_method(
    *,
    gt_joints: torch.Tensor,
    pred_joints: torch.Tensor,
    gt_trans: torch.Tensor,
    pred_trans: torch.Tensor,
    exists: np.ndarray,
    visible: np.ndarray,
    pred_valid: np.ndarray,
    completed_segments: list[dict[str, int]],
    side_indices: list[int],
    metric_chunk_length: int,
    runtime: dict[str, Any],
) -> dict[str, Any]:
    return {
        "paper100_full_invisible_chunks": evaluate_paper_chunks(
            gt_joints=gt_joints,
            pred_joints=pred_joints,
            gt_trans=gt_trans,
            pred_trans=pred_trans,
            exists=exists,
            visible=visible,
            pred_valid=pred_valid,
            side_indices=side_indices,
            chunk_length=metric_chunk_length,
            score_missing_only=False,
            runtime=runtime,
        ),
        "paper100_fit_full_score_missing": evaluate_paper_chunks(
            gt_joints=gt_joints,
            pred_joints=pred_joints,
            gt_trans=gt_trans,
            pred_trans=pred_trans,
            exists=exists,
            visible=visible,
            pred_valid=pred_valid,
            side_indices=side_indices,
            chunk_length=metric_chunk_length,
            score_missing_only=True,
            runtime=runtime,
        ),
        "per_gap_missing_only": evaluate_per_gap(
            gt_joints=gt_joints,
            pred_joints=pred_joints,
            gt_trans=gt_trans,
            pred_trans=pred_trans,
            completed_segments=completed_segments,
            pred_valid=pred_valid,
            side_indices=side_indices,
            runtime=runtime,
        ),
    }


def audit_video(
    *,
    video_root: Path,
    video: str,
    camera_source: str,
    slam_root: Path | None,
) -> dict[str, Any]:
    video_dir = video_root / video
    paths = image_paths(video_dir)
    row: dict[str, Any] = {
        "video": video,
        "frames": len(paths),
        "anno": str(video_dir / "anno.pth"),
        "head_pose": str(video_dir / "head_pose.pkl"),
        "ego_extrinsics": str(video_dir / "ego_extrinsics.pkl"),
    }
    for key in ("anno", "head_pose", "ego_extrinsics"):
        if not Path(row[key]).is_file():
            raise FileNotFoundError(row[key])
    if camera_source == "hawor_slam":
        found, missing = required_slam_paths(
            video_root=video_root,
            video=video,
            slam_root=slam_root,
            length=len(paths),
        )
        row["slam_paths"] = [str(path) for path in found]
        row["missing_slam_chunks"] = len(missing)
        row["slam_ready"] = not missing
    return row


def process_video(
    *,
    args: argparse.Namespace,
    video: str,
    runtime: dict[str, Any],
    device: torch.device,
    model: torch.nn.Module | None,
) -> dict[str, Any]:
    video_dir = args.video_root / video
    paths = image_paths(video_dir)
    length = len(paths)
    gt_parameters = load_gt_parameters(video_dir, length)
    gt_joints = decode_joints(
        gt_parameters, runtime, args.mano_chunk_length
    )
    visible, gt_camera = gt_visibility(
        video_dir=video_dir,
        video_root=args.video_root,
        video=video,
        gt_parameters=gt_parameters,
        gt_joints_w=gt_joints,
        runtime=runtime,
        length=length,
    )
    camera_parameters = gt_world_to_gt_camera_parameters(
        gt_parameters=gt_parameters,
        gt_camera=gt_camera,
        runtime=runtime,
        chunk_length=args.mano_chunk_length,
    )

    if args.camera_source == "gt":
        source_r_c2w, source_t_c2w = gt_camera[2], gt_camera[3]
    else:
        source_r_c2w, source_t_c2w = load_aligned_slam_camera(
            video_root=args.video_root,
            video=video,
            slam_root=args.slam_root,
            gt_camera=gt_camera,
            runtime=runtime,
            length=length,
        )
    source_parameters = camera_to_world_parameters(
        camera_parameters=camera_parameters,
        r_c2w=source_r_c2w,
        t_c2w=source_t_c2w,
        runtime=runtime,
    )
    roundtrip = (
        parameter_roundtrip_audit(
            source_parameters, gt_parameters, gt_parameters["exists"]
        )
        if args.camera_source == "gt"
        else None
    )

    side_indices = metric_side_indices(args.hand)
    predictions, prediction_valid, completed, skipped = run_all_gaps(
        source_parameters=source_parameters,
        exists=gt_parameters["exists"],
        visible=visible,
        methods=args.methods,
        selected_side_indices=side_indices,
        model=model,
        runtime=runtime,
        device=device,
        horizon=args.horizon,
    )

    method_results: dict[str, Any] = {}
    for method in args.methods:
        pred_joints = decode_joints(
            predictions[method], runtime, args.mano_chunk_length
        )
        method_results[method] = evaluate_method(
            gt_joints=gt_joints,
            pred_joints=pred_joints,
            gt_trans=torch.from_numpy(gt_parameters["trans"]),
            pred_trans=torch.from_numpy(predictions[method]["trans"]),
            exists=gt_parameters["exists"],
            visible=visible,
            pred_valid=prediction_valid[method],
            completed_segments=completed,
            side_indices=side_indices,
            metric_chunk_length=args.metric_chunk_length,
            runtime=runtime,
        )

    selected_exists = gt_parameters["exists"][side_indices]
    selected_missing = selected_exists & ~visible[side_indices]
    completed_frames = sum(int(row["length"]) for row in completed)
    return {
        "video": video,
        "frames": length,
        "hand": args.hand,
        "camera_source": args.camera_source,
        "gt_hand_frames": int(selected_exists.sum()),
        "gt_invisible_hand_frames": int(selected_missing.sum()),
        "gt_invisible_segments": sum(
            len(contiguous_segments(selected_missing[index]))
            for index in range(len(side_indices))
        ),
        "completed_segments": len(completed),
        "completed_missing_hand_frames": completed_frames,
        "skipped_segments": skipped,
        "gt_camera_roundtrip": roundtrip,
        "methods": method_results,
        "segments": completed,
    }


def aggregate_metric_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    methods = rows[0]["methods"].keys()
    result: dict[str, Any] = {}
    for method in methods:
        result[method] = {}
        protocols = rows[0]["methods"][method].keys()
        for protocol in protocols:
            metric_rows = [row["methods"][method][protocol] for row in rows]
            combined: dict[str, Any] = {
                "windows": sum(int(value["windows"]) for value in metric_rows)
            }
            for short, name in {
                "w": "w_mpjpe_mm",
                "wa": "wa_mpjpe_mm",
                "pa": "pa_mpjpe_mm",
                "rte": "rte_percent",
            }.items():
                count = sum(int(value[f"{short}_frames"]) for value in metric_rows)
                total = sum(float(value[f"{short}_sum"]) for value in metric_rows)
                combined[name] = total / count if count else None
                combined[f"{short}_frames"] = count
            result[method][protocol] = combined
    return result


def markdown_summary(summary: dict[str, Any]) -> str:
    lines = [
        "# HaWoR native HOT3D infiller-only evaluation",
        "",
        f"- Camera source: `{summary['camera_source']}`",
        f"- Camera transform: {summary['camera_transform']}",
        "- Hand source: HOT3D GT MANO transformed to GT camera space",
        f"- Evaluated hand: `{summary['hand']}`",
        f"- Videos: {summary['video_count']}",
        f"- Invisible gaps completed: {summary['completed_segments']}",
        f"- Invisible hand-frames completed: {summary['completed_missing_hand_frames']}",
        "",
        "The public release has no Table 4(b) evaluator. Protocol names below "
        "therefore state both the alignment-fit scope and scored frames.",
        "",
    ]
    protocol_titles = {
        "paper100_full_invisible_chunks": (
            "100-frame slices: fit and score all available frames in slices containing invisibility"
        ),
        "paper100_fit_full_score_missing": (
            "100-frame slices: fit full available trajectory, score invisible frames only"
        ),
        "per_gap_missing_only": (
            "Per-gap: fit and score each invisible gap independently"
        ),
    }
    for protocol, title in protocol_titles.items():
        lines.extend(
            [
                f"## {title}",
                "",
                "| Method | Frames | PA (mm) | W (mm) | WA (mm) | RTE (%) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for method, label in METHOD_LABELS.items():
            if method not in summary["aggregate"]:
                continue
            metrics = summary["aggregate"][method][protocol]

            def fmt(value: Any) -> str:
                return "N/A" if value is None else f"{float(value):.3f}"

            lines.append(
                f"| {label} | {metrics['w_frames']} | "
                f"{fmt(metrics['pa_mpjpe_mm'])} | "
                f"{fmt(metrics['w_mpjpe_mm'])} | "
                f"{fmt(metrics['wa_mpjpe_mm'])} | "
                f"{fmt(metrics['rte_percent'])} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Paper Table 4(b) reference",
            "",
            "| Method | FID | PA (mm) | W (mm) | WA (mm) | RTE (%) |",
            "|---|---:|---:|---:|---:|---:|",
            "| Last Pose | 1.52 | 7.83 | 116.79 | 78.78 | 13.04 |",
            "| LERP | 1.42 | 6.33 | 75.01 | 49.16 | 9.39 |",
            "| Proposed infiller | 0.57 | 6.22 | 66.25 | 37.22 | 7.41 |",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = resolve_args(parse_args())
    if not args.hawor_root.is_dir():
        raise FileNotFoundError(args.hawor_root)
    if not args.video_root.is_dir():
        raise FileNotFoundError(args.video_root)
    videos = selected_videos(args.video_root, args.video, args.max_videos)
    variant_dir = args.output_root / f"gt_hand_{args.camera_source}_camera_{args.hand}"
    variant_dir.mkdir(parents=True, exist_ok=True)

    if args.audit_only:
        rows = [
            audit_video(
                video_root=args.video_root,
                video=video,
                camera_source=args.camera_source,
                slam_root=args.slam_root,
            )
            for video in videos
        ]
        payload = {
            "camera_source": args.camera_source,
            "video_count": len(rows),
            "videos": rows,
        }
        output_path = variant_dir / "audit.json"
        output_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        print(f"[hawor-infiller] wrote {output_path}")
        return

    if "proposed" in args.methods and not args.weight.is_file():
        raise FileNotFoundError(args.weight)
    device = resolve_device(args.device)
    old_cwd = Path.cwd()
    os.chdir(args.hawor_root)
    try:
        runtime = install_hawor_imports(args.hawor_root, device)
        model = (
            build_infiller_model(
                weight=args.weight,
                runtime=runtime,
                device=device,
                horizon=args.horizon,
            )
            if "proposed" in args.methods
            else None
        )
        rows: list[dict[str, Any]] = []
        for index, video in enumerate(videos, start=1):
            output_path = variant_dir / f"{video}.json"
            if output_path.is_file() and args.resume and not args.force:
                row = json.loads(output_path.read_text(encoding="utf-8"))
                print(
                    f"[hawor-infiller] reuse {index}/{len(videos)} {video}",
                    flush=True,
                )
            else:
                print(
                    f"[hawor-infiller] run {index}/{len(videos)} {video}",
                    flush=True,
                )
                row = process_video(
                    args=args,
                    video=video,
                    runtime=runtime,
                    device=device,
                    model=model,
                )
                output_path.write_text(
                    json.dumps(row, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"[hawor-infiller] done {video}: "
                    f"gaps={row['completed_segments']} "
                    f"frames={row['completed_missing_hand_frames']}",
                    flush=True,
                )
            rows.append(row)
    finally:
        os.chdir(old_cwd)

    summary = {
        "protocol": "hawor_release_hot3d_gt_hand_camera_source_ablation_v1",
        "hawor_root": str(args.hawor_root),
        "video_root": str(args.video_root),
        "infiller_weight": str(args.weight),
        "camera_source": args.camera_source,
        "camera_transform": (
            "HOT3D GT camera-to-world extrinsics"
            if args.camera_source == "gt"
            else "HaWoR SLAM camera-to-world trajectory, rigidly aligned "
            "to GT per 1000-frame chunk without changing HaWoR scale"
        ),
        "hand_source": "HOT3D GT MANO transformed through GT camera",
        "visibility": "GT MANO21 projection with >=2 joints inside image",
        "hand": args.hand,
        "horizon": args.horizon,
        "metric_chunk_length": args.metric_chunk_length,
        "video_count": len(rows),
        "completed_segments": sum(int(row["completed_segments"]) for row in rows),
        "completed_missing_hand_frames": sum(
            int(row["completed_missing_hand_frames"]) for row in rows
        ),
        "paper_table4_reference": {
            "last_pose": {
                "fid": 1.52, "pa_mpjpe_mm": 7.83,
                "w_mpjpe_mm": 116.79, "wa_mpjpe_mm": 78.78,
                "rte_percent": 13.04,
            },
            "lerp": {
                "fid": 1.42, "pa_mpjpe_mm": 6.33,
                "w_mpjpe_mm": 75.01, "wa_mpjpe_mm": 49.16,
                "rte_percent": 9.39,
            },
            "proposed": {
                "fid": 0.57, "pa_mpjpe_mm": 6.22,
                "w_mpjpe_mm": 66.25, "wa_mpjpe_mm": 37.22,
                "rte_percent": 7.41,
            },
        },
        "aggregate": aggregate_metric_rows(rows),
        "videos": rows,
    }
    summary_json = variant_dir / "summary.json"
    summary_md = variant_dir / "summary.md"
    summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary_md.write_text(markdown_summary(summary), encoding="utf-8")
    print(f"[hawor-infiller] wrote {summary_json}")
    print(f"[hawor-infiller] wrote {summary_md}")


if __name__ == "__main__":
    main()
