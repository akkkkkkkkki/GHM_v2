#!/usr/bin/env python3
"""Geometry-level GT round-trip diagnostic for cam0_prev_local_delta.

This script deliberately separates three paths:

1. GT camera MANO -> endecoder encode/decode -> direct camera geometry;
2. the current ``demo/render_only.py`` c0 rollout implementation;
3. a semantic c0 rollout that converts the recovered world MANO geometry to
   each camera as points, without treating MANO ``transl`` as a 3-D point.

The third path is a diagnostic reference, not a replacement implementation.
It makes it possible to distinguish model/codec error from root-parameter
coordinate-conversion error in the renderer.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.render_only import (  # noqa: E402
    _compute_gt_cam_geom,
    _compute_gt_world_raw_cam_geom,
    _compute_pred_world_raw_cam_geom,
)
from model.mano_endecoder import (  # noqa: E402
    CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE,
    rollout_delta_global_orient_prev_rotmat,
    rollout_transl_delta_prev_local,
)
from model.utils.rotation_conversions import (  # noqa: E402
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)
from script.compare_arctic_generation_methods import (  # noqa: E402
    _encode_h264,
    _panel,
    _resampled_frames,
    _video_timing,
)


HAND_NAMES = ("left", "right")
ROOTPARAM_TOL_MM = 0.10
ROTATION_TOL_DEG = 0.10
GEOMETRY_TOL_MM = 0.20
RENDERER_VIS_TOL_MM = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run GT MANO through the checkpoint endecoder and compare the current "
            "c0 renderer with a geometry-level semantic rollout."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Existing inference cache containing sample.pt.",
    )
    parser.add_argument(
        "--resolved-config",
        type=Path,
        required=True,
        help="resolved_config.yaml from the checkpoint run.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--render-device",
        choices=("auto", "cpu", "cuda"),
        default="cuda",
    )
    parser.add_argument("--rgb-root", type=Path)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--render-scale", type=float, default=0.5)
    parser.add_argument("--panel-height", type=int, default=420)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_pt(path: Path) -> dict[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, dict):
        raise TypeError(f"Expected dictionary in {path}, got {type(value).__name__}")
    return value


def require_tensor(mapping: dict[str, Any], key: str) -> torch.Tensor:
    value = mapping.get(key)
    if not torch.is_tensor(value):
        raise KeyError(f"Expected tensor {key!r}")
    return value


def batched_mano(
    sample: dict[str, Any],
    key: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    value = sample.get(key)
    if not isinstance(value, dict):
        raise KeyError(f"Sample does not contain {key}")
    result: dict[str, torch.Tensor] = {}
    for field in ("pose", "shape", "global_orient", "transl"):
        tensor = require_tensor(value, field)
        if tensor.ndim != 3:
            raise ValueError(
                f"Expected {key}.{field} shape (F,H,D), got {tuple(tensor.shape)}"
            )
        result[field] = tensor.unsqueeze(0).to(device=device, dtype=torch.float32)
    return result


def squeeze_batch(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: squeeze_batch(item) for key, item in value.items()}
    if torch.is_tensor(value):
        tensor = value.detach().cpu()
        return tensor[0] if tensor.shape[:1] == (1,) else tensor
    return value


def transform_geometry(
    geometry: dict[str, torch.Tensor],
    transforms: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Transform batched (B,F,H,P,3) geometry with (B,F,4,4)."""
    output: dict[str, torch.Tensor] = {}
    rotation = transforms[:, :, :3, :3]
    translation = transforms[:, :, :3, 3]
    for key in ("verts", "joints"):
        points = geometry[key]
        output[key] = (
            torch.einsum("bfij,bfhpj->bfhpi", rotation.to(points), points)
            + translation.to(points)[:, :, None, None]
        )
    return output


def rotation_error_deg(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_rotation = axis_angle_to_matrix(left.float())
    right_rotation = axis_angle_to_matrix(right.float())
    relative = left_rotation.transpose(-1, -2) @ right_rotation
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(
        -1.0,
        1.0,
    )
    return torch.rad2deg(torch.acos(cosine))


def summarize(values: torch.Tensor) -> dict[str, float | int | None]:
    flat = values.detach().float().reshape(-1)
    flat = flat[torch.isfinite(flat)]
    if flat.numel() == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": int(flat.numel()),
        "mean": float(flat.mean()),
        "median": float(flat.median()),
        "p95": float(torch.quantile(flat, 0.95)),
        "max": float(flat.max()),
    }


def summarize_by_hand(
    values: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, Any]:
    """Summarize (B,F,H,...) values using a (B,F,H) validity mask."""
    if values.ndim < 3 or tuple(values.shape[:3]) != tuple(valid.shape):
        raise ValueError(
            f"Value shape {tuple(values.shape)} does not start with mask shape "
            f"{tuple(valid.shape)}"
        )
    blocks: dict[str, Any] = {}
    selected_all: list[torch.Tensor] = []
    for hand_idx, hand_name in enumerate(HAND_NAMES):
        selected = values[:, :, hand_idx][valid[:, :, hand_idx]]
        blocks[hand_name] = summarize(selected)
        if selected.numel():
            selected_all.append(selected.reshape(-1))
    blocks["all"] = summarize(
        torch.cat(selected_all) if selected_all else torch.empty(0)
    )
    return blocks


def geometry_errors_mm(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
    valid: torch.Tensor,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key in ("verts", "joints"):
        distance_mm = (left[key].float() - right[key].float()).norm(dim=-1) * 1000.0
        output[f"{key}_mm"] = summarize_by_hand(distance_mm, valid)
    return output


def frame_vertex_errors_mm(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
) -> torch.Tensor:
    return (left["verts"].float() - right["verts"].float()).norm(dim=-1).mean(
        dim=-1
    )[0] * 1000.0


def as_batched_geometry(value: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for key in ("verts", "joints"):
        tensor = value[key].detach().cpu().float()
        output[key] = tensor.unsqueeze(0) if tensor.ndim == 4 else tensor
    return output


def write_error_plot(
    path: Path,
    curves: dict[str, torch.Tensor],
    valid: torch.Tensor,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for hand_idx, (axis, hand_name) in enumerate(zip(axes, HAND_NAMES)):
        hand_valid = valid[0, :, hand_idx].detach().cpu().numpy().astype(bool)
        frames = np.arange(hand_valid.shape[0])
        for label, values in curves.items():
            y = values[:, hand_idx].detach().cpu().numpy().copy()
            y[~hand_valid] = np.nan
            axis.plot(frames, y, label=label, linewidth=1.4)
        axis.axhline(
            RENDERER_VIS_TOL_MM,
            color="black",
            linestyle="--",
            linewidth=0.9,
            label="1 mm diagnostic tolerance" if hand_idx == 0 else None,
        )
        axis.set_ylabel(f"{hand_name} vertex error (mm)")
        axis.grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("frame")
    fig.suptitle("GT endecoder / c0 rollout geometry diagnostics")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_payload(
    directory: Path,
    sample: dict[str, Any],
    prediction: dict[str, Any],
    source_info_path: Path,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(sample, directory / "sample.pt")
    torch.save(prediction, directory / "predict_output.pt")
    if source_info_path.is_file():
        shutil.copy2(source_info_path, directory / source_info_path.name)


def run_logged(command: Sequence[str], log_path: Path) -> None:
    print("[run] " + " ".join(command), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(
            list(command),
            cwd=ROOT_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=True,
        )


def render_command(
    args: argparse.Namespace,
    data_dir: Path,
    out_dir: Path,
    geometry_source: str,
) -> list[str]:
    command = [
        args.python,
        "demo/render_only.py",
        "--data-dir",
        str(data_dir),
        "--out-dir",
        str(out_dir),
        "--exact-out-dir",
        "--render-all",
        "--overlay",
        "--no-save-rgb",
        "--no-save-joints",
        "--show-gt",
        "--camera-mode",
        "dataset",
        "--geometry-source",
        geometry_source,
        "--render-device",
        args.render_device,
        "--render-scale",
        str(args.render_scale),
        "--fps",
        str(args.fps),
    ]
    if geometry_source == "world_raw":
        command.extend(("--c0-anchor-source", "gt"))
    if args.rgb_root is not None:
        command.extend(("--rgb-root", str(args.rgb_root)))
    return command


def compose_three(
    videos: Sequence[Path],
    labels: Sequence[str],
    output_path: Path,
    panel_height: int,
) -> dict[str, Any]:
    import cv2

    if len(videos) != 3 or len(labels) != 3:
        raise ValueError("compose_three requires exactly three videos and labels")
    timings = [_video_timing(path) for path in videos]
    frame_counts = {count for count, _ in timings}
    if len(frame_counts) != 1:
        raise ValueError(f"Diagnostic renders are not frame aligned: {timings}")
    fps_values = [fps for _, fps in timings]
    if max(fps_values) - min(fps_values) > 1e-3:
        raise ValueError(f"Diagnostic renders use different FPS: {fps_values}")
    target_frames = timings[0][0]
    fps = max(1, int(round(timings[0][1])))
    iterators: list[Iterator[Any]] = [
        _resampled_frames(path, target_frames) for path in videos
    ]
    staging_path = output_path.with_name(f".{output_path.stem}.mpeg4.tmp.mp4")
    staging_path.unlink(missing_ok=True)
    writer = None
    first_frame = None
    try:
        for frames in zip(*iterators):
            panels = [
                _panel(frame, panel_height, label)
                for frame, label in zip(frames, labels)
            ]
            comparison = np.concatenate(panels, axis=1)
            if comparison.shape[1] % 2:
                comparison = np.pad(comparison, ((0, 0), (0, 1), (0, 0)))
            if comparison.shape[0] % 2:
                comparison = np.pad(comparison, ((0, 1), (0, 0), (0, 0)))
            if first_frame is None:
                first_frame = comparison.copy()
            if writer is None:
                writer = cv2.VideoWriter(
                    str(staging_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(fps),
                    (comparison.shape[1], comparison.shape[0]),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create {staging_path}")
            writer.write(comparison)
    finally:
        if writer is not None:
            writer.release()
    if first_frame is None or not staging_path.is_file():
        raise RuntimeError("No comparison frames were produced")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _encode_h264(staging_path, output_path)
    staging_path.unlink(missing_ok=True)
    frame0_path = output_path.with_name(f"{output_path.stem}_frame0.png")
    cv2.imwrite(str(frame0_path), first_frame)
    return {
        "video": str(output_path.resolve()),
        "frame0": str(frame0_path.resolve()),
        "frames": target_frames,
        "fps": fps,
        "labels": list(labels),
    }


def metric_max(block: dict[str, Any]) -> float:
    value = block["all"]["max"]
    return float("inf") if value is None else float(value)


def main() -> None:
    args = parse_args()
    sample_path = args.data_dir / "sample.pt"
    info_path = args.data_dir / "input_sample.info.json"
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)
    if not args.resolved_config.is_file():
        raise FileNotFoundError(args.resolved_config)
    if args.render_scale <= 0 or args.fps <= 0 or args.panel_height <= 0:
        raise ValueError("fps, render-scale, and panel-height must be positive")
    metrics_path = args.out_dir / "metrics.json"
    if metrics_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Diagnostic already exists: {metrics_path}; pass --overwrite to refresh it"
        )

    device = torch.device(args.device)
    sample = load_pt(sample_path)
    mano_c = batched_mano(sample, "mano_params_c", device)
    mano_w = batched_mano(sample, "mano_params_w", device)
    extrinsics = require_tensor(sample, "T_w2c_raw").unsqueeze(0).to(
        device=device,
        dtype=torch.float32,
    )
    frames, hands = mano_c["pose"].shape[1:3]
    if hands != 2 or tuple(extrinsics.shape) != (1, frames, 4, 4):
        raise ValueError(
            f"Expected dual-hand sequence and T_w2c_raw (1,{frames},4,4), got "
            f"hands={hands}, extrinsics={tuple(extrinsics.shape)}"
        )
    mask_payload = sample.get("mask")
    if not isinstance(mask_payload, dict):
        raise KeyError("Sample does not contain mask")
    hand_valid = (
        require_tensor(mask_payload, "hand_valid_mask")
        .unsqueeze(0)
        .to(device=device, dtype=torch.bool)
    )
    if tuple(hand_valid.shape) != (1, frames, hands):
        raise ValueError(f"Unexpected hand_valid_mask shape {tuple(hand_valid.shape)}")

    config = OmegaConf.load(args.resolved_config)
    endecoder_cfg = config.model.pipeline.endecoder
    endecoder = instantiate(endecoder_cfg).to(device).eval()
    if endecoder.encode_type != CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE:
        raise ValueError(
            "This diagnostic requires cam0_prev_local_delta, got "
            f"{endecoder.encode_type!r}"
        )

    inputs = {
        "mano_params_c": mano_c,
        "mano_params_w": mano_w,
        "T_w2c_raw": extrinsics,
    }
    with torch.no_grad():
        encoded = endecoder.encode(inputs, normalize=True)
        decoded = endecoder.decode(encoded)
        expected_go_c0, expected_transl_c0 = endecoder.get_mano_params_c0(
            mano_w,
            extrinsics,
            ref_tensor=encoded,
        )
        rollout_rotation_c0 = rollout_delta_global_orient_prev_rotmat(
            decoded["delta_global_orient_prev"],
            expected_go_c0[:, 0],
        )
        rollout_go_c0 = matrix_to_axis_angle(rollout_rotation_c0).to(encoded)
        rollout_transl_c0 = rollout_transl_delta_prev_local(
            decoded["transl_delta_prev_local"],
            rollout_rotation_c0,
            expected_transl_c0[:, 0],
        ).to(encoded)

        gt_geom_c = endecoder.mano_forward(
            hand_pose=mano_c["pose"],
            betas=mano_c["shape"],
            global_orient=mano_c["global_orient"],
            transl=mano_c["transl"],
        )
        gt_geom_w = endecoder.mano_forward(
            hand_pose=mano_w["pose"],
            betas=mano_w["shape"],
            global_orient=mano_w["global_orient"],
            transl=mano_w["transl"],
        )
        gt_geom_w_to_c = transform_geometry(gt_geom_w, extrinsics)

        direct_params_c = {
            "hand_pose": decoded["hand_pose"],
            "betas": decoded["betas"],
            "global_orient": decoded["global_orient_c"],
            "transl": mano_c["transl"],
        }
        direct_geom_c = endecoder.mano_forward(**direct_params_c)

        rotation_w2c0 = extrinsics[:, 0, :3, :3]
        translation_w2c0 = extrinsics[:, 0, :3, 3]
        rollout_rotation_w = (
            rotation_w2c0.transpose(-1, -2)[:, None, None]
            @ rollout_rotation_c0
        )
        rollout_go_w = matrix_to_axis_angle(rollout_rotation_w).to(encoded)
        rollout_transl_w = torch.einsum(
            "bij,blhj->blhi",
            rotation_w2c0.transpose(-1, -2),
            rollout_transl_c0 - translation_w2c0[:, None, None],
        )
        semantic_geom_w = endecoder.mano_forward(
            hand_pose=decoded["hand_pose"],
            betas=decoded["betas"],
            global_orient=rollout_go_w,
            transl=rollout_transl_w,
        )
        semantic_geom_c = transform_geometry(semantic_geom_w, extrinsics)

    left_faces = torch.as_tensor(
        endecoder.mano_layer_left.get_mano_closed_faces()
    ).detach().cpu()
    right_faces = torch.as_tensor(
        endecoder.mano_layer_right.get_mano_closed_faces()
    ).detach().cpu()
    prediction_batched = {
        "decode_dict": {key: value.detach().cpu() for key, value in decoded.items()},
        "pred_mano_params_c": {
            key: value.detach().cpu() for key, value in direct_params_c.items()
        },
        "pred_geom_c": {
            key: value.detach().cpu() for key, value in direct_geom_c.items()
        },
        "left_faces": left_faces,
        "right_faces": right_faces,
        "diagnostic_source": "GT endecoder round-trip",
    }
    prediction = squeeze_batch(prediction_batched)
    mano_assets_root = str(endecoder_cfg.mano_assets_root)
    current_renderer_geom = as_batched_geometry(
        _compute_pred_world_raw_cam_geom(
            prediction,
            sample,
            mano_assets_root,
            orientation_source="pred_global_orient_gv",
            translation_rollout_source="sample_w",
            c0_anchor_source="gt",
            anchor_frame_idx=0,
            use_cam0_render=False,
        )
    )
    renderer_overlay_gt = _compute_gt_world_raw_cam_geom(
        sample,
        mano_assets_root,
        use_cam0_render=False,
    )
    if renderer_overlay_gt is None:
        raise RuntimeError("Renderer could not construct world_raw GT geometry")
    renderer_overlay_gt = as_batched_geometry(renderer_overlay_gt)
    renderer_camera_gt = _compute_gt_cam_geom(sample, mano_assets_root)
    if renderer_camera_gt is None:
        raise RuntimeError("Renderer could not construct camera GT geometry")
    renderer_camera_gt = as_batched_geometry(renderer_camera_gt)

    direct_pose_error = rotation_error_deg(
        decoded["hand_pose"].reshape(1, frames, hands, 15, 3),
        mano_c["pose"].reshape(1, frames, hands, 15, 3),
    )
    direct_go_error = rotation_error_deg(
        decoded["global_orient_c"],
        mano_c["global_orient"],
    )
    c0_go_error = rotation_error_deg(rollout_go_c0, expected_go_c0)
    c0_transl_error_mm = (
        rollout_transl_c0 - expected_transl_c0
    ).norm(dim=-1) * 1000.0
    beta_abs = (decoded["betas"] - mano_c["shape"]).abs()

    geometry_metrics = {
        "direct_endecoder_vs_stored_camera_gt": geometry_errors_mm(
            direct_geom_c,
            gt_geom_c,
            hand_valid,
        ),
        "source_world_geometry_transformed_vs_stored_camera_gt": geometry_errors_mm(
            gt_geom_w_to_c,
            gt_geom_c,
            hand_valid,
        ),
        "semantic_c0_rollout_vs_source_world_geometry_transformed": geometry_errors_mm(
            semantic_geom_c,
            gt_geom_w_to_c,
            hand_valid,
        ),
        "semantic_c0_rollout_vs_stored_camera_gt": geometry_errors_mm(
            semantic_geom_c,
            gt_geom_c,
            hand_valid,
        ),
        "current_renderer_vs_its_overlay_gt": geometry_errors_mm(
            current_renderer_geom,
            renderer_overlay_gt,
            hand_valid.cpu(),
        ),
        "current_renderer_vs_semantic_c0_rollout": geometry_errors_mm(
            current_renderer_geom,
            {key: value.detach().cpu() for key, value in semantic_geom_c.items()},
            hand_valid.cpu(),
        ),
        "renderer_overlay_gt_vs_stored_camera_gt": geometry_errors_mm(
            renderer_overlay_gt,
            renderer_camera_gt,
            hand_valid.cpu(),
        ),
    }

    codec_metrics = {
        "direct_hand_pose_geodesic_deg": summarize_by_hand(
            direct_pose_error,
            hand_valid,
        ),
        "direct_global_orient_geodesic_deg": summarize_by_hand(
            direct_go_error,
            hand_valid,
        ),
        "direct_beta_abs": summarize_by_hand(beta_abs, hand_valid),
        "pure_c0_rollout_global_orient_geodesic_deg": summarize_by_hand(
            c0_go_error,
            hand_valid,
        ),
        "pure_c0_rollout_transl_mm": summarize_by_hand(
            c0_transl_error_mm,
            hand_valid,
        ),
    }

    direct_geom_max = metric_max(
        geometry_metrics["direct_endecoder_vs_stored_camera_gt"]["verts_mm"]
    )
    semantic_geom_max = metric_max(
        geometry_metrics[
            "semantic_c0_rollout_vs_source_world_geometry_transformed"
        ]["verts_mm"]
    )
    current_renderer_max = metric_max(
        geometry_metrics["current_renderer_vs_its_overlay_gt"]["verts_mm"]
    )
    c0_transl_max = metric_max(codec_metrics["pure_c0_rollout_transl_mm"])
    c0_go_max = metric_max(
        codec_metrics["pure_c0_rollout_global_orient_geodesic_deg"]
    )
    verdict = {
        "direct_endecoder_closed": direct_geom_max <= GEOMETRY_TOL_MM,
        "pure_c0_codec_closed": (
            c0_transl_max <= ROOTPARAM_TOL_MM and c0_go_max <= ROTATION_TOL_DEG
        ),
        "semantic_geometry_rollout_closed": semantic_geom_max <= GEOMETRY_TOL_MM,
        "current_renderer_closed_to_overlay_gt": (
            current_renderer_max <= RENDERER_VIS_TOL_MM
        ),
        "renderer_coordinate_conversion_mismatch_detected": (
            direct_geom_max <= GEOMETRY_TOL_MM
            and semantic_geom_max <= GEOMETRY_TOL_MM
            and current_renderer_max > RENDERER_VIS_TOL_MM
        ),
        "tolerances": {
            "rootparam_mm": ROOTPARAM_TOL_MM,
            "rotation_deg": ROTATION_TOL_DEG,
            "geometry_mm": GEOMETRY_TOL_MM,
            "renderer_visualization_mm": RENDERER_VIS_TOL_MM,
        },
    }

    metrics = {
        "kind": "gt_endecoder_cam0_prev_local_delta_geometry_diagnostic",
        "sample_path": str(sample_path.resolve()),
        "resolved_config": str(args.resolved_config.resolve()),
        "encode_type": str(endecoder.encode_type),
        "stats_path": str(endecoder.stats_path),
        "frames": frames,
        "valid_hand_frames": {
            hand_name: int(hand_valid[0, :, hand_idx].sum())
            for hand_idx, hand_name in enumerate(HAND_NAMES)
        },
        "codec": codec_metrics,
        "geometry": geometry_metrics,
        "verdict": verdict,
        "interpretation": {
            "semantic_c0": (
                "decoded c0 root fields are inverted to world MANO parameters; "
                "MANO geometry is then transformed to each camera as points"
            ),
            "current_renderer": (
                "unchanged demo.render_only world_raw path with c0_anchor_source=gt"
            ),
            "warning": (
                "MANO transl is a root parameter, not a point; naked transl differences "
                "across coordinate frames are intentionally not used as evidence"
            ),
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    curves = {
        "direct endecoder vs camera GT": frame_vertex_errors_mm(
            direct_geom_c,
            gt_geom_c,
        ),
        "current renderer vs overlay GT": frame_vertex_errors_mm(
            current_renderer_geom,
            renderer_overlay_gt,
        ),
        "semantic c0 vs transformed world GT": frame_vertex_errors_mm(
            semantic_geom_c,
            gt_geom_w_to_c,
        ),
        "world GT transformed vs camera GT": frame_vertex_errors_mm(
            gt_geom_w_to_c,
            gt_geom_c,
        ),
    }
    plot_path = args.out_dir / "roundtrip_error_curves.png"
    write_error_plot(plot_path, curves, hand_valid.cpu())

    direct_data_dir = args.out_dir / ".work" / "direct_and_current"
    semantic_data_dir = args.out_dir / ".work" / "semantic_geometry"
    semantic_prediction = dict(prediction)
    semantic_prediction["pred_geom_c"] = squeeze_batch(
        {key: value.detach().cpu() for key, value in semantic_geom_c.items()}
    )
    semantic_prediction["diagnostic_source"] = (
        "GT endecoder c0 rollout, world MANO geometry transformed as points"
    )
    write_payload(direct_data_dir, sample, prediction, info_path)
    write_payload(semantic_data_dir, sample, semantic_prediction, info_path)

    render_manifest = None
    if args.render:
        direct_render_dir = args.out_dir / "direct_gt_endecoder_render"
        current_render_dir = args.out_dir / "current_c0_renderer_render"
        semantic_render_dir = args.out_dir / "semantic_c0_geometry_render"
        logs_dir = args.out_dir / "logs"
        run_logged(
            render_command(args, direct_data_dir, direct_render_dir, "incam"),
            logs_dir / "direct.log",
        )
        run_logged(
            render_command(args, direct_data_dir, current_render_dir, "world_raw"),
            logs_dir / "current_c0.log",
        )
        run_logged(
            render_command(args, semantic_data_dir, semantic_render_dir, "incam"),
            logs_dir / "semantic_c0.log",
        )
        videos = (
            direct_render_dir / "render_overlay.mp4",
            current_render_dir / "render_overlay.mp4",
            semantic_render_dir / "render_overlay.mp4",
        )
        comparison_path = args.out_dir / "gt_endecoder_c0_diagnostic.mp4"
        render_manifest = compose_three(
            videos,
            (
                "GT direct encode/decode",
                "CURRENT c0 renderer",
                "SEMANTIC c0 geometry",
            ),
            comparison_path,
            args.panel_height,
        )

    manifest = {
        "kind": "gt_endecoder_c0_rollout_diagnostic",
        "metrics": str(metrics_path.resolve()),
        "error_plot": str(plot_path.resolve()),
        "direct_current_payload": str(direct_data_dir.resolve()),
        "semantic_payload": str(semantic_data_dir.resolve()),
        "render": render_manifest,
        "verdict": verdict,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(verdict, indent=2), flush=True)
    print(f"Metrics: {metrics_path}", flush=True)
    print(f"Error curves: {plot_path}", flush=True)
    if render_manifest is not None:
        print(f"Comparison video: {render_manifest['video']}", flush=True)


if __name__ == "__main__":
    main()
