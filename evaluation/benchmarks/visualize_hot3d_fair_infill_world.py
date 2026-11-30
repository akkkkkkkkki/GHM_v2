#!/usr/bin/env python3
"""Visualize the fair HOT3D infill comparison in the actual HOT3D world frame.

The input is one checkpoint ``metrics.json`` produced by
``eval_hot3d_ckpt_infill_fair.py``.  For each selected clip this script builds
three views with exactly the masks used by the fair evaluation:

* Ours Regression;
* Ours Regression interpolation/hold;
* HaWoR released infiller.

The benchmark target is right-hand only.  Ours' direct left-hand regression is
also shown for qualitative context; left slots without a detector observation
are explicitly labelled *unscored*.  HaWoR left-hand geometry is shown only on
frames where its image frontend produced a valid MANO estimate.

For visual continuity, each scored off-image gap is expanded to its full
connected detector-missing span.  Added in-frame detector misses are shown in
purple and explicitly labelled unscored; metric support remains unchanged.

Both an H.264 comparison video and an interactive Rerun recording can be
written.  HaWoR's fair metric cache stores infilled joints but not vertices, so
the first visualization of a sequence replays only that sequence through the
released infiller and writes a small geometry cache next to the outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (  # noqa: E402
    MANO_ASSETS,
    camera_go_to_c0,
    interpolation_params,
    prediction_params,
    read_json,
    row_observed_mask,
    row_target_mask,
    rollout_target_orientations,
)
from script.eval_metrics.eval_hawor_hot3d_infill_fair import (  # noqa: E402
    DEFAULT_HAWOR_ROOT,
    DEFAULT_OUTPUT as DEFAULT_HAWOR_OUTPUT,
    load_infiller,
)
from script.eval_metrics.h5_sample import load_eval_sample  # noqa: E402
from script.eval_metrics.model_metrics import load_mano_params  # noqa: E402
from script.eval_metrics.probe_hot3d_invisible_masks import RawManoRuntime  # noqa: E402
from script.eval_metrics.run_hawor_infiller_anchored import (
    seed_first_frame,
)  # noqa: E402
from script.eval_metrics.run_hawor_infiller_from_base import (  # noqa: E402
    camera_to_world_parameters,
    select_max_coverage_window,
)
from script.export_c0_rollout_first_pointcloud_rerun import (  # noqa: E402
    import_rerun,
    rr_line,
    rr_log,
    rr_mesh,
    rr_points,
    rr_set_frame,
    start_recording,
)
from script.render_c0_rollout_first_pointcloud import (  # noqa: E402
    load_first_pointcloud,
    selected_frame_indices,
)


SIDES = ("left", "right")
METHOD_KEYS = ("ours_regression", "ours_interpolation", "hawor")
METHOD_LABELS = {
    "ours_regression": "Ours Regression",
    "ours_interpolation": "Ours Interpolation / Hold",
    "hawor": "HaWoR Released Infiller",
}
GT_COLOR = np.array([0.20, 0.78, 0.30], dtype=np.float32)
OBSERVED_COLOR = np.array([0.16, 0.45, 0.95], dtype=np.float32)
TARGET_COLOR = np.array([0.92, 0.20, 0.18], dtype=np.float32)
UNSCORED_LEFT_COLOR = np.array([0.96, 0.58, 0.12], dtype=np.float32)
UNSCORED_RIGHT_COLOR = np.array([0.67, 0.32, 0.86], dtype=np.float32)
CAMERA_COLOR = np.array([0.15, 0.15, 0.15], dtype=np.float32)
HAWOR_GEOMETRY_SCHEMA = "hawor_fair_visual_geometry_world_v2"


@dataclass
class MethodGeometry:
    key: str
    label: str
    verts_w: torch.Tensor
    joints_w: torch.Tensor
    valid: torch.Tensor
    observed: torch.Tensor
    target: torch.Tensor
    unscored_left: torch.Tensor
    unscored_detector_miss: torch.Tensor


@dataclass
class Scene:
    seq: str
    length: int
    sample_path: Path
    prediction_path: Path
    hawor_prediction_path: Path
    image_paths: list[str]
    xyz_points_w: np.ndarray
    xyz_colors: np.ndarray | None
    pointcloud_meta: dict[str, Any]
    camera_centers_w: torch.Tensor
    gt_verts_w: torch.Tensor
    gt_joints_w: torch.Tensor
    gt_valid: torch.Tensor
    methods: dict[str, MethodGeometry]
    faces: tuple[np.ndarray, np.ndarray]
    row: dict[str, Any]
    visual_repairs: list[dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--seq", nargs="+", required=True)
    parser.add_argument(
        "--seed",
        type=int,
        help="Ours prediction seed; defaults to the first seed in metrics.json.",
    )
    parser.add_argument(
        "--ours-sample-override",
        type=Path,
        help="Experimental controlled sample.pt override (single --seq only).",
    )
    parser.add_argument(
        "--ours-prediction-override",
        type=Path,
        help="Regression predict_output.pt generated from --ours-sample-override.",
    )
    parser.add_argument("--hawor-output-root", type=Path, default=DEFAULT_HAWOR_OUTPUT)
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument(
        "--hawor-weight",
        type=Path,
        default=DEFAULT_HAWOR_ROOT / "weights/hawor/checkpoints/infiller.pt",
    )
    parser.add_argument("--mano-assets-root", type=Path, default=MANO_ASSETS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--ours-visible-geometry",
        choices=("direct", "single_anchor_c0"),
        default="direct",
        help=(
            "direct preserves metric-consistent observed geometry; "
            "single_anchor_c0 is an experimental smooth visualization that "
            "integrates predicted C0 orientation deltas over the full clip "
            "from each hand's first actual observation"
        ),
    )
    parser.add_argument(
        "--repair-duplicate-hand-boxes",
        action="store_true",
        help=(
            "Visualization only: detect highly overlapping left/right boxes with "
            "a temporal side discontinuity and interpolate the duplicated hand's "
            "world geometry. Predictions and metrics are never modified."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to METRICS_PARENT/visualizations/fair_infill_world.",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("mp4", "rerun"),
        default=("mp4", "rerun"),
    )
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument(
        "--max-frames", type=int, default=0, help="0 renders every frame."
    )
    parser.add_argument("--max-points", type=int, default=40000)
    parser.add_argument("--point-radius", type=float, default=0.0015)
    parser.add_argument("--trajectory-radius", type=float, default=0.002)
    parser.add_argument("--scene-crop-margin", type=float, default=0.30)
    parser.add_argument("--min-camera-z", type=float, default=0.02)
    parser.add_argument("--max-camera-z", type=float, default=3.0)
    parser.add_argument("--axis-margin", type=float, default=0.14)
    parser.add_argument("--elev", type=float, default=22.0)
    parser.add_argument("--azim", type=float, default=-62.0)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--width", type=float, default=23.0)
    parser.add_argument("--height", type=float, default=9.5)
    parser.add_argument("--force-hawor-geometry", action="store_true")
    parser.add_argument("--spawn", action="store_true")
    args = parser.parse_args()
    args.metrics = args.metrics.expanduser().resolve()
    for key in ("hawor_output_root", "hawor_root", "hawor_weight", "mano_assets_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.output_dir is None:
        args.output_dir = args.metrics.parent / "visualizations/fair_infill_world"
    args.output_dir = args.output_dir.expanduser().resolve()
    for key in ("ours_sample_override", "ours_prediction_override"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().resolve())
    args.seq = [str(value).removeprefix("seq_") for value in args.seq]
    if (args.ours_sample_override is None) != (args.ours_prediction_override is None):
        parser.error(
            "--ours-sample-override and --ours-prediction-override are required together"
        )
    if args.ours_sample_override is not None and len(args.seq) != 1:
        parser.error("Ours overrides currently require exactly one --seq")
    if args.fps <= 0 or args.frame_stride < 1 or args.max_frames < 0:
        parser.error("--fps must be positive, --frame-stride >= 1, --max-frames >= 0")
    return args


def as_tensor(value: Any, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.as_tensor(value).detach().cpu().to(dtype=dtype)


def finite_geometry(verts: torch.Tensor, joints: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(verts).reshape(*verts.shape[:2], -1).all(-1) & torch.isfinite(
        joints
    ).reshape(*joints.shape[:2], -1).all(-1)


def c0_points_to_world(points: torch.Tensor, t_w2c0: torch.Tensor) -> torch.Tensor:
    t_c02w = torch.linalg.inv(t_w2c0.float())
    return torch.einsum("ij,...j->...i", t_c02w[:3, :3], points.float()) + t_c02w[:3, 3]


def camera_points_to_world(points: torch.Tensor, t_w2c: torch.Tensor) -> torch.Tensor:
    length = min(points.shape[0], t_w2c.shape[0])
    t_c2w = torch.linalg.inv(t_w2c[:length].float())
    return (
        torch.einsum("fij,fhkj->fhki", t_c2w[:, :3, :3], points[:length].float())
        + t_c2w[:, None, None, :3, 3]
    )


def world_points_to_c0(points: torch.Tensor, t_w2c0: torch.Tensor) -> torch.Tensor:
    return (
        torch.einsum("ij,...j->...i", t_w2c0[:3, :3].float(), points.float())
        + t_w2c0[:3, 3].float()
    )


def decode_c0_params(
    endecoder: MANOEnDecoder,
    params: dict[str, torch.Tensor],
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    safe = {
        key: torch.where(
            valid[..., None], as_tensor(value), torch.zeros_like(as_tensor(value))
        )[None]
        for key, value in params.items()
    }
    with torch.inference_mode():
        geometry = endecoder.mano_forward(
            hand_pose=safe["hand_pose"],
            betas=safe["betas"],
            global_orient=safe["global_orient_c0"],
            transl=safe["transl_c0"],
        )
    verts = geometry["verts"][0].detach().cpu()
    joints = canonicalize_mano21_joints(geometry["joints"][0].detach().cpu(), verts)
    verts[~valid] = float("nan")
    joints[~valid] = float("nan")
    return verts, joints


def load_gt_world(
    row: dict[str, Any], endecoder: MANOEnDecoder
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sample = load_eval_sample(Path(row["filled_gt_h5"]))
    params = load_mano_params(sample["mano_params_c"], torch.device("cpu"))
    with torch.inference_mode():
        geometry = endecoder.mano_forward(**params)
    verts_c = geometry["verts"][0].detach().cpu()
    joints_c = canonicalize_mano21_joints(geometry["joints"][0].detach().cpu(), verts_c)
    t_w2c = as_tensor(sample["T_w2c_raw"])
    verts_w = camera_points_to_world(verts_c, t_w2c)
    joints_w = camera_points_to_world(joints_c, t_w2c)
    mask = sample.get("mask", {})
    valid = torch.as_tensor(
        mask.get("hand_valid_mask", torch.ones(verts_w.shape[:2]))
    ).bool()[: verts_w.shape[0]]
    valid &= finite_geometry(verts_w, joints_w)
    verts_w[~valid] = float("nan")
    joints_w[~valid] = float("nan")
    return verts_w, joints_w, valid


def ours_methods(
    prediction: dict[str, Any],
    sample: dict[str, Any],
    row: dict[str, Any],
    endecoder: MANOEnDecoder,
    visible_geometry: str,
) -> dict[str, MethodGeometry]:
    regression = {
        key: as_tensor(value)
        for key, value in prediction["regression_decode_dict"].items()
    }
    extrinsics = as_tensor(sample["T_w2c_raw"])
    direct = {
        "hand_pose": regression["hand_pose"],
        "betas": regression["betas"],
        "transl_c0": regression["transl_c0"],
        "global_orient_c0": camera_go_to_c0(regression["global_orient_c"], extrinsics),
    }
    direct_valid = torch.ones(direct["hand_pose"].shape[:2], dtype=torch.bool)
    for value in direct.values():
        direct_valid &= torch.isfinite(value).reshape(*direct_valid.shape, -1).all(-1)

    full_c0_go = None
    if visible_geometry == "single_anchor_c0":
        full_c0_go = single_anchor_c0_global_orient(
            direct["global_orient_c0"],
            regression["delta_global_orient_prev"],
            row_observed_mask(row),
        )

    target = row_target_mask(row)
    observed = torch.as_tensor(prediction["observed_hand_mask"]).bool()
    display_target, display_segments = expanded_detector_missing_spans(row, observed)
    unscored_detector_miss = display_target & ~target
    output: dict[str, MethodGeometry] = {}
    for method, key in (
        ("regression", "ours_regression"),
        ("interpolation", "ours_interpolation"),
    ):
        if method == "interpolation":
            values, valid = interpolation_params(
                direct, {"segments": display_segments}, display_target
            )
            for param_key in values:
                values[param_key][observed] = direct[param_key][observed]
            finite = torch.ones_like(valid)
            for value in values.values():
                finite &= torch.isfinite(value).reshape(*valid.shape, -1).all(-1)
            valid = (display_target | observed) & finite
        else:
            values, valid, _target, _observed = prediction_params(
                prediction, sample, row, method
            )
            extra = unscored_detector_miss
            if prediction["encode_type"] == "cam0_abs_go_abs_transl":
                values["global_orient_c0"][extra] = regression["global_orient_c0"][
                    extra
                ]
            else:
                expanded_go, expanded_go_valid = rollout_target_orientations(
                    regression["delta_global_orient_prev"],
                    direct["global_orient_c0"],
                    {"segments": display_segments},
                    display_target,
                )
                values["global_orient_c0"][extra] = expanded_go[extra]
                valid |= extra & expanded_go_valid
            finite = torch.ones_like(valid)
            for value in values.values():
                finite &= torch.isfinite(value).reshape(*valid.shape, -1).all(-1)
            valid = (valid | extra) & finite
        # The quantitative protocol targets only the right hand.  Show the
        # checkpoint's direct left-hand output everywhere, but mark every
        # detector-missing left slot as qualitative/unscored.
        for param_key in values:
            values[param_key][:, 0] = direct[param_key][:, 0]
        valid[:, 0] = direct_valid[:, 0]
        if full_c0_go is not None:
            if method == "regression":
                # This is deliberately a qualitative alternative: one anchor
                # drives the entire clip so no direct-GO reset occurs.
                values["global_orient_c0"][valid] = full_c0_go[valid]
            else:
                # Interpolation targets are already represented in C0.  Only
                # replace its direct visible/left context with the continuous
                # single-anchor C0 rollout.
                c0_context = observed.clone()
                c0_context[:, 0] |= valid[:, 0]
                values["global_orient_c0"][c0_context] = full_c0_go[c0_context]
        unscored_left = torch.zeros_like(valid)
        unscored_left[:, 0] = valid[:, 0] & ~observed[:, 0]
        verts_c0, joints_c0 = decode_c0_params(endecoder, values, valid)
        t_w2c0 = extrinsics[0]
        output[key] = MethodGeometry(
            key=key,
            label=METHOD_LABELS[key],
            verts_w=c0_points_to_world(verts_c0, t_w2c0),
            joints_w=c0_points_to_world(joints_c0, t_w2c0),
            valid=valid,
            observed=observed,
            target=target,
            unscored_left=unscored_left,
            unscored_detector_miss=unscored_detector_miss,
        )
    return output


def single_anchor_c0_global_orient(
    direct_c0: torch.Tensor,
    delta_prev: torch.Tensor,
    observed: torch.Tensor,
) -> torch.Tensor:
    """Integrate C0 orientation across a clip from the first real observation."""

    from model.utils.rotation_conversions import (
        axis_angle_to_matrix,
        matrix_to_axis_angle,
    )

    delta_rotation = axis_angle_to_matrix(delta_prev.float())
    output = torch.empty_like(delta_rotation)
    length = int(delta_rotation.shape[0])
    for side in range(2):
        anchors = observed[:, side].nonzero().flatten()
        if not anchors.numel():
            output[:, side] = axis_angle_to_matrix(direct_c0[:, side].float())
            continue
        anchor = int(anchors[0])
        output[anchor, side] = axis_angle_to_matrix(direct_c0[anchor, side].float())
        for frame in range(anchor + 1, length):
            output[frame, side] = output[frame - 1, side] @ delta_rotation[frame, side]
        for frame in range(anchor - 1, -1, -1):
            output[frame, side] = output[frame + 1, side] @ delta_rotation[
                frame + 1, side
            ].transpose(-1, -2)
    return matrix_to_axis_angle(output)


def expanded_detector_missing_spans(
    row: dict[str, Any], observed: torch.Tensor
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Expand every scored gap to its connected detector-missing component."""

    expanded = torch.zeros_like(observed)
    segments: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int]] = set()
    length = int(row["length"])
    for source in row["segments"]:
        side = int(source["side_index"])
        start = int(source["start"])
        end = int(source["end_exclusive"])
        while start > 0 and not bool(observed[start - 1, side]):
            start -= 1
        while end < length and not bool(observed[end, side]):
            end += 1
        key = (side, start, end)
        if key in seen:
            continue
        seen.add(key)
        if bool(observed[start:end, side].any()):
            raise RuntimeError(
                f"seq_{row['seq']}: declared unobserved span contains observations"
            )
        left = start - 1 if start > 0 and bool(observed[start - 1, side]) else None
        right = end if end < length and bool(observed[end, side]) else None
        expanded[start:end, side] = True
        segments.append(
            {
                **source,
                "start": start,
                "end_exclusive": end,
                "length": end - start,
                "left_observation": left,
                "right_observation": right,
            }
        )
    return expanded, segments


def path_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def hawor_geometry_cache_identity(
    row: dict[str, Any],
    base_path: Path,
    prediction_path: Path,
    weight: Path,
    repair_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    identity = {
        "schema": HAWOR_GEOMETRY_SCHEMA,
        "seq": str(row["seq"]),
        "target_mask_sha256": row["target_mask_sha256"],
        "observed_mask_sha256": row["observed_mask_sha256"],
        "base": path_signature(base_path),
        "prediction": path_signature(prediction_path),
        "weight": path_signature(weight),
        "visualizer_code": path_signature(Path(__file__).resolve()),
    }
    if repair_mask is not None:
        identity["detector_repair_indices"] = {
            side: torch.nonzero(repair_mask[:, side_index], as_tuple=False)
            .flatten()
            .tolist()
            for side_index, side in enumerate(SIDES)
        }
    return identity


def geometry_from_world_parameters(
    runtime: RawManoRuntime,
    parameters: dict[str, np.ndarray],
    valid: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    length = int(valid.shape[1])
    verts_w = torch.full((length, 2, 778, 3), float("nan"))
    joints_w = torch.full((length, 2, 21, 3), float("nan"))
    for side_index, side in enumerate(SIDES):
        joints, verts = runtime.geometry(
            side,
            torch.from_numpy(parameters["rot"][side_index]).float(),
            torch.from_numpy(parameters["hand_pose"][side_index]).float(),
            torch.from_numpy(parameters["betas"][side_index]).float(),
            corrected_left=side == "left",
        )
        translation = torch.from_numpy(parameters["trans"][side_index]).float()
        verts = verts + translation[:, None]
        joints = canonicalize_mano21_joints(joints + translation[:, None], verts)
        side_valid = torch.from_numpy(valid[side_index]).bool()
        verts_w[side_valid, side_index] = verts[side_valid]
        joints_w[side_valid, side_index] = joints[side_valid]
    return verts_w, joints_w


def materialize_hawor_geometry(
    args: argparse.Namespace,
    row: dict[str, Any],
    cache_path: Path,
    repair_mask: torch.Tensor | None = None,
) -> tuple[dict[str, Any], Path]:
    seq = str(row["seq"])
    base_path = (
        args.hawor_output_root / "frontend" / f"seq_{seq}" / "hawor_base_prediction.pt"
    )
    prediction_path = (
        args.hawor_output_root / "predictions" / f"seq_{seq}" / "predict_output.pt"
    )
    for path in (base_path, prediction_path, args.hawor_weight):
        if not path.is_file():
            raise FileNotFoundError(path)
    identity = hawor_geometry_cache_identity(
        row, base_path, prediction_path, args.hawor_weight, repair_mask
    )
    if cache_path.is_file() and not args.force_hawor_geometry:
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("identity") == identity:
            print(f"[fair-vis] HaWoR geometry cache current: {cache_path}", flush=True)
            return cached, prediction_path

    print(f"[fair-vis] replaying HaWoR infiller for seq_{seq}", flush=True)
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    scored = torch.load(prediction_path, map_location="cpu", weights_only=False)
    manifest_observed = row_observed_mask(row)
    native_observed = torch.as_tensor(base["observed_mask"]).bool()
    if repair_mask is None:
        repair_mask = torch.zeros_like(native_observed)
    else:
        repair_mask = torch.as_tensor(repair_mask).bool()
        if repair_mask.shape != native_observed.shape:
            raise ValueError(f"seq_{seq}: detector repair mask shape mismatch")
    observed = native_observed & ~repair_mask
    target = row_target_mask(row)
    display_target, display_segments = expanded_detector_missing_spans(row, observed)
    unscored_detector_miss = display_target & ~target
    if bool(repair_mask.any()):
        print(
            f"[fair-vis] seq_{seq}: HaWoR detector-repaired observations "
            f"removed={int(repair_mask.sum())}",
            flush=True,
        )
    elif not torch.equal(observed, manifest_observed):
        # A debounced Ours-only visualization intentionally changes Ours'
        # conditions without rerunning the released HaWoR baseline.  Verify
        # that the exact difference is accounted for by the manifest's
        # audited removals, then render HaWoR with its native observations.
        restored = manifest_observed.clone()
        removed = row.get("short_observation_indices_removed", {})
        for side_index, side in enumerate(SIDES):
            indices = removed.get(side, [])
            if indices:
                restored[torch.as_tensor(indices).long(), side_index] = True
        if not torch.equal(observed, restored):
            raise RuntimeError(f"seq_{seq}: HaWoR frontend observation mask drift")
        print(
            f"[fair-vis] seq_{seq}: HaWoR keeps native observations; "
            "Ours uses audited debounce",
            flush=True,
        )

    source_sample = load_eval_sample(Path(row["source_h5"]))
    previous_cwd = Path.cwd()
    try:
        model_args = argparse.Namespace(
            hawor_root=args.hawor_root,
            device=args.device,
            weight=args.hawor_weight,
        )
        model = load_infiller(model_args)
        from hawor.utils.rotation import angle_axis_to_rotation_matrix
        from lib.eval_utils.custom_utils import cam2world_convert
        from lib.eval_utils.filling_utils import filling_postprocess, filling_preprocess

        parameters, valid = camera_to_world_parameters(
            source_sample,
            base,
            angle_axis_to_rotation_matrix=angle_axis_to_rotation_matrix,
            cam2world_convert=cam2world_convert,
        )
        valid = valid.copy()
        valid[repair_mask.cpu().numpy().T] = False
        runtime = RawManoRuntime(args.mano_assets_root)
        verts_w, joints_w = geometry_from_world_parameters(runtime, parameters, valid)
        windows: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        device = torch.device(args.device)
        with torch.inference_mode():
            for segment in display_segments:
                start = int(segment["start"])
                end = int(segment["end_exclusive"])
                side_index = int(segment["side_index"])
                segment_valid = valid.copy()
                segment_valid[side_index, start:end] = False
                selected, metadata = select_max_coverage_window(
                    segment_valid,
                    start=start,
                    end=end,
                    side_index=side_index,
                    max_len=120,
                )
                if selected is None:
                    skipped.append(
                        {
                            "start": start,
                            "end_exclusive": end,
                            "side_index": side_index,
                            **metadata,
                        }
                    )
                    continue
                window_start, window_end = selected
                seq_valid = segment_valid[:, window_start:window_end].copy()
                filling_seq = {
                    key: value[:, window_start:window_end].copy()
                    for key, value in parameters.items()
                }
                seed_first_frame(filling_seq, seq_valid)
                filling_seq["valid"] = seq_valid
                filling_input, transform = filling_preprocess(filling_seq)
                original_length = len(filling_input)
                filling_tensor = (
                    torch.from_numpy(filling_input).float().unsqueeze(1).to(device)
                )
                if original_length < 120:
                    pad = 120 - original_length
                    filling_tensor = torch.cat(
                        (filling_tensor, filling_tensor[-1:].repeat(pad, 1, 1)), dim=0
                    )
                    valid_padding = np.concatenate(
                        (seq_valid, np.ones((2, pad), dtype=bool)), axis=1
                    )
                else:
                    valid_padding = seq_valid
                common_valid = torch.from_numpy(valid_padding.all(axis=0)).to(device)
                data_mask = torch.zeros(
                    (120, 1, 1), dtype=filling_tensor.dtype, device=device
                )
                data_mask[common_valid, 0, 0] = 1
                attention_mask = (~common_valid[None, None, None, :]).expand(
                    1, 1, 120, 120
                )
                output = model(
                    filling_tensor,
                    torch.zeros((120, 120), dtype=torch.bool, device=device),
                    data_mask,
                    attention_mask,
                )
                output = (
                    output.permute(1, 0, 2).reshape(120, 2, -1).cpu()[:original_length]
                )
                filled = filling_postprocess(output, transform)
                span_start = start
                span_end = end
                write_start = max(span_start, window_start)
                write_end = min(span_end, window_end)
                if write_start >= write_end:
                    skipped.append(
                        {
                            "start": start,
                            "end_exclusive": end,
                            "side_index": side_index,
                            "reason": "unobserved_span_outside_selected_window",
                        }
                    )
                    continue
                local_start = write_start - window_start
                local_end = write_end - window_start
                side = SIDES[side_index]
                hand_joints, hand_verts = runtime.geometry(
                    side,
                    torch.from_numpy(
                        filled["rot"][side_index, local_start:local_end]
                    ).float(),
                    torch.from_numpy(
                        filled["hand_pose"][side_index, local_start:local_end]
                    ).float(),
                    torch.from_numpy(
                        filled["betas"][side_index, local_start:local_end]
                    ).float(),
                    corrected_left=side == "left",
                )
                translation = torch.from_numpy(
                    filled["trans"][side_index, local_start:local_end]
                ).float()
                hand_verts = hand_verts + translation[:, None]
                hand_joints = canonicalize_mano21_joints(
                    hand_joints + translation[:, None], hand_verts
                )
                verts_w[write_start:write_end, side_index] = hand_verts
                joints_w[write_start:write_end, side_index] = hand_joints
                windows.append(
                    {
                        "start": start,
                        "end_exclusive": end,
                        "side_index": side_index,
                        "window_start": window_start,
                        "window_end_exclusive": window_end,
                        "visual_write_start": write_start,
                        "visual_write_end_exclusive": write_end,
                        **metadata,
                    }
                )
    finally:
        os.chdir(previous_cwd)

    valid_out = finite_geometry(verts_w, joints_w)
    max_error = None
    if not bool(repair_mask.any()):
        scored_joints_c0 = as_tensor(scored["pred_joints_c0"])
        t_w2c0 = as_tensor(source_sample["T_w2c_raw"])[0]
        rebuilt_c0 = world_points_to_c0(joints_w, t_w2c0)
        comparable = (
            torch.isfinite(scored_joints_c0).reshape(*valid_out.shape, -1).all(-1)
            & valid_out
        )
        max_error = 0.0
        if bool(comparable.any()):
            max_error = float(
                (rebuilt_c0[comparable] - scored_joints_c0[comparable]).abs().max()
            )
        if max_error > 2e-4:
            raise RuntimeError(
                f"seq_{seq}: replayed HaWoR geometry differs from scored joints by {max_error} m"
            )
    payload = {
        "schema": HAWOR_GEOMETRY_SCHEMA,
        "identity": identity,
        "verts_w": verts_w,
        "joints_w": joints_w,
        "valid": valid_out,
        "observed_mask": observed,
        "target_mask": target,
        "unscored_detector_miss_mask": unscored_detector_miss,
        "segment_windows": windows,
        "skipped_segments": skipped,
        "scored_joint_max_abs_error_m": max_error,
        "detector_repair_mask": repair_mask,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    replay_message = f"{max_error:.3g} m" if max_error is not None else "n/a (repaired)"
    print(
        f"[fair-vis] wrote HaWoR geometry {cache_path}; score replay error={replay_message}",
        flush=True,
    )
    return payload, prediction_path


def faces(runtime: RawManoRuntime) -> tuple[np.ndarray, np.ndarray]:
    values = []
    for side in SIDES:
        face = runtime.layers[side].get_mano_closed_faces()
        if torch.is_tensor(face):
            face = face.detach().cpu().numpy()
        values.append(np.asarray(face, dtype=np.int32))
    return values[0], values[1]


def square_bbox_iou(first: torch.Tensor, second: torch.Tensor) -> float:
    first_xy1 = first[:2] - first[2] / 2
    first_xy2 = first[:2] + first[2] / 2
    second_xy1 = second[:2] - second[2] / 2
    second_xy2 = second[:2] + second[2] / 2
    intersection_size = (torch.minimum(first_xy2, second_xy2) - torch.maximum(
        first_xy1, second_xy1
    )).clamp_min(0)
    intersection = float(intersection_size.prod())
    union = float(first[2].square() + second[2].square()) - intersection
    return intersection / union if union > 0 else 0.0


def bbox_temporal_cost(
    boxes: torch.Tensor,
    observed: torch.Tensor,
    frame: int,
    side: int,
    radius: int = 5,
) -> tuple[float, int | None]:
    candidates = [
        other
        for distance in range(1, radius + 1)
        for other in (frame - distance, frame + distance)
        if 0 <= other < boxes.shape[0] and bool(observed[other, side])
    ]
    if not candidates:
        return float("inf"), None
    current = boxes[frame, side]
    best = (float("inf"), None)
    for other in candidates:
        reference = boxes[other, side]
        scale = float((current[2] + reference[2]).clamp_min(1)) / 2
        center_cost = float(torch.linalg.vector_norm(current[:2] - reference[:2])) / scale
        scale_cost = abs(math.log(float(current[2].clamp_min(1) / reference[2].clamp_min(1))))
        cost = center_cost + scale_cost
        if cost < best[0]:
            best = (cost, other)
    return best


def repair_duplicate_hand_boxes(
    methods: dict[str, MethodGeometry], sample: dict[str, Any]
) -> list[dict[str, Any]]:
    boxes = as_tensor(sample["bbx_xys"])
    observed = methods["ours_regression"].observed.clone()
    repairs: list[dict[str, Any]] = []
    for frame in range(min(boxes.shape[0], observed.shape[0])):
        if not bool(observed[frame].all()):
            continue
        overlap = square_bbox_iou(boxes[frame, 0], boxes[frame, 1])
        if overlap < 0.65:
            continue
        costs = [
            bbox_temporal_cost(boxes, observed, frame, side) for side in range(2)
        ]
        # Require an unambiguous side discontinuity; ordinary interacting hands
        # may legitimately overlap and must not be smoothed away.
        ordered = sorted(range(2), key=lambda side: costs[side][0])
        keep_side, repair_side = ordered
        if not math.isfinite(costs[keep_side][0]):
            continue
        if costs[repair_side][0] < max(0.9, costs[keep_side][0] + 0.75):
            continue
        method_records = {}
        for key, method in methods.items():
            previous = next(
                (
                    other
                    for other in range(frame - 1, -1, -1)
                    if bool(method.valid[other, repair_side])
                ),
                None,
            )
            following = next(
                (
                    other
                    for other in range(frame + 1, method.valid.shape[0])
                    if bool(method.valid[other, repair_side])
                ),
                None,
            )
            if previous is None or following is None:
                continue
            alpha = (frame - previous) / (following - previous)
            method.verts_w[frame, repair_side] = torch.lerp(
                method.verts_w[previous, repair_side],
                method.verts_w[following, repair_side],
                alpha,
            )
            method.joints_w[frame, repair_side] = torch.lerp(
                method.joints_w[previous, repair_side],
                method.joints_w[following, repair_side],
                alpha,
            )
            method.observed[frame, repair_side] = False
            method.unscored_detector_miss[frame, repair_side] = True
            method_records[key] = {
                "previous_frame": previous,
                "following_frame": following,
            }
        if method_records:
            repairs.append(
                {
                    "frame": frame,
                    "repaired_side": SIDES[repair_side],
                    "kept_side": SIDES[keep_side],
                    "bbox_iou": overlap,
                    "temporal_costs": {
                        SIDES[side]: costs[side][0] for side in range(2)
                    },
                    "temporal_reference_frames": {
                        SIDES[side]: costs[side][1] for side in range(2)
                    },
                    "methods": method_records,
                }
            )
    return repairs


def load_scene(
    args: argparse.Namespace,
    metrics: dict[str, Any],
    row: dict[str, Any],
    seed: int,
    endecoder: MANOEnDecoder,
    runtime: RawManoRuntime,
) -> Scene:
    seq = str(row["seq"])
    run_root = args.metrics.parent
    sample_path = args.ours_sample_override or (
        run_root / "inputs" / f"seq_{seq}" / "sample.pt"
    )
    prediction_path = args.ours_prediction_override or (
        run_root / "predictions" / f"seed_{seed}" / f"seq_{seq}" / "predict_output.pt"
    )
    for path in (sample_path, prediction_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    sample = torch.load(sample_path, map_location="cpu", weights_only=False)
    prediction = torch.load(prediction_path, map_location="cpu", weights_only=False)
    methods = ours_methods(
        prediction, sample, row, endecoder, args.ours_visible_geometry
    )

    seq_output = args.output_dir / f"seq_{seq}"
    hawor_override = getattr(args, "hawor_geometry_override", None)
    if hawor_override is not None:
        hawor_cache_path = Path(hawor_override)
        if not hawor_cache_path.is_file():
            raise FileNotFoundError(hawor_cache_path)
        hawor = torch.load(hawor_cache_path, map_location="cpu", weights_only=False)
        hawor_prediction_path = (
            args.hawor_output_root
            / "predictions"
            / f"seq_{seq}"
            / "predict_output.pt"
        )
        print(f"[fair-vis] detector-repaired HaWoR geometry: {hawor_cache_path}", flush=True)
    else:
        hawor_cache_path = seq_output / "hawor_geometry_world.pt"
        hawor, hawor_prediction_path = materialize_hawor_geometry(
            args, row, hawor_cache_path
        )
    hawor_valid = torch.as_tensor(hawor["valid"]).bool()
    methods["hawor"] = MethodGeometry(
        key="hawor",
        label=METHOD_LABELS["hawor"],
        verts_w=as_tensor(hawor["verts_w"]),
        joints_w=as_tensor(hawor["joints_w"]),
        valid=hawor_valid,
        observed=torch.as_tensor(hawor["observed_mask"]).bool(),
        target=torch.as_tensor(hawor["target_mask"]).bool(),
        unscored_left=torch.zeros_like(hawor_valid),
        unscored_detector_miss=torch.as_tensor(
            hawor["unscored_detector_miss_mask"]
        ).bool(),
    )
    visual_repairs = (
        repair_duplicate_hand_boxes(methods, sample)
        if args.repair_duplicate_hand_boxes
        else []
    )
    for repair in visual_repairs:
        print(
            f"[fair-vis:repair] seq_{seq} frame={repair['frame']} "
            f"side={repair['repaired_side']} bbox_iou={repair['bbox_iou']:.3f}",
            flush=True,
        )

    gt_verts_w, gt_joints_w, gt_valid = load_gt_world(row, endecoder)
    length = min(
        int(row["length"]),
        gt_verts_w.shape[0],
        *(method.verts_w.shape[0] for method in methods.values()),
    )
    t_w2c = as_tensor(sample["T_w2c_raw"])[:length]
    camera_centers_w = torch.linalg.inv(t_w2c)[:, :3, 3]

    # load_first_pointcloud operates in camera-0.  Crop there using all method
    # meshes transformed back from world, then rigidly place the result in world.
    focus_w = torch.cat(
        [
            gt_verts_w[gt_valid].reshape(-1, 3),
            *[
                method.verts_w[method.valid].reshape(-1, 3)
                for method in methods.values()
                if bool(method.valid.any())
            ],
        ],
        dim=0,
    )
    focus_c0 = world_points_to_c0(focus_w, t_w2c[0]).numpy()
    xyz_c0, xyz_colors, pointcloud_meta = load_first_pointcloud(sample, focus_c0, args)
    xyz_points_w = c0_points_to_world(torch.from_numpy(xyz_c0), t_w2c[0]).numpy()
    pointcloud_meta = {
        **pointcloud_meta,
        "loader_coordinate_space": pointcloud_meta.get("coordinate_space"),
        "coordinate_space": "HOT3D world",
        "world_transform": "inverse(sample.T_w2c_raw[0])",
    }
    return Scene(
        seq=seq,
        length=length,
        sample_path=sample_path,
        prediction_path=prediction_path,
        hawor_prediction_path=hawor_prediction_path,
        image_paths=[str(path) for path in sample["image_paths"][:length]],
        xyz_points_w=xyz_points_w,
        xyz_colors=xyz_colors,
        pointcloud_meta=pointcloud_meta,
        camera_centers_w=camera_centers_w,
        gt_verts_w=gt_verts_w[:length],
        gt_joints_w=gt_joints_w[:length],
        gt_valid=gt_valid[:length],
        methods=methods,
        faces=faces(runtime),
        row=row,
        visual_repairs=visual_repairs,
    )


def status(method: MethodGeometry, frame: int, side: int) -> str:
    if not bool(method.valid[frame, side]):
        if bool(method.target[frame, side]):
            return "missing target"
        return "no prediction"
    if bool(method.target[frame, side]):
        return "evaluated infill"
    if bool(method.unscored_detector_miss[frame, side]):
        return "unscored detector-miss completion"
    if bool(method.unscored_left[frame, side]):
        return "unscored left prediction"
    if bool(method.observed[frame, side]):
        return "observed regression"
    return "prediction"


def status_color(method: MethodGeometry, frame: int, side: int) -> np.ndarray:
    if bool(method.target[frame, side]):
        return TARGET_COLOR
    if bool(method.unscored_detector_miss[frame, side]):
        return UNSCORED_RIGHT_COLOR
    if bool(method.unscored_left[frame, side]):
        return UNSCORED_LEFT_COLOR
    return OBSERVED_COLOR


def gap_at_frame(row: dict[str, Any], frame: int) -> dict[str, Any] | None:
    for segment in row["segments"]:
        if int(segment["start"]) <= frame < int(segment["end_exclusive"]):
            return segment
    return None


def missing_span_at_frame(row: dict[str, Any], frame: int) -> dict[str, Any] | None:
    for segment in row["segments"]:
        if (
            int(segment["unobserved_span_start"])
            <= frame
            < int(segment["unobserved_span_end_exclusive"])
        ):
            return segment
    return None


def scene_bounds(scene: Scene, margin: float) -> tuple[np.ndarray, float]:
    chunks = [scene.camera_centers_w.numpy()]
    gt_roots = scene.gt_joints_w[..., 0, :][scene.gt_valid]
    if gt_roots.numel():
        chunks.append(gt_roots.numpy())
    for method in scene.methods.values():
        roots = method.joints_w[..., 0, :][method.valid]
        if roots.numel():
            chunks.append(roots.numpy())
    points = np.concatenate(chunks, axis=0)
    mins, maxs = np.nanmin(points, axis=0), np.nanmax(points, axis=0)
    center = (mins + maxs) * 0.5
    half_span = max(float(np.max(maxs - mins)) * 0.5 + margin, 0.15)
    return center, half_span


def add_mesh(
    ax: Any, verts: np.ndarray, faces_: np.ndarray, color: np.ndarray, alpha: float
) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    ax.add_collection3d(
        Poly3DCollection(
            verts[faces_],
            facecolor=(*color, alpha),
            edgecolor=(*color * 0.62, min(alpha * 0.45, 0.38)),
            linewidth=0.08,
        )
    )


def render_frame(
    scene: Scene,
    frame: int,
    center: np.ndarray,
    half_span: float,
    args: argparse.Namespace,
) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(args.width, args.height), dpi=args.dpi)
    grid = fig.add_gridspec(2, 4, width_ratios=(1.28, 1.0, 1.0, 1.0))
    rgb_ax = fig.add_subplot(grid[:, 0])
    axes = {
        key: (
            fig.add_subplot(grid[0, column], projection="3d"),
            fig.add_subplot(grid[1, column], projection="3d"),
        )
        for column, key in enumerate(METHOD_KEYS, start=1)
    }
    rgb_bgr = cv2.imread(scene.image_paths[frame], cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(scene.image_paths[frame])
    rgb_ax.imshow(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB))
    rgb_ax.set_title(f"RGB | seq_{scene.seq} | frame {frame}/{scene.length - 1}")
    rgb_ax.axis("off")
    cameras = scene.camera_centers_w[: frame + 1].numpy()

    def configure(ax: Any) -> None:
        ax.set_xlim(center[0] - half_span, center[0] + half_span)
        ax.set_ylim(center[1] - half_span, center[1] + half_span)
        ax.set_zlim(center[2] - half_span, center[2] + half_span)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=args.elev, azim=args.azim)
        ax.tick_params(labelsize=5)
        ax.set_xlabel("World X (m)", fontsize=6)
        ax.set_ylabel("World Y (m)", fontsize=6)
        ax.set_zlabel("World Z (m)", fontsize=6)
        ax.plot(
            cameras[:, 0],
            cameras[:, 1],
            cameras[:, 2],
            color=CAMERA_COLOR,
            alpha=0.35,
            linewidth=0.8,
        )
        ax.scatter(*cameras[-1], color=CAMERA_COLOR, marker="^", s=18)

    for key in METHOD_KEYS:
        method = scene.methods[key]
        pred_ax, overlay_ax = axes[key]
        for ax in (pred_ax, overlay_ax):
            configure(ax)
        labels: list[str] = []
        errors: list[str] = []
        for side in range(2):
            side_name = SIDES[side]
            state = status(method, frame, side)
            labels.append(f"{side_name}: {state}")
            if bool(scene.gt_valid[frame, side]):
                add_mesh(
                    overlay_ax,
                    scene.gt_verts_w[frame, side].numpy(),
                    scene.faces[side],
                    GT_COLOR,
                    0.25,
                )
            if bool(method.valid[frame, side]):
                color = status_color(method, frame, side)
                verts = method.verts_w[frame, side].numpy()
                add_mesh(pred_ax, verts, scene.faces[side], color, 0.78)
                add_mesh(overlay_ax, verts, scene.faces[side], color, 0.66)
                if bool(scene.gt_valid[frame, side]):
                    error = (
                        torch.linalg.norm(
                            method.joints_w[frame, side]
                            - scene.gt_joints_w[frame, side],
                            dim=-1,
                        ).mean()
                        * 1000.0
                    )
                    errors.append(f"{side_name[0].upper()} {float(error):.1f} mm")
        for side in range(2):
            valid = method.valid[: frame + 1, side]
            if bool(valid.any()):
                roots = method.joints_w[: frame + 1, side, 0][valid].numpy()
                for ax in (pred_ax, overlay_ax):
                    ax.plot(
                        roots[:, 0],
                        roots[:, 1],
                        roots[:, 2],
                        color=OBSERVED_COLOR,
                        alpha=0.42,
                        linewidth=0.8,
                    )
        subtitle = " | ".join(labels)
        error_text = " | ".join(errors) if errors else "no GT-comparable prediction"
        pred_ax.set_title(
            f"{method.label}\nPRED ONLY\n{subtitle}\n{error_text}", fontsize=8
        )
        overlay_ax.set_title(
            f"{method.label}\nGT + PRED\n{subtitle}\n{error_text}", fontsize=8
        )

    segment = gap_at_frame(scene.row, frame)
    gap_text = "outside right-hand target gaps"
    if segment is not None:
        gap_text = (
            f"gap [{segment['start']}, {segment['end_exclusive']}) | "
            f"len={segment['length']} | {segment['context']}"
        )
    else:
        segment = missing_span_at_frame(scene.row, frame)
        if segment is not None:
            gap_text = (
                "unscored detector-miss extension | "
                f"span [{segment['unobserved_span_start']}, "
                f"{segment['unobserved_span_end_exclusive']})"
            )
    fig.suptitle(
        "Fair infill world-space comparison — "
        f"Ours visible={args.ours_visible_geometry} — {gap_text}",
        fontsize=12,
    )
    fig.legend(
        handles=[
            Patch(facecolor=GT_COLOR, alpha=0.7, label="GT"),
            Patch(facecolor=OBSERVED_COLOR, alpha=0.8, label="observed regression"),
            Patch(facecolor=TARGET_COLOR, alpha=0.8, label="evaluated right infill"),
            Patch(facecolor=UNSCORED_LEFT_COLOR, alpha=0.8, label="Ours unscored left"),
            Patch(
                facecolor=UNSCORED_RIGHT_COLOR,
                alpha=0.8,
                label="unscored detector-miss completion",
            ),
        ],
        loc="lower center",
        ncol=5,
        fontsize=8,
    )
    fig.subplots_adjust(
        left=0.01, right=0.995, bottom=0.08, top=0.90, wspace=0.01, hspace=0.16
    )
    fig.canvas.draw()
    rgb = np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return rgb


def encode_h264(staging: Path, output: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        candidate = Path(sys.executable).with_name("ffmpeg")
        ffmpeg = str(candidate) if candidate.is_file() else None
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found")
    encoded = output.with_name(f".{output.stem}.h264.tmp.mp4")
    encoded.unlink(missing_ok=True)
    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(staging),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(encoded),
            ],
            check=True,
        )
        os.replace(encoded, output)
    finally:
        encoded.unlink(missing_ok=True)


def render_video(scene: Scene, output: Path, args: argparse.Namespace) -> list[int]:
    frames = selected_frame_indices(scene.length, args.frame_stride, args.max_frames)
    center, half_span = scene_bounds(scene, args.axis_margin)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.stem}.mp4v.tmp.mp4")
    staging.unlink(missing_ok=True)
    writer: cv2.VideoWriter | None = None
    try:
        for index, frame in enumerate(frames, 1):
            rgb = render_frame(scene, frame, center, half_span, args)
            if writer is None:
                height, width = rgb.shape[:2]
                writer = cv2.VideoWriter(
                    str(staging),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    args.fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer: {staging}")
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if index == 1 or index == len(frames) or index % 25 == 0:
                print(
                    f"[fair-vis:mp4] seq_{scene.seq} {index}/{len(frames)} frame={frame}",
                    flush=True,
                )
    finally:
        if writer is not None:
            writer.release()
    try:
        encode_h264(staging, output)
    finally:
        staging.unlink(missing_ok=True)
    print(f"[fair-vis:mp4] wrote {output}", flush=True)
    return frames


def rgba(color: np.ndarray, alpha: int) -> tuple[int, int, int, int]:
    rgb = np.clip(color * 255.0, 0, 255).round().astype(np.uint8)
    return int(rgb[0]), int(rgb[1]), int(rgb[2]), alpha


def clear_entity(rr: Any, path: str) -> None:
    rr_log(rr, path, rr.Clear(recursive=True))


def rerun_status(scene: Scene, method: MethodGeometry, frame: int) -> str:
    segment = gap_at_frame(scene.row, frame)
    gap = "none"
    if segment is not None:
        gap = f"[{segment['start']}, {segment['end_exclusive']}) len={segment['length']} {segment['context']}"
    else:
        segment = missing_span_at_frame(scene.row, frame)
        if segment is not None:
            gap = (
                "unscored detector-miss extension within "
                f"[{segment['unobserved_span_start']}, "
                f"{segment['unobserved_span_end_exclusive']})"
            )
    rows = [
        f"# {method.label}",
        "",
        f"seq_{scene.seq}, frame {frame}/{scene.length - 1}",
        "",
        f"Right-hand evaluation gap: `{gap}`",
        "",
        "| hand | state | MPJPE |",
        "|---|---|---:|",
    ]
    for side, side_name in enumerate(SIDES):
        state = status(method, frame, side)
        error = "—"
        if bool(method.valid[frame, side] and scene.gt_valid[frame, side]):
            value = (
                torch.linalg.norm(
                    method.joints_w[frame, side] - scene.gt_joints_w[frame, side],
                    dim=-1,
                ).mean()
                * 1000.0
            )
            error = f"{float(value):.1f} mm"
        rows.append(f"| {side_name} | {state} | {error} |")
    rows.extend(
        [
            "",
            "Green=GT; blue=observed; red=evaluated right infill; purple=unscored detector-miss completion; orange=unscored Ours left.",
        ]
    )
    return "\n".join(rows)


def send_blueprint(rr: Any, scene: Scene, args: argparse.Namespace) -> None:
    try:
        import rerun.blueprint as rrb

        tabs = []
        for key in METHOD_KEYS:
            root = f"/methods/{key}"
            tabs.append(
                rrb.Horizontal(
                    rrb.Spatial3DView(origin=root, name="HOT3D world meshes"),
                    rrb.Vertical(
                        rrb.Spatial2DView(origin="/shared/rgb", name="RGB"),
                        rrb.TextDocumentView(
                            origin=f"{root}/status", name="frame status"
                        ),
                        row_shares=[0.72, 0.28],
                    ),
                    column_shares=[0.72, 0.28],
                    name=METHOD_LABELS[key],
                )
            )
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Tabs(*tabs, active_tab=0),
                rrb.TimePanel(
                    state=rrb.PanelState.Expanded, timeline="frame", fps=args.fps
                ),
                collapse_panels=True,
            )
        )
    except Exception as exc:
        print(f"[warn] could not install Rerun blueprint: {exc}", file=sys.stderr)


def export_rerun(scene: Scene, output: Path, args: argparse.Namespace) -> list[int]:
    rr = import_rerun()
    recording_args = argparse.Namespace(
        output=output,
        app_id="hot3d_fair_infill_world",
        spawn=args.spawn,
    )
    start_recording(rr, recording_args)
    send_blueprint(rr, scene, args)
    frames = selected_frame_indices(scene.length, args.frame_stride, args.max_frames)

    # RGB is shared by all three method tabs.
    for frame in frames:
        rr_set_frame(rr, frame)
        image = cv2.imread(scene.image_paths[frame], cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(scene.image_paths[frame])
        rr_log(rr, "/shared/rgb", rr.Image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))

    for key in METHOD_KEYS:
        method = scene.methods[key]
        root = f"/methods/{key}"
        colors = scene.xyz_colors
        if colors is None:
            point_colors = np.tile(
                np.asarray((145, 145, 145, 180), dtype=np.uint8),
                (len(scene.xyz_points_w), 1),
            )
        else:
            rgb = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
            point_colors = np.concatenate(
                (rgb, np.full((len(rgb), 1), 205, dtype=np.uint8)), axis=1
            )
        rr_points(
            rr,
            f"{root}/world/first_frame_xyzmap",
            scene.xyz_points_w,
            point_colors,
            args.point_radius,
            static=True,
        )
        rr_line(
            rr,
            f"{root}/world/camera_trajectory",
            scene.camera_centers_w.numpy(),
            rgba(CAMERA_COLOR, 180),
            args.trajectory_radius,
            static=True,
        )
        rr_points(
            rr,
            f"{root}/world/camera_start",
            scene.camera_centers_w[:1].numpy(),
            rgba(CAMERA_COLOR, 255),
            args.trajectory_radius * 3,
            static=True,
            labels=["camera frame 0"],
        )
        for side, side_name in enumerate(SIDES):
            gt_valid = scene.gt_valid[:, side]
            if bool(gt_valid.any()):
                rr_line(
                    rr,
                    f"{root}/trajectories/gt/{side_name}",
                    scene.gt_joints_w[gt_valid, side, 0].numpy(),
                    rgba(GT_COLOR, 120),
                    args.trajectory_radius * 0.65,
                    static=True,
                )
            pred_valid = method.valid[:, side]
            if bool(pred_valid.any()):
                rr_line(
                    rr,
                    f"{root}/trajectories/pred/{side_name}",
                    method.joints_w[pred_valid, side, 0].numpy(),
                    rgba(OBSERVED_COLOR, 135),
                    args.trajectory_radius,
                    static=True,
                )

        for index, frame in enumerate(frames, 1):
            rr_set_frame(rr, frame)
            for side, side_name in enumerate(SIDES):
                gt_path = f"{root}/hands/gt/{side_name}/mesh"
                pred_path = f"{root}/hands/pred/{side_name}/mesh"
                if bool(scene.gt_valid[frame, side]):
                    rr_mesh(
                        rr,
                        gt_path,
                        scene.gt_verts_w[frame, side].numpy(),
                        scene.faces[side],
                        rgba(GT_COLOR, 105),
                    )
                else:
                    clear_entity(rr, gt_path)
                if bool(method.valid[frame, side]):
                    rr_mesh(
                        rr,
                        pred_path,
                        method.verts_w[frame, side].numpy(),
                        scene.faces[side],
                        rgba(status_color(method, frame, side), 225),
                    )
                else:
                    clear_entity(rr, pred_path)
            rr_log(
                rr,
                f"{root}/status",
                rr.TextDocument(
                    rerun_status(scene, method, frame), media_type="text/markdown"
                ),
            )
            if index == 1 or index == len(frames) or index % 50 == 0:
                print(
                    f"[fair-vis:rerun] {method.label} {index}/{len(frames)}", flush=True
                )
    print(f"[fair-vis:rerun] wrote {output}", flush=True)
    return frames


def scene_summary(
    scene: Scene,
    args: argparse.Namespace,
    seed: int,
    outputs: dict[str, str],
    rendered_frames: list[int],
) -> dict[str, Any]:
    return {
        "schema": "hot3d_fair_infill_world_visualization_v1",
        "seq": scene.seq,
        "coordinate_space": "HOT3D world",
        "units": "meters",
        "metrics": str(args.metrics),
        "seed": seed,
        "ours_visible_geometry": args.ours_visible_geometry,
        "metric_consistent_ours_visible_geometry": (
            args.ours_visible_geometry == "direct"
            and not args.repair_duplicate_hand_boxes
        ),
        "visualization_only_duplicate_hand_repair": {
            "enabled": args.repair_duplicate_hand_boxes,
            "repairs": scene.visual_repairs,
            "changes_predictions_or_metrics": False,
        },
        "sample": str(scene.sample_path),
        "ours_prediction": str(scene.prediction_path),
        "hawor_prediction": str(scene.hawor_prediction_path),
        "outputs": outputs,
        "rendered_frames": rendered_frames,
        "pointcloud": scene.pointcloud_meta,
        "left_hand_policy": {
            "ours": "direct regression on all finite frames; detector-missing slots are orange and unscored",
            "hawor": "released image-regressor MANO only on valid observed slots; no left-gap fallback",
        },
        "right_hand_visual_policy": (
            "write predictions over each target gap's full connected detector-missing "
            "span; original off-image targets are red/scored and added in-frame "
            "detector misses are purple/unscored"
        ),
        "methods": {
            key: {
                "label": method.label,
                "valid_hand_frames": int(method.valid.sum()),
                "observed_hand_frames": int((method.valid & method.observed).sum()),
                "valid_target_hand_frames": int((method.valid & method.target).sum()),
                "requested_target_hand_frames": int(method.target.sum()),
                "unscored_left_hand_frames": int(method.unscored_left.sum()),
                "unscored_detector_miss_hand_frames": int(
                    method.unscored_detector_miss.sum()
                ),
            }
            for key, method in scene.methods.items()
        },
    }


def main() -> None:
    args = parse_args()
    if not args.metrics.is_file():
        raise FileNotFoundError(args.metrics)
    metrics = read_json(args.metrics)
    manifest_path = Path(metrics["manifest"]).expanduser().resolve()
    manifest = read_json(manifest_path)
    manifest_hash = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    expected_hash = metrics.get("manifest_sha256")
    if expected_hash is not None and manifest_hash != expected_hash:
        raise RuntimeError(
            f"metrics/manifest hash mismatch: {expected_hash} != {manifest_hash}"
        )
    target_hand = manifest.get("protocol", {}).get("target_hand")
    if target_hand != "right only; left hand is unscored context":
        raise ValueError(
            "This visualizer implements the fair right-hand protocol; got "
            f"target_hand={target_hand!r}"
        )
    rows = {str(row["seq"]): row for row in manifest["sequences"]}
    missing = [seq for seq in args.seq if seq not in rows]
    if missing:
        raise KeyError(f"Sequences are absent from the metrics manifest: {missing}")
    available_seeds = [int(seed) for seed in metrics.get("seeds", [])]
    seed = args.seed if args.seed is not None else available_seeds[0]
    if available_seeds and seed not in available_seeds:
        raise ValueError(f"seed {seed} is absent from metrics seeds {available_seeds}")

    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).eval()
    runtime = RawManoRuntime(args.mano_assets_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seq in args.seq:
        print(f"[fair-vis] loading seq_{seq}", flush=True)
        scene = load_scene(args, metrics, rows[seq], seed, endecoder, runtime)
        seq_dir = args.output_dir / f"seq_{seq}"
        seq_dir.mkdir(parents=True, exist_ok=True)
        outputs: dict[str, str] = {}
        rendered_frames: list[int] = []
        suffix = (
            ""
            if args.ours_visible_geometry == "direct"
            else f"_{args.ours_visible_geometry}"
        )
        if args.repair_duplicate_hand_boxes:
            suffix += "_duplicate_repaired"
        if "mp4" in args.formats:
            path = seq_dir / f"fair_infill_world_comparison{suffix}.mp4"
            rendered_frames = render_video(scene, path, args)
            outputs["mp4"] = str(path)
        if "rerun" in args.formats:
            path = seq_dir / f"fair_infill_world_methods{suffix}.rrd"
            frames = export_rerun(scene, path, args)
            rendered_frames = rendered_frames or frames
            outputs["rerun"] = str(path)
        summary = scene_summary(scene, args, seed, outputs, rendered_frames)
        summary_path = seq_dir / f"summary{suffix}.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[fair-vis] summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
