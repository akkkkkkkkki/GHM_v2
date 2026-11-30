from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from scipy.spatial.transform import Rotation


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.h5_sample import load_eval_sample  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    gt_geometry_schema,
    masked_mean_l2_mm,
    masked_pa_mpjpe_mm,
    masked_segment_motion_metrics,
    root_relative,
    uses_hot3d_corrected_left_gt,
)


DEFAULT_PROCESSED_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed"
)
DEFAULT_MANO_ROOT = ROOT_DIR / "assets" / "mano_v1_2"
ANCHORED_GT_CACHE_VERSION = 2


def load_pt(path: Path) -> dict[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, dict):
        raise TypeError(f"Expected a dict in {path}, got {type(value)!r}")
    return value


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}, got {type(value)!r}")
    return value


def quat_wxyz_to_matrix(value: list[float]) -> np.ndarray:
    quat_xyzw = [value[1], value[2], value[3], value[0]]
    return Rotation.from_quat(quat_xyzw).as_matrix().astype(np.float32)


def world_from_camera_matrix(value: dict[str, Any]) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = quat_wxyz_to_matrix(value["quaternion_wxyz"])
    matrix[:3, 3] = np.asarray(value["translation_xyz"], dtype=np.float32)
    return matrix


def bbox_intersects_image(box: Any, width: int, height: int) -> bool:
    if not isinstance(box, list) or len(box) != 4:
        return False
    x1, y1, x2, y2 = [float(item) for item in box]
    return max(0.0, min(float(width), x2) - max(0.0, x1)) > 0.0 and max(
        0.0, min(float(height), y2) - max(0.0, y1)
    ) > 0.0


def contiguous_lengths(mask: torch.Tensor) -> list[int]:
    lengths: list[int] = []
    start: int | None = None
    for index, selected in enumerate(mask.tolist()):
        if selected and start is None:
            start = index
        if start is not None and (not selected or index == len(mask) - 1):
            end = index + 1 if selected and index == len(mask) - 1 else index
            lengths.append(end - start)
            start = None
    return lengths


def first_nonzero_shape(sample: dict[str, Any], side_index: int) -> torch.Tensor:
    all_shapes = torch.as_tensor(sample["mano_params_w"]["shape"]).float()
    shape = all_shapes[:, side_index]
    valid = shape.abs().sum(dim=-1) > 0
    if valid.any():
        return shape[valid][0]
    # HOT3D-Clips packaging uses one sequence-level shape for both hands. If a
    # hand is invisible for the entire clip its packaged side is all zeros, so
    # recover the shared shape from the other hand.
    fallback_valid = all_shapes.abs().sum(dim=-1) > 0
    if fallback_valid.any():
        frame_index, fallback_side = torch.nonzero(fallback_valid)[0].tolist()
        return all_shapes[frame_index, fallback_side]
    raise ValueError(f"No nonzero MANO shape found for either side (requested {side_index})")


class RawManoRuntime:
    def __init__(self, mano_root: Path) -> None:
        import smplx
        from manotorch.manolayer import ManoLayer

        self.layers = {
            side: ManoLayer(
                mano_assets_root=str(mano_root),
                side=side,
                use_pca=False,
                flat_hand_mean=True,
            )
            for side in ("left", "right")
        }
        self.corrected_left_layer = copy.deepcopy(self.layers["left"])
        shapedir_difference = torch.sum(
            torch.abs(
                self.layers["left"].th_shapedirs[:, 0, :]
                - self.layers["right"].th_shapedirs[:, 0, :]
            )
        )
        if float(shapedir_difference.detach().cpu()) < 1.0:
            with torch.no_grad():
                self.corrected_left_layer.th_shapedirs[:, 0, :] *= -1
        self.corrected_left_layer.requires_grad_(False)
        self.corrected_left_layer.eval()
        model_root = mano_root / "models"
        self.pca_layers = {
            "left": smplx.create(
                str(model_root / "MANO_LEFT.pkl"),
                "mano",
                use_pca=True,
                is_rhand=False,
                num_pca_comps=15,
            ),
            "right": smplx.create(
                str(model_root / "MANO_RIGHT.pkl"),
                "mano",
                use_pca=True,
                is_rhand=True,
                num_pca_comps=15,
            ),
        }

    def expand_pose(self, side: str, pca: list[float]) -> torch.Tensor:
        coefficients = torch.as_tensor(pca, dtype=torch.float32).reshape(-1)
        layer = self.pca_layers[side]
        components = layer.hand_components[: coefficients.numel()].detach().cpu()
        mean = layer.hand_mean.detach().cpu()
        return mean + components.transpose(0, 1) @ coefficients

    def geometry(
        self,
        side: str,
        global_orient: torch.Tensor,
        pose: torch.Tensor,
        shape: torch.Tensor,
        *,
        corrected_left: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        theta = torch.cat([global_orient, pose], dim=-1)
        layer = (
            self.corrected_left_layer
            if side == "left" and corrected_left
            else self.layers[side]
        )
        with torch.no_grad():
            output = layer(theta, shape)
        return output.joints.detach().cpu(), output.verts.detach().cpu()

    def joints(
        self,
        side: str,
        global_orient: torch.Tensor,
        pose: torch.Tensor,
        shape: torch.Tensor,
    ) -> torch.Tensor:
        joints, _ = self.geometry(side, global_orient, pose, shape)
        return joints


def raw_sequence(
    sample: dict[str, Any],
    processed_root: Path,
    runtime: RawManoRuntime,
    *,
    anchored_only: bool = False,
) -> dict[str, Any]:
    meta = sample["meta"]
    corrected_left_gt = uses_hot3d_corrected_left_gt(sample, "hot3d")
    sequence_id = str(meta["sequence_id"])
    sequence_root = processed_root / sequence_id
    manifest = load_json(sequence_root / "frame_manifest.json")
    frames = manifest["frames"]
    length = min(int(sample["length"]), len(frames))

    gt_exists = torch.zeros(length, 2, dtype=torch.bool)
    annotation_visible = torch.zeros(length, 2, dtype=torch.bool)
    visibility = torch.zeros(length, 2, dtype=torch.float32)
    projected_inside = torch.zeros(length, 2, dtype=torch.int64)
    gt_joints = torch.full((length, 2, 21, 3), float("nan"), dtype=torch.float32)
    gt_verts = torch.full((length, 2, 778, 3), float("nan"), dtype=torch.float32)
    gt_transl = torch.full((length, 2, 3), float("nan"), dtype=torch.float32)
    packaged_gt_transl = sample.get("mano_params_w", {}).get("transl")
    if packaged_gt_transl is not None:
        packaged_gt_transl = torch.as_tensor(packaged_gt_transl).float()
        if packaged_gt_transl.ndim == 4 and packaged_gt_transl.shape[0] == 1:
            packaged_gt_transl = packaged_gt_transl[0]
        packaged_length = min(length, packaged_gt_transl.shape[0])
        gt_transl[:packaged_length] = packaged_gt_transl[:packaged_length]
        packaged_valid_for_transl = torch.as_tensor(
            sample["mask"]["hand_valid_mask"]
        ).bool()[:length]
        gt_transl[~packaged_valid_for_transl] = float("nan")
    gt_joints_c = torch.full_like(gt_joints, float("nan"))
    gt_verts_c = torch.full_like(gt_verts, float("nan"))
    pose_max_abs_diffs: list[float] = []

    sides = ("left", "right")
    r_rotate = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    frame_hands: list[dict[str, Any]] = []
    for frame_offset, frame in enumerate(frames[:length]):
        frame_idx = int(frame.get("frame_idx", frame_offset))
        hands_path = sequence_root / "processed_hands" / f"{frame_idx:06d}.hands.json"
        frame_hands.append(load_json(hands_path))

    for side_index, side in enumerate(sides):
        shape_one = first_nonzero_shape(sample, side_index)
        global_orient = torch.zeros(length, 3, dtype=torch.float32)
        pose = torch.zeros(length, 45, dtype=torch.float32)
        translation = torch.zeros(length, 3, dtype=torch.float32)
        valid_indices: list[int] = []

        for frame_offset, (frame, hands) in enumerate(
            zip(frames[:length], frame_hands)
        ):
            hand = hands.get(side)
            if not isinstance(hand, dict):
                continue
            mano_pose = hand.get("mano_pose", {})
            wrist = mano_pose.get("wrist_xform")
            pca = mano_pose.get("thetas")
            if not (
                isinstance(wrist, list)
                and len(wrist) >= 6
                and isinstance(pca, list)
                and len(pca) > 0
            ):
                continue
            gt_exists[frame_offset, side_index] = True
            global_orient[frame_offset] = torch.as_tensor(wrist[:3])
            translation[frame_offset] = torch.as_tensor(wrist[3:6])
            pose[frame_offset] = runtime.expand_pose(side, pca)
            valid_indices.append(frame_offset)

            raw_visibility = hand.get("visibilities_modeled", {}).get("214-1")
            visibility_value = float(raw_visibility) if raw_visibility is not None else 0.0
            visibility[frame_offset, side_index] = visibility_value
            box = hand.get("boxes_amodal", {}).get("214-1")
            width = int(frame.get("image_width", 1408))
            height = int(frame.get("image_height", 1408))
            annotation_visible[frame_offset, side_index] = (
                visibility_value > 0.0 and bbox_intersects_image(box, width, height)
            )

        if not valid_indices:
            continue
        shape = shape_one.unsqueeze(0).expand(length, -1)
        joints_model, verts_model = runtime.geometry(
            side,
            global_orient,
            pose,
            shape,
            corrected_left=corrected_left_gt and side == "left",
        )
        joints_world = joints_model + translation[:, None, :]
        verts_world = verts_model + translation[:, None, :]
        gt_joints[:, side_index] = joints_world
        gt_verts[:, side_index] = verts_world

        sample_valid = torch.as_tensor(sample["mask"]["hand_valid_mask"]).bool()[:length, side_index]
        compare = gt_exists[:, side_index] & sample_valid
        if compare.any():
            sample_pose = torch.as_tensor(sample["mano_params_w"]["pose"]).float()[
                :length, side_index
            ]
            pose_max_abs_diffs.append(
                float((pose[compare] - sample_pose[compare]).abs().max().item())
            )

        if anchored_only:
            continue

        for frame_offset, frame in enumerate(frames[:length]):
            if not gt_exists[frame_offset, side_index]:
                continue
            camera_value = frame["T_world_from_camera"]
            t_world_from_camera = torch.from_numpy(world_from_camera_matrix(camera_value))
            t_camera_from_world = torch.linalg.inv(t_world_from_camera)
            joints_cam = (
                t_camera_from_world[:3, :3] @ joints_world[frame_offset].transpose(0, 1)
            ).transpose(0, 1) + t_camera_from_world[:3, 3]
            verts_cam = (
                t_camera_from_world[:3, :3] @ verts_world[frame_offset].transpose(0, 1)
            ).transpose(0, 1) + t_camera_from_world[:3, 3]
            if frame.get("rotation_applied", "cw90") == "cw90":
                joints_cam = (r_rotate @ joints_cam.transpose(0, 1)).transpose(0, 1)
                verts_cam = (r_rotate @ verts_cam.transpose(0, 1)).transpose(0, 1)
            gt_joints_c[frame_offset, side_index] = joints_cam
            gt_verts_c[frame_offset, side_index] = verts_cam
            k_matrix = torch.as_tensor(frame["K_linear"], dtype=torch.float32)
            projected = (k_matrix @ joints_cam.transpose(0, 1)).transpose(0, 1)
            uv = projected[:, :2] / projected[:, 2:3]
            width = int(frame.get("image_width", 1408))
            height = int(frame.get("image_height", 1408))
            inside = (
                (uv[:, 0] >= 0)
                & (uv[:, 0] < width)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < height)
            )
            projected_inside[frame_offset, side_index] = int(inside.sum().item())

    return {
        "gt_exists": gt_exists,
        "annotation_visible": annotation_visible,
        "visibility": visibility,
        "projected_inside": projected_inside,
        "gt_joints": gt_joints,
        "gt_verts": gt_verts,
        "gt_transl": gt_transl,
        "gt_joints_c": gt_joints_c,
        "gt_verts_c": gt_verts_c,
        "packaged_valid": torch.as_tensor(sample["mask"]["hand_valid_mask"]).bool()[
            :length
        ],
        "pose_max_abs_diff": max(pose_max_abs_diffs, default=None),
    }


def path_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def anchored_gt_cache_identity(
    reference_sample: dict[str, Any],
    *,
    gt_sample_path: Path,
    processed_root: Path,
    mano_root: Path,
) -> dict[str, Any]:
    sequence_id = str(reference_sample["meta"]["sequence_id"])
    sequence_root = processed_root / sequence_id
    return {
        "version": ANCHORED_GT_CACHE_VERSION,
        "sequence_id": sequence_id,
        "length": int(reference_sample["length"]),
        "gt_sample": path_signature(gt_sample_path),
        "frame_manifest": path_signature(sequence_root / "frame_manifest.json"),
        "processed_hands_dir": path_signature(sequence_root / "processed_hands"),
        "mano_left": path_signature(mano_root / "models" / "MANO_LEFT.pkl"),
        "mano_right": path_signature(mano_root / "models" / "MANO_RIGHT.pkl"),
    }


def load_or_build_anchored_gt(
    reference_sample: dict[str, Any],
    *,
    sample_loader: Callable[[], dict[str, Any]],
    seq_name: str,
    gt_sample_path: Path,
    processed_root: Path,
    mano_root: Path,
    runtime: RawManoRuntime | None,
    cache_dir: Path | None,
    refresh: bool,
) -> tuple[dict[str, Any], bool, RawManoRuntime | None]:
    """Return compact world-space GT used by anchored reports."""
    identity = anchored_gt_cache_identity(
        reference_sample,
        gt_sample_path=gt_sample_path,
        processed_root=processed_root,
        mano_root=mano_root,
    )
    cache_path = cache_dir / f"seq_{seq_name}.pt" if cache_dir is not None else None
    if not refresh and cache_path is not None and cache_path.is_file():
        cached = load_pt(cache_path)
        if cached.get("cache_identity") == identity:
            return cached, True, runtime

    sample = sample_loader()
    runtime = runtime or RawManoRuntime(mano_root)
    raw = raw_sequence(
        sample,
        processed_root,
        runtime,
        anchored_only=True,
    )
    gt_joints = canonicalize_mano21_joints(raw["gt_joints"], raw["gt_verts"])
    payload = {
        "cache_identity": identity,
        "gt_joints": gt_joints,
        "gt_transl": raw["gt_transl"],
        "gt_exists": raw["gt_exists"],
        "packaged_valid": raw["packaged_valid"],
        "pose_max_abs_diff": raw["pose_max_abs_diff"],
        "gt_geometry_schema": gt_geometry_schema(sample, "hot3d"),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_name(f".{cache_path.name}.tmp-{os.getpid()}")
        torch.save(payload, temporary)
        os.replace(temporary, cache_path)
    return payload, False, runtime


def mask_definitions(raw: dict[str, Any]) -> dict[str, torch.Tensor]:
    exists = raw["gt_exists"]
    visible = raw["annotation_visible"]
    visibility = raw["visibility"]
    inside = raw["projected_inside"]
    return {
        "hawor_projected_lt2": exists & (inside < 2),
        "annotation_not_visible": exists & ~visible,
        "visibility_lt_0p05": exists & (visibility < 0.05),
        "visibility_lt_0p10": exists & (visibility < 0.10),
        "visibility_lt_0p25": exists & (visibility < 0.25),
    }


ANCHORED_REPORT_MASKS = (
    "anchored_short_1_15",
    "anchored_medium_16_30",
    "anchored_long_31_60",
    "anchored_over_60",
    "anchored_le15",
    "anchored_le30",
    "anchored_le60",
    "anchored_anchor_all",
)


def build_anchored_masks(
    gt_exists: torch.Tensor,
    selected: dict[str, Any] | None,
    *,
    report_only: bool,
) -> dict[str, torch.Tensor]:
    names = list(ANCHORED_REPORT_MASKS)
    if not report_only:
        names.extend(
            (
                "anchored_anchor_two_sided",
                "anchored_anchor_left_only",
                "anchored_anchor_right_only",
            )
        )
    masks = {name: torch.zeros_like(gt_exists) for name in names}
    if selected is None:
        return masks

    bin_key_by_name = {
        "short_1_15": "anchored_short_1_15",
        "medium_16_30": "anchored_medium_16_30",
        "long_31_60": "anchored_long_31_60",
        "over_60": "anchored_over_60",
    }
    for segment in selected["segments"]:
        start = int(segment["start"])
        end = int(segment["end_exclusive"])
        side_index = int(segment["side_index"])
        segment_length = end - start
        try:
            bin_key = bin_key_by_name[str(segment["bin"])]
        except KeyError as error:
            raise ValueError(
                f"Unknown anchored segment bin: {segment['bin']!r}"
            ) from error
        masks[bin_key][start:end, side_index] = True
        masks["anchored_anchor_all"][start:end, side_index] = True
        if segment_length <= 15:
            masks["anchored_le15"][start:end, side_index] = True
        if segment_length <= 30:
            masks["anchored_le30"][start:end, side_index] = True
        if segment_length <= 60:
            masks["anchored_le60"][start:end, side_index] = True
        if report_only:
            continue
        anchor_type = segment.get("anchor_type")
        if anchor_type is None:
            has_left = segment.get("left_anchor") is not None
            has_right = segment.get("right_anchor") is not None
            anchor_type = (
                "two_sided"
                if has_left and has_right
                else "left_only"
                if has_left
                else "right_only"
                if has_right
                else "neither"
            )
        anchor_key = f"anchored_anchor_{anchor_type}"
        if anchor_key not in masks:
            raise ValueError(f"Unknown anchored segment anchor type: {anchor_type!r}")
        masks[anchor_key][start:end, side_index] = True
    return masks


def canonical_prediction_geometry(
    prediction: dict[str, Any],
    runtime: RawManoRuntime | None,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    if "pred_joints_w" in prediction and "pred_verts_w" in prediction:
        return (
            torch.as_tensor(prediction["pred_joints_w"]).float(),
            torch.as_tensor(prediction["pred_verts_w"]).float(),
            "world",
        )
    params = prediction["pred_mano_params_c"]
    if runtime is None:
        raise RuntimeError("MANO runtime is required to decode camera-space predictions")
    pose = torch.as_tensor(params["hand_pose"]).float()
    betas = torch.as_tensor(params["betas"]).float()
    global_orient = torch.as_tensor(params["global_orient"]).float()
    length = pose.shape[0]
    joints = torch.empty(length, 2, 21, 3, dtype=torch.float32)
    verts = torch.empty(length, 2, 778, 3, dtype=torch.float32)
    for side_index, side in enumerate(("left", "right")):
        side_joints, side_verts = runtime.geometry(
            side,
            global_orient[:, side_index],
            pose[:, side_index],
            betas[:, side_index],
        )
        # Missing frames have no bbox/camera translation. Reconstruct orientation
        # and articulation at the origin: root alignment removes translation,
        # while PA additionally removes the remaining similarity transform.
        joints[:, side_index] = side_joints
        verts[:, side_index] = side_verts
    return joints, verts, "camera"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Probe HOT3D-Clips missing-frame definitions on cached predictions."
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--prediction-name",
        default="ours_infill_all",
        help="Prediction subdirectory name under each sequence.",
    )
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument(
        "--gt-h5-root",
        type=Path,
        help=(
            "Optional method-specific GT package root containing hot3d/test/seq_*.h5. "
            "Images and predictions still come from --run-root."
        ),
    )
    parser.add_argument("--paper-pa", type=float, default=6.22)
    parser.add_argument(
        "--anchored-manifest",
        type=Path,
        help=(
            "Optional manifest containing selected short/medium/long anchored "
            "segments from build_hot3d_hawor_anchored_manifest.py."
        ),
    )
    parser.add_argument(
        "--coverage-manifest",
        type=Path,
        help=(
            "Optional manifest classifying every missing segment by temporal "
            "anchor availability and length."
        ),
    )
    parser.add_argument("--out-json", type=Path)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print progress to stderr every N sequences; use 0 to disable.",
    )
    parser.add_argument(
        "--anchored-report-only",
        action="store_true",
        help=(
            "Only compute the seven masks consumed by the absolute-anchor report; "
            "skip visibility diagnostics and camera-space geometry."
        ),
    )
    parser.add_argument(
        "--gt-cache-dir",
        type=Path,
        help="Optional shared compact world-GT cache for anchored-report evaluation.",
    )
    parser.add_argument(
        "--refresh-gt-cache",
        action="store_true",
        help="Rebuild compact anchored GT entries instead of reusing them.",
    )
    args = parser.parse_args()
    if args.anchored_manifest is not None and args.coverage_manifest is not None:
        parser.error("--anchored-manifest and --coverage-manifest are mutually exclusive")
    if args.anchored_report_only and args.anchored_manifest is None:
        parser.error("--anchored-report-only requires --anchored-manifest")

    sequence_dirs = sorted(
        args.run_root.glob("hot3d/test/seq_*"),
        key=lambda path: int(path.name.removeprefix("seq_")),
    )
    if not sequence_dirs:
        raise FileNotFoundError(f"No hot3d/test/seq_* directories under {args.run_root}")

    runtime = (
        None
        if args.anchored_report_only
        else RawManoRuntime(args.mano_assets_root)
    )
    anchored_by_seq: dict[str, dict[str, Any]] = {}
    if args.anchored_manifest is not None:
        anchored_payload = load_json(args.anchored_manifest)
        anchored_by_seq = {
            str(row["seq"]): row for row in anchored_payload["sequences"]
        }
        sequence_dirs = [
            path
            for path in sequence_dirs
            if path.name.removeprefix("seq_") in anchored_by_seq
        ]
    coverage_by_seq: dict[str, dict[str, Any]] = {}
    if args.coverage_manifest is not None:
        coverage_payload = load_json(args.coverage_manifest)
        coverage_by_seq = {
            str(row["seq"]): row for row in coverage_payload["sequences"]
        }
        sequence_dirs = [
            path
            for path in sequence_dirs
            if path.name.removeprefix("seq_") in coverage_by_seq
        ]
    aggregate_errors: dict[str, list[tuple[float, int]]] = defaultdict(list)
    aggregate_root_errors: dict[str, list[tuple[float, int]]] = defaultdict(list)
    aggregate_abs_errors: dict[str, list[tuple[float, int]]] = defaultdict(list)
    aggregate_wrist_errors: dict[str, list[tuple[float, int]]] = defaultdict(list)
    aggregate_transl_errors: dict[str, list[tuple[float, int]]] = defaultdict(list)
    aggregate_c0_w_errors: dict[str, list[tuple[float, int]]] = defaultdict(list)
    aggregate_c0_wa_errors: dict[str, list[tuple[float, int]]] = defaultdict(list)
    aggregate_c0_w_se3_errors: dict[str, list[tuple[float, int]]] = defaultdict(list)
    aggregate_c0_wa_se3_errors: dict[str, list[tuple[float, int]]] = defaultdict(list)
    aggregate_c0_rte_errors: dict[str, list[tuple[float, int]]] = defaultdict(list)
    aggregate_aligned_segments: dict[str, int] = defaultdict(int)
    aggregate_rte_segments: dict[str, int] = defaultdict(int)
    aggregate_frames: dict[str, int] = defaultdict(int)
    aggregate_segments: dict[str, list[int]] = defaultdict(list)
    per_sequence: list[dict[str, Any]] = []
    pose_diffs: list[float] = []
    gt_geometry_schemas: set[str] = set()
    validation_pairs: list[tuple[float, int]] = []
    validation_root_pairs: list[tuple[float, int]] = []
    gt_cache_hits = 0
    gt_cache_misses = 0

    for sequence_index, sequence_dir in enumerate(sequence_dirs, start=1):
        seq_name = sequence_dir.name.removeprefix("seq_")
        sample_path = sequence_dir / "inputs" / "gt" / "sample.pt"
        if not sample_path.is_file():
            sample_path = (
                sequence_dir
                / "predictions"
                / args.prediction_name
                / "sample.pt"
            )
        prediction_path = (
            sequence_dir
            / "predictions"
            / args.prediction_name
            / "predict_output.pt"
        )
        sample = load_pt(sample_path)
        gt_sample_path: Path | None = None
        if args.gt_h5_root is not None:
            gt_sample_path = (
                args.gt_h5_root / "hot3d" / "test" / f"seq_{seq_name}.h5"
            )
            if not gt_sample_path.is_file():
                raise FileNotFoundError(gt_sample_path)
        loaded_gt_sample: dict[str, Any] | None = None

        def get_gt_sample() -> dict[str, Any]:
            nonlocal loaded_gt_sample
            if loaded_gt_sample is None:
                loaded_gt_sample = (
                    load_eval_sample(gt_sample_path)
                    if gt_sample_path is not None
                    else sample
                )
            return loaded_gt_sample

        prediction = load_pt(prediction_path)
        pred_joints_raw, pred_verts, prediction_space = canonical_prediction_geometry(
            prediction, runtime
        )
        pred_transl = (
            torch.as_tensor(prediction["pred_transl_w"]).float()
            if prediction_space == "world" and "pred_transl_w" in prediction
            else None
        )
        pred_joints = canonicalize_mano21_joints(pred_joints_raw, pred_verts)
        if args.anchored_report_only:
            if prediction_space != "world":
                raise ValueError(
                    "--anchored-report-only currently requires cached world-space predictions"
                )
            cache_source_path = gt_sample_path or sample_path
            compact_gt, cache_hit, runtime = load_or_build_anchored_gt(
                sample,
                sample_loader=get_gt_sample,
                seq_name=seq_name,
                gt_sample_path=cache_source_path,
                processed_root=args.processed_root,
                mano_root=args.mano_assets_root,
                runtime=runtime,
                cache_dir=args.gt_cache_dir,
                refresh=args.refresh_gt_cache,
            )
            gt_cache_hits += int(cache_hit)
            gt_cache_misses += int(not cache_hit)
            raw = {
                "gt_exists": compact_gt["gt_exists"],
                "packaged_valid": compact_gt["packaged_valid"],
                "gt_transl": compact_gt["gt_transl"],
                "pose_max_abs_diff": compact_gt["pose_max_abs_diff"],
            }
            gt_joints = torch.as_tensor(compact_gt["gt_joints"]).float()
            sequence_gt_geometry_schema = str(compact_gt["gt_geometry_schema"])
            definitions: dict[str, torch.Tensor] = {}
        else:
            assert runtime is not None
            gt_sample = get_gt_sample()
            raw = raw_sequence(gt_sample, args.processed_root, runtime)
            raw_joints_key = (
                "gt_joints" if prediction_space == "world" else "gt_joints_c"
            )
            raw_verts_key = (
                "gt_verts" if prediction_space == "world" else "gt_verts_c"
            )
            gt_joints = canonicalize_mano21_joints(
                raw[raw_joints_key], raw[raw_verts_key]
            )
            sequence_gt_geometry_schema = gt_geometry_schema(gt_sample, "hot3d")
            definitions = mask_definitions(raw)
        gt_geometry_schemas.add(sequence_gt_geometry_schema)
        if args.anchored_manifest is not None:
            selected = anchored_by_seq.get(seq_name)
            anchored_masks = build_anchored_masks(
                raw["gt_exists"],
                selected,
                report_only=args.anchored_report_only,
            )
            definitions.update(anchored_masks)
        if args.coverage_manifest is not None:
            coverage_masks = {
                "coverage_all": torch.zeros_like(raw["gt_exists"]),
                "coverage_anchor_two_sided": torch.zeros_like(raw["gt_exists"]),
                "coverage_anchor_left_only": torch.zeros_like(raw["gt_exists"]),
                "coverage_anchor_right_only": torch.zeros_like(raw["gt_exists"]),
                "coverage_anchor_neither": torch.zeros_like(raw["gt_exists"]),
                "coverage_length_1_15": torch.zeros_like(raw["gt_exists"]),
                "coverage_length_16_30": torch.zeros_like(raw["gt_exists"]),
                "coverage_length_31_plus": torch.zeros_like(raw["gt_exists"]),
            }
            selected = coverage_by_seq.get(seq_name)
            if selected is not None:
                for segment in selected["segments"]:
                    start = int(segment["start"])
                    end = int(segment["end_exclusive"])
                    side_index = int(segment["side_index"])
                    coverage_masks["coverage_all"][start:end, side_index] = True
                    coverage_masks[
                        f"coverage_anchor_{segment['anchor_type']}"
                    ][start:end, side_index] = True
                    coverage_masks[
                        f"coverage_{segment['length_bin']}"
                    ][start:end, side_index] = True
            definitions.update(coverage_masks)
        if raw["pose_max_abs_diff"] is not None:
            pose_diffs.append(float(raw["pose_max_abs_diff"]))
        finite = torch.isfinite(pred_joints).flatten(-2).all(dim=-1) & torch.isfinite(
            gt_joints
        ).flatten(-2).all(dim=-1)
        pred_root_relative = root_relative(pred_joints)
        gt_root_relative = root_relative(gt_joints)
        transl_finite = (
            torch.isfinite(pred_transl).all(dim=-1)
            & torch.isfinite(raw["gt_transl"]).all(dim=-1)
            if pred_transl is not None
            else torch.zeros_like(raw["gt_exists"])
        )
        validation_mask = raw["gt_exists"] & raw["packaged_valid"]
        validation_count = int(validation_mask.sum().item())
        validation_pa = masked_pa_mpjpe_mm(
            pred_joints, gt_joints, validation_mask
        )
        validation_root = masked_mean_l2_mm(
            pred_root_relative,
            gt_root_relative,
            validation_mask,
        )
        if validation_pa is not None and validation_count > 0:
            validation_pairs.append((float(validation_pa), validation_count))
        if validation_root is not None and validation_count > 0:
            validation_root_pairs.append((float(validation_root), validation_count))

        sequence_result: dict[str, Any] = {
            "seq": seq_name,
            "sequence_id": sample["meta"]["sequence_id"],
            "gt_sample_path": str(gt_sample_path) if gt_sample_path else str(sample_path),
            "gt_geometry_schema": sequence_gt_geometry_schema,
            "pose_max_abs_diff_vs_packaged_gt": raw["pose_max_abs_diff"],
            "packaged_gt_validation": {
                "hand_frames": validation_count,
                "mpjpe_root_relative_mm": validation_root,
                "pa_mpjpe_mm": validation_pa,
            },
            "masks": {},
        }
        mask_metric_cache: dict[tuple[tuple[int, ...], bytes], dict[str, Any]] = {}
        for name, mask in definitions.items():
            cache_key = (tuple(mask.shape), mask.detach().cpu().numpy().tobytes())
            cached_metrics = mask_metric_cache.get(cache_key)
            if cached_metrics is None:
                count = int(mask.sum().item())
                evaluable_count = int((mask & finite).sum().item())
                value = masked_pa_mpjpe_mm(pred_joints, gt_joints, mask)
                abs_value = (
                    masked_mean_l2_mm(pred_joints, gt_joints, mask)
                    if prediction_space == "world"
                    else None
                )
                wrist_value = (
                    masked_mean_l2_mm(
                        pred_joints[:, :, 0], gt_joints[:, :, 0], mask
                    )
                    if prediction_space == "world"
                    else None
                )
                root_value = masked_mean_l2_mm(
                    pred_root_relative,
                    gt_root_relative,
                    mask,
                )
                motion_metrics = masked_segment_motion_metrics(
                    pred_joints,
                    gt_joints,
                    mask,
                )
                transl_evaluable_count = int((mask & transl_finite).sum().item())
                transl_value = (
                    masked_mean_l2_mm(pred_transl, raw["gt_transl"], mask)
                    if pred_transl is not None
                    else None
                )
                lengths: list[int] = []
                for side_index in range(mask.shape[1]):
                    lengths.extend(contiguous_lengths(mask[:, side_index]))
                cached_metrics = {
                    "count": count,
                    "evaluable_count": evaluable_count,
                    "value": value,
                    "abs_value": abs_value,
                    "wrist_value": wrist_value,
                    "root_value": root_value,
                    "motion_metrics": motion_metrics,
                    "transl_evaluable_count": transl_evaluable_count,
                    "transl_value": transl_value,
                    "lengths": lengths,
                }
                mask_metric_cache[cache_key] = cached_metrics
            count = int(cached_metrics["count"])
            evaluable_count = int(cached_metrics["evaluable_count"])
            value = cached_metrics["value"]
            abs_value = cached_metrics["abs_value"]
            wrist_value = cached_metrics["wrist_value"]
            root_value = cached_metrics["root_value"]
            motion_metrics = cached_metrics["motion_metrics"]
            transl_evaluable_count = int(
                cached_metrics["transl_evaluable_count"]
            )
            transl_value = cached_metrics["transl_value"]
            lengths = list(cached_metrics["lengths"])
            sequence_result["masks"][name] = {
                "hand_frames": count,
                "evaluable_hand_frames": evaluable_count,
                "segments": len(lengths),
                "segment_lengths": lengths,
                "mpjpe_abs_mm": abs_value,
                "wrist_l2_mm": wrist_value,
                "mpjpe_root_relative_mm": root_value,
                "pa_mpjpe_mm": value,
                "c0_w_mpjpe_mm": motion_metrics["w_mpjpe_mm"],
                "c0_wa_mpjpe_mm": motion_metrics["wa_mpjpe_mm"],
                "c0_w_se3_mpjpe_mm": motion_metrics["w_se3_mpjpe_mm"],
                "c0_wa_se3_mpjpe_mm": motion_metrics["wa_se3_mpjpe_mm"],
                "c0_rte_percent": motion_metrics["rte_percent"],
                "aligned_evaluable_hand_frames": motion_metrics[
                    "aligned_evaluable_hand_frames"
                ],
                "rte_evaluable_hand_frames": motion_metrics[
                    "rte_evaluable_hand_frames"
                ],
                "aligned_segments": motion_metrics["aligned_segments"],
                "rte_segments": motion_metrics["rte_segments"],
                "transl_l2_mm": transl_value,
                "translation_evaluable_hand_frames": transl_evaluable_count,
            }
            aggregate_frames[name] += count
            aggregate_segments[name].extend(lengths)
            if value is not None and evaluable_count > 0:
                aggregate_errors[name].append((float(value), evaluable_count))
            if root_value is not None and evaluable_count > 0:
                aggregate_root_errors[name].append(
                    (float(root_value), evaluable_count)
                )
            if abs_value is not None and evaluable_count > 0:
                aggregate_abs_errors[name].append(
                    (float(abs_value), evaluable_count)
                )
            if wrist_value is not None and evaluable_count > 0:
                aggregate_wrist_errors[name].append(
                    (float(wrist_value), evaluable_count)
                )
            if transl_value is not None and transl_evaluable_count > 0:
                aggregate_transl_errors[name].append(
                    (float(transl_value), transl_evaluable_count)
                )
            aligned_frames = int(motion_metrics["aligned_evaluable_hand_frames"])
            if motion_metrics["w_mpjpe_mm"] is not None and aligned_frames > 0:
                aggregate_c0_w_errors[name].append(
                    (float(motion_metrics["w_mpjpe_mm"]), aligned_frames)
                )
            if motion_metrics["wa_mpjpe_mm"] is not None and aligned_frames > 0:
                aggregate_c0_wa_errors[name].append(
                    (float(motion_metrics["wa_mpjpe_mm"]), aligned_frames)
                )
            if motion_metrics["w_se3_mpjpe_mm"] is not None and aligned_frames > 0:
                aggregate_c0_w_se3_errors[name].append(
                    (float(motion_metrics["w_se3_mpjpe_mm"]), aligned_frames)
                )
            if motion_metrics["wa_se3_mpjpe_mm"] is not None and aligned_frames > 0:
                aggregate_c0_wa_se3_errors[name].append(
                    (float(motion_metrics["wa_se3_mpjpe_mm"]), aligned_frames)
                )
            rte_frames = int(motion_metrics["rte_evaluable_hand_frames"])
            if motion_metrics["rte_percent"] is not None and rte_frames > 0:
                aggregate_c0_rte_errors[name].append(
                    (float(motion_metrics["rte_percent"]), rte_frames)
                )
            aggregate_aligned_segments[name] += int(motion_metrics["aligned_segments"])
            aggregate_rte_segments[name] += int(motion_metrics["rte_segments"])
        per_sequence.append(sequence_result)
        if args.progress_every > 0 and (
            sequence_index % args.progress_every == 0
            or sequence_index == len(sequence_dirs)
        ):
            print(
                f"[metrics {sequence_index}/{len(sequence_dirs)}] "
                f"{sequence_dir.name}",
                file=sys.stderr,
                flush=True,
            )

    aggregate: dict[str, Any] = {}
    for name in sorted(aggregate_frames):
        pairs = aggregate_errors[name]
        denominator = sum(weight for _, weight in pairs)
        pa_value = (
            sum(value * weight for value, weight in pairs) / denominator
            if denominator
            else None
        )
        root_pairs = aggregate_root_errors[name]
        root_denominator = sum(weight for _, weight in root_pairs)
        root_value = (
            sum(value * weight for value, weight in root_pairs) / root_denominator
            if root_denominator
            else None
        )
        abs_pairs = aggregate_abs_errors[name]
        abs_denominator = sum(weight for _, weight in abs_pairs)
        abs_value = (
            sum(value * weight for value, weight in abs_pairs) / abs_denominator
            if abs_denominator
            else None
        )
        wrist_pairs = aggregate_wrist_errors[name]
        wrist_denominator = sum(weight for _, weight in wrist_pairs)
        wrist_value = (
            sum(value * weight for value, weight in wrist_pairs) / wrist_denominator
            if wrist_denominator
            else None
        )
        transl_pairs = aggregate_transl_errors[name]
        transl_denominator = sum(weight for _, weight in transl_pairs)
        transl_value = (
            sum(value * weight for value, weight in transl_pairs) / transl_denominator
            if transl_denominator
            else None
        )
        c0_w_pairs = aggregate_c0_w_errors[name]
        c0_w_denominator = sum(weight for _, weight in c0_w_pairs)
        c0_w_value = (
            sum(value * weight for value, weight in c0_w_pairs) / c0_w_denominator
            if c0_w_denominator
            else None
        )
        c0_wa_pairs = aggregate_c0_wa_errors[name]
        c0_wa_denominator = sum(weight for _, weight in c0_wa_pairs)
        c0_wa_value = (
            sum(value * weight for value, weight in c0_wa_pairs) / c0_wa_denominator
            if c0_wa_denominator
            else None
        )
        c0_w_se3_pairs = aggregate_c0_w_se3_errors[name]
        c0_w_se3_denominator = sum(weight for _, weight in c0_w_se3_pairs)
        c0_w_se3_value = (
            sum(value * weight for value, weight in c0_w_se3_pairs)
            / c0_w_se3_denominator
            if c0_w_se3_denominator
            else None
        )
        c0_wa_se3_pairs = aggregate_c0_wa_se3_errors[name]
        c0_wa_se3_denominator = sum(weight for _, weight in c0_wa_se3_pairs)
        c0_wa_se3_value = (
            sum(value * weight for value, weight in c0_wa_se3_pairs)
            / c0_wa_se3_denominator
            if c0_wa_se3_denominator
            else None
        )
        c0_rte_pairs = aggregate_c0_rte_errors[name]
        c0_rte_denominator = sum(weight for _, weight in c0_rte_pairs)
        c0_rte_value = (
            sum(value * weight for value, weight in c0_rte_pairs) / c0_rte_denominator
            if c0_rte_denominator
            else None
        )
        lengths = aggregate_segments[name]
        aggregate[name] = {
            "hand_frames": aggregate_frames[name],
            "evaluable_hand_frames": denominator,
            "segments": len(lengths),
            "segment_length_min": min(lengths) if lengths else None,
            "segment_length_median": (
                float(np.median(np.asarray(lengths))) if lengths else None
            ),
            "segment_length_max": max(lengths) if lengths else None,
            "mpjpe_abs_mm": abs_value,
            "wrist_l2_mm": wrist_value,
            "mpjpe_root_relative_mm": root_value,
            "pa_mpjpe_mm": pa_value,
            "c0_w_mpjpe_mm": c0_w_value,
            "c0_wa_mpjpe_mm": c0_wa_value,
            "c0_w_se3_mpjpe_mm": c0_w_se3_value,
            "c0_wa_se3_mpjpe_mm": c0_wa_se3_value,
            "c0_rte_percent": c0_rte_value,
            "aligned_evaluable_hand_frames": min(
                c0_w_denominator,
                c0_wa_denominator,
                c0_w_se3_denominator,
                c0_wa_se3_denominator,
            ),
            "rte_evaluable_hand_frames": c0_rte_denominator,
            "aligned_segments": aggregate_aligned_segments[name],
            "rte_segments": aggregate_rte_segments[name],
            "transl_l2_mm": transl_value,
            "translation_evaluable_hand_frames": transl_denominator,
            "abs_delta_from_paper_pa_mm": (
                abs(pa_value - args.paper_pa) if pa_value is not None else None
            ),
        }

    ranked = sorted(
        (
            {
                "mask": name,
                **values,
            }
            for name, values in aggregate.items()
            if values["pa_mpjpe_mm"] is not None
        ),
        key=lambda row: (
            float(row["abs_delta_from_paper_pa_mm"]),
            -int(row["hand_frames"]),
        ),
    )
    validation_denominator = sum(weight for _, weight in validation_pairs)
    validation_pa = (
        sum(value * weight for value, weight in validation_pairs)
        / validation_denominator
        if validation_denominator
        else None
    )
    validation_root_denominator = sum(
        weight for _, weight in validation_root_pairs
    )
    validation_root = (
        sum(value * weight for value, weight in validation_root_pairs)
        / validation_root_denominator
        if validation_root_denominator
        else None
    )
    payload = {
        "run_root": str(args.run_root),
        "processed_root": str(args.processed_root),
        "gt_h5_root": str(args.gt_h5_root) if args.gt_h5_root else None,
        "gt_geometry_schemas": sorted(gt_geometry_schemas),
        "paper_pa_mpjpe_mm": args.paper_pa,
        "evaluation_profile": (
            "anchored_report_only" if args.anchored_report_only else "full_probe"
        ),
        "gt_cache": {
            "directory": str(args.gt_cache_dir) if args.gt_cache_dir else None,
            "version": ANCHORED_GT_CACHE_VERSION,
            "hits": gt_cache_hits,
            "misses": gt_cache_misses,
        },
        "motion_metric_protocol": {
            "coordinate_space": (
                "fixed first-camera C0 equivalent; evaluated from geometry related "
                "to C0 by one sequence-constant rigid transform"
            ),
            "window": "each contiguous selected missing gap independently",
            "pa_mpjpe": "one Sim(3) alignment per frame-hand",
            "c0_w_mpjpe": (
                "one Sim(3) fit on the first two gap frames (one for length-1 gaps), "
                "then applied to the full gap"
            ),
            "c0_wa_mpjpe": "one Sim(3) fit on all frames and joints of each gap",
            "c0_w_se3_mpjpe": (
                "one scale-fixed SE(3) fit on the first two gap frames "
                "(one for length-1 gaps), then applied to the full gap"
            ),
            "c0_wa_se3_mpjpe": (
                "one scale-fixed SE(3) fit on all frames and joints of each gap"
            ),
            "c0_rte": (
                "one fixed-scale rigid wrist-trajectory alignment per gap; mean wrist "
                "error divided by the full GT wrist path length, in percent"
            ),
            "scored_frames": "selected missing hand-frames with finite prediction and GT",
        },
        "sequence_count": len(sequence_dirs),
        "seqs": [path.name.removeprefix("seq_") for path in sequence_dirs],
        "raw_pose_max_abs_diff_vs_packaged_gt": max(pose_diffs, default=None),
        "packaged_gt_validation": {
            "hand_frames": validation_denominator,
            "mpjpe_root_relative_mm": validation_root,
            "pa_mpjpe_mm": validation_pa,
        },
        "aggregate": aggregate,
        "ranked_by_numeric_pa_closeness_only": ranked,
        "per_sequence": per_sequence,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    if args.anchored_report_only:
        print(
            f"[gt-cache] hits={gt_cache_hits} misses={gt_cache_misses} "
            f"dir={args.gt_cache_dir}",
            file=sys.stderr,
            flush=True,
        )
    print(text)


if __name__ == "__main__":
    main()
