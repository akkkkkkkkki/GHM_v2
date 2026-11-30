#!/usr/bin/env python3
"""Export one or more c0 rollout/first-pointcloud scenes to one Rerun file."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import load_pt, save_json  # noqa: E402
from demo.render_only import (  # noqa: E402
    _compute_gt_world_raw_cam_geom,
    _compute_pred_world_raw_cam_geom,
    _nearest_valid_pred_anchor_frame_indices,
)
from script.render_c0_rollout_first_pointcloud import (  # noqa: E402
    HAND_SPECS,
    focus_geometry_points,
    geometry_arrays,
    hand_valid_mask,
    load_first_pointcloud,
    prediction_faces,
    selected_frame_indices,
    to_numpy,
    trajectory_length,
)


@dataclass
class SequenceScene:
    name: str
    data_dir: Path
    pred_verts: np.ndarray
    pred_joints: np.ndarray
    gt_verts: np.ndarray | None
    gt_joints: np.ndarray | None
    faces: tuple[np.ndarray, np.ndarray]
    valid: np.ndarray
    active_hands: np.ndarray
    anchor_frames: np.ndarray
    xyz_points: np.ndarray
    xyz_colors: np.ndarray | None
    frame_indices: list[int]
    decode_keys: list[str]
    pointcloud_meta: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Put multiple reconstruction c0 rollouts, first-frame point clouds, "
            "trajectories, and animated MANO meshes into one interactive Rerun .rrd."
        )
    )
    parser.add_argument(
        "--sequence",
        action="append",
        required=True,
        metavar="NAME=DATA_DIR",
        help=(
            "Inference cache containing sample.pt and predict_output.pt. "
            "Repeat to add multiple sequences to the same recording."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="JSON summary path; defaults to OUTPUT with a .json suffix.",
    )
    parser.add_argument("--app-id", default="gen_hand_c0_first_pointcloud")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Uniformly retain at most this many animated frames; 0 keeps all.",
    )
    parser.add_argument("--max-points", type=int, default=100000)
    parser.add_argument("--point-radius", type=float, default=0.0015)
    parser.add_argument("--trajectory-radius", type=float, default=0.003)
    parser.add_argument(
        "--scene-crop-margin",
        type=float,
        default=0.25,
        help="Meters around full predicted mesh bounds; negative disables crop.",
    )
    parser.add_argument("--min-camera-z", type=float, default=0.02)
    parser.add_argument("--max-camera-z", type=float, default=3.0)
    parser.add_argument(
        "--c0-anchor-source",
        choices=("pred", "gt"),
        default="pred",
    )
    parser.add_argument(
        "--show-gt",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument(
        "--spawn",
        action="store_true",
        help="Open a Rerun viewer while also saving OUTPUT.",
    )
    return parser.parse_args()


def sanitize_entity(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", value).strip("_") or "sequence"


def parse_named_dir(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"--sequence expects NAME=DATA_DIR, got {value!r}")
    name, raw_path = value.split("=", 1)
    name = sanitize_entity(name.strip())
    path = Path(raw_path.strip()).expanduser().resolve()
    if not raw_path.strip():
        raise ValueError(f"--sequence expects NAME=DATA_DIR, got {value!r}")
    return name, path


def validate_args(args: argparse.Namespace) -> None:
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    if args.max_points < 0:
        raise ValueError("--max-points must be non-negative")
    if args.point_radius <= 0 or args.trajectory_radius <= 0:
        raise ValueError("Rerun point/trajectory radii must be positive")
    names = [parse_named_dir(value)[0] for value in args.sequence]
    if len(names) != len(set(names)):
        raise ValueError(f"Sequence names must be unique, got {names}")


def decode_scene(name: str, data_dir: Path, args: argparse.Namespace) -> SequenceScene:
    sample_path = data_dir / "sample.pt"
    prediction_path = data_dir / "predict_output.pt"
    for path in (sample_path, prediction_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    sample = load_pt(sample_path)
    prediction = load_pt(prediction_path)
    decode_dict = prediction.get("decode_dict")
    if not isinstance(decode_dict, dict) or "hand_pose" not in decode_dict:
        raise KeyError(f"{prediction_path}: missing decode_dict.hand_pose")
    length = int(to_numpy(decode_dict["hand_pose"]).shape[0])
    valid = hand_valid_mask(sample, length)
    active_hands = valid.any(axis=0)
    first_valid = np.flatnonzero(valid.any(axis=1))
    if not first_valid.size:
        raise RuntimeError(f"{name}: no valid hand frame")

    pred_anchor_tensor = None
    if args.c0_anchor_source == "pred":
        pred_anchor_tensor = _nearest_valid_pred_anchor_frame_indices(sample, prediction)
        anchor_frames = to_numpy(pred_anchor_tensor)[0].astype(np.int64)
    else:
        anchor_frames = np.zeros(2, dtype=np.int64)

    pred_geom = _compute_pred_world_raw_cam_geom(
        prediction=prediction,
        raw_sample=sample,
        mano_assets_root=args.mano_assets_root,
        orientation_source="pred_global_orient_gv",
        translation_rollout_source="sample_w",
        c0_anchor_source=args.c0_anchor_source,
        anchor_frame_idx=int(first_valid[0]),
        use_cam0_render=True,
        pred_anchor_frame_indices=pred_anchor_tensor,
    )
    pred_verts, pred_joints = geometry_arrays(pred_geom)

    gt_verts = gt_joints = None
    if args.show_gt:
        gt_geom = _compute_gt_world_raw_cam_geom(
            sample,
            args.mano_assets_root,
            use_cam0_render=True,
        )
        if gt_geom is None:
            raise KeyError(f"{sample_path}: --show-gt requires mano_params_w")
        gt_verts, gt_joints = geometry_arrays(gt_geom)

    focus_points = focus_geometry_points(pred_verts, active_hands)
    xyz_points, xyz_colors, pointcloud_meta = load_first_pointcloud(
        sample,
        focus_points,
        args,
    )
    return SequenceScene(
        name=name,
        data_dir=data_dir,
        pred_verts=pred_verts,
        pred_joints=pred_joints,
        gt_verts=gt_verts,
        gt_joints=gt_joints,
        faces=prediction_faces(prediction),
        valid=valid,
        active_hands=active_hands,
        anchor_frames=anchor_frames,
        xyz_points=xyz_points,
        xyz_colors=xyz_colors,
        frame_indices=selected_frame_indices(
            length,
            args.frame_stride,
            args.max_frames,
        ),
        decode_keys=sorted(decode_dict.keys()),
        pointcloud_meta=pointcloud_meta,
    )


def import_rerun() -> Any:
    try:
        import rerun as rr
    except ImportError:
        try:
            import rerun_sdk as rr
        except ImportError as exc:
            raise RuntimeError("Install rerun-sdk in the genmo environment") from exc
    return rr


def rr_log(rr: Any, path: str, archetype: Any, *, static: bool = False) -> None:
    try:
        rr.log(path, archetype, static=static)
    except TypeError:
        rr.log(path, archetype)


def rr_set_frame(rr: Any, frame_idx: int) -> None:
    if hasattr(rr, "set_time_sequence"):
        rr.set_time_sequence("frame", int(frame_idx))
    else:
        rr.set_time("frame", sequence=int(frame_idx))


def rr_points(
    rr: Any,
    path: str,
    points: np.ndarray,
    colors: np.ndarray | tuple[int, int, int, int],
    radius: float,
    *,
    static: bool = False,
    labels: list[str] | None = None,
) -> None:
    points = np.asarray(points, dtype=np.float32)
    if not points.size:
        return
    kwargs: dict[str, Any] = {
        "colors": np.asarray(colors, dtype=np.uint8),
        "radii": float(radius),
    }
    if labels is not None:
        kwargs["labels"] = labels
    try:
        archetype = rr.Points3D(points, **kwargs)
    except (TypeError, ValueError):
        kwargs.pop("radii", None)
        kwargs.pop("labels", None)
        archetype = rr.Points3D(points, **kwargs)
    rr_log(rr, path, archetype, static=static)


def rr_line(
    rr: Any,
    path: str,
    points: np.ndarray,
    color: tuple[int, int, int, int],
    radius: float,
    *,
    static: bool = False,
) -> None:
    points = np.asarray(points, dtype=np.float32)
    if points.shape[0] < 2:
        rr_log(rr, path, rr.Clear(recursive=True), static=static)
        return
    kwargs: dict[str, Any] = {
        "colors": np.asarray(color, dtype=np.uint8),
        "radii": float(radius),
    }
    try:
        archetype = rr.LineStrips3D([points], **kwargs)
    except (TypeError, ValueError):
        kwargs.pop("radii", None)
        archetype = rr.LineStrips3D([points], **kwargs)
    rr_log(rr, path, archetype, static=static)


def rr_mesh(
    rr: Any,
    path: str,
    verts: np.ndarray,
    faces: np.ndarray,
    color: tuple[int, int, int, int],
) -> None:
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.uint32)
    colors = np.tile(np.asarray(color, dtype=np.uint8), (verts.shape[0], 1))
    try:
        archetype = rr.Mesh3D(
            vertex_positions=verts,
            triangle_indices=faces,
            vertex_colors=colors,
        )
    except TypeError:
        archetype = rr.Mesh3D(
            verts,
            triangle_indices=faces,
            vertex_colors=colors,
        )
    rr_log(rr, path, archetype)


def start_recording(rr: Any, args: argparse.Namespace) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        rr.init(args.app_id, recording_id=args.output.stem)
    except TypeError:
        rr.init(args.app_id)
    if (
        args.spawn
        and hasattr(rr, "spawn")
        and hasattr(rr, "set_sinks")
        and hasattr(rr, "FileSink")
        and hasattr(rr, "GrpcSink")
    ):
        rr.spawn()
        rr.set_sinks(rr.FileSink(str(args.output)), rr.GrpcSink())
    else:
        rr.save(str(args.output))


def send_blueprint(rr: Any, scenes: list[SequenceScene], args: argparse.Namespace) -> None:
    try:
        import rerun.blueprint as rrb

        views = [
            rrb.Spatial3DView(
                origin=f"/sequences/{scene.name}",
                name=f"{scene.name}: c0 rollout + first pointcloud",
            )
            for scene in scenes
        ]
        views.append(rrb.TextDocumentView(origin="/summary", name="summary"))
        blueprint = rrb.Blueprint(
            rrb.Tabs(*views, active_tab=0),
            rrb.TimePanel(
                state=rrb.PanelState.Expanded,
                timeline="frame",
                fps=args.fps,
            ),
            collapse_panels=True,
        )
        rr.send_blueprint(blueprint)
    except Exception as exc:
        print(f"[warn] could not install Rerun blueprint: {exc}", file=sys.stderr)


def log_static_scene(rr: Any, scene: SequenceScene, args: argparse.Namespace) -> None:
    root = f"/sequences/{scene.name}"
    try:
        rr_log(rr, root, rr.ViewCoordinates.RDF, static=True)
    except Exception:
        pass

    axes = np.eye(3, dtype=np.float32) * 0.15
    rr_log(
        rr,
        f"{root}/reference/c0_axes",
        rr.Arrows3D(
            origins=np.zeros((3, 3), dtype=np.float32),
            vectors=axes,
            colors=np.asarray(
                ((255, 60, 60, 255), (60, 255, 60, 255), (60, 110, 255, 255)),
                dtype=np.uint8,
            ),
            labels=["+x right", "+y down", "+z forward"],
        ),
        static=True,
    )

    if scene.xyz_colors is None:
        xyz_colors = np.tile(
            np.asarray((145, 145, 145, 180), dtype=np.uint8),
            (scene.xyz_points.shape[0], 1),
        )
    else:
        rgb = np.clip(scene.xyz_colors * 255.0, 0.0, 255.0).astype(np.uint8)
        alpha = np.full((rgb.shape[0], 1), 205, dtype=np.uint8)
        xyz_colors = np.concatenate((rgb, alpha), axis=1)
    rr_points(
        rr,
        f"{root}/scene/first_frame_xyzmap",
        scene.xyz_points,
        xyz_colors,
        args.point_radius,
        static=True,
    )

    for side, hand_name, rgb_float in HAND_SPECS:
        if not scene.active_hands[side]:
            continue
        rgb = tuple(int(round(float(value) * 255.0)) for value in rgb_float)
        color = (rgb[0], rgb[1], rgb[2], 255)
        faint = (rgb[0], rgb[1], rgb[2], 105)
        trajectory = scene.pred_joints[:, side, 0]
        rr_line(
            rr,
            f"{root}/rollout/{hand_name}/wrist/full_trajectory",
            trajectory,
            faint,
            max(args.trajectory_radius * 0.65, 0.0005),
            static=True,
        )
        anchor_idx = int(scene.anchor_frames[side])
        rr_points(
            rr,
            f"{root}/rollout/{hand_name}/wrist/anchor",
            trajectory[[anchor_idx]],
            color,
            args.trajectory_radius * 3.0,
            static=True,
            labels=[f"{hand_name} anchor f{anchor_idx}"],
        )
        if scene.gt_joints is not None:
            gt_color = (
                int(rgb[0] * 0.48),
                int(rgb[1] * 0.48),
                int(rgb[2] * 0.48),
                180,
            )
            rr_line(
                rr,
                f"{root}/gt/{hand_name}/wrist/full_trajectory",
                scene.gt_joints[:, side, 0],
                gt_color,
                max(args.trajectory_radius * 0.55, 0.0005),
                static=True,
            )


def log_dynamic_scene(rr: Any, scene: SequenceScene, args: argparse.Namespace) -> None:
    root = f"/sequences/{scene.name}"
    for output_idx, frame_idx in enumerate(scene.frame_indices):
        rr_set_frame(rr, frame_idx)
        for side, hand_name, rgb_float in HAND_SPECS:
            if not scene.active_hands[side]:
                continue
            rgb = tuple(int(round(float(value) * 255.0)) for value in rgb_float)
            color = (rgb[0], rgb[1], rgb[2], 235)
            mesh_path = f"{root}/rollout/{hand_name}/mesh/current"
            wrist_root = f"{root}/rollout/{hand_name}/wrist"
            trajectory = scene.pred_joints[:, side, 0]
            rr_line(
                rr,
                f"{wrist_root}/trail",
                trajectory[: frame_idx + 1],
                (rgb[0], rgb[1], rgb[2], 255),
                args.trajectory_radius,
            )
            rr_points(
                rr,
                f"{wrist_root}/current",
                trajectory[[frame_idx]],
                color,
                args.trajectory_radius * 2.2,
            )
            if scene.valid[frame_idx, side]:
                rr_mesh(
                    rr,
                    mesh_path,
                    scene.pred_verts[frame_idx, side],
                    scene.faces[side],
                    color,
                )
            else:
                rr_log(rr, mesh_path, rr.Clear(recursive=True))

            if scene.gt_verts is not None and scene.gt_joints is not None:
                gt_color = (
                    int(rgb[0] * 0.48),
                    int(rgb[1] * 0.48),
                    int(rgb[2] * 0.48),
                    120,
                )
                rr_mesh(
                    rr,
                    f"{root}/gt/{hand_name}/mesh/current",
                    scene.gt_verts[frame_idx, side],
                    scene.faces[side],
                    gt_color,
                )

        rr_log(
            rr,
            f"{root}/frame_status",
            rr.TextDocument(
                f"rollout frame {frame_idx}/{scene.pred_verts.shape[0] - 1}",
                media_type="text/plain",
            ),
        )
        if output_idx == 0 or (output_idx + 1) % 50 == 0 or output_idx + 1 == len(scene.frame_indices):
            print(
                f"  {scene.name}: logged {output_idx + 1}/{len(scene.frame_indices)} "
                f"(frame {frame_idx})",
                flush=True,
            )


def scene_summary(scene: SequenceScene, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "name": scene.name,
        "data_dir": str(scene.data_dir),
        "coordinate_space": "raw_camera_frame_0",
        "extrinsic": "T_w2c_raw[0]",
        "pointcloud": scene.pointcloud_meta,
        "sequence_length": int(scene.pred_verts.shape[0]),
        "logged_frame_indices": scene.frame_indices,
        "active_hands": [
            name for side, name, _ in HAND_SPECS if scene.active_hands[side]
        ],
        "anchor_source": args.c0_anchor_source,
        "anchor_policy": (
            "nearest_valid_direct_prediction_per_hand"
            if args.c0_anchor_source == "pred"
            else "gt_frame_zero"
        ),
        "anchor_frames": {
            name: int(scene.anchor_frames[side])
            for side, name, _ in HAND_SPECS
            if scene.active_hands[side]
        },
        "trajectory_source": "decoded MANO wrist joint 0",
        "trajectory_length_m": {
            name: trajectory_length(scene.pred_joints[:, side, 0])
            for side, name, _ in HAND_SPECS
            if scene.active_hands[side]
        },
        "representation_keys": scene.decode_keys,
    }


def summary_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# C0 rollout in first-frame point cloud",
        "",
        "All geometry uses the fixed raw first-camera frame (`T_w2c_raw[0]`).",
        "The timeline animates the current MANO mesh and cumulative wrist trail.",
        "The faint full wrist path, first-frame xyzmap, axes, and anchor are static.",
        "",
    ]
    for row in payload["sequences"]:
        anchors = ", ".join(
            f"{name}=f{frame}" for name, frame in row["anchor_frames"].items()
        )
        lines.extend(
            [
                f"## {row['name']}",
                "",
                f"- Frames: {row['sequence_length']}",
                f"- Hands: {', '.join(row['active_hands'])}",
                f"- Pred anchors: {anchors}",
                f"- Rendered xyz points: {row['pointcloud']['rendered_points']}",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    validate_args(args)
    named_dirs = [parse_named_dir(value) for value in args.sequence]

    scenes = []
    for name, data_dir in named_dirs:
        print(f"Decoding {name}: {data_dir}", flush=True)
        scenes.append(decode_scene(name, data_dir, args))

    rr = import_rerun()
    start_recording(rr, args)
    send_blueprint(rr, scenes, args)

    payload = {
        "kind": "c0_rollout_first_pointcloud_rerun",
        "output": str(args.output.resolve()),
        "timeline": "frame",
        "fps": args.fps,
        "show_gt": bool(args.show_gt),
        "sequences": [scene_summary(scene, args) for scene in scenes],
    }
    rr_log(
        rr,
        "/summary",
        rr.TextDocument(summary_markdown(payload), media_type="text/markdown"),
        static=True,
    )

    for scene in scenes:
        log_static_scene(rr, scene, args)
        log_dynamic_scene(rr, scene, args)

    summary_path = args.summary or args.output.with_suffix(".json")
    save_json(summary_path, payload)
    print(f"Rerun recording: {args.output}", flush=True)
    print(f"Summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
