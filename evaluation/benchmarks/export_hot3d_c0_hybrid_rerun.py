#!/usr/bin/env python3
"""Export HOT3D GT and hybrid infill predictions in the first-camera point cloud.

The first-frame ``sample.xyzmap`` already lives in the raw camera-0 coordinate
system.  GT and prediction geometry are assembled with the exact same masks as
``visualize_hot3d_c0_hybrid_world.py`` and then transformed from world space by
``T_w2c_raw[0]``.  The resulting Rerun recording therefore overlays the static
first-frame point cloud, GT MANO meshes, visible regression predictions, and
bidirectional infill predictions in one fixed metric coordinate system.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    RawManoRuntime,
    load_json,
    load_pt,
)
from script.eval_metrics.visualize_hot3d_c0_hybrid_world import (  # noqa: E402
    GT_COLOR,
    REGRESSION_COLOR,
    ROLLOUT_COLOR,
    load_sequence,
    mano_faces,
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


ROLLOUT_CONTEXT_COLOR = np.array([0.96, 0.58, 0.12], dtype=np.float32)
SIDES = ("left", "right")


@dataclass
class HybridScene:
    seq: str
    sample_path: Path
    regression_path: Path
    rollout_path: Path
    gt_verts_c0: np.ndarray
    gt_joints_c0: np.ndarray
    pred_verts_c0: np.ndarray
    pred_joints_c0: np.ndarray
    gt_mask: np.ndarray
    regression_mask: np.ndarray
    rollout_mask: np.ndarray
    rollout_target_mask: np.ndarray
    faces: tuple[np.ndarray, np.ndarray]
    xyz_points: np.ndarray
    xyz_colors: np.ndarray | None
    pointcloud_meta: dict[str, Any]
    t_w2c0: np.ndarray
    frame_indices: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export HOT3D first-frame point cloud + GT + hybrid pred/infill "
            "MANO meshes to an interactive Rerun .rrd recording."
        )
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--mano-assets-root", type=Path, required=True)
    parser.add_argument("--source-subdir", default="diffusion_inpaint_source")
    parser.add_argument(
        "--source-prediction-name", default="ours_diffusion_inpaint_all"
    )
    parser.add_argument("--rollout-subdir", default="c0_bidirectional_anchored")
    parser.add_argument(
        "--rollout-prediction-name",
        default="ours_diffusion_inpaint_c0_bidirectional",
    )
    parser.add_argument("--seq", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="JSON summary path; defaults to OUTPUT with a .json suffix.",
    )
    parser.add_argument("--app-id", default="hot3d_c0_hybrid_first_pointcloud")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Uniformly retain at most this many frames; 0 keeps all frames.",
    )
    parser.add_argument("--max-points", type=int, default=100000)
    parser.add_argument("--point-radius", type=float, default=0.0015)
    parser.add_argument("--trajectory-radius", type=float, default=0.002)
    parser.add_argument(
        "--scene-crop-margin",
        type=float,
        default=0.25,
        help="Meters around all GT/pred meshes; negative disables point crop.",
    )
    parser.add_argument("--min-camera-z", type=float, default=0.02)
    parser.add_argument("--max-camera-z", type=float, default=3.0)
    parser.add_argument(
        "--spawn",
        action="store_true",
        help="Open a Rerun viewer while also saving OUTPUT.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    if args.max_frames < 0:
        raise ValueError("--max-frames cannot be negative")
    if args.max_points < 0:
        raise ValueError("--max-points cannot be negative")
    if args.point_radius <= 0 or args.trajectory_radius <= 0:
        raise ValueError("Rerun point and trajectory radii must be positive")


def sanitize_seq(value: str) -> str:
    seq = str(value).removeprefix("seq_")
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+", seq):
        raise ValueError(f"Invalid sequence id: {value!r}")
    return seq


def to_numpy(value: Any, *, dtype: np.dtype[Any] | None = None) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    return array.astype(dtype, copy=False) if dtype is not None else array


def transform_world_to_c0(points_w: Any, t_w2c0: Any) -> np.ndarray:
    """Apply the fixed raw frame-0 world-to-camera transform to arbitrary points."""

    points = to_numpy(points_w, dtype=np.float32)
    transform = to_numpy(t_w2c0, dtype=np.float32)
    if points.shape[-1] != 3:
        raise ValueError(f"Expected points ending in xyz, got {points.shape}")
    if transform.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 T_w2c0, got {transform.shape}")
    return (
        np.einsum("ij,...j->...i", transform[:3, :3], points)
        + transform[:3, 3]
    ).astype(np.float32, copy=False)


def prediction_mode(scene: HybridScene, frame: int, hand: int) -> str:
    if scene.regression_mask[frame, hand]:
        return "visible_regression"
    if scene.rollout_mask[frame, hand]:
        if scene.rollout_target_mask[frame, hand]:
            return "infill"
        return "rollout_context"
    return "none"


def rgba(color: np.ndarray, alpha: int) -> tuple[int, int, int, int]:
    rgb = np.clip(np.asarray(color) * 255.0, 0.0, 255.0).round().astype(np.uint8)
    return int(rgb[0]), int(rgb[1]), int(rgb[2]), int(alpha)


def finite_focus_points(
    gt_verts: np.ndarray,
    pred_verts: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for verts, mask in ((gt_verts, gt_mask), (pred_verts, pred_mask)):
        selected = verts[mask]
        if selected.size:
            selected = selected.reshape(-1, 3)
            selected = selected[np.isfinite(selected).all(axis=-1)]
            if selected.size:
                chunks.append(selected)
    if not chunks:
        raise ValueError("No finite GT or prediction mesh is available for point crop")
    return np.concatenate(chunks, axis=0)


def decode_scene(
    args: argparse.Namespace,
    seq: str,
    sequence_row: dict[str, Any],
    runtime: RawManoRuntime,
) -> HybridScene:
    data = load_sequence(args, seq, sequence_row, runtime)
    sample_path = Path(data["sample_path"])
    sample = load_pt(sample_path)
    t_w2c_raw = to_numpy(sample["T_w2c_raw"], dtype=np.float32)
    if t_w2c_raw.ndim == 4 and t_w2c_raw.shape[0] == 1:
        t_w2c_raw = t_w2c_raw[0]
    if t_w2c_raw.ndim != 3 or t_w2c_raw.shape[1:] != (4, 4):
        raise ValueError(f"Unexpected T_w2c_raw shape: {t_w2c_raw.shape}")
    t_w2c0 = t_w2c_raw[0]

    gt_verts_c0 = transform_world_to_c0(data["gt_verts_w"], t_w2c0)
    gt_joints_c0 = transform_world_to_c0(data["gt_joints_w"], t_w2c0)
    pred_verts_c0 = transform_world_to_c0(data["hybrid_verts_w"], t_w2c0)
    pred_joints_c0 = transform_world_to_c0(data["hybrid_joints_w"], t_w2c0)
    gt_mask = to_numpy(data["gt_mask"]).astype(bool)
    regression_mask = to_numpy(data["regression_mask"]).astype(bool)
    rollout_mask = to_numpy(data["rollout_mask"]).astype(bool)
    rollout_target_mask = to_numpy(data["rollout_target_mask"]).astype(bool)
    pred_mask = regression_mask | rollout_mask

    focus_points = finite_focus_points(
        gt_verts_c0,
        pred_verts_c0,
        gt_mask,
        pred_mask,
    )
    xyz_points, xyz_colors, pointcloud_meta = load_first_pointcloud(
        sample,
        focus_points,
        args,
    )
    faces = tuple(mano_faces(runtime, hand) for hand in range(2))
    return HybridScene(
        seq=seq,
        sample_path=sample_path,
        regression_path=Path(data["regression_path"]),
        rollout_path=Path(data["rollout_path"]),
        gt_verts_c0=gt_verts_c0,
        gt_joints_c0=gt_joints_c0,
        pred_verts_c0=pred_verts_c0,
        pred_joints_c0=pred_joints_c0,
        gt_mask=gt_mask,
        regression_mask=regression_mask,
        rollout_mask=rollout_mask,
        rollout_target_mask=rollout_target_mask,
        faces=(faces[0], faces[1]),
        xyz_points=xyz_points,
        xyz_colors=xyz_colors,
        pointcloud_meta=pointcloud_meta,
        t_w2c0=t_w2c0,
        frame_indices=selected_frame_indices(
            int(data["length"]),
            args.frame_stride,
            args.max_frames,
        ),
    )


def send_blueprint(
    rr: Any,
    scenes: list[HybridScene],
    args: argparse.Namespace,
) -> None:
    try:
        import rerun.blueprint as rrb

        views = [
            rrb.Spatial3DView(
                origin=f"/sequences/seq_{scene.seq}",
                name=f"seq_{scene.seq}: c0 point cloud + GT/pred/infill",
            )
            for scene in scenes
        ]
        views.append(rrb.TextDocumentView(origin="/summary", name="summary"))
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Tabs(*views, active_tab=0),
                rrb.TimePanel(
                    state=rrb.PanelState.Expanded,
                    timeline="frame",
                    fps=args.fps,
                ),
                collapse_panels=True,
            )
        )
    except Exception as exc:
        print(f"[warn] could not install Rerun blueprint: {exc}", file=sys.stderr)


def log_static_scene(rr: Any, scene: HybridScene, args: argparse.Namespace) -> None:
    root = f"/sequences/seq_{scene.seq}"
    try:
        rr_log(rr, root, rr.ViewCoordinates.RDF, static=True)
    except Exception:
        pass

    rr_log(
        rr,
        f"{root}/reference/c0_axes",
        rr.Arrows3D(
            origins=np.zeros((3, 3), dtype=np.float32),
            vectors=np.eye(3, dtype=np.float32) * 0.15,
            colors=np.asarray(
                ((255, 60, 60, 255), (60, 255, 60, 255), (60, 110, 255, 255)),
                dtype=np.uint8,
            ),
            labels=["+x right", "+y down", "+z forward"],
        ),
        static=True,
    )

    if scene.xyz_colors is None:
        point_colors = np.tile(
            np.asarray((145, 145, 145, 190), dtype=np.uint8),
            (scene.xyz_points.shape[0], 1),
        )
    else:
        rgb = np.clip(scene.xyz_colors * 255.0, 0.0, 255.0).astype(np.uint8)
        point_colors = np.concatenate(
            (rgb, np.full((rgb.shape[0], 1), 215, dtype=np.uint8)), axis=1
        )
    rr_points(
        rr,
        f"{root}/scene/first_frame_xyzmap",
        scene.xyz_points,
        point_colors,
        args.point_radius,
        static=True,
    )

    pred_mask = scene.regression_mask | scene.rollout_mask
    for hand, side in enumerate(SIDES):
        gt_valid = scene.gt_mask[:, hand]
        pred_valid = pred_mask[:, hand]
        if gt_valid.any():
            rr_line(
                rr,
                f"{root}/trajectories/gt/{side}_wrist",
                scene.gt_joints_c0[gt_valid, hand, 0],
                rgba(GT_COLOR, 145),
                args.trajectory_radius * 0.65,
                static=True,
            )
        if pred_valid.any():
            rr_line(
                rr,
                f"{root}/trajectories/pred/{side}_wrist",
                scene.pred_joints_c0[pred_valid, hand, 0],
                (80, 105, 230, 145),
                args.trajectory_radius,
                static=True,
            )


def clear_entity(rr: Any, path: str) -> None:
    rr_log(rr, path, rr.Clear(recursive=True))


def frame_status(scene: HybridScene, frame: int) -> str:
    rows = [
        f"# HOT3D seq_{scene.seq} — frame {frame}",
        "",
        "Coordinate: fixed raw first camera (`T_w2c_raw[0]`, meters)",
        "",
        "| hand | GT | prediction |",
        "|---|---:|---|",
    ]
    for hand, side in enumerate(SIDES):
        rows.append(
            f"| {side} | {'yes' if scene.gt_mask[frame, hand] else 'no'} "
            f"| {prediction_mode(scene, frame, hand)} |"
        )
    return "\n".join(rows)


def log_dynamic_scene(rr: Any, scene: HybridScene) -> None:
    root = f"/sequences/seq_{scene.seq}"
    gt_color = rgba(GT_COLOR, 115)
    pred_colors = {
        "visible_regression": rgba(REGRESSION_COLOR, 225),
        "infill": rgba(ROLLOUT_COLOR, 230),
        "rollout_context": rgba(ROLLOUT_CONTEXT_COLOR, 225),
    }
    for output_idx, frame in enumerate(scene.frame_indices, start=1):
        rr_set_frame(rr, frame)
        for hand, side in enumerate(SIDES):
            gt_path = f"{root}/hands/gt/{side}/mesh"
            pred_path = f"{root}/hands/pred/{side}/mesh"
            if scene.gt_mask[frame, hand]:
                rr_mesh(
                    rr,
                    gt_path,
                    scene.gt_verts_c0[frame, hand],
                    scene.faces[hand],
                    gt_color,
                )
            else:
                clear_entity(rr, gt_path)

            mode = prediction_mode(scene, frame, hand)
            if mode in pred_colors:
                rr_mesh(
                    rr,
                    pred_path,
                    scene.pred_verts_c0[frame, hand],
                    scene.faces[hand],
                    pred_colors[mode],
                )
            else:
                clear_entity(rr, pred_path)

        rr_log(
            rr,
            f"{root}/frame_status",
            rr.TextDocument(frame_status(scene, frame), media_type="text/markdown"),
        )
        if (
            output_idx == 1
            or output_idx % 50 == 0
            or output_idx == len(scene.frame_indices)
        ):
            print(
                f"[rerun-c0] seq_{scene.seq}: {output_idx}/{len(scene.frame_indices)} "
                f"frame={frame}",
                flush=True,
            )


def scene_summary(scene: HybridScene) -> dict[str, Any]:
    return {
        "seq": scene.seq,
        "coordinate_space": "raw_camera_frame_0",
        "world_to_coordinate_transform": "sample.T_w2c_raw[0]",
        "units": "meters",
        "sample": str(scene.sample_path),
        "regression_prediction": str(scene.regression_path),
        "rollout_prediction": str(scene.rollout_path),
        "sequence_length": int(scene.gt_mask.shape[0]),
        "logged_frame_indices": scene.frame_indices,
        "pointcloud": scene.pointcloud_meta,
        "counts": {
            "gt_hand_frames": int(scene.gt_mask.sum()),
            "visible_regression_hand_frames": int(scene.regression_mask.sum()),
            "rollout_hand_frames": int(scene.rollout_mask.sum()),
            "infill_target_hand_frames": int(scene.rollout_target_mask.sum()),
        },
        "colors": {
            "gt": rgba(GT_COLOR, 115),
            "visible_regression": rgba(REGRESSION_COLOR, 225),
            "infill": rgba(ROLLOUT_COLOR, 230),
            "rollout_context": rgba(ROLLOUT_CONTEXT_COLOR, 225),
        },
        "T_w2c_raw_0": scene.t_w2c0.tolist(),
    }


def summary_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# HOT3D hybrid prediction in first-camera point cloud",
        "",
        "Every point and MANO mesh is in fixed raw camera frame 0 ",
        "(`T_w2c_raw[0]`, meters).",
        "",
        "- Green: GT",
        "- Blue: visible regression prediction",
        "- Red: bidirectional infill target",
        "- Orange: rollout context",
        "",
    ]
    for row in payload["sequences"]:
        counts = row["counts"]
        lines.extend(
            [
                f"## seq_{row['seq']}",
                "",
                f"- Frames: {row['sequence_length']}",
                f"- First-frame xyz points: {row['pointcloud']['rendered_points']}",
                f"- GT hand-frames: {counts['gt_hand_frames']}",
                "- Visible pred hand-frames: "
                f"{counts['visible_regression_hand_frames']}",
                f"- Infill target hand-frames: {counts['infill_target_hand_frames']}",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    validate_args(args)
    seqs = [sanitize_seq(value) for value in args.seq]
    manifest = load_json(args.manifest)
    rows = {str(row["seq"]): row for row in manifest["sequences"]}
    missing = [seq for seq in seqs if seq not in rows]
    if missing:
        raise KeyError(f"Sequences are absent from manifest: {missing}")

    runtime = RawManoRuntime(args.mano_assets_root)
    scenes: list[HybridScene] = []
    for seq in seqs:
        print(f"[rerun-c0] loading seq_{seq}", flush=True)
        scenes.append(decode_scene(args, seq, rows[seq], runtime))

    rr = import_rerun()
    start_recording(rr, args)
    send_blueprint(rr, scenes, args)
    payload = {
        "kind": "hot3d_c0_hybrid_first_pointcloud_rerun",
        "output": str(args.output.resolve()),
        "timeline": "frame",
        "fps": args.fps,
        "manifest": str(args.manifest.resolve()),
        "sequences": [scene_summary(scene) for scene in scenes],
    }
    rr_log(
        rr,
        "/summary",
        rr.TextDocument(summary_markdown(payload), media_type="text/markdown"),
        static=True,
    )
    for scene in scenes:
        log_static_scene(rr, scene, args)
        log_dynamic_scene(rr, scene)

    summary_path = args.summary or args.output.with_suffix(".json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[rerun-c0] recording: {args.output}", flush=True)
    print(f"[rerun-c0] summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
