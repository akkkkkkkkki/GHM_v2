#!/usr/bin/env python3
"""Run, visualize, and fuse independent fixed-length reconstruction windows."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.compare_arctic_generation_methods import (  # noqa: E402
    _video_timing,
    compose_side_by_side,
)
from script.materialize_120h5_reconstruction import (  # noqa: E402
    _read_length,
    _relative_output_path,
    _write_one_window,
)
from script.render_reconstruction_direct_vs_c0 import (  # noqa: E402
    build_inference_command,
    build_render_command,
    checkpoint_motion_representation,
    require_cache,
    run_command,
    validate_prediction_motion_representation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--h5-path", type=Path, required=True)
    parser.add_argument(
        "--full-data-dir",
        type=Path,
        help="Full-sequence cache required when --fuse is enabled.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--render-device",
        choices=("auto", "cpu", "cuda"),
        default="cuda",
    )
    parser.add_argument("--config-name", default="config")
    parser.add_argument("--exp")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--reconstruction-inference-mode",
        choices=("regression", "diffusion"),
        default="regression",
    )
    parser.add_argument("--visual-sidecar-root", type=Path)
    parser.add_argument("--rgb-root", type=Path)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--render-scale", type=float, default=0.5)
    parser.add_argument("--panel-height", type=int, default=540)
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--stride", type=int, default=22)
    parser.add_argument(
        "--keep-prefix",
        type=int,
        help=(
            "Commit only the first N output frames from each window, then start "
            "the next window N frames later. For example, --window-size 16 "
            "--keep-prefix 2 performs 16-frame inference and keeps frames 0:2."
        ),
    )
    parser.add_argument(
        "--fusion-space",
        choices=("geometry", "pixels"),
        default="geometry",
        help=(
            "geometry blends absolute C0 MANO trajectories and renders directly; "
            "pixels preserves the legacy rendered-video cross-fade."
        ),
    )
    parser.add_argument(
        "--blend-curve",
        choices=("linear", "smoothstep", "cosine"),
        default="smoothstep",
    )
    parser.add_argument(
        "--render-windows",
        action="store_true",
        help="Also render every individual window when using geometry fusion.",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Only run the first N windows; useful for a one-window diagnostic.",
    )
    parser.add_argument(
        "--fuse",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fuse and render a complete sequence after all windows finish.",
    )
    parser.add_argument(
        "--show-gt",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--reuse-inference",
        action="store_true",
        help="Reuse complete per-window prediction caches.",
    )
    parser.add_argument(
        "--reuse-renders",
        action="store_true",
        help="Reuse complete per-window and fused c0 videos.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.ckpt_path.is_file():
        raise FileNotFoundError(args.ckpt_path)
    if not args.h5_path.is_file():
        raise FileNotFoundError(args.h5_path)
    if args.window_size <= 0:
        raise ValueError("--window-size must be positive")
    if args.keep_prefix is not None:
        if args.keep_prefix <= 0 or args.keep_prefix > args.window_size:
            raise ValueError("--keep-prefix must satisfy 0 < N <= window-size")
        if args.fusion_space != "geometry":
            raise ValueError("--keep-prefix currently requires --fusion-space geometry")
    elif args.stride <= 0 or (args.fuse and args.stride >= args.window_size):
        raise ValueError("--stride must satisfy 0 < stride < window-size for fusion")
    if args.fuse and args.fusion_space == "geometry":
        if args.full_data_dir is None:
            raise ValueError("--full-data-dir is required for geometry fusion")
        if not args.dry_run:
            require_cache(args.full_data_dir)
    if args.max_windows is not None and args.max_windows <= 0:
        raise ValueError("--max-windows must be positive")
    if args.fps <= 0 or args.render_scale <= 0 or args.panel_height <= 0:
        raise ValueError("fps, render-scale, and panel-height must be positive")
    representation, config_path = checkpoint_motion_representation(args.ckpt_path)
    if representation is None:
        raise ValueError(f"Could not resolve motion representation from {config_path}")
    args.motion_representation = representation


def source_length_and_windows(
    h5_path: Path,
    window_size: int,
    stride: int,
    keep_prefix: int | None = None,
) -> tuple[int, list[tuple[int, int]]]:
    import h5py

    with h5py.File(h5_path, "r") as h5_file:
        source_length = _read_length(h5_file)
    step = keep_prefix if keep_prefix is not None else stride
    bounds: list[tuple[int, int]] = []
    start = 0
    while start < source_length:
        end = min(start + window_size, source_length)
        bounds.append((start, end))
        if keep_prefix is None and end == source_length:
            break
        start += step
    return source_length, bounds


def window_label(index: int, start: int, end: int) -> str:
    return f"window_{index:03d}_s{start:06d}_e{end:06d}"


def print_subprocess(label: str, command: list[str]) -> None:
    print(f"[{label}] {shlex.join(command)}", flush=True)


def compose_rollout_comparison(
    full_video: Path,
    fused_video: Path,
    output_path: Path,
    panel_height: int,
    fused_label: str,
) -> dict:
    full_frames, full_fps = _video_timing(full_video)
    fused_frames, fused_fps = _video_timing(fused_video)
    if full_frames != fused_frames:
        raise ValueError(
            f"Full and fused c0 videos are not aligned: {full_frames} vs {fused_frames}"
        )
    if abs(full_fps - fused_fps) > 1e-3:
        raise ValueError(f"Full and fused c0 FPS differ: {full_fps} vs {fused_fps}")
    timing = compose_side_by_side(
        full_video,
        fused_video,
        output_path,
        target_frames=full_frames,
        fps=max(1, int(round(full_fps))),
        panel_height=panel_height,
        genhand_label="Full-sequence c0 rollout",
        latentact_label=fused_label,
        timing_mode="normalized-progress",
    )
    timing.update({"source_frame_count": full_frames, "source_fps": full_fps})
    return timing


def main() -> None:
    args = parse_args()
    validate_args(args)
    source_length, bounds = source_length_and_windows(
        args.h5_path,
        args.window_size,
        args.stride,
        args.keep_prefix,
    )
    if args.max_windows is not None:
        bounds = bounds[: args.max_windows]

    dataset_name = args.h5_path.parent.parent.name
    split = args.h5_path.parent.name
    h5_output_root = args.out_dir / ".work" / "sliding_h5"
    windows_work_root = args.out_dir / ".work" / "sliding_windows"
    windows_visual_root = args.out_dir / "sliding_c0_windows"
    logs_dir = args.out_dir / "logs" / "sliding_c0"
    window_rows: list[dict] = []

    command_args = SimpleNamespace(
        python=args.python,
        ckpt_path=args.ckpt_path,
        h5_path=None,
        device=args.device,
        render_device=args.render_device,
        config_name=args.config_name,
        exp=args.exp,
        seed=args.seed,
        reconstruction_inference_mode=args.reconstruction_inference_mode,
        visual_sidecar_root=args.visual_sidecar_root,
        rgb_root=args.rgb_root,
        fps=args.fps,
        render_scale=args.render_scale,
        show_gt=args.show_gt,
        c0_anchor_source="pred",
    )

    for index, (start, end) in enumerate(bounds):
        label = window_label(index, start, end)
        window_h5 = _relative_output_path(
            args.h5_path,
            args.h5_path.parent.parent,
            h5_output_root,
            index,
            start,
            end,
            dataset_name,
        )
        print(
            f"[materialize {label}] {args.h5_path} [{start},{end}) -> {window_h5}",
            flush=True,
        )
        if not args.dry_run:
            _write_one_window(
                args.h5_path,
                window_h5,
                source_length=source_length,
                start=start,
                end=end,
                window_index=index,
                compression="lzf",
                overwrite=True,
                write_zero_text_embed=True,
                keep_text=False,
            )

        window_work_dir = windows_work_root / label
        data_dir = window_work_dir / "reconstruction"
        visual_dir = windows_visual_root / label
        c0_render_dir = visual_dir / "c0_rollout_render"
        c0_video = c0_render_dir / "render_overlay.mp4"
        command_args.h5_path = window_h5
        cache_complete = (data_dir / "sample.pt").is_file() and (
            data_dir / "predict_output.pt"
        ).is_file()
        if not (args.reuse_inference and cache_complete):
            run_command(
                f"{label} inference",
                build_inference_command(command_args, data_dir),
                logs_dir / f"{label}_inference.log",
                args.dry_run,
            )
        if not args.dry_run:
            require_cache(data_dir)
            validate_prediction_motion_representation(
                data_dir,
                args.motion_representation,
            )

        if args.fusion_space == "pixels" or args.render_windows:
            if args.reuse_renders and c0_video.is_file():
                print(f"[{label} c0 render] reuse {c0_video}", flush=True)
            else:
                run_command(
                    f"{label} c0 render",
                    build_render_command(
                        command_args,
                        data_dir,
                        c0_render_dir,
                        "world_raw",
                    ),
                    logs_dir / f"{label}_c0_render.log",
                    args.dry_run,
                )
        window_rows.append(
            {
                "index": index,
                "start": start,
                "end": end,
                "h5_path": str(window_h5.resolve()),
                "data_dir": str(data_dir.resolve()),
                "c0_rollout_video": str(c0_video.resolve()),
            }
        )

    if not args.fuse:
        if not args.dry_run:
            manifest = {
                "kind": "reconstruction_sliding_c0_windows_render",
                "checkpoint": str(args.ckpt_path.resolve()),
                "h5_path": str(args.h5_path.resolve()),
                "source_length": source_length,
                "motion_representation": args.motion_representation,
                "window_size": args.window_size,
                "stride": args.keep_prefix or args.stride,
                "keep_prefix": args.keep_prefix,
                "windows": window_rows,
            }
            manifest_path = args.out_dir / "sliding_c0_windows_manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"Sliding-window videos: {windows_visual_root}", flush=True)
            print(f"Manifest: {manifest_path}", flush=True)
        return

    method_slug = (
        f"prefix{args.keep_prefix}" if args.keep_prefix is not None else "fused"
    )
    fused_render_dir = args.out_dir / f"sliding_c0_{method_slug}_render"
    fused_video = fused_render_dir / "render_overlay.mp4"
    if args.fusion_space == "geometry":
        cache_kind = "geometry" if args.keep_prefix is None else "prediction"
        fused_cache_dir = (
            args.out_dir / ".work" / f"sliding_c0_{method_slug}_{cache_kind}"
        )
        fused_manifest = fused_cache_dir / "fusion_manifest.json"
        assert args.full_data_dir is not None
        if args.keep_prefix is None:
            fuse_command = [
                args.python,
                "script/fuse_c0_sliding_geometry.py",
                "--full-data-dir",
                str(args.full_data_dir),
                "--out-dir",
                str(fused_cache_dir),
                "--blend-curve",
                args.blend_curve,
            ]
            fused_geometry_source = "incam"
        else:
            fuse_command = [
                args.python,
                "script/fuse_c0_sliding_predictions.py",
                "--full-data-dir",
                str(args.full_data_dir),
                "--out-dir",
                str(fused_cache_dir),
                "--anchor-source",
                "pred",
                "--keep-prefix",
                str(args.keep_prefix),
            ]
            fused_geometry_source = "world_raw"
        for row in window_rows:
            fuse_command.extend(("--window-data-dir", str(row["data_dir"])))
        print_subprocess(f"stitch sliding c0 {method_slug}", fuse_command)
        if not args.dry_run:
            subprocess.run(fuse_command, cwd=ROOT_DIR, check=True)

        if args.reuse_renders and fused_video.is_file():
            print(f"[fused geometry render] reuse {fused_video}", flush=True)
        else:
            run_command(
                "fused geometry render",
                build_render_command(
                    command_args,
                    fused_cache_dir,
                    fused_render_dir,
                    fused_geometry_source,
                ),
                logs_dir / "fused_geometry_render.log",
                args.dry_run,
            )
        if args.keep_prefix is None:
            fusion_description = (
                f"{args.blend_curve} source-C0 MANO trajectory fusion with SO(3) "
                "pose/orientation interpolation; render-only, no representation rebuilt"
            )
        else:
            fusion_description = (
                f"first {args.keep_prefix} frames committed from each independent "
                f"{args.window_size}-frame prediction; source-C0 MANO trajectory "
                "and adjacent orientation deltas rebuilt across window seams"
            )
    else:
        fused_manifest = fused_render_dir / "fusion_manifest.json"
        fuse_command = [
            args.python,
            "script/fuse_sliding_rollout_videos.py",
            "--source-length",
            str(source_length),
            "--out",
            str(fused_video),
            "--manifest",
            str(fused_manifest),
        ]
        for row in window_rows:
            fuse_command.extend(
                (
                    "--window",
                    f"{row['start']}:{row['end']}:{row['c0_rollout_video']}",
                )
            )
        print_subprocess("fuse sliding c0 videos", fuse_command)
        if not args.dry_run:
            subprocess.run(fuse_command, cwd=ROOT_DIR, check=True)
        fusion_description = "linear pixel cross-fade after representation-native rollout"

    full_c0_video = args.out_dir / "c0_rollout_render" / "render_overlay.mp4"
    comparison_video = args.out_dir / f"full_c0_vs_sliding_{method_slug}_c0.mp4"
    if args.dry_run:
        print(
            f"[compose] {full_c0_video} + {fused_video} -> {comparison_video}",
            flush=True,
        )
        return

    timing = compose_rollout_comparison(
        full_c0_video,
        fused_video,
        comparison_video,
        args.panel_height,
        fused_label=(
            f"{args.window_size}-frame C0, keep first {args.keep_prefix}"
            if args.keep_prefix is not None
            else (
                f"{args.window_size}-frame C0, "
                f"{args.window_size - args.stride}-frame {args.fusion_space} fuse"
            )
        ),
    )
    manifest = {
        "kind": "reconstruction_sliding_c0_fusion_render",
        "checkpoint": str(args.ckpt_path.resolve()),
        "h5_path": str(args.h5_path.resolve()),
        "source_length": source_length,
        "window_size": args.window_size,
        "stride": args.keep_prefix or args.stride,
        "keep_prefix": args.keep_prefix,
        "overlap": args.window_size - (args.keep_prefix or args.stride),
        "orientation_anchor_source": "pred",
        "windows": window_rows,
        "fusion_space": args.fusion_space,
        "blend_curve": args.blend_curve,
        "fusion": fusion_description,
        "fused_video_manifest": str(fused_manifest.resolve()),
        "fused_c0_rollout_video": str(fused_video.resolve()),
        "full_c0_rollout_video": str(full_c0_video.resolve()),
        "comparison_video": str(comparison_video.resolve()),
        **timing,
    }
    manifest_path = args.out_dir / f"sliding_c0_{method_slug}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Sliding-window videos: {windows_visual_root}", flush=True)
    print(f"Fused c0 video: {fused_video}", flush=True)
    print(f"Full-vs-fused comparison: {comparison_video}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
