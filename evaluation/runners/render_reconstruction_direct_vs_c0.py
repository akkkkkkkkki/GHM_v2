#!/usr/bin/env python3
"""Render direct reconstruction and fixed-c0 rollout from one prediction cache.

The two panels intentionally share one reconstruction inference result:

* direct: ``go_c + pred_cam`` through ``prediction['pred_geom_c']``;
* c0 rollout: the checkpoint motion representation, anchored by the predicted
  frame-0 camera reconstruction and transformed back into every raw camera.

Pass ``--ckpt-path`` and ``--h5-path`` to run inference first, or pass
``--data-dir`` to reuse an existing directory containing ``sample.pt`` and
``predict_output.pt``.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.compare_arctic_generation_methods import (  # noqa: E402
    _video_timing,
    compose_side_by_side,
)


DIRECT_LABEL = "Direct: go_c + pred_cam"
C0_LABEL = "C0 rollout: decoded motion + nearest valid pred anchor"
MOTION_REPRESENTATION_SPECS = {
    "cam0_vel": {
        "required_decode_keys": {"global_orient_c0", "transl_vel_c0"},
        "label": "C0 rollout: absolute GO + integrated transl velocity",
        "semantics": (
            "absolute global_orient_c0; transl_vel_c0 integrated from the nearest "
            "valid predicted direct-camera anchor per hand"
        ),
    },
    "cam0_rel_c0_vel": {
        "required_decode_keys": {"delta_global_orient_c0", "transl_vel_c0"},
        "label": "C0 rollout: relative-to-c0 GO + integrated transl velocity",
        "semantics": (
            "delta_global_orient_c0 composed with the nearest valid predicted "
            "direct-camera anchor per hand; transl_vel_c0 integrated from that anchor"
        ),
    },
    "cam0_prev_local_delta": {
        "required_decode_keys": {
            "delta_global_orient_prev",
            "transl_delta_prev_local",
        },
        "label": "C0 rollout: adjacent GO + local translation deltas",
        "semantics": (
            "delta_global_orient_prev and transl_delta_prev_local rolled out around "
            "the nearest valid predicted direct-camera anchor per hand"
        ),
    },
    "cam0_prev_go_abs_transl": {
        "required_decode_keys": {"delta_global_orient_prev", "transl_c0"},
        "label": "C0 rollout: adjacent GO + absolute transl_c0",
        "semantics": (
            "delta_global_orient_prev rolled out from the nearest valid predicted "
            "orientation anchor per hand; offset-aware absolute transl_c0 decoded "
            "directly without translation anchoring or integration"
        ),
    },
    "cam0_abs_go_abs_transl": {
        "required_decode_keys": {"global_orient_c0", "transl_c0"},
        # Relative representations may also attach a recovered
        # global_orient_c0 convenience field after decoding.
        "forbidden_decode_keys": {
            "delta_global_orient_c0",
            "delta_global_orient_prev",
        },
        "label": "C0 direct: absolute GO + absolute transl_c0",
        "semantics": (
            "absolute global_orient_c0 and offset-aware absolute transl_c0 "
            "decoded directly without orientation or translation rollout"
        ),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run/reuse one reconstruction prediction, render direct go_c and "
            "fixed-c0 rollout, then write a labeled side-by-side video."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ckpt-path", type=Path)
    source.add_argument(
        "--data-dir",
        type=Path,
        help="Existing reconstruction cache with sample.pt and predict_output.pt.",
    )
    parser.add_argument(
        "--h5-path",
        type=Path,
        help="Reconstruction input H5; required with --ckpt-path.",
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
    parser.add_argument(
        "--motion-representation",
        choices=("auto", *MOTION_REPRESENTATION_SPECS),
        default="auto",
        help=(
            "Expected checkpoint motion representation. auto reads the checkpoint "
            "run's resolved_config.yaml and verifies it against predict_output.pt."
        ),
    )
    parser.add_argument(
        "--show-gt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw the same camera-space GT mesh in both panels.",
    )
    parser.add_argument(
        "--c0-anchor-source",
        choices=("pred", "gt"),
        default="pred",
        help=(
            "C0 absolute anchor source. pred uses the nearest valid direct-camera "
            "prediction independently per hand; gt is an oracle frame-0 diagnostic."
        ),
    )
    parser.add_argument(
        "--reuse-inference",
        action="store_true",
        help="Reuse complete sample.pt/predict_output.pt files under the output work dir.",
    )
    parser.add_argument(
        "--reuse-renders",
        action="store_true",
        help="Reuse both existing component render_overlay.mp4 files.",
    )
    parser.add_argument(
        "--skip-renders",
        action="store_true",
        help=(
            "Run or reuse inference and validate the prediction cache, then stop "
            "without rendering videos. Useful for metrics-only evaluation."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def inference_data_dir(args: argparse.Namespace) -> Path:
    if args.data_dir is not None:
        return args.data_dir
    return args.out_dir / ".work" / "reconstruction"


def build_inference_command(
    args: argparse.Namespace,
    data_dir: Path,
) -> list[str]:
    if args.ckpt_path is None or args.h5_path is None:
        raise ValueError("--ckpt-path requires --h5-path")
    command = [
        args.python,
        "script/demo.py",
        "--h5-path",
        str(args.h5_path),
        "--ckpt-path",
        str(args.ckpt_path),
        "--out-dir",
        str(data_dir),
        "--exact-out-dir",
        "--mode",
        "reconstruction",
        "--reconstruction-inference-mode",
        args.reconstruction_inference_mode,
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--config-name",
        args.config_name,
    ]
    if args.exp:
        command.extend(("--exp", args.exp))
    if args.visual_sidecar_root is not None:
        command.extend(("--visual-sidecar-root", str(args.visual_sidecar_root)))
    return command


def build_render_command(
    args: argparse.Namespace,
    data_dir: Path,
    render_dir: Path,
    geometry_source: str,
) -> list[str]:
    command = [
        args.python,
        "demo/render_only.py",
        "--data-dir",
        str(data_dir),
        "--out-dir",
        str(render_dir),
        "--exact-out-dir",
        "--render-all",
        "--overlay",
        "--no-save-rgb",
        "--no-save-joints",
        "--camera-mode",
        "dataset",
        "--geometry-source",
        geometry_source,
        "--fps",
        str(args.fps),
        "--render-device",
        args.render_device,
        "--render-scale",
        str(args.render_scale),
        "--show-gt" if args.show_gt else "--no-show-gt",
    ]
    if geometry_source == "world_raw":
        command.extend(("--c0-anchor-source", args.c0_anchor_source))
    if args.rgb_root is not None:
        command.extend(("--rgb-root", str(args.rgb_root)))
    return command


def print_command(label: str, command: Sequence[str]) -> None:
    print(f"[{label}] {shlex.join(list(command))}", flush=True)


def run_command(
    label: str,
    command: Sequence[str],
    log_path: Path,
    dry_run: bool,
) -> None:
    print_command(label, command)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(
            list(command),
            cwd=ROOT_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=True,
        )


def require_cache(data_dir: Path) -> None:
    missing = [
        path.name
        for path in (data_dir / "sample.pt", data_dir / "predict_output.pt")
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Incomplete reconstruction cache {data_dir}; missing {missing}"
        )


def find_checkpoint_resolved_config(ckpt_path: Path) -> Path | None:
    search_start = ckpt_path.resolve().parent
    for directory in (search_start, *search_start.parents):
        candidate = directory / "resolved_config.yaml"
        if candidate.is_file():
            return candidate
    return None


def checkpoint_motion_representation(
    ckpt_path: Path,
) -> tuple[str | None, Path | None]:
    config_path = find_checkpoint_resolved_config(ckpt_path)
    if config_path is None:
        return None, None

    from omegaconf import OmegaConf

    config = OmegaConf.load(config_path)
    value = OmegaConf.select(config, "model.pipeline.endecoder.encode_type")
    return (str(value) if value is not None else None), config_path


def detect_prediction_motion_representation(data_dir: Path) -> str:
    prediction_path = data_dir / "predict_output.pt"
    prediction = torch.load(prediction_path, map_location="cpu", weights_only=False)
    decode_dict = prediction.get("decode_dict") if isinstance(prediction, dict) else None
    if not isinstance(decode_dict, dict):
        raise KeyError(f"Prediction has no decode_dict: {prediction_path}")

    decode_keys = set(decode_dict)
    matches = [
        name
        for name, spec in MOTION_REPRESENTATION_SPECS.items()
        if spec["required_decode_keys"] <= decode_keys
        and not spec.get("forbidden_decode_keys", set()) & decode_keys
    ]
    if len(matches) != 1:
        raise ValueError(
            "Could not uniquely identify the c0 motion representation from "
            f"{prediction_path}; matched={matches}, decode_keys={sorted(decode_keys)}"
        )
    return matches[0]


def resolve_checkpoint_motion_representation(
    args: argparse.Namespace,
) -> tuple[str | None, Path | None]:
    requested = args.motion_representation
    checkpoint_value = None
    config_path = None
    if args.ckpt_path is not None:
        checkpoint_value, config_path = checkpoint_motion_representation(args.ckpt_path)
        if (
            checkpoint_value is not None
            and checkpoint_value not in MOTION_REPRESENTATION_SPECS
        ):
            raise ValueError(
                f"Unsupported checkpoint motion representation {checkpoint_value!r} "
                f"in {config_path}; supported={list(MOTION_REPRESENTATION_SPECS)}"
            )

    if requested != "auto":
        if checkpoint_value is not None and requested != checkpoint_value:
            raise ValueError(
                f"--motion-representation={requested!r} disagrees with "
                f"checkpoint config value {checkpoint_value!r} in {config_path}"
            )
        return requested, config_path
    return checkpoint_value, config_path


def validate_prediction_motion_representation(
    data_dir: Path,
    expected: str | None,
) -> str:
    detected = detect_prediction_motion_representation(data_dir)
    if expected is not None and detected != expected:
        raise ValueError(
            f"Checkpoint/config motion representation {expected!r} produced a "
            f"{detected!r} prediction cache under {data_dir}"
        )
    return detected


def compose_comparison(
    direct_video: Path,
    c0_video: Path,
    output_path: Path,
    panel_height: int,
    c0_label: str = C0_LABEL,
) -> dict[str, Any]:
    direct_frames, direct_fps = _video_timing(direct_video)
    c0_frames, c0_fps = _video_timing(c0_video)
    if direct_frames != c0_frames:
        raise ValueError(
            "Direct and c0 renders are not frame-aligned: "
            f"{direct_frames} vs {c0_frames} frames"
        )
    if abs(direct_fps - c0_fps) > 1e-3:
        raise ValueError(
            "Direct and c0 renders use different FPS: "
            f"{direct_fps} vs {c0_fps}"
        )
    timing = compose_side_by_side(
        direct_video,
        c0_video,
        output_path,
        target_frames=direct_frames,
        fps=max(1, int(round(direct_fps))),
        panel_height=panel_height,
        genhand_label=DIRECT_LABEL,
        latentact_label=c0_label,
        timing_mode="normalized-progress",
    )
    timing.update(
        {
            "source_frame_count": direct_frames,
            "source_fps": direct_fps,
            "left_label": DIRECT_LABEL,
            "right_label": c0_label,
        }
    )
    return timing


def validate_args(args: argparse.Namespace) -> None:
    if args.ckpt_path is not None and args.h5_path is None:
        raise ValueError("--h5-path is required with --ckpt-path")
    if args.data_dir is not None and args.h5_path is not None:
        raise ValueError("--h5-path is only valid with --ckpt-path")
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.render_scale <= 0:
        raise ValueError("--render-scale must be positive")
    if args.panel_height <= 0:
        raise ValueError("--panel-height must be positive")
    if args.ckpt_path is not None and not args.ckpt_path.is_file():
        raise FileNotFoundError(args.ckpt_path)
    if args.h5_path is not None and not args.h5_path.is_file():
        raise FileNotFoundError(args.h5_path)


def main() -> None:
    args = parse_args()
    validate_args(args)

    data_dir = inference_data_dir(args)
    motion_representation, representation_config_path = (
        resolve_checkpoint_motion_representation(args)
    )
    if motion_representation is not None:
        print(
            f"[motion representation] {motion_representation} "
            f"({representation_config_path or 'explicit'})",
            flush=True,
        )
    elif args.dry_run:
        print(
            "[motion representation] auto (will detect from predict_output.pt)",
            flush=True,
        )
    direct_dir = args.out_dir / "direct_go_c_render"
    c0_dir = args.out_dir / "c0_rollout_render"
    direct_video = direct_dir / "render_overlay.mp4"
    c0_video = c0_dir / "render_overlay.mp4"
    comparison_video = args.out_dir / "direct_vs_c0_rollout.mp4"
    logs_dir = args.out_dir / "logs"

    if args.ckpt_path is not None:
        cache_complete = (data_dir / "sample.pt").is_file() and (
            data_dir / "predict_output.pt"
        ).is_file()
        if not (args.reuse_inference and cache_complete):
            run_command(
                "reconstruction",
                build_inference_command(args, data_dir),
                logs_dir / "reconstruction.log",
                args.dry_run,
            )
    if not args.dry_run:
        require_cache(data_dir)
        motion_representation = validate_prediction_motion_representation(
            data_dir,
            motion_representation,
        )

    if args.skip_renders:
        print(f"Prediction cache: {data_dir}", flush=True)
        return

    representation_spec = (
        MOTION_REPRESENTATION_SPECS[motion_representation]
        if motion_representation is not None
        else None
    )

    render_specs = (
        ("direct_go_c", direct_dir, direct_video, "incam"),
        ("c0_rollout", c0_dir, c0_video, "world_raw"),
    )
    for label, render_dir, video_path, geometry_source in render_specs:
        if args.reuse_renders and video_path.is_file():
            print(f"[{label}] reuse {video_path}", flush=True)
            continue
        run_command(
            label,
            build_render_command(args, data_dir, render_dir, geometry_source),
            logs_dir / f"{label}.log",
            args.dry_run,
        )

    if args.dry_run:
        print(
            f"[compose] {direct_video} + {c0_video} -> {comparison_video}",
            flush=True,
        )
        return

    timing = compose_comparison(
        direct_video,
        c0_video,
        comparison_video,
        args.panel_height,
        c0_label=(
            str(representation_spec["label"])
            if representation_spec is not None
            else C0_LABEL
        ),
    )
    manifest = {
        "kind": "reconstruction_direct_vs_fixed_c0_render",
        "checkpoint": str(args.ckpt_path) if args.ckpt_path is not None else None,
        "h5_path": str(args.h5_path) if args.h5_path is not None else None,
        "data_dir": str(data_dir.resolve()),
        "direct_video": str(direct_video.resolve()),
        "c0_rollout_video": str(c0_video.resolve()),
        "comparison_video": str(comparison_video.resolve()),
        "direct_semantics": "decode_dict.global_orient (go_c) + direct pred_cam",
        "motion_representation": motion_representation,
        "motion_representation_config": (
            str(representation_config_path)
            if representation_config_path is not None
            else None
        ),
        "c0_rollout_semantics": (
            str(representation_spec["semantics"])
            if representation_spec is not None
            else "representation-specific c0 motion rollout"
        ),
        "c0_anchor_source": args.c0_anchor_source,
        "show_gt": args.show_gt,
        "render_scale": args.render_scale,
        **timing,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "comparison_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Comparison video: {comparison_video}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
