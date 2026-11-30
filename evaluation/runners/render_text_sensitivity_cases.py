from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-render per-text outputs from analyze_text_sensitivity.py.",
    )
    parser.add_argument(
        "text_sensitivity_dir",
        type=Path,
        help="Directory containing one subdirectory per text case.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=None,
        help="Case names or index prefixes to render. Defaults to all renderable subdirectories.",
    )
    parser.add_argument(
        "--world",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render xyzmap + hand 3D videos with script/render_world_xyz_hand.py.",
    )
    parser.add_argument(
        "--camera",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Render camera-space overlays with demo/render_only.py.",
    )
    parser.add_argument("--render-all", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-frames", type=int, default=80)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument(
        "--world-space",
        choices=["cam", "world", "cam_from_world"],
        default="cam_from_world",
        help="Passed to render_world_xyz_hand.py --space.",
    )
    parser.add_argument("--world-out-dir", type=Path, default=ROOT_DIR / "world_render_out")
    parser.add_argument("--camera-out-dir", type=Path, default=ROOT_DIR / "render_out")
    parser.add_argument(
        "--exact-out-dir",
        action="store_true",
        default=False,
        help="Write each case directly under --world-out-dir/CASE and --camera-out-dir/CASE.",
    )
    parser.add_argument("--render-device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--camera-mode", choices=["dataset", "fixed"], default="dataset")
    parser.add_argument(
        "--camera-geometry-source",
        choices=["incam", "world_raw"],
        default="world_raw",
        help="Geometry source passed to demo/render_only.py for camera RGB overlays.",
    )
    parser.add_argument(
        "--camera-translation-rollout-source",
        choices=["sample_w", "pred_global_orient_gv"],
        default="sample_w",
        help="Translation rollout source passed to demo/render_only.py for world_raw camera overlays.",
    )
    parser.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-rgb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-joints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show-gt", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--use-first-image-background",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pass through to demo/render_only.py for camera overlays.",
    )
    parser.add_argument(
        "--draw-bbx-comparison",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--world-python",
        type=Path,
        default=None,
        help="Python executable for render_world_xyz_hand.py. Defaults to local genmo env if present.",
    )
    parser.add_argument(
        "--camera-python",
        type=Path,
        default=None,
        help="Python executable for demo/render_only.py. Defaults to the current Python.",
    )
    parser.add_argument("--dry-run", action="store_true", default=False)
    return parser.parse_args()


def is_render_case_dir(path: Path) -> bool:
    return (path / "sample.pt").is_file() and (path / "predict_output.pt").is_file()


def find_case_dirs(root: Path, cases: list[str] | None) -> list[Path]:
    all_cases = sorted(path for path in root.iterdir() if path.is_dir() and is_render_case_dir(path))
    if cases is None:
        return all_cases

    selected: list[Path] = []
    for case in cases:
        prefixes = [f"{case}__"]
        if case.isdigit():
            prefixes.append(f"{int(case):02d}__")
        matches = [
            path
            for path in all_cases
            if path.name == case or any(path.name.startswith(prefix) for prefix in prefixes)
        ]
        if not matches:
            raise FileNotFoundError(f"No renderable text case matched {case!r} under {root}")
        selected.extend(matches)

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in selected:
        if path in seen:
            continue
        deduped.append(path)
        seen.add(path)
    return deduped


def run_command(cmd: list[str], dry_run: bool) -> None:
    print("[render_text_sensitivity] " + " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)


def default_genmo_python() -> Path | None:
    candidate = (
        ROOT_DIR.parent
        / "miniconda3"
        / "envs"
        / "genmo"
        / "bin"
        / "python"
    )
    return candidate if candidate.is_file() else None


def resolve_python(path: Path | None, fallback: str) -> str:
    if path is not None:
        return str(path)
    return fallback


def main() -> None:
    args = parse_args()
    root = args.text_sensitivity_dir.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)

    case_dirs = find_case_dirs(root, args.cases)
    if not case_dirs:
        raise FileNotFoundError(f"No renderable text cases found under {root}")

    genmo_py = default_genmo_python()
    world_py = resolve_python(
        args.world_python,
        str(genmo_py) if genmo_py is not None else sys.executable,
    )
    camera_py = resolve_python(args.camera_python, sys.executable)

    for case_dir in case_dirs:
        if args.world:
            world_out_dir = args.world_out_dir / case_dir.name if args.exact_out_dir else args.world_out_dir
            cmd = [
                world_py,
                "script/render_world_xyz_hand.py",
                str(case_dir),
                "--out-dir",
                str(world_out_dir),
                "--video-name",
                f"{case_dir.name}_world_xyz_hand.mp4",
                "--fps",
                str(args.fps),
                "--max-frames",
                str(args.max_frames),
                "--space",
                args.world_space,
            ]
            if args.exact_out_dir:
                cmd.append("--exact-out-dir")
            if args.render_all:
                cmd.append("--render-all")
            run_command(cmd, args.dry_run)

        if args.camera:
            camera_out_dir = (
                args.camera_out_dir / case_dir.name
                if args.exact_out_dir
                else args.camera_out_dir / f"text_sensitivity__{root.name}__{case_dir.name}"
            )
            cmd = [
                camera_py,
                "demo/render_only.py",
                "--data-dir",
                str(case_dir),
                "--out-dir",
                str(camera_out_dir),
                "--fps",
                str(args.fps),
                "--render-device",
                args.render_device,
                "--camera-mode",
                args.camera_mode,
                "--geometry-source",
                args.camera_geometry_source,
            ]
            if args.camera_geometry_source == "world_raw":
                cmd.extend([
                    "--translation-rollout-source",
                    args.camera_translation_rollout_source,
                ])
            if args.exact_out_dir:
                cmd.append("--exact-out-dir")
            if args.render_all:
                cmd.append("--render-all")
            if args.overlay:
                cmd.append("--overlay")
            if not args.save_rgb:
                cmd.append("--no-save-rgb")
            if not args.save_joints:
                cmd.append("--no-save-joints")
            if args.show_gt is not None:
                cmd.append("--show-gt" if args.show_gt else "--no-show-gt")
            if args.use_first_image_background:
                cmd.append("--use-first-image-background")
            if args.draw_bbx_comparison:
                cmd.append("--draw-bbx-comparison")
            run_command(cmd, args.dry_run)


if __name__ == "__main__":
    main()
