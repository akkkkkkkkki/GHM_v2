from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-render AA/AB/BA/BB outputs from analyze_scene_text_cross.py.",
    )
    parser.add_argument(
        "cross_dir",
        type=Path,
        help="Cross-test directory containing AA/AB/BA/BB subdirectories.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["AA", "AB", "BA", "BB"],
        help="Case subdirectories to render.",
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
    parser.add_argument("--render-device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--camera-mode", choices=["dataset", "fixed"], default="dataset")
    parser.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=True)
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


def require_case_dir(cross_dir: Path, case: str) -> Path:
    case_dir = cross_dir / case
    sample_path = case_dir / "sample.pt"
    prediction_path = case_dir / "predict_output.pt"
    if not sample_path.is_file() or not prediction_path.is_file():
        raise FileNotFoundError(
            f"Missing sample.pt or predict_output.pt for case {case}: {case_dir}"
        )
    return case_dir


def run_command(cmd: list[str], dry_run: bool) -> None:
    print("[render_cross] " + " ".join(cmd), flush=True)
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
    cross_dir = args.cross_dir.resolve()
    if not cross_dir.is_dir():
        raise NotADirectoryError(cross_dir)

    genmo_py = default_genmo_python()
    world_py = resolve_python(args.world_python, str(genmo_py) if genmo_py is not None else sys.executable)
    camera_py = resolve_python(args.camera_python, sys.executable)
    for case in args.cases:
        case_dir = require_case_dir(cross_dir, case)

        if args.world:
            cmd = [
                world_py,
                "script/render_world_xyz_hand.py",
                str(case_dir),
                "--out-dir",
                str(args.world_out_dir),
                "--video-name",
                f"{case}_world_xyz_hand.mp4",
                "--fps",
                str(args.fps),
                "--max-frames",
                str(args.max_frames),
                "--space",
                args.world_space,
            ]
            if args.render_all:
                cmd.append("--render-all")
            run_command(cmd, args.dry_run)

        if args.camera:
            cmd = [
                camera_py,
                "demo/render_only.py",
                "--data-dir",
                str(case_dir),
                "--out-dir",
                str(args.camera_out_dir / f"cross__{cross_dir.name}__{case}"),
                "--fps",
                str(args.fps),
                "--render-device",
                args.render_device,
                "--camera-mode",
                args.camera_mode,
            ]
            if args.render_all:
                cmd.append("--render-all")
            if args.overlay:
                cmd.append("--overlay")
            run_command(cmd, args.dry_run)


if __name__ == "__main__":
    main()
