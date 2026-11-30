from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]


def default_genmo_python() -> Path:
    candidates = [
        Path("/root/miniconda3/envs/genmo/bin/python"),
        ROOT_DIR.parent / "miniconda3" / "envs" / "genmo" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return Path(sys.executable)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Re-run existing eval sequences in reconstruction mode with the kp2d "
            "condition disabled, then render incam overlays."
        ),
    )
    parser.add_argument(
        "eval_paths",
        nargs="+",
        type=Path,
        help="Existing eval run/sequence directories or manifest.json files.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=ROOT_DIR / "eval_no_kp2d_out",
    )
    parser.add_argument(
        "--ckpt-path",
        type=Path,
        default=None,
        help="Override ckpt_path from every source manifest.",
    )
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        help="Override experiment config from every source manifest.",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--render-device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--python", type=Path, default=default_genmo_python())
    parser.add_argument("--render-python", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--use-first-image-background",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run cases whose no-kp2d manifest already has status=ok.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def find_manifests(paths: list[Path]) -> list[Path]:
    manifests: set[Path] = set()
    for raw_path in paths:
        path = raw_path.expanduser().resolve()
        if path.is_file():
            if path.name != "manifest.json":
                raise ValueError(f"Expected manifest.json, got: {path}")
            manifests.add(path)
            continue
        if not path.is_dir():
            raise FileNotFoundError(path)
        direct_manifest = path / "manifest.json"
        if direct_manifest.is_file():
            manifests.add(direct_manifest)
        else:
            manifests.update(path.rglob("manifest.json"))
    if not manifests:
        raise FileNotFoundError("No manifest.json files found in the supplied eval paths.")
    return sorted(manifests)


def case_output_dir(
    out_root: Path,
    manifest_path: Path,
    source: dict[str, Any],
    h5_path: Path,
) -> Path:
    seq_name = manifest_path.parent.name
    run_name = manifest_path.parent.parent.name
    dataset = str(source.get("dataset", "")).strip()
    split = str(source.get("split", "")).strip()
    if not dataset and h5_path.parent.parent != h5_path.parent:
        dataset = h5_path.parent.parent.name
    if not split:
        split = h5_path.parent.name
    dataset = dataset or "unknown_dataset"
    split = split or "unknown_split"
    return out_root / dataset / split / run_name / seq_name


def command_text(cmd: list[str]) -> str:
    return shlex.join(cmd)


def run_command(cmd: list[str], log_path: Path, dry_run: bool) -> None:
    print(command_text(cmd), flush=True)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        subprocess.run(
            cmd,
            cwd=ROOT_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=True,
        )


def write_result_manifest(path: Path, payload: dict[str, Any], dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    manifests = find_manifests(args.eval_paths)
    render_python = args.render_python or args.python
    failures: list[tuple[Path, str]] = []
    completed = 0
    skipped = 0

    print(f"Found {len(manifests)} eval sequence manifests.", flush=True)
    for index, source_manifest_path in enumerate(manifests, start=1):
        source = load_json(source_manifest_path)
        h5_path = Path(str(source.get("h5_path", ""))).expanduser()
        ckpt_path = args.ckpt_path or Path(str(source.get("ckpt_path", ""))).expanduser()
        exp = args.exp or str(source.get("exp", "")).strip() or None
        config_name = str(source.get("config_name", "config")).strip() or "config"
        case_dir = case_output_dir(
            args.out_root,
            source_manifest_path,
            source,
            h5_path,
        )
        prediction_dir = case_dir / "demo_reconstruction_no_kp2d"
        render_dir = case_dir / "render_incam_no_kp2d"
        result_manifest_path = case_dir / "manifest.json"

        if result_manifest_path.is_file() and not args.overwrite:
            existing = load_json(result_manifest_path)
            if existing.get("status") == "ok":
                print(f"[{index}/{len(manifests)}] skip {case_dir}", flush=True)
                skipped += 1
                continue

        result = {
            "status": "running",
            "failed_step": None,
            "source_manifest": str(source_manifest_path),
            "h5_path": str(h5_path),
            "ckpt_path": str(ckpt_path),
            "config_name": config_name,
            "exp": exp,
            "mode": "reconstruction",
            "disable_kp2d": True,
            "prediction_dir": str(prediction_dir),
            "render_dir": str(render_dir) if args.render else None,
        }
        write_result_manifest(result_manifest_path, result, args.dry_run)
        print(f"[{index}/{len(manifests)}] {case_dir}", flush=True)

        try:
            if not h5_path.is_file():
                raise FileNotFoundError(f"H5 file not found: {h5_path}")
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            inference_cmd = [
                str(args.python),
                "script/demo.py",
                "--h5-path",
                str(h5_path),
                "--ckpt-path",
                str(ckpt_path),
                "--out-dir",
                str(prediction_dir),
                "--exact-out-dir",
                "--mode",
                "reconstruction",
                "--disable-kp2d",
                "--device",
                args.device,
                "--config-name",
                config_name,
            ]
            if exp:
                inference_cmd.extend(["--exp", exp])
            run_command(
                inference_cmd,
                case_dir / "logs" / "reconstruction_no_kp2d.log",
                args.dry_run,
            )

            if args.render:
                render_cmd = [
                    str(render_python),
                    "demo/render_only.py",
                    "--data-dir",
                    str(prediction_dir),
                    "--out-dir",
                    str(render_dir),
                    "--exact-out-dir",
                    "--render-all",
                    "--overlay",
                    "--no-save-rgb",
                    "--no-save-joints",
                    "--camera-mode",
                    "dataset",
                    "--fps",
                    str(args.fps),
                    "--render-device",
                    args.render_device,
                ]
                if args.use_first_image_background:
                    render_cmd.append("--use-first-image-background")
                run_command(
                    render_cmd,
                    case_dir / "logs" / "render_incam_no_kp2d.log",
                    args.dry_run,
                )

            result["status"] = "ok"
            completed += 1
        except Exception as exc:
            result["status"] = "failed"
            result["failed_step"] = (
                "render_incam_no_kp2d"
                if args.render and (prediction_dir / "predict_output.pt").is_file()
                else "reconstruction_no_kp2d"
            )
            result["error"] = str(exc)
            failures.append((source_manifest_path, str(exc)))
            print(f"FAILED: {exc}", file=sys.stderr, flush=True)
        finally:
            write_result_manifest(result_manifest_path, result, args.dry_run)

    print(
        f"Done: completed={completed}, skipped={skipped}, failed={len(failures)}",
        flush=True,
    )
    if failures:
        for manifest_path, error in failures:
            print(f"  {manifest_path}: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
