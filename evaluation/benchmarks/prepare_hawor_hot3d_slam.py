#!/usr/bin/env python3
"""Prepare HaWoR's native HOT3D SLAM caches in a writable staging tree.

The released HOT3D export is read-only and contains no ``preprocess`` outputs.
This helper symlinks its immutable inputs into a workspace-owned directory and
runs the three released stages needed by HaWoR SLAM:

1. GT-frustum or shared-YOLO hand tracks;
2. HaWoR hand masks;
3. masked DROID-SLAM plus Metric3D scale estimation.

The public ``eval_hawor_hot3d.py --gen_hand_mask`` currently exits with an
empty-metric error *after* writing ``model_masks.npy``. We tolerate that known
post-write failure only when the expected mask file exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_HAWOR_ROOT = Path("/inspire/hdd/project/robot-dna/ky26130/HaWoR")
DEFAULT_VIDEO_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_testset_export"
)
DEFAULT_STAGE_ROOT = ROOT / "outputs/hawor_hot3d_native_slam"
DEFAULT_SHARED_YOLO_WEIGHTS = ROOT / "thirdparty/HaWoR/weights/external/detector.pt"
STATIC_ENTRIES = (
    "anno.pth",
    "ego_extrinsics.pkl",
    "extracted_images",
    "focal.txt",
    "head_pose.pkl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate released HaWoR SLAM caches for native HOT3D."
    )
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--stage-root", type=Path, default=DEFAULT_STAGE_ROOT)
    parser.add_argument("--python-bin", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--slam-python-bin",
        type=Path,
        help="Python environment containing HaWoR's compiled DROID/lietorch extensions.",
    )
    parser.add_argument(
        "--slam-library-dir",
        type=Path,
        action="append",
        default=[],
        help="Library directory prepended to LD_LIBRARY_PATH for the SLAM process.",
    )
    parser.add_argument(
        "--slam-python-path",
        type=Path,
        action="append",
        default=[],
        help="Source directory prepended to PYTHONPATH for the SLAM process.",
    )
    parser.add_argument(
        "--pycocotools-site-packages",
        type=Path,
        help=(
            "Optional site-packages directory appended only for the mask evaluator. "
            "This can supply pycocotools without replacing the selected environment's "
            "working PyTorch."
        ),
    )
    parser.add_argument("--video", action="append")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument(
        "--track-source",
        choices=("gt", "shared_yolo"),
        default="gt",
        help=(
            "Hand boxes used to generate HaWoR's SLAM masks. shared_yolo runs "
            "the frozen shared detector on every frame of the full recording."
        ),
    )
    parser.add_argument(
        "--shared-yolo-weights",
        type=Path,
        default=DEFAULT_SHARED_YOLO_WEIGHTS,
    )
    parser.add_argument("--shared-yolo-threshold", type=float, default=0.2)
    parser.add_argument(
        "--tracks-only",
        action="store_true",
        help=(
            "Stop after track generation, without HaWoR masks or SLAM."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def selected_videos(
    video_root: Path,
    requested: list[str] | None,
    max_videos: int | None,
) -> list[str]:
    available = sorted(path.parent.name for path in video_root.glob("*/anno.pth"))
    if requested is None:
        result = available
    else:
        missing = sorted(set(requested) - set(available))
        if missing:
            raise FileNotFoundError(f"Unknown HaWoR HOT3D videos: {missing}")
        result = list(dict.fromkeys(requested))
    if max_videos is not None:
        result = result[:max_videos]
    if not result:
        raise ValueError("No HOT3D videos selected")
    return result


def link_entry(source: Path, target: Path, dry_run: bool) -> None:
    if not source.exists():
        raise FileNotFoundError(source)
    if target.is_symlink():
        if target.resolve() != source.resolve():
            raise RuntimeError(f"Refusing to replace mismatched symlink: {target}")
        return
    if target.exists():
        raise RuntimeError(f"Refusing to replace existing staged entry: {target}")
    print(f"[hawor-slam-prepare] link {target} -> {source}", flush=True)
    if not dry_run:
        target.symlink_to(source, target_is_directory=source.is_dir())


def stage_video(
    source_root: Path,
    stage_root: Path,
    video: str,
    dry_run: bool,
) -> Path:
    source_dir = source_root / video
    stage_dir = stage_root / video
    if not dry_run:
        stage_dir.mkdir(parents=True, exist_ok=True)
    for name in STATIC_ENTRIES:
        link_entry(source_dir / name, stage_dir / name, dry_run)
    source_video = source_dir / f"{video}.mp4"
    if source_video.is_file():
        link_entry(source_video, stage_dir / source_video.name, dry_run)
    return stage_dir


def frame_count(video_dir: Path) -> int:
    return len(list((video_dir / "extracted_images").glob("*.jpg")))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shared_yolo_provenance(
    *, weights: Path, threshold: float, frame_total: int
) -> dict[str, object]:
    return {
        "schema": "hawor_hot3d_shared_yolo_tracks_v1",
        "track_source": "shared_yolo",
        "detector_weights": str(weights),
        "detector_sha256": sha256_file(weights),
        "threshold": float(threshold),
        "frame_total": int(frame_total),
        "hand_order": ["left", "right"],
        "class_mapping": {"0": "left", "1": "right"},
        "gt_visibility_gate": False,
    }


def make_hawor_tracks(arrays: dict[str, np.ndarray]) -> dict[int, list[dict]]:
    boxes = np.asarray(arrays["boxes_xyxy"], dtype=np.float32)
    scores = np.asarray(arrays["scores"], dtype=np.float32)
    detected = np.asarray(arrays["detection_mask"], dtype=bool)
    if boxes.ndim != 3 or boxes.shape[1:] != (2, 4):
        raise ValueError(f"Unexpected shared-YOLO box shape: {boxes.shape}")
    if scores.shape != boxes.shape[:2] or detected.shape != boxes.shape[:2]:
        raise ValueError(
            "Shared-YOLO score/mask shapes do not match boxes: "
            f"boxes={boxes.shape}, scores={scores.shape}, mask={detected.shape}"
        )

    tracks: dict[int, list[dict]] = {0: [], 1: []}
    for frame in range(boxes.shape[0]):
        for hand in (0, 1):
            is_detected = bool(detected[frame, hand])
            if is_detected:
                det_box = np.concatenate(
                    [boxes[frame, hand], scores[frame, hand, None]], axis=0
                )[None].astype(np.float32)
                handedness = np.asarray([hand], dtype=np.float32)
            else:
                det_box = np.zeros((1, 5), dtype=np.float32)
                handedness = np.zeros((1,), dtype=np.float32)
            tracks[hand].append(
                {
                    "frame": frame,
                    "det": is_detected,
                    "det_box": det_box,
                    "det_handedness": handedness,
                }
            )
    return tracks


def write_shared_yolo_tracks(
    *,
    stage_dir: Path,
    tracks_path: Path,
    provenance_path: Path,
    weights: Path,
    threshold: float,
    dry_run: bool,
) -> None:
    image_paths = sorted((stage_dir / "extracted_images").glob("*.jpg"))
    if not image_paths:
        image_paths = sorted((stage_dir / "extracted_images").glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(stage_dir / "extracted_images")
    expected = shared_yolo_provenance(
        weights=weights, threshold=threshold, frame_total=len(image_paths)
    )

    if tracks_path.is_file():
        if not provenance_path.is_file():
            raise RuntimeError(
                f"Refusing to reuse {tracks_path}: it has no shared-YOLO provenance. "
                "Use a separate --stage-root from the GT-track run."
            )
        current = json.loads(provenance_path.read_text(encoding="utf-8"))
        if any(current.get(key) != value for key, value in expected.items()):
            raise RuntimeError(
                f"Refusing to reuse stale shared-YOLO tracks at {tracks_path}; "
                "use a new --stage-root or remove that recording's generated cache."
            )
        print(f"[hawor-slam-prepare] reuse shared-YOLO {tracks_path}", flush=True)
        return

    print(
        f"[hawor-slam-prepare] shared-YOLO {len(image_paths)} full-video frames "
        f"at conf={threshold:g}",
        flush=True,
    )
    if dry_run:
        return
    from script.eval_metrics.shared_detector_frontend import run_detector
    from ultralytics import YOLO

    detector_model = YOLO(str(weights))
    try:
        arrays = run_detector(detector_model, image_paths, threshold)
    finally:
        del detector_model
        try:
            import torch

            torch.cuda.empty_cache()
        except (ImportError, RuntimeError):
            pass
    tracks = make_hawor_tracks(arrays)
    tracks_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(tracks_path, np.asarray(tracks, dtype=object))
    coverage = np.asarray(arrays["detection_mask"], dtype=bool).sum(axis=0)
    expected.update(
        {
            "detected_left_frames": int(coverage[0]),
            "detected_right_frames": int(coverage[1]),
        }
    )
    provenance_path.write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[hawor-slam-prepare] saved {tracks_path}: "
        f"left={int(coverage[0])}, right={int(coverage[1])}",
        flush=True,
    )


def expected_slam_paths(video_dir: Path, length: int) -> list[Path]:
    return [
        video_dir
        / "preprocess/SLAM"
        / f"hawor_slam_w_scale_{start}_{min(length, start + 1000)}.npz"
        for start in range(0, length, 1000)
    ]


def run(command: list[str], *, cwd: Path, dry_run: bool) -> None:
    print(f"[hawor-slam-prepare] {shlex.join(command)}", flush=True)
    if not dry_run:
        subprocess.run(command, cwd=cwd, check=True)


def python_script_command(
    *,
    python_bin: Path,
    script: str,
    args: list[str],
    extra_site_packages: Path | None,
) -> list[str]:
    """Run a script while appending one dependency path after the active env."""

    if extra_site_packages is None:
        return [str(python_bin), script, *args]
    bootstrap = (
        "import runpy,sys; "
        "sys.path.append(sys.argv.pop(1)); "
        "script=sys.argv.pop(1); sys.argv[0]=script; "
        "runpy.run_path(script,run_name='__main__')"
    )
    return [
        str(python_bin),
        "-c",
        bootstrap,
        str(extra_site_packages),
        script,
        *args,
    ]


def with_runtime_paths(
    command: list[str], library_dirs: list[Path], python_paths: list[Path]
) -> list[str]:
    if not library_dirs and not python_paths:
        return command
    environment: list[str] = []
    if library_dirs:
        entries = [str(path) for path in library_dirs]
        inherited = os.environ.get("LD_LIBRARY_PATH")
        if inherited:
            entries.append(inherited)
        environment.append(f"LD_LIBRARY_PATH={':'.join(entries)}")
    if python_paths:
        entries = [str(path) for path in python_paths]
        inherited = os.environ.get("PYTHONPATH")
        if inherited:
            entries.append(inherited)
        environment.append(f"PYTHONPATH={':'.join(entries)}")
    return ["env", *environment, *command]


def prepare_video(
    *,
    video: str,
    video_root: Path,
    stage_root: Path,
    hawor_root: Path,
    python_bin: Path,
    slam_python_bin: Path,
    slam_library_dirs: list[Path],
    slam_python_paths: list[Path],
    pycocotools_site_packages: Path | None,
    track_source: str,
    shared_yolo_weights: Path,
    shared_yolo_threshold: float,
    tracks_only: bool,
    dry_run: bool,
) -> list[Path]:
    stage_dir = stage_video(video_root, stage_root, video, dry_run)
    set_dir = stage_root / "_sets"
    set_path = set_dir / f"{video}.json"
    if not dry_run:
        set_dir.mkdir(parents=True, exist_ok=True)
        set_path.write_text(json.dumps([video]) + "\n", encoding="utf-8")
    set_relative = str(set_path.relative_to(stage_root))
    preprocess_dir = stage_dir / "preprocess"
    tracks_path = preprocess_dir / "preprocess_gtdet_tracks.npy"
    tracks_provenance_path = preprocess_dir / "preprocess_tracks_provenance.json"
    masks_path = preprocess_dir / "model_masks.npy"

    if track_source == "shared_yolo":
        write_shared_yolo_tracks(
            stage_dir=(video_root / video if dry_run else stage_dir),
            tracks_path=tracks_path,
            provenance_path=tracks_provenance_path,
            weights=shared_yolo_weights,
            threshold=shared_yolo_threshold,
            dry_run=dry_run,
        )
    else:
        if not tracks_path.is_file():
            run(
                [
                    str(python_bin),
                    "lib/datasets/hot3d_dataset_preprocess.py",
                    "--video_root",
                    str(stage_root),
                    "--set_file",
                    set_relative,
                    "--for_eval",
                ],
                cwd=hawor_root,
                dry_run=dry_run,
            )
        else:
            print(f"[hawor-slam-prepare] reuse {tracks_path}", flush=True)

    if tracks_only:
        if not dry_run and not tracks_path.is_file():
            raise FileNotFoundError(
                f"Track stage did not create expected output: {tracks_path}"
            )
        return [tracks_path]

    if not masks_path.is_file():
        mask_args = [
            "--video_root",
            str(stage_root),
            "--set_file",
            set_relative,
            "--checkpoint",
            str(hawor_root / "weights/hawor/checkpoints/hawor.ckpt"),
            "--eval_log_dir",
            str(stage_root / "_mask_logs" / video),
            "--gen_hand_mask",
        ]
        mask_script = "scripts/scripts_eval/eval_hawor_hot3d.py"
        if track_source == "shared_yolo":
            official_script = hawor_root / mask_script
            mask_script = str(
                ROOT / "script/eval_metrics/run_hawor_hot3d_predicted_tracks.py"
            )
            mask_args = [str(official_script), *mask_args, "--predicted_tracks"]
        mask_command = python_script_command(
            python_bin=python_bin,
            script=mask_script,
            args=mask_args,
            extra_site_packages=pycocotools_site_packages,
        )
        print(f"[hawor-slam-prepare] {shlex.join(mask_command)}", flush=True)
        if not dry_run:
            completed = subprocess.run(mask_command, cwd=hawor_root, check=False)
            if not masks_path.is_file():
                raise subprocess.CalledProcessError(
                    completed.returncode, mask_command
                )
            if completed.returncode != 0:
                print(
                    "[hawor-slam-prepare] accepted released evaluator's "
                    "post-write empty-metric failure",
                    flush=True,
                )
    else:
        print(f"[hawor-slam-prepare] reuse {masks_path}", flush=True)

    length = frame_count(stage_dir) if not dry_run else frame_count(video_root / video)
    slam_paths = expected_slam_paths(stage_dir, length)
    if not all(path.is_file() for path in slam_paths):
        run(
            with_runtime_paths(
                [
                    str(slam_python_bin),
                    "scripts/scripts_eval/test_mdslam_hot3d.py",
                    "--video_root",
                    str(stage_root),
                    "--set_file",
                    set_relative,
                ],
                slam_library_dirs,
                slam_python_paths,
            ),
            cwd=hawor_root,
            dry_run=dry_run,
        )
    else:
        print(f"[hawor-slam-prepare] reuse SLAM for {video}", flush=True)
    if not dry_run:
        missing = [path for path in slam_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"SLAM stage did not create: {missing}")
    return slam_paths


def main() -> None:
    args = parse_args()
    args.hawor_root = args.hawor_root.expanduser().resolve()
    args.video_root = args.video_root.expanduser().resolve()
    args.stage_root = args.stage_root.expanduser().resolve()
    args.python_bin = args.python_bin.expanduser().resolve()
    args.slam_python_bin = (
        args.slam_python_bin.expanduser().resolve()
        if args.slam_python_bin is not None
        else args.python_bin
    )
    args.slam_library_dir = [
        path.expanduser().resolve() for path in args.slam_library_dir
    ]
    args.slam_python_path = [
        path.expanduser().resolve() for path in args.slam_python_path
    ]
    args.shared_yolo_weights = args.shared_yolo_weights.expanduser().resolve()
    if args.pycocotools_site_packages is not None:
        args.pycocotools_site_packages = (
            args.pycocotools_site_packages.expanduser().resolve()
        )
    for path in (args.hawor_root, args.video_root):
        if not path.is_dir():
            raise FileNotFoundError(path)
    if not args.python_bin.is_file():
        raise FileNotFoundError(args.python_bin)
    if not args.slam_python_bin.is_file():
        raise FileNotFoundError(args.slam_python_bin)
    for path in args.slam_library_dir:
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in args.slam_python_path:
        if not path.is_dir():
            raise FileNotFoundError(path)
    if args.track_source == "shared_yolo":
        if not args.shared_yolo_weights.is_file():
            raise FileNotFoundError(args.shared_yolo_weights)
        if not 0.0 <= args.shared_yolo_threshold <= 1.0:
            raise ValueError("--shared-yolo-threshold must be in [0, 1]")
    if (
        args.pycocotools_site_packages is not None
        and not (args.pycocotools_site_packages / "pycocotools").is_dir()
    ):
        raise FileNotFoundError(
            args.pycocotools_site_packages / "pycocotools"
        )
    videos = selected_videos(args.video_root, args.video, args.max_videos)
    all_paths: list[Path] = []
    for index, video in enumerate(videos, start=1):
        print(
            f"[hawor-slam-prepare] video {index}/{len(videos)} {video}",
            flush=True,
        )
        all_paths.extend(
            prepare_video(
                video=video,
                video_root=args.video_root,
                stage_root=args.stage_root,
                hawor_root=args.hawor_root,
                python_bin=args.python_bin,
                slam_python_bin=args.slam_python_bin,
                slam_library_dirs=args.slam_library_dir,
                slam_python_paths=args.slam_python_path,
                pycocotools_site_packages=args.pycocotools_site_packages,
                track_source=args.track_source,
                shared_yolo_weights=args.shared_yolo_weights,
                shared_yolo_threshold=args.shared_yolo_threshold,
                tracks_only=args.tracks_only,
                dry_run=args.dry_run,
            )
        )
    print(
        f"[hawor-slam-prepare] ready {len(all_paths)} chunks under "
        f"{args.stage_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
