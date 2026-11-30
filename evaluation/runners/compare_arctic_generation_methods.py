#!/usr/bin/env python3
"""Compare GenHand and LatentAct generation on identical ARCTIC test samples.

The script keeps each method's native inference protocol:

* GenHand uses the existing ``generation``/``generation_wrist`` evaluation path.
* LatentAct uses its released image + text + 3D-contact demo path.  The contact
  pixel is recovered automatically from the normalized coordinate stored in the
  ARCTIC H5 prompt and lifted through the aligned ``xyzmap``; no manual clicking
  is required.

LatentAct's ``no hands`` setting removes visible hands from the RGB input, and
its ``no contact map`` ablation removes the mesh-contact prediction loss.  They
do not remove the 3D contact-point input expected by the released indexer.

Side-by-side videos are aligned by normalized motion progress, because the two
methods natively predict different sequence lengths and frame rates.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = Path("/inspire/hdd/global_user/ky26130/outputs/runs")
DEFAULT_PACKAGES_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego"
)
DEFAULT_VISUAL_SIDECAR_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/hamer_yolo_h5"
)
DEFAULT_GTAUG_VISUAL_SIDECAR_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/hamer_gtaug_h5"
)
DEFAULT_LATENTACT_ROOT = Path("/inspire/hdd/project/robot-dna/ky26130/latentact")
DEFAULT_OUT_BASE = ROOT_DIR / "eval_out_arctic_genhand_vs_latentact"
COORD_PATTERN = re.compile(
    r"<\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*>"
)
SEQ_PATTERN = re.compile(r"^seq_(.+)\.h5$")


@dataclasses.dataclass(frozen=True)
class ComparisonSample:
    sequence_id: str
    h5_path: Path
    visual_sidecar: Path | None
    genhand_text: str
    genhand_text_coord_state: str
    latentact_text: str
    contact_ratio: tuple[float, float]
    contact_pixel: tuple[int, int]
    xyzmap_pixel: tuple[int, int]
    contact_point_3d: tuple[float, float, float]
    length: int

    def to_json(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        payload["h5_path"] = str(self.h5_path)
        payload["visual_sidecar"] = (
            str(self.visual_sidecar) if self.visual_sidecar is not None else None
        )
        return payload


def natural_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", value)
    )


def sanitize_component(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return result or "run"


def decode_h5_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "item"):
        value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8")
    return str(value)


def strip_coordinate_tags(text: str) -> str:
    return re.sub(r"\s+", " ", COORD_PATTERN.sub("", text)).strip()


def _h5_text_array(handle: Any, name: str) -> list[str]:
    if name not in handle:
        return []
    return [decode_h5_text(value) for value in handle[name][:]]


def _latentact_text(handle: Any) -> str:
    options = _h5_text_array(handle, "text_options")
    states = _h5_text_array(handle, "text_option_coord_state")
    if len(states) == len(options):
        for option, state in zip(options, states):
            if state == "without_coord" and option.strip():
                return option.strip()
    if options:
        text = strip_coordinate_tags(options[0])
        if text:
            return text
    return strip_coordinate_tags(decode_h5_text(handle.attrs.get("caption", "")))


def _genhand_text(handle: Any) -> tuple[str, str]:
    """Mirror test/val loading: GenHand deterministically uses text option 0."""
    options = _h5_text_array(handle, "text_options")
    states = _h5_text_array(handle, "text_option_coord_state")
    if options:
        state = states[0] if states else "unknown"
        return options[0].strip(), state
    text = decode_h5_text(handle.attrs.get("caption", "")).strip()
    state = "with_coord" if COORD_PATTERN.search(text) else "without_coord"
    return text, state


def _contact_ratio(handle: Any) -> tuple[float, float]:
    import numpy as np

    if "object_coord_ratio" in handle:
        ratio = np.asarray(handle["object_coord_ratio"], dtype=np.float32).reshape(-1)
        if ratio.size == 2 and bool(np.isfinite(ratio).all()):
            result = (float(ratio[0]), float(ratio[1]))
            if all(0.0 <= value <= 1.0 for value in result):
                return result

    texts = [decode_h5_text(handle.attrs.get("caption", ""))]
    texts.extend(_h5_text_array(handle, "text_options"))
    for text in texts:
        match = COORD_PATTERN.search(text)
        if match is None:
            continue
        result = (float(match.group(1)), float(match.group(2)))
        if all(0.0 <= value <= 1.0 for value in result):
            return result
    raise ValueError("H5 has no normalized <x,y> contact coordinate")


def read_latentact_condition(
    h5_path: Path,
    visual_sidecar: Path | None,
) -> ComparisonSample:
    import h5py
    import numpy as np

    match = SEQ_PATTERN.match(h5_path.name)
    if match is None:
        raise ValueError(f"Expected seq_*.h5, got: {h5_path}")

    with h5py.File(h5_path, "r") as handle:
        missing = [
            name
            for name in ("first_img", "xyzmap", "K_fullimg")
            if name not in handle
        ]
        if missing:
            raise KeyError(f"{h5_path} is missing LatentAct inputs: {missing}")

        image_height, image_width = handle["first_img"].shape[:2]
        map_height, map_width = handle["xyzmap"].shape[:2]
        ratio_x, ratio_y = _contact_ratio(handle)
        contact_x = min(max(int(round(ratio_x * image_width)), 0), image_width - 1)
        contact_y = min(max(int(round(ratio_y * image_height)), 0), image_height - 1)
        map_x = min(
            max(int(round(contact_x * map_width / image_width)), 0),
            map_width - 1,
        )
        map_y = min(
            max(int(round(contact_y * map_height / image_height)), 0),
            map_height - 1,
        )
        point = np.asarray(handle["xyzmap"][map_y, map_x], dtype=np.float32)
        if point.shape != (3,) or not bool(np.isfinite(point).all()) or point[2] <= 0:
            raise ValueError(
                f"Invalid ARCTIC xyzmap contact for {h5_path}: "
                f"pixel=({map_x},{map_y}), point={point.tolist()}"
            )
        text = _latentact_text(handle)
        if not text:
            raise ValueError(f"No usable action text in {h5_path}")
        genhand_text, genhand_text_coord_state = _genhand_text(handle)
        if not genhand_text:
            raise ValueError(f"No usable GenHand action text in {h5_path}")
        length = int(handle.attrs.get("length", 0))
        if length <= 0:
            for key in ("T_w2c", "f_imgseq", "bbx_xys"):
                if key in handle:
                    length = int(handle[key].shape[0])
                    break
        if length <= 0:
            raise ValueError(f"Cannot determine sequence length for {h5_path}")

    return ComparisonSample(
        sequence_id=match.group(1),
        h5_path=h5_path.resolve(),
        visual_sidecar=(
            visual_sidecar.resolve() if visual_sidecar is not None else None
        ),
        genhand_text=genhand_text,
        genhand_text_coord_state=genhand_text_coord_state,
        latentact_text=text,
        contact_ratio=(ratio_x, ratio_y),
        contact_pixel=(contact_x, contact_y),
        xyzmap_pixel=(map_x, map_y),
        contact_point_3d=tuple(float(value) for value in point),
        length=length,
    )


def index_visual_sidecars(root: Path) -> dict[str, Path]:
    import h5py

    split_root = root / "arctic" / "test"
    if not split_root.is_dir():
        raise FileNotFoundError(f"ARCTIC test visual sidecars not found: {split_root}")
    index: dict[str, Path] = {}
    for path in sorted(split_root.glob("*.h5")):
        aliases = [path.stem]
        with h5py.File(path, "r") as handle:
            if "source_h5" in handle.attrs:
                aliases.append(Path(decode_h5_text(handle.attrs["source_h5"])).stem)
            if "cache_key" in handle.attrs:
                aliases.append(decode_h5_text(handle.attrs["cache_key"]))
        for alias in aliases:
            existing = index.get(alias)
            if existing is not None and existing.resolve() != path.resolve():
                raise RuntimeError(
                    f"Duplicate visual sidecar alias {alias!r}: {existing} and {path}"
                )
            index[alias] = path
    if not index:
        raise FileNotFoundError(f"No H5 sidecars under {split_root}")
    return index


def select_samples(
    packages_root: Path,
    visual_sidecar_root: Path | None,
    count: int,
    seed: int,
) -> tuple[list[ComparisonSample], dict[str, Any]]:
    split_root = packages_root / "arctic" / "test"
    if not split_root.is_dir():
        raise FileNotFoundError(f"ARCTIC test packages not found: {split_root}")
    candidates = sorted(
        split_root.glob("seq_*.h5"),
        key=lambda path: natural_key(path.stem),
    )
    if not candidates:
        raise FileNotFoundError(f"No seq_*.h5 packages under {split_root}")

    sidecars = (
        index_visual_sidecars(visual_sidecar_root)
        if visual_sidecar_root is not None
        else {}
    )
    eligible: list[ComparisonSample] = []
    rejected: list[dict[str, str]] = []
    for path in candidates:
        sidecar = sidecars.get(path.stem) if visual_sidecar_root is not None else None
        if visual_sidecar_root is not None and sidecar is None:
            rejected.append({"path": str(path), "reason": "missing visual sidecar"})
            continue
        try:
            eligible.append(read_latentact_condition(path, sidecar))
        except (KeyError, TypeError, ValueError) as error:
            rejected.append({"path": str(path), "reason": str(error)})

    if not eligible:
        raise RuntimeError(
            "No ARCTIC test packages satisfy both GenHand and LatentAct inputs"
        )
    rng = random.Random(f"{seed}:arctic:test")
    selected = rng.sample(eligible, min(count, len(eligible)))
    selected.sort(key=lambda sample: natural_key(sample.sequence_id))
    manifest = {
        "kind": "arctic_generation_method_comparison_selection",
        "dataset": "arctic",
        "split": "test",
        "seed": seed,
        "requested": count,
        "package_available": len(candidates),
        "eligible": len(eligible),
        "selected_count": len(selected),
        "packages_root": str(packages_root.resolve()),
        "visual_sidecar_root": (
            str(visual_sidecar_root.resolve())
            if visual_sidecar_root is not None
            else None
        ),
        "samples": [sample.to_json() for sample in selected],
        "rejected": rejected,
    }
    return selected, manifest


def parse_latentact_options(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line or line.startswith("-"):
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        if key:
            values[key] = value.strip()
    return values


def validate_latentact_checkpoint(
    checkpoint_dir: Path,
    *,
    require_dataset_match: bool,
    samples: list[ComparisonSample] | None = None,
) -> dict[str, Any]:
    required = ("indexer.tar", "interpred.tar", "opt.txt", "ranges.pkl")
    missing = [name for name in required if not (checkpoint_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"LatentAct checkpoint directory {checkpoint_dir} is missing: {missing}"
        )
    options = parse_latentact_options(checkpoint_dir / "opt.txt")
    dataset_name = options.get("dataset_name")
    mismatch = dataset_name not in {"arctic", "arctic_motion"}
    if mismatch and require_dataset_match:
        raise ValueError(
            f"LatentAct checkpoint is dataset_name={dataset_name!r}, not ARCTIC: "
            f"{checkpoint_dir}. Pass an ARCTIC-trained checkpoint or omit "
            "--require-latentact-dataset-match for a cross-dataset qualitative demo."
        )
    metadata = {
        "checkpoint_dir": str(checkpoint_dir.resolve()),
        "dataset_name": dataset_name,
        "window_size": int(options.get("window_size", "0") or 0),
        "contact_grid": options.get("contact_grid"),
        "contact_map": options.get("contact_map"),
        "dataset_mismatch": mismatch,
        "native_conditioning": "image+text+3D_contact",
    }
    if samples is not None:
        metadata["contact_range"] = latentact_contact_range_summary(
            checkpoint_dir / "ranges.pkl",
            samples,
        )
    return metadata


def latentact_contact_range_summary(
    ranges_path: Path,
    samples: list[ComparisonSample],
) -> dict[str, Any]:
    import pickle

    import numpy as np

    with ranges_path.open("rb") as handle:
        ranges = pickle.load(handle)
    try:
        near = np.asarray(
            [ranges["x_range"][0], ranges["y_range"][0], ranges["z_range"][0]],
            dtype=np.float32,
        )
        far = np.asarray(
            [ranges["x_range"][1], ranges["y_range"][1], ranges["z_range"][1]],
            dtype=np.float32,
        )
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"Invalid LatentAct ranges file: {ranges_path}") from error
    if not bool(np.isfinite(near).all() and np.isfinite(far).all()) or bool(
        np.any(far <= near)
    ):
        raise ValueError(f"Invalid LatentAct contact ranges: near={near}, far={far}")

    outside: list[dict[str, Any]] = []
    axis_names = ("x", "y", "z")
    for sample in samples:
        point = np.asarray(sample.contact_point_3d, dtype=np.float32)
        mask = (point < near) | (point > far)
        if bool(mask.any()):
            outside.append(
                {
                    "sequence_id": sample.sequence_id,
                    "contact_point_3d": point.tolist(),
                    "outside_axes": [
                        axis for axis, is_outside in zip(axis_names, mask) if is_outside
                    ],
                }
            )
    return {
        "near": near.tolist(),
        "far": far.tolist(),
        "selected_count": len(samples),
        "outside_count": len(outside),
        "outside": outside,
        "outside_behavior": "LatentAct clips the contact heatmap to the grid boundary",
    }


def quote_command(command: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(item)) for item in command)


def genhand_command(args: argparse.Namespace, samples: list[ComparisonSample]) -> list[str]:
    command = [
        "bash",
        str(ROOT_DIR / "eval_oi2clip.sh"),
        "--run",
        args.run_name,
        "--dataset",
        "arctic",
        "--data-root",
        str(args.packages_root / "arctic"),
        "--no-train",
        "--no-val",
        "--test",
        ",".join(sample.sequence_id for sample in samples),
        "--runs-root",
        str(args.runs_root),
        "--out-root",
        str(args.out_root / "genhand"),
        "--parallel",
        str(args.parallel),
        "--gpus",
        args.gpus,
    ]
    if args.epoch is not None:
        command.extend(("--epochs", str(args.epoch)))
    else:
        command.extend(("--checkpoints", args.checkpoint))
    command.append(
        "--use-first-image-background"
        if args.first_frame_background
        else "--no-first-image-background"
    )
    return command


def latentact_command(
    args: argparse.Namespace,
    sample: ComparisonSample,
) -> list[str]:
    renderer = "none" if args.metrics_only else "matplotlib"
    command = shlex.split(args.latentact_python)
    command.extend(
        (
            str(args.latentact_root / "demo_headless.py"),
            "--h5",
            str(sample.h5_path),
            "--h5-frame",
            "0",
            "--text",
            sample.latentact_text,
            "--contact-x",
            str(sample.contact_pixel[0]),
            "--contact-y",
            str(sample.contact_pixel[1]),
            "--checkpoint-dir",
            str(args.latentact_checkpoint_dir),
            "--output-dir",
            str(args.out_root / "latentact"),
            "--name",
            f"seq_{sample.sequence_id}",
            "--geometry-source",
            "h5",
            "--renderer",
            renderer,
            "--fps",
            str(args.latentact_fps),
            "--seed",
            str(args.latentact_seed),
            "--mano-path",
            str(args.latentact_mano_path),
        )
    )
    if args.latentact_stochastic:
        command.append("--stochastic")
    if args.metrics_only:
        command.append("--skip-render")
    return command


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_genhand(args: argparse.Namespace, samples: list[ComparisonSample]) -> list[str]:
    command = genhand_command(args, samples)
    env = os.environ.copy()
    visual_sidecar_root = (
        str(args.visual_sidecar_root) if args.visual_sidecar_root is not None else ""
    )
    env.update(
        {
            "EVALUATE_TASKS": args.genhand_task,
            "EVAL_INFERENCE_SEED": str(args.genhand_seed),
            "EVAL_SKIP_RENDER": "1" if args.metrics_only else "0",
            "EVAL_RENDER_SCALE": str(args.render_scale),
            "EVAL_RENDER_SHOW_GT": "0",
            "VISUAL_SIDECAR_ROOT": visual_sidecar_root,
        }
    )
    print(
        "[GenHand] "
        f"EVALUATE_TASKS={shlex.quote(args.genhand_task)} "
        f"EVAL_RENDER_SCALE={shlex.quote(str(args.render_scale))} "
        f"VISUAL_SIDECAR_ROOT={shlex.quote(visual_sidecar_root)} "
        f"{quote_command(command)}",
        flush=True,
    )
    if not args.dry_run and not args.skip_genhand:
        subprocess.run(command, cwd=ROOT_DIR, env=env, check=True)
    return command


def _latentact_output_video(
    args: argparse.Namespace,
    sample: ComparisonSample,
) -> Path | None:
    metadata_path = args.out_root / "latentact" / f"seq_{sample.sequence_id}" / "metadata.json"
    if not metadata_path.is_file():
        return None
    metadata = _read_json(metadata_path)
    outputs = metadata.get("outputs", {})
    if not isinstance(outputs, dict):
        return None
    value = outputs.get(args.latentact_video_key)
    if value is None:
        return None
    path = Path(str(value))
    return path if path.is_file() else None


def run_latentact(
    args: argparse.Namespace,
    samples: list[ComparisonSample],
) -> list[list[str]]:
    commands = [latentact_command(args, sample) for sample in samples]
    gpu_ids = [value.strip() for value in args.gpus.replace(" ", ",").split(",") if value.strip()]
    if not gpu_ids:
        raise ValueError("--gpus selected no devices")
    for sample, command in zip(samples, commands):
        print(
            f"[LatentAct seq_{sample.sequence_id}] contact="
            f"{sample.contact_pixel}, text={sample.latentact_text!r}\n  "
            f"{quote_command(command)}",
            flush=True,
        )
    if args.dry_run or args.skip_latentact:
        return commands

    logs_root = args.out_root / "logs" / "latentact"
    logs_root.mkdir(parents=True, exist_ok=True)

    def run_one(index: int) -> tuple[str, str]:
        sample = samples[index]
        if args.resume and _latentact_output_video(args, sample) is not None:
            return sample.sequence_id, "reused"
        gpu_id = gpu_ids[index % len(gpu_ids)]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        try:
            import certifi
        except ImportError:
            pass
        else:
            ca_bundle = certifi.where()
            env.setdefault("SSL_CERT_FILE", ca_bundle)
            env.setdefault("REQUESTS_CA_BUNDLE", ca_bundle)
        log_path = logs_root / f"seq_{sample.sequence_id}.log"
        with log_path.open("w", encoding="utf-8") as log_file:
            result = subprocess.run(
                commands[index],
                cwd=args.latentact_root,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"LatentAct seq_{sample.sequence_id} failed on GPU {gpu_id}; "
                f"see {log_path}"
            )
        return sample.sequence_id, f"gpu={gpu_id}"

    failures: list[str] = []
    max_workers = min(args.parallel, len(samples))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_one, index) for index in range(len(samples))]
        for future in concurrent.futures.as_completed(futures):
            try:
                sequence_id, status = future.result()
                print(f"[LatentAct seq_{sequence_id}] completed ({status})", flush=True)
            except Exception as error:  # preserve all per-sequence logs before failing
                failures.append(str(error))
    if failures:
        raise RuntimeError("LatentAct jobs failed:\n  " + "\n  ".join(failures))
    return commands


def find_genhand_video(
    args: argparse.Namespace,
    sample: ComparisonSample,
) -> Path:
    search_root = args.out_root / "genhand" / "arctic" / "test"
    matches: list[Path] = []
    for manifest_path in search_root.rglob("manifest.json"):
        payload = _read_json(manifest_path)
        if payload.get("status") != "ok":
            continue
        if Path(str(payload.get("h5_path", ""))).resolve() != sample.h5_path:
            continue
        videos = payload.get("videos", {})
        if not isinstance(videos, dict) or args.genhand_task not in videos:
            continue
        video = Path(str(videos[args.genhand_task]))
        if video.is_file():
            matches.append(video.resolve())
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one GenHand {args.genhand_task} video for {sample.h5_path}, "
            f"found {len(matches)} under {search_root}: {matches}"
        )
    return matches[0]


def _video_timing(path: Path) -> tuple[int, float]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if frame_count <= 0:
        raise RuntimeError(f"Video reports no frames: {path}")
    if fps <= 0:
        raise RuntimeError(f"Video reports invalid FPS {fps}: {path}")
    return frame_count, fps


def _frames_at_indices(path: Path, targets: Iterable[int]) -> Iterator[Any]:
    import cv2

    frame_count, _ = _video_timing(path)
    target_list = [min(max(int(target), 0), frame_count - 1) for target in targets]
    if any(left > right for left, right in zip(target_list, target_list[1:])):
        raise ValueError("Video frame targets must be non-decreasing")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    current_index = -1
    current_frame = None
    try:
        for target in target_list:
            while current_index < target:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"Video ended at frame {current_index}, expected {target}: {path}"
                    )
                current_index += 1
                current_frame = frame
            if current_frame is None:
                raise RuntimeError(f"Could not decode first frame: {path}")
            yield current_frame.copy()
    finally:
        capture.release()


def _resampled_frames(path: Path, target_count: int) -> Iterator[Any]:
    import numpy as np

    frame_count, _ = _video_timing(path)
    targets = np.rint(np.linspace(0, frame_count - 1, target_count)).astype(int)
    yield from _frames_at_indices(path, targets.tolist())


def _native_timeline_frames(
    path: Path,
    target_count: int,
    output_fps: int,
) -> Iterator[Any]:
    import numpy as np

    frame_count, source_fps = _video_timing(path)
    targets = np.rint(
        np.arange(target_count, dtype=np.float64) * source_fps / float(output_fps)
    ).astype(int)
    targets = np.clip(targets, 0, frame_count - 1)
    yield from _frames_at_indices(path, targets.tolist())


def _encode_h264(staging_path: Path, output_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg was not found; run through compare_arctic_generation_methods.sh "
            "or activate the genmo environment"
        )
    encoded_path = output_path.with_name(f".{output_path.stem}.h264.tmp.mp4")
    encoded_path.unlink(missing_ok=True)
    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(staging_path),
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
                str(encoded_path),
            ],
            check=True,
        )
        if not encoded_path.is_file() or encoded_path.stat().st_size == 0:
            raise RuntimeError(f"H.264 comparison video was not written: {encoded_path}")
        os.replace(encoded_path, output_path)
    finally:
        encoded_path.unlink(missing_ok=True)


def _panel(frame: Any, height: int, label: str) -> Any:
    import cv2
    import numpy as np

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected BGR video frame, got {frame.shape}")
    width = max(2, int(round(frame.shape[1] * height / frame.shape[0])))
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    header_height = 44
    header = np.full((header_height, width, 3), 24, dtype=np.uint8)
    cv2.putText(
        header,
        label,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return np.concatenate((header, resized), axis=0)


def compose_side_by_side(
    genhand_video: Path,
    latentact_video: Path,
    output_path: Path,
    *,
    target_frames: int,
    fps: int,
    panel_height: int,
    genhand_label: str,
    latentact_label: str,
    timing_mode: str = "native",
) -> dict[str, Any]:
    import cv2
    import numpy as np

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if timing_mode == "normalized-progress":
        actual_frames = target_frames
        genhand_frames = _resampled_frames(genhand_video, actual_frames)
        latentact_frames = _resampled_frames(latentact_video, actual_frames)
        temporal_alignment = "uniform_normalized_progress"
    elif timing_mode == "native":
        genhand_count, genhand_fps = _video_timing(genhand_video)
        latentact_count, latentact_fps = _video_timing(latentact_video)
        duration = max(
            genhand_count / genhand_fps,
            latentact_count / latentact_fps,
        )
        actual_frames = max(1, int(round(duration * fps)))
        genhand_frames = _native_timeline_frames(genhand_video, actual_frames, fps)
        latentact_frames = _native_timeline_frames(latentact_video, actual_frames, fps)
        temporal_alignment = "native_time_shorter_video_holds_last_frame"
    else:
        raise ValueError(f"Unknown comparison timing mode: {timing_mode}")

    staging_path = output_path.with_name(f".{output_path.stem}.mpeg4.tmp.mp4")
    staging_path.unlink(missing_ok=True)
    try:
        writer = None
        try:
            for genhand_frame, latentact_frame in zip(genhand_frames, latentact_frames):
                left = _panel(genhand_frame, panel_height, genhand_label)
                right = _panel(latentact_frame, panel_height, latentact_label)
                comparison = np.concatenate((left, right), axis=1)
                if comparison.shape[1] % 2:
                    comparison = np.pad(comparison, ((0, 0), (0, 1), (0, 0)))
                if comparison.shape[0] % 2:
                    comparison = np.pad(comparison, ((0, 1), (0, 0), (0, 0)))
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(staging_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        float(fps),
                        (comparison.shape[1], comparison.shape[0]),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(
                            f"Could not create comparison video: {staging_path}"
                        )
                writer.write(comparison)
        finally:
            if writer is not None:
                writer.release()
        if not staging_path.is_file() or staging_path.stat().st_size == 0:
            raise RuntimeError(f"Comparison staging video was not written: {staging_path}")
        _encode_h264(staging_path, output_path)
    finally:
        staging_path.unlink(missing_ok=True)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Comparison video was not written: {output_path}")
    return {
        "temporal_alignment": temporal_alignment,
        "comparison_frames": actual_frames,
        "comparison_fps": fps,
        "comparison_duration_seconds": actual_frames / float(fps),
        "comparison_codec": "h264",
        "comparison_pixel_format": "yuv420p",
    }


def compose_comparisons(
    args: argparse.Namespace,
    samples: list[ComparisonSample],
    latentact_checkpoint: dict[str, Any] | None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for sample in samples:
        genhand_video = find_genhand_video(args, sample)
        latentact_video = _latentact_output_video(args, sample)
        if latentact_video is None:
            raise FileNotFoundError(
                f"Missing LatentAct {args.latentact_video_key} for seq_{sample.sequence_id}"
            )
        output_dir = args.out_root / "comparison" / f"seq_{sample.sequence_id}"
        output_path = output_dir / "genhand_vs_latentact.mp4"
        timing = compose_side_by_side(
            genhand_video,
            latentact_video,
            output_path,
            target_frames=args.comparison_frames,
            fps=args.comparison_fps,
            panel_height=args.panel_height,
            genhand_label=f"GenHand ({args.genhand_task})",
            latentact_label=(
                f"LatentAct ({args.latentact_fps} FPS, 30 frames; holds after clip)"
            ),
            timing_mode=args.comparison_timing,
        )
        row = {
            **sample.to_json(),
            "genhand_video": str(genhand_video),
            "latentact_video": str(latentact_video),
            "comparison_video": str(output_path.resolve()),
            **timing,
        }
        _write_json(output_dir / "manifest.json", row)
        rows.append(row)
        print(f"[comparison seq_{sample.sequence_id}] {output_path}", flush=True)
    return {
        "kind": "arctic_genhand_vs_latentact_generation_comparison",
        "protocol": {
            "same_h5_samples": True,
            "genhand_conditioning": "text+scene; visual motion conditions masked by generation mode",
            "genhand_prompt_source": "H5 text_options[0], matching test/val loading",
            "latentact_conditioning": "first_image+coordinate_free_text+3D_contact",
            "latentact_prompt_source": "H5 coordinate-free text option",
            "latentact_contact_source": "ARCTIC prompt <x,y> lifted through H5 xyzmap",
            "latentact_contact_is_optional": False,
            "latentact_no_hands_is_no_contact": False,
            "latentact_no_contact_map_is_no_contact_point": False,
            "temporal_alignment": args.comparison_timing,
            "note": (
                "This is a qualitative native-protocol comparison. LatentAct is a "
                "right-hand 30-frame forecaster; GenHand is bimanual and supports longer "
                "sequences. Native timing preserves both source speeds and holds the shorter "
                "video on its final frame."
            ),
        },
        "run_name": args.run_name,
        "epoch": args.epoch,
        "checkpoint": args.checkpoint,
        "genhand_task": args.genhand_task,
        "visual_condition": args.visual_condition,
        "latentact_checkpoint": latentact_checkpoint,
        "samples": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run GenHand and LatentAct generation on the same deterministic "
            "ARCTIC test sample set and compose side-by-side videos."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "The released LatentAct inference path requires a 3D contact point. "
            "Its 'no hands' and 'no contact map' variants do not mean no contact-point input."
        ),
    )
    parser.add_argument("--run-name", required=True)
    checkpoint = parser.add_mutually_exclusive_group(required=True)
    checkpoint.add_argument("--epoch", "--epochs", dest="epoch", type=int)
    checkpoint.add_argument("--checkpoint", help="Exact GenHand checkpoint filename")
    parser.add_argument("--samples-per-dataset", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--packages-root", type=Path, default=DEFAULT_PACKAGES_ROOT)
    parser.add_argument(
        "--visual-condition",
        choices=("base", "yolo", "gtaug"),
        default="base",
        help=(
            "GenHand sidecar source. Pure generation masks hand visual-motion "
            "conditions, so base is sufficient; LatentAct always reads the base H5 image"
        ),
    )
    parser.add_argument(
        "--visual-sidecar-root",
        type=Path,
        help="Override the standard yolo/gtaug sidecar root",
    )
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument(
        "--out-root",
        type=Path,
        help="Defaults to a run/checkpoint/seed-specific directory",
    )
    parser.add_argument(
        "--genhand-task",
        choices=("generation", "generation_wrist"),
        default="generation",
    )
    parser.add_argument("--render-scale", type=float, default=0.5)
    background = parser.add_mutually_exclusive_group()
    background.add_argument(
        "--per-frame-background",
        dest="first_frame_background",
        action="store_false",
        help="Use matching RGB frames for GenHand renders (the default)",
    )
    background.add_argument(
        "--first-frame-background",
        dest="first_frame_background",
        action="store_true",
        help="Reuse frame 0 for every GenHand render frame",
    )
    parser.set_defaults(first_frame_background=False)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--latentact-root", type=Path, default=DEFAULT_LATENTACT_ROOT)
    parser.add_argument(
        "--latentact-python",
        default=sys.executable,
        help="Python executable/command for the LatentAct environment",
    )
    parser.add_argument("--latentact-checkpoint-dir", type=Path)
    parser.add_argument("--latentact-mano-path", type=Path)
    parser.add_argument("--latentact-fps", type=int, default=5)
    parser.add_argument("--genhand-seed", type=int, default=1234)
    parser.add_argument("--latentact-seed", type=int, default=0)
    parser.add_argument(
        "--latentact-stochastic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable stochastic LatentAct codebook sampling for multi-seed rollouts",
    )
    parser.add_argument(
        "--latentact-video-key",
        choices=("overlay_video", "overlay_aligned_video", "software_video"),
        default="overlay_video",
    )
    parser.add_argument(
        "--require-latentact-dataset-match",
        action="store_true",
        help="Reject a LatentAct checkpoint whose opt.txt is not marked as ARCTIC",
    )
    parser.add_argument(
        "--allow-latentact-dataset-mismatch",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--comparison-timing",
        choices=("native", "normalized-progress"),
        default="native",
        help=(
            "native preserves each source video speed and holds the shorter result "
            "on its last frame; normalized-progress maps both full motions to a fixed duration"
        ),
    )
    parser.add_argument(
        "--comparison-frames",
        type=int,
        default=120,
        help="Output frame count used only by --comparison-timing normalized-progress",
    )
    parser.add_argument("--comparison-fps", type=int, default=30)
    parser.add_argument("--panel-height", type=int, default=480)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Save prediction arrays but skip all per-method rendering and composition",
    )
    parser.add_argument("--skip-genhand", action="store_true")
    parser.add_argument("--skip-latentact", action="store_true")
    parser.add_argument("--skip-compose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.metrics_only:
        args.skip_compose = True
    for name in (
        "packages_root",
        "runs_root",
        "latentact_root",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.visual_condition == "base":
        if args.visual_sidecar_root is not None:
            raise ValueError(
                "--visual-sidecar-root cannot be combined with --visual-condition base"
            )
        args.visual_sidecar_root = None
    elif args.visual_sidecar_root is not None:
        args.visual_sidecar_root = args.visual_sidecar_root.expanduser().resolve()
    elif args.visual_condition == "yolo":
        args.visual_sidecar_root = DEFAULT_VISUAL_SIDECAR_ROOT.resolve()
    else:
        args.visual_sidecar_root = DEFAULT_GTAUG_VISUAL_SIDECAR_ROOT.resolve()
    if args.latentact_checkpoint_dir is None:
        args.latentact_checkpoint_dir = args.latentact_root / "demo" / "model"
    else:
        args.latentact_checkpoint_dir = args.latentact_checkpoint_dir.expanduser().resolve()
    if args.latentact_mano_path is None:
        args.latentact_mano_path = args.latentact_root / "assets"
    else:
        args.latentact_mano_path = args.latentact_mano_path.expanduser().resolve()
    if args.samples_per_dataset <= 0:
        raise ValueError("--samples-per-dataset must be positive")
    if args.parallel <= 0:
        raise ValueError("--parallel must be positive")
    for name in ("latentact_fps", "comparison_frames", "comparison_fps", "panel_height"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.render_scale <= 0:
        raise ValueError("--render-scale must be positive")
    if args.out_root is None:
        checkpoint_label = (
            f"epoch{args.epoch}"
            if args.epoch is not None
            else sanitize_component(Path(args.checkpoint).stem)
        )
        output_name = "__".join(
            (
                sanitize_component(args.run_name),
                checkpoint_label,
                args.genhand_task,
                args.visual_condition,
                f"seed{args.seed}",
                f"n{args.samples_per_dataset}",
            )
        )
        args.out_root = (DEFAULT_OUT_BASE / output_name).resolve()
    else:
        args.out_root = args.out_root.expanduser().resolve()
    if args.skip_compose and args.skip_genhand and args.skip_latentact:
        raise ValueError("All work was skipped")
    if not (args.latentact_root / "demo_headless.py").is_file() and not args.skip_latentact:
        raise FileNotFoundError(
            f"LatentAct demo_headless.py not found under {args.latentact_root}"
        )
    if not args.latentact_mano_path.exists() and not args.skip_latentact:
        raise FileNotFoundError(f"LatentAct MANO path not found: {args.latentact_mano_path}")
    return args


def main() -> int:
    args = normalize_args(build_parser().parse_args())
    samples, selection = select_samples(
        args.packages_root,
        args.visual_sidecar_root,
        args.samples_per_dataset,
        args.seed,
    )
    print(
        "Selected ARCTIC/test sequences: "
        + ", ".join(
            f"{sample.sequence_id}({sample.length}f)" for sample in samples
        ),
        flush=True,
    )

    latentact_checkpoint = None
    if not args.skip_latentact:
        latentact_checkpoint = validate_latentact_checkpoint(
            args.latentact_checkpoint_dir,
            require_dataset_match=args.require_latentact_dataset_match,
            samples=samples,
        )
        if latentact_checkpoint["dataset_mismatch"]:
            print(
                "WARNING: LatentAct checkpoint dataset does not match ARCTIC; "
                "the output is cross-dataset qualitative only.",
                file=sys.stderr,
            )
        contact_range = latentact_checkpoint["contact_range"]
        if contact_range["outside_count"]:
            print(
                "WARNING: "
                f"{contact_range['outside_count']}/{contact_range['selected_count']} "
                "ARCTIC contact points lie outside this LatentAct checkpoint's "
                "training grid and will be clipped at the boundary.",
                file=sys.stderr,
            )

    selection["visual_condition"] = args.visual_condition
    selection["out_root"] = str(args.out_root)
    if not args.dry_run:
        args.out_root.mkdir(parents=True, exist_ok=True)
        _write_json(args.out_root / "selection.json", selection)

    genhand_cmd = run_genhand(args, samples)
    latentact_cmds = run_latentact(args, samples)
    if args.dry_run:
        print("Dry run complete; no inference or output files were written.")
        return 0

    run_manifest: dict[str, Any] = {
        "kind": "arctic_generation_method_comparison_run",
        "selection": selection,
        "genhand_command": genhand_cmd,
        "latentact_commands": latentact_cmds,
        "latentact_checkpoint": latentact_checkpoint,
    }
    if not args.skip_compose:
        if args.skip_genhand or args.skip_latentact:
            print(
                "Composition will reuse existing outputs for the skipped method(s).",
                flush=True,
            )
        comparison = compose_comparisons(args, samples, latentact_checkpoint)
        run_manifest["comparison"] = comparison
        _write_json(args.out_root / "comparison_manifest.json", comparison)
    _write_json(args.out_root / "run_manifest.json", run_manifest)
    print(f"Comparison output: {args.out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
