#!/usr/bin/env python3
"""Run LatentAct 30-frame chunks for full HoloAssist actions.

The input selection is the audited GenHand/LatentAct action-start selection.
For every action, target intervals are [0, 30), [30, 60), ... .  Each model
call observes the RGB frame and either the released HoloAssist contact
centroid at its own start, or an H5 scene point initially selected at that
contact.  The latter is a diagnostic-only legacy-demo condition: the static
H5 point is transported to later camera frames using released camera poses.
The final short interval may use an overlapping 30-frame window when its
exact start has no valid released contact; the target slice and fallback are
recorded explicitly for later assembly.

This script intentionally saves raw window predictions.  It does not register
predictions to contacts, blend windows, or use GT hand motion.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np
import h5py
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SELECTION = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_eval_data/"
    "holoassist_latentact_action_start_v1/tasks_test.json"
)
DEFAULT_LATENTACT_ROOT = Path(
    "/inspire/hdd/project/robot-dna/ky26130/latentact"
)
DEFAULT_DATASET_ROOT = Path("/inspire/dataset/holoassist/v1/HoloAssit")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--latentact-root", type=Path, default=DEFAULT_LATENTACT_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--mano-path", type=Path)
    parser.add_argument("--seq-id", type=int, action="append", dest="seq_ids")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stochastic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use LatentAct's Gumbel codebook sampling. The default preserves "
            "the released eval.py argmax behavior."
        ),
    )
    parser.add_argument(
        "--contact-source",
        choices=("released", "h5_scene_point"),
        default="released",
        help=(
            "released: LatentAct's released per-frame contact centroids; "
            "h5_scene_point: diagnostic legacy-demo condition using the H5 "
            "scene xyz point at action start, transported with released "
            "camera poses."
        ),
    )
    parser.add_argument(
        "--legacy-demo-style",
        action="store_true",
        help=(
            "Diagnostic-only execution closer to the old single-window demo: "
            "use H5 first_img for chunk 0 and invoke the model one B=1 chunk "
            "at a time, resetting the supplied seed before every chunk. "
            "Requires --contact-source h5_scene_point. Later chunks still use "
            "their decoded source-video RGB because the staged H5 has geometry "
            "only at frame 0."
        ),
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--skip-invalid-contact-records",
        action="store_true",
        help=(
            "Skip and audit actions for which released contacts cannot supply "
            "every requested 30-frame chunk. This never substitutes another "
            "contact source."
        ),
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def finite_contact_centroid(value: Any) -> np.ndarray | None:
    try:
        points = np.asarray(value, dtype=np.float32).reshape(-1, 3)
    except (TypeError, ValueError):
        return None
    if points.size == 0 or not np.isfinite(points).all():
        return None
    return points.mean(axis=0).astype(np.float32)


def h5_scene_point_at_window_starts(
    h5_path: Path, transforms: np.ndarray, starts: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Express the staged c0 scene point in every model-start camera frame."""
    with h5py.File(h5_path, "r") as handle:
        if "contact_object_point_m" not in handle:
            raise KeyError(f"{h5_path} has no contact_object_point_m")
        point_c0 = np.asarray(handle["contact_object_point_m"], dtype=np.float32)
    if point_c0.shape != (3,) or not np.isfinite(point_c0).all() or point_c0[2] <= 0:
        raise ValueError(f"Invalid H5 contact_object_point_m in {h5_path}: {point_c0}")
    point_h = np.concatenate((point_c0, np.ones(1, dtype=np.float32)))
    points = np.stack(
        [(transforms[start] @ point_h)[:3] for start in starts]
    ).astype(np.float32)
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        raise ValueError(f"H5 point is invalid after camera transport for {h5_path}")
    return points, point_c0


def h5_first_image(h5_path: Path) -> Image.Image:
    with h5py.File(h5_path, "r") as handle:
        if "first_img" not in handle:
            raise KeyError(f"{h5_path} has no first_img for legacy demo style")
        return Image.fromarray(
            np.asarray(handle["first_img"], dtype=np.uint8)
        ).convert("RGB")


def chunk_plan(contacts: list[Any], window_size: int) -> tuple[list[int], list[list[int]], list[dict[str, int]]]:
    """Return model starts, target intervals, and explicit contact fallbacks."""
    length = len(contacts)
    if length < window_size:
        raise ValueError(f"Action length {length} is shorter than {window_size}")
    valid = np.asarray(
        [finite_contact_centroid(value) is not None for value in contacts],
        dtype=bool,
    )
    model_starts: list[int] = []
    target_segments: list[list[int]] = []
    fallbacks: list[dict[str, int]] = []
    for target_start in range(0, length, window_size):
        target_stop = min(target_start + window_size, length)
        model_start = target_start
        if not valid[model_start]:
            candidates = [
                start
                for start in range(max(0, target_stop - window_size), target_start + 1)
                if valid[start] and start + window_size >= target_stop
            ]
            if not candidates:
                raise ValueError(
                    f"No valid contact window can cover target interval "
                    f"[{target_start}, {target_stop})"
                )
            model_start = candidates[-1]
            fallbacks.append(
                {
                    "target_start": target_start,
                    "target_stop": target_stop,
                    "model_start": model_start,
                }
            )
        model_starts.append(model_start)
        target_segments.append([target_start, target_stop])
    return model_starts, target_segments, fallbacks


def required(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find {label}: {path}")
    return path


def is_complete(sample_dir: Path, expected: dict[str, Any]) -> bool:
    paths = (
        sample_dir / "window_predicted_motion.npy",
        sample_dir / "window_codebook_indices.npy",
        sample_dir / "window_starts.npy",
        sample_dir / "target_segments.npy",
        sample_dir / "camera_transforms.npy",
        sample_dir / "metadata.json",
    )
    if any(not path.is_file() or path.stat().st_size == 0 for path in paths):
        return False
    try:
        metadata = read_json(sample_dir / "metadata.json")
        motion = np.load(sample_dir / "window_predicted_motion.npy", mmap_mode="r")
        return bool(
            metadata.get("protocol") == "latentact_full_action_direct_chunk_v1"
            and int(metadata.get("seq_id", -1)) == int(expected["seq_id"])
            and int(metadata.get("seed", -1)) == int(expected["seed"])
            and str(metadata.get("text", "")) == str(expected["text"])
            and bool(metadata.get("stochastic", False)) == bool(expected["stochastic"])
            and str(metadata.get("contact_source_mode", "released"))
            == str(expected["contact_source"])
            and bool(metadata.get("legacy_demo_style", False))
            == bool(expected["legacy_demo_style"])
            and motion.ndim == 3
            and motion.shape[0] == int(expected["window_count"])
            and motion.shape[1] == 30
            and motion.shape[2] >= 70
        )
    except (OSError, TypeError, ValueError):
        return False


def run_record(
    *,
    args: argparse.Namespace,
    record: dict[str, Any],
    single_demo: Any,
    sliding_demo: Any,
) -> None:
    seq_id = int(record["seq_id"])
    sample_dir = args.output_dir / f"seq_{seq_id}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    with Path(record["contact_file"]).open("rb") as handle:
        contact_data = pickle.load(handle)
    contact_index = int(record["contact_index"])
    contacts = contact_data["contacts"][contact_index]
    transforms = np.asarray(
        contact_data["rel_c2c"][contact_index], dtype=np.float32
    )
    length = len(contact_data["thetas"][contact_index])
    if len(contacts) != length or transforms.shape != (length, 4, 4):
        raise ValueError(
            f"seq_{seq_id}: inconsistent contact/action arrays: "
            f"contacts={len(contacts)}, transforms={transforms.shape}, length={length}"
        )

    opt, prior_opt = single_demo.load_demo_options(args.options_path, args.torch_device)
    opt.stochastic = bool(args.stochastic)
    window_size = int(opt.window_size)
    if window_size != 30:
        raise ValueError(f"Expected LatentAct window_size=30, got {window_size}")
    planning_contacts = contacts
    if args.contact_source == "h5_scene_point":
        # Unlike released hand-contact detections, the staged scene point is
        # defined at c0 and is available for every requested window.
        planning_contacts = [np.zeros((1, 3), dtype=np.float32)] * length
    starts, target_segments, fallbacks = chunk_plan(planning_contacts, window_size)
    text = str(record["latentact_text"]).strip()
    expected = {
        "seq_id": seq_id,
        "seed": args.seed,
        "text": text,
        "window_count": len(starts),
        "stochastic": bool(args.stochastic),
        "contact_source": str(args.contact_source),
        "legacy_demo_style": bool(args.legacy_demo_style),
    }
    if not args.force and is_complete(sample_dir, expected):
        print(f"[seq_{seq_id}] reused {len(starts)} windows", flush=True)
        return

    h5_point_c0: np.ndarray | None = None
    if args.contact_source == "released":
        centroids = np.stack(
            [finite_contact_centroid(contacts[start]) for start in starts]
        ).astype(np.float32)
    else:
        centroids, h5_point_c0 = h5_scene_point_at_window_starts(
            Path(record["h5"]), transforms, starts
        )
    name = str(contact_data["names"][contact_index])
    action_start = int(contact_data["ranges"][contact_index][0])
    source_frames = [action_start + start for start in starts]
    recording_root = args.dataset_root
    camera_root = recording_root / "cam_info" / name / "Export_py" / "Video"
    video_path = (
        recording_root
        / "video_pitch_shifted"
        / name
        / "Export_py"
        / "Video_pitchshift.mp4"
    )
    target_seconds = args.prepare.frame_times_seconds(
        camera_root / "Pose_sync.txt", source_frames[0], source_frames[-1] - source_frames[0] + 1
    )
    relative_indices = np.asarray(source_frames, dtype=np.int64) - source_frames[0]
    frame_times = target_seconds[relative_indices]
    frame_arrays = args.prepare.decode_nearest_frames(video_path, frame_times)
    images = [Image.fromarray(value).convert("RGB") for value in frame_arrays]
    if args.legacy_demo_style:
        images[0] = h5_first_image(Path(record["h5"]))

    print(
        f"[seq_{seq_id}] length={length}, starts={starts}, "
        f"targets={target_segments}, fallbacks={fallbacks}",
        flush=True,
    )
    if args.legacy_demo_style:
        motion_windows: list[np.ndarray] = []
        index_windows: list[np.ndarray] = []
        range_metadata = []
        for index, (image, centroid) in enumerate(zip(images, centroids)):
            # This reproduces a fresh `demo_headless.py --seed N` invocation
            # for each chunk's stochastic B=1 draw. It deliberately is not a
            # paper evaluation protocol.
            single_demo.seed_everything(args.seed)
            image_features = single_demo.extract_image_features(
                image, args.torch_device
            )
            text_features = single_demo.extract_text_features(text, args.torch_device)
            grid, volume, current_metadata = single_demo.build_contact_grid(
                args.ranges_path, centroid, int(opt.contact_grid)
            )
            model_data = single_demo.create_model_inputs(
                opt, image_features, text_features, centroid, volume, grid
            )
            prediction = single_demo.run_interaction_model(
                opt,
                prior_opt,
                args.model_checkpoint,
                args.prior_checkpoint,
                model_data,
            )
            motion_windows.append(prediction["motion"].numpy()[0])
            index_windows.append(prediction["codebook_indices"].numpy()[0])
            range_metadata.append(current_metadata)
            del image_features, text_features, model_data, prediction
            single_demo.release_accelerator_memory()
        motion = np.stack(motion_windows)
        indices = np.stack(index_windows)
    else:
        image_features = sliding_demo.extract_image_features_batch(
            images, args.torch_device
        )
        text_features = single_demo.extract_text_features(text, args.torch_device)
        model_data, range_metadata = sliding_demo.create_batched_model_inputs(
            opt,
            image_features,
            text_features,
            centroids,
            args.ranges_path,
        )
        prediction = single_demo.run_interaction_model(
            opt,
            prior_opt,
            args.model_checkpoint,
            args.prior_checkpoint,
            model_data,
        )
        motion = prediction["motion"].numpy()
        indices = prediction["codebook_indices"].numpy()
    np.save(sample_dir / "window_predicted_motion.npy", motion)
    np.save(sample_dir / "window_codebook_indices.npy", indices)
    np.save(sample_dir / "window_starts.npy", np.asarray(starts, dtype=np.int64))
    np.save(
        sample_dir / "target_segments.npy",
        np.asarray(target_segments, dtype=np.int64),
    )
    np.save(sample_dir / "window_contact_points_3d.npy", centroids)
    np.save(sample_dir / "camera_transforms.npy", transforms)
    if not args.legacy_demo_style and prediction["contact_logits"] is not None:
        np.save(
            sample_dir / "window_contact_logits.npy",
            prediction["contact_logits"].numpy(),
        )
    metadata = {
        "protocol": "latentact_full_action_direct_chunk_v1",
        "seq_id": seq_id,
        "condition_id": str(record["condition_id"]),
        "h5": str(Path(record["h5"]).resolve()),
        "text": text,
        "seed": int(args.seed),
        "stochastic": bool(args.stochastic),
        "contact_source_mode": str(args.contact_source),
        "legacy_demo_style": bool(args.legacy_demo_style),
        "use_predicted_camera_rotation": True,
        "native_length": int(length),
        "source_fps": float(record["source_fps"]),
        "window_size": window_size,
        "window_starts": starts,
        "target_segments": target_segments,
        "fallback_windows": fallbacks,
        "rgb_source_frames": source_frames,
        "rgb_source": (
            "H5 first_img for first chunk; decoded source video for later chunks"
            if args.legacy_demo_style
            else "decoded source video at each model window start"
        ),
        "contact_input_frames": starts,
        "contact_source": (
            "released HoloAssist contact centroid at each model window start"
            if args.contact_source == "released"
            else "H5 contact_object_point_m at action c0, transported to each "
            "window start with released rel_c2c camera transforms"
        ),
        "h5_contact_object_point_c0_m": (
            None if h5_point_c0 is None else h5_point_c0.tolist()
        ),
        "uses_future_rgb_inside_each_window": False,
        "uses_gt_hand_motion_as_input": False,
        "uses_gt_camera_for_model_input": bool(args.contact_source == "h5_scene_point"),
        "posthoc_contact_registration": False,
        "window_blending": False,
        "assembly": "raw 30-frame predictions sliced into consecutive target intervals",
        "camera_assembly": "each window reference camera transformed to the action first camera for evaluation",
        "contact_file": str(Path(record["contact_file"]).resolve()),
        "contact_index": contact_index,
        "range_metadata": range_metadata,
    }
    (sample_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[seq_{seq_id}] saved {sample_dir}", flush=True)
    if not args.legacy_demo_style:
        del image_features, text_features, model_data, prediction
    del opt, prior_opt
    single_demo.release_accelerator_memory()


def main() -> int:
    args = parse_args()
    args.selection = args.selection.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.latentact_root = args.latentact_root.expanduser().resolve()
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.checkpoint_dir = (
        args.checkpoint_dir.expanduser().resolve()
        if args.checkpoint_dir
        else args.latentact_root / "demo" / "model"
    )
    if not args.selection.is_file():
        raise FileNotFoundError(args.selection)
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(args.dataset_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.options_path = required(args.checkpoint_dir / "opt.txt", "model options")
    args.ranges_path = required(args.checkpoint_dir / "ranges.pkl", "contact ranges")
    args.prior_checkpoint = required(
        args.checkpoint_dir / "indexer.tar", "indexer checkpoint"
    )
    args.model_checkpoint = required(
        args.checkpoint_dir / "interpred.tar", "InterPred checkpoint"
    )

    sys.path.insert(0, str(args.latentact_root))
    import demo_headless as single_demo
    import demo_sliding_window as sliding_demo
    import prepare_holoassist_test_inputs as prepare

    single_demo.load_runtime_dependencies()
    mano_path = single_demo.resolve_mano_path(args.mano_path)
    if mano_path is None:
        raise FileNotFoundError("Cannot find MANO_RIGHT.pkl; pass --mano-path")
    os.environ.setdefault("ROOT_DIR", str(args.latentact_root))
    os.environ["MANO_PATH"] = str(mano_path.resolve())
    args.torch_device = single_demo.resolve_device(args.device)
    args.prepare = prepare
    single_demo.seed_everything(args.seed)

    payload = read_json(args.selection)
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"No records in {args.selection}")
    if args.seq_ids:
        requested = set(args.seq_ids)
        records = [record for record in records if int(record["seq_id"]) in requested]
        missing = requested - {int(record["seq_id"]) for record in records}
        if missing:
            raise ValueError(f"Unknown --seq-id values: {sorted(missing)}")

    skipped: list[dict[str, Any]] = []
    for record in records:
        try:
            run_record(
                args=args,
                record=record,
                single_demo=single_demo,
                sliding_demo=sliding_demo,
            )
        except ValueError as error:
            if (
                args.skip_invalid_contact_records
                and "No valid contact window can cover target interval" in str(error)
            ):
                row = {
                    "condition_id": str(record["condition_id"]),
                    "reason": str(error),
                }
                skipped.append(row)
                print(f"[{row['condition_id']}] skipped: {row['reason']}", flush=True)
                continue
            raise
    (args.output_dir / "skipped_records.json").write_text(
        json.dumps(skipped, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Completed {len(records) - len(skipped)}/{len(records)} HoloAssist "
        f"actions in {args.output_dir}; skipped={len(skipped)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
