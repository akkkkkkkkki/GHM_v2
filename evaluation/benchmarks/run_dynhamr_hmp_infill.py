#!/usr/bin/env python3
"""Run the released HMP motion-inbetweening objective on frozen HOT3D gaps.

This is an adapter around the HMP code and weights bundled with Dyn-HaMR.  It
uses 128-frame clips, SLERP initialization, and latent optimization evaluated
only at observed frames.  Accuracy predictions are emitted only for gaps with
both a left and a right observation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp


GEN_HAND_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = GEN_HAND_ROOT.parent
DEFAULT_DYNHAMR_ROOT = WORKSPACE / "Dyn-HaMR"
DEFAULT_MANIFEST = (
    WORKSPACE
    / "outputs/hot3d_fair_infill/protocols/"
    "hot3d_test_right_shared_yolo_offimage_v3.json"
)
DEFAULT_INPUT = (
    WORKSPACE / "outputs/hot3d_fair_infill/dynhamr_hmp_shared_yolo_v1/inputs"
)
DEFAULT_OUTPUT = (
    WORKSPACE / "outputs/hot3d_fair_infill/dynhamr_hmp_shared_yolo_v1/predictions"
)
SCHEMA = "dynhamr_hmp_hot3d_prediction_v1"
CLIP_LENGTH = 128
FPS = 30
SCRIPT_PATH = Path(__file__).resolve()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_npz(path: Path, **values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **values)
    temporary.replace(path)


def selected_rows(
    manifest: dict[str, Any], seqs: list[str] | None, limit: int | None
) -> list[dict[str, Any]]:
    rows = list(manifest["sequences"])
    if seqs:
        requested = {str(value).removeprefix("seq_") for value in seqs}
        rows = [row for row in rows if str(row["seq"]) in requested]
        found = {str(row["seq"]) for row in rows}
        if requested - found:
            raise KeyError(f"Unknown sequence ids: {sorted(requested - found)}")
    if limit is not None:
        rows = rows[:limit]
    rows = [
        row
        for row in rows
        if any(segment["context"] == "two_sided" for segment in row["segments"])
    ]
    if not rows:
        raise ValueError("No selected sequence has a two-sided gap")
    return rows


def window_start(length: int, left: int, right: int) -> int:
    if not (0 <= left < right < length):
        raise ValueError(f"Invalid anchors left={left}, right={right}, length={length}")
    if right - left + 1 > CLIP_LENGTH:
        raise ValueError(
            f"Anchor span {right - left + 1} exceeds HMP clip length {CLIP_LENGTH}"
        )
    if length <= CLIP_LENGTH:
        return 0
    lower = max(0, right - CLIP_LENGTH + 1)
    upper = min(left, length - CLIP_LENGTH)
    preferred = (left + right - CLIP_LENGTH + 1) // 2
    return min(max(preferred, lower), upper)


def interpolate_motion(
    local_rotmat: np.ndarray,
    transl: np.ndarray,
    betas: np.ndarray,
    observed: np.ndarray,
    start: int,
    real_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate rotations with SO(3) SLERP and vectors linearly."""
    end = min(start + CLIP_LENGTH, real_length)
    known_global = np.flatnonzero(observed[start:end]) + start
    if known_global.size < 2:
        raise ValueError("HMP inbetweening needs at least two observed frames")
    known = known_global - start
    times = np.arange(CLIP_LENGTH)
    query = np.clip(times, known[0], known[-1])

    rotations = np.empty((CLIP_LENGTH, 16, 3, 3), dtype=np.float32)
    for joint in range(16):
        key = Rotation.from_matrix(local_rotmat[known_global, joint])
        rotations[:, joint] = Slerp(known, key)(query).as_matrix().astype(np.float32)

    translation = np.empty((CLIP_LENGTH, 3), dtype=np.float32)
    shape = np.empty((CLIP_LENGTH, 10), dtype=np.float32)
    for axis in range(3):
        translation[:, axis] = np.interp(
            times, known, transl[known_global, axis]
        ).astype(np.float32)
    for coefficient in range(10):
        shape[:, coefficient] = np.interp(
            times, known, betas[known_global, coefficient]
        ).astype(np.float32)

    observed_window = np.zeros(CLIP_LENGTH, dtype=bool)
    observed_window[: end - start] = observed[start:end]
    rotations[known] = local_rotmat[known_global]
    translation[known] = transl[known_global]
    shape[known] = betas[known_global]
    return rotations, translation, shape, observed_window


def load_hmp(dynhamr_root: Path):
    hmp_dir = dynhamr_root / "dyn-hamr/HMP"
    if str(hmp_dir) not in sys.path:
        sys.path.insert(0, str(hmp_dir))
    from arguments import Arguments
    from nemf.generative import Architecture

    args = Arguments(dynhamr_root, hmp_dir, filename="hmp_config.yaml")
    args.dataset_dir = str(dynhamr_root / "_DATA/hmp_model")
    args.save_dir = str(dynhamr_root / "_DATA/hmp_model")
    if int(args.data.clip_length) != CLIP_LENGTH or int(args.data.fps) != FPS:
        raise ValueError(
            f"Expected HMP {CLIP_LENGTH} frames at {FPS} fps, got "
            f"{args.data.clip_length} at {args.data.fps}"
        )
    model = Architecture(args, ngpu=1)
    model.load(optimal=True)
    model.eval()
    return args, model


def hmp_input(model: Any, rotations: np.ndarray, translation: np.ndarray):
    from rotations import matrix_to_rotation_6d
    from utils import estimate_angular_velocity, estimate_linear_velocity

    device = model.device
    local = torch.from_numpy(rotations).to(device=device, dtype=torch.float32)
    root = local[:, 0].clone()
    local[:, 0] = torch.eye(3, device=device, dtype=local.dtype)
    position, transform = model.fk(local)
    position = position.view(1, CLIP_LENGTH, 16, 3)
    global_matrix = transform[:, :, :3, :3].view(1, CLIP_LENGTH, 16, 3, 3)
    local = local.view(1, CLIP_LENGTH, 16, 3, 3)
    root = root.view(1, CLIP_LENGTH, 3, 3)
    trans = torch.from_numpy(translation).to(device=device, dtype=torch.float32)[None]
    return {
        "pos": position,
        "velocity": estimate_linear_velocity(position, dt=1.0 / FPS),
        "global_xform": matrix_to_rotation_6d(global_matrix),
        "angular": estimate_angular_velocity(local, dt=1.0 / FPS),
        "root_orient": matrix_to_rotation_6d(root),
        "root_vel": estimate_linear_velocity(trans, dt=1.0 / FPS),
        "trans": trans,
    }


def optimize_latent(
    model: Any,
    initial: dict[str, torch.Tensor],
    observed_window: np.ndarray,
    *,
    iterations: int,
    learning_rate: float,
    lambda_rot: float,
    lambda_pos: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    from nemf.losses import GeodesicLoss

    model.set_input(initial)
    target_rotmat = model.input_data["rotmat"].detach()
    target_pos = model.input_data["pos"].detach()
    known = torch.from_numpy(np.flatnonzero(observed_window)).long().to(model.device)
    if known.numel() < 2:
        raise ValueError("Latent optimization needs at least two observations")
    with torch.no_grad():
        z_l, _, _ = model.encode_local()
        z_g, _, _ = model.encode_global()
    z_l = z_l.detach().requires_grad_(True)
    z_g = z_g.detach().requires_grad_(True)
    optimizer = torch.optim.Adam([z_l, z_g], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.7)
    geodesic = GeodesicLoss()
    losses: dict[str, float] = {}
    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        output = model.decode(z_l, z_g, length=CLIP_LENGTH, step=1)
        rot_loss = geodesic(
            output["rotmat"][:, known].reshape(-1, 3, 3),
            target_rotmat[:, known].reshape(-1, 3, 3),
        )
        pos_loss = torch.nn.functional.l1_loss(
            output["pos"][:, known], target_pos[:, known]
        )
        loss = lambda_rot * rot_loss + lambda_pos * pos_loss
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite HMP loss at iteration {iteration}")
        loss.backward()
        optimizer.step()
        scheduler.step()
        if iteration == 0:
            losses["initial_rot"] = float(rot_loss.detach().cpu())
            losses["initial_pos"] = float(pos_loss.detach().cpu())
            losses["initial_total"] = float(loss.detach().cpu())
    with torch.no_grad():
        final_output = model.decode(z_l, z_g, length=CLIP_LENGTH, step=1)
        decoded = final_output["rotmat"]
        final_rot = geodesic(
            decoded[:, known].reshape(-1, 3, 3),
            target_rotmat[:, known].reshape(-1, 3, 3),
        )
        final_pos = torch.nn.functional.l1_loss(
            final_output["pos"][:, known], target_pos[:, known]
        )
        losses["final_rot"] = float(final_rot.cpu())
        losses["final_pos"] = float(final_pos.cpu())
        losses["final_total"] = float(
            (lambda_rot * final_rot + lambda_pos * final_pos).cpu()
        )
        local = model.fk.global_to_local(decoded.reshape(-1, 16, 3, 3))
    return local.view(CLIP_LENGTH, 16, 3, 3), losses


def empty_method(length: int) -> dict[str, np.ndarray]:
    return {
        "global_orient": np.full((length, 2, 3), np.nan, dtype=np.float32),
        "hand_pose": np.full((length, 2, 45), np.nan, dtype=np.float32),
        "betas": np.full((length, 2, 10), np.nan, dtype=np.float32),
        "transl_c": np.full((length, 2, 3), np.nan, dtype=np.float32),
        "valid": np.zeros((length, 2), dtype=bool),
    }


def assign_motion(
    output: dict[str, np.ndarray],
    frames: np.ndarray,
    side: int,
    local_axis_angle: np.ndarray,
    translation: np.ndarray,
    betas: np.ndarray,
) -> None:
    output["global_orient"][frames, side] = local_axis_angle[:, 0]
    output["hand_pose"][frames, side] = local_axis_angle[:, 1:].reshape(-1, 45)
    output["transl_c"][frames, side] = translation
    output["betas"][frames, side] = betas
    output["valid"][frames, side] = True


def sequence_seed(base_seed: int, seq: str, segment_index: int) -> int:
    digest = hashlib.sha256(f"{seq}:{segment_index}".encode()).digest()
    return base_seed + int.from_bytes(digest[:4], "little")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def source_identity(
    args: argparse.Namespace, row: dict[str, Any], input_path: Path, model_dir: Path
) -> dict[str, Any]:
    weights = {}
    for name in ("local_encoder.pth", "global_encoder.pth", "nemf.pth"):
        path = model_dir / name
        weights[name] = {
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
    return {
        "schema": SCHEMA,
        "seq": str(row["seq"]),
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "input": str(input_path),
        "input_sha256": sha256(input_path),
        "adapter_sha256": sha256(SCRIPT_PATH),
        "hmp_config_sha256": sha256(
            args.dynhamr_root / "dyn-hamr/HMP/hmp_config.yaml"
        ),
        "model_weights": weights,
        "clip_length": CLIP_LENGTH,
        "fps": FPS,
        "iterations": args.iterations,
        "learning_rate": args.learning_rate,
        "lambda_rot": args.lambda_rot,
        "lambda_pos": args.lambda_pos,
        "seed": args.seed,
        "prediction_scope": "two_sided",
        "root_orientation_policy": "SO(3) SLERP",
        "translation_policy": "linear interpolation (HMP output_trans=false)",
        "shape_policy": "linear interpolation",
    }


def run_row(
    row: dict[str, Any], args: argparse.Namespace, model: Any, model_dir: Path
) -> None:
    from rotations import matrix_to_axis_angle

    seq = str(row["seq"])
    input_path = args.input_dir / f"seq_{seq}.npz"
    output_path = args.output_dir / f"seq_{seq}.npz"
    audit_path = args.output_dir / f"seq_{seq}.json"
    identity = source_identity(args, row, input_path, model_dir)
    if not args.force and output_path.is_file() and audit_path.is_file():
        try:
            audit = read_json(audit_path)
            if audit.get("identity") == identity:
                print(f"[dynhamr-hmp] seq_{seq}: current", flush=True)
                return
        except (OSError, json.JSONDecodeError):
            pass

    with np.load(input_path) as values:
        local_rotmat = values["local_rotmat"].astype(np.float32)
        transl = values["transl_c"].astype(np.float32)
        betas = values["betas"].astype(np.float32)
        observed = values["observed"].astype(bool)
        frozen_target = values["target"].astype(bool)
    length = int(row["length"])
    if local_rotmat.shape != (length, 2, 16, 3, 3):
        raise ValueError(f"seq_{seq}: bad local_rotmat shape {local_rotmat.shape}")
    expected_target = np.zeros((length, 2), dtype=bool)
    for segment in row["segments"]:
        expected_target[
            int(segment["start"]): int(segment["end_exclusive"]),
            int(segment["side_index"]),
        ] = True
    if not np.array_equal(frozen_target, expected_target):
        raise RuntimeError(f"seq_{seq}: prepared target mask differs from manifest")
    if np.any(observed & frozen_target):
        raise RuntimeError(f"seq_{seq}: target leakage in observed mask")

    outputs = {name: empty_method(length) for name in ("slerp", "hmp")}
    for side in (0, 1):
        observed_frames = np.flatnonzero(observed[:, side])
        observed_axis_angle = matrix_to_axis_angle(
            torch.from_numpy(local_rotmat[observed_frames, side])
        ).numpy()
        for output in outputs.values():
            assign_motion(
                output,
                observed_frames,
                side,
                observed_axis_angle,
                transl[observed_frames, side],
                betas[observed_frames, side],
            )

    segment_audits = []
    for segment_index, segment in enumerate(row["segments"]):
        if segment["context"] != "two_sided":
            continue
        side = int(segment["side_index"])
        left = int(segment["left_observation"])
        right = int(segment["right_observation"])
        start = window_start(length, left, right)
        rotations, translation, shape, observed_window = interpolate_motion(
            local_rotmat[:, side],
            transl[:, side],
            betas[:, side],
            observed[:, side],
            start,
            length,
        )
        if not (observed_window[left - start] and observed_window[right - start]):
            raise RuntimeError(f"seq_{seq}: selected window lost a gap anchor")
        segment_seed = sequence_seed(args.seed, seq, segment_index)
        set_seed(segment_seed)
        initial = hmp_input(model, rotations, translation)
        decoded_local, losses = optimize_latent(
            model,
            initial,
            observed_window,
            iterations=args.iterations,
            learning_rate=args.learning_rate,
            lambda_rot=args.lambda_rot,
            lambda_pos=args.lambda_pos,
        )
        decoded_axis_angle = matrix_to_axis_angle(decoded_local).detach().cpu().numpy()
        slerp_axis_angle = matrix_to_axis_angle(torch.from_numpy(rotations)).numpy()
        target_frames = np.arange(
            int(segment["start"]), int(segment["end_exclusive"]), dtype=np.int64
        )
        local_frames = target_frames - start
        if np.any(local_frames < 0) or np.any(local_frames >= CLIP_LENGTH):
            raise RuntimeError(f"seq_{seq}: HMP window does not contain target gap")
        assign_motion(
            outputs["slerp"],
            target_frames,
            side,
            slerp_axis_angle[local_frames],
            translation[local_frames],
            shape[local_frames],
        )
        hmp_axis_angle = decoded_axis_angle[local_frames].copy()
        hmp_axis_angle[:, 0] = slerp_axis_angle[local_frames, 0]
        assign_motion(
            outputs["hmp"],
            target_frames,
            side,
            hmp_axis_angle,
            translation[local_frames],
            shape[local_frames],
        )
        segment_audits.append(
            {
                "segment_index": segment_index,
                "target_start": int(segment["start"]),
                "target_end_exclusive": int(segment["end_exclusive"]),
                "side_index": side,
                "side": ("left", "right")[side],
                "left_observation": left,
                "right_observation": right,
                "window_start": start,
                "window_end_exclusive": min(start + CLIP_LENGTH, length),
                "observed_frames_in_window": int(observed_window.sum()),
                "seed": segment_seed,
                "losses": losses,
            }
        )
        print(
            f"[dynhamr-hmp] seq_{seq} gap={segment_index} "
            f"side={( 'left', 'right')[side]} "
            f"frames={segment['start']}:{segment['end_exclusive']} "
            f"loss={losses.get('final_total')}",
            flush=True,
        )

    arrays: dict[str, Any] = {
        "observed": observed,
        "target": frozen_target,
    }
    for method, values in outputs.items():
        for key, value in values.items():
            arrays[f"{method}_{key}"] = value
    atomic_npz(output_path, **arrays)
    atomic_json(audit_path, {"identity": identity, "segments": segment_audits})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dynhamr-root", type=Path, default=DEFAULT_DYNHAMR_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--lambda-rot", type=float, default=1.0)
    parser.add_argument("--lambda-pos", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for key in ("dynhamr_root", "manifest", "input_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.iterations <= 0 or args.learning_rate <= 0:
        raise ValueError("--iterations and --learning-rate must be positive")
    manifest = read_json(args.manifest)
    rows = selected_rows(manifest, args.seq, args.limit)
    model_dir = args.dynhamr_root / "_DATA/hmp_model/results/model"
    required = [
        args.dynhamr_root / "dyn-hamr/HMP/hmp_config.yaml",
        args.dynhamr_root / "_DATA/data/mano/MANO_RIGHT.pkl",
        args.dynhamr_root / "_DATA/hmp_model/mean-neutral-128-30fps.pt",
        args.dynhamr_root / "_DATA/hmp_model/std-neutral-128-30fps.pt",
        *(model_dir / name for name in ("local_encoder.pth", "global_encoder.pth", "nemf.pth")),
    ]
    missing_assets = [str(path) for path in required if not path.is_file()]
    if missing_assets:
        raise FileNotFoundError(f"Missing HMP assets: {missing_assets}")
    import yaml

    hmp_config = yaml.safe_load(required[0].read_text(encoding="utf-8"))
    expected_config = {
        "clip_length": CLIP_LENGTH,
        "fps": FPS,
        "root_transform": True,
        "output_trans": False,
    }
    actual_config = {
        "clip_length": int(hmp_config["data"]["clip_length"]),
        "fps": int(hmp_config["data"]["fps"]),
        "root_transform": bool(hmp_config["data"]["root_transform"]),
        "output_trans": bool(hmp_config["output_trans"]),
    }
    if actual_config != expected_config:
        raise ValueError(f"Unexpected HMP config: {actual_config}")
    input_count = sum((args.input_dir / f"seq_{row['seq']}.npz").is_file() for row in rows)
    gap_count = sum(
        segment["context"] == "two_sided"
        for row in rows
        for segment in row["segments"]
    )
    for row in rows:
        for segment in row["segments"]:
            if segment["context"] == "two_sided":
                window_start(
                    int(row["length"]),
                    int(segment["left_observation"]),
                    int(segment["right_observation"]),
                )
    print(
        f"[dynhamr-hmp] checked sequences={len(rows)} two_sided_gaps={gap_count} "
        f"prepared_inputs={input_count}/{len(rows)}",
        flush=True,
    )
    if args.check_only:
        return
    missing_inputs = [
        str(args.input_dir / f"seq_{row['seq']}.npz")
        for row in rows
        if not (args.input_dir / f"seq_{row['seq']}.npz").is_file()
    ]
    if missing_inputs:
        raise FileNotFoundError(f"Missing prepared HMP inputs: {missing_inputs[:20]}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("HMP inference requires an available CUDA device")
    torch.cuda.set_device(device)
    _hmp_args, model = load_hmp(args.dynhamr_root)
    for row in rows:
        run_row(row, args, model, model_dir)


if __name__ == "__main__":
    main()
