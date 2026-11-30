from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import load_data  # noqa: E402
from demo.common import (  # noqa: E402
    compose_config,
    instantiate_model,
    move_to_device,
    prepare_demo_sample,
    sample_caption_text,
    save_json,
)
from script.analyze_branch_ablation import (  # noqa: E402
    DEFAULT_DINOV2_CKPT_PATH,
    DEFAULT_DINOV2_REPO_PATH,
    DEFAULT_HF_CACHE_DIR,
    DEFAULT_T5_SNAPSHOT_PATH,
    resolve_device,
    set_seed,
)
from script.analyze_text_sensitivity import remove_precomputed_text, save_render_case  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run generation_cliffcam with custom or smooth-random bbox trajectories.",
    )
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--sample-path", type=Path, required=True)
    parser.add_argument("--exp", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--bbx-json", type=Path, action="append", default=[])
    parser.add_argument("--random-cases", type=int, default=3)
    parser.add_argument("--hands", choices=["auto", "left", "right", "both"], default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--min-size-ratio", type=float, default=0.18)
    parser.add_argument("--max-size-ratio", type=float, default=0.34)
    parser.add_argument("--control-points", type=int, default=5)
    parser.add_argument("--include-original", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--scene-local-repo-path", type=str, default=str(DEFAULT_DINOV2_REPO_PATH))
    parser.add_argument("--scene-local-checkpoint-path", type=str, default=str(DEFAULT_DINOV2_CKPT_PATH))
    parser.add_argument("--text-local-pretrained-path", type=str, default=str(DEFAULT_T5_SNAPSHOT_PATH))
    parser.add_argument("--text-cache-dir", type=str, default=str(DEFAULT_HF_CACHE_DIR))
    parser.add_argument("--text-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def image_size(sample: dict[str, Any]) -> tuple[int, int]:
    first_img = sample.get("first_img")
    if first_img is not None:
        shape = tuple(torch.as_tensor(first_img).shape)
        if len(shape) >= 2:
            return int(shape[1]), int(shape[0])
    K = torch.as_tensor(sample["K_fullimg"], dtype=torch.float32)
    if K.ndim == 3:
        K = K[0]
    return int(round(float(K[0, 2]) * 2.0)), int(round(float(K[1, 2]) * 2.0))


def active_hand_indices(hands: str) -> list[int]:
    if hands == "left":
        return [0]
    if hands == "right":
        return [1]
    return [0, 1]


def resolve_hands(hands: str, original_bbx: torch.Tensor) -> str:
    if hands != "auto":
        return hands
    first_valid = torch.as_tensor(original_bbx[0, :, 2] > 0, dtype=torch.bool)
    valid_indices = torch.where(first_valid)[0].tolist()
    if valid_indices == [0]:
        return "left"
    if valid_indices == [1]:
        return "right"
    if valid_indices == [0, 1]:
        return "both"
    raise ValueError("Cannot infer conditioned hand: no valid bbox in frame 0")


def interpolate_controls(controls: np.ndarray, length: int) -> np.ndarray:
    if length == 1:
        return controls[:1]
    control_t = np.linspace(0.0, 1.0, controls.shape[0])
    frame_t = np.linspace(0.0, 1.0, length)
    return np.stack(
        [np.interp(frame_t, control_t, controls[:, dim]) for dim in range(3)],
        axis=-1,
    )


def smooth_random_bbx(
    *,
    base_bbx: torch.Tensor,
    length: int,
    width: int,
    height: int,
    hands: str,
    seed: int,
    min_size_ratio: float,
    max_size_ratio: float,
    control_points: int,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    result = torch.as_tensor(base_bbx, dtype=torch.float32).cpu().numpy().copy()
    short_side = float(min(width, height))
    min_size = short_side * min_size_ratio
    max_size = short_side * max_size_ratio

    for hand_idx in active_hand_indices(hands):
        sizes = rng.uniform(min_size, max_size, size=control_points)
        half_sizes = sizes * 0.5
        controls = np.stack(
            [
                rng.uniform(half_sizes, width - half_sizes),
                rng.uniform(half_sizes, height - half_sizes),
                sizes,
            ],
            axis=-1,
        )
        controls[0] = result[0, hand_idx]
        trajectory = interpolate_controls(controls, length)
        half = trajectory[:, 2] * 0.5
        trajectory[:, 0] = np.clip(trajectory[:, 0], half, width - half)
        trajectory[:, 1] = np.clip(trajectory[:, 1], half, height - half)
        trajectory[0] = result[0, hand_idx]
        result[:, hand_idx] = trajectory

    return torch.from_numpy(result)


def load_bbx_json(
    path: Path,
    length: int,
    hands: str,
    base_bbx: torch.Tensor,
) -> torch.Tensor:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("bbx_xys", payload.get("trajectory"))
    tensor = torch.as_tensor(payload, dtype=torch.float32)
    if tensor.ndim == 2 and tuple(tensor.shape) == (length, 3):
        expanded = torch.as_tensor(base_bbx, dtype=torch.float32).clone()
        for hand_idx in active_hand_indices(hands):
            expanded[:, hand_idx] = tensor
        tensor = expanded
    if tuple(tensor.shape) != (length, 2, 3):
        raise ValueError(
            f"{path} must contain shape {(length, 2, 3)} or {(length, 3)}, got {tuple(tensor.shape)}"
        )
    return tensor


def make_case_batch(
    raw_sample: dict[str, Any],
    bbx_xys: torch.Tensor,
    text: str,
    hands: str,
) -> dict[str, Any]:
    sample = copy.deepcopy(raw_sample)
    sample["bbx_xys"] = bbx_xys.clone()
    mask = sample.setdefault("mask", {})
    mask["hand_valid_mask"] = bbx_xys[..., 2] > 0
    mask["has_bbx_mask"] = bbx_xys[..., 2] > 0
    sample["bbx_condition_hand_indices"] = active_hand_indices(hands)
    remove_precomputed_text(sample)
    return prepare_demo_sample(sample, text=text, mode="generation_cliffcam")


def main() -> None:
    args = parse_args()
    if args.random_cases < 0:
        raise ValueError("--random-cases must be non-negative")
    if args.control_points < 2:
        raise ValueError("--control-points must be at least 2")
    if not 0 < args.min_size_ratio <= args.max_size_ratio < 1:
        raise ValueError("Expected 0 < min-size-ratio <= max-size-ratio < 1")

    raw_sample = load_data(args.sample_path)
    length = int(raw_sample["length"])
    width, height = image_size(raw_sample)
    original_bbx = torch.as_tensor(raw_sample["bbx_xys"], dtype=torch.float32)
    resolved_hands = resolve_hands(args.hands, original_bbx)
    text = args.text or sample_caption_text(raw_sample)
    if not text:
        raise ValueError("No text found in sample; pass --text")

    cases: list[tuple[str, torch.Tensor, dict[str, Any]]] = []
    if args.include_original:
        cases.append(
            (
                "00__original_bbx",
                original_bbx,
                {"type": "original"},
            )
        )
    for path in args.bbx_json:
        index = len(cases)
        cases.append(
            (
                f"{index:02d}__custom_{path.stem}",
                load_bbx_json(path, length, resolved_hands, original_bbx),
                {"type": "custom_json", "path": str(path)},
            )
        )
    for offset in range(args.random_cases):
        index = len(cases)
        case_seed = args.seed + offset
        cases.append(
            (
                f"{index:02d}__smooth_random_seed{case_seed}",
                smooth_random_bbx(
                    base_bbx=original_bbx,
                    length=length,
                    width=width,
                    height=height,
                    hands=resolved_hands,
                    seed=case_seed,
                    min_size_ratio=args.min_size_ratio,
                    max_size_ratio=args.max_size_ratio,
                    control_points=args.control_points,
                ),
                {"type": "smooth_random", "seed": case_seed},
            )
        )
    if not cases:
        raise ValueError("No bbox cases requested")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    set_seed(args.seed)
    cfg = compose_config(args)
    model, incompatible = instantiate_model(cfg, args.ckpt_path, device)

    records = []
    for index, (case_name, bbx_xys, source) in enumerate(cases):
        set_seed(args.seed)
        batch = move_to_device(make_case_batch(raw_sample, bbx_xys, text, resolved_hands), device)
        with torch.no_grad():
            outputs = model.predict(batch)

        case_dir = args.out_dir / "cases" / case_name
        paths = save_render_case(
            model=model,
            batch=batch,
            outputs=outputs,
            sample_path=args.sample_path,
            text=text,
            text_source="bbx_condition",
            text_option_index=None,
            text_option_coord_state=None,
            text_option_group_id=None,
            mode="generation_cliffcam",
            index=index,
            case_dir=case_dir,
        )
        torch.save(bbx_xys, case_dir / "target_bbx_xys.pt")
        records.append(
            {
                "index": index,
                "case": case_name,
                "source": source,
                "hands": resolved_hands,
                "paths": paths,
            }
        )

    save_json(
        args.out_dir / "metrics.json",
        {
            "ckpt_path": str(args.ckpt_path),
            "sample_path": str(args.sample_path),
            "mode": "generation_cliffcam",
            "text": text,
            "requested_hands": args.hands,
            "resolved_hands": resolved_hands,
            "image_size": {"width": width, "height": height},
            "checkpoint_load": incompatible,
            "cases": records,
        },
    )
    print(f"[bbx_condition] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
