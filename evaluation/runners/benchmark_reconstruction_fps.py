"""Benchmark single-pass reconstruction latency on one real sequence.

The benchmark intentionally reports three scopes because "forward FPS" can
otherwise mix image decoding/DINO, condition construction, and the regression
network itself.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import (  # noqa: E402
    compose_config,
    instantiate_model,
    load_pt,
    move_to_device,
    normalize_sample_inplace,
    prepare_demo_sample,
)
from script.eval_metrics.direct_regression import infer_text  # noqa: E402


DEFAULT_DINOV2_REPO_PATH = ROOT_DIR / "checkpoint" / "dinov2"
DEFAULT_DINOV2_CKPT_PATH = ROOT_DIR / "checkpoint" / "dinov2_vitl14_pretrain.pth"
DEFAULT_T5_SNAPSHOT_PATH = (
    ROOT_DIR
    / "checkpoint"
    / "models--t5-3b"
    / "snapshots"
    / "bed96aab9ee46012a5046386105ee5fd0ac572f0"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark one-forward reconstruction FPS on a real sample."
    )
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing sample.pt, or the sample.pt path itself.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text", type=str)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument(
        "--end-to-end-repeats",
        type=int,
        default=3,
        help="Fresh raw-sample-to-output trials; set to 0 to skip RGB/DINO timing.",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("fp32", "bf16", "fp16"),
        default="fp32",
        help="fp32 matches the current direct-regression evaluator.",
    )
    parser.add_argument("--json-output", type=Path)
    parser.add_argument(
        "--scene-local-repo-path",
        type=str,
        default=str(DEFAULT_DINOV2_REPO_PATH),
    )
    parser.add_argument(
        "--scene-local-checkpoint-path",
        type=str,
        default=str(DEFAULT_DINOV2_CKPT_PATH),
    )
    parser.add_argument(
        "--text-local-pretrained-path",
        type=str,
        default=str(DEFAULT_T5_SNAPSHOT_PATH),
    )
    parser.add_argument(
        "--text-cache-dir", type=str, default=str(ROOT_DIR / "checkpoint")
    )
    parser.add_argument(
        "--text-local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats <= 0 or args.end_to_end_repeats < 0:
        parser.error(
            "warmup must be >= 0, repeats must be > 0, and end-to-end-repeats >= 0"
        )
    return args


def amp_context(device: torch.device, dtype_name: str):
    if dtype_name == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_ms(values_ms: list[float], frames: int) -> dict[str, float]:
    mean_ms = statistics.fmean(values_ms)
    median_ms = statistics.median(values_ms)
    return {
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "p90_ms": percentile(values_ms, 0.9),
        "sequence_per_second": 1000.0 / mean_ms,
        "fps": frames * 1000.0 / mean_ms,
    }


def benchmark_cuda(
    fn: Callable[[], Any],
    *,
    frames: int,
    warmup: int,
    repeats: int,
) -> dict[str, dict[str, float]]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    cuda_elapsed_ms = []
    wall_elapsed_ms = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        start.record()
        fn()
        end.record()
        end.synchronize()
        wall_elapsed_ms.append((time.perf_counter() - wall_start) * 1000.0)
        cuda_elapsed_ms.append(float(start.elapsed_time(end)))
    return {
        "cuda": summarize_ms(cuda_elapsed_ms, frames),
        "wall": summarize_ms(wall_elapsed_ms, frames),
    }


def benchmark_wall(
    fn: Callable[[], Any],
    *,
    frames: int,
    repeats: int,
) -> dict[str, float]:
    elapsed_ms = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        elapsed_ms.append((time.perf_counter() - start) * 1000.0)
    return summarize_ms(elapsed_ms, frames)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("This FPS benchmark requires CUDA.")

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError(
            "Use a CUDA device so timings are synchronized and comparable."
        )
    sample_path = (
        args.data_dir if args.data_dir.is_file() else args.data_dir / "sample.pt"
    )
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)
    if not args.ckpt_path.is_file():
        raise FileNotFoundError(args.ckpt_path)

    raw_sample = load_pt(sample_path)
    normalize_sample_inplace(raw_sample)
    case_text = infer_text(raw_sample, args.text)
    frames = int(raw_sample["length"])

    cfg = compose_config(args)
    model, incompatible = instantiate_model(cfg, args.ckpt_path, device)
    condition_cfg = model.model_cfg.get("condition_mask", {})

    def fresh_batch() -> dict[str, Any]:
        batch = prepare_demo_sample(raw_sample, text=case_text, mode="reconstruction")
        return move_to_device(batch, device)

    # Build one prepared batch and retain GENHAND's synchronized preparation
    # breakdown. Model/checkpoint loading is outside every reported scope.
    batch = fresh_batch()
    old_timing = bool(model.timing)
    model.timing = True
    with torch.no_grad(), amp_context(device, args.amp_dtype):
        model.prepare_batch(batch, mode=None)
    prepare_breakdown = batch.pop("_timing_prepare", {})
    model.timing = old_timing
    with torch.no_grad(), amp_context(device, args.amp_dtype):
        model.create_condition_mask(
            batch,
            cond_mask_cfg=condition_cfg,
            mode=None,
            train=False,
        )
    torch.cuda.synchronize()

    def prepared_forward() -> Any:
        with torch.no_grad(), amp_context(device, args.amp_dtype):
            return model.pipeline.forward_regression_inference(batch)

    def condition_and_forward() -> Any:
        with torch.no_grad(), amp_context(device, args.amp_dtype):
            model.create_condition_mask(
                batch,
                cond_mask_cfg=condition_cfg,
                mode=None,
                train=False,
            )
            return model.pipeline.forward_regression_inference(batch)

    result: dict[str, Any] = {
        "checkpoint": str(args.ckpt_path.resolve()),
        "sample": str(sample_path.resolve()),
        "device": torch.cuda.get_device_name(device),
        "amp_dtype": args.amp_dtype,
        "frames_per_sequence": frames,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "checkpoint_missing_keys": len(incompatible["missing_keys"]),
        "checkpoint_unexpected_keys": len(incompatible["unexpected_keys"]),
        "prepare_once_seconds": {
            key: float(value) for key, value in prepare_breakdown.items()
        },
        "prepared_forward": benchmark_cuda(
            prepared_forward,
            frames=frames,
            warmup=args.warmup,
            repeats=args.repeats,
        ),
        "condition_and_forward": benchmark_cuda(
            condition_and_forward,
            frames=frames,
            warmup=args.warmup,
            repeats=args.repeats,
        ),
    }

    if args.end_to_end_repeats:

        def raw_sample_to_output() -> Any:
            current_batch = fresh_batch()
            with torch.no_grad(), amp_context(device, args.amp_dtype):
                model.prepare_batch(current_batch, mode=None)
                model.create_condition_mask(
                    current_batch,
                    cond_mask_cfg=condition_cfg,
                    mode=None,
                    train=False,
                )
                return model.pipeline.forward_regression_inference(current_batch)

        result["raw_sample_to_output_wall"] = benchmark_wall(
            raw_sample_to_output,
            frames=frames,
            repeats=args.end_to_end_repeats,
        )

    result["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 1024**3
    result["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 1024**3
    output = json.dumps(result, indent=2, ensure_ascii=False)
    print(output)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
