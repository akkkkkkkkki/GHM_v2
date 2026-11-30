#!/usr/bin/env python3
"""Benchmark HaMeR's skimage Gaussian against a manual PyTorch kernel.

The PyTorch implementation mirrors ``skimage.filters.gaussian`` for the HaMeR
case: a spatial Gaussian, no filtering across RGB channels, nearest/replicate
border padding, and a four-sigma truncation radius.  Timings include conversion
and host/device transfers so that a naive drop-in GPU replacement is not made
to look artificially cheap.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from skimage.filters import gaussian as skimage_gaussian
import torch
import torch.nn.functional as F


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from profile_online_hamer_stages import (  # noqa: E402
    DEFAULT_SOURCE_H5,
    load_images,
    load_profile_sample,
)
from thirdparty.hamer.hamer.datasets.utils import (  # noqa: E402
    expand_to_aspect_ratio,
)


@dataclass(frozen=True)
class GaussianCase:
    frame_index: int
    hand_index: int
    bbox_size: float
    sigma: float

    @property
    def radius(self) -> int:
        # scipy.ndimage.gaussian_filter1d, used by skimage, rounds this way.
        return int(4.0 * self.sigma + 0.5)


@dataclass
class TorchTotals:
    prepare_and_h2d: float = 0.0
    kernel_build: float = 0.0
    convolution: float = 0.0
    d2h: float = 0.0
    absolute_error_sum: float = 0.0
    squared_error_sum: float = 0.0
    compared_values: int = 0
    max_abs_error: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.prepare_and_h2d
            + self.kernel_build
            + self.convolution
            + self.d2h
        )

    @property
    def mae(self) -> float:
        if not self.compared_values:
            return 0.0
        return self.absolute_error_sum / self.compared_values

    @property
    def rmse(self) -> float:
        if not self.compared_values:
            return 0.0
        return math.sqrt(self.squared_error_sum / self.compared_values)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {device}")
    return device


def collect_cases(
    sample,
    *,
    image_size: int,
    bbox_shape: tuple[int, int],
    rescale_factor: float,
    max_crops: int | None,
) -> list[GaussianCase]:
    cases: list[GaussianCase] = []
    for frame_index in range(sample.frame_count):
        for hand_index in np.flatnonzero(sample.encode_mask[frame_index]).tolist():
            _, _, box_size = sample.bbx_xys[frame_index, hand_index].tolist()
            scaled_shape = np.array(
                [rescale_factor * box_size, rescale_factor * box_size],
                dtype=np.float32,
            )
            bbox_size = float(
                expand_to_aspect_ratio(
                    scaled_shape,
                    target_aspect_ratio=bbox_shape,
                ).max()
            )
            downsampling_factor = bbox_size / image_size / 2.0
            if downsampling_factor <= 1.1:
                continue
            cases.append(
                GaussianCase(
                    frame_index=frame_index,
                    hand_index=int(hand_index),
                    bbox_size=bbox_size,
                    sigma=(downsampling_factor - 1.0) / 2.0,
                )
            )
            if max_crops is not None and len(cases) >= max_crops:
                return cases
    return cases


def gaussian_kernel_1d(
    sigma: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    radius = int(4.0 * sigma + 0.5)
    if radius == 0:
        return torch.ones(1, device=device, dtype=dtype)
    coordinates = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (coordinates / sigma).square())
    return kernel / kernel.sum()


def torch_gaussian(
    image_hwc: np.ndarray,
    sigma: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    implementation: str,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    synchronize(device)
    started = time.perf_counter()
    image_tensor = torch.from_numpy(np.ascontiguousarray(image_hwc))
    image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
    image_tensor = image_tensor.to(device=device, dtype=dtype)
    synchronize(device)
    prepare_and_h2d = time.perf_counter() - started

    started = time.perf_counter()
    kernel_1d = gaussian_kernel_1d(sigma, device=device, dtype=dtype)
    radius = kernel_1d.numel() // 2
    channels = image_tensor.shape[1]
    if implementation == "separable":
        weight_x = kernel_1d.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
        weight_y = kernel_1d.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    elif implementation == "2d":
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        weight_2d = kernel_2d.view(1, 1, *kernel_2d.shape).repeat(
            channels, 1, 1, 1
        )
    else:
        raise ValueError(f"Unknown implementation: {implementation}")
    synchronize(device)
    kernel_build = time.perf_counter() - started

    started = time.perf_counter()
    if radius == 0:
        output = image_tensor
    elif implementation == "separable":
        output = F.pad(image_tensor, (radius, radius, 0, 0), mode="replicate")
        output = F.conv2d(output, weight_x, groups=channels)
        output = F.pad(output, (0, 0, radius, radius), mode="replicate")
        output = F.conv2d(output, weight_y, groups=channels)
    else:
        output = F.pad(
            image_tensor,
            (radius, radius, radius, radius),
            mode="replicate",
        )
        output = F.conv2d(output, weight_2d, groups=channels)
    synchronize(device)
    convolution = time.perf_counter() - started

    started = time.perf_counter()
    output_numpy = (
        output.squeeze(0)
        .permute(1, 2, 0)
        .to(device="cpu", dtype=torch.float32)
        .numpy()
    )
    synchronize(device)
    d2h = time.perf_counter() - started
    return output_numpy, (prepare_and_h2d, kernel_build, convolution, d2h)


def update_error(
    totals: TorchTotals,
    actual: np.ndarray,
    reference: np.ndarray,
) -> None:
    difference = actual.astype(np.float64, copy=False) - reference.astype(
        np.float64, copy=False
    )
    absolute = np.abs(difference)
    totals.absolute_error_sum += float(absolute.sum())
    totals.squared_error_sum += float(np.square(difference).sum())
    totals.compared_values += int(difference.size)
    totals.max_abs_error = max(totals.max_abs_error, float(absolute.max()))


def benchmark(
    *,
    cases: list[GaussianCase],
    images: list[np.ndarray | None],
    device: torch.device,
    dtype: torch.dtype,
    implementations: list[str],
    warmup: int,
) -> dict[str, object]:
    if not cases:
        raise RuntimeError("No crops triggered HaMeR Gaussian filtering")

    first_image = images[cases[0].frame_index]
    if first_image is None:
        raise RuntimeError("First benchmark frame is unreadable")
    first_bgr = np.ascontiguousarray(first_image[:, :, ::-1])
    for implementation in implementations:
        for _ in range(warmup):
            torch_gaussian(
                first_bgr,
                cases[0].sigma,
                device=device,
                dtype=dtype,
                implementation=implementation,
            )

    skimage_seconds = 0.0
    totals_by_implementation = {
        implementation: TorchTotals() for implementation in implementations
    }
    cached_frame_index = -1
    cached_bgr: np.ndarray | None = None
    for case_index, case in enumerate(cases, start=1):
        if case.frame_index != cached_frame_index:
            image_rgb = images[case.frame_index]
            if image_rgb is None:
                raise RuntimeError(f"Unreadable frame {case.frame_index}")
            cached_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
            cached_frame_index = case.frame_index
        assert cached_bgr is not None

        started = time.perf_counter()
        reference = skimage_gaussian(
            cached_bgr,
            sigma=case.sigma,
            channel_axis=2,
            preserve_range=True,
        )
        skimage_seconds += time.perf_counter() - started

        for implementation in implementations:
            actual, stage_times = torch_gaussian(
                cached_bgr,
                case.sigma,
                device=device,
                dtype=dtype,
                implementation=implementation,
            )
            totals = totals_by_implementation[implementation]
            totals.prepare_and_h2d += stage_times[0]
            totals.kernel_build += stage_times[1]
            totals.convolution += stage_times[2]
            totals.d2h += stage_times[3]
            update_error(totals, actual, reference)

        if case_index % 20 == 0 or case_index == len(cases):
            print(f"[gaussian] completed {case_index}/{len(cases)} crops", flush=True)

    implementation_reports: dict[str, object] = {}
    for implementation, totals in totals_by_implementation.items():
        resident_seconds = totals.kernel_build + totals.convolution
        implementation_reports[implementation] = {
            "total_seconds": totals.total,
            "speedup_over_skimage": (
                skimage_seconds / totals.total if totals.total else None
            ),
            "resident_seconds": resident_seconds,
            "resident_speedup_over_skimage": (
                skimage_seconds / resident_seconds if resident_seconds else None
            ),
            "prepare_and_h2d_seconds": totals.prepare_and_h2d,
            "kernel_build_seconds": totals.kernel_build,
            "convolution_seconds": totals.convolution,
            "d2h_seconds": totals.d2h,
            "mae": totals.mae,
            "rmse": totals.rmse,
            "max_abs_error": totals.max_abs_error,
        }

    return {
        "device": str(device),
        "dtype": str(dtype).removeprefix("torch."),
        "crops": len(cases),
        "sigma_min": min(case.sigma for case in cases),
        "sigma_mean": float(np.mean([case.sigma for case in cases])),
        "sigma_max": max(case.sigma for case in cases),
        "kernel_size_max": 2 * max(case.radius for case in cases) + 1,
        "skimage_seconds": skimage_seconds,
        "implementations": implementation_reports,
    }


def print_report(report: dict[str, object]) -> None:
    print("\n[gaussian] benchmark result", flush=True)
    print(
        f"  device={report['device']} dtype={report['dtype']} crops={report['crops']} "
        f"sigma={float(report['sigma_min']):.4f}..{float(report['sigma_max']):.4f} "
        f"max_kernel={report['kernel_size_max']}x{report['kernel_size_max']}",
        flush=True,
    )
    print(f"  {'skimage':>18s}: {float(report['skimage_seconds']):.3f}s", flush=True)
    for name, values in report["implementations"].items():
        print(
            f"  {('torch-' + name):>18s}: {float(values['total_seconds']):.3f}s "
            f"roundtrip_speedup={float(values['speedup_over_skimage']):.2f}x",
            flush=True,
        )
        print(
            " " * 22
            + f"resident(kernel+conv)={float(values['resident_seconds']):.3f}s "
            + f"resident_speedup={float(values['resident_speedup_over_skimage']):.2f}x",
            flush=True,
        )
        print(
            " " * 22
            + f"prepare/H2D={float(values['prepare_and_h2d_seconds']):.3f}s "
            + f"kernel={float(values['kernel_build_seconds']):.3f}s "
            + f"conv={float(values['convolution_seconds']):.3f}s "
            + f"D2H={float(values['d2h_seconds']):.3f}s",
            flush=True,
        )
        print(
            " " * 22
            + f"MAE={float(values['mae']):.8f} "
            + f"RMSE={float(values['rmse']):.8f} "
            + f"max={float(values['max_abs_error']):.8f}",
            flush=True,
        )
    print("[gaussian-json] " + json.dumps(report, sort_keys=True), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare HaMeR skimage Gaussian with manual PyTorch convolution."
    )
    parser.add_argument("--source-h5", type=Path, default=DEFAULT_SOURCE_H5)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--read-workers", type=int, default=4)
    parser.add_argument("--max-crops", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--bbox-shape", type=int, nargs=2, default=(192, 256))
    parser.add_argument("--rescale-factor", type=float, default=4.0 / 3.0)
    parser.add_argument(
        "--implementation",
        choices=("separable", "2d", "both"),
        default="separable",
    )
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--warmup", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.frames < 1:
        raise ValueError("--frames must be >= 1")
    if args.max_crops is not None and args.max_crops < 1:
        raise ValueError("--max-crops must be >= 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if not args.source_h5.is_file():
        raise FileNotFoundError(args.source_h5)

    device = resolve_device(args.device)
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    if device.type == "cpu" and dtype == torch.float16:
        raise ValueError("Use --dtype fp32 for the CPU benchmark")
    implementations = (
        ["separable", "2d"]
        if args.implementation == "both"
        else [args.implementation]
    )

    sample, _ = load_profile_sample(
        args.source_h5,
        start_frame=args.start_frame,
        frames=args.frames,
    )
    images, image_read_seconds = load_images(
        sample.image_paths,
        workers=args.read_workers,
    )
    cases = collect_cases(
        sample,
        image_size=args.image_size,
        bbox_shape=tuple(args.bbox_shape),
        rescale_factor=args.rescale_factor,
        max_crops=args.max_crops,
    )
    print(
        f"[gaussian] frames={sample.frame_count} triggered_crops={len(cases)} "
        f"image_read={image_read_seconds:.3f}s device={device}",
        flush=True,
    )
    report = benchmark(
        cases=cases,
        images=images,
        device=device,
        dtype=dtype,
        implementations=implementations,
        warmup=args.warmup,
    )
    report["source_h5"] = str(args.source_h5)
    report["frames"] = sample.frame_count
    report["image_read_seconds"] = image_read_seconds
    print_report(report)


if __name__ == "__main__":
    main()
