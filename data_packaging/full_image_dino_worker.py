#!/usr/bin/env python3
"""Serve frozen DINO patch grids to one GENHAND training rank."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
import traceback
from multiprocessing.connection import Listener
from multiprocessing import current_process
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict

from model.full_image_condition import encode_full_image_paths
from model.full_image_feature_prefetch import (
    DEFAULT_AUTHKEY,
    FullImageFeatureLRU,
    FullImageFeatureSidecar,
    feature_cache_namespace,
)
from script.config_utils import maybe_merge_experiment_config, maybe_merge_local_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--socket-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--transfer-dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
    )
    parser.add_argument(
        "--cache-max-gib",
        type=float,
        default=0.0,
        help="Fallback producer-local RAM LRU size when no sidecar path is set",
    )
    parser.add_argument(
        "--sidecar-path",
        type=Path,
        default=None,
        help="Persistent LMDB sidecar shared by the DINO producers",
    )
    parser.add_argument(
        "--sidecar-map-gib",
        type=float,
        default=512.0,
        help="LMDB address-space ceiling; disk allocation grows only on writes",
    )
    return parser.parse_args()


def load_config(exp: str):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT_DIR / "conf")):
        cfg = compose(config_name="config")
    cfg = maybe_merge_local_config(cfg)
    return maybe_merge_experiment_config(cfg, exp)


def transfer_dtype(name: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[name]


def encode_request(
    request,
    *,
    rgb_encoder,
    feature_dim: int,
    cfg,
    device,
    dtype,
    feature_cache: FullImageFeatureLRU,
):
    started = time.perf_counter()
    requested_mask = torch.as_tensor(
        request["requested_mask"], device="cpu", dtype=torch.bool
    )
    if requested_mask.ndim != 2:
        raise ValueError(
            f"Expected requested_mask shape (B,L), got {tuple(requested_mask.shape)}"
        )
    batch_size, seq_len = requested_mask.shape
    image_paths = request["image_paths"]
    if len(image_paths) != batch_size:
        raise ValueError("image_paths and requested_mask batch sizes do not match")

    missing_image_policy = str(cfg.get("missing_image_policy", "error")).lower()
    if missing_image_policy == "mask":
        missing_image_policy = "zero"
    if missing_image_policy not in {"error", "zero"}:
        raise ValueError(
            "missing_image_policy must be 'error' or 'zero', "
            f"got {missing_image_policy!r}"
        )

    output_grid = tuple(int(v) for v in cfg.get("spatial_grid", [4, 4]))
    patch_tokens = torch.zeros(
        batch_size,
        seq_len,
        output_grid[0] * output_grid[1],
        feature_dim,
        dtype=dtype,
        device="cpu",
    )
    encoded_mask = torch.zeros_like(requested_mask, dtype=torch.bool)
    image_sizes = torch.zeros(batch_size, seq_len, 2, dtype=torch.float32)

    # Preserve first-seen order and encode every unique locator at most once,
    # even when overlapping clips repeat a frame inside the same request.
    positions_by_locator: dict[str, list[tuple[int, int]]] = {}
    for batch_index, sequence in enumerate(image_paths):
        if isinstance(sequence, (str, bytes)):
            raise TypeError("Expected one full-image locator per frame")
        for frame_index in range(seq_len):
            if not bool(requested_mask[batch_index, frame_index]):
                continue
            raw_locator = sequence[frame_index] if frame_index < len(sequence) else None
            locator = "" if raw_locator is None else str(raw_locator).strip()
            if not locator:
                if missing_image_policy == "error":
                    raise FileNotFoundError(
                        f"Missing full-image locator at batch={batch_index}, "
                        f"frame={frame_index}"
                    )
                continue
            positions_by_locator.setdefault(locator, []).append(
                (batch_index, frame_index)
            )

    def fill_positions(
        positions: list[tuple[int, int]],
        feature: torch.Tensor,
        image_size: tuple[float, float],
    ) -> None:
        for batch_index, frame_index in positions:
            patch_tokens[batch_index, frame_index].copy_(feature)
            encoded_mask[batch_index, frame_index] = True
            image_sizes[batch_index, frame_index, 0] = image_size[0]
            image_sizes[batch_index, frame_index, 1] = image_size[1]

    miss_locators: list[str] = []
    cache_hit_unique = 0
    cache_hit_frames = 0
    cached_locators = feature_cache.get_many(list(positions_by_locator))
    for locator, positions in positions_by_locator.items():
        cached = cached_locators.get(locator)
        if cached is None:
            miss_locators.append(locator)
            continue
        feature, image_size = cached
        fill_positions(positions, feature, image_size)
        cache_hit_unique += 1
        cache_hit_frames += len(positions)

    encoded_miss_unique = 0
    cache_entries_to_write = []
    if miss_locators:
        miss_tokens, miss_mask, miss_sizes = encode_full_image_paths(
            [miss_locators],
            torch.ones(1, len(miss_locators), device=device, dtype=torch.bool),
            rgb_encoder=rgb_encoder,
            feature_dim=feature_dim,
            input_size=tuple(int(v) for v in cfg.get("input_size", [224, 224])),
            output_grid=output_grid,
            encoder_batch_size=int(cfg.get("encoder_batch_size", 16)),
            amp_dtype=str(cfg.get("amp_dtype", "inherit")),
            missing_image_policy=missing_image_policy,
            video_decoder_threads=int(cfg.get("video_decoder_threads", 1)),
            video_open_retries=int(cfg.get("video_open_retries", 3)),
            video_retry_delay_seconds=float(
                cfg.get("video_retry_delay_seconds", 0.25)
            ),
            decode_workers=int(cfg.get("decode_workers", 1)),
            video_decode_group_size=int(cfg.get("video_decode_group_size", 16)),
        )
        miss_tokens = miss_tokens.to(device="cpu", dtype=dtype)
        miss_mask = miss_mask.to(device="cpu")
        miss_sizes = miss_sizes.to(device="cpu", dtype=torch.float32)
        for miss_index, locator in enumerate(miss_locators):
            if not bool(miss_mask[0, miss_index]):
                continue
            feature = miss_tokens[0, miss_index]
            image_size = (
                float(miss_sizes[0, miss_index, 0].item()),
                float(miss_sizes[0, miss_index, 1].item()),
            )
            cache_entries_to_write.append((locator, feature, image_size))
            fill_positions(positions_by_locator[locator], feature, image_size)
            encoded_miss_unique += 1
        cache_write_unique = feature_cache.put_many(cache_entries_to_write)
    else:
        cache_write_unique = 0

    source_sizes = request.get("source_image_sizes")
    if source_sizes is not None:
        source_sizes = torch.as_tensor(
            source_sizes, device="cpu", dtype=torch.float32
        )
        valid = (
            torch.isfinite(source_sizes).all(dim=-1)
            & (source_sizes > 0).all(dim=-1)
        )
        image_sizes = torch.where(
            (encoded_mask & valid)[..., None], source_sizes, image_sizes
        )

    # CPU shared storage avoids serializing a 100+ MiB feature tensor through
    # the Unix socket. The training process maps it and Lightning performs the
    # normal host-to-training-GPU copy.
    patch_tokens = patch_tokens.contiguous()
    encoded_mask = encoded_mask.contiguous()
    image_sizes = image_sizes.contiguous()
    patch_tokens.share_memory_()
    encoded_mask.share_memory_()
    image_sizes.share_memory_()
    return {
        "patch_tokens": patch_tokens,
        "encoded_mask": encoded_mask,
        "image_sizes": image_sizes,
        "worker_seconds": time.perf_counter() - started,
        "request_unique_locators": len(positions_by_locator),
        "request_deduplicated_frames": max(
            int(requested_mask.sum().item()) - len(positions_by_locator), 0
        ),
        "cache_hit_unique": cache_hit_unique,
        "cache_hit_frames": cache_hit_frames,
        "cache_miss_unique": len(miss_locators),
        "encoded_miss_unique": encoded_miss_unique,
        "cache_write_unique": cache_write_unique,
        "cache_entries": len(feature_cache),
        "cache_gib": feature_cache.current_bytes / 1024**3,
        "cache_storage": feature_cache.storage_kind,
    }


def main() -> None:
    args = parse_args()
    if args.cache_max_gib < 0:
        raise ValueError("--cache-max-gib must be non-negative")
    if args.sidecar_map_gib <= 0:
        raise ValueError("--sidecar-map-gib must be positive")
    current_process().authkey = DEFAULT_AUTHKEY
    if not torch.cuda.is_available():
        raise RuntimeError("The DINO worker requires CUDA")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    cfg = load_config(args.exp)
    full_cfg = cfg.model.model_cfg.get("full_image_condition") or {}
    if not bool(full_cfg.get("enabled", False)):
        raise ValueError("The selected experiment has no full-image condition")

    # Consumer configs deliberately skip DINO construction. Force it back on
    # only inside the dedicated producer process.
    scene_cfg = cfg.model.pipeline.scene_encoder
    with open_dict(scene_cfg):
        scene_cfg.load_dinov2 = True
    scene_encoder = instantiate(scene_cfg).to(device).eval()
    rgb_encoder = scene_encoder.rgb_encoder
    feature_dim = int(scene_encoder.dinov2_dim)
    output_grid = tuple(int(v) for v in full_cfg.get("spatial_grid", [4, 4]))
    dtype = transfer_dtype(args.transfer_dtype)
    if args.sidecar_path is not None:
        feature_cache = FullImageFeatureSidecar(
            args.sidecar_path,
            feature_shape=(output_grid[0] * output_grid[1], feature_dim),
            dtype=dtype,
            namespace=feature_cache_namespace(
                scene_cfg, full_cfg, args.transfer_dtype
            ),
            map_size_bytes=int(args.sidecar_map_gib * 1024**3),
        )
    else:
        feature_cache = FullImageFeatureLRU(int(args.cache_max_gib * 1024**3))

    socket_path = args.socket_path.expanduser().resolve()
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists():
        socket_path.unlink()

    def request_stop(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    listener = Listener(str(socket_path), family="AF_UNIX", authkey=DEFAULT_AUTHKEY)
    print(
        f"[dino-worker] ready socket={socket_path} device={device} "
        f"transfer_dtype={args.transfer_dtype} cache={feature_cache.storage_kind} "
        f"cache_location={getattr(feature_cache, 'path', 'process-ram')}",
        flush=True,
    )
    request_count = 0
    try:
        while True:
            connection = listener.accept()
            try:
                request = connection.recv()
                try:
                    response = encode_request(
                        request,
                        rgb_encoder=rgb_encoder,
                        feature_dim=feature_dim,
                        cfg=full_cfg,
                        device=device,
                        dtype=dtype,
                        feature_cache=feature_cache,
                    )
                    request_count += 1
                    if request_count <= 5 or request_count % 10 == 0:
                        print(
                            f"[dino-worker] request={request_count} "
                            f"unique={response['request_unique_locators']} "
                            f"cache_hits={response['cache_hit_unique']} "
                            f"misses={response['cache_miss_unique']} "
                            f"writes={response['cache_write_unique']} "
                            f"entries={response['cache_entries']} "
                            f"cache_gib={response['cache_gib']:.3f} "
                            f"seconds={response['worker_seconds']:.3f}",
                            flush=True,
                        )
                except Exception:
                    response = {"error": traceback.format_exc()}
                connection.send(response)
            except (EOFError, BrokenPipeError, ConnectionResetError):
                pass
            finally:
                connection.close()
    finally:
        listener.close()
        feature_cache.close()
        try:
            socket_path.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
