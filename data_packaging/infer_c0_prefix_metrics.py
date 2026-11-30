#!/usr/bin/env python3
"""Infer dense C0 windows once and materialize keep-prefix metric caches.

This metrics-only runner keeps one checkpoint resident while processing many
windows. A dense step of two supplies the exact window subsets needed by
keep-prefix 2, 4, and 8 without repeating model inference.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.hand_dataset import load_data  # noqa: E402
from demo.common import (  # noqa: E402
    add_batch_dim,
    compose_config,
    detach_to_cpu,
    instantiate_model,
    move_to_device,
    normalize_sample_inplace,
)
from script.demo import (  # noqa: E402
    apply_visual_sidecar,
    build_prediction_payload,
    resolve_visual_sidecar,
    set_seed,
    squeeze_prediction,
)
from script.fuse_c0_sliding_predictions import (  # noqa: E402
    c0_orientations_to_camera,
    relax_anchor_observation_masks,
    stitch_window_prefixes,
    window_in_source_c0,
)
from script.materialize_120h5_reconstruction import (  # noqa: E402
    _relative_output_path,
    _write_one_window,
)
from script.render_reconstruction_sliding_c0 import (  # noqa: E402
    source_length_and_windows,
    window_label,
)
from model.mano_endecoder import MANOEnDecoder  # noqa: E402


def parse_int_list(value: str) -> list[int]:
    try:
        result = [int(item) for item in value.replace(",", " ").split()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("values must be positive")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--h5-path", type=Path, action="append", required=True)
    parser.add_argument(
        "--seq-out-dir",
        type=Path,
        action="append",
        required=True,
        help="Sequence output matching each --h5-path.",
    )
    parser.add_argument("--visual-sidecar-root", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--dense-step", type=int, default=2)
    parser.add_argument("--keep-prefixes", type=parse_int_list, default=[2, 4, 8])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config-name", default="config")
    parser.add_argument("--exp")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--reuse-window-inference", action="store_true")
    parser.add_argument("--reuse-prefix-caches", action="store_true")
    parser.add_argument(
        "--scene-mode",
        choices=("fixed-sequence-first", "online-da3-window-first"),
        default="fixed-sequence-first",
        help=(
            "Scene conditioning source. The DA3 mode rebuilds scene_* from "
            "image_paths[0] of every materialized window."
        ),
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if len(args.h5_path) != len(args.seq_out_dir):
        raise ValueError("--h5-path and --seq-out-dir counts must match")
    if not args.ckpt_path.is_file():
        raise FileNotFoundError(args.ckpt_path)
    if not args.visual_sidecar_root.is_dir():
        raise FileNotFoundError(args.visual_sidecar_root)
    if args.window_size <= 0 or args.dense_step <= 0:
        raise ValueError("window-size and dense-step must be positive")
    if any(prefix > args.window_size for prefix in args.keep_prefixes):
        raise ValueError("keep-prefixes cannot exceed window-size")
    if any(prefix % args.dense_step for prefix in args.keep_prefixes):
        raise ValueError("every keep-prefix must be divisible by dense-step")
    for path in args.h5_path:
        if not path.is_file():
            raise FileNotFoundError(path)
    for out_dir in args.seq_out_dir:
        full_cache = out_dir / ".work" / "reconstruction"
        if not (full_cache / "sample.pt").is_file() or not (
            full_cache / "predict_output.pt"
        ).is_file():
            raise FileNotFoundError(f"Missing full-sequence cache: {full_cache}")


def load_pt(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def prepare_window_sample(
    h5_path: Path,
    visual_sidecar_root: Path,
    device: torch.device,
) -> tuple[dict, dict]:
    sample = load_data(h5_path)
    sidecar = resolve_visual_sidecar(visual_sidecar_root, h5_path, sample)
    apply_visual_sidecar(sample, sidecar)

    if "text_embeds" in sample:
        text_embeds = sample.pop("text_embeds")
        if torch.is_tensor(text_embeds) and text_embeds.ndim == 3:
            sample["text_embed"] = text_embeds[0]
    if isinstance(sample.get("caption"), str):
        sample["caption"] = [sample["caption"]]
    normalize_sample_inplace(sample)
    if not isinstance(sample.get("has_text"), torch.Tensor):
        sample["has_text"] = torch.tensor(False, dtype=torch.bool)
    if sample.get("text_embed") is None:
        sample["text_embed"] = torch.zeros(77, 1024, dtype=torch.float32)
    sample["caption"] = [""]
    sample["has_text"] = torch.tensor(False, dtype=torch.bool)
    sample.setdefault("mask", {})["has_text"] = False
    sample["mode"] = "reconstruction"

    batch = add_batch_dim(sample)
    # add_batch_dim intentionally preserves Python lists. Online frontends,
    # however, consume image_paths as B x L, so explicitly add B=1 here.
    if isinstance(sample.get("image_paths"), (list, tuple)):
        batch["image_paths"] = [list(sample["image_paths"])]
    length = batch.get("length")
    if isinstance(length, int):
        batch["length"] = torch.tensor([length], dtype=torch.long)
    elif isinstance(length, torch.Tensor) and length.ndim == 0:
        batch["length"] = length.unsqueeze(0)
    return sample, move_to_device(batch, device)


def predict_window(
    *,
    model,
    h5_path: Path,
    data_dir: Path,
    visual_sidecar_root: Path,
    device: torch.device,
    seed: int,
) -> None:
    sample, batch = prepare_window_sample(h5_path, visual_sidecar_root, device)
    set_seed(seed)
    with torch.no_grad():
        outputs = model.predict(batch)
        prediction = build_prediction_payload(
            model,
            batch,
            outputs,
            h5_path,
            "",
            "reconstruction",
        )
    if batch.get("_online_da3_scene_applied", False):
        prediction["scene_conditioning"] = {
            "kind": "online-da3-window-first",
            "image_locators": batch.get("scene_image_locators", []),
            "stats": batch.get("_online_da3_stats", {}),
        }
    data_dir.mkdir(parents=True, exist_ok=True)
    torch.save(sample, data_dir / "sample.pt")
    torch.save(
        squeeze_prediction(detach_to_cpu(prediction)),
        data_dir / "predict_output.pt",
    )


def dense_window_caches(
    *,
    model,
    source_h5: Path,
    seq_out_dir: Path,
    visual_sidecar_root: Path,
    window_size: int,
    dense_step: int,
    device: torch.device,
    seed: int,
    reuse: bool,
    cache_suffix: str,
) -> tuple[int, dict[int, Path]]:
    source_length, bounds = source_length_and_windows(
        source_h5,
        window_size,
        stride=dense_step,
        keep_prefix=dense_step,
    )
    dataset_name = source_h5.parent.parent.name
    h5_output_root = seq_out_dir / ".work" / "sliding_h5"
    windows_work_root = (
        seq_out_dir
        / ".work"
        / f"sliding_windows_dense{dense_step}{cache_suffix}"
    )
    cache_by_start: dict[int, Path] = {}
    for index, (start, end) in enumerate(bounds):
        label = window_label(index, start, end)
        window_h5 = _relative_output_path(
            source_h5,
            source_h5.parent.parent,
            h5_output_root,
            index,
            start,
            end,
            dataset_name,
        )
        data_dir = windows_work_root / label / "reconstruction"
        cache_by_start[start] = data_dir
        complete = (data_dir / "sample.pt").is_file() and (
            data_dir / "predict_output.pt"
        ).is_file()
        if reuse and complete:
            continue
        _write_one_window(
            source_h5,
            window_h5,
            source_length=source_length,
            start=start,
            end=end,
            window_index=index,
            compression="lzf",
            overwrite=True,
            write_zero_text_embed=True,
            keep_text=False,
        )
        window_start_time = time.monotonic()
        predict_window(
            model=model,
            h5_path=window_h5,
            data_dir=data_dir,
            visual_sidecar_root=visual_sidecar_root,
            device=device,
            seed=seed,
        )
        print(
            f"[{source_h5.stem}] window {index + 1}/{len(bounds)} "
            f"[{start},{end}) {time.monotonic() - window_start_time:.2f}s",
            flush=True,
        )
    return source_length, cache_by_start


def write_prefix_cache(
    *,
    seq_out_dir: Path,
    source_h5: Path,
    cache_by_start: dict[int, Path],
    source_length: int,
    window_size: int,
    prefix: int,
    endecoder,
    reuse: bool,
    cache_suffix: str,
    scene_mode: str,
) -> Path:
    out_dir = (
        seq_out_dir
        / ".work"
        / f"sliding_c0_prefix{prefix}{cache_suffix}_prediction"
    )
    complete = (out_dir / "sample.pt").is_file() and (
        out_dir / "predict_output.pt"
    ).is_file()
    if reuse and complete:
        return out_dir

    full_data_dir = seq_out_dir / ".work" / "reconstruction"
    full_sample = load_pt(full_data_dir / "sample.pt")
    full_prediction = load_pt(full_data_dir / "predict_output.pt")
    full_extrinsics = full_sample["T_w2c_raw"].float()
    _, bounds = source_length_and_windows(
        source_h5,
        window_size,
        stride=prefix,
        keep_prefix=prefix,
    )

    windows = []
    relaxed = []
    for start, _ in bounds:
        data_dir = cache_by_start[start]
        sample = load_pt(data_dir / "sample.pt")
        prediction = load_pt(data_dir / "predict_output.pt")
        try:
            window = window_in_source_c0(
                sample,
                prediction,
                full_extrinsics,
                endecoder,
                anchor_source="pred",
            )
        except RuntimeError as exc:
            if "No valid predicted camera anchor" not in str(exc):
                raise
            window = window_in_source_c0(
                relax_anchor_observation_masks(sample),
                prediction,
                full_extrinsics,
                endecoder,
                anchor_source="pred",
            )
            relaxed.append({"start": int(window["start"]), "reason": str(exc)})
        windows.append(window)

    stitched, commitments = stitch_window_prefixes(
        windows,
        source_length,
        prefix,
        endecoder,
    )
    output_prediction = copy.deepcopy(full_prediction)
    decode = output_prediction["decode_dict"]
    for key in (
        "hand_pose",
        "betas",
        "global_orient_c0",
        "delta_global_orient_prev",
        "transl_c0",
    ):
        decode[key] = stitched[key]
    decode["global_orient_c"] = c0_orientations_to_camera(
        stitched["global_orient_c0"],
        full_extrinsics,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(full_sample, out_dir / "sample.pt")
    torch.save(output_prediction, out_dir / "predict_output.pt")
    manifest = {
        "kind": "keep-prefix-c0-metric-cache",
        "source_h5": str(source_h5.resolve()),
        "full_data_dir": str(full_data_dir.resolve()),
        "source_length": source_length,
        "window_size": window_size,
        "keep_prefix": prefix,
        "scene_mode": scene_mode,
        "commitments": commitments,
        "relaxed_pred_anchor_windows": relaxed,
        "coordinate_frame": "source raw-frame-0 camera C0",
    }
    (out_dir / "fusion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_dir


def main() -> None:
    args = parse_args()
    validate_args(args)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    config_args = SimpleNamespace(
        ckpt_path=args.ckpt_path,
        config_name=args.config_name,
        exp=args.exp,
        mode="reconstruction",
        disable_kp2d=False,
        reconstruction_inference_mode="regression",
        scene_local_repo_path=None,
        scene_local_checkpoint_path=None,
        text_local_pretrained_path=None,
        text_cache_dir=None,
        text_local_files_only=False,
    )
    cfg = compose_config(config_args)
    cache_suffix = ""
    if args.scene_mode == "online-da3-window-first":
        online_da3_cfg = cfg.model.model_cfg.get("online_da3")
        if online_da3_cfg is None:
            raise KeyError("Resolved model config has no online_da3 section")
        online_da3_cfg.enabled = True
        online_da3_cfg.run_during_eval = True
        cache_suffix = "_da3local"
        print(
            "Scene mode: online DA3 from each window's image_paths[0]",
            flush=True,
        )
    else:
        print("Scene mode: fixed source-sequence frame 0", flush=True)
    print(f"Loading model once on {device}: {args.ckpt_path}", flush=True)
    model, _ = instantiate_model(cfg, args.ckpt_path, device)
    metric_endecoder = MANOEnDecoder(
        mano_assets_root=args.mano_assets_root
    ).eval()

    for source_h5, seq_out_dir in zip(args.h5_path, args.seq_out_dir, strict=True):
        sequence_start = time.monotonic()
        source_length, cache_by_start = dense_window_caches(
            model=model,
            source_h5=source_h5,
            seq_out_dir=seq_out_dir,
            visual_sidecar_root=args.visual_sidecar_root,
            window_size=args.window_size,
            dense_step=args.dense_step,
            device=device,
            seed=args.seed,
            reuse=args.reuse_window_inference,
            cache_suffix=cache_suffix,
        )
        for prefix in args.keep_prefixes:
            out_dir = write_prefix_cache(
                seq_out_dir=seq_out_dir,
                source_h5=source_h5,
                cache_by_start=cache_by_start,
                source_length=source_length,
                window_size=args.window_size,
                prefix=prefix,
                endecoder=metric_endecoder,
                reuse=args.reuse_prefix_caches,
                cache_suffix=cache_suffix,
                scene_mode=args.scene_mode,
            )
            print(f"[{source_h5.stem}] prefix{prefix}: {out_dir}", flush=True)
        print(
            f"[{source_h5.stem}] complete in "
            f"{(time.monotonic() - sequence_start) / 60.0:.2f} min",
            flush=True,
        )


if __name__ == "__main__":
    main()
