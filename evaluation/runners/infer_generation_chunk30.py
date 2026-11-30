#!/usr/bin/env python3
"""Run independent GenHand generation chunks and concatenate them in source C0.

The model is loaded once.  Each source sequence is split into non-overlapping
windows, every window is inferred independently, and all MANO trajectories are
transformed from the window-first camera to the source-first camera before
concatenation.  No overlap, oracle alignment, cross-fade, or GT trajectory
registration is used.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.hand_dataset import load_data  # noqa: E402
from demo.common import (  # noqa: E402
    add_sequence_batch_dim,
    compose_config,
    detach_to_cpu,
    instantiate_model,
    move_to_device,
    normalize_sample_inplace,
    sample_caption_text,
)
from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.demo import build_prediction_payload, set_seed, squeeze_prediction  # noqa: E402
from script.fuse_c0_sliding_predictions import (  # noqa: E402
    c0_orientations_to_camera,
    relax_anchor_observation_masks,
    stitch_window_prefixes,
    window_in_source_c0,
)
from script.materialize_120h5_reconstruction import (  # noqa: E402
    _write_one_window,
)
from script.render_reconstruction_sliding_c0 import source_length_and_windows  # noqa: E402


DEFAULT_CKPT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/runs/"
    "0917_sliding10_no_latentact_cfg_joint_finetune_20260917_175145/"
    "checkpoints/eval_keep/official_v7_best3/step00210000.ckpt"
)
DEFAULT_SELECTION = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_eval_data/"
    "holoassist_latentact_action_start_v1/tasks_test_official_cam_filter.json"
)
DEFAULT_BASE_MANIFEST = ROOT / (
    "eval_out_generation_metrics/genhand_continuous_vs_latentact_chunk_test8/"
    "metrics/manifest_0917_vs_latentact_chunk.json"
)
DEFAULT_OUT = ROOT / (
    "eval_out_generation_metrics/0917_step210k_chunk30_online_da3_vs_latentact"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-path", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--base-manifest", type=Path, default=DEFAULT_BASE_MANIFEST)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config-name", default="config")
    parser.add_argument("--exp")
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument(
        "--cfg-strict-text-uncond",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--scene-mode",
        choices=("online-da3-window-first", "fixed-sequence-first"),
        default="online-da3-window-first",
    )
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT / "assets/mano_v1_2")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument(
        "--allow-oracle-window-mano0",
        action="store_true",
        help=(
            "Diagnostic only: allow every later chunk to consume that H5 "
            "window's first-frame MANO condition. This is not a causal rollout."
        ),
    )
    parser.add_argument(
        "--sequence",
        type=int,
        action="append",
        help="Optional seq id filter; repeat for multiple sequences.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for path in (args.ckpt_path, args.selection, args.base_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.window_size <= 0:
        raise ValueError("--window-size must be positive")
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")
    if not args.allow_oracle_window_mano0:
        raise ValueError(
            "Chunk generation is paused because later materialized windows expose "
            "their H5 first-frame MANO as mano0. That is an oracle future anchor, "
            "not a causal online rollout. Pass --allow-oracle-window-mano0 only "
            "for an explicitly labelled diagnostic."
        )


def load_selection(path: Path, requested: list[int] | None) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Selection has no records: {path}")
    requested_set = set(requested or [])
    selected = [
        record
        for record in records
        if not requested_set or int(record["seq_id"]) in requested_set
    ]
    found = {int(record["seq_id"]) for record in selected}
    if requested_set - found:
        raise ValueError(f"Unknown requested seq ids: {sorted(requested_set - found)}")
    for record in selected:
        h5_path = Path(record["h5"]).expanduser().resolve()
        if not h5_path.is_file():
            raise FileNotFoundError(h5_path)
        record["h5"] = str(h5_path)
    return selected


def prepare_generation_sample(h5_path: Path, device: torch.device) -> tuple[dict, dict, str]:
    sample = load_data(h5_path)
    text_caption = None
    if "text_embeds" in sample:
        text_embeds = sample.pop("text_embeds")
        text_options = sample.get("text_options", [])
        if isinstance(text_options, str):
            try:
                import ast

                text_options = ast.literal_eval(text_options)
            except (ValueError, SyntaxError):
                text_options = [text_options]
        if torch.is_tensor(text_embeds) and text_embeds.ndim == 3:
            sample["text_embed"] = text_embeds[0]
            if text_options:
                text_caption = str(text_options[0])
        else:
            sample["text_embed"] = torch.zeros(77, 1024, dtype=torch.float32)

    if isinstance(sample.get("caption"), str):
        sample["caption"] = [sample["caption"]]
    normalize_sample_inplace(sample)
    if not isinstance(sample.get("has_text"), torch.Tensor):
        sample["has_text"] = torch.tensor(
            sample.get("has_text", False), dtype=torch.bool
        )
    text = text_caption or sample_caption_text(sample)
    if sample.get("text_embed") is None:
        # The frozen fair-evaluation staging files are expected to contain a
        # precomputed contact-conditioned embedding.  Refuse silent online T5
        # differences instead of encoding a different prompt here.
        raise KeyError(f"{h5_path} has no text_embed/text_embeds")
    sample["mode"] = "generation"
    batch = move_to_device(add_sequence_batch_dim(sample), device)
    return sample, batch, text


def predict_window(
    *,
    model: Any,
    h5_path: Path,
    data_dir: Path,
    device: torch.device,
) -> tuple[dict, dict]:
    sample, batch, text = prepare_generation_sample(h5_path, device)
    with torch.no_grad():
        outputs = model.predict(batch)
        prediction = build_prediction_payload(
            model,
            batch,
            outputs,
            h5_path,
            text,
            "generation",
        )
    if batch.get("_online_da3_scene_applied", False):
        prediction["scene_conditioning"] = {
            "kind": "online-da3-window-first",
            "image_locators": batch.get("scene_image_locators", []),
            "stats": batch.get("_online_da3_stats", {}),
        }
    data_dir.mkdir(parents=True, exist_ok=True)
    sample_cpu = detach_to_cpu(sample)
    prediction_cpu = squeeze_prediction(detach_to_cpu(prediction))
    torch.save(sample_cpu, data_dir / "sample.pt")
    torch.save(prediction_cpu, data_dir / "predict_output.pt")
    return sample_cpu, prediction_cpu


def load_cache(data_dir: Path) -> tuple[dict, dict]:
    return (
        torch.load(data_dir / "sample.pt", map_location="cpu", weights_only=False),
        torch.load(
            data_dir / "predict_output.pt", map_location="cpu", weights_only=False
        ),
    )


def combine_sequence(
    *,
    model: Any,
    record: dict[str, Any],
    checkpoint: Path,
    out_root: Path,
    window_size: int,
    seed: int,
    device: torch.device,
    endecoder: MANOEnDecoder,
    scene_mode: str,
    reuse: bool,
) -> dict[str, Any]:
    seq_id = int(record["seq_id"])
    source_h5 = Path(record["h5"])
    seq_root = out_root / f"seq_{seq_id}"
    combined_dir = seq_root / "generation"
    combined_prediction_path = combined_dir / "predict_output.pt"
    sequence_manifest_path = seq_root / "chunk_manifest.json"
    if reuse and combined_prediction_path.is_file() and sequence_manifest_path.is_file():
        print(f"[seq_{seq_id}] reuse {combined_prediction_path}", flush=True)
        return json.loads(sequence_manifest_path.read_text(encoding="utf-8"))

    source_length, bounds = source_length_and_windows(
        source_h5,
        window_size,
        stride=window_size,
        keep_prefix=window_size,
    )
    windows: list[dict[str, Any]] = []
    window_records: list[dict[str, Any]] = []
    first_prediction: dict | None = None
    relaxed: list[dict[str, Any]] = []
    set_seed(seed)
    sequence_start_time = time.monotonic()

    full_sample = load_data(source_h5)
    full_extrinsics = full_sample["T_w2c_raw"].float()
    if tuple(full_extrinsics.shape) != (source_length, 4, 4):
        raise ValueError(
            f"seq_{seq_id}: T_w2c_raw {tuple(full_extrinsics.shape)} does not "
            f"match ({source_length},4,4)"
        )

    for index, (start, end) in enumerate(bounds):
        label = f"w{index:04d}_s{start:06d}_e{end:06d}"
        window_h5 = seq_root / "windows_h5" / f"seq_{seq_id}_{label}.h5"
        data_dir = seq_root / "windows" / label / "generation"
        _write_one_window(
            source_h5,
            window_h5,
            source_length=source_length,
            start=start,
            end=end,
            window_index=index,
            compression="lzf",
            overwrite=not reuse,
            write_zero_text_embed=False,
            keep_text=True,
        )
        if reuse and (data_dir / "sample.pt").is_file() and (
            data_dir / "predict_output.pt"
        ).is_file():
            sample, prediction = load_cache(data_dir)
        else:
            window_start_time = time.monotonic()
            sample, prediction = predict_window(
                model=model,
                h5_path=window_h5,
                data_dir=data_dir,
                device=device,
            )
            print(
                f"[seq_{seq_id}] {label} inference "
                f"{time.monotonic() - window_start_time:.2f}s",
                flush=True,
            )
        first_prediction = first_prediction or prediction
        scene = prediction.get("scene_conditioning")
        if scene_mode == "online-da3-window-first" and not isinstance(scene, dict):
            raise RuntimeError(f"seq_{seq_id} {label}: online DA3 was not applied")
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
            relaxed.append({"window": label, "reason": str(exc)})
        windows.append(window)
        window_records.append(
            {
                "index": index,
                "start": start,
                "end": end,
                "h5": str(window_h5.resolve()),
                "prediction": str((data_dir / "predict_output.pt").resolve()),
                "scene_conditioning": scene,
            }
        )

    if first_prediction is None:
        raise RuntimeError(f"seq_{seq_id}: no windows generated")
    stitched, commitments = stitch_window_prefixes(
        windows,
        source_length,
        window_size,
        endecoder,
    )
    stitched["global_orient_c"] = c0_orientations_to_camera(
        stitched["global_orient_c0"], full_extrinsics
    )
    stitched["global_orient"] = stitched["global_orient_c"]

    combined = {
        "decode_dict": stitched,
        "text": first_prediction.get("text", ""),
        "mode": "generation",
        "sample_path": str(source_h5.resolve()),
        "sample_meta": full_sample.get("meta", {}),
        "chunk_protocol": {
            "kind": "independent_nonoverlap_concat_source_c0_v1",
            "window_size": window_size,
            "seed": seed,
            "scene_mode": scene_mode,
            "coordinate_frame": "source raw-frame-0 camera C0",
            "stitching": "direct concatenation; no overlap or cross-fade",
            "orientation_anchor": "predicted per-window camera anchor",
        },
    }
    combined_dir.mkdir(parents=True, exist_ok=True)
    torch.save(detach_to_cpu(full_sample), combined_dir / "sample.pt")
    torch.save(combined, combined_prediction_path)

    boundary_steps_mm: dict[str, list[float]] = {"left": [], "right": []}
    wrist = stitched["wrist_c0"]
    for start, _ in bounds[1:]:
        step = torch.linalg.vector_norm(wrist[start] - wrist[start - 1], dim=-1) * 1000.0
        boundary_steps_mm["left"].append(float(step[0]))
        boundary_steps_mm["right"].append(float(step[1]))
    manifest = {
        "kind": "genhand_chunk_generation_v1",
        "seq_id": seq_id,
        "source_h5": str(source_h5.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "length": source_length,
        "window_size": window_size,
        "seed": seed,
        "scene_mode": scene_mode,
        "windows": window_records,
        "commitments": commitments,
        "relaxed_pred_anchor_windows": relaxed,
        "boundary_wrist_step_mm": boundary_steps_mm,
        "combined_prediction": str(combined_prediction_path.resolve()),
        "elapsed_seconds": time.monotonic() - sequence_start_time,
    }
    sequence_manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(
        f"[seq_{seq_id}] complete: {source_length} frames, {len(bounds)} chunks, "
        f"{manifest['elapsed_seconds']:.2f}s",
        flush=True,
    )
    return manifest


def write_comparison_manifest(
    *,
    base_path: Path,
    out_path: Path,
    sequence_manifests: list[dict[str, Any]],
    window_size: int,
    scene_mode: str,
) -> None:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    predictions = {
        int(item["seq_id"]): item["combined_prediction"]
        for item in sequence_manifests
    }
    entries = []
    for entry in base["entries"]:
        condition = str(entry["condition_id"])
        seq_id = int(condition.removeprefix("seq_"))
        if seq_id not in predictions:
            continue
        current = copy.deepcopy(entry)
        if current["method"] == "genhand":
            current["method"] = "genhand_full_action"
            entries.append(current)
            chunk = copy.deepcopy(current)
            chunk["method"] = f"genhand_chunk{window_size}_online_da3"
            if scene_mode != "online-da3-window-first":
                chunk["method"] = f"genhand_chunk{window_size}_fixed_scene"
            chunk["prediction_path"] = predictions[seq_id]
            chunk.setdefault("options", {}).update(
                {
                    "evaluation_protocol": (
                        "genhand_full_vs_nonoverlap_chunk_vs_latentact_chunk_v1"
                    ),
                    "chunk_size": window_size,
                    "chunk_scene_mode": scene_mode,
                    "chunk_stitching": "direct_concat_source_c0_no_crossfade",
                }
            )
            entries.append(chunk)
        else:
            entries.append(current)
    payload = {
        **base,
        "comparison_protocol": (
            "genhand_full_vs_nonoverlap_chunk_vs_latentact_chunk_v1"
        ),
        "entries": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    validate_args(args)
    records = load_selection(args.selection, args.sequence)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    config_args = SimpleNamespace(
        ckpt_path=args.ckpt_path,
        config_name=args.config_name,
        exp=args.exp,
        mode="generation",
        disable_kp2d=False,
        reconstruction_inference_mode=None,
        scene_local_repo_path=None,
        scene_local_checkpoint_path=None,
        text_local_pretrained_path=None,
        text_cache_dir=None,
        text_local_files_only=False,
    )
    cfg = compose_config(config_args)
    cfg.model.pipeline.model_cfg.diffusion.guidance_param = args.guidance_scale
    cfg.model.pipeline.args.cfg_strict_text_uncond = args.cfg_strict_text_uncond
    online_da3_cfg = cfg.model.model_cfg.get("online_da3")
    if online_da3_cfg is None:
        raise KeyError("Resolved config has no model.model_cfg.online_da3")
    enable_da3 = args.scene_mode == "online-da3-window-first"
    online_da3_cfg.enabled = enable_da3
    online_da3_cfg.run_during_eval = enable_da3

    print(f"Checkpoint: {args.ckpt_path.resolve()}", flush=True)
    print(f"Sequences: {[int(item['seq_id']) for item in records]}", flush=True)
    print(
        f"Chunk={args.window_size}, seed={args.seed}, scene={args.scene_mode}, "
        f"CFG={args.guidance_scale}, strict_uncond={args.cfg_strict_text_uncond}",
        flush=True,
    )
    print(f"Loading model once on {device}", flush=True)
    model, _ = instantiate_model(cfg, args.ckpt_path, device)
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).eval()

    manifests = []
    for record in records:
        manifests.append(
            combine_sequence(
                model=model,
                record=record,
                checkpoint=args.ckpt_path,
                out_root=args.out_root,
                window_size=args.window_size,
                seed=args.seed,
                device=device,
                endecoder=endecoder,
                scene_mode=args.scene_mode,
                reuse=args.reuse,
            )
        )
    comparison_manifest = args.out_root / "comparison_manifest.json"
    write_comparison_manifest(
        base_path=args.base_manifest,
        out_path=comparison_manifest,
        sequence_manifests=manifests,
        window_size=args.window_size,
        scene_mode=args.scene_mode,
    )
    run_manifest = {
        "kind": "genhand_chunk_generation_run_v1",
        "checkpoint": str(args.ckpt_path.resolve()),
        "selection": str(args.selection.resolve()),
        "base_manifest": str(args.base_manifest.resolve()),
        "window_size": args.window_size,
        "seed": args.seed,
        "scene_mode": args.scene_mode,
        "guidance_scale": args.guidance_scale,
        "cfg_strict_text_uncond": args.cfg_strict_text_uncond,
        "comparison_manifest": str(comparison_manifest.resolve()),
        "sequences": manifests,
    }
    (args.out_root / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Comparison manifest: {comparison_manifest.resolve()}", flush=True)


if __name__ == "__main__":
    main()
