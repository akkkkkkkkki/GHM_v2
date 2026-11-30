#!/usr/bin/env python3
"""Paired reconstruction CFG/step sweep on frozen HOT3D common70 inputs.

Default action is a read-only preflight. Inference and scoring are explicit.
All scores use the existing official-v7 scorer and shared-detector hand frames.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WORKSPACE = ROOT.parent
RUN_NAME = "0912_xperience_holoassist_mlp8_20260912_230302"
RUN = WORKSPACE / "outputs/runs" / RUN_NAME
SHARED = WORKSPACE / "outputs/shared_detector_eval"


def signature(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def variants(scales, steps, seeds, legacy):
    rows = [{"name": "regression", "method": "regression", "scale": None,
             "steps": 1, "seed": None, "single_step_timestep": None}]
    for scale in scales:
        for step in steps:
            for seed in seeds:
                name = f"cfg{scale:g}_ddim{step}_seed{seed}"
                rows.append({"name": name, "method": "diffusion", "scale": scale,
                             "steps": step, "seed": seed, "single_step_timestep": 999 if step == 1 else None})
        if legacy:
            for seed in seeds:
                rows.append({"name": f"cfg{scale:g}_ddim1_legacy_t0_seed{seed}",
                             "method": "diffusion", "scale": scale, "steps": 1,
                             "seed": seed, "single_step_timestep": 0})
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["dry-run", "infer", "score", "summary", "all"], nargs="?", default="dry-run")
    parser.add_argument("--ckpt", type=Path, default=RUN / "auto_eval/best_keeper_official_v7/candidates/step00350000.ckpt")
    parser.add_argument("--source-root", type=Path, default=SHARED / "eval_out/shared_detector_runs" / f"{RUN_NAME}__step00350000__hot3d_common70/hot3d/test")
    parser.add_argument("--v7-root", type=Path, default=WORKSPACE / "gen_hand_offline_data/gen_hand/mano_hand_transl_v7/hot3d/test")
    parser.add_argument("--output-root", type=Path, default=ROOT / "ccfa-workfiles/experiments/hot3d-common70-cfg-ddim")
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0])
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 5, 10, 25, 50, 100])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234])
    parser.add_argument("--legacy-one-step", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--metric-device", default="cpu")
    args = parser.parse_args()
    for key in ("ckpt", "source_root", "v7_root", "output_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if any(not math.isfinite(s) or s < 0 for s in args.scales):
        parser.error("scales must be finite and nonnegative")
    if any(s < 1 or s > 1000 for s in args.steps):
        parser.error("steps must lie in 1..1000")
    if any(s < 0 or s >= 2**31 for s in args.seeds):
        parser.error("seeds must lie in 0..2**31-1")
    for key in ("scales", "steps", "seeds"):
        setattr(args, key, list(dict.fromkeys(getattr(args, key))))
    return args


def preflight(args):
    from omegaconf import OmegaConf
    from demo.common import find_resolved_config_for_checkpoint
    from script.eval_metrics.eval_hot3d_common70 import discover_common_clips, selection_sha256
    from script.eval_metrics.inference_cache import inference_code_fingerprint
    from model.diffusion_utils.respace import space_timesteps

    if not args.ckpt.is_file():
        raise FileNotFoundError(args.ckpt)
    config_path = find_resolved_config_for_checkpoint(args.ckpt)
    if config_path is None:
        raise ValueError("Checkpoint must have its saved resolved_config.yaml")
    cfg = OmegaConf.load(config_path)
    pipeline = cfg.model.pipeline
    if not {"regression", "diffusion"}.issubset(set(cfg.model.model_cfg.train_modes)):
        raise ValueError("Choose a checkpoint trained with both regression and diffusion")
    if not pipeline.args.get("use_cfg_sampler_for_gen", False):
        raise ValueError("Checkpoint does not enable the CFG sampling branch")
    if pipeline.model_cfg.diffusion.sampler != "ddim" or float(pipeline.model_cfg.diffusion.ddim_eta) != 0:
        raise ValueError("This paired sweep requires DDIM eta=0")
    if pipeline.args.get("force_zero_noise", False):
        raise ValueError("This sweep requires noise initialization")
    clips = discover_common_clips(args.v7_root.parent.parent)
    source_seqs = {p.name.removeprefix("seq_") for p in args.source_root.glob("seq_*") if p.is_dir()}
    if source_seqs != {c.seq for c in clips}:
        raise ValueError("Frozen source sequence directories differ from common70")
    samples = []
    for clip in clips:
        source = args.source_root / f"seq_{clip.seq}" / "inputs/detector/sample.pt"
        if not source.is_file():
            raise FileNotFoundError(source)
        samples.append({"seq": clip.seq, "input": signature(source), "gt": signature(clip.path)})
    rows = variants(args.scales, args.steps, args.seeds, args.legacy_one_step)
    for row in rows:
        row["sampling_timesteps"] = (
            [999] if row["method"] == "regression" else
            [row["single_step_timestep"]] if row["steps"] == 1 else
            sorted(space_timesteps(1000, str(row["steps"])), reverse=True)
        )
    manifest = {
        "checkpoint": signature(args.ckpt), "resolved_config": signature(config_path),
        "selection_sha256": selection_sha256(clips), "sequences": len(clips),
        "frames": sum(c.length for c in clips), "samples": samples, "variants": rows,
        "protocol": "common70 official-v7 GT, frozen shared-detector hand frames, original camera conditions",
        "regression_input_type": pipeline.args.regression_input_type,
        "saved_guidance_param": float(pipeline.model_cfg.diffusion.guidance_param),
        "ddim_eta": 0.0, "cfg_consistent_uncond_features": bool(pipeline.args.get("cfg_consistent_uncond_features", False)),
        "seed_protocol": "For each diffusion base seed and clip, use base_seed + integer seq across all scales and steps; regression uses its existing deterministic seed=17.",
        "code": inference_code_fingerprint("script/eval_metrics/eval_common70_cfg_ddim.py", extra_relative_paths=(
            "script/eval_metrics/diffusion_steps.py", "script/eval_metrics/direct_regression.py",
            "script/eval_metrics/full_image_eval.py", "script/eval_metrics/rescore_hot3d333_official_v7.py")),
    }
    return manifest


def infer(args, manifest):
    import torch
    from demo.common import compose_config, instantiate_model
    from script.eval_metrics.direct_regression import run_one as regression
    from script.eval_metrics.diffusion_steps import configure_model_diffusion_steps, run_one as diffusion
    from script.eval_metrics.eval_reconstruction_ablation import (
        ablation_cache_current, write_ablation_inference_meta,
    )
    from script.eval_metrics.full_image_eval import EvaluationFullImageFrontend
    import time

    # Use the same local encoders and feature frontend as the common70 evaluator.
    config_args = argparse.Namespace(
        exp=None, ckpt_path=args.ckpt, disable_kp2d=False,
        scene_local_repo_path=str(ROOT / "checkpoint/dinov2"),
        scene_local_checkpoint_path=str(ROOT / "checkpoint/dinov2_vitl14_pretrain.pth"),
        text_local_pretrained_path=str(ROOT / "checkpoint/models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"),
        text_cache_dir=str(ROOT / "checkpoint"), text_local_files_only=True,
    )
    cfg = compose_config(config_args)
    device = torch.device(args.device)
    model, _ = instantiate_model(cfg, args.ckpt, device)
    frontend = EvaluationFullImageFrontend(cfg.model.model_cfg.get("full_image_condition", {}),
        cfg.model.pipeline.scene_encoder, SHARED / "eval_out/full_image_eval/v1")
    for row in manifest["variants"]:
        if row["method"] == "diffusion":
            model.pipeline.diffusion.model_cfg.diffusion.guidance_param = row["scale"]
            configure_model_diffusion_steps(model, row["steps"], single_step_timestep=row["single_step_timestep"])
            actual = list(reversed(model.pipeline.diffusion.test_diffusion.timestep_map))
            if actual != row["sampling_timesteps"]:
                raise RuntimeError(f"Sampler schedule mismatch: {actual} != {row['sampling_timesteps']}")
        for i, sample in enumerate(manifest["samples"], 1):
            data_dir = Path(sample["input"]["path"]).parent
            output = args.output_root / "predictions" / row["name"] / f"seq_{sample['seq']}"
            identity = {"checkpoint": manifest["checkpoint"], "resolved_config": manifest["resolved_config"],
                        "sample": sample["input"], "variant": row, "code": manifest["code"]}
            if ablation_cache_current(output, identity, force=False):
                print(f"[{row['name']} {i}/70] reuse {output}", flush=True)
                continue
            started = time.perf_counter()
            if row["method"] == "regression":
                regression(model, data_dir, output, device, None, checkpoint_path=args.ckpt, full_image_frontend=frontend)
            else:
                case_seed = (row["seed"] + int(sample["seq"])) % (2**31)
                diffusion(model, data_dir, output, device, None, "reconstruction", row["steps"], case_seed,
                          checkpoint_path=args.ckpt, full_image_frontend=frontend)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            write_ablation_inference_meta(output, identity=identity, elapsed_seconds=time.perf_counter()-started, length=150)
            print(f"[{row['name']} {i}/70] complete", flush=True)


def score_command(args, row, samples):
    command = [sys.executable, str(ROOT / "script/eval_metrics/rescore_hot3d333_official_v7.py"),
               "--selection", "common70", "--method", "ours", "--device", args.metric_device,
               "--v7-root", str(args.v7_root), "--run-root", str(args.source_root),
               "--common70-root", str(args.source_root),
               "--ours-prediction-root", str(args.output_root / "predictions" / row["name"]),
               "--output-root", str(args.output_root / "metrics" / row["name"]),
               "--gt-cache-root", str(SHARED / "hot3d333_official_v7/official_gt_geometry"), "--force"]
    for sample in samples:
        command.extend(["--seq", sample["seq"]])
    return command


def summarize(args, manifest):
    keys = ["mpjpe_abs_mm", "mpjpe_root_relative_mm", "pa_mpjpe_mm", "w_mpjpe_mm", "wa_mpjpe_mm", "cam_accel_error_mps2"]
    output_rows = []
    lines = ["# HOT3D common70: reconstruction CFG × DDIM", "",
             f"Checkpoint: `{args.ckpt}`", "",
             "Official-v7 GT; identical frozen detector inputs and scoring masks. Errors decrease with better predictions.", "",
             "DDIM-1 uses t=999; legacy_t0 rows retain the old t=0/noise mismatch. Regression uses deterministic seed=17; diffusion seeds are paired across CFG/steps.", "",
             "| Variant | MPJPE mm | Root mm | PA mm | W mm | WA mm | Accel m/s² |", "|---|---:|---:|---:|---:|---:|---:|"]
    reference_support = None
    for row in manifest["variants"]:
        path = args.output_root / "metrics" / row["name"] / "ours_common70.json"
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete sweep: {path}")
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["completed_sequences"] != 70 or report["expected_sequences"] != 70:
            raise ValueError(f"Incomplete common70 coverage: {path}")
        expected_seqs = {s["seq"] for s in manifest["samples"]}
        if set(report["seqs"]) != expected_seqs:
            raise ValueError(f"Different common70 sequence selection: {path}")
        support = sorted((str(r["seq"]), r["valid_hand_frames"], r["protocol_valid_hand_frames"])
                         for r in report["per_seq"])
        if reference_support is None:
            reference_support = support
        elif support != reference_support:
            raise ValueError(f"Per-sequence evaluation support differs: {path}")
        metrics = report["aggregate"]
        if any(not math.isfinite(float(metrics[k])) for k in keys):
            raise ValueError(f"Nonfinite metric: {path}")
        lines.append("| " + row["name"] + " | " + " | ".join(f"{metrics[k]:.4f}" for k in keys) + " |")
        output_rows.append({**row, "report": str(path), "aggregate": metrics, "per_hand": report["per_hand"]})
    save_json(args.output_root / "summary.json", {"manifest": str(args.output_root / "manifest.json"), "results": output_rows})
    (args.output_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    args = parse_args()
    manifest = preflight(args)
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("samples", "code")}, indent=2), flush=True)
    if args.action == "dry-run":
        print("Preflight passed; no inference, scoring, or files written.")
        return
    path = args.output_root / "manifest.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != manifest:
            raise ValueError("Existing manifest differs; use a separate --output-root to preserve the prior experiment")
    elif args.action in ("score", "summary"):
        raise FileNotFoundError("Run infer/all before scoring or summarizing")
    else:
        save_json(path, manifest)
    if args.action in ("infer", "all"):
        infer(args, manifest)
    if args.action in ("score", "all"):
        for row in manifest["variants"]:
            command = score_command(args, row, manifest["samples"])
            print(shlex.join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
    if args.action in ("score", "summary", "all"):
        summarize(args, manifest)


if __name__ == "__main__":
    main()
