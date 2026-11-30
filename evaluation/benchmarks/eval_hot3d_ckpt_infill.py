#!/usr/bin/env python3
"""Evaluate checkpoints with frozen visible-regression / DDIM off-image infill.

Defaults reproduce the legacy GT-aug inputs and right-hand <=60-frame gaps.
Delta-GO uses the legacy single predicted boundary anchor; absolute-GO uses
the checkpoint's absolute output. Both use per-frame absolute transl_c0.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.eval_metrics.replay_hot3d_legacy_infill import (
    GT_ROOT, MANIFEST, OLD_SOURCE, SOURCE_NAME, check_checkpoint_keys, pred_dir,
    read, sha256,
)

ENCODINGS = ("cam0_prev_go_abs_transl", "cam0_abs_go_abs_transl")
PREDICTION_NAME = "regression_clamped_infill"
GEOMETRY_NAME = "infill_world"
SCHEMA = "hot3d_ckpt_frozen_infill_v1"
DEFAULT_OUTPUT = ROOT.parent / "outputs/hot3d_ckpt_infill"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def file_identity(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def latest_checkpoint(run):
    paths = [p for p in (run / "checkpoints").rglob("*.ckpt") if not p.is_symlink()]
    steps = [(int(m.group(1)), p) for p in paths
             if (m := re.fullmatch(r"step(\d+)\.ckpt", p.name))]
    if steps:
        return max(steps, key=lambda item: item[0])[1].resolve()
    if not paths:
        raise FileNotFoundError(f"No checkpoint under {run / 'checkpoints'}")
    return max(paths, key=lambda p: p.stat().st_mtime_ns).resolve()


def checkpoint_config(checkpoint):
    from demo.common import compose_config, find_resolved_config_for_checkpoint
    from omegaconf import OmegaConf

    config_path = find_resolved_config_for_checkpoint(checkpoint)
    if config_path is None:
        raise ValueError(f"No resolved_config.yaml for {checkpoint}; refusing a default architecture")
    args = argparse.Namespace(ckpt_path=checkpoint, exp=None, text_local_files_only=True)
    config = compose_config(args)
    encoding = config.model.pipeline.endecoder.encode_type
    modes = list(config.model.model_cfg.get("train_modes", []))
    if encoding not in ENCODINGS or not {"regression", "diffusion"}.issubset(modes):
        raise ValueError(f"Unsupported checkpoint: encode_type={encoding}, train_modes={modes}")
    diffusion = config.model.pipeline.model_cfg.diffusion
    if diffusion.get("sampler", "ddim") != "ddim" or float(diffusion.ddim_eta) != 0:
        raise ValueError("This protocol requires sampler=ddim and ddim_eta=0")
    identity = {"config_path": str(config_path), "config_sha256": sha256(Path(config_path)),
                "effective_config_sha256": hashlib.sha256(OmegaConf.to_yaml(config).encode()).hexdigest(),
                "encode_type": encoding, "train_modes": modes}
    return config, identity


def audit_sample(sample, row):
    import torch

    length = int(sample["length"])
    if length != int(row["length"]) or str(sample["meta"]["sequence_id"]) != str(row["sequence_id"]):
        raise ValueError(f"Sequence mapping mismatch: seq_{row['seq']}")
    missing = torch.as_tensor(sample["strict_missing_mask"]).bool()
    if missing.shape != (length, 2):
        raise ValueError("strict_missing_mask must be (length, 2)")
    for key in ("f_imgseq", "bbx_xys", "kp2d"):
        if torch.as_tensor(sample[key])[missing].any():
            raise ValueError(f"Missing frames still contain {key}")
    for key in ("has_bbx_mask", "has_f_imgseq_mask"):
        if torch.as_tensor(sample["mask"][key])[missing].any():
            raise ValueError(f"Missing frames still contain mask.{key}")
    selected = torch.zeros_like(missing)
    for gap in row["segments"]:
        start, end, side = int(gap["start"]), int(gap["end_exclusive"]), int(gap["side_index"])
        if not (0 <= start < end <= length and side in (0, 1)):
            raise ValueError(f"Invalid gap: {gap}")
        if not missing[start:end, side].all() or selected[start:end, side].any():
            raise ValueError("Target gaps must be disjoint and entirely off-image")
        selected[start:end, side] = True
        for key, expected in (("left_anchor", start - 1), ("right_anchor", end)):
            anchor = gap.get(key)
            if anchor is not None and (int(anchor) != expected or not 0 <= int(anchor) < length
                                       or bool(missing[int(anchor), side])):
                raise ValueError(f"Invalid visible boundary {key}: {gap}")
    return selected


def gap_orientation(prediction, sample, gap, encoding):
    from script.eval_metrics.build_hot3d_c0_abs_single_anchor import (
        camera_global_orient_to_c0, compose_orientation_from_anchor,
    )
    from script.eval_metrics.build_hot3d_c0_infill_no_post import sequence_tensor

    decode = prediction["decode_dict"]
    start, end, side = int(gap["start"]), int(gap["end_exclusive"]), int(gap["side_index"])
    if encoding == "cam0_abs_go_abs_transl":
        go = sequence_tensor(decode["global_orient_c0"], 3, "global_orient_c0")
        return go[start:end, side], {"orientation": "absolute_global_orient_c0", "anchor": None}
    if encoding != "cam0_prev_go_abs_transl":
        raise ValueError(f"Unsupported encoding: {encoding}")
    left = gap.get("left_anchor")
    anchor = left if left is not None else gap.get("right_anchor")
    if anchor is None:
        raise ValueError("Delta-GO gap has no visible boundary; selection is not silently reduced")
    known = prediction["diffusion_inpaint"]["known_hand_mask"].reshape(-1, 2)
    if not bool(known[int(anchor), side]):
        raise ValueError(f"Gap anchor {anchor}/{side} has no visible regression condition")
    direct_go = sequence_tensor(prediction["pred_mano_params_c"]["global_orient"], 3, "regression_go")
    extrinsics = sequence_tensor(sample["T_w2c_raw"], 3, "T_w2c_raw")
    direct_c0 = camera_global_orient_to_c0(direct_go, extrinsics)
    direction = "left_forward" if left is not None else "right_backward"
    go = compose_orientation_from_anchor(
        sequence_tensor(decode["delta_global_orient_prev"], 3, "delta_global_orient_prev"),
        anchor_global_orient_c0=direct_c0[int(anchor), side], anchor_index=int(anchor),
        start=start, end=end, side_index=side, direction=direction,
    )
    return go, {"orientation": direction, "anchor": int(anchor)}


def build_geometry(source, destination, row, encoding, runtime):
    import torch
    from demo.common import load_pt
    from script.eval_metrics.build_hot3d_c0_abs_single_anchor import offset_aware_c0_to_world
    from script.eval_metrics.build_hot3d_c0_infill_no_post import sequence_tensor

    sample, prediction = load_pt(source / "sample.pt"), load_pt(source / "predict_output.pt")
    target = audit_sample(sample, row)
    length = int(sample["length"])
    decode = prediction["decode_dict"]
    features = {k: sequence_tensor(decode[k], 3, k) for k in ("hand_pose", "betas", "transl_c0")}
    if any(v.shape[:2] != (length, 2) for v in features.values()):
        raise ValueError("Prediction length differs from the frozen sample")
    extrinsics = sequence_tensor(sample["T_w2c_raw"], 3, "T_w2c_raw")
    joints = torch.full((length, 2, 21, 3), float("nan"))
    verts = torch.full((length, 2, 778, 3), float("nan"))
    translation = torch.full((length, 2, 3), float("nan"))
    audits = []
    for gap in row["segments"]:
        start, end, side = int(gap["start"]), int(gap["end_exclusive"]), int(gap["side_index"])
        go, audit = gap_orientation(prediction, sample, gap, encoding)
        pose, betas, transl = (features[k][start:end, side] for k in ("hand_pose", "betas", "transl_c0"))
        go_w, transl_w = offset_aware_c0_to_world(
            runtime, side=("left", "right")[side], global_orient_c0=go,
            transl_c0=transl, hand_pose=pose, betas=betas, t_w2c0=extrinsics[0],
        )
        j, v = runtime.geometry(("left", "right")[side], go_w, pose, betas)
        joints[start:end, side], verts[start:end, side] = j + transl_w[:, None], v + transl_w[:, None]
        translation[start:end, side] = transl_w
        audits.append({**gap, **audit})
    if not torch.isfinite(joints[target]).all() or not torch.isfinite(verts[target]).all():
        raise ValueError(f"Nonfinite target geometry: seq_{row['seq']}; refusing partial metrics")
    destination.mkdir(parents=True, exist_ok=True)
    torch.save({"pred_joints_w": joints, "pred_verts_w": verts, "pred_transl_w": translation,
                "prediction_target_mask": target, "prediction_valid_mask": target,
                "segments": audits, "encode_type": encoding}, destination / "predict_output.pt")
    torch.save({"length": length, "meta": sample["meta"]}, destination / "sample.pt")


def selected_manifest(manifest, seqs=None, limit=None):
    rows = manifest["sequences"]
    if not isinstance(rows, list) or len({str(r['seq']) for r in rows}) != len(rows):
        raise ValueError("Expected an anchored manifest with unique sequence rows")
    if seqs:
        selected = {str(s).removeprefix("seq_") for s in seqs}
        absent = selected - {str(row['seq']) for row in rows}
        if absent:
            raise ValueError(f"Sequences absent from manifest: {sorted(absent)}")
        rows = [r for r in rows if str(r['seq']) in selected]
    if limit is not None:
        rows = rows[:limit]
    if not rows or not all(r.get("segments") for r in rows):
        raise ValueError("No nonempty target gaps selected")
    rows = [{**r, "selected_frames": sum(int(g['end_exclusive']) - int(g['start']) for g in r['segments'])}
            for r in rows]
    # Recompute subset counts rather than retaining stale counts from the full manifest.
    result = {"protocol": manifest.get("protocol", {}), "sequences": rows,
              "sequence_count": len(rows), "selected_segments": sum(len(r['segments']) for r in rows),
              "selected_frames": sum(r['selected_frames'] for r in rows)}
    return result


def evaluate_checkpoint(args, checkpoint, manifest):
    import torch
    from demo.common import instantiate_model, load_pt
    from script.eval_metrics.diffusion_steps import configure_model_diffusion_steps
    from script.eval_metrics.run_hot3d_diffusion_inpaint_model import prediction_current, run_one
    from script.eval_metrics.probe_hot3d_invisible_masks import RawManoRuntime

    config, config_info = checkpoint_config(checkpoint)
    ckpt_id = file_identity(checkpoint)
    config_run = Path(config_info["config_path"]).parent.name
    identity = {"schema": SCHEMA, "checkpoint": ckpt_id, **config_info,
                "manifest_sha256": sha256(args.manifest), "runner_sha256": sha256(Path(__file__)),
                "steps": args.steps, "seed": args.seed}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    tag = f"{config_run[:100]}__{checkpoint.stem[:60]}__ddim{args.steps}__{digest}"
    out = args.output_root / tag
    print(f"[preflight] {checkpoint}\n  {config_info['encode_type']}; {manifest['sequence_count']} clips, "
          f"{manifest['selected_segments']} gaps, {manifest['selected_frames']} hand-frames\n  output={out}", flush=True)
    pending = []
    for row in manifest["sequences"]:
        source = pred_dir(args.input_run, row["seq"], args.input_prediction_name)
        sample = load_pt(source / "sample.pt")
        audit_sample(sample, row)
        signature = {**identity, "sample_sha256": sha256(source / "sample.pt"),
                     "source_sample": str(source / "sample.pt")}
        dest = pred_dir(out / "source/run", row["seq"], PREDICTION_NAME)
        audit = dest / "infill_input_audit.json"
        current = (prediction_current(dest, checkpoint, diffusion_steps=args.steps,
                                      seed=args.seed + int(row["seq"]), force=args.force)
                   and (dest / "sample.pt").is_file() and audit.is_file() and read(audit) == signature)
        if not current:
            pending.append((row, source, dest, signature))
    if args.check_only:
        print(f"[preflight] inputs/config OK; {len(pending)} pending; checkpoint weights not loaded", flush=True)
        return {"checkpoint": str(checkpoint), **config_info, "pending": len(pending), "output": str(out)}
    out.mkdir(parents=True, exist_ok=True)
    subset_path = out / ("selection_" + hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12] + ".json")
    write(subset_path, manifest)
    if args.phase == "score" and pending:
        raise ValueError("Missing or stale inference output; run --phase infer or --phase all first")
    if pending:
        model, incompatible = instantiate_model(config, checkpoint, torch.device(args.device))
        check_checkpoint_keys(model, incompatible)
        write(out / "checkpoint_load.json", {**config_info, **incompatible})
        configure_model_diffusion_steps(model, args.steps)
        for index, (row, source, dest, signature) in enumerate(pending, 1):
            seed = args.seed + int(row["seq"])
            torch.manual_seed(seed)
            run_one(model, source, dest, torch.device(args.device), checkpoint,
                    diffusion_steps=args.steps, seed=seed)
            pred = load_pt(dest / "predict_output.pt")
            known = pred["diffusion_inpaint"]["known_hand_mask"].reshape(-1, 2).bool()
            sample = load_pt(dest / "sample.pt")
            missing = torch.as_tensor(sample["strict_missing_mask"]).bool()
            if (known & missing).any() or pred["diffusion_inpaint"]["audit"]["known_x0_max_abs_error"] != 0:
                raise RuntimeError("Visible x0 clamping or missing-mask audit failed")
            if file_identity(checkpoint) != ckpt_id or sha256(source / "sample.pt") != signature["sample_sha256"]:
                raise RuntimeError("Checkpoint or input changed during inference; retry with stable files")
            write(dest / "infill_input_audit.json", signature)
            print(f"[infill {index}/{len(pending)}] seq_{row['seq']}; known={int(known.sum())}; clamp_error=0", flush=True)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.phase == "infer":
        return {"checkpoint": str(checkpoint), "status": "inferred", "output": str(out)}
    runtime = RawManoRuntime(ROOT / "assets/mano_v1_2")
    for row in manifest["sequences"]:
        source = pred_dir(out / "source/run", row["seq"], PREDICTION_NAME)
        dest = pred_dir(out / "geometry/run", row["seq"], GEOMETRY_NAME)
        build_geometry(source, dest, row, config_info["encode_type"], runtime)
    result_path = out / f"{subset_path.stem}_metrics.json"
    command = [sys.executable, str(ROOT / "script/eval_metrics/probe_hot3d_invisible_masks.py"),
               "--run-root", str(out / "geometry/run"), "--prediction-name", GEOMETRY_NAME,
               "--gt-h5-root", str(args.gt_root), "--anchored-manifest", str(subset_path),
               "--anchored-report-only", "--gt-cache-dir", str(args.output_root / "gt_cache"),
               "--out-json", str(result_path)]
    with result_path.with_suffix(".log").open("w") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    metrics = read(result_path)["aggregate"]["anchored_anchor_all"]
    if metrics["evaluable_hand_frames"] != manifest["selected_frames"]:
        raise RuntimeError("Metric coverage differs from the frozen target; see evaluator log")
    summary = {"checkpoint": str(checkpoint), **config_info, "selection": str(subset_path),
               "selected_frames": manifest["selected_frames"], "metrics": metrics, "output": str(out),
               "protocol": "visible regression x0 clamped each DDIM step; absolute transl_c0; per-gap W/WA",
               "input_run": str(args.input_run), "input_manifest": str(args.manifest), "gt_root": str(args.gt_root)}
    write(result_path.with_name(result_path.stem + "_summary.json"), summary)
    keys = ("mpjpe_abs_mm", "pa_mpjpe_mm", "c0_w_mpjpe_mm", "c0_wa_mpjpe_mm")
    table = "| MPJPE mm | PA mm | C0-W mm | C0-WA mm |\n|---:|---:|---:|---:|\n"
    table += "| " + " | ".join(f"{metrics[k]:.4f}" if metrics.get(k) is not None else "—" for k in keys) + " |\n"
    result_path.with_suffix(".md").write_text(
        f"Checkpoint: `{checkpoint}`\n\nEncoding: `{config_info['encode_type']}`; DDIM-{args.steps}, seed {args.seed}+seq.\n\n"
        f"{manifest['sequence_count']} clips / {manifest['selected_segments']} gaps / {manifest['selected_frames']} hand-frames.\n\n"
        + table + "\nFrozen strict-cleared inputs; visible regression x0 clamped at every DDIM step. "
        "Delta-GO uses one predicted boundary GO (left preferred); absolute-GO uses its native prediction. "
        "Absolute translation per frame; no endpoint adjustment. W/WA use the existing per-gap evaluator. "
        "This protocol is separate from common70 YOLO/GT-bbox metrics.\n")
    print(f"[metrics] {result_path}\n{table}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, action="append", default=[], help="Repeat for multiple checkpoints")
    parser.add_argument("--run-dir", type=Path, action="append", default=[], help="Use latest step checkpoint of each run")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="Frozen anchored-gap manifest")
    parser.add_argument("--input-run", type=Path, default=OLD_SOURCE, help="Frozen strict-cleared input samples")
    parser.add_argument("--input-prediction-name", default=SOURCE_NAME)
    parser.add_argument("--gt-root", type=Path, default=GT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda", help="cpu, cuda, or cuda:N")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--seq", nargs="+")
    parser.add_argument("--limit", type=int, help="Smoke test: evaluate only this many selected clips")
    parser.add_argument("--phase", choices=("all", "infer", "score"), default="all")
    parser.add_argument("--check-only", action="store_true", help="Check config and inputs without loading weights or writing outputs")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--steps and --limit must be positive")
    for name in ("manifest", "input_run", "gt_root", "output_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    # Never overwrite the archived inputs, even if a user chooses their ancestor.
    if args.output_root == args.input_run or args.input_run in args.output_root.parents or args.output_root in args.input_run.parents:
        parser.error("--output-root must be separate from --input-run")
    checkpoints = list(dict.fromkeys([p.expanduser().resolve() for p in args.ckpt] +
                                     [latest_checkpoint(p.expanduser().resolve()) for p in args.run_dir]))
    if not checkpoints:
        parser.error("Pass --ckpt PATH or --run-dir DIR")
    import torch
    torch.set_num_threads(1)
    manifest = selected_manifest(read(args.manifest), args.seq, args.limit)
    results = [evaluate_checkpoint(args, checkpoint, manifest) for checkpoint in checkpoints]
    if not args.check_only:
        # Include checkpoint/selection identity so independent batch invocations cannot collide.
        digest = hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest()[:12]
        write(args.output_root / f"batch_{digest}.json", results)


if __name__ == "__main__":
    main()
