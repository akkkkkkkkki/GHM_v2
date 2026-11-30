#!/usr/bin/env python3
"""Run the frozen shared 30-frame comparison and three separate reports."""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from script.prepare_holoassist_shared_test import atomic_json, read_json

BASE = ROOT.parent
DATA = BASE / "gen_hand_eval_data/holoassist_latentact_shared_native30_20261107"
CKPT = BASE / "outputs/shared_generation_reference/full_big_380k/checkpoints/step00380000.ckpt"


def default_latentact_root():
    if os.environ.get("LATENTACT_ROOT"):
        return Path(os.environ["LATENTACT_ROOT"])
    candidates = [Path("/inspire/hdd/project/robot-dna/ky26130/latentact"),
                  Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/latentact")]
    return next((p for p in candidates if (p / "demo_headless.py").is_file()), candidates[0])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("all", "genhand", "latentact", "metrics"), default="all")
    p.add_argument("--checkpoint", type=Path, default=CKPT)
    p.add_argument("--selection", type=Path, default=DATA / "tasks_test.json")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--gpus", default=os.environ.get("GPU_IDS", "0"))
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--latentact-root", type=Path, default=default_latentact_root())
    p.add_argument("--latentact-checkpoint-dir", type=Path, default=os.environ.get("LATENTACT_CHECKPOINT_DIR"))
    p.add_argument("--latentact-mano-path", type=Path, default=os.environ.get("LATENTACT_MANO_PATH"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ddim", type=int, default=5)
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--gt-mano0", action=argparse.BooleanOptionalAction, default=True,
                   help="Retain available GT initial MANO by default; --no-gt-mano0 runs a separate ablation")
    p.add_argument("--limit", type=int, help="Smoke subset; saved to a separate output directory")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--shard", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--shards", type=int, default=1, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.seed < 0 or args.ddim <= 0 or (args.limit is not None and args.limit <= 0):
        p.error("Invalid seed/DDIM/limit")
    for key in ("checkpoint", "selection", "latentact_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.latentact_checkpoint_dir = args.latentact_checkpoint_dir or args.latentact_root / "demo/model"
    args.latentact_mano_path = args.latentact_mano_path or args.latentact_root / "assets"
    label = "gt_mano0_diagnostic" if args.gt_mano0 else "no_gt_mano0"
    suffix = f"_smoke{args.limit}" if args.limit else ""
    args.output_dir = (args.output_dir or ROOT / "eval_out_generation_metrics" /
                       f"shared_native30_{args.checkpoint.stem}_{label}_seed{args.seed}_ddim{args.ddim}_cfg{args.cfg:g}{suffix}").resolve()
    return args


def load_selection(args):
    selection = read_json(args.selection)
    if selection.get("status") != "ready" or selection.get("window_steps") != 30:
        raise ValueError("Selection is not a validated shared 30-frame dataset")
    rows = selection["records"][:args.limit] if args.limit else selection["records"]
    if not rows or len({r["seq_id"] for r in rows}) != len(rows):
        raise ValueError("Empty/duplicate selection")
    for r in rows:
        if (r["length"] != 30 or r["training_action_overlap"] or r["training_frame_overlap"] or
                r["latentact_split"] != "tasks/test" or not Path(r["h5"]).is_file()):
            raise ValueError(f"Invalid selection record {r['seq_id']}")
    return selection, rows


def run_settings(args, rows):
    stat = args.checkpoint.stat()
    return {"protocol": "shared_native30_v1", "checkpoint": str(args.checkpoint),
            "checkpoint_bytes": stat.st_size, "checkpoint_mtime_ns": stat.st_mtime_ns,
            "selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
            "condition_ids": [r["condition_id"] for r in rows], "seed": args.seed,
            "ddim": args.ddim, "cfg": args.cfg, "gt_mano0": args.gt_mano0,
            "future_wrist": False, "future_camera_motion": False,
            "go_anchor": "GT first frame" if args.gt_mano0 else "predicted camera-space frame-0 orientation",
            "horizon_frames": 30, "rollouts_per_method": 1,
            "latentact_sampling": "stochastic", "gt_hand": "right",
            "scene": "shared precomputed first-frame RGB/xyzmap and contact pixel",
            "latentact_root": str(args.latentact_root),
            "latentact_checkpoint_dir": str(args.latentact_checkpoint_dir),
            "limit": args.limit}


def mask_generation_inputs(batch, *, gt_mano0=False):
    import torch
    device = batch["mano_params_c"]["pose"].device
    if int(batch["length"].item()) != 30:
        raise ValueError("Only native 30-frame inputs are accepted")
    mask = batch.setdefault("mask", {})
    if not gt_mano0:
        mask["has_mano0_mask"] = torch.zeros((1, 2), device=device, dtype=torch.bool)
        # Relative-orientation decoding also reads MANO, independently of the
        # conditioning tokens. Keep GT entirely outside this inference batch.
        for name in ("mano_params_c", "mano_params_w"):
            for key, value in batch[name].items():
                if torch.is_tensor(value):
                    batch[name][key] = torch.zeros_like(value)
    condition = batch.setdefault("condition_mask", {})
    for key in ("has_cam_mask", "has_2d_mask"):
        condition[key] = torch.zeros((1, 30), device=device, dtype=torch.bool)
    batch.pop("text_frame_mask", None)
    batch["mode"] = "generation"


def attach_predicted_anchor(decode):
    from pytorch3d.transforms import matrix_to_axis_angle, axis_angle_to_matrix
    from model.mano_endecoder import rollout_delta_global_orient_prev_rotmat
    if "transl_c0" not in decode:
        raise ValueError("No-GT-init evaluation requires predicted absolute transl_c0")
    anchor = decode["global_orient_c"][:, 0]
    if "delta_global_orient_prev" in decode:
        rotation = rollout_delta_global_orient_prev_rotmat(decode["delta_global_orient_prev"], anchor)
        decode["global_orient_c0"] = matrix_to_axis_angle(rotation)
    elif "delta_global_orient_c0" in decode:
        rotation = axis_angle_to_matrix(anchor)[:, None] @ axis_angle_to_matrix(decode["delta_global_orient_c0"])
        decode["global_orient_c0"] = matrix_to_axis_angle(rotation)
    elif "global_orient_c0" not in decode:
        raise ValueError("Prediction has no recoverable camera-0 orientation")


def genhand_worker(args, rows):
    import torch
    from demo.common import compose_config, instantiate_model, detach_to_cpu
    from script.infer_generation_chunk30 import prepare_generation_sample
    from script.demo import set_seed, squeeze_prediction

    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("Inference requires an allocated GPU")
    device = torch.device("cuda:0")
    rows = rows[args.shard::args.shards]
    pending = [r for r in rows if not all(
        (args.output_dir / "genhand" / r["condition_id"] / name).is_file()
        for name in ("done.json", "predict_output.pt", "input_sample.info.json"))]
    if not pending:
        print(f"[GHM shard {args.shard}] all predictions reused", flush=True)
        return
    cfg_args = SimpleNamespace(ckpt_path=args.checkpoint, config_name="config", exp=None, mode="generation")
    cfg = compose_config(cfg_args)
    cfg.model.pipeline.model_cfg.diffusion.guidance_param = args.cfg
    cfg.model.pipeline.model_cfg.diffusion.gen_only_test_timestep_respacing = str(args.ddim)
    cfg.model.pipeline.args.cfg_strict_text_uncond = True
    cfg.model.pipeline.args.force_zero_noise = False
    cfg.model.model_cfg.text_encoder.load_llm = False
    if cfg.model.model_cfg.get("online_da3") is not None:
        cfg.model.model_cfg.online_da3.enabled = False
        cfg.model.model_cfg.online_da3.run_during_eval = False
    print(f"[GHM shard {args.shard}] loading checkpoint once for {len(pending)} sequences", flush=True)
    model, incompatible = instantiate_model(cfg, args.checkpoint, device)
    atomic_json(args.output_dir / f"checkpoint_load_shard{args.shard}.json", incompatible)
    for number, row in enumerate(pending, 1):
        directory = args.output_dir / "genhand" / row["condition_id"]
        directory.mkdir(parents=True, exist_ok=True)
        _, batch, text = prepare_generation_sample(Path(row["h5"]), device)
        mask_generation_inputs(batch, gt_mano0=args.gt_mano0)
        set_seed(args.seed)
        with torch.no_grad():
            outputs = model.predict(batch)
            if not args.gt_mano0:
                available = batch.get("mano0_input_mask")
                if available is not None and bool(available.any()):
                    raise RuntimeError("GT MANO0 input unexpectedly enabled")
                attach_predicted_anchor(outputs["decode_dict"])
            wrist = batch.get("condition_mask", {}).get("has_wrist_input_mask")
            if wrist is not None and bool(wrist.any()):
                raise RuntimeError("Future wrist condition unexpectedly enabled")
            decode = outputs["decode_dict"]
            if decode["hand_pose"].shape[1] != 30:
                raise RuntimeError("Prediction horizon is not 30 frames")
            if any(not bool(torch.isfinite(decode[k]).all()) for k in
                   ("hand_pose", "betas", "global_orient_c0", "transl_c0")):
                raise RuntimeError("Nonfinite generation prediction")
            payload = squeeze_prediction(detach_to_cpu({
                "decode_dict": decode, "sample_path": row["h5"], "text": text,
                "mode": "generation", "gt_mano0": args.gt_mano0}))
        temporary = directory / ".prediction.tmp"
        torch.save(payload, temporary)
        os.replace(temporary, directory / "predict_output.pt")
        atomic_json(directory / "input_sample.info.json", {
            "sample_path": row["h5"], "fps": row["fps"], "length": 30,
            "seed": args.seed, "mode": "generation", "text": text,
            "gt_mano0": args.gt_mano0, "future_wrist": False,
            "checkpoint": str(args.checkpoint), "ddim": args.ddim, "cfg": args.cfg})
        atomic_json(directory / "done.json", {"condition_id": row["condition_id"], "length": 30})
        print(f"[GHM shard {args.shard} {number}/{len(pending)}] {row['condition_id']}", flush=True)
        del batch, outputs, payload


def evaluate(args, rows):
    from hand_eval.generation.metrics import EvaluationConfig
    from hand_eval.generation.pipeline import run_manifest
    from script.run_holoassist_latentact_rollout import is_complete
    entries = []
    for row in rows:
        cid = row["condition_id"]
        ours = args.output_dir / "genhand" / cid / "predict_output.pt"
        latent_root = args.output_dir / "latentact"
        if (not ours.is_file() or not ours.with_name("done.json").is_file() or
                not is_complete(latent_root, row, args.seed, stochastic=True)):
            raise RuntimeError(f"Incomplete paired predictions for {cid}; metrics refuse a silent subset")
        for method, adapter, path in (
            ("genhand_gt_mano0" if args.gt_mano0 else "genhand_no_gt_mano0", "genhand_pt", ours),
            ("latentact", "latentact_npy", latent_root / cid / "predicted_motion.npy")):
            entries.append({"method": method, "adapter": adapter, "condition_id": cid,
                            "rollout_id": f"seed_{args.seed}", "prediction_path": str(path),
                            "fps": row["fps"], "gt_h5": row["h5"], "gt_fps": row["fps"],
                            "gt_start_frame": 0, "gt_stop_frame": 30,
                            "options": {"use_predicted_camera_rotation": True,
                                        "source_video_group": row["source_video_group"]}})
    split_rows = {"all": rows,
                  "seen_video": [r for r in rows if r["genhand_train_video_overlap"]],
                  "unseen_video": [r for r in rows if not r["genhand_train_video_overlap"]]}
    config = EvaluationConfig(protocol="latentact_30step", latentact_paper_common=True,
                              best_of=1, aggregate_hands="right", resample_frames=30)
    for group, selected in split_rows.items():
        if not selected:
            continue
        ids = {r["condition_id"] for r in selected}
        group_entries = [e for e in entries if e["condition_id"] in ids]
        expected = Counter((method, cid) for method in {e['method'] for e in entries} for cid in ids)
        if Counter((e['method'], e['condition_id']) for e in group_entries) != expected:
            raise ValueError("Unmatched comparison groups")
        directory = args.output_dir / "metrics" / group
        manifest_path = directory / "manifest.json"
        atomic_json(manifest_path, {"protocol": "latentact_30step", "entries": group_entries})
        run_manifest(manifest_path, directory, mano_assets_root=ROOT / "assets/mano_v1_2",
                     mano_device="cpu", config=config, plots=False, require_matched_conditions=True)
        print(f"[report] {group}: {len(ids)} conditions -> {directory}", flush=True)


def main():
    args = parse_args()
    selection, rows = load_selection(args)
    missing = []
    if not args.checkpoint.is_file():
        missing.append(str(args.checkpoint))
    if args.stage in ("all", "latentact"):
        required = [args.latentact_root / "demo_headless.py", args.latentact_mano_path / "MANO_RIGHT.pkl"]
        required += [args.latentact_checkpoint_dir / n for n in ("indexer.tar", "interpred.tar", "opt.txt", "ranges.pkl")]
        missing += [str(p) for p in required if not p.is_file()]
    print(f"Stage={args.stage}; sequences={len(rows)}; first 30 native frames; K=1; GT_MANO0={args.gt_mano0}", flush=True)
    print(f"Checkpoint={args.checkpoint}\nOutput={args.output_dir}", flush=True)
    if missing:
        print("Unavailable paths on this machine:\n" + "\n".join(missing), flush=True)
        if not args.dry_run:
            raise FileNotFoundError("Run on a robot-dna mounted machine or set LATENTACT_ROOT / --checkpoint")
    if args.dry_run:
        print(f"Reports: all={len(rows)}, seen_video={sum(r['genhand_train_video_overlap'] for r in rows)}, unseen_video={sum(not r['genhand_train_video_overlap'] for r in rows)}", flush=True)
        return
    if args.worker:
        genhand_worker(args, rows)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = run_settings(args, rows)
    marker = args.output_dir / "run_settings.json"
    if marker.exists() and read_json(marker) != settings:
        raise ValueError("Output contains different inference settings; use a new --output-dir")
    atomic_json(marker, settings)
    selection_path = args.output_dir / "selection.json"
    atomic_json(selection_path, {**selection, "records": rows, "selected_count": len(rows)})
    gpus = [v.strip() for v in args.gpus.split(",") if v.strip()]
    if not gpus or any(not g.isdigit() for g in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("--gpus must contain distinct visible GPU IDs")
    if args.stage in ("all", "genhand"):
        def worker(index, gpu):
            command = [args.python, str(Path(__file__).resolve()), "--worker", "--stage", "genhand",
                       "--checkpoint", str(args.checkpoint), "--selection", str(args.selection),
                       "--output-dir", str(args.output_dir), "--shard", str(index), "--shards", str(len(gpus)),
                       "--seed", str(args.seed), "--ddim", str(args.ddim), "--cfg", str(args.cfg)]
            command.append("--gt-mano0" if args.gt_mano0 else "--no-gt-mano0")
            if args.limit:
                command += ["--limit", str(args.limit)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
            subprocess.run(command, cwd=ROOT, env=env, check=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = [pool.submit(worker, i, gpu) for i, gpu in enumerate(gpus)]
            for future in futures:
                future.result()
    if args.stage in ("all", "latentact"):
        subprocess.run([args.python, str(ROOT / "script/run_holoassist_latentact_rollout.py"),
                        "--selection", str(selection_path), "--output-dir", str(args.output_dir / "latentact"),
                        "--latentact-root", str(args.latentact_root),
                        "--checkpoint-dir", str(args.latentact_checkpoint_dir),
                        "--mano-path", str(args.latentact_mano_path), "--python", args.python,
                        "--gpus", args.gpus, "--seed", str(args.seed)], cwd=ROOT, check=True)
    if args.stage in ("all", "metrics"):
        evaluate(args, rows)


if __name__ == "__main__":
    main()
