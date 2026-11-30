#!/usr/bin/env python3
"""K-seed full-action comparison: Ours +/- future wrist and stochastic LatentAct.

Uses the existing matched manifest to fix the action set, GT and camera protocol.
No training/config/data edits. --dry-run requires only the Python standard library.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "eval_out_generation_metrics/0917_step350k_latentact_tasks_test_expanded_wrist_cfg1_ddim5_fullseq"
RUN = "0917_xperience_holoassist_full_big_no_latentact_20260917_171017"
TASKS = {"ours_wrist_cfg1_ddim5": "generation_wrist", "ours_no_wrist_cfg1_ddim5": "generation"}
LATENT = "latentact_stochastic_chunk_concat"


def checkpoint_step(checkpoint):
    match = re.fullmatch(r"step(\d+)\.ckpt", checkpoint.name)
    if match is None:
        raise ValueError("--checkpoint must name a step checkpoint, e.g. step00470000.ckpt")
    return int(match.group(1))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-manifest", type=Path, default=BASE / "comparison_manifest.json")
    p.add_argument("--selection", type=Path, default=ROOT.parent / "gen_hand_eval_data/holoassist_latentact_tasks_test_expanded_v1/tasks_test_official_cam_filter.json")
    p.add_argument("--output-dir", type=Path, help="Default includes the selected step and K (legacy directory for 350k/K=5).")
    p.add_argument("--checkpoint", type=Path, default=ROOT.parent / f"outputs/runs/{RUN}/checkpoints/eval_keep/official_v7_best3/step00470000.ckpt")
    p.add_argument("--python", default=os.environ.get("PYTHON", "/root/miniconda3/envs/genmo/bin/python"))
    p.add_argument("--gpu-ids", default=os.environ.get("GPU_IDS", "0"))
    p.add_argument("--latentact-root", type=Path, default=Path(os.environ.get("LATENTACT_ROOT", "/inspire/hdd/project/robot-dna/ky26130/latentact")))
    p.add_argument("--latentact-checkpoint-dir", type=Path, default=os.environ.get("LATENTACT_CHECKPOINT_DIR"))
    p.add_argument("--latentact-mano-path", type=Path, default=os.environ.get("LATENTACT_MANO_PATH"))
    p.add_argument("--dataset-root", type=Path, default=Path("/inspire/dataset/holoassist/v1/HoloAssit"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--stage", choices=["all", "genhand", "latentact", "evaluate"], default="all")
    p.add_argument("--dry-run", action="store_true", help="Print plan and missing prerequisites; never run inference or write outputs.")
    args = p.parse_args(argv)
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        p.error("--seeds needs at least two distinct nonnegative seeds")
    args.seeds = sorted(args.seeds)
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    args.step = checkpoint_step(args.checkpoint)
    args.output_dir = args.output_dir or BASE / (
        "diversity_k5_wrist_and_no_wrist" if args.step == 350000 and len(args.seeds) == 5
        else f"diversity_step{args.step:08d}_k{len(args.seeds)}_wrist_and_no_wrist"
    )
    args.latentact_checkpoint_dir = args.latentact_checkpoint_dir or args.latentact_root / "demo/model"
    args.latentact_mano_path = args.latentact_mano_path or args.latentact_root / "assets"
    args.gpus = [v.strip() for v in args.gpu_ids.split(",") if v.strip()]
    if not args.gpus:
        p.error("--gpu-ids cannot be empty")
    return args


def matched_inputs(base, selection):
    """Fail rather than silently change the old comparison's action population."""
    templates = {}
    for entry in base["entries"]:
        adapter = entry["adapter"]
        if adapter not in {"genhand_pt", "latentact_chunk_npy"}:
            raise ValueError(f"Unexpected base adapter: {adapter}")
        key = (adapter, entry["condition_id"])
        if key in templates:
            raise ValueError(f"Expected one base rollout: {key}")
        templates[key] = entry
    ours = {cid for adapter, cid in templates if adapter == "genhand_pt"}
    latent = {cid for adapter, cid in templates if adapter == "latentact_chunk_npy"}
    if not ours or ours != latent:
        raise ValueError("Base methods must have identical nonempty condition sets")
    records = [r for r in selection["records"] if r["condition_id"] in ours]
    if Counter(r["condition_id"] for r in records) != Counter({cid: 1 for cid in ours}):
        raise ValueError("Selection is missing matched actions or contains duplicates")
    records.sort(key=lambda r: int(r["seq_id"]))
    for r in records:
        if r.get("exact_h5_in_checkpoint_training_view") is not False:
            raise ValueError(f"Missing clean training audit: {r['condition_id']}")
        for adapter in ("genhand_pt", "latentact_chunk_npy"):
            if Path(templates[adapter, r["condition_id"]]["gt_h5"]).resolve() != Path(r["h5"]).resolve():
                raise ValueError(f"GT path mismatch: {r['condition_id']}")
    return templates, records


def genhand_artifact(args, template, method, seed):
    # The base fixes data alignment; the prediction label follows the selected model.
    old = Path(template["prediction_path"])
    parts = old.parts
    index = parts.index("holoassist")
    relative_parts = list(parts[index:])
    relative_parts[2] = f"{RUN}__{args.checkpoint.stem}"
    relative = Path(*relative_parts)
    relative = relative.parent.parent / TASKS[method] / "predict_output.pt"
    return args.output_dir / f"genhand/seed_{seed}" / relative


def metadata_matches(path, expected):
    if not path.is_file():
        return False
    try:
        metadata = read_json(path)
    except (ValueError, OSError):
        return False
    return all(metadata.get(k) == v for k, v in expected.items())


def pin_checkpoint(source, destination):
    """Keep the chosen weights alive outside keeper-owned directories, without copying GBs."""
    if destination.exists():
        if source.exists() and not os.path.samefile(source, destination):
            raise ValueError(f"Pinned checkpoint differs from source: {destination}")
        if destination.stat().st_size == 0:
            raise ValueError(f"Empty pinned checkpoint: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except FileExistsError:
        pin_checkpoint(source, destination)


def validate_entries(entries, condition_ids, seeds):
    expected = Counter((m, cid, f"seed_{s}") for m in [*TASKS, LATENT] for cid in condition_ids for s in seeds)
    actual = Counter((e["method"], e["condition_id"], e["rollout_id"]) for e in entries)
    if actual != expected:
        raise ValueError("Incomplete/duplicate K-seed comparison; no unequal-K evaluation allowed")
    paths = [e["prediction_path"] for e in entries]
    if len(set(paths)) != len(paths):
        raise ValueError("Different rollouts point to the same prediction file")


def build_entries(args, templates, records):
    entries = []
    missing = []
    for seed in args.seeds:
        for record in records:
            cid = record["condition_id"]
            for method in [*TASKS, LATENT]:
                adapter = "latentact_chunk_npy" if method == LATENT else "genhand_pt"
                entry = copy.deepcopy(templates[adapter, cid])
                if method == LATENT:
                    prediction = args.output_dir / f"latentact/seed_{seed}/{cid}/window_predicted_motion.npy"
                    metadata = prediction.with_name("metadata.json")
                    expected = {"seed": seed, "stochastic": True, "condition_id": cid,
                                "protocol": "latentact_full_action_direct_chunk_v1",
                                "contact_source_mode": "released", "legacy_demo_style": False}
                    entry.setdefault("options", {})["metadata_path"] = str(metadata)
                    for name in ["window_codebook_indices.npy", "window_starts.npy", "target_segments.npy", "camera_transforms.npy"]:
                        sibling = prediction.with_name(name)
                        if not sibling.is_file() or sibling.stat().st_size == 0:
                            missing.append(str(sibling))
                else:
                    prediction = genhand_artifact(args, entry, method, seed)
                    metadata = prediction.with_name("input_sample.info.json")
                    expected = {"seed": seed, "mode": TASKS[method], "force_zero_noise": False,
                                "guidance_scale": 1.0, "cfg_strict_text_uncond": True}
                if not prediction.is_file() or prediction.stat().st_size == 0 or not metadata_matches(metadata, expected):
                    missing.append(str(prediction))
                entry.update(method=method, rollout_id=f"seed_{seed}", prediction_path=str(prediction))
                entries.append(entry)
    if missing:
        raise FileNotFoundError(f"Missing/incompatible artifacts ({len(missing)}):\n" + "\n".join(missing[:12]))
    validate_entries(entries, [r["condition_id"] for r in records], args.seeds)
    return entries


def execute(command, env, log):
    print(shlex.join(command), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        handle.write(shlex.join(command) + "\n")
        handle.flush()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); see {log}")


def main(argv=None):
    args = parse_args(argv)
    base = read_json(args.base_manifest)
    selection = read_json(args.selection)
    templates, records = matched_inputs(base, selection)
    # Use the old comparison only to fix actions/GT, never to label a newer model.
    labels = {Path(t["prediction_path"]).parts[-5] for (a, _), t in templates.items() if a == "genhand_pt"}
    expected_label = f"{RUN}__step00350000"
    if labels != {expected_label}:
        raise ValueError("This runner expects the original 0917 step350k base comparison")
    run_dirs = [p for p in args.checkpoint.parents if (p / "resolved_config.yaml").is_file()]
    if run_dirs and run_dirs[0].name != RUN:
        raise ValueError("The relocated checkpoint must resolve to the original 0917 run configuration")
    source_checkpoint = args.checkpoint
    run_dir = run_dirs[0] if run_dirs else ROOT.parent / f"outputs/runs/{RUN}"
    args.checkpoint = run_dir / "checkpoints/diversity_pinned" / source_checkpoint.name
    filtered = {**selection, "records": records, "diversity_source_manifest": str(args.base_manifest)}
    selection_out = args.output_dir / "matched_selection.json"
    config = {"version": 2, "checkpoint": str(args.checkpoint), "source_checkpoint": str(source_checkpoint), "seeds": args.seeds,
              "base_manifest_sha256": hashlib.sha256(args.base_manifest.read_bytes()).hexdigest(),
              "selection_sha256": hashlib.sha256(json.dumps(filtered, sort_keys=True).encode()).hexdigest(),
              "latentact_root": str(args.latentact_root), "latentact_checkpoint_dir": str(args.latentact_checkpoint_dir),
              "latentact_mano_path": str(args.latentact_mano_path), "dataset_root": str(args.dataset_root),
              "methods": [*TASKS, LATENT], "cfg": 1, "ddim": 5, "resample_frames": 120,
              "latentact_rng": "fresh process per action and seed; chunks sampled together",
              "selection_metric": "trajectory_dtw_mm", "condition_count": len(records)}
    config_path = args.output_dir / "run_config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f"Settings differ from {config_path}; use a new --output-dir")
    if not config_path.exists() and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Nonempty output directory has no run_config.json; choose a new directory")
    required = [Path(args.python), *[Path(r["h5"]) for r in records]]
    if args.stage in {"all", "genhand"}:
        required += [args.checkpoint if args.checkpoint.is_file() else source_checkpoint, run_dir / "resolved_config.yaml"]
    if args.stage in {"all", "latentact"}:
        required += [args.latentact_root / n for n in ["demo_headless.py", "demo_sliding_window.py", "prepare_holoassist_test_inputs.py"]]
        required += [args.latentact_checkpoint_dir / n for n in ["indexer.tar", "interpred.tar", "opt.txt", "ranges.pkl"]]
        required += [args.latentact_mano_path / "MANO_RIGHT.pkl", args.dataset_root]
        required += [Path(r["contact_file"]) for r in records]
    absent = sorted({str(p) for p in required if not p.exists()})
    print(f"{len(records)} matched actions x {len(args.seeds)} seeds x 3 methods; {len(args.seeds)*(len(args.seeds)-1)//2} pairs/action/method.")
    print("Ours: CFG=1 DDIM=5, generation_wrist / generation. LatentAct: stochastic, released contacts.")
    print(f"Ours checkpoint: step={args.step}, {args.checkpoint}")
    print("All K samples contribute to diversity; DTW-selected best and independent metric oracle minima are separate.")
    if absent:
        print("Missing prerequisites:\n" + "\n".join(absent))
        if str(source_checkpoint) in absent:
            available = sorted((ROOT.parent / f"outputs/runs/{RUN}/checkpoints/eval_keep/official_v7_best3").glob("step*.ckpt"))
            if available:
                print("Existing checkpoints from the same run (explicit --checkpoint required to change models):")
                for path in available:
                    print(f"  --checkpoint {path}")
        if not args.dry_run:
            raise FileNotFoundError("Set the relevant path arguments before running this stage")
    if args.stage in {"all", "latentact"} and not args.dry_run:
        options = (args.latentact_checkpoint_dir / "opt.txt").read_text()
        if not re.search(r"^dataset_name:\s*holo\s*$", options, re.MULTILINE):
            raise ValueError("LatentAct checkpoint must be the HoloAssist model (dataset_name: holo)")
    if not args.dry_run:
        if args.stage in {"all", "genhand"}:
            pin_checkpoint(source_checkpoint, args.checkpoint)
        write_json(config_path, config)
        write_json(selection_out, filtered)
    env = dict(os.environ)
    env.update(PYTHON=args.python, EXP="", EVAL_FORCE_ZERO_NOISE="0", EVAL_GUIDANCE_SCALE="1",
               EVAL_GENERATION_DIFFUSION_STEPS="5", EVAL_CFG_STRICT_TEXT_UNCOND="1", EVAL_SKIP_RENDER="1",
               RUN_BBX_CONDITION="0", VISUAL_SIDECAR_ROOT="", RECONSTRUCTION_INFERENCE_MODE="regression",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    for seed in args.seeds:
        if args.stage in {"all", "genhand"}:
            for method, task in TASKS.items():
                pending = []
                for record in records:
                    path = genhand_artifact(args, templates["genhand_pt", record["condition_id"]], method, seed)
                    expected = {"seed": seed, "mode": task, "force_zero_noise": False,
                                "guidance_scale": 1.0, "cfg_strict_text_uncond": True}
                    if not path.is_file() or path.stat().st_size == 0 or not metadata_matches(path.with_name("input_sample.info.json"), expected):
                        pending.append(str(record["seq_id"]))
                if pending:
                    data_roots = {Path(r["h5"]).resolve().parent.parent for r in records}
                    if len(data_roots) != 1 or any(Path(r["h5"]).parent.name != "val" for r in records):
                        raise ValueError("Expected one staged holoassist/val directory")
                    command = ["bash", str(ROOT / "eval_oi2clip.sh"), "--ckpt-path", str(args.checkpoint),
                               "--dataset", "holoassist", "--data-root", str(next(iter(data_roots))), "--no-test", "--no-train",
                               "--val", ",".join(pending), "--out-root", str(args.output_dir / f"genhand/seed_{seed}"),
                               "--parallel", str(len(args.gpus)), "--gpus", ",".join(args.gpus), "--no-first-image-background"]
                    if args.dry_run:
                        print(f"EVALUATE_TASKS={task} EVAL_INFERENCE_SEED={seed} " + shlex.join(command))
                    else:
                        execute(command, {**env, "EVALUATE_TASKS": task, "EVAL_INFERENCE_SEED": str(seed)}, args.output_dir / f"logs/{method}_seed_{seed}.log")
        if args.stage in {"all", "latentact"}:
            for index, record in enumerate(records):
                # Independent process: resume/skipping other actions cannot change RNG state.
                command = [args.python, str(ROOT / "script/run_holoassist_latentact_chunk_concat.py"),
                           "--selection", str(selection_out), "--output-dir", str(args.output_dir / f"latentact/seed_{seed}"),
                           "--latentact-root", str(args.latentact_root), "--checkpoint-dir", str(args.latentact_checkpoint_dir),
                           "--mano-path", str(args.latentact_mano_path), "--dataset-root", str(args.dataset_root),
                           "--device", "cuda:0", "--seed", str(seed), "--stochastic", "--contact-source", "released",
                           "--seq-id", str(record["seq_id"])]
                if args.dry_run:
                    if index == 0:
                        print(f"CUDA_VISIBLE_DEVICES={args.gpus[0]} " + shlex.join(command))
                        print(f"  ... one invocation per matched action ({len(records)} total for seed {seed})")
                else:
                    execute(command, {**env, "CUDA_VISIBLE_DEVICES": args.gpus[0]}, args.output_dir / f"logs/latentact_seed_{seed}_{record['condition_id']}.log")
    if args.stage in {"all", "evaluate"}:
        manifest = args.output_dir / "comparison_manifest.json"
        if not args.dry_run:
            entries = build_entries(args, templates, records)
            write_json(manifest, {"kind": "generation_manifest_v1", "protocol": "full_sequence",
                                  "comparison_protocol": "within_condition_diversity_v1", "entries": entries, "audit": config})
        command = [args.python, str(ROOT / "hand_eval/scripts/evaluate_generation.py"), "--manifest", str(manifest),
                   "--output-dir", str(args.output_dir / "metrics"), "--protocol", "full_sequence", "--resample-frames", "120",
                   "--best-of", str(len(args.seeds)), "--aggregate-hands", "right", "--no-plots"]
        summary = [args.python, str(ROOT / "script/summarize_generation_diversity.py"),
                   "--report", str(args.output_dir / "metrics/report.json"), "--selection", str(selection_out),
                   "--output-dir", str(args.output_dir), "--run-config", str(config_path), "--seeds", *map(str, args.seeds)]
        for name, cmd in [("metrics", command), ("summary", summary)]:
            if args.dry_run:
                print(shlex.join(cmd))
            else:
                execute(cmd, env, args.output_dir / f"logs/{name}.log")
    print(f"{'Planned' if args.dry_run else 'Completed'} stage {args.stage}. Output: {args.output_dir}")
    if args.stage in {"all", "evaluate"}:
        print(f"Summary: {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        sys.exit(f"ERROR: {error}")
