"""Paired infill evaluation, with explicit matched or exploratory unequal steps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickletools
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = ROOT.parent
OUT = BASE / "outputs/consistency_infill_common70_step416640"
MANIFEST = BASE / "outputs/hot3d_fair_infill/protocols/hot3d_test_shared_yolo_offimage_v2.json"
PAIRS = {
    "with_consistency": BASE / "outputs/runs/0912_xperience_holoassist_lr_warmup4k_min5e5_20260912_105019/checkpoints/epoch19-val_loss_total0.0328.ckpt",
    "without_consistency": BASE / "outputs/runs/0917_xperience_holoassist_lr_warmup_no_c0ci_consistency_20260917_134206/checkpoints/epoch19-val_loss_total0.0325.ckpt",
}
NEAR_PAIRS = {
    label: path.parent / "eval_keep/official_v7_best3" / filename
    for (label, path), filename in zip(PAIRS.items(), ("step00440000.ckpt", "step00500000.ckpt"))
}
NEAR_OUT = BASE / "outputs/consistency_infill_common70_with440k_without500k_exploratory"
MLP8_RUN = BASE / "outputs/runs/0912_xperience_holoassist_mlp8_20260912_230302"
MLP8_PAIRS = {
    "with_consistency": MLP8_RUN / "checkpoints/eval_keep/official_v7_best3/step00500000.ckpt",
    "without_consistency": NEAR_PAIRS["without_consistency"],
}
MLP8_OUT = BASE / "outputs/consistency_infill_common70_mlp8_vs_no_consistency_500k_exploratory"
MLP8_EXTRA_DIFFS = {
    "model.pipeline.model_cfg.denoiser.mlp_ratio",
    "scheduler.scheduler._target_", "scheduler.scheduler.eta_min",
    "train.batch_size", "train.accumulate_grad_batches",
}


def pair_spec(name):
    if name == "matched416640":
        return PAIRS, dict.fromkeys(PAIRS, 416640), OUT
    if name == "mlp8_500k":
        return MLP8_PAIRS, dict.fromkeys(PAIRS, 500000), MLP8_OUT
    require(name == "near440k500k", f"Unknown pair: {name}")
    return NEAR_PAIRS, dict(zip(PAIRS, (440000, 500000))), NEAR_OUT


def run_config_path(path, label):
    runs = [PAIRS[label].parent.parent.resolve()]
    if label == "with_consistency":
        runs.append(MLP8_RUN.resolve())
    for run in runs:
        if path.resolve().is_relative_to(run):
            return run / "resolved_config.yaml"
    raise ValueError(f"Checkpoint is not from an allowed paired run: {path}")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8*1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def sig(path):
    path = Path(path)
    s = path.stat()
    return dict(path=str(path.resolve()), size=s.st_size, mtime_ns=s.st_mtime_ns, sha256=sha(path))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def checkpoint_step(path):
    # Read the Lightning header without materializing 4.8 GiB of tensor storages.
    with zipfile.ZipFile(path) as z:
        data = z.read(next(n for n in z.namelist() if n.endswith("/data.pkl")))
    ops = iter(pickletools.genops(data))
    for op, arg, _ in ops:
        if op.name in ("BINUNICODE", "SHORT_BINUNICODE", "UNICODE") and arg == "global_step":
            nxt = next(ops)
            while nxt[0].name in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
                nxt = next(ops)
            require(nxt[0].name in ("BININT", "BININT1", "BININT2", "LONG1", "LONG4", "INT", "LONG"),
                    "Unexpected checkpoint global_step encoding")
            return int(nxt[1])
    raise ValueError("Missing checkpoint global_step")


def config_differences(a, b, path=""):
    differences = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            name = path + k
            if k not in a or k not in b:
                differences.append(dict(path=name, with_value=a.get(k), without_value=b.get(k),
                                        missing_in="with" if k not in a else "without"))
            else:
                differences.extend(config_differences(a[k], b[k], name + "."))
    elif a != b:
        differences.append(dict(path=path.rstrip("."), with_value=a, without_value=b))
    return differences


def preflight(pair="matched416640"):
    import yaml
    from script.eval_metrics import eval_hot3d_ckpt_infill_fair as fair
    frozen = read(MANIFEST)
    args = argparse.Namespace(observation_source="shared_yolo", min_observation_run=1,
        reference=fair.DEFAULT_REFERENCE, hot3d_root=fair.DEFAULT_HOT3D_ROOT, frontend_root=fair.DEFAULT_FRONTEND)
    fair.validate_frozen_manifest(args, frozen)
    selected = fair.selected_manifest(frozen, None, None, "common70")
    require(sum(bool(r["in_common70"]) for r in frozen["sequences"]) == 70, "Common70 population changed")
    require(selected["sequence_count"] == 39 and selected["selected_segments"] == 64
            and selected["selected_frames"] == 1629, "Frozen target population changed")
    pairs, steps, _ = pair_spec(pair)
    configs, models, provenance = {}, {}, {}
    for label, path in pairs.items():
        require(path.is_file() and checkpoint_step(path) == steps[label], f"Wrong checkpoint step: {path}")
        cfg_path = run_config_path(path, label)
        cfg = yaml.safe_load(cfg_path.read_text())
        weights = cfg["model"]["pipeline"]["args"]["weights"]
        expected = 0. if label == "without_consistency" else .0833333333
        for name in ("go_c0_to_ci_consistency", "transl_c0_to_ci_consistency"):
            require(abs(weights[name] - expected) < 1e-10, "Wrong consistency ablation")
        require(cfg["model"]["model_cfg"]["disable_kp2d_in_reconstruction"] is True, "kp2d must stay disabled")
        configs[label] = cfg
        models[label] = dict(checkpoint=sig(path), global_step=steps[label], config=sig(cfg_path))
        p = cfg_path.parent / "training_provenance.json"
        provenance[label] = dict(source=sig(p), recorded=read(p))
    changed = config_differences(configs["with_consistency"], configs["without_consistency"])
    substantive = [x["path"] for x in changed if "missing_in" not in x]
    allowed = {"model.pipeline.args.weights.go_c0_to_ci_consistency",
               "model.pipeline.args.weights.transl_c0_to_ci_consistency"}
    if pair == "mlp8_500k":
        allowed |= MLP8_EXTRA_DIFFS
        for label, ratio, batch, accum in (("with_consistency", 8., 8, 2), ("without_consistency", 4., 16, 1)):
            c = configs[label]
            require(c["model"]["pipeline"]["model_cfg"]["denoiser"]["mlp_ratio"] == ratio, "Unexpected MLP ratio")
            require(c["train"]["batch_size"] == batch and c["train"]["accumulate_grad_batches"] == accum,
                    "Unexpected micro-batch or accumulation")
            require(c["runtime"]["devices"] * batch * accum == 128, "Different global training batch")
            require(c["model"]["model_cfg"]["train_modes"] == ["regression", "diffusion"], "Different training modes")
    require(set(substantive) == allowed,
            f"Unexpected shared-field config differences: {substantive}")
    matched = len(set(steps.values())) == 1
    note = ("Fixed matched-step pair" if matched else
            "Exploratory: user-specified without-consistency 500K versus nearest retained with-consistency 440K; 60K unequal training steps; not a controlled equal-step ablation")
    if pair == "mlp8_500k":
        note = ("Exploratory cross-config comparison at equal step 500K: with-consistency MLP8 versus without-consistency MLP4; "
                "also different LR schedules and micro-batch/gradient accumulation (8x2 versus 16x1, both global batch 128). "
                "Not a consistency-only ablation; do not attribute differences solely to consistency.")
    return dict(schema="consistency_common70_infill_paired_v2", global_step=next(iter(steps.values())) if matched else None,
                pair=pair, steps=steps, matched_steps=matched,
                config_confounded=pair == "mlp8_500k", selection_note=note,
                models=models, config_differences=changed, training_provenance=provenance,
                caveat="Training code fingerprints differ; paired run/config evidence, not a claim of identical training source code or multi-seed training replication",
                manifest=sig(MANIFEST), selected=selected,
                primary_method="regression", primary_metric="gap_macro_mpjpe_abs_mm",
                secondary_metrics=["gap_macro_pa_mpjpe_mm", "gap_macro_wrist_l2_mm", "boundary_velocity_error_mm"],
                gt_protocol="existing frozen invisible-filled GT, not official-v7 reconstruction GT",
                evaluator_code=fair.fair_inference_code_fingerprint(),
                paired_inference_seed=1234, supplementary_ddim=dict(steps=2, init="noise", seed=1234),
                script=sig(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=("matched416640", "near440k500k", "mlp8_500k"), default="matched416640")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--gpu-ids", default="1,2")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    pairs, steps, default_output = pair_spec(args.pair)
    if args.output_root is None:
        args.output_root = default_output
    ids = args.gpu_ids.split(",")
    require(len(ids) in (1, 2) and all(i.isdigit() for i in ids) and len(set(ids)) == len(ids),
            "Supply one GPU for sequential execution or two distinct GPUs for parallel execution")
    require(not args.output_root.exists() or args.resume, "Output exists; preserve prior reports or use --resume")
    audit = preflight(args.pair)
    if args.dry_run:
        print(f"PASS: {steps}, 39 target clips, 64 gaps, 1629 target hand frames; {audit['selection_note']}", flush=True)
        return
    args.output_root.mkdir(parents=True, exist_ok=True)
    path = args.output_root / "run_manifest.json"
    if path.exists():
        require(read(path) == audit, "Provenance changed; cannot resume")
    else:
        require(not any(args.output_root.iterdir()), "Unmanaged output directory")
        write(path, audit)
    if (args.output_root / "report.json").exists():
        print("Completed report preserved")
        return
    logs = args.output_root / "logs"
    logs.mkdir(exist_ok=True)
    processes = []
    try:
        for (label, ckpt), gpu in zip(pairs.items(), ids if len(ids) == 2 else ids * 2):
            command = [sys.executable, "-m", "script.eval_metrics.eval_hot3d_ckpt_infill_fair",
                "--ckpt", str(ckpt), "--manifest", str(MANIFEST), "--split", "common70", "--seeds", "1234",
                "--steps", "2", "--phase", "all", "--device", "cuda:0", "--output-root", str(args.output_root / label)]
            with (logs / f"{label}.log").open("a") as f:
                p = subprocess.Popen(command, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                                     stdout=f, stderr=subprocess.STDOUT)
            processes.append((label, p))
            if len(ids) == 1:
                require(p.wait() == 0, f"Evaluation failed: {label}; inspect {logs}")
        failures = [label for label, p in processes if p.wait() != 0]
        require(not failures, f"Evaluation failed: {failures}; inspect {logs}")
        subprocess.run([sys.executable, "script/eval_metrics/summarize_consistency_infill_common70.py",
                        "--output-root", str(args.output_root)], cwd=ROOT, check=True)
    finally:
        for _, p in processes:
            if p.poll() is None:
                p.terminate()
        for _, p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


if __name__ == "__main__":
    main()
