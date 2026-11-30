#!/usr/bin/env python3
"""Prepare, queue, and run a bounded full-state C0 translation-weight A/B.

One shared checkpoint/code snapshot; A=0.25 and B=0.5. No other training recipe
changes. The manager never terminates unrelated GPU jobs or their watchers.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def differences(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        result = {}
        for key in sorted(a.keys() | b.keys()):
            result.update(differences(a.get(key), b.get(key), f"{prefix}.{key}".strip(".")))
        return result
    return {} if a == b else {prefix: [a, b]}


def optimizer_signature(state):
    """All state steps and sampled moments; Lightning restores the full state."""
    import torch
    keys = sorted(state["state"])
    selected = set(keys[::max(1, len(keys)//8)] + keys[-1:])
    for group in state["param_groups"]:
        selected.update(group["params"][:1] + group["params"][-1:])
    moments = {}
    for key in sorted(selected):
        if key not in state["state"]:
            continue
        moments[str(key)] = {}
        for field in ("exp_avg", "exp_avg_sq"):
            value = state["state"][key][field].detach().flatten()
            indices = torch.linspace(0, value.numel()-1, min(64, value.numel())).long().to(value.device)
            sample = value.index_select(0, indices).float().cpu().numpy().tobytes()
            moments[str(key)][field] = hashlib.sha256(sample).hexdigest()
    return {"state_count": len(keys),
            "steps": dict(Counter(str(int(row["step"])) for row in state["state"].values())),
            "group_parameter_counts": [len(group["params"]) for group in state["param_groups"]],
            "sampled_moments": moments}


def prepare(args):
    import torch
    from omegaconf import OmegaConf
    work = args.work_dir.resolve()
    if (work / "manifest.json").exists() or (work / "repo").exists():
        raise FileExistsError("Experiment already prepared; do not overwrite its snapshot")
    checkpoint = args.checkpoint.resolve()
    parent = args.parent_run.resolve()
    cfg = OmegaConf.to_container(OmegaConf.load(parent / "resolved_config.yaml"), resolve=True)
    assert cfg["model"]["pipeline"]["endecoder"]["encode_type"] == "cam0_abs_go_abs_transl"
    assert cfg["train"]["batch_size"] == 16 and cfg["runtime"]["devices"] == 8
    assert cfg["train"]["accumulate_grad_batches"] == 1
    assert cfg["model"]["pipeline"]["args"]["weights"]["transl_c0"] == 0.25
    assert cfg["paths"].get("checkpoint_dir") is None
    for source in cfg["data"]["train_sources"]:
        if not Path(source["data_dir"]).is_dir():
            raise FileNotFoundError(source["data_dir"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    origin = int(state["global_step"])
    assert origin == args.origin_step
    assert len(state["optimizer_states"]) == len(state["lr_schedulers"]) == 1
    schedule = state["lr_schedulers"][0]
    assert schedule["last_epoch"] == origin
    assert schedule["_schedule_kind"] == "clamped_cosine_optimizer_steps_v1"
    assert schedule["T_max"] == cfg["scheduler"]["scheduler"]["T_max"] == 200000
    assert schedule["eta_min"] == cfg["scheduler"]["scheduler"]["eta_min"] == 1e-6
    signature = optimizer_signature(state["optimizer_states"][0])
    lrs = [group["lr"] for group in state["optimizer_states"][0]["param_groups"]]
    work.mkdir(parents=True, exist_ok=True)
    frozen = work / "repo"
    frozen.mkdir()
    for name in ("model", "dataset", "script", "conf"):
        shutil.copytree(ROOT / name, frozen / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Data, third-party assets and pretrained weights remain shared/read-only.
    for entry in ROOT.iterdir():
        if not (frozen / entry.name).exists() and entry.name != ".git":
            (frozen / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    files = [{"path": str(path.relative_to(frozen)), "sha256": sha256(path)}
             for name in ("model", "dataset", "script", "conf")
             for path in sorted((frozen/name).rglob("*"))
             if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".json"}]
    provenance = json.loads((parent / "training_provenance.json").read_text())
    drift = [row["path"] for row in provenance["training_code_fingerprint"]["files"]
             if sha256(frozen/row["path"]) != row["sha256"]]
    branches = {}
    for branch, weight in (("A", 0.25), ("B", 0.5)):
        run = parent.parent / f"0908_abs_go_transl_{branch}_w{str(weight).replace('.', 'p')}_{origin//1000}k_to{(origin+args.additional_steps)//1000}k"
        run.mkdir(exist_ok=False)
        (run / "checkpoints").mkdir()
        (run / "logs").mkdir()
        branch_cfg = deepcopy(cfg)
        branch_cfg["model"]["pipeline"]["args"]["weights"]["transl_c0"] = weight
        diff = differences(cfg, branch_cfg)
        allowed = {} if branch == "A" else {"model.pipeline.args.weights.transl_c0": [0.25, 0.5]}
        assert diff == allowed, diff
        OmegaConf.save(OmegaConf.create(branch_cfg), run / "continuation.yaml")
        # The evaluator resolves provenance from the run, including copied origin.
        OmegaConf.save(OmegaConf.create(branch_cfg), run / "resolved_config.yaml")
        branches[branch] = {"run_dir": str(run), "weight": weight, "config_differences": diff}
    manifest = {
        "schema": "absolute_c0_translation_ab_v1", "parent_run": str(parent),
        "origin_checkpoint": str(checkpoint), "origin_sha256": sha256(checkpoint),
        "origin_step": origin, "target_step": origin+args.additional_steps,
        "evaluation_steps": [origin+args.additional_steps//2, origin+args.additional_steps],
        "origin_lrs": lrs, "scheduler_state": schedule, "optimizer_signature": signature,
        "branches": branches, "code_snapshot": str(frozen), "source_files": files,
        "code_changes_since_parent": drift, "seed": 42, "global_batch": 128,
        "python": sys.executable, "repo": str(ROOT),
        "notes": ["Only transl_c0 weight differs between A/B; both regression and diffusion use it.",
                  "Full model/Adam/scheduler resume; no LR reset or optimizer reset.",
                  "Validation is disabled in both branches; fixed common70 evaluated externally.",
                  "A/B share frozen code and seed. Mid-epoch dataloader/RNG replay is not guaranteed identical to the uninterrupted parent.",
                  "Branches run sequentially on the same 8 GPUs, never preempting other jobs."],
    }
    write_json(work / "manifest.json", manifest)
    write_json(work / "status.json", {"phase": "prepared_not_started", "origin_step": origin})
    print(json.dumps({key: manifest[key] for key in ("origin_step", "target_step", "branches", "origin_lrs", "code_changes_since_parent")}, indent=2))


def verify_code(manifest):
    frozen = Path(manifest["code_snapshot"])
    for row in manifest["source_files"]:
        if sha256(frozen / row["path"]) != row["sha256"]:
            raise RuntimeError(f"Frozen code changed: {row['path']}")


def train(args, manifest):
    verify_code(manifest)
    sys.path.insert(0, manifest["code_snapshot"])
    import torch
    import pytorch_lightning as pl
    from omegaconf import OmegaConf
    from script import train_minimal as training
    branch = manifest["branches"][args.branch]
    run = Path(branch["run_dir"])
    cfg = OmegaConf.load(run / "continuation.yaml")
    origin, target = manifest["origin_step"], manifest["target_step"]
    if int(os.environ.get("WORLD_SIZE", "0")) != 8:
        raise RuntimeError("Launch with 8 DDP ranks")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    class Progress(pl.Callback):
        def __init__(self):
            self.started = None
            self.saved = []

        def record(self, trainer, phase, **extra):
            if trainer.is_global_zero:
                write_json(run / "progress.json", {
                    "phase": phase, "branch": args.branch, "transl_c0": branch["weight"],
                    "global_step": int(trainer.global_step), "origin_step": origin,
                    "target_step": target, "additional_steps": int(trainer.global_step)-origin,
                    "elapsed_seconds": time.monotonic()-self.started if self.started else 0,
                    "lrs": [group["lr"] for group in trainer.optimizers[0].param_groups],
                    "saved_steps": self.saved, **extra,
                })

        def on_train_start(self, trainer, pl_module):
            assert trainer.global_step == origin and trainer.world_size == 8
            assert trainer.accumulate_grad_batches == 1
            assert list(pl_module.train_modes) == ["regression", "diffusion"]
            assert pl_module.pipeline.weights["transl_c0"] == branch["weight"]
            assert pl_module.pipeline.weights["global_orient_c0_chordal"] == 0.0083333333
            scheduler = trainer.lr_scheduler_configs[0].scheduler
            assert scheduler.state_dict() == manifest["scheduler_state"]
            assert [group["lr"] for group in trainer.optimizers[0].param_groups] == manifest["origin_lrs"]
            # Check sampled moments and all Adam step counters on rank zero.
            if trainer.is_global_zero:
                assert optimizer_signature(trainer.optimizers[0].state_dict()) == manifest["optimizer_signature"]
                write_json(run / "resume_verification.json", {
                    "global_step": origin, "optimizer_sampled_signature_verified": True,
                    "scheduler_state_verified": True, "global_batch": 128,
                    "transl_c0": branch["weight"], "checkpoint_sha256": manifest["origin_sha256"],
                })
            trainer.strategy.barrier()
            self.started = time.monotonic()
            self.record(trainer, "running")
            if trainer.is_global_zero:
                print(f"[transl_ab] {args.branch}: full restore verified at {origin}; weight={branch['weight']}", flush=True)

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if int(trainer.global_step) == origin:
                assert len(batch["length"]) == 16

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            step = int(trainer.global_step)
            loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
            if torch.is_tensor(loss) and not bool(torch.isfinite(loss).all()):
                raise RuntimeError(f"Nonfinite training loss at {step}")
            if step in manifest["evaluation_steps"] and step not in self.saved:
                path = run / "checkpoints" / f"step{step:08d}.ckpt"
                if path.exists():
                    raise FileExistsError(path)
                temporary = path.with_suffix(".ckpt.tmp")
                trainer.save_checkpoint(str(temporary))
                if trainer.is_global_zero:
                    temporary.replace(path)
                trainer.strategy.barrier()
                self.saved.append(step)
            if step-origin <= 5 or (step-origin) % 50 == 0 or step == target:
                self.record(trainer, "running", last_loss=float(loss) if torch.is_tensor(loss) else loss)
                if trainer.is_global_zero:
                    print(f"[transl_ab] {args.branch} step={step} added={step-origin}/{target-origin}", flush=True)

        def on_train_end(self, trainer, pl_module):
            assert int(trainer.global_step) == target
            self.record(trainer, "complete")

        def on_exception(self, trainer, pl_module, exception):
            self.record(trainer, "failed", error=f"{type(exception).__name__}: {exception}")

    original = pl.Trainer

    class BoundedTrainer(original):
        def __init__(self, *positional, **kwargs):
            kwargs["max_steps"] = target
            kwargs["enable_progress_bar"] = False
            kwargs["callbacks"] = [Progress(), *[callback for callback in kwargs["callbacks"]
                if not isinstance(callback, training.TQDMProgressBar)]]
            super().__init__(*positional, **kwargs)

    training.build_cfg = lambda _: OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    training.build_output_dir = lambda *_: run
    pl.Trainer = BoundedTrainer
    sys.argv = [str(Path(manifest["code_snapshot"])/"script/train_minimal.py"),
                "--exp", str(run/"continuation.yaml"), "--ckpt-path", manifest["origin_checkpoint"],
                "--seed", str(manifest["seed"]), "--no-load-llm", "--batching-mode", "sequence",
                "--disable-checkpointing", "--limit-val-batches", "0", "--logger", "tensorboard",
                "--note", f"C0 translation A/B {args.branch}; full resume {origin}; transl_c0={branch['weight']}; stop {target}; other recipe unchanged."]
    training.main()


def manager(args, manifest):
    work = args.work_dir.resolve()
    lock = (work / "manager.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_code(manifest)
    if sha256(manifest["origin_checkpoint"]) != manifest["origin_sha256"]:
        raise RuntimeError("Origin checkpoint changed")

    def status(phase, **extra):
        write_json(work / "status.json", {"phase": phase, "manager_pid": os.getpid(),
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra})
        print(phase, extra, flush=True)

    def wait_for_gpus():
        while True:
            processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
            free = [int(value.strip()) for value in subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).splitlines()]
            if not processes and len(free) == 8 and min(free) >= 45000:
                return
            status("waiting_for_idle_gpus", compute_pids=processes.splitlines(), free_mib=free)
            time.sleep(30)

    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               TOKENIZERS_PARALLELISM="false", NCCL_DEBUG="WARN", MPLCONFIGDIR=str(work/"mplconfig"),
               GENHAND_DATASET_INDEX_CACHE_DIR="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices")
    command_script = Path(manifest["code_snapshot"])/"script/train_c0_translation_ab.py"

    def child(name, command, run):
        marker = run / "logs" / f"{name}.complete.json"
        if marker.exists():
            assert json.loads(marker.read_text())["exit_code"] == 0
            return
        wait_for_gpus()
        log = run / "logs" / f"{name}.log"
        with log.open("x") as handle:
            process = subprocess.Popen(command, cwd=manifest["code_snapshot"], env=env,
                                       stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)
            status(name, child_pid=process.pid, log=str(log))
            code = process.wait()
        if code:
            raise RuntimeError(f"{name} failed (exit {code}); {log}")
        write_json(marker, {"exit_code": code, "command": command})

    try:
        rows = []
        for branch_name in ("A", "B"):
            branch = manifest["branches"][branch_name]
            run = Path(branch["run_dir"])
            child(f"train_{branch_name}", [manifest["python"], "-m", "torch.distributed.run",
                  "--standalone", "--nproc_per_node=8", str(command_script), "--phase", "train",
                  "--work-dir", str(work), "--branch", branch_name], run)
            for step in manifest["evaluation_steps"]:
                run_tag = f"{run.name}__step{step:08d}__hot3d_common70"
                output = Path(manifest["parent_run"]).parents[1] / "shared_detector_eval"
                child(f"eval_{branch_name}_{step}", [manifest["python"], str(Path(manifest["code_snapshot"])/"script/eval_metrics/eval_hot3d_common70.py"),
                      "--ckpt", str(run/"checkpoints"/f"step{step:08d}.ckpt"), "--seed", "20260626",
                      "--hot3d-root", "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world",
                      "--hamer-gt-rescale-factor", "1.3333333333333333", "--device", "cuda", "--gpu-ids", "0,1,2,3",
                      "--output-root", str(output), "--run-tag", run_tag, "--ours-inference-mode", "regression"], run)
                report = output/"reports"/f"{run_tag}_ours_vs_handflow.json"
                payload = json.loads(report.read_text())
                assert payload["selection"]["completed_clips"] == 70
                assert payload["selection"]["sha256"] == "0f3b7f47b11417bb34a287f8b94093bdd3c58de5cdb5cd38910524af9b331e00"
                native = payload["comparison"]["scopes"]["both"]["world_grounded_shared_yolo"]["ours_native_c0"]
                assert native["valid_hand_frames"] == 17569
                rows.append({"branch": branch_name, "transl_c0": branch["weight"], "step": step,
                    "additional_steps": step-manifest["origin_step"], "W": native["w_mpjpe_mm"],
                    "WA": native["wa_mpjpe_mm"], "report": str(report)})
                write_json(work/"results.json", rows)
                with (work/"results.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
        status("complete", results=str(work/"results.csv"))
    except Exception as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("prepare", "manager", "train"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--parent-run", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--origin-step", type=int)
    parser.add_argument("--additional-steps", type=int, default=10000)
    parser.add_argument("--branch", choices=("A", "B"))
    args = parser.parse_args()
    if args.phase == "prepare":
        if not all((args.parent_run, args.checkpoint, args.origin_step)):
            parser.error("prepare requires parent-run, checkpoint, origin-step")
        if args.additional_steps not in (10000, 20000):
            parser.error("Use a bounded 10k or 20k comparison")
        prepare(args)
    else:
        manifest = json.loads((args.work_dir/"manifest.json").read_text())
        if args.phase == "train":
            if args.branch is None:
                parser.error("train requires branch")
            train(args, manifest)
        else:
            manager(args, manifest)


if __name__ == "__main__":
    main()
