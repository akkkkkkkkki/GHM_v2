#!/usr/bin/env python3
"""Resume the good 0903 checkpoint for a bounded data-mixture comparison.

--dry-run resolves and checks configuration without importing the model,
constructing datasets, or initializing CUDA. Launch training through train_sh.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PARENT = REPO.parent / "outputs/runs/0903_add_hot3d_raw_refit_sliding10_env_scene_20260905_032558"
CHECKPOINT = PARENT / "checkpoints/epoch14-val_loss_total0.0370.ckpt"
ORIGIN_STEP = 126015
XP = "text120_ego_xperience"


def resolve_config(exp):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from script.config_utils import maybe_merge_experiment_config, maybe_merge_local_config

    with initialize_config_dir(version_base="1.3", config_dir=str(REPO / "conf")):
        cfg = compose(config_name="config")
    cfg = maybe_merge_experiment_config(maybe_merge_local_config(cfg), exp)
    return OmegaConf.to_container(cfg, resolve=True)


def preflight(branch, additional_steps):
    from omegaconf import OmegaConf

    exp = f"0906_generation_0903_{branch}"
    cfg = resolve_config(exp)
    baseline = OmegaConf.to_container(OmegaConf.load(PARENT / "resolved_config.yaml"), resolve=True)
    # A new optional key defaults to None and leaves the old scene path intact.
    baseline["data"].setdefault("sliding_scene", None)
    comparable = deepcopy(cfg)
    if branch == "xp03":
        sources = comparable["data"]["train_sources"]
        xp_sources = [s for s in sources if s["name"] == XP]
        reference = resolve_config("0903_add_hot3d_raw_refit_sliding10_xperience")
        expected = [s for s in reference["data"]["train_sources"] if s["name"] == XP]
        if len(xp_sources) != 1 or xp_sources != expected:
            raise ValueError("XP source must match the existing XP experiment.")
        comparable["data"]["train_sources"] = [s for s in sources if s["name"] != XP]
        rate = comparable["data"]["train_epoch_sample_rate_by_source"].pop(XP)
        if rate != 0.03:
            raise ValueError(f"Expected XP window rate 0.03, got {rate}")
    changed = [key for key in sorted(set(comparable) | set(baseline))
               if comparable.get(key) != baseline.get(key)]
    if changed:
        raise ValueError(f"Configuration drift from saved 0903 outside the XP addition: {changed}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    for source in cfg["data"]["train_sources"]:
        if not Path(source["data_dir"]).is_dir():
            raise FileNotFoundError(source["data_dir"])
        if source["name"] == XP:
            for path in (source["sequence_length_manifest"], source["external_scene_root"],
                         source["visual_condition"]["choices"][0]["root"]):
                if not Path(path).exists():
                    raise FileNotFoundError(path)
    summary = {
        "experiment": exp, "checkpoint": str(CHECKPOINT),
        "origin_step": ORIGIN_STEP, "target_step": ORIGIN_STEP + additional_steps,
        "additional_steps": additional_steps, "seed": 42,
        "global_batch": 64, "devices": 8, "batching_mode": "sequence",
        "train_sources": [s["name"] for s in cfg["data"]["train_sources"]],
        "window_rates": cfg["data"]["train_epoch_sample_rate_by_source"],
        "transl_c0_timestep_weight": cfg["model"]["pipeline"]["args"]["transl_c0_diffusion_timestep_weight"],
        "baseline_config_match_except_xp": True,
        "validation": "disabled; compare generation externally at equal added steps",
    }
    return cfg, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", required=True, choices=["control", "xp03"])
    parser.add_argument("--additional-steps", type=int, default=10000)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if not 1 <= options.additional_steps <= 10000:
        parser.error("--additional-steps must be between 1 and 10000")
    cfg, summary = preflight(options.branch, options.additional_steps)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary, indent=2), flush=True)
    if options.dry_run:
        return
    if int(os.environ.get("WORLD_SIZE", "0")) != 8:
        raise RuntimeError("Use the supplied launcher: this comparison requires 8 GPUs.")

    import pytorch_lightning as pl
    from omegaconf import OmegaConf
    from script import train_minimal as training

    stop = summary["target_step"]
    original_build_cfg = training.build_cfg

    def checked_build_cfg(args):
        actual = original_build_cfg(args)
        if OmegaConf.to_container(actual, resolve=True) != cfg:
            raise RuntimeError("Training config differs from the checked pilot config.")
        return actual

    class PilotCheckpoints(pl.Callback):
        def __init__(self):
            self.last_saved = None

        def on_train_start(self, trainer, pl_module):
            scheduler = trainer.lr_scheduler_configs[0].scheduler
            if int(trainer.global_step) != ORIGIN_STEP or scheduler.last_epoch != ORIGIN_STEP:
                raise RuntimeError("Expected full optimizer/scheduler resume at step 126015.")
            if trainer.is_global_zero:
                path = Path(trainer.default_root_dir) / "generation_mix_pilot.json"
                path.write_text(json.dumps(summary, indent=2) + "\n")

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            step = int(trainer.global_step)
            added = step - ORIGIN_STEP
            if added <= 0 or step == self.last_saved or (added % 5000 and step != stop):
                return
            target = Path(trainer.default_root_dir) / "checkpoints" / f"step{step:08d}.ckpt"
            temporary = target.with_suffix(".ckpt.tmp")
            trainer.save_checkpoint(str(temporary))
            if trainer.is_global_zero:
                temporary.replace(target)
                print(f"[pilot] added={added} saved={target}", flush=True)
            trainer.strategy.barrier()
            self.last_saved = step

        def on_train_end(self, trainer, pl_module):
            if int(trainer.global_step) != stop:
                raise RuntimeError(f"Pilot ended at {trainer.global_step}; expected {stop}.")

    original_trainer = pl.Trainer

    class PilotTrainer(original_trainer):
        def __init__(self, *args, **kwargs):
            kwargs["max_steps"] = stop
            kwargs["callbacks"].append(PilotCheckpoints())
            super().__init__(*args, **kwargs)

    # Local adapters leave the normal training entrypoint and model unchanged.
    training.build_cfg = checked_build_cfg
    pl.Trainer = PilotTrainer
    sys.argv = [str(REPO / "script/train_minimal.py"),
                "--exp", summary["experiment"], "--ckpt-path", str(CHECKPOINT),
                "--no-load-llm", "--batching-mode", "sequence", "--seed", "42",
                "--disable-checkpointing", "--limit-val-batches", "0",
                "--logger", "tensorboard", "--note",
                f"Generation mix pilot {options.branch}; full resume from step {ORIGIN_STEP}; "
                f"{options.additional_steps} additional updates; wrapper={__file__}"]
    training.main()


if __name__ == "__main__":
    main()

