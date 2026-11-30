"""In-process B evaluation: validation selects checkpoints; common70 only diagnoses."""
import copy
import hashlib
import json
import os
from pathlib import Path

import torch
from pytorch_lightning.callbacks import Callback

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from model.diffusion_utils.respace import SpacedDiffusion
from model.hand_pipeline import _get_valid_hand_mask, _get_mano_sample_mask
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
from script.eval_metrics.model_metrics import masked_pa_mpjpe_mm


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def spaced(dm, times):
    full = dm.train_diffusion
    return SpacedDiffusion(use_timesteps=set(times), betas=full.betas,
        model_mean_type=full.model_mean_type, model_var_type=full.model_var_type,
        loss_type=full.loss_type, rescale_timesteps=full.rescale_timesteps)


def predictions(model, batch, seed=17, oracle=False):
    dm = model.pipeline.diffusion
    kwargs = dm._build_denoiser_kwargs(batch, batch["B"], batch["L"])
    z = dm._deterministic_noise_like(batch["motion"], seed)
    two = spaced(dm, [999, 0])
    t = torch.ones(z.shape[0], dtype=torch.long, device=z.device)
    first = two.ddim_sample(dm.denoiser, z, t, clip_denoised=False,
                           model_kwargs=kwargs, eta=0)
    second = two.ddim_sample(dm.denoiser, first["sample"], t * 0,
                            clip_denoised=False, model_kwargs=kwargs, eta=0)
    one = spaced(dm, [999])
    other = one.ddim_sample(dm.denoiser,
        dm._deterministic_noise_like(batch["motion"], seed + 100003), t * 0,
        clip_denoised=False, model_kwargs=kwargs, eta=0)
    def output(result):
        return {"pred_x_start": result["pred_xstart"], "pred_cam": result["pred_cam"]}
    a, b, c = output(first), output(second), output(other)
    result = {"regression": a, "ddim2": b,
              "regression_ensemble2": {k: (a[k] + c[k]) * 0.5 for k in a}}
    if oracle:
        # Uses GT explicitly; diagnostic only, never a reconstruction candidate.
        x = dm.train_diffusion.q_sample(batch["motion"], t * 0,
                                       noise=dm._deterministic_noise_like(z, seed))
        result["oracle_gt_noised_t0"] = dm.denoiser(x, t * 0, return_aux=False, **kwargs)
    return result


def geometry(model, out, batch):
    decoded = model.pipeline._decode_and_compute_losses(batch, out, mode=None, compute_loss=False)
    geom = model.endecoder.mano_forward(**decoded["pred_mano_params_c"])
    return canonicalize_mano21_joints(geom["joints"], geom["verts"])


def score(joints, target, mask):
    n = int(mask.sum())
    if n == 0:
        return None
    if not bool(torch.isfinite(joints[mask]).all() and torch.isfinite(target[mask]).all()):
        raise FloatingPointError("Nonfinite joints in reconstruction evaluation")
    absolute = (joints - target).norm(dim=-1) * 1000
    root = ((joints - joints[..., :1, :]) - (target - target[..., :1, :])).norm(dim=-1) * 1000
    return {"n": n, "abs_mm": float(absolute[mask].mean()),
            "root_mm": float(root[mask].mean()),
            "pa_mm": float(masked_pa_mpjpe_mm(joints.cpu(), target.cpu(), mask.cpu())),
            "wrist_mm": float(absolute[..., 0][mask].mean())}


def summarize(rows):
    result = {}
    for variant in sorted({r["variant"] for r in rows}):
        subset = [r for r in rows if r["variant"] == variant]
        n = sum(r["n"] for r in subset)
        result[variant] = {"valid_hand_frames": n, "clips": len(subset),
            **{m: sum(r[m] * r["n"] for r in subset) / n
               for m in ("abs_mm", "root_mm", "pa_mm", "wrist_mm")}}
    return result


def deduplicate(rows):
    unique = {}
    for row in rows:
        key = (row["identity"], row["variant"])
        if key in unique:
            if any(abs(row[m] - unique[key][m]) > 1e-3
                   for m in ("abs_mm", "root_mm", "pa_mm")):
                raise RuntimeError("Repeated validation sample produced inconsistent scores")
        else:
            unique[key] = row
    return list(unique.values())


class LowNoiseReconstructionEvaluation(Callback):
    def __init__(self, cfg, output_dir):
        self.cfg = cfg
        self.output_dir = Path(output_dir) / "reconstruction_eval"
        self.rows = []

    def on_validation_epoch_start(self, trainer, pl_module):
        self.rows = []

    @torch.no_grad()
    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        device = pl_module.device
        # Evaluate each sample with the same seed independent of batching/rank.
        with torch.random.fork_rng(devices=[device]), torch.autocast("cuda", enabled=False):
            size = int(batch["length"].shape[0])
            for i in range(size):
                item = pl_module._slice_training_batch(copy.deepcopy(batch), i, i + 1, size)
                item = pl_module._prepare_eval_batch(item, "reconstruction", mode=None)
                valid = _get_valid_hand_mask(item, allow_2d_only=False)
                valid = valid & _get_mano_sample_mask(item, 1, device)[:, None, None]
                valid = valid & item["mask"].get("has_bbx_mask", torch.ones_like(valid)).bool()
                valid = valid & (torch.arange(valid.shape[1], device=device)[None, :, None] < item["length"][:, None, None])
                if not bool(valid.any()):
                    continue
                gt = pl_module.endecoder.mano_forward(**item["mano_params_c"])
                target = canonicalize_mano21_joints(gt["joints"], gt["verts"])
                fingerprint = hashlib.sha256(target.cpu().float().numpy().tobytes()).hexdigest()
                identity = str(item.get("source_file", "")) + ":" + fingerprint
                for name, out in predictions(pl_module, item, oracle=True).items():
                    metrics = score(geometry(pl_module, out, item)[0], target[0], valid[0])
                    self.rows.append({"identity": identity, "source_file": str(item.get("source_file", "")),
                                      "variant": name, **metrics})

    def on_validation_epoch_end(self, trainer, pl_module):
        rows = self.rows
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, rows)
            rows = [r for group in gathered for r in group]
        rows = deduplicate(rows)
        summary = summarize(rows)
        if "ddim2" not in summary:
            raise RuntimeError("No eligible reconstruction validation samples; cannot select checkpoint")
        for variant, metrics in summary.items():
            for metric in ("abs_mm", "root_mm", "pa_mm", "wrist_mm"):
                # Already aggregated identically on every rank, with padding removed.
                pl_module.log(f"val_recon/{variant}/{metric}", metrics[metric],
                              sync_dist=False, on_epoch=True, batch_size=1)
        step = int(trainer.global_step)
        stage = "baseline" if trainer.sanity_checking else "validation"
        if trainer.is_global_zero:
            atomic_json(self.output_dir / f"{stage}_step{step:06d}.json", {
                "step": step, "stage": stage, "seed": 17, "cfg": 1, "eta": 0,
                "gt": "Configured validation MANO labels; not common70 official-v7 scoring",
                "split_note": "Existing validation sources are HOT3D test paths and overlap common70; not an independent final test.",
                "checkpoint_monitor": "val_recon/ddim2/root_mm", "summary": summary, "rows": rows})
            print("[B validation] " + json.dumps({"step": step, "stage": stage, "summary": summary}), flush=True)
            if self.cfg.get("common70_enabled", True):
                try:
                    with torch.random.fork_rng(devices=[pl_module.device]), torch.no_grad(), torch.autocast("cuda", enabled=False):
                        run_common70(pl_module, self.cfg, self.output_dir / f"common70_step{step:06d}.json", step)
                except Exception as error:
                    # The diagnostic must not silently disappear or select the model.
                    atomic_json(self.output_dir / f"common70_step{step:06d}.error.json",
                                {"step": step, "error": repr(error)})
                    print(f"[B common70 ERROR] {error!r}", flush=True)
        trainer.strategy.barrier("low_noise_b_evaluation")
        self.rows = []


def run_common70(model, cfg, destination, step):
    from demo.common import load_pt, prepare_demo_sample, move_to_device
    from dataset.camera_geometry import camera_image_hw
    from script.eval_metrics.direct_regression import infer_text
    from script.eval_metrics.h5_sample import load_eval_sample
    from script.eval_metrics.model_metrics import valid_hand_mask
    from script.eval_metrics.rescore_hot3d333_official_v7 import decode_official_gt, HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA
    source = Path(cfg["common70_source"])
    paths = sorted(source.glob("seq_*/inputs/detector/sample.pt"))
    expected = int(cfg.get("common70_expected_clips", 70))
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} common70 clips, found {len(paths)}")
    limit = int(cfg.get("common70_limit", 0))
    if limit:
        paths = paths[:limit]
    rows = []
    device = model.device
    for path in paths:
        seq = int(path.parents[2].name.split("_")[1])
        raw = load_pt(path)
        raw["camera_image_hw"] = camera_image_hw(raw)
        batch = move_to_device(prepare_demo_sample(raw, infer_text(raw, None), "reconstruction"), device)
        batch = model._prepare_eval_batch(batch, "reconstruction", mode=None)
        gtpath = Path(cfg["common70_gt_root"]) / f"seq_{seq}.h5"
        gt_sample = load_eval_sample(gtpath)
        cache = Path(cfg["common70_geometry_cache"]) / f"seq_{seq}.pt"
        payload = load_pt(cache) if cache.is_file() else {}
        if (payload.get("schema") == HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA
            and payload.get("source_h5") == str(gtpath)
            and payload.get("source_mtime_ns") == gtpath.stat().st_mtime_ns):
            gt = torch.as_tensor(payload["joints"], device=device).float()
        else:
            gt, _ = decode_official_gt(gt_sample, device, Path("assets/mano_v1_2"))
            gt = gt.to(device)
        if gt.ndim == 5:
            gt = gt[0]
        mask = valid_hand_mask(gt_sample, raw["bbx_xys"], int(batch["L"])).to(device)
        for name, out in predictions(model, batch).items():
            metrics = score(geometry(model, out, batch)[0], gt, mask)
            if metrics is not None:
                rows.append({"identity": str(path), "seq": seq, "variant": name, **metrics})
        atomic_json(destination, {"step": step, "diagnostic_only": True, "seed": 17,
            "cfg": 1, "eta": 0, "gt": "official-v7", "complete": False, "rows": rows})
    report = {"step": step, "diagnostic_only": True, "seed": 17, "cfg": 1,
              "eta": 0, "gt": "official-v7", "complete": True,
              "summary": summarize(rows), "rows": rows}
    atomic_json(destination, report)
    print("[B common70] " + json.dumps({"step": step, "summary": report["summary"]}), flush=True)
