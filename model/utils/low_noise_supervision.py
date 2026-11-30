"""Opt-in B ablation: add GT-noised supervision without replacing either task."""
import math

import torch


def settings(args, num_steps):
    cfg = args.get("low_noise_supervision", {})
    if not cfg.get("enabled", False):
        return None
    maximum = int(cfg.get("max_timestep", 99))
    probability = float(cfg.get("zero_probability", 0.5))
    weight = float(cfg.get("weight", 0.25))
    warmup = int(cfg.get("warmup_steps", 200))
    if not 1 <= maximum < num_steps:
        raise ValueError("low_noise_supervision.max_timestep outside training schedule")
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("zero_probability must be in [0,1]")
    if not math.isfinite(weight) or weight < 0 or warmup < 0:
        raise ValueError("low-noise weight/warmup must be non-negative")
    return maximum, probability, weight, warmup


def low_timesteps(batch_size, device, maximum, zero_probability):
    t = torch.randint(1, maximum + 1, (batch_size,), device=device)
    return t.masked_fill(torch.rand(batch_size, device=device) < zero_probability, 0)


def add_low_noise_loss(model, prepared_batch, reference_loss):
    """Reuse diffusion conditions, but only noise genuine MANO targets.

    Preserve the original two forwards and their losses. The extra forward has
    the same loss functions and masks; no model-generated x0 is used. Restoring
    RNG keeps this branch from advancing the ordinary training random stream.
    """
    dm = model.pipeline.diffusion
    cfg = settings(model.pipeline.args, dm.train_diffusion.num_timesteps)
    if cfg is None:
        return reference_loss.new_zeros(())
    maximum, probability, weight, warmup = cfg
    step = int(model.global_step)
    scale = weight * (min((step + 1) / warmup, 1.0) if warmup else 1.0)
    size = int(prepared_batch["motion"].shape[0])
    device = prepared_batch["motion"].device
    eligible = dm._sample_level_bool_mask(prepared_batch.get("mask", {}), "has_mano", size, device, True).clone()
    eligible &= ~dm._sample_level_2d_only_mask(prepared_batch, size, device)
    eligible &= prepared_batch["target_x_mask"].reshape(size, -1).any(dim=1)
    indices = eligible.nonzero(as_tuple=False).flatten()
    count = indices.numel()
    raw_loss = reference_loss.new_zeros(())
    mean_t = raw_loss.detach()
    zero_fraction = raw_loss.detach()
    if count and scale:
        low_batch = model._index_training_batch(prepared_batch, indices, size)
        low_batch["B"] = count
        low_batch.pop("regression_outputs", None)
        rng_devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=rng_devices):
            t = low_timesteps(count, device, maximum, probability)
            low_batch["_low_noise_b_timesteps"] = t
            result = model.pipeline.forward(low_batch, train=True, mode="diffusion")
        raw_loss = result["loss"]
        mean_t = t.float().mean()
        zero_fraction = (t == 0).float().mean()
        if bool(result["model_output"]["xstart_reg_mask"].any()):
            raise RuntimeError("B must use GT anchors, never regression anchors")
    weighted = raw_loss * (scale * count / size)
    for name, value in {
        "loss": raw_loss.detach(), "weighted_loss": weighted.detach(),
        "weight": scale, "eligible_fraction": count / size,
        "t_mean": mean_t, "t0_fraction": zero_fraction,
    }.items():
        model.log("train_low_noise/" + name, value, on_step=True, on_epoch=False,
                  sync_dist=True, batch_size=size)
    return weighted
