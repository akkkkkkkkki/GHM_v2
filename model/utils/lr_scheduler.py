"""Optimizer-step schedules that remain at their floor after decay."""

import math

from torch.optim.lr_scheduler import CosineAnnealingLR


class ClampedCosineAnnealingLR(CosineAnnealingLR):
    """One cosine decay, then hold eta_min (no rise after T_max steps).

    Configure Lightning with interval="step", frequency=1. ``last_epoch``
    follows PyTorch's naming but counts optimizer updates in this mode.
    """

    def __init__(self, optimizer, T_max, eta_min=0.0, last_epoch=-1):
        if (
            isinstance(T_max, bool)
            or not math.isfinite(T_max)
            or int(T_max) != T_max
            or T_max <= 0
        ):
            raise ValueError("T_max must be a positive integer optimizer-step count")
        if not math.isfinite(eta_min) or eta_min < 0:
            raise ValueError("eta_min must be finite and non-negative")
        if any(
            eta_min > group.get("initial_lr", group["lr"])
            for group in optimizer.param_groups
        ):
            raise ValueError("eta_min must not exceed any initial learning rate")
        self._schedule_kind = "clamped_cosine_optimizer_steps_v1"
        super().__init__(
            optimizer, T_max=int(T_max), eta_min=eta_min, last_epoch=last_epoch
        )

    def get_lr(self):
        return self._get_closed_form_lr()

    def _get_closed_form_lr(self):
        progress = min(max(self.last_epoch, 0), self.T_max) / self.T_max
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.eta_min + (base_lr - self.eta_min) * factor
            for base_lr in self.base_lrs
        ]

    def load_state_dict(self, state_dict):
        # Loading an old epoch scheduler would silently restore T_max=500 and
        # interpret its epoch counter as optimizer steps. Require an explicit
        # migration, or weights-only initialization, instead of doing that.
        if state_dict.get("_schedule_kind") != self._schedule_kind:
            raise ValueError(
                "Cannot resume an epoch/other scheduler as an optimizer-step "
                "schedule. Use a matching checkpoint, explicitly migrate the "
                "scheduler state, or use --weights-only-ckpt-path for a new run."
            )
        if any(
            state_dict.get(key) != getattr(self, key)
            for key in ("T_max", "eta_min")
        ):
            raise ValueError(
                "Checkpoint T_max/eta_min differ from the configured step schedule"
            )
        super().load_state_dict(state_dict)


class LinearWarmupClampedCosineAnnealingLR(ClampedCosineAnnealingLR):
    """Linear warmup followed by one clamped cosine decay.

    ``T_max`` is the total optimizer-step horizon, including warmup. At step 0
    the learning rate is ``warmup_start_lr``; it reaches each parameter group's
    configured base learning rate at ``warmup_steps``, then decays to
    ``eta_min`` at ``T_max`` and remains there.
    """

    def __init__(
        self,
        optimizer,
        T_max,
        warmup_steps=4000,
        warmup_start_lr=None,
        eta_min=0.0,
        last_epoch=-1,
    ):
        if (
            isinstance(T_max, bool)
            or not math.isfinite(T_max)
            or int(T_max) != T_max
            or T_max <= 0
        ):
            raise ValueError("T_max must be a positive integer optimizer-step count")
        if (
            isinstance(warmup_steps, bool)
            or not math.isfinite(warmup_steps)
            or int(warmup_steps) != warmup_steps
            or warmup_steps < 0
        ):
            raise ValueError("warmup_steps must be a non-negative integer")
        if int(warmup_steps) >= int(T_max):
            raise ValueError("warmup_steps must be smaller than T_max")
        if warmup_start_lr is None:
            warmup_start_lr = eta_min
        if not math.isfinite(warmup_start_lr) or warmup_start_lr < 0:
            raise ValueError("warmup_start_lr must be finite and non-negative")
        if any(
            warmup_start_lr > group.get("initial_lr", group["lr"])
            for group in optimizer.param_groups
        ):
            raise ValueError(
                "warmup_start_lr must not exceed any initial learning rate"
            )
        self.warmup_steps = int(warmup_steps)
        self.warmup_start_lr = float(warmup_start_lr)
        super().__init__(
            optimizer,
            T_max=T_max,
            eta_min=eta_min,
            last_epoch=last_epoch,
        )
        self._schedule_kind = "linear_warmup_clamped_cosine_optimizer_steps_v1"

    def _get_closed_form_lr(self):
        step = min(max(self.last_epoch, 0), self.T_max)
        if self.warmup_steps > 0 and step < self.warmup_steps:
            progress = step / self.warmup_steps
            return [
                self.warmup_start_lr
                + (base_lr - self.warmup_start_lr) * progress
                for base_lr in self.base_lrs
            ]

        decay_steps = self.T_max - self.warmup_steps
        progress = (step - self.warmup_steps) / decay_steps
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.eta_min + (base_lr - self.eta_min) * factor
            for base_lr in self.base_lrs
        ]

    def load_state_dict(self, state_dict):
        if state_dict.get("_schedule_kind") != self._schedule_kind:
            raise ValueError(
                "Cannot resume a different scheduler as a linear-warmup "
                "optimizer-step schedule. Use a matching checkpoint or "
                "--weights-only-ckpt-path for a new schedule."
            )
        if any(
            state_dict.get(key) != getattr(self, key)
            for key in (
                "T_max",
                "eta_min",
                "warmup_steps",
                "warmup_start_lr",
            )
        ):
            raise ValueError(
                "Checkpoint warmup/cosine settings differ from the configured "
                "optimizer-step schedule"
            )
        CosineAnnealingLR.load_state_dict(self, state_dict)
