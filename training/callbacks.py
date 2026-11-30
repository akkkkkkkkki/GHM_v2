"""PyTorch Lightning callbacks for memory cleanup, timing, grad norms, and grouped clipping."""
from __future__ import annotations

import gc
import os
import time

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
import torch

class MemoryCleanupCallback(Callback):
    """Periodically clear GPU memory to prevent OOM."""

    def __init__(self, cleanup_interval: int = 1):
        super().__init__()
        self.cleanup_interval = cleanup_interval

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module) -> None:
        if trainer.current_epoch % self.cleanup_interval == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if getattr(trainer, "is_global_zero", True):
                mem_allocated = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
                mem_reserved = torch.cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else 0
                print(
                    f"[memory] epoch {trainer.current_epoch + 1} "
                    f"allocated={mem_allocated:.2f}GB reserved={mem_reserved:.2f}GB",
                    flush=True,
                )


import gc


class EpochProgressPrinter(Callback):
    def _should_print(self, trainer: pl.Trainer) -> bool:
        return getattr(trainer, "is_global_zero", True)

    def _fmt_epoch(self, trainer: pl.Trainer) -> str:
        return f"{trainer.current_epoch + 1}/{trainer.max_epochs}"

    def on_fit_start(self, trainer: pl.Trainer, pl_module) -> None:
        if not self._should_print(trainer):
            return
        print(
            (
                f"[fit] start max_epochs={trainer.max_epochs} "
                f"devices={trainer.num_devices} "
                f"log_dir={trainer.default_root_dir}"
            ),
            flush=True,
        )

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module) -> None:
        if not self._should_print(trainer):
            return
        self._epoch_start_time = time.time()
        print(f"[train] epoch {self._fmt_epoch(trainer)} start", flush=True)

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module) -> None:
        if not self._should_print(trainer) or trainer.sanity_checking:
            return
        print(f"[val] epoch {self._fmt_epoch(trainer)} start", flush=True)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module) -> None:
        if not self._should_print(trainer) or trainer.sanity_checking:
            return
        print(f"[val] epoch {self._fmt_epoch(trainer)} end", flush=True)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module) -> None:
        if not self._should_print(trainer):
            return
        epoch_time = time.time() - getattr(self, "_epoch_start_time", time.time())
        print(
            f"[train] epoch {self._fmt_epoch(trainer)} end global_step={trainer.global_step} epoch_time={epoch_time:.1f}s",
            flush=True,
        )


class TimingCallback(Callback):
    def __init__(self) -> None:
        super().__init__()
        self.enabled = os.environ.get("DEBUG_TIMING", "0").upper() in {"1", "TRUE", "YES", "ON"}
        self.every = max(int(os.environ.get("DEBUG_TIMING_EVERY", "10")), 1)
        self._last_batch_end: float | None = None

    def _should_print(self, trainer: pl.Trainer, batch_idx: int) -> bool:
        return self.enabled and getattr(trainer, "is_global_zero", True) and batch_idx % self.every == 0

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module) -> None:
        if self.enabled:
            self._last_batch_end = time.perf_counter()

    def on_train_batch_start(self, trainer: pl.Trainer, pl_module, batch, batch_idx: int) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        gap = 0.0 if self._last_batch_end is None else now - self._last_batch_end
        if self._should_print(trainer, batch_idx):
            print(
                f"[timing][loader][step={trainer.global_step}][batch_idx={batch_idx}] gap={gap:.3f}s",
                flush=True,
            )

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module, outputs, batch, batch_idx: int) -> None:
        if self.enabled:
            self._last_batch_end = time.perf_counter()


class GradientNormLoggingCallback(Callback):
    """Log unscaled gradients immediately before Lightning clips them."""

    def __init__(
        self,
        every_n_steps: int = 1,
        log_module_norms: bool = True,
    ) -> None:
        super().__init__()
        if every_n_steps < 1:
            raise ValueError("gradient-norm every_n_steps must be >= 1")
        self.every_n_steps = every_n_steps
        self.log_module_norms = log_module_norms
        self._last_logged_step = -1

    @staticmethod
    def _optimizer_parameters(optimizer) -> list[torch.nn.Parameter]:
        parameters = []
        seen = set()
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                parameter_id = id(parameter)
                if parameter_id in seen:
                    continue
                seen.add(parameter_id)
                parameters.append(parameter)
        return parameters

    @staticmethod
    def _squared_gradient_norms(
        parameters: list[torch.nn.Parameter],
    ) -> dict[int, torch.Tensor]:
        squared_norms = {}
        for parameter in parameters:
            if parameter.grad is None:
                continue
            gradient = parameter.grad.detach()
            if gradient.is_sparse:
                gradient = gradient.coalesce().values()
            norm = torch.linalg.vector_norm(
                gradient,
                ord=2,
                dtype=torch.float32,
            )
            squared_norms[id(parameter)] = norm.square()
        return squared_norms

    @staticmethod
    def _norm_from_parameters(
        parameters,
        squared_norms: dict[int, torch.Tensor],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        terms = [
            squared_norms[id(parameter)]
            for parameter in parameters
            if id(parameter) in squared_norms
        ]
        if not terms:
            return reference.new_zeros(())
        return torch.stack(terms).sum().sqrt()

    @staticmethod
    def _module_groups(pl_module) -> dict[str, torch.nn.Module]:
        denoiser = pl_module.pipeline.diffusion.denoiser
        groups = {"denoiser": denoiser}
        blocks = getattr(denoiser, "blocks", None)
        if blocks is not None and len(blocks) > 0:
            groups["last_block"] = blocks[-1]
        final_layer = getattr(denoiser, "final_layer", None)
        if isinstance(final_layer, torch.nn.Module):
            groups["xstart_head"] = final_layer
        pred_cam_head = getattr(denoiser, "pred_cam_head", None)
        if isinstance(pred_cam_head, torch.nn.Module):
            groups["pred_cam_head"] = pred_cam_head
        return groups

    @staticmethod
    def _clip_algorithm_name(trainer: pl.Trainer) -> str:
        algorithm = getattr(trainer, "gradient_clip_algorithm", None)
        if algorithm is None:
            return "norm"
        return str(getattr(algorithm, "value", algorithm)).lower()

    def measure(self, trainer: pl.Trainer, pl_module, optimizer) -> dict[str, torch.Tensor]:
        parameters = self._optimizer_parameters(optimizer)
        squared_norms = self._squared_gradient_norms(parameters)
        reference = next(iter(squared_norms.values()), None)
        if reference is None:
            reference = torch.zeros((), device=pl_module.device, dtype=torch.float32)

        total_norm = self._norm_from_parameters(
            parameters,
            squared_norms,
            reference,
        )
        metrics = {"pre_clip_total": total_norm}

        if self.log_module_norms:
            safe_total = total_norm.clamp_min(torch.finfo(total_norm.dtype).tiny)
            for name, module in self._module_groups(pl_module).items():
                module_norm = self._norm_from_parameters(
                    module.parameters(),
                    squared_norms,
                    reference,
                )
                metrics[f"pre_clip_{name}"] = module_norm
                metrics[f"fraction_{name}"] = module_norm / safe_total

        clip_val = float(getattr(trainer, "gradient_clip_val", 0.0) or 0.0)
        finite = torch.isfinite(total_norm)
        if clip_val > 0.0 and self._clip_algorithm_name(trainer) == "norm":
            clip_scale = (clip_val / (total_norm + 1.0e-6)).clamp(max=1.0)
            clip_scale = torch.where(finite, clip_scale, total_norm.new_zeros(()))
            post_clip_norm = total_norm * clip_scale
            clip_triggered = (finite & (total_norm > clip_val)).to(total_norm.dtype)
        else:
            clip_scale = total_norm.new_ones(())
            post_clip_norm = total_norm
            clip_triggered = total_norm.new_zeros(())

        metrics.update(
            {
                "post_clip_total_expected": post_clip_norm,
                "clip_scale": clip_scale,
                "clip_triggered": clip_triggered,
                "finite": finite.to(total_norm.dtype),
                "parameter_count": total_norm.new_tensor(float(len(squared_norms))),
            }
        )
        return metrics

    def on_fit_start(self, trainer: pl.Trainer, pl_module) -> None:
        if not getattr(trainer, "is_global_zero", True):
            return
        print(
            "[grad_norm] enabled "
            f"every_n_steps={self.every_n_steps} "
            f"clip_val={trainer.gradient_clip_val} "
            f"clip_algorithm={self._clip_algorithm_name(trainer)} "
            f"module_norms={self.log_module_norms}",
            flush=True,
        )

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        step = int(trainer.global_step)
        if step % self.every_n_steps != 0 or step == self._last_logged_step:
            return
        self._last_logged_step = step
        metrics = self.measure(trainer, pl_module, optimizer)
        for name, value in metrics.items():
            pl_module.log(
                f"train/grad_norm/{name}",
                value,
                on_step=True,
                on_epoch=True,
                logger=True,
                prog_bar=False,
                sync_dist=False,
                batch_size=1,
            )


class GroupedGradientClippingCallback(Callback):
    """Clip the camera head separately so it cannot set the global clip scale."""

    def __init__(
        self,
        pred_cam_head_max_norm: float,
        other_max_norm: float,
        every_n_steps: int = 1,
    ) -> None:
        super().__init__()
        if pred_cam_head_max_norm <= 0.0 or other_max_norm <= 0.0:
            raise ValueError("grouped gradient max norms must be positive")
        if every_n_steps < 1:
            raise ValueError("grouped gradient logging interval must be >= 1")
        self.pred_cam_head_max_norm = float(pred_cam_head_max_norm)
        self.other_max_norm = float(other_max_norm)
        self.every_n_steps = int(every_n_steps)
        self._last_clipped_step = -1

    @staticmethod
    def _parameter_groups(pl_module, optimizer):
        parameters = GradientNormLoggingCallback._optimizer_parameters(optimizer)
        pred_cam_head = getattr(
            pl_module.pipeline.diffusion.denoiser,
            "pred_cam_head",
            None,
        )
        if not isinstance(pred_cam_head, torch.nn.Module):
            raise RuntimeError(
                "grouped gradient clipping requires denoiser.pred_cam_head"
            )
        pred_cam_ids = {id(parameter) for parameter in pred_cam_head.parameters()}
        pred_cam_parameters = [
            parameter for parameter in parameters if id(parameter) in pred_cam_ids
        ]
        other_parameters = [
            parameter for parameter in parameters if id(parameter) not in pred_cam_ids
        ]
        if not pred_cam_parameters or not other_parameters:
            raise RuntimeError(
                "grouped gradient clipping requires non-empty pred_cam_head and other groups"
            )
        return {
            "pred_cam_head": pred_cam_parameters,
            "other": other_parameters,
        }

    @staticmethod
    def _group_norm(parameters, reference):
        squared_norms = GradientNormLoggingCallback._squared_gradient_norms(
            parameters
        )
        return GradientNormLoggingCallback._norm_from_parameters(
            parameters,
            squared_norms,
            reference,
        ), len(squared_norms)

    def clip(self, pl_module, optimizer) -> dict[str, torch.Tensor]:
        groups = self._parameter_groups(pl_module, optimizer)
        all_parameters = [
            parameter for parameters in groups.values() for parameter in parameters
        ]
        all_squared_norms = GradientNormLoggingCallback._squared_gradient_norms(
            all_parameters
        )
        reference = next(iter(all_squared_norms.values()), None)
        if reference is None:
            reference = torch.zeros(
                (), device=pl_module.device, dtype=torch.float32
            )

        limits = {
            "pred_cam_head": self.pred_cam_head_max_norm,
            "other": self.other_max_norm,
        }
        metrics = {}
        pre_norms = []
        post_norms = []
        for name, parameters in groups.items():
            pre_norm = GradientNormLoggingCallback._norm_from_parameters(
                parameters,
                all_squared_norms,
                reference,
            )
            finite = torch.isfinite(pre_norm)
            clip_triggered = finite & (pre_norm > limits[name])
            clip_scale = (limits[name] / (pre_norm + 1.0e-6)).clamp(max=1.0)
            if bool(clip_triggered.item()):
                # The group norm was already computed above. clip_grad_norm_
                # would scan the same gradients again to recompute it, then a
                # third scan was previously used only to report post_norm.
                for parameter in parameters:
                    if parameter.grad is not None:
                        parameter.grad.detach().mul_(
                            clip_scale.to(
                                device=parameter.grad.device,
                                dtype=parameter.grad.dtype,
                            )
                        )
            post_norm = torch.where(finite, pre_norm * clip_scale, pre_norm)
            parameter_count = sum(
                id(parameter) in all_squared_norms for parameter in parameters
            )
            scale = torch.where(finite, clip_scale, pre_norm.new_zeros(()))
            metrics.update(
                {
                    f"{name}/pre_norm": pre_norm,
                    f"{name}/post_norm": post_norm,
                    f"{name}/scale": scale,
                    f"{name}/clip_triggered": (
                        clip_triggered
                    ).to(pre_norm.dtype),
                    f"{name}/finite": finite.to(pre_norm.dtype),
                    f"{name}/parameter_count": pre_norm.new_tensor(
                        float(parameter_count)
                    ),
                }
            )
            pre_norms.append(pre_norm.square())
            post_norms.append(post_norm.square())

        metrics["combined/pre_norm"] = torch.stack(pre_norms).sum().sqrt()
        metrics["combined/post_norm"] = torch.stack(post_norms).sum().sqrt()
        return metrics

    def on_fit_start(self, trainer: pl.Trainer, pl_module) -> None:
        if not getattr(trainer, "is_global_zero", True):
            return
        if float(getattr(trainer, "gradient_clip_val", 0.0) or 0.0) != 0.0:
            raise RuntimeError(
                "Lightning global gradient_clip_val must be 0 when grouped clipping is enabled"
            )
        print(
            "[grouped_grad_clip] enabled "
            f"pred_cam_head_max_norm={self.pred_cam_head_max_norm:g} "
            f"other_max_norm={self.other_max_norm:g} "
            f"every_n_steps={self.every_n_steps}",
            flush=True,
        )

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        step = int(trainer.global_step)
        if step == self._last_clipped_step:
            return
        self._last_clipped_step = step
        metrics = self.clip(pl_module, optimizer)
        if step % self.every_n_steps != 0:
            return
        for name, value in metrics.items():
            pl_module.log(
                f"train/grouped_grad_clip/{name}",
                value,
                on_step=True,
                on_epoch=False,
                logger=True,
                prog_bar=False,
                sync_dist=False,
                batch_size=1,
            )
