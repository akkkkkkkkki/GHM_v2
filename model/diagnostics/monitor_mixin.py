"""Training/validation loss logging, Jacobian diagnostics, timing, and spike monitoring."""
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import time

import torch

from model.conditioning.camera_and_cfg import (
    GENERATION_CFG_STATE_INELIGIBLE,
    GENERATION_CFG_STATE_SCENE_ONLY,
    GENERATION_CFG_STATE_TEXT_SCENE,
    GENERATION_CFG_STATE_TEXT_WRIST_SCENE,
)
from model.utils.loss_parameter_gradient import measure_weighted_loss_parameter_gradients


class DiagnosticsMixin:
    """Diagnostic, logging, and profiling methods mixed into GENHAND."""

    def _loss_jacobian_output_groups(
        self,
        pred_x_start: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        endecoder = self.endecoder
        per_hand = int(endecoder.motion_dim_per_hand)
        if pred_x_start.shape[-1] != int(endecoder.motion_dim_total):
            raise ValueError(
                "loss_jacobian expected pred_x_start motion dim "
                f"{int(endecoder.motion_dim_total)}, got {pred_x_start.shape[-1]}"
            )

        def both_hands(*field_names: str) -> torch.Tensor:
            indices = []
            for field_name in field_names:
                field_index = endecoder.indices_per_hand.get(field_name)
                if field_index is None:
                    continue
                field_index = field_index.to(
                    device=pred_x_start.device,
                    dtype=torch.long,
                )
                indices.extend((field_index, field_index + per_hand))
            if not indices:
                return torch.empty(
                    0,
                    device=pred_x_start.device,
                    dtype=torch.long,
                )
            return torch.cat(indices)

        return {
            "pose_shape": both_hands("hand_pose_r6d", "betas"),
            "direct_go": both_hands(
                "global_orient_c_r6d",
                "global_orient_r6d",
            ),
            "delta_go": both_hands(
                "delta_global_orient_prev_r6d",
                "delta_global_orient_c0_r6d",
                "global_orient_c0_r6d",
                "global_orient_gv_r6d",
            ),
            "translation": both_hands(
                "transl_delta_prev_local",
                "transl_c0",
                "transl_vel_c0",
                "local_transl_vel",
            ),
            "all_motion": torch.arange(
                pred_x_start.shape[-1],
                device=pred_x_start.device,
                dtype=torch.long,
            ),
        }

    def _loss_jacobian_weight(self, loss_name: str) -> float:
        weight_aliases = {
            "simple_loss": "simple",
            # When the diffusion timestep schedule is enabled this scalar,
            # rather than raw transl_c0_loss, is the one added to total loss.
            "transl_c0_diffusion_timestep_weighted_loss": "transl_c0",
        }
        weight_name = weight_aliases.get(loss_name, loss_name)
        if weight_name.endswith("_loss"):
            weight_name = weight_name[:-5]
        try:
            return float(self.pipeline.weights.get(weight_name, 0.0))
        except (TypeError, ValueError, AttributeError):
            return 0.0

    @staticmethod
    def _loss_jacobian_short_name(loss_name: str) -> str:
        return loss_name[:-5] if loss_name.endswith("_loss") else loss_name

    def _log_grouped_loss_jacobian(
        self,
        outputs_mode: dict,
        mode: str,
        batch: dict,
    ) -> None:
        if not self.loss_jacobian_enabled or mode not in self.loss_jacobian_modes:
            return
        step = int(self.global_step)
        if step % self.loss_jacobian_every_n_steps != 0:
            return
        if self._loss_jacobian_last_step.get(mode) == step:
            return

        model_output = outputs_mode.get("model_output", {})
        pred_x_start = (
            model_output.get("pred_x_start")
            if isinstance(model_output, dict)
            else None
        )
        if not torch.is_tensor(pred_x_start) or not pred_x_start.requires_grad:
            return

        groups = self._loss_jacobian_output_groups(pred_x_start)
        weighted_gradients: dict[str, torch.Tensor] = {}
        for loss_name in self.loss_jacobian_losses:
            loss = outputs_mode.get(loss_name)
            weight = self._loss_jacobian_weight(loss_name)
            if (
                not torch.is_tensor(loss)
                or loss.ndim != 0
                or not loss.requires_grad
                or weight <= 0.0
            ):
                continue
            gradient = torch.autograd.grad(
                loss * weight,
                pred_x_start,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if gradient is not None:
                weighted_gradients[loss_name] = gradient.detach().float()

        if not weighted_gradients:
            return
        self._loss_jacobian_last_step[mode] = step
        if not self._loss_jacobian_announced:
            print(
                "[loss_jacobian] enabled "
                f"every_n_steps={self.loss_jacobian_every_n_steps} "
                f"modes={sorted(self.loss_jacobian_modes)} "
                f"losses={list(self.loss_jacobian_losses)}",
                flush=True,
            )
            self._loss_jacobian_announced = True

        batch_size = int(batch["B"])
        group_vectors: dict[tuple[str, str], torch.Tensor] = {}
        for loss_name, gradient in weighted_gradients.items():
            short_name = self._loss_jacobian_short_name(loss_name)
            all_norm = torch.linalg.vector_norm(gradient)
            safe_all_norm = all_norm.clamp_min(torch.finfo(torch.float32).tiny)
            for group_name, group_index in groups.items():
                if group_index.numel() == 0:
                    continue
                vector = gradient.index_select(-1, group_index).reshape(-1)
                group_vectors[(loss_name, group_name)] = vector
                group_norm = torch.linalg.vector_norm(vector)
                self.log(
                    f"train/loss_jacobian/{mode}/{short_name}/norm/{group_name}",
                    group_norm,
                    on_step=True,
                    on_epoch=False,
                    logger=True,
                    prog_bar=False,
                    sync_dist=False,
                    batch_size=batch_size,
                )
                if group_name != "all_motion":
                    self.log(
                        f"train/loss_jacobian/{mode}/{short_name}/fraction/{group_name}",
                        group_norm / safe_all_norm,
                        on_step=True,
                        on_epoch=False,
                        logger=True,
                        prog_bar=False,
                        sync_dist=False,
                        batch_size=batch_size,
                    )

        loss_names = list(weighted_gradients)
        for left_index, left_name in enumerate(loss_names):
            for right_name in loss_names[left_index + 1:]:
                pair_name = (
                    f"{self._loss_jacobian_short_name(left_name)}__"
                    f"{self._loss_jacobian_short_name(right_name)}"
                )
                for group_name in groups:
                    left = group_vectors.get((left_name, group_name))
                    right = group_vectors.get((right_name, group_name))
                    if left is None or right is None:
                        continue
                    denominator = (
                        torch.linalg.vector_norm(left)
                        * torch.linalg.vector_norm(right)
                    )
                    if not bool((denominator > 0.0).item()):
                        continue
                    cosine = torch.dot(left, right) / denominator
                    self.log(
                        f"train/loss_jacobian/{mode}/cos/{pair_name}/{group_name}",
                        cosine,
                        on_step=True,
                        on_epoch=False,
                        logger=True,
                        prog_bar=False,
                        sync_dist=False,
                        batch_size=batch_size,
                    )

    def _loss_parameter_jacobian_parameter_groups(
        self,
    ) -> dict[str, tuple[torch.nn.Parameter, ...]]:
        denoiser = self.pipeline.diffusion.denoiser
        camera_parameters = []
        for module_name in ("cam_angvel_embedder", "cam_tvel_embedder"):
            module = getattr(self, module_name, None)
            if isinstance(module, torch.nn.Module):
                camera_parameters.extend(module.parameters())
        available_groups: dict[str, tuple[torch.nn.Parameter, ...]] = {
            "last_block": tuple(denoiser.blocks[-1].parameters()),
            "xstart_head": tuple(denoiser.final_layer.parameters()),
            # The direct physical-camera branch is disjoint from pred_x_start
            # and therefore cannot be diagnosed by the output-space loss
            # Jacobian. Expose it explicitly for parameter-space probes.
            "pred_cam_head": tuple(denoiser.pred_cam_head.parameters()),
            # GENHAND prepares these shared camera conditions before entering
            # the denoiser. The similarly named denoiser-local embedders are
            # legacy modules and are not on this training path.
            "camera_embedder": tuple(camera_parameters),
        }
        selected_groups = {
            group_name: available_groups[group_name]
            for group_name in self.loss_parameter_jacobian_groups
        }
        empty_groups = [
            group_name
            for group_name, parameters in selected_groups.items()
            if not any(parameter.requires_grad for parameter in parameters)
        ]
        if empty_groups:
            raise RuntimeError(
                "loss_parameter_jacobian selected empty/non-trainable groups: "
                f"{empty_groups}"
            )
        return selected_groups

    def _log_loss_parameter_jacobian(
        self,
        outputs_mode: dict,
        mode: str,
        batch: dict,
    ) -> None:
        """Log exact per-loss gradients for selected shared parameter groups.

        All DDP ranks execute the same reverse passes. TensorBoard keeps the
        rank-zero values because these diagnostics describe a representative
        local batch rather than a distributed aggregate gradient.
        """

        if (
            not self.loss_parameter_jacobian_enabled
            or mode not in self.loss_parameter_jacobian_modes
        ):
            return
        step = int(self.global_step)
        if step % self.loss_parameter_jacobian_every_n_steps != 0:
            return
        if self._loss_parameter_jacobian_last_step.get(mode) == step:
            return

        weighted_losses = {}
        for loss_name in self.loss_parameter_jacobian_losses:
            loss = outputs_mode.get(loss_name)
            weight = self._loss_jacobian_weight(loss_name)
            if (
                not torch.is_tensor(loss)
                or loss.ndim != 0
                or not loss.requires_grad
                or weight <= 0.0
            ):
                continue
            weighted_losses[loss_name] = loss * weight
        if not weighted_losses:
            return

        parameter_groups = self._loss_parameter_jacobian_parameter_groups()
        metrics = measure_weighted_loss_parameter_gradients(
            weighted_losses,
            parameter_groups,
        )
        if not metrics.norms:
            return

        self._loss_parameter_jacobian_last_step[mode] = step
        if not self._loss_parameter_jacobian_announced:
            print(
                "[loss_parameter_jacobian] enabled "
                f"every_n_steps={self.loss_parameter_jacobian_every_n_steps} "
                f"modes={sorted(self.loss_parameter_jacobian_modes)} "
                f"losses={list(self.loss_parameter_jacobian_losses)} "
                f"groups={list(self.loss_parameter_jacobian_groups)}",
                flush=True,
            )
            self._loss_parameter_jacobian_announced = True

        batch_size = int(batch["B"])
        for (loss_name, group_name), norm in metrics.norms.items():
            short_name = self._loss_jacobian_short_name(loss_name)
            self.log(
                "train/loss_parameter_jacobian/"
                f"{mode}/{short_name}/norm/{group_name}",
                norm,
                on_step=True,
                on_epoch=False,
                logger=True,
                prog_bar=False,
                sync_dist=False,
                batch_size=batch_size,
            )

        for (left_name, right_name, group_name), cosine in metrics.cosines.items():
            pair_name = (
                f"{self._loss_jacobian_short_name(left_name)}__"
                f"{self._loss_jacobian_short_name(right_name)}"
            )
            self.log(
                "train/loss_parameter_jacobian/"
                f"{mode}/cos/{pair_name}/{group_name}",
                cosine,
                on_step=True,
                on_epoch=False,
                logger=True,
                prog_bar=False,
                sync_dist=False,
                batch_size=batch_size,
            )

    def _timing_sync(self) -> None:
        if self.timing and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _timing_start(self) -> float:
        self._timing_sync()
        return time.perf_counter()

    def _timing_elapsed(self, start: float) -> float:
        self._timing_sync()
        return time.perf_counter() - start

    def _should_print_timing(self, batch_idx: int) -> bool:
        if not self.timing:
            return False
        trainer = getattr(self, "trainer", None)
        if trainer is not None and not getattr(trainer, "is_global_zero", True):
            return False
        return batch_idx % self.timing_every == 0

    @staticmethod
    def _format_timing(prefix: str, timings: dict[str, float]) -> str:
        parts = [prefix]
        for key, value in timings.items():
            if key.endswith("_gb"):
                parts.append(f"{key}={value:.3f}GB")
            else:
                parts.append(f"{key}={value:.3f}s")
        return " ".join(parts)

    @staticmethod
    def _process_rss_gb() -> float | None:
        try:
            with open("/proc/self/statm", "r", encoding="utf-8") as f:
                fields = f.read().split()
            rss_pages = int(fields[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return rss_pages * page_size / 1024**3
        except (OSError, ValueError, IndexError):
            return None

    def _memory_timing_fields(self) -> dict[str, float]:
        fields: dict[str, float] = {}
        rss_gb = self._process_rss_gb()
        if rss_gb is not None:
            fields["rss_gb"] = rss_gb
        if torch.cuda.is_available():
            fields["cuda_alloc_gb"] = torch.cuda.memory_allocated() / 1024**3
            fields["cuda_reserved_gb"] = torch.cuda.memory_reserved() / 1024**3
            fields["cuda_peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 1024**3
            fields["cuda_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 1024**3
        return fields

    def _log_loss_scalars(self, outputs_mode, prefix, batch_size, on_step, on_epoch, sync_dist=True):
        diagnostic_scalars = {
            "xstart_reg_ratio",
            "t_mean",
            "noise_curriculum_active",
            "simple_loss_sample_weight_mean",
            "global_orient_c_error_deg",
            "delta_global_orient_c0_error_deg",
            "delta_global_orient_prev_error_deg",
            "go_c0_to_ci_consistency_error_deg",
            "go_c0_to_ci_consistency_t_eligible_ratio",
            "go_consistency_teacher_lag_error_deg",
            "go_consistency_teacher_ema_updates",
            "transl_c0_to_ci_consistency_error_cm",
            "transl_c0_diffusion_low_noise_selected_ratio",
            "transl_c0_diffusion_low_noise_effective_weight",
            "transl_c0_diffusion_timestep_weight_mean",
        }
        for key, value in outputs_mode.items():
            if not torch.is_tensor(value) or value.ndim != 0:
                continue
            if key == "loss":
                log_name = f"{prefix}/loss"
            elif key.endswith("_loss"):
                log_name = f"{prefix}/{key}"
            elif key in diagnostic_scalars:
                log_name = f"{prefix}/{key}"
            else:
                continue
            self.log(
                log_name,
                value,
                on_step=on_step,
                on_epoch=on_epoch,
                prog_bar=False,
                logger=True,
                sync_dist=sync_dist,
                batch_size=batch_size,
            )

    def _log_train_mode_losses(self, outputs_mode, mode, batch):
        self._log_loss_scalars(
            outputs_mode,
            prefix=f"train/{mode}",
            batch_size=int(batch["B"]),
            on_step=True,
            on_epoch=True,
            sync_dist=False,
        )
        state_ids = batch.get("condition_mask", {}).get(
            "generation_cfg_state"
        )
        if not torch.is_tensor(state_ids):
            return
        eligible = state_ids != GENERATION_CFG_STATE_INELIGIBLE
        eligible_count = eligible.float().sum().clamp_min(1.0)
        metrics = {
            "cfg_state_eligible_ratio": eligible.float().mean(),
            "cfg_state_text_scene_ratio": (
                (state_ids == GENERATION_CFG_STATE_TEXT_SCENE).float().sum()
                / eligible_count
            ),
            "cfg_state_text_wrist_scene_ratio": (
                (state_ids == GENERATION_CFG_STATE_TEXT_WRIST_SCENE).float().sum()
                / eligible_count
            ),
            "cfg_state_scene_only_ratio": (
                (state_ids == GENERATION_CFG_STATE_SCENE_ONLY).float().sum()
                / eligible_count
            ),
        }
        for name, value in metrics.items():
            self.log(
                f"train/{mode}/{name}",
                value,
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=False,
                batch_size=int(batch["B"]),
            )

    def _log_scene_condition_status(self, batch, mode):
        expected = bool(batch.get("_scene_condition_expected", False))
        prepared = bool(batch.get("_scene_condition_prepared", False))
        if expected and not prepared:
            raise RuntimeError(
                "Scene conditioning was expected but missing immediately "
                f"before the {mode} training forward"
            )
        batch_size = int(batch["B"])
        device = next(self.parameters()).device
        self.log(
            f"train/{mode}/scene_condition_expected",
            torch.tensor(float(expected), device=device),
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=False,
            batch_size=batch_size,
        )
        self.log(
            f"train/{mode}/scene_condition_prepared",
            torch.tensor(float(prepared), device=device),
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=False,
            batch_size=batch_size,
        )
        # A prepared tensor can still be all-zero after availability/task
        # masking. Report the actual sample coverage separately.
        has_scene_sample = batch.get("has_scene_sample")
        if torch.is_tensor(has_scene_sample):
            active_ratio = (
                has_scene_sample.detach().float().mean() * float(prepared)
            )
        else:
            active_ratio = torch.zeros((), device=device)
        # Every rank must enter this collective even if a malformed/local batch
        # is missing the diagnostic field; conditional sync_dist logging can
        # pair this scalar all-reduce with a DDP gradient bucket on another rank.
        self.log(
            f"train/{mode}/scene_condition_active_ratio",
            active_ratio,
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        if mode not in self._scene_condition_status_announced:
            print(
                "[scene_condition] "
                f"mode={mode} expected={expected} prepared={prepared}",
                flush=True,
            )
            self._scene_condition_status_announced.add(mode)

    def _log_train_total_loss(self, outputs, batch):
        self.log(
            "train/loss",
            outputs["loss"],
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=False,
            batch_size=int(batch["length"].shape[0]),
        )

    def _log_val_mode_losses(self, outputs_mode, task_mode, mode, eval_batch):
        self._log_loss_scalars(
            outputs_mode,
            prefix=f"val_loss/{task_mode}/{mode}",
            batch_size=int(eval_batch["B"]),
            on_step=False,
            on_epoch=True,
        )

    def _log_val_total_loss(self, outputs, batch):
        self.log(
            "val_loss/total",
            outputs["loss"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
            batch_size=int(batch["length"].shape[0]),
        )

    def _resolve_loss_monitor_path(self) -> Path:
        if self._loss_monitor_path is None:
            root_dir = getattr(self.trainer, "default_root_dir", None)
            if root_dir is None:
                root_dir = "."
            trainer = getattr(self, "trainer", None)
            rank = int(getattr(trainer, "global_rank", 0)) if trainer is not None else 0
            filename = self.loss_monitor_output_filename
            if rank != 0:
                stem, suffix = os.path.splitext(filename)
                filename = f"{stem}.rank{rank}{suffix or '.jsonl'}"
            self._loss_monitor_path = Path(root_dir) / filename
        return self._loss_monitor_path

    def _tensor_summary(self, value):
        if value is None:
            return None
        if not torch.is_tensor(value):
            return None

        tensor = value.detach()
        summary = {"shape": list(tensor.shape)}

        if tensor.numel() == 0:
            summary["numel"] = 0
            return summary

        if tensor.dtype == torch.bool:
            summary["true_count"] = int(tensor.sum().item())
            summary["true_ratio"] = float(tensor.float().mean().item())
            return summary

        tensor = tensor.to(dtype=torch.float32)
        finite_mask = torch.isfinite(tensor)
        summary["nan_count"] = int(torch.isnan(tensor).sum().item())
        summary["inf_count"] = int(torch.isinf(tensor).sum().item())
        finite_values = tensor[finite_mask]
        summary["finite_count"] = int(finite_values.numel())
        if finite_values.numel() == 0:
            return summary

        summary["min"] = float(finite_values.min().item())
        summary["max"] = float(finite_values.max().item())
        summary["mean"] = float(finite_values.mean().item())
        summary["std"] = float(finite_values.std(unbiased=False).item())
        return summary

    def _build_loss_monitor_event(self, batch, outputs_mode, mode, loss_name, loss_value):
        batch_size = int(batch["B"])
        source_files = batch.get("source_file") or [None] * batch_size
        join_keys = batch.get("join_key") or [None] * batch_size
        captions = batch.get("caption") or [""] * batch_size
        lengths = batch["length"].detach().cpu().tolist()
        has_text = batch.get("has_text")
        if torch.is_tensor(has_text):
            has_text_values = [bool(v) for v in has_text.detach().cpu().tolist()]
        else:
            has_text_values = [False] * batch_size

        samples = []
        for idx in range(batch_size):
            samples.append(
                {
                    "sample_idx": idx,
                    "source_file": source_files[idx],
                    "join_key": join_keys[idx],
                    "caption": captions[idx],
                    "length": int(lengths[idx]),
                    "has_text": has_text_values[idx],
                }
            )

        event = {
            "time_unix": time.time(),
            "global_rank": int(getattr(self.trainer, "global_rank", 0)),
            "global_step": int(self.global_step),
            "epoch": int(self.current_epoch),
            "batch_idx": int(self._loss_monitor_batch_idx),
            "mode": mode,
            "loss_name": loss_name,
            "loss_value": float(loss_value),
            "samples": samples,
            "tensor_stats": {
                "target_x": self._tensor_summary(batch.get("target_x")),
                "pred_x_start": self._tensor_summary(
                    outputs_mode.get("model_output", {}).get("pred_x_start")
                ),
                "pred_cam": self._tensor_summary(
                    outputs_mode.get("model_output", {}).get("pred_cam")
                ),
                "bbx_xys": self._tensor_summary(batch.get("bbx_xys")),
                "hand_valid_mask": self._tensor_summary(
                    batch.get("mask", {}).get("hand_valid_mask")
                ),
            },
        }
        return event

    def _write_loss_monitor_event(self, event) -> None:
        path = self._resolve_loss_monitor_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _resolve_touch_debug_path(self) -> Path:
        if self._touch_debug_path is None:
            root_dir = getattr(self.trainer, "default_root_dir", None)
            if root_dir is None:
                root_dir = "."
            trainer = getattr(self, "trainer", None)
            rank = int(getattr(trainer, "global_rank", 0)) if trainer is not None else 0
            filename = "touch_debug.jsonl" if rank == 0 else f"touch_debug.rank{rank}.jsonl"
            self._touch_debug_path = Path(root_dir) / filename
        return self._touch_debug_path

    def _touch_pred_xstart_grad_debug(self, outputs_mode) -> dict[str, float | None]:
        touch_loss = outputs_mode.get("touch_loss")
        total_loss = outputs_mode.get("loss")
        model_output = outputs_mode.get("model_output", {})
        pred_x_start = model_output.get("pred_x_start") if isinstance(model_output, dict) else None
        if (
            not torch.is_tensor(touch_loss)
            or not torch.is_tensor(total_loss)
            or not torch.is_tensor(pred_x_start)
            or not pred_x_start.requires_grad
            or not touch_loss.requires_grad
        ):
            return {
                "touch_pred_xstart_grad_norm": None,
                "non_touch_pred_xstart_grad_norm": None,
                "touch_non_touch_pred_xstart_grad_cos": None,
            }

        touch_weight = 0.0
        try:
            touch_weight = float(self.pipeline.weights.get("touch", 0.0))
        except (TypeError, ValueError, AttributeError):
            touch_weight = 0.0
        if touch_weight <= 0.0:
            return {
                "touch_pred_xstart_grad_norm": None,
                "non_touch_pred_xstart_grad_norm": None,
                "touch_non_touch_pred_xstart_grad_cos": None,
            }

        touch_term = touch_loss * touch_weight
        non_touch_term = total_loss - touch_term
        grad_kwargs = dict(retain_graph=True, allow_unused=True)
        try:
            touch_grad = torch.autograd.grad(touch_term, pred_x_start, **grad_kwargs)[0]
            non_touch_grad = torch.autograd.grad(non_touch_term, pred_x_start, **grad_kwargs)[0]
        except RuntimeError as exc:
            return {
                "touch_pred_xstart_grad_norm": None,
                "non_touch_pred_xstart_grad_norm": None,
                "touch_non_touch_pred_xstart_grad_cos": None,
                "grad_debug_error": str(exc),
            }

        if touch_grad is None or non_touch_grad is None:
            return {
                "touch_pred_xstart_grad_norm": None,
                "non_touch_pred_xstart_grad_norm": None,
                "touch_non_touch_pred_xstart_grad_cos": None,
            }

        touch_flat = touch_grad.detach().float().reshape(-1)
        non_touch_flat = non_touch_grad.detach().float().reshape(-1)
        touch_norm = torch.linalg.vector_norm(touch_flat)
        non_touch_norm = torch.linalg.vector_norm(non_touch_flat)
        denom = touch_norm * non_touch_norm
        if float(denom.item()) > 0.0:
            cosine = torch.dot(touch_flat, non_touch_flat) / denom
            cosine_value = float(cosine.item())
        else:
            cosine_value = None
        return {
            "touch_pred_xstart_grad_norm": float(touch_norm.item()),
            "non_touch_pred_xstart_grad_norm": float(non_touch_norm.item()),
            "touch_non_touch_pred_xstart_grad_cos": cosine_value,
        }

    def _log_touch_debug(self, batch, outputs_mode, mode, batch_idx) -> None:
        count = outputs_mode.get("should_visit_count")
        if count is None or not torch.is_tensor(count) or count.ndim != 0:
            return

        coord_ratio = batch.get("coord_ratio")
        coord_mask = batch.get("coord_mask")
        has_coord_sample = batch.get("has_coord_sample")
        has_text_sample = batch.get("has_text_sample")
        has_scene_sample = batch.get("has_scene_sample")
        xyzmap = batch.get("xyzmap")
        scene_xyzmap = batch.get("scene_xyzmap")
        event = {
            "time_unix": time.time(),
            "global_rank": int(getattr(self.trainer, "global_rank", 0)),
            "global_step": int(self.global_step),
            "epoch": int(self.current_epoch),
            "batch_idx": int(batch_idx),
            "mode": mode,
            "should_visit_count": float(count.detach().item()),
            "touch_loss": (
                float(outputs_mode["touch_loss"].detach().item())
                if torch.is_tensor(outputs_mode.get("touch_loss"))
                else None
            ),
            "touch_anchor_valid_count_mean": (
                float(outputs_mode["touch_anchor_valid_count_mean"].detach().item())
                if torch.is_tensor(outputs_mode.get("touch_anchor_valid_count_mean"))
                else None
            ),
            "touch_anchor_valid_count_min": (
                float(outputs_mode["touch_anchor_valid_count_min"].detach().item())
                if torch.is_tensor(outputs_mode.get("touch_anchor_valid_count_min"))
                else None
            ),
            "touch_anchor_valid_count_max": (
                float(outputs_mode["touch_anchor_valid_count_max"].detach().item())
                if torch.is_tensor(outputs_mode.get("touch_anchor_valid_count_max"))
                else None
            ),
            "has_xyzmap": torch.is_tensor(xyzmap),
            "has_scene_xyzmap": torch.is_tensor(scene_xyzmap),
            "xyzmap_shape": list(xyzmap.shape) if torch.is_tensor(xyzmap) else None,
            "scene_xyzmap_shape": list(scene_xyzmap.shape) if torch.is_tensor(scene_xyzmap) else None,
            "coord_ratio_shape": list(coord_ratio.shape) if torch.is_tensor(coord_ratio) else None,
            "coord_mask_true": (
                int(coord_mask.detach().to(dtype=torch.bool).sum().item())
                if torch.is_tensor(coord_mask)
                else None
            ),
            "has_coord_sample_true": (
                int(has_coord_sample.detach().to(dtype=torch.bool).sum().item())
                if torch.is_tensor(has_coord_sample)
                else None
            ),
            "has_text_sample_true": (
                int(has_text_sample.detach().to(dtype=torch.bool).sum().item())
                if torch.is_tensor(has_text_sample)
                else None
            ),
            "has_scene_sample_true": (
                int(has_scene_sample.detach().to(dtype=torch.bool).sum().item())
                if torch.is_tensor(has_scene_sample)
                else None
            ),
        }
        if int(self.global_step) < 5 or int(self.global_step) % 50 == 0:
            event.update(self._touch_pred_xstart_grad_debug(outputs_mode))
        path = self._resolve_touch_debug_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _monitor_loss_spikes(self, batch, outputs_mode, mode, batch_idx) -> None:
        if not self.loss_monitor_enabled or not self.loss_monitor_targets:
            return

        self._loss_monitor_batch_idx = batch_idx
        target_names = []
        target_tensors = []
        for loss_name in self.loss_monitor_targets:
            value = outputs_mode.get(loss_name)
            if value is None or not torch.is_tensor(value) or value.ndim != 0:
                continue
            target_names.append(loss_name)
            target_tensors.append(value.detach().float())
        if not target_tensors:
            return
        # Transfer all monitored scalar losses in a single GPU->CPU sync per mode.
        target_values = torch.stack(target_tensors).cpu().tolist()
        for loss_name, current in zip(target_names, target_values):
            current = float(current)
            history_key = f"{mode}/{loss_name}"
            history = self._loss_monitor_history[history_key]

            should_report = not math.isfinite(current)
            if not should_report and len(history) == self.loss_monitor_window:
                recent_mean = sum(history) / len(history)
                if recent_mean > 0.0 and current > recent_mean * self.loss_monitor_ratio:
                    should_report = True

            if should_report:
                last_step = self._loss_monitor_last_report_step.get(history_key, -10**9)
                if int(self.global_step) - last_step >= self.loss_monitor_cooldown:
                    event = self._build_loss_monitor_event(
                        batch=batch,
                        outputs_mode=outputs_mode,
                        mode=mode,
                        loss_name=loss_name,
                        loss_value=current,
                    )
                    self._write_loss_monitor_event(event)
                    self._loss_monitor_last_report_step[history_key] = int(self.global_step)

            if math.isfinite(current):
                history.append(current)

    def _log_skipped_training_mode_scene_status(self, batch, mode):
        """Enter the per-mode scene diagnostic collective for an empty route."""
        lengths = batch["length"]
        self._log_scene_condition_status(
            {
                "B": int(lengths.shape[0]),
                "_scene_condition_expected": False,
                "_scene_condition_prepared": False,
                "has_scene_sample": torch.zeros(
                    lengths.shape[0],
                    device=lengths.device,
                    dtype=torch.bool,
                ),
            },
            mode,
        )
