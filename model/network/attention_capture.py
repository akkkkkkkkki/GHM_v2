from __future__ import annotations

from typing import Any, Iterable

import torch


class AttentionRecorder:
    """Opt-in recorder for reduced cross-attention probabilities.

    The denoiser updates the current diffusion context before every forward.
    Attention modules query ``should_capture`` before retaining any probability
    tensors, so non-target diffusion steps do not create CPU/GPU history.
    """

    def __init__(
        self,
        *,
        target_branch: str = "conditional",
        target_timestep: float | None = 0.0,
        timestep_atol: float = 1e-6,
        names: Iterable[str] | None = None,
    ) -> None:
        self.target_branch = str(target_branch)
        self.target_timestep = (
            None if target_timestep is None else float(target_timestep)
        )
        self.timestep_atol = float(timestep_atol)
        self.names = None if names is None else {str(name) for name in names}
        self.records: dict[str, dict[str, Any]] = {}
        self._branch = "conditional"
        self._timesteps = torch.empty(0, dtype=torch.float32)

    def clear(self) -> None:
        self.records.clear()

    def set_context(
        self,
        *,
        branch: str,
        timesteps: torch.Tensor | float | int,
    ) -> None:
        self._branch = str(branch)
        self._timesteps = torch.as_tensor(timesteps).detach().float().cpu().reshape(-1)

    def should_capture(self, name: str) -> bool:
        if self.names is not None and name not in self.names:
            return False
        if self._branch != self.target_branch:
            return False
        if self.target_timestep is None:
            return True
        if self._timesteps.numel() == 0:
            return False
        target = torch.full_like(self._timesteps, self.target_timestep)
        return bool(
            torch.allclose(
                self._timesteps,
                target,
                atol=self.timestep_atol,
                rtol=0.0,
            )
        )

    def record(self, name: str, attention: torch.Tensor) -> None:
        if not self.should_capture(name):
            return
        if attention.ndim != 3:
            raise ValueError(
                "Captured attention must have shape (B, query, context), "
                f"got {tuple(attention.shape)}"
            )
        self.records[name] = {
            "attention": attention.detach().float().cpu(),
            "branch": self._branch,
            "timesteps": self._timesteps.clone(),
        }

