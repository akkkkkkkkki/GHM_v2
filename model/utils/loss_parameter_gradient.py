"""Exact per-loss gradients for a small, selected set of model parameters.

This module intentionally has no Lightning or GENHAND dependencies so the
diagnostic math can be unit-tested without instantiating the full model.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch


@dataclass
class LossParameterGradientMetrics:
    """Norms and pairwise cosines for weighted per-loss parameter gradients."""

    norms: dict[tuple[str, str], torch.Tensor]
    cosines: dict[tuple[str, str, str], torch.Tensor]


def _unique_trainable_parameters(
    parameter_groups: Mapping[str, Iterable[torch.nn.Parameter]],
) -> tuple[
    list[torch.nn.Parameter],
    dict[str, tuple[int, ...]],
]:
    parameters: list[torch.nn.Parameter] = []
    parameter_index: dict[int, int] = {}
    group_indices: dict[str, tuple[int, ...]] = {}

    for group_name, group_parameters in parameter_groups.items():
        indices = []
        seen_in_group = set()
        for parameter in group_parameters:
            if not isinstance(parameter, torch.nn.Parameter):
                raise TypeError(
                    f"Parameter group {group_name!r} contains "
                    f"{type(parameter).__name__}, expected torch.nn.Parameter"
                )
            if not parameter.requires_grad or id(parameter) in seen_in_group:
                continue
            seen_in_group.add(id(parameter))
            index = parameter_index.get(id(parameter))
            if index is None:
                index = len(parameters)
                parameter_index[id(parameter)] = index
                parameters.append(parameter)
            indices.append(index)
        group_indices[str(group_name)] = tuple(indices)

    return parameters, group_indices


def _sum_squared_norms(
    gradients: tuple[torch.Tensor | None, ...],
    indices: tuple[int, ...],
    reference: torch.Tensor,
) -> torch.Tensor:
    terms = [
        torch.linalg.vector_norm(
            gradients[index].detach(),
            ord=2,
            dtype=torch.float32,
        ).square()
        for index in indices
        if gradients[index] is not None
    ]
    if not terms:
        return reference.new_zeros(())
    return torch.stack(terms).sum()


def _dot_product(
    left: tuple[torch.Tensor | None, ...],
    right: tuple[torch.Tensor | None, ...],
    indices: tuple[int, ...],
    reference: torch.Tensor,
) -> torch.Tensor:
    terms = [
        torch.sum(
            left[index].detach() * right[index].detach(),
            dtype=torch.float32,
        )
        for index in indices
        if left[index] is not None and right[index] is not None
    ]
    if not terms:
        return reference.new_zeros(())
    return torch.stack(terms).sum()


def measure_weighted_loss_parameter_gradients(
    weighted_losses: Mapping[str, torch.Tensor],
    parameter_groups: Mapping[str, Iterable[torch.nn.Parameter]],
) -> LossParameterGradientMetrics:
    """Measure exact gradients without populating ``parameter.grad``.

    ``weighted_losses`` must already contain the scalar loss multiplied by its
    training weight. Overlapping parameter groups are supported and duplicate
    parameters are differentiated only once per loss. The forward graph is
    retained so the caller can subsequently run the ordinary training
    backward pass.
    """

    parameters, group_indices = _unique_trainable_parameters(parameter_groups)
    if not parameters:
        return LossParameterGradientMetrics(norms={}, cosines={})

    valid_losses = {
        str(loss_name): loss
        for loss_name, loss in weighted_losses.items()
        if torch.is_tensor(loss)
        and loss.ndim == 0
        and loss.requires_grad
    }
    if not valid_losses:
        return LossParameterGradientMetrics(norms={}, cosines={})

    gradients_by_loss: dict[str, tuple[torch.Tensor | None, ...]] = {}
    for loss_name, loss in valid_losses.items():
        gradients_by_loss[loss_name] = torch.autograd.grad(
            loss,
            parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )

    reference = next(iter(valid_losses.values())).detach().float()
    squared_norms: dict[tuple[str, str], torch.Tensor] = {}
    norms: dict[tuple[str, str], torch.Tensor] = {}
    for loss_name, gradients in gradients_by_loss.items():
        for group_name, indices in group_indices.items():
            squared_norm = _sum_squared_norms(
                gradients,
                indices,
                reference,
            )
            squared_norms[(loss_name, group_name)] = squared_norm
            norms[(loss_name, group_name)] = squared_norm.sqrt()

    cosines: dict[tuple[str, str, str], torch.Tensor] = {}
    loss_names = list(gradients_by_loss)
    for left_index, left_name in enumerate(loss_names):
        for right_name in loss_names[left_index + 1 :]:
            for group_name, indices in group_indices.items():
                denominator = (
                    squared_norms[(left_name, group_name)]
                    * squared_norms[(right_name, group_name)]
                ).sqrt()
                if not bool((denominator > 0.0).item()):
                    continue
                dot = _dot_product(
                    gradients_by_loss[left_name],
                    gradients_by_loss[right_name],
                    indices,
                    reference,
                )
                cosines[(left_name, right_name, group_name)] = dot / denominator

    return LossParameterGradientMetrics(norms=norms, cosines=cosines)
