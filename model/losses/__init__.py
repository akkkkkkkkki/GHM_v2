"""Modularized loss subpackage for HandPipeline."""
from model.losses.anatomy_touch import compute_extra_anatomy_loss
from model.losses.common import masked_mean_grouping
from model.losses.global_world import compute_extra_global_loss
from model.losses.incam import compute_extra_incam_loss

__all__ = [
    "compute_extra_anatomy_loss",
    "compute_extra_global_loss",
    "compute_extra_incam_loss",
    "masked_mean_grouping",
]
