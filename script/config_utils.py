"""Backward-compatible config loader facade."""
from training.config_loader import (
    EXPERIMENT_CONFIG_DIR,
    LEGACY_EXPERIMENT_CONFIG_DIR,
    LOCAL_CONFIG_PATH,
    ROOT_DIR,
    maybe_merge_experiment_config,
    maybe_merge_local_config,
    validate_required_paths,
)

__all__ = [
    "EXPERIMENT_CONFIG_DIR",
    "LEGACY_EXPERIMENT_CONFIG_DIR",
    "LOCAL_CONFIG_PATH",
    "ROOT_DIR",
    "maybe_merge_experiment_config",
    "maybe_merge_local_config",
    "validate_required_paths",
]
