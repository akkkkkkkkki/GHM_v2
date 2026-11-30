"""Backward-compatible config loader facade."""
from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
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
