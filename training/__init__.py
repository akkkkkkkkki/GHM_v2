"""Refactored training package for GENHAND."""
from pathlib import Path as _Path
import sys as _sys

_V2_ROOT = _Path(__file__).resolve().parents[1]
_V1_ROOT = _V2_ROOT.parent / "gen_hand"


def _assert_no_v1_contamination() -> None:
    if not _V1_ROOT.exists() or _V1_ROOT == _V2_ROOT:
        return
    v1_resolved = _V1_ROOT.resolve()
    for entry in _sys.path:
        if not entry:
            continue
        try:
            if _Path(entry).resolve() == v1_resolved:
                raise RuntimeError(
                    f"Cross-repo contamination blocked: v1 root ({v1_resolved}) is in sys.path "
                    f"while importing v2 package under {_V2_ROOT}. Remove v1 from PYTHONPATH/cwd."
                )
        except OSError:
            continue
    v1_code_dirs = tuple(
        (v1_resolved / pkg)
        for pkg in ("model", "dataset", "script", "hand_eval", "demo")
    )
    for mod_name, mod in list(_sys.modules.items()):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        try:
            mf = _Path(mod_file).resolve()
        except OSError:
            continue
        if any(mf == d or mf.is_relative_to(d) for d in v1_code_dirs):
            raise RuntimeError(
                f"Cross-repo contamination blocked: module {mod_name!r} was loaded from v1 ({mf}) "
                f"in the same process as v2 ({_V2_ROOT})."
            )


_assert_no_v1_contamination()
del _Path, _sys, _V2_ROOT, _V1_ROOT, _assert_no_v1_contamination

from training.config_loader import build_cfg, parse_args
from training.data_builder import DatasetSource, resolve_train_sources, resolve_val_sources
from training.fingerprint import TRAINING_CODE_FILES, training_code_fingerprint
from training.runner import main

__all__ = [
    "DatasetSource",
    "TRAINING_CODE_FILES",
    "build_cfg",
    "main",
    "parse_args",
    "resolve_train_sources",
    "resolve_val_sources",
    "training_code_fingerprint",
]
