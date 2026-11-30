"""Entrypoint namespace forwarding evaluation runners and offline packaging tools."""
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
for _extra_dir in (_ROOT / "evaluation" / "runners", _ROOT / "data_packaging", _ROOT / "tests" / "core"):
    _extra_str = str(_extra_dir)
    if _extra_str not in __path__:
        __path__.append(_extra_str)
del _Path, _ROOT, _extra_dir, _extra_str
