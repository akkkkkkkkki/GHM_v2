"""Evaluation metrics namespace forwarding to ``evaluation.core`` and ``evaluation.benchmarks``."""
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[2]
for _sub in (_ROOT / "evaluation" / "core", _ROOT / "evaluation" / "benchmarks"):
    _sub_str = str(_sub)
    if _sub_str not in __path__:
        __path__.append(_sub_str)
del _Path, _ROOT, _sub, _sub_str
