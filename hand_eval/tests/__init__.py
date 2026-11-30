"""Forward legacy hand_eval.tests imports to unified tests/hand_eval."""
from pathlib import Path as _Path
_TARGET = str(_Path(__file__).resolve().parents[2] / 'tests' / 'hand_eval')
if _TARGET not in __path__:
    __path__.append(_TARGET)
del _Path, _TARGET
