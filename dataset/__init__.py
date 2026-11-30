"""GENHAND dataset package.

Subpackages:
- ``dataset.runtime``: Online training & evaluation datasets, sidecars, and batching.
- ``dataset.builders``: Offline raw-dataset-to-HDF5 packaging builders.
"""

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
