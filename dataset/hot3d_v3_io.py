"""Compatibility re-export for dataset.runtime.hot3d_v3_io."""
from dataset.runtime import hot3d_v3_io as _mod
for _k in dir(_mod):
    if not _k.startswith('__'):
        globals()[_k] = getattr(_mod, _k)
del _mod, _k
