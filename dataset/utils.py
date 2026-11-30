"""Compatibility re-export for dataset.runtime.utils."""
from dataset.runtime import utils as _mod
for _k in dir(_mod):
    if not _k.startswith('__'):
        globals()[_k] = getattr(_mod, _k)
del _mod, _k
