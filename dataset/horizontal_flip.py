"""Compatibility re-export for dataset.runtime.horizontal_flip."""
from dataset.runtime import horizontal_flip as _mod
for _k in dir(_mod):
    if not _k.startswith('__'):
        globals()[_k] = getattr(_mod, _k)
del _mod, _k
