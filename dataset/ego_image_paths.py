"""Compatibility re-export for dataset.runtime.ego_image_paths."""
from dataset.runtime import ego_image_paths as _mod
for _k in dir(_mod):
    if not _k.startswith('__'):
        globals()[_k] = getattr(_mod, _k)
del _mod, _k
