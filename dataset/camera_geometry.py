"""Compatibility re-export for dataset.runtime.camera_geometry."""
from dataset.runtime import camera_geometry as _mod
for _k in dir(_mod):
    if not _k.startswith('__'):
        globals()[_k] = getattr(_mod, _k)
del _mod, _k
