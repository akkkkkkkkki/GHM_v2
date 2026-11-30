"""Compatibility re-export for offline builder dataset.builders.holoassist."""
from dataset.builders import holoassist as _mod
for _k in dir(_mod):
    if not _k.startswith('__'):
        globals()[_k] = getattr(_mod, _k)
del _mod, _k
