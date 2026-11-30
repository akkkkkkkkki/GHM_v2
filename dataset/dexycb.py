"""Compatibility re-export for offline builder dataset.builders.dexycb."""
from dataset.builders import dexycb as _mod
for _k in dir(_mod):
    if not _k.startswith('__'):
        globals()[_k] = getattr(_mod, _k)
del _mod, _k
