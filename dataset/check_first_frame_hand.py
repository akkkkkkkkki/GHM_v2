"""Compatibility re-export for offline builder dataset.builders.check_first_frame_hand."""
from dataset.builders import check_first_frame_hand as _mod
for _k in dir(_mod):
    if not _k.startswith('__'):
        globals()[_k] = getattr(_mod, _k)
del _mod, _k
