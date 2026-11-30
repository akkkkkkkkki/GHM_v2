"""Compatibility facade re-exporting modularized online dataset components."""
from dataset.runtime import registry as _registry
from dataset.runtime import h5_io as _h5_io
from dataset.runtime import sidecars as _sidecars
from dataset.runtime import hand_dataset as _hand_dataset
from dataset.runtime import sliding_window as _sliding_window

for _mod in (_registry, _h5_io, _sidecars, _hand_dataset, _sliding_window):
    for _name in dir(_mod):
        if not _name.startswith("__"):
            globals()[_name] = getattr(_mod, _name)

del _mod, _name
