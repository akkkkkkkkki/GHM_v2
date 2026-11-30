"""Mainline training entrypoint delegating to the refactored ``training`` package."""
from __future__ import annotations

from training import callbacks as _callbacks
from training import config_loader as _config_loader
from training import data_builder as _data_builder
from training import fingerprint as _fingerprint
from training import runner as _runner
from training.runner import main

for _mod in (_fingerprint, _callbacks, _config_loader, _data_builder, _runner):
    for _name in dir(_mod):
        if not _name.startswith("__"):
            globals()[_name] = getattr(_mod, _name)
del _mod, _name


if __name__ == "__main__":
    main()
