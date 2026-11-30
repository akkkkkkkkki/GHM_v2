#!/usr/bin/env python3
"""CLI wrapper for :mod:`dataset.show3d`."""

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.show3d import main


if __name__ == "__main__":
    main()
