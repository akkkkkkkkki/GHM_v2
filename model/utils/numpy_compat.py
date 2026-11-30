"""Compatibility aliases for packages that still reference removed NumPy names."""

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64

if not hasattr(np, "complex_"):
    np.complex_ = np.complex128
