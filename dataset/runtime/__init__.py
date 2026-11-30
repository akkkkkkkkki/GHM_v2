"""Online runtime dataset loading, batching, sidecars, and sliding windows.

Submodules are imported on demand to avoid circular initialization when
lightweight utilities such as ``dataset.utils`` are imported standalone.
"""
