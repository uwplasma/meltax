"""Compiled functions are released after each test module: kept for the whole session they take several gigabytes."""
import ctypes
import gc
import sys

import jax
import pytest


@pytest.fixture(autouse=True, scope="module")
def _release_compiled_functions():
    yield
    jax.clear_caches()
    gc.collect()
    if sys.platform == "linux" and hasattr(ctypes.CDLL(None), "malloc_trim"):
        ctypes.CDLL(None).malloc_trim(0)  # glibc keeps what was freed: 4.5 GB after test_coupled.py, 0.7 GB with this
