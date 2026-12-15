"""Compiled functions are released after each test module: kept for the whole session they take several gigabytes."""
import gc

import jax
import pytest


@pytest.fixture(autouse=True, scope="module")
def _release_compiled_functions():
    yield
    jax.clear_caches()
    gc.collect()
