"""Time compilation and one flow step of the 200 A benchmark at several tip spacings (micrometres) on this device.

Usage: python scripts/profile_arc.py 300 200 140
"""
import resource, sys, time

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from alloybot.arc import advance, initial, setup
from run_arc import CASES

for um in map(int, sys.argv[1:]):
    cfg = CASES["hsu200"](fine=um * 1e-6)
    geo = setup(cfg)
    s = initial(geo)
    t0 = time.perf_counter()
    s, mon = advance(cfg, geo, s, 4)
    jax.block_until_ready(s.T)
    t1 = time.perf_counter()
    s, mon = advance(cfg, geo, s, 4)
    jax.block_until_ready(s.T)
    t2 = time.perf_counter()
    stats = jax.devices()[0].memory_stats() or {}
    print(f"{jax.devices()[0]} fine={um}um cells={np.prod(cfg.shape)} compile={t1 - t0 - (t2 - t1):.1f}s step={(t2 - t1) / (4 * cfg.em_every) * 1e3:.1f}ms "
          f"host_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f}GB device_peak={stats.get('peak_bytes_in_use', 0) / 1e9:.2f}GB", flush=True)
