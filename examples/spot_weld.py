"""Run spot_weld.toml and print the weld-pool diameter and depth (python spot_weld.py [table.key=value ...])."""
import sys
from pathlib import Path

import numpy as np

from meltax import cli, config

case = config.load(Path(__file__).with_name("spot_weld.toml"), sys.argv[1:])
pool = case.system
s = cli.run_pool(pool, Path("results/spot_weld"), **case.run)
f, x, z, c = np.asarray(pool.thermo(s["h"])[1]), pool.g["x"], pool.g["z"], pool.g["n"][0] // 2
cross = lambda x, y: float(np.interp(0.5, y[::-1], x[::-1])) if y.max() > 0.5 else 0.0  # where y falls through 0.5
top = 0.25 * (f[c:, c - 1, -1] + f[c:, c, -1] + f[c - 1 :: -1, c - 1, -1] + f[c - 1 :: -1, c, -1])  # mean of four radii
axis = f[c - 1 : c + 1, c - 1 : c + 1, :].mean((0, 1))
depth = pool.g["H"] - cross(z[::-1], axis[::-1]) if axis[-1] > 0.5 else 0.0
print(f"diameter {2e3 * cross(x[c:], top):.2f} mm, depth {1e3 * depth:.2f} mm (measured: 5.8 and 2.4 mm)")
