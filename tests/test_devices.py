"""One case split over devices (Arc.devices) and several cases side by side (sweep), on 2 emulated CPU devices."""
import os
import subprocess
import sys
from pathlib import Path

import meltax

CODE = """
import time
from dataclasses import replace
import jax, jax.numpy as jnp, numpy as np
from meltax.arc import Arc, advance, initial, linearise, setup, sweep, uniform, window_gradient

assert len(jax.devices()) == 2
one = Arc(edges=uniform((15, 14, 12), (0.024, 0.024, 0.018)), rtol=1e-10, em_every=5)
two = replace(one, devices=2)  # an uneven split: 15 cells along x
par = {"currents": jnp.asarray(one.currents)}
geo, lin = linearise(one, par)
s = initial(geo)

def close(x, y):
    return np.allclose(x, y, rtol=0, atol=1e-9 * float(np.abs(x).max()))

assert "all-to-all" in advance.lower(two, geo, s, 2).compile().as_text()  # it is split
for x, y in zip(*(jax.tree.leaves(advance(c, geo, s, 2)[0]) for c in (one, two))):
    assert close(x, y)

def objective(c, g, s):
    return jnp.mean(s.T) + jnp.mean(s.p**2) + 1e3 * jnp.mean(s.phi)

assert close(*(window_gradient(c, geo, lin, s, objective, par, 2)[1]["currents"] for c in (one, two)))

def run(c):
    g = setup(c)
    return float(advance(c, g, initial(g), 1)[1]["volts"])

def device(_):
    time.sleep(0.5)
    return str(jnp.ones(3).sum().devices())

assert len(set(sweep(device, range(4)))) == 2  # side by side on both devices
cases = [replace(one, currents=(i,)) for i in (150.0, 200.0, 250.0)]
assert np.allclose(sweep(run, cases), [run(c) for c in cases], rtol=1e-9)
"""


def test_split_case_and_sweep_match_one_device():
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=2",
               PYTHONPATH=str(Path(meltax.__file__).parents[1]))
    r = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
