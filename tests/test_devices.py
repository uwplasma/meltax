"""One case split over devices (Arc.devices) and several cases side by side (sweep), on 4 emulated CPU devices, which
do not divide the mesh."""
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np

import meltax
from meltax.arc import Arc, advance, initial, setup, uniform

EXAMPLE = str(Path(__file__).parents[1] / "examples" / "free_arc.toml")
CODE = """
import time
from dataclasses import replace
import jax, jax.numpy as jnp, numpy as np
from meltax.arc import Arc, advance, fields, initial, linearise, setup, sweep, uniform, window_gradient

from meltax import config
from meltax import coupled, pool
from meltax.coupled import _arc_maps

assert len(jax.devices()) == 4
one = Arc(edges=uniform((15, 14, 12), (0.024, 0.024, 0.018)), rtol=1e-10, em_every=5)

def close(x, y):
    return np.allclose(x, y, rtol=0, atol=1e-9 * float(np.abs(x).max()))

def objective(c, g, s):
    return jnp.mean(s.T) + jnp.mean(s.p**2) + 1e3 * jnp.mean(s.phi)

def run(c):
    g = setup(c)
    return float(advance(c, g, initial(g), 1)[1]["volts"])

def device(_):
    time.sleep(0.5)
    return str(jnp.ones(3).sum().devices())

assert len(set(sweep(device, range(2), jax.devices()[:2]))) == 2  # side by side on two devices
cases = [replace(one, currents=(i,)) for i in (150.0, 200.0, 250.0)]
assert np.allclose(sweep(run, cases, jax.devices()[:2]), [run(c) for c in cases], rtol=1e-9)

# 4 devices, 26 cells: the march is handed its own output again, then differentiated outside and inside jit
free = config.load(EXAMPLE, ["grid.fine=8e-4", "grid.coarse=1.4e-3"]).system
one, four = replace(free, rtol=1e-10), replace(free, rtol=1e-10, devices=4)
par = {"currents": jnp.asarray(one.currents)}
geo, lin = linearise(one, par)
out = []
for c in (one, four):
    s = advance(c, geo, advance(c, geo, initial(geo), 1)[0], 1)[0]
    g = window_gradient(c, geo, lin, s, objective, par, 1)[1]["currents"]
    maps = _arc_maps(c, geo, s)
    assert all(m.sharding.is_fully_replicated for m in maps.values())
    out.append((*jax.tree.leaves(s), g, fields(c, geo, s.T, s.phi)["phi"], *maps.values()))
assert "all-to-all" in advance.lower(four, geo, s, 1).compile().as_text()  # it is split
for x, y in zip(*out):
    assert close(x, y)

# an arc on 4 devices over a pool on one
melt = pool.Pool(12e-3, 4e-3, pool.electrodes(4e-3, n=1, gap=5e-3), lambda t: jnp.ones(1), n=8, flow=False, film=None)
arc = Arc(edges=uniform((10, 10, 9), (0.012, 0.012, 0.009)), tips=((0.0, 0.0, 5e-3),), currents=(150.0,), em_every=2, rtol=1e-10)
(_, _, x, _), (_, _, y, _) = (coupled.run(c, melt, t_end=0.02, exchange_every=0.01, arc_updates=4, samples=2, log=None)
                              for c in (arc, replace(arc, devices=4)))
assert close(x["h"], y["h"]) and len(y["h"].devices()) == 1

for n in (0, 5):  # also when `devices` is changed after setup
    try:
        advance(replace(one, devices=n), geo, s, 1)
    except ValueError as e:
        assert "4 available" in str(e)
    else:
        raise AssertionError(n)
"""

SHEATH = """
from dataclasses import replace
import jax, jax.numpy as jnp, numpy as np
from meltax.arc import Arc, _place, advance, block, fields, initial, linearise, setup, uniform, window_gradient, with_par

assert len(jax.devices()) == 4
one = Arc(edges=uniform((18, 16, 12), (0.018, 0.016, 0.012)), tips=((0.0, 0.0, 5e-3),), currents=(100.0,), cathode="thermionic", sheath=True, tip_radius=1e-3,
          t_rod=2500.0, em_every=2, rtol=1e-12, pcg_steps=4000)
four, par = replace(one, devices=4), {"currents": jnp.asarray(one.currents)}
geo, lin = linearise(one, par)

def mean(c, g, s):
    return jnp.sum(s.T * g["gasmask"]) / jnp.sum(g["gasmask"])

def objective(c, g, s):
    return jnp.mean(s.T) + jnp.mean(s.p**2) + 1e3 * jnp.mean(s.phi)

out = []
for c in (one, four):
    s, mon = advance(c, geo, advance(c, geo, initial(geo), 10)[0], 10)
    grads = [window_gradient(c, geo, lin, s, f, par, 2)[1]["currents"] for f in (mean, objective)]
    em = fields(c, geo, s.T, s.phi)
    out.append(dict(T=s.T, u=s.u, F0=s.F[0], F1=s.F[1], F2=s.F[2], p=s.p * geo["gasmask"], phi=s.phi, grad=grads[0], grad_all=grads[1], solved=em["phi"], volts=em["volts"], sheath=mon["sheath_0"]))
assert "all-to-all" in advance.lower(four, geo, s, 1).compile().as_text()  # it is split
for k in out[0]:
    x, y = (np.asarray(o[k]) for o in out)
    print("split against one device", k, float(np.abs(x - y).max() / np.abs(x).max()), flush=True)
for k in out[0]:
    x, y = (np.asarray(o[k]) for o in out)
    assert np.allclose(x, y, rtol=0, atol=1e-9 * float(np.abs(x).max())), k

# the derivative of the split march itself: reverse, forward, central differences
g4, l4, s4 = _place(four, (geo, lin, s))

def window(p):
    c, g = with_par(four, g4, l4, p)
    return mean(c, g, block(c, g, block(c, g, s4)))
at, along = _place(four, (l4[0], {"currents": jnp.ones(1)}))
forward = float(jax.jit(lambda p, t: jax.jvp(window, (p,), (t,))[1])(at, along))
ends = [replace(four, currents=(100.0 + h,)) for h in (1e-3, -1e-3)]
fd = float(np.subtract(*(float(mean(c, geo, advance(c, setup(c), s, 2)[0])) for c in ends)) / 2e-3)
reverse = float(out[1]["grad"][0])
print("reverse, forward, differences", reverse, forward, fd, flush=True)
assert abs(forward) > 1e-3 and abs(reverse - forward) <= 1e-8 * abs(forward) and abs(reverse - fd) <= 1e-4 * abs(fd)
"""


def on_four_devices(code):
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=4",
               PYTHONPATH=str(Path(meltax.__file__).parents[1]))
    r = subprocess.run([sys.executable, "-c", f"EXAMPLE = {EXAMPLE!r}\n" + code], env=env, capture_output=True, text=True, timeout=600)
    print(r.stdout)
    assert r.returncode == 0, r.stderr[-3000:]


def test_the_march_takes_its_arguments_by_name():
    cfg = Arc(edges=uniform((16, 16, 14), (0.016, 0.016, 0.014)), em_every=2)
    geo = setup(cfg)
    s = initial(geo)
    ref = jax.tree.leaves(advance(cfg, geo, s, 1)[0])
    for x, y in zip(ref, jax.tree.leaves(advance(cfg=cfg, geo=geo, s=s, n=1)[0])):
        assert np.array_equal(x, y)
    assert advance.lower(cfg, geo=geo, s=s, n=1) is not None
    advance.clear_cache()


def test_split_case_and_sweep_match_one_device():
    on_four_devices(CODE)


def test_split_case_with_the_near_cathode_layer_matches_one_device_and_its_derivatives_agree():
    """Reverse mode through the layer on 4 devices: against one device, forward mode and finite differences."""
    on_four_devices(SHEATH)
