"""One case split over devices (Arc.devices) and several cases side by side (sweep), on 4 emulated CPU devices, which
do not divide the mesh."""
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

import meltax
from meltax.arc import Arc, advance, initial, setup, uniform

EXAMPLE = str(Path(__file__).parents[1] / "examples" / "free_arc.toml")
CODE = """
import time
from dataclasses import replace
import jax, jax.numpy as jnp, numpy as np
from meltax import config
from meltax.arc import Arc, advance, fields, initial, linearise, setup, sweep, uniform, window_gradient
from meltax.coupled import _arc_maps

assert len(jax.devices()) == 4
one = Arc(edges=uniform((15, 14, 12), (0.024, 0.024, 0.018)), rtol=1e-10, em_every=5)

def close(x, y):
    return np.isfinite(x).all() and np.allclose(x, y, rtol=0, atol=1e-9 * float(np.abs(x).max()))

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
print("sweep: same", flush=True)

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
    print("free arc: done with devices =", c.devices, flush=True)
    out.append((*jax.tree.leaves(s), g, fields(c, geo, s.T, s.phi)["phi"], *maps.values()))
assert "all-to-all" in advance.lower(four, geo, s, 1).compile().as_text()  # it is split
for x, y in zip(*out):
    assert close(x, y)

for n in (0, 5):  # also when `devices` is changed after setup
    try:
        advance(replace(one, devices=n), geo, s, 1)
    except ValueError as e:
        assert "4 available" in str(e)
    else:
        raise AssertionError(n)
"""

POOL = """
from dataclasses import replace
import jax, jax.numpy as jnp, numpy as np
from meltax import coupled, pool
from meltax.arc import Arc, diagnostics, uniform

assert len(jax.devices()) == 4

def close(x, y):
    return np.isfinite(x).all() and np.allclose(x, y, rtol=0, atol=1e-9 * float(np.abs(x).max()))

# an arc on 4 devices over a pool on one
melt = pool.Pool(12e-3, 4e-3, pool.electrodes(4e-3, n=1, gap=5e-3), lambda t: jnp.ones(1), n=8, flow=False, film=None)
arc = Arc(edges=uniform((10, 10, 9), (0.012, 0.012, 0.009)), tips=((0.0, 0.0, 5e-3),), currents=(150.0,), em_every=2, rtol=1e-10,
          cathode="thermionic", tip_radius=1e-3, t_rod=2500.0)  # diagnostics() itself reads the anode temperature only with such a cathode
(_, _, x, _), (a, g, y, _) = (coupled.run(c, melt, t_end=0.02, exchange_every=0.01, arc_updates=1, samples=2, log=None)  # one length of march, compiled once
                              for c in (arc, replace(arc, devices=4)))
assert close(x["h"], y["h"]) and len(y["h"].devices()) == 1
print("arc over a pool: same", flush=True)
host = lambda tree: jax.tree.map(lambda v: jnp.asarray(np.asarray(v)) if isinstance(v, jax.Array) else v, tree)

def maps_and_numbers(c, g, s):
    f, n = diagnostics(c, g, s)
    power = {"power": np.array([n.pop(k) for k in sorted(n) if k.startswith("power_") and k != "power_residual"])}
    for k in ("power_residual", "mass_residual", "electrodes"):  # rounding; on a centred arc so are the sideways entries per electrode
        n.pop(k)
    return f | n | power
x, y = maps_and_numbers(arc, host(g), host(a)), maps_and_numbers(replace(arc, devices=4), g, a)  # the anode temperature lies on one device, the arc on 4
assert set(x) == set(y) and "volts" in x
for k in x:
    assert close(x[k], y[k]), k
"""

SHEATH = """
from dataclasses import replace
import jax, jax.numpy as jnp, numpy as np
from meltax.arc import Arc, _place, block, initial, linearise, uniform, window_gradient, with_par

assert len(jax.devices()) == 4
one = Arc(edges=uniform((18, 16, 12), (0.018, 0.016, 0.012)), tips=((0.0, 0.0, 5e-3),), currents=(100.0,), cathode="thermionic", sheath=True, tip_radius=1e-3,
          t_rod=2500.0, em_every=2, rtol=1e-12, pcg_steps=4000)
four, par = replace(one, devices=4), {"currents": jnp.asarray(one.currents)}
geo, lin = linearise(one, par)

def mean(c, g, s):
    return jnp.sum(s.T * g["gasmask"]) / jnp.sum(g["gasmask"])

def march(c):
    # From the cold start, 6 updates, all of them differentiated: the slope is that of this march, not of a settled arc.
    # Current and its tangent to (gas mean of T after 6 updates from the start, its derivative, the state), compiled for c.devices.
    g0, l0, s0 = _place(c, (geo, lin, initial(geo)))
    def window(p):
        cp, g = with_par(c, g0, l0, p)
        s = jax.lax.scan(lambda s, _: (block(cp, g, s), None), s0, None, length=6)[0]
        return mean(c, g, s), s
    at = lambda i: _place(c, {"currents": jnp.asarray([i])})
    run = jax.jit(lambda p, t: jax.jvp(window, (p,), (t,), has_aux=True)).lower(at(100.0), at(1.0)).compile()
    return run, lambda i: run(at(i), at(1.0))

(_, single), (compiled, split) = march(one), march(four)
assert "all-to-all" in compiled.as_text()  # it is split
out = []
for v, d, s in (single(100.0), split(100.0)):
    out.append(dict(value=v, forward=d, T=s.T, u=s.u, F0=s.F[0], F1=s.F[1], F2=s.F[2], p=s.p * geo["gasmask"], phi=s.phi))
for k in out[0]:
    x, y = (np.asarray(o[k]) for o in out)
    print("split against one device", k, float(np.abs(x - y).max() / np.abs(x).max()), flush=True)
    assert np.isfinite(x).all() and np.allclose(x, y, rtol=0, atol=1e-9 * float(np.abs(x).max())), k
forward = float(out[1]["forward"])
fd = float(split(100.0 + 1e-3)[0] - split(100.0 - 1e-3)[0]) / 2e-3
reverse = float(window_gradient(four, geo, lin, initial(geo), mean, par, 6)[1]["currents"][0])
print("reverse, forward, differences", reverse, forward, fd, flush=True)
assert abs(forward) > 1e-3 and abs(reverse - forward) <= 1e-8 * abs(forward) and abs(reverse - fd) <= 1e-4 * abs(fd)
"""

SENSITIVITY = """
from dataclasses import replace
import jax, jax.numpy as jnp, numpy as np
from meltax.arc import Arc, _place, advance, fields, initial, linearise, sensitivity, uniform

assert len(jax.devices()) == 4
one = Arc(edges=uniform((10, 10, 9), (0.012, 0.012, 0.009)), tips=((0.0, 0.0, 5e-3),), currents=(150.0,), em_every=2, rtol=1e-10)
par = {"currents": jnp.asarray(one.currents)}
geo, lin = linearise(one, par)
s = advance(one, geo, initial(geo), 50)[0]  # not steady yet: only the two device counts are compared, the value means nothing

def volts(c, g, s):
    return fields(c, g, s.T, s.phi)["volts"]

x, y = (float(sensitivity(c, geo, lin, _place(c, s), volts, par, rtol=1e-2)[0]["currents"][0]) for c in (one, replace(one, devices=4)))
print("one device, four devices", x, y, flush=True)
assert np.isfinite([x, y]).all() and abs(x) > 1e-3 and abs(x - y) <= 1e-9 * abs(x)
"""

COMMITTED = """
import tempfile
from dataclasses import replace
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
from meltax import arc as A, coupled as C, plots, pool as P
from meltax.arc import Arc, uniform

one = Arc(edges=uniform((10, 10, 9), (0.012, 0.012, 0.009)), tips=((1e-3, 5e-4, 5e-3),), currents=(100.0,), cathode="thermionic", sheath=True, tip_radius=1e-3,
          t_rod=2500.0, em_every=2, rtol=1e-12, pcg_steps=4000)
four, first = replace(one, devices=4), jax.devices()[0]
melt = P.Pool(12e-3, 4e-3, P.electrodes(4e-3, n=1, gap=5e-3), lambda t: jnp.ones(1), n=8, flow=False, film=None)
geo = A.setup(one)
start, mon = A.advance(one, geo, A.initial(geo), 1)
h, ex, tmp = {k: float(v) for k, v in mon.items()}, C.Exchange(one, melt), Path(tempfile.mkdtemp())
# as coupled.run leaves them: the anode temperature on the pool's device, the arc's state on all four
cases = [(one, geo, start), (four, dict(geo, anode_T=jax.device_put(geo["anode_T"], first)), A._place(four, start))]

def diagnostics(c, g, s, e):
    f, scal = A.diagnostics(c, g, s)
    kept = {k: v for k, v in scal.items() if not k.startswith("power_") and k != "mass_residual"}  # the residuals are rounding
    return f, kept, np.array([scal[f"power_{k}"] for k in ("cathode", "joule", "radiation", "electron", "conduction", "advection")])

def restart(c, g, s, e):
    A.save_restart(tmp / f"{c.devices}.npz", s, [h], [])
    return A.advance(c, g, A.load_restart(tmp / f"{c.devices}.npz")[0], 1)[0]._replace(p=0.0)

def exchange(c, g, s, e=None):
    a, r, anode_T = C.exchange(c, g, ex, melt, s, jax.device_put(melt.init(1500.0), first), 1e-3, 20, arc_updates=1, samples=1)
    return a._replace(p=0.0), r["h"], anode_T

def gradient(c, g, s, e):
    def heat(x):
        a, _, anode_T = exchange(c, dict(g, anode_T=x * g["anode_T"]), s)
        return jnp.mean(anode_T) + jnp.mean(a.T)
    return jax.jit(jax.grad(heat))(1.0)  # inside jit: outside, JAX lays the slabs out itself and refuses 10 cells on 4 devices

def run_case(c, g, s, e):
    a, g, r, _ = C.run_case((c, melt), tmp / f"out{c.devices}", frames=plots.Frames(), t_end=0.01, exchange_every=0.01, arc_updates=2, samples=1, log=None)
    return a.T, g["anode_T"], r["h"], np.load(tmp / f"out{c.devices}" / "maps.npz")["anode_jz"].astype(float)

em = [A.fields(c, g, s.T, s.phi) for c, g, s in cases]
calls = dict(
    fields=lambda c, g, s, e: {k: e[k] for k in ("phi", "J", "B", "joule", "volts")},
    cathode_surface=lambda c, g, s, e: A.cathode_surface(c, g, s.T, e["Jf"], e["layer"]),
    attachment=lambda c, g, s, e: (A.attachment(c, g, e["Jf"]), A.attachment(c, g, e["Jf"], e["layer"])),
    energy_terms=lambda c, g, s, e: A.energy_terms(c, g, s.T, s.F, e, g["gas"](s.T)),
    anode_maps=lambda c, g, s, e: A.anode_maps(c, g, s, e, g["gas"](s.T)),
    scalings=lambda c, g, s, e: A.scalings(c, g, s, e, g["gas"](s.T)),
    check=lambda c, g, s, e: A.check(c, g, s, h, 1) or 0.0,
    diagnostics=diagnostics,
    step=lambda c, g, s, e: A.step(c, g, s, e)[0]._replace(p=0.0),  # the pressure inside the rods is not defined
    block=lambda c, g, s, e: A.block(c, g, s)._replace(p=0.0),
    arc_maps=lambda c, g, s, e: C.arc_maps(c, g, s), exchange=exchange, restart=restart, gradient=gradient, run_case=run_case)

def apart(x, y):  # np.max, not max: a NaN in any leaf, on one side or on both, has to come through
    return float(np.max([np.abs(np.asarray(a) - np.asarray(b)).max() / np.maximum(np.abs(np.asarray(a)).max(), 1e-300) for a, b in zip(x, y, strict=True)]))
assert apart([1.0, 2.0], [1.0, 2.0]) == 0 and np.isnan(apart([1.0, np.nan], [1.0, 2.0])) and np.isnan(apart([1.0, np.nan], [1.0, np.nan]))

bad = []
for name in calls:
    try:
        x, y = (jax.tree.leaves(calls[name](*case, e)) for case, e in zip(cases, em))
        off = apart(x, y)
        print(name, "largest difference", off, flush=True)
        ok = off <= 1e-9
    except Exception as e:
        ok = print(name, type(e).__name__, str(e)[:160], flush=True)
    if not ok:
        bad.append(name)
assert not bad, bad
"""


def on_four_devices(code, timeout=600):
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=4",
               PYTHONPATH=str(Path(meltax.__file__).parents[1]))
    # not captured here but by pytest, which then also shows what was printed before a timeout
    assert subprocess.run([sys.executable, "-u", "-c", f"EXAMPLE = {EXAMPLE!r}\n" + code], env=env, timeout=timeout).returncode == 0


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


def test_split_arc_over_a_pool_on_one_device_matches_one_device():
    on_four_devices(POOL)


def test_split_case_with_the_near_cathode_layer_matches_one_device_and_its_derivatives_agree():
    """Reverse mode through the layer on 4 devices: against one device, forward mode and finite differences."""
    on_four_devices(SHEATH)


def test_sensitivity_of_a_split_state_matches_one_device():
    on_four_devices(SENSITIVITY)


@pytest.mark.slow
def test_functions_of_a_split_state_take_an_anode_temperature_on_one_device():
    """coupled.run() leaves the arc's state on all devices and the anode temperature on the pool's one."""
    on_four_devices(COMMITTED, timeout=1200)
