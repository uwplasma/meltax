"""The case shared by the tutorials: a small titanium-alloy button (5 mm radius and height) on a cooled hearth, heated
from 300 K for half a second by four 115 A arcs. On this 12-cell grid about a quarter of it melts.

`melted(par)` returns the melted volume fraction as a differentiable function of four input multipliers."""
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from meltax import pool as P

R = H = 5e-3
pool = P.Pool(R, H, P.electrodes(H, r_tip=0.6 * R, foot=0.3 * R), lambda t: jnp.full(4, 115.0), n=12, h_contact=1e4)
START, DT, STEPS = pool.init(), 2.5e-4, 2000  # fixed steps, below the stable step throughout this run
VOLUME = pool.d[0] * pool.d[1] * pool.d[2] * pool.metal  # metal volume of each cell
NOMINAL = {"current": 1.0, "arc_efficiency": 1.0, "h_contact": 1.0, "dgamma_dT": 1.0}


def melted(par):
    """Melted volume fraction after 0.5 s with the current, the arc efficiency, the hearth contact conductance and the
    temperature coefficient of surface tension multiplied by the entries of `par`."""
    s = jax.lax.fori_loop(0, STEPS, lambda i, x: P.ssprk3(pool.euler, x, DT), dict(START, par=par))
    return (pool.thermo(s["h"])[1] * VOLUME).sum() / VOLUME.sum()
