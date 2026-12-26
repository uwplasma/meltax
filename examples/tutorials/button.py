"""The case shared by the tutorials: a small titanium-alloy button (5 mm radius and height) on a cooled hearth, heated
from 300 K for half a second by four 115 A arcs. On this 12-cell grid about a quarter of it melts,
15 % less than on 32 cells with steps chosen by the solver; the scripts show methods, not predictions.

`melted(par)` returns the melted volume fraction as a differentiable function of four input multipliers, and the sampled
maximum of the step over the one the solver recommends. Above 1, or nan, the run needs more steps."""
import jax.numpy as jnp

from meltax import pool as P

R = H = 5e-3
pool = P.Pool(R, H, P.electrodes(H, r_tip=0.6 * R, foot=0.3 * R), lambda t: jnp.full(4, 115.0), n=12, h_contact=1e4)
START, DT, STEPS = pool.init(), 2.5e-4, 2000  # at 115 A the sampled step is at most 0.6 of the recommended one
VOLUME = pool.d[0] * pool.d[1] * pool.d[2] * pool.metal  # metal volume of each cell
NOMINAL = {"current": 1.0, "arc_efficiency": 1.0, "h_contact": 1.0, "dgamma_dT": 1.0}


def melted(par):
    """Melted volume fraction after 0.5 s, and the step ratio, with the current, the arc efficiency, the hearth contact
    conductance and the temperature coefficient of surface tension multiplied by the entries of `par`."""
    s, ratio = pool.advance(dict(START, par=par), DT, STEPS, ratio=True)
    return (pool.thermo(s["h"])[1] * VOLUME).sum() / VOLUME.sum(), ratio
