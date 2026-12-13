"""Derivatives of the arc solver against central finite differences of the solver itself."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meltax.arc import Arc, advance, fields, initial, linearise, ring, sensitivity, setup, step, uniform, window_gradient, with_par

TINY = uniform((16, 16, 14), (0.016, 0.016, 0.014))


def _fd(cfg, k, h, f, i=0):
    """Central difference of the dict f(cfg) in entry i of the field k."""
    out = []
    for sg in (1, -1):
        v = np.asarray(getattr(cfg, k), float).copy()
        v.flat[i] += sg * h
        out.append(f(replace(cfg, **{k: tuple(v) if v.ndim else float(v)})))
    return {q: (out[0][q] - out[1][q]) / (2 * h) for q in out[0]}


def test_tangents_of_one_field_update_and_one_step_match_finite_differences():
    cfg = Arc(edges=TINY, rtol=1e-12, pcg_steps=4000)
    par = dict(currents=(200.0,), t_anode=1000.0, radiation_scale=1.0, electron_enthalpy=1.0, sigma_floor=1.0, j_max=1.2e8)
    geo, lin = linearise(cfg, par)
    s, _ = advance(cfg, geo, initial(geo), 20)

    def outputs(c, g):  # through both PCG solves (potential, pressure) and the Biot-Savart field
        em = fields(c, g, s.T, s.phi)
        s1, _ = step(c, g, s, em)
        return dict(volts=em["volts"], B=jnp.sum(em["B"] ** 2), T=jnp.sum(s1.T**2), u=jnp.sum(s1.u**2), p=jnp.sum((g["gasmask"] * s1.p) ** 2))  # p in the rods is not defined
    p0 = lin[0]
    for k in par:
        tangent = {q: jnp.zeros_like(v) for q, v in p0.items()} | {k: jnp.ones_like(p0[k])}
        _, d = jax.jvp(lambda p: outputs(*with_par(cfg, geo, lin, p)), (p0,), (tangent,))
        fd = _fd(cfg, k, 1e-4 * abs(np.ravel(par[k])[0]), lambda c: outputs(c, setup(c)))
        for q in d:
            scale = max(abs(float(d[q])), 1e-9 * max(abs(float(v)) for v in d.values()))
            # sigma_floor enters through max(sigma, floor): the step of 1e-4 crosses cells at the kink
            assert abs(float(d[q]) - float(fd[q])) <= (1e-4 if k == "sigma_floor" else 1e-5) * scale, (k, q, float(d[q]), float(fd[q]))


@pytest.mark.slow
def test_steady_sensitivities_by_the_adjoint_match_re_converged_finite_differences():
    cfg = Arc(edges=TINY, currents=(100.0,), rtol=1e-10, em_every=10)  # 200 A on this grid does not settle
    par = dict(currents=(100.0,), radiation_scale=1.0, t_anode=1000.0)
    geo, lin = linearise(cfg, par)
    s, _ = advance(cfg, geo, initial(geo), 5000)
    volts = lambda c, g, s: fields(c, g, s.T, s.phi)["volts"]
    t_max = lambda c, g, s: jnp.max(g["gasmask"] * s.T)
    dv, it_v = sensitivity(cfg, geo, lin, s, volts, lin[0], restart=400)
    dt, it_t = sensitivity(cfg, geo, lin, s, t_max, lin[0], restart=400)
    assert max(it_v, it_t) < 800  # block vjps; the march took 5000 blocks

    def steady(c):
        g = setup(c)
        s1, _ = advance(c, g, s, 2500)
        return dict(volts=volts(c, g, s1), t_max=t_max(c, g, s1))
    for k, h, q, adj in (("currents", 1.0, "volts", dv), ("radiation_scale", 0.01, "volts", dv), ("t_anode", 50.0, "t_max", dt)):
        fd = _fd(cfg, k, h, steady)[q]
        assert float(np.ravel(adj[k])[0]) == pytest.approx(float(fd), rel=0.03), (k, q)


def test_window_gradient_of_a_time_accurate_two_cathode_segment_matches_finite_differences():
    tips, axes = ring(n=2, radius=4e-3, gap=8e-3, tilt=20.0, phase=0.0)
    cfg = Arc(edges=TINY, tips=tips, axes=axes, currents=(100.0, 80.0), rtol=1e-12, pcg_steps=4000, em_every=5)
    s, _ = advance(cfg, setup(cfg), initial(setup(cfg)), 20)  # pseudo-time: a cold start is too violent time-accurately
    cfg = replace(cfg, local_time=False)
    # unequal currents: with mirror-symmetric arcs the time step, a minimum over cells, has a kink in the currents
    par = dict(currents=(100.0, 80.0), radiation_scale=1.0)
    geo, lin = linearise(cfg, par)
    objective = lambda c, g, s: fields(c, g, s.T, s.phi)["volts"] + 1e-9 * jnp.sum(g["gasmask"] * s.T**2)
    value, grad = window_gradient(cfg, geo, lin, s, objective, lin[0], 4)

    def window(c):
        g = setup(c)
        return dict(J=objective(c, g, advance(c, g, s, 4)[0]))
    assert float(value) == pytest.approx(float(window(cfg)["J"]), rel=1e-10)
    for k in par:
        for i, v in enumerate(np.ravel(par[k])):
            fd = float(_fd(cfg, k, 1e-4 * v, window, i)["J"])
            assert float(np.ravel(grad[k])[i]) == pytest.approx(fd, rel=1e-5), (k, i, float(np.ravel(grad[k])[i]), fd)
