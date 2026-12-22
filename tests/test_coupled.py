"""Arc and pool coupling: exact conservation across the remap, energy closure, fixed point, symmetry, and the file path."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meltax import arc as A
from meltax import coupled as C
from meltax import pool as P
from meltax.arc import Arc, graded

jax.config.update("jax_enable_x64", True)

XY = graded(-6e-3, 6e-3, 1e-3, -2e-3, 2e-3, 2e-3)
ARC = Arc(edges=(XY, XY, graded(0.0, 9e-3, 1e-3, 4e-3, 6e-3, 2e-3)), tips=((0.0, 0.0, 5e-3),), currents=(150.0,), em_every=2, t_anode=300.0)
H = 4e-3


def plate(n=12, **kw):  # the arc's anode square (half-diagonal 8.5 mm) lies inside the metal disc
    el = P.electrodes(H, n=1, gap=5e-3)
    return P.Pool(10e-3, H, el, lambda t: jnp.ones(1), n=n, flow=False, film=None, **kw)


def gaussian_maps(x0=0.0):
    x, y = (0.5 * (np.asarray(e[1:]) + np.asarray(e[:-1])) for e in ARC.edges[:2])
    X, Y = np.meshgrid(x, y, indexing="ij")
    w = np.exp(-((X - x0) ** 2 + Y**2) / (2 * 1.5e-3**2))
    return dict(jz=jnp.asarray(150 * w / (2 * np.pi * 1.5e-3**2)), q=jnp.asarray(1500 * w / (2 * np.pi * 1.5e-3**2)),
                shear=jnp.asarray(np.stack([X * w, Y * w])), pressure=jnp.asarray(200 * w))


def test_remap_carries_current_heat_force_and_mean_temperature_exactly():
    pool = plate(n=13)  # pool cells not aligned with the arc's
    ex, m = C.Exchange(ARC, pool), gaussian_maps(0.7e-3)
    on = ex.to_pool(m)
    for a, b in (("jz", "anode_jz"), ("q", "anode_q_arc"), ("pressure", "anode_pressure")):
        assert float(jnp.sum(on[b]) * ex.pool_area) == pytest.approx(float(jnp.sum(m[a] * ex.arc_area)), rel=1e-13)
    assert np.allclose(jnp.sum(on["anode_shear"], (1, 2)) * ex.pool_area, jnp.sum(m["shear"] * ex.arc_area, (1, 2)), rtol=1e-12, atol=1e-18)
    Ts = jnp.asarray(np.random.default_rng(0).uniform(500, 2500, ex.metal.shape))
    Ta = ex.to_arc(Ts, 400.0)[..., 0]  # area integral over the arc plane = pool metal part + the rest at 400 K
    inside = float(jnp.sum(ex.wx.T @ jnp.where(ex.metal > 0, Ts, 400.0) @ ex.wy))
    rest = 400.0 * float(jnp.sum(ex.arc_area - ex.wx.T @ jnp.ones_like(Ts) @ ex.wy))
    assert float(jnp.sum(Ta * ex.arc_area)) == pytest.approx(inside + rest, rel=1e-14)
    assert np.allclose(ex.to_arc(jnp.full(ex.metal.shape, 400.0), 400.0), 400.0, rtol=1e-14)


def test_in_memory_maps_equal_the_file_path_bit_for_bit(tmp_path):
    pool = plate(n=12)
    on = {k: np.asarray(v) for k, v in C.Exchange(ARC, pool).to_pool(gaussian_maps(0.4e-3)).items()}
    np.savez(tmp_path / "maps.npz", **on)
    el = P.electrodes(H, n=1, gap=5e-3)
    a, b = (P.Pool(10e-3, H, el, None, n=12, flow=False, film=None, maps=m) for m in (str(tmp_path / "maps.npz"), on))
    for k in ("qb", "Jb", "Bb"):
        assert np.array_equal(getattr(a, k), getattr(b, k))
    ld = C.loads(pool, {k: jnp.asarray(v) for k, v in on.items()})  # the JAX path of the driver gives the same loads
    assert np.array_equal(ld["qb"][0], a.qb[0]) and np.array_equal(ld["tau"], a.tau(0.0))
    assert np.array_equal(ld["spots"][0], a.maps["spots"][0])


def test_centred_arc_load_is_axisymmetric():
    pool = plate(n=12)
    on = C.Exchange(ARC, pool).to_pool(gaussian_maps())
    q = np.asarray(on["anode_q_arc"])
    for v in (q[::-1], q[:, ::-1], q.T):  # the dihedral symmetries of the square grid
        assert np.allclose(v, q, rtol=1e-12, atol=1e-12 * q.max())


@pytest.fixture(scope="module")
def coupled_run():
    pool = plate(n=12)
    out = C.run(ARC, pool, t_end=0.6, exchange_every=0.1, arc_updates=20, samples=2, log=None)
    return pool, out


def test_heat_and_current_from_the_arc_reach_the_pool(coupled_run):
    pool, (a, geo, s, hist) = coupled_run
    for r in hist:
        assert r["heat_metal"] == pytest.approx(r["heat_arc"], rel=1e-12)  # the anode square lies on the metal
        assert r["P_arc"] == pytest.approx(r["heat_arc"], rel=1e-12)
        assert r["current_arc"] == pytest.approx(150.0, rel=1e-6)


def test_energy_of_an_exchange_closes_in_the_pools_own_balance():
    pool = plate(n=12)
    ex = C.Exchange(ARC, pool)
    ld = C.loads(pool, ex.to_pool(gaussian_maps()))
    s, log = pool.init(), []
    log.append(C._diagnose(pool, s, ld))
    for k in range(1, 51):
        s = C.advance_pool(pool, s, ld, 0.01 * k)
        log.append(C._diagnose(pool, s, ld))
    t = np.array([float(d["t"]) for d in log])
    net = np.array([float(d["P_arc"] - d["P_rad"] - d["P_hearth"] - d["P_side"]) for d in log])
    assert float(log[0]["P_arc"]) == pytest.approx(float(jnp.sum(gaussian_maps()["q"] * ex.arc_area)), rel=1e-12)
    assert float(log[-1]["H_total"] - log[0]["H_total"]) == pytest.approx(np.trapezoid(net, t), rel=5e-3)


def test_anode_temperature_and_voltage_settle_at_steady_conditions():
    pool = plate(n=12, frozen=True)  # the metal held: the exchange alone must reach a fixed point
    a, geo, s, hist = C.run(ARC, pool, t_end=0.5, exchange_every=0.1, arc_updates=200, samples=2, T0=1200.0, log=None)
    v = [r["volts"] for r in hist]
    assert abs(v[-1] - v[-2]) < 0.01 * abs(v[-2]) and abs(hist[-1]["anode_T_max"] - hist[-2]["anode_T_max"]) < 1.0


@pytest.mark.parametrize("mode", ["forward", pytest.param("reverse", marks=pytest.mark.slow)])
def test_derivative_through_two_exchanges(mode):
    """The arc current changes the arc, the anode maps, the current and field in the metal, and the melt; the pool's surface
    temperature then changes the arc of the second exchange. Forward mode against finite differences, reverse against forward."""
    cfg = replace(ARC, rtol=1e-9)  # at 1e-6 the finite differences carry the tolerance of the solves
    pool = P.Pool(10e-3, H, P.electrodes(H, n=1, gap=5e-3), lambda t: jnp.ones(1), n=8, film=None)
    ex = C.Exchange(cfg, pool)
    geo, lin = A.linearise(cfg, dict(currents=jnp.asarray([150.0])))
    a0, s0 = A.advance(cfg, geo, A.initial(geo), 40)[0], pool.init(2300.0)

    def results(current):
        a, s, (c, g) = a0, s0, A.with_par(cfg, geo, lin, dict(currents=current[None]))
        for k in (1, 2):
            a, s, anode_T = C.exchange(c, g, ex, pool, a, s, 0.004 * k, 8, arc_updates=2, samples=2)
            g = dict(g, anode_T=anode_T)
        return jnp.stack([jnp.sum(s["h"]), jnp.sqrt(jnp.sum(s["U"] ** 2)), jnp.mean(anode_T), jnp.max(a.T)])
    at = jnp.asarray(150.0)
    forward = np.asarray(jax.jit(lambda i: jax.jvp(results, (i,), (jnp.ones(()),))[1])(at))
    if mode == "forward":
        f = jax.jit(results)
        fd = np.asarray((f(at + 1e-2) - f(at - 1e-2)) / 2e-2)
        assert np.all(fd != 0) and np.allclose(forward / fd, 1.0, atol=1e-4)
    else:  # one reverse pass: every result counts once
        assert float(jax.jit(jax.grad(lambda i: jnp.sum(results(i) / forward)))(at)) == pytest.approx(len(forward), rel=1e-7)


def test_exchange_is_one_exchange_of_run():
    pool = plate(n=8)
    a, geo, s, _ = C.run(ARC, pool, t_end=0.01, exchange_every=0.01, arc_updates=4, samples=2, log=None)
    geo0 = A.setup(ARC)
    geo0["anode_T"] = C.Exchange(ARC, pool).to_arc(jnp.full((8, 8), 300.0), 300.0)
    b, r, anode_T = C.exchange(ARC, geo0, C.Exchange(ARC, pool), pool, A.initial(geo0), pool.init(), 0.01, 200, arc_updates=4, samples=2)
    for x, y in ((a.T, b.T), (s["h"], r["h"]), (geo["anode_T"], anode_T)):
        assert np.allclose(x, y, rtol=1e-9)
