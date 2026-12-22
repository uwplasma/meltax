"""Arc and pool coupling: exact conservation across the remap, energy closure, fixed point, symmetry, and the file path."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import ndimage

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


def test_displaced_map_is_the_scipy_shift():
    w = np.random.default_rng(1).uniform(size=(7, 9))  # not small at the border
    for by in ((0.0, 0.0), (0.25, -1.5), (-2.75, 3.0), (6.5, 0.1), (9.0, 0.0)):
        assert np.allclose(P.displaced(jnp.asarray(w), jnp.asarray(by)), ndimage.shift(w, by, order=1), rtol=0, atol=1e-14)


def tilted(n=8):  # the pool's rod leans over, so that the column above the metal moves the spot
    el = P.electrodes(H, n=1, gap=5e-3)
    el = dict(el, top=el["tip"] + 0.05 * np.array([[np.sin(0.6), 0.0, np.cos(0.6)]]), tip=el["foot"] + 5e-3 * np.array([[np.tan(0.6), 0.0, 1.0]]))
    return P.Pool(5e-3, H, el, lambda t: jnp.ones(1), n=n, film=None)  # narrower than the arc's anode: part of it is outside


def test_two_exchanges_equal_those_of_run():
    cfg, pool = replace(ARC, t_anode=700.0, rtol=1e-10), tilted()  # the two agree to the tolerance of the solves
    par = {"current": 1.0, "arc_efficiency": 0.6, "h_contact": 1.0, "dgamma_dT": 1.0}  # must reach the anode temperature too
    s0 = dict(pool.init(1500.0), par={k: jnp.asarray(v) for k, v in par.items()})
    a, geo, s, _ = C.run(cfg, pool, t_end=0.02, exchange_every=0.01, arc_updates=4, samples=2, pool_state=s0, log=None)
    zero, ex, g = jnp.zeros(pool.metal.shape[:2]), C.Exchange(cfg, pool), A.setup(cfg)
    none = C.loads(pool, dict(anode_q_arc=zero, anode_jz=zero, anode_shear=jnp.stack([zero, zero]), anode_pressure=zero))
    b, r = A.initial(g), s0
    g["anode_T"] = ex.to_arc(C._diagnose(pool, r, none)["Ts"], 700.0)
    for end in (0.01, 0.02):
        b, r, anode_T = C.exchange(cfg, g, ex, pool, b, r, end, 100, arc_updates=4, samples=2)
        g = dict(g, anode_T=anode_T)
    for x, y in ((a.T, b.T), (s["h"], r["h"]), (s["U"], r["U"]), (geo["anode_T"], anode_T)):
        assert np.allclose(x, y, rtol=1e-9, atol=1e-12)
    ld = C.loads(pool, ex.to_pool(gaussian_maps()))  # the face under 0.6 of the heat, by the pool's own balance
    T, f = pool.thermo(r["h"], r["c"])
    weak = dict(ld, qb=0.6 * ld["qb"])
    assert np.allclose(C._diagnose(pool, r, ld)["Ts"], C._diagnose(pool, {k: v for k, v in r.items() if k != "par"}, weak)["Ts"], rtol=1e-10)
    late = C.exchange(cfg, g, ex, pool, b, r, 1.0, 2, arc_updates=1, samples=1)
    assert np.isnan(np.asarray(late[1]["h"])).all() and np.isnan(np.asarray(late[2])).any()  # two steps do not reach 1 s


@pytest.mark.parametrize("mode", ["forward", pytest.param("reverse", marks=pytest.mark.slow)])
def test_derivative_through_two_exchanges(mode):
    """The arc current changes the arc, the anode maps, the current and field in the metal, and the melt; the pool's surface
    temperature then changes the arc of the second exchange. The pool's arc efficiency reaches the arc only that way.
    Forward mode against finite differences, and reverse against forward for each result on its own."""
    cfg, pool = replace(ARC, rtol=1e-9), tilted()  # at rtol 1e-6 the finite differences carry the tolerance of the solves
    ex = C.Exchange(cfg, pool)
    geo, lin = A.linearise(cfg, dict(currents=jnp.asarray([150.0])))
    a0, s0 = A.advance(cfg, geo, A.initial(geo), 40)[0], pool.init(2300.0)

    def results(x):  # relative changes of the current and of the efficiency
        a, (c, g) = a0, A.with_par(cfg, geo, lin, dict(currents=150.0 * x[:1]))
        s = dict(s0, par=dict(current=1.0, arc_efficiency=x[1], h_contact=1.0, dgamma_dT=1.0))
        for k in (1, 2):
            a, s, anode_T = C.exchange(c, g, ex, pool, a, s, 0.05 * k, 60, arc_updates=2, samples=2)  # about 30 and 40 pool steps
            g = dict(g, anode_T=anode_T)
        return jnp.stack([jnp.sum(s["h"]), jnp.sqrt(jnp.sum(s["U"] ** 2)), jnp.mean(anode_T), jnp.sum(a.T[:, :, 0])])
    one = jnp.ones(2)
    tangent = jax.jit(lambda e: jax.jvp(results, (one,), (e,))[1])
    forward = np.stack([np.asarray(tangent(e)) for e in jnp.eye(2)], -1)
    assert np.isfinite(forward).all() and np.all(forward != 0)
    if mode == "forward":
        f = jax.jit(results)
        for h in (1e-4, 1e-5):
            fd = np.stack([np.asarray(f(one + h * e) - f(one - h * e)) / (2 * h) for e in jnp.eye(2)], -1)
            assert np.allclose(forward / fd, 1.0, atol=2e-4), (h, forward / fd - 1)
    else:
        cotangent = jax.jit(lambda e: jax.vjp(results, one)[1](e)[0])
        assert np.allclose(np.stack([np.asarray(cotangent(e)) for e in jnp.eye(4)]) / forward, 1.0, rtol=0, atol=1e-7)
