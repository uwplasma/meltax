"""Verification of meltax.pool against closed-form answers."""
import gc
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from scipy.special import erf

from meltax import metal as M
from meltax import pool as P

ZERO = lambda n: (lambda t: jnp.zeros(n))


@pytest.fixture(autouse=True)
def _release_each_pool():
    """Each pool compiles its own march, up to 4 GB with JAX 0.4.38: release it after every test, not after the module."""
    yield
    jax.clear_caches()
    gc.collect()


def test_segment_is_an_infinite_wire_in_the_limit():
    B = P.segment_B(np.array([[0.01, 0.0, 0.0]]), np.array([0, 0, -1e3]), np.array([0, 0, 1e3]))
    assert np.allclose(B, [[0, 2e-7 / 0.01, 0]], rtol=1e-6)


def ampere_error(n, radii=(2e-3, 4e-3, 6e-3)):
    """Largest relative difference between B_theta at mid-height and mu0 I_enclosed/(2 pi r), single axial arc."""
    g = P.grid(8e-3, 8e-3, n)
    J, B = map(np.asarray, P.em_basis(g, P.electrodes(8e-3, n=1), 2e-3, 6e5))  # older SciPy interpolates NumPy arrays only
    k, x = g["n"][2] // 2, g["x"]
    jz = RegularGridInterpolator((x, x), J[0, 2, ..., k], bounds_error=False, fill_value=None)
    bx, by = (RegularGridInterpolator((x, x), B[0, i, ..., k]) for i in (0, 1))
    th = (np.arange(256) + 0.5) * 2 * np.pi / 256
    err = []
    for rr in radii:
        rho = (np.arange(200) + 0.5) * rr / 200
        Rm, Tm = np.meshgrid(rho, th, indexing="ij")
        enclosed = (jz(np.stack([Rm * np.cos(Tm), Rm * np.sin(Tm)], -1)) * Rm).sum() * (rr / 200) * (2 * np.pi / 256)
        ring = np.stack([rr * np.cos(th), rr * np.sin(th)], -1)
        Bth = (-bx(ring) * np.sin(th) + by(ring) * np.cos(th)).mean()
        err.append(abs(Bth / (M.MU0 * enclosed / (2 * np.pi * rr)) - 1))
    return J, max(err)


def test_axisymmetric_field_obeys_ampere_and_charge_is_conserved():
    J, err = ampere_error(32)
    g = P.grid(8e-3, 8e-3, 32)
    assert np.allclose(J[0, 2].sum((0, 1)) * g["d"][0] * g["d"][1], -1.0, rtol=1e-9)  # one ampere crosses every plane
    assert err < 0.03


def test_field_of_a_unit_current_needs_layers_of_one_height():
    """The solver takes one height for all layers. With layers of other heights the button would have the wrong height and the
    force would be wrong, so em_basis refuses them; em_on carries the field of the uniform grid to them."""
    fine, plain = P.grid(8e-3, 8e-3, 16, top=4.0), P.grid(8e-3, 8e-3, 16)
    args = P.electrodes(8e-3, n=1), 2e-3, 6e5
    with pytest.raises(ValueError, match="layers of one height, not 0.27.* to 1.1.* mm"):
        P.em_basis(fine, *args)
    J, _ = P.em_on(fine, plain, *args)
    assert np.allclose(J[0, 2].sum((0, 1)) * fine["d"][0] * fine["d"][1], -1.0, rtol=1e-9)


@pytest.mark.parametrize("n,floor", [(32, 0.55), (64, 0.85)])
def test_limited_advection_keeps_variance_in_solid_body_rotation(n, floor):
    d = (1.0 / n, 1.0 / n, 1.0)
    xf, xc = np.arange(n + 1) / n - 0.5, (np.arange(n) + 0.5) / n - 0.5
    uf = (jnp.asarray(np.broadcast_to(-2 * np.pi * xc[None, :, None], (n + 1, n, 4))),
          jnp.asarray(np.broadcast_to(2 * np.pi * xc[:, None, None], (n, n + 1, 4))), jnp.zeros((n, n, 5)))
    mask = (np.abs(xf)[:, None] < 0.5) * 1.0  # no flow through the box
    uf = (uf[0] * mask[:, :, None], uf[1] * mask.T[:, :, None], uf[2])
    X, Y = np.meshgrid(xc, xc, indexing="ij")
    c0 = jnp.asarray(np.broadcast_to(np.exp(-((X - 0.2) ** 2 + Y**2) / (2 * 0.07**2))[..., None], (n, n, 4)))
    steps = int(np.ceil(1.0 / (0.3 * d[0] / np.pi)))
    c = c0
    for _ in range(steps):
        c = P.ssprk3(lambda q, dt: q - dt * P.advect(q, uf, d), c, 1.0 / steps)
    assert float(c.min()) > -1e-9 and float(c.max()) < 1 + 1e-9
    assert float(c.sum()) == pytest.approx(float(c0.sum()), rel=1e-9)
    assert float(jnp.var(c) / jnp.var(c0)) > floor


def test_melting_front_follows_the_neumann_solution():
    H, nz, k, cp, L, Tm, Th = 0.01, 40, 30.0, 800.0, 2.9e5, 1900.0, 2300.0
    R = 4 * H / nz
    pool = P.Pool(R, H, P.electrodes(H, n=1), ZERO(1), n=4, margin=0.5, flow=False, T_sol=Tm, T_liq=Tm + 1, k_300=k, k_sol=k,
                  k_liq=k, cp_sol=cp, cp_liq=cp, latent=L, emissivity=0.0, h_contact=1e12, T_water=Th)
    s = pool.run(pool.init(Tm - 1e-3), 2.0)
    lam = brentq(lambda x: x * np.exp(x**2) * erf(x) - cp * (Th - Tm) / L / np.sqrt(np.pi), 1e-3, 5)
    front = float((pool.thermo(s["h"])[1][0, 0] * pool.d[2]).sum())
    assert front == pytest.approx(2 * lam * np.sqrt(k / (M.V["rho"] * cp) * 2.0), rel=0.03)


def slot_flow(z, W=6.0, tau=-1.0, mu=1.0, M=4000):
    """Centre-line u(z) of Stokes flow in a slot y in [-W/2, W/2], z in [0, 1]: no slip on the side walls and the floor,
    surface stress tau, zero net flux. Cosine series in y; W -> infinity gives Birikh's u = tau (3z^2 - 2z)/(4 mu)."""
    k = (2 * np.arange(M) + 1) * np.pi / W
    c = 4 * (-1) ** np.arange(M) / ((2 * np.arange(M) + 1) * np.pi)
    e, wy = 1 + np.exp(-2 * k), 2 * np.sin(k * W / 2) / k
    G = -np.sum(tau * c * (1 - 2 * np.exp(-k) / e) / k**2 * wy) / np.sum(c / k**2 * (np.tanh(k) / k - 1) * wy)
    Z, K = z[None, :], k[:, None]
    a = tau * c[:, None] * (np.exp(K * (Z - 1)) - np.exp(-K * (Z + 1))) / (K * e[:, None]) + (G * c / k**2)[:, None] * ((np.exp(-K * Z) + np.exp(K * (Z - 2))) / e[:, None] - 1)
    return a.sum(0) / mu


def test_slot_flow_tends_to_birikh():
    z = np.linspace(0, 1, 11)
    assert np.abs(slot_flow(z, W=600.0) + (3 * z**2 - 2 * z) / 4).max() < 1e-4


def thermocapillary_error(n):
    """Largest error of the centre-line velocity against the slot solution, 6 x 6 x 1 box, unit surface stress."""
    pool = P.Pool(6.0, 1.0, P.electrodes(1.0, n=1), ZERO(1), n=n, margin=0.5, frozen=True, T_sol=-11.0, T_liq=-10.0, rho=1.0, mu=1.0,
                  beta=0.0, dgamma_dT=-1.0, k_300=1e-3, k_sol=1e-3, k_liq=1e-3, cp_sol=1.0, cp_liq=1.0, latent=1.0, emissivity=0.0, film=None)
    s = pool.init()
    s["h"] = pool.enthalpy(jnp.asarray(pool.g["X"]))
    s = pool.run(s, 3.0)
    z, u = pool.g["z"], np.asarray(s["U"][0, n // 2 - 1 : n // 2 + 1, n // 2 - 1 : n // 2 + 1].mean((0, 1)))
    return float(np.abs(u - slot_flow(z)).max())


@pytest.mark.slow  # about 30 s: two grids
def test_thermocapillary_return_flow_converges_at_second_order():
    e24, e48 = thermocapillary_error(24), thermocapillary_error(48)
    assert e48 < 3e-3 and np.log2(e24 / e48) > 1.8


@pytest.mark.parametrize("top", [1.0, 4.0])
def test_enthalpy_change_equals_net_heat_input(top):
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=16, flow=False, top=top)
    s, log = pool.init(), []
    log.append(pool.diagnose(s))
    s = pool.run(s, 0.5, chunk=2, log=log)
    t, net = np.array([d["t"] for d in log]), np.array([d["P_arc"] - d["P_rad"] - d["P_hearth"] - d["P_side"] for d in log])
    assert log[-1]["H_total"] - log[0]["H_total"] == pytest.approx(np.trapezoid(net, t), rel=5e-3)


@pytest.mark.slow  # about 27 s
def test_graded_grid_stays_divergence_free_with_flow():
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=16, top=4.0)
    d = pool.diagnose(pool.run(pool.init(2300.0), 0.2))
    assert d["u_max"] > 0.01 and d["div"] < 1e-9 * d["u_max"] / float(pool.d[2][-1])


def test_sessile_drop_limits():
    a = np.sqrt(M.V["gamma"] / (M.V["rho"] * M.G))
    small = P.sessile_drop(1e-11, np.pi / 2)  # gravity negligible: hemisphere
    assert small["contact_radius"] == pytest.approx((3e-11 / (2 * np.pi)) ** (1 / 3), rel=1e-3)
    assert small["height"] == pytest.approx(small["contact_radius"], rel=1e-3)
    big = P.sessile_drop(2e-2, np.deg2rad(150.0))  # wide puddle: height tends to 2 a sin(theta/2)
    assert big["height"] == pytest.approx(2 * a * np.sin(np.deg2rad(75.0)), rel=0.01)
    assert big["volume"] == pytest.approx(2e-2, rel=1e-6)


def test_surface_temperature_solves_the_face_balance():
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=12, flow=False, top=4.0)
    T = jnp.asarray(2000.0 + 0 * pool.g["Z"])
    k = pool.conductivity(T, pool.thermo(pool.enthalpy(T))[1])
    Ts, arc, loss = pool.surface(T, k, 0.0)
    c = 0.5 * pool.d[2][-1] / k[..., -1]
    m = np.asarray(pool.metal[..., -1]) > 0
    assert np.abs(np.asarray(Ts - T[..., -1] - (arc - loss) * c))[m].max() < 1e-6 * float(jnp.max(Ts))


def test_surface_gradient_is_finite_and_vanishes_outside_the_metal():
    # k = 0 in the cells outside the metal; the branch discarded there must not leave NaN in the reverse-mode gradient
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=16, flow=False, top=4.0)
    T = jnp.asarray(300.0 + 3000.0 * np.random.default_rng(0).random(pool.metal.shape))
    k = pool.conductivity(T, pool.thermo(pool.enthalpy(T))[1], pool.init()["U"])
    m = pool.metal[..., -1]
    g = np.asarray(jax.grad(lambda T: jnp.sum(pool.surface(T, k, 0.1)[0] ** 2 * m))(T))
    assert np.isfinite(g).all() and not g[np.asarray(pool.metal) == 0].any() and g[..., -1][np.asarray(m) > 0].all()


def _faces(scale, flux, iterations=30):
    """A button under an even heat flux (W/m^2) whose faces lie below, in and above the melting range, with the conductivity
    times ``scale``."""
    H = 12e-3
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=12, h_contact=1e4, flow=False)
    pool.qb = jnp.full_like(pool.qb, flux / (4 * 115.0))
    metal = np.asarray(pool.metal[..., -1]) > 0
    T, f = pool.thermo(pool.enthalpy(jnp.full(pool.metal.shape, 1500.0)))
    k = scale * pool.conductivity(T, f)
    c = 0.5 * pool.d[2][-1] / jnp.where(k[..., -1] > 0, k[..., -1], 1.0)
    aim = jnp.asarray(np.linspace(1800.0, 2000.0, metal.size).reshape(metal.shape))  # face temperatures to reach
    arc = pool.surface(T, k, 0.0)[1]
    T = T.at[..., -1].set(jnp.where(metal, aim - (arc - pool.loss(aim)) * c, 300.0))
    par = {"current": 1.0, "arc_efficiency": 1.0}
    return pool, metal, lambda x, conductivity=1.0: pool.surface(T, conductivity * k, 0.0, iterations=iterations, par=dict(par, arc_efficiency=x))[0], lambda x: jax.jvp(lambda s: s - T[..., -1] - (arc - pool.loss(s)) * c, (x,), (jnp.ones_like(x),))[1]


@pytest.mark.parametrize("over, alloy, span", [
    ({}, None, (1850.0, 1960.0)),
    (dict(emissivity=0.39, emissivity_liquid=0.351), None, (1850.0, 1960.0)),
    ({}, ("Ti", "Nb"), (1850.0, 1960.0)),
    (dict(lid_view=1.0, T_lid=2500.0), None, (1700.0, 2400.0)),
], ids=["button", "highest loss inside the melting range", "alloy", "lid hotter than the face"])
def test_the_face_temperature_without_arc_is_the_root_of_the_balance(over, alloy, span):
    """The emissivity changes in the melting range, so the loss need not rise with temperature: against bisection."""
    H = 12e-3
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.zeros(4), n=12, flow=False, alloy=alloy, **over)
    metal = np.asarray(pool.metal[..., -1]) > 0
    comp = None if alloy is None else jnp.full(pool.metal.shape, 0.3)
    k = jnp.where(pool.metal > 0, 25.0, 0.0)
    c = 0.5 * pool.d[2][-1] / 25.0
    top = jnp.asarray(np.linspace(*span, metal.size).reshape(metal.shape))

    def half(_, bounds):
        a, b = bounds
        m = 0.5 * (a + b)
        high = m - top + pool.loss(m, comp) * c > 0
        return jnp.where(high, a, m), jnp.where(high, m, b)

    @jax.jit
    def both():
        root = jax.lax.fori_loop(0, 60, half, (jnp.full(metal.shape, 300.0), jnp.full(metal.shape, 4500.0)))[0]
        return pool.surface(jnp.full(pool.metal.shape, 1500.0).at[..., -1].set(top), k, 0.0, c=comp)[0], root

    face, root = both()
    np.testing.assert_allclose(np.asarray(face)[metal], np.asarray(root)[metal], rtol=0, atol=1e-6)


def _binary(alloy=("Ti", "Nb")):
    H = 12e-3
    return P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.zeros(4), n=8, flow=False, film=None, alloy=alloy, h_contact=1e3, h_liquid=3e4)


def test_the_emissivity_and_the_hearth_contact_follow_the_melting_range_of_the_alloy():
    """Ti with 30 % Nb is solid at 2000 K, above the melting range of Ti-6Al-4V, and liquid at 2300 K. The conductivity is a thousand
    times too high, so that the base face is as warm as the cell."""
    pool, plain = _binary(), _binary(None)
    metal = np.asarray(pool.metal[..., 0]) > 0
    c, k = jnp.full(pool.metal.shape, 0.3), jnp.where(pool.metal > 0, 25e3, 0.0)
    half, v = 0.5 * float(pool.d[2][0]) / 25e3, pool.v
    for T, e, h in ((2000.0, v["emissivity"], 1e3), (2300.0, v["emissivity_liquid"], 3e4)):
        np.testing.assert_allclose(float(pool.loss(jnp.full((1,), T), jnp.full((1, 1), 0.3))[0]), e * M.SB * (T**4 - v["T_water"] ** 4), rtol=1e-6)
        base = np.asarray(pool.fluxes(jnp.full(pool.metal.shape, T), k, 0.0, c=c)[2])[metal]
        np.testing.assert_allclose(base, (T - v["T_water"]) / (1 / h + half), rtol=1e-5)
    assert plain.melting(c) is plain.v and pool.melting(None) is pool.v  # nothing changes without ``alloy``


def test_derivatives_in_the_composition_near_a_pure_metal():
    """Pure Ti has no melting range; the emissivity uses at least 50 K, the contact 10 K. Loss and base flux inside both ranges,
    on both sides of the compositions where the alloy's own range gets wider, against central differences. The conductivity is a
    thousand times too high, so that the base face is as warm as the cell."""
    pool = _binary()
    grid = np.linspace(0.0, 0.1, 100001)
    width = np.asarray(pool._phase(jnp.asarray(grid))[3] - pool._phase(jnp.asarray(grid))[2])
    assert width[0] < 1e-6
    k = jnp.where(pool.metal > 0, 25e3, 0.0)
    column = pool.metal * 0 + 1.0
    m = pool.metal[..., 0]
    grid = np.linspace(0.0, 0.5, 5001)
    width = np.asarray(pool._phase(jnp.asarray(grid))[3] - pool._phase(jnp.asarray(grid))[2])
    loss = lambda T: jax.jit(lambda c: pool.loss(jnp.full((1,), T), jnp.full((1, 1), c))[0])
    base = lambda T: jax.jit(lambda c: (pool.fluxes(T * column, k, 0.0, c=c * column)[2] * m).sum() / m.sum())
    for f, least in ((loss, 50.0), (base, 10.0)):
        switch = grid[np.argmax(width > least)]
        assert 0.0 < switch < 0.5
        for x in (0.5 * switch, 1.5 * switch):
            g, d = f(float(pool._phase(jnp.asarray(x))[2]) + 5.0), 1e-3 * switch
            want = float(g(x + d) - g(x - d)) / (2 * d)
            assert abs(want) > 0
            np.testing.assert_allclose(float(jax.grad(g)(x)), want, rtol=1e-3)
            np.testing.assert_allclose(float(jax.jvp(g, (x,), (1.0,))[1]), want, rtol=1e-3)
    g = jax.grad(lambda c: pool.loss(jnp.full((1,), 1947.0), jnp.full((1, 1), c))[0])(0.0)
    assert np.isfinite(float(g))


def test_the_slope_of_the_hearth_loss_inside_the_melting_range_of_an_alloy():
    """``fluxes`` gives the slope of the base loss by hand: against automatic differentiation for a Ti base under a Ti-Nb top, with the contact
    scaled by 0.7, from a solid to a part-molten base face. The face is colder than the cell."""
    pool = _binary()
    m = np.asarray(pool.metal[..., 0]) > 0
    c = jnp.asarray((pool.g["Z"] > 6e-3) * 0.3)
    k = jnp.where(pool.metal > 0, 25.0, 0.0)
    par = dict(current=1.0, arc_efficiency=1.0, h_contact=0.7, dgamma_dT=1.0)
    Tm = float(pool._phase(jnp.asarray(0.0))[2])

    @jax.jit
    def slopes(T):
        column = jnp.full(pool.metal.shape, 1900.0).at[..., 0].set(T)
        base = lambda T: pool.fluxes(column.at[..., 0].set(T), k, 0.0, par, c=c)[2]
        return pool.fluxes(column, k, 0.0, par, slopes=True, c=c)[4], jax.jvp(base, (T,), (jnp.ones_like(T),))[1]

    by_hand, exact = slopes(jnp.asarray(np.linspace(Tm - 5.0, Tm + 400.0, m.size).reshape(m.shape)))
    np.testing.assert_allclose(np.asarray(by_hand)[m], np.asarray(exact)[m], rtol=1e-6)
    assert np.asarray(exact)[m].max() > 20 * np.asarray(exact)[m].min()  # the points reach into the steep part


def test_the_face_temperature_has_the_right_derivative_in_the_melting_range():
    """Between T_sol and T_liq the emissivity falls, the slope of the face balance is below 1 and still sets the derivative."""
    pool, metal, face, slope = _faces(1.0, 5e6)
    one, e = jnp.asarray(1.0), 1e-7
    Ts = np.asarray(face(one))
    melting = metal & (Ts > pool.v["T_sol"] + 1) & (Ts < pool.v["T_liq"] - 1)
    away = metal & (abs(Ts - pool.v["T_sol"]) > 1) & (abs(Ts - pool.v["T_liq"]) > 1)
    assert melting.sum() > 5 and np.all(np.asarray(slope(face(one)))[melting] < 1.0)
    fd = np.asarray((face(1 + e) - face(1 - e)) / (2 * e))
    forward = np.asarray(jax.jvp(face, (one,), (one,))[1])
    np.testing.assert_allclose(forward[away], fd[away], rtol=1e-5, atol=1e-5)
    reverse = float(jax.grad(lambda x: jnp.sum(jnp.where(melting, face(x), 0.0)))(one))
    assert reverse == pytest.approx(fd[melting].sum(), rel=1e-5)


def test_the_face_temperature_has_the_right_second_derivatives():
    """In every order of forward and reverse, against central differences of the first derivative."""
    pool, metal, face, _ = _faces(1.0, 5e6)
    one, e = jnp.asarray(1.0), 1e-5
    first = lambda x: jax.jvp(face, (x,), (one,))[1]
    fd = np.asarray((first(1 + e) - first(1 - e)) / (2 * e))
    Ts = np.asarray(face(one))
    away = metal & (abs(Ts - pool.v["T_sol"]) > 1) & (abs(Ts - pool.v["T_liq"]) > 1)
    assert abs(fd[away]).max() > 5
    for outer in (jax.jacfwd, jax.jacrev):
        for inner in (jax.jacfwd, jax.jacrev):
            np.testing.assert_allclose(np.asarray(outer(inner(face))(one))[away], fd[away], rtol=0, atol=1e-5)


def test_the_face_derivative_where_the_slope_is_negative_in_the_melting_range():
    """With a badly conducting top cell no solved face lies between T_sol and T_liq, and the derivatives of the others are right."""
    pool, metal, face, slope = _faces(0.005, 2.5e5)
    one, e = jnp.asarray(1.0), 1e-9
    assert np.all(np.asarray(slope(jnp.full(metal.shape, 1900.0)))[metal] < 0)
    Ts = np.asarray(face(one))
    inside = metal & (Ts > pool.v["T_sol"] + 1) & (Ts < pool.v["T_liq"] - 1)
    away = metal & (abs(Ts - pool.v["T_sol"]) > 1) & (abs(Ts - pool.v["T_liq"]) > 1)
    assert np.isfinite(Ts).all() and not inside.any() and away.any()
    fd = np.asarray((face(1 + e) - face(1 - e)) / (2 * e))
    np.testing.assert_allclose(np.asarray(jax.jvp(face, (one,), (one,))[1])[away], fd[away], rtol=1e-3)


def test_the_guard_on_the_slope_marks_only_entries_that_count():
    """nan at a slope of 0.5 and below, on both sides of the limit, in a batch, and never from a masked entry."""
    dr = jnp.array([1.0, 0.98, 0.5 + 1e-9, 0.5, 0.5 - 1e-9, 0.0, -0.5])
    want = np.array([-1.0, -1 / 0.98, -2.0, np.nan, np.nan, np.nan, np.nan])
    f = lambda x, dr: P._divide(-x * jnp.ones_like(dr), dr)
    assert np.all(np.asarray(f(0.0, dr)) == 0)
    np.testing.assert_allclose(jax.jvp(lambda x: f(x, dr), (0.0,), (1.0,))[1], want, rtol=1e-7)
    np.testing.assert_allclose(jax.jacrev(lambda x: f(x, dr))(0.0), want, rtol=1e-7)
    np.testing.assert_allclose(jax.vmap(jax.grad(lambda x, d: f(x, d)[0]))(jnp.zeros(7), dr[:, None]), want, rtol=1e-7)
    masked = lambda x: jnp.where(dr > 0.5, f(x, dr), 0.0).sum()  # one parameter for all entries
    assert float(jax.grad(masked)(0.0)) == pytest.approx(want[:3].sum(), rel=1e-7)
    assert np.isnan(jax.grad(lambda x: f(x, dr).sum())(0.0))
    bent = lambda x: P._divide(-jnp.sin(x) * jnp.ones_like(dr), dr + x)  # second order, the slope depends on x: -sin x/(dr + x)
    second = lambda m: jax.grad(jax.grad(lambda x: jnp.where(m, bent(x), 0.0).sum()))(0.0)
    assert float(second(dr > 0.5)) == pytest.approx(float((2 / dr[:3] ** 2).sum()), rel=1e-7) and np.isnan(second(dr > 0.0))


def test_a_guarded_face_gives_nan_only_where_it_enters_the_result():
    """Ten steps, slopes from 0.2 to 0.4 in the melting range: nan there; the other faces and those outside the metal are not touched."""
    pool, metal, face, slope = _faces(0.03, 2.5e5, iterations=10)
    one, e = jnp.asarray(1.0), 1e-9
    Ts = face(one)
    low = metal & (np.asarray(slope(Ts)) <= 0.5)
    assert low.any() and np.asarray(slope(Ts))[low].min() > 0 and np.isfinite(np.asarray(Ts)).all()
    forward = np.asarray(jax.jvp(face, (one,), (one,))[1])
    assert np.isnan(forward[low]).all() and np.isfinite(forward[~low]).all()
    rest = metal & (np.asarray(Ts) > pool.v["T_liq"] + 5)
    part = lambda m: jax.grad(lambda x: jnp.where(m, face(x), 0.0).sum())(one)
    fd = np.asarray((face(1 + e) - face(1 - e)) / (2 * e))
    assert rest.any() and float(part(rest)) == pytest.approx(fd[rest].sum(), rel=1e-3)
    assert np.isfinite(part(~low)) and np.isnan(part(metal))


def test_a_guarded_face_gives_nan_in_every_order_of_second_derivatives_unless_masked():
    pool, metal, face, slope = _faces(0.03, 2.5e5, iterations=10)
    one, e = jnp.asarray(1.0), 1e-6
    low = metal & (np.asarray(slope(face(one))) <= 0.5)
    part = lambda m: lambda x: jnp.where(m, face(x), 0.0).sum()
    first = jax.jit(jax.grad(part(metal & ~low)))
    fd = float((first(1 + e) - first(1 - e)) / (2 * e))
    assert low.any() and abs(fd) > 100
    for outer in (jax.jacfwd, jax.jacrev):
        for inner in (jax.jacfwd, jax.jacrev):
            assert float(outer(inner(part(metal & ~low)))(one)) == pytest.approx(fd, rel=1e-6)
            assert np.isnan(outer(inner(part(metal)))(one))
    by_conductivity = lambda x: jnp.where(metal & ~low, face(one, x), 0.0).sum()  # reverse over forward: see _divide
    first = jax.jit(jax.grad(by_conductivity))
    assert float(jax.jacrev(jax.jacfwd(by_conductivity))(one)) == pytest.approx(float((first(1 + e) - first(1 - e)) / (2 * e)), rel=1e-5)


def test_hot_face_solves_its_balance_without_pinning():
    # the smooth flux law leaves one root of the face balance at and above boiling: radiation plus latent heat of the
    # evaporated flux equals what the face does not conduct into the melt, to round-off on every face
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 460.0), n=12, flow=False, top=4.0)
    T = jnp.asarray(3500.0 + 0 * pool.g["Z"])
    k = pool.conductivity(T, pool.thermo(pool.enthalpy(T))[1])
    Ts, arc, out = pool.surface(T, k, 0.0)
    m = np.asarray(pool.metal[..., -1]) > 0
    assert float(jnp.max(Ts)) > M.T_BOIL and float(pool._newton_residual) < 1e-12
    Ts2, J = pool.evaporated(T, k, 0.0)
    L = {e: np.log(10.0) * M.R_GAS * abs(M.VAPOUR[e][1]) / M.VAPOUR[e][2] for e in J}
    evap = sum(np.asarray(J[e]) * L[e] for e in J)
    surplus = np.asarray(out - M.radiation(Ts, pool.v) * pool.metal[..., -1])
    assert np.abs(evap - surplus)[m].max() < 1e-6 * surplus[m].max()


def test_enthalpy_inverts_thermo_through_the_mush():
    pool = P.Pool(4e-3, 4e-3, P.electrodes(4e-3, n=1), ZERO(1), n=8, flow=False)
    T = jnp.linspace(300.0, 3000.0, pool.g["Z"].size).reshape(pool.g["Z"].shape)  # crosses the mush
    assert float(jnp.max(jnp.abs(pool.thermo(pool.enthalpy(T))[0] - T))) < 1e-9


@pytest.mark.parametrize("c", [0.0, 1.0])
def test_enthalpy_of_a_pure_end_member_has_a_finite_gradient(c):
    pool = P.Pool(4e-3, 4e-3, P.electrodes(4e-3, n=1), ZERO(1), n=8, flow=False, alloy=("Ti", "Al"))
    for T in (1000.0, 2300.0, 3500.0):
        g, fd = jax.grad(lambda t: pool.enthalpy(t, c))(T), (pool.enthalpy(T + 1e-3, c) - pool.enthalpy(T - 1e-3, c)) / 2e-3
        assert float(g) == pytest.approx(float(fd), rel=1e-6)
        assert float(pool.thermo(pool.enthalpy(jnp.full(pool.g["Z"].shape, T), c), c)[0].max()) == pytest.approx(T, rel=1e-9)


def test_drop_balance_reads_the_gravity_override():
    moon, earth = (P.drop_balance(3.4e-6, 1000.0, 1e4, film=None, gravity=g)["melt_fraction"] for g in (1.62, 9.81))
    assert moon != pytest.approx(earth, rel=1e-3)  # the 15.0 mm moon drop against the 10.7 mm one


def test_unknown_property_raises():
    with pytest.raises(TypeError, match="emissivty"):
        P.heat_balance(10e-3, 10e-3, 0.0, power=800.0, film=None, emissivty=0.1)
    with pytest.raises(TypeError, match="emissivty"):
        P.drop_balance(3.4e-6, 1000.0, 1e4, film=None, emissivty=0.1)
    with pytest.raises(TypeError, match="latent_heat"):
        P.Pool(4e-3, 4e-3, P.electrodes(4e-3, n=1), ZERO(1), n=4, latent_heat=5e5)


def test_run_on_a_shifted_scale_with_a_zero_surface_temperature():  # T = 0 at the top: the surface residual stays finite
    pool = P.Pool(4e-3, 4e-3, P.electrodes(4e-3, n=1), ZERO(1), n=4, flow=False, film=None, T_water=0.0, emissivity=0.0)
    assert float(pool.diagnose(pool.run(pool.init(0.0), 1e-4))["surface_residual"]) == 0.0


def test_run_reports_once_when_the_surface_balance_hits_its_bracket_cap_and_keeps_the_state(capsys):
    """Without evaporation nothing limits the surface temperature, so a strong arc reaches the cap of its bracket:
    the run says so once, goes on, and the log carries the residual."""
    pool = P.Pool(4e-3, 4e-3, P.electrodes(4e-3, n=1), lambda t: jnp.full(1, 2e4), n=8, flow=False, film=None)
    log = []
    s = pool.run(pool.init(2000.0), 3e-4, log=log, chunk=1)
    assert capsys.readouterr().out.count("surface balance not met") == 1
    assert len(log) > 1 and log[-1]["surface_residual"] > 1e-3 and np.isfinite(np.asarray(s["h"])).all()
    diagnose = pool.diagnose  # a residual that is not a number is a broken surface iteration, and still stops the run
    pool.diagnose = lambda state: dict(diagnose(state), surface_residual=float("nan"))
    with pytest.raises(FloatingPointError, match="not finite"):
        pool.run(s, 1e-4, chunk=1)


@pytest.mark.slow  # about 50 s on a CPU
def test_coarse_uniform_grid_keeps_the_top_cells_positive():
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=12, top=1.0, h_contact=1e4, flow=False)
    s = pool.run(pool.init(), 3.0)
    T = np.asarray(pool.thermo(s["h"])[0])[np.asarray(pool.metal) > 0]
    assert np.isfinite(T).all() and T.min() > 250.0
    assert float(pool.surface(*pool.thermo(s["h"])[:1], pool.conductivity(*pool.thermo(s["h"])), s["t"])[0].max()) <= M.T_BOIL + 25.0  # the film saturates within ~10 K above boiling (metal.evaporation)


@pytest.mark.slow  # about 100 s on a CPU
def test_four_gaussian_arcs_stay_finite_and_bounded_past_ten_seconds():
    # regression: with the face-temperature bracket at a fixed 250 K this case went non-finite near t = 11 s
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=12, top=4.0, h_contact=1e4)
    s = pool.run(pool.init(), 13.0, chunk=400)
    T = np.asarray(pool.thermo(s["h"])[0])[np.asarray(pool.metal) > 0]
    assert np.isfinite(T).all() and T.min() > 250.0 and T.max() < M.T_BOIL + 500.0
    assert pool.diagnose(s)["melt_fraction"] > 0.5


def test_evaporation_derivatives_are_finite_from_room_temperature_to_above_boiling():
    import jax

    T = jnp.linspace(300.0, 4000.0, 371)
    for film in (None, 1e-3):
        for k in ("Al", "Ti"):
            f = lambda x: M.evaporation(x, film)[0][k]
            assert np.isfinite(np.asarray(jax.vmap(jax.jacfwd(f))(T))).all()
            assert np.isfinite(np.asarray(jax.vmap(jax.grad(f))(T))).all()
        assert np.isfinite(np.asarray(jax.vmap(jax.grad(lambda x: M.evaporation(x, film)[1]))(T))).all()


@pytest.mark.parametrize("B", ["Nb", "Al"])
def test_butler_derivatives_match_differences(B):
    import jax

    f = lambda T, x: M.butler(T, x, "Ti", B)
    T, x = (a.ravel() for a in jnp.meshgrid(jnp.array([1950.0, 2900.0, 4085.0]), jnp.array([1e-6, 1e-3, 0.05, 0.3, 0.499, 0.501, 0.7, 0.95, 0.999, 1 - 1e-6])))
    dT, dx = 1e-2, 1e-3 * jnp.minimum(x, 1 - x)
    diff = (f(T + dT, x) - f(T - dT, x)) / (2 * dT), (f(T, x + dx) - f(T, x - dx)) / (2 * dx)
    for mode in (jax.jacfwd, jax.grad):
        for d, ref, tol in zip(jax.vmap(mode(f, (0, 1)))(T, x), diff, (1e-7, 1e-5)):
            np.testing.assert_allclose(d, ref, rtol=tol)
    T, x, dx = (a[(x > 1e-4) & (x < 1 - 1e-4)] for a in (T, x, dx))  # closer to the ends the difference of slopes is rounding
    second = jax.vmap(jax.hessian(f, (0, 1)))(T, x)
    slope = jax.vmap(jax.grad(f, 1))
    np.testing.assert_allclose(second[1][1], (slope(T, x + dx) - slope(T, x - dx)) / (2 * dx), rtol=1e-5)
    np.testing.assert_allclose(second[1][0], (slope(T + dT, x) - slope(T - dT, x)) / (2 * dT), rtol=1e-4)
    # one-sided at the pure elements
    for x0, h in ((0.0, 1e-6), (1.0, -1e-6)):
        one = (4 * f(2900.0, x0 + h) - f(2900.0, x0 + 2 * h) - 3 * f(2900.0, x0)) / (2 * h)
        for mode in (jax.jacfwd, jax.grad):
            assert float(mode(f, 1)(2900.0, x0)) == pytest.approx(float(one), rel=1e-3)
            assert float(mode(f, 1)(2900.0, x0 - 1e3 * h)) == 0.0  # the value is held outside 0 to 1


def test_alloy_flow_derivative_includes_the_surface_tension():
    import jax

    H = 8e-3
    p = P.Pool(8e-3, H, P.electrodes(H), lambda t: jnp.full(4, 60.0), n=8, film=1e-3, alloy=("Ti", "Nb"), forces=("marangoni",))
    x = jnp.linspace(-1.0, 1.0, p.metal.shape[0])[:, None, None]

    def energy(a):  # kinetic energy after one Euler step of a melt whose composition, scaled by a, varies along x
        c = (0.3 + 0.1 * a * x) * p.metal
        s = dict(p.init(2900.0), c=c, h=p.enthalpy(2900.0 + 0 * c, c))
        return 1e6 * (p.euler(s, 2e-4)["U"] ** 2).sum()

    f, d = jax.jit(energy), 1e-4
    diff = float(f(1 + d) - f(1 - d)) / (2 * d)
    assert abs(diff) > 1e-6
    assert float(jax.jit(jax.jacfwd(energy))(1.0)) == pytest.approx(diff, rel=1e-5)
    assert float(jax.jit(jax.grad(energy))(1.0)) == pytest.approx(diff, rel=1e-5)


@pytest.mark.parametrize("B", ["Nb", "Al"])
def test_butler_derivatives_where_the_bisection_ends_without_a_root(B):
    import jax

    # at 40 K the surface is purer than the bisection can resolve; its fraction is a constant there
    f = lambda T, x: M.butler(T, x, "Ti", B)
    for x in (1e-6, 0.3, 0.7):
        dT, dx = 1e-3, 1e-2 * x
        diff = (f(40.0 + dT, x) - f(40.0 - dT, x)) / (2 * dT), (f(40.0, x + dx) - f(40.0, x - dx)) / (2 * dx)
        for mode in (jax.jacfwd, jax.grad):
            np.testing.assert_allclose(mode(f, (0, 1))(40.0, x), diff, rtol=1e-3)
    for x in (0.0, 1.0):
        for mode in (jax.jacfwd, jax.grad):
            assert np.isfinite(mode(f, (0, 1))(40.0, x)).all()


def test_ideal_lens_and_butler_reduce_to_the_pure_elements():
    for B in ("Al", "Nb", "Ta"):
        xl, xs = M.lens(jnp.asarray(M.ELEMENTS["Ti"][0]), "Ti", B)
        assert abs(float(xl)) < 1e-9 and abs(float(xs)) < 1e-9
        xl, xs = M.lens(jnp.asarray(M.ELEMENTS[B][0]), "Ti", B)
        assert float(xl) == pytest.approx(1.0, abs=1e-9) and float(xs) == pytest.approx(1.0, abs=1e-9)
        for x, e in ((0.0, "Ti"), (1.0, B)):
            assert float(M.butler(2500.0, x, "Ti", B)) == pytest.approx(M.ELEMENTS[e][4] + M.ELEMENTS[e][5] * (2500.0 - M.ELEMENTS[e][0]), abs=1e-6)


def couple(n=32, axis=2, D=1e-6, t_end=1.0):
    """Diffusion couple without flow, Ti-Ta liquid held at 3400 K (above both liquidi): c = 1 for x > 0, 0 below, in
    -L < x < L with no-flux walls; exact: the period-4L even extension, c = sum_m [erf((x - 4mL)/w) - erf((x - 4mL - 2L)/w)]/2,
    w = 2 sqrt(D t). axis 2 (vertical) runs through the implicit solve, axis 0 through the explicit flux. Largest error."""
    R = H = 8e-3
    pool = P.Pool(R, H, P.electrodes(H, n=1), lambda t: jnp.zeros(1), n=int(n), margin=0.5, flow=False, frozen=True, film=None, D=D, alloy=("Ti", "Ta"))
    x, L = (pool.g["Z"] - H / 2, H / 2) if axis == 2 else (pool.g["X"], 0.5 * R)
    s = pool.init(3400.0)
    s["c"] = jnp.asarray((x > 0) * 1.0)
    s["h"] = pool.enthalpy(3400.0 + 0 * s["c"], s["c"])
    s = pool.run(s, float(t_end))
    w = 2 * np.sqrt(D * t_end)
    exact = sum(0.5 * (erf((x - 4 * m * L) / w) - erf((x - 4 * m * L - 2 * L) / w)) for m in range(-3, 4))
    return float(np.abs(np.asarray(s["c"]) - exact).max())


@pytest.mark.parametrize("axis", [2, 0])
def test_diffusion_couple_follows_erfc(axis):
    assert couple(16, axis) < 0.02


def test_march_skips_rounding_remainders_and_honours_the_step_scale():
    # regression: a one-ulp remainder of t at a stage end (3.6e-15 s at t = 30 s) was taken as a step, and the incremental
    # pressure (~ 1/dt) poisoned the next stage; a retry must really change the step (the scale is a traced argument)
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=8, top=2.0)
    s = dict(pool.init(2300.0), t=jnp.asarray(np.nextafter(30.0, 0.0)))
    out = pool.march(s, 3, 30.0)
    assert float(out["t"]) == float(s["t"]) and float(jnp.abs(out["p"]).max()) == 0.0
    s = pool.init(2300.0)
    dt = pool.timestep(s)
    assert float(pool.march(s, 1, 1.0, 0.5)["t"]) == pytest.approx(0.5 * dt, rel=1e-12)
    assert float(pool.march(s, 1, 1.0, 1.0)["t"]) == pytest.approx(dt, rel=1e-12)


def test_wale_vanishes_in_pure_shear_and_matches_a_closed_form_in_plane_strain_plus_rotation():
    # Nicoud & Ducros (1999): the WALE operator is zero for pure shear (u = a z). For u = (a x - w y, w x - a y, 0),
    # G^2 = (a^2 - w^2) diag(1, 1, 0), so Sd = (a^2 - w^2) diag(1/3, 1/3, -2/3), Sd:Sd = (2/3)(a^2 - w^2)^2, S:S = 2 a^2.
    n, d = 6, 1e-3
    x = (np.arange(n) - n / 2 + 0.5) * d
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    nut = P.wale(jnp.asarray(np.stack([3.0 * Z, 0 * Z, 0 * Z])), (d, d, np.full(n, d)), jnp.asarray(x))
    assert float(jnp.abs(nut).max()) < 1e-20
    a, w = 2.0, 1.0
    nut = P.wale(jnp.asarray(np.stack([a * X - w * Y, w * X - a * Y, 0 * Z])), (d, d, np.full(n, d)), jnp.asarray(x))
    DD, SS = (2 / 3) * (a**2 - w**2) ** 2, 2 * a**2
    assert np.allclose(nut, (P.WALE_C * d) ** 2 * DD**1.5 / (SS**2.5 + DD**1.25), rtol=1e-10)


def test_eddy_conductivity_follows_kays_pr_t_and_vanishes_without_eddies():
    nu, Pr = 1e-6, 0.11
    for r in (0.5, 10.0, 1e4):  # Pr_t = 0.85 + 0.7/Pe_t; -> 0.85 at large Pe_t
        nut = r * nu
        assert P.eddy_conductivity(nut, nu, Pr, 1.0) == pytest.approx(nut / (0.85 + 0.7 / (Pr * r)), rel=1e-12)
    assert P.eddy_conductivity(0.0, nu, Pr, 1.0) == 0.0


def test_side_heated_slab_reaches_the_linear_conduction_profile():
    """Walls at x = -L, +L held at 300 and 500 K, adiabatic top and base, constant k: steady T is linear in x.
    The half-cell wall distance makes the discrete steady state exactly linear."""
    k, L = 30.0, 1e-3
    pool = P.Pool(2 * L, 1e-3, P.electrodes(1e-3, n=1), ZERO(1), n=8, ny=2, margin=0.5, flow=False, film=None, walls=(300.0, 500.0),
                  k_300=k, k_sol=k, emissivity=0.0, h_contact=1e-9)
    s = pool.run(pool.init(400.0), 1.0)  # 10 diffusion times L^2 / alpha
    x, Tx = pool.g["x"], np.asarray(pool.thermo(s["h"])[0]).mean((1, 2))
    assert np.abs(Tx - (400.0 + 100.0 * x / L)).max() < 0.05


def test_a_run_that_goes_invalid_halves_the_step_then_says_where():
    H = 0.012
    pool = P.Pool(0.0095, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=8, top=4.0)
    pool.dt_scale = 1e4  # far beyond the stable step
    with pytest.raises(FloatingPointError, match="pool state became invalid.*last good state"):
        pool.run(pool.init(), 1.0, chunk=20)
    assert pool.retries >= 3


@pytest.mark.parametrize("free_surface", [None, pytest.param(True, marks=(pytest.mark.slow, pytest.mark.floor))])
def test_reverse_derivatives_of_the_monitors_match_forward_ones(free_surface):
    """Solid cells are at rest and the tracer starts uniform (and the free surface flat): the square roots in the speed,
    the tracer spread and the surface slope have no derivative there, and one such term spoils every reverse derivative."""
    H = 12e-3
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=8, top=2.0, h_contact=1e4, free_surface=free_surface)
    s0 = pool.march(pool.init(2300.0), 20, 1.0)  # a molten button with some flow
    dt = float(pool.timestep(s0))
    base = {k: jnp.asarray(1.0) for k in ("h_contact", "arc_efficiency", "dgamma_dT", "current")}

    keys = ("u_max", "u_rms", "u_surface", "T_max", "T_surf_mean", "P_hearth", "P_rad", "H_total", "al_loss_kg_s", "c_sd", "cov") + (("slope",) if free_surface else ())

    def monitors(par):
        s = jax.lax.fori_loop(0, 5, lambda i, y: pool.euler(y, dt / 3), dict(s0, par=par))  # forward Euler: a third of the graph of ssprk3
        m = pool._diagnose({k: v for k, v in s.items() if k != "par"})
        return jnp.stack([m[k] for k in keys])
    forward = np.asarray(jax.jvp(monitors, (base,), ({k: jnp.asarray(float(k == "current")) for k in base},))[1])
    weight = 1.0 / np.maximum(np.abs(forward), 1e-30) * (forward != 0)  # one reverse pass: every monitor that moves counts once
    back = float(jax.grad(lambda par: jnp.sum(weight * monitors(par)))(base)["current"])
    assert np.isfinite(back) and abs(back - np.sum(np.sign(forward))) <= 1e-6, (back, forward)
    assert abs(forward[keys.index("u_max")]) > 1e-3 and abs(forward[keys.index("T_max")]) > 1e-2  # the comparison is not of zeros


@pytest.mark.slow
@pytest.mark.floor
def test_reverse_mode_through_advance_keeps_states_not_step_internals():
    pool = P.Pool(5e-3, 5e-3, P.electrodes(5e-3), lambda t: jnp.full(4, 115.0), n=8, h_contact=1e4)
    s0, steps = pool.init(), 1000
    par = lambda c: dict(s0, par=dict(current=c, arc_efficiency=1.0, h_contact=1.0, dgamma_dT=1.0))
    grad = lambda n, **kw: jax.jit(jax.grad(lambda c: pool.advance(par(c), 1e-4, n, **kw)["h"].sum())).lower(1.0).compile()
    state = sum(x.nbytes for x in jax.tree.leaves(s0))
    assert grad(steps).memory_analysis().temp_size_in_bytes < 3 * steps * state
    recomputed, stored = float(grad(20)(1.0)), float(grad(20, checkpoint=False)(1.0))
    assert np.isfinite(recomputed) and np.isfinite(stored) and recomputed != 0.0 and stored != 0.0
    assert recomputed == pytest.approx(stored, rel=1e-12)


def test_a_step_with_the_identity_keeps_every_leaf():
    s = dict(single=jnp.array([0.1, 3.0], jnp.float32), double=jnp.array([0.1, 3.0]), integer=jnp.array(3), number=2)
    out = P.ssprk3(lambda q, dt: q, s, 0.1)
    assert out["single"].dtype == jnp.float32 and out["double"].dtype == s["double"].dtype
    for k, x in s.items():
        np.testing.assert_allclose(out[k], x, rtol=1e-6 if k == "single" else 1e-15)
    assert P.ssprk3(lambda q, dt: jnp.array(3), jnp.array(3), 0.1) == 3.0  # an Euler step that returns an integer


def test_advance_reports_a_step_above_the_recommended_one():
    import warnings
    R, H = 5e-3, 5e-3
    pool = P.Pool(R, H, P.electrodes(H, r_tip=0.6 * R, foot=0.3 * R), lambda t: jnp.full(4, 115.0), n=8, h_contact=1e4)
    s, limit = pool.init(2300.0), pool.timestep(pool.init(2300.0))

    def plain(s, dt, n):
        for _ in range(n):
            s = P.ssprk3(pool.euler, s, dt)
        return s
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        one, r = pool.advance(s, limit, 1, ratio=True)  # equal to the limit: no warning
        assert float(r) == pytest.approx(1.0, abs=1e-14)
        none, r0 = pool.advance(s, limit, 0, ratio=True)
        assert float(r0) == 0.0 and all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(none), jax.tree.leaves(s)))
        jax.jit(lambda s: pool.advance(s, 3 * limit, 1))(s)  # compiled code cannot warn
    with pytest.warns(UserWarning, match="exceeds the solver's recommended step") as seen:
        pool.advance(s, 3 * limit, 1)
    assert len(seen) == 1 and seen[0].filename == __file__
    dt, n = 0.3 * limit, 13  # sampled before steps 1, 11 and 13
    end, r = pool.advance(s, dt, n, ratio=True)
    x, seen = s, []
    for i in range(n):
        seen += [dt / pool.timestep(x)] if i in (0, 10, 12) else []
        x = plain(x, dt, 1)
    assert float(r) == pytest.approx(max(seen), rel=1e-9)
    for a, b in zip(jax.tree.leaves(end), jax.tree.leaves(x)):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * float(jnp.max(jnp.abs(b))))
    with pytest.warns(UserWarning, match="at least one sampled limit of the step was invalid"):
        assert np.isnan(pool.advance(dict(s, h=s["h"] * jnp.nan), dt, 1, ratio=True)[1])


def _heat_and_ratio(flow):
    """A small button, its state at a relative current, a time step, and the heat content and step ratio after three steps."""
    R, H = 5e-3, 5e-3
    pool = P.Pool(R, H, P.electrodes(H, r_tip=0.6 * R, foot=0.3 * R), lambda t: jnp.full(4, 115.0), n=8, h_contact=1e4, flow=flow)
    s, dt = pool.init(2300.0), 0.3 * pool.timestep(pool.init(2300.0))
    par = lambda c: dict(s, par=dict(current=c, arc_efficiency=1.0, h_contact=1.0, dgamma_dT=1.0))
    return pool, par, dt, lambda c, keep=True: (lambda out: (out[0]["h"].sum(), out[1]))(pool.advance(par(c), dt, 3, keep, ratio=True))


def test_the_step_ratio_has_no_derivative_where_it_depends_on_the_current():
    """At twice the current the flow sets the step limit of the last step, and the ratio rises with the current."""
    heat = _heat_and_ratio(True)[-1]
    both = jax.jit(jax.jacrev(lambda c: (heat(c),) * 2, has_aux=True))
    (slope, zero), (_, r) = both(2.0)
    assert float(both(2.2)[1][1]) > 1.05 * float(r)
    assert np.isfinite(float(slope)) and float(slope) != 0.0 and float(zero) == 0.0


@pytest.mark.parametrize("keep", [True, False])
def test_the_step_ratio_leaves_values_and_slopes_alone(keep):
    pool, par, dt, run = _heat_and_ratio(False)  # the ratio is taken outside the steps: quicker without flow
    (value, _), slope = jax.jit(jax.value_and_grad(lambda c: run(c, keep), has_aux=True))(1.0)
    value0, slope0 = jax.jit(jax.value_and_grad(lambda c: pool.advance(par(c), dt, 3, keep)["h"].sum()))(1.0)
    assert float(value) == float(value0) and float(slope) == float(slope0) != 0.0


def test_the_step_ratio_works_in_batches_and_a_plain_gradient_warns():
    pool, par, dt, run = _heat_and_ratio(True)
    ratio = lambda c: run(c)[1]
    many = jax.jit(jax.vmap(ratio))(jnp.array([1.0, 2.0]))
    assert many.shape == (2,) and many[1] > many[0] and float(many[0]) == pytest.approx(float(jax.jit(ratio)(1.0)), rel=1e-9)
    pool, par, dt, _ = _heat_and_ratio(False)
    with pytest.warns(UserWarning, match="exceeds the solver's recommended step"):
        jax.grad(lambda c: pool.advance(par(c), 10 * dt, 1)["h"].sum())(1.0)


@pytest.mark.parametrize("alloy, T, warned", [(("Ti", "Nb"), (1800.0, 2400.0), True), (("Ti", "Nb"), (2400.0, 2400.0), False), (None, (1500.0, 2400.0), False)])
def test_an_alloy_run_with_a_front_warns_that_the_composition_near_it_is_not_reliable(capsys, alloy, T, warned):
    H = 4e-3
    pool = P.Pool(4e-3, H, P.electrodes(H, n=1), lambda t: jnp.zeros(1), n=6, flow=False, film=None, alloy=alloy)
    c = 0.3 * pool.metal if alloy else 0.0 * pool.metal
    s = pool.init(300.0)
    s = dict(s, c=c, h=pool.enthalpy(jnp.where(pool.g["Z"] < 0.5 * H, *T), c if alloy else None))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pool.advance(s, 1e-5, 1)
    assert any("melting or freezing front" in str(w.message) for w in seen) == warned
    for _ in range(2):
        s = pool.run(s, 1e-4)
    assert capsys.readouterr().out.count("melting or freezing front") == (1 if warned else 0)  # once per pool


def _hot_pool(alloy, amperes):
    H = 8e-3
    pool = P.Pool(8e-3, H, P.electrodes(H), lambda t: jnp.full(4, amperes), n=8, flow=False, film=1e-3, alloy=alloy, h_contact=1e3, h_liquid=3e4)
    c = 0.97 * pool.metal  # nearly pure niobium hardly evaporates, so a strong arc takes the face to the limit
    s = dict(pool.init(1900.0), c=c, h=pool.enthalpy(2900.0 + 400.0 * (pool.g["Z"] / H) ** 2, c if alloy else None))
    return pool, s


@pytest.mark.parametrize("alloy, amperes, limited", [(("Ti", "Nb"), 115.0, True), (("Ti", "Nb"), 30.0, False), (None, 115.0, False)])
@pytest.mark.parametrize("steps", [1, pytest.param(100, marks=pytest.mark.slow)])
def test_derivatives_hold_with_faces_at_the_temperature_limit(alloy, amperes, limited, steps):
    pool, s = _hot_pool(alloy, amperes)
    dt, dV = 0.4 * float(pool.timestep(s)), pool.d[0] * pool.d[1] * pool.d[2] * pool.metal

    @jax.jit
    def out(a):
        e = dict(s, par=dict(current=a, arc_efficiency=1.0, h_contact=1.0, conductivity=1.0))
        e = jax.lax.fori_loop(0, steps, lambda i, x: P.ssprk3(pool.euler, x, dt), e)
        return jnp.stack([(e["h"] * dV).sum() / dV.sum(), (pool.thermo(e["h"], e["c"])[0] * dV).sum() / dV.sum()])

    faces = int(pool.at_limit(s)[0])
    print("faces at the limit", faces)
    assert (faces > 0) == limited
    slope = (np.asarray(out(1 + 1e-4)) - np.asarray(out(1 - 1e-4))) / 2e-4
    np.testing.assert_allclose(jax.jacfwd(out)(1.0), slope, rtol=1e-5)
    np.testing.assert_allclose(jax.jacrev(out)(1.0), slope, rtol=1e-5)


def test_advance_warns_once_of_faces_at_the_temperature_limit():
    pool, s = _hot_pool(("Ti", "Nb"), 115.0)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for _ in range(2):
            pool.advance(s, 1e-4, 1)
    said = [str(w.message) for w in seen if "temperature limit" in str(w.message)]
    assert len(said) == 1 and "of the arc heat" in said[0], said


def test_a_face_just_below_the_temperature_limit_keeps_its_derivative():
    pool, s = _hot_pool(("Ti", "Nb"), 115.0)
    T, f = pool.thermo(s["h"], s["c"])
    k = pool.conductivity(T, f, s["U"])

    @jax.jit
    def hottest(a):
        par = dict(current=a, arc_efficiency=1.0, h_contact=1.0, conductivity=1.0)
        return jnp.max(jnp.where(pool.metal[..., -1] > 0, pool.surface(T, k, s["t"], par=par, c=s["c"])[0], 0.0))

    limit = M.T_BOIL + 500.0
    at = brentq(lambda a: float(hottest(a)) - (limit - 5.0), 0.05, 1.0, xtol=1e-12)  # 5 K below the limit
    slope = float(hottest(at + 1e-5) - hottest(at - 1e-5)) / 2e-5
    assert slope > 100.0
    for diff in (jax.jacfwd, jax.jacrev):
        assert float(diff(hottest)(at)) == pytest.approx(slope, rel=1e-6)
        assert float(hottest(1.0)) == limit and float(diff(hottest)(1.0)) == 0.0


@pytest.mark.parametrize("slope", [0.3, -0.5])
def test_a_limited_face_with_a_small_slope_leaves_the_reverse_gradient_finite(monkeypatch, slope):
    """The root is not used at the limit, so its derivative, nan for slopes of the balance up to 0.5, must not reach the result."""
    H = 8e-3
    pool = P.Pool(8e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=8, flow=False, film=None, emissivity=0.9, emissivity_liquid=0.05)
    v, top = pool.melting(None), pool.metal[..., -1] > 0
    limit = 0.5 * (v["T_sol"] + v["T_liq"])  # the loss falls with the temperature inside the melting range
    monkeypatch.setattr(P.M, "T_BOIL", limit - 500.0)
    falls = float(jax.grad(lambda x: pool.loss(jnp.full(top.shape, x))[4, 4])(limit))
    k = jnp.full(pool.metal.shape, 0.5 * float(pool.d[2][-1]) * falls / (slope - 1.0))
    assert float(1 + falls * 0.5 * pool.d[2][-1] / k[0, 0, -1]) == pytest.approx(slope)
    weight = top * jnp.arange(1.0, top.size + 1).reshape(top.shape)

    def out(a, t):
        par = dict(current=a, arc_efficiency=1.0, h_contact=1.0, conductivity=1.0)
        Ts, _, lost = pool.surface(limit - 60.0 + t + 0 * pool.metal, k, 0.0, par=par)
        return (weight * (Ts + 1e-6 * lost)).sum()

    par = dict(current=1.0, arc_efficiency=1.0, h_contact=1.0, conductivity=1.0)
    assert bool(jnp.all((pool.surface(limit - 60.0 + 0 * pool.metal, k, 0.0, par=par)[0] == limit) | ~top))
    reverse, forward = (np.asarray(d(out, (0, 1))(1.0, 0.0)) for d in (jax.jacrev, jax.jacfwd))
    slopes = [(out(1 + 1e-4, 0.0) - out(1 - 1e-4, 0.0)) / 2e-4, (out(1.0, 1e-2) - out(1.0, -1e-2)) / 2e-2]
    np.testing.assert_allclose(reverse, forward, rtol=1e-12)
    np.testing.assert_allclose(reverse, slopes, rtol=1e-6)


def _base_faces(n=4000, seed=1):
    """Random lowest cells and contacts, half of them with a seat resistance and a sixth without a melting range."""
    r = np.random.default_rng(seed)
    hs, Tsol = 10 ** r.uniform(2, 4.5, n), r.uniform(500, 3000, n)
    g = 2 * r.uniform(7, 400, n) / 10 ** r.uniform(-6, -2.7, n)
    return [jnp.asarray(x) for x in (r.uniform(301, 4500, n), g, hs, hs * 10 ** r.uniform(0, 2, n), np.where(r.random(n) < 0.5, 0.0, 10 ** r.uniform(-7, -3, n)),
                                     Tsol, r.choice([0.0, 1e-6, 0.1, 5.0, 50.0, 300.0], n))]


def test_the_base_face_balances_its_heat_and_follows_the_contact_law():
    T0, g, hs, hl, R, Tsol, D = x = _base_faces()
    f, T, q, _ = (np.asarray(y) for y in P.contact_face(*x, 300.0))
    part = (f > 0) & (f < 1)
    assert part.sum() > 100 and (part & (np.asarray(D) == 0)).sum() > 5 and (f == 0).sum() > 100 and (f == 1).sum() > 100
    scale = np.abs(q) + 1e3
    np.testing.assert_allclose((q - g * (T0 - T)) / scale, 0, atol=1e-8)
    np.testing.assert_allclose((q - (T - 300.0) / (1 / (hs + f * (hl - hs)) + R)) / scale, 0, atol=1e-8)
    np.testing.assert_allclose(T[part], np.asarray(Tsol + f * D)[part], rtol=1e-12)
    assert (T[f == 0] <= np.asarray(Tsol)[f == 0] + 1e-6).all() and (T[f == 1] >= np.asarray(Tsol + D)[f == 1] - 1e-6).all()


def test_derivatives_of_the_base_heat_flux():
    """In the temperature and conductance of the cell and in both contact values, away from the corners at solidus and liquidus."""
    x = _base_faces(2000, 2)
    state = lambda x: np.asarray(jnp.where((f := P.contact_face(*x, 300.0)[0]) <= 0, 0, jnp.where(f >= 1, 2, 1)))
    flux = jax.jit(lambda *x: P.contact_face(*x, 300.0)[2])
    for i in range(4):
        d = 1e-5 * x[i]
        hi, lo = [[y + s * d if j == i else y for j, y in enumerate(x)] for s in (1, -1)]
        same = (state(hi) == state(lo)) & (np.asarray(x[3]) > 1.01 * np.asarray(x[2]))
        want = np.asarray((flux(*hi) - flux(*lo)) / (2 * d))
        got = np.asarray(jax.vmap(jax.grad(flux, i))(*x))
        assert np.isfinite(got).all() and same.sum() > 1500
        size = np.abs(want) + np.abs(np.asarray(flux(*x) / x[i])) + 1e-3
        np.testing.assert_allclose((got / size)[same], (want / size)[same], atol=1e-5)
        if i == 0:
            np.testing.assert_allclose((np.asarray(P.contact_face(*x, 300.0)[3]) / size)[same], (want / size)[same], atol=1e-5)


@pytest.mark.parametrize("q, T, f, layer", [(8.159e6, 1885.2, 0.143, 0.0606e-3), (1.018e7, 1887.3, 0.187, 0.0440e-3)])
def test_the_solid_layer_at_rest_does_not_depend_on_the_cells(q, T, f, layer):
    """Column of Ti-6Al-4V at rest under heat flux q: temperature and melted share of the base face and the solid layer above it, on cells of
    1.3 to 0.02 mm. The cell temperatures follow from the integral of k over T."""
    H = 6e-3
    pool = P.Pool(5e-3, H, P.electrodes(H), lambda t: jnp.zeros(4), n=4, margin=0.5, film=None, flow=False, forces=(), h_contact=1e3, h_liquid=3e4)
    v = pool.v
    # exact face: (h_s + f (h_l - h_s)) (T_sol + f D - T_w) = q
    D, dh = v["T_liq"] - v["T_sol"], 2.9e4
    share = np.roots([D * dh, 1e3 * D + dh * (v["T_sol"] - v["T_water"]), 1e3 * (v["T_sol"] - v["T_water"]) - q]).max()
    face = v["T_sol"] + share * D
    np.testing.assert_allclose(share, f, atol=1e-3)
    np.testing.assert_allclose(face, T, atol=0.06)
    t = np.linspace(face, face + 4000, 400001)
    s = np.clip((t - v["T_sol"]) / (v["T_liq"] - v["T_sol"]), 0, 1)
    z = np.concatenate([[0], np.cumsum(0.5 * np.diff(t) * ((k := v["k_sol"] + s * (v["k_liq"] - v["k_sol"]))[1:] + k[:-1]))]) / q
    for n in (5, 9, 17, 33, 75, 300):
        dz = np.full(n, H / n)
        zc = np.cumsum(dz) - dz / 2
        pool.d, pool.df, pool.metal = (*pool.d[:2], jnp.asarray(dz)), (*pool.df[:2], jnp.asarray(np.diff(zc))), jnp.ones((1, 1, n))
        Tc = np.interp(zc, z, t)
        k0 = 0.5 * q * dz[0] / (Tc[0] - face)  # mean conductivity between face and first centre
        got = pool.hearth(jnp.asarray(Tc)[None, None], jnp.full((1, 1, n), k0))
        np.testing.assert_allclose(float(got[1][0, 0]), face, atol=1e-2)
        np.testing.assert_allclose(float(got[0][0, 0]), share, atol=1e-4)
        np.testing.assert_allclose(float(got[2][0, 0]), q, rtol=1e-5)
        np.testing.assert_allclose(float(pool.solid_layer(jnp.asarray(Tc)[None, None], got[1])[0, 0]), layer, atol=2e-6)


def test_the_solid_layer_is_the_height_when_solid_zero_when_liquid_and_only_given_with_h_liquid():
    H = 12e-3
    make = lambda **o: P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.zeros(4), n=8, flow=False, film=None, h_contact=1e3, **o)
    pool = make(h_liquid=3e4)
    solid = pool.diagnose(pool.init(1000.0))["skull_face"]
    assert abs(solid - float(pool.d[2].sum())) < 1e-9
    assert pool.diagnose(pool.init(4000.0))["skull_face"] == 0.0
    assert "skull_face" not in make().diagnose(pool.init(1000.0))


def test_a_liquid_contact_below_the_solid_one_is_refused():
    H = 12e-3
    with pytest.raises(ValueError, match="h_liquid"):
        P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.zeros(4), n=8, h_contact=1e3, h_liquid=5e2)
    assert np.isnan(np.asarray(P.contact_face(*map(jnp.asarray, (2000.0, 1e4, 1e3, 5e2, 0.0, 1878.0, 50.0, 300.0))))).all()


def test_run_speaks_of_the_temperature_limit_only_when_a_face_is_there(capsys):
    make = lambda amperes: P.Pool(4e-3, 4e-3, P.electrodes(4e-3, n=1), lambda t: jnp.full(1, amperes), n=8, flow=False, film=None)
    pool = make(0.0)  # an unmet balance in a pool far below the limit
    diagnose = pool.diagnose
    pool.diagnose = lambda state: dict(diagnose(state), surface_residual=0.01)
    pool.run(pool.init(2000.0), 1e-4)
    said = capsys.readouterr().out
    assert "surface balance not met" in said and "temperature limit" not in said and not pool.limit_said
    pool = make(2e4)
    s = pool.run(pool.init(2000.0), 3e-4, chunk=1)
    said = capsys.readouterr().out
    assert said.count("temperature limit") == 1 and " 0 of" not in said
    with warnings.catch_warnings(record=True) as seen:  # said once per pool: advance does not repeat it
        warnings.simplefilter("always")
        pool.advance(s, 1e-6, 1)
    assert not [w for w in seen if "temperature limit" in str(w.message)]
