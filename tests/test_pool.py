"""Verification of alloybot.pool against closed-form answers."""
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from scipy.special import erf

from alloybot import metal as M
from alloybot import pool as P

ZERO = lambda n: (lambda t: jnp.zeros(n))


def test_segment_is_an_infinite_wire_in_the_limit():
    B = P.segment_B(np.array([[0.01, 0.0, 0.0]]), np.array([0, 0, -1e3]), np.array([0, 0, 1e3]))
    assert np.allclose(B, [[0, 2e-7 / 0.01, 0]], rtol=1e-6)


def ampere_error(n, radii=(2e-3, 4e-3, 6e-3)):
    """Largest relative difference between B_theta at mid-height and mu0 I_enclosed/(2 pi r), single axial arc."""
    g = P.grid(8e-3, 8e-3, n)
    J, B = P.em_basis(g, P.electrodes(8e-3, n=1), 2e-3, 6e5)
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


def test_thermocapillary_return_flow_matches_birikh():
    n = 48
    pool = P.Pool(6.0, 1.0, P.electrodes(1.0, n=1), ZERO(1), n=n, margin=0.5, frozen=True, T_sol=-11.0, T_liq=-10.0, rho=1.0, mu=1.0,
                  beta=0.0, dgamma_dT=-1.0, k_300=1e-3, k_sol=1e-3, k_liq=1e-3, cp_sol=1.0, cp_liq=1.0, latent=1.0, emissivity=0.0)
    s = pool.init()
    s["h"] = pool.enthalpy(jnp.asarray(pool.g["X"]))
    s = pool.run(s, 3.0)
    z, u = pool.g["z"], np.asarray(s["U"][0, n // 2 - 1 : n // 2 + 1, n // 2 - 1 : n // 2 + 1].mean((0, 1)))
    assert np.abs(u - (-(3 * z**2 - 2 * z) / 4)).max() < 0.012


@pytest.mark.parametrize("top", [1.0, 4.0])
def test_enthalpy_change_equals_net_heat_input(top):
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=16, flow=False, top=top)
    s, log = pool.init(), []
    log.append(pool.diagnose(s))
    s = pool.run(s, 0.5, chunk=20, log=log)
    t, net = np.array([d["t"] for d in log]), np.array([d["P_arc"] - d["P_rad"] - d["P_hearth"] - d["P_side"] for d in log])
    assert log[-1]["H_total"] - log[0]["H_total"] == pytest.approx(np.trapezoid(net, t), rel=5e-3)


def test_graded_grid_stays_divergence_free_with_flow():
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 115.0), n=16, top=4.0)
    d = pool.diagnose(pool.run(pool.init(2300.0), 0.2))
    assert d["u_max"] > 0.01 and d["div"] < 1e-9 * d["u_max"] / float(pool.d[2][-1])
