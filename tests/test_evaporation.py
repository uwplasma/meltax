"""The evaporation law of meltax.metal against closed forms and Knight (1979)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meltax import metal as M
from meltax import pool as P  # noqa: F401  (enables float64)

P1 = 101325.0


def hkl(T, name):
    A, B, mm, act = M.VAPOUR[name]
    return act * P1 * 10.0 ** (A + B / T) * np.sqrt(mm / (2 * np.pi * M.R_GAS * T))


def test_vacuum_limit_is_hertz_knudsen_langmuir_and_knight_sonic_fraction():
    for T in (2200.0, 3000.0, 4000.0):
        J = M.evaporation(T)[0]
        for e in J:
            assert float(J[e]) == pytest.approx(hkl(T, e), rel=1e-13)
        # no transport resistance: the Knudsen layer chokes and 0.816 of the Langmuir flux escapes
        Jk = M.evaporation(T, 1e-300)[0]
        assert sum(float(Jk[e]) for e in Jk) / sum(hkl(T, e) for e in Jk) == pytest.approx(0.8157, abs=2e-4)


def test_knight_jump_conditions_at_given_mach_numbers():
    # monatomic gas at M = 1: T/T_s = 0.669, rho/rho_s = 0.308, p/p_s = 0.206 (Knight 1979 Table 1; Anisimov 1968),
    # net flux 0.816 of Langmuir (18 % recondenses), recoil p (1 + gamma) = 0.55 p_s (Anisimov: 0.54-0.56)
    t, r, F = (float(v) for v in M.knight(1.0))
    assert (t, r / t, r, F) == pytest.approx((0.669, 0.308, 0.206, 0.816), abs=1e-3)
    assert r * (1 + M.GAMMA_V) == pytest.approx(0.550, abs=1e-3)
    # weak evaporation M -> 0: equilibrium, with the linear kinetic slope F/(1 - p/p_s) -> 1.67
    t, r, F = (float(v) for v in M.knight(1e-6))
    assert t == pytest.approx(1.0, abs=1e-5) and r == pytest.approx(1.0, abs=1e-5) and F / (1 - r) == pytest.approx(1.67, abs=0.01)
    Ms = jnp.linspace(0.0, 1.0, 101)
    _, r, F = M.knight(Ms)
    assert (np.diff(np.asarray(r)) < 0).all() and (np.diff(np.asarray(F)[:80]) > 0).all()
    assert float(F.max()) == pytest.approx(0.819, abs=1e-3)  # the net flux peaks just below M = 1


def test_recoil_limits():
    T = 3000.0
    ps = float(M.vapour_pressure(T))
    assert float(M.recoil(T, 0.0)) / ps == pytest.approx(0.5498, abs=1e-4)  # vacuum: strong-evaporation limit
    assert float(M.recoil(2200.0, 1e-3)) < 1e-6 * float(M.vapour_pressure(2200.0))  # below boiling: O(M^2), nil
    hot = float(M.recoil(4500.0, 1e-3))
    assert 0.0 < hot < 0.55 * float(M.vapour_pressure(4500.0))


def test_well_below_boiling_is_the_stefan_film_law():
    film, Tg, D0 = 1e-3, 3000.0, 1e-4
    g = D0 * (Tg / 1000.0) ** 1.75 / (M.R_GAS * Tg * film)
    for T in (2000.0, 2600.0, 3000.0):
        J = M.evaporation(T, film)[0]
        ps = float(M.vapour_pressure(T))
        phi = -np.log1p(-ps / P1) / (ps / P1)
        for e, (A, B, mm, act) in M.VAPOUR.items():
            film_law = g * mm * act * P1 * 10.0 ** (A + B / T) * phi
            assert float(J[e]) == pytest.approx(film_law, rel=2e-3)  # less the kinetic resistance in series, ~0.1 %
    # a Sherwood number Sh over length L is the film L/Sh
    assert float(M.evaporation(2500.0, sherwood=(4.0, 4e-3))[1]) == pytest.approx(float(M.evaporation(2500.0, 1e-3)[1]), rel=1e-12)


def test_flux_and_its_derivative_are_continuous_and_increasing_through_boiling():
    q = lambda T: M.evaporation(T, 1e-3)[1]
    T = jnp.linspace(M.T_BOIL - 100.0, M.T_BOIL + 300.0, 401)
    v, d = jax.vmap(q)(T), jax.vmap(jax.grad(q))(T)
    h = 1e-3
    fd = (jax.vmap(q)(T + h) - jax.vmap(q)(T - h)) / (2 * h)
    assert np.allclose(np.asarray(d), np.asarray(fd), rtol=1e-5)
    assert (np.diff(np.asarray(v)) > 0).all() and (np.asarray(d) > 0).all()
    # steep (the film saturates within a few K above boiling) but continuous: no jump on a 0.01 K grid
    Tf = jnp.linspace(M.T_BOIL - 2.0, M.T_BOIL + 8.0, 1001)
    df = np.asarray(jax.vmap(jax.grad(q))(Tf))
    assert np.abs(np.diff(df)).max() < 0.01 * df.max()
    assert np.isfinite(np.asarray(jax.vmap(jax.grad(q))(jnp.linspace(300.0, 5000.0, 95)))).all()


def test_al_to_ti_ratio_of_ti64_between_the_film_and_kinetic_limits():
    # kinetic limit: (p_Al/p_Ti) sqrt(M_Al/M_Ti); film limit: (p_Al/p_Ti) (M_Al/M_Ti). Measured EB-melting ratios
    # (Semiatin et al. 2004, doi:10.1007/s11663-004-0025-5) are behind a paywall: not compared.
    for T in (2200.0, 2600.0, 3000.0):
        J = M.evaporation(T, 1e-3)[0]
        film = hkl(T, "Al") / hkl(T, "Ti") * np.sqrt(M.M_AL / M.VAPOUR["Ti"][2])
        assert float(J["Al"] / J["Ti"]) == pytest.approx(film, rel=1e-3)
        assert float(M.evaporation(T)[0]["Al"] / M.evaporation(T)[0]["Ti"]) == pytest.approx(hkl(T, "Al") / hkl(T, "Ti"), rel=1e-12)


def test_evaporating_column_conserves_species_and_energy():
    H = 0.012
    pool = P.Pool(9.5e-3, H, P.electrodes(H), lambda t: jnp.full(4, 300.0), n=6, flow=False, frozen=True, alloy=("Ti", "Al"), film=1e-3)
    s = pool.init(2900.0)
    s["c"] = 0.06 + 0 * s["c"]
    s["h"] = pool.enthalpy(2900.0 + 0 * s["c"], s["c"])
    T, f = pool.thermo(s["h"], s["c"])
    k = pool.conductivity(T, f, s["U"])
    Ts, J = pool.evaporated(T, k, 0.0, c=s["c"])
    _, _, out = pool.surface(T, k, 0.0, c=s["c"])
    top = np.asarray(pool.metal[..., -1]) > 0
    # energy: what the face loses beyond radiation is the latent heat of the evaporated flux
    L = {e: np.log(10.0) * M.R_GAS * abs(M.VAPOUR[e][1]) / M.VAPOUR[e][2] for e in J}
    latent = sum(np.asarray(J[e]) * L[e] for e in J)
    rad = np.asarray(M.radiation(Ts, pool.v))
    assert np.abs(np.asarray(out) - rad - latent)[top].max() < 1e-6 * np.asarray(out)[top].max()
    # species: the Al removed from the top cells in one step equals dt (J_Al - c (J_Al + J_Ti)) per unit area
    dt = 1e-4
    c1 = pool.euler(s, dt)["c"]
    rho = pool.v["rho"]
    lost = np.asarray((s["c"] - c1)[..., -1] * rho * pool.d[2][-1] / dt)
    want = np.asarray(J["Al"] - s["c"][..., -1] * (J["Al"] + J["Ti"]))
    assert np.abs(lost - want)[top].max() < 1e-3 * np.abs(want)[top].max()


def test_cold_surface_flux_and_derivative_stay_finite_and_negligible():
    # the vapour pressure underflows to 0 on a cold surface (below about 55 K here, 160 K for the refractory table)
    heavy = {"W": (7.0, -50000.0, 183.84e-3, 1.0)}
    for T in (10.0, 30.0, 300.0):
        for film in (None, 1e-3):
            for species in (None, heavy):
                q, dq = jax.value_and_grad(lambda x: M.evaporation(x, film, species=species)[1])(jnp.asarray(T))
                assert np.isfinite(float(q)) and np.isfinite(float(dq)) and 0.0 <= float(q) < 1e-30
    T = jnp.linspace(1500.0, 3500.0, 21)
    J = M.evaporation(T, 1e-3)[0]
    for k in ("Al", "Ti"):  # a film only slows the vacuum flux
        assert (np.asarray(J[k]) > 0).all() and (np.asarray(J[k]) < hkl(np.asarray(T), k)).all()
