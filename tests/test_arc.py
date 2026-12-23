"""Operator checks of the arc model against closed forms, and a coarse end-to-end balance."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from solvax import flux_form_operator

from meltax.arc import MU0, P_ENDS, PHI_ENDS, Arc, _gradient_flux, _volume, attachment, diagnostics, fields, graded, magnetic_field, setup, solve, uniform, widths
from meltax.properties import load

jax.config.update("jax_enable_x64", True)


def test_properties_ideal_gas_limit_and_monotone_enthalpy():
    gas = load()
    pr = gas(jnp.array([300.0, 1000.0, 15000.0]))
    assert np.allclose(pr["rho"][:2], gas.pressure * 39.948e-3 / (8.314462618 * np.array([300.0, 1000.0])), rtol=1e-4)
    assert np.allclose(pr["cp"][:2], 2.5 * 8.314462618 / 39.948e-3, rtol=1e-4)  # monatomic gas
    assert np.all(np.diff(np.asarray(gas(jnp.linspace(300.0, 30000.0, 500))["h"])) > 0)


def test_ionisation_degree_matches_the_saha_equation_and_conductivity_the_spitzer_limit():
    gas, kb, h, me, e = load(), 1.380649e-23, 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19
    for T in (10000.0, 15000.0, 20000.0):
        pr = gas(jnp.asarray(T))
        alpha = gas.pressure * 39.948e-3 / (float(pr["rho"]) * 8.314462618 * T) - 1.0  # from the density: p = (1 + alpha) rho R T / M
        q_ion = 4.0 + 2.0 * np.exp(-1432.0 * 1.4388 / T)  # Ar+ ground doublet; Ar ground state has weight 1
        k_saha = 2 * q_ion * (2 * np.pi * me * kb * T / h**2) ** 1.5 * np.exp(-15.7596 * e / (kb * T))  # n_e n_i / n_a
        n = gas.pressure / (kb * T)  # all particles
        a = k_saha / n
        alpha_saha = np.sqrt(a / (1 + a))  # alpha^2 / (1 - alpha^2) = K / n
        assert alpha == pytest.approx(alpha_saha, rel=0.08)
    pr, T = gas(jnp.asarray(20000.0)), 20000.0  # nearly fully ionised: Spitzer and Harm, sigma = 1.53e-2 T^1.5 / ln(Lambda)
    ne = 0.5 * gas.pressure / (kb * T)
    debye = np.sqrt(8.8541878128e-12 * kb * T / (2 * ne * e**2))
    coulomb_log = np.log(12 * np.pi * ne * debye**3)
    assert float(pr["sigma"]) == pytest.approx(1.53e-2 * T**1.5 / coulomb_log, rel=0.25)


@pytest.mark.parametrize("ends", [PHI_ENDS, P_ENDS])
def test_face_fluxes_reproduce_the_solvax_operator(ends):
    n, rng = (6, 5, 4), np.random.default_rng(0)
    w = tuple(rng.uniform(0.05, 0.2, m) for m in n)  # a graded grid
    op = flux_form_operator(w, ends, 1.0, 0.0, 1.0).with_coefficients(conductivity=jnp.asarray(rng.uniform(1, 3, n)))
    x = jnp.asarray(rng.normal(size=n))
    div = sum(jnp.diff(f, axis=ax) / w[ax].reshape([-1 if i == ax else 1 for i in range(3)]) for ax, f in enumerate(_gradient_flux(op.conductances(), ends, x)))
    assert np.allclose(op.apply(x), -_volume(w) * div, atol=1e-12)


def test_anode_collects_the_injected_current_and_joule_power_is_current_times_voltage():
    xy = graded(-0.012, 0.012, 5e-4, -2e-3, 2e-3, 2e-3)
    cfg = Arc(edges=(xy, xy, graded(0.0, 0.018, 5e-4, 8e-3, 11e-3, 1.5e-3)))
    geo, w = setup(cfg), widths(cfg)
    em = fields(cfg, geo, geo["T0"], jnp.zeros(cfg.shape))
    assert float(jnp.sum(em["Jf"][2][:, :, 0] * np.outer(w[0], w[1]))) == pytest.approx(200.0, rel=1e-5)
    volts = float(em["volts"])  # current-weighted cathode potential
    assert float(jnp.sum(em["joule"] * _volume(w))) == pytest.approx(200.0 * volts, rel=1e-5)


@pytest.mark.parametrize("n", [20, 21, 24])
def test_field_of_a_centred_current_keeps_the_mirror_symmetry_of_the_grid(n):
    """B_y of a centred column is odd in x and even in y on any number of cells, whether or not it is a multiple of the
    block that gathers the current for the boundary values of the vector potential."""
    cfg = Arc(edges=uniform((n, n, 12), (0.02, 0.02, 0.012)), currents=(0.0,))
    geo = setup(cfg)
    X, Y = np.meshgrid(geo["x"], geo["y"], indexing="ij")
    J = jnp.zeros((3,) + cfg.shape).at[2].set(jnp.asarray(np.where(np.hypot(X, Y) < 3e-3, 1e7, 0.0))[:, :, None])
    by = np.asarray(magnetic_field(cfg, geo, J))[1]
    assert np.abs(by + by[::-1]).max() < 1e-9 * np.abs(by).max() and np.abs(by - by[:, ::-1]).max() < 1e-9 * np.abs(by).max()
    # and gathering the current in blocks costs under 1 % of the field at mid-height, the column lying in the middle block
    from meltax.arc import _boundary_kernel
    exact = np.asarray(magnetic_field(cfg, dict(geo, boundary=_boundary_kernel(cfg, geo["x"], geo["y"], geo["z"], block=1)), J))[1]
    assert np.abs(by - exact)[:, :, 6].max() < 0.01 * np.abs(exact).max()


def test_field_of_a_uniform_current_column_matches_ampere():
    # A column of radius a and uniform J_z from the anode to the top, without rods: B_theta = mu0 I r / (2 pi a^2) inside.
    xy = graded(-0.012, 0.012, 2.5e-4, -4e-3, 4e-3, 1e-3)
    cfg = Arc(edges=(xy, xy, uniform((1, 1, 96), (1, 1, 0.096))[2]), currents=(0.0,))
    geo, w = setup(cfg), widths(cfg)
    X, Y = np.meshgrid(geo["x"], geo["y"], indexing="ij")
    r, a, current = np.hypot(X, Y), 3e-3, 200.0
    jz = np.where(r < a, 1.0, 0.0)
    jz *= current / np.sum(jz * np.outer(w[0], w[1]))
    J = jnp.zeros((3,) + cfg.shape).at[2].set(jnp.asarray(jz)[:, :, None])
    B = np.asarray(magnetic_field(cfg, geo, J))[:, :, :, 4]  # near the anode: far from the truncated top
    b_theta = (-B[0] * Y + B[1] * X) / r
    inside, outside = (r > 1e-3) & (r < 2.5e-3), (r > 3.5e-3) & (r < 6e-3)
    assert np.max(np.abs(b_theta[inside] / (MU0 * current * r[inside] / (2 * np.pi * a**2)) - 1)) < 0.05
    assert np.max(np.abs(b_theta[outside] / (MU0 * current / (2 * np.pi * r[outside])) - 1)) < 0.05
    # Outer boundary cells must also match Ampere's law (verifies Biot-Savart Dirichlet face stencil in curl A, not A = 0):
    iy = cfg.shape[1] // 2
    assert float(B[1, -1, iy]) == pytest.approx(MU0 * current / (2 * np.pi * geo["x"][-1]), rel=0.03)
    assert float(-B[1, 0, iy]) == pytest.approx(MU0 * current / (2 * np.pi * abs(geo["x"][0])), rel=0.03)


def test_cone_apex_has_no_open_axis_pinhole_and_unsteady_step_conserves_mass():
    from meltax.arc import initial, step
    xy = graded(-0.012, 0.012, 2.5e-4, -3e-3, 3e-3, 1e-3)
    cfg = Arc(edges=(xy, xy, graded(0.0, 0.013, 2.5e-4, 8e-3, 11e-3, 1e-3)), local_time=False)
    geo, w = setup(cfg), widths(cfg)
    ix, iy = int(np.argmin(np.abs(geo["x"]))), int(np.argmin(np.abs(geo["y"])))
    above_tip = np.where(geo["z"] > 0.010)[0]
    assert np.all(np.asarray(geo["gasmask"])[ix, iy, above_tip] == 0.0)  # solid cone seals the rod axis right from the tip
    s0 = initial(geo)
    em = fields(cfg, geo, s0.T, s0.phi)
    s1, mon = step(cfg, geo, s0, em)
    vol, g, gas = _volume(w), geo["gasmask"], geo["gas"]
    dM_dt = float(jnp.sum(g * (gas(s1.T)["rho"] - gas(s0.T)["rho"]) * vol) / mon["dt"])
    outflow = float(jnp.sum((s1.F[0][-1] - s1.F[0][0]) * np.outer(w[1], w[2]))
                    + jnp.sum((s1.F[1][:, -1] - s1.F[1][:, 0]) * np.outer(w[0], w[2]))
                    + jnp.sum(s1.F[2][:, :, -1] * np.outer(w[0], w[1])))
    assert abs(dM_dt) > 1e-4 and dM_dt + outflow == pytest.approx(0.0, abs=1e-6 * abs(dM_dt))
    # the continuity residual the solver reports closes to the pressure-solver tolerance, and T marched on the same step
    assert float(mon["mass"]) < 1e-6 * float(mon["drho_dt"]) and float(mon["dt_ratio"]) <= 1.0 and float(mon["dtT_ratio"]) == pytest.approx(1.0)


def test_projection_balances_a_bennett_pinch_in_a_hot_column():
    # A static column with J_z = j0 exp(-r^2 / a^2), hot inside (density ratio ~40): the pressure the projection builds
    # from rest must be the Bennett pinch p(0) - p_inf = ln(2) mu0 j0^2 a^2 / 4 (closed form of int J_z B_theta dr) and
    # the cell velocities must stay a small fraction of the unbalanced acceleration dt f / rho.
    from meltax.arc import State, step
    xy = graded(-0.012, 0.012, 1.0e-4, -3e-3, 3e-3, 5e-4)
    cfg = Arc(edges=(xy, xy, uniform((1, 1, 48), (1, 1, 0.024))[2]), tips=((0.0, 0.0, 1.0),), currents=(0.0,), t_anode=1000.0, gravity=0.0)
    geo, n = setup(cfg), cfg.shape
    X, Y = np.meshgrid(geo["x"], geo["y"], indexing="ij")
    r2, a, j0 = X**2 + Y**2, 1e-3, 6e7
    b_over_r = MU0 * j0 * a**2 * (1 - np.exp(-r2 / a**2)) / (2 * np.maximum(r2, 1e-30))  # B_theta / r
    f = -j0 * np.exp(-r2 / a**2) * b_over_r  # J x B = -J_z B_theta r_hat, divided by r
    force = jnp.stack([jnp.asarray(f * X)[..., None] * jnp.ones(n), jnp.asarray(f * Y)[..., None] * jnp.ones(n), jnp.zeros(n)])
    T = jnp.asarray(1000.0 + 14000.0 * np.exp(-r2 / (1.5 * a) ** 2))[..., None] * jnp.ones(n)
    zeros = jnp.zeros(n)
    em = dict(force=force, J=jnp.zeros((3,) + n), Jf=tuple(jnp.zeros(n[:k] + (n[k] + 1,) + n[k + 1:]) for k in range(3)), joule=zeros,
              sigma=jnp.ones(n), phi=zeros, pcg=0, volts_axis=0.0, volts=0.0)
    s, mon = step(cfg, geo, State(T, jnp.zeros((3,) + n), em["Jf"], zeros, zeros), em)
    k = 2  # near the anode, far from the open top
    p_axis = float(s.p[np.argmin(np.abs(geo["x"])), np.argmin(np.abs(geo["y"])), k])
    assert p_axis == pytest.approx(np.log(2) * MU0 * j0**2 * a**2 / 4, rel=0.02)
    unbalanced = float(mon["dt"]) * np.max(np.abs(np.asarray(force[:, :, :, k]) / np.asarray(load()(T[:, :, k])["rho"])))
    assert float(jnp.max(jnp.abs(s.u[:, :, :, : n[2] // 2]))) < 0.02 * unbalanced


@pytest.mark.parametrize("fine", [1.25e-4, 0.9e-4])
def test_field_of_the_tip_plane_arc_is_the_enclosed_current_field_and_its_pinch_the_closed_form(fine):
    # One vertical 200 A arc, uniformly hot gas, Hsu's tip-plane current: B_phi = mu0 I_enc / (2 pi r) at mid-gap, and
    # on the plane just under the tip the axis pinch int j_z B dr approaches (ln 2 - 1/2) mu0 I j_max / (2 pi).
    xy = graded(-0.015, 0.015, fine, -3e-3, 3e-3, 1e-3)
    cfg = Arc(edges=(xy, xy, graded(0.0, 0.013, fine, 8e-3, 10.5e-3, 1e-3)), cathode="plane")
    geo, w = setup(cfg), widths(cfg)
    em = fields(cfg, geo, jnp.full(cfg.shape, 15000.0), jnp.zeros(cfg.shape))
    X, Y = np.meshgrid(geo["x"], geo["y"], indexing="ij")
    r, area = np.hypot(X, Y), np.outer(w[0], w[1])
    B, J = np.asarray(em["B"]), np.asarray(em["J"])
    iz = int(np.argmin(np.abs(geo["z"] - 0.005)))
    b_phi = (-B[0, :, :, iz] * Y + B[1, :, :, iz] * X) / r
    jz = J[2, :, :, iz]
    order = np.argsort(r.ravel())
    radii, cumulative = r.ravel()[order], np.cumsum((jz * area).ravel()[order])
    for ri in (1.5e-3, 2e-3, 3e-3, 5e-3, 8e-3, 12e-3):  # azimuthal mean on a ring against the enclosed current
        ring = np.abs(r - ri) < 0.6 * fine + 1e-4
        assert np.mean(b_phi[ring]) == pytest.approx(MU0 * np.interp(ri, radii, cumulative) / (2 * np.pi * ri), rel=0.03)
    iz = int(np.argmax(geo["z"][geo["z"] < 0.010]))  # the sink layer just under the tip plane, and the cell above it
    iy, ix0 = int(np.argmin(np.abs(geo["y"]))), int(np.argmin(np.abs(geo["x"])))
    xs = geo["x"][ix0:]
    bt = sum((-B[0, ix0:, iy, k] * geo["y"][iy] + B[1, ix0:, iy, k] * xs) / np.hypot(xs, geo["y"][iy]) for k in (iz, iz + 1)) / 2
    jprof = cfg.j_max * np.exp(-1920.88 * np.hypot(xs, geo["y"][iy])) * (xs < 3e-3)
    pinch = np.trapezoid(jprof * bt, xs)
    assert pinch == pytest.approx((np.log(2) - 0.5) * MU0 * 200.0 * cfg.j_max / (2 * np.pi), rel=0.10)


@pytest.mark.slow
def test_coarse_arc_reaches_a_steady_state_whose_energy_balance_closes():
    cfg = Arc(edges=uniform((24, 24, 18), (0.024, 0.024, 0.018)))
    state, geo, history, _ = solve(cfg, steps=400, chunk=50, tol=1e6, log=None)
    _, s = diagnostics(cfg, geo, state)
    assert history[-1]["change"] < 2.0  # kelvin per step
    assert s["current_anode"] == pytest.approx(200.0, rel=1e-4)
    assert abs(s["power_residual"]) < 0.02 * s["power_joule"]
    assert 8000.0 < s["t_max"] < 30000.0 and s["w_min"] < -20.0  # a hot column and a cathode jet toward the anode


def test_tip_plane_current_follows_hsu_and_nothing_flows_above_the_plane():
    xy = graded(-0.012, 0.012, 2.5e-4, -3e-3, 3e-3, 1e-3)
    cfg = Arc(edges=(xy, xy, graded(0.0, 0.013, 2.5e-4, 8e-3, 11e-3, 1e-3)), cathode="plane")
    geo, w = setup(cfg), widths(cfg)
    amps = np.asarray(geo["sink"]) * _volume(w)
    X, Y, Z = np.meshgrid(geo["x"], geo["y"], geo["z"], indexing="ij")
    r, used = np.hypot(X, Y), amps > 0
    assert amps.sum() == pytest.approx(200.0, rel=1e-12)
    assert Z[used].max() < 0.010 and Z[used].min() > 0.010 - 4e-4 and r[used].max() < 3e-3  # one layer under the tip, inside the cutoff
    b = 1920.88  # root of I = 2 pi j_max (1 - (1 + b R) exp(-b R)) / b^2 for 200 A, 1.2e8 A/m^2, R = 3 mm
    assert 2 * np.pi * 1.2e8 * (1 - (1 + b * 3e-3) * np.exp(-b * 3e-3)) / b**2 == pytest.approx(200.0, rel=1e-4)
    inner = amps[used & (r < 1 / b)].sum() / 200.0  # share of the current inside r = 1/b
    assert inner == pytest.approx((1 - 2 * np.exp(-1)) / (1 - (1 + b * 3e-3) * np.exp(-b * 3e-3)), abs=0.03)
    em = fields(cfg, geo, jnp.full(cfg.shape, 12000.0), jnp.zeros(cfg.shape))  # hot everywhere: only the rule keeps the upper gas dead
    j = np.linalg.norm(np.asarray(em["J"]), axis=0)
    assert j[(Z > 0.0105) & (np.asarray(geo["gasmask"]) > 0)].max() < 1e-3 * j.max()
    # plane_face=1: the cell-centred J of a layer cell is the mean of the prescribed flux j_max exp(-b r) through its top
    # face and the computed flux through its bottom face
    cfg1 = Arc(edges=cfg.edges, cathode="plane", plane_face=1.0)
    geo1 = setup(cfg1)
    em1 = fields(cfg1, geo1, jnp.full(cfg.shape, 12000.0), jnp.zeros(cfg.shape))
    i, k = int(np.argmin(np.abs(geo["x"]))), int(np.argmax(np.where(used.any((0, 1)), np.arange(cfg.shape[2]), -1)))
    rc = np.hypot(geo["x"][i], geo["y"][i])
    top, bottom = 1.2e8 * np.exp(-b * rc), float(em1["Jf"][2][i, i, k])
    assert float(em1["J"][2][i, i, k]) == pytest.approx(0.5 * (top + bottom), rel=0.03)


def test_setup_rejects_a_plane_current_beyond_hsu_and_a_horizontal_rod_and_fills_round_a_short_anode_map(tmp_path):
    xy = graded(-0.012, 0.012, 1e-3, -3e-3, 3e-3, 2e-3)
    cfg = Arc(edges=(xy, xy, graded(0.0, 0.013, 1e-3, 8e-3, 11e-3, 2e-3)), cathode="plane")
    with pytest.raises(ValueError, match="positive z"):
        setup(replace(cfg, axes=((1.0, 0.0, 0.0),)))
    np.savez(tmp_path / "map.npz", x=np.linspace(-5e-3, 5e-3, 5), y=np.linspace(-5e-3, 5e-3, 5), T=np.full((5, 5), 3000.0))
    geo = setup(replace(cfg, anode_field=str(tmp_path / "map.npz"), t_anode=700.0))  # a map smaller than the grid: t_anode outside it
    r = np.hypot(*np.meshgrid(geo["x"], geo["y"], indexing="ij"))
    T = np.asarray(geo["anode_T"])[..., 0]
    assert np.allclose(T[r < 4e-3], 3000.0) and np.all(T[np.maximum(*np.abs(np.meshgrid(geo["x"], geo["y"], indexing="ij"))) > 5e-3] == 700.0)


@pytest.mark.parametrize("cathode", ["plane", "cone", "surface"])
def test_setup_rejects_a_current_beyond_the_hsu_rod_profile(cathode):
    xy = graded(-0.012, 0.012, 1e-3, -3e-3, 3e-3, 2e-3)
    cfg = Arc(edges=(xy, xy, graded(0.0, 0.013, 1e-3, 8e-3, 11e-3, 2e-3)), cathode=cathode)
    with pytest.raises(ValueError, match="Hsu"):
        setup(replace(cfg, currents=(np.pi * cfg.cutoff_radius**2 * cfg.j_max,)))


@pytest.mark.parametrize("fraction", [0.5, 0.99, 0.999])
def test_hsu_decay_carries_the_current(fraction):
    from scipy.special import gammainc
    from meltax.arc import hsu_decay
    rc, j_max = Arc().cutoff_radius, Arc().j_max
    I = fraction * np.pi * rc**2 * j_max
    x = hsu_decay(I, rc, j_max) * rc
    assert 2 * np.pi * j_max * rc**2 * gammainc(2, x) / x**2 == pytest.approx(I, rel=1e-10)
    with pytest.raises(ValueError, match="range of the Hsu profile"):
        hsu_decay(0.0, rc, j_max)


def test_thermionic_surface_splits_the_current_and_balances_its_energy():
    from meltax.arc import KB, QE, cathode_surface
    cfg = Arc(edges=uniform((24, 24, 18), (0.024, 0.024, 0.018)), cathode="thermionic")
    geo, w = setup(cfg), widths(cfg)
    solid = np.asarray(geo["gasmask"]) == 0
    for t_s in (3000.0, 4200.0):  # emission-limited, then not
        T = jnp.where(jnp.asarray(solid), t_s, 12000.0)
        em = fields(cfg, geo, T, jnp.zeros(cfg.shape))
        source, tot = cathode_surface(cfg, geo, T, em["Jf"])
        tot = {k: float(v) for k, v in tot.items()}
        assert tot["current"] == pytest.approx(200.0, rel=1e-4)  # all of it crosses the cathode surface
        assert tot["emission_cooling"] / cfg.cathode_work_function + tot["ions"] == pytest.approx(tot["current"], rel=1e-9)
        assert tot["ion_heating"] == pytest.approx(tot["ions"] * cfg.ionisation_potential, rel=1e-9)
        heat = float(jnp.sum(source * _volume(w) * solid))
        assert heat == pytest.approx(tot["ion_heating"] - tot["emission_cooling"] - tot["radiation"], rel=1e-9)
        assert float(jnp.sum(jnp.abs(source) * ~solid)) == 0.0  # nothing is taken from the gas
    j_r = cfg.richardson * 4200.0**2 * np.exp(-QE * cfg.cathode_work_function / (KB * 4200.0))
    assert tot["ions"] < 1.0 and j_r > 2e8  # at 4200 K the surface can emit the whole current
    # emission_cooling replaces the work function in the loss only (Tanaka et al. 2002, Eq. 10): same split, same ion heating
    cool = replace(cfg, emission_cooling=4.52)
    T = jnp.where(jnp.asarray(solid), 2400.0, 12000.0)
    em = fields(cfg, geo, T, jnp.zeros(cfg.shape))
    (source, tot), (_, old) = cathode_surface(cool, geo, T, em["Jf"]), cathode_surface(cfg, geo, T, em["Jf"])
    assert float(tot["emission_cooling"]) == pytest.approx(4.52 * float(tot["current"] - tot["ions"]), rel=1e-12)
    assert float(tot["emission_cooling"]) == pytest.approx(4.52 / cfg.cathode_work_function * float(old["emission_cooling"]), rel=1e-12)
    assert float(tot["ion_heating"]) == float(old["ion_heating"]) and float(tot["ions"]) > 1.0
    assert float(jnp.sum(source * _volume(w) * solid)) == pytest.approx(float(tot["ion_heating"] - tot["emission_cooling"] - tot["radiation"]), rel=1e-9)


def test_the_potential_solve_across_a_steep_edge_takes_few_iterations_and_stays_accurate():
    cfg = Arc(edges=uniform((32, 32, 24), (0.016, 0.016, 0.012)), cathode="thermionic", tip_radius=1e-3)
    geo = setup(cfg)
    gas, (x, y) = jnp.asarray(geo["gasmask"]) > 0, (0.5 * (np.asarray(e)[1:] + np.asarray(e)[:-1]) for e in cfg.edges[:2])
    T = jnp.where(gas, 300.0 + 17000.0 * jnp.exp(-(x[:, None, None] ** 2 + y[None, :, None] ** 2) / 1.5e-3**2), 3000.0)  # a hot column in cold gas
    em, tight = (fields(c, geo, T, jnp.zeros(cfg.shape)) for c in (cfg, replace(cfg, rtol=1e-12)))
    b = -_volume(widths(cfg)) * geo["sink"]
    left = b - geo["op_phi"].with_coefficients(conductivity=em["sigma"]).apply(em["phi"])
    assert int(em["pcg"]) <= 42  # about 38; 45 or more with the exponent -1/2
    assert jnp.linalg.norm(left) <= cfg.rtol / 3 * jnp.linalg.norm(b)
    for key, bound in (("phi", 1e-7), ("J", 1e-8)):
        assert jnp.max(jnp.abs(em[key] - tight[key]) * gas) <= bound * jnp.max(jnp.abs(tight[key]) * gas), key


def test_attachment_height_is_the_current_weighted_height_of_the_cathode_surface():
    from meltax.arc import attachment
    cfg = Arc(edges=uniform((24, 24, 18), (0.024, 0.024, 0.018)), cathode="thermionic", tip_radius=1e-3)
    geo = setup(cfg)
    gas, z, tip = jnp.asarray(geo["gasmask"]) > 0, jnp.asarray(geo["z"])[None, None, :], cfg.tips[0][2]
    where = {}
    for name, conducting in dict(tip=z < tip + 0.5e-3, flank=z > tip + 2e-3).items():  # the gas conducts only there
        T = jnp.where(gas, jnp.where(conducting, 12000.0, 2000.0), 3000.0)
        where[name] = float(attachment(cfg, geo, fields(cfg, geo, T, jnp.zeros(cfg.shape))["Jf"])[0])
    assert 0.0 <= where["tip"] < 1e-3 and where["flank"] > 2e-3


def test_cold_emission_cools_the_gas_by_the_enthalpy_the_electrons_lack():
    from meltax.arc import KB, QE, energy_terms
    out = {}
    for cold in (0.0, 1.0):
        cfg = Arc(edges=uniform((24, 24, 18), (0.024, 0.024, 0.018)), cathode="thermionic", cold_emission=cold)
        geo, w = setup(cfg), widths(cfg)
        gas = jnp.asarray(geo["gasmask"]) > 0
        T = jnp.where(gas, 12000.0, 3000.0)
        em = fields(cfg, geo, T, jnp.zeros(cfg.shape))
        F = tuple(jnp.zeros(cfg.shape[:ax] + (cfg.shape[ax] + 1,) + cfg.shape[ax + 1:]) for ax in range(3))
        out[cold] = float(jnp.sum(energy_terms(cfg, geo, T, F, em, geo["gas"](T))["electron"] * _volume(w)))
    lacking = 2.5 * KB / QE * 200.0 * 9000.0  # W: 200 A of electrons emitted 9000 K below a uniform gas
    assert out[1.0] == pytest.approx(-lacking, rel=1e-3) and abs(out[0.0]) < 1e-3 * lacking


@pytest.mark.parametrize("cathode", ["cone", "surface"])
def test_cone_options_put_the_current_on_the_cone_faces_only(cathode):
    xy = graded(-0.012, 0.012, 2.5e-4, -3e-3, 3e-3, 1e-3)
    cfg = Arc(edges=(xy, xy, graded(0.0, 0.016, 2.5e-4, 8e-3, 13e-3, 1e-3)), cathode=cathode)
    geo, w = setup(cfg), widths(cfg)
    amps, solid = np.asarray(geo["sink"]) * _volume(w), np.asarray(geo["gasmask"]) == 0
    X, Y, Z = np.meshgrid(geo["x"], geo["y"], geo["z"], indexing="ij")
    used = amps > 0
    assert amps.sum() == pytest.approx(200.0, rel=1e-12) and not np.any(used & solid)
    touching = np.zeros_like(solid)
    for ax in range(3):
        touching |= np.roll(solid, 1, ax) | np.roll(solid, -1, ax)
    assert np.all(touching[used])  # every sink cell is a face neighbour of the cathode
    cone_top = 0.010 + cfg.rod_radius / np.tan(np.deg2rad(cfg.cone_half_angle))
    assert Z[used].max() < cone_top and Z[used].min() > 0.010 - 3e-4  # on the cone, not on the shaft
    r = np.hypot(X, Y)
    assert amps[used & (r < 3e-4)].mean() > 3 * amps[used & (r > 1e-3)].mean()  # density falls away from the tip


def test_electron_enthalpy_term_scales_with_its_multiplier_and_the_anode_profile_is_imposed():
    from meltax.arc import energy_terms
    xy = graded(-0.012, 0.012, 5e-4, -2e-3, 2e-3, 2e-3)
    edges = (xy, xy, graded(0.0, 0.013, 5e-4, 8e-3, 11e-3, 1.5e-3))
    terms = {}
    for m in (1.0, 0.0, -1.0):
        cfg = Arc(edges=edges, electron_enthalpy=m)
        geo = setup(cfg)
        T = geo["T0"]
        em = fields(cfg, geo, T, jnp.zeros(cfg.shape))
        F = tuple(jnp.zeros(cfg.shape[:ax] + (cfg.shape[ax] + 1,) + cfg.shape[ax + 1:]) for ax in range(3))
        terms[m] = np.asarray(energy_terms(cfg, geo, T, F, em, geo["gas"](T))["electron"])
    assert np.abs(terms[1.0]).max() > 0 and np.all(terms[0.0] == 0) and np.allclose(terms[-1.0], -terms[1.0])
    profile = ((0.0, 14000.0), (3e-3, 11000.0), (0.012, 1000.0), (1.0, 1000.0))
    geo = setup(Arc(edges=edges, anode_profile=profile))
    X, Y = np.meshgrid(geo["x"], geo["y"], indexing="ij")
    assert np.allclose(np.asarray(geo["anode_T"])[:, :, 0], np.interp(np.hypot(X, Y), *np.array(profile).T))
    assert np.all(np.asarray(setup(Arc(edges=edges))["anode_T"]) == 1000.0)


def test_anode_electron_enthalpy_goes_with_the_volume_term():
    """With electron_enthalpy = 0 the anode gets |j| phi_a (Lowke and Tanaka 2006) and the gas no electron term; with 1
    the anode also gets 2.5 k T / e |j|, and with the volume term that is the enthalpy the current sink releases (to
    the small share carried across the faces of the rod)."""
    from meltax.arc import KB, QE, anode_maps, energy_terms, initial
    from meltax.coupled import arc_maps
    flux = {}
    for m in (0.0, 1.0):
        cfg = Arc(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), electron_enthalpy=m)
        geo = setup(cfg)
        s = initial(geo)
        em, pr, w = fields(cfg, geo, s.T, s.phi), geo["gas"](s.T), widths(cfg)
        F = tuple(jnp.zeros(cfg.shape[:ax] + (cfg.shape[ax] + 1,) + cfg.shape[ax + 1:]) for ax in range(3))
        volume = float(np.sum(np.asarray(energy_terms(cfg, geo, s.T, F, em, pr)["electron"]) * _volume(w)))
        a = anode_maps(cfg, geo, s, em, pr)
        enthalpy = a["q_electron"] - np.abs(a["jz"]) * cfg.work_function
        assert np.allclose(enthalpy, m * np.abs(a["jz"]) * 2.5 * KB * a["T"] / QE, rtol=1e-12, atol=0.0)
        div = sum(np.diff(np.asarray(em["Jf"][ax]), axis=ax) / np.asarray(w[ax]).reshape([-1 if i == ax else 1 for i in range(3)]) for ax in range(3))
        sink = -m * 2.5 * KB / QE * float(np.sum(np.asarray(s.T * geo["gasmask"]) * div * _volume(w)))
        surface = float(np.sum(enthalpy * np.outer(w[0], w[1])))
        if m == 0.0:
            assert volume == 0.0 and surface == 0.0
        else:
            assert surface > 100.0 and volume + surface == pytest.approx(sink, rel=1e-2)
        flux[m] = np.asarray(arc_maps(cfg, geo, s)["q"]), a["q_electron"]
    coupled, alone = (flux[1.0][i] - flux[0.0][i] for i in (0, 1))  # the maps of the coupled model follow the same switch
    assert np.allclose(coupled, alone, rtol=1e-9, atol=1e-6 * alone.max())


@pytest.mark.parametrize("name", ["argon_lte_1atm", "argon_lte_1atm_evans_tankin", "argon_lte_1atm_menart", "argon_lte_1atm_hsu"])
def test_enthalpy_is_the_integral_of_the_specific_heat_including_ionisation(name):
    gas, T = load(name), np.linspace(300.0, 20000.0, 400)
    pr = gas(jnp.asarray(T))
    dhdt = np.gradient(np.asarray(pr["h"]), T)
    assert np.allclose(dhdt[5:-5], np.asarray(pr["cp"])[5:-5], rtol=0.01)
    h15 = float(gas(jnp.asarray(15000.0))["h"])  # ionisation energy carried: Saha estimate 31 MJ/kg plus excitation
    assert 30e6 < h15 < 38e6


def test_split_thrust_and_merged_ring_validity():
    from meltax.theory import MU0, jet_thrust, merged_ring_thrust, split_thrust_ratio
    a_c = lambda i: np.sqrt(i / (np.pi * 1.2e8))  # equivalent radius of the tip-plane current
    a = lambda i: 3.7e-3 * np.sqrt(i / 460.0)  # radiation-limited column, a proportional to sqrt(I)
    # four separate channels from jet_thrust itself, against the closed ratio and the manuscript's 0.20 at 35 deg
    four = 4 * jet_thrust(115.0, a_c(115.0), a(115.0)) * np.cos(np.deg2rad(35.0)) / jet_thrust(460.0, a_c(460.0), a(460.0))
    assert split_thrust_ratio([115.0] * 4, np.deg2rad(35.0)) == pytest.approx(four, rel=1e-12)
    assert round(float(four), 2) == 0.20 and split_thrust_ratio([460.0, 0, 0, 0], 0.0) == 1.0
    # merged-ring law: reduces to one channel; the appendix's brackets 0.23 (2.5 mm ring) and nan where R_r > a_m (6 mm)
    assert merged_ring_thrust(460.0, 1, 1e-3, 1e-3, 5e-3) == pytest.approx(jet_thrust(460.0, 1e-3, 5e-3), rel=1e-12)
    unit = MU0 * 460.0**2 / (4 * np.pi)
    assert float(merged_ring_thrust(460.0, 4, 2.5e-3, a_c(115.0), 3.7e-3)) / unit == pytest.approx(0.23, abs=0.01)
    assert np.isnan(merged_ring_thrust(460.0, 4, 6e-3, a_c(115.0), 3.7e-3))


@pytest.mark.slow
def test_coarse_furnace_march_keeps_the_minimum_principle_and_a_quiet_far_field():
    # Four tilted 115 A arcs at 0.8 mm. With the temperature on local pseudo-time and the flow on the global step, the
    # gas fell below every boundary temperature by update 375 and the cold far field accelerated until the run blew up
    # (Mach 1 at update 1340 at 0.4 mm); the time-accurate march keeps T >= 1000 K and Mach < 0.2 (Mach 0.18 at 0.4 mm).
    from pathlib import Path

    from meltax import config
    cfg = config.load(Path(__file__).parents[1] / "examples" / "alloybot" / "arc_4x115.toml", ["grid.fine=8e-4", "grid.coarse=1.6e-3"]).system
    assert not cfg.local_time
    _, _, history, stats = solve(cfg, steps=450, chunk=25, min_time=1.0, log=None)
    assert min(h["t_min"] for h in history) >= min(cfg.t_ambient, cfg.t_anode) - 1e-6
    assert max(h["mach"] for h in history) < 0.2 and stats["monitors"]["energy"]["rms"] < 1.0


def test_opening_faces_take_total_pressure_on_inflow_and_ambient_enthalpy_on_backflow():
    # The open-face condition: static pressure 0 where gas leaves, static -rho u_n^2 / 2 (total pressure 0) where it enters;
    # backflow carries the ambient enthalpy in; the projected step still closes the continuity budget.
    from meltax.arc import _advection, _opening, initial, step
    n = (6, 5, 4)
    shape = lambda ax: tuple(k + (a == ax) for a, k in enumerate(n))
    # x: in at x-lo (1.5), out at x-hi (1.0); y: in at y-lo (2.0); top: in (2.0). The (x-hi, y-lo) edge cells have outflow
    # through their x face and inflow through their y face: each face is judged on its own flux.
    Ff = (jnp.zeros(shape(0)).at[0].set(1.5).at[-1].set(1.0), jnp.zeros(shape(1)).at[:, 0].set(2.0), jnp.zeros(shape(2)).at[:, :, -1].set(-2.0))
    rho, g = jnp.full(n, 0.5), jnp.ones(n)
    pb = _opening(Ff, rho, g)
    assert np.allclose(pb[(0, 0)], -1.5**2) and np.allclose(pb[(0, -1)], 0.0) and np.allclose(pb[(2, -1)], -4.0)
    assert np.allclose(pb[(1, 0)], -4.0) and np.allclose(pb[(1, -1)], 0.0)
    assert float(pb[(0, -1)][0, 0]) == 0.0 and float(pb[(1, 0)][-1, 0]) == -4.0  # the edge cell: outflow face 0, inflow face -m^2/(2 rho)
    assert (2, 0) not in pb  # the anode is a wall
    w = tuple(np.full(k, 1e-3) for k in n)
    F = tuple(jnp.zeros(tuple(k + (a == ax) for a, k in enumerate(n))) for ax in range(3))
    F = (F[0].at[0].set(1.0).at[1:].set(1.0), F[1], F[2])  # uniform mass flux 1 kg/(m2 s) along x, entering at x-lo
    q = jnp.full(n, 5.0)
    adv = _advection(q, F, w, 2.0, order=1)  # ghost (incoming) enthalpy 2, interior 5
    assert float(adv[0, 2, 2]) == pytest.approx(1.0 * (5.0 - 2.0) / 1e-3) and float(adv[3, 2, 2]) == pytest.approx(0.0)
    xy = graded(-0.012, 0.012, 2.5e-4, -3e-3, 3e-3, 1e-3)
    cfg = Arc(edges=(xy, xy, graded(0.0, 0.013, 2.5e-4, 8e-3, 11e-3, 1e-3)), local_time=False)
    geo = setup(cfg)
    s0 = initial(geo)
    rho_top = geo["gas"](s0.T[:, :, -1])["rho"] * geo["gasmask"][:, :, -1]
    s0 = s0._replace(u=s0.u.at[2, :, :, -1].set(-20.0 * geo["gasmask"][:, :, -1]),  # entrainment through the top face
                     F=(s0.F[0], s0.F[1], s0.F[2].at[:, :, -1].set(-20.0 * rho_top)))
    em = fields(cfg, geo, s0.T, s0.phi)
    s1, mon = step(cfg, geo, s0, em)
    s_static, _ = step(Arc(edges=cfg.edges, local_time=False, opening=False), geo, s0, em)
    assert float(mon["mass"]) < 1e-5 * float(mon["drho_dt"])
    drop = float(jnp.mean((s1.p - s_static.p)[:, :, -1][np.asarray(geo["gasmask"][:, :, -1]) > 0]))
    assert drop < 0.0 and abs(drop) < 0.5 * float(geo["gas"](jnp.asarray(cfg.t_ambient))["rho"]) * 400.0


def test_restart_file_continues_a_run_exactly(tmp_path):
    from meltax.arc import load_restart, save_restart
    xy = graded(-0.012, 0.012, 1e-3, -3e-3, 3e-3, 2e-3)
    cfg = Arc(edges=(xy, xy, graded(0.0, 0.013, 1e-3, 8e-3, 11e-3, 2e-3)), em_every=2)  # pseudo-time: the coarse cold start is too violent time-accurately
    rule = dict(chunk=2, min_time=1.0, log=None, tol=0.0)
    s_full, _, h_full, _ = solve(cfg, steps=8, **rule)
    saved = {}
    solve(cfg, steps=4, checkpoint=lambda s, h, m: saved.update(s=s, h=list(h), m=list(m)), **rule)
    save_restart(tmp_path / "r.npz", saved["s"], saved["h"], saved["m"])
    s0, h0, m0 = load_restart(tmp_path / "r.npz")
    s_two, _, h_two, _ = solve(cfg, steps=8, state=s0, history=h0, samples=m0, **rule)
    assert len(h_two) == len(h_full) and h_two[-1]["t_max"] == h_full[-1]["t_max"]
    assert np.array_equal(np.asarray(s_two.T), np.asarray(s_full.T)) and np.array_equal(np.asarray(s_two.p), np.asarray(s_full.p))


@pytest.mark.parametrize("rod, emit_above, updates", [(2500.0, 0.0, 1), (2500.0, 0.0, 12), (3900.0, 0.0, 12), (3323.0, 3323.0, 12),
                                                      pytest.param(3250.0, 3323.0, 12, marks=pytest.mark.slow), pytest.param(3400.0, 3323.0, 12, marks=pytest.mark.slow)])
def test_sheath_faces_carry_the_current_and_split_their_power_between_the_rod_and_the_electrons(rod, emit_above, updates):
    from meltax.arc import KB, QE, _jump, _layer, _layer_heat, cathode_surface, energy_terms
    cfg = Arc(edges=uniform((24, 24, 18), (0.024, 0.024, 0.018)), cathode="thermionic", sheath=True, tip_radius=1e-3, cathode_work_function=2.6, richardson=5e4,
              emit_above=emit_above, bare=(4.2, 6.0e5))
    geo, w = setup(cfg), widths(cfg)
    gas, z = jnp.asarray(geo["gasmask"]) > 0, jnp.asarray(geo["z"])[None, None, :]
    T = jnp.where(gas, 12000.0, jnp.where(z < cfg.tips[0][2] + 2e-3, rod, 2000.0))
    phi, volts = jnp.zeros(cfg.shape), [0.0]
    for _ in range(updates):  # a Newton step each for the layer voltages, where the current rises with the voltage
        em = fields(cfg, geo, T, phi)
        phi = em["phi_next"]  # at most sheath_step from the potential linearised about
        volts.append(float(em["volts"]))
    phi = em["phi"]
    if updates > 1:
        assert abs(volts[-1] - volts[-2]) < 1e-5 * volts[-1] and float(em["layer_residual"]) < 1e-5
    else:  # after one update from a zero potential the faces are far from the law, and say so
        assert float(em["layer_residual"]) > 0.1 and float(attachment(cfg, geo, em["Jf"], em["layer"])[0]) > 5.0
        moved = float(attachment(cfg, geo, em["Jf"], _layer(cfg, geo, T, em["phi_next"]))[0])  # V, from zero, of the potential linearised about next
        assert 0.5 * cfg.sheath_step < moved <= cfg.sheath_step
    F = tuple(jnp.zeros(cfg.shape[:ax] + (cfg.shape[ax] + 1,) + cfg.shape[ax + 1:]) for ax in range(3))
    gaps = []
    flip = dict(em, Jf=tuple(-f for f in em["Jf"]), layer=[dict(la, u=-la["u"]) for la in em["layer"]])  # every face's current and voltage reversed
    for Tn, e in ((T, em), (jnp.where(gas, T, T + 150.0), em), (T, flip)):  # exact at the voltages of this update, after the rod has moved, and in reverse
        source, tot = cathode_surface(cfg, geo, Tn, e["Jf"], e["layer"])
        assert float(tot["current"]) == pytest.approx(200.0, rel=1e-6)
        power, work, gap, amps = 0.0, 0.0, 0.0, 0.0
        for ax, la in enumerate(e["layer"]):
            inner = (slice(None),) * ax + (slice(1, -1),)
            into = jnp.where(geo["gasmask"][(slice(None),) * ax + (slice(None, -1),)] > 0, 1.0, -1.0)  # +1 where +ax points from the gas into the tungsten
            ja = e["Jf"][ax][inner] * into * la["face"] * _volume(w)[(slice(None),) * ax + (slice(1, None),)] / w[ax][1:].reshape([-1 if i == ax else 1 for i in range(3)])  # A from gas to tungsten
            lh = _layer_heat(cfg, geo, Tn, e["layer"], ax)
            power, work = power + float(jnp.sum(ja * la["u"])), work + float(jnp.sum(ja * lh[0]["work"]))  # W on the layer faces
            gap, amps = gap + float(jnp.sum(ja * (lh[2] - 3.2 * KB / QE * lh[0]["te"]))), amps + float(jnp.sum(ja))
        assert power == pytest.approx(float(sum(jnp.sum(jnp.abs(e["Jf"][ax] * _jump(phi, ax))[(slice(None),) * ax + (slice(1, -1),)] * la["face"] * _volume(w)[(slice(None),) * ax + (slice(1, None),)]
                                                    / w[ax][1:].reshape([-1 if i == ax else 1 for i in range(3)])) for ax, la in enumerate(e["layer"]))), rel=1e-12)  # J times the potential jump
        terms = energy_terms(cfg, geo, Tn, F, e, geo["gas"](Tn))
        to_rod = float(jnp.sum(source * _volume(w))) + float(tot["radiation"])
        to_gas = float(jnp.sum(terms["electron"] * _volume(w))) + 2.5 * KB / QE * 12000.0 * amps  # the gas cells lose the enthalpy of the current that leaves them
        scale = abs(to_rod) + abs(to_gas) + abs(work)  # W; the face power itself is small when the rod is hot
        still = energy_terms(replace(cfg, electron_enthalpy=0.0), geo, Tn, F, e, geo["gas"](Tn))["electron"]  # the layer still hands its power to the gas
        assert abs(float(jnp.sum(still * _volume(w))) - to_gas) < 1e-9 * scale
        print(f"closure rod={rod} emit_above={emit_above} updates={updates} reversed={e is flip}: power {power:.9g} W, terms {scale:.6g} W, miss {power - to_rod - to_gas - work:.3g} W, "
              f"amps {amps:.12g}, pcg {int(em['pcg'])}, layer_residual {float(em['layer_residual']):.3g}")
        assert abs(power - to_rod - to_gas - work) < 1e-9 * scale
        gaps.append(gap)
    if rod == 3900.0:  # a rod this hot carries 200 A below the least voltage of the layer model: the electrons' share is not the law's
        assert volts[-1] < 6.0 and abs(float(em["layer_gap"])) > 50.0 and float(em["layer_gap"]) == pytest.approx(gaps[0], rel=1e-9)
    elif updates > 1 and not emit_above:
        assert abs(float(em["layer_gap"])) < 1e-6 * power  # in the layer's range the electrons carry its 3.2 k_B T_e / e
    inside = terms["conduction"] * ~gas * _volume(w)  # conduction moves heat within the tungsten and none across its surface
    assert abs(float(jnp.sum(inside))) < 1e-9 * float(jnp.sum(jnp.abs(inside)))


def test_a_march_with_the_layer_moves_the_rod_within_its_cap_and_reports_the_layer_monitors():
    from meltax.arc import advance, initial
    cfg = Arc(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), cathode="thermionic", sheath=True, tip_radius=1e-3, t_cathode=3400.0, t_rod=3400.0, em_every=5)
    geo = setup(cfg)
    s0 = initial(geo)
    s, mon = advance(cfg, geo, s0, 3)
    rod = np.asarray(geo["gasmask"]) == 0
    moved = np.abs(np.asarray(s.T) - np.asarray(s0.T))[rod]
    assert np.all(np.isfinite(np.asarray(s.T))) and 0.0 < moved.max() <= 3 * cfg.em_every * cfg.dT_max / (16 * cfg.em_every) * (1 + 1e-12)
    slow = replace(cfg, sheath_step=0.5)  # V, less than the first update moves the layer voltages
    em = jax.jit(fields, static_argnums=0)(slow, geo, s0.T, s0.phi)  # compiled, as advance runs it
    kept = np.asarray(advance(slow, geo, s0, 1)[0].phi)  # the state keeps the damped potential, not the solution
    assert np.allclose(kept, np.asarray(em["phi_next"]), rtol=1e-12, atol=1e-12) and np.max(np.abs(kept)) < 0.9 * np.max(np.abs(np.asarray(em["phi"])))
    assert float(mon["sheath_0"]) > 0.0 and 0.0 <= float(mon["layer_residual"]) < 1.0 and np.isfinite(float(mon["layer_gap"]))


def test_rod_beyond_the_domain_follows_the_conduction_profile_and_balances_its_heat():
    from meltax.arc import STEFAN, rod_end
    cfg = Arc(edges=uniform((4, 4, 4), (0.01, 0.01, 0.01)), rod_length=0.03, t_holder=400.0, t_ambient=300.0)
    along = lambda c, n, **kw: jax.jit(jax.vmap(lambda t, so, amps: rod_end(c, t, 0.003, so, amps, n=n, **kw)))  # (t_in, s_out, current) in batches
    s = jnp.linspace(0.004, 0.029, 6)
    exact = (3000.0**0.72 + (s - 0.003) / 0.027 * (400.0**0.72 - 3000.0**0.72)) ** (1 / 0.72)  # k ~ T^-0.28: T^0.72 is linear without sources
    err, err_fine = (float(jnp.max(jnp.abs(along(cfg, n, radiate=0.0)(jnp.full(6, 3000.0), s, jnp.zeros(6)) / exact - 1.0))) for n in (40, 160))
    assert err < 1e-3 and err_fine < err / 8.0  # second order in the cell size
    # with Joule heating and radiation: the heat entering at the hot end, plus the Joule heating, leaves at the holder and by radiation
    n, area, R = 120, np.pi * cfg.rod_radius**2, cfg.rod_radius
    x = 0.003 + np.arange(n + 1) * 0.027 / n
    T = np.asarray(along(cfg, 120)(jnp.full(n + 1, 3000.0), jnp.asarray(x), jnp.full(n + 1, 200.0)))
    k = 174.0 * (T / 300.0) ** -0.28
    flux = lambda i, j: -0.5 * (k[i] + k[j]) * area * (T[j] - T[i]) / (x[j] - x[i])  # W along the rod
    mid = 0.5 * (T[1:] + T[:-1])
    eps = np.clip(-0.0266 + 1.8197e-4 * mid - 2.1946e-8 * mid**2, 0.0, 1.0)
    joule = np.sum(200.0**2 * (5.3e-8 + 3.0e-10 * (mid - 300.0)) / area * np.diff(x))
    radiated = np.sum(2 * np.pi * R * eps * STEFAN * (mid**4 - 300.0**4) * np.diff(x))
    assert joule > 50.0 and radiated > 50.0 and flux(0, 1) + joule == pytest.approx(flux(n - 1, n) + radiated, rel=1e-2)
    one = lambda c, n, t, amps: float(along(c, n)(jnp.asarray([t]), jnp.asarray([0.004]), jnp.asarray([amps]))[0])  # K, one millimetre along
    assert abs(one(cfg, 100, 3000.0, 200.0) - one(cfg, 200, 3000.0, 200.0)) < 1.0  # the default resolution is enough
    long = replace(cfg, rod_length=0.1, t_holder=300.0)  # 400 A in a long rod: hotter inside than at either end, where Newton from the conduction profile fails
    t_in = jnp.asarray([2000.0, 2600.0, 3200.0, 3800.0])
    ends, left = (np.asarray(a) for a in along(long, 100, full=True)(t_in, jnp.full(4, 0.004), jnp.full(4, 400.0)))
    assert np.all(np.diff(ends) > 0) and left.max() < 1e-6 and abs(ends[0] - one(long, 200, 2000.0, 400.0)) < 5.0  # W left in the worst cell's heat balance
    d = jax.grad(lambda t: rod_end(cfg, t, 0.003, 0.004, 200.0))(jnp.asarray(3000.0))
    assert float(d) == pytest.approx((one(cfg, 100, 3001.0, 200.0) - one(cfg, 100, 2999.0, 200.0)) / 2.0, rel=1e-5)


def test_the_held_rod_end_takes_the_temperature_of_the_rod_beyond_the_domain():
    from meltax.arc import _held, rod_end
    base = dict(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), cathode="thermionic", tip_radius=1e-3, t_rod=2500.0)
    cfg = Arc(**base, rod_length=0.03)
    geo = setup(cfg)
    held, z = np.asarray(geo["held"]) > 0, jnp.asarray(geo["z"])[None, None, :]
    T = jnp.where(geo["gasmask"] > 0, 12000.0, 3600.0 - 2e5 * (z - cfg.tips[0][2]))  # the rod cools at 200 K/mm away from the tip
    end, probe, sp, se, k = geo["ends"][0]
    assert np.array_equal(np.asarray(end) > 0, held) and float(jnp.sum(probe)) == pytest.approx(1.0) and 0.0 < sp < se and k == 0
    t_held, left = (np.asarray(a) for a in _held(cfg, geo, T))
    want = float(rod_end(cfg, jnp.sum(probe * T), sp, se, 200.0))
    assert np.allclose(t_held[held], want) and np.all(t_held[~held] == 0.0) and 300.0 < want < float(jnp.sum(probe * T)) and left < 1e-6
    assert np.all(np.asarray(_held(Arc(**base), setup(Arc(**base)), T)[0])[held] == 2500.0)  # without a rod length: t_rod, as before
    d = jax.jit(jax.grad(lambda c: jnp.sum(_held(replace(cfg, currents=(c,)), geo, T)[0])))(200.0)  # a traced current, as in the gradient routines
    assert np.isfinite(float(d)) and float(d) > 0.0
    for bad in (dict(rod_length=0.001), dict(rod_length=0.03, edges=uniform((8, 8, 6), (0.016, 0.016, 0.012)))):  # holder inside the domain; cells too coarse to probe the rod
        with pytest.raises(ValueError, match="rod_length"):
            setup(Arc(**{**base, **bad}))
    s, _, history, _ = solve(cfg, steps=2)
    assert history[-1]["rod_residual"] < 1e-6
    assert np.all(np.isfinite(np.asarray(s.T))) and np.ptp(np.asarray(s.T)[held]) < 1e-9 and np.asarray(s.T)[held][0] != 2500.0


def test_between_field_updates_a_warmed_surface_keeps_its_current_and_is_heated_at_the_lower_voltage():
    from meltax.arc import _cut, _layer_at, _layer_heat
    cfg = Arc(edges=uniform((24, 24, 18), (0.024, 0.024, 0.018)), cathode="thermionic", sheath=True, tip_radius=1e-3, cathode_work_function=2.6, richardson=5e4)
    geo = setup(cfg)
    gas, z = jnp.asarray(geo["gasmask"]) > 0, jnp.asarray(geo["z"])[None, None, :]
    T = jnp.where(gas, 12000.0, jnp.where(z < cfg.tips[0][2] + 2e-3, 2500.0, 2000.0))  # cold enough to need a layer voltage well inside the model's range
    phi = jnp.zeros(cfg.shape)
    for _ in range(12):
        em = fields(cfg, geo, T, phi)
        phi = em["phi_next"]
    la, ax, warm = em["layer"][2], 2, jnp.where(gas, T, T + 10.0)  # the faces under the tip, and the rod 10 K warmer than at the field update
    face = np.asarray(la["face"] * (la["j"] > 0.5 * jnp.max(la["j"] * la["face"]))) > 0  # those that carry most of the current
    assert face.sum() > 4 and float(jnp.min(la["follow"][face])) > 0.0  # V/K: a warmer surface needs less voltage for its current
    ts = jnp.where(_cut(geo["gasmask"], ax, 0, -1) > 0, _cut(warm, ax, 1, 0), _cut(warm, ax, 0, -1))
    held, followed = (np.asarray(_layer_at(cfg, geo, ts, la["u"] - f * la["follow"] * 10.0)["j"])[face] / np.asarray(la["j"])[face] - 1.0 for f in (0.0, 1.0))
    assert np.all(held > 0.02) and np.max(np.abs(followed)) < 0.2 * np.min(held)  # at the held voltage the current would rise by 6 %; at the followed one it stays to second order
    lh = _layer_heat(cfg, geo, warm, em["layer"], ax)
    want = _layer_at(cfg, geo, ts, la["u"] - la["follow"] * 10.0)
    assert np.allclose(np.asarray(lh[1])[face], np.asarray(want["q"] / want["j"])[face], rtol=1e-12)  # the tungsten's share is that of the followed voltage
    assert np.allclose(np.asarray(lh[1] + lh[2] + lh[0]["work"])[face], np.asarray(la["u"])[face], rtol=1e-12)  # and the face's power is still split exactly
    steep = [dict(q, follow=q["follow"] * 1e3) for q in em["layer"]]  # as where the emission saturates: the voltage moves by 1 V at most
    capped = _layer_at(cfg, geo, ts, la["u"] - 1.0)
    assert np.allclose(np.asarray(_layer_heat(cfg, geo, warm, steep, ax)[1])[face], np.asarray(capped["q"] / capped["j"])[face], rtol=1e-12)
    assert np.allclose(np.asarray(_layer_heat(cfg, geo, T, em["layer"], ax)[1])[face], np.asarray(la["j"] * 0 + _layer_at(cfg, geo, la["ts"], la["u"])["q"] / la["j"])[face], rtol=1e-9)  # nothing changes at the update itself


def test_argon_with_second_ionisation_keeps_the_table_below_15_kK_and_its_enthalpy_is_that_of_the_composition():
    import importlib.util
    from pathlib import Path

    import meltax
    data = Path(meltax.__file__).parent / "data"
    spec = importlib.util.spec_from_file_location("variants", data / "arc_property_variants.py")
    variants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(variants)
    old, new = (dict(np.load(data / f"argon_lte_1atm_{name}.npz")) for name in ("menart", "ar2"))
    T, hot = old["T"], old["T"] >= 5000.0
    rho1, h1, _ = variants.saha(T, second=False)
    assert np.allclose(rho1[hot], old["rho"][hot], rtol=1e-3)  # without Ar2+ the composition is that of the table
    cp1 = np.gradient(h1, T)
    assert np.allclose(cp1[(T > 8e3) & (T < 2e4)], old["cp"][(T > 8e3) & (T < 2e4)], rtol=0.03)
    for k in ("rho", "cp", "h"):  # nothing changes where there is no Ar2+, and the shipped file is the one the script writes (to the rounding of another machine)
        assert np.allclose(new[k][T <= 15e3], old[k][T <= 15e3], rtol=1e-3) and np.allclose(new[k], variants.second_ionisation(old)[k], rtol=1e-6)
    for k in ("mu", "k", "sigma", "nec"):
        assert np.array_equal(new[k], old[k])  # not corrected (see the script)
    rho2, h2, share = variants.saha(T)
    at = lambda t: int(np.argmin(np.abs(T - t)))
    far, kb, qe = variants.saha(np.array([6e4])), 1.380649e-23, 1.602176634e-19  # every atom ionised twice: three particles per atom
    assert far[0][0] == pytest.approx(101325.0 * variants.M_AR / (3 * kb * 6e4), rel=1e-3)
    assert far[1][0] == pytest.approx((7.5 * kb * 6e4 + qe * sum(variants.E_ION)) / variants.M_AR, rel=1e-3) and far[2][0] > 0.999
    assert share[at(15e3)] < 1e-4 and 0.05 < share[at(22e3)] < 0.1 and 0.45 < share[at(26e3)] < 0.55 and share[at(30e3)] > 0.85
    assert np.all(np.diff(new["h"]) > 0) and np.allclose(np.gradient(new["h"], T)[5:-5], new["cp"][5:-5], rtol=0.05)  # dh/dT = cp
    # the enthalpy gained between 15 and 30 kK is that of the composition: translation, and ionisation once more for 88 % of the atoms
    assert new["h"][at(30e3)] - new["h"][at(15e3)] == pytest.approx(h2[at(30e3)] - h2[at(15e3)], rel=0.02)
    assert new["cp"][at(26e3)] > 8 * old["cp"][at(26e3)] and new["rho"][at(26e3)] == pytest.approx(0.8 * old["rho"][at(26e3)], rel=0.02)
    gas = load("argon_lte_1atm_ar2")
    assert float(gas(jnp.asarray(26e3))["cp"]) == pytest.approx(new["cp"][at(26e3)], rel=1e-9)


def test_the_surface_passes_from_bare_to_activated_over_emit_width():
    from meltax.arc import _layer_at
    hot = Arc(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), cathode="thermionic", tip_radius=1e-3, sheath=True, cathode_work_function=2.6, richardson=5e4, cathode_cooling=2.6, emit_above=3323.0)
    geo, u = setup(hot), jnp.asarray(10.0)
    at = lambda width, t: float(_layer_at(replace(hot, emit_width=width), geo, jnp.asarray(t), u)["j"])
    bare, activated = at(50.0, 2500.0), at(50.0, 4100.0)  # far on either side the width does not matter
    assert at(5.0, 2500.0) == pytest.approx(bare, rel=1e-3) and at(5.0, 4100.0) == pytest.approx(activated, rel=1e-3) and activated > 20 * bare
    assert at(5.0, 3323.0) == pytest.approx(at(50.0, 3323.0), rel=1e-12)  # half of each at the switch
    assert at(5.0, 3273.0) < 0.2 * at(50.0, 3273.0) < at(50.0, 3323.0)  # one wide width below it a narrow switch has closed


def test_heat_conducted_from_the_gas_is_what_the_tungsten_receives():
    """`cathode_conduction` is taken on the gas side of the rod faces; the rod's own conduction term, which only
    redistributes heat inside it (its top face is adiabatic), sums to the same power."""
    from meltax.arc import energy_terms, initial
    cfg = Arc(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), cathode="thermionic", tip_radius=1e-3)
    geo, w = setup(cfg), widths(cfg)
    g = geo["gasmask"]
    s = initial(geo)._replace(T=jnp.where(g > 0, 12000.0, 3200.0))
    _, scal = diagnostics(cfg, geo, s)
    terms = energy_terms(cfg, geo, s.T, s.F, fields(cfg, geo, s.T, s.phi), geo["gas"](s.T))
    received = float(jnp.sum(terms["conduction"] * (1 - g) * _volume(w)))
    assert received > 100.0 and scal["cathode_conduction"] == pytest.approx(received, rel=1e-9)
def test_complete_argon_table_agrees_with_an_independent_composition_and_with_the_default_transport():
    """The table from the data of Vagnoni, Murphy and Ghedini (2026): its density is that of a Saha composition with
    Ar2+ within 1 % to 30 kK and its enthalpy within 5 % (largest at 14 kK, on the first ionisation front); the enthalpy is the integral of the specific heat within
    1 %; viscosity and both conductivities are within 10 % of the Menart table (the default transport) where argon is singly ionised."""
    import importlib.util
    from pathlib import Path

    import meltax
    data = Path(meltax.__file__).parent / "data"
    spec = importlib.util.spec_from_file_location("variants", data / "arc_property_variants.py")
    variants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(variants)
    old, new = (dict(np.load(data / f"argon_lte_1atm_{name}.npz")) for name in ("menart", "ppfm"))
    T = new["T"]
    rho, h, share = variants.saha(T)
    assert share[-1] > 0.5 and np.allclose(new["rho"], rho, rtol=0.01)
    assert np.allclose(new["h"], h, rtol=0.05)
    integral = new["h"][0] + np.concatenate([[0.0], np.cumsum(0.5 * (new["cp"][1:] + new["cp"][:-1]) * np.diff(T))])
    assert np.allclose(integral, new["h"], rtol=0.01)
    single = T <= 20000.0
    assert np.allclose(new["mu"][single], old["mu"][single], rtol=0.10) and np.allclose(new["k"][single], old["k"][single], rtol=0.10)
    assert np.allclose(new["sigma"][single & (T >= 8000.0)], old["sigma"][single & (T >= 8000.0)], rtol=0.10)
    assert np.array_equal(new["nec"], old["nec"])  # the data have no radiation
    gas = load("argon_lte_1atm_ppfm")
    assert np.isfinite(np.asarray(gas(jnp.asarray([300.0, 12000.0, 26000.0, 30000.0]))["sigma"])).all()


def test_sheath_is_refused_without_a_thermionic_cathode_or_with_a_floor_outside_the_layer_table():
    edges = uniform((8, 8, 8), (0.01, 0.01, 0.01))
    for bad in (dict(cathode="plane"), dict(cathode="thermionic", sheath_floor=0.0), dict(cathode="thermionic", sheath_floor=60.0), dict(cathode="thermionic", emit_width=0.0)):
        with pytest.raises(ValueError, match="sheath"):
            setup(Arc(edges=edges, sheath=True, **bad))


@pytest.mark.parametrize("t_gas, t_rod", [(250.0, 200.0), (32000.0, 31000.0)])
def test_rod_faces_conduct_with_the_end_conductivity_when_both_temperatures_lie_beyond_the_table(t_gas, t_rod):
    """Beyond an end of the table the conductivity is the end value and its integral stops growing, so the mean
    conductivity between the two temperatures of a rod face, (S2 - S1) / (T2 - T1), must not be taken as zero."""
    from meltax.arc import _diffusion
    cfg = Arc(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), cathode="thermionic", tip_radius=1e-3)
    geo = setup(cfg)
    g, gas, w = geo["gasmask"], geo["gas"], widths(cfg)

    def conduction(scale, faces=True):
        T = jnp.where(g > 0, t_gas, t_rod) * scale
        pr = gas(T)
        return _diffusion(T, pr["k"], w, geo["anode_T"], *((g, pr["kint"], False) if faces else ()))
    with_faces, plain = conduction(1.0), conduction(1.0, faces=False)
    assert float(jnp.max(jnp.abs(plain))) > 0 and np.allclose(with_faces, plain, rtol=1e-12, atol=1e-12 * float(jnp.max(jnp.abs(plain))))  # one conductivity everywhere
    total = lambda a: jnp.sum(conduction(a) ** 2)
    back, forward = float(jax.grad(total)(1.0)), float(jax.jvp(total, (1.0,), (1.0,))[1])
    assert np.isfinite(back) and abs(back - forward) <= 1e-10 * abs(forward), (back, forward)


@pytest.mark.parametrize("t_gas", [9000.0, 15000.0])
def test_anode_half_cell_conducts_with_the_mean_conductivity_between_wall_and_cell(t_gas):
    """A uniform gas over a colder anode loses, per unit area, 2 (S(T) - S(T_wall)) / dz from its first cells, S being the
    integral of k: the flux of steady conduction across the half cell. The cell's own k gives more; reverse = forward."""
    from meltax.arc import _diffusion, _wall_mean, anode_maps, initial
    cfg = Arc(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), t_anode=1000.0)
    geo = setup(cfg)
    gas, w = geo["gas"], widths(cfg)

    def loss(scale, mean=True):
        T = jnp.full(cfg.shape, t_gas) * scale
        pr = gas(T)
        return -_diffusion(T, pr["k"], w, geo["anode_T"], wall=_wall_mean(geo, pr, T) if mean else None)[:, :, 0] * w[2][0]
    exact = 2 * float(gas(jnp.asarray(t_gas))["kint"] - gas(jnp.asarray(1000.0))["kint"]) / w[2][0]
    assert np.allclose(loss(1.0), exact, rtol=1e-12)
    assert float(loss(1.0, mean=False)[0, 0]) > 1.3 * exact
    s = initial(geo)._replace(T=jnp.full(cfg.shape, t_gas))  # the anode map handed to a pool carries the same flux
    maps = anode_maps(cfg, geo, s, {"Jf": (None, None, jnp.zeros(cfg.shape))}, gas(s.T))
    assert np.allclose(maps["q_conduction"], exact, rtol=1e-12)
    total = lambda a: jnp.sum(loss(a))
    back, forward = float(jax.grad(total)(1.0)), float(jax.jvp(total, (1.0,), (1.0,))[1])
    assert np.isfinite(back) and abs(back - forward) <= 1e-10 * abs(forward), (back, forward)


def test_arc_grid_cells_at_the_electrodes_over_a_sweep_of_tips_and_sizes():
    """The grid runs from the anode to `top` above the tips with a face on the tip plane, the first cells have the height
    asked for, and neighbouring cells differ by less than 45 %, also when the tip is closer than `below`."""
    from itertools import product

    from meltax.arc import arc_grid

    args = dict(half=6e-3, core=2e-3, top=3e-3)
    default = graded(0.0, 5e-3 + 3e-3, 3e-4, 5e-3 - 3e-4 * 5, 5e-3 + 3e-4 * 3, 2.5 * 3e-4)
    assert arc_grid(3e-4, tip=5e-3, **args)[2] == default
    for tip, fine, a, c in product((1e-3, 1.3e-3, 2e-3, 5e-3, 8e-3), (1e-4, 2e-4, 3e-4), (None, 0.5, 1.0), (None, 0.5, 1.0)):
        z = np.array(arc_grid(fine, tip=tip, anode_cell=a and a * fine, cathode_cell=c and c * fine, **args)[2])
        w, k = np.diff(z), np.argmin(abs(z - tip))
        assert z[0] == 0 and z[-1] == pytest.approx(tip + 3e-3, abs=1e-9) and abs(z[k] - tip) < 1e-9 and w.min() > 0, (tip, fine, a, c)
        if a:
            assert w[0] == pytest.approx(a * fine)
        if c:
            assert (w[k - 1], w[k]) == pytest.approx((c * fine, c * fine))
        if a or c:
            assert max(np.max(w[1:] / w[:-1]), np.max(w[:-1] / w[1:])) < 1.45, (tip, fine, a, c)
    z = np.array(arc_grid(3e-4, tip=5e-3, **{**args, "top": 3e-4})[2])  # a top inside the fine region
    assert z[-1] == pytest.approx(5.3e-3, abs=1e-9) and np.abs(z - 5e-3).min() < 1e-9 and np.diff(z).min() > 0
    for bad in (dict(anode_cell=-1e-4), dict(anode_cell=0.0), dict(anode_cell=1e-3), dict(cathode_cell=-1e-4), dict(cathode_cell=4e-4), dict(coarse=-1e-3), dict(tip=0.0), dict(core=0.0), dict(core=7e-3),
                dict(tip=0.51e-3, anode_cell=3e-4, cathode_cell=2e-4)):  # the last leaves 10 um between the two first cells
        with pytest.raises(ValueError):
            arc_grid(3e-4, **{"tip": 5e-3, **args, **bad})
