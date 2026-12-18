"""Closed forms of theory.py, the evaporation laws of metal.py and the steady balances of pool.py against independent
results: Spitzer/NRL collision rate, Bennett pinch by quadrature, Biot-Savart of line currents, Hertz-Knudsen,
Clausius-Clapeyron, energy conservation, symmetry. All numpy or scalar jax: no compiled solver."""
import numpy as np
import pytest
from scipy.integrate import quad

from meltax import metal as M
from meltax import pool as P
from meltax import theory as T



def test_hall_parameter_matches_the_nrl_electron_collision_rate():
    """nu_e = 2.91e-6 n_e[cm^-3] ln(Lambda) T_e[eV]^-3/2 s^-1 (NRL Plasma Formulary, 2019, p. 28); omega_ce = eB/m_e."""
    B, n, Te, lnL = 0.05, 1e22, 15000.0, 4.0
    nu = 2.91e-6 * (n * 1e-6) * lnL * (Te * T.KB / T.QE) ** -1.5
    assert T.hall_parameter(B, n, Te, lnL) == pytest.approx(T.QE * B / T.ME / nu, rel=2e-3)
    # electron-neutral collisions add in parallel: n_n q v_th, v_th = sqrt(8 kT/(pi m))
    vth = np.sqrt(8 * T.KB * Te / (np.pi * T.ME))
    assert 1 / T.hall_parameter(B, n, Te, lnL, 1e24, 1e-19) == pytest.approx(1 / T.hall_parameter(B, n, Te, lnL) + 1e24 * 1e-19 * vth * T.ME / (T.QE * B), rel=1e-12)


def test_pinch_pressures_equal_the_integrated_force_balance():
    """Bennett: p(0) = int_0^inf j B_theta dr with B_theta = mu0 I(r)/(2 pi r), for uniform and exponential j."""
    I, a = 200.0, 1.5e-3
    j = I / (np.pi * a**2)
    p_uni = quad(lambda r: j * T.MU0 * j * np.pi * r**2 / (2 * np.pi * r), 0, a)[0]
    assert T.pinch_pressure(I, a) == pytest.approx(p_uni, rel=1e-10)
    jm = 1.2e8
    b = np.sqrt(2 * np.pi * jm / I)  # I = 2 pi j_max / b^2
    enc = lambda r: 2 * np.pi * jm / b**2 * (1 - np.exp(-b * r) * (1 + b * r))
    p_exp = quad(lambda r: jm * np.exp(-b * r) * T.MU0 * enc(r) / (2 * np.pi * r), 0, 60 / b)[0]
    assert T.pinch_pressure_exponential(I, jm) == pytest.approx(p_exp, rel=1e-8)
    # the docstring's factor 2.6 between uniform (a = sqrt(I/(pi j_max))) and exponential profiles
    assert T.pinch_pressure(I, np.sqrt(I / (np.pi * jm))) / p_exp == pytest.approx(1 / (2 * (np.log(2) - 0.5)), rel=1e-8)
    assert T.jet_speed(I, a, 0.05) == pytest.approx(np.sqrt(2 * p_uni / 0.05), rel=1e-10)
    assert T.jet_speed(I, a, 0.05, j_max=jm) == pytest.approx(np.sqrt(2 * p_exp / 0.05), rel=1e-8)


def test_bending_radius_is_thrust_over_the_attraction_of_a_parallel_wire():
    I, d, ac, a = 100.0, 8e-3, 0.5e-3, 2e-3
    attraction = T.MU0 * I**2 / (2 * np.pi * d)  # force per length between two parallel currents
    assert T.bending_radius(d, ac, a) == pytest.approx(T.jet_thrust(I, ac, a) / attraction, rel=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_multipole_field_is_the_biot_savart_field_of_the_wires_near_the_axis(n):
    I, R, r = 50.0, 6e-3, 0.05e-3
    phi = 2 * np.pi * np.arange(n) / n
    wires = R * np.stack([np.cos(phi), np.sin(phi)], -1)
    B = sum(T.MU0 * I / (2 * np.pi) * np.array([-(0 - w[1]), r - w[0]]) / np.sum((np.array([r, 0.0]) - w) ** 2) for w in wires)
    assert np.hypot(*B) == pytest.approx(T.multipole_field(I, n, R, r), rel=5 * (r / R) ** n * n + 1e-9)


def test_skull_thickness_carries_the_flux_through_slab_and_contact_in_series():
    q, Tm, Tw, k, h = 2e6, 1900.0, 300.0, 20.0, 5e3
    s = T.skull_thickness(q, Tm, Tw, k, h)
    assert (Tm - Tw) / (s / k + 1 / h) == pytest.approx(q, rel=1e-12)
    assert T.skull_thickness(1e8, Tm, Tw, k, h) == 0.0  # flux the contact alone cannot carry: no skull


def test_knudsen_and_diffusion_fluxes_are_the_metal_laws():
    """theory's one-line fluxes against metal.py: vacuum (Hertz-Knudsen-Langmuir) and film-limited Al evaporation."""
    Ts, act = 2800.0, M.V["gamma_Al"] * M.V["x_Al"]
    p = act * M.al_vapour_pressure(Ts)
    assert M.al_flux_vacuum(Ts) == pytest.approx(T.knudsen_flux(p, M.M_AL, Ts), rel=1e-12)
    assert float(M.evaporation(Ts)[0]["Al"]) == pytest.approx(M.al_flux_vacuum(Ts), rel=1e-12)
    D = 1e-4 * 3.0**1.75
    assert M.al_flux_diffusion(Ts, 1e-3) == pytest.approx(T.diffusion_limited_flux(p, M.M_AL, 3000.0, D, 1e-3), rel=1e-12)
    # a thick film makes diffusion the bottleneck: the series law tends to the diffusion-limited flux (Stefan factor 1 + 1e-6 at 1800 K)
    thick = float(M.evaporation(1800.0, film=1.0)[0]["Al"])
    assert thick == pytest.approx(M.al_flux_diffusion(1800.0, 1.0), rel=1e-3)


def test_vapour_pressure_follows_clausius_clapeyron():
    """d ln p / d(1/T) = -L M / R with L the latent heat metal.evaporation reports (heat / mass flux)."""
    x, eps = 1 / 2500.0, 1e-7
    slope = (np.log(M.al_vapour_pressure(1 / (x + eps))) - np.log(M.al_vapour_pressure(1 / (x - eps)))) / (2 * eps)
    al = {"Al": M.VAPOUR["Al"]}
    flux, heat = M.evaporation(2500.0, species=al)
    L = float(heat) / float(flux["Al"])
    assert slope == pytest.approx(-L * M.M_AL / M.R_GAS, rel=1e-6)


def test_sahoo_surface_tension_slope_is_the_derivative_and_changes_sign():
    """dgamma_dT_sahoo against a central difference of gamma(T) (Sahoo, DebRoy & McNallan 1988, Eq. 1)."""
    s = M.SAHOO_FES
    R = 8314.462618

    def gamma(T_, a):
        return -s["A"] * T_ - R * T_ * s["Gamma_s"] * np.log1p(s["k1"] * np.exp(-s["dH0"] / (R * T_)) * a)

    for T_ in (1800.0, 2400.0):
        fd = (gamma(T_ + 1e-3, 0.022) - gamma(T_ - 1e-3, 0.022)) / 2e-3
        assert float(M.dgamma_dT_sahoo(T_, 0.022)) == pytest.approx(fd, rel=1e-6)
    assert float(M.dgamma_dT_sahoo(1800.0, 0.022)) > 0 > float(M.dgamma_dT_sahoo(2400.0, 0.022))


def test_heat_balance_conserves_energy_and_conducts_through_the_skull():
    """1-D button balance: arc power = radiation + evaporation + hearth; the skull carries the hearth flux by
    conduction (theory.skull_thickness); a liquid layer of finite Nusselt number adds q (H - s)/(Nu k_liq)."""
    v, R, H = M.V, 10e-3, 10e-3
    ks, Tm, A = 0.5 * (v["k_300"] + v["k_sol"]), 0.5 * (v["T_sol"] + v["T_liq"]), np.pi * R**2
    for power, film in ((800.0, None), (3000.0, 1e-3), (3000.0, None)):
        b = P.heat_balance(R, H, 0.0, power=power, film=film, side=False)
        assert b["P_rad"] + b["P_evap"] + b["P_hearth"] == pytest.approx(power, rel=1e-9)
        assert b["P_rad"] == pytest.approx(A * float(M.radiation(b["T_surface"])), rel=1e-9)  # grey top, solid or liquid emissivity
        if 0 < b["skull"] < H:
            assert b["skull"] == pytest.approx(float(T.skull_thickness(b["q"], Tm, v["T_water"], ks, v["h_contact"])), rel=1e-9)
            assert 0 < b["melt_fraction"] < 1
    cold = P.heat_balance(R, H, 0.0, power=200.0, film=None, side=False)  # no melt: conduction through the whole solid
    assert cold["skull"] == H and cold["T_surface"] == pytest.approx(v["T_water"] + cold["q"] * (H / ks + 1 / v["h_contact"]), rel=1e-9)
    nu = P.heat_balance(R, H, 0.0, nusselt=3.0, power=3000.0, film=None, side=False)
    assert nu["T_surface"] == pytest.approx(Tm + nu["q"] * (H - nu["skull"]) / (3.0 * v["k_liq"]), rel=1e-9)
    # from the current: eta V I times the part of the Gaussian landing on the button (all of it on a wide button)
    wide = P.heat_balance(30e-3, H, 100.0, film=None, side=True)
    b = P.heat_balance(R, H, 0.0, power=3000.0, film=None, side=True, h_contact=1e3, emissivity=0.2)  # a poor contact: liquid top and side
    e = {**v, "emissivity": 0.2, "emissivity_liquid": 0.2}
    top = float(M.radiation(b["T_surface"], e))  # the side sees the hearth through the flux below the top, before the side loss
    Tside = 0.5 * (b["T_surface"] + min(b["T_surface"], v["T_water"] + (3000.0 / A - top) / 1e3))
    assert b["P_rad"] == pytest.approx(A * top + 2 * np.pi * R * H * float(M.radiation(Tside, e)), rel=1e-9)
    assert wide["P_in"] == pytest.approx(v["arc_efficiency"] * v["arc_voltage"] * 100.0, rel=1e-6)
    one = P.heat_balance(R, H, 0.0, power=3000.0, film=None, side=False, emissivity=0.2)
    assert one["P_rad"] == pytest.approx(A * 0.2 * M.SB * (one["T_surface"] ** 4 - v["T_water"] ** 4), rel=1e-9)
    assert P.heat_balance(R, H, 0.0, power=1e6, film=None, side=False)["boils"]


def test_drop_balance_conserves_energy_and_its_hot_spot_is_the_marangoni_superheat():
    v, vol = M.V, 3.4e-6
    ks, Tw = 0.5 * (v["k_300"] + v["k_sol"]), v["T_water"]
    solid = P.drop_balance(vol, 300.0, 5e3, film=None)
    assert solid["skull"] == solid["height"] and solid["melt_fraction"] == 0.0
    assert solid["P_hearth"] == pytest.approx(solid["contact_area"] * (v["T_sol"] - Tw) / (solid["height"] / ks + 1 / 5e3), rel=1e-12)
    part = P.drop_balance(vol, 1500.0, 5e3, film=1e-3, R_seat=1e-5)
    assert 0 < part["skull"] < part["height"] and 0 < part["melt_fraction"] < 1
    # the skull conducts the hearth power: contact, seat and slab in series
    assert part["P_hearth"] == pytest.approx(part["contact_area"] * (v["T_sol"] - Tw) / (part["skull"] / ks + 1 / 5e3 + 1e-5), rel=1e-9)
    hq = 5e7
    liq = P.drop_balance(vol, 6000.0, 2e3, film=1e-3, q_peak=hq, h_liquid=3e3)
    assert liq["skull"] == 0.0 and liq["melt_fraction"] == 1.0 and liq["T_bulk"] > v["T_sol"]
    assert liq["P_hearth"] == pytest.approx(liq["contact_area"] * (liq["T_bulk"] - Tw) * 3e3, rel=1e-6)
    for b in (part, liq):
        assert b["P_rad"] + b["P_evap"] + b["P_hearth"] == pytest.approx(b["P_in"], rel=1e-6)
    alpha, nu = v["k_liq"] / (v["rho"] * v["cp_liq"]), v["mu"] / v["rho"]
    u = T.marangoni_speed(v["dgamma_dT"], hq, v["mu"], v["k_liq"], nu, alpha)
    assert liq["dT_spot"] == pytest.approx(T.marangoni_superheat(hq, v["sigma_q"], u, v["k_liq"], alpha), rel=1e-12)
    assert 0 < liq["al_loss_kg_s"] < liq["P_evap"]  # Al is a part of the evaporated mass (kg/s < W/(J/kg)) and positive
    assert P.drop_balance(vol, 3000.0, 5e3, film=None, emissivity=0.2)["P_rad"] < P.drop_balance(vol, 3000.0, 5e3, film=None)["P_rad"]


def test_quarter_turns_of_the_anode_maps_rotate_scalars_and_vectors():
    """Four quarter turns are the identity; one turn moves the value at (-y, x) to (x, y) and keeps a radial shear radial."""
    x = np.linspace(-1, 1, 7)
    X, Y = np.meshgrid(x, x, indexing="ij")
    near = (X > 0).astype(int)
    m = dict(q=X + 2 * Y, spots=[np.exp(-X**2) * (near == 0), np.exp(-X**2) * (near == 1)], near=near, shear=np.stack([X, Y]), pressure=X**2 + Y)
    r = P.rotate_maps(m, 1)
    assert np.allclose(r["q"], -Y + 2 * X) and np.allclose(r["pressure"], Y**2 + X) and np.allclose(r["shear"], m["shear"])
    assert np.allclose(sum(r["spots"]), np.exp(-Y**2)) and all(np.all(s[near != k] == 0) for k, s in enumerate(r["spots"]))
    full = P.rotate_maps(m, 4)
    assert all(np.allclose(full[k], m[k]) for k in ("q", "pressure", "shear"))


def test_anode_maps_capture_the_gaussian_fraction_on_the_button(tmp_path):
    """A centred Gaussian of radius s carries the fraction 1 - exp(-R^2 / (2 s^2)) of its current inside radius R."""
    s, R = 2e-3, 3e-3
    x = np.linspace(-12e-3, 12e-3, 241)
    X, Y = np.meshgrid(x, x, indexing="ij")
    gauss = np.exp(-(X**2 + Y**2) / (2 * s**2)) / (2 * np.pi * s**2)
    np.savez(tmp_path / "m.npz", x=x, y=x, anode_jz=100.0 * gauss, anode_q_e=800.0 * gauss, anode_q_r=200.0 * gauss, anode_pressure=50.0 * gauss)
    g, el = P.grid(R, 4e-3, 16), P.electrodes(4e-3, n=1)
    m = P.anode_maps(tmp_path / "m.npz", g, el)
    frac = 1 - np.exp(-R**2 / (2 * s**2))
    assert m["current_total"] == pytest.approx(100.0, rel=1e-3) and m["heat_total"] == pytest.approx(1000.0, rel=1e-3)
    assert m["current_fraction"] == pytest.approx(frac, abs=0.02) and m["heat_fraction"] == pytest.approx(m["current_fraction"], rel=1e-12)
    assert m["pressure_force"] == pytest.approx(50.0 * frac, abs=1.0) and np.all(m["shear"] == 0)
    assert np.all(m["q"][~g["metal"][..., 0]] == 0)  # only the metal top receives heat
    i = np.argmin(np.abs(g["x"]))
    assert m["q"][i, i] == pytest.approx(1000.0 * np.exp(-(g["x"][i] ** 2) / s**2) / (2 * np.pi * s**2), rel=0.02)
    # maps of a time-accurate arc run: the time means replace the last instant, and the rms maps are not heat
    last = dict(np.load(tmp_path / "m.npz"))
    timed = {k: 3.0 * v for k, v in last.items() if k.startswith("anode")} | {f"{k}_mean": v for k, v in last.items() if k.startswith("anode")}
    timed |= dict(x=x, y=x, anode_q_e_rms=7.0 * last["anode_q_e"], anode_jz_rms=7.0 * last["anode_jz"])
    mt = P.anode_maps(timed, g, el)
    assert all(mt[k] == pytest.approx(m[k], rel=1e-12) for k in ("current_total", "heat_total", "pressure_force")) and np.allclose(mt["q"], m["q"])
    # a file holding only a mean heat flux (examples/alloybot/studies.mean_map) keeps it
    only = P.anode_maps(dict(x=x, y=x, anode_jz=last["anode_jz"], anode_q_mean=last["anode_q_e"] + last["anode_q_r"]), g, el)
    assert only["heat_total"] == pytest.approx(m["heat_total"], rel=1e-12)
