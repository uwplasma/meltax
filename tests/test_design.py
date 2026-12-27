"""Checks of the reduced design model (examples/alloybot/design.py). One compiled configuration (40 s, 16 cells) keeps this under a minute."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alloybot import design as D
from meltax import pool as P
from meltax import theory

KW = dict(t_on=30.0, t_end=40.0, n=16)
NOM = {k: jnp.asarray(v) for k, v in D.NOMINAL.items()}
GEO = (9.5e-3, 12e-3)


def run(p=None, currents=(115.0,) * 4, geometry=GEO, **kw):
    return {k: float(v) for k, v in D.predict(dict(NOM, **(p or {})), currents=currents, geometry=geometry, **{**KW, **kw}).items()}


def test_theory_formulas_are_reused_unchanged():
    args = (460.0, 4, 2e-3, 2.5e-3, 4127.0)
    assert np.isclose(float(D.TH.lorentz_speed_ring(*args)), theory.lorentz_speed_ring(*args), rtol=1e-12)
    assert np.isclose(float(D.TH.marangoni_speed(-1.9e-4, 1e8, 4e-3, 30.0, 1e-6, 8e-6)), theory.marangoni_speed(-1.9e-4, 1e8, 4e-3, 30.0, 1e-6, 8e-6), rtol=1e-12)


def test_captured_fraction_matches_pool():
    for R, rf, s in ((9.5e-3, 2.5e-3, 2.5e-3), (4e-3, 2.5e-3, 2.5e-3), (2e-3, 3e-3, 1e-3)):
        assert abs(float(D.captured(R, rf, s)) - P.captured_fraction(R, rf, s)) < 2e-3


def test_zero_current_and_single_electrode():
    a = D.arc(jnp.array([0.0, 115.0, 115.0, 115.0]), NOM, 9.5e-3)
    b = D.arc(jnp.array([115.0] * 4), NOM, 9.5e-3)
    assert float(a["Q"][0]) == 0.0 and np.isclose(float(a["landed"]), 0.75 * float(b["landed"]), rtol=1e-9)
    one, four = run(currents=(460.0, 0.0, 0.0, 0.0)), run()  # a single electrode carrying all the current
    assert all(np.isfinite(v) for k, v in one.items() if k not in ("t_full", "t_mix"))
    # peak flux per spot scales as Q(I) = I q(I), q ~ I^bq: four times the current gives 4^(1+bq) the peak, any calibration
    assert np.isclose(one["q_peak"] / four["q_peak"], 4.0 ** (1.0 + D.arc_fit()["bq"]), rtol=1e-9)
    assert one["T_spot"] >= four["T_spot"] - 1.0
    assert one["T_spot"] <= float(D.t_boil(101325.0)) + 1.0  # spots pinned at the boiling point
    off = run(currents=(0.0,) * 4)
    assert off["melt_max"] < 1e-6 and off["P_hearth"] < 1e-6


def test_energy_is_conserved():
    p = dict(NOM, h=jnp.asarray(1e4))
    a = D.arc((115.0,) * 4, p, GEO[0])
    H = dict(zip(D.KEYS, np.asarray(D.column(*GEO, a["landed"], a["q_peak"], 4, D.spread_fit()["s1"], 30.0, p, t_end=40.0, n=16)).T))
    dt = np.diff(np.r_[0.0, H["t"]])
    net = float(a["landed"]) * H["on"] - H["P_rad"] - H["P_evap"] - H["P_hearth"] - H["P_side"]
    E0 = D.V["rho"] * np.pi * GEO[0] ** 2 * GEO[1] * float(D.enthalpy(300.0))
    assert abs(H["energy"][-1] - E0 - np.sum(net * dt)) < 2e-3 * np.sum(float(a["landed"]) * H["on"] * dt)
    assert H["residual"].max() < 1.0  # kelvin left in the Newton residual


def test_contact_conductance_at_both_prior_limits():
    lo = run(dict(h=jnp.asarray(D.PRIOR["h"][0]), h_liquid=jnp.asarray(D.PRIOR["h_liquid"][0])))
    hi = run(dict(h=jnp.asarray(D.PRIOR["h"][1]), h_liquid=jnp.asarray(D.PRIOR["h_liquid"][1])))
    assert lo["skull_min"] <= D.FULL and lo["skull"] < 0.5e-3
    assert hi["melt"] < lo["melt"] and hi["skull"] > 5e-4
    assert lo["T_cool10"] > hi["T_cool10"]  # the cooling curve after arc-off measures h
    # Hearth power is not ordered between these two-state limits: the low limit melts through and then sits on the liquid
    # conductance, the high limit keeps a skull on the solid one (pool.Pool switching). With one conductance for both states
    # the steady balance P_hearth = landed - radiation - evaporation - side gives a cooler button and more hearth power at higher h.
    one = [run(dict(h=jnp.asarray(h), h_liquid=jnp.asarray(h))) for h in (D.PRIOR["h"][0], D.PRIOR["h"][1])]
    assert one[1]["P_hearth"] > one[0]["P_hearth"] and one[1]["P_rad"] < one[0]["P_rad"]


def test_button_smaller_than_the_arc_footprint():
    small = run(geometry=(3e-3, 12e-3))
    assert small["capture"] < 0.6 and small["landed"] < 0.6 * small["P_anode"] and np.isfinite(small["T_spot"])


def test_gradient_matches_central_difference():
    f = lambda lh: D.predict(dict(NOM, h=jnp.exp(lh), h_liquid=jnp.exp(lh)), geometry=(25e-3, 12.7e-3), **KW)["melt"]
    x, eps = jnp.log(3e3), 1e-3  # the melt share is close to its extremum here: a wider difference sees the curvature
    fd = (f(x + eps) - f(x - eps)) / (2 * eps)
    assert abs(float(jax.grad(f)(x)) - float(fd)) < 0.01 * abs(float(fd))


def test_time_to_full_melt_does_not_depend_on_arc_time():
    a, b = run(t_on=20.0), run(t_on=30.0)
    assert a["melts_fully"] == 1.0 and abs(a["t_full"] - b["t_full"]) < 1e-9
    never = run(currents=(115.0, 0.0, 0.0, 0.0), geometry=(25e-3, 12.7e-3))
    assert never["melts_fully"] == 0.0 and np.isinf(never["t_full"])


@pytest.mark.parametrize("volume", [3.4e-6, 10e-6])
def test_time_to_full_melt_does_not_depend_on_the_grid(volume):
    t = [float(D.predict(NOM, volume=volume, t_on=60.0, t_end=60.0, n=n)["t_full"]) for n in (16, 32, 64)]
    assert all(np.isfinite(t)) and max(t) - min(t) < 0.03 * min(t), t


def test_the_default_time_steps_resolve_the_time_to_melt_through():
    """Against steps cut in 16. Uncut steps are off by more."""
    t = {cut: float(D.predict(NOM, t_on=30.0, t_end=30.0, cut=cut)["t_full"]) for cut in (1, D.CUT, 16)}
    assert np.isfinite(t[16]) and abs(t[D.CUT] / t[16] - 1) < 0.01 < abs(t[1] / t[16] - 1), t


def test_two_state_contact_is_smooth_and_chatter_free():
    """Implicit two-state contact settles smoothly at intermediate bottom melt fraction without period-2 hearth-power chattering
    or chaotic 1e-9 switching."""
    a = D.arc((115.0,) * 4, NOM, GEO[0])
    H = dict(zip(D.KEYS, np.asarray(D.column(*GEO, a["landed"], a["q_peak"], 4, D.spread_fit()["s1"], 30.0, NOM, t_end=30.0, n=16)).T))
    assert np.max(np.abs(np.diff(H["P_hearth"][-6:]))) < 50.0  # smooth steady approach, not multi-kW period-2 switching
    assert H["residual"].max() < 1e-2
    m0 = run()["melt"]
    m1 = run(dict(h=jnp.asarray(float(NOM["h"]) * (1.0 + 1e-9))))["melt"]
    assert abs(m1 - m0) < 1e-7


def test_physical_bounds():
    hot = run(dict(nu=jnp.asarray(3.0)), currents=(250.0,) * 4, geometry=(5e-3, 12e-3))
    mass = D.V["rho"] * np.pi * 5e-3**2 * 12e-3 * 1e6  # mg
    assert hot["mass_mg"] <= mass + 1e-6 and hot["al_mg"] <= D.WT_AL * mass + 1e-6
    assert hot["T_top"] <= hot["T_boil"] + 1e-6 and hot["T_spot"] <= hot["T_boil"] + 1e-6
    off, one = run(currents=(0.0,) * 4), run(currents=(115.0, 0.0, 0.0, 0.0))
    assert off["superheat"] == 0.0 and off["volts"] == 0.0 and off["u_M"] == 0.0 and off["T_top"] < 400.0
    assert one["superheat"] >= 0.0


def test_current_for_full_melt_falls_with_arc_time_and_is_inside_the_bracket():
    """The current per electrode that melts a 25 cm3 button through does not rise with the arc time (a longer arc can
    only add heat; cooling after arc-off cannot raise the melt fraction) and is set by the physics, not by the
    bisection bracket. Independent check: at the returned current the button melts through, 5 % below it it does not."""
    vol, lo, hi = 25e-6, D.I_BOUNDS[0], D.I_BOUNDS[1]
    I = [float(D.current_for_full_melt(NOM, vol, t, n=16)) for t in (5.0, 30.0, 120.0)]
    assert all(lo + 1.0 < x < hi - 1.0 for x in I[1:]), I
    assert I[0] >= I[1] - 0.5 and I[1] >= I[2] - 0.5, I
    assert I[0] > I[2] + 1.0, I  # a 5 s arc needs clearly more current than a 120 s one
    if I[0] >= hi - 1.0:  # no current in the bracket melts through in 5 s: then the top of the bracket must not either
        assert float(D.predict(NOM, currents=(hi,) * 4, volume=vol, t_on=5.0, t_end=35.0, n=16)["skull_min"]) > D.FULL
    skull = lambda c: float(D.predict(NOM, currents=(c,) * 4, volume=vol, t_on=30.0, t_end=60.0, n=16)["skull_min"])
    assert skull(I[1] * 1.01) <= D.FULL < skull(I[1] * 0.95)


# Two inputs from inside the prior at which the bottom cell melts within one step. Plain Newton steps go back and forth across
# the melting range without end (first) or need more than 6 sweeps (second); 6 of them leave 1730 K and 122 K
STIFF = [(189.5, 4, 5.51e-7, dict(h=551.0, qa=1.25, width=1.06, eta=0.854, emissivity=0.299, tilt=44.7, gap=0.00493, r_tip=0.00544, pressure=63600.0,
                                  film=0.00265, spot=1.0, h_liquid=73700.0, nu=11.2, chi=0.406)),
         (173.3, 3, 5.35e-7, dict(h=2670.0, qa=0.728, width=1.24, eta=0.885, emissivity=0.268, tilt=39.4, gap=0.00748, r_tip=0.00406, pressure=88400.0,
                                  film=0.000393, spot=0.812, h_liquid=80000.0, nu=15.9, chi=0.602))]


@pytest.mark.parametrize("amps,electrodes,volume,p", STIFF)
def test_every_step_is_solved_when_the_bottom_cell_melts_within_one(amps, electrodes, volume, p):
    f = lambda x: D.predict(dict(p, h_liquid=p["h_liquid"] * jnp.exp(x)), currents=(amps,) * electrodes + (0.0,) * (4 - electrodes), volume=volume, **KW)
    assert float(f(0.0)["residual"]) < 1e-6
    hearth = lambda x: f(x)["P_hearth"]
    fd = (hearth(1e-5) - hearth(-1e-5)) / 2e-5
    assert np.isclose(float(jax.grad(hearth)(0.0)), float(fd), rtol=1e-4)


def test_an_unsolved_step_gives_nan_and_no_number(monkeypatch):
    """No input of the prior is known to need it, so the cap on the sweeps is lowered."""
    from alloybot import schedule as S

    monkeypatch.setattr(D, "NEWTON", 1)
    jax.clear_caches()  # the cap is fixed when the column is compiled
    out = D.predict(NOM, t_on=5.0, t_end=7.0, n=16)
    assert all(np.isnan(float(out[k])) for k in ("melt", "skull_min", "t_full", "t_full_or_ton", "melts_fully", "T_top", "P_hearth", "al_mg", "boils"))
    times = S.arc_times({k: jnp.stack([v, v]) for k, v in NOM.items()}, 3.4e-6, 115.0)
    monkeypatch.undo()
    jax.clear_caches()
    assert np.isnan(times).all() and np.isnan(S.quantile(times, 0.5))
    assert np.isnan(float(D.edge(lambda x: jnp.nan, 1.0, 2.0)))


def test_a_crossing_counts_only_before_an_unsolved_step():
    t, nan = jnp.arange(4.0), jnp.nan
    cross = lambda *x: float(D.first_crossing(t, jnp.array(x), 1.0))
    assert cross(0.0, 0.5, 1.5, nan) == 1.5 and np.isnan(cross(0.0, 0.5, nan, nan)) and cross(0.0, 0.2, 0.4, 0.6) == np.inf


def test_values_at_arc_off_do_not_jump_with_the_arc_time():
    """A step ends at arc-off; read after a step with the arc on for a part, the hearth power is too low."""
    out = [D.predict(NOM, volume=3.4e-6, t_on=t, t_end=40.0, n=16) for t in (19.8, 19.9, 20.0, 20.1)]
    for k in ("P_hearth", "T_top", "T_spot", "melt"):
        v = np.array([float(o[k]) for o in out])
        assert np.ptp(v) < 1e-3 * v.mean(), (k, v)


@pytest.mark.parametrize("t_on", [3.93, 6.9])
def test_values_at_arc_off_have_their_derivative_in_the_arc_time(t_on):
    f = lambda t: jnp.stack([D.predict(NOM, volume=3.4e-6, t_on=t, t_end=40.0, n=16)[k] for k in ("melt", "P_hearth", "T_top", "T_cool10")])
    slope, h = np.asarray(jax.jvp(f, (t_on,), (1.0,))[1]), 1e-5
    assert slope == pytest.approx(np.asarray(f(t_on + h) - f(t_on - h)) / (2 * h), rel=1e-3) and (np.abs(slope) > 0).all()


def test_values_at_arc_off_are_continuous_across_the_step_ends():
    """The state is. The hearth power takes the conductivity at the start of the step, so it jumps by that time error (0.5 W
    here), which falls with the step; read after a step cut by arc-off it was hundreds of watts off."""
    f = jax.jit(jax.vmap(lambda t: jnp.stack([D.predict(NOM, volume=3.4e-6, t_on=t, t_end=40.0, n=16)[k] for k in ("melt", "T_top", "P_hearth")])))
    ends = np.cumsum(D.time_grid(40.0))
    ends = ends[(ends > 6.0) & (ends < 8.0)]
    assert (np.abs(f(ends + 3e-6) - f(ends - 3e-6)).max(0) < [1e-4, 0.1, 5.0]).all()


@pytest.mark.parametrize("t_on", [0.0, 1e-5, 2e-3, 12.0, 40.0 - 1e-9, 40.0, 1e9])
def test_every_step_has_a_length(t_on):
    d = np.asarray(D.arc_steps(t_on, 40.0))
    assert d.min() > 0.9e-6 and d.sum() == pytest.approx(40.0, abs=2e-6)
    ends = np.cumsum(d)
    assert not 1e-4 <= t_on <= 40.0 or np.abs(ends - t_on).min() < 1e-9
    assert all(np.isfinite(float(v)) for k, v in D.predict(NOM, volume=3.4e-6, t_on=t_on, t_end=40.0, n=16).items() if k in ("melt", "P_hearth", "T_top", "T_cool10"))
