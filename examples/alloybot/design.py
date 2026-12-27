"""Reduced model of an AlloyBot button for design studies: milliseconds per evaluation, differentiable in every input.

Pieces, each taken from the rest of the package rather than rewritten:
- anode heat and voltage per electrode: a two-parameter fit to the arc-model runs in results/arc (``arc_fit``), and the
  radial spread of the anode heat fitted to the 4 x 115 A anode map (``spread_fit``);
- button shape: the Young-Laplace drop of ``pool.sessile_drop`` (150 degree contact angle), tabulated once;
- properties, evaporation and boiling: ``metal.P``, ``metal.evaporation``, ``metal.VAPOUR``;
- flow estimates: the closed forms of ``theory`` (Marangoni speed and superheat, merged-spot Lorentz speed, mixing time),
  evaluated with jax.numpy.
The heat balance is that of ``pool.heat_balance`` (top flux minus radiation and evaporation, side radiation, a well-mixed
liquid, a solid skull and the contact conductance), made transient on a 1-D column in height with an enthalpy method
and implicit steps (``pool.heat_balance`` has Python branches and a bisection and cannot be traced). Radiation,
evaporation and the two-state contact follow ``metal.radiation``, ``metal.evaporation`` and ``pool.Pool``. Liquid convection enters as a conductivity multiplier ``NU``
fitted to one 3-D pool run (furnace_edge_base_n24) and checked against the others (results/design/validation.md).
Regenerate everything with ``python examples/alloybot/design_study.py``.
"""
import inspect
import json
import types
from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import i0e, ndtr

from meltax import metal as M
from meltax import pool as P
from meltax import theory
from meltax.surface import zsolve

jax.config.update("jax_enable_x64", True)
RES = Path(__file__).resolve().parents[2] / "results"  # outputs of the studies, not tracked

_g = dict(vars(theory), np=jnp)  # theory's one-line formulas with jax.numpy, so they trace and differentiate
for _k, _f in list(_g.items()):
    if inspect.isfunction(_f) and _f.__module__ == theory.__name__:
        _g[_k] = types.FunctionType(_f.__code__, _g, _k, _f.__defaults__)
TH = types.SimpleNamespace(**{k: f for k, f in _g.items() if inspect.isfunction(f)})

V = M.V
FLIP_CAP = 20.0  # compartment estimate of melts to homogeneity beyond this is reported as not reached (inf)
WT_AL = M.WT["Al"][0] / 100.0  # nominal Al mass fraction of Ti-6Al-4V
FULL = 1.0e-3  # m: the button counts as melted through once its solid skull is this thin or thinner. 1 mm is k_sol / h_liquid
# (24.6 W/mK over 2.9e4 W/m2K, the nominal liquid contact): below it the contact, not the skull, carries the resistance to
# the hearth. The skull is measured from the base face up (``skull_face``); a threshold on the melt fraction (formerly 0.965) moved with the grid, 1 mm is resolved by
# the 16-cell column (cells 0.67-0.77 mm for 3.4-25 cm3). Mirrored in web.js (D.dsn.FULL).
NEWTON = 50  # cap on the Newton sweeps of an implicit step, which stops after a Newton step below 1e-6 K (3 sweeps on average, 9 at most in 1000 random runs)
CUT = 4  # parts of each time step of ``time_grid``. Uncut steps make the time to melt 3.4 cm3 through 3 % longer (median of 64 draws of the
# priors at 115 A, against 16 parts), 4 parts 0.4 % or less
UNSOLVED = 1e-3  # K: a step with a larger residual (the 'residual' column of the history) gives nan from there on
NU_FILE = RES / "design" / "nu.json"  # liquid conductivity multiplier standing in for convection, fitted by examples/alloybot/design_study.py
NU = json.loads(NU_FILE.read_text())["nu"] if NU_FILE.exists() else 3.0  # 3.0: the fit of 2026-12
DROP_VOLUMES = np.array([0.5, 1.0, 2.0, 3.4, 5.0, 7.0, 10.0, 14.0, 20.0, 25.0, 35.0, 50.0]) * 1e-6

# ---------------------------------------------------------------- unknown inputs and their priors
# name: (low, high, kind, source). kind "log" is log-uniform, "lin" uniform. Each enters through a standard normal z
# (Gaussian copula) so the Fisher analysis works in z.
PRIOR = {
    "h": (3e2, 1e4, "log", "solid-contact (skull on copper) conductance W/m2K: 1e3-1e4 after solid contact, Wang & Matthys OSTI 462604 [abstract]; 300 VAR ingot bottom, arXiv:cond-mat/0506314"),
    "qa": (0.6, 1.4, "lin", "anode heat per ampere relative to the fit to the time-accurate arc runs: converged sensitivity runs spread -24/+6 % about the reference run, and the arc model under-predicts jet momentum by about half and the anode heat-flux width by 25-55 % against measurements (results/arc/README.md), so the range is widened beyond the run-to-run spread [assumed] (results/design/arc_fit.md)"),
    "width": (0.9, 1.7, "lin", "radius multiplier of the anode heat-flux Gaussians: the arc model's flux sigma is 25-55 % below Tsai & Eagar's measurements (results/arc/README.md) [assumed range]"),
    "eta": (0.62, 0.92, "lin", "anode share of the electrical power: 0.77 +- 0.07 GTA calorimetry review, Stenbacka 2013; 0.8-0.9 to water-cooled Cu, Wilkinson & Milner 1960"),
    "emissivity": (*M.P["emissivity_liquid"][1:3], "lin", "liquid emittance, metal.P['emissivity_liquid'] range (Mohr et al. 2020 Fig. 4b); the solid keeps metal.V['emissivity'] = 0.39"),
    "tilt": (25.0, 45.0, "lin", "electrode angle from vertical, deg: 35 from the AlloyBot photographs [estimate]"),
    "gap": (3e-3, 8e-3, "lin", "tip height above the melt, m [assumed]"),
    "r_tip": (4e-3, 8e-3, "lin", "radius of the tip circle, m: 6 mm from the photographs [estimate]"),
    "pressure": (0.5e5, 1.05e5, "lin", "argon pressure, Pa [assumed: arc melters back-fill to 0.5-1 bar]"),
    "film": (0.3e-3, 3e-3, "log", "argon diffusion film over the melt, m [assumed, order of magnitude; metal.evaporation]"),
    "spot": (0.8, 1.25, "lin", "spot superheat over the boundary-layer closure theory.marangoni_superheat [assumed +-20 %]; the 3-D 1.2-1.7 came from an under-resolved surface"),
    "h_liquid": (1e4, 1e5, "log", "liquid-contact conductance W/m2K (no skull): 1e4-1e5 liquid on a cold metal substrate, Wang & Matthys OSTI 462604 [abstract]"),
    "nu": (3.0, 30.0, "log", "effective liquid conductivity multiplier: 3 fits the 3-D runs; it also absorbs model discrepancy (no separate discrepancy term) [assumed range]"),
    "chi": (0.3, 0.8, "lin", "share of the non-anode arc power that reaches the electrode cooling water [assumed]"),
}
NAMES = tuple(PRIOR)
POSTERIOR_FILE = RES / "design" / "posterior.json"  # the one record of the posterior (examples/alloybot/design_study.py ensemble)
NOMINAL = dict(h=1e3, h_liquid=3e4, nu=NU, qa=1.0, width=1.0, eta=0.77, emissivity=V["emissivity_liquid"], tilt=35.0, gap=5e-3, r_tip=6e-3, pressure=101325.0, film=1e-3, spot=1.0, chi=0.55)
# nominal = posterior median of the inputs the published observations constrain. Without a posterior file: the medians of the
# 2048-member study of 2026-12-12 under the arc heat law of arc_fit below (fit to the opening-condition runs, 4 x 80 and
# 4 x 115 A). One of its observations, melt-through of 3.4 cm3 within 120 s at 4 x 115 A, has an assumed current and time.
NOMINAL.update({k: v["p50"] for k, v in json.loads(POSTERIOR_FILE.read_text())["params"].items() if k in ("h", "h_liquid", "nu", "qa", "film", "width")}
               if POSTERIOR_FILE.exists() else dict(h=1314.2723005819469, qa=0.9987869454904141, width=1.3033691248738253,
                                                    film=0.0010003082480206954, h_liquid=31587.33093100212, nu=11.241695692209298))


def from_unit(u):
    """Parameters from uniform variates u in [0, 1]^d (dict of arrays)."""
    out = {}
    for i, (k, (lo, hi, kind, _)) in enumerate(PRIOR.items()):
        out[k] = lo * (hi / lo) ** u[..., i] if kind == "log" else lo + (hi - lo) * u[..., i]
    return out


def from_z(z):
    """Parameters from standard normals z (the copula used for gradients and the Fisher matrix)."""
    return from_unit(jnp.clip(ndtr(z), 1e-12, 1 - 1e-12))


# ---------------------------------------------------------------- arc calibration
MAPS = RES / "design" / "arc_maps" / "opening"  # time-mean anode maps of the opening-condition runs (cc6da5e; totals.json)
EARLIER = RES / "design" / "arc_maps" / "earlier_solver"  # the same of the earlier solver (2026-12-04, before a145191)
SPOT_MIN = 0.9e-3  # smallest radius of the narrow Gaussian: the arc model's single-arc flux sigma is 0.9-2.7 mm (Tsai-Eagar
# measured 1.7-3.6 mm); the time-mean furnace map otherwise fits its peak with a 0.3 mm spike carrying 4 % of the heat
# Fitted runs: the four-arc furnace at 80 and 115 A per electrode, 0.2 mm. The 4 x 150 A and 0.14 mm runs stopped (results/arc/README.md),
# so currents above 115 A per electrode are an extrapolation. The 460 A single arc is a different geometry and is shown as a check only.
FIT_RUNS = ("alloybot_4x115_200um_opening", "alloybot_4x80_200um_opening")
CHECK_RUNS = ("single460_200um_opening",)
RECORDS = {"alloybot_4x115_200um_opening": "alloybot_4x115_200um_min_time0.045", "alloybot_4x80_200um_opening": "alloybot_4x80_200um_min_time0.045",
           "single460_200um_opening": "single460_200um_local_time0_min_time0.045"}  # run records in results/arc/perlmutter/opening


def arc_dir():
    """Where the furnace arc run records are read from (their time-mean anode maps are in MAPS)."""
    return RES / "arc" / "perlmutter" / "opening"


def _arc_rows(stems=FIT_RUNS):
    """(per-electrode currents, anode heat W, voltage, label) of the arc runs: time-mean anode heat (electron + conduction
    mean maps, radiation map at the last instant) from arc_maps/opening/totals.json."""
    tot = json.loads((MAPS / "totals.json").read_text())
    rows = []
    for stem in stems:
        s = json.loads((arc_dir() / f"{RECORDS[stem]}.json").read_text())["scalars"]
        I = [e["current"] for e in s.get("electrodes", [])] or [s["current_anode"]]
        rows.append((I, tot[stem]["heat"], s["volts"], stem))
    return rows


def arc_spread():
    """Spread of the time-mean 4 x 115 A anode heat over the converged sensitivity runs of the earlier solver
    (arc_maps/earlier_solver/totals.json): W/A of each run divided by that of its reference run (0.2 mm, anode 2500 K).
    Diverged and not-converged runs are excluded. No sensitivity runs exist yet for the opening-condition solver."""
    tot = json.loads((EARLIER / "totals.json").read_text())
    ref = tot["alloybot_4x115_200um_t_anode2500"]["heat"]
    skip = ("140um_t_anode1000", "140um_t_anode2000", "gap0.0", "stir", "3x115")
    return {k: v["heat"] / ref for k, v in tot.items() if not any(x in k for x in skip)}


@lru_cache(maxsize=1)
def arc_fit():
    """Anode heat per ampere of one electrode, q(I) = q115 (I/115 A)^b (gap/5 mm)^g, least squares in the logarithm over
    FIT_RUNS (multi-electrode runs enter through their totals); g from the earlier 4 x 115 A runs at gaps of 3, 5 and
    8 mm (results/arc/earlier). The arc model's voltage is not used: it is 20-27 % below Hsu et al.'s."""
    if not (MAPS / "totals.json").exists():  # the fit of 2026-12 to the opening-condition runs (rows and checks not kept)
        return dict(q115=11.408478262646717, bq=-0.2345510157050575, gap_q=0.07794806262111414, rms_q=1.994078644586591e-09, rows=[], checks=[])
    from scipy.optimize import least_squares

    rows = _arc_rows()
    res = lambda p, rows=rows: [np.log(sum(i * np.exp(p[0]) * (i / 115.0) ** p[1] for i in I) / Q) for I, Q, _, _ in rows]
    q = least_squares(res, [np.log(11.0), 0.05]).x
    Qg = {g: (lambda s: s["anode_power_electron"] + s["anode_power_conduction"] + s["anode_power_radiation"])(
        json.loads((RES / "arc" / "earlier" / f"alloybot_4x115_250um{t}.json").read_text())["scalars"]) for g, t in ((3e-3, "_gap0.003"), (5e-3, ""), (8e-3, "_gap0.008"))}
    r = np.array(res(q))
    chk = _arc_rows(CHECK_RUNS)
    return dict(q115=float(np.exp(q[0])), bq=float(q[1]), gap_q=float(np.polyfit(np.log(list(Qg)), np.log(list(Qg.values())), 1)[0]),
                rms_q=float(np.sqrt(np.mean(r**2))), rows=[(row[3], row[0], row[1], float(e)) for row, e in zip(rows, r)],
                checks=[(row[3], row[0], row[1], float(e)) for row, e in zip(chk, res(q, chk))])


def captured(R, r_foot, sigma, n=48):
    """Fraction of a unit Gaussian of radius sigma centred r_foot off axis that lands on r < R (pool.captured_fraction,
    in closed form along the radius: the azimuthal integral is the Bessel function I0)."""
    x, w = np.polynomial.legendre.leggauss(n)
    r = 0.5 * R * (x + 1.0)
    s2 = sigma**2
    return 0.5 * R * jnp.sum(w * r / s2 * jnp.exp(-((r - r_foot) ** 2) / (2 * s2)) * i0e(r * r_foot / s2))


@lru_cache(maxsize=1)
def spread_fit(stem=None):
    """Anode heat of one spot as a two-Gaussian mixture (weight w on radius s1, the rest on s2), fitted to the fraction of
    the arc-model anode heat inside radius R (2-17 mm, feet at 2.5 mm) and to the peak flux of the map. Returns w, s1,
    s2, the rms misfit of the fraction and the peak flux of the map and of the fit."""
    if not (MAPS / f"{stem or FIT_RUNS[0]}.npz").exists():  # the fit of 2026-12 to the 4 x 115 A map
        return dict(w=0.1810767515486531, s1=0.0009000000000000001, s2=0.006722213526324518, rms=0.11155352302400136, peak_map=55773592.0, peak_fit=50463286.08049252)
    from scipy.optimize import least_squares

    d = np.load(MAPS / f"{stem or FIT_RUNS[0]}.npz")
    q = d["anode_q_mean"].astype(float)
    X, Y = np.meshgrid(d["x"], d["y"], indexing="ij")
    dA = np.gradient(d["x"])[:, None] * np.gradient(d["y"])[None, :]
    Rs, Q1 = np.linspace(2e-3, 17e-3, 16), (q * dA).sum() / 4
    F = np.array([(q * dA)[np.hypot(X, Y) <= R].sum() for R in Rs]) / (4 * Q1)
    peak = lambda p: Q1 * (p[0] / p[1] ** 2 + (1 - p[0]) / p[2] ** 2) / (2 * np.pi)
    with jax.ensure_compile_time_eval():
        model = lambda p: np.array([p[0] * captured(R, 2.5e-3, p[1]) + (1 - p[0]) * captured(R, 2.5e-3, p[2]) for R in Rs])
        p = least_squares(lambda p: np.r_[model(p) - F, np.log(peak(p) / q.max())], [0.7, 1.5e-3, 6e-3], bounds=([0, SPOT_MIN, 1e-3], [1, 5e-3, 3e-2])).x
        rms = float(np.sqrt(np.mean((model(p) - F) ** 2)))
    return dict(w=float(p[0]), s1=float(p[1]), s2=float(p[2]), rms=rms, peak_map=float(q.max()), peak_fit=float(peak(p)))


@lru_cache(maxsize=1)
def drop_table():
    """Height of the 150-degree Young-Laplace drop against volume (pool.sessile_drop), cached in results/design."""
    f = RES / "design" / "drop_table.json"
    if f.exists():
        t = json.loads(f.read_text())
        if np.allclose(t["volume"], DROP_VOLUMES):
            return np.array(t["volume"]), np.array(t["height"])
    from meltax import pool as P

    H = np.array([P.sessile_drop(float(v))["height"] for v in DROP_VOLUMES])
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(volume=DROP_VOLUMES.tolist(), height=H.tolist(), source="pool.sessile_drop, theta 150 deg")))
    return DROP_VOLUMES, H


def button(volume):
    """Equivalent cylinder (R, H) of a drop button: the drop height and the radius that keeps the volume."""
    vol, H = drop_table()
    h = jnp.interp(jnp.log(volume), jnp.log(vol), H)
    return jnp.sqrt(volume / (jnp.pi * h)), h


# ---------------------------------------------------------------- arc -> button
def foot_radius(p):
    """Radius of the arc feet: the rod axis continued from the tip to the surface (pool.electrodes)."""
    return jnp.abs(p["r_tip"] - p["gap"] * jnp.tan(jnp.deg2rad(p["tilt"])))


def arc(currents, p, R):
    """Per-electrode anode heat (W), voltage (V), landed heat on a button of radius R (W), peak flux per spot (W/m2),
    and the electrode-water power (W). Zero current gives zero heat; the per-ampere laws are evaluated at >= 1 A.
    ``p`` may carry another heat law than arc_fit's and spread_fit's: q115, bq and w_spot."""
    fit, spread = arc_fit(), spread_fit()
    a = dict(fit, **{k: p[k] for k in ("q115", "bq") if k in p})
    s = dict(spread, w=p.get("w_spot", spread["w"]))
    I = jnp.asarray(currents, float)
    Ic = jnp.maximum(I, 1.0)
    gq = (p["gap"] / 5e-3) ** a["gap_q"]
    Q = I * a["q115"] * (Ic / 115.0) ** a["bq"] * gq * p["qa"]
    volts = Q / jnp.maximum(I, 1e-12) / p["eta"]
    rf = foot_radius(p)
    s1, s2 = s["s1"] * p.get("width", 1.0), s["s2"] * p.get("width", 1.0)
    land = s["w"] * captured(R, rf, s1) + (1 - s["w"]) * captured(R, rf, s2)
    qpk = Q * s["w"] / (2 * jnp.pi * s1**2)
    return dict(Q=Q, volts=volts, landed=jnp.sum(Q) * land, q_peak=qpk, electrode=p["chi"] * jnp.sum(Q) * (1 / p["eta"] - 1), foot=rf, capture=land)


def t_boil(pressure):
    """Temperature at which the summed partial pressures of metal.VAPOUR reach ``pressure`` (Newton in 1/T)."""
    f = lambda T: jnp.log(sum(act * 10.0 ** (A + B / T) for A, B, _, act in M.VAPOUR.values())) - jnp.log(pressure / 101325.0)
    T = 3500.0 + 0 * pressure
    for _ in range(8):
        T = T - f(T) / jax.grad(lambda t: f(t).sum())(T)
    return T


def evap(T, p):
    """Al and total mass flux (kg/m2/s) and heat flux (W/m2) by metal.evaporation (Stefan flow, boiling pin)."""
    m, q = M.evaporation(T, p["film"], p=p["pressure"])
    return m["Al"], sum(m.values()), q


# ---------------------------------------------------------------- transient column
_sp = lambda x, w=3.0: w * jnp.logaddexp(0.0, x / w)  # softplus, w kelvin wide


def melt_fraction(T):
    """Liquid fraction, linear over the mushy range of metal.V with corners rounded over ~3 K (pool.Pool.thermo)."""
    return (_sp(T - V["T_sol"]) - _sp(T - V["T_liq"])) / (V["T_liq"] - V["T_sol"])


def enthalpy(T):
    """Specific enthalpy of pool.Pool (solid cp_sol T, linear mushy range, liquid cp_liq) with the same rounded corners."""
    hl = V["cp_sol"] * V["T_sol"] + V["latent"] + 0.5 * (V["cp_sol"] + V["cp_liq"]) * (V["T_liq"] - V["T_sol"])
    return V["cp_sol"] * T + (hl - V["cp_sol"] * V["T_liq"]) * melt_fraction(T) + (V["cp_liq"] - V["cp_sol"]) * _sp(T - V["T_liq"])


def time_grid(t_end, dt0=2e-3, growth=1.06, dt_max=0.25, cut=CUT):
    """Steps growing geometrically from dt0 to dt_max, then constant, summing to t_end; each is divided into ``cut`` equal ones."""
    d = [dt0]
    while sum(d) < t_end:
        d.append(min(d[-1] * growth, dt_max))
    d = np.array(d)
    d[-1] -= sum(d) - t_end
    return np.repeat(d[d > 1e-12] / cut, cut)


def arc_steps(t_on, t_end, cut=CUT):
    """The steps of ``time_grid`` with one more step end, at ``t_on``: the arc is on for whole steps only, and the state at arc-off is
    that of a step, continuous in t_on and with its derivative. Step ends closer to t_on than 1e-6 s are moved that far away."""
    end = jnp.cumsum(jnp.asarray(time_grid(t_end, cut=cut)))
    x = jnp.clip(t_on, 1e-4, end[-1])
    end = jnp.where(end < x, jnp.minimum(end, x - 1e-6), jnp.maximum(end, x + 1e-6))
    return jnp.diff(jnp.sort(jnp.append(end, x)), prepend=0.0)


def current_scale(ratios, t_on, exponent, t_end, cut=CUT):
    """``scale`` of ``column`` for a current with equal pieces over the arc time ``t_on``: ``ratios`` to the reference current,
    raised to ``exponent``, averaged over the part of each step with the arc on. Zero after ``t_on``."""
    hi = jnp.cumsum(arc_steps(t_on, t_end, cut))
    lo = jnp.concatenate([jnp.zeros(1), hi[:-1]])
    edges = jnp.linspace(0.0, 1.0, len(ratios) + 1) * t_on
    overlap = jnp.maximum(0.0, jnp.minimum(hi[:, None], edges[1:]) - jnp.maximum(lo[:, None], edges[:-1]))
    on = jnp.sum(overlap, axis=1)
    return jnp.where(on > 1e-9, overlap @ ratios**exponent / jnp.where(on > 1e-9, on, 1.0), 0.0)  # 1e-9 s: rounding of the step ends


@partial(jax.jit, static_argnames=("t_end", "n", "cut"))
def column(R, H, power, q_peak, n_spots, a_spot, t_on, p, t_end=150.0, n=32, T0=300.0, nu=None, scale=1.0, cut=CUT):
    """Transient 1-D balance of a cylinder button (radius R, height H) under ``power`` W landed while t < t_on.

    Cells in height, temperature as the unknown with the enthalpy of ``enthalpy``; implicit Euler, conductivity taken at
    the start of each step, Newton on the tridiagonal Jacobian, differentiated at the solution (``jax.lax.custom_root``). Liquid conductivity is nu * k_liq
    (convection); the top radiates and evaporates at the cell temperature, and the ``n_spots`` spots of radius a_spot at
    the Marangoni superheat, pinned at the boiling point where the excess would exceed it (the boiling-limited
    evaporation of metal.evaporation takes the rest); radiation by metal.radiation with the liquid emittance p["emissivity"]; the side radiates per
    cell; the base sees h, rising to p["h_liquid"] with the melted share of the base face (pool.contact_face), plus the seat resistance. ``scale`` (one number or
    one per step of arc_steps(t_on, t_end, cut)) multiplies power and q_peak, for a current that changes in time; steps with ``scale == 0`` have zero spot
    superheat (dTs = 0). Returns one row per step (KEYS)."""
    nu = NU if nu is None else nu
    dz, A, rho, Tw = H / n, jnp.pi * R**2, V["rho"], V["T_water"]
    alpha, nu_k = V["k_liq"] / (rho * V["cp_liq"]), V["mu"] / rho

    def superheat(qpk):  # of the spots over the top cell, under a peak flux qpk
        uM = TH.marangoni_speed(V["dgamma_dT"], qpk, V["mu"], V["k_liq"], nu_k, alpha)
        return p["spot"] * TH.marangoni_superheat(qpk, a_spot, uM, V["k_liq"], alpha)

    cover = jnp.minimum(n_spots * jnp.pi * a_spot**2 / A, 1.0)

    def kcell(T):
        ks = V["k_300"] + (V["k_sol"] - V["k_300"]) * jnp.clip((T - 300.0) / (V["T_sol"] - 300.0), 0, 1)
        return ks + melt_fraction(T) * (nu * V["k_liq"] - ks)

    Tb = t_boil(p["pressure"])
    vr = dict(V, emissivity=p.get("emissivity_solid", V["emissivity"]), emissivity_liquid=p["emissivity"])
    rad = lambda T: M.radiation(T, vr)  # phase-dependent emittance (and lid, if metal.V has one)

    def spots(Tref, dTs):  # radiation, evaporation heat, Al and total mass flux, temperature of the spots, from the top cell
        Tp = -_sp(-(Tref[-1] + jnp.clip(melt_fraction(Tref[-1]), 0, 1) * dTs - Tb), 10.0) + Tb  # pinned at boiling (soft min)
        al, m, e = evap(Tp, p)
        return rad(Tp), e, al, m, Tp

    def losses(T, sp):  # per unit top area; the spot part ``sp`` is taken at the start of the step (it is stiff near boiling)
        al0, m0, e0 = evap(T[-1], p)
        mix = lambda x0, x1: (1 - cover) * x0 + cover * x1
        return mix(rad(T[-1]), sp[0]), mix(e0, sp[1]), mix(al0, sp[2]), mix(m0, sp[3]), sp[4]

    seat, melting = p.get("R_seat", V.get("R_seat", 0.0)), V["T_liq"] - V["T_sol"]

    def hearth(T0, k0):  # temperature of the base face and heat flux into the hearth
        g = 2 * k0 / dz
        if "h_liquid" in p:
            return P.contact_face(T0, g, p["h"], p["h_liquid"], seat, V["T_sol"], melting, Tw)[1:3]
        q = (T0 - Tw) / (1 / p["h"] + seat + 1 / g)
        return T0 - q / g, q

    def rhs(T, k, on, sp, s=1.0):  # net heat into each cell per unit top area, W/m2; k lagged one step, contact state implicit
        kf = 2 * k[1:] * k[:-1] / (k[1:] + k[:-1])
        F = -kf * (T[1:] - T[:-1]) / dz  # upward flux through internal faces
        top, ev, *_ = losses(T, sp)
        base = hearth(T[0], k[0])[1]
        side = rad(T) * 2 * dz / R
        net = jnp.concatenate([-F, jnp.zeros(1)]) + jnp.concatenate([jnp.zeros(1), F]) - side
        return net.at[-1].add(on * s * power / A - top - ev).at[0].add(-base), base, side

    idx = jnp.arange(n)

    def step(carry, inputs):
        T0_, t = carry
        dt, s = inputs
        dTs = jnp.where(s > 0.0, superheat(jnp.max(q_peak) * jnp.where(s > 0.0, s, 1.0) + 1.0), 0.0)
        on = jnp.clip((t_on - t) / dt, 0.0, 1.0)  # share of the step with the arc on (differentiable in t_on)
        k, h0, sp = kcell(T0_), enthalpy(T0_), spots(T0_, dTs)
        res = lambda T: rho * dz * (enthalpy(T) - h0) / dt - rhs(T, k, on, sp, s)[0]
        def solve(f, y):  # x of f(x) = y for a linear tridiagonal f
            cols = jnp.stack([f((idx % 3 == c).astype(float)) for c in range(3)])
            pick = lambda off: cols[(idx + off) % 3, idx]  # J[i, i+off] sits in the column coloured (i+off) % 3
            return zsolve(y, pick(-1), pick(0), pick(1))

        def newton(f, T):
            """The enthalpy and the hearth contact of a cell are steep between T_sol and T_liq and flat outside. A plain step
            from one flat side lands on the other and back, without end; so a cell stops at each of the two on its way, and the lowest
            cell also where the base face reaches them."""
            at = lambda x, h: x + (x - Tw) / (1 / h + seat) * 0.5 * dz / k[0]  # the lowest cell when the face is at x
            stops = jnp.broadcast_to(jnp.array([V["T_sol"], V["T_liq"], jnp.inf, jnp.inf])[:, None], (4, n))
            if "h_liquid" in p:
                stops = stops.at[2:, 0].set(jnp.stack([at(V["T_sol"], p["h"]), at(V["T_liq"], p["h_liquid"])]))

            def sweep(c):
                T, _, i = c
                r, J = jax.linearize(f, T)
                dT = -solve(J, r)
                lo = jnp.max(jnp.where(stops < T, stops, -jnp.inf), axis=0)
                hi = jnp.min(jnp.where(stops > T, stops, jnp.inf), axis=0)
                return jnp.clip(T + jnp.clip(dT, -500.0, 500.0), lo, hi), jnp.max(jnp.abs(dT)), i + 1
            return jax.lax.while_loop(lambda c: (c[1] > 1e-6) & (c[2] < NEWTON), sweep, (T, jnp.inf, 0))[0]

        T = jax.lax.custom_root(res, T0_, newton, solve)
        err = jnp.max(jnp.abs(res(T))) * dt / (rho * dz * V["cp_liq"])  # left-over residual in kelvin
        T = jnp.where(err < UNSOLVED, T, jnp.nan)
        f = jnp.clip(melt_fraction(T), 0, 1)
        _, base, side = rhs(T, k, on, sp, s)
        rad, ev, al, mt, _ = losses(T, sp)
        cells = jnp.sum(1 - f) * dz
        face = P.solid_layer(T, hearth(T[0], k[0])[0], jnp.full(n, dz), jnp.full(n - 1, dz), V["T_sol"], melting, V, nu * V["k_liq"]) if "h_liquid" in p else cells
        Tp = spots(T, dTs)[4]
        out = jnp.stack([t + dt, jnp.mean(f), cells, T[-1], Tp, rad * A, ev * A, base * A, jnp.sum(side) * A, al * A, mt * A,
                         jnp.sum(f * T) / jnp.maximum(jnp.sum(f), 1e-9), on, err, rho * dz * A * jnp.sum(enthalpy(T)), face])
        return (T, t + dt), out

    steps = arc_steps(t_on, t_end, cut)
    _, hist = jax.lax.scan(step, (jnp.full(n, T0), jnp.zeros(())), (steps, jnp.broadcast_to(scale, steps.shape)))
    return hist


KEYS = ("t", "melt", "skull", "T_top", "T_spot", "P_rad", "P_evap", "P_hearth", "P_side", "al_rate", "mass_rate", "T_liquid", "on", "residual", "energy", "skull_face")


def first_crossing(t, x, level):
    """First time x(t) reaches ``level``, linearly interpolated between steps; inf if it never does, nan if it does not
    before a step that was not solved (nan)."""
    above = x >= level
    i = jnp.argmax(above)
    i0 = jnp.maximum(i - 1, 0)
    frac = jnp.clip((level - x[i0]) / jnp.where(x[i] > x[i0], x[i] - x[i0], 1.0), 0.0, 1.0)
    return jnp.where(jnp.any(above), jnp.where(i > 0, t[i0] + frac * (t[i] - t[i0]), t[0]), jnp.where(jnp.any(jnp.isnan(x)), jnp.nan, jnp.inf))


def summarize(hist, t_on, volume, qpk, T_boil=None):
    """Scalar outputs of one cycle from a ``column`` history. Losses are capped at what the button holds, surface
    temperatures at the boiling point (``boils`` flags where the cap acts), superheat is zero without liquid. All are nan if a
    step of the column was not solved."""
    H = dict(zip(KEYS, hist.T))
    dt = jnp.diff(jnp.concatenate([jnp.zeros(1), H["t"]]))
    i_on = jnp.maximum(jnp.sum(H["on"] > 0.5) - 1, 0)  # "at arc-off": the step that ends there (arc_steps)
    at = lambda k: H[k][i_on]
    mass, w_al = V["rho"] * volume, WT_AL
    lost = jnp.minimum(jnp.sum(H["mass_rate"] * dt), mass)
    al = jnp.minimum(jnp.sum(H["al_rate"] * dt), jnp.minimum(w_al * mass, lost))
    hot = jnp.sum(H["on"]) > 0
    uM = jnp.where(jnp.max(qpk) > 0, TH.marangoni_speed(V["dgamma_dT"], jnp.max(qpk) + 1.0, V["mu"], V["k_liq"], V["mu"] / V["rho"], V["k_liq"] / (V["rho"] * V["cp_liq"])), 0.0)
    t_liq = jnp.sum(dt * H["on"] * H["melt"])
    tmix = jnp.where(uM > 0, TH.mixing_time(jnp.maximum(at("melt") * volume ** (1 / 3), 1e-4), jnp.maximum(uM, 1e-9), 5e-9), jnp.inf)
    mixed = jnp.clip(at("melt") * (1 - jnp.exp(-t_liq / tmix)), 1e-3, 0.999)
    cool = lambda s: jnp.interp(t_on + s, H["t"], H["T_top"])  # top temperature s seconds after arc-off
    t_full = first_crossing(H["t"], -H["skull_face"], -FULL)  # first time the skull is FULL thin
    Tb = jnp.inf if T_boil is None else T_boil
    out = dict(melt=at("melt"), melt_max=jnp.max(H["melt"]), skull_min=jnp.min(H["skull_face"]), t_full=t_full, melts_fully=jnp.isfinite(t_full).astype(float),
                t_full_or_ton=jnp.where(jnp.isfinite(t_full), t_full, t_on), skull=at("skull_face"), T_top=jnp.minimum(at("T_top"), Tb),
                T_spot=jnp.minimum(at("T_spot"), Tb), superheat=jnp.where(at("melt") > 0.01, jnp.maximum(at("T_liquid") - V["T_liq"], 0.0), 0.0),
                P_rad=at("P_rad"), P_evap=at("P_evap"), P_hearth=at("P_hearth"), P_side=at("P_side"), al_mg=al * 1e6, mass_mg=lost * 1e6,
                d_al_wt=100 * (al - w_al * lost) / jnp.maximum(mass - lost, 1e-12), loss_capped=(jnp.sum(H["mass_rate"] * dt) >= mass).astype(float),
                u_M=uM * hot, t_mix=tmix, efolds=t_liq / tmix, flips=jnp.where(jnp.log(0.01) / jnp.log1p(-mixed) > FLIP_CAP, jnp.inf, jnp.log(0.01) / jnp.log1p(-mixed)),
                T_cool10=jnp.minimum(cool(10.0), Tb), T_cool30=jnp.minimum(cool(30.0), Tb), residual=jnp.max(H["residual"]),
                T_top_raw=jnp.max(H["T_top"]))
    solved = jnp.all(jnp.isfinite(hist))
    return {k: jnp.where(solved, v, jnp.nan) for k, v in out.items()}


@partial(jax.jit, static_argnames=("t_end", "n", "cut"))
def predict(p, currents=(115.0,) * 4, t_on=120.0, volume=3.4e-6, t_end=150.0, n=32, geometry=None, cut=CUT):
    """All outputs of one melting cycle for parameters ``p`` (dict), per-electrode ``currents`` (A), arc time ``t_on`` (s) and
    button ``volume`` (m3); ``geometry`` = (R, H) replaces the drop; ``cut`` parts of each time step. Measurement-model outputs included.
    Near an extremum the time step can change the sign of a gradient: compare values there, not gradients."""
    R, Hh = button(volume) if geometry is None else geometry
    a = arc(currents, p, R)
    n_spots = jnp.sum(jnp.asarray(currents) > 0.5)
    hist = column(R, Hh, a["landed"], a["q_peak"], n_spots, spread_fit()["s1"] * p.get("width", 1.0), t_on, p, t_end=t_end, n=n, nu=p.get("nu"), cut=cut)
    Tb = t_boil(p["pressure"])
    out = summarize(hist, t_on, volume if geometry is None else jnp.pi * R**2 * Hh, a["q_peak"], Tb)
    I = jnp.asarray(currents, float)
    ns = jnp.maximum(n_spots, 1)
    # merged-column estimate where it is the larger (r_f not large against a); separate spots otherwise (theory docstring)
    u_L = jnp.maximum(TH.lorentz_speed_ring(jnp.sum(I), ns, V.get("sigma_j"), a["foot"], V["rho"]), TH.lorentz_speed(jnp.sum(I) / ns, V.get("sigma_j"), V["rho"]))
    return dict(out, landed=a["landed"], capture=a["capture"], P_anode=jnp.sum(a["Q"]), volts=jnp.sum(a["volts"] * I) / jnp.maximum(jnp.sum(I), 1e-9),
                P_electrode=a["electrode"], q_peak=jnp.max(a["q_peak"]), u_L=u_L,
                boils=(jnp.maximum(out["T_top_raw"], out["T_spot"]) >= Tb - 1.5).astype(float) + 0 * out["residual"], T_boil=Tb)


I_BOUNDS = (20.0, 800.0)  # bisection bracket of the current per electrode (A) in current_for_full_melt


def edge(fun, lo, hi, it=14, up=True):
    """Edge of full melt by bisection; ``up``: full melt below the edge (volume), else above it (current)."""
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        skull = fun(mid)  # the thinnest of the cycle; nan (a step not solved) makes the edge nan
        ok = (skull <= FULL) == up
        lo, hi = jnp.where(ok, mid, lo) + 0 * skull, jnp.where(ok, hi, mid) + 0 * skull
    return 0.5 * (lo + hi)


def current_for_full_melt(p, volume, t_on, n=32, lo=None, hi=None):
    """Current per electrode (4 equal electrodes) at which ``volume`` melts through (skull down to FULL) by the end of the
    cycle (arc time t_on, then 30 s of cooling, which cannot thin the skull)."""
    return edge(lambda I: predict(p, currents=(I,) * 4, volume=volume, t_on=t_on, t_end=t_on + 30.0, n=n)["skull_min"], I_BOUNDS[0] if lo is None else lo, I_BOUNDS[1] if hi is None else hi, up=False)
