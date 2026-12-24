"""Local web front end of the AlloyBot furnace model: ``python -m alloybot.web [serve|instant|job] [name=value ...]``.

Serves ``alloybot/web.html`` and a JSON API, by default on 127.0.0.1 only. Three tiers of computation:

1. instant: the closed forms of :mod:`alloybot.theory` and the drop balance of :mod:`alloybot.pool`, with an interval
   from one-at-a-time changes of the unknown inputs (``UNKNOWN``) to their low and high values;
2. minutes: a coarse 3-D :class:`alloybot.pool.Pool` run in a subprocess, cached by a hash of its inputs and the model source;
3. precomputed: the ``.npz`` files under ``results/arc`` and ``results/pool``, downsampled.

The API takes only the numbers named in ``PARAMS`` (clamped to their hard limits), the alloy names of ``ALLOYS`` and the
case names found under ``results/``; anything else is rejected with HTTP 400. See web.md.
"""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from meltax import metal as M
from meltax import theory as T

from . import design as Dm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # the repository: results/ and site/ are read from there
RESULTS = ROOT / "results"
CACHE = Path(os.environ.get("ALLOYBOT_WEB_CACHE", Path.home() / ".cache" / "alloybot-web"))
TIP = "published (Selvaraj & Kube 2026)"
# name: label, unit, default, hard limits (clamped), validated range (warned), status, source, factor to SI
PARAMS = {f"I{k}": (f"Current, electrode {k} ({pos})", "A", 115.0, (0.0, 600.0), (0.0, 460.0), "published",
                    "4 x 115 A in the vapour test, and the arc model was run for single arcs of 50-460 A", 1.0)
          for k, pos in zip(range(1, 5), ("top left", "top right", "bottom right", "bottom left"))}  # clockwise in top view, as in the AlloyBot figure
PARAMS.update({
    "period": ("Stepping period (0 = steady)", "s", 0.0, (0.0, 60.0), (0.0, 5.0), "not published", "pattern stepped clockwise once per quarter period. It has no effect on the estimates, since the reduced models see the time-mean current of each electrode, and acts only on the scene and the local 3-D run", 1.0),
    "tilt": ("Rod tilt from the vertical", "deg", 35.0, (0.0, 60.0), (25.0, 45.0), "estimated", "from photographs, with arc runs at 25-45 deg", math.pi / 180),
    "gap": ("Tip height above the melt", "mm", 5.0, (1.0, 15.0), (3.0, 8.0), "assumed", "not published, with arc runs at 3-8 mm", 1e-3),
    "r_tip": ("Radius of the circle of tips", "mm", 6.0, (0.0, 20.0), (5.0, 7.0), "estimated", "from photographs, and only 6 mm was run", 1e-3),
    "rod": ("Rod diameter", "mm", 3.2, (1.0, 6.4), (2.4, 4.0), "assumed", "common welding rod, 60 deg cone, drawn in the scene, with no effect on the estimates because it enters only the arc model", 1e-3),
    "pressure": ("Argon pressure", "kPa", 101.325, (50.0, 200.0), (50.0, 105.0), "assumed", "1 atm, which sets the boiling point and the evaporation, and the arc closed forms use 1 atm gas tables", 1e3),
    "volume": ("Button volume", "cm3", 3.4, (0.3, 60.0), (1.0, 25.0), "published", "1-5 cm3 basic crucible (3.4 shown), 25 cm3 large crucible", 1e-6),
    "h_contact": ("Solid contact conductance (skull on copper)", "W/m2K", float(f"{Dm.NOMINAL['h']:.3g}"), (100.0, 1e5), (3e2, 1e4), "inferred", "design.NOMINAL: posterior median from the published observations, one with an assumed current and time, with literature values of 1e3-1e4 after solid contact (Wang & Matthys, OSTI 462604) and 300 for a VAR ingot bottom", 1.0),
    "h_liquid": ("Liquid contact conductance (molten bottom on copper)", "W/m2K", float(f"{Dm.NOMINAL['h_liquid']:.3g}"), (100.0, 1e5), (1e4, 1e5), "inferred", "design.NOMINAL: posterior median from the published observations, one with an assumed current and time, with literature values of 1e4-1e5 for liquid metal on copper (Wang & Matthys)", 1.0),
    "emissivity": ("Emissivity of the solid", "1", M.V["emissivity"], (0.05, 1.0), (M.P["emissivity"][1], M.P["emissivity"][2]), "literature", M.P["emissivity"][3], 1.0),
    "emissivity_liquid": ("Emissivity of the liquid", "1", M.V["emissivity_liquid"], (0.05, 1.0), (M.P["emissivity_liquid"][1], M.P["emissivity_liquid"][2]), "literature", M.P["emissivity_liquid"][3], 1.0),
    "t_melt": ("Arc time per melt", "s", 120.0, (0.5, 600.0), (10.0, 150.0), "published", "2 min cycles (vapour test), and 20 s is the shortest arc time that melts most cases of a 3.4 cm3 button (results/design/optimise.md)", 1.0),
    "n": ("Grid cells across (local 3-D run)", "cells", 16.0, (8.0, 48.0), (24.0, 48.0), "numerical", "used only by the 3-D run on the local server, where results use 24-48 cells and coarser runs are qualitative", 1.0),
})
ALLOYS = {"Ti-6Al-4V": {}}  # name: overrides of alloybot.metal.V; add an alloy as a full property set here
PRESETS = {"4 x 115 A": [115.0] * 4, "50/20/30/40 A stepped": [50.0, 20.0, 30.0, 40.0], "single electrode": [460.0, 0.0, 0.0, 0.0]}
# unknown inputs behind the interval: nominal, low, high, label, unit, source (design.PRIOR for the design model)
def _prior(k, label, unit):
    lo, hi, _, src = Dm.PRIOR[k]
    f = RESULTS / "design" / "posterior.json"  # nominal = posterior median, as in design.NOMINAL for the constrained inputs
    q = json.loads(f.read_text())["params"].get(k) if f.exists() else None
    return (float(q["p50"] if q else Dm.NOMINAL[k]), lo, hi, label, unit, src)


UNKNOWN = {
    "qa": _prior("qa", "arc heat per ampere, relative to the arc-model fit", "1"),
    "width": _prior("width", "anode heat-flux radius, relative to the arc-model map", "1"),
    "eta": _prior("eta", "anode share of the electrical power", "1"),
    "film": _prior("film", "argon film thickness for evaporation", "m"),
    "spot": _prior("spot", "hot-spot excess over the boundary-layer estimate", "1"),
    "chi": _prior("chi", "share of the other arc power reaching the electrode water", "1"),
    "nu": _prior("nu", "convection multiplier of the liquid conductivity (Nusselt number)", "1"),
    "T_col": (13e3, 12e3, 15e3, "column axis temperature", "K", "mid-gap axis of the arc runs 12-13 kK, Hsu 15 kK (results/arc/README.md)"),
    "T_jet": (17e3, 15e3, 21e3, "peak arc temperature", "K", "4 x 115 A runs give 16.8-17.7 kK and Hsu 200 A gives 21.2 kK"),
    "j_max": (1.2e8, 6e7, 2.4e8, "cathode current density", "A/m2", "Hsu et al. 1983, assumed for 3.2 mm rods (results/arc/ASSUMPTIONS.md)"),
    "sigma_j": (*M.P["sigma_j"][:3], "anode current radius", "m", M.P["sigma_j"][3]),
    "arc_period_115": (1.8e-3, 1.5e-3, 2.2e-3, "period of the furnace arc cycle at 115 A per electrode", "s",
                       "time-marched 4 x 115 A arc model, with period 1.67 ms at 0.2 mm, 1.64 ms at 0.14 mm and 1.63 ms at 0.1 mm (converged in the grid to about 3 %), 2.34 ms at 4 x 80 A and about 1.19 ms at 4 x 150 A, so the period varies as 1/I within 7 % (results/arc/README.md)"),
}
# output: label, unit, display scale from SI, provenance, qualifier (plain words, '' for none), formula (text), formula (TeX), group, sparkline input
G_ARC, G_HEAT, G_MELT, G_FLOW, G_EVAP = "Arc", "Heat to the button", "Melt", "Flow and mixing", "Evaporation"
OUTPUTS = {
    "E_col": ("Column electric field", "V/mm", 1e-3, "formula", "", "radiation-limited column at the column temperature (theory.column_field)", r"E=\sqrt{4\pi\varepsilon_N(T_c)/\sigma(T_c)}", G_ARC, "T_col"),
    "a_col": ("Column radius, largest current", "mm", 1e3, "formula", "", "channel that carries the current at that field (theory.column_radius)", r"a=\sqrt{I_{\max}/(\pi\sigma E)}", G_ARC, "scale"),
    "p_pinch": ("Pinch pressure at the cathode", "Pa", 1.0, "formula", "", "exponential cathode current profile (theory.pinch_pressure_exponential)", r"p_c=\left(\ln 2-\tfrac12\right)\frac{\mu_0 I_{\max} j_{\max}}{2\pi}", G_ARC, "scale"),
    "u_jet": ("Cathode jet speed", "m/s", 1.0, "formula", "", "Maecker jet from the pinch pressure, gas density at the peak arc temperature (theory.jet_speed)", r"v=\sqrt{2p_c/\rho(T_{\rm jet})}", G_ARC, "scale"),
    "F_four": ("Vertical gas thrust of the arcs, separate channels", "mN", 1e3, "formula", "upper bound on generated thrust, and the 3-D downward momentum flux ratio to one arc is not grid-converged (0.03-1.27 over 0.2, 0.14 and 0.1 mm)", "each arc generates its jet where its channel is still separate (cathode spots 8.5 mm apart, about 1 mm wide), so arc k gives mu0 I_k^2 Lambda_F/(4 pi) along its rod, projected on the vertical (theory.split_thrust_ratio), which is (1/N) cos(tilt) of one arc for N equal arcs and 0.20 for 4 at 35 deg. Merging downstream cannot add axial momentum, so this is an upper bound. Lambda_F = ln(a/a_c) with a uniform spot at j_max is the upper end of 0.43-1.2. In the 3-D runs the time-averaged ratio of downward momentum fluxes to one 460 A arc is 0.24 / 0.42 / 1.27 at 25 / 50 / 75 % of the tip height (0.03 / 0.09 / 0.28 at 0.14 mm and 0.13 / 0.29 / 0.94 at 0.1 mm), and they do not decide whether 0.20 holds", r"F=\cos\theta\sum_k\frac{\mu_0I_k^2}{4\pi}\Lambda_F,\ \Lambda_F=\ln\frac{a}{a_c}", G_ARC, "scale"),
    "F_one": ("Gas thrust of one arc carrying all the current", "mN", 1e3, "formula", "", "the same total current through one electrode, along its axis, as the self-field thrust of a channel widening from the cathode spot (uniform at j_max) to the radiation-limited column (theory.jet_thrust), which is the reference of the split ratio", r"F_1=\frac{\mu_0I^2}{4\pi}\ln\frac{a(I)}{a_c(I)}", G_ARC, "scale"),
    "arc_period": ("Arc voltage oscillation period", "ms", 1e3, "3-D simulation", "from simulation at 4 × 115 A, 1.67 ms at 0.2 mm, 1.64 ms at 0.14 mm and 1.63 ms at 0.1 mm",
                   "in the simulations the four-arc flow does not reach a steady state. The dominant period is 1.67 ms at 0.2 mm, 1.64 ms at 0.14 mm and 1.63 ms at 0.1 mm, converged in the grid to about 3 %, and its mechanism is not identified. Per-electrode voltages are 22.6 +- 8.6 V on three electrodes and 10.5 +- 1.3 V on the fourth, the period is 2.34 ms at 4 x 80 A and about 1.19 ms at 4 x 150 A, and the flow is steady at a 3 mm gap (results/arc/README.md). At other currents the value shown is the 115 A period scaled by 1/I, which the 80 A and 150 A runs follow within 7 %. A line near 0.5 kHz overlaps mains-rectifier harmonics. It is tested by f proportional to I over three or more currents, its absence with one or two arcs, and phase offsets between electrodes",
                   r"\tau\approx\tau_{115}\,(115\,{\rm A}/\bar I)", G_ARC, "scale"),
    "volts": ("Arc voltage, current-weighted", "V", 1.0, "reduced model", "fitted to the 3-D arc runs", "anode heat per ampere over the anode share eta (design.arc)", r"V=\frac{Q(I)}{\eta I}", G_ARC, "scale"),
    "P_anode": ("Arc heat at the anode, all electrodes", "W", 1.0, "reduced model", "fitted to the 3-D arc runs (9 % rms)", "fit to the arc-model anode heat, q115 (I/115 A)^b (gap/5 mm)^g x qa (design.arc_fit)", r"Q=\sum_k I_k\,q_{115}(I_k/115)^{b}(g/5\,{\rm mm})^{\gamma}q_a", G_HEAT, "scale"),
    "landed": ("Arc heat landing on the button", "W", 1.0, "reduced model", "", "two-Gaussian spread of the anode map at the arc feet, the part over the button (design.arc)", r"P=Q\,[w f(R,r_f,s_1)+(1-w)f(R,r_f,s_2)]", G_HEAT, "volume"),
    "q_peak": ("Peak heat flux of one spot", "MW/m2", 1e-6, "reduced model", "3-D arc flux width is 10-55 % narrower than measured", "narrow Gaussian of the fitted spread (design.arc)", r"q=Q_k w/(2\pi s_1^2)", G_HEAT, "scale"),
    "P_hearth": ("Into the water-cooled hearth at arc-off", "W", 1.0, "reduced model", "", "through the skull and the two-state contact (design.column)", r"P_h=A\,(T_0-T_w)/(1/h+\Delta z/2k)", G_HEAT, "h_contact"),
    "P_rad": ("Radiated from the top at arc-off", "W", 1.0, "reduced model", "", "phase-dependent emittance, spots at their temperature (metal.radiation)", r"P_{\rm rad}=\epsilon(T)\sigma_{SB}(T^4-T_w^4)A", G_HEAT, "emissivity_liquid"),
    "P_side": ("Radiated from the side at arc-off", "W", 1.0, "reduced model", "", "side wall radiating per cell (design.column)", r"P_{\rm side}=\sum\epsilon\sigma_{SB}(T^4-T_w^4)\,2\pi R\Delta z", G_HEAT, "emissivity"),
    "P_electrode": ("Into the electrode cooling water", "W", 1.0, "reduced model", "electrode share assumed", "share chi of the arc power not delivered to the anode (design.arc)", r"P_e=\chi Q(1/\eta-1)", G_HEAT, "scale"),
    "melt": ("Melt fraction at arc-off", "%", 100.0, "reduced model", "melted through: skull ≤ 1 mm", "transient 1-D enthalpy column of the button (design.column); the button counts as melted through once the skull is 1 mm thin or thinner (design.FULL)", r"f=\langle f_\ell(T)\rangle", G_MELT, "h_contact"),
    "t_full": ("Time to full melt", "s", 1.0, "reduced model", "", "first time the skull is 1 mm thin or thinner (design.FULL, design.first_crossing), shown as 'does not fully melt' when it never is", r"t_{\rm full}=\min\{t: s(t)\le 1\,{\rm mm}\}", G_MELT, "scale"),
    "skull": ("Skull at arc-off", "mm", 1e3, "reduced model", "", "solid layer left on the hearth (design.column)", r"s=\sum(1-f_i)\Delta z", G_MELT, "h_contact"),
    "superheat": ("Mean liquid superheat at arc-off", "K", 1.0, "reduced model", "", "liquid-weighted temperature over the liquidus (design.column)", r"\bar T_\ell-T_{\rm liq}", G_MELT, "scale"),
    "T_top": ("Melt surface temperature at arc-off", "K", 1.0, "reduced model", "", "top cell of the column (design.column)", r"T_{\rm top}", G_MELT, "scale"),
    "T_spot": ("Hot-spot temperature at arc-off (lower bound)", "K", 1.0, "reduced model", "lower bound for the assumed geometry", "surface plus the boundary-layer spot excess of four separate spots, held at the boiling point (design.column). A lower bound for the assumed geometry. The resolved 3-D runs, with the feet merged on the 2.5 mm ring, stay near boiling (3502, 3542, 3547 K). A conflict with the measured Al retention is not established, because the melt history of the Ti-6Al-4V button is assumed and not published", r"T_s=\min(T+\chi_s\Delta T,\,T_b)", G_MELT, "scale"),
    "T_cool10": ("Surface 10 s after arc-off", "K", 1.0, "reduced model", "", "cooling of the top cell (design.summarize)", r"T_{\rm top}(t_{\rm off}+10\,{\rm s})", G_MELT, "volume"),
    "T_cool30": ("Surface 30 s after arc-off", "K", 1.0, "reduced model", "", "cooling of the top cell (design.summarize)", r"T_{\rm top}(t_{\rm off}+30\,{\rm s})", G_MELT, "volume"),
    "u_L": ("Lorentz speed in the melt", "m/s", 1.0, "formula", "", "the larger of the merged-column and the separate-spot estimate (theory.lorentz_speed_ring, as in design.predict)", r"u_L=\frac{I}{2\pi a_{\rm eff}}\sqrt{\mu_0/\rho},\ a_{\rm eff}^2=\sigma_j^2+r_f^2/2", G_FLOW, "scale"),
    "u_L_one": ("Lorentz speed, one arc carrying all the current", "m/s", 1.0, "formula", "", "the same total current through one spot (theory.lorentz_speed)", r"u_1=\frac{I}{2\pi\sigma_j}\sqrt{\mu_0/\rho}", G_FLOW, "scale"),
    "u_M": ("Marangoni surface speed", "m/s", 1.0, "formula", "", "thermocapillary flow under the peak heat flux (theory.marangoni_speed, as in design.summarize). With merged spots the Lorentz and thermocapillary drives cross at 59-130 A per arc (530-1180 A for an isolated spot), so at 115 A per arc they are comparable in the bulk, and the Marangoni share of the work varies 51-94 % across the 3-D runs", r"u_M=\sqrt{|\gamma_T|\,q\sqrt{\alpha\nu}/(\mu k)}", G_FLOW, "scale"),
    "t_mix": ("Mixing time of the liquid, lower bound", "s", 1.0, "formula", "lower bound", "chaotic stirring at the Marangoni speed over the liquid size (design.summarize), and homogenisation is limited by the skull and not by this", r"t\ge\frac{L}{2u}\ln\frac{uL}{D}", G_FLOW, "scale"),
    "flips": ("Melts to homogeneity (estimate, capped at 20)", "melts", 1.0, "reduced model", "compartment estimate, capped at 20", "compartment estimate in which each melt mixes melt fraction x (1 - exp(-t_liquid/t_mix)), with melts counted to bring the unmixed part below 1 % and reported as 20 (the cap, design.FLIP_CAP) when more are needed or nothing mixes (design.summarize). In the 3-D flip-and-remelt runs one flip homogenises 3.4 cm3 and 10 cm3 needs 3-4 melts of 60 s", r"n=\ln 0.01/\ln(1-f(1-e^{-t_\ell/t_m}))", G_FLOW, "volume"),
    "al_mg": ("Al lost per melt (lower bound)", "mg", 1.0, "reduced model", "lower bound for the assumed geometry", "evaporation through the argon film, integrated over the cycle (design.summarize), a lower bound for the assumed geometry since the resolved 3-D runs keep the hot spot near boiling. The comparison with the measured Al retention rests on an assumed melt history", r"\int\dot m_{\rm Al}\,dt", G_EVAP, "pressure"),
    "d_al_wt": ("Al change per melt (lower bound)", "wt.%", 1.0, "reduced model", "lower bound for the assumed geometry", "Al lost minus 6 % of the total mass lost, over the button mass (design.summarize), a lower bound for the assumed geometry", r"100\,(m_{\rm Al}-0.06\,m)/M", G_EVAP, "pressure"),
}
GREY = ("al_mg", "d_al_wt")


class BadInput(ValueError):
    pass


def validate(raw):
    """Checked inputs in display units and the list of warnings; raises BadInput for anything not in PARAMS."""
    if not isinstance(raw, dict):
        raise BadInput("expected a JSON object of parameters")
    extra = set(raw) - set(PARAMS) - {"alloy"}
    if extra:
        raise BadInput(f"unknown parameters: {', '.join(sorted(map(str, extra))[:5])}")
    p, warn = {}, []
    for k, (label, unit, default, (lo, hi), (vlo, vhi), status, source, _) in PARAMS.items():
        x = raw.get(k, default)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise BadInput(f"{k}: expected a finite number")
        y = min(max(float(x), lo), hi)
        y = float(round(y)) if k == "n" else y
        if y != x:
            warn.append(f"{label}: {x:g} {unit} clamped to {y:g} {unit}")
        if not vlo <= y <= vhi:
            warn.append(f"{label} = {y:g} {unit} is outside the validated range {vlo:g}-{vhi:g} {unit} ({status}: {source})")
        p[k] = y
    p["alloy"] = raw.get("alloy", "Ti-6Al-4V")
    if p["alloy"] not in ALLOYS:
        raise BadInput("alloy must be one of " + ", ".join(ALLOYS))
    if sum(p[f"I{k}"] for k in range(1, 5)) < 1.0:
        raise BadInput("at least one electrode must carry current")
    return p, warn


def si(p):
    return {k: p[k] * PARAMS[k][7] for k in PARAMS}


@lru_cache(maxsize=1)
def _gas():
    from meltax.properties import KEYS, LOG, load

    g = load()
    tab = np.asarray(g.table)
    return g.t0 + g.dt * np.arange(tab.shape[0]), tab, KEYS, LOG


def gas(T):
    """Argon properties at T, numpy linear interpolation of the same table as properties.load()(T)."""
    Tg, tab, keys, log = _gas()
    return {k: (np.exp if k in log else float)(np.interp(T, Tg, tab[:, j])) for j, k in enumerate(keys)}


WT_AL = 0.06  # Al mass fraction of Ti-6Al-4V


def thrusts(I, tilt, j_max, sigma, emission):
    """Vertical gas thrust of the arcs and axial thrust of one arc carrying their total current (theory.split_thrust_ratio):
    one channel widens from a uniform cathode spot at j_max to the radiation-limited column, so Lambda_F = ln(a/a_c) is the
    same for every current; separate channels add mu0 I_k^2 Lambda_F/(4 pi) cos(tilt)."""
    Itot = float(np.sum(I))
    if Itot < 1e-9:
        return 0.0, 0.0
    one = T.jet_thrust(Itot, np.sqrt(Itot / (np.pi * j_max)), T.column_radius(Itot, sigma, emission))
    return float(one * T.split_thrust_ratio(I, tilt)), float(one)


@lru_cache(maxsize=1)
def posterior():
    """Percentiles (p05 ... p95) of the unknown inputs conditioned on AlloyBot's published observations
    (results/design/posterior.json, the single source); None when the design study is absent."""
    f = RESULTS / "design" / "posterior.json"
    return json.loads(f.read_text()) if f.exists() else None


def ranges():
    """Unknown-input ranges, the inputs treated as unknown, and the nominal unknowns: 16-84 % of the posterior when it exists."""
    po = posterior()
    if po is None:
        return {}, {"h_contact": (3e2, 1e4), "h_liquid": (1e4, 1e5)}, {}
    q = po["params"]
    rng = {k: (q[k]["p16"], q[k]["p84"]) for k in UNKNOWN if k in q}
    pins = {"h_contact": (q["h"]["p16"], q["h"]["p84"]), "h_liquid": (q["h_liquid"]["p16"], q["h_liquid"]["p84"])}
    return rng, pins, {k: q[k]["p50"] for k in UNKNOWN if k in q}


def design_params(s, u):
    """Parameters of alloybot.design.predict from the page inputs (SI) and the unknowns."""
    return dict(h=s["h_contact"], h_liquid=s["h_liquid"], qa=u["qa"], width=u["width"], eta=u["eta"], emissivity=s["emissivity_liquid"], emissivity_solid=s["emissivity"],
                tilt=s["tilt"] * 180 / math.pi, gap=s["gap"], r_tip=s["r_tip"], pressure=s["pressure"], film=u["film"], spot=u["spot"], chi=u["chi"], nu=u["nu"])


def reduced(s, u):
    """All outputs in SI: design.predict for the button and the arc heat, theory's closed forms for the arc and the flow."""
    I = np.array([s[f"I{k}"] for k in range(1, 5)])
    Itot, Imax, nact = I.sum(), I.max(), int((I > 0.5).sum())
    d = {k: float(v) for k, v in Dm.predict(design_params(s, u), tuple(float(x) for x in I), float(s["t_melt"]), float(s["volume"])).items()}
    v = M.V
    gc, gj = gas(u["T_col"]), gas(u["T_jet"])
    E = T.column_field(gc["sigma"], gc["nec"])
    r_f = abs(s["r_tip"] - s["gap"] * np.tan(s["tilt"]))  # arc foot: the rod axis continued to the melt (design.foot_radius)
    p_c = T.pinch_pressure_exponential(Imax, u["j_max"])
    F4, F1 = thrusts(I, s["tilt"], u["j_max"], gc["sigma"], gc["nec"])
    d["t_full_raw"], d["t_full"] = d["t_full"], d["t_full_or_ton"]
    d["t_mix"] = d["t_mix"] if math.isfinite(d["t_mix"]) else 0.0  # no arc, no stirring
    d["flips"] = d["flips"] if math.isfinite(d["flips"]) else Dm.FLIP_CAP  # design.summarize: inf beyond the cap or when nothing mixes
    d["al_clamped"], d["boiling"] = bool(d["loss_capped"]), bool(d["boils"])
    if Itot < 1e-9:  # no arc
        return dict(d, E_col=0.0, a_col=0.0, p_pinch=0.0, u_jet=0.0, F_four=0.0, F_one=0.0, u_L=0.0, u_L_one=0.0, arc_period=0.0, boils=bool(d["boils"]))
    Ibar = Itot / max(nact, 1)
    d["arc_period"] = u["arc_period_115"] * 115.0 / Ibar  # arc-model cycle at 115 A, scaled by 1/I for orientation
    return dict(d, E_col=E, a_col=T.column_radius(Imax, gc["sigma"], gc["nec"]), p_pinch=p_c, u_jet=T.jet_speed(Imax, None, gj["rho"], j_max=u["j_max"]),
                F_four=F4, F_one=F1, u_L=max(T.lorentz_speed_ring(Itot, max(nact, 1), u["sigma_j"], r_f, v["rho"]), T.lorentz_speed(Itot / max(nact, 1), u["sigma_j"], v["rho"])), u_L_one=T.lorentz_speed(Itot, u["sigma_j"], v["rho"]),
                boils=bool(d["boils"]))


@lru_cache(maxsize=256)
def _instant(key):
    s = si(dict(key))
    s["alloy"] = dict(key)["alloy"]
    rng, pins, nominal = ranges()
    u0 = {k: nominal.get(k, x[0]) for k, x in UNKNOWN.items()}
    f0 = reduced(s, u0)
    dev = {k: [] for k in OUTPUTS}
    for name, (_, lo, hi, *_r) in UNKNOWN.items():
        for x in rng.get(name, (lo, hi)):
            f = reduced(s, {**u0, name: x})
            for k in OUTPUTS:
                dev[k].append((name, float(f[k] - f0[k])))
    p = dict(key)
    for name, xs in pins.items():  # inputs the observations constrain: varied over their posterior range
        for x in xs:
            q = dict(p, **{name: x})
            sq = si(q)
            sq["alloy"] = p["alloy"]
            f = reduced(sq, u0)
            for k in OUTPUTS:
                dev[k].append((name, float(f[k] - f0[k])))
    out = []
    for k, (label, unit, scale, prov, note, formula, *_) in OUTPUTS.items():
        up = math.sqrt(sum(max(d, 0.0) ** 2 for _, d in dev[k]))
        dn = math.sqrt(sum(min(d, 0.0) ** 2 for _, d in dev[k]))
        drivers = {}
        for name, d in dev[k]:
            drivers[name] = max(drivers.get(name, 0.0), abs(d) * scale)
        top, v0 = (1.0 if k == "melt" else math.inf), float(f0[k])  # a fraction is <= 1; outputs that are >= 0 stay so
        lo, hi = max(v0 - dn, min(0.0, v0)), min(v0 + up, max(top, v0))
        out.append(dict(key=k, label=label, unit=unit, value=v0 * scale, lo=min(lo, hi) * scale, hi=max(lo, hi) * scale,
                        provenance=prov, note=note, formula=formula,
                        drivers=sorted(([n, d] for n, d in drivers.items() if d > 0), key=lambda x: -x[1])[:6]))
    return out, dict(boils=bool(f0["boils"]), boiling=f0["boiling"], al_clamped=bool(f0["al_clamped"]), melted=bool(f0["melts_fully"]), liquid=f0["melt"] >= 0.01)


def instant(p):
    """Tier 1: every output with value, interval, unit, provenance and formula; plus the transient design model."""
    t0 = time.time()
    out, st = _instant(tuple(sorted(p.items())))
    warn = (["the melt surface reaches the boiling point, which is outside the validity of the model"] if st["boiling"] else [])
    warn += ["the mass loss reached the button mass and was capped, which is outside the validity of the model"] if st["al_clamped"] else []
    warn += [] if st["melted"] else ["the button does not melt through during the arc time, so the time to full melt is not defined"]
    return dict(outputs=out, warnings=warn, state=st, wall_ms=1e3 * (time.time() - t0), command=command("instant", p))


def command(kind, p):
    args = " ".join(f"{k}={p[k]:g}" for k in PARAMS)
    return f"python -m alloybot.web {kind} {args}" + (f" alloy={p['alloy']}" if p["alloy"] != "Ti-6Al-4V" else "")


# ---------------------------------------------------------------- tier 2: coarse 3-D pool runs
def model_hash():
    h = hashlib.sha256()
    for f in ("pool.py", "metal.py"):
        h.update(Path(M.__file__).with_name(f).read_bytes())
    return h.hexdigest()[:8]


def job_key(p):
    keep = {k: p[k] for k in PARAMS if k not in ("pressure", "rod")} | {"alloy": p["alloy"], "model": model_hash()}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def run_job(p, out, frames=20, dt_scale=1.0):
    """Coarse 3-D run of the button under the electrode currents; one frame of the fields per 1/frames of the melt time.

    The top cell is 4 times thinner than the others (as in the furnace runs): with equal cells the surface Newton
    balance of a coarse grid drives the top cells under the arcs to negative temperatures.
    A tracer is put in the lower half of the liquid at half the melt time (as in studies.simulate)."""
    import jax.numpy as jnp

    from meltax import pool as P

    s, out, t0 = si(p), Path(out), time.time()
    H = P.sessile_drop(s["volume"])["height"]
    R = math.sqrt(s["volume"] / (math.pi * H))  # cylinder of the drop's height and volume (studies.balance)
    # pool.electrodes puts electrode j at 45 + 90 j degrees: top right, top left, bottom left, bottom right
    I = jnp.asarray([s["I2"], s["I1"], s["I4"], s["I3"]])
    per = s["period"]
    cur = (lambda t: I) if per <= 0 else (lambda t: I[(jnp.arange(4) + jnp.floor(4 * t / per).astype(int)) % 4])
    el = P.electrodes(H, n=4, r_tip=s["r_tip"], tilt=p["tilt"], gap=s["gap"])
    pool = P.Pool(R, H, el, cur, n=int(p["n"]), top=4.0, h_contact=s["h_contact"], emissivity=s["emissivity"], **ALLOYS[p["alloy"]])
    pool.dt_scale = dt_scale
    st, hist, F, err = pool.init(300.0), [], {k: [] for k in ("t", "T", "f", "U", "c")}, None
    for i in range(frames):
        try:
            st = pool.run(st, s["t_melt"] / frames, log=hist)
        except FloatingPointError as e:  # keep the frames so far and say where it stopped
            err = f"stopped early ({e}). The grid is too coarse for this case, so try more cells"
            break
        if i == frames // 2 - 1:
            T_, f = pool.thermo(st["h"])
            liq = np.asarray(f) > 0.99
            zmid = float(np.median(pool.g["Z"][liq])) if liq.any() else 0.0
            st["c"] = jnp.asarray((pool.g["Z"] < zmid) & liq, float)
        T_, f = pool.thermo(st["h"])
        for k, a in (("t", st["t"]), ("T", T_), ("f", f), ("U", st["U"]), ("c", st["c"])):
            F[k].append(np.asarray(a, np.float32))
        d = pool.diagnose(st)
        (out / "progress.tmp").write_text(json.dumps(dict(frac=(i + 1) / frames, t=d["t"], melt_fraction=d["melt_fraction"], T_max=d["T_max"], wall_s=time.time() - t0)))
        os.replace(out / "progress.tmp", out / "progress.json")
    if not F["t"]:
        raise FloatingPointError(err)
    np.savez_compressed(out / "result.npz", **{k: np.stack(a) for k, a in F.items()}, x=pool.g["x"], z=pool.g["z"])
    res = dict(params=p, R=R, H=H, error=err, dt_scale=dt_scale, grid=list(pool.g["n"]), wall_s=time.time() - t0, final=hist[-1] if hist else {}, retries=getattr(pool, "retries", 0),
               history=[{k: h[k] for k in ("t", "melt_fraction", "T_max", "u_max", "cov")} for h in hist])
    (out / "result.tmp").write_text(json.dumps(res))
    os.replace(out / "result.tmp", out / "result.json")


class Jobs:
    """One coarse run at a time in a child process; results kept in CACHE/<key>/."""

    def __init__(self):
        self.lock, self.proc, self.key, self.cancelled = threading.Lock(), None, None, set()

    def running(self):  # a finished run whose process is still exiting does not count
        return self.proc is not None and self.proc.poll() is None and not (CACHE / self.key / "result.json").exists()

    def start(self, p):
        key, d = job_key(p), CACHE / job_key(p)
        with self.lock:
            if (d / "result.json").exists() or (self.running() and self.key == key):
                return key
            if self.running():
                raise BadInput("a 3-D run is in progress, so cancel it or wait")
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            (d / "params.json").write_text(json.dumps(p))
            env = {**os.environ, "PYTHONPATH": str(HERE.parent) + os.pathsep + os.environ.get("PYTHONPATH", "")}
            with open(d / "log.txt", "w") as log:
                self.proc = subprocess.Popen([sys.executable, "-m", "alloybot.web", "job", "--out", str(d)] + [f"{k}={p[k]!r}" for k in PARAMS] + [f"alloy={p['alloy']}"],
                                             cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            self.key = key
            self.cancelled.discard(key)
            return key

    def status(self, key):
        d = CACHE / key
        if (d / "result.json").exists():
            return dict(state="done", progress=1.0)
        if key in self.cancelled:
            return dict(state="cancelled", progress=0.0)
        if not d.is_dir():
            raise KeyError(key)
        prog = json.loads((d / "progress.json").read_text()) if (d / "progress.json").exists() else dict(frac=0.0)
        if self.key == key and self.running():
            return dict(state="running", progress=prog["frac"], detail=prog)
        tail = (d / "log.txt").read_text()[-600:] if (d / "log.txt").exists() else ""
        return dict(state="failed", progress=prog["frac"], log=tail)

    def cancel(self, key):
        with self.lock:
            if self.key == key and self.running():
                self.proc.terminate()
                self.proc.wait(10)
            self.cancelled.add(key)
            shutil.rmtree(CACHE / key, ignore_errors=True)


JOBS = Jobs()


# ---------------------------------------------------------------- field payloads (tiers 2 and 3)
def _r(a, dec):
    return np.round(np.asarray(a, np.float64), dec).ravel().tolist()


def pool_payload(x, z, R, H, frames, history, scalars, source):
    """Fields of a pool state (or a sequence of them) on a grid of at most 32 cells across, in mm, K, m/s."""
    k = max(1, len(x) // 32)
    sl = (slice(None, None, k), slice(None, None, k), slice(None))
    out = []
    for fr in frames:
        U = np.asarray(fr["U"])[(slice(None),) + sl]
        out.append(dict(t=float(fr["t"]), T=_r(fr["T"][sl], 0), f=_r(fr["f"][sl], 3), u=_r(np.sqrt((U**2).sum(0)), 4),
                        U=[_r(U[i], 4) for i in range(3)], c=_r(fr["c"][sl], 3)))
    xs = np.asarray(x)[::k] * 1e3
    return dict(kind="pool", x=_r(xs, 3), y=_r(xs, 3), z=_r(np.asarray(z) * 1e3, 3), R=R * 1e3, H=H * 1e3, shape=[len(xs), len(xs), len(z)],
                frames=out, history=history, scalars=scalars, source=source)


def job_result(key):
    d = CACHE / key
    r, a = json.loads((d / "result.json").read_text()), np.load(d / "result.npz")
    frames = [dict(t=a["t"][i], T=a["T"][i], f=a["f"][i], U=a["U"][i], c=a["c"][i]) for i in range(len(a["t"]))]
    fin = r["final"]
    sc = {"melt fraction (%)": 100 * fin.get("melt_fraction", 0), "T max (K)": fin.get("T_max"), "u max (m/s)": fin.get("u_max"),
          "P arc (W)": fin.get("P_arc"), "P hearth (W)": fin.get("P_hearth"), "wall time (s)": r["wall_s"], "grid": "x".join(map(str, r["grid"])), "warning": r.get("error")}
    return pool_payload(a["x"], a["z"], r["R"], r["H"], frames, r["history"], sc, f"3-D run, {r['grid'][0]} cells (coarse)") | dict(command=command("job", r["params"]))


def cases():
    """Precomputed cases: name -> path stem, for the .npz files of results/arc, results/pool and results/arc/superseded."""
    return {f"{kind}/{f.stem}": f.with_suffix("") for kind in ("arc", "pool", "arc/superseded") for f in sorted((RESULTS / kind).glob("*.npz"))
            if f.with_suffix(".json").exists()}


def case_payload(name):
    stem = cases()[name]
    a, j = np.load(f"{stem}.npz"), json.loads(Path(f"{stem}.json").read_text())
    src = f"precomputed: results/{name}.npz" + (" (superseded: see results/arc/superseded/README.md)" if "superseded" in name else "")
    if name.startswith("pool/"):
        x, z = a["x"], a["z"]
        R, H = j.get("R", x.max()), j.get("H", z.max() + 0.5 * (z[-1] - z[-2]))
        hist = [dict(t=h[0], melt_fraction=h[1], T_max=h[2], u_max=h[3]) for h in j.get("melt_history", [])]
        hist += [dict(t=hist[-1]["t"] + c[0] if hist else c[0], cov=c[1]) for c in j.get("cov_history", [])]
        pr, fin = j.get("profile", {}), j.get("final", {})
        sc = {"melt fraction (%)": 100 * fin.get("melt_fraction", float("nan")), "T surface max (K)": pr.get("T_surface_max"), "u surface (m/s)": pr.get("u_surface"),
              "skull mean (mm)": pr.get("skull_mean_mm"), "mixing time (s)": j.get("mixing_time_s"), "h contact (W/m2K)": j.get("h_contact"),
              "Al loss, 1 mm film (mg/s)": 1e3 * j.get("al_loss_g_per_s", {}).get("argon_film_1mm", float("nan")), "grid": "x".join(map(str, j.get("grid", [])))}
        return pool_payload(x, z, R, H, [dict(t=fin.get("t", 0.0), T=a["T"], f=a["f"], U=a["U"], c=a["c"])], hist, sc, src)
    s = j["scalars"]
    k = max(1, len(a["x"]) // 80)
    m = lambda q: _r(np.asarray(q)[::k, ::k], 3)
    q = a["anode_q_electron"] + a["anode_q_conduction"] + a["anode_q_radiation"]
    maps = {"q": ("anode heat flux, total", "MW/m2", m(q / 1e6)), "q_e": ("anode heat flux, electrons", "MW/m2", m(a["anode_q_electron"] / 1e6)),
            "q_c": ("anode heat flux, conduction", "MW/m2", m(a["anode_q_conduction"] / 1e6)), "q_r": ("anode heat flux, radiation", "MW/m2", m(a["anode_q_radiation"] / 1e6)),
            "jz": ("anode current density", "MA/m2", m(-a["anode_jz"] / 1e6 if a["anode_jz"].mean() < 0 else a["anode_jz"] / 1e6)),
            "p": ("anode pressure", "Pa", m(a["anode_pressure"])), "tau": ("anode shear stress", "Pa", m(np.hypot(*a["anode_shear"]))),
            "em": ("top view, integral of eps_N dz", "kW/m2/sr", m(a["emission_top_view"] / 1e3))}
    planes = {"T_y0": ("temperature, plane y = 0", "kK", _r(a["T_plane_y0"][::k] / 1e3, 2)), "T_diag": ("temperature, diagonal plane", "kK", _r(a["T_plane_diagonal"][::k] / 1e3, 2))}
    sc = {"voltage (V)": s.get("volts"), "T max (K)": s.get("t_max"), "u max (m/s)": s.get("u_max"), "p tip (Pa)": s.get("p_tip"),
          "anode heat, electron/conduction/radiation (W)": "/".join(f"{s.get(x, 0):.0f}" for x in ("anode_power_electron", "anode_power_conduction", "anode_power_radiation")),
          "current to anode (A)": s.get("current_anode"), "finest cell (um)": s.get("fine_spacing_um")}
    return dict(kind="arc", x=_r(a["x"][::k] * 1e3, 3), y=_r(a["y"][::k] * 1e3, 3), z=_r(a["z"] * 1e3, 3), nx=len(a["x"][::k]), ny=len(a["y"][::k]),
                maps={n: dict(label=l, unit=u, data=d) for n, (l, u, d) in maps.items()}, planes={n: dict(label=l, unit=u, data=d) for n, (l, u, d) in planes.items()},
                scalars=sc, source=src, history=[])


# ---------------------------------------------------------------- status and documentation, read at request time
DOCS = ("arc/README.md", "arc/HANDOFF.md", "arc/superseded/README.md", "pool/README.md", "pool/validation.md", "pool/HANDOFF.md")


def status_text():
    """Banner: results/STATUS.md when it exists, else the state paragraphs of the two handoff files."""
    if (RESULTS / "STATUS.md").exists():
        return (RESULTS / "STATUS.md").read_text()
    parts = []
    for f, pat in (("arc/HANDOFF.md", r"(?ms)^State:.*?(?=\n\n)"), ("pool/HANDOFF.md", r"(?s)Not resolved:.*?(?=\n\n)")):
        t = (RESULTS / f).read_text() if (RESULTS / f).exists() else ""
        m = re.search(pat, t)
        parts.append(f"**{f.split('/')[0].capitalize()} model** ({f}): " + " ".join((m.group(0) if m else "see " + f).split()))
    return "\n\n".join(parts)


def docs():
    return [dict(name=f"results/{f}", text=(RESULTS / f).read_text()) for f in DOCS if (RESULTS / f).exists()]


def meta():
    return dict(params={k: dict(label=l, unit=u, default=d, hard=h, valid=v, status=s, source=src) for k, (l, u, d, h, v, s, src, _) in PARAMS.items()},
                unknown={k: dict(nominal=n, lo=lo, hi=hi, label=l, unit=u, source=src) for k, (n, lo, hi, l, u, src) in UNKNOWN.items()},
                alloys=list(ALLOYS), presets=PRESETS, cases=list(cases()), status=status_text(), outputs=list(OUTPUTS))


# ---------------------------------------------------------------- HTTP
JOB_RE = re.compile(r"^/api/jobs/([0-9a-f]{16})(/result)?$")
DATA_RE = re.compile(r"^/data/((?:library/)?[A-Za-z0-9_][A-Za-z0-9_.-]{0,80}\.(?:json|bin))$")
CSP = ("default-src 'none'; script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.jsdelivr.net; style-src 'unsafe-inline' https://cdn.jsdelivr.net; "
       "img-src 'self' data: blob:; connect-src 'self'; font-src data: https://cdn.jsdelivr.net; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def _reject(c):
    raise BadInput(f"{c} is not allowed")


class Handler(BaseHTTPRequestHandler):
    hosts = {"127.0.0.1", "localhost", "::1"}
    server_version = "alloybot-web"

    def log_message(self, fmt, *args):
        if os.environ.get("ALLOYBOT_WEB_LOG"):
            super().log_message(fmt, *args)

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False, default=lambda o: None).encode()
        self.send_response(code)
        for k, v in (("Content-Type", ctype), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                     ("Referrer-Policy", "no-referrer"), ("Content-Security-Policy", CSP)):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def guard(self):
        """Refuse requests whose Host is not this server (DNS rebinding) and cross-origin writes."""
        host, origin = urlparse("//" + (self.headers.get("Host") or "")).hostname, self.headers.get("Origin")
        if host not in self.hosts or (origin and urlparse(origin).hostname not in self.hosts):
            self.send(403, dict(error="forbidden host or origin"))
            return False
        return True

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 65536:
            raise BadInput("request too large")
        if "json" not in (self.headers.get("Content-Type") or ""):
            raise BadInput("expected application/json")
        try:
            return json.loads(self.rfile.read(n) or b"null", parse_constant=_reject)
        except json.JSONDecodeError:
            raise BadInput("malformed JSON")

    def handle_api(self, method):
        if not self.guard():
            return
        url = urlparse(self.path)
        try:
            if method == "GET" and url.path in ("/", "/index.html"):
                return self.send(200, (HERE / "web.html").read_bytes().replace(b"<head>", b'<head><meta name="alloybot-server" content="1">', 1), "text/html; charset=utf-8")
            if method == "GET" and url.path == "/web.js":
                return self.send(200, (HERE / "web.js").read_bytes(), "text/javascript; charset=utf-8")
            m = DATA_RE.match(url.path)
            if method == "GET" and m:
                f = ROOT / "site" / "data" / m.group(1)
                if not f.is_file():
                    return self.send(404, dict(error="site data missing, so run python examples/alloybot/build_site.py"))
                return self.send(200, f.read_bytes(), "application/json" if f.suffix == ".json" else "application/octet-stream")
            if method == "GET" and url.path == "/api/meta":
                return self.send(200, meta())
            if method == "GET" and url.path == "/api/docs":
                return self.send(200, docs())
            if method == "GET" and url.path == "/api/case":
                name = parse_qs(url.query).get("name", [""])[0]
                if name not in cases():
                    raise BadInput("unknown case")
                return self.send(200, case_payload(name))
            if method == "POST" and url.path == "/api/instant":
                p, warn = validate(self.body())
                r = instant(p)
                return self.send(200, r | dict(params=p, warnings=warn + r["warnings"]))
            if method == "POST" and url.path == "/api/jobs":
                p, warn = validate(self.body())
                key = JOBS.start(p)
                return self.send(200, dict(id=key, warnings=warn, command=command("job", p), **JOBS.status(key)))
            m = JOB_RE.match(url.path)
            if m and method == "GET":
                st = JOBS.status(m.group(1))
                return self.send(200, job_result(m.group(1)) if m.group(2) and st["state"] == "done" else st)
            if m and method == "DELETE" and not m.group(2):
                JOBS.cancel(m.group(1))
                return self.send(200, dict(state="cancelled"))
            self.send(404, dict(error="not found"))
        except BadInput as e:
            self.send(400, dict(error=str(e)))
        except KeyError:
            self.send(404, dict(error="no such job"))

    def do_GET(self):
        self.handle_api("GET")

    def do_POST(self):
        self.handle_api("POST")

    def do_DELETE(self):
        self.handle_api("DELETE")


def serve(host="127.0.0.1", port=8765):
    Handler.hosts = Handler.hosts | {host}
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(f"warning: listening on {host}, so anyone who can reach this address can use the page (no authentication)", flush=True)
    srv = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=instant, args=(validate({})[0],), daemon=True).start()  # import and compile while the page loads
    print(f"AlloyBot furnace model on http://{'localhost' if host == '127.0.0.1' else host}:{srv.server_address[1]}/  (Ctrl-C stops)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if JOBS.running():
            JOBS.proc.terminate()


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m alloybot.web", description="AlloyBot furnace model: serve the page, or run tier 1 or tier 2 from the shell.")
    ap.add_argument("command", nargs="?", default="serve", choices=("serve", "instant", "job"))
    ap.add_argument("values", nargs="*", help="name=value inputs (see PARAMS); missing ones take their defaults")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", help="job: directory for result.npz/result.json (default: the cache)")
    ap.add_argument("--frames", type=int, default=20, help="job: number of saved frames")
    ap.add_argument("--dt-scale", type=float, default=1.0, help="job: time step as a fraction of the stable one")
    a = ap.parse_args(argv)
    raw = {}
    for kv in a.values:
        k, _, v = kv.partition("=")
        raw[k] = v if k == "alloy" else float(v)
    if a.command == "serve":
        return serve(a.host, a.port)
    p, warn = validate(raw)
    for w in warn:
        print("warning:", w, file=sys.stderr)
    if a.command == "instant":
        print(json.dumps(instant(p), indent=1))
    else:
        os.nice(10)
        out = Path(a.out or CACHE / job_key(p))
        out.mkdir(parents=True, exist_ok=True)
        run_job(p, out, a.frames, a.dt_scale)
        print(out / "result.json")


if __name__ == "__main__":
    main()
