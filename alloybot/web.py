"""Local web front end of AlloyBot furnace model: ``python -m alloybot.web [serve|instant|job] [name=value ...]``.

Serves ``alloybot/web.html`` and a JSON API, by default on 127.0.0.1 only. Three tiers of computation:

1. instant: the closed forms of :mod:`alloybot.theory` and the drop balance of :mod:`alloybot.pool`, with an interval
   from one-at-a-time changes of the unknown inputs (``UNKNOWN``) to their low and high values;
2. minutes: a coarse 3-D :class:`alloybot.pool.Pool` run in a subprocess, cached by a hash of its inputs and the model source;
3. precomputed: the ``.npz`` files under ``results/arc`` and ``results/pool``, downsampled.

The API takes only the numbers named in ``PARAMS`` (clamped to their hard limits), the alloy names of ``ALLOYS`` and the
case names found under ``results/``; anything else is rejected with HTTP 400. See docs/web.md.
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

from . import metal as M
from . import theory as T

HERE, ROOT = Path(__file__).parent, Path(__file__).parent.parent
RESULTS = ROOT / "results"
CACHE = Path(os.environ.get("ALLOYBOT_WEB_CACHE", Path.home() / ".cache" / "alloybot-web"))
TIP = "published (Selvaraj & Kube 2026)"
# name: label, unit, default, hard limits (clamped), validated range (warned), status, source, factor to SI
PARAMS = {f"I{k}": (f"Current, electrode {k} ({45 + 90 * (k - 1)} deg)", "A", 115.0, (0.0, 600.0), (0.0, 460.0), "published",
                    "4 x 115 A in the vapour test; arc model run for single arcs of 50-460 A", 1.0) for k in range(1, 5)}
PARAMS.update({
    "period": ("Stepping period (0 = steady)", "s", 0.0, (0.0, 60.0), (0.0, 5.0), "not published", "pattern stepped clockwise once per quarter period; 3-D runs at 0.2, 1 and 5 s", 1.0),
    "tilt": ("Rod tilt from the vertical", "deg", 35.0, (0.0, 60.0), (25.0, 45.0), "estimated", "from photographs; arc runs 25-45 deg", math.pi / 180),
    "gap": ("Tip height above the melt", "mm", 5.0, (1.0, 15.0), (3.0, 8.0), "assumed", "not published; arc runs 3-8 mm", 1e-3),
    "r_tip": ("Radius of the circle of tips", "mm", 6.0, (0.0, 20.0), (5.0, 7.0), "estimated", "from photographs; only 6 mm was run", 1e-3),
    "rod": ("Rod diameter", "mm", 3.2, (1.0, 6.4), (2.4, 4.0), "assumed", "common welding rod, 60 deg cone; drawn in the scene, enters only the arc model", 1e-3),
    "pressure": ("Argon pressure", "kPa", 101.325, (10.0, 200.0), (90.0, 110.0), "assumed", "1 atm; the gas tables and the 3-D run are at 1 atm, pressure enters the Al loss only", 1e3),
    "volume": ("Button volume", "cm3", 3.4, (0.3, 60.0), (1.0, 25.0), "published", "1-5 cm3 basic crucible (3.4 shown), 25 cm3 large crucible", 1e-6),
    "h_contact": ("Contact conductance, button to hearth", "W/m2K", 6.0e3, (100.0, 1e5), (M.P["h_contact"][1], M.P["h_contact"][2]), "inferred", "posterior median 6e3 [3.1e3, 8e3] from AlloyBot's published observations (results/design/ensemble.md); literature: " + M.P["h_contact"][3], 1.0),
    "emissivity": ("Emissivity of the solid", "1", M.V["emissivity"], (0.05, 1.0), (0.30, 0.45), "literature", M.P["emissivity"][3], 1.0),
    "t_melt": ("Arc time per melt", "s", 20.0, (0.5, 600.0), (10.0, 150.0), "published", "2 min cycles in the vapour test; 20 s recommended for 3.4 cm3 (results/design/optimise.md); also the length of a 3-D run", 1.0),
    "n": ("Grid cells across (3-D run)", "cells", 16.0, (8.0, 48.0), (24.0, 48.0), "numerical", "results use 24-48 cells; coarser runs are qualitative", 1.0),
})
ALLOYS = {"Ti-6Al-4V": {}}  # name: overrides of alloybot.metal.V; add an alloy as a full property set here
PRESETS = {"4 x 115 A": [115.0] * 4, "50/20/30/40 A stepped": [20.0, 50.0, 40.0, 30.0], "single electrode": [460.0, 0.0, 0.0, 0.0]}
# unknown inputs behind the interval: nominal, low, high, label, unit, source
UNKNOWN = {k: (*M.P[k][:3], l, u, M.P[k][3]) for k, l, u in (
    ("arc_efficiency", "arc efficiency", "1"), ("arc_voltage", "arc voltage", "V"), ("sigma_q", "heat-flux radius", "m"), ("sigma_j", "current radius", "m"),
    ("mu", "liquid viscosity", "Pa s"), ("k_liq", "liquid conductivity", "W/mK"), ("dgamma_dT", "surface tension slope", "N/mK"),
    ("gamma_Al", "Al activity coefficient", "1"), ("latent", "latent heat", "J/kg"), ("emissivity_liquid", "emissivity of the liquid", "1"))}
UNKNOWN.update({
    "T_col": (13e3, 12e3, 15e3, "column axis temperature", "K", "mid-gap axis of the arc runs 12-13 kK, Hsu 15 kK (results/arc/README.md sec. 1, 5)"),
    "T_jet": (17e3, 15e3, 21e3, "peak arc temperature", "K", "4 x 115 A runs 16.8-17.7 kK; Hsu 200 A 21.2 kK"),
    "j_max": (1.2e8, 6e7, 2.4e8, "cathode current density", "A/m2", "Hsu et al. 1983; assumption for 3.2 mm rods (results/arc/ASSUMPTIONS.md)"),
    "film": (1e-3, 3e-4, 1e-3, "argon film thickness for evaporation", "m", "assumed, 0.3-1 mm (results/pool/HANDOFF.md)"),
})
# output: label, unit, display scale from SI, provenance, preliminary, formula (text), formula (TeX), group, sparkline input
G_ARC, G_HEAT, G_MELT, G_FLOW, G_EVAP = "Arc", "Heat to the button", "Melt", "Flow and mixing", "Evaporation"
OUTPUTS = {
    "E_col": ("Column electric field", "V/mm", 1e-3, "formula", False, "radiation-limited column at the column temperature (theory.column_field)",
              r"E=\sqrt{4\pi\varepsilon_N(T_c)/\sigma(T_c)}", G_ARC, "T_col"),
    "a_col": ("Column radius, largest current", "mm", 1e3, "formula", False, "channel that carries the current at that field (theory.column_radius)",
              r"a=\sqrt{I_{\max}/(\pi\sigma E)}", G_ARC, "scale"),
    "p_pinch": ("Pinch pressure at the cathode", "Pa", 1.0, "formula", True, "exponential cathode current profile (theory.pinch_pressure_exponential)",
                r"p_c=\left(\ln 2-\tfrac12\right)\frac{\mu_0 I_{\max} j_{\max}}{2\pi}", G_ARC, "scale"),
    "u_jet": ("Cathode jet speed", "m/s", 1.0, "formula", True, "Maecker jet from the pinch pressure, gas density at the peak arc temperature (theory.jet_speed)",
              r"v=\sqrt{2p_c/\rho(T_{\rm jet})}", G_ARC, "scale"),
    "P_anode": ("Arc heat landing on the button", "W", 1.0, "formula", True, "a Gaussian of radius sigma_q at each arc foot, the part that falls on the button (pool.captured_fraction)",
                r"P=\eta V\sum_k I_k\,f_{\rm cap}(R,r_f,\sigma_q)", G_HEAT, "scale"),
    "q_peak": ("Peak heat flux, largest current", "MW/m2", 1e-6, "formula", True, "peak of the Gaussian heat flux of the largest current",
               r"q=\eta V I_{\max}/(2\pi\sigma_q^2)", G_HEAT, "scale"),
    "P_rad": ("Radiated by the button", "W", 1.0, "reduced model", False, "free surface at the bulk temperature, spots at the peak temperature (pool.drop_balance)",
              r"P_{\rm rad}=\epsilon\sigma_{SB}\left[(T^4-T_w^4)(A_f-A_s)+((T+\Delta T)^4-T_w^4)A_s\right]", G_HEAT, "emissivity"),
    "P_hearth": ("Into the water-cooled hearth", "W", 1.0, "reduced model", False, "through the skull and the contact conductance (pool.drop_balance)",
                 r"P_h=A_c\,(T_m-T_w)/(s/k_s+1/h)", G_HEAT, "h_contact"),
    "melt_fraction": ("Melt fraction", "%", 100.0, "reduced model", False, "steady balance of a sessile drop, 150 deg contact angle; well-mixed liquid (pool.drop_balance)",
                      r"f=1-V_{\rm skull}(s)/V", G_MELT, "h_contact"),
    "skull": ("Skull thickness", "mm", 1e3, "reduced model", False, "solid layer that carries the heat left over to the hearth (pool.drop_balance)",
              r"s=k_s\left[(T_m-T_w)A_c/P_{\rm free}-1/h\right]", G_MELT, "h_contact"),
    "T_bulk": ("Bulk melt temperature", "K", 1.0, "reduced model", False, "melting point while a skull exists, else the balance temperature (pool.drop_balance)",
               r"P=\text{losses}(T)+hA_c(T-T_w)", G_MELT, "h_contact"),
    "T_peak": ("Hottest surface temperature", "K", 1.0, "reduced model", True, "bulk temperature plus the superheat under the spots (pool.drop_balance)",
               r"T_{\rm peak}=T+\Delta T", G_MELT, "scale"),
    "dT_spot": ("Superheat under an arc spot", "K", 1.0, "formula", True, "thermocapillary boundary layer under the spot (theory.marangoni_superheat)",
                r"\Delta T=\frac{q}{k}\sqrt{\alpha\sigma_q/u_M}", G_MELT, "scale"),
    "t_melt_min": ("Time to melt, lower bound", "s", 1.0, "formula", False, "all landed heat goes into heating and melting the button",
                   r"t\ge m\,[c_p(T_s-T_w)+L]\,f/P", G_MELT, "volume"),
    "F_four": ("Gas thrust of the arcs, merged on the foot ring", "mN", 1e3, "formula", False, "N spots on the foot ring merging into one column of 3.7 mm (theory.merged_ring_thrust, manuscript Eq. 31)",
               r"F=\frac{\mu_0I^2}{4\pi}\Big[\ln\frac{a_m}{R_r}-\frac14+\frac1N\Big(\ln\frac{R_r}{a_c}+\frac14\Big)-\frac{\ln N}{N}\Big]", G_ARC, "scale"),
    "F_one": ("Gas thrust of one arc carrying all the current", "mN", 1e3, "formula", False, "the same total current through one electrode (theory.merged_ring_thrust with N = 1)",
              r"F_1=\frac{\mu_0I^2}{4\pi}\ln\frac{a_m}{a_c(I)}", G_ARC, "scale"),
    "u_L": ("Lorentz speed in the melt", "m/s", 1.0, "formula", False, "spot currents merged into one column below the surface (theory.lorentz_speed_ring)",
            r"u_L=\frac{I}{2\pi a_{\rm eff}}\sqrt{\mu_0/\rho},\ a_{\rm eff}^2=\sigma_j^2+r_f^2/2", G_FLOW, "scale"),
    "u_L_one": ("Lorentz speed, one arc carrying all the current", "m/s", 1.0, "formula", False, "the same total current through one spot (theory.lorentz_speed)",
                r"u_1=\frac{I}{2\pi\sigma_j}\sqrt{\mu_0/\rho}", G_FLOW, "scale"),
    "u_M": ("Marangoni surface speed", "m/s", 1.0, "formula", False, "thermocapillary flow under the heat flux at low Prandtl number (theory.marangoni_speed)",
            r"u_M=\sqrt{|\gamma_T|\,q\sqrt{\alpha\nu}/(\mu k)}", G_FLOW, "scale"),
    "t_mix": ("Mixing time, lower bound", "s", 1.0, "formula", False, "chaotic stirring at the fastest speed; the coarse 3-D runs mix 3-15 times slower (theory.mixing_time)",
              r"t\ge\frac{L}{2u}\ln\frac{uL}{D},\ u=\max(u_L,u_M)", G_FLOW, "scale"),
    "al_loss": ("Al evaporation rate", "mg/s", 1e6, "reduced model", True, "Hertz-Knudsen in series with Stefan flow through the argon film, spots at the peak temperature (metal.evaporation)",
                r"\dot m=\sum_{\rm surface} j_{\rm Al}(T)\,A", G_EVAP, "h_contact"),
    "al_loss_wt": ("Al lost per melt", "wt.%", 100.0, "reduced model", True, "evaporation rate times the melt time, over the button mass",
                   r"\Delta w=\dot m\,t_{\rm melt}/m", G_EVAP, "h_contact"),
}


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
    from .properties import KEYS, LOG, load

    g = load()
    tab = np.asarray(g.table)
    return g.t0 + g.dt * np.arange(tab.shape[0]), tab, KEYS, LOG


def gas(T):
    """Argon properties at T, numpy linear interpolation of the same table as properties.load()(T)."""
    Tg, tab, keys, log = _gas()
    return {k: (np.exp if k in log else float)(np.interp(T, Tg, tab[:, j])) for j, k in enumerate(keys)}


A_MERGED = 3.7e-3  # radius of the merged column, manuscript Sec. III (thrust of the jet)


@lru_cache(maxsize=4096)
def _balance(volume, power, h, film, q, nact, over):
    from . import pool as P

    return P.drop_balance(volume, power, h, film=film, q_peak=q, n_spots=nact, **dict(over))


def reduced(s, u):
    """Nominal outputs in SI for inputs ``s`` (SI) and unknowns ``u``. Swap point for alloybot.design when it lands."""
    from . import pool as P

    I = np.array([s[f"I{k}"] for k in range(1, 5)])
    Itot, Imax, nact = I.sum(), I.max(), int((I > 0).sum())
    v = {**M.V, **ALLOYS[s["alloy"]], **{k: u[k] for k in u if k in M.V}, "emissivity": s["emissivity"]}
    gc, gj = gas(u["T_col"]), gas(u["T_jet"])
    E = T.column_field(gc["sigma"], gc["nec"])
    drop = P.sessile_drop(s["volume"])
    r_f = abs(s["r_tip"] - s["gap"] * np.tan(s["tilt"]))  # arc foot: the rod axis continued to the melt (pool.electrodes)
    eta_V = v["arc_efficiency"] * v["arc_voltage"]
    power = eta_V * Itot * P.captured_fraction(drop["max_radius"], r_f, v["sigma_q"])
    q = eta_V * Imax / (2 * np.pi * v["sigma_q"] ** 2)
    alpha, nu = v["k_liq"] / (v["rho"] * v["cp_liq"]), v["mu"] / v["rho"]
    uM = T.marangoni_speed(v["dgamma_dT"], q, v["mu"], v["k_liq"], nu, alpha)
    uL = T.lorentz_speed_ring(Itot, nact, v["sigma_j"], r_f, v["rho"])
    b = _balance(s["volume"], power, s["h_contact"], u["film"], q, nact, tuple(sorted((k, x) for k, x in v.items() if k != "h_contact")))
    vap = {**M.VAPOUR, "Al": (*M.VAPOUR["Al"][:3], u["gamma_Al"] * M.X["Al"])}  # the activity coefficient is an unknown input
    al = lambda T_: float(M.evaporation(np.float64(T_), u["film"], p=s["pressure"], species=vap)[0]["Al"])
    As = min(nact * np.pi * v["sigma_q"] ** 2, b["free_area"])
    loss = al(b["T_peak"]) * As + al(b["T_bulk"]) * (b["free_area"] - As)
    mass = v["rho"] * s["volume"]
    p_c = T.pinch_pressure_exponential(Imax, u["j_max"])
    a_c = lambda I_: np.sqrt(I_ / (np.pi * u["j_max"]))
    F4, F1 = T.merged_ring_thrust(Itot, nact, max(r_f, a_c(Imax)), a_c(Imax), A_MERGED), T.merged_ring_thrust(Itot, 1, a_c(Itot), a_c(Itot), A_MERGED)
    return dict(E_col=E, a_col=T.column_radius(Imax, gc["sigma"], gc["nec"]), p_pinch=p_c, u_jet=T.jet_speed(Imax, None, gj["rho"], j_max=u["j_max"]),
                P_anode=power, P_rad=b["P_rad"], P_hearth=b["P_hearth"], F_four=F4, F_one=F1, u_L_one=T.lorentz_speed(Itot, v["sigma_j"], v["rho"]), q_peak=q, u_L=uL, u_M=uM, dT_spot=T.marangoni_superheat(q, v["sigma_q"], uM, v["k_liq"], alpha), skull=b["skull"],
                melt_fraction=b["melt_fraction"], T_bulk=b["T_bulk"], T_peak=b["T_peak"], al_loss=loss, al_loss_wt=loss * s["t_melt"] / mass,
                t_melt_min=mass * (v["cp_sol"] * (v["T_sol"] - v["T_water"]) + v["latent"]) * b["melt_fraction"] / power,
                t_mix=T.mixing_time(drop["contact_radius"], max(uL, uM), 5e-9), boils=b["boils"])


@lru_cache(maxsize=256)
def _instant(key):
    s = si(dict(key))
    s["alloy"] = dict(key)["alloy"]
    u0 = {k: x[0] for k, x in UNKNOWN.items()}
    f0 = reduced(s, u0)
    dev = {k: [] for k in OUTPUTS}
    for name, (_, lo, hi, *_r) in UNKNOWN.items():
        for x in (lo, hi):
            f = reduced(s, {**u0, name: x})
            for k in OUTPUTS:
                dev[k].append((name, float(f[k] - f0[k])))
    out = []
    for k, (label, unit, scale, prov, prelim, formula, *_) in OUTPUTS.items():
        up = math.sqrt(sum(max(d, 0.0) ** 2 for _, d in dev[k]))
        dn = math.sqrt(sum(min(d, 0.0) ** 2 for _, d in dev[k]))
        drivers = {}
        for name, d in dev[k]:
            drivers[name] = max(drivers.get(name, 0.0), abs(d) * scale)
        top = 1.0 if k == "melt_fraction" else math.inf  # every output is >= 0; a fraction is <= 1
        out.append(dict(key=k, label=label, unit=unit, value=float(f0[k]) * scale, lo=max(float(f0[k]) - dn, 0.0) * scale, hi=min(float(f0[k]) + up, top) * scale,
                        provenance=prov, preliminary=prelim, formula=formula,
                        drivers=sorted(([n, d] for n, d in drivers.items() if d > 0), key=lambda x: -x[1])[:6]))
    return out, bool(f0["boils"])


def instant(p):
    """Tier 1: every output with value, interval, unit, provenance and formula; plus the transient design model."""
    t0 = time.time()
    out, boils = _instant(tuple(sorted(p.items())))
    warn = ["the drop balance reaches the boiling point: outside the validity of the model"] if boils else []
    return dict(outputs=out, warnings=warn, design=design_outputs(p), wall_ms=1e3 * (time.time() - t0), command=command("instant", p))


@lru_cache(maxsize=256)
def _design(key):
    """alloybot.design.predict at the 16 / 50 / 84 % contact conductance of the posterior (results/design/operating_map.json)."""
    from . import design as Dm

    p = dict(key)
    hq = json.loads((RESULTS / "design" / "operating_map.json").read_text())["h"]
    s = si(p)
    I = tuple(float(s[f"I{k}"]) for k in range(1, 5))
    geo = dict(Dm.NOMINAL, tilt=p["tilt"], gap=s["gap"], r_tip=s["r_tip"], pressure=s["pressure"])
    runs = {q: Dm.predict(dict(geo, h=hq[q]), I, float(s["t_melt"]), float(s["volume"])) for q in ("h16", "h50", "h84")}
    keys = ("melt", "t_full", "skull", "superheat", "T_top", "T_cool10", "T_cool30", "P_hearth", "volts", "al_mg", "d_al_wt", "boils")
    return {k: [float(runs[q][k]) for q in ("h16", "h50", "h84")] for k in keys}


def design_outputs(p):
    """Design-model outputs [at h16, h50, h84], or None when alloybot/design.py or its results are missing."""
    try:
        return _design(tuple(sorted(p.items())))
    except (ImportError, FileNotFoundError, KeyError):
        return None


def command(kind, p):
    args = " ".join(f"{k}={p[k]:g}" for k in PARAMS)
    return f"python -m alloybot.web {kind} {args}" + (f" alloy={p['alloy']}" if p["alloy"] != "Ti-6Al-4V" else "")


# ---------------------------------------------------------------- tier 2: coarse 3-D pool runs
def model_hash():
    h = hashlib.sha256()
    for f in ("pool.py", "metal.py"):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()[:8]


def job_key(p):
    keep = {k: p[k] for k in PARAMS if k not in ("pressure", "rod")} | {"alloy": p["alloy"], "model": model_hash()}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def run_job(p, out, frames=20, dt_scale=1.0):
    """Coarse 3-D run of the button under the electrode currents; one frame of the fields per 1/frames of the melt time.

    The top cell is 4 times thinner than the others (as in the furnace runs): with equal cells the surface Newton
    balance of a coarse grid drives the top cells under the arcs to negative temperatures.
    A tracer is put in the lower half of the liquid at half the melt time (as in run_pool.simulate)."""
    import jax.numpy as jnp

    from . import pool as P

    s, out, t0 = si(p), Path(out), time.time()
    H = P.sessile_drop(s["volume"])["height"]
    R = math.sqrt(s["volume"] / (math.pi * H))  # cylinder of the drop's height and volume (run_pool.balance)
    I = jnp.asarray([s[f"I{k}"] for k in range(1, 5)])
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
            err = f"stopped early: {e} (the grid is too coarse for this case; try more cells)"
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
                raise BadInput("a 3-D run is in progress: cancel it or wait")
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            (d / "params.json").write_text(json.dumps(p))
            env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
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
    a, j = np.load(stem.with_suffix(".npz")), json.loads(stem.with_suffix(".json").read_text())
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
                    return self.send(404, dict(error="site data missing: run python scripts/build_site.py"))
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
        print(f"warning: listening on {host}: anyone who can reach this address can use the page (no authentication)", flush=True)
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
