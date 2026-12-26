"""Design study of the AlloyBot reduced model: python examples/alloybot/design_study.py [stage ...] (default: all stages, in order).

Stages: calibrate (arc fits, Nu fit, validation against the 3-D pool runs), ensemble (prior and conditioned Monte Carlo),
sobol, fisher (measurement ranking), optimise, predict. Writes results/design/*.md and *.json.
"""
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).parent.parent))
from alloybot import design as D  # noqa: E402

OUT = D.RES / "design"
OUT.mkdir(parents=True, exist_ok=True)
POOL = D.RES / "pool"
BASE = dict(currents=(115.0,) * 4, t_on=120.0, volume=3.4e-6)
VOLS = {"2.6": 2.6e-6, "3.4": 3.4e-6, "10": 10e-6, "25": 25e-6}
ARC = "arc"  # outputs that move when the arc model's voltage/cathode fix lands
POOLFIX = "pool"  # outputs that move with the new evaporation law and resolved surface layer
CHANGES = {"volts": ARC, "P_electrode": ARC, "P_hearth": ARC, "t_full": ARC, "T_top": POOLFIX, "T_spot": POOLFIX, "superheat": POOLFIX,
           "al_mg": POOLFIX, "mass_mg": POOLFIX, "d_al_wt": POOLFIX, "u_M": POOLFIX, "t_mix": POOLFIX, "skull": ARC, "melt": ARC}
md = lambda rows: "\n".join("| " + " | ".join(str(c) for c in r) + " |" if i != 1 else r for i, r in enumerate(rows))


def table(header, rows):
    return md([header, "|" + "---|" * len(header)] + rows)


def write(name, text):
    (OUT / name).write_text(text.rstrip() + "\n")
    print(text, flush=True)


def wq(x, w, q):
    """Weighted quantiles."""
    i = np.argsort(x)
    c = np.cumsum(w[i]) / w.sum()
    return np.interp(q, c, x[i])


# ---------------------------------------------------------------- calibration and validation
SPOT_GAUSS = 2.5e-3  # pool default sigma_q, used by the edge runs (Gaussian spots, 0.67 x 13 V per ampere)


def cases():
    """3-D furnace runs as reduced-model inputs: (name, R, H, landed W, q_peak, spots, spot radius, h, t_end, json)."""
    out = []
    for f in sorted(POOL.glob("furnace_*.json")):
        d = json.loads(f.read_text())
        if "melt_history" not in d or "R" not in d:
            continue
        name = f.stem.replace("furnace_", "")
        maps = "landed" in d
        spots = 1 if "all_on_one" in name else 3 if "zero_one" in name else 4
        out.append((name, d["R"], d["H"], d["final"]["P_arc"], d["profile"]["q_peak"], spots, D.spread_fit()["s1"] if maps else SPOT_GAUSS,
                    d["h_contact"], d["final"]["t"], d))
    return out


def reduced(c, nu=None):
    name, R, H, P, q, ns, a, h, t, _ = c
    if name.startswith(("two_", "foot", "mean_")):  # two-state contact runs (1e3 / 3e4 W/m2K) with the current emittances (0.39 solid, 0.32 liquid)
        p = dict({k: jnp.asarray(v) for k, v in D.NOMINAL.items()}, h=jnp.asarray(h), h_liquid=jnp.asarray(3e4))
    else:  # the earlier 3-D runs: one h, emittance 0.30
        p = dict({k: jnp.asarray(v) for k, v in D.NOMINAL.items()}, h=jnp.asarray(h), h_liquid=jnp.asarray(h), emissivity=jnp.asarray(0.30), emissivity_solid=jnp.asarray(0.30))
    hist = np.asarray(D.column(R, H, P, jnp.asarray([q]), ns, a, 1e9, p, t_end=float(t), nu=nu))
    return dict(zip(D.KEYS, hist.T))


def compare(c, nu=None):
    """Reduced vs 3-D for one run: list of (output, reduced, 3-D)."""
    r, d = reduced(c, nu), c[-1]
    mh = np.array(d["melt_history"])
    at = lambda k, t: float(np.interp(t, r["t"], r[k]))
    T = r["t"][-1]
    rows = [(f"melt at {t:g} s", at("melt", t), float(np.interp(t, mh[:, 0], mh[:, 1]))) for t in (2, 5, 10) if t < mh[-1, 0]]
    fin = d["final"]
    rows += [("melt at end", at("melt", T), fin["melt_fraction"]), ("skull mm", 1e3 * at("skull", T), d["profile"]["skull_mean_mm"]),
             ("P hearth W", at("P_hearth", T), fin["P_hearth"]), ("P top W", at("P_rad", T) + at("P_evap", T), fin["P_rad"]),
             ("P side W", at("P_side", T), fin["P_side"]), ("T surface max K", at("T_spot", T), fin["T_surf_max"]),
             ("T surface mean K", at("T_top", T), fin["T_surf_mean"]), ("Al film mg/s", 1e6 * at("al_rate", T), 1e3 * d["al_loss_g_per_s"]["argon_film_1mm"])]
    return rows


def calibrate():
    a, s = D.arc_fit(), D.spread_fit()
    rows = [[n, "/".join("%g" % i for i in I), "%.0f" % Q, "%.2f" % (Q / sum(I)), "%+.1f %%" % (100 * e)] for n, I, Q, e in a["rows"]]
    chk = [[n, "/".join("%g" % i for i in I), "%.0f" % Q, "%.2f" % (Q / sum(I)), "%+.1f %%" % (100 * e)] for n, I, Q, e in a["checks"]]
    sp = D.arc_spread()
    spv = np.array(list(sp.values()))
    txt = ["# Arc calibration of the reduced model", "", f"Arc run records read from `{D.arc_dir().relative_to(D.RES.parent)}`. These are the time-accurate "
           "runs with the density-rate term, the common time step and the opening condition on the open faces (cc6da5e, results/arc/README.md). "
           "The anode heat of each is the time mean over the second half of its record (electron and conduction mean maps; the radiation map is "
           "the last instant), from the maps in `results/design/arc_maps/opening/` (`totals.json`). The maps of the earlier solver are kept in "
           "`results/design/arc_maps/earlier_solver/` and are not used in the fit.", "",
           f"Anode heat per ampere of one electrode q(I) = {a['q115']:.2f} V (I/115 A)^{a['bq']:.3f} (gap/5 mm)^{a['gap_q']:.3f}. The two fitted "
           "runs are the four-arc furnace at 80 and 115 A per electrode on the same 0.2 mm grid, so the two parameters pass through both and the "
           "misfit is zero by construction. The 4 x 150 A run stopped with the temperature at the end of the property table and the 0.14 mm run "
           "stopped at a corner cell (results/arc/README.md), so no map exists above 115 A per electrode and q at higher currents is an "
           "extrapolation of the exponent. The gap exponent comes from the earlier 4 x 115 A runs at 3, 5 and 8 mm (results/arc/earlier).", "",
           table(["run", "currents (A)", "anode heat (W)", "W/A", "fit error"], rows), "",
           "Check against the one 460 A arc of the same solver, not fitted (one arc on the axis, a different geometry from the furnace):", "",
           table(["run", "current (A)", "anode heat (W)", "W/A", "fit at 460 A per electrode"], chk), ""]
    txt += [f"Spread from the earlier solver: over {len(sp)} converged 4 x 115 A runs that change one input each (anode temperature, tilt, foot "
            f"ring, transport tables, conductivity floor, arc blow, grid), the anode heat relative to the reference run ranges {spv.min():.2f}-{spv.max():.2f} "
            f"(median {np.median(spv):.2f}, rms deviation {100 * np.sqrt(np.mean((spv - 1) ** 2)):.0f} %). Runs not converged at the update cap, "
            "the 3 and 8 mm gaps (used through the gap exponent) and the diverged thermionic runs are excluded. The new solver has no such runs yet.", "",
            "Against measurements the arc model under-predicts the jet momentum by about half (Lin-Eagar centre pressure 60-70 % low, Hsu "
            "jet speed about 40 % low) and the anode heat-flux width by 25-55 % (Tsai-Eagar) (results/arc/README.md). The prior on the "
            "multiplier qa is therefore widened to 0.6-1.4, beyond the run-to-run spread, and a radius multiplier `width` (0.9-1.7) on "
            "the flux Gaussians below is added. Both ranges are assumed.", ""]
    txt += [f"Spread of the anode heat of one spot (time-mean map of {D.FIT_RUNS[0]}): {s['w']:.3f} of it in a Gaussian of radius {1e3 * s['s1']:.2f} mm, "
           f"the rest in one of {1e3 * s['s2']:.1f} mm. Misfit of the captured fraction inside 2-17 mm: rms {100 * s['rms']:.1f} % (absolute); peak flux "
           f"{s['peak_fit'] / 1e6:.0f} MW/m2 against {s['peak_map'] / 1e6:.0f} in the map.", "",
           "The arc model's voltage is not used: it is 20-27 % below Hsu et al. at 100-300 A (results/arc/README.md). The voltage the twin predicts is "
           "anode heat / (eta I), with eta the anode share of the electrical power (prior 0.62-0.92)."]
    write("arc_fit.md", "\n".join(txt))
    # Nu: one fit on furnace_edge_base_n24, then the rest is validation
    cs = cases()
    base = [c for c in cs if c[0] == "edge_base_n24"][0]
    nus = np.array([1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16])
    cost = [np.mean([np.log((r + 0.02) / (t + 0.02)) ** 2 for k, r, t in compare(base, nu) if "melt" in k or "skull" in k or "hearth" in k]) for nu in nus]
    nu = float(nus[int(np.argmin(cost))])
    D.NU_FILE.write_text(json.dumps(dict(nu=nu, cost=dict(zip(nus.tolist(), cost)), fitted_on="furnace_edge_base_n24")))
    D.NU = D.NOMINAL["nu"] = nu
    D.column.clear_cache()
    rows, err, err4 = [], {}, {}
    for c in cs:
        for k, r, t in compare(c):
            rel = (r - t) / max(abs(t), 0.05 if "melt" in k else 0.1 if "skull" in k else 1e-12)
            if c[0] != "edge_base_n24":
                err.setdefault(k, []).append(rel)
                if "small_button" not in c[0]:
                    err4.setdefault(k, []).append(rel)
            rows.append([c[0], k, "%.3g" % r, "%.3g" % t, "%+.0f %%" % (100 * rel)])
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    summ = [[k, len(v), "%+.0f %%" % (100 * np.median(v)), "%.0f %%" % (100 * rms(v)), "%.0f %%" % (100 * np.max(np.abs(v))),
             "%.0f %%" % (100 * rms(err4[k])), "%.0f %%" % (100 * np.max(np.abs(err4[k])))] for k, v in err.items()]
    txt = ["# Reduced model against the 3-D pool runs", "",
           f"Liquid conductivity multiplier Nu = {nu:g}, the best of {nus.tolist()} on furnace_edge_base_n24 (melt history, skull, hearth power); "
           "every other row is a prediction. Inputs per run: its landed power, peak flux, number of spots, contact conductance, 1 mm film, and "
           "the emittance of that run: 0.30 for the single-conductance runs, which predate the change, and 0.39 solid / 0.32 liquid for the "
           "two-state runs (two_*, foot*, mean_*). Melt-fraction and skull errors are relative to max(value, 0.05) and "
           "max(value, 0.1 mm). Error summary over the runs other than the fitted one:", "",
           table(["output", "runs", "median error", "rms error", "max |error|", "rms without the 4 mm button", "max without it"], summ), "",
           "The 4 mm button (edge_small_button_n24) is the one large outlier: the 3-D run melted it at 4400 K with the evaporation law of that "
           "time, which had no boiling pin; the reduced model uses the current law, pins the surface at boiling and does not melt it through. "
           "Both error sets are given; neither is preferred.", "",
           "Runs with the two-state contact (solid 1e3, liquid 3e4 W/m2K) and the current emittances (results/pool/foot_ring.md, "
           "two_state.md): foot ring 2.5 / 4 / 6 mm (foot*_gauss), molecular transport x3 and x9 (foot2.5_mix3 / mix9: the reduced model "
           "is run at the same nominal Nu, so these rows measure how much of the 3-D change the fixed multiplier misses), and one 2-min "
           "melt of 2.6, 3.4 (stepped currents) and 25 cm3. Melt fraction at the end, reduced / 3-D: " + "; ".join(
               f"{c[0]} {r:.2f} / {t:.2f}" for c in cs if c[0].startswith(("two_", "foot", "mean_")) for k, r, t in compare(c) if k == "melt at end") +
           ". With the two-state contact evaluated implicitly inside the Newton step, the bottom cell settles smoothly at the intermediate "
           "melt fraction whose conductance carries the steady hearth power, matching the 3-D hearth power within 14 % rms (22 % max, excluding "
           "the boiling 4 mm button). The 3-D 25 cm3 Gaussian run reaches 0.33 at 120 s (last logged sample, 0.336 in the final state, still rising) while the 1-D column spreads heat across "
           "the full button area and reaches 0.63.", "",
           "T surface max and Al loss compare the boundary-layer spot estimate with 3-D values that are "
           "artefacts of the old evaporation law and under-resolved surface layer; they are listed, not validated.", "",
           table(["run", "output", "reduced", "3-D", "error"], rows)]
    write("validation.md", "\n".join(txt))
    json.dump(dict(nu=nu, note="reduced model against the 3-D pool runs; relative errors (melt and skull against max(value, 0.05) / 0.1 mm)", errors={k: dict(median=float(np.median(v)), rms=float(np.sqrt(np.mean(np.square(v))))) for k, v in err.items()}), open(OUT / "validation.json", "w"), indent=1)
    (OUT / "model_error.json").write_text(json.dumps({k: dict(rms=rms(v), median=float(np.median(v)), max_abs=float(np.max(np.abs(v))), runs=len(v),
                                                              rms_without_4mm_button=rms(err4[k]), max_abs_without_4mm_button=float(np.max(np.abs(err4[k]))),
                                                              runs_without_4mm_button=len(err4[k])) for k, v in err.items()}, indent=1))


def model_error():
    """Relative rms error of the reduced model per output, from validation.json, for the measurement noise."""
    e = json.loads((OUT / "validation.json").read_text())["errors"]
    g = lambda k, d: e.get(k, {}).get("rms", d)
    return dict(P_hearth=g("P hearth W", 0.1), T_top=g("T surface mean K", 0.1), skull=g("skull mm", 0.5), t_full=0.2)


# ---------------------------------------------------------------- ensembles
N_ENS = 2048


def sample(n=N_ENS, seed=0):
    u = qmc.Sobol(len(D.NAMES), seed=seed).random(n)
    return u, D.from_unit(jnp.asarray(u))


def run(P, **kw):
    """vmap of predict over a parameter batch, in chunks."""
    f = jax.jit(jax.vmap(lambda p: D.predict(p, **{**BASE, **kw})))
    n = len(next(iter(P.values())))
    outs = [f({k: v[i:i + 256] for k, v in P.items()}) for i in range(0, n, 256)]
    return {k: np.concatenate([np.asarray(o[k]) for o in outs]) for k in outs[0]}


FULL = D.FULL  # skull thickness (m) at or below which the button counts as melted through
SKULL_W = 0.05e-3  # m: width of the soft step on the thinnest skull (about 0.005 of the button height, the former step in melt fraction)
N_CYCLES, AL_SIGMA = 5, 0.6  # Ti-6Al-4V melts per button (assumed: the 5 x 2 min of the Fig. 6c test); EDX +-1 at.% ~ +-0.6 wt.% Al


def facts(o34, o25, o26, o26t=None):
    """Soft likelihoods of AlloyBot's published observations (reference/Selvaraj_Kube_2026_AlloyBot_preprint.pdf).
    F1: a 3.4 cm3 button is made (fully melts within a 2-min melt at 4 x 115 A; Fig. 6d).
    F3: Ti-6Al-4V weighed 6.5 wt.% Al, measured 6.4 by EDX (+-1 at.%) after melting (Table 2): the Al lost over N_CYCLES
        melts of the 2.6 cm3 (11 g, SI as read by the coordinator) button is 0.1 +- 0.6 wt.% (melt count assumed).
        F3 also requires the button to keep its mass to within 2 % over the five melts (inferred, not stated: the metallic
        constituents match the weighed values to +-1 at.%, so no gross evaporation).
    F2a/F2b: 25 cm3 is the stated practical limit (Sec. 2.3; a 25 cm3 Ti-6Al-4V button was made). Read as 'fully melts in
        one 2-min pass' (F2a) or 'does not, and needs the flips' (F2b); reported both ways, not used for predictions."""
    s = lambda x: 1 / (1 + np.exp(-x))
    loss = N_CYCLES * o26["d_al_wt"]
    mass = N_CYCLES * o26["mass_mg"] / (1e6 * D.V["rho"] * 2.6e-6)
    out = {}
    if o26t is not None:  # same observation, total arc time unknown (one melt of 20-600 s stands for the whole history)
        mt = o26t["mass_mg"] / (1e6 * D.V["rho"] * 2.6e-6)
        out["F3t"] = np.exp(-0.5 * ((o26t["d_al_wt"] - 0.1) / AL_SIGMA) ** 2) * s((0.02 - mt) / 0.003)
        out["F3t_al_only"] = np.exp(-0.5 * ((o26t["d_al_wt"] - 0.1) / AL_SIGMA) ** 2)
    return dict(out, F3_al_only=np.exp(-0.5 * ((loss - 0.1) / AL_SIGMA) ** 2),
                F1=s((FULL - o34["skull_min"]) / SKULL_W), F3=np.exp(-0.5 * ((loss - 0.1) / AL_SIGMA) ** 2) * s((0.02 - mass) / 0.003),
                F2a=s((FULL - o25["skull_min"]) / SKULL_W), F2b=s((o25["skull_min"] - FULL) / SKULL_W))


FACTS = [  # name, what, source, status
    ("F1", "a 3.4 cm3 button melts through at 4 x 115 A within a 2-min melt", "preprint Fig. 6d (3.4 cm3 button in the basic crucible)",
     "published observation; 'within 2 min at 4 x 115 A' assumed"),
    ("F3", "Ti-6Al-4V weighed 6.5 wt.% Al, measured 6.4 by EDX (+-1 at.%, about +-0.6 wt.%)", "preprint Table 2",
     "composition published; button mass 2.6 cm3 from the SI as read by the coordinator; melt history NOT published: 5 x 2 min at 4 x 115 A is "
     "the Ti80Al20 vapour-lid test of the Fig. 6 caption, assumed here for Ti-6Al-4V"),
    ("F3 mass", "the button keeps its mass to within 2 % over its melts", "none", "assumed (inferred from metallic constituents matching to +-1 at.%)"),
    ("F2a / F2b", "25 cm3 is the practical limit, read as melts / does not melt through in one 2-min pass", "preprint Sec. 2.3, Fig. 6d",
     "published statement, interpretation assumed; scenarios only, not used"),
]


def ensemble():
    u, P = sample()
    t0 = time.time()
    O = {v: run(P, volume=x) for v, x in VOLS.items()}
    ut = qmc.Sobol(1, seed=7).random(len(u))[:, 0]  # total arc time of the Table 2 button, unknown: 20-600 s
    t_arc = 20.0 + 580.0 * ut
    f = jax.jit(jax.vmap(lambda p, t: D.predict(p, currents=(115.0,) * 4, t_on=t, volume=2.6e-6, t_end=610.0)))
    ot = [f({k: v[i:i + 256] for k, v in P.items()}, jnp.asarray(t_arc[i:i + 256])) for i in range(0, len(u), 256)]
    O26t = {k: np.concatenate([np.asarray(o[k]) for o in ot]) for k in ("d_al_wt", "mass_mg", "T_spot")}
    print("ensemble %.0f s" % (time.time() - t0))
    L = facts(O["3.4"], O["25"], O["2.6"], O26t)
    np.savez_compressed(OUT / "ensemble.npz", u=u, t_arc=t_arc, **{f"{v}_{k}": x for v, o in O.items() for k, x in o.items()}, **{f"w_{k}": x for k, x in L.items()})
    q5 = lambda k, w: dict(zip(("p05", "p16", "p50", "p84", "p95"), map(float, wq(np.asarray(P[k]), w, [0.05, 0.16, 0.5, 0.84, 0.95]))))
    ess = lambda w: float(w.sum() ** 2 / (w**2).sum())
    removed = lambda w: int((w < 0.05).sum())
    sets = {"F1 + F3 (used below)": L["F1"] * L["F3"], "F1 only (no assumed-history Al fact)": L["F1"],
            "F1 + F3 with arc time unknown (20-600 s)": L["F1"] * L["F3t"], "F1 + F3 Al only (no mass fact)": L["F1"] * L["F3_al_only"]}
    facts_block = [dict(name=n, what=wh, source=src, status=st,
                        members_removed_of=len(u), members_removed=removed({"F1": L["F1"], "F3": L["F3_al_only"], "F3 mass": L["F3"] / np.maximum(L["F3_al_only"], 1e-300)}[n]) if n != "F2a / F2b" else None)
                   for n, wh, src, st in FACTS]
    json.dump(dict(ensemble="F1 + F3 (used below)", effective_samples=ess(sets["F1 + F3 (used below)"]), params={k: q5(k, sets["F1 + F3 (used below)"]) for k in D.NAMES},
                   variants={lab: dict(effective_samples=ess(w), params={k: q5(k, w) for k in ("h", "h_liquid", "nu", "qa", "film", "width")}) for lab, w in sets.items()},
                   facts=facts_block,
                   nu_note=f"the effective Nusselt number absorbs model discrepancy. The 3-D runs fit 3 and the observations push it to a median near {q5('nu', sets['F1 + F3 (used below)'])['p50']:.0f}. No "
                           "separate discrepancy term is modelled",
                   units=dict(h="W/m2K, solid contact", h_liquid="W/m2K, liquid contact", film="m", pressure="Pa", gap="m", r_tip="m", tilt="deg"),
                   source="examples/alloybot/design_study.py ensemble"), open(OUT / "posterior.json", "w"), indent=1)
    rows = []
    for lab, w in [("prior", np.ones(len(u))), ("F1 (3.4 cm3 melts)", L["F1"]), ("F3 (Al 6.5 -> 6.4 wt.%, assumed 5 x 2 min, mass kept)", L["F3"])] + list(sets.items()) + [
            ("F1 + F3 + F2a (25 cm3 melts in one pass)", L["F1"] * L["F3"] * L["F2a"]), ("F1 + F3 + F2b (25 cm3 does not)", L["F1"] * L["F3"] * L["F2b"])]:
        q = lambda k, f=1.0: " / ".join("%.2g" % (f * x) for x in wq(np.asarray(P[k]), w, [0.05, 0.5, 0.95]))
        rows.append([lab, "%.0f" % ess(w), q("h"), q("qa"), q("eta"), q("film", 1e3), "%.2g" % wq(N_CYCLES * O["2.6"]["d_al_wt"], w, 0.5), q("h_liquid"), q("nu"),
                     " / ".join("%.0f" % x for x in wq(O["2.6"]["T_spot"], w, [0.05, 0.5, 0.95]))])
    frows = [[d["name"], d["what"], d["source"], d["status"], "-" if d["members_removed"] is None else f"{d['members_removed']} of {len(u)}"] for d in facts_block]
    write("ensemble.md", "\n".join(["# What AlloyBot's observations imply, and which of them are published", "",
                                    table(["fact", "what", "source", "status", "members it removes (weight < 0.05)"], frows), "",
                                    "History: F3 was used for Al only in the first round; the mass condition was added in the second. F2a (25 cm3 melts in one "
                                    "pass) leaves fewer than 10 of 2048 members and is reported as a scenario, not used.", "",
                                    f"{N_ENS} Sobol points of the prior (alloybot/design.py PRIOR); each member run for 2.6, 3.4, 10 and 25 cm3 at 4 x 115 A for "
                                    "120 s, and for 2.6 cm3 also with a total arc time drawn from 20-600 s (the unknown history of the Table 2 button). Cells: "
                                    "5 / 50 / 95 % of the weighted ensemble. qa multiplies the arc-model anode heat; eta (anode share of the electrical power) only "
                                    "enters the voltage and electrode-water predictions.", "",
                                    table(["observations used", "effective samples", "h solid contact (W/m2K)", "qa", "eta", "film (mm)", f"Al lost over {N_CYCLES} melts, median (wt.%)",
                                           "h liquid contact (W/m2K)", "Nu", "spot T at arc-off, 2.6 cm3 (K)"], rows), "",
                                    "The effective Nusselt number absorbs model discrepancy: the 3-D runs fit Nu = 3, the Al and mass conditions push it to a median "
                                    f"near {q5('nu', sets['F1 + F3 (used below)'])['p50']:.0f}, and no separate discrepancy term is modelled. Read a high Nu as 'the reduced model runs too hot for these facts', not as "
                                    "a measured stirring rate. Without the assumed-history Al fact (row 'F1 only') Nu is not constrained.", "",
                                    "AlloyBot's Al retention bounds the spot temperature at about 2460-2900 K (coordinator, from the same EDX number and the same assumed "
                                    "history). EDX has +-1 at.% uncertainty, about +-0.6 wt.% of Al."]))


def load_ensemble():
    d = np.load(OUT / "ensemble.npz")
    O = {v: {k[len(v) + 1:]: d[k] for k in d.files if k.startswith(v + "_")} for v in VOLS}
    return d["u"], O, d["w_F1"] * d["w_F3"]


# ---------------------------------------------------------------- global sensitivity
TARGETS = [("3.4", "t_full_or_ton", "time to full melt, 3.4 cm3 (s; arc time if never)"), ("3.4", "superheat", "superheat, 3.4 cm3 (K)"), ("3.4", "al_mg", "Al loss per cycle, 3.4 cm3 (mg)"),
           ("10", "melt", "melt fraction, 10 cm3"), ("25", "melt", "melt fraction, 25 cm3"), ("10", "skull", "skull, 10 cm3 (m)")]


def sobol(n=256):
    """First-order and total Sobol indices (Saltelli 2010 / Jansen estimators) under the prior, and the gradient-based
    share E[(dy/dz_i)^2] / sum under the F1+F3-conditioned ensemble."""
    d = len(D.NAMES)
    AB = qmc.Sobol(2 * d, seed=1).random(n)
    A, B = AB[:, :d], AB[:, d:]
    mats = [A, B] + [np.where(np.arange(d) == i, B, A) for i in range(d)]
    U = jnp.asarray(np.concatenate(mats))
    P = D.from_unit(U)
    res = {}
    for v in sorted({t[0] for t in TARGETS}):
        o = run(P, volume=VOLS[v])
        for vv, k, lab in TARGETS:
            if vv != v:
                continue
            y = o[k].reshape(d + 2, n)
            fA, fB, var = y[0], y[1], np.var(y[:2])
            S1 = [np.mean(fB * (y[2 + i] - fA)) / var for i in range(d)]
            ST = [0.5 * np.mean((fA - y[2 + i]) ** 2) / var for i in range(d)]
            res[lab] = (S1, ST)
    # gradient-based share under the conditioned ensemble (64 resampled members)
    u, O, w = load_ensemble()
    idx = np.random.default_rng(2).choice(len(w), 64, p=w / w.sum())
    z = jnp.asarray(np.clip(np.asarray(jax.scipy.stats.norm.ppf(u[idx])), -6, 6))
    grad = {}
    for v in sorted({t[0] for t in TARGETS}):
        J = jax.jit(jax.vmap(jax.jacfwd(lambda zz: {k: D.predict(D.from_z(zz), **{**BASE, "volume": VOLS[v]})[k] for k in ("t_full_or_ton", "superheat", "al_mg", "melt", "skull")})))(z)
        for vv, k, lab in TARGETS:
            if vv == v:
                g2 = np.mean(np.nan_to_num(np.asarray(J[k]), posinf=0.0, neginf=0.0) ** 2, 0)
                grad[lab] = g2 / max(g2.sum(), 1e-300)
    rows = [[lab] + ["%.2f / %.2f / %.2f" % (s1, st, grad[lab][i]) for i, (s1, st) in enumerate(zip(*res[lab]))] for lab in res]
    write("sobol.md", "\n".join(["# Global sensitivity", "",
                                 f"Each cell: first-order Sobol index / total index under the prior ({n} base samples, {n * (d + 2)} runs per button size) / "
                                 "gradient share E[(dy/dz)^2]/sum over the 64-member F1+F3-conditioned ensemble (z the standard-normal copula variable). "
                                 "Indices below about 0.03 are within the sampling noise. Stepping period does not enter the reduced model (see README).", "",
                                 table(["output"] + list(D.NAMES), rows)]))
    json.dump(dict(sobol={k: dict(S1=list(map(float, a)), ST=list(map(float, b))) for k, (a, b) in res.items()}, grad={k: list(map(float, g)) for k, g in grad.items()}),
              open(OUT / "sobol.json", "w"), indent=1)


# ---------------------------------------------------------------- measurement design
def observe(z):
    """Every candidate observable of the protocol runs as a function of the copula variable z."""
    p = D.from_z(z)
    a = D.predict(p, **BASE)
    b = D.predict(p, **{**BASE, "volume": 10e-6})
    c = D.predict(p, **{**BASE, "volume": 25e-6})
    return dict(volts=a["volts"], P_hearth=a["P_hearth"], P_electrode=a["P_electrode"], T_top=a["T_top"], t_full_34=a["t_full_or_ton"], t_full_10=b["t_full_or_ton"],
                skull_10=b["skull"], skull_25=c["skull"], flips_10=flips(b), mass_mg=a["mass_mg"], d_al_wt=a["d_al_wt"], u_M=a["u_M"], T_cool10=a["T_cool10"], T_cool30=a["T_cool30"])


def flips(o, target=0.01):
    """Melts needed to bring the unmixed fraction below ``target`` when each melt mixes melt x (1 - exp(-t_liq/t_mix))."""
    mixed = jnp.clip(o["melt"] * (1 - jnp.exp(-o["efolds"])), 1e-3, 0.999)
    return jnp.log(target) / jnp.log1p(-mixed)


def targets(z):
    p = D.from_z(z)
    a, b, c = (D.predict(p, **{**BASE, "volume": v}) for v in (3.4e-6, 10e-6, 25e-6))
    return dict(t_full_34=a["t_full_or_ton"], superheat_34=a["superheat"], melt_10=b["melt"], melt_25=c["melt"], skull_10=b["skull"])


def measurements():
    """Candidate measurements: observables, noise (absolute or relative, measurement and reduced-model error combined), what it costs."""
    e = model_error()
    return {
        "arc voltage per electrode (logged by each supply)": (["volts"], lambda y: 0.3, "none"),
        "hearth cooling-water calorimetry (flow x dT)": (["P_hearth"], lambda y: y * np.hypot(0.05, e["P_hearth"]), "flow meter + 2 thermocouples"),
        "electrode cooling-water calorimetry": (["P_electrode"], lambda y: y * 0.15, "flow meter + 2 thermocouples per electrode"),
        "two-colour pyrometer, melt surface during the arc": (["T_top"], lambda y: y * np.hypot(0.02, e["T_top"]), "pyrometer through the viewport"),
        "time to full melt, 3.4 and 10 cm3 (video)": (["t_full_34", "t_full_10"], lambda y: np.hypot(2.0, e["t_full"] * y), "video"),
        "skull thickness of sectioned 10 and 25 cm3 buttons": (["skull_10", "skull_25"], lambda y: np.hypot(3e-4, e["skull"] * y), "2 sections, etch"),
        "mass and Al change per cycle (balance, ICP)": (["mass_mg", "d_al_wt"], lambda y: np.where(y > 1, 0.3 + 0.5 * y, 0.02 + 0.5 * y), "balance + ICP-OES"),
        "melts to homogeneity of a binary pair, 10 cm3 (sectioned EDX)": (["flips_10"], lambda y: 1.0, "EDX line scans after each melt"),
        "top-view video, tracer surface speed": (["u_M"], lambda y: 0.3 * y, "high-speed camera"),
        "cooling curve after arc-off (pyrometer, 10 and 30 s)": (["T_cool10", "T_cool30"], lambda y: np.hypot(30.0, 0.05 * y), "pyrometer"),
    }


def fisher(m=48):
    """Linearised (Laplace) expected information and reduction of prediction variance for each measurement, averaged over
    m members of the F1+F3-conditioned ensemble; then a greedy protocol."""
    u, O, w = load_ensemble()
    idx = np.random.default_rng(3).choice(len(w), m, p=w / w.sum())
    z = jnp.asarray(np.clip(np.asarray(jax.scipy.stats.norm.ppf(u[idx])), -6, 6))
    t0 = time.time()
    Y = jax.jit(jax.vmap(observe))(z)
    JY = jax.jit(jax.vmap(jax.jacfwd(observe)))(z)
    JT = jax.jit(jax.vmap(jax.jacfwd(targets)))(z)
    print("jacobians %.0f s" % (time.time() - t0))
    meas = measurements()
    d = len(D.NAMES)

    def gain(chosen):
        """Mean over members of: EIG (nats), and per target the fractional reduction of the linearised std."""
        eig, red = [], {k: [] for k in JT}
        for j in range(m):
            F = np.eye(d)
            for name in chosen:
                for key in meas[name][0]:
                    g = np.nan_to_num(np.asarray(JY[key][j]), posinf=0.0, neginf=0.0)
                    s = max(float(meas[name][1](float(np.nan_to_num(Y[key][j])))), 1e-6)
                    g = np.clip(g / s, -1e6, 1e6)
                    F += np.outer(g, g)
            S = np.linalg.inv(F)
            eig.append(0.5 * np.linalg.slogdet(F)[1])
            for k in JT:
                c = np.nan_to_num(np.asarray(JT[k][j]), posinf=0.0, neginf=0.0)
                v0 = c @ c
                red[k].append(1 - np.sqrt(c @ S @ c / v0) if v0 > 1e-30 else 0.0)
        return np.mean(eig), {k: np.mean(v) for k, v in red.items()}

    rows, single = [], {}
    for name, (keys, _, cost) in meas.items():
        e, r = gain([name])
        # which unknowns it constrains: posterior std reduction per parameter, averaged
        cons = []
        for j in range(m):
            F = np.eye(d)
            for key in keys:
                g = np.nan_to_num(np.asarray(JY[key][j]), posinf=0.0, neginf=0.0)
                g = np.clip(g / max(float(meas[name][1](float(np.nan_to_num(Y[key][j])))), 1e-6), -1e6, 1e6)
                F += np.outer(g, g)
            cons.append(1 - np.sqrt(np.diag(np.linalg.inv(F))))
        cons = np.mean(cons, 0)
        single[name] = (e, r)
        top = ", ".join(f"{D.NAMES[i]} ({100 * cons[i]:.0f} %)" for i in np.argsort(-cons)[:3] if cons[i] > 0.05) or "none above 5 %"
        rows.append([name, top, "%.2f" % e] + ["%.0f %%" % (100 * r[k]) for k in JT] + [cost])
    rows.sort(key=lambda r: -float(r[2]))
    chosen, greedy = [], []
    for _ in range(5):
        best = max((n for n in meas if n not in chosen), key=lambda n: np.mean(list(gain(chosen + [n])[1].values())))
        chosen.append(best)
        e, r = gain(chosen)
        greedy.append([len(chosen), best, "%.2f" % e] + ["%.0f %%" % (100 * r[k]) for k in JT])
    hdr = ["measurement", "unknowns it constrains (std reduction)", "EIG (nats)"] + [f"{k} std reduction" for k in JT] + ["cost"]
    write("measurements.md", "\n".join([
        "# Which measurements pin down the reduced model", "",
        f"Linearised Bayesian analysis about {m} members of the F1+F3-conditioned ensemble: prior N(0, I) in the copula variable z of the 11 unknowns, "
        "observation y = g(z) + noise, noise = measurement error combined with the reduced model's validation error for that output. EIG is "
        "0.5 log det(I + J^T R^-1 J), averaged; the target columns give the mean fractional reduction of the linearised standard deviation of each "
        "prediction. Measurements of quantities that are artefacts now (Al and mass loss, spot temperatures, surface speed) are ranked with the "
        "current model and will move after the pool fixes.", "",
        table(hdr, rows), "", "## Greedy protocol (each step adds the measurement that most reduces the mean prediction std of the five targets)", "",
        table(["step", "added", "joint EIG"] + [f"{k}" for k in JT], greedy)]))
    json.dump(dict(single={k: dict(eig=float(e), reduction={kk: float(vv) for kk, vv in r.items()}) for k, (e, r) in single.items()}, greedy=[g[1] for g in greedy]),
              open(OUT / "measurements.json", "w"), indent=1)


# ---------------------------------------------------------------- optimisation under uncertainty
def members(m=32, seed=4):
    """m members drawn by weight from the conditioned ensemble (ensemble.npz, not committed) or, without it, from
    posterior_samples.json (the same members with their F1 x F3 weights, 4 significant digits)."""
    rng = np.random.default_rng(seed)
    if (OUT / "ensemble.npz").exists():
        u, O, w = load_ensemble()
        return D.from_unit(jnp.asarray(u[rng.choice(len(w), m, p=w / w.sum())]))
    s = json.loads((OUT / "posterior_samples.json").read_text())
    w = np.asarray(s["weight"], float)
    idx = rng.choice(len(w), m, p=w / w.sum())
    return {k: jnp.asarray(np.asarray(s["params"][i], float)[idx]) for i, k in enumerate(s["names"])}


SIZE_TIMES = (10.0, 20.0, 30.0, 60.0, 120.0, 600.0)  # arc times (s) for the 25 cm3 current requirement
I_BOUNDS = D.I_BOUNDS


def size_limits(P=None):
    """(iii) largest button fully molten at 4 x 115 A in 120 s; current per electrode for a full melt of 25 cm3 against
    arc time, with the time the reduced model needs to reach its steady melt fraction. Returns (record, markdown lines)."""
    P = members() if P is None else P
    vmax = jax.jit(jax.vmap(lambda p: jnp.exp(D.edge(lambda lv: D.predict(p, volume=jnp.exp(lv))["skull_min"], jnp.log(1e-6), jnp.log(50e-6)))))(P)
    I = {t: np.asarray(jax.jit(jax.vmap(lambda p: D.current_for_full_melt(p, 25e-6, t)))(P)) for t in SIZE_TIMES}
    q = lambda a: "%.3g [%.3g, %.3g]" % tuple(np.percentile(a, [50, 16, 84]))
    # melt fraction of 25 cm3 at 4 x 115 A against time, one 600 s arc (median member trajectory)
    o = jax.jit(jax.vmap(lambda p: D.predict(p, volume=25e-6, t_on=600.0, t_end=600.0)))(P)
    melt600 = np.asarray(o["melt_max"])
    o120 = jax.jit(jax.vmap(lambda p: D.predict(p, volume=25e-6)))(P)
    melt120 = np.asarray(o120["melt"])
    rec = dict(vmax_cm3=(np.asarray(vmax) * 1e6).tolist(), times=list(SIZE_TIMES), bounds=list(I_BOUNDS),
               I25={str(t): v.tolist() for t, v in I.items()}, I25_120s=I[120.0].tolist(), I25_600s=I[600.0].tolist(),
               melt25_115A_120s=melt120.tolist(), melt25_115A_600s=melt600.tolist())
    hit = sum(int(np.sum((v <= I_BOUNDS[0] + 1) | (v >= I_BOUNDS[1] - 1))) for v in I.values())
    lines = ["## (iii) Size limits at the published settings", "",
             f"Largest button fully molten within 120 s at 4 x 115 A: {q(np.asarray(vmax) * 1e6)} cm3 (median [16, 84 %]).",
             f"Current per electrode for a full melt of 25 cm3 within 120 s: {q(I[120.0])} A (median [16, 84 %]; anode-heat law extrapolated above 115 A; "
             f"bisection bracket {I_BOUNDS[0]:g}-{I_BOUNDS[1]:g} A, {hit} of {len(SIZE_TIMES) * len(vmax)} member values at the bracket).", "",
             table(["arc time (s)"] + ["%g" % t for t in SIZE_TIMES], [["current per electrode for 25 cm3 (A)"] + [q(I[t]) for t in SIZE_TIMES]]), "",
             "The requirement falls with arc time up to about 20-30 s and is then constant: in the reduced model the 1-D column reaches its "
             "steady melt fraction within a few tens of seconds (liquid conductivity raised by the fitted Nusselt number, two-state contact), "
             "so a longer arc adds no melting once the column has stopped changing. At 4 x 115 A the 25 cm3 melt fraction is "
             f"{q(melt120)} at 120 s and {q(melt600)} after 600 s.", "",
             "The 3-D run of the same 25 cm3 button at 4 x 115 A (two-state contact) reaches a melt fraction of 0.33 at 120 s, still rising. "
             f"The reduced model gives {np.median(melt120):.2f} (median) at that point: for large buttons it melts faster than the 3-D run and reaches its "
             "steady state within tens of seconds, while the 3-D melt front is still advancing at 120 s. Its current requirement for 25 cm3 is therefore "
             "likely below what the 3-D model would need, and a 3-D run needs more than the reduced model's 20-30 s of arc. "
             "(iii) uses 32 members drawn by weight from posterior_samples.json (the same seed)."]
    return rec, lines


def sizes():
    """Rewrites section (iii) of optimise.md and the 'iii' record of optimise.json without rerunning (i) and (ii)."""
    rec, lines = size_limits()
    d = json.loads((OUT / "optimise.json").read_text())
    d["iii"] = rec
    json.dump(d, open(OUT / "optimise.json", "w"), indent=1)
    text = (OUT / "optimise.md").read_text()
    write("optimise.md", text[:text.index("## (iii)")] + "\n".join(lines))


def robust(P, currents, t_on, volume, risk=1.0, p_melt=0.9):
    """Mean + risk x std of Al loss per cycle, with a penalty when the chance of a full melt falls below p_melt."""
    o = jax.vmap(lambda p: D.predict(p, currents=currents, t_on=t_on, volume=volume))(P)
    full = jnp.mean(jax.nn.sigmoid((FULL - o["skull_min"]) / (0.8 * SKULL_W)))
    return jnp.mean(o["al_mg"]) + risk * jnp.std(o["al_mg"]) + 1e4 * jax.nn.relu(p_melt - full) ** 2, (full, o)


def optimise():
    P = members()
    out, rows = {}, []
    # (i) full melt of 3.4 cm3 with least Al: gradient descent on per-electrode currents and arc time
    x = jnp.array([2.0, 2.0, 2.0, 2.0, 0.0])
    unpack = lambda x: (115.0 * jax.nn.sigmoid(x[:4]), 10.0 + 140.0 * jax.nn.sigmoid(x[4]))
    obj = jax.jit(jax.value_and_grad(lambda x: robust(P, *unpack(x), 3.4e-6)[0]))
    m_, v_ = jnp.zeros(5), jnp.zeros(5)
    hist = []
    for it in range(20):  # Adam
        f, g = obj(x)
        m_, v_ = 0.9 * m_ + 0.1 * g, 0.999 * v_ + 0.001 * g**2
        x = x - 0.1 * (m_ / (1 - 0.9 ** (it + 1))) / (jnp.sqrt(v_ / (1 - 0.999 ** (it + 1))) + 1e-8)
        hist.append(float(f))
    I, t_on = (np.asarray(a) for a in unpack(x))
    full, o = robust(P, I, t_on, 3.4e-6)[1]
    out["i_gradient"] = dict(currents=I.tolist(), t_on=float(t_on), al_mean=float(np.mean(o["al_mg"])), p_full=float(full), history=hist)
    rows.append(["(i) 3.4 cm3, full melt, least Al (gradient, where the 20 steps end)", "/".join("%.0f" % i for i in I), "%.0f" % t_on, "%.2f" % float(full),
                 "%.2f +- %.2f" % (np.mean(o["al_mg"]), np.std(o["al_mg"]))])
    # verification scan: equal currents x arc time
    scan = []
    for Ie in (60.0, 75.0, 90.0, 105.0, 115.0):
        for t in (20.0, 30.0, 45.0, 60.0, 90.0, 120.0):
            f, (full, o) = robust(P, (Ie,) * 4, t, 3.4e-6)
            scan.append((Ie, t, float(f), float(full), float(np.mean(o["al_mg"])), float(np.std(o["al_mg"])), float(np.mean(o["superheat"]))))
    out["i_scan"] = scan
    feas = [s for s in scan if s[3] >= 0.9]
    best = min(feas, key=lambda s: s[2]) if feas else None
    if best:
        rows.append(["(i) same, best point of the scan", "%g x 4" % best[0], "%g" % best[1], "%.2f" % best[3], "%.2f +- %.2f" % (best[4], best[5])])
    # (ii) homogenisation per cycle: mixed fraction = melt x (1 - exp(-efolds)); unequal vs equal currents at the same total
    hom = []
    for lab, cur in (("4 x 115", (115.0,) * 4), ("50/20/30/40 x 460/140", tuple(np.array([50, 20, 30, 40]) * 460 / 140)), ("3 x 153 + 0", (153.3, 153.3, 153.3, 0.0)),
                     ("50/20/30/40 A", (50.0, 20.0, 30.0, 40.0))):
        cur = tuple(min(c, 400.0) for c in cur)
        o = jax.jit(jax.vmap(lambda p: D.predict(p, currents=cur, t_on=120.0, volume=10e-6)))(P)
        mixed = np.asarray(o["melt"]) * (1 - np.exp(-np.asarray(o["efolds"])))
        hom.append([lab, "%.2f [%.2f, %.2f]" % (np.mean(mixed), *np.percentile(mixed, [16, 84])), "%.2g" % np.median(o["t_mix"]), "%.2f" % np.mean(o["al_mg"])])
    out["ii"] = hom
    out["iii"], size_lines = size_limits(P)
    json.dump(out, open(OUT / "optimise.json", "w"), indent=1)
    write("optimise.md", "\n".join([
        "# Settings under uncertainty", "",
        "Ensemble: 32 members drawn from the F1+F3-conditioned ensemble. Objective (i): mean + 1 std of the Al loss per cycle, penalised when "
        "the probability of a full melt drops below 0.9; Adam on the logits of the four currents (0-115 A) and the arc time (10-150 s), 20 steps, "
        "then a scan of equal currents x arc time. The Al loss is the quantity the pool fixes will change most; the ranking of settings follows the "
        "melt-up time and the superheat, which are better founded. The chance constraint is flat between members (each member either "
        "melts or not), so the gradient path stalls; the scan, not the gradient, gives the recommendation.", "",
        table(["case", "currents (A)", "arc time (s)", "P(full melt)", "Al loss per cycle (mg, mean +- std)"], rows), "",
        "Scan (equal currents): " + "; ".join("%g A %g s: P=%.2f Al %.2f mg superheat %.0f K" % (s[0], s[1], s[3], s[4], s[6]) for s in scan), "",
        "## (ii) Homogenisation per cycle, 10 cm3, 120 s", "",
        "Mixed fraction = melt fraction x (1 - exp(-t_liquid/t_mix)) with t_mix the chaotic-stirring estimate of theory.mixing_time at the Marangoni "
        "speed. Mean [16, 84 %] over the ensemble.", "",
        table(["currents", "mixed fraction", "t_mix median (s)", "Al loss (mg)"], hom), "",
        ] + size_lines))


# ---------------------------------------------------------------- predictions table
OBS = [("volts", "arc voltage per electrode (V)", 1), ("P_hearth", "hearth power at arc-off (W)", 1), ("P_electrode", "electrode cooling water, 4 electrodes (W)", 1),
       ("t_full", "time to full melt (s)", 1), ("melts_fully", "probability of melting through", 1), ("melt", "melt fraction at arc-off", 1), ("skull", "skull at arc-off (mm)", 1e3), ("superheat", "mean liquid superheat (K)", 1),
       ("T_top", "melt surface temperature (K)", 1), ("T_spot", "spot surface temperature (K)", 1), ("u_M", "surface speed estimate u_M (m/s)", 1),
       ("mass_mg", "mass loss per cycle (mg)", 1), ("d_al_wt", "Al change per cycle (wt.%)", 1), ("T_cool10", "surface T 10 s after arc-off (K)", 1),
       ("T_cool30", "surface T 30 s after arc-off (K)", 1)]


def predict_table():
    opt = json.loads((OUT / "optimise.json").read_text())
    sc = [s for s in opt["i_scan"] if s[3] >= 0.9]
    rec = min(sc, key=lambda s: s[2]) if sc else (115.0, 120.0)
    settings = {"baseline 3.4 cm3, 4 x 115 A, 120 s": dict(currents=(115.0,) * 4, t_on=120.0, volume=3.4e-6),
                f"recommended 3.4 cm3, 4 x {rec[0]:g} A, {rec[1]:g} s": dict(currents=(rec[0],) * 4, t_on=rec[1], volume=3.4e-6),
                "baseline 25 cm3, 4 x 115 A, 120 s": dict(currents=(115.0,) * 4, t_on=120.0, volume=25e-6)}
    u, O, w = load_ensemble()
    idx = np.random.default_rng(5).choice(len(w), 96, p=w / w.sum())
    z = jnp.asarray(np.clip(np.asarray(jax.scipy.stats.norm.ppf(u[idx])), -6, 6))
    blocks = []
    for lab, kw in settings.items():
        f = lambda zz: {k: D.predict(D.from_z(zz), **kw)[k] for k, _, _ in OBS}
        o = jax.jit(jax.vmap(f))(z)
        J = jax.jit(jax.vmap(jax.jacfwd(f)))(z)
        rows = []
        for k, name, sc_ in OBS:
            x = np.asarray(o[k]) * sc_
            if k == "t_full":
                x = np.array([np.inf]) if np.isinf(x).all() else x[~np.isinf(x)]  # a run not solved (nan) makes the row nan
            if k == "melts_fully":
                rows.append([name, "%.2f" % x.mean(), "-", "h", CHANGES.get("melt", "")])
                continue
            g2 = np.mean(np.nan_to_num(np.asarray(J[k]), posinf=0.0, neginf=0.0) ** 2, 0)
            dom = D.NAMES[int(np.argmax(g2))] if g2.sum() > 0 else "-"
            if not np.isfinite(x).any():
                rows.append([name, "never", "-", dom, CHANGES.get(k, "")])
                continue
            rows.append([name, "%.3g" % np.median(x), "[%.3g, %.3g]" % tuple(np.percentile(x, [16, 84])), dom, CHANGES.get(k, "")])
        blocks += [f"## {lab}", "", table(["observable", "median", "68 % interval", "dominant unknown", "changes with"], rows), ""]
    write("predictions.md", "\n".join(["# Predictions for the next runs", "",
                                       "Time to full melt is the first time the skull is design.FULL (1 mm) thin or thinner, over the members that melt through; the next row gives the "
                                       "share that does. 96 members of the F1+F3-conditioned ensemble (F1, 3.4 cm3 melts: published button, assumed 2-min melt; F3, Al 6.5 -> 6.4 wt.%: published composition, assumed melt history and mass; ensemble.md). Interval: 16-84 % of the "
                                       "ensemble; it covers the unknown inputs only, not the reduced model's own error (results/design/validation.md). Dominant unknown: "
                                       "largest mean squared derivative in the copula variable. 'changes with': arc = outputs set by the arc model's anode heat and its spread (fitted to the time-accurate runs, priors "
                                       "widened for the unmet measurement benchmarks); pool = outputs set by the spot closure, evaporation and mixing, which the resolved 3-D runs do not confirm.", ""] + blocks))


def opmap(nv=13, ni=14):
    """Operating map: button volume x current per electrode (equal currents, 120 s), at the 16/50/84 % contact conductance
    of the F1+F3 ensemble, other inputs nominal. Writes operating_map.{png,json} and operating_map_tfull.png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    u, O, w = load_ensemble()
    P = D.from_unit(jnp.asarray(u))
    hq = 10 ** wq(np.log10(np.asarray(P["h"])), w, [0.16, 0.5, 0.84])
    base = dict({k: jnp.asarray(x) for k, x in D.NOMINAL.items()}, **{k: jnp.asarray(wq(np.asarray(P[k]), w, 0.5)) for k in ("qa", "film", "h_liquid", "nu", "width")})
    vol, cur = np.geomspace(1e-6, 30e-6, nv), np.geomspace(20.0, 250.0, ni)
    V_, I_ = (a.ravel() for a in np.meshgrid(vol, cur, indexing="ij"))
    tb = float(D.t_boil(101325.0))
    keys = ("melt_max", "skull_min", "T_spot", "al_mg", "t_full")
    f = jax.jit(jax.vmap(lambda v, i, h: {k: D.predict(dict(base, h=h), currents=(i,) * 4, volume=v)[k] for k in keys}, (0, 0, None)))
    M = {}
    for lab, h in zip(("h16", "h50", "h84"), hq):
        o = f(jnp.asarray(V_), jnp.asarray(I_), jnp.asarray(h))
        M[lab] = {k: np.asarray(o[k]).reshape(nv, ni) for k in keys}
    json.dump(dict(volume_cm3=(vol * 1e6).tolist(), current_A=cur.tolist(), h=dict(zip(("h16", "h50", "h84"), hq.tolist())), fixed={k: float(v) for k, v in base.items()}, T_boil=tb, t_on=120.0,
                   maps={lab: {k: np.where(np.isfinite(m[k]), m[k], -1.0).tolist() for k in keys} for lab, m in M.items()},
                   note="t_full = -1 where the button never melts through; full melt = skull <= design.FULL (m)"), open(OUT / "operating_map.json", "w"))
    X, Y = np.meshgrid(cur, vol * 1e6)
    plt.rcParams.update({"font.size": 8})

    def panel(ax, z, levels, cmap, label, fmt, log=False):
        from matplotlib.colors import LogNorm
        cs = ax.contourf(X, Y, z, levels=levels, cmap=cmap, norm=LogNorm(levels[0], levels[-1]) if log else None, extend="both")
        cl = ax.contour(X, Y, z, levels=levels[::2], colors="k", linewidths=0.4)
        ax.clabel(cl, fmt=fmt, fontsize=6)
        for lab, ls in (("h16", ":"), ("h84", "--"), ("h50", "-")):
            ax.contour(X, Y, M[lab]["skull_min"], levels=[FULL], colors="w", linestyles=ls, linewidths=1.2)
        ax.plot([115, 115], [3.4, 25], "o", mfc="none", mec="r", ms=6)
        for v in (3.4, 25):
            ax.annotate(f"{v:g} cm$^3$", (115, v), (5, 3), textcoords="offset points", color="r", fontsize=7)
        ax.set(xscale="log", yscale="log", ylim=(1, 30), xticks=[20, 50, 100, 200], yticks=[1, 2, 5, 10, 25], xlabel="current per electrode (A), 4 electrodes, 120 s", ylabel="button volume (cm$^3$)")
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        plt.colorbar(cs, ax=ax, label=label)

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    m = M["h50"]
    panel(axs[0], m["melt_max"], np.linspace(0, 1, 11), "viridis", "largest melt fraction", "%.1f")
    panel(axs[1], m["T_spot"] / tb, np.linspace(0.5, 1.0, 11), "magma", f"peak surface T / boiling point ({tb:.0f} K)", "%.2f")
    panel(axs[2], np.maximum(m["al_mg"], 1e-3), np.geomspace(1e-2, 1e3, 11), "cividis", "Al lost per melt (mg)", "%.2g", log=True)
    fig.suptitle(f"Reduced model at h = {hq[1]:.2g} W/m$^2$K (solid contact, median of the F1+F3 ensemble; h_liquid, Nu, qa, film at their medians)\nwhite: full-melt boundary at h = "
                 f"{hq[0]:.2g} (dotted), {hq[1]:.2g} (solid), {hq[2]:.2g} (dashed); red: AlloyBot 4 x 115 A buttons", fontsize=8)
    fig.savefig(OUT / "operating_map.png", dpi=130)
    fig, ax = plt.subplots(figsize=(4.2, 3.4), constrained_layout=True)
    panel(ax, np.where(np.isfinite(m["t_full"]), m["t_full"], np.nan), np.linspace(0, 120, 13), "viridis", "time to full melt (s); blank: never melts through", "%.0f")
    fig.savefig(OUT / "operating_map_tfull.png", dpi=130)
    print("opmap h quantiles", hq)


def confirm():
    """3-D checks (results/design/confirm_*.json from examples/alloybot/design_confirm.py) against the reduced model of the current code."""
    sys.path.insert(0, str(Path(__file__).parent))
    from design_confirm import full, setup

    rows = []
    for f in sorted(OUT.glob("confirm_*.json")):
        d = json.loads(f.read_text())
        red = setup(d["current"], d["t_on"], d["volume_cm3"] * 1e-6, d["h_contact"])[-1]
        pl = {k: np.asarray(v) for k, v in d["pool"].items() if k != "t_full"}
        at = lambda t: np.interp(t, red["t"], red["melt"])
        rows.append([d["tag"], "4 x %g A, %g s, %g cm3, h %.2g, n %d" % (d["current"], d["t_on"], d["volume_cm3"], d["h_contact"], d["n"]),
                     "%.3g / %.3g" % (pl["melt"][-1], red["melt"][-1]), "%s / %s" % tuple("%.1f" % x if x else "-" for x in (d["pool"]["t_full"], full(red["t"], red["skull"]))),
                     " ".join("%.2f/%.2f" % (np.interp(t, pl["t"], pl["melt"]), at(t)) for t in (2, 5, 10) if t <= d["t_on"]),
                     "%.0f / %.0f" % (pl["P_hearth"][-1], red["P_hearth"][-1]), "%.0f / %.0f" % (pl["T_surf_max"][-1], red["T_spot"][-1]), "%.0f" % d["wall_s"]])
    write("confirm.md", "\n".join(["# 3-D checks of the recommended setting", "",
                                    "Cells: 3-D pool / reduced model on the same inputs (Gaussian 2.5 mm spots landing the fitted anode heat; nominal geometry).", "",
                                    table(["run", "setting", "melt at arc-off", "time to full melt (s)", "melt at 2/5/10 s", "hearth W", "peak surface T (K)", "3-D wall (s)"], rows)]))


def flips_pool(level=0.02):
    """Melts to homogeneity: the 3-D flip-and-remelt runs (results/pool/remelt_*.json) where they exist, and the reduced
    model's compartment estimate over the F1 + F3 ensemble for the rest."""
    u, O, w = load_ensemble()
    runs = []
    for f in sorted(POOL.glob("remelt_*.json")):
        d = json.loads(f.read_text())
        sd = [m["c_sd_solid"] / d["c_sd_initial"] for m in d["melts"]]
        k = next((i + 1 for i, x in enumerate(sd) if x <= level), None)
        runs.append([d["case"], "-".join(d["alloy"]) if isinstance(d["alloy"], list) else d["alloy"], str(d["n"]), "%g" % d["t_on"], "%g" % d["t_off"], " / ".join("%.3f" % x for x in sd),
                     str(k) if k else f"not within {len(sd)}"])
    lines = ["# Melts to homogeneity", "",
             "## 3-D pool runs (results/pool/remelt.md)", "",
             "Binary Ti-Nb button with a Nb-rich layer in the bottom third, four Gaussian arcs, two-state contact; after each melt the "
             "arcs are off, the button is flipped and remelted. Column: volume-weighted standard deviation of the Nb mass fraction "
             f"after cooling, relative to the initial one; 'melts' = first melt at which it is below {level:g}. Gaussian (pre-fix) heat "
             "source; not grid-checked except the 3.4 cm3 n 24 / n 32 pair.", "",
             table(["run", "alloy", "cells", "arc time (s)", "off time (s)", "sd / sd0 after each melt", "melts"], runs), "",
             "One flip (the second melt of 30 s) homogenises the 3.4 cm3 button. The 10 cm3 button needs 3-4 melts of 60 s each (40 s "
             "off); with 30 s melts its spread is still 0.30 of the initial one (0.043 in mass fraction) after five. The skull left by each melt, not the stirring, limits the "
             "mixing. 2.6 and 25 cm3 buttons and the corrected arc maps have no 3-D flip runs: their numbers below are estimates.", "",
             "## Reduced-model estimate (all sizes)", "",
             "Compartment estimate: each melt homogenises only its molten fraction, melt x (1 - exp(-t_liquid/t_mix)); flipping exposes the "
             "previous skull to the next melt; melts needed to bring the unmixed fraction below 1 %. Above "
             f"{D.FLIP_CAP:g} melts the estimate is reported as not reached. F1+F3 ensemble, 4 x 115 A, 120 s:", "",
             table(["button", "5 / 50 / 95 % (melts)", "not reached", "3-D runs"], [
                 [f"{v} cm3", " / ".join("%.1f" % x if np.isfinite(x) else "not reached" for x in wq(np.where(np.isfinite(O[v]["flips"]) & (O[v]["flips"] <= D.FLIP_CAP), O[v]["flips"], 1e9), w, [0.05, 0.5, 0.95])).replace("1000000000.0", "not reached"),
                  "%.0f %%" % (100 * w[~np.isfinite(O[v]["flips"]) | (O[v]["flips"] > D.FLIP_CAP)].sum() / w.sum()),
                  {"3.4": "2 (one flip, 30 s melts)", "10": "4 (60 s melts); > 5 (30 s melts)"}.get(str(v), "none: estimate only")] for v in VOLS]), "",
             "The compartment estimate is not calibrated against the 3-D runs; where both exist, quote the 3-D number."]
    write("flips.md", "\n".join(lines))


def samples(n_out=("melt_max", "t_full_or_ton", "melts_fully", "skull", "superheat", "T_top", "T_spot", "P_hearth", "volts", "P_electrode",
                   "al_mg", "mass_mg", "d_al_wt", "T_cool10", "T_cool30", "flips")):
    """Joint posterior: every ensemble member's inputs, importance weight (F1 x F3) and outputs at the AlloyBot point
    (3.4 cm3, 4 x 115 A, 120 s), 4 significant digits, for the page's reweighting (posterior.json keeps the marginals)."""
    u, O, w = load_ensemble()
    P = D.from_unit(jnp.asarray(u))
    keep = w > 1e-6 * w.max()
    r = lambda a: [float("%.4g" % x) if np.isfinite(x) else None for x in np.asarray(a, np.float32)[keep]]
    json.dump(dict(point="3.4 cm3, 4 x 115 A, 120 s", weights="F1 x F3 likelihood (normalise before use)", names=list(D.NAMES), outputs=list(n_out),
                   weight=r(w / w.max()), params=[r(P[k]) for k in D.NAMES], predict=[r(np.minimum(O["3.4"][k], 1e30)) for k in n_out],
                   layout="params[i][j]: parameter NAMES[i] of member j; predict[i][j]: output outputs[i] of member j; units as in design.PRIOR"),
              open(OUT / "posterior_samples.json", "w"), separators=(",", ":"))
    print("posterior_samples members", int(keep.sum()), "bytes", (OUT / "posterior_samples.json").stat().st_size)


STAGES = dict(calibrate=calibrate, ensemble=ensemble, samples=samples, opmap=opmap, sobol=sobol, fisher=fisher, optimise=optimise, sizes=sizes, predict=predict_table, flips=flips_pool, confirm=confirm)

if __name__ == "__main__":
    for s in sys.argv[1:] or list(STAGES):
        t0 = time.time()
        STAGES[s]()
        print(f"[{s}] {time.time() - t0:.0f} s", flush=True)
