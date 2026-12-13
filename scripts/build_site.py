"""Static public site of the AlloyBot furnace model: python scripts/build_site.py [site|emulator|library-run DIR|library-pack DIR ...].

site          (default, light) copy alloybot/web.html to site/index.html and write site/data/{meta,status,reference}.json; privacy check
emulator      (heavy) tabulate the reduced heat balance over a design grid into site/data/emulator.json
library-run   (heavy, one run at a time) coarse 3-D pool runs of the LIBRARY grid into DIR/<name>/
library-pack  pack finished runs from DIR(s) into site/data/library/<name>.bin + library.json (uint8/uint16 quantised)
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from alloybot import web as W  # noqa: E402

SITE, DATA = ROOT / "site", ROOT / "site" / "data"
# 3-D library: current pattern x button volume (cm3) x contact conductance (W/m2K); coarse n=24, 20 s, 40 frames
PATTERNS = {"4x115": ([115.0] * 4, 0.0), "stepped": ([20.0, 50.0, 40.0, 30.0], 1.0), "single460": ([460.0, 0.0, 0.0, 0.0], 0.0)}
LIBRARY = {f"{k}_v{v:g}_h{h:g}": dict(I1=c[0], I2=c[1], I3=c[2], I4=c[3], period=per, volume=v, h_contact=h, n=24, t_melt=20.0)
           for v in (3.4, 25.0) for h in (1e4, 3e3) for k, (c, per) in PATTERNS.items()}


def library_run(out, names=None, dt_scale=1.0):
    """Run the LIBRARY cases into out/<name>/, one at a time: those without a result, and those that stopped early
    with a larger time step (retried at half of it)."""
    out = Path(out)
    for name, p in LIBRARY.items():
        res = out / name / "result.json"
        old = json.loads(res.read_text()) if res.exists() else None
        if (names and name not in names) or (old and (not old.get("error") or old.get("dt_scale", 1.0) <= dt_scale)):
            continue
        (out / name).mkdir(parents=True, exist_ok=True)
        args = [f"{k}={v!r}" for k, v in p.items()]
        print(name, dt_scale, flush=True)
        subprocess.run([sys.executable, "-m", "alloybot.web", "job", *args, "--frames", "40", "--dt-scale", str(dt_scale), "--out", str(out / name)], cwd=ROOT, check=False)


def site_meta(old=None):
    """Everything the page needs for tier 1: inputs, unknowns, outputs, constants, argon table, drop-shape table.

    With ``old`` (a previous meta.json) the argon and drop tables are kept and only the light parts are rewritten."""
    from alloybot import metal as M

    if old is None:
        from alloybot.properties import KEYS, load

        g = load()
        tab = np.asarray(g.table)
        col = lambda k: np.round(tab[:, KEYS.index(k)], 12).tolist()
        tables = dict(gas=dict(T=(g.t0 + g.dt * np.arange(tab.shape[0])).tolist(), rho=col("rho"), sigma=col("sigma"), nec=col("nec")), drop=drop_table(), dsn=design_constants(), data_commit=git_head(), data_built=time.strftime("%Y-%m-%d"))
    else:
        tables = dict(gas=old["gas"], drop=old["drop"], dsn=old["dsn"], data_commit=old.get("data_commit"), data_built=old.get("data_built"))
    return dict(params={k: dict(label=l, unit=u, default=d, hard=h, valid=v, status=st, source=src, si=f) for k, (l, u, d, h, v, st, src, f) in W.PARAMS.items()},
                unknown={k: dict(nominal=n, lo=lo, hi=hi, label=l, unit=u, source=src) for k, (n, lo, hi, l, u, src) in W.UNKNOWN.items()},
                outputs={k: dict(label=l, unit=u, scale=sc, provenance=pv, note=pr, formula=f, tex=tex, group=gr, spark=sp)
                         for k, (l, u, sc, pv, pr, f, tex, gr, sp) in W.OUTPUTS.items()},
                presets=W.PRESETS, alloys=W.ALLOYS, posterior=W.posterior(), posterior_samples=posterior_samples(), model_error=model_error(),
                const=dict(V=M.V, VAPOUR={k: list(v) for k, v in M.VAPOUR.items()}, R_GAS=M.R_GAS, SB=M.SB, MU0=M.MU0, T_BOIL=M.T_BOIL, X_Al=M.X["Al"]), **tables)


def design_constants():
    """What web.js needs to recompute alloybot.design.predict: the arc fits, the drop heights, the quadrature, NU."""
    from alloybot import design as Dm

    x, w = np.polynomial.legendre.leggauss(48)
    vol, H = Dm.drop_table()
    return dict(leg=dict(x=x.tolist(), w=w.tolist()), drop=dict(volume=list(map(float, vol)), height=list(map(float, H))), NU=float(Dm.NU), WT_AL=float(Dm.WT_AL), FULL=float(Dm.FULL), FLIP_CAP=float(Dm.FLIP_CAP),
                arc={k: float(Dm.arc_fit()[k]) for k in ("q115", "bq", "gap_q")}, spread={k: float(Dm.spread_fit()[k]) for k in ("w", "s1", "s2")})


def drop_table(n=61, ns=201):
    """pool.sessile_drop over a log grid of volumes (0.2-80 cm3) and the volume below height s (drop_balance's slab)."""
    from alloybot import pool as P

    logv = np.linspace(np.log(0.2e-6), np.log(80e-6), n)
    out = {k: [] for k in ("contact_radius", "height", "area_free", "area_contact", "max_radius", "slab", "profile_r", "profile_z")}
    for lv in logv:
        d = P.sessile_drop(float(np.exp(lv)))
        for k in ("contact_radius", "height", "area_free", "area_contact", "max_radius"):
            out[k].append(float(d[k]))
        slab = lambda s: np.pi * float(np.sum(d["r_of_z"](np.linspace(0, s, 400)) ** 2) * s / 400) if s > 0 else 0.0
        out["slab"].append([round(slab(f * d["height"]) / float(np.exp(lv)), 9) for f in np.linspace(0, 1, ns)])
        k = np.linspace(0, len(d["x"]) - 1, 40).astype(int)
        out["profile_r"].append(np.round(d["x"][k] / d["max_radius"], 4).tolist())
        out["profile_z"].append(np.round(d["z"][k] / d["height"], 4).tolist())
    return dict(logv=logv.tolist(), slab_s=np.linspace(0, 1, ns).round(6).tolist(), **out)


def reference_cases(n=8, seed=1):
    """Python results of web.instant on random inputs (and the defaults), for the page self-check and the node test."""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        raw = {} if i == 0 else {k: float(rng.uniform(*v[4])) if k != "n" else 24.0 for k, v in W.PARAMS.items()}
        if i % 4 == 3:
            raw.update(I2=0.0, I3=0.0, I4=0.0)
        p, _ = W.validate(raw)
        r = W.instant(p)
        s_ = W.si(p)
        s_["alloy"] = p["alloy"]
        u0 = {k: v[0] for k, v in W.UNKNOWN.items()}
        f0, f1 = W.reduced(s_, u0), W.reduced(dict(s_, h_contact=s_["h_contact"] * (1 + 1e-9)), u0)
        # a 1e-9 change of an input that moves the melt by more than 1e-6 marks a branch point of the two-state contact,
        # where any rounding difference (JAX against JavaScript) can pick the other branch
        branch = abs(f1["melt"] - f0["melt"]) > 1e-6 or abs(f1["skull"] - f0["skull"]) > 1e-9
        out.append(dict(params=p, residual=float(f0["residual"]), branch=bool(branch), outputs={o["key"]: [o["value"], o["lo"], o["hi"]] for o in r["outputs"]}))
    return out



def library_pack(dirs):
    """Quantise finished runs (DIR/<name>/result.{json,npz}) into site/data/library/<name>.bin (gzip inside: no Content-Encoding games on static hosts) and library.json.

    Per frame: T as uint16 over the run's range, liquid fraction and tracer as uint8, velocity as int8 over +-u_max."""
    import gzip

    lib, out = [], DATA / "library"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(p for root in dirs for p in Path(root).iterdir() if (p / "result.json").exists()):
        r = json.loads((d / "result.json").read_text())
        if r.get("error"):  # runs that stopped early are not shipped
            continue
        a = np.load(d / "result.npz")
        T, f, c, U = a["T"], a["f"], a["c"], a["U"]
        Tlo, Thi, um = float(T.min()), float(T.max()), float(np.abs(U).max()) or 1.0
        blob = b"".join([np.round((T - Tlo) / (Thi - Tlo) * 65535).astype("<u2").tobytes(), np.round(np.clip(f, 0, 1) * 255).astype("u1").tobytes(),
                         np.round(np.clip(c, 0, 1) * 255).astype("u1").tobytes(), np.round(U / um * 127).astype("i1").tobytes()])
        (out / f"{d.name}.bin").write_bytes(gzip.compress(blob, 9, mtime=0))
        h = r["history"]
        cov = [(x["t"], x["cov"]) for x in h if x.get("cov", 0) > 0]
        tmix = next((t - cov[0][0] for t, cv in cov if cv < 0.05 * cov[0][1]), None) if cov else None
        lib.append(dict(name=d.name, params=r["params"], shape=list(T.shape[1:]), frames=len(T), t=np.round(a["t"], 4).tolist(), T=[Tlo, Thi], u_max=um,
                        x=np.round(a["x"] * 1e3, 4).tolist(), z=np.round(a["z"] * 1e3, 4).tolist(), R=r["R"] * 1e3, H=r["H"] * 1e3, error=r.get("error"),
                        history=[[round(x["t"], 3), round(x["melt_fraction"], 4), round(x["T_max"], 1), round(x["u_max"], 4), round(x.get("cov", 0), 4)] for x in h[::max(1, len(h) // 300)]],
                        mixing_time=tmix, mix_window=(cov[-1][0] - cov[0][0]) if cov else 0.0, final={k: r["final"].get(k) for k in ("melt_fraction", "T_max", "u_max", "T_surf_max", "P_arc", "P_hearth")},
                        bytes=(out / f"{d.name}.bin").stat().st_size))
    (DATA / "library.json").write_text(json.dumps(dict(runs=lib, planned=len(LIBRARY)), separators=(",", ":")))
    print(f"library: {len(lib)} runs, {sum(x['bytes'] for x in lib) / 1e6:.1f} MB")



MODEL_FILES = ("docs/media", "alloybot/design.py", "alloybot/metal.py", "alloybot/theory.py", "alloybot/properties.py", "alloybot/pool.py", "alloybot/web.py", "alloybot/data", "results/design", "results/arc")


def git_head(*paths):
    """Short commit of HEAD, or of the last commit touching ``paths``."""
    return subprocess.run(["git", "log", "-1", "--format=%h", "--", *paths], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "unknown"


def posterior_samples():
    """The design study's joint posterior members (results/design/posterior_samples.json: every ensemble member with its
    F1 x F3 weight), as columns of the inputs the page varies; the browser draws its intervals and reweights with them."""
    f = W.RESULTS / "design" / "posterior_samples.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    keep = ("h", "h_liquid", "qa", "width", "eta", "film", "spot", "chi", "nu")
    w = np.asarray(d["weight"], float)
    return dict(point=d["point"], weight=d["weight"], cols={k: d["params"][d["names"].index(k)] for k in keep if k in d["names"]},
                effective_samples=float(w.sum() ** 2 / (w**2).sum()), source="results/design/posterior_samples.json")


def model_error():
    """Reduced model against the 3-D pool runs (results/design/model_error.json): rms relative error with and without the
    4 mm button (which the 3-D model melted at 4400 K without a boiling pin), for the outputs it covers."""
    f = W.RESULTS / "design" / "model_error.json"
    if not f.exists():
        return {}
    e = json.loads(f.read_text())
    pick = {"melt": "melt at end", "skull": "skull mm", "P_hearth": "P hearth W", "P_rad": "P top W", "P_side": "P side W", "T_top": "T surface mean K",
            "T_spot": "T surface max K", "al_mg": "Al film mg/s"}
    return {k: [float(e[v]["rms"]), float(e[v].get("rms_without_4mm_button", e[v]["rms"]))] for k, v in pick.items() if v in e}


def design_extras():
    """Measurement ranking, greedy protocol, settings study and the operating map of results/design, for the page."""
    d = W.RESULTS / "design"
    m = json.loads((d / "measurements.json").read_text())
    md = (d / "measurements.md").read_text()
    rank = [l.split("|")[1:-1] for l in md.splitlines() if l.startswith("| ") and not l.startswith(("| measurement", "| step", "|---"))]
    single = [r for r in rank if len(r) == 9]
    greedy = [r for r in rank if len(r) == 8]
    opt, pred = (d / "optimise.md").read_text(), (d / "predictions.md").read_text()
    size = re.search(r"Largest button fully molten within 120 s at 4 x 115 A: ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]", opt)
    i25 = re.search(r"Current per electrode for a full melt of 25 cm3 within 120 s: ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]", opt)
    best = re.search(r"\| \(i\) same, best point of the scan \| ([^|]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \+- ([0-9.]+) \|", opt)
    tf = lambda sec: re.search(r"time to full melt \(s\) \| ([0-9.e+]+) \| \[([0-9.e+]+), ([0-9.e+]+)\]", pred.split(sec)[1])
    rec = dict(size=[float(x) for x in size.groups()] if size else None, i25=[float(x) for x in i25.groups()] if i25 else None,
               best=dict(currents=best.group(1).strip(), t_on=float(best.group(2)), p_full=float(best.group(3))) if best else None,
               t_full_base=[float(x) for x in tf("## baseline 3.4 cm3").groups()], t_full_rec=[float(x) for x in tf("## recommended 3.4 cm3").groups()])
    return dict(single=[dict(name=r[0].strip(), constrains=r[1].strip(), eig=float(r[2]), reductions=[c.strip() for c in r[3:8]], cost=r[8].strip()) for r in single],
                greedy=[dict(step=int(r[0]), added=r[1].strip(), eig=float(r[2]), reductions=[c.strip() for c in r[3:8]]) for r in greedy],
                targets=["melt fraction 10 cm3", "melt fraction 25 cm3", "skull 10 cm3", "superheat 3.4 cm3", "time to full melt 3.4 cm3"],
                recommend=rec, opmap=json.loads((d / "operating_map.json").read_text()), source="results/design (alloybot/design.py)")


SECTION_DROP = re.compile(r"(?i)running|hand-?back|queue|office")
PRIVATE = re.compile(r"(?i)(/Users/|/home/|~/|\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b|\boffice\b|pscratch/sd|global/homes|\brogerio\b|wisc\.edu|(?<!Math)\.log\b|\bssh\b|rsync)")


def public_markdown(text):
    """Drop sections about running jobs or machines, and any line that names a path or host."""
    keep, skip = [], False
    for line in text.splitlines():
        if line.startswith("#"):
            skip = bool(SECTION_DROP.search(line))
        if not skip and not PRIVATE.search(line):
            keep.append(line)
    return "\n".join(keep)


def status():
    """Build id and the detailed assumptions list shown in the "Model and accuracy" section."""
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    limits = ["Electrode geometry is assumed. The model puts the arc feet on a ring 2.5 mm from the button centre, where they merge into one hot region. The AlloyBot photographs show four separate arcs. Tilt and tip circle are estimated from photographs; the tip height is assumed.",
              "Hot spot and Al loss from the fast model are lower bounds for the assumed geometry. The resolved 3-D runs stay near boiling (3502-3547 K). The melt history and mass of the Ti-6Al-4V button are not published, so its measured Al retention is not used as a pass or fail test. The '5 cycles x 2 min at 4 x 115 A' of the AlloyBot preprint is the Ti80Al20 vapour-lid test.",
              "The effective Nusselt number of the fast model absorbs model discrepancy. The 3-D runs fit 3 and the published observations push its median near 13. It is not a measured stirring rate.",
              "Melt-through is a definition. The button counts as melted through once its unmelted skull is 1 mm thin or thinner, the solid conductivity over the liquid contact conductance. With it the largest button molten through in 120 s at 4 x 115 A is 14.3 cm3 [7.4, 19.5], 25 cm3 needs 163 A [138, 248] per electrode, and at the nominal inputs 25 cm3 keeps a 1.08-1.10 mm skull.",
              "For gas thrust, the split law (1/N) cos(tilt) holds where the four channels are separate. The time-averaged downward momentum flux of four 115 A arcs over that of one 460 A arc is 0.24 / 0.42 / 1.27 at 25 / 50 / 75 % of the tip height on the 0.2 mm grid and 0.03 / 0.09 / 0.28 on the 0.14 mm grid and 0.13 / 0.29 / 0.94 on the 0.1 mm grid. It changes several-fold with the grid, so the 3-D runs do not decide whether the bound holds.",
              "In the four-arc furnace at 4 x 115 A on the 0.2 mm grid, anode heat is 6.5 kW, with 95 % of the current and 79 % of the heat within 9.5 mm. The fast model's arc heat per ampere is fitted to five such runs (9 % rms). The flow does not reach a steady state. The dominant period is 1.67 +- 0.04 ms at 0.2 mm (45 ms record) and 1.64 +- 0.03 ms at 0.14 mm and 1.63 ms at 0.1 mm (44 ms record), converged in the grid to about 3 %, and 2.34 / 1.67 / about 1.19 ms at 80 / 115 / 150 A per arc. These four-arc numbers and the anode maps come from the arc solver before the density-rate term and the common time step were added. Those changes keep the two voltage states of the cycle but change how long each lasts. Over the records after 6 ms the old runs average 20 to 21 V per electrode and spend 31 to 34 % of the time above 25 V, the new solver 68 % of the time at 0.4 mm and 81 % at 0.2 mm. In the high state three arcs bend onto the anode spot of the fourth, so their current paths grow to two or three times the gap. The production cases are being repeated.",
              "Against single-arc measurements, the arc model is 6 % low in peak temperature, 8 % above the mass flow Hsu et al. computed, 16 % low in voltage and 42-48 % low in jet speed and tip pressure at Hsu 200 A (36-45 % with the tip-plane face-flux option, not explained). Haddad-Farmer 200 A isotherms are 3-4 kK low on the axis near the tip, with radii 2.5 mm below the tip within 0.1-0.3 mm. The Tsai-Eagar anode heat-flux width is 10-55 % narrower depending on the definition of the width, and the Lin-Eagar anode centre pressure is 60-70 % lower. The fast model widens its ranges of arc heat (0.6-1.4) and flux width (0.9-1.7) for that reason instead of tuning.",
              "In the 3-D melt-pool runs with Gaussian arc spots of 4.0 kW, the hot spot is 3581 / 3232 / 2997 K for arc feet on a 2.5 / 4 / 6 mm ring and 3062 / 2584 K with 3x / 9x molecular transport. Resolved flow at 32 to 96 cells (turbulent diffusivity 0.7-1.0 % of molecular, hot spot 3579 K at 32 cells and 3490 K at 96) and the WALE closure both fall short of supplying that transport, so it remains a sensitivity. The 8-9x that matches the weld depths is a closure calibrated by the weld authors, so the match does not validate the transport. Arc pressure depresses the free surface by 1.08 mm on 3.4 cm3 (10 % of the pool depth) and 1.47 mm on 25 cm3, and vapour recoil below boiling adds at most 0.003 mm. The 3.4 cm3 button loses 0.095 wt.% Al in 60 s with feet on a 2.5 mm ring and 0.033 / 0.036 wt.% in 30 s on 4 / 6 mm rings. At 0.75 of the arc power the hot spot is 3420 K and the loss 0.021 wt.% in 30 s. A 25 cm3 button reaches melt fraction 0.33 after 2 min at 4 x 115 A with the Gaussian spots and 0.86 when the melt is heated by the time-mean anode maps of the arc model (6.5 kW on the large button), so the melt fraction spans 0.33 to 0.86 with the heat input. Those maps come from the earlier arc solver, and the Al loss of the map-driven runs on 3.4 cm3 is being recomputed with the evaporation tied to the face energy balance. In flip-and-remelt, one flip brings the spread of 3.4 cm3 below 1 % on 32 and 48 cells and 10 cm3 needs 3-4 melts of 60 s.",
              "Al loss in the melt-pool results is the integral over the simulated melt (0.095 wt.% over 60 s for feet at 2.5 mm). The Al numbers on the cards are the fast model's integral over the arc time.",
              "The arc heat per ampere, the anode share of the arc power and the hot-spot excess are not measured on AlloyBot. With the contact conductances they set most of the width of the intervals.",
              "The stepping period and the rod diameter do not enter the fast model. The liquid emissivity (0.25-0.36) is read from a figure of one study. Melts to homogeneity is a compartment estimate capped at 20.",
              "Intervals are the 5-95 % range of 96 posterior members run at your inputs. They cover the unknown inputs. The fast model's own error against the 3-D runs is printed on each card it applies to."]
    return dict(limitations=limits, built=time.strftime("%Y-%m-%d"), commit=commit or "unknown")


def _grid(a, x, n=64):
    """Resample a square map a(x, y) onto n x n points over the same extent (separable linear interpolation)."""
    g = np.linspace(x[0], x[-1], n)
    b = np.array([np.interp(g, x, r) for r in a])
    return np.array([np.interp(g, x, c) for c in b.T]).T, g


ARC_CASES = {"alloybot_4x115_200um_t_anode2500": "4 × 115 A, 0.2 mm grid", "alloybot_4x115_100um": "4 × 115 A, 0.1 mm grid",
             "alloybot_3x115_200um": "3 × 115 A, fourth electrode off", "alloybot_stir_200um": "20 / 50 / 40 / 30 A"}


FOOT_CASES = ("foot2.5_gauss_3.4drop", "foot4_gauss_3.4drop", "foot6_gauss_3.4drop", "foot2.5_wide_3.4drop", "foot2.5_mix3_3.4drop", "foot2.5_mix9_3.4drop")


def results_extras():
    """Precomputed 3-D results for the gallery: time-mean anode maps and per-electrode voltages of the furnace arc runs
    (results/design/arc_maps/earlier_solver, results/arc/perlmutter), and the melt-pool figures (results/pool)."""
    am, ap, pl = W.RESULTS / "design" / "arc_maps" / "earlier_solver", W.RESULTS / "arc" / "perlmutter", W.RESULTS / "pool"
    tot = json.loads((am / "totals.json").read_text())
    sig = lambda v, d=3: float(f"{v:.{d}g}")
    arc = []
    for name, label in ARC_CASES.items():
        if not (am / f"{name}.npz").exists() or not (ap / f"{name}.json").exists():
            continue
        a, sc = np.load(am / f"{name}.npz"), json.loads((ap / f"{name}.json").read_text())["scalars"]
        q, g = _grid(a["anode_q_mean"], a["x"])
        j, _ = _grid(a["anode_jz_mean"], a["x"])
        mon = sc["statistics"]["monitors"]
        arc.append(dict(name=name, label=label, x=np.round(g * 1e3, 3).tolist(), q=[[sig(v) for v in r] for r in np.clip(q, 0, None) / 1e6], j=[[sig(v) for v in r] for r in np.clip(j, 0, None) / 1e6],
                        heat=sig(tot[name]["heat"] / 1e3), current=sig(tot[name]["current"]), currents=sc["config"]["currents"], spacing=sc.get("fine_spacing_um"),
                        volts=[[round(mon[f"volts_{k}"]["mean"], 1), round(mon[f"volts_{k}"]["rms"], 1)] for k in range(4)], peak_hz=round(mon["volts_0"]["peak_hz"])))
    rows = lambda md: [[c.strip() for c in l.split("|")[1:-1]] for l in md.splitlines() if l.startswith("| ") and not l.startswith(("| case", "|---"))]
    num = lambda x: x.replace(".", "", 1).isdigit()
    foot = [dict(case=r[0], t=float(r[1]), T=float(r[3]), al=float(r[8])) for r in rows((pl / "foot_ring.md").read_text())
            if r[0] in FOOT_CASES and num(r[3]) and num(r[8])]  # al: wt.% lost over the simulated t
    hist = lambda f: [[round(h[0], 2), round(h[1], 4)] for h in json.loads((pl / f).read_text())["melt_history"]][:: 1]
    thin = lambda h: h[:: max(1, len(h) // 150)] + [h[-1]]
    melt = dict(v25=thin(hist("furnace_two_gauss_25drop_n32.json")), v26=thin(hist("furnace_two_gauss_2.6drop_n32.json")))
    remelt = {}
    for f, lab in (("remelt_3.4drop_steady_t30_n32.json", "3.4 cm³, 30 s melts"), ("remelt_10drop_steady_t30_n32.json", "10 cm³, 30 s melts"), ("remelt_10drop_steady_t60_n32.json", "10 cm³, 60 s melts")):
        d = json.loads((pl / f).read_text())
        remelt[lab] = [round(d["c_sd_initial"], 4)] + [round(m["c_sd_solid"], 4) for m in d["melts"]]
    e = json.loads((W.RESULTS / "design" / "model_error.json").read_text())
    err = {k: dict(rms=round(e[v]["rms"], 3), rms_wo=round(e[v]["rms_without_4mm_button"], 3), runs=e[v]["runs"]) for k, v in (("melt", "melt at end"), ("T_spot", "T surface max K"))}
    return dict(arc=arc, foot=foot, melt=melt, remelt=remelt, model_error=err)


def smoke(root=SITE, port=8765):
    """Load the built site in headless Chromium: no console errors, every diagnostics check passes, the self-check
    against the Python reference cases within 1e-3. Exits non-zero otherwise (the deploy job runs this)."""
    import functools
    import http.server
    import threading

    from playwright.sync_api import sync_playwright

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    errors, bad = [], []
    with sync_playwright() as p:
        b = p.chromium.launch(channel=os.environ.get("SMOKE_CHANNEL") or None, args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page(viewport={"width": 1440, "height": 900})
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: m.type in ("warning", "info", "log") and len(errors) < 50 and print("console:", m.type, m.text[:200]))
        pg.goto(f"http://127.0.0.1:{port}/#diag")
        try:
            pg.wait_for_selector("#diagout2 table", timeout=420000)
            pg.wait_for_function("document.querySelector('#diagout table') !== null", timeout=420000)
        except Exception as e:  # say what the page shows before failing
            print("smoke: timed out;", pg.evaluate("[document.querySelector('main').firstElementChild.innerText.slice(0,300), document.querySelector('#selfcheck').innerText, document.querySelector('#diagout2').innerText.slice(0,300), typeof R, R && Object.keys(R.outputs).length]"), errors[:5])
            raise SystemExit(f"smoke test failed: {e.__class__.__name__}")
        rows = pg.eval_on_selector_all("#diagout2 tr", "rs => rs.slice(1).map(r => [...r.cells].map(c => c.textContent))")
        bad = [r for r in rows if r[1] != "pass"]
        worst = pg.evaluate("Math.max(...[...document.querySelectorAll('#diagout td:nth-child(2)')].map(td => +td.textContent))")
        b.close()
    srv.shutdown()
    print(f"smoke: {len(rows)} checks, failing {bad}, self-check worst {worst:.1e}, console errors {errors[:5]}")
    if bad or errors or not len(rows) or worst > 1e-3:
        raise SystemExit("smoke test failed")


def privacy_check(root=SITE):
    bad = []
    for f in Path(root).rglob("*"):
        if f.is_file() and f.suffix in (".html", ".js", ".json", ".md", ".txt", ".css"):
            for m in PRIVATE.finditer(f.read_text(errors="ignore")):
                bad.append(f"{f.relative_to(root)}: {m.group(0)!r}")
    if bad:
        raise SystemExit("private strings in the site:\n" + "\n".join(bad[:30]))


def build(heavy=True):
    """Write site/: index.html, web.js and data/{meta,status,reference}.json; then the privacy check."""
    DATA.mkdir(parents=True, exist_ok=True)
    build_id = git_head()
    (SITE / "index.html").write_text((ROOT / "alloybot" / "web.html").read_text().replace("__BUILD__", build_id))  # versioned asset URLs
    shutil.copy(ROOT / "alloybot" / "web.js", SITE / "web.js")
    (SITE / ".nojekyll").write_text("")
    media = ROOT / "docs" / "media"
    for f in ("alloybot_twin_720p.mp4", "alloybot_twin_poster.png"):  # the film for the Overview section
        if (media / f).exists():
            (SITE / "media").mkdir(exist_ok=True)
            if not (SITE / "media" / f).exists() or (SITE / "media" / f).stat().st_size != (media / f).stat().st_size:
                shutil.copy(media / f, SITE / "media" / f)
    if heavy or not (DATA / "meta.json").exists():
        (DATA / "meta.json").write_text(json.dumps(dict(site_meta(), build=build_id), separators=(",", ":")))
        (DATA / "reference.json").write_text(json.dumps(reference_cases(), separators=(",", ":"), allow_nan=False))  # browsers reject Infinity
    else:  # labels, ranges and formulas follow alloybot/web.py; the tables and reference cases need the full build
        old = json.loads((DATA / "meta.json").read_text())
        changed = subprocess.run(["git", "diff", "--quiet", str(old.get("data_commit")), "HEAD", "--", *MODEL_FILES], cwd=ROOT).returncode
        if changed:
            raise SystemExit(f"site tables were computed at {old.get('data_commit')} and the model changed since: run the full build")
        (DATA / "meta.json").write_text(json.dumps(dict(site_meta(old), build=build_id), separators=(",", ":")))
    (DATA / "status.json").write_text(json.dumps(status(), separators=(",", ":")))
    (DATA / "results.json").write_text(json.dumps(results_extras(), separators=(",", ":"), allow_nan=False))
    if (W.RESULTS / "design" / "measurements.json").exists():
        (DATA / "design_extras.json").write_text(json.dumps(design_extras(), separators=(",", ":")))
    if not (DATA / "library.json").exists():
        (DATA / "library.json").write_text(json.dumps(dict(runs=[], planned=len(LIBRARY))))
    privacy_check()
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
    print(f"site/: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "site"
    if cmd == "library-run":
        library_run(sys.argv[2], sys.argv[3:])
        library_run(sys.argv[2], sys.argv[3:], dt_scale=0.5)
    elif cmd == "smoke":
        smoke()
    elif cmd == "library-pack":
        library_pack(sys.argv[2:])
        build(heavy=False)
    else:
        build(heavy=cmd != "light")
