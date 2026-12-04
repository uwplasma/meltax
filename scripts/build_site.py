"""Static public site of AlloyBot furnace model: python scripts/build_site.py [site|emulator|library-run DIR|library-pack DIR ...].

site          (default, light) copy alloybot/web.html to site/index.html and write site/data/{meta,status,reference}.json; privacy check
emulator      (heavy) tabulate the reduced heat balance over a design grid into site/data/emulator.json
library-run   (heavy, one run at a time) coarse 3-D pool runs of the LIBRARY grid into DIR/<name>/
library-pack  pack finished runs from DIR(s) into site/data/library/<name>.bin + library.json (uint8/uint16 quantised)
"""
import json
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
        tables = dict(gas=dict(T=(g.t0 + g.dt * np.arange(tab.shape[0])).tolist(), rho=col("rho"), sigma=col("sigma"), nec=col("nec")), drop=drop_table())
    else:
        tables = dict(gas=old["gas"], drop=old["drop"])
    return dict(params={k: dict(label=l, unit=u, default=d, hard=h, valid=v, status=st, source=src, si=f) for k, (l, u, d, h, v, st, src, f) in W.PARAMS.items()},
                unknown={k: dict(nominal=n, lo=lo, hi=hi, label=l, unit=u, source=src) for k, (n, lo, hi, l, u, src) in W.UNKNOWN.items()},
                outputs={k: dict(label=l, unit=u, scale=sc, provenance=pv, preliminary=pr, formula=f, tex=tex, group=gr, spark=sp)
                         for k, (l, u, sc, pv, pr, f, tex, gr, sp) in W.OUTPUTS.items()},
                presets=W.PRESETS, alloys=W.ALLOYS,
                const=dict(V=M.V, VAPOUR={k: list(v) for k, v in M.VAPOUR.items()}, R_GAS=M.R_GAS, SB=M.SB, MU0=M.MU0, T_BOIL=M.T_BOIL, X_Al=M.X["Al"], A_MERGED=W.A_MERGED), **tables)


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


def reference_cases(n=24, seed=1):
    """Python results of web.instant on random inputs (and the defaults), for the page self-check and the node test."""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        raw = {} if i == 0 else {k: float(rng.uniform(*v[4])) if k != "n" else 24.0 for k, v in W.PARAMS.items()}
        if i % 4 == 3:
            raw.update(I2=0.0, I3=0.0, I4=0.0)
        p, _ = W.validate(raw)
        r = W.instant(p)
        out.append(dict(params=p, outputs={o["key"]: [o["value"], o["lo"], o["hi"]] for o in r["outputs"]}))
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



DESIGN_GRID = dict(current=np.geomspace(20.0, 200.0, 10).tolist(), volume=np.geomspace(0.5, 50.0, 12).tolist(), t_on=[20.0, 45.0, 120.0])
DESIGN_OUT = ("melt", "t_full", "skull", "superheat", "T_top", "T_cool10", "T_cool30", "P_hearth", "volts", "al_mg", "d_al_wt", "boils")


def ensemble_rows():
    """Posterior percentiles from results/design/ensemble.md (row 'F1 + F3 (used below)'): h (W/m2K) and film (mm) as 5/50/95 %."""
    t = (W.RESULTS / "design" / "ensemble.md").read_text()
    row = next(l for l in t.splitlines() if l.startswith("| F1 + F3 (used below)")).split("|")[1:-1]
    num = lambda c: [float(x) for x in c.split("/")]
    return dict(h=num(row[2]), film_mm=num(row[5]), source="results/design/ensemble.md, published observations F1 + F3, 5 / 50 / 95 %")


def design_table(check=24, seed=3):
    """alloybot.design.predict on a grid of current per electrode (four equal) x volume x arc time, at the 16 / 50 / 84 %
    contact conductance of the published-observation posterior (operating_map.json); scalars and the melt fraction and
    surface temperature against time (every 2 s to 150 s). Ends with the multilinear interpolation error at random points."""
    from alloybot import design as Dm

    hq = json.loads((W.RESULTS / "design" / "operating_map.json").read_text())["h"]
    G, ts = DESIGN_GRID, np.arange(0.0, 150.1, 2.0)
    run = lambda I, v, ton, h: Dm.predict(dict(Dm.NOMINAL, h=h), (I,) * 4, ton, v * 1e-6)
    hist = lambda I, v, ton, h: Dm.column(*Dm.button(v * 1e-6), *(lambda a: (a["landed"], a["q_peak"]))(Dm.arc((I,) * 4, dict(Dm.NOMINAL, h=h), Dm.button(v * 1e-6)[0])),
                                          4, Dm.spread_fit()["s1"], ton, dict(Dm.NOMINAL, h=h))
    out = {k: [] for k in DESIGN_OUT}
    curves = dict(melt=[], T_top=[])
    for hk in ("h16", "h50", "h84"):
        for k in out: out[k].append([])
        for c in curves: curves[c].append([])
        for I in G["current"]:
            for k in out: out[k][-1].append([])
            for c in curves: curves[c][-1].append([])
            for v in G["volume"]:
                for k in out: out[k][-1][-1].append([])
                for c in curves: curves[c][-1][-1].append([])
                for ton in G["t_on"]:
                    r = run(I, v, ton, hq[hk])
                    for k in out: out[k][-1][-1][-1].append(round(float(r[k]), 6))
                    H = dict(zip(Dm.KEYS, np.asarray(hist(I, v, ton, hq[hk])).T))
                    curves["melt"][-1][-1][-1].append(np.round(np.interp(ts, H["t"], H["melt"]), 4).tolist())
                    curves["T_top"][-1][-1][-1].append(np.round(np.interp(ts, H["t"], H["T_top"]), 1).tolist())
    # interpolation error of the table against direct runs at random points inside it (h50)
    from scipy.interpolate import RegularGridInterpolator

    rng, err = np.random.default_rng(seed), {k: [] for k in DESIGN_OUT if k != "boils"}
    axes = (np.log(G["current"]), np.log(G["volume"]), np.array(G["t_on"]))
    for _ in range(check):
        x = [rng.uniform(np.log(20), np.log(200)), rng.uniform(np.log(0.5), np.log(50)), rng.choice(G["t_on"])]
        r = run(float(np.exp(x[0])), float(np.exp(x[1])), float(x[2]), hq["h50"])
        for k in err:
            f = RegularGridInterpolator(axes, np.array(out[k][1]))(x)[0]
            err[k].append(abs(f - float(r[k])))
    errors = {k: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), max=float(np.max(v))) for k, v in err.items()}
    return dict(grid=G, h=hq, t=ts.tolist(), out=out, curves=curves, interp_error=errors, posterior=ensemble_rows(), n_check=check)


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
PRIVATE = re.compile(r"(?i)(/Users/|/home/|~/|\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b|\boffice\b|perlmutter|nersc|pscratch/sd|global/homes|\brogerio\b|wisc\.edu|(?<!Math)\.log\b|\bssh\b|rsync)")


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
    rd = lambda f: (W.RESULTS / f).read_text() if (W.RESULTS / f).exists() else ""
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    arc = re.search(r"(?s)## Status.*?\n\n(.*?)\n\n", rd("arc/README.md"))
    pool = re.search(r"(?s)Not resolved:.*?(?=\n\n)", rd("pool/HANDOFF.md"))
    banner = [("Arc model", "arc fields are being recomputed: " + " ".join(arc.group(1).split()) if arc else "arc fields are being recomputed."),
              ("Melt-pool model", " ".join(pool.group(0).split()) if pool else "see the validation notes.")]
    st = rd("STATUS.md")
    summary = re.search(r"(?m)^summary:\s*(.+)$", st)
    if summary:  # results/STATUS.md is the source of the banner when it exists
        banner = [("Status " + (re.search(r"(?m)^updated:\s*(.+)$", st) or [None, ""])[1], summary.group(1).strip())]
    window = re.search(r"h window ([0-9.e+-]+)-([0-9.e+-]+) W/m2K", st)
    docs = [dict(name=f"results/{f}", text=public_markdown(rd(f))) for f in ("STATUS.md", "arc/README.md", "pool/README.md", "pool/validation.md") if rd(f)]
    limits = ["Arc fields are being recomputed after the December 2026 audit; no arc field is shown and arc numbers here are closed-form estimates.",
              "The arc voltage, arc efficiency and the heat-flux radius are not measured on AlloyBot; they dominate the uncertainty of the heat to the button.",
              "Hot-spot temperatures and the Al loss of the melt-pool model are being corrected (they run too hot at the arc spots).",
              "Geometry (tilt, tip height and radius, rod size), pressure and the contact conductance are assumptions or estimates from photographs.",
              "The 3-D library uses coarse grids (24 cells): surface speeds and mixing times are not grid-converged.",
              "Closed-form mixing time is a lower bound; the 3-D runs mix several times slower.",
              "The emissivity of liquid Ti-6Al-4V has not been measured; the solid value is used."]
    return dict(banner=banner, docs=docs, limitations=limits, built=time.strftime("%Y-%m-%d"), commit=commit or "unknown",
                h_window=[float(window.group(1)), float(window.group(2))] if window else None, h_window_source="results/STATUS.md (3.4 cm3 button)")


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
    shutil.copy(ROOT / "alloybot" / "web.html", SITE / "index.html")
    shutil.copy(ROOT / "alloybot" / "web.js", SITE / "web.js")
    (SITE / ".nojekyll").write_text("")
    if heavy or not (DATA / "meta.json").exists():
        (DATA / "meta.json").write_text(json.dumps(site_meta(), separators=(",", ":")))
        (DATA / "reference.json").write_text(json.dumps(reference_cases(), separators=(",", ":")))
        if (W.RESULTS / "design" / "operating_map.json").exists():
            (DATA / "design.json").write_text(json.dumps(design_table(), separators=(",", ":")))
    else:  # labels, ranges and formulas follow alloybot/web.py; the tables and reference cases need the full build
        (DATA / "meta.json").write_text(json.dumps(site_meta(json.loads((DATA / "meta.json").read_text())), separators=(",", ":")))
    (DATA / "status.json").write_text(json.dumps(status(), separators=(",", ":")))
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
    elif cmd == "design":
        (DATA / "design.json").write_text(json.dumps(design_table(), separators=(",", ":")))
        build(heavy=False)
    elif cmd == "library-pack":
        library_pack(sys.argv[2:])
        build(heavy=False)
    else:
        build(heavy=cmd != "light")
