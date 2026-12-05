"""Compare the free-burning arc runs in results/arc with the published benchmarks; writes results/arc/benchmark.md.

Run from the repository root where results/arc/full/*.npz exist (the office machine). References, with where each
number was read (page images rendered with pdftoppm at 300-400 dpi, curves located by pixel scans against the axis ticks):
  Hsu, Etemadi and Pfender, J. Appl. Phys. 54, 1293 (1983): Table II (p. 1297, printed); Fig. 6 (T, U, P on the axis) and
  Fig. 7 (E, J_x, V on the axis), p. 1296, 200 A, 10 mm, +-0.03 mm and +-1 % of full scale; Fig. 12 (p. 1299, isotherms,
  200 A, 10 mm), +-0.05 mm for the computed curves, +-0.15 mm for the measured markers.
  Haddad and Farmer, J. Phys. D 17, 1189 (1984): Fig. 4 (p. 1195, measured isotherms, 200 A, 5 mm), +-0.03 mm.
  Lowke, Morrow and Haidar, J. Phys. D 30, 2033 (1997): Sec. 3 and 4.1 (pp. 2036-2037, printed values, 200 A, 5 mm).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

RES = Path(os.environ.get("ARC_RES", "results/arc"))  # ARC_RES: a tree with the full fields (run on the cluster)
TABLE_II = {  # d = 10 mm, column (a) of Table II, p. 1297: T_max K, u_max m/s, phi_D V, j_anode A/m2, mdot(10 kK) mg/s, p_cathode Pa, p_anode Pa
    100: (18400, 173, 11.2, 1.96e6, 36.9, 410, 71.9), 200: (21200, 294, 13.3, 3.10e6, 68.8, 842, 394),
    300: (23100, 395, 15.2, 4.71e6, 105, 1290, 869)}  # 300 A mdot: printed one column to the left, on the (a) row
NAMES = ("T_max (K)", "u_max on the axis (m/s)", "phi_D (V)", "j_anode on the axis (A/m2)", "mdot in 10 kK (mg/s)",
         "p at the tip (Pa)", "p_anode on the axis (Pa)")
FIG6 = {  # mm below the tip: T kK, U m/s, P Pa (Fig. 6, 200 A, 10 mm)
    "T": {0.3: 20.31, 0.5: 21.06, 0.75: 21.15, 1: 20.83, 1.5: 19.94, 2: 18.93, 2.5: 18.18, 3: 17.59, 4: 16.80, 5: 16.19, 6: 15.73,
          7: 15.49, 8: 15.24, 9: 14.85, 9.5: 14.55, 9.8: 14.31},
    "U": {0.5: 206, 0.75: 252, 1: 272, 1.5: 290, 2: 295, 2.5: 295, 3: 291, 4: 282, 5: 270, 6: 256, 7: 239, 8: 211, 9: 157, 9.5: 93},
    "P": {0.2: 779, 0.3: 732, 0.5: 622, 0.75: 483, 1: 377, 1.5: 271, 2: 216, 2.5: 182, 3: 157, 4: 125, 5: 107, 6: 83, 7: 89, 8: 134,
          9: 220, 9.5: 295, 9.8: 355}}
FIG7 = {  # mm below the tip: E V/m, J_x A/m2, V volts (Fig. 7)
    "E": dict(zip((1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9), (2350, 1820, 1550, 1180, 950, 840, 720, 630, 560, 500))),
    "J": dict(zip((1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9), (2.21e7, 1.67e7, 1.39e7, 1.02e7, 0.79e7, 0.69e7, 0.57e7, 0.48e7, 0.43e7, 0.40e7))),
    "V": dict(zip((1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9), (5.78, 6.67, 7.44, 8.60, 9.65, 10.5, 11.13, 11.77, 12.27, 12.75)))}
FIG12 = {  # (height above the anode in mm, source): {isotherm kK: radius mm}
    (5.0, "computed"): {15: 1.03, 14: 1.56, 13: 2.16, 12: 2.79, 11: 3.42},
    (5.0, "measured"): {15: 0.80, 14: 1.43, 13: 2.20, 12: 2.97, 11: 3.75},
    (2.0, "computed"): {14: 1.33, 13: 2.25, 12: 3.71, 11: 5.44},
    (2.0, "measured"): {14: 1.05, 13: 2.08, 12: 3.46, 11: 4.96},
    (9.5, "measured"): {21: 0.26, 19: 0.71, 17: 1.06, 15: 1.36, 14: 1.55, 13: 1.76, 12: 2.01, 11: 2.27}}
FIG12_AXIS = {"computed": {19: 2.2, 17: 3.8, 15: 8.4}, "measured": {21: 1.0, 19: 2.2, 17: 2.9, 15: 7.4}}  # kK: mm below the tip
HADDAD_AXIS = {22: 0.84, 21: 1.20, 20: 1.47, 19: 1.83, 18: 2.30, 17: 2.94, 16: 3.58, 15: 4.16}  # kK: mm below the tip (measured)
HADDAD_MID = {17: 0.48, 16: 0.73, 15: 0.99, 14: 1.38, 13: 1.84, 12: 2.42, 11: 2.96, 10: 3.45}  # kK: radius mm, 2.5 mm below the tip
# Anode measurements. Tsai and Eagar, "Changes of weld pool shape by variations in the distribution of heat source in
# arc welding", Modeling of Casting and Welding Processes II (AIME, 1984) p. 317, Fig. 3 (p. 320): Gaussian parameter
# sigma (mm) of the heat flux on a water-cooled copper anode, argon, 75 deg tip, against arc length (mm); markers read
# from a 200 dpi image, +-0.05 mm. (Their journal paper, Metall. Trans. B 16, 841, 1985, was not available.)
TSAI_SIGMA = {100: {1.87: 1.66, 2.57: 1.89, 3.50: 2.07, 4.46: 2.21, 5.20: 2.44, 6.13: 2.54, 6.96: 2.86, 7.85: 3.01, 8.74: 3.22},
              190: {1.83: 2.26, 3.43: 2.47, 5.13: 2.91, 6.91: 3.17, 8.69: 3.38},
              280: {1.78: 2.52, 3.31: 2.84, 5.09: 3.03, 6.81: 3.56, 8.59: 3.63}}
# Lin and Eagar, "Influence of arc pressure on weld pool geometry", Welding J. (June 1985) 163-s, Fig. 5 (p. 165-s): arc
# pressure on the anode, data of their Ref. 2 (unpublished, Osaka Transformer Co., 1980): DCEN, 4.0 mm thoriated W, 90 deg,
# argon, 5 mm; mm of water against radius (mm), read from a 300 dpi image, +-1 mmAq. (Their Metall. Trans. B 17, 601, 1986
# paper on arc pressure was not available.)
LIN_PRESSURE = {300: [147.8, 125.8, 77.0, 39.7, 21.9, 13.6, 7.8, 4.7], 200: [94.4, 73.1, 40.6, 18.6, 7.8, 5.3, 3.3, 2.2],
                100: [18.1, 14.4, 6.4, 2.2]}  # at r = 0, 1, 2, ... mm
LOWKE = dict(t_max=24000, t_cathode_max=3800, volts=12.7, u_max=440)  # computed; measured tip 3700 K (thoriated), Haidar and Farmer


def load(stem):
    return json.loads((RES / f"{stem}.json").read_text())["scalars"], np.load(RES / "full" / f"{stem}.npz")


def converged(stem):
    """Whether the run met its stop test (recomputed from the history for runs older than the `convergence` record)."""
    from types import SimpleNamespace
    from alloybot.arc import stop_met
    d = json.loads((RES / f"{stem}.json").read_text())
    if "convergence" in d["scalars"]:
        return d["scalars"]["convergence"]["converged"]
    c = d["scalars"]["config"]
    return stop_met(d["history"], SimpleNamespace(em_every=c["em_every"], local_time=c.get("local_time", True)), 50, 1e6, 5.0, 4e-3)


def axis(d, tip):
    """On-axis T (K), downward speed (m/s), pressure (Pa), |J_z|, |E_z|, potential above the tip value; and depth below the tip in mm."""
    ix, iy = np.argmin(np.abs(d["x"])), np.argmin(np.abs(d["y"]))
    gas = d["solid"][ix, iy] < 0.5
    z, phi = d["z"], d["phi"][ix, iy]
    return dict(depth=(tip - z) * 1e3, gas=gas, T=d["T"][ix, iy], U=-d["u"][2, ix, iy], P=d["p"][ix, iy], J=np.abs(d["J"][2, ix, iy]),
                E=np.abs(np.gradient(phi, z)), V=phi - np.interp(tip, z, phi))


def at(prof, key, mm):
    order = np.argsort(prof["depth"])
    return float(np.interp(mm, prof["depth"][order], prof[key][order]))


def radius(d, z_mm, kK):
    """Radius (mm) at which T falls to kK at z_mm above the anode, along +x from the axis (nan if the axis is below kK)."""
    ix, iy, iz = np.argmin(np.abs(d["x"])), np.argmin(np.abs(d["y"])), np.argmin(np.abs(d["z"] - z_mm * 1e-3))
    t, r = d["T"][ix:, iy, iz] / 1e3, (d["x"][ix:] - d["x"][ix]) * 1e3
    below = np.where(t < kK)[0]
    return float("nan") if len(below) == 0 or below[0] == 0 else float(np.interp(kK, [t[below[0]], t[below[0] - 1]], [r[below[0]], r[below[0] - 1]]))


def table_ii(s, d):
    prof = axis(d, s["config"]["tips"][0][2])
    gas_axis = prof["gas"] & (prof["depth"] > 0)
    anode = int(np.argmin(np.abs(d["z"])))
    ix, iy = np.argmin(np.abs(d["x"])), np.argmin(np.abs(d["y"]))
    return (s["t_max"], float(np.max(prof["U"][gas_axis])), s.get("volts_axis", s["volts"]), float(abs(d["anode_jz"][ix, iy])),
            s["electrodes"][0]["mass_flow_10kK"] * 1e6, s["p_tip"], float(d["p"][ix, iy, anode]))


def convergence(h, f):
    """Three finest grids: observed order and Richardson value when the changes are monotone; else the spread."""
    if len(f) < 3:
        return f"{100 * (f[-1] / f[-2] - 1):+.1f} % last step" if len(f) == 2 else "one grid"
    (h1, h2, h3), (f1, f2, f3) = h[-3:], f[-3:]
    d1, d2 = f2 - f1, f3 - f2
    if d1 * d2 > 0 and abs(d2) < abs(d1):
        r = (h2 / h3 + h1 / h2) / 2
        p = np.log(abs(d1 / d2)) / np.log(r)
        ext = f3 + d2 / (r**p - 1)
        return f"order {p:.1f}, limit {ext:.4g} ({100 * (ext / f3 - 1):+.0f} % from finest)"
    return f"not monotone, spread {100 * (max(f[-3:]) - min(f[-3:])) / abs(f3):.0f} %"


LOCAL = "_core0.001_below0.0015_above0.0008"  # tip-refined production grids (results/arc/production_cases.txt)


def runs_of(prefix):
    """{spacing in um: stem} of the grid series of a case: the tip-refined series when present, else the plain one."""
    out = {}
    for tag in ("", LOCAL):
        found = {int(f.stem.split("_")[1][:-2]): f.stem for f in sorted(RES.glob(f"{prefix}_*um{tag}.json"))}
        out = found or out
    return out


def main(out):
    w = out.append
    w("# Arc benchmark (generated by scripts/arc_benchmark.py)\n")
    for current in (100, 200, 300):
        grids = runs_of(f"hsu{current}anode") or runs_of(f"hsu{current}")  # Hsu's measured anode temperature when run
        if not grids:
            continue
        hs = sorted(grids, reverse=True)
        vals = {h: table_ii(*load(grids[h])) for h in hs}
        w(f"\n## {current} A, 10 mm: Hsu et al. Table II (p. 1297) against the model, tip spacing in um\n")
        w("| quantity | Table II | " + " | ".join(f"{h} um" + ("" if converged(grids[h]) else " (not converged)") for h in hs) + " | finest / reference | grid convergence |")
        w("|" + "---|" * (len(hs) + 4))
        for i, n in enumerate(NAMES):
            ref, v = TABLE_II[current][i], [vals[h][i] for h in hs]
            w(f"| {n} | {ref:.4g} | " + " | ".join(f"{x:.4g}" for x in v) + f" | {100 * (v[-1] / ref - 1):+.0f} % | {convergence(hs, v)} |")
    grids = runs_of("hsu200anode") or runs_of("hsu200")
    if grids:
        stem = grids[min(grids)]
        s, d = load(stem)
        prof = axis(d, s["config"]["tips"][0][2])
        w(f"\n## 200 A, 10 mm: on the axis against Hsu et al. Figs. 6 and 7 (p. 1296), model {stem}\n")
        keys = [("T", FIG6, 1e-3, "T (kK)"), ("U", FIG6, 1, "U (m/s)"), ("P", FIG6, 1, "P (Pa)"), ("E", FIG7, 1, "E (V/m)"),
                ("J", FIG7, 1e-7, "J (1e7 A/m2)"), ("V", FIG7, 1, "V (V)")]
        depths = sorted(set().union(*(src[k].keys() for k, src, _, _ in keys)))
        w("| mm below the tip | " + " | ".join(f"{lab} ref | model" for _, _, _, lab in keys) + " |")
        w("|" + "---|" * (2 * len(keys) + 1))
        for x in depths:
            cells = []
            for k, src, sc, _ in keys:
                ref = src[k].get(x)
                cells.append(f"{ref * (1 if k != 'J' else 1e-7):.4g} | {at(prof, k, x) * sc:.4g}" if ref is not None else " | ")
            w(f"| {x:g} | " + " | ".join(cells) + " |")
        w(f"\n## 200 A, 10 mm: isotherm radii (mm) against Hsu et al. Fig. 12 (p. 1299), model {stem}\n")
        w("| height above anode (mm) | isotherm (kK) | Hsu computed | measured | model |\n|---|---|---|---|---|")
        for h in (9.5, 5.0, 2.0):
            for kK in sorted(set(FIG12.get((h, "computed"), {})) | set(FIG12.get((h, "measured"), {})), reverse=True):
                c, m = FIG12.get((h, "computed"), {}).get(kK, float("nan")), FIG12.get((h, "measured"), {}).get(kK, float("nan"))
                w(f"| {h} | {kK} | {c:.2f} | {m:.2f} | {radius(d, h, kK):.2f} |")
        w("\n| isotherm on the axis (kK) | Hsu computed (mm below tip) | measured | model |\n|---|---|---|---|")
        order = np.argsort(prof["depth"])
        dep, tt = prof["depth"][order], prof["T"][order] / 1e3
        ok = dep > 0
        dep, tt = dep[ok], tt[ok]
        peak = int(np.argmax(tt))
        for kK in (21, 19, 17, 15):
            after = np.where(tt[peak:] < kK)[0]
            i = peak + after[0] if len(after) and after[0] > 0 else None
            model = float(np.interp(kK, [tt[i], tt[i - 1]], [dep[i], dep[i - 1]])) if i else float("nan")
            w(f"| {kK} | {FIG12_AXIS['computed'].get(kK, float('nan'))} | {FIG12_AXIS['measured'].get(kK, float('nan'))} | {model:.2f} |")
    for f in sorted(RES.glob("haddad200_*um*.json")) + sorted(RES.glob("lowke200_*um*.json")):
        s, d = load(f.stem)
        tip = s["config"]["tips"][0][2]
        prof = axis(d, tip)
        w(f"\n## {f.stem}: 200 A, 5 mm, against Haddad and Farmer Fig. 4 (p. 1195, measured) and Lowke et al. (p. 2037)\n")
        w(f"T_max {s['t_max']:.0f} K, u_max {s['u_max']:.0f} m/s, voltage {s['volts']:.2f} V, hottest cathode cell {s['t_cathode_max']:.0f} K; "
          f"Lowke et al. computed {LOWKE['t_max']} K, {LOWKE['u_max']} m/s, {LOWKE['volts']} V, cathode {LOWKE['t_cathode_max']} K (tip measured 3700 K). "
          "Their 24 kK peak lies beyond the 20 kK validity of our table (no Ar2+), so peak temperatures above 20 kK are not comparable.\n")
        w("| isotherm (kK) | measured, mm below the tip on the axis | model T there (kK) |\n|---|---|---|")
        for kK, x in HADDAD_AXIS.items():
            w(f"| {kK} | {x} | {at(prof, 'T', x) / 1e3:.1f} |")
        w("\n| isotherm (kK) | measured radius 2.5 mm below the tip (mm) | model (mm) |\n|---|---|---|")
        for kK, r in HADDAD_MID.items():
            w(f"| {kK} | {r} | {radius(d, (tip - 2.5e-3) * 1e3, kK):.2f} |")
    singles = sorted(RES.glob("hsu200_200um*.json")) + sorted(RES.glob("hsu200_140um*.json"))
    if singles:
        w("\n## 200 A, 10 mm: single-change runs (same grid as their baseline)\n")
        w("| run | " + " | ".join(NAMES) + " |\n|" + "---|" * (len(NAMES) + 1))
        for f in singles:
            v = table_ii(*load(f.stem))
            w(f"| {f.stem} | " + " | ".join(f"{x:.4g}" for x in v) + " |")


def gaussian_sigma(maps):
    """sigma (mm) of the Gaussian with the same total as the anode heat flux, fitted by least squares (Tsai and Eagar)."""
    q = maps["anode_q_electron"] + maps["anode_q_conduction"] + maps["anode_q_radiation"]
    X, Y = np.meshgrid(maps["x"], maps["y"], indexing="ij")
    area, r2 = np.outer(np.gradient(maps["x"]), np.gradient(maps["y"])), X**2 + Y**2
    total = np.sum(q * area)
    grid = np.linspace(0.5e-3, 8e-3, 751)
    err = [np.sum((q - total / (2 * np.pi * s**2) * np.exp(-r2 / (2 * s**2))) ** 2 * area) for s in grid]
    return 1e3 * grid[int(np.argmin(err))]


def anode_measurements(w):
    runs = sorted(RES.glob("gta_*um*.json"))
    if not runs:
        return
    w("\n## Anode measurements: Tsai-Eagar heat-flux sigma and Lin-Eagar arc pressure\n")
    w("| run | current (A) | gap (mm) | model sigma (mm) | measured sigma (mm) | model p(0) (Pa) | measured p(0) (Pa) |\n|---|---|---|---|---|---|---|")
    for f in runs:
        s = json.loads(f.read_text())["scalars"]
        maps = np.load(f.with_suffix(".npz"))
        I, gap = round(s["config"]["currents"][0]), s["config"]["tips"][0][2] * 1e3
        ref_s = TSAI_SIGMA.get(I)
        ref_sigma = float(np.interp(gap, list(ref_s), list(ref_s.values()))) if ref_s else float("nan")
        ref_p = 9.80665 * LIN_PRESSURE[I][0] if I in LIN_PRESSURE and abs(gap - 5) < 0.1 else float("nan")
        ix, iy = np.argmin(np.abs(maps["x"])), np.argmin(np.abs(maps["y"]))
        w(f"| {f.stem} | {I} | {gap:.1f} | {gaussian_sigma(maps):.2f} | {ref_sigma:.2f} | {maps['anode_pressure'][ix, iy]:.0f} | {ref_p:.0f} |")


def ladder(w, where=RES / "perlmutter" if (RES / "perlmutter").is_dir() else RES):
    """Table II against the tip-refined grid series from the json scalars alone (no full fields needed)."""
    keys = (("t_max", 0), ("u_max", 1), ("volts_axis", 2), ("jz_anode_max", 3), (None, 4), ("p_tip", 5), ("p_anode_max", 6))
    for prefix, current, anode, tag in (("hsu100anode", 100, "measured", ""), ("hsu200anode", 200, "measured", ""), ("hsu200", 200, "1000 K", ""),
                                        ("hsu300anode", 300, "measured", ""), ("hsu300anode", 300, "measured, time-accurate", "_local_time0")):
        stems = {int(f.stem.split("_")[1][:-2]): f.stem for f in sorted(where.glob(f"{prefix}_*um{LOCAL}{tag}.json"))}
        if not stems:
            continue
        hs = sorted(stems, reverse=True)
        runs = {h: json.loads((where / f"{stems[h]}.json").read_text()) for h in hs}
        ok = {h: converged(str((where / stems[h]).relative_to(RES))) for h in hs}
        w(f"\n## {current} A, 10 mm, anode {anode}: Hsu et al. Table II against the tip-refined series ({where.name}/, json only)\n")
        w("| quantity | Table II | " + " | ".join(f"{h} um" + ("" if ok[h] else " (not converged)") for h in hs) + " | finest / reference | grid convergence |")
        w("|" + "---|" * (len(hs) + 4))
        for (k, i), name in zip(keys, NAMES):
            v = [runs[h]["scalars"]["electrodes"][0]["mass_flow_10kK"] * 1e6 if k is None else runs[h]["scalars"][k] for h in hs]
            label = {1: "u_max anywhere (m/s)", 3: "largest j on the anode (A/m2)", 5: "p on the axis under the tip (Pa)", 6: "largest p on the anode (Pa)"}.get(i, name)
            ref = TABLE_II[current][i]
            w(f"| {label} | {ref:.4g} | " + " | ".join(f"{x:.4g}" for x in v) + f" | {100 * (v[-1] / ref - 1):+.0f} % | {convergence(hs, v)} |")


if __name__ == "__main__":
    lines = []
    main(lines)
    ladder(lines.append)
    anode_measurements(lines.append)
    text = "\n".join(lines) + "\n"
    (RES / "benchmark.md").write_text(text)
    sys.stdout.write(text)
