"""Compare the free-burning arc runs in results/arc with the published benchmark (run from the repository root).

References, with where each number was read:
  Hsu, Etemadi and Pfender, J. Appl. Phys. 54, 1293 (1983): Table II (printed values); Figs. 6 and 7 (axial profiles,
  200 A, 10 mm) and Fig. 12 (isotherms, 200 A, 10 mm), read from 300 dpi page images with the axis ticks as scale,
  to about 0.1 mm and 2 % of full scale.
  Haddad and Farmer, J. Phys. D 17, 1189 (1984): Fig. 4 (measured isotherms, 200 A, 5 mm), read from a 170 dpi page
  image, to about 0.15 mm.
  Lowke, Morrow and Haidar, J. Phys. D 30, 2033 (1997), Sec. 4.1 and 4.4 (printed values, 200 A, 5 mm).
"""
import json
from pathlib import Path

import numpy as np

TABLE_II = {  # d = 10 mm: T_max K, u_max m/s, phi_D V, j_anode A/m2, mass flow within 10 kK mg/s, p_cathode Pa, p_anode Pa
    100: (18400, 173, 11.2, 1.96e6, 36.9, 410, 71.9), 200: (21200, 294, 13.3, 3.10e6, 68.8, 842, 394), 300: (23100, 395, 15.2, 4.71e6, 105, 1290, 869)}
X = np.array([1, 2, 3, 4, 5, 6, 8, 10.0])  # mm below the cathode tip, 200 A, 10 mm (Figs. 6 and 7)
AXIS = dict(T=(X, [21.0, 19.1, 17.9, 17.0, 16.4, 15.8, 15.3, 14.1], 1e3), u=(X[:-1], [268, 295, 292, 283, 271, 254, 210], 1.0),
            E=(X, [2400, 1580, 1200, 970, 820, 700, 570, 460], 1.0), V=(X, [5.8, 7.4, 8.7, 9.8, 10.65, 11.4, 12.5, 13.3], 1.0),
            J=(X, [2.3e7, 1.45e7, 1.05e7, 0.8e7, 0.65e7, 0.55e7, 0.4e7, 0.31e7], 1.0))
FIG12 = {"computed, 5 mm above the anode": {15: 0.63, 14: 1.4, 13: 2.25, 12: 3.1, 11: 3.9},  # isotherm (kK): radius (mm)
         "measured, 5 mm above the anode": {15: 0.8, 14: 1.56, 13: 2.2, 12: 3.0, 11: 3.76},
         "measured, 9.5 mm above the anode": {21: 0.23, 19: 0.7, 17: 0.93, 15: 1.1, 14: 1.3, 13: 1.56, 12: 1.9, 11: 2.27}}
HADDAD_AXIS = {0.9: 22, 1.25: 21, 1.5: 20, 1.85: 19, 2.35: 18, 2.9: 17, 3.6: 16, 4.2: 15}  # mm below the tip: kK (measured)
HADDAD_MID = {16: 0.65, 14: 1.4, 12: 2.3, 10: 3.2}  # isotherm (kK): radius (mm) 2.5 mm below the tip (measured)
LOWKE = dict(t_max=24000, t_cathode_max=3800, volts=12.7, u_max=440)  # computed; measured tip temperature 3700 K (Haidar and Farmer)


def load(stem):
    return json.loads(Path(f"results/arc/{stem}.json").read_text())["scalars"], np.load(f"results/arc/full/{stem}.npz")


def radius(d, z_mm, kK):
    """Radius (mm) at which T falls to kK, at height z_mm above the anode, along +x from the axis."""
    ix, iy, iz = np.argmin(np.abs(d["x"])), np.argmin(np.abs(d["y"])), np.argmin(np.abs(d["z"] - z_mm * 1e-3))
    t, r = d["T"][ix:, iy, iz] / 1e3, (d["x"][ix:] - d["x"][ix]) * 1e3
    below = np.where(t < kK)[0]
    return float("nan") if len(below) == 0 or below[0] == 0 else float(np.interp(kK, [t[below[0]], t[below[0] - 1]], [r[below[0]], r[below[0] - 1]]))


def table_ii(s):
    e = s["electrodes"][0]
    return s["t_max"], s["u_max"], s["volts"], s["jz_anode_max"], e["mass_flow_10kK"] * 1e6, s["p_tip"], s["p_anode_max"]


names = ("T_max (K)", "u_max (m/s)", "phi_D (V)", "j_anode (A/m2)", "mass flow in 10 kK (mg/s)", "p at the tip (Pa)", "p_anode (Pa)")
runs = {}
for f in sorted(Path("results/arc").glob("hsu[123]00_*um.json")):
    current, um = int(f.stem[3:6]), int(f.stem.split("_")[1][:-2])
    runs.setdefault(current, {})[um] = f.stem
for current, grids in runs.items():
    ums = sorted(grids, reverse=True)
    vals = {um: table_ii(load(grids[um])[0]) for um in ums}
    print(f"\n### {current} A, 10 mm: Hsu et al. Table II against the model at tip spacings {', '.join(map(str, ums))} um\n")
    print("| quantity | reference | " + " | ".join(f"{um} um" for um in ums) + " | finest against reference | change over the last refinement |\n|" + "---|" * (len(ums) + 4))
    for i, n in enumerate(names):
        ref, v = TABLE_II[current][i], [vals[um][i] for um in ums]
        print(f"| {n} | {ref:.4g} | " + " | ".join(f"{x:.4g}" for x in v) + f" | {100 * (v[-1] / ref - 1):+.0f} % | {100 * (v[-1] / v[-2] - 1) if len(v) > 1 else float('nan'):+.1f} % |")
if 200 in runs:
    s, d = load(runs[200][min(runs[200])])
    ix, iy, tip = np.argmin(np.abs(d["x"])), np.argmin(np.abs(d["y"])), s["config"]["tips"][0][2]
    below = (tip - d["z"]) * 1e3  # mm below the tip, decreasing with index
    prof = dict(T=d["T"][ix, iy], u=-d["u"][2, ix, iy], J=np.abs(d["J"][2, ix, iy]), V=d["phi"][ix, iy] - np.interp(tip, d["z"], d["phi"][ix, iy]),
                E=np.abs(np.gradient(d["phi"][ix, iy], d["z"])))
    print(f"\n### 200 A, 10 mm: on-axis profiles against Hsu et al. Figs. 6 and 7 (model at {min(runs[200])} um)\n")
    print("| mm below the tip | " + " | ".join(f"{k} ref | {k} model" for k in AXIS) + " |\n|" + "---|" * (2 * len(AXIS) + 1))
    for j, x in enumerate(X):
        cells = [f"{np.array(AXIS[k][1])[j] * AXIS[k][2]:.4g} | {np.interp(-x, -below, prof[k]):.4g}" if j < len(AXIS[k][0]) else " | " for k in AXIS]
        print(f"| {x:g} | " + " | ".join(cells) + " |")
    print("\n### 200 A, 10 mm: isotherm radii (mm) against Hsu et al. Fig. 12\n\n| isotherm (kK) | " + " | ".join(FIG12) + " | model at 5 mm | model at 9.5 mm |\n|---|---|---|---|---|---|")
    for kK in (21, 19, 17, 15, 14, 13, 12, 11):
        print(f"| {kK} | " + " | ".join(f"{t.get(kK, float('nan')):.2f}" for t in FIG12.values()) + f" | {radius(d, 5.0, kK):.2f} | {radius(d, 9.5, kK):.2f} |")
for f in sorted(Path("results/arc").glob("haddad200_*um*.json")) + sorted(Path("results/arc").glob("lowke200_*um*.json")):
    s, d = load(f.stem)
    ix, iy, tip = np.argmin(np.abs(d["x"])), np.argmin(np.abs(d["y"])), s["config"]["tips"][0][2]
    print(f"\n### {f.stem}: 200 A, 5 mm against the measurements of Haddad and Farmer, Fig. 4\n")
    print(f"T_max {s['t_max']:.0f} K, u_max {s['u_max']:.0f} m/s, voltage {s['volts']:.2f} V, hottest cathode cell {s['t_cathode_max']:.0f} K; "
          f"Lowke et al. computed {LOWKE['t_max']} K, {LOWKE['u_max']} m/s, {LOWKE['volts']} V, {LOWKE['t_cathode_max']} K (tip measured at 3700 K)\n")
    print("| mm below the tip | measured (kK) | model (kK) |\n|---|---|---|")
    for x, t in HADDAD_AXIS.items():
        print(f"| {x} | {t} | {np.interp(tip - x * 1e-3, d['z'], d['T'][ix, iy]) / 1e3:.1f} |")
    print("\n| isotherm (kK) | measured radius 2.5 mm below the tip (mm) | model (mm) |\n|---|---|---|")
    for kK, r in HADDAD_MID.items():
        print(f"| {kK} | {r} | {radius(d, (tip - 2.5e-3) * 1e3, kK):.2f} |")
