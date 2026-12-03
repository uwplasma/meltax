"""Tip-refinement study of the 200 A benchmark: table, observed order, Richardson estimate, on-axis temperature.

Reads results/arc/hsu200tip_<um>um.json and results/arc/full/hsu200tip_<um>um.npz (run from the repository root).
"""
import json
from pathlib import Path

import numpy as np

KEYS = ("t_max", "t_max_from_tip", "u_max", "volts", "p_tip", "p_max", "p_anode_max")
runs = sorted(Path("results/arc").glob("hsu200tip_*um.json"), key=lambda f: -int(f.stem.split("_")[1][:-2]))
h = np.array([int(f.stem.split("_")[1][:-2]) for f in runs], float)
vals = {k: np.array([json.loads(f.read_text())["scalars"][k] for f in runs]) for k in KEYS}
print("| tip spacing (um) | cells | T_max (K) | below tip (mm) | u_max (m/s) | V | p at tip (Pa) | p max (Pa) | p anode (Pa) |\n|" + "---|" * 9)
for i, f in enumerate(runs):
    s = json.loads(f.read_text())["scalars"]
    print(f"| {h[i]:.0f} | {np.prod(s['cells'])} | {vals['t_max'][i]:.0f} | {vals['t_max_from_tip'][i] * 1e3:.2f} | {vals['u_max'][i]:.0f} | {vals['volts'][i]:.2f} | "
          f"{vals['p_tip'][i]:.0f} | {vals['p_max'][i]:.0f} | {vals['p_anode_max'][i]:.0f} |")
print("\n| quantity | observed order (three finest) | Richardson limit | from the three coarsest | change over the last refinement |\n|---|---|---|---|---|")
for k in ("t_max", "u_max", "volts", "p_tip", "p_anode_max"):
    out = []
    for j in (len(h) - 3, 0):  # three finest, then three coarsest
        f1, f2, f3 = vals[k][j:j + 3]
        ratio = (f1 - f2) / (f2 - f3) if f2 != f3 else np.nan
        r = np.sqrt(h[j] / h[j + 2])
        p = np.log(ratio) / np.log(r) if ratio > 0 else np.nan  # nan: not monotone, no order
        out.append((p, f3 + (f3 - f2) / (r**p - 1) if p == p and p > 0 else np.nan))
    print(f"| {k} | {out[0][0]:.2f} | {out[0][1]:.4g} | {out[1][1]:.4g} | {100 * (vals[k][-1] / vals[k][-2] - 1):+.1f} % |")
dist = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 4.0, 7.0, 9.5]) * 1e-3
print("\nOn-axis temperature (K) at distances below the tip (mm):\n| spacing (um) | " + " | ".join(f"{d * 1e3:g}" for d in dist) + " |\n|" + "---|" * (len(dist) + 1))
for i, f in enumerate(runs):
    d = np.load(f"results/arc/full/{f.stem}.npz")
    ix, iy = np.argmin(np.abs(d["x"])), np.argmin(np.abs(d["y"]))
    tip = json.loads(f.read_text())["scalars"]["config"]["tips"][0][2]
    print(f"| {h[i]:.0f} | " + " | ".join(f"{v:.0f}" for v in np.interp(tip - dist, d["z"], d["T"][ix, iy, :])) + " |")
