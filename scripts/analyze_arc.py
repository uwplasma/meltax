"""Derived measures of the two-cathode and four-cathode runs in results/arc (run from the repository root).

For each run: where each electrode's anode current lands (centroid of the anode current density in the electrode's
sector) against where its rod axis meets the anode, the peak anode pressure, and how distinct the arcs are in the
synthetic top view (emission at the centre over the mean of the per-electrode peaks; 1 means merged).
"""
import json, sys
from pathlib import Path

import numpy as np

for f in sorted(Path("results/arc").glob("*.json")):
    cfg = json.loads(f.read_text())["scalars"]["config"]
    tips, axes = np.array(cfg["tips"]), np.array(cfg["axes"])
    if len(tips) < 2:
        continue
    d = np.load(f.with_suffix(".npz"))
    X, Y = np.meshgrid(d["x"], d["y"], indexing="ij")
    area = np.outer(np.gradient(d["x"]), np.gradient(d["y"]))
    jz, em = d["anode_jz"], d["emission_top_view"]
    owner = np.argmin([(X - t[0]) ** 2 + (Y - t[1]) ** 2 for t in tips], axis=0)  # nearest tip in plan view
    rows, peaks = [], []
    for k, (tip, axis) in enumerate(zip(tips, axes)):
        root = tip - axis * tip[2] / axis[2]
        w = jz * area * (owner == k)
        c = np.array([np.sum(w * X), np.sum(w * Y)]) / np.sum(w)
        peaks.append(em[owner == k].max())
        rows.append(f"sector of electrode {k}: {np.sum(w):6.1f} A reaches the anode, centred at ({c[0] * 1e3:+.2f}, {c[1] * 1e3:+.2f}) mm, rod axis meets the anode at ({root[0] * 1e3:+.2f}, {root[1] * 1e3:+.2f}) mm, "
                    f"shift toward the centre {(np.hypot(*root[:2]) - np.hypot(*c)) * 1e3:+.2f} mm")
    centre = em[np.argmin(np.abs(d["x"])), np.argmin(np.abs(d["y"]))]
    r = np.hypot(X, Y)
    print(f"## {f.stem}\n" + "\n".join(rows))
    print(f"peak anode pressure {d['anode_pressure'].max():.0f} Pa at the centre {d['anode_pressure'][np.argmin(np.abs(d['x'])), np.argmin(np.abs(d['y']))]:.0f} Pa; "
          f"anode current inside r < 2 mm: {np.sum(jz * area * (r < 2e-3)):.0f} A; emission centre / mean arc peak = {centre / np.mean(peaks):.2f}; "
          f"T on the z axis at mid-gap: {d['T_plane_y0'][np.argmin(np.abs(d['x'])), np.argmin(np.abs(d['z'] - tips[0][2] / 2))]:.0f} K\n")
