"""Figures of the arc runs: python scripts/plot_arc.py RUN [RUN ...] writes results/arc/RUN.png (run from the repository root).

Left: temperature in the vertical plane through the first electrode and the z axis, with isotherms every 2 kK.
Middle: synthetic top view (net emission integrated along z). Right: anode heat flux with the current density contours.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

for run in sys.argv[1:]:
    d = np.load(f"results/arc/{run}.npz")
    x, y, z = d["x"] * 1e3, d["y"] * 1e3, d["z"] * 1e3
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    diag = abs(json.loads(open(f"results/arc/{run}.json").read())["scalars"]["config"]["tips"][0][1]) > 1e-6  # electrodes on the diagonal
    sl = d["T_plane_diagonal" if diag else "T_plane_y0"] / 1e3  # the cathodes show as the 3 kK regions
    s = x * np.sqrt(2) if diag else x
    m = ax[0].pcolormesh(s, z, sl.T, cmap="inferno", vmin=1, vmax=sl.max(), shading="nearest")
    ax[0].contour(s, z, sl.T, levels=np.arange(9, 25, 2), colors="w", linewidths=0.6)
    ax[0].set(xlabel="distance along the diagonal (mm)" if diag else "x (mm)", ylabel="z (mm)", aspect="equal", title="T (kK), isotherms 9, 11, ... kK")
    fig.colorbar(m, ax=ax[0], shrink=0.8)
    m = ax[1].pcolormesh(x, y, d["emission_top_view"].T, cmap="gray", shading="nearest")
    ax[1].set(xlabel="x (mm)", ylabel="y (mm)", aspect="equal", title="top view: emission (W m$^{-2}$ sr$^{-1}$)")
    fig.colorbar(m, ax=ax[1], shrink=0.8)
    q = (d["anode_q_electron"] + d["anode_q_conduction"] + d["anode_q_radiation"]) * 1e-6
    m = ax[2].pcolormesh(x, y, q.T, cmap="magma", shading="nearest")
    ax[2].contour(x, y, d["anode_jz"].T * 1e-6, levels=np.linspace(0.5, d["anode_jz"].max() * 1e-6, 5), colors="c", linewidths=0.6)
    ax[2].set(xlabel="x (mm)", ylabel="y (mm)", aspect="equal", title="anode heat flux (W mm$^{-2}$), $j_z$ contours")
    fig.colorbar(m, ax=ax[2], shrink=0.8)
    fig.savefig(f"results/arc/{run}.png", dpi=150)
    plt.close(fig)
