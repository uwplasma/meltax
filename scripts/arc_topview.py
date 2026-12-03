"""Synthetic top views of a multi-cathode run, split by height: python scripts/arc_topview.py RUN [RUN ...].

Reads results/arc/full/RUN.npz, integrates the net emission along z over the layer around the tips (from 1 mm below
them upward) and over the layer below it down to the anode, and writes results/arc/RUN_topview.png. For each layer
it prints the emission on the axis over the mean of the peaks in the four (or two) electrode sectors: 1 means merged.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import jax

jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
import numpy as np

from alloybot.properties import load

gas = load()
for run in sys.argv[1:]:
    d, cfg = np.load(f"results/arc/full/{run}.npz"), json.load(open(f"results/arc/{run}.json"))["scalars"]["config"]
    x, y, z, tips = d["x"], d["y"], d["z"], np.array(cfg["tips"])
    nec = np.asarray(gas(jax.numpy.asarray(d["T"], jax.numpy.float64))["nec"]) * (1 - d["solid"])
    dz, split = np.gradient(z), tips[0][2] - 1e-3
    X, Y = np.meshgrid(x, y, indexing="ij")
    owner = np.argmin([(X - t[0]) ** 2 + (Y - t[1]) ** 2 for t in tips], axis=0)
    layers = {"around the tips": z >= split, "mid-gap to anode": z < split, "whole height": z > -1}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.9), constrained_layout=True)
    for a, (name, sel) in zip(ax, layers.items()):
        img = np.sum(nec[:, :, sel] * dz[sel], axis=2)
        centre = img[np.argmin(np.abs(x)), np.argmin(np.abs(y))]
        peaks = [img[owner == k].max() for k in range(len(tips))]
        where = [np.hypot(X[owner == k].ravel()[img[owner == k].argmax()], Y[owner == k].ravel()[img[owner == k].argmax()]) * 1e3 for k in range(len(tips))]
        print(f"{run} | {name}: centre / mean sector peak = {centre / np.mean(peaks):.2f}; sector peaks at r = " + ", ".join(f"{w:.1f}" for w in where) + f" mm; peak {max(peaks):.3g} W m^-2 sr^-1")
        m = a.pcolormesh(x * 1e3, y * 1e3, img.T, cmap="gray", shading="nearest")
        a.plot(tips[:, 0] * 1e3, tips[:, 1] * 1e3, "c+", ms=8)
        a.set(xlabel="x (mm)", ylabel="y (mm)", aspect="equal", title=f"emission, {name}", xlim=(-10, 10), ylim=(-10, 10))
        fig.colorbar(m, ax=a, shrink=0.8)
    fig.savefig(f"results/arc/{run}_topview.png", dpi=150)
    plt.close(fig)
