"""Figures and movies of the documentation, drawn from solver output files.

    python docs/make_media.py series CASE.toml OUT.npz [table.key=value ...] [--every 0.25]
    python docs/make_media.py arc FREE_ARC_MAPS.npz
    python docs/make_media.py furnace FURNACE_MAPS.npz
    python docs/make_media.py pool FIELDS.npz [--radius 9.5e-3]
    python docs/make_media.py validation
    python docs/make_media.py movie SERIES.npz NAME [T|speed|c]

``arc`` and ``furnace`` take the ``maps.npz`` of a ``meltax`` run (the furnace from a time-accurate run, which carries
time-mean anode maps), ``pool`` a pool ``fields.npz`` or a ``series`` file (its last snapshot), and ``movie`` the snapshots written by ``series``. Output goes
to docs/_static/ as WebP (figures) and H.264 MP4 (movies); ``ffmpeg`` and ``cwebp`` must be on the path.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STATIC = Path(__file__).parent / "_static"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.dpi": 150, "image.cmap": "inferno"})


def save(fig, name, quality=82):
    """Write the figure as docs/_static/<name>.webp."""
    STATIC.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "f.png"
        fig.savefig(png, bbox_inches="tight", pad_inches=0.08)
        subprocess.run(["cwebp", "-quiet", "-q", str(quality), str(png), "-o", str(STATIC / f"{name}.webp")], check=True)
    plt.close(fig)
    print(STATIC / f"{name}.webp", (STATIC / f"{name}.webp").stat().st_size // 1024, "kB")


def bar(fig, im, ax, label):
    from mpl_toolkits.axes_grid1 import make_axes_locatable  # a bar exactly as tall as its axes
    fig.colorbar(im, cax=make_axes_locatable(ax).append_axes("right", size="4%", pad=0.08), label=label)


def smooth(ax, x, z, q, n=600, **kw):
    """Draw q(x, z), given at the centres of a graded grid, as an image resampled on a uniform grid."""
    from scipy.interpolate import RegularGridInterpolator
    xu, zu = np.linspace(x[0], x[-1], n), np.linspace(z[0], z[-1], round(n * (z[-1] - z[0]) / (x[-1] - x[0])))
    P = np.stack(np.meshgrid(xu, zu, indexing="ij"), -1)
    img = RegularGridInterpolator((x, z), np.ma.filled(q, np.nan))(P)
    return ax.imshow(img.T, origin="lower", extent=(x[0], x[-1], z[0], z[-1]), interpolation="bilinear", **kw)


def arc(path):
    """Temperature and flow of a free-burning arc in the plane y = 0."""
    d = np.load(path)
    x, z = 1e3 * d["x"], 1e3 * d["z"]
    T, u, solid = d["T_plane_y0"], d["u_plane_y0"], d["solid_plane_y0"]
    keep = np.abs(x) <= 8.2
    x, T, u, solid = x[keep], T[keep], u[:, keep], solid[keep]
    rod = solid > 0.5
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True, gridspec_kw=dict(wspace=0.32))
    im = smooth(ax[0], x, z, np.where(rod, np.nan, T) / 1e3, cmap="inferno", vmin=0.3)
    bar(fig, im, ax[0], "temperature (kK)")
    ax[0].contour(x, z, np.where(rod, 0, T).T, [10e3, 15e3], colors="w", linewidths=0.7)
    speed = np.hypot(u[0], u[2])
    im = smooth(ax[1], x, z, np.where(rod, np.nan, speed), cmap="viridis")
    bar(fig, im, ax[1], "speed (m/s)")
    from scipy.interpolate import RegularGridInterpolator  # streamplot wants a uniform grid; the arc grid is graded
    xu, zu = np.linspace(-8, 8, 161), np.linspace(z[0], z[-1], 121)
    P = np.stack(np.meshgrid(xu, zu, indexing="ij"), -1)
    inside = RegularGridInterpolator((x, z), rod.astype(float))(P).T > 0.05
    uu = [np.ma.masked_where(inside, RegularGridInterpolator((x, z), np.where(rod, 0, u[a]))(P).T) for a in (0, 2)]
    ax[1].streamplot(xu, zu, *uu, color="w", linewidth=0.5, density=1.1, arrowsize=0.6)
    for a, t in zip(ax, ("temperature, 10 and 15 kK contours", "flow speed and streamlines")):
        a.set(xlabel="x (mm)", title=t, aspect="equal", facecolor="0.55", xlim=(-8, 8), ylim=(0, z[-1]))
    ax[0].set_ylabel("height above anode (mm)")
    save(fig, "free_arc")


def furnace(path):
    """Four-electrode furnace: temperature on the diagonal plane and the time-mean anode heat flux."""
    d = np.load(path)
    x, z = 1e3 * d["x"], 1e3 * d["z"]
    s = np.sqrt(2) * x[: d["T_plane_diagonal"].shape[0]]
    T = np.ma.masked_where(d["solid_plane_diagonal"] > 0.5, d["T_plane_diagonal"])
    q = sum(d[f"anode_q_{k}_mean"] for k in ("electron", "conduction")) / 1e6
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=(1.25, 1), wspace=0.35))
    im = ax[0].pcolormesh(s, z, T.T / 1e3, vmin=0.3, shading="auto")
    bar(fig, im, ax[0], "temperature (kK)")
    ax[0].set(xlabel="distance along the diagonal (mm)", ylabel="height above button (mm)", aspect="equal",
              facecolor="0.55", title="temperature on the electrode diagonal", xlim=(-20, 20))
    im = ax[1].pcolormesh(x, x, q.T, cmap="magma", shading="auto")
    bar(fig, im, ax[1], "heat flux (MW/m²)")
    ax[1].add_patch(plt.Circle((0, 0), 9.5, fill=False, color="w", lw=0.8, ls="--"))
    ax[1].set(xlabel="x (mm)", ylabel="y (mm)", aspect="equal", xlim=(-12, 12), ylim=(-12, 12),
              title="time-mean heat flux into the anode")
    save(fig, "furnace")


def pool(path, R=9.5e-3):
    """Melt pool: vertical section with temperature, melt front and flow; top surface with the surface flow. `path` is
    a pool ``fields.npz`` or a file written by ``series``, whose last snapshot is drawn."""
    d = np.load(path)
    x, z = 1e3 * d["x"], 1e3 * d["z"]
    T, f, U = (d[k][-1] if "t" in d.files else d[k] for k in ("T", "f", "U"))
    X, Y = np.meshgrid(x, x, indexing="ij")
    out = np.hypot(X, Y) > 1e3 * R
    j, k = len(x) // 2, slice(1, None, max(1, len(x) // 14))
    kz = slice(None, None, max(1, len(z) // 12))
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw=dict(width_ratios=(1.35, 1), wspace=0.55))
    wall = np.repeat(out[:, j, None], len(z), 1)
    ze = np.concatenate([[0.0], z, [1.5 * z[-1] - 0.5 * z[-2]]])  # the image reaches the hearth and the top surface
    im = smooth(ax[0], x, ze, np.pad(np.where(wall, np.nan, T[:, j]), ((0, 0), (1, 1)), mode="edge"), vmin=300)
    bar(fig, im, ax[0], "temperature (K)")
    ax[0].contour(x, z, np.ma.masked_where(wall, f[:, j]).T, [0.5], colors="c", linewidths=1.2)
    live = (f[:, j] > 0.5) & (np.abs(x)[:, None] < 0.88e3 * R)  # arrows next to the wall would cross it
    live[:, z > z[-1] - 0.5] = False  # the thin surface layer moves several times faster: it is the right panel
    section = np.hypot(U[0, :, j], U[2, :, j])[live]
    ax[0].quiver(x[k], z[kz], *(np.where(live, U[a, :, j], np.nan)[k, kz].T for a in (0, 2)), color="w",
                 scale=9 * np.percentile(section, 99), width=0.004)
    ax[0].set(xlabel="x (mm)", ylabel="z (mm)", aspect="equal", facecolor="0.55", title="section y = 0 (cyan: melt front)",
              xlim=(-1e3 * R - 0.6, 1e3 * R + 0.6), ylim=(0, ze[-1]))
    us = np.hypot(U[0, ..., -1], U[1, ..., -1])
    im = smooth(ax[1], x, x, np.where(out, np.nan, 1e3 * us), cmap="viridis")
    bar(fig, im, ax[1], "surface speed (mm/s)")
    far = np.hypot(X, Y) > 0.85e3 * R  # arrows near the rim would cross it
    ax[1].quiver(x[k], x[k], *(np.where(far, np.nan, U[a, ..., -1])[k, k].T for a in (0, 1)), color="w",
                 scale=10 * np.percentile(us[~out], 99), width=0.005)
    ax[1].set(xlabel="x (mm)", ylabel="y (mm)", aspect="equal", facecolor="0.55", title="top surface: flow speed")
    save(fig, "pool")


# computed / reference for the 200 A, 10 mm argon arc (Hsu, Etemadi and Pfender 1983, computed values), default
# prescribed cathode current density; and the jet speed of the conducting thermionic cathode against Lowke et al. (1997)
# Hsu et al. (1983) case with the conducting cathode on the 100 um grid (docs/validation.md), then the 5 mm case
VALIDATION = [("peak temperature", 18.64 / 21.2), ("axis voltage", 11.7 / 13.3), ("peak jet speed", 285.0 / 294.0),
              ("pressure under cathode tip", 771.6 / 842.0), ("jet speed, 5 mm gap\n(Lowke et al. 1997)", 357.5 / 440)]


def validation():
    names, r = zip(*VALIDATION)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    y = np.arange(len(r))[::-1]
    ax.barh(y, np.array(r) - 1, left=1, color=["#3b75af" if abs(v - 1) <= 0.1 else "#c44e52" for v in r], height=0.55)
    ax.axvspan(0.9, 1.1, color="0.9", zorder=0)
    ax.axvline(1, color="k", lw=0.8)
    for yi, v in zip(y, r):
        ax.text(v + (0.015 if v > 1 else -0.015), yi, f"{100 * (v - 1):+.0f} %", va="center", ha="left" if v > 1 else "right", fontsize=9)
    ax.set(yticks=y, yticklabels=names, xlim=(0.35, 1.25), xlabel="computed / published reference")
    ax.set_title("200 A argon arc against published computations (shaded: within 10 %)", loc="left")
    save(fig, "validation")


def series(case, out, overrides=(), every=0.25):
    """Run a pool case from the TOML file and keep snapshots of T, f, U and c every `every` seconds."""
    import jax

    from meltax import config
    jax.config.update("jax_enable_x64", True)
    c = config.load(case, overrides)
    p, run = c.system, c.run
    if run.get("t_mix", 0) > 0 and p.alloy:  # as cli.run_pool: the tracer would overwrite the composition
        raise ValueError("run.t_mix needs a pool without alloy")
    s = p.init(run.get("T0", 300.0))
    snaps, t_end = [], run.get("t_end", 20.0)
    while float(s["t"]) < t_end - 1e-9:
        s = p.run(s, every, chunk=50)
        T, f = p.thermo(s["h"], s["c"])
        snaps.append([np.asarray(a, np.float32) for a in (T, f, s["U"], s["c"])] + [float(s["t"])])
        print(f"t = {float(s['t']):.2f} s, melt {p.diagnose(s)['melt_fraction']:.2f}", flush=True)
    if run.get("t_mix", 0) > 0:  # tracer in the lower half of the liquid, as cli.run_pool; keep only the mixing
        f, Z = np.asarray(p.thermo(s["h"])[1]), p.g["Z"]
        s["c"] = jax.numpy.asarray(((Z < np.median(Z[f > 0.99])) & (f > 0.99)) * 1.0)
        snaps, t_end = [], t_end + run["t_mix"]
        while float(s["t"]) < t_end - 1e-9:
            s = p.run(s, every, chunk=50)
            T, f = p.thermo(s["h"], s["c"])
            snaps.append([np.asarray(a, np.float32) for a in (T, f, s["U"], s["c"])] + [float(s["t"])])
    T, f, U, cc, t = (np.stack(a) for a in zip(*snaps))
    np.savez_compressed(out, T=T, f=f, U=U, c=cc, t=t, x=p.g["x"], z=p.g["z"], metal=np.asarray(p.metal, bool))


def movie(path, name, quantity="T", fps=10):
    """Top surface and centre section of a pool series, coloured by `quantity`: "T" (temperature), "speed" (flow
    speed) or "c" (tracer), with the melt front and the liquid velocity."""
    d = np.load(path)
    x, z, m = 1e3 * d["x"], 1e3 * d["z"], d["metal"]
    j, k = len(x) // 2, slice(None, None, max(1, len(x) // 12))
    q = dict(T=d["T"], speed=1e3 * np.sqrt((d["U"] ** 2).sum(1)), c=d["c"])[quantity]
    style = dict(T=("inferno", 300, 3300, "temperature (K)"), speed=("viridis", 0, np.percentile(q[:, m], 99.5), "flow speed (mm/s)"),
                 c=("viridis", 0, 1, "tracer mass fraction"))[quantity]
    reach = max(1.0, 7.5 * float(np.percentile(np.sqrt((d["U"] ** 2).sum(1))[:, m], 99.5)))  # m/s per axis width: the fastest arrows span about an eighth of it
    with tempfile.TemporaryDirectory() as tmp:
        for i, t in enumerate(d["t"]):
            fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.4), gridspec_kw=dict(width_ratios=(1, 1.25), wspace=0.3))
            kw = dict(shading="auto", cmap=style[0], vmin=style[1], vmax=style[2])
            im = ax[0].pcolormesh(x, x, np.ma.masked_where(~m[..., -1], q[i][..., -1]).T, **kw)
            ax[1].pcolormesh(x, z, np.ma.masked_where(~m[:, j], q[i][:, j]).T, **kw)
            live = d["f"][i] > 0.5
            ax[0].quiver(x[k], x[k], *(np.where(live[..., -1], d["U"][i][a, ..., -1], np.nan)[k, k].T for a in (0, 1)), color="w", scale=reach, width=0.006)
            ax[1].quiver(x[k], z, *(np.where(live[:, j], d["U"][i][a, :, j], np.nan)[k].T for a in (0, 2)), color="w", scale=reach, width=0.005)
            for a, f in ((ax[0], d["f"][i][..., -1]), (ax[1], d["f"][i][:, j])):
                if f.max() > 0.5:
                    a.contour(x, x if a is ax[0] else z, f.T, [0.5], colors="c", linewidths=1)
            ax[0].set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)", facecolor="0.55", title="top surface")
            ax[1].set(aspect="equal", xlabel="x (mm)", ylabel="z (mm)", facecolor="0.55", title="section y = 0")
            fig.colorbar(im, ax=ax, label=style[3], shrink=0.85, pad=0.02)
            fig.suptitle(f"t = {t:4.1f} s", x=0.08, ha="left")
            fig.savefig(f"{tmp}/{i:04d}.png", dpi=90)
            plt.close(fig)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", f"{tmp}/%04d.png", "-vf",
                        "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30",
                        "-preset", "veryslow", "-movflags", "+faststart", str(STATIC / f"{name}.mp4")], check=True)
    print(STATIC / f"{name}.mp4", (STATIC / f"{name}.mp4").stat().st_size // 1024, "kB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("arc", "furnace", "pool", "validation", "series", "movie"))
    ap.add_argument("files", nargs="*")
    ap.add_argument("--radius", type=float, default=9.5e-3)
    ap.add_argument("--every", type=float, default=0.25)
    a = ap.parse_args()
    if a.what == "series":
        series(a.files[0], a.files[1], a.files[2:], a.every)
    elif a.what == "movie":
        movie(*a.files)
    elif a.what == "pool":
        pool(a.files[0], a.radius)
    elif a.what == "validation":
        validation()
    else:
        globals()[a.what](a.files[0])
