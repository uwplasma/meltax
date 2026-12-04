"""README film of the AlloyBot twin: geometry, arcs, gas, anode loads, sheath estimate, melt, stepped currents, freezing.

    python scripts/make_movie.py --arc ARC.npz --arc-stir ARC_STIR.npz --pool POOL.npz --pool-stir POOL_STIR.npz \
        [--preliminary arc,pool] [--frames DIR] [--workers 3] [--out docs/media] [--only SEGMENT] [--every N]

Inputs are written by scripts/run_movie_case.py (arc: T and u snapshots of the relaxation plus the steady fields and anode
maps; pool: snapshots of the button). --preliminary lists the inputs that still wait for a pending model fix: their panels
carry "preliminary". Writes alloybot_twin_1080p.mp4 (< 8 MB), alloybot_twin_720p.mp4 (< 4 MB) and alloybot_twin_poster.png.
Needs pyvista (off-screen VTK), matplotlib, scipy and an ffmpeg with libx264 (or the imageio-ffmpeg binary).
"""
import argparse
import json
import os
import shutil
import subprocess
import textwrap
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

W, H, FPS = 1920, 1080, 30
BG, FG, DIM = "#16181d", "#f2f2f2", "#9aa0a8"
KB, QE, ME, HP, EPS0 = 1.380649e-23, 1.602176634e-19, 9.1093837015e-31, 6.62607015e-34, 8.8541878128e-12
TAG = {"sim": ("simulated", "#2e7d32"), "pre": ("simulated, preliminary", "#b26a00"), "est": ("estimate / schematic, not simulated", "#1565c0"),
       "geo": ("assumed geometry", "#5d4037"), "nc": ("simulated, preliminary, not converged", "#c62828"),
       "prov": ("simulated, provisional", "#c62828")}
A = None  # parsed arguments, set in each process

# ------------------------------------------------------------------ film outline: (key, seconds)
SEGMENTS = [("title", 4), ("geometry", 7), ("arc3d", 10), ("cut", 6), ("unsteady", 14), ("anode", 7), ("variants", 8), ("gas", 5),
            ("sheath", 6), ("melt", 8), ("flow", 5), ("tracer", 6), ("forces", 5), ("stepped_arc", 8), ("stepped", 7), ("freeze", 6),
            ("cooling", 7), ("closing", 7)]


def tag(kind, path=None):
    """'sim' or 'pre' for a simulated field, depending on whether its input is listed as preliminary; for an arc file,
    'prov' when it is a time-accurate record (the unsteady cycle awaits an independent check), 'nc' when its steady march
    stopped at its step cap."""
    if kind == "arc":
        d = arc(path or A.arc)
        if bool(d.get("time_accurate", False)):
            return "prov"
        if "converged" in d and not bool(d["converged"]):
            return "nc"
    return "pre" if kind in A.preliminary else "sim"


# ------------------------------------------------------------------ data
@lru_cache(None)
def arc(path):
    d = dict(np.load(path, allow_pickle=False))
    d["mm"] = [d[k] * 1e3 for k in ("x", "y", "z")]
    d["mon"] = json.loads(str(d["monitors"])) if "monitors" in d else []
    d["scal"] = json.loads(str(d["scalars"])) if "scalars" in d else {}
    if "T_hist" not in d:
        d["T_hist"] = d["T"][None]
    return d


@lru_cache(None)
def pool(path):
    d = dict(np.load(path, allow_pickle=False))
    x = d["x"] * 1e3
    dx = x[1] - x[0]
    d["xe"] = np.concatenate([x - dx / 2, [x[-1] + dx / 2]])
    d["ze"] = np.concatenate([[0.0], np.cumsum(d["dz"])]) * 1e3 - d["H"] * 1e3  # top face at z = 0, the arc anode plane
    d["zc"] = 0.5 * (d["ze"][1:] + d["ze"][:-1])
    d["xc"] = x
    return d


def saha(T, p=101325.0):
    """Ionisation degree n_i / (n_i + n_a), n_e and n_a of argon in LTE (Ar, Ar+, e-; ground-term partition functions)."""
    kT = KB * np.asarray(T, float)
    ratio = 2.0 * (4.0 + 2.0 * np.exp(-0.178 * QE / kT)) * (2 * np.pi * ME * kT / HP**2) ** 1.5 * np.exp(-15.7596 * QE / kT)
    n = p / kT
    ne = -ratio + np.sqrt(ratio**2 + ratio * n)
    na = n - 2 * ne
    return ne / (ne + na), ne, na


# ------------------------------------------------------------------ figure helpers
def figure(title, caption, number):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
                         "axes.edgecolor": DIM, "font.size": 18})
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    fig.text(0.018, 0.945, title, fontsize=34, weight="bold", color=FG, va="center")
    if number:
        fig.text(0.982, 0.945, number, fontsize=20, color=DIM, ha="right", va="center")
    if caption:
        fig.text(0.018, 0.055, "\n".join(textwrap.wrap(caption, 104)), fontsize=22, color=FG, va="center", linespacing=1.35)
    return fig


def tagbox(fig, x, y, kind, size=15, ha="left"):
    text, colour = TAG[kind]
    if kind == "prov" and A is not None and A.prov_note:
        text = f"{text}; {A.prov_note}"
    fig.text(x, y, text, fontsize=size, color="white", ha=ha, va="center", bbox=dict(boxstyle="round,pad=0.3", fc=colour, ec="none"))


def image(fig, img, rect):
    ax = fig.add_axes(rect)
    ax.imshow(img, interpolation="antialiased")
    ax.set_axis_off()
    return ax


def colourbar(fig, rect, cmap, lo, hi, label, log=False, ticks=None):
    import matplotlib as mpl
    norm = mpl.colors.LogNorm(lo, hi) if log else mpl.colors.Normalize(lo, hi)
    cax = fig.add_axes(rect)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax, orientation="vertical" if rect[3] > rect[2] else "horizontal")
    cb.set_label(label, fontsize=19, color=FG)
    cb.ax.tick_params(labelsize=16, colors=FG)
    if ticks is not None:
        cb.set_ticks(ticks)
    cb.outline.set_edgecolor(DIM)
    return cb


def save(fig, path):
    fig.savefig(path, dpi=100, facecolor=BG)
    import matplotlib.pyplot as plt
    plt.close(fig)


def cmap(name, lo=0.0, hi=1.0):
    """Perceptually uniform map, optionally without its darkest part (so cold values stay visible on the dark background)."""
    import matplotlib as mpl
    base = mpl.colormaps[name]
    return mpl.colors.ListedColormap(base(np.linspace(lo, hi, 256)), name=f"{name}_{lo}")


GAS_DT = 1.5e-5  # s of gas flow per film frame
T_GAS = (1000.0, 17000.0)  # K, gas temperature range of every arc panel
T_METAL = (300.0, 3600.0)  # K, metal
TCM = lambda: cmap("inferno", 0.3, 1.0)  # noqa: E731
MCM = lambda: cmap("magma", 0.16, 1.0)  # noqa: E731


def smooth(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


# ------------------------------------------------------------------ 3-D helpers (PyVista)
def plotter(size):
    import pyvista as pv
    p = pv.Plotter(off_screen=True, window_size=size, lighting="three lights")
    p.set_background(BG)
    p.enable_anti_aliasing("ssaa")
    return p


def camera(p, azimuth, elevation, distance, focus=(0.0, 0.0, 3.0), zoom=1.0):
    a, e = np.deg2rad(azimuth), np.deg2rad(elevation)
    pos = np.array(focus) + distance * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    p.camera_position = [tuple(pos), focus, (0, 0, 1)]
    p.camera.view_angle = 30.0 / zoom


def project(p, pts):
    """Display coordinates (pixels from the top left of the rendered image) of world points."""
    import vtk
    out, h = [], p.window_size[1]
    for q in np.atleast_2d(pts):
        c = vtk.vtkCoordinate()
        c.SetCoordinateSystemToWorld()
        c.SetValue(*map(float, q))
        x, y = c.GetComputedDoubleDisplayValue(p.renderer)
        out.append((x, h - y))
    return np.array(out)


def rods(d, length=22.0):
    """Tungsten rods (3.2 mm, 60 degree cone) in mm, from the arc file's tips and axes."""
    import pyvista as pv
    out = []
    r, half = float(d.get("rod_radius", 1.6e-3)) * 1e3, np.deg2rad(float(d.get("cone_half_angle", 30.0)))
    for tip, ax in zip(np.asarray(d["tips"]) * 1e3, np.asarray(d["axes"])):
        ax = ax / np.linalg.norm(ax)
        hc = r / np.tan(half)
        out.append(pv.Cone(center=tip + ax * hc / 2, direction=-ax, height=hc, radius=r, resolution=60))
        out.append(pv.Cylinder(center=tip + ax * (hc + length / 2), direction=ax, radius=r, height=length, resolution=60))
    return out


def anode_disk(radius=17.5):
    import pyvista as pv
    return pv.Disc(center=(0, 0, 0), inner=0.0, outer=radius, normal=(0, 0, 1), r_res=1, c_res=120)


def arc_grid(d, T=None):
    import pyvista as pv
    x, y, z = d["mm"]
    g = pv.RectilinearGrid(x, y, z)
    g.point_data["T"] = np.asarray(d["T"] if T is None else T, float).ravel(order="F")
    for k, scale in (("u", 1.0), ("J", 1e-6), ("B", 1e3)):
        if k in d:
            v = np.asarray(d[k], float) * scale
            g.point_data[k] = np.stack([v[i].ravel(order="F") for i in range(3)], 1)
    return g


def add_rods(p, d):
    for m in rods(d):
        p.add_mesh(m, color="#a9adb3", specular=0.6, smooth_shading=True)


@lru_cache(None)
def lines(path, field):
    """Stream lines of the steady arc: 'J' current, 'u' gas velocity, 'B' magnetic field; mm and SI magnitudes."""
    import pyvista as pv
    d = arc(path)
    g = arc_grid(d)
    tips = np.asarray(d["tips"]) * 1e3
    seeds = []
    rng = np.random.default_rng(1)
    for tip, ax in zip(tips, np.asarray(d["axes"])):
        if field == "J":  # circles 1 mm below each tip, both directions
            for r in (0.3, 0.7):
                for a in np.linspace(0, 2 * np.pi, 10, endpoint=False):
                    seeds.append(tip + np.array([r * np.cos(a), r * np.sin(a), -0.6]))
        elif field == "u":  # just below each tip, then the outer gas
            for r in (0.3, 0.8):
                for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                    seeds.append(tip + np.array([r * np.cos(a), r * np.sin(a), -0.4]))
        else:  # rings around each column at three heights
            foot = tip - ax * tip[2] / ax[2]
            for f in (0.25, 0.55, 0.85):
                c = foot + f * (tip - foot)
                for r in (1.2, 2.2):
                    for a in np.linspace(0, 2 * np.pi, 3, endpoint=False):
                        seeds.append(c + np.array([r * np.cos(a), r * np.sin(a), 0.0]))
    if field == "u":
        for _ in range(60):
            a, r, z = rng.uniform(0, 2 * np.pi), rng.uniform(11, 16), rng.uniform(1, 14)
            seeds.append([r * np.cos(a), r * np.sin(a), z])
    src = pv.PolyData(np.array(seeds))
    direction = "both" if field != "u" else "forward"
    sl = g.streamlines_from_source(src, vectors=field, integration_direction=direction, max_length=60.0 if field != "B" else 30.0,
                                   initial_step_length=0.5, step_unit="cl", max_steps=2000, terminal_speed=1e-6)
    if sl.n_points:
        sl.point_data["mag"] = np.linalg.norm(sl.point_data[field], axis=1)
    return sl


# ------------------------------------------------------------------ segments
def seg_title(i, n, out):
    fig = figure("", "", "")
    a = smooth(i / 15)
    fig.text(0.5, 0.60, "AlloyBot furnace model", fontsize=64, weight="bold", ha="center", color=FG, alpha=a)
    fig.text(0.5, 0.50, "Four argon arcs melting a Ti-6Al-4V button on a water-cooled copper hearth", fontsize=30, ha="center", color=FG, alpha=a)
    fig.text(0.5, 0.40, "3-D LTE magnetohydrodynamic arc model  +  3-D melt-pool model with Marangoni, Lorentz, buoyancy and gas shear",
             fontsize=22, ha="center", color=DIM, alpha=a)
    fig.text(0.5, 0.28, "Every panel is tagged:", fontsize=20, ha="center", color=DIM, alpha=a)
    for x, k in zip((0.03, 0.11, 0.27, 0.63), ("sim", "pre", "prov", "est")):
        tagbox(fig, x, 0.22, k, size=18)
    save(fig, out)


def seg_geometry(i, n, out):
    import pyvista as pv
    d = arc(A.arc)
    s = i / max(n - 1, 1)
    p = plotter((1500, 860))
    add_rods(p, d)
    drop = json.loads(Path(A.drop).read_text()) if A.drop and Path(A.drop).exists() else None
    if drop:  # the static sessile-drop shape, as on the web page (alloybot/web.html): apex at the arc anode plane z = 0
        r, z = np.asarray(drop["r"]), np.asarray(drop["z"]) - drop["height"]
        th = np.linspace(0, 2 * np.pi, 121)
        g = pv.StructuredGrid(r[:, None] * np.cos(th), r[:, None] * np.sin(th), np.repeat(z[:, None], len(th), 1))
        p.add_mesh(g, color="#8d96a3", specular=0.5, smooth_shading=True)
        base, RH = -drop["height"], 1.5 * drop["max_radius"]
    else:
        p.add_mesh(pv.Cylinder(center=(0, 0, -6), direction=(0, 0, 1), radius=9.5, height=12, resolution=120), color="#8d96a3", specular=0.5, smooth_shading=True)
        base, RH = -12.0, 18.0
    hearth = pv.Cylinder(center=(0, 0, base - 3), direction=(0, 0, 1), radius=RH, height=6, resolution=120)  # web scene: 1.5 x drop radius, 6 mm
    p.add_mesh(hearth, color="#b87333", specular=0.4, smooth_shading=True)
    ring = pv.Circle(radius=6.0, resolution=120).translate((0, 0, 5.0), inplace=False)
    p.add_mesh(ring.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False), color="#4fc3f7", line_width=3)
    tips = np.asarray(d["tips"]) * 1e3
    axes = np.asarray(d["axes"])
    t0 = tips[0]
    p.add_mesh(pv.Line(t0, (t0[0], t0[1], 0.0)), color="#ffd54f", line_width=4)
    p.add_mesh(pv.Line(t0, t0 + np.array([0, 0, 12.0])), color="#ffd54f", line_width=3)
    p.add_mesh(pv.Line(t0, t0 + axes[0] * 12.0), color="#ffd54f", line_width=3)
    camera(p, -70 + 80 * smooth(s), 24 + 6 * np.sin(np.pi * s), 125, focus=(0, 0, 0))
    p.render()
    pts = project(p, [t0 + np.array([0, 0, -2.5]), t0 + 0.5 * (np.array([0, 0, 12.0]) + axes[0] * 12.0) + np.array([0, 0, 2]),
                      np.array([6 * np.cos(np.deg2rad(225)), 6 * np.sin(np.deg2rad(225)), 5.0]), tips[1] + axes[1] * 18,
                      np.array([9.5, 0, -6]), np.array([12, -12, base - 1])])
    img = p.screenshot(return_img=True)
    p.close()
    fig = figure("Geometry of the twin", "Dimensions marked 'assumed' are not published for AlloyBot and were estimated from photographs. "
                 "The drop shape is drawn here; the 3-D melt-pool model uses a 9.5 mm x 12 mm cylinder of the same volume.", "1/8")
    ax = image(fig, img, [0.02, 0.13, 1500 / W, 860 / H])
    labels = ["gap 5 mm (assumed)", "tilt 35 deg from vertical (assumed)", "tips on a 6 mm radius ring (assumed)",
              "tungsten rod 3.2 mm, 60 deg tip\n4 x 115 A, tip negative", "Ti-6Al-4V button 3.4 cm3\n(sessile drop, 150 deg contact)", "water-cooled copper hearth"]
    spots = [(1230, 560), (1230, 300), (250, 420), (1230, 110), (1230, 720), (300, 820)]
    for (x, y), lab, (tx, ty) in zip(pts, labels, spots):
        ax.annotate(lab, xy=(x, y), xytext=(tx, ty), fontsize=19, color=FG, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color="#ffd54f", lw=1.5), bbox=dict(boxstyle="round,pad=0.25", fc="#00000088", ec="none"))
    fig.text(0.81, 0.78, "Inputs", fontsize=26, weight="bold")
    fig.text(0.81, 0.74, "argon, 1 atm (assumed)\nLTE: one fluid,\nequilibrium composition\n\ncathode: current density\nof Hsu et al. (1983)\non the tip plane\n\n"
             "anode in the arc model:\nflat plane at 1000 K", fontsize=19, va="top", linespacing=1.3)
    tagbox(fig, 0.81, 0.85, "geo")
    save(fig, out)


# ---- emission, photographs and volumes of the arc
@lru_cache(None)
def nec_table(gas):
    d = np.load(Path(__file__).resolve().parent.parent / "alloybot" / "data" / f"{gas}.npz")
    return np.asarray(d["T"], float), np.log(np.maximum(np.asarray(d["nec"], float), 1e-30))


def nec(T, gas):
    """Net emission coefficient (W m^-3 sr^-1) of the arc model's property table at T."""
    Tt, ln = nec_table(gas)
    return np.exp(np.interp(np.asarray(T, float), Tt, ln))


def gas_of(d):
    return str(d["gas"]) if "gas" in d else "argon_lte_1atm_menart"


def photo(d, T):
    """What a camera above the furnace records, optically thin: net emission integrated along z (W m^-2 sr^-1)."""
    return (nec(T, gas_of(d)) * (1 - d["solid"]) * np.gradient(d["z"])[None, None, :]).sum(2)


@lru_cache(None)
def mean_photo(path, lo=0, hi=None):
    d = arc(path)
    return np.mean([photo(d, np.asarray(T, float)) for T in d["T_hist"][lo:hi]], axis=0)


E_LOG = (5.5, 9.5)  # log10 of the net emission (W m^-3 sr^-1) mapped by the volume rendering


@lru_cache(None)
def volume_points(path, h=0.2):
    d = arc(path)
    z = d["mm"][2]
    xs, zs = np.arange(-12.0, 12.0 + 1e-9, h), np.arange(max(z[0], 0.1), min(z[-1], 13.0), h)
    return xs, zs, np.stack(np.meshgrid(xs, xs, zs, indexing="ij"), -1)


def emission_volume(path, T, h=0.2):
    import pyvista as pv
    from scipy.interpolate import RegularGridInterpolator
    d = arc(path)
    xs, zs, P = volume_points(path, h)
    Ti = RegularGridInterpolator(tuple(d["mm"]), np.asarray(T, float), bounds_error=False, fill_value=1000.0)(P)
    g = pv.ImageData(dimensions=(len(xs), len(xs), len(zs)), spacing=(h, h, h), origin=(xs[0], xs[0], zs[0]))
    g.point_data["e"] = np.log10(np.maximum(nec(Ti, gas_of(d)), 1.0)).ravel(order="F")
    return g


def arc_volume(path, T, size, azimuth, elevation=34.0, distance=78.0, current=False, tracers=None):
    """Rods, the anode plane and the arc glow (volume rendering of the net emission: colour and opacity rise with it);
    optional current lines (blue) and gas tracers (white)."""
    import pyvista as pv
    d = arc(path)
    p = plotter(size)
    add_rods(p, d)
    p.add_mesh(anode_disk(), color="#4a4d55", specular=0.1)
    op = np.array([0.0, 0.0, 0.01, 0.05, 0.2, 0.6])
    p.add_volume(emission_volume(path, T), scalars="e", cmap=cmap("inferno", 0.25), clim=E_LOG, opacity=op, blending="composite",
                 show_scalar_bar=False, shade=False)
    if current:
        sl = lines(path, "J")
        if sl.n_points:
            p.add_mesh(sl.tube(radius=0.05, n_sides=6), color="#4fc3f7", smooth_shading=True)
    if tracers is not None and len(tracers):
        p.add_mesh(pv.PolyData(tracers), color="#f5f5f5", point_size=4, render_points_as_spheres=True)
    camera(p, azimuth, elevation, distance, focus=(0, 0, 3.0))
    img = p.screenshot(return_img=True)
    p.close()
    return img


def e_labels(d):
    """Electrode names as in the AlloyBot paper and on the web page: E1 top left, then clockwise (seen from above)."""
    names = {}
    for k, t in enumerate(np.asarray(d["tips"])):
        az = np.degrees(np.arctan2(t[1], t[0])) % 360
        names[k] = {135: "E1", 45: "E2", 315: "E3", 225: "E4"}[int(round(az / 45.0)) * 45 % 360]
    return names


def draw_photo(ax, d, P, currents=None, title="", vmax=None):
    """Top-view photograph convention of the AlloyBot paper: four arcs seen from above, x to the right, y up."""
    import matplotlib as mpl
    x, y = d["mm"][0], d["mm"][1]
    vmax = vmax or float(P.max())
    ax.pcolormesh(x, y, np.maximum(P, vmax * 1e-3).T, cmap=cmap("inferno"), norm=mpl.colors.LogNorm(vmax * 1e-3, vmax), shading="auto", rasterized=True)
    names = e_labels(d)
    for k, t in enumerate(np.asarray(d["tips"]) * 1e3):
        lab = names[k] + (f"  {currents[k]:.0f} A" if currents is not None else "")
        ax.text(t[0] * 1.7, t[1] * 1.7, lab, color="#4fc3f7", fontsize=15, ha="center", va="center", weight="bold")
        ax.plot(t[0], t[1], "+", color="#4fc3f7", ms=10, mew=1.5)
    ax.set(xlim=(-13, 13), ylim=(-13, 13), aspect="equal")
    ax.set_title(title, fontsize=17, color=FG)
    ax.set_xlabel("x (mm)", fontsize=14)
    ax.tick_params(labelsize=12)


def trace(ax, d, t_now, rotate=None):
    """Axis voltage and peak temperature of the record against time, with a cursor at t_now (ms)."""
    mons = d["mon"]
    t = np.array([m["time"] for m in mons]) * 1e3
    ax.plot(t, [m["volts"] for m in mons], color="#4fc3f7", lw=1.5, label="axis voltage (V)")
    ax.plot(t, [m["t_max"] / 1e3 for m in mons], color="#ffb74d", lw=1.2, label="peak temperature (kK)")
    ax.axvline(t_now, color=FG, lw=1.2)
    if rotate is not None:
        ax.axvline(rotate, color="#ef5350", lw=1.2, ls="--")
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("arc time (ms)", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=12, frameon=False, loc="upper right", ncol=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def record_frame(d, i, n):
    """Index of the snapshot for film frame i of n, the slow-down factor and the arc time (ms) of that snapshot."""
    N = len(d["T_hist"])
    k = int(round((N - 1) * i / max(n - 1, 1)))
    th = d["t_hist"] if "t_hist" in d else np.zeros(N)
    dt_film = (th[-1] - th[0]) / max(n - 1, 1) if N > 1 else 1.0
    return k, (1.0 / FPS) / max(dt_film, 1e-30), float(th[k] * 1e3)


def seg_arc3d(i, n, out):
    d = arc(A.arc)
    s = i / max(n - 1, 1)
    tracers = gas_particles(A.arc, n)[0][i] if s > 0.5 else None
    img = arc_volume(A.arc, d["T"], (1500, 860), azimuth=-70 + 140 * smooth(s), elevation=30 + 10 * np.sin(np.pi * s), current=True, tracers=tracers)
    fig = figure("The four arcs at one instant", "Glow: volume rendering of the net emission of the plasma (colour and opacity rise with "
                 "it). Blue: current lines from the anode to the tips. " + ("White: gas carried by the flow. " if s > 0.5 else "") +
                 f"Last instant of the time-accurate record, {sum(np.asarray(d['currents'])):.0f} A in all.", "2/8")
    image(fig, img, [0.01, 0.13, 1500 / W, 860 / H])
    colourbar(fig, [0.83, 0.25, 0.013, 0.5], cmap("inferno", 0.25), 10 ** E_LOG[0], 10 ** E_LOG[1], "net emission (W/m3/sr)", log=True)
    tagbox(fig, 0.985, 0.895, tag("arc"), ha="right")
    save(fig, out)


def seg_unsteady(i, n, out):
    d = arc(A.arc)
    k, slow, t_ms = record_frame(d, i, n)
    T = np.asarray(d["T_hist"][k], float)
    img = arc_volume(A.arc, T, (1060, 700), azimuth=-50 + 20 * i / n, elevation=40, distance=98)
    fig = figure("The arcs do not settle: a relaxation cycle", f"Slow motion: 1 s of film = {1e3 / slow:.2f} ms of arc time ({slow:,.0f} times slower). "
                 "Left: emission seen obliquely. Right: emission summed along vertical lines of sight, as a camera above the furnace sees it.", "2/8")
    image(fig, img, [0.005, 0.32, 1060 / W, 700 / H])
    ax = fig.add_axes([0.60, 0.36, 0.28, 0.46], facecolor=BG)
    P = photo(d, T)
    draw_photo(ax, d, P, title="seen from above", vmax=float(mean_photo(A.arc).max()) * 3)
    a2 = fig.add_axes([0.06, 0.17, 0.88, 0.12], facecolor=BG)
    trace(a2, d, t_ms)
    fig.text(0.55, 0.36, f"t = {t_ms:5.2f} ms", fontsize=26, family="DejaVu Sans Mono", ha="right")
    tagbox(fig, 0.985, 0.895, tag("arc"), ha="right")
    save(fig, out)


def anode_series(d):
    """Time mean of the electron + conduction heat flux, rms of the electron heat flux, mean and rms of the anode current
    density (MW/m2, MA/m2)."""
    qm = (d["mean_anode_q_electron"] + d["mean_anode_q_conduction"]) / 1e6
    return qm, d["rms_anode_q_electron"] / 1e6, np.abs(d["mean_anode_jz"]) / 1e6, d["rms_anode_jz"] / 1e6


def seg_anode(i, n, out):
    d = arc(A.arc)
    x, y = d["mm"][0], d["mm"][1]
    qm, qs, jm, js = anode_series(d)
    span = (d["hist_anode_t"][-1] - d["hist_anode_t"][0]) * 1e3
    panels = [("heat flux, time mean (MW/m2)", qm, "inferno"), ("electron heat flux, rms (MW/m2)", qs, "inferno"),
              ("current density, time mean (MA/m2)", jm, "plasma"), ("current density, rms (MA/m2)", js, "plasma")]
    tips, axes = np.asarray(d["tips"]) * 1e3, np.asarray(d["axes"])
    feet = tips - axes * (tips[:, 2] / axes[:, 2])[:, None]
    fig = figure("What reaches the metal: time mean and fluctuation", f"Anode plane seen from above, over the {span:.1f} ms record "
                 f"({len(d['hist_anode_t'])} samples). Heat flux: electrons and conduction (radiation not included). The fluctuation is "
                 "comparable to the mean: the footprints wander through the cycle.", "4/8")
    for k, (title, f, cm) in enumerate(panels):
        x0 = 0.03 + 0.243 * k
        ax = fig.add_axes([x0, 0.33, 0.19, 0.50], facecolor=BG)
        im = ax.pcolormesh(x, y, f.T, cmap=cmap(cm), shading="auto", rasterized=True, vmin=0, vmax=float(np.max(f)))
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(9.5 * np.cos(th), 9.5 * np.sin(th), color="#4fc3f7", lw=1.2)
        ax.plot(tips[:, 0], tips[:, 1], "+", color="#4fc3f7", ms=13, mew=2)
        ax.plot(feet[:, 0], feet[:, 1], "x", color="white", ms=9, mew=1.5)
        ax.set(xlim=(-12, 12), ylim=(-12, 12), aspect="equal")
        ax.set_title(title, fontsize=17, color=FG)
        ax.set_xlabel("x (mm)", fontsize=15)
        ax.tick_params(labelsize=13)
        cb = fig.colorbar(im, cax=fig.add_axes([x0, 0.185, 0.19, 0.016]), orientation="horizontal")
        cb.ax.tick_params(labelsize=13)
    tagbox(fig, 0.03, 0.885, tag("arc"))
    fig.text(0.5, 0.25, "+  electrode tips      x  rod axes meet the button      circle  button edge, 9.5 mm", fontsize=18, ha="center", color="#4fc3f7")
    save(fig, out)


def seg_variants(i, n, out):
    cases = [(A.arc, "assumed: tilt 35, ring 6 mm")] + [(p_, lab) for p_, lab in
             ((A.arc_tilt25, "tilt 25, ring 6 mm"), (A.arc_ring9, "tilt 35, ring 9 mm")) if p_ and Path(p_).exists()]
    fig = figure("Geometry is the main unknown", "Tilt, tip height and tip circle are not published. With the assumed values the rod axes meet "
                 "the button close to the centre and the four attachments crowd together; the AlloyBot photographs show four separate arcs. "
                 "Time means of each record, seen from above.", "4/8")
    w = 0.92 / len(cases)
    vmax = max(float(mean_photo(p_).max()) for p_, _ in cases)
    for j, (p_, lab) in enumerate(cases):
        d = arc(p_)
        tips, axes = np.asarray(d["tips"]) * 1e3, np.asarray(d["axes"])
        rf = float(np.mean(np.hypot(*(tips - axes * (tips[:, 2] / axes[:, 2])[:, None])[:, :2].T)))
        ax = fig.add_axes([0.04 + w * j, 0.20, w * 0.8, 0.58], facecolor=BG)
        draw_photo(ax, d, mean_photo(p_), title=f"{lab}\nrod axes reach the button {rf:.1f} mm off-centre", vmax=vmax)
        tagbox(fig, 0.04 + w * j, 0.87, tag("arc", p_), size=12)
    save(fig, out)


def seg_stepped_arc(i, n, out):
    d = arc(A.arc_stir)
    k, slow, t_ms = record_frame(d, i, n)
    mons = d["mon"]
    tm = np.array([m["time"] for m in mons]) * 1e3
    cur = mons[int(np.argmin(np.abs(tm - t_ms)))]["currents"]
    rot = int(d["rotate_at"]) if "rotate_at" in d else -1
    t_rot = float(tm[rot]) if 0 <= rot < len(tm) else None
    fig = figure("Unequal currents: one quarter-turn of the 50/20/30/40 A pattern", f"Slow motion, 1 s of film = {1e3 / slow:.2f} ms ({slow:,.0f} times "
                 "slower). At the dashed line the currents step a quarter turn clockwise, as the AlloyBot controller does every quarter period.", "6/8")
    ax = fig.add_axes([0.05, 0.34, 0.40, 0.52], facecolor=BG)
    draw_photo(ax, d, photo(d, np.asarray(d["T_hist"][k], float)), currents=cur, title="arcs seen from above", vmax=float(mean_photo(A.arc_stir).max()) * 3)
    img = arc_volume(A.arc_stir, np.asarray(d["T_hist"][k], float), (900, 620), azimuth=-40, elevation=40, distance=98)
    image(fig, img, [0.50, 0.32, 900 / W, 620 / H])
    a2 = fig.add_axes([0.06, 0.17, 0.88, 0.11], facecolor=BG)
    trace(a2, d, t_ms, rotate=t_rot)
    fig.text(0.97, 0.36, f"t = {t_ms:5.2f} ms", fontsize=26, family="DejaVu Sans Mono", ha="right")
    tagbox(fig, 0.985, 0.895, tag("arc", A.arc_stir), ha="right")
    save(fig, out)


def plane(d, phi, ns=320, nz=140, smax=16.0):
    """Fields on the vertical plane through the axis at azimuth phi (degrees): s along the plane, z up, in mm."""
    from scipy.interpolate import RegularGridInterpolator
    x, y, z = d["mm"]
    s, zz = np.linspace(-smax, smax, ns), np.linspace(z[0], min(z[-1], 13.0), nz)
    S, Z = np.meshgrid(s, zz, indexing="xy")
    c, sn = np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))
    pts = np.stack([S * c, S * sn, Z], -1)
    get = lambda f, m="linear": RegularGridInterpolator((x, y, z), f, method=m, bounds_error=False, fill_value=None)(pts)  # noqa: E731
    out = dict(s=s, z=zz, T=get(d["T"]), solid=get(d["solid"], "nearest"))
    for k in ("u", "J"):
        out[k + "s"], out[k + "z"] = get(d[k][0]) * c + get(d[k][1]) * sn, get(d[k][2])
    return out


def draw_plane(ax, pl, field, cm, lo, hi, vec=None, log=False, floor=0.0):
    """Colour map of a plane field with the rods in grey and optional in-plane stream lines where |vec| > floor."""
    import matplotlib as mpl
    norm = mpl.colors.LogNorm(lo, hi) if log else mpl.colors.Normalize(lo, hi)
    ax.pcolormesh(pl["s"], pl["z"], np.clip(field, lo, hi), cmap=cm, norm=norm, shading="auto", rasterized=True)
    ax.pcolormesh(pl["s"], pl["z"], np.ma.masked_less(pl["solid"], 0.5), cmap=mpl.colors.ListedColormap(["#b8bcc4"]), shading="auto", rasterized=True)
    if vec:
        vs, vz = pl[vec + "s"], pl[vec + "z"]
        speed = np.hypot(vs, vz)
        off = (pl["solid"] > 0.5) | (speed < floor)
        ax.streamplot(pl["s"], pl["z"], np.where(off, np.nan, vs), np.where(off, np.nan, vz),
                      color="white", density=1.4, linewidth=0.5 + 1.5 * speed / max(speed.max(), 1e-30), arrowsize=1.0)
    ax.set_xlabel("distance along the cut (mm)", fontsize=17)
    ax.set_ylabel("height (mm)", fontsize=17)
    ax.tick_params(labelsize=15)
    ax.set_aspect("equal")
    ax.set_xlim(pl["s"][0], pl["s"][-1])
    ax.set_ylim(pl["z"][0], pl["z"][-1])


def seg_cut(i, n, out):
    d = arc(A.arc)
    phi = 45.0 + 45.0 * smooth(i / max(n - 1, 1))
    pl = plane(d, phi)
    fig = figure(f"Side cut through the arcs, plane at {phi:.0f} deg", "Vertical plane through the furnace axis, turning from two electrodes (45 deg) to between them "
                 "(90 deg), at the last instant of the record. Grey: rods. Top: temperature and gas velocity. Bottom: current density and current lines.", "2/8")
    a1 = fig.add_axes([0.04, 0.555, 0.74, 0.32], facecolor=BG)
    draw_plane(a1, pl, pl["T"], TCM(), *T_GAS)
    sub = (slice(4, None, 9), slice(3, None, 12))
    us, uz = pl["us"][sub[1], sub[0]], pl["uz"][sub[1], sub[0]]
    keep = (pl["solid"][sub[1], sub[0]] < 0.5) & (np.hypot(us, uz) > 2.0)
    S, Z = np.meshgrid(pl["s"][sub[0]], pl["z"][sub[1]])
    a1.quiver(S[keep], Z[keep], us[keep], uz[keep], color="white", scale=2500, width=0.0022, headwidth=4)
    a1.quiverkey(a1.quiver([], [], [], [], scale=2500), 1.08, 0.08, 100, "100 m/s", color="white", labelcolor=FG, fontproperties=dict(size=14))
    a1.set_xlabel("")
    a2 = fig.add_axes([0.04, 0.185, 0.74, 0.32], facecolor=BG)
    J = np.hypot(pl["Js"], pl["Jz"]) / 1e6
    draw_plane(a2, pl, np.maximum(J, 0.1), cmap("plasma", 0.15), 0.1, 30, vec="J", log=True, floor=0.1e6)
    colourbar(fig, [0.83, 0.55, 0.013, 0.29], TCM(), *T_GAS, "gas temperature (K)")
    colourbar(fig, [0.83, 0.17, 0.013, 0.29], cmap("plasma", 0.15), 0.1, 30, "|J| (A/mm2)", log=True)
    tagbox(fig, 0.985, 0.895, tag("arc"), ha="right")
    save(fig, out)


@lru_cache(None)
def gas_particles(path, frames, dt=None, sub=6, count=2500):
    """Positions (frames, count, 3) in mm of tracer particles carried by the steady gas velocity, and their temperatures."""
    from scipy.interpolate import RegularGridInterpolator
    dt = dt or GAS_DT
    d = arc(path)
    x, y, z = (v * 1e-3 for v in d["mm"])
    ui = [RegularGridInterpolator((x, y, z), d["u"][k], bounds_error=False, fill_value=0.0) for k in range(3)]
    Ti = RegularGridInterpolator((x, y, z), d["T"], bounds_error=False, fill_value=1000.0)
    rng = np.random.default_rng(3)

    def seed(m):
        a, r = rng.uniform(0, 2 * np.pi, m), np.sqrt(rng.uniform(7.0**2, 16.5**2, m)) * 1e-3
        return np.stack([r * np.cos(a), r * np.sin(a), rng.uniform(0.3e-3, z[-1] - 0.5e-3, m)], 1)
    P = seed(count)
    vel = lambda q: np.stack([f(q) for f in ui], 1)  # noqa: E731
    pos, temp = [], []
    for _ in range(frames):
        for _ in range(sub):
            h = dt / sub
            P = P + h * vel(P + 0.5 * h * vel(P))
        out = (np.abs(P[:, 0]) > x[-1]) | (np.abs(P[:, 1]) > y[-1]) | (P[:, 2] > z[-1]) | (P[:, 2] < z[0])
        P[out] = seed(out.sum())
        pos.append(P * 1e3)
        temp.append(Ti(P))
    return np.array(pos), np.array(temp)


def seg_gas(i, n, out):
    import pyvista as pv
    d = arc(A.arc)
    pos, temp = gas_particles(A.arc, n)
    p = plotter((1000, 800))
    add_rods(p, d)
    p.add_mesh(anode_disk(), color="#6b6f78")
    g = arc_grid(d)
    s = g.contour([10000.0], scalars="T")
    p.add_mesh(s, color="#ffcc80", opacity=0.15)
    pts = pv.PolyData(pos[i])
    pts["T"] = temp[i]
    p.add_mesh(pts, scalars="T", cmap=TCM(), clim=T_GAS, point_size=7, render_points_as_spheres=True, show_scalar_bar=False)
    camera(p, -45 + 30 * i / n, 48, 82, focus=(0, 0, 2.5))
    img = p.screenshot(return_img=True)
    p.close()
    fig = figure("Cold gas drawn into the arcs", "Left: particles moved by the simulated gas velocity, coloured by gas temperature "
                 f"(1 s of film = {GAS_DT * FPS * 1e3:.2f} ms); pale: 10 kK. Right: equilibrium ionisation degree (one-fluid LTE "
                 "model: no separate neutral fluid).", "3/8")
    image(fig, img, [0.005, 0.14, 1000 / W, 800 / H])
    colourbar(fig, [0.535, 0.22, 0.010, 0.52], TCM(), *T_GAS, "particle temperature (K)")
    pl = plane(d, 45.0)
    alpha = saha(np.maximum(pl["T"], 300.0))[0]
    a2 = fig.add_axes([0.685, 0.40, 0.30, 0.40], facecolor=BG)
    draw_plane(a2, pl, np.maximum(alpha, 1e-6), cmap("viridis", 0.1), 1e-6, 1.0, log=True)
    cs = a2.contour(pl["s"], pl["z"], np.where(pl["solid"] > 0.5, np.nan, pl["T"]), levels=[3000, 6000, 10000, 14000], colors="white", linewidths=0.8)
    a2.clabel(cs, fmt=lambda v: f"{v / 1e3:.0f} kK", fontsize=13)
    colourbar(fig, [0.685, 0.25, 0.30, 0.018], cmap("viridis", 0.1), 1e-6, 1.0, "ionisation degree n_i / (n_i + n_a)", log=True)
    fig.text(0.685, 0.835, "plane through two electrodes (45 deg);\nSaha equilibrium of Ar, Ar+, e-, 1 atm", fontsize=16, color=DIM, va="center")
    tagbox(fig, 0.02, 0.88, tag("arc"))
    tagbox(fig, 0.685, 0.89, tag("arc"))
    save(fig, out)


def sheath_numbers(ln_lambda=4.0, q_en=1e-20):
    """Debye length and electron mean free path v_th / (nu_ei + nu_en) in LTE argon at 1 atm; rates as in alloybot.theory.hall_parameter."""
    rows = []
    for T in (10000.0, 15000.0):
        _, ne, na = saha(T)
        v_th = np.sqrt(8 * KB * T / (np.pi * ME))
        nu_ei = 4 * np.sqrt(2 * np.pi) / 3 * ne * QE**4 * ln_lambda / ((4 * np.pi * EPS0) ** 2 * np.sqrt(ME) * (KB * T) ** 1.5)
        rows.append((T, ne, np.sqrt(EPS0 * KB * T / (ne * QE**2)), v_th / (nu_ei + na * q_en * v_th)))
    return rows


def seg_sheath(i, n, out):
    import matplotlib.patches as mp
    fig = figure("Electrode sheaths: not simulated", "The twin replaces these layers by boundary conditions: the cathode current density of "
                 "Hsu et al. (1983) on the tip plane; anode heat = electron flux x (4.5 V + 5kT/2e) + conduction + radiation.", "4/8")
    a = 0.3 + 0.7 * smooth(i / 15)
    ax = fig.add_axes([0.02, 0.15, 0.45, 0.72], facecolor=BG)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_axis_off()
    ax.add_patch(mp.Polygon([[2.2, 10], [5.8, 10], [5.8, 7.4], [4, 5.2], [2.2, 7.4]], fc="#b8bcc4", alpha=a))
    ax.add_patch(mp.Polygon([[2.2, 7.4], [4, 5.2], [5.8, 7.4], [6.0, 7.2], [4, 4.8], [2.0, 7.2]], fc="#1e88e5", alpha=0.9 * a))
    ax.add_patch(mp.Polygon([[2.0, 7.2], [4, 4.8], [6.0, 7.2], [6.4, 6.8], [4, 4.1], [1.6, 6.8]], fc="#ffb300", alpha=0.6 * a))
    ax.text(4, 8.7, "cathode\n(tungsten)", ha="center", va="center", fontsize=18, color="#16181d")
    ax.annotate("space-charge sheath\n(cathode fall): a few lambda_D", xy=(5.1, 6.1), xytext=(6.6, 7.6), fontsize=17, va="center",
                arrowprops=dict(arrowstyle="-", color=DIM))
    ax.annotate("ionisation layer: several\nelectron mean free paths", xy=(5.4, 5.6), xytext=(6.6, 5.4), fontsize=17, va="center",
                arrowprops=dict(arrowstyle="-", color=DIM))
    ax.text(4, 3.1, "LTE plasma column (simulated)", ha="center", fontsize=18, color="#ffcc80")
    ax.add_patch(mp.Rectangle((0.3, 0.2), 9.4, 0.9, fc="#8d96a3", alpha=a))
    ax.add_patch(mp.Rectangle((0.3, 1.1), 9.4, 0.3, fc="#1e88e5", alpha=0.9 * a))
    ax.text(5, 0.62, "anode: button surface", ha="center", va="center", fontsize=17, color="#16181d")
    ax.text(5, 1.85, "anode layer: similar scales", ha="center", fontsize=17)
    ax2 = fig.add_axes([0.50, 0.15, 0.48, 0.72], facecolor=BG)
    ax2.set_axis_off()
    ax2.text(0, 0.90, r"$\lambda_D = \left(\varepsilon_0 k_B T_e \,/\, n_e e^2\right)^{1/2}$", fontsize=30, transform=ax2.transAxes)
    ax2.text(0, 0.76, r"$\lambda_e = \bar v_e \,/\, (\nu_{ei} + n_a Q_{en} \bar v_e)$", fontsize=30, transform=ax2.transAxes)
    ax2.text(0, 0.65, "nu_ei: Spitzer, ln Lambda = 4;  Q_en = 1e-20 m2 (as alloybot/theory.py)\nn_e, n_a: Saha equilibrium of argon, 1 atm, T_e = T",
             fontsize=17, color=DIM, transform=ax2.transAxes, va="top")
    mono = dict(fontsize=19, family="DejaVu Sans Mono", transform=ax2.transAxes)
    ax2.text(0, 0.45, " T (K)    n_e (m^-3)   lambda_D (um)   lambda_e (um)", **mono)
    for k, (T, ne, ld, mfp) in enumerate(sheath_numbers()):
        ax2.text(0, 0.37 - 0.07 * k, f"{T:6.0f}   {ne:9.1e}   {ld * 1e6:10.3f}   {mfp * 1e6:12.2f}", **mono)
    ax2.text(0, 0.12, "Order-of-magnitude scales: 90 to 12 000 times smaller than the\n0.25 mm grid spacing at the tips, so the layers are not resolved.",
             fontsize=19, transform=ax2.transAxes, va="center")
    tagbox(fig, 0.02, 0.885, "est")
    tagbox(fig, 0.50, 0.885, "est")
    save(fig, out)


# ---- pool scenes
def pool_index(d, t):
    return int(np.clip(np.searchsorted(d["t"], t - 1e-9), 0, len(d["t"]) - 1))


def pool_scene(d, k, size, azimuth, elevation=32.0, particles=None, arrows=True, front=True, zoom=1.0):
    import pyvista as pv
    g = pv.RectilinearGrid(d["xe"], d["xe"], d["ze"])
    T, f = d["T"][k], d["f"][k]
    g.cell_data["T"] = T.ravel(order="F")
    g.cell_data["f"] = f.ravel(order="F")
    X, Y = np.meshgrid(d["xc"], d["xc"], indexing="ij")
    keep = np.asarray(d["metal"]) & ~((X > 0) & (Y < 0))[..., None]  # cut away one quadrant
    body = g.extract_cells(np.nonzero(keep.ravel(order="F"))[0])
    p = plotter(size)
    p.add_mesh(pv.Cylinder(center=(0, 0, d["ze"][0] - 3), direction=(0, 0, 1), radius=15, height=6, resolution=120), color="#b87333", specular=0.3)
    p.add_mesh(body, scalars="T", cmap=MCM(), clim=T_METAL, show_scalar_bar=False, lighting=True)
    if front and f.max() > 0.5:
        pg = g.cell_data_to_point_data()
        iso = pg.contour([0.5], scalars="f")
        if iso.n_points:
            # the front where it meets the two cut faces (x = 0 for y < 0, y = 0 for x > 0); the solid hides it elsewhere
            for normal, origin, drop in (((1, 0, 0), (0.02, 0, 0), (-1, 1, 0, 40, -40, 40)), ((0, 1, 0), (0, -0.02, 0), (-40, 0, -1, 1, -40, 40))):
                line = pg.slice(normal=normal, origin=origin).contour([0.5], scalars="f")
                if line.n_points:
                    line = line.clip_box(drop, invert=True)
                    if line.n_points:
                        p.add_mesh(line, color="#4dd0e1", line_width=6, render_lines_as_tubes=True)
    if arrows:
        U = d["U"][k][:, :, :, -1]
        top = f[..., -1] > 0.9
        sel = top & ((np.arange(len(d["xc"]))[:, None] + np.arange(len(d["xc"]))[None, :]) % 2 == 0)
        if sel.any():
            P = np.stack([X[sel], Y[sel], np.full(sel.sum(), 0.05)], 1)
            V = np.stack([U[0][sel], U[1][sel], np.zeros(sel.sum())], 1)
            m = pv.PolyData(P)
            m["v"] = V
            m["s"] = np.linalg.norm(V, axis=1)
            p.add_mesh(m.glyph(orient="v", scale="s", factor=4.0, geom=pv.Arrow(tip_length=0.35, tip_radius=0.15, shaft_radius=0.05)),
                       scalars="s", cmap=cmap("viridis"), clim=(0, 0.5), show_scalar_bar=False)
    if particles is not None and len(particles[0]):
        pts = pv.PolyData(particles[0])
        pts["c"] = particles[1]
        p.add_mesh(pts, scalars="c", cmap=["#80deea", "#ff8a65"], clim=(0, 1), point_size=7, render_points_as_spheres=True, show_scalar_bar=False)
    camera(p, azimuth, elevation, 64, focus=(0, 0, -5.0), zoom=zoom)
    img = p.screenshot(return_img=True)
    p.close()
    return img


def melt_numbers(d, k):
    dz = d["dz"]
    m = np.asarray(d["metal"])
    frac = float((d["f"][k] * dz).sum() / (m * dz).sum())
    return frac, float(d["T"][k].max())


def seg_pool3d(i, n, out, t0, t1, title, caption, number):
    d = pool(A.pool)
    t = t0 + (t1 - t0) * i / max(n - 1, 1)
    k = pool_index(d, t)
    img = pool_scene(d, k, (1450, 860), azimuth=-80 + 40 * i / n)
    fig = figure(title, caption, number)
    image(fig, img, [0.01, 0.13, 1450 / W, 860 / H])
    frac, tmax = melt_numbers(d, k)
    on = "on" if d["t"][k] < float(d["t_off"]) else "off"
    fig.text(0.78, 0.80, f"t = {d['t'][k]:5.1f} s", fontsize=34, family="DejaVu Sans Mono")
    fig.text(0.78, 0.74, f"arcs {on}", fontsize=24, color="#ffcc80" if on == "on" else "#4fc3f7")
    fig.text(0.78, 0.69, f"melt fraction {frac:.2f}", fontsize=22)
    fig.text(0.78, 0.65, f"T max {tmax:.0f} K", fontsize=22)
    fig.text(0.78, 0.555, "cyan: melting front\n(liquid fraction 0.5)", fontsize=18, color="#4dd0e1")
    colourbar(fig, [0.79, 0.17, 0.013, 0.34], MCM(), *T_METAL, "metal temperature (K)")
    colourbar(fig, [0.90, 0.17, 0.013, 0.34], cmap("viridis"), 0, 0.5, "surface speed (m/s)")
    tagbox(fig, 0.78, 0.90, tag("pool"))
    save(fig, out)


def seg_melt(i, n, out):
    d = pool(A.pool)
    seg_pool3d(i, n, out, 0.0, float(d["t_tracer"]) - 0.2, "The button melts",
               f"From 300 K, heated by {A.pool_note}; hearth contact {float(d['h_contact']):.0f} W/m2K solid, "
               f"{float(d['h_liquid']) if 'h_liquid' in d else float(d['h_contact']):.0f} liquid. A solid skull stays on the hearth. Cut-away, time-lapse.", "5/8")


@lru_cache(None)
def pool_particles(path, frames, t_start, dt=8e-4, sub=4, count=1500):
    """Positions (frames, count, 3) in mm of particles in the liquid at t_start, coloured by starting height (0 low, 1 high)."""
    from scipy.interpolate import RegularGridInterpolator
    d = pool(path)
    k = pool_index(d, t_start)
    xc, zc = d["xc"], d["zc"]
    f = d["f"][k]
    Ui = [RegularGridInterpolator((xc, xc, zc), d["U"][k][j] * 1e3, bounds_error=False, fill_value=0.0) for j in range(3)]
    Fi = RegularGridInterpolator((xc, xc, zc), f, bounds_error=False, fill_value=0.0)
    rng = np.random.default_rng(5)
    P = np.zeros((0, 3))
    for _ in range(50):
        if len(P) >= count:
            break
        q = np.stack([rng.uniform(-9.5, 9.5, 4000), rng.uniform(-9.5, 9.5, 4000), rng.uniform(zc[0], zc[-1], 4000)], 1)
        q = q[(Fi(q) > 0.95) & (np.hypot(q[:, 0], q[:, 1]) < 9.3)]
        P = np.concatenate([P, q])[:count]
    if not len(P):  # no liquid yet
        return np.zeros((frames, 0, 3)), np.zeros(0), float(d["t"][k])
    zmid = np.median(P[:, 2])
    colour = (P[:, 2] > zmid).astype(float)
    vel = lambda q: np.stack([u(q) for u in Ui], 1)  # noqa: E731
    pos = []
    for _ in range(frames):
        for _ in range(sub):
            h = dt / sub
            Q = P + h * vel(P + 0.5 * h * vel(P))
            ok = Fi(Q) > 0.5
            P[ok] = Q[ok]
        pos.append(P.copy())
    return np.array(pos), colour, float(d["t"][k])


def seg_flow(i, n, out):
    d = pool(A.pool)
    pos, colour, t = pool_particles(A.pool, n, float(d["t_tracer"]) - 0.1)
    k = pool_index(d, t)
    img = pool_scene(d, k, (1450, 860), azimuth=-70 + 20 * i / n, elevation=40, particles=(pos[i], colour), front=False)
    fig = figure("Flow inside the pool", f"Particles carried by the simulated melt velocity at t = {t:.1f} s (slow motion: 1 s of film = "
                 f"{8e-4 * FPS * 1e3:.0f} ms), coloured by starting height: orange upper half, blue lower half. "
                 "Arrows: surface velocity.", "5/8")
    image(fig, img, [0.01, 0.13, 1450 / W, 860 / H])
    colourbar(fig, [0.79, 0.17, 0.013, 0.34], MCM(), *T_METAL, "metal temperature (K)")
    colourbar(fig, [0.90, 0.17, 0.013, 0.34], cmap("viridis"), 0, 0.5, "surface speed (m/s)")
    tagbox(fig, 0.78, 0.90, tag("pool"))
    save(fig, out)


def cov_history(d):
    m = np.asarray(d["metal"])
    out = []
    for k in range(len(d["t"])):
        liq = (d["f"][k] > 0.99) & m
        c = d["c"][k][liq]
        out.append(c.std() / max(c.mean(), 1e-30) if c.size and c.mean() > 0 else np.nan)
    return np.array(out)


def surface_panel(ax, d, k, title):
    X, Y = np.meshgrid(d["xc"], d["xc"], indexing="ij")
    m = np.asarray(d["metal"])[..., -1]
    Ts = np.where(m, d["Ts"][k], np.nan)
    ax.pcolormesh(d["xe"], d["xe"], Ts.T, cmap=MCM(), vmin=T_METAL[0], vmax=T_METAL[1], shading="flat", rasterized=True)
    U = d["U"][k][:2, :, :, -1]
    sel = (d["f"][k][..., -1] > 0.9) & m
    ax.quiver(X[sel], Y[sel], U[0][sel], U[1][sel], color="white", scale=6.0, width=0.004)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(9.5 * np.cos(th), 9.5 * np.sin(th), color=DIM, lw=1)
    ax.set(xlim=(-10.5, 10.5), ylim=(-10.5, 10.5), aspect="equal")
    ax.set_title(title, fontsize=19, color=FG)
    ax.tick_params(labelsize=13)


def seg_tracer(i, n, out):
    d = pool(A.pool)
    t0, t1 = float(d["t_tracer"]), min(float(d["t_off"]), float(d["t"][-1]))
    t = t0 + (t1 - t0) * i / max(n - 1, 1)
    k = pool_index(d, t)
    fig = figure("Stirring: surface flow and a composition tracer", f"Tracer released in the lower half of the liquid at t = {t0:.0f} s. Left: surface temperature and "
                 "velocity (0.5 m/s = 1/12 of the panel). Middle: tracer on the plane y = 0. Right: its spread in the liquid.", "5/8")
    a1 = fig.add_axes([0.03, 0.30, 0.28, 0.52], facecolor=BG)
    surface_panel(a1, d, k, "surface temperature and velocity")
    a1.set_xlabel("x (mm)", fontsize=15)
    a2 = fig.add_axes([0.36, 0.30, 0.30, 0.52], facecolor=BG)
    j = len(d["xc"]) // 2
    c = np.where(np.asarray(d["metal"])[:, j, :] & (d["f"][k][:, j, :] > 0.01), d["c"][k][:, j, :], np.nan)
    a2.pcolormesh(d["xe"], d["ze"], c.T, cmap=cmap("cividis"), vmin=0, vmax=1, shading="flat", rasterized=True)
    sk = np.where(np.asarray(d["metal"])[:, j, :], d["f"][k][:, j, :], np.nan)
    a2.contour(d["xc"], d["zc"], sk.T, levels=[0.5], colors="#4dd0e1", linewidths=1.5)
    a2.set(aspect="equal", xlim=(-10.5, 10.5), ylim=(d["ze"][0], 0.3))
    a2.set_title("tracer, plane y = 0 (cyan: melting front)", fontsize=19, color=FG)
    a2.set_xlabel("x (mm)", fontsize=15)
    a2.tick_params(labelsize=13)
    a3 = fig.add_axes([0.72, 0.30, 0.25, 0.48], facecolor=BG)
    cov = cov_history(d)
    sel = (d["t"] >= t0) & (d["t"] <= t1)
    ok = sel & np.isfinite(cov)
    if ok.sum() > 1:
        a3.plot(d["t"][ok] - t0, cov[ok] / cov[ok][0], color="#4dd0e1", lw=2)
    a3.set_xlim(0, t1 - t0)
    a3.axvline(d["t"][k] - t0, color=FG, lw=1)
    a3.set_xlabel("time after release (s)", fontsize=16)
    a3.set_ylabel("tracer spread / initial", fontsize=16)
    a3.set_ylim(0, 1.05)
    a3.tick_params(labelsize=13)
    for sp in ("top", "right"):
        a3.spines[sp].set_visible(False)
    colourbar(fig, [0.03, 0.215, 0.28, 0.016], MCM(), *T_METAL, "surface temperature (K)")
    colourbar(fig, [0.36, 0.215, 0.30, 0.016], cmap("cividis"), 0, 1, "tracer concentration")
    fig.text(0.72, 0.84, f"t = {d['t'][k]:5.1f} s", fontsize=30, family="DejaVu Sans Mono")
    tagbox(fig, 0.03, 0.87, tag("pool"))
    save(fig, out)


def seg_forces(i, n, out):
    d = pool(A.pool)
    t1 = min(float(d["t_off"]), float(d["t"][-1])) - 0.05
    sel = (d["t"] > t1 - 5.0) & (d["t"] <= t1)
    k = pool_index(d, t1 - 0.1)  # the last snapshot with the arcs on
    m = np.asarray(d["metal"])[..., -1]
    mar = np.where(m, np.hypot(*d["marangoni_xy"][k]), np.nan)
    lor = np.where(m, np.hypot(*d["lorentz_xy"][k]), np.nan)
    work = np.abs(np.asarray(d["work"])[sel]).mean(0)
    share = 100 * work / work.sum()
    fig = figure("What drives the melt: Marangoni against Lorentz", "Marangoni (surface tension) stress and the depth-integrated Lorentz force, "
                 "same unit and scale. Right: share of the work each force does on the liquid, mean of the last 5 s with arcs on.", "5/8")
    vmax = float(np.nanmax([np.nanmax(mar), np.nanmax(lor)]))
    for j, (title, f) in enumerate((("Marangoni stress (Pa)", mar), ("horizontal Lorentz force, depth-integrated (Pa)", lor))):
        ax = fig.add_axes([0.03 + 0.31 * j, 0.30, 0.27, 0.52], facecolor=BG)
        ax.pcolormesh(d["xe"], d["xe"], f.T, cmap=cmap("viridis"), vmin=0, vmax=vmax, shading="flat", rasterized=True)
        ax.set(xlim=(-10.5, 10.5), ylim=(-10.5, 10.5), aspect="equal")
        ax.set_title(title, fontsize=19, color=FG)
        ax.tick_params(labelsize=13)
        ax.set_xlabel("x (mm)", fontsize=15)
        tagbox(fig, 0.03 + 0.31 * j, 0.87, tag("pool"))
    colourbar(fig, [0.03, 0.215, 0.58, 0.016], cmap("viridis"), 0, vmax, "force per unit surface area (Pa)")
    ax = fig.add_axes([0.70, 0.30, 0.27, 0.48], facecolor=BG)
    names = ["Lorentz", "Marangoni", "buoyancy", "gas shear"]
    grow = smooth(i / 20)
    ax.barh(names[::-1], (share * grow)[::-1], color=["#90a4ae", "#ffb74d", "#4dd0e1", "#ba68c8"][::-1])
    for y, v in enumerate(share[::-1]):
        ax.text(v * grow + 1, y, f"{v:.0f} %", va="center", fontsize=17)
    ax.set_xlim(0, 105)
    ax.set_xlabel("share of |work rate| (%)", fontsize=16)
    ax.tick_params(labelsize=16)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    tagbox(fig, 0.70, 0.87, tag("pool"))
    save(fig, out)


def rotated(a, k):
    for _ in range(k % 4):
        a = a[::-1, :].T
    return a


def seg_stepped(i, n, out):
    d, ds = pool(A.pool), pool(A.pool_stir)
    a, b = arc(A.arc), arc(A.arc_stir)
    t0 = float(ds["t"][-1]) - 4.0
    t = t0 + 4.0 * i / max(n - 1, 1)
    period = float(ds["maps_period"]) or 1.0
    ph = int(np.floor(4 * t / period)) % 4
    rot = int(b["rotate_at"]) if "rotate_at" in b else -1
    pre = max(1, rot // 3) if rot > 0 else None  # snapshots (every 3 updates) before the arc run's own quarter turn
    fig = figure("The melt under stepped and steady currents", "Real time. Each melt is driven by the time-mean anode maps of its arc run; "
                 f"the stepped pattern turns a quarter clockwise every {period / 4:.2f} s. The cases also differ in power (460 against 140 A).", "6/8")
    photos = (mean_photo(A.arc), rotated(mean_photo(A.arc_stir, 0, pre), ph))
    vmax = float(max(p_.max() for p_ in photos))
    cur = np.asarray(b["currents"])  # currents at the end of the arc record
    if rot > 0:
        cur = np.asarray(b["mon"][0]["currents"])
    heads = ("4 x 115 A = 460 A, steady", "50/20/30/40 A = 140 A, stepped")
    for j in range(2):
        x0 = 0.03 + 0.49 * j
        fig.text(x0 + 0.21, 0.865, heads[j], fontsize=24, weight="bold", ha="center")
        ax = fig.add_axes([x0, 0.34, 0.20, 0.45], facecolor=BG)
        dj = (a, b)[j]
        draw_photo(ax, dj, photos[j], currents=None if j == 0 else [cur[(q + ph) % 4] for q in range(4)], title="arcs, time mean", vmax=vmax)
        tagbox(fig, x0, 0.275, tag("arc", (A.arc, A.arc_stir)[j]), size=11)
        dd = (d, ds)[j]
        k = pool_index(dd, t)
        ax = fig.add_axes([x0 + 0.22, 0.34, 0.20, 0.45], facecolor=BG)
        surface_panel(ax, dd, k, "melt surface")
        ax.set_xlabel("x (mm)", fontsize=14)
        frac, _ = melt_numbers(dd, k)
        fig.text(x0 + 0.42, 0.235, f"melt fraction {frac:.2f}", fontsize=17, va="center", ha="right")
        tagbox(fig, x0 + 0.42, 0.275, tag("pool"), size=13, ha="right")
    fig.text(0.5, 0.80, f"t = {t:5.2f} s", fontsize=26, family="DejaVu Sans Mono", ha="center")
    colourbar(fig, [0.55, 0.175, 0.36, 0.014], MCM(), *T_METAL, "surface temperature (K); arrows: velocity")
    save(fig, out)


def seg_cooling(i, n, out):
    d = pool(A.pool)
    t_off, t_end = float(d["t_off"]), float(d["t"][-1])
    after = d["t"] >= t_off - 1e-9
    m = np.asarray(d["metal"])[..., -1]
    X, Y = np.meshgrid(d["xc"], d["xc"], indexing="ij")
    centre = m & (np.hypot(X, Y) < 2.5)
    tt = d["t"][after] - t_off
    Tc = np.array([d["Ts"][k][centre].mean() for k in np.nonzero(after)[0]])
    Tm = np.array([d["Ts"][k][m].mean() for k in np.nonzero(after)[0]])
    t = (t_end - t_off) * i / max(n - 1, 1)
    k = pool_index(d, t_off + t)
    fig = figure("The cooling curve after arc-off", "The design study ranks a pyrometer reading 10 and 30 s after arc-off as the most informative "
                 f"measurement of the hearth contact (results/design). Here: {float(d['h_contact']):.0f} W/m2K solid, "
                 f"{float(d['h_liquid']) if 'h_liquid' in d else float(d['h_contact']):.0f} liquid.", "7/8")
    a1 = fig.add_axes([0.03, 0.27, 0.27, 0.56], facecolor=BG)
    surface_panel(a1, d, k, "surface temperature")
    a1.set_xlabel("x (mm)", fontsize=14)
    a2 = fig.add_axes([0.38, 0.30, 0.58, 0.52], facecolor=BG)
    show = tt <= t + 1e-9
    a2.plot(tt[show], Tc[show], color="#ffb74d", lw=2.5, label="centre (r < 2.5 mm), pyrometer spot")
    a2.plot(tt[show], Tm[show], color="#4fc3f7", lw=2, label="mean over the top")
    a2.axhline(float(d["T_liq"]), color=DIM, lw=1, ls=":")
    a2.text(tt[-1], float(d["T_liq"]), "liquidus", color=DIM, fontsize=14, ha="right", va="bottom")
    for mark in (10.0, 30.0):
        if mark <= tt[-1] and mark <= t:
            j = int(np.argmin(np.abs(tt - mark)))
            a2.plot(tt[j], Tc[j], "o", color="#ffb74d", ms=12)
            a2.annotate(f"{mark:.0f} s: {Tc[j]:.0f} K", (tt[j], Tc[j]), xytext=(12, 12), textcoords="offset points", fontsize=17, color=FG)
    a2.set(xlim=(0, tt[-1]), ylim=(300, max(Tc.max(), Tm.max()) * 1.05))
    a2.set_xlabel("time after arc-off (s)", fontsize=16)
    a2.set_ylabel("surface temperature (K)", fontsize=16)
    a2.tick_params(labelsize=14)
    a2.legend(fontsize=15, frameon=False, loc="upper right")
    for sp in ("top", "right"):
        a2.spines[sp].set_visible(False)
    colourbar(fig, [0.03, 0.175, 0.27, 0.016], MCM(), *T_METAL, "surface temperature (K)")
    tagbox(fig, 0.03, 0.88, tag("pool"))
    save(fig, out)


def seg_freeze(i, n, out):
    d = pool(A.pool)
    seg_pool3d(i, n, out, float(d["t_off"]) - 0.5, min(float(d["t"][-1]), float(d["t_off"]) + 15.0), "Arcs off: the button freezes",
               f"All four arcs are switched off at t = {float(d['t_off']):.0f} s; the cooled hearth draws the heat out through the skull and "
               f"the melt fraction falls from {melt_numbers(d, pool_index(d, float(d['t_off'])))[0]:.2f} to "
               f"{melt_numbers(d, pool_index(d, min(float(d['t'][-1]), float(d['t_off']) + 15.0)))[0]:.2f} "
               f"by t = {min(float(d['t'][-1]), float(d['t_off']) + 15.0):.0f} s. Cut-away view.", "7/8")


def seg_closing(i, n, out):
    fig = figure("What the twin supports today", "Source: results/STATUS.md and the READMEs it links (2026-12-04). Arc benchmarks and the "
                 "furnace runs are being recomputed after the 2026-12-04 arc fixes; the furnace numbers in this film are preliminary.", "8/8")
    items = [("supported", "Argon transport properties within 10 % of Murphy and Arundell (1994) up to 15 kK; enthalpy is the integral of cp."),
             ("supported", "Arc field closure against exact results: azimuthal-mean B within 3 % of mu0 I_enc / (2 pi r) on two grids;\n"
                           "pinch on the axis at the tip plane within 10 % of (ln 2 - 1/2) mu0 I j_max / (2 pi)."),
             ("supported", "Melt model: Stefan front within 0.05 %; tin-melting benchmark 0.588-0.599 against 0.6; Marangoni surface speed\n"
                           "0.48-0.52 m/s against the 0.48 m/s estimate; one-arc Lorentz speed 0.64-0.70 of the estimate."),
             ("not yet", "Spot-weld depth 1.9-3.5 times too shallow; the effect of stepping the currents on mixing is unresolved;\n"
                         "25 cm3 does not fully melt in the admissible contact-conductance window.")]
    for k, (kind, text) in enumerate(items):
        a = smooth((i - 10 * k) / 15)
        colour = "#66bb6a" if kind == "supported" else "#ffb74d"
        fig.text(0.05, 0.80 - 0.165 * k, kind, fontsize=22, weight="bold", color=colour, alpha=a, va="top")
        fig.text(0.17, 0.80 - 0.165 * k, textwrap.fill(text.replace("\n", " "), 92), fontsize=23, alpha=a, va="top", linespacing=1.35)
    save(fig, out)


RENDER = {"title": seg_title, "geometry": seg_geometry, "arc3d": seg_arc3d, "cut": seg_cut, "unsteady": seg_unsteady, "anode": seg_anode,
          "variants": seg_variants, "gas": seg_gas, "sheath": seg_sheath, "melt": seg_melt, "flow": seg_flow, "tracer": seg_tracer,
          "forces": seg_forces, "stepped_arc": seg_stepped_arc, "stepped": seg_stepped, "freeze": seg_freeze, "cooling": seg_cooling,
          "closing": seg_closing}


def init(args):
    global A, FPS
    A, FPS = args, args.fps
    os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")


def render(job):
    key, i, n, path = job
    if not Path(path).exists():
        RENDER[key](i, n, path)
    return path


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode(frames, out, height, limit_mb):
    for crf in range(25, 40):
        cmd = [ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / "%05d.png"), "-c:v", "libx264", "-preset", "slow",
               "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-vf", f"scale=-2:{height}:flags=lanczos", str(out)]
        subprocess.run(cmd, check=True)
        size = out.stat().st_size / 1e6
        print(f"{out.name}: crf {crf}, {size:.2f} MB", flush=True)
        if size < limit_mb:
            return crf, size
    return crf, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", required=True)
    ap.add_argument("--arc-stir", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--pool-stir", required=True)
    ap.add_argument("--arc-tilt25", default="", help="geometry variant (time-accurate record), optional")
    ap.add_argument("--arc-ring9", default="", help="geometry variant (time-accurate record), optional")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--prov-note", default="", help="appended to the provisional tag, e.g. the arc commit the records predate")
    ap.add_argument("--preliminary", default="arc,pool")
    ap.add_argument("--pool-note", default="the anode maps of the preliminary furnace runs (arc version before the 2026-12-04 fixes)",
                    help="caption text naming what drives the pool")
    ap.add_argument("--frames", default="movie_frames")
    ap.add_argument("--drop", default="movie_data/drop_3.4cm3.json", help="sessile-drop profile (r, z in mm) for the geometry view")
    ap.add_argument("--out", default="docs/media")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--every", type=int, default=1, help="render every Nth frame only (drafts)")
    ap.add_argument("--poster", type=float, default=19.0, help="film time (s) of the poster frame")
    args = ap.parse_args()
    args.preliminary = set(filter(None, args.preliminary.split(",")))
    init(args)
    frames = Path(args.frames)
    frames.mkdir(parents=True, exist_ok=True)
    jobs, index = [], 0
    for key, seconds in SEGMENTS:
        n = int(round(seconds * FPS))
        for i in range(n):
            if (not args.only or key in args.only.split(",")) and i % args.every == 0:
                jobs.append((key, i, n, str(frames / f"{index:05d}.png")))
            index += 1
    print(f"{len(jobs)} of {index} frames ({index / FPS:.1f} s)", flush=True)
    init(args)
    with Pool(args.workers, initializer=init, initargs=(args,)) as pool_:
        for k, _ in enumerate(pool_.imap_unordered(render, jobs, chunksize=4)):
            if k % 100 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    if args.only or args.every > 1:
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    encode(frames, out / "alloybot_twin_1080p.mp4", 1080, 8.0)
    encode(frames, out / "alloybot_twin_720p.mp4", 720, 4.0)
    poster = frames / f"{int(round(args.poster * FPS)):05d}.png"
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(poster), "-vf", "scale=1280:-2:flags=lanczos", str(out / "alloybot_twin_poster.png")], check=True)


if __name__ == "__main__":
    main()
